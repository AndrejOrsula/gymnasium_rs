//! PRIVATE runtime-acquisition owner for the resident area: the one client-acquisition point,
//! synchronous provider-panic containment, launch-grid dimensioning, and the
//! launch-extent/allocation preflight validators that must run BEFORE any provider runtime is
//! acquired or provider memory is allocated.
//!
//! Everything here is generic over the CubeCL runtime: the resident environments run on WGPU
//! (`cubecl-wgpu`) and CubeCL CPU (`cubecl-cpu`), and `cart_pole_cubecl`'s host-state physics
//! uses the same launch helpers.

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use gymnasium_core::{CubeClBackend, DeviceDType, GymnasiumError, GymnasiumResult};
use std::panic::{self, AssertUnwindSafe};

/// Acquire the compute client of runtime `R` for a device selector — the ONE provider
/// runtime-acquisition point in the resident area. Every resident owner (state core, lease
/// validation kernels, host-state physics) routes here, so provider/runtime policy has a single
/// private seam.
///
/// CubeCL's `client` is synchronous and infallible by signature but may panic; callers that need
/// a typed error wrap the acquisition in [`catch_provider_panic`], exactly as before.
pub(crate) fn runtime_client<R: CubeClBackend>(device: &R::Device) -> Client {
    R::client(device)
}

/// The runtime client for `device`, queuing all of its work on `stream`.
///
/// Each resident environment queues everything on the stream it was built on, whatever thread
/// it is driven from. CubeCL 0.11 otherwise queues on one stream per calling thread, each with its
/// own memory pool, and a queued task does not keep the memory it binds reserved: an environment
/// moved to another thread (an async door resuming elsewhere, a worker pool) could free a buffer
/// its still-unsubmitted step reads, and work on the buffer's home stream could reuse and rewrite
/// that memory first. On one stream every free is ordered after the work queued before it.
pub(crate) fn stream_client<R: CubeClBackend>(device: &R::Device, stream: StreamId) -> Client {
    let mut client = runtime_client::<R>(device);
    // SAFETY: CubeCL 0.11 reads the pinned id only where it would otherwise read
    // `StreamId::current()` to choose the stream a client call queues on (`Client::stream_id`); every
    // server call takes that id explicitly. The device channel also forwards the calling thread's
    // id to its device thread, but no server code reads it there: neither the WGPU nor the CPU
    // server, nor the shared multi-stream scheduler, calls `StreamId::current()`. The one client
    // call that reads the current stream itself is `memory_persistent_allocation`, which this crate
    // never calls. Pinning is therefore the same as making every call from the thread `stream`
    // belongs to, as the safe `StreamId::executes` also allows.
    unsafe { client.set_stream(stream) };
    client
}

/// Turn a synchronous panic from CubeCL's currently infallible runtime/allocation API into a
/// typed provider error. All resident configuration checks must happen before entering this
/// wrapper so malformed dimensions never acquire a runtime or allocate provider memory.
///
/// CubeCL 0.11 does not expose fallible `client`, `empty`, or `create_from_slice` operations. This
/// wrapper contains Rust panics from those calls on either supported CubeCL backend; a process
/// abort/SIGSEGV, a panic in foreign code, or an asynchronous device failure remains
/// provider-owned and cannot be made fallible here.
pub(crate) fn catch_provider_panic<T>(
    operation: &str,
    operation_fn: impl FnOnce() -> GymnasiumResult<T>,
) -> GymnasiumResult<T> {
    match panic::catch_unwind(AssertUnwindSafe(operation_fn)) {
        Ok(result) => result,
        Err(_) => Err(GymnasiumError::DependencyError(format!(
            "CubeCL provider {operation} panicked; CubeCL does not expose a fallible provider API"
        ))),
    }
}

/// Bind the first `elements` values of type `E` in `handle` as one kernel array argument — the ONE
/// place the resident area turns a raw provider handle into a kernel argument. The resident
/// family launches (through `family::bind`), the device-action validation kernels and
/// `cart_pole_cubecl`'s host-state physics all route here.
///
/// CubeCL's `BufferArg::from_raw_parts` trusts the length it is given; this checks it against the
/// byte extent the handle itself records, so a wrong extent fails as a Rust panic, which callers
/// inside [`catch_provider_panic`] report as a provider failure, rather than as an out-of-bounds
/// kernel access.
///
/// # Panics
///
/// Panics if `elements` values of `E` do not fit in `handle`'s in-use bytes.
pub(crate) fn kernel_array<E: CubePrimitive>(handle: Handle, elements: usize) -> BufferArg {
    let available = handle.size_in_used();
    let fits = elements
        .checked_mul(size_of::<E>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .is_some_and(|bytes| bytes <= available);
    assert!(
        fits,
        "kernel binding of {elements} {}-byte elements exceeds its {available}-byte buffer",
        size_of::<E>()
    );
    // SAFETY: `from_raw_parts` requires `elements` to stay within the memory `handle` owns. The
    // assertion above proved `elements · size_of::<E>()` bytes fit in `Handle::size_in_used`, the
    // handle's own extent after any sub-allocation offsets, and the kernel reads the array as `E`
    // values, so every index below `elements` is in bounds.
    unsafe { BufferArg::from_raw_parts(handle, elements) }
}

/// Check an allocation's byte extent before the provider runtime is acquired.
pub(crate) fn validate_buffer_bytes(
    elements: usize,
    bytes_per_element: usize,
    label: &str,
) -> GymnasiumResult<usize> {
    elements.checked_mul(bytes_per_element).ok_or_else(|| {
        GymnasiumError::ValueError(format!(
            "resident {label} allocation of {elements} elements overflows byte count"
        ))
    })
}

/// Admit an `[num_envs, elements_per_env]` f32 output buffer: the element count must fit the u32
/// kernel index and its byte size must fit `usize`.
pub(crate) fn validate_f32_buffer(
    num_envs: usize,
    elements_per_env: usize,
    label: &str,
) -> GymnasiumResult<()> {
    let elements = validate_launch_elements(num_envs, elements_per_env, label)?;
    validate_buffer_bytes(elements, size_of::<f32>(), label)?;
    Ok(())
}

/// Admit a nonempty host-helper layout before calling a producer or acquiring a client.
/// Unlike kernel launch admission, this checks host element/byte arithmetic without imposing
/// a provider-specific index limit on third-party trait implementations.
pub(crate) fn validate_host_shape(
    shape: &[usize],
    dtype: DeviceDType,
    label: &str,
) -> GymnasiumResult<usize> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(GymnasiumError::ValueError(format!(
            "resident {label} requires a non-degenerate shape, got {shape:?}"
        )));
    }
    let elements = shape.iter().try_fold(1usize, |count, &dimension| {
        count.checked_mul(dimension).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "resident {label} shape {shape:?} overflows element count"
            ))
        })
    })?;
    validate_buffer_bytes(elements, dtype.size_bytes(), label)?;
    Ok(elements)
}

/// Validate an element count before it is narrowed to CubeCL's `u32` launch index.
///
/// The one launch-size-narrowing owner for BOTH CubeCL backends: the wgpu-resident env
/// constructors and the `cubecl-cpu`/wgpu host-state CartPole physics vector env validate
/// through it, so no launch path performs an unchecked `usize → u32` conversion.
pub(crate) fn validate_launch_elements(
    num_envs: usize,
    elements_per_env: usize,
    label: &str,
) -> GymnasiumResult<usize> {
    let elements = num_envs.checked_mul(elements_per_env).ok_or_else(|| {
        GymnasiumError::ValueError(format!(
            "resident {label} shape [{num_envs}, {elements_per_env}] overflows element count"
        ))
    })?;
    u32::try_from(elements).map_err(|_| {
        GymnasiumError::ValueError(format!(
            "resident {label} element count {elements} exceeds the u32 kernel-index limit"
        ))
    })?;
    Ok(elements)
}

/// Split `num_cubes` into a (possibly 2D) cube grid so no dimension exceeds wgpu's 65535 max
/// cubes-per-dimension — a 1D grid overflows for the large element counts the pixel render
/// produces (`N·C·H·W / block`). `ABSOLUTE_POS` linearizes across the whole grid, so the
/// kernels' `ABSOLUTE_POS < len` guard still covers the rounded-up excess. Shared by every
/// resident env's GPU kernel launches and by [`super::super::cart_pole_cubecl`]'s host-vector
/// physics providers; CubeCL CPU launches take [`cpu_launch_dims`] instead.
pub(crate) fn cube_grid(num_cubes: u32) -> CubeCount {
    const MAX: u32 = 65_535;
    if num_cubes <= MAX {
        CubeCount::Static(num_cubes, 1, 1)
    } else if num_cubes <= MAX * MAX {
        let cy = num_cubes.div_ceil(MAX);
        let cx = num_cubes.div_ceil(cy);
        CubeCount::Static(cx, cy, 1)
    } else {
        // The small tail above 65535² still fits a valid 3D grid. `num_cubes` is u32, so `cz`
        // is at most 2 and every dimension remains within wgpu's limit.
        let cz = 2;
        let cx = num_cubes.div_ceil(MAX * cz);
        CubeCount::Static(cx, MAX, cz)
    }
}

/// Split `count` cubes into a `(CubeCount, CubeDim)` for a tiled 1D launch on `client`'s runtime:
/// the block is `count` clamped to `[1, block]` (so `num_envs < block` still launches one
/// right-sized cube) and the grid is `⌈count / block⌉` cubes via [`cube_grid`] (2D past 65535).
///
/// `block` is the GPU block. The ONE dimensioning shared by every resident-env kernel launch
/// (autoreset step, obs/pixel pack, render) AND by
/// [`super::super::cart_pole_cubecl`]'s `cubecl-cpu`/wgpu host-state `CartPolePhysics` backends.
/// `count` is `num_envs` for a
/// per-lane launch, or the element count (`N·OBS_DIM`, `N·C·H·W`) for a per-element pack/render
/// launch.
///
/// A runtime that reports host CPU cores (CubeCL CPU) gets a different shape; see
/// [`cpu_launch_dims`]. Only the launch shape differs: every kernel guards
/// `ABSOLUTE_POS < len` and computes each element independently.
pub(crate) fn launch_dims(client: &Client, count: u32, block: u32) -> (CubeCount, CubeDim) {
    if let Some(cores) = client.properties().hardware.num_cpu_cores {
        return cpu_launch_dims(count, cores);
    }
    let block = count.clamp(1, block);
    let num_cubes = count.div_ceil(block);
    (cube_grid(num_cubes), CubeDim::new_1d(block))
}

/// The CubeCL CPU launch shape: one contiguous chunk of `count` per core.
///
/// CubeCL CPU runs each unit of a cube on its own worker thread, and each worker loops over every
/// cube. It linearizes `ABSOLUTE_POS` as `absolute_y · (cube_count_x · cube_dim_x) + absolute_x`,
/// so the 1D GPU shape would hand worker `u` the elements `u, u + block, u + 2·block, …`: every
/// cache line of every output is then written by many threads at once. A cube of `1 × units`
/// over `chunk × 1` cubes instead gives worker `y` the elements `[y·chunk, (y + 1)·chunk)`, so
/// each thread streams through its own memory. `units` is one per core, so none is
/// oversubscribed; `units · chunk ≥ count`, and the kernels' `ABSOLUTE_POS < len` guard covers
/// the rounded-up excess in the last chunk.
fn cpu_launch_dims(count: u32, cores: u32) -> (CubeCount, CubeDim) {
    let units = count.clamp(1, cores.max(1));
    let chunk = count.div_ceil(units).max(1);
    (CubeCount::Static(chunk, 1, 1), CubeDim::new_2d(1, units))
}

/// Fold a public `u64` seed into the resident kernels' `u32` seed word.
///
/// Seeds in the original `u32` range remain byte-for-byte compatible. Higher bits are mixed
/// instead of silently discarded, so `seed` and `seed + 2^32` no longer alias by construction.
pub(crate) const fn fold_seed(seed: u64) -> u32 {
    let low = seed as u32;
    let high = (seed >> 32) as u32;
    low ^ high.wrapping_mul(0x9e37_79b9)
}

/// Allocate a fresh `[num_envs]` device `u32` buffer filled with `value` — the shared shape
/// behind every resident env's `done`/`episode`/`step_count`/`pipe_serial` flag buffers: `done`
/// starts all-1s (`value = 1`, so the very first step is an all-lanes autoreset),
/// `episode`/`step_count`/`pipe_serial` start all-0s (`value = 0`). Used by every resident env's
/// `new()`, `reset()` / `reset_device()` (and Flappy's `reset_env()`).
pub(crate) fn fresh_u32_flag_buffer(client: &Client, num_envs: usize, value: u32) -> Handle {
    let flags: Vec<u32> = vec![value; num_envs];
    client.create_from_slice(u32::as_bytes(&flags))
}

#[cfg(test)]
mod tests {
    use super::{
        catch_provider_panic, cpu_launch_dims, cube_grid, fold_seed, kernel_array, runtime_client,
    };
    #[cfg(not(feature = "cubecl-wgpu"))]
    use cubecl::cpu;
    use cubecl::prelude::*;
    #[cfg(feature = "cubecl-wgpu")]
    use cubecl::wgpu;
    use cubecl_runtime::runtime::Runtime;

    // One runtime per feature profile: WGPU when enabled, else CubeCL CPU; the feature matrix
    // runs both.
    #[cfg(feature = "cubecl-wgpu")]
    type Rt = wgpu::WgpuRuntime;
    #[cfg(not(feature = "cubecl-wgpu"))]
    type Rt = cpu::CpuRuntime;

    #[test]
    fn kernel_array_binds_up_to_the_handle_extent_and_refuses_past_it() {
        let client = runtime_client::<Rt>(&<Rt as Runtime>::Device::default());
        let handle = client.create_from_slice(u32::as_bytes(&[1, 2, 3]));
        let refused = |elements: usize, wide: bool| {
            catch_provider_panic("kernel_array test", || {
                if wide {
                    let _ = kernel_array::<f64>(handle.clone(), elements);
                } else {
                    let _ = kernel_array::<u32>(handle.clone(), elements);
                }
                Ok(())
            })
            .is_err()
        };
        // The exact extent and any prefix bind; one value more, a wider element that no longer
        // fits, and a byte count that overflows `usize` are all refused before `from_raw_parts`.
        assert!(!refused(0, false));
        assert!(!refused(3, false));
        assert!(refused(4, false));
        assert!(!refused(1, true));
        assert!(refused(2, true));
        assert!(refused(usize::MAX, false));
    }

    #[test]
    fn resident_seed_fold_preserves_legacy_range_and_mixes_high_bits() {
        assert_eq!(fold_seed(0), 0);
        assert_eq!(fold_seed(u64::from(u32::MAX)), u32::MAX);
        assert_ne!(fold_seed(7), fold_seed((1u64 << 32) | 7));
        assert_ne!(fold_seed(7), fold_seed((2u64 << 32) | 7));
    }

    #[test]
    fn cpu_launch_dims_give_each_core_one_contiguous_chunk() {
        for (count, cores) in [
            (1, 32),
            (31, 32),
            (32, 32),
            (33, 32),
            (16_384, 32),
            (u32::MAX, 32),
        ] {
            let (CubeCount::Static(chunk, 1, 1), dim) = cpu_launch_dims(count, cores) else {
                panic!("CPU launches use a static 1D cube count");
            };
            assert_eq!((dim.x, dim.z), (1, 1));
            assert!(dim.y >= 1 && dim.y <= cores && dim.y <= count);
            // Every element is covered, and dropping one unit or one chunk step would not be.
            assert!(u64::from(chunk) * u64::from(dim.y) >= u64::from(count));
            assert!(u64::from(chunk - 1) * u64::from(dim.y) < u64::from(count));
        }
    }

    #[test]
    fn resident_cube_grid_covers_entire_u32_domain_without_panicking() {
        let CubeCount::Static(x, y, z) = cube_grid(u32::MAX) else {
            panic!("resident cube grids must be static");
        };
        assert!(x <= 65_535 && y <= 65_535 && z <= 65_535);
        assert!(u64::from(x) * u64::from(y) * u64::from(z) >= u64::from(u32::MAX));
    }
}
