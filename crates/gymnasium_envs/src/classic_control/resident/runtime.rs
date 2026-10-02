//! PRIVATE runtime-acquisition owner for the resident area: the one WGPU client-acquisition
//! point, synchronous provider-panic containment, launch-grid dimensioning, and the
//! launch-extent/allocation preflight validators that must run BEFORE any provider runtime is
//! acquired or provider memory is allocated.
//!
//! `cube_grid`/`launch_dims`/`validate_launch_elements` also serve `cart_pole_cubecl`'s
//! `cubecl-cpu` MLIR physics backend, so they compile under either CubeCL feature; everything
//! else is `cubecl-wgpu`-only.

use cubecl::prelude::*;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::stream_id::StreamId;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
#[cfg(feature = "cubecl-wgpu")]
use gymnasium_core::DeviceDType;
use gymnasium_core::{GymnasiumError, GymnasiumResult};
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Acquire the WGPU compute client for a device selector — the ONE provider runtime-acquisition
/// point in the resident area. Every resident owner (state core, lease validation kernels,
/// host-state physics) routes here, so provider/runtime policy has a single private seam without
/// publishing a runtime-service trait (only this one provider exists).
///
/// CubeCL's `client` is synchronous and infallible by signature but may panic; callers that need
/// a typed error wrap the acquisition in [`catch_provider_panic`], exactly as before.
#[cfg(feature = "cubecl-wgpu")]
pub(crate) fn runtime_client(device: &WgpuDevice) -> ComputeClient<WgpuRuntime> {
    WgpuRuntime::client(device)
}

/// The runtime client for `device`, queuing all of its work on `stream`.
///
/// Each resident environment queues everything on the stream it was built on, whatever thread
/// it is driven from. CubeCL 0.10 otherwise queues on one stream per calling thread, each with its
/// own memory pool, and a queued task does not keep the memory it binds reserved: an environment
/// moved to another thread (an async door resuming elsewhere, a worker pool) could free a buffer
/// its still-unsubmitted step reads, and work on the buffer's home stream could reuse and rewrite
/// that memory first. On one stream every free is ordered after the work queued before it.
#[cfg(feature = "cubecl-wgpu")]
pub(crate) fn stream_client(device: &WgpuDevice, stream: StreamId) -> ComputeClient<WgpuRuntime> {
    let mut client = runtime_client(device);
    // SAFETY: CubeCL 0.10 reads the pinned id only where it would otherwise read
    // `StreamId::current()` to choose the stream a client call queues on (`client.rs:85`); every
    // server call takes that id explicitly. The device channel also forwards the calling thread's
    // id to its device thread, but no server code reads it there. The one client call that reads
    // the current stream itself is `memory_persistent_allocation`, which this crate never calls.
    // Pinning is therefore the same as making every call from the thread `stream` belongs to, as
    // the safe `StreamId::executes` also allows.
    unsafe { client.set_stream(stream) };
    client
}

/// Turn a synchronous panic from CubeCL's currently infallible runtime/allocation API into a
/// typed provider error. All resident configuration checks must happen before entering this
/// wrapper so malformed dimensions never acquire a runtime or allocate provider memory.
///
/// CubeCL 0.10 does not expose fallible `client`, `empty`, or `create_from_slice` operations. This
/// wrapper contains Rust panics from those calls on either supported CubeCL backend; a process
/// abort/SIGSEGV, a panic in foreign code, or an asynchronous device failure remains
/// provider-owned and cannot be made fallible here.
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub(crate) fn catch_provider_panic<T>(
    operation: &str,
    operation_fn: impl FnOnce() -> GymnasiumResult<T>,
) -> GymnasiumResult<T> {
    match catch_unwind(AssertUnwindSafe(operation_fn)) {
        Ok(result) => result,
        Err(_) => Err(GymnasiumError::DependencyError(format!(
            "CubeCL provider {operation} panicked; CubeCL does not expose a fallible provider API"
        ))),
    }
}

/// Check an allocation's byte extent before the provider runtime is acquired.
#[cfg(feature = "cubecl-wgpu")]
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

/// Admit a nonempty host-helper layout before calling a producer or acquiring a client.
/// Unlike kernel launch admission, this checks host element/byte arithmetic without imposing
/// a provider-specific index limit on third-party trait implementations.
#[cfg(feature = "cubecl-wgpu")]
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
/// resident env's kernel launches, plus [`super::super::cart_pole_cubecl`]'s `cubecl-cpu` physics
/// backend (hence the `cubecl-cpu` arm of this module's cfg).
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

/// Split `count` cubes into a `(CubeCount, CubeDim)` for a tiled 1D launch: the block is `count`
/// clamped to `[1, block]` (so `num_envs < block` still launches one right-sized cube) and the
/// grid is `⌈count / block⌉` cubes via [`cube_grid`] (2D past 65535). The ONE dimensioning shared
/// by every resident-env kernel launch (autoreset step, obs/pixel pack, render) AND — since the
/// isolation — by [`super::super::cart_pole_cubecl`]'s `cubecl-cpu`/wgpu host-state
/// `CartPolePhysics` backends, which previously inlined this same `clamp`/`div_ceil` pair.
/// `count` is `num_envs` for a per-lane launch, or the element count (`N·OBS_DIM`, `N·C·H·W`) for
/// a per-element pack/render launch.
pub(crate) fn launch_dims(count: u32, block: u32) -> (CubeCount, CubeDim) {
    let block = count.clamp(1, block);
    let num_cubes = count.div_ceil(block);
    (cube_grid(num_cubes), CubeDim::new_1d(block))
}

/// Fold a public `u64` seed into the resident kernels' `u32` seed word.
///
/// Seeds in the original `u32` range remain byte-for-byte compatible. Higher bits are mixed
/// instead of silently discarded, so `seed` and `seed + 2^32` no longer alias by construction.
#[cfg(feature = "cubecl-wgpu")]
pub(crate) const fn fold_seed(seed: u64) -> u32 {
    let low = seed as u32;
    let high = (seed >> 32) as u32;
    low ^ high.wrapping_mul(0x9E37_79B9)
}

/// Allocate a fresh `[num_envs]` device `u32` buffer filled with `value` — the shared shape
/// behind every resident env's `done`/`episode`/`step_count`/`pipe_serial` flag buffers: `done`
/// starts all-1s (`value = 1`, so the very first step is an all-lanes autoreset),
/// `episode`/`step_count`/`pipe_serial` start all-0s (`value = 0`). Used by every resident env's
/// `new()`, `reset()` / `reset_device()` (and Flappy's `reset_env()`). Written against the
/// concrete wgpu client (all five resident envs are wgpu-only today; no second backend to justify
/// a generic `Runtime` bound).
#[cfg(feature = "cubecl-wgpu")]
pub(crate) fn fresh_u32_flag_buffer(
    client: &ComputeClient<WgpuRuntime>,
    num_envs: usize,
    value: u32,
) -> Handle {
    let flags: Vec<u32> = vec![value; num_envs];
    client.create_from_slice(u32::as_bytes(&flags))
}

#[cfg(all(test, feature = "cubecl-wgpu"))]
mod tests {
    use super::{cube_grid, fold_seed};
    use cubecl::prelude::CubeCount;

    #[test]
    fn resident_seed_fold_preserves_legacy_range_and_mixes_high_bits() {
        assert_eq!(fold_seed(0), 0);
        assert_eq!(fold_seed(u64::from(u32::MAX)), u32::MAX);
        assert_ne!(fold_seed(7), fold_seed((1u64 << 32) | 7));
        assert_ne!(fold_seed(7), fold_seed((2u64 << 32) | 7));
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
