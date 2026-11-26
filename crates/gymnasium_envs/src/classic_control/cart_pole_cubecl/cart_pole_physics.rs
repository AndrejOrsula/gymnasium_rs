//! The [`CartPolePhysics`] provider seam behind the host-state [`super::CartPoleCubeVectorEnv`]
//! and its two built-in CubeCL backends, plus the checks on both sides of that boundary.

#[cfg(feature = "cubecl-cpu")]
use cubecl::cpu::{CpuDevice, CpuRuntime};
use cubecl::prelude::*;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{EnvParams, GymnasiumError, GymnasiumResult};

use super::super::cart_pole_params::{CART_POLE_PARAM_COUNT, CartPoleParams};
use super::super::resident;

use super::kernels::CARTPOLE_CUBE_BLOCK;
#[cfg(feature = "cubecl-cpu")]
use super::kernels::cartpole_step_kernel;
#[cfg(feature = "cubecl-wgpu")]
use super::kernels::cartpole_step_kernel_f32;

/// Four host-state columns returned by one [`CartPolePhysics`] step.
pub type CartPolePhysicsOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// A physics backend for [`super::CartPoleCubeVectorEnv`]: advances `n` lanes of f64 host state
/// one Euler step on a CubeCL runtime. The env's host-side orchestration (termination,
/// reward, autoreset, spaces) is runtime-agnostic; only this step differs.
///
/// - `CpuPhysics` (feature `cubecl-cpu`): the f64 kernel on the cubecl-cpu MLIR runtime.
/// - `WgpuPhysics` (feature `cubecl-wgpu`): the f32 kernel on the wgpu GPU runtime
///   (host f64 <-> device f32 at the boundary); WGPU-accelerated host-state, within-tolerance
///   parity.
pub trait CartPolePhysics {
    /// Construct the provider value when a host-state vector environment is created.
    ///
    /// Runtime acquisition may happen later, when the first physics step runs.
    #[must_use]
    fn new() -> Self;
    /// Advance every lane one Euler step.
    ///
    /// This is the legacy infallible method. The built-in CubeCL backends preflight all five inputs
    /// before provider acquisition and panic on malformed direct calls; environment orchestration
    /// uses [`Self::try_step`] so those checks become typed errors.
    ///
    /// # Panics
    ///
    /// The built-in CubeCL implementations panic when a direct call has mismatched input lengths
    /// or exceeds the `u32` kernel-index limit. Use [`Self::try_step`] for typed preflight errors.
    #[must_use]
    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput;

    /// Fallible physics method used by [`super::CartPoleCubeVectorEnv`]. Existing downstream physics
    /// implementations remain source-compatible because this method has a default implementation
    /// that preflights the inputs and delegates to the legacy [`Self::step`] method. Recoverable
    /// Rust panics from that legacy provider call are converted to a typed dependency error;
    /// native aborts/SIGSEGV, foreign faults, or asynchronous provider failures remain
    /// uncontainable. The owning vector environment validates returned column lengths and values
    /// before indexing or committing host state.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the five input slices differ in length or the lane
    /// count exceeds the `u32` kernel-index limit, and [`GymnasiumError::DependencyError`] if the
    /// provider call panics. An overriding implementation may return its own provider errors.
    fn try_step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)?;
        resident::catch_provider_panic("CartPole physics step", || {
            Ok(self.step(in_x, in_x_dot, in_theta, in_theta_dot, in_action))
        })
    }

    /// Advance every lane one Euler step under an explicit parameter set.
    ///
    /// [`super::CartPoleCubeVectorEnv`] uses this method because its configuration carries a
    /// full [`CartPoleParams`].
    /// Both built-in backends override it and upload the parameters alongside the state.
    ///
    /// The default implementation is for a provider that predates parameters. It delegates to
    /// [`Self::try_step`] at the schema defaults, where delegating is exactly right, and returns
    /// an error for any other parameter set rather than silently simulating the wrong world.
    ///
    /// # Errors
    ///
    /// The default implementation returns [`GymnasiumError::ValueError`] if `params` is not the
    /// schema default, and otherwise the errors of [`Self::try_step`]. The built-in backends
    /// override it and return the same input-validation [`GymnasiumError::ValueError`] and
    /// provider-panic [`GymnasiumError::DependencyError`] as [`Self::try_step`] for any parameter
    /// set.
    fn try_step_with_params(
        &self,
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        if !params.is_default() {
            return Err(GymnasiumError::ValueError(
                "this CartPole physics provider does not implement try_step_with_params, so it \
                 can only simulate the default parameters; implement that method to support a \
                 parameterized world"
                    .to_string(),
            ));
        }
        self.try_step(in_x, in_x_dot, in_theta, in_theta_dot, in_action)
    }
}

/// Validate the complete safe-to-unsafe physics boundary before either backend
/// acquires a runtime or creates a raw CubeCL argument.
fn validate_physics_inputs(
    in_x: &[f64],
    in_x_dot: &[f64],
    in_theta: &[f64],
    in_theta_dot: &[f64],
    in_action: &[u32],
) -> GymnasiumResult<(usize, u32)> {
    let n = in_x.len();
    if [
        in_x_dot.len(),
        in_theta.len(),
        in_theta_dot.len(),
        in_action.len(),
    ]
    .iter()
    .any(|length| *length != n)
    {
        return Err(GymnasiumError::ValueError(format!(
            "CartPole physics input lengths must match (x={}, x_dot={}, theta={}, \
             theta_dot={}, action={})",
            n,
            in_x_dot.len(),
            in_theta.len(),
            in_theta_dot.len(),
            in_action.len(),
        )));
    }
    resident::validate_launch_elements(n, 1, "CartPole physics lanes")?;
    let launch_lanes = u32::try_from(n).map_err(|_| {
        GymnasiumError::ValueError(format!(
            "CartPole physics lane count {n} exceeds the u32 kernel-index limit"
        ))
    })?;
    Ok((n, launch_lanes))
}

/// Tile the environment's one parameter row across its `n` lanes.
///
/// Every lane of a host-state environment shares one level, so the row is tiled n times; both
/// kernels index it per lane so a future per-lane write needs no layout change.
fn tile_lane_params<T: Copy>(lane_params: &[T], n: usize) -> Vec<T> {
    lane_params.repeat(n)
}

/// Validate the provider postcondition before host orchestration indexes any output column.
pub(super) fn validate_physics_output(
    output: CartPolePhysicsOutput,
    expected_len: usize,
) -> GymnasiumResult<CartPolePhysicsOutput> {
    let (x, x_dot, theta, theta_dot) = output;
    if [x.len(), x_dot.len(), theta.len(), theta_dot.len()]
        .iter()
        .any(|length| *length != expected_len)
    {
        return Err(GymnasiumError::DependencyError(format!(
            "CartPole physics provider returned output lengths (x={}, x_dot={}, theta={}, \
             theta_dot={}), expected {expected_len}",
            x.len(),
            x_dot.len(),
            theta.len(),
            theta_dot.len(),
        )));
    }
    for (column, values) in [
        ("x", &x),
        ("x_dot", &x_dot),
        ("theta", &theta),
        ("theta_dot", &theta_dot),
    ] {
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(GymnasiumError::DependencyError(format!(
                "CartPole physics provider returned a non-finite {column}[{index}] value"
            )));
        }
        // The observation is published as f32, as the scalar env checks: a finite f64 beyond
        // the f32 range would otherwise reach the caller as an infinity.
        if let Some(index) = values.iter().position(|value| !(*value as f32).is_finite()) {
            return Err(GymnasiumError::DependencyError(format!(
                "CartPole physics provider returned {column}[{index}] outside the f32 \
                 observation range"
            )));
        }
    }
    Ok((x, x_dot, theta, theta_dot))
}

/// f64 CartPole physics on the CubeCL CPU (MLIR/LLVM JIT) runtime.
///
/// The `cart_pole_cubecl_parity` suite proves it against the scalar environment in an isolated
/// child process, so a host whose JIT cannot initialize fails that suite instead of passing it.
#[cfg(feature = "cubecl-cpu")]
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuPhysics;

#[cfg(feature = "cubecl-cpu")]
impl CartPolePhysics for CpuPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        Self::step_with_params(
            &CartPoleParams::defaults(),
            in_x,
            in_x_dot,
            in_theta,
            in_theta_dot,
            in_action,
        )
    }

    fn try_step_with_params(
        &self,
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)?;
        resident::catch_provider_panic("CartPole physics step", || {
            Ok(Self::step_with_params(
                params,
                in_x,
                in_x_dot,
                in_theta,
                in_theta_dot,
                in_action,
            ))
        })
    }
}

#[cfg(feature = "cubecl-cpu")]
impl CpuPhysics {
    /// The parameter-aware body shared by both trait methods.
    ///
    /// # Panics
    ///
    /// Panics on malformed direct input or a CubeCL provider failure (allocation, launch or
    /// read), matching the legacy infallible method.
    fn step_with_params(
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        let (n, launch_lanes) =
            validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)
                .unwrap_or_else(|error| panic!("invalid CartPole physics input: {error}"));
        if n == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let tiled_params = tile_lane_params(&params.to_values(), n);
        // Acquired through the resident area's one private runtime-acquisition point.
        let client = resident::runtime_client::<CpuRuntime>(&CpuDevice);
        let h_params = client.create_from_slice(f64::as_bytes(&tiled_params));

        let h_x = client.create_from_slice(f64::as_bytes(in_x));
        let h_x_dot = client.create_from_slice(f64::as_bytes(in_x_dot));
        let h_theta = client.create_from_slice(f64::as_bytes(in_theta));
        let h_theta_dot = client.create_from_slice(f64::as_bytes(in_theta_dot));
        let h_action = client.create_from_slice(u32::as_bytes(in_action));

        let bytes = size_of_val(in_x);
        let o_x = client.empty(bytes);
        let o_x_dot = client.empty(bytes);
        let o_theta = client.empty(bytes);
        let o_theta_dot = client.empty(bytes);

        let (cubes, dim) = resident::launch_dims(&client, launch_lanes, CARTPOLE_CUBE_BLOCK);
        // `validate_physics_inputs` proved every input slice holds `n` lanes, so each input handle
        // uploaded from one holds `n` values; each output was allocated with the same byte length,
        // and `tile_lane_params` repeats the `CART_POLE_PARAM_COUNT` lane parameters `n` times.
        // `kernel_array` re-checks each extent.
        cartpole_step_kernel::launch(
            &client,
            cubes,
            dim,
            resident::kernel_array::<f64>(h_x, n),
            resident::kernel_array::<f64>(h_x_dot, n),
            resident::kernel_array::<f64>(h_theta, n),
            resident::kernel_array::<f64>(h_theta_dot, n),
            resident::kernel_array::<u32>(h_action, n),
            resident::kernel_array::<f64>(h_params, n * CART_POLE_PARAM_COUNT),
            resident::kernel_array::<f64>(o_x.clone(), n),
            resident::kernel_array::<f64>(o_x_dot.clone(), n),
            resident::kernel_array::<f64>(o_theta.clone(), n),
            resident::kernel_array::<f64>(o_theta_dot.clone(), n),
        );

        (
            f64::from_bytes(&client.read_one_unchecked(o_x)).to_vec(),
            f64::from_bytes(&client.read_one_unchecked(o_x_dot)).to_vec(),
            f64::from_bytes(&client.read_one_unchecked(o_theta)).to_vec(),
            f64::from_bytes(&client.read_one_unchecked(o_theta_dot)).to_vec(),
        )
    }
}

/// f32 CartPole physics on the wgpu GPU runtime. Host f64 state is narrowed to f32 for
/// the kernel and widened back on read (WGSL has no f64); parity is within f32 tolerance.
#[cfg(feature = "cubecl-wgpu")]
#[derive(Debug, Default, Clone, Copy)]
pub struct WgpuPhysics;

#[cfg(feature = "cubecl-wgpu")]
impl CartPolePhysics for WgpuPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        Self::step_with_params(
            &CartPoleParams::defaults(),
            in_x,
            in_x_dot,
            in_theta,
            in_theta_dot,
            in_action,
        )
    }

    fn try_step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        self.try_step_with_params(
            &CartPoleParams::defaults(),
            in_x,
            in_x_dot,
            in_theta,
            in_theta_dot,
            in_action,
        )
    }

    fn try_step_with_params(
        &self,
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)?;
        resident::catch_provider_panic("CartPole host WGPU physics step", || {
            Ok(Self::step_with_params(
                params,
                in_x,
                in_x_dot,
                in_theta,
                in_theta_dot,
                in_action,
            ))
        })
    }
}

#[cfg(feature = "cubecl-wgpu")]
impl WgpuPhysics {
    /// The parameter-aware body shared by both trait methods.
    ///
    /// # Panics
    ///
    /// Panics on malformed direct input or a CubeCL provider failure (allocation, launch or
    /// read), matching the legacy infallible method.
    fn step_with_params(
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        let (n, launch_lanes) =
            validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)
                .unwrap_or_else(|error| panic!("invalid CartPole physics input: {error}"));
        if n == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let tiled_params = tile_lane_params(&params.to_f32_values(), n);
        // Acquired through the resident area's one private runtime-acquisition point.
        let client = resident::runtime_client::<WgpuRuntime>(&WgpuDevice::default());
        let h_params = client.create_from_slice(f32::as_bytes(&tiled_params));

        let narrow = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
        let fx = narrow(in_x);
        let fx_dot = narrow(in_x_dot);
        let ftheta = narrow(in_theta);
        let ftheta_dot = narrow(in_theta_dot);

        let h_x = client.create_from_slice(f32::as_bytes(&fx));
        let h_x_dot = client.create_from_slice(f32::as_bytes(&fx_dot));
        let h_theta = client.create_from_slice(f32::as_bytes(&ftheta));
        let h_theta_dot = client.create_from_slice(f32::as_bytes(&ftheta_dot));
        let h_action = client.create_from_slice(u32::as_bytes(in_action));

        let bytes = size_of_val(fx.as_slice());
        let o_x = client.empty(bytes);
        let o_x_dot = client.empty(bytes);
        let o_theta = client.empty(bytes);
        let o_theta_dot = client.empty(bytes);

        let (cubes, dim) = resident::launch_dims(&client, launch_lanes, CARTPOLE_CUBE_BLOCK);
        // `validate_physics_inputs` proved every input slice holds `n` lanes, so each input handle
        // uploaded from one holds `n` values; each output was allocated with the same byte length,
        // and `tile_lane_params` repeats the `CART_POLE_PARAM_COUNT` lane parameters `n` times.
        // `kernel_array` re-checks each extent.
        cartpole_step_kernel_f32::launch(
            &client,
            cubes,
            dim,
            resident::kernel_array::<f32>(h_x, n),
            resident::kernel_array::<f32>(h_x_dot, n),
            resident::kernel_array::<f32>(h_theta, n),
            resident::kernel_array::<f32>(h_theta_dot, n),
            resident::kernel_array::<u32>(h_action, n),
            resident::kernel_array::<f32>(h_params, n * CART_POLE_PARAM_COUNT),
            resident::kernel_array::<f32>(o_x.clone(), n),
            resident::kernel_array::<f32>(o_x_dot.clone(), n),
            resident::kernel_array::<f32>(o_theta.clone(), n),
            resident::kernel_array::<f32>(o_theta_dot.clone(), n),
        );

        let widen = |bytes: &[u8]| -> Vec<f64> {
            f32::from_bytes(bytes).iter().map(|&x| x as f64).collect()
        };
        // One provider read stages all four columns behind a single host wait. Like the
        // per-column `read_one_unchecked` it replaces, it panics on a provider failure.
        let columns = client
            .read(vec![o_x, o_x_dot, o_theta, o_theta_dot])
            .expect("CubeCL CartPole physics read failed");
        let [x, x_dot, theta, theta_dot] = columns.as_slice() else {
            panic!(
                "CubeCL returned {} CartPole physics columns, expected 4",
                columns.len()
            );
        };
        (widen(x), widen(x_dot), widen(theta), widen(theta_dot))
    }
}
