//! CubeCL-backed batched CartPole — the opt-in perf-tier mirror of the scalar
//! [`super::cart_pole::CartPoleEnv`].
//!
//! The `#[cube]` kernel performs ONLY the f64 physics step; termination, reward,
//! observation narrowing (f64->f32) and NextStep autoreset are orchestrated
//! host-side using the SAME constants as the scalar env, so those parts are
//! bit-identical. Reset states are drawn host-side with the same `StdRng` as
//! the scalar env, so seeded runs reproduce exactly (run-to-run determinism is
//! bit-exact) and portable across native and wasm32 targets.
//!
//! PARITY vs the scalar oracle is WITHIN-TOLERANCE, not bit-exact. The kernel's
//! arithmetic mirrors the scalar integrator operation-for-operation (explicit
//! Euler, identical f64 constants, no FMA contraction), so the SOLE divergence
//! is the in-kernel `cos`/`sin` (an LLVM intrinsic vs the scalar's libm). On a
//! libm-matching CPU it is effectively bit-identical, but CartPole is a chaotic
//! inverted pendulum: any ULP-level trig difference compounds exponentially, so
//! kernel and scalar trajectories may diverge over long (hundreds-of-step)
//! horizons. That is expected dynamical sensitivity, not an integrator bug. Trig
//! is kept in-kernel deliberately so the WGPU backend's f32 variant
//! (`cartpole_step_kernel_f32`; WGSL has no f64) mirrors it operation for operation;
//! the parity test validates the within-tolerance regime.
//!
//! Like the bare scalar env, `step` never truncates: the CartPole-v1 500-step
//! cap lives in the `EnvSpec`/TimeLimit wrapper, not here, so a balanced episode
//! runs until a physical termination.
//!
//! The module also holds the runtime-generic device-state `ResidentCartPole`.
//! Gated behind `cubecl-cpu` or `cubecl-wgpu` so the default build never
//! compiles or links cubecl. The launch tiles
//! a fixed `CubeDim` block across a `CubeCount` grid (indexed by `ABSOLUTE_POS`
//! with a length guard) so the cubecl-cpu thread count stays bounded regardless
//! of `num_envs` and the kernel stays valid on capped-block GPU backends.

mod cart_pole_cube_vector_env;
mod cart_pole_physics;
mod kernels;
#[cfg(all(test, any(feature = "cubecl-cpu", feature = "cubecl-wgpu")))]
mod render_tests;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod resident_cart_pole;

pub use cart_pole_cube_vector_env::CartPoleCubeVectorEnv;
#[cfg(feature = "cubecl-cpu")]
pub use cart_pole_cube_vector_env::{CpuHostCartPoleVectorEnv, CubeCartPoleVectorEnv};
#[cfg(feature = "cubecl-wgpu")]
#[expect(
    deprecated,
    reason = "the deprecated host aliases stay exported for compatibility"
)]
pub use cart_pole_cube_vector_env::{WgpuCartPoleVectorEnv, WgpuHostCartPoleVectorEnv};
#[cfg(feature = "cubecl-cpu")]
pub use cart_pole_physics::CpuPhysics;
#[cfg(feature = "cubecl-wgpu")]
pub use cart_pole_physics::WgpuPhysics;
pub use cart_pole_physics::{CartPolePhysics, CartPolePhysicsOutput};
#[cfg(feature = "cubecl-cpu")]
pub use resident_cart_pole::CpuResidentCartPole;
#[cfg(feature = "cubecl-wgpu")]
pub use resident_cart_pole::WgpuResidentCartPole;
pub use resident_cart_pole::{ResidentCartPole, ResidentRollout};

/// The per-transition device signals from the resident CartPole's
/// [`ResidentPixelEnv::step_device`](super::resident::ResidentPixelEnv::step_device) — moved to
/// [`super::resident`] as the env-agnostic transition type; re-exported here so the
/// `cart_pole_cubecl::DeviceStep` path (and its `lib.rs` re-export) keep resolving.
pub use super::resident::DeviceStep;
