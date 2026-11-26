//! Browser bridge for the `gymnasium_rs` demo site.
//!
//! [`Swarm`] owns a batch of independent environments of one catalog row. By default that is a
//! host simulator, using the native batch where available and catalog scalar environments for
//! Rapier rows without batches. In the browser it can instead be the row's
//! resident (CubeCL) twin on a WebGPU adapter (module `device`): the GPU the browser prefers, or
//! its fallback adapter, which runs the same kernels on CPU threads. Each step the swarm chooses
//! actions from a [`Policy`], steps every lane in one batch call, auto-resets finished lanes at
//! termination or the registered episode limit, and keeps small episode statistics for the page.
//! Frames come from each lane's scene, drawn with the parameters the lane simulates.
//!
//! The JavaScript surface ([`WebSwarm`]) exchanges flat `f32` buffers because the site needs only
//! a handful of numbers per frame.
//! Scene packing is documented on [`pack_scene`]. Nothing here is public API of
//! any `gymnasium_rs` crate.
//!
//! The modules cover these parts of the bridge:
//!
//! - The `swarm` module owns the simulator, catalog, policies, statistics, and resident bridge. It
//!   splits these concerns into submodules.
//! - The `host_vector` module adapts catalog scalar lanes for rows without host batches. Its
//!   adapter applies `SameStep` resets while preserving catalog episode limits.
//! - The `device` module owns the WebGPU connection and resident batch.
//! - The `lane` module holds one lane's seed, action stream, and statistics.
//! - The `params` module defines parameter-value rules and all-or-nothing lane writes.
//! - The `wire` module encodes packed scenes and schema JSON.
//! - The `rng` module provides the seeded generator.
//! - The `software_adapter` module contains a software-adapter test shared by the page and `device`.
//! - The `bindings` module defines the wasm-bindgen surface.

pub mod controller;

#[allow(
    unreachable_pub,
    reason = "wasm-bindgen exports form the JavaScript API, not a Rust one"
)]
mod bindings;
#[cfg(target_arch = "wasm32")]
mod device;
mod editable;
mod host_vector;
mod lane;
mod legal;
mod params;
mod pretrained;
mod rng;
mod software_adapter;
mod swarm;
mod wire;

pub use bindings::{
    WebSwarm, environment_catalog, environment_ids, has_heuristic, is_software_adapter,
    pretrained_info, start,
};
pub use swarm::{
    DemoEnvironment, ENVIRONMENTS, MAX_LANES, Policy, Swarm, SweepAxis, Transition, max_lanes,
};
pub use wire::{TAG_CIRCLE, TAG_LINE, TAG_POLYGON, TAG_RECT, pack_scene, schema_json};

#[cfg(test)]
mod tests {
    use gymnasium::{Env, GymnasiumResult};

    /// Mirrors the Rust snippet shown on the page, so the page cannot advertise code that stops
    /// compiling.
    #[test]
    fn page_rust_snippet_runs() -> GymnasiumResult<()> {
        use gymnasium::envs::{CartPoleConfig, CartPoleEnv};

        let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(42))?;
        let _reset = env.reset()?;
        let step = env.step(CartPoleEnv::action(1)?)?;
        assert!(step.reward > 0.0 && !step.terminated);
        Ok(())
    }
}
