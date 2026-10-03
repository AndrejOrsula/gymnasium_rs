//! Browser bridge for the `gymnasium_rs` demo site.
//!
//! [`Swarm`] owns a host batch of independent environments of one catalog row, built through
//! [`NativeEnvCatalog::make_batch`](gymnasium::envs::NativeEnvCatalog::make_batch). Each step it
//! chooses actions from a [`Policy`], steps every lane in one batch call, auto-resets finished
//! lanes at termination or the registered episode limit, and keeps small episode statistics for
//! the page. Each lane steps exactly as its scalar environment would. Frames come from each
//! lane's scene, drawn with the parameters the lane simulates.
//!
//! The site only needs a handful of numbers per frame, so the JavaScript surface
//! ([`WebSwarm`]) exchanges flat `f32` buffers rather than structured values.
//! Scene packing is documented on [`pack_scene`]. Nothing here is public API of
//! any `gymnasium_rs` crate.
//!
//! Modules: `swarm` holds the batch, its catalog and its policies; `lane` one lane's seed,
//! action stream and statistics; `params` the parameter-value rules; `wire` the packed-scene and
//! schema-JSON encodings; `rng` the seeded generator; `bindings` the wasm-bindgen surface.

pub mod controller;

mod bindings;
mod lane;
mod params;
mod rng;
mod swarm;
mod wire;

pub use bindings::{WebSwarm, environment_ids, start};
pub use swarm::{ENVIRONMENTS, MAX_LANES, Policy, Swarm, SweepAxis, Transition};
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
