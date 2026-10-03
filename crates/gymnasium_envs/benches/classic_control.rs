use std::{hint::black_box, time::Instant};

use gymnasium_core::{Env, VectorAutoResetMode, space::SpaceSampleUniform};
use gymnasium_envs::{
    CartPoleConfig, CartPoleEnv, MountainCarConfig, MountainCarEnv, NativeEnvCatalog,
    NativeVectorEnvConfig,
};
use rand::{RngExt, SeedableRng};

const DEFAULT_STEPS: u64 = 10_000;
/// Lanes of the host batch case; its step count is the same total of lane-steps.
const BATCH_LANES: usize = 1_024;

fn main() {
    let steps = std::env::var("GYMNASIUM_BENCH_STEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_STEPS);

    bench_cart_pole(steps);
    bench_mountain_car(steps);
    bench_cart_pole_batch(steps);
}

fn bench_cart_pole(steps: u64) {
    let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(0)).unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    env.reset().unwrap();

    let started_at = Instant::now();
    let mut reward_sum = 0.0_f32;
    for _ in 0..steps {
        let action = env.action_space().sample(&mut rng).unwrap();
        let step = env.step(action).unwrap();
        reward_sum += step.reward;
        if step.terminated || step.truncated {
            env.reset().unwrap();
        }
    }
    let elapsed = started_at.elapsed();
    env.close().unwrap();

    println!(
        "cart_pole steps={steps} elapsed_ns={} reward_sum={}",
        elapsed.as_nanos(),
        black_box(reward_sum),
    );
}

fn bench_mountain_car(steps: u64) {
    let mut env = MountainCarEnv::new(MountainCarConfig::default().with_seed(0)).unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    env.reset().unwrap();

    let started_at = Instant::now();
    let mut reward_sum = 0.0_f32;
    for _ in 0..steps {
        let action = env.action_space().sample(&mut rng).unwrap();
        let step = env.step(action).unwrap();
        reward_sum += step.reward;
        if step.terminated || step.truncated {
            env.reset().unwrap();
        }
    }
    let elapsed = started_at.elapsed();
    env.close().unwrap();

    println!(
        "mountain_car steps={steps} elapsed_ns={} reward_sum={}",
        elapsed.as_nanos(),
        black_box(reward_sum),
    );
}

/// CartPole lanes stepped together through the host batch door, pre-sampled actions included.
fn bench_cart_pole_batch(steps: u64) {
    let catalog = NativeEnvCatalog::new().unwrap();
    let mut batch = catalog
        .make_batch(
            NativeVectorEnvConfig::new("rs/classic_control/cart_pole", BATCH_LANES)
                .with_seed(0)
                .with_auto_reset_mode(VectorAutoResetMode::SameStep),
        )
        .unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    batch.reset().unwrap();
    let rounds = steps.div_ceil(BATCH_LANES as u64);
    let actions: Vec<Vec<usize>> = (0..rounds.min(64))
        .map(|_| (0..BATCH_LANES).map(|_| rng.random_range(0..2)).collect())
        .collect();

    let started_at = Instant::now();
    let mut reward_sum = 0.0_f32;
    for round in 0..rounds {
        batch
            .step_discrete(&actions[(round % actions.len() as u64) as usize])
            .unwrap();
        reward_sum += batch.rewards().iter().sum::<f32>();
    }
    let elapsed = started_at.elapsed();

    println!(
        "cart_pole_batch lanes={BATCH_LANES} steps={} elapsed_ns={} reward_sum={}",
        rounds * BATCH_LANES as u64,
        elapsed.as_nanos(),
        black_box(reward_sum),
    );
}
