use std::{hint::black_box, time::Instant};

use gymnasium_core::{space::SpaceSampleUniform, Env};
use gymnasium_envs::{CartPoleConfig, CartPoleEnv, MountainCarConfig, MountainCarEnv};
use rand::SeedableRng;

const DEFAULT_STEPS: u64 = 10_000;

fn main() {
    let steps = std::env::var("GYMNASIUM_BENCH_STEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_STEPS);

    bench_cart_pole(steps);
    bench_mountain_car(steps);
}

fn bench_cart_pole(steps: u64) {
    let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(0)).unwrap();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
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
    let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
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
