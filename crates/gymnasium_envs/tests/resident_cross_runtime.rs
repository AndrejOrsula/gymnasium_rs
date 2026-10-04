//! Cross-runtime agreement: the same resident kernels on CubeCL CPU and on WGPU.
//!
//! Both runtimes compile one kernel source, so the same seed and the same action stream must
//! produce the same trajectory. Seeding, autoreset and episode bookkeeping are integer arithmetic
//! and must agree exactly. Physics is f32 on both, but each backend lowers it through a different
//! compiler (LLVM on the host, the GPU driver's shader compiler) that may contract `a * b + c` into
//! a fused multiply-add and implement `sin`/`cos`/`sqrt` differently, so state values agree within
//! a small relative tolerance rather than bit for bit. Rasterized pixels are a step function of
//! that state: a last-ulp difference can move one edge pixel, so pixel observations may differ in
//! a bounded number of pixels and nowhere else. The horizon is short enough that such differences
//! cannot grow into a different termination, which the exact flag comparison would catch.
//!
//! Needs both `cubecl-cpu` and `cubecl-wgpu`, and a real WGPU adapter.
#![cfg(all(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

use cubecl::cpu::CpuRuntime;
use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType, GymnasiumResult};
use gymnasium_envs::{
    DeviceStep, ResidentAcrobot, ResidentCartPole, ResidentContinuousEnv, ResidentDiscreteEnv,
    ResidentFlappy, ResidentMountainCar, ResidentMountainCarContinuous, ResidentPendulum,
    ResidentPixelEnv, ResidentPointMass,
};

const LANES: usize = 37;
const STEPS: usize = 48;
const SEEDS: [u64; 3] = [3, 91, 2024];
/// Tolerance for f32 state values and rewards, relative to `max(1, |value|)`.
const TOLERANCE: f32 = 1e-4;
/// Most pixels one step's observation may differ in across all lanes: one edge pixel per lane.
const PIXEL_FLIPS_PER_STEP: usize = LANES;

fn lease<R: CubeClBackend>(bytes: &[u8], shape: Vec<usize>, dtype: DeviceDType) -> CubeClBuffer<R> {
    let device = R::Device::default();
    let client = R::client(&device);
    // SAFETY: the handle is allocated by the default client of `R` and `shape`/`dtype` describe
    // exactly its contiguous bytes.
    unsafe {
        CubeClBuffer::<R>::try_from_handle(client.create_from_slice(bytes), shape, dtype, device)
    }
    .expect("cross-runtime action lease")
}

fn read_f32<R: CubeClBackend>(lease: GymnasiumResult<CubeClBuffer<R>>) -> Vec<f32> {
    let lease = lease.expect("resident f32 lease");
    let client = R::client(lease.device());
    f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

fn read_u32<R: CubeClBackend>(lease: GymnasiumResult<CubeClBuffer<R>>) -> Vec<u32> {
    let lease = lease.expect("resident u32 lease");
    let client = R::client(lease.device());
    u32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

/// One trajectory read back to the host: the packed state before the first step and after every
/// step, plus everything each step publishes.
#[derive(Default)]
struct Trajectory {
    /// Packed state observation (`obs_packed_buffer`), `STEPS + 1` samples; empty for Flappy,
    /// whose only observation is its pixels.
    states: Vec<Vec<f32>>,
    /// The step's observation lease: pixels for pixel families, state for continuous ones.
    observations: Vec<Vec<f32>>,
    rewards: Vec<Vec<f32>>,
    terminated: Vec<Vec<u32>>,
    truncated: Vec<Vec<u32>>,
    first: Vec<Vec<u32>>,
}

impl Trajectory {
    fn record<R: CubeClBackend>(&mut self, step: &DeviceStep<R>) {
        self.observations.push(read_f32(step.observation_buffer()));
        self.rewards.push(read_f32(step.reward_buffer()));
        self.terminated.push(read_u32(step.terminated_buffer()));
        self.truncated.push(read_u32(step.truncated_buffer()));
        self.first.push(read_u32(step.first_buffer()));
    }
}

/// A deterministic action stream that mixes lanes and steps.
fn discrete_actions(step: usize, n_actions: usize) -> Vec<u32> {
    (0..LANES)
        .map(|lane| ((step * 7 + lane * 3) % n_actions) as u32)
        .collect()
}

fn continuous_actions(step: usize, low: &[f32], high: &[f32]) -> Vec<f32> {
    (0..LANES)
        .flat_map(|lane| {
            low.iter()
                .zip(high)
                .enumerate()
                .map(move |(dim, (&lo, &hi))| {
                    let fraction = ((step * 7 + lane * 3 + dim * 5) % 11) as f32 / 10.0;
                    lo + (hi - lo) * fraction
                })
        })
        .collect()
}

/// The worst deviation of `cpu` from `wgpu`, scaled by `max(1, |wgpu|)`.
fn worst_relative(label: &str, cpu: &[f32], wgpu: &[f32]) -> f32 {
    assert_eq!(cpu.len(), wgpu.len(), "{label}: length");
    cpu.iter().zip(wgpu).fold(0.0_f32, |worst, (&a, &b)| {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite value");
        worst.max((a - b).abs() / b.abs().max(1.0))
    })
}

fn pixel_flips(label: &str, cpu: &[f32], wgpu: &[f32]) -> usize {
    assert_eq!(cpu.len(), wgpu.len(), "{label}: length");
    cpu.iter()
        .zip(wgpu)
        .filter(|&(&a, &b)| (a - b).abs() > TOLERANCE)
        .count()
}

/// Compare two trajectories: flags exactly, state and rewards within [`TOLERANCE`], pixel
/// observations within [`PIXEL_FLIPS_PER_STEP`].
fn compare(label: &str, pixels: bool, cpu: &Trajectory, wgpu: &Trajectory) {
    assert_eq!(cpu.observations.len(), STEPS, "{label}: recorded steps");
    let mut worst = 0.0_f32;
    let mut flips = 0;
    for step in 0..STEPS {
        let at = |what: &str| format!("{label} step {step} {what}");
        assert_eq!(
            cpu.terminated[step],
            wgpu.terminated[step],
            "{}",
            at("terminated")
        );
        assert_eq!(
            cpu.truncated[step],
            wgpu.truncated[step],
            "{}",
            at("truncated")
        );
        assert_eq!(cpu.first[step], wgpu.first[step], "{}", at("first"));
        worst = worst.max(worst_relative(
            &at("reward"),
            &cpu.rewards[step],
            &wgpu.rewards[step],
        ));
        let (c, w) = (&cpu.observations[step], &wgpu.observations[step]);
        if pixels {
            let step_flips = pixel_flips(&at("pixels"), c, w);
            assert!(
                step_flips <= PIXEL_FLIPS_PER_STEP,
                "{}: {step_flips} pixels differ",
                at("pixels")
            );
            flips += step_flips;
        } else {
            worst = worst.max(worst_relative(&at("observation"), c, w));
        }
    }
    assert_eq!(
        cpu.states.len(),
        wgpu.states.len(),
        "{label}: state samples"
    );
    for (index, (c, w)) in cpu.states.iter().zip(&wgpu.states).enumerate() {
        worst = worst.max(worst_relative(&format!("{label} state {index}"), c, w));
    }
    let ends: u32 = cpu.terminated.iter().chain(&cpu.truncated).flatten().sum();
    println!(
        "{label}: worst relative deviation {worst:e}, {flips} pixel flips, {ends} episode ends \
         over {STEPS} steps x {LANES} lanes"
    );
    assert!(
        worst <= TOLERANCE,
        "{label}: worst relative deviation {worst:e} exceeds {TOLERANCE:e}"
    );
}

fn flappy_trajectory<R: CubeClBackend>(seed: u64) -> Trajectory {
    let mut env = ResidentFlappy::<R>::new(LANES, seed);
    env.reset_env();
    let mut trajectory = Trajectory::default();
    for step in 0..STEPS {
        let actions = discrete_actions(step, <ResidentFlappy<R> as ResidentPixelEnv<R>>::N_ACTIONS);
        let action = lease::<R>(u32::as_bytes(&actions), vec![LANES], DeviceDType::U32);
        trajectory.record(&env.step_device(action).expect("checked Flappy step"));
    }
    trajectory
}

fn cart_pole_trajectory<R: CubeClBackend>(seed: u64) -> Trajectory {
    let mut env = ResidentCartPole::<R>::new(LANES, seed);
    <ResidentCartPole<R> as ResidentDiscreteEnv<R>>::try_reset_device(&mut env)
        .expect("CartPole reset");
    let mut trajectory = Trajectory::default();
    trajectory.states.push(read_f32(env.obs_packed_buffer()));
    for step in 0..STEPS {
        let actions = discrete_actions(
            step,
            <ResidentCartPole<R> as ResidentDiscreteEnv<R>>::N_ACTIONS,
        );
        let action = lease::<R>(u32::as_bytes(&actions), vec![LANES], DeviceDType::U32);
        let device_step =
            <ResidentCartPole<R> as ResidentPixelEnv<R>>::step_device(&mut env, action)
                .expect("checked CartPole step");
        trajectory.record(&device_step);
        trajectory.states.push(read_f32(env.obs_packed_buffer()));
    }
    trajectory
}

fn continuous_trajectory<R: CubeClBackend, E: ResidentContinuousEnv<R>>(seed: u64) -> Trajectory {
    let mut env = E::new(LANES, seed);
    env.reset();
    let mut trajectory = Trajectory::default();
    trajectory.states.push(read_f32(env.obs_packed_buffer()));
    for step in 0..STEPS {
        let actions = continuous_actions(step, E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM);
        let action = lease::<R>(
            f32::as_bytes(&actions),
            vec![LANES, E::ACT_DIM],
            DeviceDType::F32,
        );
        trajectory.record(&env.step_device(action).expect("checked continuous step"));
        trajectory.states.push(read_f32(env.obs_packed_buffer()));
    }
    trajectory
}

fn discrete_trajectory<R: CubeClBackend, E: ResidentDiscreteEnv<R>>(seed: u64) -> Trajectory {
    let mut env = E::new(LANES, seed);
    env.try_reset_device().expect("discrete reset");
    let mut trajectory = Trajectory::default();
    trajectory.states.push(read_f32(env.obs_packed_buffer()));
    for step in 0..STEPS {
        let actions = discrete_actions(step, E::N_ACTIONS);
        let action = lease::<R>(u32::as_bytes(&actions), vec![LANES], DeviceDType::U32);
        trajectory.record(&env.step_device(action).expect("checked discrete step"));
        trajectory.states.push(read_f32(env.obs_packed_buffer()));
    }
    trajectory
}

#[test]
fn mountain_car_trajectory_agrees_across_runtimes() {
    for seed in SEEDS {
        compare(
            &format!("MountainCar seed {seed}"),
            false,
            &discrete_trajectory::<CpuRuntime, ResidentMountainCar<CpuRuntime>>(seed),
            &discrete_trajectory::<WgpuRuntime, ResidentMountainCar<WgpuRuntime>>(seed),
        );
    }
}

#[test]
fn acrobot_trajectory_agrees_across_runtimes() {
    for seed in SEEDS {
        compare(
            &format!("Acrobot seed {seed}"),
            false,
            &discrete_trajectory::<CpuRuntime, ResidentAcrobot<CpuRuntime>>(seed),
            &discrete_trajectory::<WgpuRuntime, ResidentAcrobot<WgpuRuntime>>(seed),
        );
    }
}

#[test]
fn cart_pole_trajectory_agrees_across_runtimes() {
    for seed in SEEDS {
        compare(
            &format!("CartPole seed {seed}"),
            true,
            &cart_pole_trajectory::<CpuRuntime>(seed),
            &cart_pole_trajectory::<WgpuRuntime>(seed),
        );
    }
}

#[test]
fn flappy_trajectory_agrees_across_runtimes() {
    for seed in SEEDS {
        compare(
            &format!("Flappy seed {seed}"),
            true,
            &flappy_trajectory::<CpuRuntime>(seed),
            &flappy_trajectory::<WgpuRuntime>(seed),
        );
    }
}

#[test]
fn pendulum_trajectory_agrees_across_runtimes() {
    for seed in SEEDS {
        compare(
            &format!("Pendulum seed {seed}"),
            false,
            &continuous_trajectory::<CpuRuntime, ResidentPendulum<CpuRuntime>>(seed),
            &continuous_trajectory::<WgpuRuntime, ResidentPendulum<WgpuRuntime>>(seed),
        );
    }
}

#[test]
fn mountain_car_continuous_trajectory_agrees_across_runtimes() {
    for seed in SEEDS {
        compare(
            &format!("MountainCarContinuous seed {seed}"),
            false,
            &continuous_trajectory::<CpuRuntime, ResidentMountainCarContinuous<CpuRuntime>>(seed),
            &continuous_trajectory::<WgpuRuntime, ResidentMountainCarContinuous<WgpuRuntime>>(seed),
        );
    }
}

#[test]
fn point_mass_trajectory_agrees_across_runtimes() {
    for seed in SEEDS {
        compare(
            &format!("PointMass seed {seed}"),
            false,
            &continuous_trajectory::<CpuRuntime, ResidentPointMass<CpuRuntime>>(seed),
            &continuous_trajectory::<WgpuRuntime, ResidentPointMass<WgpuRuntime>>(seed),
        );
    }
}
