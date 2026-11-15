//! Each resident device-task row follows its host twin lane by lane: the reset launch draws the
//! host `spawn` of the shared resident key, and every step matches the host `advance` (and the
//! host's next-step autoreset) to `f32` rounding — state rows, rewards, both end flags and the
//! observation. A free-falling lander crashes within the run, so the classify split and the
//! autoreset launch (with the next episode's key) run too, and one lane carries its own
//! parameters.

use cubecl::prelude::*;
use cubecl_runtime::runtime::Runtime as _;
use gymnasium_core::{CubeClBuffer, EnvParams};
use gymnasium_envs::classic_control::resident::DeviceStep;
use gymnasium_envs::classic_control::resident::{ResidentContinuousEnv, ResidentPixelEnv};
use gymnasium_envs::device_tasks::{
    CellGarden, DeviceTask, EchoLocate, FluidHerding, HiddenLander, MazeBeacon, MazeKeys,
    MazeRecall, PatternSculpting, Shepherd, TERMINAL, Wildfire, resident_key,
};
use gymnasium_envs::{
    HiddenLanderParams, ResidentCellGarden, ResidentEchoLocate, ResidentFluidHerding,
    ResidentHiddenLander, ResidentMazeBeacon, ResidentMazeKeys, ResidentMazeRecall,
    ResidentPatternSculpting, ResidentShepherd, ResidentWildfire,
};
use std::marker::PhantomData;

type Runtime = super::Runtime;

const LANES: usize = 6;
/// A seed below 2^32 folds to itself.
const SEED: u32 = 11;
const STEPS: usize = 8;
/// Long enough for a free-falling lander (from 12 under gravity of at most 3) to crash.
const FALL_STEPS: usize = 140;

/// One lane's host transition: reward, terminated, truncated.
struct Transition {
    reward: f32,
    terminated: bool,
    truncated: bool,
}

fn read_f32(lease: CubeClBuffer<Runtime>) -> Vec<f32> {
    let client = Runtime::client(lease.device());
    f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

fn read_u32(lease: CubeClBuffer<Runtime>) -> Vec<u32> {
    let client = Runtime::client(lease.device());
    u32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

/// The host twins of every lane, tracking the next-step autoreset.
struct Host<T: DeviceTask> {
    rows: Vec<Vec<f32>>,
    episodes: Vec<u32>,
    params: Vec<Vec<f32>>,
    task: PhantomData<T>,
}

impl<T: DeviceTask> Host<T> {
    fn new() -> Self {
        let mut host = Self {
            rows: vec![vec![0.0; T::STATE_DIM]; LANES],
            episodes: vec![0; LANES],
            params: vec![T::Params::defaults().to_f32_values(); LANES],
            task: PhantomData,
        };
        for lane in 0..LANES {
            host.respawn(lane);
        }
        host
    }

    fn respawn(&mut self, lane: usize) {
        let key = resident_key(SEED, lane as u32, self.episodes[lane]);
        T::spawn(key, &mut self.rows[lane]);
        self.episodes[lane] += 1;
    }

    /// One step of every lane under `actions` (`width` values per lane).
    fn step(&mut self, actions: &[f32], width: usize, steps: &mut [u64]) -> Vec<Transition> {
        let mut transitions = Vec::with_capacity(LANES);
        for lane in 0..LANES {
            let ended = self.rows[lane][TERMINAL] > 0.5 || steps[lane] >= T::MAX_EPISODE_STEPS;
            if ended {
                self.respawn(lane);
                steps[lane] = 0;
                transitions.push(Transition {
                    reward: 0.0,
                    terminated: false,
                    truncated: false,
                });
                continue;
            }
            let state = self.rows[lane].clone();
            let mut next = state.clone();
            let reward = T::advance(
                &self.params[lane],
                &state,
                &actions[lane * width..(lane + 1) * width],
                &mut next,
            );
            steps[lane] += 1;
            let terminated = next[TERMINAL] > 0.5;
            // The time limit truncates at the cap even on a terminal step.
            let truncated = steps[lane] >= T::MAX_EPISODE_STEPS;
            self.rows[lane] = next;
            transitions.push(Transition {
                reward,
                terminated,
                truncated,
            });
        }
        transitions
    }

    /// The host observation of every lane, laid end to end.
    fn observations(&self) -> Vec<f32> {
        let mut out = vec![0.0; LANES * T::OBSERVATION_LEN];
        for (lane, row) in self.rows.iter().enumerate() {
            T::observe(
                row,
                &mut out[lane * T::OBSERVATION_LEN..(lane + 1) * T::OBSERVATION_LEN],
            );
        }
        out
    }
}

/// The device step's rewards, flags and observation against the host's.
fn assert_step(
    step: &DeviceStep<Runtime>,
    host: &[Transition],
    observations: &[f32],
    tolerance: f32,
    context: &str,
) {
    let rewards = read_f32(step.reward_buffer().expect("reward lease"));
    let terminated = read_u32(step.terminated_buffer().expect("terminated lease"));
    let truncated = read_u32(step.truncated_buffer().expect("truncated lease"));
    for (
        lane,
        Transition {
            reward,
            terminated: ended,
            truncated: cut,
        },
    ) in host.iter().enumerate()
    {
        assert!(
            (rewards[lane] - reward).abs() <= tolerance * (1.0 + reward.abs()),
            "{context} lane {lane}: device reward {} vs host {reward}",
            rewards[lane]
        );
        assert_eq!(
            terminated[lane] == 1,
            *ended,
            "{context} lane {lane}: terminated"
        );
        assert_eq!(
            truncated[lane] == 1,
            *cut,
            "{context} lane {lane}: truncated"
        );
    }
    let device = read_f32(step.observation_buffer().expect("observation lease"));
    assert_eq!(
        device.len(),
        observations.len(),
        "{context}: observation length"
    );
    for (index, (a, b)) in device.iter().zip(observations).enumerate() {
        assert!(
            (a - b).abs() <= 1e-3,
            "{context} observation value {index}: device {a} vs host {b}"
        );
    }
}

fn assert_close(device: &[Vec<f32>], host: &[Vec<f32>], tolerance: f32, context: &str) {
    for (lane, (d, h)) in device.iter().zip(host).enumerate() {
        assert_eq!(d.len(), h.len(), "{context} lane {lane}: row width");
        for (slot, (a, b)) in d.iter().zip(h).enumerate() {
            assert!(
                (a - b).abs() <= tolerance * (1.0 + b.abs()),
                "{context} lane {lane} slot {slot}: device {a} vs host {b}"
            );
        }
    }
}

/// A deterministic action value in `[-1, 1]`.
fn signed(counter: &mut u64) -> f32 {
    *counter = counter
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    ((*counter >> 40) % 2_001) as f32 / 1_000.0 - 1.0
}

macro_rules! continuous_parity {
    ($test:ident, $resident:ident, $task:ty, $width:expr, $tolerance:expr) => {
        continuous_parity!(
            $test,
            $resident,
            $task,
            $width,
            $tolerance,
            STEPS,
            |_k, value| value
        );
    };
    (
        $test:ident,
        $resident:ident,
        $task:ty,
        $width:expr,
        $tolerance:expr,
        $steps:expr,
        $shape:expr
    ) => {
        #[test]
        fn $test() {
            let mut env =
                $resident::<Runtime>::try_new(LANES, u64::from(SEED)).expect("resident row");
            env.try_reset_device().expect("reset");
            let mut host = Host::<$task>::new();
            assert_close(
                &env.lane_states().expect("states"),
                &host.rows,
                $tolerance,
                "spawn",
            );
            let shape: fn(usize, f32) -> f32 = $shape;
            let mut counter = 5;
            let mut steps = vec![0; LANES];
            for step in 0..$steps {
                let actions: Vec<f32> = (0..LANES * $width)
                    .map(|index| shape(index % $width, signed(&mut counter)))
                    .collect();
                let device =
                    <$resident<Runtime> as ResidentContinuousEnv<Runtime>>::step_host_actions(
                        &mut env, &actions,
                    )
                    .expect("step");
                let transitions = host.step(&actions, $width, &mut steps);
                let context = format!("step {step}");
                assert_close(
                    &env.lane_states().expect("states"),
                    &host.rows,
                    $tolerance,
                    &context,
                );
                assert_step(
                    &device,
                    &transitions,
                    &host.observations(),
                    $tolerance,
                    &context,
                );
            }
        }
    };
}

macro_rules! discrete_parity {
    ($test:ident, $resident:ident, $task:ty, $n:expr, $tolerance:expr) => {
        #[test]
        fn $test() {
            let mut env =
                $resident::<Runtime>::try_new(LANES, u64::from(SEED)).expect("resident row");
            env.try_reset_device().expect("reset");
            let mut host = Host::<$task>::new();
            assert_close(
                &env.lane_states().expect("states"),
                &host.rows,
                $tolerance,
                "spawn",
            );
            let mut counter = 9;
            let mut steps = vec![0; LANES];
            for step in 0..STEPS {
                let choices: Vec<u32> = (0..LANES)
                    .map(|_| ((signed(&mut counter) + 1.0) * 0.5 * ($n as f32 - 0.01)) as u32)
                    .collect();
                let device = <$resident<Runtime> as ResidentPixelEnv<Runtime>>::step_host_actions(
                    &mut env, &choices,
                )
                .expect("step");
                let actions: Vec<f32> = choices.iter().map(|c| *c as f32).collect();
                let transitions = host.step(&actions, 1, &mut steps);
                let context = format!("step {step}");
                assert_close(
                    &env.lane_states().expect("states"),
                    &host.rows,
                    $tolerance,
                    &context,
                );
                assert_step(
                    &device,
                    &transitions,
                    &host.observations(),
                    $tolerance,
                    &context,
                );
            }
        }
    };
}

discrete_parity!(
    maze_beacon_follows_its_host_twin,
    ResidentMazeBeacon,
    MazeBeacon,
    3,
    1e-4
);
discrete_parity!(
    maze_keys_follows_its_host_twin,
    ResidentMazeKeys,
    MazeKeys,
    3,
    1e-4
);
discrete_parity!(
    maze_recall_follows_its_host_twin,
    ResidentMazeRecall,
    MazeRecall,
    3,
    1e-4
);
discrete_parity!(
    wildfire_follows_its_host_twin,
    ResidentWildfire,
    Wildfire,
    5,
    1e-5
);
discrete_parity!(
    cell_garden_follows_its_host_twin,
    ResidentCellGarden,
    CellGarden,
    6,
    1e-6
);
continuous_parity!(
    fluid_herding_follows_its_host_twin,
    ResidentFluidHerding,
    FluidHerding,
    4,
    1e-3
);
continuous_parity!(
    pattern_sculpting_follows_its_host_twin,
    ResidentPatternSculpting,
    PatternSculpting,
    3,
    1e-3
);
continuous_parity!(
    echo_locate_follows_its_host_twin,
    ResidentEchoLocate,
    EchoLocate,
    3,
    1e-3
);
continuous_parity!(
    shepherd_follows_its_host_twin,
    ResidentShepherd,
    Shepherd,
    2,
    1e-4
);
continuous_parity!(
    hidden_lander_follows_its_host_twin,
    ResidentHiddenLander,
    HiddenLander,
    2,
    1e-4
);

// Engine off: every lane falls, crashes (terminated, reward -1) and is respawned on the next
// step with its second episode's key.
continuous_parity!(
    a_falling_hidden_lander_crashes_and_autoresets_like_its_host_twin,
    ResidentHiddenLander,
    HiddenLander,
    2,
    1e-4,
    FALL_STEPS,
    |k, value| if k == 0 { -1.0 } else { value }
);

/// A lane with its own parameters (heavier gravity, no fuel cost) follows the host stepped with
/// the same values.
#[test]
fn hidden_lander_lane_parameters_follow_their_host_twin() {
    let mut env = ResidentHiddenLander::<Runtime>::try_new(LANES, u64::from(SEED)).expect("lander");
    let heavy = HiddenLanderParams {
        gravity_low: 3.5,
        gravity_high: 4.0,
        fuel_cost: 0.0,
        ..HiddenLanderParams::default()
    };
    env.set_lane_params(2, heavy).expect("lane params");
    env.try_reset_device().expect("reset");
    let mut host = Host::<HiddenLander>::new();
    host.params[2] = heavy.to_f32_values();
    let mut steps = vec![0; LANES];
    for step in 0..FALL_STEPS {
        let actions: Vec<f32> = (0..LANES).flat_map(|_| [0.2, 0.0]).collect();
        let device =
            <ResidentHiddenLander<Runtime> as ResidentContinuousEnv<Runtime>>::step_host_actions(
                &mut env, &actions,
            )
            .expect("step");
        let transitions = host.step(&actions, 2, &mut steps);
        let context = format!("step {step}");
        assert_close(
            &env.lane_states().expect("states"),
            &host.rows,
            1e-4,
            &context,
        );
        assert_step(&device, &transitions, &host.observations(), 1e-4, &context);
    }
}
