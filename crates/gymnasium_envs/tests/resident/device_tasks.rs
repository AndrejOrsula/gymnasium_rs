//! Each resident device-task row follows its host twin lane by lane: the reset launch draws the
//! host `spawn` of the shared resident key, and every step matches the host `advance` (and the
//! host's next-step autoreset) to `f32` rounding.

use gymnasium_core::EnvParams;
use gymnasium_envs::classic_control::resident::{ResidentContinuousEnv, ResidentPixelEnv};
use gymnasium_envs::device_tasks::{
    CellGarden, DeviceTask, EchoLocate, FluidHerding, HiddenLander, MazeBeacon, MazeKeys,
    MazeRecall, PatternSculpting, Shepherd, TERMINAL, Wildfire, resident_key,
};
use gymnasium_envs::{
    ResidentCellGarden, ResidentEchoLocate, ResidentFluidHerding, ResidentHiddenLander,
    ResidentMazeBeacon, ResidentMazeKeys, ResidentMazeRecall, ResidentPatternSculpting,
    ResidentShepherd, ResidentWildfire,
};

type Rt = super::Rt;

const LANES: usize = 6;
/// A seed below 2^32 folds to itself.
const SEED: u32 = 11;
const STEPS: usize = 8;

/// The host twins of every lane, tracking the next-step autoreset.
struct Host<T: DeviceTask> {
    rows: Vec<Vec<f32>>,
    episodes: Vec<u32>,
    params: Vec<f32>,
    task: std::marker::PhantomData<T>,
}

impl<T: DeviceTask> Host<T> {
    fn new() -> Self {
        let mut host = Self {
            rows: vec![vec![0.0; T::STATE_DIM]; LANES],
            episodes: vec![0; LANES],
            params: T::Params::defaults().to_f32_values(),
            task: std::marker::PhantomData,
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
    fn step(&mut self, actions: &[f32], width: usize, steps: &mut [u64]) {
        for lane in 0..LANES {
            let ended = self.rows[lane][TERMINAL] > 0.5 || steps[lane] >= T::MAX_EPISODE_STEPS;
            if ended {
                self.respawn(lane);
                steps[lane] = 0;
                continue;
            }
            let state = self.rows[lane].clone();
            let mut next = state.clone();
            T::advance(
                &self.params,
                &state,
                &actions[lane * width..(lane + 1) * width],
                &mut next,
            );
            self.rows[lane] = next;
            steps[lane] += 1;
        }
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
        #[test]
        fn $test() {
            let mut env = $resident::<Rt>::try_new(LANES, u64::from(SEED)).expect("resident row");
            env.try_reset_device().expect("reset");
            let mut host = Host::<$task>::new();
            assert_close(
                &env.lane_states().expect("states"),
                &host.rows,
                $tolerance,
                "spawn",
            );
            let mut counter = 5;
            let mut steps = vec![0; LANES];
            for step in 0..STEPS {
                let actions: Vec<f32> = (0..LANES * $width).map(|_| signed(&mut counter)).collect();
                <$resident<Rt> as ResidentContinuousEnv<Rt>>::step_host_actions(&mut env, &actions)
                    .expect("step");
                host.step(&actions, $width, &mut steps);
                assert_close(
                    &env.lane_states().expect("states"),
                    &host.rows,
                    $tolerance,
                    &format!("step {step}"),
                );
            }
        }
    };
}

macro_rules! discrete_parity {
    ($test:ident, $resident:ident, $task:ty, $n:expr, $tolerance:expr) => {
        #[test]
        fn $test() {
            let mut env = $resident::<Rt>::try_new(LANES, u64::from(SEED)).expect("resident row");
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
                <$resident<Rt> as ResidentPixelEnv<Rt>>::step_host_actions(&mut env, &choices)
                    .expect("step");
                let actions: Vec<f32> = choices.iter().map(|c| *c as f32).collect();
                host.step(&actions, 1, &mut steps);
                assert_close(
                    &env.lane_states().expect("states"),
                    &host.rows,
                    $tolerance,
                    &format!("step {step}"),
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
