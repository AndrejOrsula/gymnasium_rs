//! Deterministic Taxi on the canonical 5×5 map.
//!
//! Observations are the explicit f32 vector `[row, column, passenger, destination]`; unlike
//! Gymnasium's packed integer this is a native encoding. Passenger `4` means aboard. Rainy
//! movement and fickle passengers are intentionally absent.

use std::time::Duration;
use std::{any, array};

use classic_control::contract::ClassicState;
use classic_control::lanes::{LaneDynamics, LaneStep};
use classic_control::{DiscreteAction, Observation, impl_classic_config, lanes};
use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamSchema, ParameterizedEnv, Registry, RenderMode, RenderOutput, ResetOptions, ResetReturn,
    Scene, StepReturn,
};
use rand::rngs::StdRng;

use crate::classic_control;
use crate::classic_control::RenderSize;

/// Stable registry ID for the native Taxi environment.
pub const TAXI_ID: &str = "rs/toy_text/taxi";
/// Maximum number of actions in a Taxi episode.
pub const TAXI_MAX_EPISODE_STEPS: u64 = 200;

const LOCATIONS: [(usize, usize); 4] = [(0, 0), (0, 4), (4, 0), (4, 3)];
const LOCATION_NAMES: [&str; 4] = ["Red", "Green", "Yellow", "Blue"];

/// Reward configuration. All fields can change between steps; the EnvSpec publishes the reward
/// range of the default parameters, which a parameter replacement does not update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaxiParams {
    /// Reward for a legal action that does not deliver the passenger.
    pub step_reward: f64,
    /// Reward for an illegal pickup or drop-off.
    pub illegal_reward: f64,
    /// Reward for delivering the passenger to the destination.
    pub success_reward: f64,
}

const TAXI_FIELDS: &[ParamField] = &[
    ParamField::new("step_reward", ParamKind::F64, -1.0, (-10.0, 0.0))
        .with_default_range(-2.0, -0.5)
        .with_doc("reward for each ordinary action"),
    ParamField::new("illegal_reward", ParamKind::F64, -10.0, (-100.0, 0.0))
        .with_default_range(-20.0, -5.0)
        .with_doc("reward for an illegal pickup or drop-off"),
    ParamField::new("success_reward", ParamKind::F64, 20.0, (0.0, 100.0))
        .with_default_range(10.0, 40.0)
        .with_doc("reward for delivering the passenger"),
];

/// Parameter schema and bounds for Taxi rewards.
pub const TAXI_PARAM_SCHEMA: ParamSchema = ParamSchema::new(TAXI_FIELDS);

impl Default for TaxiParams {
    fn default() -> Self {
        Self {
            step_reward: -1.0,
            illegal_reward: -10.0,
            success_reward: 20.0,
        }
    }
}

impl EnvParams for TaxiParams {
    fn schema() -> ParamSchema {
        TAXI_PARAM_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.step_reward, self.illegal_reward, self.success_reward]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            step_reward: values[0],
            illegal_reward: values[1],
            success_reward: values[2],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        Ok(())
    }
}

/// Taxi's row, column, passenger location (`4` is aboard), and destination location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaxiState {
    /// Taxi row in the inclusive range `0..=4`.
    pub row: usize,
    /// Taxi column in the inclusive range `0..=4`.
    pub col: usize,
    /// Passenger location `0..=3`, or `4` when the passenger is aboard.
    pub passenger: usize,
    /// Destination location index in `0..=3`.
    pub destination: usize,
}

impl TaxiState {
    /// Creates a Taxi state from row, column, passenger, and destination indices.
    #[must_use]
    pub const fn new(row: usize, col: usize, passenger: usize, destination: usize) -> Self {
        Self {
            row,
            col,
            passenger,
            destination,
        }
    }

    /// Encodes the public `[row, col, passenger, destination]` observation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// rank-1 shape, which always equals the value count, so this does not fail in
    /// practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        classic_control::observation([
            self.row as f64,
            self.col as f64,
            self.passenger as f64,
            self.destination as f64,
        ])
    }
}

impl ClassicState for TaxiState {
    type Params = TaxiParams;
    const ENV_NAME: &'static str = "Taxi";
    const FIELD_NAMES: &'static [&'static str] = &["row", "col", "passenger", "destination"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [row, col, passenger, destination] = values else {
            return None;
        };
        // Test finite, integral and bounded values before narrowing to usize.
        let row = exact_index(*row, 4)?;
        let col = exact_index(*col, 4)?;
        let passenger = exact_index(*passenger, 4)?;
        let destination = exact_index(*destination, 3)?;
        Some(Self::new(row, col, passenger, destination))
    }

    fn validate(&self, _params: &TaxiParams) -> GymnasiumResult<()> {
        if self.row <= 4 && self.col <= 4 && self.passenger <= 4 && self.destination <= 3 {
            Ok(())
        } else {
            Err(GymnasiumError::ValueError(
                "Taxi initial_state fields must be within row/col 0..=4, passenger 0..=4, destination 0..=3".to_string(),
            ))
        }
    }
}

fn exact_index(value: f64, max: usize) -> Option<usize> {
    if !value.is_finite() || value.fract() != 0.0 || value < 0.0 || value > max as f64 {
        return None;
    }
    Some(value as usize)
}

/// Construction settings for the Taxi environment.
#[derive(Clone, Debug, Default)]
pub struct TaxiConfig {
    /// Optional seed for Taxi state sampling.
    pub seed: Option<u64>,
    /// Output mode used by `render`.
    pub render_mode: RenderMode,
    /// Optional state used on reset instead of sampling.
    pub initial_state: Option<TaxiState>,
    /// Reward values used for transitions.
    pub params: TaxiParams,
}

impl TaxiConfig {
    /// Replaces the reward configuration.
    #[must_use]
    pub fn with_params(mut self, params: TaxiParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(TaxiConfig, TaxiState, TaxiParams);

/// Native implementation of the deterministic Taxi task.
#[derive(Debug)]
pub struct TaxiEnv {
    cfg: TaxiConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<TaxiState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl TaxiEnv {
    /// Returns the current Taxi state, or `None` before the first reset.
    #[must_use]
    pub const fn state(&self) -> Option<TaxiState> {
        self.state
    }

    /// Builds a one-element action tensor.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// one-element shape, which cannot happen for a single value. The value is not
    /// range-checked here; [`Env::step`] rejects an out-of-range action.
    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        classic_control::discrete_action(action)
    }

    /// Builds the registration [`EnvSpec`] for this environment.
    ///
    /// # Errors
    ///
    /// Propagates the [`GymnasiumError::ValueError`] that the [`EnvSpec`] builders
    /// return for invalid metadata. The constant metadata used here passes that
    /// validation, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(TAXI_ID, any::type_name::<Self>())?
            .with_max_episode_steps(TAXI_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(250))?
            // Every step pays one of `step_reward` (-1), `illegal_reward` (-10) or
            // `success_reward` (20) at the defaults.
            .with_reward_range(Some(-10.0), Some(20.0))
            .map(classic_control::finish_spec)
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<TaxiState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = pinned
            .or(self.cfg.initial_state)
            .unwrap_or_else(|| sample_state(&mut self.rng));
        self.state = Some(state);
        self.ended = false;
        Ok(ResetReturn {
            observation: state.observation()?,
            info: classic_control::contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn render_text(&self) -> String {
        use std::fmt::Write as _;

        let Some(state) = self.state else {
            return classic_control::needs_reset_text("Taxi");
        };
        let mut text = String::with_capacity(160);
        text.push_str("+---------+\n");
        for row in 0..5 {
            text.push('|');
            for col in 0..5 {
                let cell = if (row, col) == (state.row, state.col) {
                    if state.passenger == 4 { "T" } else { "t" }
                } else if state.passenger < 4 && LOCATIONS[state.passenger] == (row, col) {
                    "P"
                } else if LOCATIONS[state.destination] == (row, col) {
                    "D"
                } else {
                    " "
                };
                text.push_str(cell);
                if col < 4 {
                    text.push(if east_open(row, col) { ':' } else { '|' });
                }
            }
            text.push('|');
            text.push('\n');
        }
        text.push_str("+---------+\nTaxi: (");
        let _ = write!(text, "{}, {}) | Passenger: ", state.row, state.col);
        if state.passenger == 4 {
            text.push_str("aboard");
        } else {
            let _ = write!(text, "waiting at {}", LOCATION_NAMES[state.passenger]);
        }
        let _ = writeln!(
            text,
            " | Destination: {}",
            LOCATION_NAMES[state.destination]
        );
        text
    }
}

impl Env for TaxiEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = TaxiConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        classic_control::contract::validate_params_and_state::<TaxiState>(
            &cfg.params,
            cfg.initial_state,
        )?;
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(6)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![4],
                vec![(0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 3.0)],
            )?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action = classic_control::extract_discrete_action(&self.action_space, &action, "Taxi")?;
        let state = self
            .state
            .ok_or_else(|| classic_control::step_before_reset("Taxi"))?;
        // A finished episode absorbs: the terminal state is held and pays nothing.
        if self.ended {
            return Ok(StepReturn {
                observation: state.observation()?,
                reward: 0.0,
                terminated: true,
                truncated: false,
                info: Info::new(),
            });
        }
        let result = Self::step_lane(&self.cfg.params, state, &mut (), &[action], &mut self.rng)?;
        self.state = Some(result.state);
        self.ended = result.terminated;
        Ok(StepReturn {
            observation: result.state.observation()?,
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        classic_control::contract::decode_reset_request::<Self, TaxiState>(self, options)
            .map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let candidate =
            classic_control::contract::decode_reset_request::<Self, TaxiState>(self, &options)?;
        let (pinned, tag) = candidate.commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        classic_control::render_frame(
            &self.cfg.render_mode,
            "Taxi",
            RenderSize::Fixed {
                width: 550,
                height: 350,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| classic_control::scene_before_reset("Taxi"))?;
                Ok(state_scene(state))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(4)
    }
}

impl ParameterizedEnv for TaxiEnv {
    type Params = TaxiParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        params.validate()?;
        TaxiState::validate_values(initial_state, params)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        params.validate()?;
        Self::Params::schema().check_values(&params.to_values())?;
        self.cfg.params = params;
        Ok(())
    }
}

impl LaneDynamics for TaxiEnv {
    type Params = TaxiParams;
    type State = TaxiState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "Taxi";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[4];
    const OBSERVATION_LEN: usize = 4;
    const LANE_STEP_NS: u64 = 11;

    fn validate_construction(params: &TaxiParams) -> GymnasiumResult<()> {
        params.validate()?;
        TaxiParams::schema().check_values(&params.to_values())
    }

    fn admit_action(_params: &TaxiParams, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete("Taxi", 6, action)
    }

    fn sample_state(_params: &TaxiParams, rng: &mut StdRng) -> TaxiState {
        sample_state(rng)
    }

    fn step_lane(
        params: &TaxiParams,
        state: TaxiState,
        _memory: &mut (),
        action: &[usize],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<TaxiState>> {
        lanes::admit_discrete("Taxi", 6, action)?;
        let mut next = state;
        let mut reward = params.step_reward as f32;
        let mut terminated = false;
        match action[0] {
            0 => next.row = (state.row + 1).min(4),
            1 => next.row = state.row.saturating_sub(1),
            2 if state.col < 4 && east_open(state.row, state.col) => next.col += 1,
            3 if state.col > 0 && east_open(state.row, state.col - 1) => next.col -= 1,
            4 if state.passenger < 4 && LOCATIONS[state.passenger] == (state.row, state.col) => {
                next.passenger = 4;
            }
            5 if state.passenger == 4 => {
                if let Some(location) = location_index((state.row, state.col)) {
                    next.passenger = location;
                    if location == state.destination {
                        reward = params.success_reward as f32;
                        terminated = true;
                    }
                } else {
                    reward = params.illegal_reward as f32;
                }
            }
            // Blocked moves keep the state; failed pickups and dropoffs are illegal.
            2 | 3 => {}
            4 | 5 => reward = params.illegal_reward as f32,
            _ => unreachable!("admitted Taxi action"),
        }
        Ok(LaneStep {
            state: next,
            reward,
            terminated,
        })
    }

    fn write_observation(_params: &TaxiParams, state: &TaxiState, out: &mut [f32]) {
        out.copy_from_slice(&[
            state.row as f32,
            state.col as f32,
            state.passenger as f32,
            state.destination as f32,
        ]);
    }

    fn scene(_params: &TaxiParams, state: &TaxiState) -> Scene {
        state_scene(*state)
    }

    fn frame_rate(_params: &TaxiParams) -> u32 {
        4
    }
}

fn sample_state(rng: &mut StdRng) -> TaxiState {
    use rand::RngExt;

    let index = rng.random_range(0..300);
    let taxi = index / 12;
    let passenger = (index % 12) / 3;
    let destination_choice = index % 3;
    let destination = if destination_choice >= passenger {
        destination_choice + 1
    } else {
        destination_choice
    };
    TaxiState::new(taxi / 5, taxi % 5, passenger, destination)
}

/// Whether the canonical wall map has an opening between `(row, col)` and its east neighbor.
const fn east_open(row: usize, col: usize) -> bool {
    match row {
        0 | 1 => col != 1,
        2 => true,
        3 | 4 => col == 1 || col == 3,
        _ => false,
    }
}

fn location_index(position: (usize, usize)) -> Option<usize> {
    LOCATIONS.iter().position(|&location| location == position)
}

fn state_scene(state: TaxiState) -> Scene {
    use gymnasium_core::Primitive;

    let center = |row: usize, col: usize| (-0.8 + col as f32 * 0.4, 0.8 - row as f32 * 0.4);
    let mut primitives = Vec::with_capacity(39);
    for index in 0..6 {
        let edge = -1.0 + index as f32 * 0.4;
        primitives.push(Primitive::Line {
            x1: edge,
            y1: -1.0,
            x2: edge,
            y2: 1.0,
            width: 0.008,
            color: [100, 100, 100, 255],
        });
        primitives.push(Primitive::Line {
            x1: -1.0,
            y1: edge,
            x2: 1.0,
            y2: edge,
            width: 0.008,
            color: [100, 100, 100, 255],
        });
    }
    for row in 0..5 {
        for col in 0..4 {
            if !east_open(row, col) {
                let (x, y) = center(row, col);
                primitives.push(Primitive::Line {
                    x1: x + 0.2,
                    y1: y - 0.2,
                    x2: x + 0.2,
                    y2: y + 0.2,
                    width: 0.035,
                    color: [35, 35, 35, 255],
                });
            }
        }
    }
    for (index, &(row, col)) in LOCATIONS.iter().enumerate() {
        let (x, y) = center(row, col);
        primitives.push(Primitive::Circle {
            x,
            y,
            radius: 0.12,
            color: if index == state.destination {
                [60, 190, 80, 255]
            } else {
                [210, 180, 70, 255]
            },
        });
        if state.passenger == index {
            let (passenger_x, passenger_y, passenger_radius) =
                if (row, col) == (state.row, state.col) {
                    // Keep the waiting passenger visible beside the taxi, within this cell.
                    let offset = if col < 4 { 0.16 } else { -0.16 };
                    (x + offset, y, 0.04)
                } else {
                    (x, y, 0.055)
                };
            primitives.push(Primitive::Circle {
                x: passenger_x,
                y: passenger_y,
                radius: passenger_radius,
                color: [50, 120, 230, 255],
            });
        }
    }
    let (taxi_x, taxi_y) = center(state.row, state.col);
    primitives.push(Primitive::Rect {
        x: taxi_x,
        y: taxi_y,
        width: 0.22,
        height: 0.16,
        color: [230, 140, 40, 255],
    });
    if state.passenger == 4 {
        primitives.push(Primitive::Circle {
            x: taxi_x + 0.055,
            y: taxi_y + 0.035,
            radius: 0.035,
            color: [50, 120, 230, 255],
        });
    }
    Scene {
        primitives,
        aspect_ratio: 1.0,
    }
}

/// Reconstruct Taxi's drawable scene from its published observation.
///
/// Optional parameters follow the Taxi schema order and are checked when supplied.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if observation.len() != 4 {
        return None;
    }
    if let Some(params) = params {
        TaxiParams::from_values_checked(params).ok()?;
    }
    let values: [f64; 4] = array::from_fn(|index| f64::from(observation[index]));
    let state = TaxiState::from_fields(&values)?;
    Some(state_scene(state))
}

/// Registers [`TaxiEnv`] under [`TAXI_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`TaxiEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<TaxiEnv>(TaxiEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::{Env, RenderMode, RenderOutput};

    use super::{TAXI_ID, TaxiConfig, TaxiEnv, TaxiState};

    fn env(state: TaxiState) -> TaxiEnv {
        let mut env = TaxiEnv::new(TaxiConfig::default().with_initial_state(state)).unwrap();
        env.reset().unwrap();
        env
    }

    fn step(env: &mut TaxiEnv, action: usize) -> (TaxiState, f32, bool) {
        let result = env.step(TaxiEnv::action(action).unwrap()).unwrap();
        (env.state().unwrap(), result.reward, result.terminated)
    }

    #[test]
    fn canonical_walls_block_and_openings_allow_east_west_moves() {
        let mut blocked = env(TaxiState::new(0, 1, 2, 3));
        assert_eq!(step(&mut blocked, 2).0, TaxiState::new(0, 1, 2, 3));
        let mut open = env(TaxiState::new(0, 0, 2, 3));
        assert_eq!(step(&mut open, 2).0, TaxiState::new(0, 1, 2, 3));
        assert_eq!(step(&mut open, 3).0, TaxiState::new(0, 0, 2, 3));
    }

    #[test]
    fn invalid_action_is_rejected_without_changing_state() {
        let mut env = env(TaxiState::new(2, 2, 1, 3));
        let before = env.reset().unwrap().observation;
        assert!(env.step(TaxiEnv::action(6).unwrap()).is_err());
        assert_eq!(env.state(), Some(TaxiState::new(2, 2, 1, 3)));
        assert_eq!(env.reset().unwrap().observation, before);
    }

    #[test]
    fn pickup_wrong_dropoff_and_success_follow_taxi_rules() {
        let mut pickup_env = env(TaxiState::new(0, 0, 0, 3));
        assert_eq!(step(&mut pickup_env, 4).1, -1.0);
        assert_eq!(pickup_env.state().unwrap().passenger, 4);
        assert_eq!(step(&mut pickup_env, 0).1, -1.0);
        assert_eq!(step(&mut pickup_env, 5).1, -10.0);

        let mut wrong_landmark = env(TaxiState::new(4, 0, 4, 3));
        let (state, reward, terminated) = step(&mut wrong_landmark, 5);
        assert_eq!(state.passenger, 2);
        assert_eq!(reward, -1.0);
        assert!(!terminated);

        let mut success_env = env(TaxiState::new(4, 3, 4, 3));
        let (state, reward, terminated) = step(&mut success_env, 5);
        assert_eq!(state, TaxiState::new(4, 3, 3, 3));
        assert_eq!(reward, 20.0);
        assert!(terminated);
        // The delivered episode absorbs until reset: no move, no reward.
        for action in [1, 4, 5] {
            assert_eq!(step(&mut success_env, action), (state, 0.0, true));
        }
        success_env.reset().unwrap();
        assert_eq!(step(&mut success_env, 5).1, 20.0);
    }

    #[test]
    fn reset_rejects_fractional_and_out_of_range_indices_without_reseeding() {
        use gymnasium_core::ResetOptions;

        let mut env = TaxiEnv::new(TaxiConfig::default().with_seed(12)).unwrap();
        let before = env.reset().unwrap().observation;
        let options = ResetOptions::new()
            .with_seed(99)
            .with_initial_state(vec![0.5, 0.0, 1.0, 2.0]);
        assert!(env.reset_with(options).is_err());
        let after = env.reset().unwrap().observation;
        let mut replay = TaxiEnv::new(TaxiConfig::default().with_seed(12)).unwrap();
        assert_eq!(before, replay.reset().unwrap().observation);
        assert_eq!(after, replay.reset().unwrap().observation);

        assert!(
            TaxiEnv::new(TaxiConfig::default().with_initial_state(TaxiState::new(5, 0, 1, 2)))
                .is_err()
        );
    }

    #[test]
    fn explicit_reset_state_precedes_configured_state_and_configured_state_precedes_sampling() {
        use gymnasium_core::ResetOptions;

        let configured = TaxiState::new(1, 2, 3, 0);
        let requested = TaxiState::new(4, 4, 1, 2);
        let mut env = TaxiEnv::new(TaxiConfig::default().with_initial_state(configured)).unwrap();
        assert_eq!(env.state(), None);
        assert_eq!(
            env.reset().unwrap().observation.as_slice().unwrap(),
            &[1.0, 2.0, 3.0, 0.0]
        );
        assert_eq!(
            env.reset_with(ResetOptions::new())
                .unwrap()
                .observation
                .as_slice()
                .unwrap(),
            &[1.0, 2.0, 3.0, 0.0]
        );
        assert_eq!(
            env.reset_with(ResetOptions::new().with_initial_state([4.0, 4.0, 1.0, 2.0]),)
                .unwrap()
                .observation
                .as_slice()
                .unwrap(),
            &[4.0, 4.0, 1.0, 2.0]
        );
        assert_eq!(env.state(), Some(requested));
    }

    #[test]
    fn id_and_text_scene_rendering_are_available() {
        assert_eq!(TAXI_ID, "rs/toy_text/taxi");
        let mut env = TaxiEnv::new(
            TaxiConfig::default()
                .with_render_mode(RenderMode::Text)
                .with_initial_state(TaxiState::new(1, 2, 3, 1)),
        )
        .unwrap();
        env.reset().unwrap();
        let output = env.render().unwrap();
        assert!(matches!(output, RenderOutput::Text(_)));
    }
}
