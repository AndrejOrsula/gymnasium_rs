//! A native, deterministic-layout FrozenLake task with optional slippery transitions.
//!
//! The observation is a 16-element one-hot `f32` vector for the 4x4 map
//! `SFFF/FHFH/FFFH/HFFG`. Actions are ordered left, down, right, up. With
//! `slippery_rate = p`, the intended move has probability `1-p` and each
//! perpendicular move has probability `p/2`. Holes and the goal absorb the
//! agent; entering the goal pays 1, while all other transitions pay 0. The
//! catalog applies the 100-step TimeLimit. Seeded slips are reproducible, but
//! observation and seeded trajectory parity with upstream Gymnasium is not
//! claimed.

use std::any;
use std::time::Duration;

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput, ResetOptions,
    ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::GRID_WORLD_ID;
use crate::catalog::options;
use crate::classic_control;
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::lanes::{self, LaneDynamics, LaneStep};
use crate::classic_control::{DiscreteAction, Observation, RenderSize, impl_classic_config};

/// Maximum number of steps advertised for a FrozenLake episode.
pub const FROZEN_LAKE_MAX_EPISODE_STEPS: u64 = 100;

const MAP: [&str; 4] = ["SFFF", "FHFH", "FFFH", "HFFG"];
const CELLS: &[u8; 16] = b"SFFFFHFHFFFHHFFG";

/// Slipperiness controls the probability of taking either perpendicular move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrozenLakeParams {
    /// Total probability of slipping; each perpendicular direction gets half.
    pub slippery_rate: f64,
}

impl Default for FrozenLakeParams {
    fn default() -> Self {
        Self {
            slippery_rate: 2.0 / 3.0,
        }
    }
}

const PARAM_FIELDS: &[ParamField] =
    &[
        ParamField::new("slippery_rate", ParamKind::F64, 2.0 / 3.0, (0.0, 1.0))
            .with_default_range(0.0, 1.0)
            .with_doc("total probability of taking either perpendicular move"),
    ];

impl EnvParams for FrozenLakeParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.slippery_rate]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        let [slippery_rate] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "FrozenLake parameters need exactly 1 value [slippery_rate], got {}",
                values.len()
            )));
        };
        Ok(Self {
            slippery_rate: *slippery_rate,
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if !self.slippery_rate.is_finite() || !(0.0..=1.0).contains(&self.slippery_rate) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "FrozenLake slippery_rate must be finite and within [0, 1], got {}",
                self.slippery_rate
            )));
        }
        Ok(())
    }
}

/// One tile in the row-major 4x4 map.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrozenLakeState {
    /// Tile index in `row * 4 + column` order, from 0 through 15.
    pub position: usize,
}

impl FrozenLakeState {
    /// Creates a state at the given row-major map position.
    #[must_use]
    pub const fn new(position: usize) -> Self {
        Self { position }
    }

    /// Encodes `position` as the public 16-cell one-hot observation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `position` is not in `0..16`.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        if self.position >= 16 {
            return Err(GymnasiumError::ValueError(format!(
                "FrozenLake position must be in 0..16, got {}",
                self.position
            )));
        }
        let mut values = [0.0; 16];
        values[self.position] = 1.0;
        classic_control::observation(values)
    }
}

impl ClassicState for FrozenLakeState {
    type Params = FrozenLakeParams;
    const ENV_NAME: &'static str = "FrozenLake";
    const FIELD_NAMES: &'static [&'static str] = &["position"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [position] = values else { return None };
        if !position.is_finite() || *position < 0.0 || *position >= 16.0 || position.fract() != 0.0
        {
            return None;
        }
        Some(Self::new(*position as usize))
    }

    fn validate(&self, _params: &FrozenLakeParams) -> GymnasiumResult<()> {
        if self.position >= 16 {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "FrozenLake initial_state position must be in 0..16, got {}",
                self.position
            )));
        }
        Ok(())
    }
}

/// Construction options for [`FrozenLakeEnv`].
#[derive(Clone, Debug, Default)]
pub struct FrozenLakeConfig {
    /// Optional seed for reproducible slippery transitions.
    pub seed: Option<u64>,
    /// Rendering mode selected for the environment.
    pub render_mode: RenderMode,
    /// Optional pinned position used on each ordinary reset. Defaults to the start tile (0).
    pub initial_state: Option<FrozenLakeState>,
    /// Slipperiness and reset/transition settings.
    pub params: FrozenLakeParams,
}

impl_classic_config!(FrozenLakeConfig, FrozenLakeState, FrozenLakeParams);

/// Native FrozenLake environment with configurable slippery transitions.
#[derive(Debug)]
pub struct FrozenLakeEnv {
    cfg: FrozenLakeConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<FrozenLakeState>,
}

impl FrozenLakeEnv {
    /// Returns the current tile state, if the environment was reset.
    #[must_use]
    pub const fn state(&self) -> Option<FrozenLakeState> {
        self.state
    }

    /// Construct a one-element action tensor: 0 left, 1 down, 2 right, 3 up.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// one-element shape, which cannot happen for a single value. The value is not
    /// range-checked here; [`Env::step`] rejects an out-of-range action.
    pub fn action(value: usize) -> GymnasiumResult<DiscreteAction> {
        classic_control::discrete_action(value)
    }

    /// Builds the registration [`EnvSpec`] for this environment.
    ///
    /// # Errors
    ///
    /// Propagates the [`GymnasiumError::ValueError`] that the [`EnvSpec`] builders
    /// return for invalid metadata. The constant metadata used here passes that
    /// validation, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(GRID_WORLD_ID, any::type_name::<Self>())?
            .with_options(
                options::options_for::<Self>(),
                options::options_role_for::<Self>(),
            )
            .with_max_episode_steps(FROZEN_LAKE_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(100))?
            .with_reward_range(Some(0.0), Some(1.0))
            .map(classic_control::finish_spec)
    }

    /// Build a scene directly from the one-hot observation and optional parameter values.
    /// Returns `None` for malformed observations or invalid parameter vectors.
    #[must_use]
    pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
        let state = decode_observation(observation)?;
        if let Some(values) = params {
            FrozenLakeParams::from_values_checked(values).ok()?;
        }
        Some(draw_scene(state))
    }

    fn reset_state(&self) -> FrozenLakeState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| FrozenLakeState::new(0))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<FrozenLakeState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned {
            Some(state) => {
                state.validate(&self.cfg.params)?;
                state
            }
            None => self.reset_state(),
        };
        self.state = Some(state);
        Ok(ResetReturn {
            observation: state.observation()?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    #[must_use]
    fn render_text(&self) -> String {
        let mut result = String::from("FrozenLake\n");
        for (index, row) in MAP.iter().enumerate() {
            for (column, tile) in row.chars().enumerate() {
                let position = index * 4 + column;
                if self.state.is_some_and(|state| state.position == position) {
                    result.push('@');
                } else {
                    result.push(tile);
                }
            }
            result.push('\n');
        }
        result
    }
}

impl Env for FrozenLakeEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = FrozenLakeConfig;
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
        contract::validate_params_and_state::<FrozenLakeState>(&cfg.params, cfg.initial_state)?;
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(4)?,
            observation_space: BoxSpace::new_identical_bounds(vec![16], 0.0, 1.0)?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let value =
            classic_control::extract_discrete_action(&self.action_space, &action, "FrozenLake")?;
        let raw = [value];
        <Self as LaneDynamics>::admit_action(&self.cfg.params, &raw)?;
        let state = self
            .state
            .ok_or_else(|| classic_control::step_before_reset("FrozenLake"))?;
        let step = Self::step_lane(&self.cfg.params, state, &mut (), &raw, &mut self.rng)?;
        self.state = Some(step.state);
        Ok(StepReturn {
            observation: step.state.observation()?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_reset_request::<Self, FrozenLakeState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) =
            contract::decode_reset_request::<Self, FrozenLakeState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        classic_control::render_frame(
            &self.cfg.render_mode,
            "FrozenLake",
            RenderSize::Fixed {
                width: 400,
                height: 400,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| classic_control::scene_before_reset("FrozenLake"))?;
                Ok(draw_scene(state))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(10)
    }
}

impl ParameterizedEnv for FrozenLakeEnv {
    type Params = FrozenLakeParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        params.validate()?;
        FrozenLakeState::validate_values(initial_state, params)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        params.validate()?;
        self.cfg.params = params;
        Ok(())
    }
}

impl LaneDynamics for FrozenLakeEnv {
    type Params = FrozenLakeParams;
    type State = FrozenLakeState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "FrozenLake";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[16];
    const OBSERVATION_LEN: usize = 16;
    const LANE_STEP_NS: u64 = 15;

    fn validate_construction(params: &Self::Params) -> GymnasiumResult<()> {
        params.validate()
    }
    fn admit_action(_params: &Self::Params, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete("FrozenLake", 4, action)
    }
    fn sample_state(_params: &Self::Params, _rng: &mut StdRng) -> Self::State {
        FrozenLakeState::new(0)
    }

    fn step_lane(
        params: &Self::Params,
        state: Self::State,
        _memory: &mut (),
        action: &[usize],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<Self::State>> {
        use rand::RngExt;

        let [action] = action else {
            return Err(GymnasiumError::ValueError(
                "FrozenLake action must have 1 element".into(),
            ));
        };
        if is_terminal(state.position) {
            return Ok(LaneStep {
                state,
                reward: 0.0,
                terminated: true,
            });
        }
        let actual = if params.slippery_rate == 0.0 {
            *action
        } else {
            let draw = rng.random_range(0.0..1.0);
            if draw < 1.0 - params.slippery_rate {
                *action
            } else if draw < 1.0 - params.slippery_rate / 2.0 {
                perpendicular(*action).counterclockwise
            } else {
                perpendicular(*action).clockwise
            }
        };
        let position = move_agent(state.position, actual);
        let next = FrozenLakeState::new(position);
        Ok(LaneStep {
            state: next,
            reward: f32::from(CELLS[position] == b'G'),
            terminated: is_terminal(position),
        })
    }

    fn write_observation(_params: &Self::Params, state: &Self::State, out: &mut [f32]) {
        out.fill(0.0);
        if state.position < out.len() {
            out[state.position] = 1.0;
        }
    }

    fn scene(_params: &Self::Params, state: &Self::State) -> Scene {
        draw_scene(*state)
    }
    fn frame_rate(_params: &Self::Params) -> u32 {
        10
    }
}

#[must_use]
fn is_terminal(position: usize) -> bool {
    matches!(CELLS[position], b'H' | b'G')
}

/// The two moves at right angles to an action, named by the turn that reaches each.
#[derive(Clone, Copy, Debug)]
struct Perpendicular {
    counterclockwise: usize,
    clockwise: usize,
}

#[must_use]
fn perpendicular(action: usize) -> Perpendicular {
    let (counterclockwise, clockwise) = match action {
        0 => (1, 3),
        1 => (0, 2),
        2 => (3, 1),
        3 => (2, 0),
        _ => (action, action),
    };
    Perpendicular {
        counterclockwise,
        clockwise,
    }
}

#[must_use]
fn move_agent(position: usize, action: usize) -> usize {
    let row = position / 4;
    let col = position % 4;
    let (next_row, next_col) = match action {
        0 => (row, col.saturating_sub(1)),
        1 => ((row + 1).min(3), col),
        2 => (row, (col + 1).min(3)),
        3 => (row.saturating_sub(1), col),
        _ => (row, col),
    };
    next_row * 4 + next_col
}

#[must_use]
fn decode_observation(observation: &[f32]) -> Option<FrozenLakeState> {
    if observation.len() != 16 || observation.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut active = None;
    for (index, value) in observation.iter().enumerate() {
        if *value == 1.0 {
            if active.replace(index).is_some() {
                return None;
            }
        } else if *value != 0.0 {
            return None;
        }
    }
    active.map(FrozenLakeState::new)
}

#[must_use]
fn draw_scene(state: FrozenLakeState) -> Scene {
    let mut primitives = Vec::with_capacity(17);
    for (index, cell) in CELLS.iter().enumerate() {
        let color = match cell {
            b'H' => [45, 52, 64, 255],
            b'G' => [55, 170, 90, 255],
            b'S' => [120, 190, 235, 255],
            _ => [220, 235, 245, 255],
        };
        primitives.push(Primitive::Rect {
            x: (index % 4) as f32 * 0.5 - 0.75,
            y: 0.75 - (index / 4) as f32 * 0.5,
            width: 0.48,
            height: 0.48,
            color,
        });
    }
    primitives.push(Primitive::Circle {
        x: (state.position % 4) as f32 * 0.5 - 0.75,
        y: 0.75 - (state.position / 4) as f32 * 0.5,
        radius: 0.12,
        color: [235, 90, 55, 255],
    });
    Scene {
        primitives,
        aspect_ratio: 1.0,
    }
}

/// Stateless scene entry point for one-hot observations.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    FrozenLakeEnv::scene_from_observation(observation, params)
}

/// Registers [`FrozenLakeEnv`] under [`GRID_WORLD_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`FrozenLakeEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<FrozenLakeEnv>(FrozenLakeEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use gymnasium_core::InfoValue;

    use super::*;

    fn env(params: FrozenLakeParams, seed: u64) -> FrozenLakeEnv {
        FrozenLakeEnv::new(FrozenLakeConfig {
            seed: Some(seed),
            params,
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn known_transitions_and_terminal_rewards() {
        let mut lake = env(FrozenLakeParams { slippery_rate: 0.0 }, 7);
        lake.reset().unwrap();
        let move_right = lake.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
        assert_eq!(lake.state(), Some(FrozenLakeState::new(1)));
        assert_eq!(move_right.reward, 0.0);
        lake.reset_with(ResetOptions::new().with_initial_state(vec![8.0]))
            .unwrap();
        let hole = lake.step(FrozenLakeEnv::action(1).unwrap()).unwrap();
        assert_eq!(lake.state(), Some(FrozenLakeState::new(12)));
        assert_eq!(hole.reward, 0.0);
        assert!(hole.terminated);
        let absorbed_hole = lake.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
        assert_eq!(lake.state(), Some(FrozenLakeState::new(12)));
        assert_eq!(absorbed_hole.reward, 0.0);
        assert!(absorbed_hole.terminated);
        lake.reset_with(ResetOptions::new().with_initial_state(vec![14.0]))
            .unwrap();
        let goal = lake.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
        assert_eq!(lake.state(), Some(FrozenLakeState::new(15)));
        assert_eq!(goal.reward, 1.0);
        assert!(goal.terminated);
        let absorbed = lake.step(FrozenLakeEnv::action(0).unwrap()).unwrap();
        assert_eq!(lake.state(), Some(FrozenLakeState::new(15)));
        assert_eq!(absorbed.reward, 0.0);
        assert!(absorbed.terminated);
    }

    #[test]
    fn slip_stream_repeats_for_same_seed() {
        let params = FrozenLakeParams::default();
        let mut a = env(params, 42);
        let mut b = env(params, 42);
        a.reset().unwrap();
        b.reset().unwrap();
        for action in [1, 2, 1, 3, 0, 2, 1] {
            let action = FrozenLakeEnv::action(action).unwrap();
            let a_step = a.step(action.clone()).unwrap();
            let b_step = b.step(action).unwrap();
            assert_eq!(a_step.observation, b_step.observation);
            assert_eq!(a_step.reward, b_step.reward);
            assert_eq!(a_step.terminated, b_step.terminated);
            assert_eq!(a_step.truncated, b_step.truncated);
        }
    }

    #[test]
    fn invalid_reset_candidate_keeps_seed_params_and_state() {
        let mut lake = env(FrozenLakeParams::default(), 3);
        lake.reset().unwrap();
        let before_state = lake.state();
        let before_params = *lake.params();
        let bad = ResetOptions::new()
            .with_seed(999)
            .with_params(BTreeMap::from([(
                "slippery_rate".to_string(),
                InfoValue::F64(0.2),
            )]))
            .with_initial_state(vec![1.5]);
        assert!(lake.reset_with(bad).is_err());
        assert_eq!(lake.state(), before_state);
        assert_eq!(*lake.params(), before_params);
        let mut control = env(before_params, 3);
        control.reset().unwrap();
        let action = FrozenLakeEnv::action(1).unwrap();
        let lake_step = lake.step(action.clone()).unwrap();
        let control_step = control.step(action).unwrap();
        assert_eq!(lake_step.observation, control_step.observation);
        assert_eq!(lake_step.reward, control_step.reward);
        assert_eq!(lake_step.terminated, control_step.terminated);
    }

    #[test]
    fn params_and_scene_reject_bad_inputs() {
        let params = FrozenLakeParams {
            slippery_rate: f64::NAN,
        };
        assert!(params.validate().is_err());
        assert!(scene_from_observation(&[0.0; 16], None).is_none());
        let mut one_hot = [0.0; 16];
        one_hot[5] = 1.0;
        assert!(scene_from_observation(&one_hot, None).is_some());
        assert!(scene_from_observation(&one_hot[..15], None).is_none());
    }
}
