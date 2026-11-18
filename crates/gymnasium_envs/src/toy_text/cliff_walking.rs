//! Native deterministic CliffWalking grid environment.
//!
//! Observations are a one-element `f32` Box containing the row-major cell index. This is an
//! explicit native encoding; it differs from Gymnasium's `Discrete(48)` observation.

use std::any;
use std::time::Duration;

use gymnasium_core::space::{BoxBounds, BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamSchema, Primitive, Registry, RenderMode, RenderOutput, ResetOptions, ResetReturn, Scene,
    StepReturn,
};
use rand::rngs::StdRng;

use super::GRID_WORLD_ID;
use crate::catalog::options;
use crate::classic_control;
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::lanes::{self, LaneDynamics, LaneStep};
use crate::classic_control::{
    DiscreteAction, Observation, RenderSize, impl_classic_config, impl_classic_parameterized,
};

/// Maximum number of steps advertised for a CliffWalking episode.
pub const CLIFF_WALKING_MAX_EPISODE_STEPS: u64 = 200;
/// Presentation frame rate used for CliffWalking scenes.
pub const CLIFF_WALKING_RENDER_FPS: u32 = 4;
/// Number of cells in the row-major CliffWalking board.
pub const CLIFF_WALKING_CELLS: usize = 48;
/// Row-major cell index where the agent starts.
pub const CLIFF_WALKING_START: usize = 36;
/// Row-major cell index of the goal.
pub const CLIFF_WALKING_GOAL: usize = 47;

const ACTION_COUNT: usize = 4;
const ROWS: usize = 4;
const COLS: usize = 12;
const FIELDS: &[ParamField] = &[
    ParamField::new("step_reward", ParamKind::F64, -1.0, (-10.0, 0.0))
        .with_default_range(-10.0, 0.0)
        .with_doc("reward for each safe move, including reaching the goal"),
    ParamField::new("cliff_reward", ParamKind::F64, -100.0, (-1000.0, 0.0))
        .with_default_range(-1000.0, 0.0)
        .with_doc("reward for stepping into the cliff before returning to start"),
];

/// Dynamic rewards for safe movement and falling into the cliff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CliffWalkingParams {
    /// Reward for each safe move, including reaching the goal.
    pub step_reward: f64,
    /// Reward for entering the cliff before returning the agent to start.
    pub cliff_reward: f64,
}

/// Parameter schema for CliffWalking's movement and cliff rewards.
pub const CLIFF_WALKING_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

impl Default for CliffWalkingParams {
    fn default() -> Self {
        Self {
            step_reward: -1.0,
            cliff_reward: -100.0,
        }
    }
}

impl EnvParams for CliffWalkingParams {
    fn schema() -> ParamSchema {
        CLIFF_WALKING_PARAM_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.step_reward, self.cliff_reward]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            step_reward: values[0],
            cliff_reward: values[1],
        })
    }
}

/// Row-major cell index, from 0 through 47.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliffWalkingState {
    /// Current row-major cell index on the 4-by-12 board.
    pub position: usize,
}

impl CliffWalkingState {
    /// Creates a state at the given row-major board position.
    #[must_use]
    pub const fn new(position: usize) -> Self {
        Self { position }
    }

    /// Encodes the public `[position]` observation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// rank-1 shape, which always equals the value count, so this does not fail in
    /// practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        classic_control::observation([self.position as f64])
    }

    /// Whether the flattened grid index `position` is a cliff cell: the bottom-row cells
    /// strictly between the start and the goal.
    #[must_use]
    pub const fn is_cliff(position: usize) -> bool {
        position > CLIFF_WALKING_START && position < CLIFF_WALKING_GOAL
    }
}

impl ClassicState for CliffWalkingState {
    type Params = CliffWalkingParams;
    const ENV_NAME: &'static str = "CliffWalking";
    const FIELD_NAMES: &'static [&'static str] = &["position"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [position] = values else { return None };
        if !position.is_finite() || *position < 0.0 || *position > 47.0 || position.fract() != 0.0 {
            return None;
        }
        Some(Self::new(*position as usize))
    }

    fn validate(&self, _params: &CliffWalkingParams) -> GymnasiumResult<()> {
        if self.position >= CLIFF_WALKING_CELLS || Self::is_cliff(self.position) {
            return Err(GymnasiumError::ValueError(format!(
                "CliffWalking initial_state position must be an integer cell in 0..48 outside the cliff, got {}",
                self.position
            )));
        }
        Ok(())
    }
}

/// Construction options for [`CliffWalkingEnv`].
#[derive(Clone, Debug, Default)]
pub struct CliffWalkingConfig {
    /// Optional seed for reproducible environment randomness.
    pub seed: Option<u64>,
    /// Rendering mode selected for the environment.
    pub render_mode: RenderMode,
    /// Optional valid position used on ordinary resets.
    pub initial_state: Option<CliffWalkingState>,
    /// Dynamic safe-move and cliff rewards.
    pub params: CliffWalkingParams,
}

impl CliffWalkingConfig {
    /// Sets the dynamic rewards used by the environment.
    #[must_use]
    pub fn with_params(mut self, params: CliffWalkingParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(CliffWalkingConfig, CliffWalkingState, CliffWalkingParams);

fn validate_config(cfg: &CliffWalkingConfig) -> GymnasiumResult<()> {
    contract::validate_params_and_state(&cfg.params, cfg.initial_state)
}

#[must_use]
fn is_goal(position: usize) -> bool {
    position == CLIFF_WALKING_GOAL
}

#[must_use]
fn transition(position: usize, action: usize) -> usize {
    let row = position / COLS;
    let col = position % COLS;
    match action {
        0 => row.saturating_sub(1) * COLS + col,
        1 => row * COLS + (col + 1).min(COLS - 1),
        2 => (row + 1).min(ROWS - 1) * COLS + col,
        3 => row * COLS + col.saturating_sub(1),
        _ => position,
    }
}

/// Build a scene from a native state-index observation and optional schema-ordered parameters.
#[must_use]
pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    let [position] = obs else { return None };
    if !position.is_finite() || *position < 0.0 || *position > 47.0 || position.fract() != 0.0 {
        return None;
    }
    let params = match params {
        Some(values) => CliffWalkingParams::from_values_checked(values).ok()?,
        None => CliffWalkingParams::default(),
    };
    let state = CliffWalkingState::new(*position as usize);
    state.validate(&params).ok()?;
    Some(scene(state, &params))
}

#[must_use]
fn scene(state: CliffWalkingState, _params: &CliffWalkingParams) -> Scene {
    let mut primitives = Vec::with_capacity(CLIFF_WALKING_CELLS + 3);
    let width = 2.0 / COLS as f32;
    let height = 2.0 / ROWS as f32;
    for position in 0..CLIFF_WALKING_CELLS {
        let row = position / COLS;
        let col = position % COLS;
        let color = if CliffWalkingState::is_cliff(position) {
            [45, 45, 55, 255]
        } else if position == CLIFF_WALKING_GOAL {
            [45, 170, 75, 255]
        } else if position == CLIFF_WALKING_START {
            [65, 115, 200, 255]
        } else {
            [225, 230, 238, 255]
        };
        let x = -1.0 + (col as f32 + 0.5) * width;
        let y = 1.0 - (row as f32 + 0.5) * height;
        primitives.push(Primitive::Rect {
            x,
            y,
            width: width * 0.96,
            height: height * 0.94,
            color,
        });
    }
    let row = state.position / COLS;
    let col = state.position % COLS;
    primitives.push(Primitive::Circle {
        x: -1.0 + (col as f32 + 0.5) * width,
        y: 1.0 - (row as f32 + 0.5) * height,
        // Scene circles use normalized x units for both axes in the rasterizer. Scale from the
        // cell's x width so the marker remains within a square cell when the board is 3:1.
        radius: width * 0.35,
        color: [245, 190, 35, 255],
    });
    Scene {
        primitives,
        aspect_ratio: COLS as f32 / ROWS as f32,
    }
}

/// Native 4-by-12 CliffWalking environment.
#[derive(Debug)]
pub struct CliffWalkingEnv {
    cfg: CliffWalkingConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<CliffWalkingState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl CliffWalkingEnv {
    /// Returns the current state, if the environment was reset.
    #[must_use]
    pub const fn state(&self) -> Option<CliffWalkingState> {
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
        EnvSpec::new_rs(GRID_WORLD_ID, any::type_name::<Self>())?
            .with_options(
                options::options_for::<Self>(),
                options::options_role_for::<Self>(),
            )
            .with_max_episode_steps(CLIFF_WALKING_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(250))?
            .with_reward_range(Some(-1000.0), Some(0.0))
            .map(classic_control::finish_spec)
    }

    fn reset_state(&mut self) -> CliffWalkingState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| Self::sample_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<CliffWalkingState>,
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
        self.ended = false;
        Ok(ResetReturn {
            observation: state.observation()?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    #[must_use]
    fn render_text(&self) -> String {
        let Some(state) = self.state else {
            return classic_control::needs_reset_text("CliffWalking");
        };
        let mut out = String::from("CliffWalking\n");
        for row in 0..ROWS {
            for col in 0..COLS {
                let position = row * COLS + col;
                let glyph = if position == state.position {
                    'A'
                } else if position == CLIFF_WALKING_START {
                    'S'
                } else if position == CLIFF_WALKING_GOAL {
                    'G'
                } else if CliffWalkingState::is_cliff(position) {
                    'C'
                } else {
                    '.'
                };
                out.push(glyph);
                if col + 1 < COLS {
                    out.push(' ');
                }
            }
            out.push('\n');
        }
        out
    }
}

impl Env for CliffWalkingEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = CliffWalkingConfig;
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
        validate_config(&cfg)?;
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(ACTION_COUNT)?,
            observation_space: BoxSpace::new(vec![1], BoxBounds::Identical((0.0, 47.0)))?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action =
            classic_control::extract_discrete_action(&self.action_space, &action, "CliffWalking")?;
        let state = self
            .state
            .ok_or_else(|| classic_control::step_before_reset("CliffWalking"))?;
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
        let step = Self::step_lane(&self.cfg.params, state, &mut (), &[action], &mut self.rng)?;
        self.state = Some(step.state);
        self.ended = step.terminated;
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
        contract::decode_reset_request::<Self, CliffWalkingState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) =
            contract::decode_reset_request::<Self, CliffWalkingState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        classic_control::render_frame(
            &self.cfg.render_mode,
            "CliffWalking",
            RenderSize::AspectAtHeight { height: 400 },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| classic_control::scene_before_reset("CliffWalking"))?;
                Ok(scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(CLIFF_WALKING_RENDER_FPS)
    }
}

impl_classic_parameterized! {
    CliffWalkingEnv, CliffWalkingState, CliffWalkingParams
}

impl LaneDynamics for CliffWalkingEnv {
    type Params = CliffWalkingParams;
    type State = CliffWalkingState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "CliffWalking";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[1];
    const OBSERVATION_LEN: usize = 1;
    const LANE_STEP_NS: u64 = 5;

    fn validate_construction(params: &Self::Params) -> GymnasiumResult<()> {
        validate_config(&CliffWalkingConfig::default().with_params(*params))
    }

    fn admit_action(_params: &Self::Params, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete("CliffWalking", ACTION_COUNT, action)
    }

    fn sample_state(_params: &Self::Params, _rng: &mut StdRng) -> Self::State {
        CliffWalkingState::new(CLIFF_WALKING_START)
    }

    fn step_lane(
        params: &Self::Params,
        state: Self::State,
        _memory: &mut Self::Memory,
        action: &[usize],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<Self::State>> {
        lanes::admit_discrete("CliffWalking", ACTION_COUNT, action)?;
        let next = transition(state.position, action[0]);
        if CliffWalkingState::is_cliff(next) {
            Ok(LaneStep {
                state: CliffWalkingState::new(CLIFF_WALKING_START),
                reward: params.cliff_reward as f32,
                terminated: false,
            })
        } else {
            Ok(LaneStep {
                state: CliffWalkingState::new(next),
                reward: params.step_reward as f32,
                terminated: is_goal(next),
            })
        }
    }

    fn write_observation(_params: &Self::Params, state: &Self::State, out: &mut [f32]) {
        out[0] = state.position as f32;
    }

    fn frame_rate(_params: &Self::Params) -> u32 {
        CLIFF_WALKING_RENDER_FPS
    }

    fn scene(params: &Self::Params, state: &Self::State) -> Scene {
        scene(*state, params)
    }
}

/// Registers [`CliffWalkingEnv`] under [`GRID_WORLD_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`CliffWalkingEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<CliffWalkingEnv>(CliffWalkingEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::RenderFrame;

    use super::*;

    fn make_env(state: usize) -> CliffWalkingEnv {
        CliffWalkingEnv::new(
            CliffWalkingConfig::default().with_initial_state(CliffWalkingState::new(state)),
        )
        .expect("valid config")
    }

    fn step(env: &mut CliffWalkingEnv, action: usize) -> StepReturn<CliffWalkingEnv> {
        Env::step(env, CliffWalkingEnv::action(action).unwrap()).unwrap()
    }

    #[test]
    fn safe_route_reaches_goal_and_terminates() {
        let mut env = make_env(CLIFF_WALKING_START);
        Env::reset(&mut env).unwrap();
        assert_eq!(step(&mut env, 0).reward, -1.0);
        for _ in 0..11 {
            assert_eq!(step(&mut env, 1).reward, -1.0);
        }
        assert_eq!(step(&mut env, 2).reward, -1.0);
        assert_eq!(env.state().unwrap().position, CLIFF_WALKING_GOAL);
        let after = step(&mut env, 2);
        assert!(after.terminated);
        // The finished episode absorbs until reset.
        assert_eq!(after.reward, 0.0);
        assert_eq!(env.state().unwrap().position, CLIFF_WALKING_GOAL);
    }

    #[test]
    fn cliff_resets_and_walls_hold_position() {
        let mut env = make_env(CLIFF_WALKING_START);
        Env::reset(&mut env).unwrap();
        let fall = step(&mut env, 1);
        assert_eq!(fall.reward, -100.0);
        assert!(!fall.terminated);
        assert_eq!(env.state().unwrap().position, CLIFF_WALKING_START);
        let mut top = make_env(0);
        Env::reset(&mut top).unwrap();
        assert_eq!(step(&mut top, 0).observation.as_slice().unwrap(), &[0.0]);
        assert_eq!(step(&mut top, 3).observation.as_slice().unwrap(), &[0.0]);
    }

    #[test]
    fn invalid_reset_and_action_are_rejected() {
        assert!(
            CliffWalkingEnv::new(
                CliffWalkingConfig::default().with_initial_state(CliffWalkingState::new(37))
            )
            .is_err()
        );
        let mut env = make_env(CLIFF_WALKING_START);
        Env::reset(&mut env).unwrap();
        assert!(Env::step(&mut env, CliffWalkingEnv::action(4).unwrap()).is_err());
        let options = ResetOptions::default().with_initial_state(vec![37.5]);
        assert!(env.reset_with(options).is_err());
        assert_eq!(env.state().unwrap().position, CLIFF_WALKING_START);
    }

    #[test]
    fn scene_decoder_rejects_cliff_and_malformed_indices() {
        assert!(scene_from_observation(&[36.0], None).is_some());
        for obs in [
            &[37.0][..],
            &[46.0][..],
            &[37.5][..],
            &[f32::NAN][..],
            &[f32::INFINITY][..],
            &[-1.0][..],
            &[48.0][..],
            &[36.0, 1.0][..],
        ] {
            assert!(
                scene_from_observation(obs, None).is_none(),
                "accepted {obs:?}"
            );
        }
    }

    #[test]
    fn left_edge_player_marker_fits_inside_its_board_cell() {
        let frame = scene(CliffWalkingState::new(24), &CliffWalkingParams::default())
            .rasterize(1200, 400, [0, 0, 0])
            .expect("render scene");
        let RenderFrame::RgbArray { data, width, .. } = frame else {
            panic!("scene rasterization returns RGB pixels");
        };
        let marker = [245_u8, 190, 35];
        let pixels = data
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(index, &rgb)| (rgb == marker).then_some((index % width, index / width)))
            .collect::<Vec<_>>();
        let x_min = pixels.iter().map(|(x, _)| *x).min().expect("marker pixels");
        let x_max = pixels.iter().map(|(x, _)| *x).max().expect("marker pixels");
        let y_min = pixels.iter().map(|(_, y)| *y).min().expect("marker pixels");
        let y_max = pixels.iter().map(|(_, y)| *y).max().expect("marker pixels");
        assert!(x_max < 100, "horizontal bounds: {x_min}..={x_max}");
        assert!(
            y_min >= 200 && y_max < 300,
            "vertical bounds: {y_min}..={y_max}"
        );
        assert!(x_max - x_min < 70, "marker width: {}", x_max - x_min + 1);
        assert!(y_max - y_min < 70, "marker height: {}", y_max - y_min + 1);
    }
}
