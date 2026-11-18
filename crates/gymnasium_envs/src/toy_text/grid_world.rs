//! Native 5x5 GridWorld with fixed map geometry and optional perpendicular action slip.
//!
//! The row-major board is `S...# / .#..H / ...#. / #..H. / ....G`: `#` cells
//! are walls, `H` cells are hazards, `S` is the start and `G` is the goal. A safe
//! route runs down the left edge, across row 2, and then along rows 3 and 4 to
//! the goal. Observations are `[5, 5, 5]` `f32` planes in the order walls,
//! hazards, goal, start, agent. Each cell is encoded as 0 or 1. Actions are
//! `0=up`, `1=right`, `2=down`, `3=left`. Walls and board edges block movement;
//! entering the goal or a hazard terminates with reward 1 or -1. Other moves,
//! including blocked moves, receive `step_cost`. The catalog applies a 100-step
//! time limit. This is a crate-native contract, with no upstream observation or
//! seeded-trajectory parity claim.

use std::any;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput, ResetOptions,
    ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use crate::catalog::options;
use crate::classic_control;
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::lanes::{self, LaneDynamics, LaneStep};
use crate::classic_control::{DiscreteAction, Observation, RenderSize, impl_classic_config};

/// Registration ID for the native 5-by-5 GridWorld environment.
pub const GRID_WORLD_ID: &str = "rs/toy_text/grid_world";
/// Maximum number of steps advertised for a GridWorld episode.
pub const GRID_WORLD_MAX_EPISODE_STEPS: u64 = 100;

const WIDTH: usize = 5;
const HEIGHT: usize = 5;
const CELLS: &[u8; WIDTH * HEIGHT] = b"S...#.#..H...#.#..H.....G";
const OBSERVATION_LEN: usize = 5 * WIDTH * HEIGHT;

/// Parameters controlling stochastic movement and the cost of non-terminal steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridWorldParams {
    /// Total probability of taking either perpendicular direction instead of the chosen action.
    pub slipperiness: f64,
    /// Reward for every step that does not enter the goal or a hazard, including blocked moves.
    pub step_cost: f64,
}

impl Default for GridWorldParams {
    fn default() -> Self {
        Self {
            slipperiness: 0.0,
            step_cost: -0.01,
        }
    }
}

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("slipperiness", ParamKind::F64, 0.0, (0.0, 1.0))
        .with_default_range(0.0, 1.0)
        .with_doc("total probability of taking either perpendicular direction"),
    ParamField::new("step_cost", ParamKind::F64, -0.01, (-1.0, 0.0))
        .with_default_range(-0.1, 0.0)
        .with_doc("reward for non-terminal steps, including blocked movement"),
];

impl EnvParams for GridWorldParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.slipperiness, self.step_cost]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        let [slipperiness, step_cost] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "GridWorld parameters need exactly 2 values [slipperiness, step_cost], got {}",
                values.len()
            )));
        };
        Ok(Self {
            slipperiness: *slipperiness,
            step_cost: *step_cost,
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if !self.slipperiness.is_finite() || !(0.0..=1.0).contains(&self.slipperiness) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "GridWorld slipperiness must be finite and within [0, 1], got {}",
                self.slipperiness
            )));
        }
        if !self.step_cost.is_finite() || !(-1.0..=0.0).contains(&self.step_cost) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "GridWorld step_cost must be finite and within [-1, 0], got {}",
                self.step_cost
            )));
        }
        Ok(())
    }
}

/// A position in the fixed row-major 5x5 map.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GridWorldState {
    /// Cell index in `row * 5 + column` order, from 0 through 24.
    pub position: usize,
}

impl GridWorldState {
    /// Creates a state at the given row-major cell index.
    #[must_use]
    pub const fn new(position: usize) -> Self {
        Self { position }
    }

    /// Encodes `position` as the public `[5, 5, 5]` plane observation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `position` is outside `0..25` or
    /// names a wall cell.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        if self.position >= CELLS.len() || CELLS[self.position] == b'#' {
            return Err(GymnasiumError::ValueError(format!(
                "GridWorld position must be a non-wall index in 0..25, got {}",
                self.position
            )));
        }
        TensorLike::from_shape_vec(
            &[5, HEIGHT, WIDTH],
            encode_observation(self.position).to_vec(),
        )
    }
}

impl ClassicState for GridWorldState {
    type Params = GridWorldParams;
    const ENV_NAME: &'static str = "GridWorld";
    const FIELD_NAMES: &'static [&'static str] = &["position"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [position] = values else { return None };
        if !position.is_finite()
            || *position < 0.0
            || *position >= CELLS.len() as f64
            || position.fract() != 0.0
        {
            return None;
        }
        let state = Self::new(*position as usize);
        (CELLS[state.position] != b'#').then_some(state)
    }

    fn validate(&self, _params: &GridWorldParams) -> GymnasiumResult<()> {
        if self.position >= CELLS.len() || CELLS[self.position] == b'#' {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "GridWorld initial_state position must be a non-wall index in 0..25, got {}",
                self.position
            )));
        }
        Ok(())
    }
}

/// Construction options for [`GridWorldEnv`].
#[derive(Clone, Debug, Default)]
pub struct GridWorldConfig {
    /// Optional seed for reproducible slippery movement.
    pub seed: Option<u64>,
    /// Rendering mode selected for the environment.
    pub render_mode: RenderMode,
    /// Optional pinned non-wall position used on every ordinary reset. Defaults to cell 0.
    pub initial_state: Option<GridWorldState>,
    /// Movement slipperiness and non-terminal step reward.
    pub params: GridWorldParams,
}

impl_classic_config!(GridWorldConfig, GridWorldState, GridWorldParams);

/// Native 5-by-5 GridWorld environment.
#[derive(Debug)]
pub struct GridWorldEnv {
    cfg: GridWorldConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<GridWorldState>,
}

impl GridWorldEnv {
    /// Returns the current cell state, if the environment was reset.
    #[must_use]
    pub const fn state(&self) -> Option<GridWorldState> {
        self.state
    }

    /// Construct a one-element action tensor: 0 up, 1 right, 2 down, 3 left.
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
            .with_max_episode_steps(GRID_WORLD_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(100))?
            .with_reward_range(Some(-1.0), Some(1.0))
            .map(classic_control::finish_spec)
    }

    /// Build a scene from the fixed-map observation and optional parameter vector.
    /// Returns `None` for malformed map planes, agent planes, or parameters.
    #[must_use]
    pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
        let position = decode_observation(observation)?;
        let params = match params {
            Some(values) => GridWorldParams::from_values_checked(values).ok()?,
            None => GridWorldParams::default(),
        };
        Some(draw_scene(position, &params))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<GridWorldState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned {
            Some(state) => {
                state.validate(&self.cfg.params)?;
                state
            }
            None => self
                .cfg
                .initial_state
                .unwrap_or_else(|| GridWorldState::new(0)),
        };
        self.state = Some(state);
        Ok(ResetReturn {
            observation: state.observation()?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn render_text(&self) -> String {
        let mut result = String::from("GridWorld\n");
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let position = row * WIDTH + col;
                result.push(
                    if self.state.is_some_and(|state| state.position == position) {
                        '@'
                    } else {
                        char::from(CELLS[position])
                    },
                );
            }
            result.push('\n');
        }
        result
    }
}

impl Env for GridWorldEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = GridWorldConfig;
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
        contract::validate_params_and_state::<GridWorldState>(&cfg.params, cfg.initial_state)?;
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(4)?,
            observation_space: BoxSpace::new_identical_bounds(vec![5, HEIGHT, WIDTH], 0.0, 1.0)?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action =
            classic_control::extract_discrete_action(&self.action_space, &action, "GridWorld")?;
        let raw = [action];
        <Self as LaneDynamics>::admit_action(&self.cfg.params, &raw)?;
        let state = self
            .state
            .ok_or_else(|| classic_control::step_before_reset("GridWorld"))?;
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
        contract::decode_reset_request::<Self, GridWorldState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) = contract::decode_reset_request::<Self, GridWorldState>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        classic_control::render_frame(
            &self.cfg.render_mode,
            "GridWorld",
            RenderSize::Fixed {
                width: 500,
                height: 500,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| classic_control::scene_before_reset("GridWorld"))?;
                Ok(draw_scene(state.position, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(10)
    }
}

impl ParameterizedEnv for GridWorldEnv {
    type Params = GridWorldParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        params.validate()?;
        GridWorldState::validate_values(initial_state, params)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        params.validate()?;
        self.cfg.params = params;
        Ok(())
    }
}

impl LaneDynamics for GridWorldEnv {
    type Params = GridWorldParams;
    type State = GridWorldState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "GridWorld";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[5, HEIGHT, WIDTH];
    const OBSERVATION_LEN: usize = OBSERVATION_LEN;
    const LANE_STEP_NS: u64 = 23;

    fn validate_construction(params: &Self::Params) -> GymnasiumResult<()> {
        params.validate()
    }

    fn admit_action(_params: &Self::Params, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete("GridWorld", 4, action)
    }

    fn sample_state(_params: &Self::Params, _rng: &mut StdRng) -> Self::State {
        GridWorldState::new(0)
    }

    fn step_lane(
        params: &Self::Params,
        state: Self::State,
        _memory: &mut (),
        action: &[usize],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<Self::State>> {
        let [action] = action else {
            return Err(GymnasiumError::ValueError(
                "GridWorld action must have 1 element".into(),
            ));
        };
        if is_terminal(state.position) {
            return Ok(LaneStep {
                state,
                reward: 0.0,
                terminated: true,
            });
        }
        let actual = sample_direction(*action, params.slipperiness, rng);
        let position = move_agent(state.position, actual);
        let terminal_reward = match CELLS[position] {
            b'G' => Some(1.0),
            b'H' => Some(-1.0),
            _ => None,
        };
        Ok(LaneStep {
            state: GridWorldState::new(position),
            reward: terminal_reward.unwrap_or(params.step_cost) as f32,
            terminated: terminal_reward.is_some(),
        })
    }

    fn write_observation(_params: &Self::Params, state: &Self::State, out: &mut [f32]) {
        out.copy_from_slice(&encode_observation(state.position));
    }

    fn scene(params: &Self::Params, state: &Self::State) -> Scene {
        draw_scene(state.position, params)
    }

    fn frame_rate(_params: &Self::Params) -> u32 {
        10
    }
}

fn sample_direction(action: usize, slipperiness: f64, rng: &mut StdRng) -> usize {
    use rand::RngExt;

    if slipperiness == 0.0 {
        return action;
    }
    let draw = rng.random_range(0.0..1.0);
    if draw < 1.0 - slipperiness {
        action
    } else if draw < 1.0 - slipperiness / 2.0 {
        perpendicular(action).counterclockwise
    } else {
        perpendicular(action).clockwise
    }
}

/// The two moves at right angles to an action, named by the turn that reaches each.
#[derive(Clone, Copy, Debug)]
struct Perpendicular {
    counterclockwise: usize,
    clockwise: usize,
}

fn perpendicular(action: usize) -> Perpendicular {
    let (counterclockwise, clockwise) = match action {
        0 => (3, 1),
        1 => (0, 2),
        2 => (1, 3),
        3 => (2, 0),
        _ => (action, action),
    };
    Perpendicular {
        counterclockwise,
        clockwise,
    }
}

fn move_agent(position: usize, action: usize) -> usize {
    let row = position / WIDTH;
    let col = position % WIDTH;
    let (next_row, next_col) = match action {
        0 => (row.saturating_sub(1), col),
        1 => (row, (col + 1).min(WIDTH - 1)),
        2 => ((row + 1).min(HEIGHT - 1), col),
        3 => (row, col.saturating_sub(1)),
        _ => (row, col),
    };
    let next = next_row * WIDTH + next_col;
    if CELLS[next] == b'#' { position } else { next }
}

fn is_terminal(position: usize) -> bool {
    matches!(CELLS[position], b'H' | b'G')
}

fn encode_observation(position: usize) -> [f32; OBSERVATION_LEN] {
    let mut values = [0.0; OBSERVATION_LEN];
    for (index, cell) in CELLS.iter().enumerate() {
        values[index] = f32::from(*cell == b'#');
        values[WIDTH * HEIGHT + index] = f32::from(*cell == b'H');
        values[2 * WIDTH * HEIGHT + index] = f32::from(*cell == b'G');
        values[3 * WIDTH * HEIGHT + index] = f32::from(*cell == b'S');
    }
    if position < CELLS.len() {
        values[4 * WIDTH * HEIGHT + position] = 1.0;
    }
    values
}

fn decode_observation(observation: &[f32]) -> Option<usize> {
    if observation.len() != OBSERVATION_LEN || observation.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let plane_size = WIDTH * HEIGHT;
    for (plane, cell_kind) in [(0, b'#'), (1, b'H'), (2, b'G'), (3, b'S')] {
        for (index, cell) in CELLS.iter().enumerate() {
            let value = observation[plane * plane_size + index];
            if value != f32::from(*cell == cell_kind) {
                return None;
            }
        }
    }
    let agent = &observation[4 * plane_size..];
    let mut position = None;
    for (index, value) in agent.iter().enumerate() {
        if *value == 1.0 {
            if position.replace(index).is_some() || CELLS[index] == b'#' {
                return None;
            }
        } else if *value != 0.0 {
            return None;
        }
    }
    position
}

fn draw_scene(position: usize, _params: &GridWorldParams) -> Scene {
    let mut primitives = Vec::with_capacity(2 * WIDTH * HEIGHT + 1);
    for (index, cell) in CELLS.iter().enumerate() {
        let color = match cell {
            b'#' => [50, 58, 72, 255],
            b'H' => [195, 65, 65, 255],
            b'G' => [55, 170, 90, 255],
            b'S' => [120, 190, 235, 255],
            _ => [225, 235, 242, 255],
        };
        primitives.push(Primitive::Rect {
            x: (index % WIDTH) as f32 * 0.4 - 0.8,
            y: 0.8 - (index / WIDTH) as f32 * 0.4,
            width: 0.38,
            height: 0.38,
            color,
        });
    }
    primitives.push(Primitive::Circle {
        x: (position % WIDTH) as f32 * 0.4 - 0.8,
        y: 0.8 - (position / WIDTH) as f32 * 0.4,
        radius: 0.1,
        color: [235, 90, 55, 255],
    });
    Scene {
        primitives,
        aspect_ratio: 1.0,
    }
}

/// Stateless scene entry point. Rejects any observation that does not contain the exact
/// published map planes and one unique, non-wall agent cell.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    GridWorldEnv::scene_from_observation(observation, params)
}

/// Registers [`GridWorldEnv`] under [`GRID_WORLD_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`GridWorldEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<GridWorldEnv>(GridWorldEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use gymnasium_core::InfoValue;

    use super::*;

    fn assert_steps_equal(a: StepReturn<GridWorldEnv>, b: StepReturn<GridWorldEnv>) {
        assert_eq!(a.observation, b.observation);
        assert_eq!(a.reward, b.reward);
        assert_eq!(a.terminated, b.terminated);
        assert_eq!(a.truncated, b.truncated);
        assert_eq!(a.info, b.info);
    }

    fn env(params: GridWorldParams, seed: u64) -> GridWorldEnv {
        GridWorldEnv::new(GridWorldConfig {
            seed: Some(seed),
            params,
            ..Default::default()
        })
        .unwrap()
    }

    fn step(env: &mut GridWorldEnv, action: usize) -> StepReturn<GridWorldEnv> {
        env.step(GridWorldEnv::action(action).unwrap()).unwrap()
    }

    #[test]
    fn safe_route_reaches_goal_with_expected_rewards() {
        let mut world = env(GridWorldParams::default(), 1);
        world.reset().unwrap();
        for action in [2, 2, 1, 1, 2, 2, 1] {
            let result = step(&mut world, action);
            assert!(!result.terminated);
            assert_eq!(result.reward, -0.01);
        }
        let goal = step(&mut world, 1);
        assert_eq!(world.state(), Some(GridWorldState::new(24)));
        assert!(goal.terminated);
        assert_eq!(goal.reward, 1.0);
        let absorbed_goal = step(&mut world, 3);
        assert_eq!(absorbed_goal.reward, 0.0);
        assert!(absorbed_goal.terminated);
    }

    #[test]
    fn entering_goal_and_hazard_terminate_with_distinct_rewards() {
        let mut world = env(GridWorldParams::default(), 2);
        world
            .reset_with(ResetOptions::new().with_initial_state(vec![23.0]))
            .unwrap();
        let goal = step(&mut world, 1);
        assert_eq!(goal.reward, 1.0);
        assert!(goal.terminated);

        world
            .reset_with(ResetOptions::new().with_initial_state(vec![8.0]))
            .unwrap();
        let hazard = step(&mut world, 1);
        assert_eq!(world.state(), Some(GridWorldState::new(9)));
        assert_eq!(hazard.reward, -1.0);
        assert!(hazard.terminated);
    }

    #[test]
    fn walls_and_edges_block_without_changing_the_step_reward() {
        let mut world = env(GridWorldParams::default(), 3);
        world.reset().unwrap();
        assert_eq!(step(&mut world, 0).reward, -0.01);
        assert_eq!(world.state(), Some(GridWorldState::new(0)));
        world
            .reset_with(ResetOptions::new().with_initial_state(vec![5.0]))
            .unwrap();
        assert_eq!(step(&mut world, 1).reward, -0.01);
        assert_eq!(world.state(), Some(GridWorldState::new(5)));
    }

    #[test]
    fn slippery_actions_have_only_intended_or_perpendicular_outcomes() {
        let mut world = env(
            GridWorldParams {
                slipperiness: 1.0,
                step_cost: -0.01,
            },
            4,
        );
        world.reset().unwrap();
        for _ in 0..64 {
            world.reset().unwrap();
            let _ = step(&mut world, 1);
            assert!(matches!(world.state().unwrap().position, 0 | 1 | 5));
        }
    }

    #[test]
    fn seeded_slips_replay_and_invalid_resets_are_atomic() {
        let params = GridWorldParams {
            slipperiness: 0.7,
            step_cost: -0.02,
        };
        let mut a = env(params, 42);
        let mut b = env(params, 42);
        a.reset().unwrap();
        b.reset().unwrap();
        for action in [1, 2, 1, 2, 1, 1, 2] {
            let action = GridWorldEnv::action(action).unwrap();
            assert_steps_equal(a.step(action.clone()).unwrap(), b.step(action).unwrap());
        }
        let before_state = a.state();
        let before_params = *a.params();
        let invalid = ResetOptions::new()
            .with_seed(99)
            .with_params(BTreeMap::from([(
                "step_cost".to_string(),
                InfoValue::F64(-0.5),
            )]))
            .with_initial_state(vec![4.0]);
        assert!(a.reset_with(invalid).is_err());
        assert_eq!(a.state(), before_state);
        assert_eq!(*a.params(), before_params);
        let action = GridWorldEnv::action(2).unwrap();
        assert_steps_equal(a.step(action.clone()).unwrap(), b.step(action).unwrap());
    }

    #[test]
    fn scene_decoder_requires_exact_map_and_one_agent() {
        let mut world = env(GridWorldParams::default(), 5);
        let observation = world.reset().unwrap().observation;
        let encoded = observation.as_slice().unwrap();
        assert!(scene_from_observation(encoded, None).is_some());
        assert!(scene_from_observation(&encoded[..encoded.len() - 1], None).is_none());
        let mut invalid = encoded.to_vec();
        invalid[WIDTH - 1] = 0.0;
        assert!(scene_from_observation(&invalid, None).is_none());
        let mut duplicate_agent = encoded.to_vec();
        duplicate_agent[4 * WIDTH * HEIGHT + 1] = 1.0;
        assert!(scene_from_observation(&duplicate_agent, None).is_none());
    }
}
