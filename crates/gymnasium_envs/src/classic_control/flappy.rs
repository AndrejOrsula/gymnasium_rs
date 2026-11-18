//! Host Flappy: the CPU twin of the device-resident environment in `flappy_cubecl` (built with
//! the `cubecl-wgpu` or `cubecl-cpu` feature).
//!
//! The dynamics, collision test, reward, and `[1, 16, 16]` single-frame observation are the
//! resident kernels' (`flappy_autoreset_step`, `render_flappy`), evaluated in `f64` on the host
//! from the same [`FlappyParams`] owner. The two share a catalog row, so they share its schemas:
//! the observation is one honest frame, and velocity is recoverable only by stacking frames.
//!
//! What differs is the random stream. The kernel draws pipe gaps from an in-kernel murmur3 hash
//! keyed on `(seed, lane, episode, respawn serial)`; this environment draws them from the seeded
//! [`rand::rngs::StdRng`] every other host environment uses. Given the same state, parameters, and
//! actions the two step identically up to `f32` rounding until a pipe respawns; the respawned pipe
//! enters at the same column, but its gap comes from a different random stream, so from then on
//! the two diverge. Given the same seed they lay out different levels.
//!
//! Neither environment truncates by itself. The registry row's 500-step cap is a `TimeLimit`
//! applied by `make`; the resident kernel has no step counter, so a resident episode runs until
//! a collision, as resident CartPole does.

use std::any;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::{BoxBounds, BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvSpec, GymnasiumResult, Info, Registry, RenderMode, RenderOutput, ResetOptions,
    ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

pub use super::FLAPPY_ID;
use super::contract::{self, ClassicState, MAGNITUDE_MAX};
use super::flappy_params::{
    BIRD_COLUMN, BIRD_HALF_EXTENT, FlappyParams, PIPE_HALF_WIDTH, PIPE_RESPAWN_X, SPAWN_Y,
    STEP_REWARD, WORLD_HEIGHT,
};
use super::lanes::{LaneDynamics, LaneStep};
use super::{
    DiscreteAction, Observation, RenderSize, actions, impl_classic_config,
    impl_classic_parameterized, lifecycle, render, validation,
};
/// Episode limit applied by the registry wrapper; the bare environment does not truncate.
pub const FLAPPY_MAX_EPISODE_STEPS: u64 = 500;

/// Edge of the square observation frame, in pixels; one pixel per world unit.
const FRAME: usize = WORLD_HEIGHT as usize;
// `pixels_into` keeps one bit per column in a `u32`.
const _: () = assert!(FRAME <= 32, "Flappy pixel columns must fit the u32 mask");
/// Largest bird speed an initial state may carry; matches the schema's magnitude domain.
const MAX_INITIAL_SPEED: f64 = MAGNITUDE_MAX;

/// Flappy's state, in world units, laid out as the resident kernel packs one lane's row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlappyState {
    /// Bird row, `0` at the top of the frame.
    pub bird_y: f64,
    /// Bird vertical velocity, positive downward.
    pub bird_vy: f64,
    /// Column of the pipe's centre.
    pub pipe_x: f64,
    /// Row of the gap's centre.
    pub gap_y: f64,
}

impl FlappyState {
    /// Creates a Flappy state from the bird and pipe coordinates and bird velocity.
    #[must_use]
    pub const fn new(bird_y: f64, bird_vy: f64, pipe_x: f64, gap_y: f64) -> Self {
        Self {
            bird_y,
            bird_vy,
            pipe_x,
            gap_y,
        }
    }

    /// Decode one packed `[bird_y, bird_vy, pipe_x, gap_y]` state row.
    pub(crate) fn from_obs(obs: &[f32]) -> Option<Self> {
        let [bird_y, bird_vy, pipe_x, gap_y] = <[f32; 4]>::try_from(obs).ok()?;
        Some(Self::new(
            f64::from(bird_y),
            f64::from(bird_vy),
            f64::from(pipe_x),
            f64::from(gap_y),
        ))
    }

    /// The single frame the policy sees, row-major: `1.0` on the bird and the pipe, `0.0`
    /// elsewhere, under exactly the tests `render_flappy` applies per pixel.
    #[must_use]
    pub fn pixels(self, params: &FlappyParams) -> Vec<f32> {
        let mut frame = vec![0.0; FRAME * FRAME];
        self.pixels_into(params, &mut frame);
        frame
    }

    /// [`Self::pixels`] written over `frame` (`16 * 16` values), every pixel assigned.
    fn pixels_into(self, params: &FlappyParams, frame: &mut [f32]) {
        // Each test reads only its pixel's row or only its column, so evaluate the column tests
        // once per frame, as one bit per column, and the row tests once per row.
        fn column_mask(hit: impl Fn(f64) -> bool) -> u32 {
            (0..FRAME).fold(0_u32, |mask, col| {
                mask | (u32::from(hit(col as f64)) << col)
            })
        }
        let bird_cols = column_mask(|col| (col - BIRD_COLUMN).abs() < BIRD_HALF_EXTENT);
        let pipe_cols = column_mask(|col| (col - self.pipe_x).abs() < PIPE_HALF_WIDTH);
        for (row, line) in frame.as_chunks_mut::<FRAME>().0.iter_mut().enumerate() {
            let r = row as f64;
            let in_gap = r >= self.gap_y - params.gap_half_height
                && r <= self.gap_y + params.gap_half_height;
            let bird_row = (r - self.bird_y).abs() < BIRD_HALF_EXTENT;
            let lit = if bird_row { bird_cols } else { 0 } | if in_gap { 0 } else { pipe_cols };
            for (col, pixel) in line.iter_mut().enumerate() {
                *pixel = if (lit >> col) & 1 == 1 { 1.0 } else { 0.0 };
            }
        }
    }

    /// The `[1, 16, 16]` pixel observation of this state under `params`.
    ///
    /// # Errors
    ///
    /// Propagates [`TensorLike::from_shape_vec`] errors; the frame always holds the `16 * 16`
    /// values the shape declares, so this does not fail in practice.
    pub fn observation(self, params: &FlappyParams) -> GymnasiumResult<Observation> {
        TensorLike::from_shape_vec(&[1, FRAME, FRAME], self.pixels(params))
    }
}

impl ClassicState for FlappyState {
    type Params = FlappyParams;
    const ENV_NAME: &'static str = "Flappy";
    const FIELD_NAMES: &'static [&'static str] = &["bird_y", "bird_vy", "pipe_x", "gap_y"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [bird_y, bird_vy, pipe_x, gap_y] = values else {
            return None;
        };
        Some(Self::new(*bird_y, *bird_vy, *pipe_x, *gap_y))
    }

    /// Positions inside the frame, velocity finite; the frame is not a parameter, so `params`
    /// constrains nothing here.
    fn validate(&self, _params: &FlappyParams) -> GymnasiumResult<()> {
        validation::validate_state_field("Flappy", "bird_y", self.bird_y, 0.0..=WORLD_HEIGHT)?;
        validation::validate_state_field(
            "Flappy",
            "bird_vy",
            self.bird_vy,
            -MAX_INITIAL_SPEED..=MAX_INITIAL_SPEED,
        )?;
        validation::validate_state_field("Flappy", "pipe_x", self.pipe_x, 0.0..=PIPE_RESPAWN_X)?;
        validation::validate_state_field("Flappy", "gap_y", self.gap_y, 0.0..=WORLD_HEIGHT)
    }
}

/// Seed, rendering and initial-state choices for [`FlappyEnv`].
#[derive(Clone, Debug, Default)]
pub struct FlappyConfig {
    /// Seed for the environment's reproducible host reset and respawn draws.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<FlappyState>,
    /// Physics and level distribution, owned by [`FlappyParams`].
    pub params: FlappyParams,
}

impl FlappyConfig {
    /// Replace the whole parameter set.
    #[must_use]
    pub fn with_params(mut self, params: FlappyParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(FlappyConfig, FlappyState, FlappyParams);

/// Host-executed Flappy environment with a single-frame pixel observation.
#[derive(Debug)]
pub struct FlappyEnv {
    cfg: FlappyConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<FlappyState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl FlappyEnv {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<FlappyState> {
        self.state
    }

    /// Build the one-element discrete action tensor holding `action`.
    ///
    /// # Errors
    ///
    /// Propagates [`TensorLike::from_shape_vec`] errors; the shape is always `[1]`, so this does
    /// not fail in practice. `action` is not checked against the action space here;
    /// [`Env::step`] refuses an out-of-range action.
    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        actions::discrete_action(action)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_max_episode_steps`] and
    /// [`EnvSpec::with_reward_range`]. The inputs are fixed values that satisfy them, so this does
    /// not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(FLAPPY_ID, any::type_name::<Self>())?
            .with_max_episode_steps(FLAPPY_MAX_EPISODE_STEPS)?
            // One decision per rendered frame, at the row's 30 frames per second.
            .with_decision_interval(Duration::from_secs_f64(1.0 / 30.0))?
            .with_reward_range(Some(STEP_REWARD), Some(STEP_REWARD))
            .map(render::finish_spec)
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<FlappyState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned.or(self.cfg.initial_state) {
            Some(state) => {
                state.validate(&self.cfg.params)?;
                state
            }
            None => sample_initial_state(&self.cfg.params, &mut self.rng),
        };
        self.state = Some(state);
        self.ended = false;

        Ok(ResetReturn {
            observation: state.observation(&self.cfg.params)?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn render_text(&self) -> String {
        let Some(state) = self.state else {
            return lifecycle::needs_reset_text("Flappy");
        };
        let mut text = format!(
            "Flappy bird_y={:.6} bird_vy={:.6} pipe_x={:.6} gap_y={:.6}",
            state.bird_y, state.bird_vy, state.pipe_x, state.gap_y
        );
        let mut frame = [0.0; FRAME * FRAME];
        state.pixels_into(&self.cfg.params, &mut frame);
        for line in frame.as_chunks::<FRAME>().0 {
            text.push('\n');
            text.extend(
                line.iter()
                    .map(|&pixel| if pixel > 0.0 { '#' } else { '.' }),
            );
        }
        text
    }
}

impl Env for FlappyEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = FlappyConfig;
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

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;

        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new(
                vec![1, FRAME, FRAME],
                BoxBounds::Identical((0.0, 1.0)),
            )?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = actions::extract_discrete_action(&self.action_space, &action, "Flappy")?;
        let state = self
            .state
            .ok_or_else(|| lifecycle::step_before_reset("Flappy"))?;

        // A finished episode absorbs: the terminal state is held and pays nothing.
        if self.ended {
            return Ok(StepReturn {
                observation: state.observation(&self.cfg.params)?,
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
            observation: step.state.observation(&self.cfg.params)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_reset_request::<Self, FlappyState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let (pinned, tag) = contract::decode_reset_request::<Self, FlappyState>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            "Flappy",
            RenderSize::AspectAtHeight { height: 400 },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset("Flappy"))?;
                Ok(super::visual::flappy_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl_classic_parameterized! {
    /// Flappy's parameters, through the shared contract.
    FlappyEnv, FlappyState, FlappyParams
}

/// One uniform gap centre in `[low, low + span)`, the kernel's `hash_draw` range. A zero span
/// is a fixed gap, which `random_range` would refuse as an empty range.
fn draw_gap(params: &FlappyParams, rng: &mut StdRng) -> f64 {
    use rand::RngExt;

    params.gap_draw_low + params.gap_draw_span * rng.random::<f64>()
}

fn sample_initial_state(params: &FlappyParams, rng: &mut StdRng) -> FlappyState {
    FlappyState::new(SPAWN_Y, 0.0, PIPE_RESPAWN_X, draw_gap(params, rng))
}

/// Flappy's per-lane dynamics, shared with [`super::batch::HostBatchEnv`].
impl LaneDynamics for FlappyEnv {
    type Params = FlappyParams;
    type State = FlappyState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "Flappy";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[1, FRAME, FRAME];
    const OBSERVATION_LEN: usize = FRAME * FRAME;
    const LANE_STEP_NS: u64 = 57;

    fn validate_construction(params: &FlappyParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<FlappyState>(params, None)
    }

    fn admit_action(_params: &FlappyParams, action: &[usize]) -> GymnasiumResult<()> {
        super::lanes::admit_discrete("Flappy", 2, action)
    }

    fn sample_state(params: &FlappyParams, rng: &mut StdRng) -> FlappyState {
        sample_initial_state(params, rng)
    }

    /// Infallible: the only draw is a respawned pipe's gap.
    fn step_lane(
        params: &FlappyParams,
        state: FlappyState,
        _memory: &mut (),
        action: &[usize],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<FlappyState>> {
        // `flappy_autoreset_step`, line for line: a flap assigns the velocity, otherwise gravity
        // accrues; the pipe scrolls and respawns with a fresh gap once it leaves the frame.
        let bird_vy = if action[0] == 1 {
            params.flap_velocity
        } else {
            state.bird_vy + params.gravity
        };
        let bird_y = state.bird_y + bird_vy;
        let scrolled = state.pipe_x - params.scroll_speed;
        let (pipe_x, gap_y) = if scrolled < 0.0 {
            (PIPE_RESPAWN_X, draw_gap(params, rng))
        } else {
            (scrolled, state.gap_y)
        };

        let in_pipe_band = (pipe_x - BIRD_COLUMN).abs() < PIPE_HALF_WIDTH;
        let outside_gap =
            bird_y < gap_y - params.gap_half_height || bird_y > gap_y + params.gap_half_height;
        let out_of_frame = !(0.0..=WORLD_HEIGHT).contains(&bird_y);
        let terminated = (in_pipe_band && outside_gap) || out_of_frame;

        let next = FlappyState::new(bird_y, bird_vy, pipe_x, gap_y);
        Ok(LaneStep {
            state: next,
            reward: STEP_REWARD as f32,
            terminated,
        })
    }

    fn write_observation(params: &FlappyParams, state: &FlappyState, out: &mut [f32]) {
        state.pixels_into(params, out);
    }

    fn frame_rate(_params: &FlappyParams) -> u32 {
        30
    }

    fn scene(params: &FlappyParams, state: &FlappyState) -> Scene {
        super::visual::flappy_scene(*state, params)
    }
}

/// Register [`FlappyEnv`] in `registry` under [`FlappyEnv::spec`].
///
/// # Errors
///
/// Returns
/// [`GymnasiumError::RegistrationError`](gymnasium_core::GymnasiumError::RegistrationError) if
/// the canonical ID is already registered in `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<FlappyEnv>(FlappyEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::Space;

    use super::*;

    fn env(state: FlappyState) -> FlappyEnv {
        let mut env = FlappyEnv::new(
            FlappyConfig::default()
                .with_seed(7)
                .with_initial_state(state),
        )
        .expect("valid Flappy test state");
        env.reset().expect("Flappy test environment reset");
        env
    }

    fn step(env: &mut FlappyEnv, action: usize) -> StepReturn<FlappyEnv> {
        env.step(FlappyEnv::action(action).expect("valid discrete Flappy action"))
            .expect("Flappy test step succeeds")
    }

    #[test]
    fn flap_assigns_the_velocity_and_gravity_accrues_otherwise() {
        let mut env = env(FlappyState::new(8.0, 0.0, 16.0, 8.0));
        step(&mut env, 0);
        assert_eq!(env.state(), Some(FlappyState::new(8.5, 0.5, 15.0, 8.0)));
        step(&mut env, 1);
        assert_eq!(env.state(), Some(FlappyState::new(6.5, -2.0, 14.0, 8.0)));
    }

    #[test]
    fn the_pipe_respawns_at_the_right_edge_with_a_gap_in_the_draw_range() {
        let mut env = env(FlappyState::new(8.0, 0.0, 0.5, 8.0));
        let out = step(&mut env, 1);
        let state = env.state().expect("Flappy state exists after a step");
        assert_eq!(state.pipe_x, PIPE_RESPAWN_X);
        assert!((3.0..13.0).contains(&state.gap_y), "{}", state.gap_y);
        assert!(!out.terminated);
    }

    #[test]
    fn hitting_the_pipe_or_leaving_the_frame_terminates() {
        // Inside the pipe band, above the gap.
        let mut pipe = env(FlappyState::new(2.0, 0.0, 5.0, 10.0));
        assert!(step(&mut pipe, 0).terminated);
        // Inside the band, inside the gap.
        let mut gap = env(FlappyState::new(9.0, 0.0, 5.0, 10.0));
        assert!(!step(&mut gap, 0).terminated);
        // Off the bottom of the frame.
        let mut floor = env(FlappyState::new(15.8, 0.5, 12.0, 8.0));
        assert!(step(&mut floor, 0).terminated);
    }

    #[test]
    fn the_observation_is_one_frame_of_the_bird_and_the_pipe() {
        let env = env(FlappyState::new(8.0, 0.0, 12.0, 8.0));
        let state = env.state().expect("Flappy state exists after reset");
        let frame = state.pixels(&FlappyParams::default());
        let at = |row: usize, col: usize| frame[row * FRAME + col];
        // Bird: columns 3..=5, rows 7..=9.
        assert_eq!(at(8, 4), 1.0);
        assert_eq!(at(7, 3), 1.0);
        assert_eq!(at(8, 6), 0.0);
        // Pipe: columns 11..=13 outside rows 5..=11.
        assert_eq!(at(0, 12), 1.0);
        assert_eq!(at(4, 11), 1.0);
        assert_eq!(at(8, 12), 0.0);
        assert_eq!(at(15, 13), 1.0);
        assert_eq!(at(0, 14), 0.0);
        let obs = state
            .observation(&FlappyParams::default())
            .expect("valid Flappy state produces an observation");
        assert_eq!(obs.shape(), &[1, FRAME, FRAME]);
        assert!(
            Space::check(env.observation_space(), &obs).is_valid(),
            "observation leaves the declared space"
        );
    }

    #[test]
    fn a_zero_width_draw_range_gives_a_fixed_gap() {
        let params = FlappyParams {
            gap_draw_low: 6.0,
            gap_draw_span: 0.0,
            ..FlappyParams::default()
        };
        let mut env = FlappyEnv::new(FlappyConfig::default().with_seed(1).with_params(params))
            .expect("valid fixed-gap Flappy parameters");
        env.reset().expect("Flappy reset succeeds with a fixed gap");
        assert_eq!(
            env.state().expect("Flappy state exists after reset").gap_y,
            6.0
        );
    }

    #[test]
    fn seeded_resets_are_reproducible() {
        let draw = |seed| {
            let mut env = FlappyEnv::new(FlappyConfig::default().with_seed(seed))
                .expect("valid seeded Flappy configuration");
            env.reset().expect("seeded Flappy reset succeeds");
            env.state().expect("Flappy state exists after reset")
        };
        assert_eq!(draw(3), draw(3));
        assert_ne!(draw(3), draw(4));
    }

    #[test]
    fn invalid_initial_states_are_refused() {
        for state in [
            FlappyState::new(-1.0, 0.0, 8.0, 8.0),
            FlappyState::new(8.0, f64::NAN, 8.0, 8.0),
            FlappyState::new(8.0, 0.0, 17.0, 8.0),
            FlappyState::new(8.0, 0.0, 8.0, 16.5),
        ] {
            assert!(FlappyEnv::new(FlappyConfig::default().with_initial_state(state)).is_err());
        }
    }

    #[test]
    fn the_frame_lights_exactly_the_pixels_the_kernel_tests_light() {
        use rand::{RngExt, SeedableRng};
        // `render_flappy`'s per-pixel test, written out pixel by pixel.
        let reference = |state: FlappyState, params: &FlappyParams| -> Vec<f32> {
            let mut frame = Vec::with_capacity(FRAME * FRAME);
            for row in 0..FRAME {
                for col in 0..FRAME {
                    let (r, c) = (row as f64, col as f64);
                    let bird = (c - BIRD_COLUMN).abs() < BIRD_HALF_EXTENT
                        && (r - state.bird_y).abs() < BIRD_HALF_EXTENT;
                    let in_gap = r >= state.gap_y - params.gap_half_height
                        && r <= state.gap_y + params.gap_half_height;
                    let pipe = (c - state.pipe_x).abs() < PIPE_HALF_WIDTH && !in_gap;
                    frame.push(if bird || pipe { 1.0 } else { 0.0 });
                }
            }
            frame
        };
        let mut rng = StdRng::seed_from_u64(11);
        let params = FlappyParams::default();
        // Integer and half-integer positions sit on the strict and inclusive edges of each test.
        let edge = |rng: &mut StdRng| f64::from(rng.random_range(-4_i32..40)) * 0.5;
        for draw in 0..4_000 {
            let state = if draw % 2 == 0 {
                FlappyState::new(edge(&mut rng), 0.0, edge(&mut rng), edge(&mut rng))
            } else {
                FlappyState::new(
                    rng.random_range(-2.0..18.0),
                    0.0,
                    rng.random_range(-2.0..18.0),
                    rng.random_range(-2.0..18.0),
                )
            };
            let expected = reference(state, &params);
            assert_eq!(state.pixels(&params), expected, "{state:?}");
            // Every pixel is assigned, whatever the buffer held before.
            let mut dirty = vec![0.5; FRAME * FRAME];
            state.pixels_into(&params, &mut dirty);
            assert_eq!(dirty, expected, "{state:?}");
        }
    }
}
