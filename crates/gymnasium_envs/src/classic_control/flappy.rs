//! Host Flappy: the CPU twin of [`super::flappy_cubecl`]'s device-resident environment.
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

use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParameterizedEnv, Registry,
    RenderMode, RenderOutput, ResetOptions, ResetReturn, StepReturn,
    backend::TensorLike,
    space::{BoxBounds, BoxSpace, DiscreteSpace},
};
use rand::{RngExt, rngs::StdRng};

use super::flappy_params::{
    BIRD_COLUMN, BIRD_HALF_EXTENT, FLAPPY_PARAM_SCHEMA, FlappyParams, PIPE_HALF_WIDTH,
    PIPE_RESPAWN_X, SPAWN_Y, STEP_REWARD, WORLD_HEIGHT,
};
use super::{
    DiscreteAction, Observation, discrete_action, extract_discrete_action, finish_spec,
    impl_classic_config, render_frame, seeded_rng, validate_state_field,
};

pub use super::FLAPPY_ID;
pub const FLAPPY_MAX_EPISODE_STEPS: u64 = 500;

/// Edge of the square observation frame, in pixels; one pixel per world unit.
const FRAME: usize = WORLD_HEIGHT as usize;
/// Largest bird speed an initial state may carry; matches the schema's magnitude domain.
const MAX_INITIAL_SPEED: f64 = 1.0e6;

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
        // Each test reads only its pixel's row or only its column, so evaluate the column tests
        // once per frame and the row tests once per row.
        let bird_col: [bool; FRAME] =
            std::array::from_fn(|col| (col as f64 - BIRD_COLUMN).abs() < BIRD_HALF_EXTENT);
        let pipe_col: [bool; FRAME] =
            std::array::from_fn(|col| (col as f64 - self.pipe_x).abs() < PIPE_HALF_WIDTH);
        let mut frame = vec![0.0; FRAME * FRAME];
        for (row, line) in frame.chunks_exact_mut(FRAME).enumerate() {
            let r = row as f64;
            let in_gap = r >= self.gap_y - params.gap_half_height
                && r <= self.gap_y + params.gap_half_height;
            let bird_row = (r - self.bird_y).abs() < BIRD_HALF_EXTENT;
            for ((pixel, bird), pipe) in line.iter_mut().zip(bird_col).zip(pipe_col) {
                if (bird && bird_row) || (pipe && !in_gap) {
                    *pixel = 1.0;
                }
            }
        }
        frame
    }

    pub fn observation(self, params: &FlappyParams) -> GymnasiumResult<Observation> {
        TensorLike::from_shape_vec(&[1, FRAME, FRAME], self.pixels(params))
    }
}

#[derive(Clone, Debug)]
pub struct FlappyConfig {
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
    pub initial_state: Option<FlappyState>,
    /// Physics and level distribution, owned by [`FlappyParams`].
    pub params: FlappyParams,
}

impl Default for FlappyConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            params: FlappyParams::default(),
        }
    }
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

pub struct FlappyEnv {
    cfg: FlappyConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<FlappyState>,
}

/// Check one initial state against the frame: positions inside it, velocity finite.
fn validate_flappy_state(state: FlappyState) -> GymnasiumResult<()> {
    validate_state_field("Flappy", "bird_y", state.bird_y, 0.0..=WORLD_HEIGHT)?;
    validate_state_field(
        "Flappy",
        "bird_vy",
        state.bird_vy,
        -MAX_INITIAL_SPEED..=MAX_INITIAL_SPEED,
    )?;
    validate_state_field("Flappy", "pipe_x", state.pipe_x, 0.0..=PIPE_RESPAWN_X)?;
    validate_state_field("Flappy", "gap_y", state.gap_y, 0.0..=WORLD_HEIGHT)
}

fn flappy_state_from_values(values: &[f64]) -> GymnasiumResult<FlappyState> {
    let [bird_y, bird_vy, pipe_x, gap_y] = values else {
        return Err(GymnasiumError::ValueError(format!(
            "Flappy initial_state needs exactly 4 values [bird_y, bird_vy, pipe_x, gap_y], got {}",
            values.len()
        )));
    };
    Ok(FlappyState::new(*bird_y, *bird_vy, *pipe_x, *gap_y))
}

impl FlappyEnv {
    #[must_use]
    pub const fn state(&self) -> Option<FlappyState> {
        self.state
    }

    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        discrete_action(action)
    }

    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(FLAPPY_ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(FLAPPY_MAX_EPISODE_STEPS)?
            .with_reward_range(Some(STEP_REWARD), Some(STEP_REWARD))
            .map(finish_spec)
    }

    /// One uniform gap centre in `[low, low + span)`, the kernel's `hash_draw` range. A zero span
    /// is a fixed gap, which `random_range` would refuse as an empty range.
    fn draw_gap(&mut self) -> f64 {
        let params = self.cfg.params;
        params.gap_draw_low + params.gap_draw_span * self.rng.random::<f64>()
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<FlappyState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned.or(self.cfg.initial_state) {
            Some(state) => {
                validate_flappy_state(state)?;
                state
            }
            None => FlappyState::new(SPAWN_Y, 0.0, PIPE_RESPAWN_X, self.draw_gap()),
        };
        self.state = Some(state);

        let mut info = Info::new();
        let non_default = self.cfg.params.to_non_default_map();
        if !non_default.is_empty() {
            info.insert(
                gymnasium_core::PARAMS_KEY,
                gymnasium_core::InfoValue::Map(non_default),
            );
        }
        if let Some(tag) = tag {
            info.insert(
                gymnasium_core::TAG_KEY,
                gymnasium_core::InfoValue::String(tag.to_string()),
            );
        }

        Ok(ResetReturn {
            observation: state.observation(&self.cfg.params)?,
            info,
        })
    }

    fn render_text(&self) -> String {
        let Some(state) = self.state else {
            return "Flappy <needs reset>".to_string();
        };
        let mut text = format!(
            "Flappy bird_y={:.6} bird_vy={:.6} pipe_x={:.6} gap_y={:.6}",
            state.bird_y, state.bird_vy, state.pipe_x, state.gap_y
        );
        for line in state.pixels(&self.cfg.params).chunks_exact(FRAME) {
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
        FLAPPY_PARAM_SCHEMA.check_values(&cfg.params.to_values())?;
        cfg.params.validate()?;
        if let Some(state) = cfg.initial_state {
            validate_flappy_state(state)?;
        }

        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new(
                vec![1, FRAME, FRAME],
                BoxBounds::Identical((0.0, 1.0)),
            )?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = extract_discrete_action(&self.action_space, &action, "Flappy")?;
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("Flappy step called before reset".to_string())
        })?;

        // `flappy_autoreset_step`, line for line: a flap assigns the velocity, otherwise gravity
        // accrues; the pipe scrolls and respawns with a fresh gap once it leaves the frame.
        let params = self.cfg.params;
        let bird_vy = if action == 1 {
            params.flap_velocity
        } else {
            state.bird_vy + params.gravity
        };
        let bird_y = state.bird_y + bird_vy;
        let scrolled = state.pipe_x - params.scroll_speed;
        let (pipe_x, gap_y) = if scrolled < 0.0 {
            (PIPE_RESPAWN_X, self.draw_gap())
        } else {
            (scrolled, state.gap_y)
        };

        let in_pipe_band = (pipe_x - BIRD_COLUMN).abs() < PIPE_HALF_WIDTH;
        let outside_gap =
            bird_y < gap_y - params.gap_half_height || bird_y > gap_y + params.gap_half_height;
        let out_of_frame = !(0.0..=WORLD_HEIGHT).contains(&bird_y);
        let terminated = (in_pipe_band && outside_gap) || out_of_frame;

        let next = FlappyState::new(bird_y, bird_vy, pipe_x, gap_y);
        self.state = Some(next);
        Ok(StepReturn {
            observation: next.observation(&params)?,
            reward: STEP_REWARD as f32,
            terminated,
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
        options.native_scalar_reset().map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let request = options.native_scalar_reset()?;
        let mut params = self.cfg.params;
        if let Some(map) = request.params {
            params.apply_map(map, true)?;
        }
        let pinned = request
            .initial_state
            .as_deref()
            .map(flappy_state_from_values)
            .transpose()?;
        self.validate_reset_candidate(&params, request.initial_state.as_deref())?;

        if let Some(seed) = request.seed {
            self.rng = seeded_rng(Some(seed));
        }
        if request.params.is_some() {
            // Validated above with the candidate, against these same current parameters.
            self.cfg.params = params;
        }
        self.reset_core_with(pinned, request.tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            "Flappy",
            || self.render_text(),
            || {
                let state = self.state.ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(
                        "Flappy scene render requires reset before render".to_string(),
                    )
                })?;
                Ok(super::visual::flappy_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(30)
    }
}

/// Flappy's parameters, through the shared contract.
impl ParameterizedEnv for FlappyEnv {
    type Params = FlappyParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.validate_params(params)?;
        match initial_state {
            Some(values) => validate_flappy_state(flappy_state_from_values(values)?),
            None => Ok(()),
        }
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<FlappyEnv>(FlappyEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(state: FlappyState) -> FlappyEnv {
        let mut env = FlappyEnv::new(
            FlappyConfig::default()
                .with_seed(7)
                .with_initial_state(state),
        )
        .unwrap();
        env.reset().unwrap();
        env
    }

    fn step(env: &mut FlappyEnv, action: usize) -> StepReturn<FlappyEnv> {
        env.step(FlappyEnv::action(action).unwrap()).unwrap()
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
        let state = env.state().unwrap();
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
        let state = env.state().unwrap();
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
        let obs = state.observation(&FlappyParams::default()).unwrap();
        assert_eq!(obs.shape(), &[1, FRAME, FRAME]);
        assert!(
            gymnasium_core::Space::check(env.observation_space(), &obs).is_valid(),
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
        let mut env =
            FlappyEnv::new(FlappyConfig::default().with_seed(1).with_params(params)).unwrap();
        env.reset().unwrap();
        assert_eq!(env.state().unwrap().gap_y, 6.0);
    }

    #[test]
    fn seeded_resets_are_reproducible() {
        let draw = |seed| {
            let mut env = FlappyEnv::new(FlappyConfig::default().with_seed(seed)).unwrap();
            env.reset().unwrap();
            env.state().unwrap()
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
}
