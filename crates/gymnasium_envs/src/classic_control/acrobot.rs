//! Gymnasium-compatible Acrobot dynamics and configuration.

use std::any;
use std::f64::consts::PI;
use std::time::Duration;

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::acrobot_params::AcrobotParams;
use super::contract::{self, ClassicState};
use super::lanes::{self, LaneDynamics, LaneStep};
use super::{
    DiscreteAction, Observation, RenderSize, actions, impl_classic_config,
    impl_classic_parameterized, lifecycle, numeric, render, validation,
};
use crate::catalog::options;

/// Canonical registry ID for the Rust Acrobot environment.
pub const ACROBOT_ID: &str = "rs/classic_control/acrobot";
/// Episode limit applied by the registry wrapper; bare `step` does not truncate.
pub const ACROBOT_MAX_EPISODE_STEPS: u64 = 500;

// Physics lives in `acrobot_params`, the single owner of every Acrobot constant.

/// Internal Acrobot state: two joint angles and their angular velocities.
///
/// Note the state is 4-dimensional but the observation is 6-dimensional — the
/// two angles are trigonometrically encoded into `(cos, sin)` pairs (matching
/// Gymnasium), which is why this env cannot share the state == observation
/// assumption the other classic-control envs rely on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcrobotState {
    /// First joint angle, in radians.
    pub theta1: f64,
    /// Second joint angle relative to the first link, in radians.
    pub theta2: f64,
    /// First joint angular velocity, in radians per second.
    pub dtheta1: f64,
    /// Second joint angular velocity, in radians per second.
    pub dtheta2: f64,
}

impl AcrobotState {
    /// Creates a state from the two joint angles and angular velocities.
    #[must_use]
    pub const fn new(theta1: f64, theta2: f64, dtheta1: f64, dtheta2: f64) -> Self {
        Self {
            theta1,
            theta2,
            dtheta1,
            dtheta2,
        }
    }

    /// The observation tensor `[cos θ1, sin θ1, cos θ2, sin θ2, θ̇1, θ̇2]` of this state, narrowed
    /// to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the six values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        numeric::observation(self.observation_values())
    }

    /// The six observed values, `[cos θ1, sin θ1, cos θ2, sin θ2, θ̇1, θ̇2]`.
    fn observation_values(self) -> [f64; 6] {
        let (sin_t1, cos_t1) = super::separate_sin_cos(self.theta1);
        let (sin_t2, cos_t2) = super::separate_sin_cos(self.theta2);
        [cos_t1, sin_t1, cos_t2, sin_t2, self.dtheta1, self.dtheta2]
    }
}

impl ClassicState for AcrobotState {
    type Params = AcrobotParams;
    const ENV_NAME: &'static str = "Acrobot";
    const FIELD_NAMES: &'static [&'static str] = &["theta1", "theta2", "dtheta1", "dtheta2"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [theta1, theta2, dtheta1, dtheta2] = values else {
            return None;
        };
        Some(Self::new(*theta1, *theta2, *dtheta1, *dtheta2))
    }

    fn validate(&self, params: &AcrobotParams) -> GymnasiumResult<()> {
        // The joint angles are trig-encoded into the observation, so any finite angle observes
        // in-space; the angular velocities have declared observation-space domains.
        validation::validate_finite_config("Acrobot", "initial_state theta1", self.theta1)?;
        validation::validate_finite_config("Acrobot", "initial_state theta2", self.theta2)?;
        validation::validate_state_field(
            "Acrobot",
            "dtheta1",
            self.dtheta1,
            -params.max_vel_1..=params.max_vel_1,
        )?;
        validation::validate_state_field(
            "Acrobot",
            "dtheta2",
            self.dtheta2,
            -params.max_vel_2..=params.max_vel_2,
        )
    }
}

/// Construction and reset settings for [`AcrobotEnv`].
#[derive(Clone, Debug, Default)]
pub struct AcrobotConfig {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<AcrobotState>,
    /// Physics, reset distribution, and declared bounds, owned by [`AcrobotParams`].
    pub params: AcrobotParams,
}

impl AcrobotConfig {
    /// Replace the whole parameter set.
    #[must_use]
    pub fn with_params(mut self, params: AcrobotParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(AcrobotConfig, AcrobotState, AcrobotParams);

/// Scalar Rust Acrobot environment with a four-value state and six-value observation.
#[derive(Debug)]
pub struct AcrobotEnv {
    cfg: AcrobotConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<AcrobotState>,
}

impl AcrobotEnv {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<AcrobotState> {
        self.state
    }

    /// Build the one-element discrete action tensor holding `action`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice. `action` is not checked
    /// against the action space here; [`Env::step`] refuses an out-of-range action.
    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        actions::discrete_action(action)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_max_episode_steps`],
    /// [`EnvSpec::with_reward_threshold`], [`EnvSpec::with_decision_interval`] and
    /// [`EnvSpec::with_reward_range`]. The inputs are fixed values that satisfy them, so this does
    /// not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(ACROBOT_ID, any::type_name::<Self>())?
            .with_options(
                options::options_for::<Self>(),
                options::options_role_for::<Self>(),
            )
            .with_max_episode_steps(ACROBOT_MAX_EPISODE_STEPS)?
            // Gymnasium's registered `reward_threshold` for the same task.
            .with_reward_threshold(-100.0)?
            .with_decision_interval(Duration::from_millis(200))?
            .with_reward_range(Some(-1.0), Some(0.0))
            .map(render::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.dt))
    }

    /// Draws in `f64` and keeps it; Gymnasium casts its draw to float32 before the first
    /// observation, so reset states agree only to float32 precision (preserved: matching it
    /// would change default trajectories).
    fn reset_state(&mut self) -> AcrobotState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| sample_initial_state(&self.cfg.params, &mut self.rng))
    }

    /// One reset, optionally pinned to an exact state and tagged.
    ///
    /// A pinned state consumes no draw, so replaying a recorded level leaves the random stream
    /// where the caller's seeding put it.
    fn reset_core_with(
        &mut self,
        pinned: Option<AcrobotState>,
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

    fn reset_core(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "Acrobot theta1={:.6} theta2={:.6} dtheta1={:.6} dtheta2={:.6}\n{}",
                state.theta1,
                state.theta2,
                state.dtheta1,
                state.dtheta2,
                super::visual::acrobot_strip(state, &self.cfg.params),
            ),
            None => lifecycle::needs_reset_text("Acrobot"),
        }
    }
}

impl Env for AcrobotEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = AcrobotConfig;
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

        let params = cfg.params;
        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(3)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![6],
                vec![
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-(params.max_vel_1 as f32), params.max_vel_1 as f32),
                    (-(params.max_vel_2 as f32), params.max_vel_2 as f32),
                ],
            )?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = actions::extract_discrete_action(&self.action_space, &action, "Acrobot")?;
        let state = self
            .state
            .ok_or_else(|| lifecycle::step_before_reset("Acrobot"))?;

        let step = Self::step_lane(&self.cfg.params, state, &mut (), &[action], &mut self.rng)?;
        self.state = Some(step.state);

        Ok(StepReturn {
            observation: step.state.observation()?,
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
        self.reset_core()
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_reset_request::<Self, AcrobotState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let (pinned, tag) = contract::decode_reset_request::<Self, AcrobotState>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            "Acrobot",
            RenderSize::Fixed {
                width: 500,
                height: 500,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset("Acrobot"))?;
                Ok(super::visual::acrobot_scene(state, &self.cfg.params))
            },
        )
    }

    /// Real time, one frame per `dt`. Gymnasium publishes 15, which plays faster than the
    /// simulation runs.
    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl_classic_parameterized! {
    /// Acrobot's parameters, through the shared contract.
    AcrobotEnv, AcrobotState, AcrobotParams
}

fn sample_initial_state(params: &AcrobotParams, rng: &mut StdRng) -> AcrobotState {
    use rand::RngExt;

    let bound = params.reset_bound;
    // A singleton distribution needs no draw and rand rejects an empty range.
    if bound == 0.0 {
        return AcrobotState::new(0.0, 0.0, 0.0, 0.0);
    }
    AcrobotState::new(
        rng.random_range(-bound..bound),
        rng.random_range(-bound..bound),
        rng.random_range(-bound..bound),
        rng.random_range(-bound..bound),
    )
}

/// Acrobot's per-lane dynamics, shared with [`super::batch::HostBatchEnv`].
impl LaneDynamics for AcrobotEnv {
    type Params = AcrobotParams;
    type State = AcrobotState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "Acrobot";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[6];
    const OBSERVATION_LEN: usize = 6;
    const LANE_STEP_NS: u64 = 280;

    fn validate_construction(params: &AcrobotParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<AcrobotState>(params, None)
    }

    fn admit_action(_params: &AcrobotParams, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete("Acrobot", 3, action)
    }

    fn sample_state(params: &AcrobotParams, rng: &mut StdRng) -> AcrobotState {
        sample_initial_state(params, rng)
    }

    fn step_lane(
        params: &AcrobotParams,
        state: AcrobotState,
        _memory: &mut (),
        action: &[usize],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<AcrobotState>> {
        let torque = params.available_torques()[action[0]];
        let ns = rk4_step(
            [state.theta1, state.theta2, state.dtheta1, state.dtheta2],
            torque,
            params,
        );

        // Validate before wrapping/clipping can hide overflow, and before state publication.
        for (field, value) in ["theta1", "theta2", "dtheta1", "dtheta2"]
            .into_iter()
            .zip(ns)
        {
            if !value.is_finite() {
                return Err(GymnasiumError::EnvLifecycleError(format!(
                    "Acrobot step produced a non-finite {field} value"
                )));
            }
        }

        let next = AcrobotState::new(
            wrap(ns[0], -PI, PI),
            wrap(ns[1], -PI, PI),
            ns[2].clamp(-params.max_vel_1, params.max_vel_1),
            ns[3].clamp(-params.max_vel_2, params.max_vel_2),
        );

        // The observation's libm `cos(theta1)`: `separate_sin_cos` keeps it out of a fused
        // `sincos`, which glibc does not round identically.
        let (_, cos_t1) = super::separate_sin_cos(next.theta1);
        let terminated = -cos_t1 - (next.theta2 + next.theta1).cos() > 1.0;
        Ok(LaneStep {
            state: next,
            reward: if terminated { 0.0 } else { -1.0 },
            terminated,
        })
    }

    fn write_observation(_params: &AcrobotParams, state: &AcrobotState, out: &mut [f32]) {
        numeric::write_f64_observation(out, state.observation_values());
    }

    fn frame_rate(params: &AcrobotParams) -> u32 {
        (1.0 / params.dt).round() as u32
    }

    fn scene(params: &AcrobotParams, state: &AcrobotState) -> Scene {
        super::visual::acrobot_scene(*state, params)
    }
}

/// Register [`AcrobotEnv`] in `registry` under [`AcrobotEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID is already registered in
/// `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<AcrobotEnv>(AcrobotEnv::spec()?)
}

/// Wrap `x` into the closed interval `[lo, hi]` (for angles, `lo` and `hi`
/// identify the same point, so both endpoints are reachable).
///
/// Mirrors Gymnasium's `wrap`: repeated additive shifts by `hi - lo`, not a
/// modulo, for ordinary angles so it reproduces the reference bit-for-bit.
/// Large angles use remainder reduction after at most 16 shifts. This bounds
/// work even where subtracting one period cannot change a finite f64.
fn wrap(mut x: f64, lo: f64, hi: f64) -> f64 {
    let diff = hi - lo;
    for _ in 0..16 {
        if x > hi {
            x -= diff;
        } else if x < lo {
            x += diff;
        } else {
            return x;
        }
    }
    x %= diff;
    if x > hi {
        x -= diff;
    } else if x < lo {
        x += diff;
    }
    x
}

fn add4(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

fn scale4(a: [f64; 4], s: f64) -> [f64; 4] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}

/// One fixed-size RK4 integration step over the 4-D state with a constant
/// torque. Equivalent to Gymnasium's `rk4(self._dsdt, s_augmented, [0, dt])`:
/// the reference appends the (constant) torque as a 5th state dimension whose
/// derivative is 0, so integrating the 4 real components with a constant torque
/// is bit-identical.
fn rk4_step(y0: [f64; 4], torque: f64, params: &AcrobotParams) -> [f64; 4] {
    let dt = params.dt;
    let dt2 = dt / 2.0;
    let squares = LinkSquares::new(params);
    let k1 = dsdt(y0, torque, params, squares);
    let k2 = dsdt(add4(y0, scale4(k1, dt2)), torque, params, squares);
    let k3 = dsdt(add4(y0, scale4(k2, dt2)), torque, params, squares);
    let k4 = dsdt(add4(y0, scale4(k3, dt)), torque, params, squares);
    [
        y0[0] + dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        y0[1] + dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        y0[2] + dt / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        y0[3] + dt / 6.0 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
    ]
}

/// The squared link geometry [`dsdt`] reads, which depends only on the parameters.
///
/// Each square is the same `pow` call [`dsdt`] would make, made once per RK4 step rather than
/// once per stage. `pow` is a pure function of its operand, so every stage reads exactly the
/// value it would have computed itself.
#[derive(Clone, Copy)]
struct LinkSquares {
    lc1: f64,
    l1: f64,
    lc2: f64,
}

impl LinkSquares {
    fn new(params: &AcrobotParams) -> Self {
        let sq = super::scalar_square;
        Self {
            lc1: sq(params.link_com_pos_1),
            l1: sq(params.link_length_1),
            lc2: sq(params.link_com_pos_2),
        }
    }
}

/// Time derivative of the Acrobot state under a constant torque.
///
/// Returns `[dtheta1, dtheta2, ddtheta1, ddtheta2]`. The association order matches
/// Gymnasium's expression, and every `**2` is a `pow` call as it is on Gymnasium's
/// Python and numpy scalars, so the derivative matches bit-for-bit. The parameter-only
/// squares arrive precomputed in `squares`.
fn dsdt(s: [f64; 4], torque: f64, params: &AcrobotParams, squares: LinkSquares) -> [f64; 4] {
    let m1 = params.link_mass_1;
    let m2 = params.link_mass_2;
    let l1 = params.link_length_1;
    let lc1 = params.link_com_pos_1;
    let lc2 = params.link_com_pos_2;
    // The reference shares one moment of inertia between both links, so both read one field.
    let i1 = params.link_moi;
    let i2 = params.link_moi;
    let g = params.gravity;
    let [theta1, theta2, dtheta1, dtheta2] = s;

    let LinkSquares {
        lc1: lc1_sq,
        l1: l1_sq,
        lc2: lc2_sq,
    } = squares;

    let (sin_t2, cos_t2) = super::separate_sin_cos(theta2);
    let sq = super::scalar_square;

    let d1 = m1 * lc1_sq + m2 * (l1_sq + lc2_sq + 2.0 * l1 * lc2 * cos_t2) + i1 + i2;
    let d2 = m2 * (lc2_sq + l1 * lc2 * cos_t2) + i2;
    let phi2 = m2 * lc2 * g * (theta1 + theta2 - PI / 2.0).cos();
    let phi1 = -m2 * l1 * lc2 * sq(dtheta2) * sin_t2
        - 2.0 * m2 * l1 * lc2 * dtheta2 * dtheta1 * sin_t2
        + (m1 * lc1 + m2 * l1) * g * (theta1 - PI / 2.0).cos()
        + phi2;
    let ddtheta2 = (torque + d2 / d1 * phi1 - m2 * l1 * lc2 * sq(dtheta1) * sin_t2 - phi2)
        / (m2 * lc2_sq + i2 - sq(d2) / d1);
    let ddtheta1 = -(d2 * ddtheta2 + phi1) / d1;

    [dtheta1, dtheta2, ddtheta1, ddtheta2]
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::wrap;

    /// `wrap`'s doc contract has two halves: the interval is CLOSED, so both endpoints
    /// survive untouched, and wrapping is repeated additive shifts rather than a
    /// modulo, so it matches Gymnasium bit for bit.
    #[test]
    fn wrap_keeps_both_endpoints_and_shifts_by_whole_intervals() {
        // Closed interval: neither endpoint is shifted. This is what a `>=`
        // comparison in the upper loop would break, silently moving `hi` a full
        // turn away.
        assert_eq!(wrap(PI, -PI, PI), PI);
        assert_eq!(wrap(-PI, -PI, PI), -PI);

        // A value just outside each end moves by exactly one interval.
        assert_eq!(wrap(PI + 0.5, -PI, PI), PI + 0.5 - 2.0 * PI);
        assert_eq!(wrap(-PI - 0.5, -PI, PI), -PI - 0.5 + 2.0 * PI);

        // Repeated shifts, not a single modulo: three turns above the interval
        // come back inside, and the result is reached by subtracting `hi - lo`
        // three times rather than by a remainder.
        let far = PI + 6.0 * PI;
        assert_eq!(wrap(far, -PI, PI), far - 3.0 * (2.0 * PI));

        // Values already inside are returned unchanged.
        assert_eq!(wrap(0.25, -PI, PI), 0.25);
    }

    #[test]
    fn wrap_reduces_extreme_finite_angles_to_the_closed_interval() {
        for angle in [f64::MAX, -f64::MAX, 1.0e20, -1.0e20] {
            let reduced = wrap(angle, -PI, PI);
            assert!(reduced.is_finite(), "{angle} reduced to {reduced}");
            assert!(
                (-PI..=PI).contains(&reduced),
                "{angle} reduced to {reduced}"
            );
        }
    }
}
