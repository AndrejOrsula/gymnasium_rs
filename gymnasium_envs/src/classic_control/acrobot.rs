use std::f64::consts::PI;

use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    Env, EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderFrame,
    RenderMode, RenderOutput, ResetReturn, StepReturn,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};

use super::{discrete_action, extract_discrete_action, observation, DiscreteAction, Observation};

pub const ACROBOT_ID: &str = "rs/classic_control/acrobot";
pub const ACROBOT_MAX_EPISODE_STEPS: u64 = 500;

// Physics constants, matching Gymnasium's `AcrobotEnv` (the "book" formulation).
const DT: f64 = 0.2;
const LINK_LENGTH_1: f64 = 1.0;
const LINK_MASS_1: f64 = 1.0;
const LINK_MASS_2: f64 = 1.0;
const LINK_COM_POS_1: f64 = 0.5;
const LINK_COM_POS_2: f64 = 0.5;
const LINK_MOI: f64 = 1.0;
const GRAVITY: f64 = 9.8;
const MAX_VEL_1: f64 = 4.0 * PI;
const MAX_VEL_2: f64 = 9.0 * PI;
const AVAIL_TORQUE: [f64; 3] = [-1.0, 0.0, 1.0];
const RESET_BOUND: f64 = 0.1;

/// Internal Acrobot state: two joint angles and their angular velocities.
///
/// Note the state is 4-dimensional but the observation is 6-dimensional — the
/// two angles are trigonometrically encoded into `(cos, sin)` pairs (matching
/// Gymnasium), which is why this env cannot share the state == observation
/// assumption the other classic-control envs rely on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcrobotState {
    pub theta1: f64,
    pub theta2: f64,
    pub dtheta1: f64,
    pub dtheta2: f64,
}

impl AcrobotState {
    #[must_use]
    pub const fn new(theta1: f64, theta2: f64, dtheta1: f64, dtheta2: f64) -> Self {
        Self {
            theta1,
            theta2,
            dtheta1,
            dtheta2,
        }
    }

    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation([
            self.theta1.cos(),
            self.theta1.sin(),
            self.theta2.cos(),
            self.theta2.sin(),
            self.dtheta1,
            self.dtheta2,
        ])
    }
}

#[derive(Clone, Debug)]
pub struct AcrobotConfig {
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
    pub initial_state: Option<AcrobotState>,
}

impl Default for AcrobotConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
        }
    }
}

impl AcrobotConfig {
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub fn with_initial_state(mut self, state: AcrobotState) -> Self {
        self.initial_state = Some(state);
        self
    }
}

impl EnvConfig for AcrobotConfig {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

pub struct AcrobotEnv {
    cfg: AcrobotConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: SmallRng,
    state: Option<AcrobotState>,
}

impl AcrobotEnv {
    #[must_use]
    pub const fn state(&self) -> Option<AcrobotState> {
        self.state
    }

    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        discrete_action(action)
    }

    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(ACROBOT_ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(ACROBOT_MAX_EPISODE_STEPS)?
            .with_reward_range(Some(-1.0), Some(0.0))
            .map(|spec| {
                spec.with_provider("gymnasium_rs").with_render_modes(vec![
                    RenderMode::None,
                    RenderMode::Text,
                    RenderMode::Human,
                ])
            })
    }

    fn sample_initial_state(&mut self) -> AcrobotState {
        AcrobotState::new(
            self.rng.random_range(-RESET_BOUND..RESET_BOUND),
            self.rng.random_range(-RESET_BOUND..RESET_BOUND),
            self.rng.random_range(-RESET_BOUND..RESET_BOUND),
            self.rng.random_range(-RESET_BOUND..RESET_BOUND),
        )
    }

    fn reset_state(&mut self) -> AcrobotState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "Acrobot theta1={:.6} theta2={:.6} dtheta1={:.6} dtheta2={:.6}",
                state.theta1, state.theta2, state.dtheta1, state.dtheta2,
            ),
            None => "Acrobot <needs reset>".to_string(),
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
        Ok(Self {
            rng: cfg
                .seed
                .map_or_else(SmallRng::from_os_rng, SmallRng::seed_from_u64),
            cfg,
            action_space: DiscreteSpace::new(3)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![6],
                vec![
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-(MAX_VEL_1 as f32), MAX_VEL_1 as f32),
                    (-(MAX_VEL_2 as f32), MAX_VEL_2 as f32),
                ],
            )?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = extract_discrete_action(&self.action_space, &action, "Acrobot")?;
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("Acrobot step called before reset".to_string())
        })?;

        let torque = AVAIL_TORQUE[action];
        let ns = rk4_step(
            [state.theta1, state.theta2, state.dtheta1, state.dtheta2],
            torque,
        );

        let next = AcrobotState::new(
            wrap(ns[0], -PI, PI),
            wrap(ns[1], -PI, PI),
            ns[2].clamp(-MAX_VEL_1, MAX_VEL_1),
            ns[3].clamp(-MAX_VEL_2, MAX_VEL_2),
        );

        let terminated = -next.theta1.cos() - (next.theta2 + next.theta1).cos() > 1.0;
        self.state = Some(next);

        Ok(StepReturn {
            observation: next.observation()?,
            reward: if terminated { 0.0 } else { -1.0 },
            terminated,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let state = self.reset_state();
        self.state = Some(state);
        Ok(ResetReturn {
            observation: state.observation()?,
            info: Info::new(),
        })
    }

    fn render(&mut self) -> GymnasiumResult<Box<dyn RenderOutput>> {
        match self.cfg.render_mode {
            RenderMode::None => Ok(Box::new(RenderFrame::None)),
            RenderMode::Human | RenderMode::Text => {
                Ok(Box::new(RenderFrame::text(self.render_text())))
            }
            RenderMode::Image => Err(GymnasiumError::DependencyError(
                "Acrobot RGB rendering is not implemented in the headless env crate".to_string(),
            )),
            RenderMode::Other(ref mode) if mode == "ansi" => {
                Ok(Box::new(RenderFrame::text(self.render_text())))
            }
            RenderMode::Other(ref mode) => Err(GymnasiumError::ValueError(format!(
                "Acrobot render mode '{mode}' is not supported",
            ))),
        }
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<AcrobotEnv>(AcrobotEnv::spec()?)
}

/// Wrap `x` into the closed interval `[lo, hi]` (for angles, `lo` and `hi`
/// identify the same point, so both endpoints are reachable).
///
/// Mirrors Gymnasium's `wrap`: repeated additive shifts by `hi - lo`, not a
/// modulo, so it reproduces the reference bit-for-bit.
fn wrap(mut x: f64, lo: f64, hi: f64) -> f64 {
    let diff = hi - lo;
    while x > hi {
        x -= diff;
    }
    while x < lo {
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
fn rk4_step(y0: [f64; 4], torque: f64) -> [f64; 4] {
    let dt = DT;
    let dt2 = dt / 2.0;
    let k1 = dsdt(y0, torque);
    let k2 = dsdt(add4(y0, scale4(k1, dt2)), torque);
    let k3 = dsdt(add4(y0, scale4(k2, dt2)), torque);
    let k4 = dsdt(add4(y0, scale4(k3, dt)), torque);
    [
        y0[0] + dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        y0[1] + dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        y0[2] + dt / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        y0[3] + dt / 6.0 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
    ]
}

/// Time derivative of the Acrobot state under a constant torque.
///
/// Returns `[dtheta1, dtheta2, ddtheta1, ddtheta2]`. The arithmetic grouping
/// (explicit squares, association order) is chosen to match Gymnasium's numpy
/// expression bit-for-bit — numpy's `x**2` fast path is `x*x`.
fn dsdt(s: [f64; 4], torque: f64) -> [f64; 4] {
    let m1 = LINK_MASS_1;
    let m2 = LINK_MASS_2;
    let l1 = LINK_LENGTH_1;
    let lc1 = LINK_COM_POS_1;
    let lc2 = LINK_COM_POS_2;
    let i1 = LINK_MOI;
    let i2 = LINK_MOI;
    let g = GRAVITY;
    let [theta1, theta2, dtheta1, dtheta2] = s;

    let cos_t2 = theta2.cos();
    let sin_t2 = theta2.sin();

    let d1 = m1 * (lc1 * lc1) + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * cos_t2) + i1 + i2;
    let d2 = m2 * (lc2 * lc2 + l1 * lc2 * cos_t2) + i2;
    let phi2 = m2 * lc2 * g * (theta1 + theta2 - PI / 2.0).cos();
    let phi1 = -m2 * l1 * lc2 * (dtheta2 * dtheta2) * sin_t2
        - 2.0 * m2 * l1 * lc2 * dtheta2 * dtheta1 * sin_t2
        + (m1 * lc1 + m2 * l1) * g * (theta1 - PI / 2.0).cos()
        + phi2;
    let ddtheta2 = (torque + d2 / d1 * phi1 - m2 * l1 * lc2 * (dtheta1 * dtheta1) * sin_t2 - phi2)
        / (m2 * (lc2 * lc2) + i2 - (d2 * d2) / d1);
    let ddtheta1 = -(d2 * ddtheta2 + phi1) / d1;

    [dtheta1, dtheta2, ddtheta1, ddtheta2]
}
