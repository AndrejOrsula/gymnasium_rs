//! DeepMind Control Suite `cartpole-balance`, `cartpole-balance_sparse`, `cartpole-swingup` and
//! `cartpole-swingup_sparse` with a fixed-step, double-precision host solver.
//!
//! The cart (1 kg) slides under `10 * action` newtons on a rail whose ends at `+-1.8` m are soft
//! limits (a critically damped spring with `cartpole.xml`'s 0.08 s `solreflimit`, scaled by the
//! cart's effective mass); a 1 m capsule pole (radius 0.045, 0.1 kg, MuJoCo's capsule inertia)
//! hinges on it. `theta == 0` is upright. Slider and hinge damping follow `cartpole.xml`. The balance tasks start near upright (cart `U(-0.1, 0.1)`, pole
//! `U(-0.034, 0.034)`), the swing-up tasks near hanging (each coordinate `0.01 * N(0, 1)` about
//! it); every task draws both rates `0.01 * N(0, 1)`. The smooth tasks pay DeepMind Control's
//! smooth reward of the post-step state and the action as given (the cart feels it clipped to
//! `[-1, 1]`); the sparse tasks pay `1` while the
//! cart is within `[-0.25, 0.25]` and the pole's cosine is at least 0.995, else `0`. No task
//! terminates; each runs 1,000 steps of 0.01 s. The equations are the cart-pole's Lagrangian
//! mass-matrix form integrated by fourth-order Runge-Kutta substeps; there is no MuJoCo
//! trajectory-parity claim, and the IDs carry no version.

use std::f64::consts::PI;
use std::time::Duration;

use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamMutability, ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::rewards::{Sigmoid, StdMath, tolerance};
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::integration::{
    ensure_observable_state, rk4_step, standard_normal, wrap_angle,
};
use crate::classic_control::lanes::{LaneDynamics, LaneStep};
use crate::classic_control::{
    ContinuousAction, Observation, RenderSize, extract_continuous_action, finish_spec,
    impl_classic_config, needs_reset_text, observation, render_frame, scene_before_reset,
    seeded_rng, step_before_reset, write_f64_observation,
};

/// Registration ID of DeepMind Control's cartpole swing-up task.
pub const CARTPOLE_SWINGUP_ID: &str = "rs/control_suite/cartpole_swingup";
/// Registration ID of DeepMind Control's sparse cartpole swing-up task.
pub const CARTPOLE_SWINGUP_SPARSE_ID: &str = "rs/control_suite/cartpole_swingup_sparse";
/// Registration ID of DeepMind Control's cartpole balancing task.
pub const CARTPOLE_BALANCE_ID: &str = "rs/control_suite/cartpole_balance";
/// Registration ID of DeepMind Control's sparse cartpole balancing task.
pub const CARTPOLE_BALANCE_SPARSE_ID: &str = "rs/control_suite/cartpole_balance_sparse";
/// Episode limit applied by the registry wrapper (10 s at 0.01 s per step), for every cartpole
/// task.
pub const CARTPOLE_SWINGUP_MAX_EPISODE_STEPS: u64 = 1000;

/// The name shared by the parameter and state validation messages of every cartpole task.
const ENV_NAME: &str = "Cartpole";

/// One cartpole task: its reset distribution and reward.
pub trait CartpoleTask: std::fmt::Debug + Send + Sync + 'static {
    const ID: &'static str;
    const NAME: &'static str;
    /// Whether episodes start near hanging (else near upright).
    const SWING_UP: bool;
    /// Whether the reward is the sparse in-bounds indicator (else the smooth reward).
    const SPARSE: bool;
}

macro_rules! cartpole_task {
    ($(#[$meta:meta])* $task:ident, $id:expr, $name:literal, $swing_up:expr, $sparse:expr) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $task;

        impl CartpoleTask for $task {
            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const SWING_UP: bool = $swing_up;
            const SPARSE: bool = $sparse;
        }
    };
}

cartpole_task!(
    /// The smooth swing-up task; see [`CartpoleSwingupEnv`].
    Swingup, CARTPOLE_SWINGUP_ID, "CartpoleSwingup", true, false
);
cartpole_task!(
    /// The sparse swing-up task; see [`CartpoleSwingupSparseEnv`].
    SwingupSparse, CARTPOLE_SWINGUP_SPARSE_ID, "CartpoleSwingupSparse", true, true
);
cartpole_task!(
    /// The smooth balancing task; see [`CartpoleBalanceEnv`].
    Balance, CARTPOLE_BALANCE_ID, "CartpoleBalance", false, false
);
cartpole_task!(
    /// The sparse balancing task; see [`CartpoleBalanceSparseEnv`].
    BalanceSparse, CARTPOLE_BALANCE_SPARSE_ID, "CartpoleBalanceSparse", false, true
);

/// DeepMind Control cartpole swing-up: action `Box([1])` in `[-1, 1]`, observation
/// `[x, cos theta, sin theta, x_dot, theta_dot]`, reward in `[0, 1]`.
pub type CartpoleSwingupEnv = CartpoleEnv<Swingup>;
/// DeepMind Control cartpole swing-up with the sparse in-bounds reward.
pub type CartpoleSwingupSparseEnv = CartpoleEnv<SwingupSparse>;
/// DeepMind Control cartpole balancing from near upright, smooth reward.
pub type CartpoleBalanceEnv = CartpoleEnv<Balance>;
/// DeepMind Control cartpole balancing from near upright, sparse reward.
pub type CartpoleBalanceSparseEnv = CartpoleEnv<BalanceSparse>;
const FIXED_DT: f64 = 0.01;
const INTEGRATION_SUBSTEPS: usize = 2;
const RESET_NOISE: f64 = 0.01;
/// Half-width of the balance tasks' uniform cart reset.
const BALANCE_CART_NOISE: f64 = 0.1;
/// Half-width of the balance tasks' uniform pole reset.
const BALANCE_POLE_NOISE: f64 = 0.034;
/// The sparse tasks' rewarded cart range.
const SPARSE_CART_RANGE: (f64, f64) = (-0.25, 0.25);
/// The sparse tasks' least rewarded pole cosine.
const SPARSE_COSINE_MIN: f64 = 0.995;
/// The soft limits of the suite's slider.
const SLIDER_LIMIT: f64 = 1.8;
/// Time constant of the slider limit (`solreflimit`).
const SLIDER_LIMIT_TIME_CONSTANT: f64 = 0.08;
/// Radius of the suite's capsule pole.
const POLE_RADIUS: f64 = 0.045;
/// The view's half-width in meters; the cart is drawn at its edge beyond it.
const VIEW_HALF_WIDTH: f64 = 3.0;

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, 9.81, (1.0, 20.0))
        .with_default_range(5.0, 15.0)
        .with_doc("gravitational acceleration"),
    ParamField::new("mass_cart", ParamKind::F64, 1.0, (0.1, 10.0))
        .with_default_range(0.5, 2.0)
        .with_doc("cart mass"),
    ParamField::new("mass_pole", ParamKind::F64, 0.1, (0.01, 2.0))
        .with_default_range(0.05, 0.3)
        .with_doc("pole mass"),
    ParamField::new("pole_length", ParamKind::F64, 1.0, (0.2, 3.0))
        .with_default_range(0.5, 1.5)
        .with_doc("full pole length; the pole is a 0.045 m capsule"),
    ParamField::new("gear", ParamKind::F64, 10.0, (0.1, 50.0))
        .with_default_range(5.0, 20.0)
        .with_doc("cart force in newtons per unit action"),
    ParamField::new("slider_damping", ParamKind::F64, 5.0e-4, (0.0, 10.0))
        .with_default_range(0.0, 0.01)
        .with_doc("viscous damping of the cart on its rail"),
    ParamField::new("hinge_damping", ParamKind::F64, 2.0e-6, (0.0, 1.0))
        .with_default_range(0.0, 0.001)
        .with_doc("viscous damping at the pole hinge"),
    ParamField::new("dt", ParamKind::F64, FIXED_DT, (FIXED_DT, FIXED_DT))
        .with_mutability(ParamMutability::Static)
        .with_default_range(FIXED_DT, FIXED_DT)
        .with_doc("fixed integration and decision interval"),
];

/// Physical parameters shared by every cartpole task ([`CartpoleEnv`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartpoleSwingupParams {
    /// Gravitational acceleration, in meters per second squared.
    pub gravity: f64,
    /// Cart mass, in kilograms.
    pub mass_cart: f64,
    /// Pole mass, in kilograms.
    pub mass_pole: f64,
    /// Full pole length, in meters.
    pub pole_length: f64,
    /// Cart force per unit action, in newtons.
    pub gear: f64,
    /// Viscous damping of the cart, in newton seconds per meter.
    pub slider_damping: f64,
    /// Viscous damping at the hinge, in newton meter seconds per radian.
    pub hinge_damping: f64,
    /// Fixed at 0.01 seconds, the published decision interval.
    pub dt: f64,
}

impl Default for CartpoleSwingupParams {
    fn default() -> Self {
        Self {
            gravity: 9.81,
            mass_cart: 1.0,
            mass_pole: 0.1,
            pole_length: 1.0,
            gear: 10.0,
            slider_damping: 5.0e-4,
            hinge_damping: 2.0e-6,
            dt: FIXED_DT,
        }
    }
}

impl EnvParams for CartpoleSwingupParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.mass_cart,
            self.mass_pole,
            self.pole_length,
            self.gear,
            self.slider_damping,
            self.hinge_damping,
            self.dt,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[0],
            mass_cart: values[1],
            mass_pole: values[2],
            pole_length: values[3],
            gear: values[4],
            slider_damping: values[5],
            hinge_damping: values[6],
            dt: values[7],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.dt != FIXED_DT {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{ENV_NAME} dt is fixed at {FIXED_DT}, got {}",
                self.dt
            )));
        }
        Ok(())
    }
}

/// Cart and pole state; `theta == 0` is upright.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartpoleSwingupState {
    /// Cart position, in meters.
    pub x: f64,
    /// Pole angle from upright. Reset states accept `[-pi, pi]`; steps wrap to `[-pi, pi)`.
    pub theta: f64,
    /// Cart velocity, in meters per second.
    pub x_dot: f64,
    /// Pole angular velocity, in radians per second.
    pub theta_dot: f64,
}

impl CartpoleSwingupState {
    /// Store a state without validating it; the environment accepts finite positions and rates
    /// of magnitude at most 1e3 and angles in `[-pi, pi]`.
    #[must_use]
    pub const fn new(x: f64, theta: f64, x_dot: f64, theta_dot: f64) -> Self {
        Self {
            x,
            theta,
            x_dot,
            theta_dot,
        }
    }

    fn observation_values(self) -> [f64; 5] {
        [
            self.x,
            self.theta.cos(),
            self.theta.sin(),
            self.x_dot,
            self.theta_dot,
        ]
    }

    /// The observation `[x, cos theta, sin theta, x_dot, theta_dot]`, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always five values, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation(self.observation_values())
    }
}

const STATE_BOUND: f64 = 1.0e3;

impl ClassicState for CartpoleSwingupState {
    type Params = CartpoleSwingupParams;
    const ENV_NAME: &'static str = ENV_NAME;
    const FIELD_NAMES: &'static [&'static str] = &["x", "theta", "x_dot", "theta_dot"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, theta, x_dot, theta_dot] = values else {
            return None;
        };
        Some(Self::new(*x, *theta, *x_dot, *theta_dot))
    }

    fn validate(&self, _params: &CartpoleSwingupParams) -> GymnasiumResult<()> {
        let field = crate::classic_control::validate_state_field;
        field(ENV_NAME, "x", self.x, -STATE_BOUND..=STATE_BOUND)?;
        field(ENV_NAME, "theta", self.theta, -PI..=PI)?;
        field(ENV_NAME, "x_dot", self.x_dot, -STATE_BOUND..=STATE_BOUND)?;
        field(
            ENV_NAME,
            "theta_dot",
            self.theta_dot,
            -STATE_BOUND..=STATE_BOUND,
        )
    }
}

/// Seed, rendering and initial-state choices shared by every cartpole task ([`CartpoleEnv`]).
#[derive(Clone, Debug, Default)]
pub struct CartpoleSwingupConfig {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<CartpoleSwingupState>,
    /// Physical parameters.
    pub params: CartpoleSwingupParams,
}

impl CartpoleSwingupConfig {
    /// Replace the configured physical parameters.
    #[must_use]
    pub fn with_params(mut self, params: CartpoleSwingupParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(
    CartpoleSwingupConfig,
    CartpoleSwingupState,
    CartpoleSwingupParams
);

/// A DeepMind Control cartpole task: action `Box([1])` in `[-1, 1]`, observation
/// `[x, cos theta, sin theta, x_dot, theta_dot]`, reward in `[0, 1]`; see the task aliases.
#[derive(Debug)]
pub struct CartpoleEnv<V: CartpoleTask> {
    cfg: CartpoleSwingupConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<CartpoleSwingupState>,
    task: std::marker::PhantomData<V>,
}

impl<V: CartpoleTask> CartpoleEnv<V> {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<CartpoleSwingupState> {
        self.state
    }

    /// Build the one-element action tensor.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice.
    pub fn action(force_fraction: f32) -> GymnasiumResult<ContinuousAction> {
        crate::classic_control::continuous_action(force_fraction)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates the [`EnvSpec`] builders' errors; the fixed inputs satisfy them.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(V::ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(CARTPOLE_SWINGUP_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(10))?
            .with_reward_range(Some(0.0), Some(1.0))
            .map(finish_spec)
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<CartpoleSwingupState>,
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
                .unwrap_or_else(|| Self::sample_state(&self.cfg.params, &mut self.rng)),
        };
        self.state = Some(state);
        Ok(ResetReturn {
            observation: state.observation()?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "{} x={:.6} theta={:.6} x_dot={:.6} theta_dot={:.6}\n{}",
                V::NAME,
                state.x,
                state.theta,
                state.x_dot,
                state.theta_dot,
                crate::classic_control::visual::position_strip(
                    state.x,
                    -VIEW_HALF_WIDTH,
                    VIEW_HALF_WIDTH,
                    'C'
                ),
            ),
            None => needs_reset_text(V::NAME),
        }
    }
}

impl<V: CartpoleTask> Env for CartpoleEnv<V> {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = CartpoleSwingupConfig;
    type ActionSpace = BoxSpace<f32>;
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
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;
        let unbounded = (f32::NEG_INFINITY, f32::INFINITY);
        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![5],
                vec![unbounded, (-1.0, 1.0), (-1.0, 1.0), unbounded, unbounded],
            )?,
            state: None,
            task: std::marker::PhantomData,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action = extract_continuous_action(&action, V::NAME)?;
        let state = self.state.ok_or_else(|| step_before_reset(V::NAME))?;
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

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_reset_request::<Self, CartpoleSwingupState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) =
            contract::decode_reset_request::<Self, CartpoleSwingupState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            V::NAME,
            RenderSize::Fixed {
                width: 320,
                height: 240,
            },
            || self.render_text(),
            || {
                let state = self.state.ok_or_else(|| scene_before_reset(V::NAME))?;
                Ok(cartpole_scene(
                    state.x,
                    [state.theta.cos() as f32, state.theta.sin() as f32],
                    &self.cfg.params,
                ))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl<V: CartpoleTask> ParameterizedEnv for CartpoleEnv<V> {
    type Params = CartpoleSwingupParams;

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
            Some(values) => CartpoleSwingupState::validate_values(Some(values), params),
            None => self
                .cfg
                .initial_state
                .map_or(Ok(()), |state| state.validate(params)),
        }
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

impl<V: CartpoleTask> LaneDynamics for CartpoleEnv<V> {
    type Params = CartpoleSwingupParams;
    type State = CartpoleSwingupState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = V::NAME;
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[5];
    const OBSERVATION_LEN: usize = 5;
    // Scaled estimate, not a reference-host measurement: two RK4 substeps against
    // CartPoleSwingUp's four.
    const LANE_STEP_NS: u64 = 200;

    fn validate_construction(params: &CartpoleSwingupParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<CartpoleSwingupState>(params, None)
    }

    fn admit_action(_params: &CartpoleSwingupParams, action: &[f32]) -> GymnasiumResult<()> {
        crate::classic_control::lanes::admit_finite(V::NAME, 1, action)
    }

    /// DeepMind Control's reset, drawn in this order: for the swing-up, cart position and pole
    /// angle (about hanging) each `0.01 * N(0, 1)`; for the balance, the cart `U(-0.1, 0.1)` and
    /// the pole `U(-0.034, 0.034)` (about upright); then both rates `0.01 * N(0, 1)`.
    fn sample_state(_params: &CartpoleSwingupParams, rng: &mut StdRng) -> CartpoleSwingupState {
        use rand::RngExt;

        let (x, theta) = if V::SWING_UP {
            let x = RESET_NOISE * standard_normal(rng);
            (x, wrap_angle(PI + RESET_NOISE * standard_normal(rng)))
        } else {
            let x = rng.random_range(-BALANCE_CART_NOISE..BALANCE_CART_NOISE);
            (x, rng.random_range(-BALANCE_POLE_NOISE..BALANCE_POLE_NOISE))
        };
        let x_dot = RESET_NOISE * standard_normal(rng);
        let theta_dot = RESET_NOISE * standard_normal(rng);
        CartpoleSwingupState::new(x, theta, x_dot, theta_dot)
    }

    fn step_lane(
        params: &CartpoleSwingupParams,
        state: CartpoleSwingupState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<CartpoleSwingupState>> {
        // The suite prices `physics.control()`, the action as given; the motor clips it.
        let control = f64::from(action[0]);
        let force = control.clamp(-1.0, 1.0) * params.gear;
        let h = params.dt / INTEGRATION_SUBSTEPS as f64;
        let mut values = [state.x, state.theta, state.x_dot, state.theta_dot];
        for _ in 0..INTEGRATION_SUBSTEPS {
            values = rk4_step(values, h, |y| derivative(params, y, force));
        }
        let next =
            CartpoleSwingupState::new(values[0], wrap_angle(values[1]), values[2], values[3]);
        ensure_observable_state(
            V::NAME,
            &[
                ("x", next.x),
                ("theta", next.theta),
                ("x_dot", next.x_dot),
                ("theta_dot", next.theta_dot),
            ],
        )?;
        Ok(LaneStep {
            state: next,
            reward: if V::SPARSE {
                sparse_reward(next)
            } else {
                swingup_reward(next, control)
            } as f32,
            terminated: false,
        })
    }

    fn write_observation(
        _params: &CartpoleSwingupParams,
        state: &CartpoleSwingupState,
        out: &mut [f32],
    ) {
        write_f64_observation(out, state.observation_values());
    }

    fn frame_rate(_params: &CartpoleSwingupParams) -> u32 {
        (1.0 / FIXED_DT).round() as u32
    }

    fn scene(params: &CartpoleSwingupParams, state: &CartpoleSwingupState) -> Scene {
        cartpole_scene(
            state.x,
            [state.theta.cos() as f32, state.theta.sin() as f32],
            params,
        )
    }
}

/// A capsule pole's moment of inertia about its end: MuJoCo's capsule rule (a cylinder of the
/// pole's length plus two hemispherical caps, mass split by volume) moved to the hinge.
fn pole_pivot_inertia(mass: f64, length: f64) -> f64 {
    let r = POLE_RADIUS;
    let sphere_volume = 4.0 / 3.0 * PI * r * r * r;
    let cylinder_volume = PI * r * r * length;
    let sphere_mass = mass * sphere_volume / (sphere_volume + cylinder_volume);
    let cylinder_mass = mass - sphere_mass;
    let center = cylinder_mass * (3.0 * r * r + length * length) / 12.0
        + sphere_mass * (2.0 * r * r / 5.0 + length * length / 4.0 + 3.0 * length * r / 8.0);
    center + mass * length * length / 4.0
}

/// Time derivative of `[x, theta, x_dot, theta_dot]` under the cart `force`, from the 2x2 mass
/// matrix of a cart and a capsule pole hinged on it, with the slider's soft limits.
fn derivative(params: &CartpoleSwingupParams, y: &[f64; 4], force: f64) -> [f64; 4] {
    let [x, theta, x_dot, theta_dot] = *y;
    let (sin, cos) = (theta.sin(), theta.cos());
    let m = params.mass_pole;
    let l = 0.5 * params.pole_length;
    let pivot_inertia = pole_pivot_inertia(m, params.pole_length);
    let m11 = params.mass_cart + m;
    let m12 = m * l * cos;
    let determinant = m11 * pivot_inertia - m12 * m12;
    let limit = {
        let effective_mass = determinant / pivot_inertia;
        let tau = SLIDER_LIMIT_TIME_CONSTANT;
        let (stiffness, damping) = (1.0 / (tau * tau), 2.0 / tau);
        if x > SLIDER_LIMIT {
            (effective_mass * (-stiffness * (x - SLIDER_LIMIT) - damping * x_dot)).min(0.0)
        } else if x < -SLIDER_LIMIT {
            (effective_mass * (stiffness * (-SLIDER_LIMIT - x) - damping * x_dot)).max(0.0)
        } else {
            0.0
        }
    };
    let rhs_x = force + limit - params.slider_damping * x_dot + m * l * sin * theta_dot * theta_dot;
    let rhs_theta = m * params.gravity * l * sin - params.hinge_damping * theta_dot;
    let x_ddot = (pivot_inertia * rhs_x - m12 * rhs_theta) / determinant;
    let theta_ddot = (m11 * rhs_theta - m12 * rhs_x) / determinant;
    [x_dot, theta_dot, x_ddot, theta_ddot]
}

/// DeepMind Control's sparse reward: `1` while the cart is within [`SPARSE_CART_RANGE`] and the
/// pole's cosine at least [`SPARSE_COSINE_MIN`], else `0`.
fn sparse_reward(state: CartpoleSwingupState) -> f64 {
    let cart = tolerance::<StdMath>(state.x, SPARSE_CART_RANGE, 0.0, Sigmoid::Gaussian, 0.1);
    let angle = tolerance::<StdMath>(
        state.theta.cos(),
        (SPARSE_COSINE_MIN, 1.0),
        0.0,
        Sigmoid::Gaussian,
        0.1,
    );
    cart * angle
}

/// DeepMind Control's smooth reward (both smooth tasks): uprightness times a centered-cart, small-control
/// and small-angular-velocity factor, each in `[0, 1]`.
fn swingup_reward(state: CartpoleSwingupState, control: f64) -> f64 {
    let upright = f64::midpoint(state.theta.cos(), 1.0);
    let centered = f64::midpoint(
        1.0,
        tolerance::<StdMath>(state.x, (0.0, 0.0), 2.0, Sigmoid::Gaussian, 0.1),
    );
    let small_control =
        (4.0 + tolerance::<StdMath>(control, (0.0, 0.0), 1.0, Sigmoid::Quadratic, 0.0)) / 5.0;
    let small_velocity = f64::midpoint(
        1.0,
        tolerance::<StdMath>(state.theta_dot, (0.0, 0.0), 5.0, Sigmoid::Gaussian, 0.1),
    );
    upright * small_control * small_velocity * centered
}

fn cartpole_scene(x: f64, trig: [f32; 2], params: &CartpoleSwingupParams) -> Scene {
    const ASPECT: f32 = 4.0 / 3.0;
    let pole = params.pole_length as f32;
    let half_height = 1.1 * pole.max(0.5);
    let scale = 1.0 / half_height;
    let view = VIEW_HALF_WIDTH as f32;
    let cart_x = ((x as f32).clamp(-view, view) * scale / ASPECT).clamp(-1.0, 1.0);
    // Centered so the pole fits both upright and hanging.
    let cart_y = 0.0_f32;
    let [cos, sin] = trig;
    let tip_x = cart_x + pole * sin * scale / ASPECT;
    let tip_y = cart_y + pole * cos * scale;
    Scene {
        primitives: vec![
            Primitive::Line {
                x1: -1.0,
                y1: cart_y,
                x2: 1.0,
                y2: cart_y,
                width: 0.01,
                color: crate::classic_control::visual::TRACK_GREY,
            },
            Primitive::Rect {
                x: cart_x,
                y: cart_y,
                width: 0.4 * scale / ASPECT,
                height: 0.2 * scale,
                color: crate::classic_control::visual::BODY_BLUE,
            },
            Primitive::Line {
                x1: cart_x,
                y1: cart_y,
                x2: tip_x,
                y2: tip_y,
                width: 0.09 * scale,
                color: crate::classic_control::visual::ACCENT_ORANGE,
            },
            Primitive::Circle {
                x: cart_x,
                y: cart_y,
                radius: 0.03,
                color: crate::classic_control::visual::PIVOT_DARK,
            },
        ],
        aspect_ratio: ASPECT,
    }
}

/// Stateless scene adapter for consumers that hold only the observation and parameters.
#[must_use]
pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if obs.len() != 5 || obs.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let params = match params {
        Some(values) => CartpoleSwingupParams::from_values_checked(values).ok()?,
        None => CartpoleSwingupParams::default(),
    };
    let [x, cos, sin, _, _] = <[f32; 5]>::try_from(obs).ok()?;
    if (cos.hypot(sin) - 1.0).abs() > 2.0e-6 {
        return None;
    }
    Some(cartpole_scene(f64::from(x), [cos, sin], &params))
}

/// Register [`CartpoleSwingupEnv`] in `registry` under [`CartpoleEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    register_task::<Swingup>(registry)
}

/// Register the cartpole task `V` in `registry` under [`CartpoleEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register_task<V: CartpoleTask>(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<CartpoleEnv<V>>(CartpoleEnv::<V>::spec()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium_core::Space;

    fn env(state: CartpoleSwingupState) -> CartpoleSwingupEnv {
        let mut env =
            CartpoleSwingupEnv::new(CartpoleSwingupConfig::default().with_initial_state(state))
                .expect("valid fixture");
        env.reset().expect("reset fixture");
        env
    }

    #[test]
    fn reset_starts_near_hanging_and_is_seeded() {
        let mut a =
            CartpoleSwingupEnv::new(CartpoleSwingupConfig::default().with_seed(3)).expect("first");
        let mut b =
            CartpoleSwingupEnv::new(CartpoleSwingupConfig::default().with_seed(3)).expect("second");
        assert_eq!(
            a.reset().expect("reset").observation,
            b.reset().expect("reset").observation
        );
        let state = a.state().expect("state");
        assert!((state.theta.abs() - PI).abs() < 0.1 && state.x.abs() < 0.1);
    }

    #[test]
    fn upright_centered_still_scores_one_and_hanging_scores_zero() {
        let up = CartpoleSwingupState::new(0.0, 0.0, 0.0, 0.0);
        let down = CartpoleSwingupState::new(0.0, PI, 0.0, 0.0);
        assert_eq!(swingup_reward(up, 0.0), 1.0);
        assert!(swingup_reward(down, 0.0) < 1.0e-12);
        assert!(swingup_reward(up, 1.0) < 1.0);
        assert!(swingup_reward(CartpoleSwingupState::new(2.0, 0.0, 0.0, 0.0), 0.0) < 0.6);
    }

    #[test]
    fn pushing_moves_the_cart_and_observations_stay_in_space() {
        let mut env = env(CartpoleSwingupState::new(0.0, PI, 0.0, 0.0));
        for _ in 0..20 {
            let result = env
                .step(CartpoleSwingupEnv::action(1.0).expect("action"))
                .expect("step");
            assert!(env.observation_space().contains(&result.observation));
            assert!(!result.terminated);
        }
        assert!(env.state().expect("state").x > 0.0);
    }

    #[test]
    fn invalid_action_and_reset_leave_state_unchanged() {
        let mut env = env(CartpoleSwingupState::new(0.0, PI, 0.0, 0.0));
        let before = env.state();
        assert!(
            env.step(crate::classic_control::continuous_action(f32::NAN).expect("action"))
                .is_err()
        );
        assert!(
            env.reset_with(ResetOptions::default().with_initial_state(vec![0.0, 4.0, 0.0, 0.0]))
                .is_err()
        );
        assert_eq!(env.state(), before);
    }

    #[test]
    fn stateless_scene_replays_the_render() {
        let mut env = CartpoleSwingupEnv::new(
            CartpoleSwingupConfig::default()
                .with_render_mode(RenderMode::Scene)
                .with_seed(5),
        )
        .expect("scene env");
        let reset = env.reset().expect("reset");
        let RenderOutput::Scene(scene) = env.render().expect("render") else {
            panic!("expected a scene");
        };
        let obs = reset.observation.as_slice().expect("contiguous");
        assert_eq!(scene_from_observation(obs, None), Some(scene));
        assert!(scene_from_observation(&[0.0; 4], None).is_none());
    }
}
