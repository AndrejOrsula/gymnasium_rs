//! PRIVATE type-erasure owner for the catalog: the four `AnyNative*` erased
//! environment families (discrete/continuous x scalar/vector), their
//! `Env`/`VectorEnv` dispatch impls, the erased return-type converters, and the
//! text-frame conversion capability policy shared by every erased `render_text*`
//! door. Construction of these types stays in the sibling `construction` owner
//! (fields are `pub(super)` for exactly that constructor); resolution/discovery
//! stays in `descriptors`; this module owns only what an already-constructed
//! erased environment does.

use std::collections::BTreeMap;

use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, InfoValue, MutationDisposition,
    ParamSchema, ParameterizedEnv, RenderOutput, ResetOptions, ResetReturn, StepReturn,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetReturn, VectorStepReturn,
    space::{BoxSpace, DiscreteSpace},
};

use super::adapters::{
    AnyNativeContinuousEnvInner, AnyNativeContinuousVectorEnvInner, AnyNativeEnvInner,
    AnyNativeVectorEnvInner,
};
use super::{NativeEnvCatalog, NativeEnvConfig, NativeEnvKind, unsupported_capability};
use crate::classic_control::{
    AcrobotEnv, CartPoleEnv, ContinuousAction, DiscreteAction, FlappyEnv, MountainCarContinuousEnv,
    MountainCarEnv, Observation, PendulumEnv, PointMassEnv,
};

/// Type-erased scalar Rust-native environment.
pub struct AnyNativeEnv {
    pub(super) spec: EnvSpec,
    pub(super) kind: NativeEnvKind,
    pub(super) inner: AnyNativeEnvInner,
}

impl AnyNativeEnvInner {
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        match self {
            Self::CartPole(env) => env.inner().instance_spec_from(spec),
            Self::MountainCar(_) => Ok(spec),
            Self::Acrobot(env) => env.inner().instance_spec_from(spec),
            Self::Flappy(_) => Ok(spec),
        }
    }
}

impl AnyNativeVectorEnvInner {
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        match self {
            Self::CartPole(envs) => envs
                .envs()
                .first()
                .ok_or_else(vector_spec_error)?
                .inner()
                .instance_spec_from(spec),
            Self::MountainCar(envs) => {
                envs.envs().first().ok_or_else(vector_spec_error)?;
                Ok(spec)
            }
            Self::Acrobot(envs) => envs
                .envs()
                .first()
                .ok_or_else(vector_spec_error)?
                .inner()
                .instance_spec_from(spec),
            Self::Flappy(envs) => {
                envs.envs().first().ok_or_else(vector_spec_error)?;
                Ok(spec)
            }
        }
    }
}

impl AnyNativeContinuousEnvInner {
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        match self {
            Self::Pendulum(env) => env.inner().instance_spec_from(spec),
            Self::MountainCarContinuous(env) => env.inner().instance_spec_from(spec),
            Self::PointMass(env) => env.inner().instance_spec_from(spec),
        }
    }
}

impl AnyNativeContinuousVectorEnvInner {
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        match self {
            Self::Pendulum(envs) => envs
                .envs()
                .first()
                .ok_or_else(vector_spec_error)?
                .inner()
                .instance_spec_from(spec),
            Self::MountainCarContinuous(envs) => envs
                .envs()
                .first()
                .ok_or_else(vector_spec_error)?
                .inner()
                .instance_spec_from(spec),
            Self::PointMass(envs) => envs
                .envs()
                .first()
                .ok_or_else(vector_spec_error)?
                .inner()
                .instance_spec_from(spec),
        }
    }
}

fn vector_spec_error() -> GymnasiumError {
    GymnasiumError::InvalidConfigError(
        "Native vector environment has no workers from which to derive instance metadata"
            .to_string(),
    )
}

impl AnyNativeEnv {
    pub(super) fn from_parts(
        template: EnvSpec,
        kind: NativeEnvKind,
        inner: AnyNativeEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, kind, inner })
    }

    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    #[must_use]
    pub const fn kind(&self) -> NativeEnvKind {
        self.kind
    }

    pub fn discrete_action(&self, action: usize) -> GymnasiumResult<DiscreteAction> {
        // Every discrete native env encodes actions identically, so there is no
        // per-env variance to dispatch on.
        crate::classic_control::discrete_action(action)
    }

    /// Render one frame and convert it to text.
    ///
    /// Non-text render output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        let output = self.render()?;
        text_frame(self.spec.id(), output)
    }

    /// The parameter schema this environment publishes.
    ///
    /// An erased handle is the only thing a catalog consumer holds, so without this door a
    /// randomization or level-design loop would have to re-derive the schema from the typed
    /// environment it deliberately never names.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match &self.inner {
            AnyNativeEnvInner::CartPole(_) => <CartPoleEnv as ParameterizedEnv>::params_schema(),
            AnyNativeEnvInner::MountainCar(_) => {
                <MountainCarEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeEnvInner::Acrobot(_) => <AcrobotEnv as ParameterizedEnv>::params_schema(),
            AnyNativeEnvInner::Flappy(_) => <FlappyEnv as ParameterizedEnv>::params_schema(),
        }
    }

    /// Every parameter of this environment, by canonical name.
    #[must_use]
    pub fn params_map(&self) -> BTreeMap<String, InfoValue> {
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => env.params_map(),
            AnyNativeEnvInner::MountainCar(env) => env.params_map(),
            AnyNativeEnvInner::Acrobot(env) => env.params_map(),
            AnyNativeEnvInner::Flappy(env) => env.params_map(),
        }
    }

    /// Write the named parameters, leaving the rest alone.
    ///
    /// Static fields, unknown names, and out-of-domain values are refused, and a refused write
    /// changes nothing. The rules are the typed environment's own; this door only erases the
    /// type.
    pub fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.set_params_map(map),
            AnyNativeEnvInner::MountainCar(env) => env.set_params_map(map),
            AnyNativeEnvInner::Acrobot(env) => env.set_params_map(map),
            AnyNativeEnvInner::Flappy(env) => env.set_params_map(map),
        }
    }

    /// Write parameters from the `name=value` text form, which is what a command line carries.
    pub fn set_params_text(&mut self, text: &str) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.set_params_text(text),
            AnyNativeEnvInner::MountainCar(env) => env.set_params_text(text),
            AnyNativeEnvInner::Acrobot(env) => env.set_params_text(text),
            AnyNativeEnvInner::Flappy(env) => env.set_params_text(text),
        }
    }
}

impl Env for AnyNativeEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = NativeEnvConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        // `WrappedEnv` also has an inherent, wrapper-folding `action_space()` that shadows the
        // `Env` trait method and returns `Cow` instead of `&Self::ActionSpace`; qualify the call
        // to reach the trait method this impl's own signature needs.
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => Env::action_space(env),
            AnyNativeEnvInner::MountainCar(env) => Env::action_space(env),
            AnyNativeEnvInner::Acrobot(env) => Env::action_space(env),
            AnyNativeEnvInner::Flappy(env) => Env::action_space(env),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => Env::observation_space(env),
            AnyNativeEnvInner::MountainCar(env) => Env::observation_space(env),
            AnyNativeEnvInner::Acrobot(env) => Env::observation_space(env),
            AnyNativeEnvInner::Flappy(env) => Env::observation_space(env),
        }
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        NativeEnvCatalog::new()?.make(cfg)
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        // A closed or poisoned environment reports its own lifecycle error, whatever the action.
        let operable = matches!(
            match &self.inner {
                AnyNativeEnvInner::CartPole(env) => env.disposition(),
                AnyNativeEnvInner::MountainCar(env) => env.disposition(),
                AnyNativeEnvInner::Acrobot(env) => env.disposition(),
                AnyNativeEnvInner::Flappy(env) => env.disposition(),
            },
            MutationDisposition::Unchanged
        );
        if operable {
            admit_discrete_action(self.spec.id(), <Self as Env>::action_space(self), &action)?;
        }
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => Ok(step_return(env.step(action)?)),
            AnyNativeEnvInner::MountainCar(env) => Ok(step_return(env.step(action)?)),
            AnyNativeEnvInner::Acrobot(env) => Ok(step_return(env.step(action)?)),
            AnyNativeEnvInner::Flappy(env) => Ok(step_return(env.step(action)?)),
        }
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => Ok(reset_return(env.reset()?)),
            AnyNativeEnvInner::MountainCar(env) => Ok(reset_return(env.reset()?)),
            AnyNativeEnvInner::Acrobot(env) => Ok(reset_return(env.reset()?)),
            AnyNativeEnvInner::Flappy(env) => Ok(reset_return(env.reset()?)),
        }
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => Ok(reset_return(env.reset_with(options)?)),
            AnyNativeEnvInner::MountainCar(env) => Ok(reset_return(env.reset_with(options)?)),
            AnyNativeEnvInner::Acrobot(env) => Ok(reset_return(env.reset_with(options)?)),
            AnyNativeEnvInner::Flappy(env) => Ok(reset_return(env.reset_with(options)?)),
        }
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.render(),
            AnyNativeEnvInner::MountainCar(env) => env.render(),
            AnyNativeEnvInner::Acrobot(env) => env.render(),
            AnyNativeEnvInner::Flappy(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.close(),
            AnyNativeEnvInner::MountainCar(env) => env.close(),
            AnyNativeEnvInner::Acrobot(env) => env.close(),
            AnyNativeEnvInner::Flappy(env) => env.close(),
        }
    }

    fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => env.render_fps(),
            AnyNativeEnvInner::MountainCar(env) => env.render_fps(),
            AnyNativeEnvInner::Acrobot(env) => env.render_fps(),
            AnyNativeEnvInner::Flappy(env) => env.render_fps(),
        }
    }
}

/// Type-erased scalar Rust-native continuous-control environment.
pub struct AnyNativeContinuousEnv {
    pub(super) spec: EnvSpec,
    pub(super) inner: AnyNativeContinuousEnvInner,
}

impl AnyNativeContinuousEnv {
    pub(super) fn from_parts(
        template: EnvSpec,
        inner: AnyNativeContinuousEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, inner })
    }

    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    pub fn continuous_action(&self, action: f32) -> GymnasiumResult<ContinuousAction> {
        crate::classic_control::continuous_action(action)
    }

    /// Build a continuous action tensor using this environment's advertised action shape.
    ///
    /// The scalar [`Self::continuous_action`] convenience remains one-dimensional for
    /// compatibility. Python and other shape-aware adapters use this helper when an
    /// environment advertises more than one action component.
    pub fn continuous_action_values(&self, values: Vec<f32>) -> GymnasiumResult<ContinuousAction> {
        gymnasium_core::backend::TensorLike::from_shape_vec(
            <Self as Env>::action_space(self).shape(),
            values,
        )
    }

    /// Render one frame and convert it to text.
    ///
    /// Non-text render output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        let output = self.render()?;
        text_frame(self.spec.id(), output)
    }

    /// The parameter schema this environment publishes.
    ///
    /// An erased handle is the only thing a catalog consumer holds, so without this door a
    /// randomization or level-design loop would have to re-derive the schema from the typed
    /// environment it deliberately never names.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(_) => {
                <PendulumEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeContinuousEnvInner::MountainCarContinuous(_) => {
                <MountainCarContinuousEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeContinuousEnvInner::PointMass(_) => {
                <PointMassEnv as ParameterizedEnv>::params_schema()
            }
        }
    }

    /// Every parameter of this environment, by canonical name.
    #[must_use]
    pub fn params_map(&self) -> BTreeMap<String, InfoValue> {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.params_map(),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.params_map(),
            AnyNativeContinuousEnvInner::PointMass(env) => env.params_map(),
        }
    }

    /// Write the named parameters, leaving the rest alone.
    ///
    /// Static fields, unknown names, and out-of-domain values are refused, and a refused write
    /// changes nothing. The rules are the typed environment's own; this door only erases the type.
    pub fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.set_params_map(map),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.set_params_map(map),
            AnyNativeContinuousEnvInner::PointMass(env) => env.set_params_map(map),
        }
    }

    /// Write parameters from the `name=value` text form, which is what a command line carries.
    pub fn set_params_text(&mut self, text: &str) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.set_params_text(text),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.set_params_text(text),
            AnyNativeContinuousEnvInner::PointMass(env) => env.set_params_text(text),
        }
    }
}

impl Env for AnyNativeContinuousEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = NativeEnvConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => Env::action_space(env),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => Env::action_space(env),
            AnyNativeContinuousEnvInner::PointMass(env) => Env::action_space(env),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => Env::observation_space(env),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => Env::observation_space(env),
            AnyNativeContinuousEnvInner::PointMass(env) => Env::observation_space(env),
        }
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        NativeEnvCatalog::new()?.make_continuous(cfg)
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        // A closed or poisoned environment reports its own lifecycle error, whatever the action.
        let operable = matches!(
            match &self.inner {
                AnyNativeContinuousEnvInner::Pendulum(env) => env.disposition(),
                AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.disposition(),
                AnyNativeContinuousEnvInner::PointMass(env) => env.disposition(),
            },
            MutationDisposition::Unchanged
        );
        if operable {
            admit_continuous_action(self.spec.id(), <Self as Env>::action_space(self), &action)?;
        }
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => {
                Ok(continuous_step_return(env.step(action)?))
            }
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_step_return(env.step(action)?))
            }
            AnyNativeContinuousEnvInner::PointMass(env) => {
                Ok(continuous_step_return(env.step(action)?))
            }
        }
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => Ok(continuous_reset_return(env.reset()?)),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_reset_return(env.reset()?))
            }
            AnyNativeContinuousEnvInner::PointMass(env) => {
                Ok(continuous_reset_return(env.reset()?))
            }
        }
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => {
                Ok(continuous_reset_return(env.reset_with(options)?))
            }
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_reset_return(env.reset_with(options)?))
            }
            AnyNativeContinuousEnvInner::PointMass(env) => {
                Ok(continuous_reset_return(env.reset_with(options)?))
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.render(),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.render(),
            AnyNativeContinuousEnvInner::PointMass(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.close(),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.close(),
            AnyNativeContinuousEnvInner::PointMass(env) => env.close(),
        }
    }

    fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.render_fps(),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.render_fps(),
            AnyNativeContinuousEnvInner::PointMass(env) => env.render_fps(),
        }
    }
}

/// Type-erased sync vector over Rust-native environments.
pub struct AnyNativeVectorEnv {
    pub(super) spec: EnvSpec,
    pub(super) kind: NativeEnvKind,
    pub(super) inner: AnyNativeVectorEnvInner,
}

impl AnyNativeVectorEnv {
    pub(super) fn from_parts(
        template: EnvSpec,
        kind: NativeEnvKind,
        inner: AnyNativeVectorEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, kind, inner })
    }

    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    #[must_use]
    pub const fn kind(&self) -> NativeEnvKind {
        self.kind
    }

    /// The parameter schema every lane of this vector environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(_) => {
                <CartPoleEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeVectorEnvInner::MountainCar(_) => {
                <MountainCarEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeVectorEnvInner::Acrobot(_) => {
                <AcrobotEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeVectorEnvInner::Flappy(_) => <FlappyEnv as ParameterizedEnv>::params_schema(),
        }
    }

    /// One lane's parameters, by canonical name.
    pub fn worker_params_map(
        &self,
        worker_index: usize,
    ) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => Ok(env.worker_params(worker_index)?.to_map()),
            AnyNativeVectorEnvInner::MountainCar(env) => {
                Ok(env.worker_params(worker_index)?.to_map())
            }
            AnyNativeVectorEnvInner::Acrobot(env) => Ok(env.worker_params(worker_index)?.to_map()),
            AnyNativeVectorEnvInner::Flappy(env) => Ok(env.worker_params(worker_index)?.to_map()),
        }
    }

    /// Retarget one lane, leaving every other lane's level untouched.
    ///
    /// This is the door a population-based or level-replay loop needs: lanes hold different
    /// levels at the same time, and a write to one is not a write to the batch.
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.set_worker_params_map(worker_index, map),
            AnyNativeVectorEnvInner::MountainCar(env) => {
                env.set_worker_params_map(worker_index, map)
            }
            AnyNativeVectorEnvInner::Acrobot(env) => env.set_worker_params_map(worker_index, map),
            AnyNativeVectorEnvInner::Flappy(env) => env.set_worker_params_map(worker_index, map),
        }
    }

    /// Give every lane the same parameters.
    ///
    /// The whole batch is validated before any lane is written, so a rejected level leaves every
    /// lane exactly as it was.
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.set_all_params_map(map),
            AnyNativeVectorEnvInner::MountainCar(env) => env.set_all_params_map(map),
            AnyNativeVectorEnvInner::Acrobot(env) => env.set_all_params_map(map),
            AnyNativeVectorEnvInner::Flappy(env) => env.set_all_params_map(map),
        }
    }

    /// Render one frame per worker and convert each to text.
    ///
    /// Any non-text worker output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        let outputs = self.render()?;
        let environment_id = self.spec.id();
        outputs
            .into_iter()
            .map(|output| text_frame(environment_id, output))
            .collect()
    }

    /// Returns the natural render cadence reported by the wrapped workers.
    ///
    /// Catalog vectors contain homogeneous environments, so the first worker
    /// is authoritative. An empty vector has no native cadence.
    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.envs().first().and_then(Env::render_fps),
            AnyNativeVectorEnvInner::MountainCar(env) => {
                env.envs().first().and_then(Env::render_fps)
            }
            AnyNativeVectorEnvInner::Acrobot(env) => env.envs().first().and_then(Env::render_fps),
            AnyNativeVectorEnvInner::Flappy(env) => env.envs().first().and_then(Env::render_fps),
        }
    }
}

/// Convert one typed render output into its text frame.
///
/// Non-text output is a capability error instead of a silent empty string:
/// typed values such as scenes are preserved on [`Env::render`] until a caller
/// explicitly asks for text, and a caller that asks for text from an
/// environment whose configured render mode produces none gets an exact
/// diagnostic. The failed conversion only discards the returned render value;
/// it never mutates environment state.
fn text_frame(environment_id: &str, output: RenderOutput) -> GymnasiumResult<String> {
    match output {
        RenderOutput::Text(text) => Ok(text),
        other => Err(unsupported_capability(
            environment_id,
            text_conversion_capability(&other),
        )),
    }
}

/// Exact per-kind capability description for a failed text conversion. Each
/// message names the produced render output, the fix, and that no environment
/// state was mutated.
const fn text_conversion_capability(output: &RenderOutput) -> &'static str {
    match output {
        RenderOutput::None => {
            "text conversion of its 'none' render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
        RenderOutput::RgbArray { .. } => {
            "text conversion of its 'rgb_array' render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
        RenderOutput::Scene(_) => {
            "text conversion of its typed 'scene' render output; read the scene through render() \
             or construct it with a text-producing render mode ('ansi' or 'human'). The render \
             output was discarded and no environment state was mutated"
        }
        RenderOutput::Opaque(_) => {
            "text conversion of its opaque provider render output; construct it with a \
             text-producing render mode ('ansi' or 'human'). The render output was discarded and \
             no environment state was mutated"
        }
        _ => {
            "text conversion of its non-text render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
    }
}

impl VectorEnv for AnyNativeVectorEnv {
    type DType = f32;
    type TensorLike = Observation;
    type BatchedTensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type BatchedActionTensorLike = DiscreteAction;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>;
    type BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.num_envs(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.num_envs(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.num_envs(),
            AnyNativeVectorEnvInner::Flappy(env) => env.num_envs(),
        }
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.auto_reset_mode(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.auto_reset_mode(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.auto_reset_mode(),
            AnyNativeVectorEnvInner::Flappy(env) => env.auto_reset_mode(),
        }
    }

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.action_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.action_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.action_space(),
            AnyNativeVectorEnvInner::Flappy(env) => env.action_space(),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.observation_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.observation_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.observation_space(),
            AnyNativeVectorEnvInner::Flappy(env) => env.observation_space(),
        }
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.batched_action_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.batched_action_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.batched_action_space(),
            AnyNativeVectorEnvInner::Flappy(env) => env.batched_action_space(),
        }
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.batched_observation_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.batched_observation_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.batched_observation_space(),
            AnyNativeVectorEnvInner::Flappy(env) => env.batched_observation_space(),
        }
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => Ok(vector_reset_return(env.reset(options)?)),
            AnyNativeVectorEnvInner::MountainCar(env) => {
                Ok(vector_reset_return(env.reset(options)?))
            }
            AnyNativeVectorEnvInner::Acrobot(env) => Ok(vector_reset_return(env.reset(options)?)),
            AnyNativeVectorEnvInner::Flappy(env) => Ok(vector_reset_return(env.reset(options)?)),
        }
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
            AnyNativeVectorEnvInner::MountainCar(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
            AnyNativeVectorEnvInner::Acrobot(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
            AnyNativeVectorEnvInner::Flappy(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.render(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.render(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.render(),
            AnyNativeVectorEnvInner::Flappy(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.close(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.close(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.close(),
            AnyNativeVectorEnvInner::Flappy(env) => env.close(),
        }
    }
}

/// Type-erased sync vector over Rust-native continuous-control environments.
pub struct AnyNativeContinuousVectorEnv {
    pub(super) spec: EnvSpec,
    pub(super) inner: AnyNativeContinuousVectorEnvInner,
}

impl AnyNativeContinuousVectorEnv {
    pub(super) fn from_parts(
        template: EnvSpec,
        inner: AnyNativeContinuousVectorEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, inner })
    }

    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    /// The parameter schema every lane of this vector environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(_) => {
                <PendulumEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(_) => {
                <MountainCarContinuousEnv as ParameterizedEnv>::params_schema()
            }
            AnyNativeContinuousVectorEnvInner::PointMass(_) => {
                <PointMassEnv as ParameterizedEnv>::params_schema()
            }
        }
    }

    /// One lane's parameters, by canonical name.
    pub fn worker_params_map(
        &self,
        worker_index: usize,
    ) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                Ok(env.worker_params(worker_index)?.to_map())
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                Ok(env.worker_params(worker_index)?.to_map())
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => {
                Ok(env.worker_params(worker_index)?.to_map())
            }
        }
    }

    /// Retarget one lane, leaving every other lane's level untouched.
    ///
    /// This is the door a population-based or level-replay loop needs: lanes hold different
    /// levels at the same time, and a write to one is not a write to the batch.
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                env.set_worker_params_map(worker_index, map)
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.set_worker_params_map(worker_index, map)
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => {
                env.set_worker_params_map(worker_index, map)
            }
        }
    }

    /// Give every lane the same parameters.
    ///
    /// The whole batch is validated before any lane is written, so a rejected level leaves every
    /// lane exactly as it was.
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.set_all_params_map(map),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.set_all_params_map(map)
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.set_all_params_map(map),
        }
    }

    /// Render one frame per worker and convert each to text.
    ///
    /// Any non-text worker output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        let outputs = self.render()?;
        let environment_id = self.spec.id();
        outputs
            .into_iter()
            .map(|output| text_frame(environment_id, output))
            .collect()
    }

    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                env.envs().first().and_then(Env::render_fps)
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.envs().first().and_then(Env::render_fps)
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => {
                env.envs().first().and_then(Env::render_fps)
            }
        }
    }
}

impl VectorEnv for AnyNativeContinuousVectorEnv {
    type DType = f32;
    type TensorLike = Observation;
    type BatchedTensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type BatchedActionTensorLike = ContinuousAction;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>;
    type BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.num_envs(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.num_envs(),
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.num_envs(),
        }
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.auto_reset_mode(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.auto_reset_mode(),
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.auto_reset_mode(),
        }
    }

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.action_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.action_space(),
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.action_space(),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.observation_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.observation_space()
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.observation_space(),
        }
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.batched_action_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.batched_action_space()
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.batched_action_space(),
        }
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.batched_observation_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.batched_observation_space()
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.batched_observation_space(),
        }
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                Ok(continuous_vector_reset_return(env.reset(options)?))
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_vector_reset_return(env.reset(options)?))
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => {
                Ok(continuous_vector_reset_return(env.reset(options)?))
            }
        }
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                Ok(continuous_vector_step_return(env.step(actions)?))
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_vector_step_return(env.step(actions)?))
            }
            AnyNativeContinuousVectorEnvInner::PointMass(env) => {
                Ok(continuous_vector_step_return(env.step(actions)?))
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.render(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.render(),
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.close(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.close(),
            AnyNativeContinuousVectorEnvInner::PointMass(env) => env.close(),
        }
    }
}

/// Refuse a discrete action every native env would refuse, before the wrapped
/// provider sees it. The wrapper stack reports any provider step error as
/// unknown provider state, but a native env rejects an out-of-space action
/// before it mutates anything, so this refusal can truthfully say so.
fn admit_discrete_action(
    env_id: &str,
    action_space: &DiscreteSpace,
    action: &DiscreteAction,
) -> GymnasiumResult<()> {
    use gymnasium_core::Space;

    match action_space.check(action).issue() {
        None => Ok(()),
        Some(issue) => Err(unchanged_step_error(format!(
            "{env_id} action rejected by action_space: {issue}"
        ))),
    }
}

/// Refuse a continuous action every native env would refuse: a wrong shape,
/// non-contiguous storage or a non-finite value. Finite values outside the
/// bounds are admitted, because the native envs clip them as Gymnasium does.
fn admit_continuous_action(
    env_id: &str,
    action_space: &BoxSpace<f32>,
    action: &ContinuousAction,
) -> GymnasiumResult<()> {
    if action.shape() != action_space.shape() {
        return Err(unchanged_step_error(format!(
            "{env_id} action must have shape {:?}, got {:?}",
            action_space.shape(),
            action.shape()
        )));
    }
    let Some(values) = action.as_slice_memory_order() else {
        return Err(unchanged_step_error(format!(
            "{env_id} action must be contiguous"
        )));
    };
    if let Some(value) = values.iter().find(|value| !value.is_finite()) {
        return Err(unchanged_step_error(format!(
            "{env_id} action must be finite, got {value}"
        )));
    }
    Ok(())
}

fn unchanged_step_error(message: String) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation: gymnasium_core::EnvironmentOperation::Step,
        disposition: gymnasium_core::MutationDisposition::Unchanged,
        source: Box::new(GymnasiumError::ValueError(message)),
    }
}

fn step_return<E>(step: StepReturn<E>) -> StepReturn<AnyNativeEnv>
where
    E: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
{
    StepReturn {
        observation: step.observation,
        reward: step.reward,
        terminated: step.terminated,
        truncated: step.truncated,
        info: step.info,
    }
}

fn reset_return<E>(reset: ResetReturn<E>) -> ResetReturn<AnyNativeEnv>
where
    E: Env<TensorLike = Observation, InfoType = Info>,
{
    ResetReturn {
        observation: reset.observation,
        info: reset.info,
    }
}

fn vector_reset_return<V>(reset: VectorResetReturn<V>) -> VectorResetReturn<AnyNativeVectorEnv>
where
    V: VectorEnv<
            DType = f32,
            TensorLike = Observation,
            BatchedTensorLike = Observation,
            ActionDType = usize,
            ActionTensorLike = DiscreteAction,
            BatchedActionTensorLike = DiscreteAction,
            ActionSpace = DiscreteSpace,
            ObservationSpace = BoxSpace<f32>,
            BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>,
            BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
            RewardType = f32,
        >,
{
    VectorResetReturn {
        observations: reset.observations,
        infos: reset.infos,
        reset_mask: reset.reset_mask,
    }
}

fn vector_step_return<V>(step: VectorStepReturn<V>) -> VectorStepReturn<AnyNativeVectorEnv>
where
    V: VectorEnv<
            DType = f32,
            TensorLike = Observation,
            BatchedTensorLike = Observation,
            ActionDType = usize,
            ActionTensorLike = DiscreteAction,
            BatchedActionTensorLike = DiscreteAction,
            ActionSpace = DiscreteSpace,
            ObservationSpace = BoxSpace<f32>,
            BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>,
            BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
            RewardType = f32,
        >,
{
    VectorStepReturn {
        observations: step.observations,
        rewards: step.rewards,
        terminations: step.terminations,
        truncations: step.truncations,
        infos: step.infos,
        auto_reset_mask: step.auto_reset_mask,
        final_observation_mask: step.final_observation_mask,
        final_observations: step.final_observations,
        final_infos: step.final_infos,
    }
}

fn continuous_step_return<E>(step: StepReturn<E>) -> StepReturn<AnyNativeContinuousEnv>
where
    E: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
{
    StepReturn {
        observation: step.observation,
        reward: step.reward,
        terminated: step.terminated,
        truncated: step.truncated,
        info: step.info,
    }
}

fn continuous_reset_return<E>(reset: ResetReturn<E>) -> ResetReturn<AnyNativeContinuousEnv>
where
    E: Env<TensorLike = Observation, InfoType = Info>,
{
    ResetReturn {
        observation: reset.observation,
        info: reset.info,
    }
}

fn continuous_vector_reset_return<V>(
    reset: VectorResetReturn<V>,
) -> VectorResetReturn<AnyNativeContinuousVectorEnv>
where
    V: VectorEnv<
            DType = f32,
            TensorLike = Observation,
            BatchedTensorLike = Observation,
            ActionDType = f32,
            ActionTensorLike = ContinuousAction,
            BatchedActionTensorLike = ContinuousAction,
            ActionSpace = BoxSpace<f32>,
            ObservationSpace = BoxSpace<f32>,
            BatchedActionSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
            BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
            RewardType = f32,
        >,
{
    VectorResetReturn {
        observations: reset.observations,
        infos: reset.infos,
        reset_mask: reset.reset_mask,
    }
}

fn continuous_vector_step_return<V>(
    step: VectorStepReturn<V>,
) -> VectorStepReturn<AnyNativeContinuousVectorEnv>
where
    V: VectorEnv<
            DType = f32,
            TensorLike = Observation,
            BatchedTensorLike = Observation,
            ActionDType = f32,
            ActionTensorLike = ContinuousAction,
            BatchedActionTensorLike = ContinuousAction,
            ActionSpace = BoxSpace<f32>,
            ObservationSpace = BoxSpace<f32>,
            BatchedActionSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
            BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
            RewardType = f32,
        >,
{
    VectorStepReturn {
        observations: step.observations,
        rewards: step.rewards,
        terminations: step.terminations,
        truncations: step.truncations,
        infos: step.infos,
        auto_reset_mask: step.auto_reset_mask,
        final_observation_mask: step.final_observation_mask,
        final_observations: step.final_observations,
        final_infos: step.final_infos,
    }
}
