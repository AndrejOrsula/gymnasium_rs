//! The two scalar erased families and their `Env` dispatch.

use std::collections::BTreeMap;

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvSpec, GymnasiumResult, Info, InfoValue, MutationDisposition, ParamSchema,
    ParameterizedEnv, RenderOutput, ResetOptions, ResetReturn, StepReturn,
};

use super::{AnyNativeContinuousEnvInner, AnyNativeEnvInner, HostInstanceSpec};
use crate::catalog::{NativeEnvCatalog, NativeEnvConfig, NativeEnvKind};
use crate::classic_control::{self, ContinuousAction, DiscreteAction, Observation};

/// Type-erased scalar Rust-native environment.
#[derive(Debug)]
pub struct AnyNativeEnv {
    spec: EnvSpec,
    inner: AnyNativeEnvInner,
}

impl AnyNativeEnvInner {
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        dispatch_discrete!(AnyNativeEnvInner, self, env => env.inner().host_instance_spec(spec))
    }
}

impl AnyNativeContinuousEnvInner {
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        dispatch_continuous!(AnyNativeContinuousEnvInner, self, env => {
            env.inner().host_instance_spec(spec)
        })
    }
}

impl AnyNativeEnv {
    pub(in crate::catalog) fn from_parts(
        template: EnvSpec,
        inner: AnyNativeEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, inner })
    }

    /// The resolved registration spec for this environment instance.
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    /// The public Gymnasium ID for this environment instance.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    /// Action family selected by the resolved catalog row.
    #[must_use]
    pub const fn kind(&self) -> NativeEnvKind {
        self.inner.kind()
    }

    /// Builds a one-element discrete action tensor for this environment.
    ///
    /// # Errors
    ///
    /// Returns
    /// [`GymnasiumError::NdarrayShapeError`](gymnasium_core::GymnasiumError::NdarrayShapeError)
    /// only if `ndarray` rejects the one-element shape, which cannot happen for a single value.
    /// `action` is not range-checked here; [`Env::step`] refuses an index outside the action space.
    pub fn discrete_action(&self, action: usize) -> GymnasiumResult<DiscreteAction> {
        // Every discrete native env encodes actions identically, so there is no
        // per-env variance to dispatch on.
        classic_control::discrete_action(action)
    }

    /// Render one frame and convert it to text.
    ///
    /// Non-text render output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Env::render`], and returns
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`](gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability)
    /// if the configured render mode produces no text.
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        let output = self.render()?;
        super::text_frame::text_frame(self.spec.id(), output)
    }

    /// The parameter schema this environment publishes.
    ///
    /// An erased handle is the only thing a catalog consumer holds, so without this door a
    /// randomization or level-design loop would have to re-derive the schema from the typed
    /// environment it deliberately never names.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        dispatch_discrete!(AnyNativeEnvInner, &self.inner, env => super::access::params_schema_of(env))
    }

    /// Every parameter of this environment, by canonical name.
    #[must_use]
    pub fn params_map(&self) -> BTreeMap<String, InfoValue> {
        dispatch_discrete!(AnyNativeEnvInner, &self.inner, env => env.params_map())
    }

    /// Write the named parameters, leaving the rest alone.
    ///
    /// Static fields, unknown names, and out-of-domain values are refused, and a refused write
    /// changes nothing. The rules are the typed environment's own; this door only erases the
    /// type.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's
    /// [`ParameterizedEnv::set_params_map`]: it refuses every write after close, and refuses an
    /// unknown name, a `Static` field, or an invalid value without changing anything.
    pub fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeEnvInner, &mut self.inner, env => env.set_params_map(map))
    }

    /// Write parameters from the `name=value` text form, which is what a command line carries.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's
    /// [`ParameterizedEnv::set_params_text`]: it refuses every write after close, and refuses
    /// malformed text, an unknown name, a `Static` field, or an invalid value without changing
    /// anything.
    pub fn set_params_text(&mut self, text: &str) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeEnvInner, &mut self.inner, env => env.set_params_text(text))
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
        dispatch_discrete!(AnyNativeEnvInner, &self.inner, env => super::access::action_space_of(env))
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        dispatch_discrete!(AnyNativeEnvInner, &self.inner, env => super::access::observation_space_of(env))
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
            dispatch_discrete!(AnyNativeEnvInner, &self.inner, env => env.disposition()),
            MutationDisposition::Unchanged
        );
        if operable {
            super::admission::admit_discrete_action(
                self.spec.id(),
                <Self as Env>::action_space(self),
                &action,
            )?;
        }
        dispatch_discrete!(AnyNativeEnvInner, &mut self.inner, env => {
            Ok(super::convert::step_return(env.step(action)?))
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_discrete!(AnyNativeEnvInner, &mut self.inner, env => {
            Ok(super::convert::reset_return(env.reset()?))
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_discrete!(AnyNativeEnvInner, &mut self.inner, env => {
            Ok(super::convert::reset_return(env.reset_with(options)?))
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        dispatch_discrete!(AnyNativeEnvInner, &mut self.inner, env => env.render())
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeEnvInner, &mut self.inner, env => env.close())
    }

    fn render_fps(&self) -> Option<u32> {
        dispatch_discrete!(AnyNativeEnvInner, &self.inner, env => env.render_fps())
    }
}

/// Type-erased scalar Rust-native continuous-control environment.
#[derive(Debug)]
pub struct AnyNativeContinuousEnv {
    spec: EnvSpec,
    inner: AnyNativeContinuousEnvInner,
}

impl AnyNativeContinuousEnv {
    pub(in crate::catalog) fn from_parts(
        template: EnvSpec,
        inner: AnyNativeContinuousEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, inner })
    }

    /// The resolved registration spec for this environment instance.
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    /// The public Gymnasium ID for this environment instance.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    /// Builds a one-element continuous action tensor for this environment.
    ///
    /// # Errors
    ///
    /// Returns
    /// [`GymnasiumError::NdarrayShapeError`](gymnasium_core::GymnasiumError::NdarrayShapeError)
    /// only if `ndarray` rejects the one-element shape, which cannot happen for a single value. The
    /// tensor is one-dimensional whatever the action space's shape; use
    /// [`Self::continuous_action_values`] for multi-component actions.
    pub fn continuous_action(&self, action: f32) -> GymnasiumResult<ContinuousAction> {
        classic_control::continuous_action(action)
    }

    /// Build a continuous action tensor using this environment's advertised action shape.
    ///
    /// The scalar [`Self::continuous_action`] convenience remains one-dimensional for
    /// compatibility. Python and other shape-aware adapters use this helper when an
    /// environment advertises more than one action component.
    ///
    /// # Errors
    ///
    /// Returns
    /// [`GymnasiumError::NdarrayShapeError`](gymnasium_core::GymnasiumError::NdarrayShapeError) if
    /// `values.len()` differs from the element count of the action space's shape. Values are not
    /// bounds-checked here.
    pub fn continuous_action_values(&self, values: Vec<f32>) -> GymnasiumResult<ContinuousAction> {
        use gymnasium_core::backend::TensorLike;

        TensorLike::from_shape_vec(<Self as Env>::action_space(self).shape(), values)
    }

    /// Render one frame and convert it to text.
    ///
    /// Non-text render output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Env::render`], and returns
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`](gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability)
    /// if the configured render mode produces no text.
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        let output = self.render()?;
        super::text_frame::text_frame(self.spec.id(), output)
    }

    /// The parameter schema this environment publishes.
    ///
    /// An erased handle is the only thing a catalog consumer holds, so without this door a
    /// randomization or level-design loop would have to re-derive the schema from the typed
    /// environment it deliberately never names.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &self.inner, env => super::access::params_schema_of(env))
    }

    /// Every parameter of this environment, by canonical name.
    #[must_use]
    pub fn params_map(&self) -> BTreeMap<String, InfoValue> {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &self.inner, env => env.params_map())
    }

    /// Write the named parameters, leaving the rest alone.
    ///
    /// Static fields, unknown names, and out-of-domain values are refused, and a refused write
    /// changes nothing. The rules are the typed environment's own; this door only erases the type.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's
    /// [`ParameterizedEnv::set_params_map`]: it refuses every write after close, and refuses an
    /// unknown name, a `Static` field, or an invalid value without changing anything.
    pub fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &mut self.inner, env => {
            env.set_params_map(map)
        })
    }

    /// Write parameters from the `name=value` text form, which is what a command line carries.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's
    /// [`ParameterizedEnv::set_params_text`]: it refuses every write after close, and refuses
    /// malformed text, an unknown name, a `Static` field, or an invalid value without changing
    /// anything.
    pub fn set_params_text(&mut self, text: &str) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &mut self.inner, env => {
            env.set_params_text(text)
        })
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
        dispatch_continuous!(AnyNativeContinuousEnvInner, &self.inner, env => super::access::action_space_of(env))
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &self.inner, env => {
            super::access::observation_space_of(env)
        })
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
            dispatch_continuous!(AnyNativeContinuousEnvInner, &self.inner, env => {
                env.disposition()
            }),
            MutationDisposition::Unchanged
        );
        if operable {
            super::admission::admit_continuous_action(
                self.spec.id(),
                <Self as Env>::action_space(self),
                &action,
            )?;
        }
        dispatch_continuous!(AnyNativeContinuousEnvInner, &mut self.inner, env => {
            Ok(super::convert::step_return(env.step(action)?))
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &mut self.inner, env => {
            Ok(super::convert::reset_return(env.reset()?))
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &mut self.inner, env => {
            Ok(super::convert::reset_return(env.reset_with(options)?))
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &mut self.inner, env => env.render())
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &mut self.inner, env => env.close())
    }

    fn render_fps(&self) -> Option<u32> {
        dispatch_continuous!(AnyNativeContinuousEnvInner, &self.inner, env => env.render_fps())
    }
}
