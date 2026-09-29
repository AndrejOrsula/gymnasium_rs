use super::{Env, Info, IntoInfo, RenderOutput, ResetOptions};
use crate::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, Result, Space,
    backend::{DType, TensorLike},
};

fn provider_unknown(operation: EnvironmentOperation, source: GymnasiumError) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation,
        disposition: MutationDisposition::ProviderUnknown,
        source: Box::new(source),
    }
}

/// Object-safe return value for [`DynEnv::step`].
pub struct DynStepReturn<T, R> {
    pub observation: T,
    pub reward: R,
    pub terminated: bool,
    pub truncated: bool,
    pub info: Info,
}

/// Object-safe return value for [`DynEnv::reset`].
pub struct DynResetReturn<T> {
    pub observation: T,
    pub info: Info,
}

/// Object-safe typed-family scalar environment boundary.
///
/// `Env` remains the typed implementation trait. `DynEnv` erases the concrete action space,
/// observation space, and info type while keeping the scalar dtype, tensor backend, and reward
/// type explicit. It preserves the full runtime protocol, including reset options and render
/// metadata, without losing backend identity.
///
/// The blanket [`Env`] adapter calls each provider method once. Returned provider errors and
/// subsequent [`IntoInfo`] conversion errors carry [`MutationDisposition::ProviderUnknown`],
/// with the original error retained as the source. Erasure does not add lifecycle state,
/// automatic cleanup, retries, rollback, or a panic boundary. Callers own recovery and close.
///
/// Wrapping a provider in [`super::CheckedEnv`] before erasure enforces its lifecycle. Info
/// conversion still occurs after that wrapper's successful call: a conversion failure does not
/// invalidate the wrapper's state. The caller must stop normal use and explicitly reset or close
/// after such an error rather than infer recovery from the wrapped provider's state.
pub trait DynEnv<OA, OT, AA, AT, R>
where
    OA: DType,
    OT: TensorLike<OA>,
    AA: DType,
    AT: TensorLike<AA>,
    R: num_traits::Float,
{
    fn action_space(&self) -> &dyn Space<AA, AT>;

    fn observation_space(&self) -> &dyn Space<OA, OT>;

    fn step(&mut self, action: AT) -> Result<DynStepReturn<OT, R>>;

    fn reset(&mut self) -> Result<DynResetReturn<OT>>;

    fn reset_with(&mut self, options: ResetOptions) -> Result<DynResetReturn<OT>>;

    fn render(&mut self) -> Result<RenderOutput>;

    fn render_fps(&self) -> Option<u32>;

    fn close(&mut self) -> Result<()>;
}

impl<E> DynEnv<E::DType, E::TensorLike, E::ActionDType, E::ActionTensorLike, E::RewardType> for E
where
    E: Env,
    E::InfoType: IntoInfo,
{
    fn action_space(&self) -> &dyn Space<E::ActionDType, E::ActionTensorLike> {
        Env::action_space(self)
    }

    fn observation_space(&self) -> &dyn Space<E::DType, E::TensorLike> {
        Env::observation_space(self)
    }

    fn step(
        &mut self,
        action: E::ActionTensorLike,
    ) -> Result<DynStepReturn<E::TensorLike, E::RewardType>> {
        let step = Env::step(self, action)
            .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
        Ok(DynStepReturn {
            observation: step.observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step
                .info
                .into_info()
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?,
        })
    }

    fn reset(&mut self) -> Result<DynResetReturn<E::TensorLike>> {
        let reset =
            Env::reset(self).map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
        Ok(DynResetReturn {
            observation: reset.observation,
            info: reset
                .info
                .into_info()
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<DynResetReturn<E::TensorLike>> {
        let reset = Env::reset_with(self, options)
            .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
        Ok(DynResetReturn {
            observation: reset.observation,
            info: reset
                .info
                .into_info()
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?,
        })
    }

    fn render(&mut self) -> Result<RenderOutput> {
        Env::render(self).map_err(|err| provider_unknown(EnvironmentOperation::Render, err))
    }

    fn render_fps(&self) -> Option<u32> {
        Env::render_fps(self)
    }

    fn close(&mut self) -> Result<()> {
        Env::close(self).map_err(|err| provider_unknown(EnvironmentOperation::Close, err))
    }
}

pub type BoxDynEnv<OA, OT, AA, AT, R> = Box<dyn DynEnv<OA, OT, AA, AT, R>>;

pub type BoxDynEnvFor<E> = BoxDynEnv<
    <E as Env>::DType,
    <E as Env>::TensorLike,
    <E as Env>::ActionDType,
    <E as Env>::ActionTensorLike,
    <E as Env>::RewardType,
>;

pub trait DynEnvExt: Env + Sized + 'static
where
    Self::InfoType: IntoInfo,
{
    fn boxed_dyn(self) -> BoxDynEnvFor<Self> {
        Box::new(self)
    }
}

impl<E> DynEnvExt for E
where
    E: Env + Sized + 'static,
    E::InfoType: IntoInfo,
{
}
