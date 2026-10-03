//! Re-type a concrete environment's returns as the erased family's.
//!
//! Every host environment and every erased family agree on observation, reward, and info types,
//! so each conversion only moves fields between two instantiations of the same return struct.
//! One generic per return shape serves all four erased families.

use gymnasium_core::{
    Env, Info, ResetReturn, StepReturn, VectorEnv, VectorResetReturn, VectorStepReturn,
};

use crate::classic_control::Observation;

pub(super) fn step_return<Source, Target>(step: StepReturn<Source>) -> StepReturn<Target>
where
    Source: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
    Target: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
{
    StepReturn {
        observation: step.observation,
        reward: step.reward,
        terminated: step.terminated,
        truncated: step.truncated,
        info: step.info,
    }
}

pub(super) fn reset_return<Source, Target>(reset: ResetReturn<Source>) -> ResetReturn<Target>
where
    Source: Env<TensorLike = Observation, InfoType = Info>,
    Target: Env<TensorLike = Observation, InfoType = Info>,
{
    ResetReturn {
        observation: reset.observation,
        info: reset.info,
    }
}

pub(super) fn vector_reset_return<Source, Target>(
    reset: VectorResetReturn<Source>,
) -> VectorResetReturn<Target>
where
    Source: VectorEnv<BatchedTensorLike = Observation>,
    Target: VectorEnv<BatchedTensorLike = Observation>,
{
    VectorResetReturn {
        observations: reset.observations,
        infos: reset.infos,
        reset_mask: reset.reset_mask,
    }
}

pub(super) fn vector_step_return<Source, Target>(
    step: VectorStepReturn<Source>,
) -> VectorStepReturn<Target>
where
    Source: VectorEnv<BatchedTensorLike = Observation, RewardType = f32>,
    Target: VectorEnv<BatchedTensorLike = Observation, RewardType = f32>,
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
