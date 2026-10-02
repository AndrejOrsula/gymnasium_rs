//! `VectorResetOptions` plan resolution and sync reset atomicity: mask/seed/option validation, per-worker forwarding, worker context on inner errors, and no mutation on invalid plans.

use gymnasium_core::{
    GymnasiumError, InfoValue, MutationDisposition, ResetOptions, VectorAutoResetMode, VectorEnv,
    VectorOperation, VectorResetOptions,
};
use std::collections::BTreeMap;

use crate::{actions, sync_env, sync_env_n, values};

#[test]
fn vector_reset_options_resolve_masks_seeds_and_invalid_combinations() {
    let plan = VectorResetOptions::new()
        .with_worker_seeds([Some(3), None])
        .resolve(2)
        .unwrap();
    assert_eq!(plan.reset_mask(), &[true, true]);
    assert_eq!(plan.worker_options()[0].seed(), Some(3));
    assert!(plan.worker_options()[1].is_empty());

    let error = VectorResetOptions::new()
        .with_reset_mask([true])
        .resolve(2)
        .unwrap_err();
    assert!(error.to_string().contains("Reset mask must have length 2"));

    let error = VectorResetOptions::new()
        .with_worker_options([ResetOptions::new()])
        .resolve(2)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Vector worker reset options must have length 2")
    );

    let plan = VectorResetOptions::new()
        .with_reset_mask([false, false])
        .resolve(2)
        .expect("an all-false mask is a valid post-reset no-op");
    assert_eq!(plan.reset_mask(), &[false, false]);

    let error = VectorResetOptions::new()
        .with_reset_mask([false, true])
        .with_worker_seeds([Some(5), None])
        .resolve(2)
        .unwrap_err();
    assert!(matches!(
        error,
        GymnasiumError::VectorWorkerError {
            operation: "reset option validation",
            worker_index: 0,
            ..
        }
    ));
}

#[test]
fn sync_vector_reset_forwards_per_worker_seed_and_info_options() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    let mut worker_zero_info = BTreeMap::new();
    worker_zero_info.insert(
        "difficulty".to_string(),
        InfoValue::String("hard".to_string()),
    );

    let reset = env
        .reset(VectorResetOptions::new().with_worker_options([
            ResetOptions::new().with_seed(7).with_info(worker_zero_info),
            ResetOptions::new().with_seed(9),
        ]))
        .unwrap();
    assert_eq!(
        reset.infos.get("reset_seed").unwrap(),
        &[Some(InfoValue::U64(7)), Some(InfoValue::U64(9))]
    );
    assert_eq!(
        reset.infos.get("difficulty").unwrap(),
        &[Some(InfoValue::String("hard".to_string())), None]
    );

    let partial = env
        .reset(
            VectorResetOptions::new()
                .with_reset_mask([true, false])
                .with_worker_seeds([Some(11), None]),
        )
        .unwrap();
    assert_eq!(partial.reset_mask, vec![true, false]);
    assert_eq!(
        partial.infos.get("reset_seed").unwrap(),
        &[Some(InfoValue::U64(11)), None]
    );
}

#[test]
fn sync_vector_reset_preserves_worker_context_for_inner_errors() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let states_before = env
        .envs()
        .iter()
        .map(|worker| worker.state)
        .collect::<Vec<_>>();
    let mut rejected_info = BTreeMap::new();
    rejected_info.insert("reject".to_string(), InfoValue::Bool(true));

    let error = match env.reset(
        VectorResetOptions::new()
            .with_reset_mask([false, true])
            .with_worker_options([
                ResetOptions::new(),
                ResetOptions::new().with_info(rejected_info),
            ]),
    ) {
        Ok(_) => panic!("worker reset rejection should fail"),
        Err(error) => error,
    };
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            source,
        } => {
            assert_eq!(operation, VectorOperation::Reset);
            assert_eq!(failed_worker, Some(1));
            assert_eq!(committed_workers, [] as [usize; 0]);
            assert_eq!(disposition, MutationDisposition::ProviderUnknown);
            assert!(
                source
                    .to_string()
                    .contains("counter rejected requested reset options")
            );
        }
        error => panic!("expected structured vector worker error, got {error}"),
    }
    assert_eq!(
        env.envs()
            .iter()
            .map(|worker| worker.state)
            .collect::<Vec<_>>(),
        states_before
    );

    assert!(matches!(
        env.step(actions(&[0, 1])),
        Err(GymnasiumError::VectorOperationError {
            operation: VectorOperation::Step,
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));
    assert!(matches!(
        env.reset(VectorResetOptions::new().with_reset_mask([true, false])),
        Err(GymnasiumError::VectorOperationError {
            operation: VectorOperation::Reset,
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 1])).unwrap();
}

#[test]
fn sync_vector_reset_batching_failure_keeps_publication_atomic() {
    let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
    env.envs_mut()[1].malformed_reset_observation = true;

    let error = match env.reset(VectorResetOptions::new()) {
        Ok(_) => panic!("a malformed reset observation must fail batching"),
        Err(error) => error,
    };
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            ..
        } => {
            assert_eq!(operation, VectorOperation::Reset);
            assert_eq!(failed_worker, None);
            assert_eq!(committed_workers, vec![0, 1, 2]);
            assert_eq!(disposition, MutationDisposition::Poisoned);
        }
        error => panic!("expected a poisoned batching error, got {error:?}"),
    }
    assert_eq!(
        env.envs()
            .iter()
            .map(|worker| worker.state)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(0), Some(0)],
        "providers may have reset, but wrapper publication waits for batch success"
    );

    assert!(matches!(
        env.reset(VectorResetOptions::new().with_reset_mask([true, false, false])),
        Err(GymnasiumError::VectorOperationError {
            operation: VectorOperation::Reset,
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));

    env.envs_mut()[1].malformed_reset_observation = false;
    let reset = env
        .reset(VectorResetOptions::new())
        .expect("a full reset recovers the poisoned vector");
    assert_eq!(values(&reset.observations), vec![0.0, 0.0, 0.0]);
}

#[test]
fn sync_vector_reset_rejects_invalid_plan_before_mutating_workers() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 1])).unwrap();
    let states_before = env
        .envs()
        .iter()
        .map(|worker| worker.state)
        .collect::<Vec<_>>();

    let result = env.reset(
        VectorResetOptions::new()
            .with_reset_mask([false, true])
            .with_worker_seeds([Some(5), None]),
    );
    assert!(result.is_err());
    assert_eq!(
        env.envs()
            .iter()
            .map(|worker| worker.state)
            .collect::<Vec<_>>(),
        states_before
    );
}
