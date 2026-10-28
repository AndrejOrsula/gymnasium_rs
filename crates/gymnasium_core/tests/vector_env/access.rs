//! SyncVectorEnv mutable-access doors: pessimistic poisoning, cached-space refresh and its
//! failure attribution, and the terminal refusals once close has begun.

use std::panic::AssertUnwindSafe;

use gymnasium_core::space::DiscreteSpace;
use gymnasium_core::{
    GymnasiumError, MutationDisposition, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorOperation, VectorResetOptions,
};

use crate::CounterEnv;

/// Unwrap a `VectorOperationError` for [`VectorOperation::Reset`] with no failed worker or
/// committed prefix, asserting the disposition and returning the source error.
fn reset_access_error(error: GymnasiumError, expected: MutationDisposition) -> GymnasiumError {
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            source,
        } => {
            assert_eq!(operation, VectorOperation::Reset);
            assert_eq!(failed_worker, None);
            assert_eq!(committed_workers, [] as [usize; 0]);
            assert_eq!(disposition, expected);
            *source
        }
        other => panic!("expected a reset-scoped vector operation error, got {other:?}"),
    }
}

fn assert_poisoned_step(env: &mut SyncVectorEnv<CounterEnv>) {
    assert!(matches!(
        env.step(crate::actions(&[0, 0])),
        Err(GymnasiumError::VectorOperationError {
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));
}

#[test]
fn try_envs_mut_poisons_until_a_full_reset() {
    let mut env = crate::sync_env(5, VectorAutoResetMode::NextStep);
    env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
    assert_eq!(env.autoreset_last_step(), [false, false]);

    let workers = env
        .try_envs_mut()
        .expect("open vector grants mutable access");
    assert_eq!(workers.len(), 2);
    assert_eq!(env.disposition(), MutationDisposition::Poisoned);
    assert_poisoned_step(&mut env);

    env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
    let step = env.step(crate::actions(&[1, 0])).unwrap();
    assert_eq!(step.rewards, vec![1.0, 1.0]);
}

#[test]
fn with_envs_mut_refreshes_compatible_spaces_and_returns_the_closure_value() {
    let mut env = crate::sync_env(5, VectorAutoResetMode::NextStep);
    let returned = env
        .with_envs_mut(|workers| {
            for worker in workers.iter_mut() {
                worker.action_space = DiscreteSpace::new(3).unwrap();
            }
            workers.len() * 10
        })
        .expect("compatible mutation refreshes spaces");
    assert_eq!(returned, 20);
    assert_eq!(env.action_space().end(), 3);
    assert_eq!(env.batched_action_space().single_space().end(), 3);
    assert_eq!(env.batched_action_space().num_envs(), 2);
    assert_eq!(env.disposition(), MutationDisposition::Poisoned);
    assert_poisoned_step(&mut env);

    env.reset(VectorResetOptions::new()).unwrap();
    let step = env.step(crate::actions(&[2, 2])).unwrap();
    assert_eq!(step.rewards, vec![1.0, 1.0]);
}

#[test]
fn with_envs_mut_reports_an_incompatible_refresh_as_poisoned() {
    let mut env = crate::sync_env(5, VectorAutoResetMode::NextStep);
    let error = env
        .with_envs_mut(|workers| workers[1].action_space = DiscreteSpace::new(3).unwrap())
        .expect_err("worker 1 no longer matches worker 0");
    let source = reset_access_error(error, MutationDisposition::Poisoned);
    assert!(
        matches!(
            &source,
            GymnasiumError::InvalidConfigError(message)
                if message == "Worker 1 action space is semantically incompatible with worker 0"
        ),
        "{source:?}"
    );
    // The mutation itself ran and the stale cached spaces were kept.
    assert_eq!(env.envs()[1].action_space.end(), 3);
    assert_eq!(env.action_space().end(), 2);
    assert_eq!(env.disposition(), MutationDisposition::Poisoned);
}

#[test]
fn refresh_spaces_after_legacy_mutation_reports_incompatibility_then_recovers() {
    let mut env = crate::sync_env(5, VectorAutoResetMode::NextStep);
    env.envs_mut()[1].observation_space =
        gymnasium_core::space::BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0).unwrap();
    let source = reset_access_error(
        env.refresh_spaces()
            .expect_err("observation shapes diverged"),
        MutationDisposition::Poisoned,
    );
    assert!(
        matches!(
            &source,
            GymnasiumError::InvalidConfigError(message)
                if message == "Worker 1 observation space is semantically incompatible with worker 0"
        ),
        "{source:?}"
    );

    for worker in env.envs_mut() {
        worker.action_space = DiscreteSpace::new(4).unwrap();
        worker.observation_space =
            gymnasium_core::space::BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0).unwrap();
    }
    env.refresh_spaces().expect("compatible spaces refresh");
    assert_eq!(env.action_space().end(), 4);
    assert_eq!(env.disposition(), MutationDisposition::Poisoned);
    env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
}

#[test]
fn mutable_access_doors_refuse_after_close() {
    let mut env = crate::sync_env(5, VectorAutoResetMode::NextStep);
    env.close().unwrap();
    assert_eq!(env.disposition(), MutationDisposition::Closed);

    let closed_source = |error: GymnasiumError| {
        let source = reset_access_error(error, MutationDisposition::Closed);
        assert!(
            matches!(
                &source,
                GymnasiumError::EnvLifecycleError(message)
                    if message == "mutable worker access called after close began"
            ),
            "{source:?}"
        );
    };
    closed_source(env.try_envs_mut().map(|_| ()).unwrap_err());
    closed_source(env.refresh_spaces().unwrap_err());
    let mut called = false;
    closed_source(env.with_envs_mut(|_| called = true).unwrap_err());
    assert!(
        !called,
        "with_envs_mut must not run the closure after close"
    );

    let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let _ = env.envs_mut();
    }))
    .expect_err("legacy envs_mut panics after close");
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(
        message.contains("SyncVectorEnv::envs_mut called after close"),
        "{message}"
    );
    assert_eq!(env.disposition(), MutationDisposition::Closed);

    let workers = env.into_envs();
    assert_eq!(
        workers
            .iter()
            .map(|worker| (worker.worker_id, worker.closed))
            .collect::<Vec<_>>(),
        vec![(0, true), (1, true)]
    );
}
