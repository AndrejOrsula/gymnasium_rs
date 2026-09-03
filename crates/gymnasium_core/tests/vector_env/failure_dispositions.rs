//! Sync vector failure attribution for reset/step/close: failed-worker and committed-worker reporting, ProviderUnknown/Poisoned/Closed dispositions, and close-at-most-once.

use gymnasium_core::{
    GymnasiumError, MutationDisposition, VectorAutoResetMode, VectorEnv, VectorOperation,
    VectorResetOptions,
};

use crate::{actions, sync_env_n};

fn assert_operation_error(
    error: GymnasiumError,
    expected_operation: VectorOperation,
    expected_worker: Option<usize>,
    expected_committed: &[usize],
    expected_disposition: MutationDisposition,
) {
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            ..
        } => {
            assert_eq!(operation, expected_operation);
            assert_eq!(failed_worker, expected_worker);
            assert_eq!(committed_workers, expected_committed);
            assert_eq!(disposition, expected_disposition);
        }
        error => panic!("expected vector operation error, got {error:?}"),
    }
}

#[test]
fn sync_vector_reports_first_middle_and_final_reset_failures() {
    for failed_worker in 0..3 {
        let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
        env.envs_mut()[failed_worker].fail_reset = true;
        let error = match env.reset(VectorResetOptions::new()) {
            Ok(_) => panic!("injected reset failure unexpectedly succeeded"),
            Err(error) => error,
        };
        let committed = (0..failed_worker).collect::<Vec<_>>();
        assert_operation_error(
            error,
            VectorOperation::Reset,
            Some(failed_worker),
            &committed,
            MutationDisposition::ProviderUnknown,
        );
        assert!(matches!(
            env.step(actions(&[0, 0, 0])),
            Err(GymnasiumError::VectorOperationError {
                disposition: MutationDisposition::Poisoned,
                ..
            })
        ));
    }
}

#[test]
fn sync_vector_reports_first_middle_and_final_step_failures() {
    for failed_worker in 0..3 {
        let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
        env.envs_mut()[failed_worker].fail_step = true;
        // The legacy mutable door pessimistically poisons the aggregate. Configure before the
        // full reset so that reset is the explicit recovery boundary, then inject the provider
        // failure from a healthy lifecycle state.
        env.reset(VectorResetOptions::new()).unwrap();
        let error = match env.step(actions(&[0, 0, 0])) {
            Ok(_) => panic!("injected step failure unexpectedly succeeded"),
            Err(error) => error,
        };
        let committed = (0..failed_worker).collect::<Vec<_>>();
        assert_operation_error(
            error,
            VectorOperation::Step,
            Some(failed_worker),
            &committed,
            MutationDisposition::ProviderUnknown,
        );
        assert_eq!(env.envs()[failed_worker].state, Some(1));
    }
}

#[test]
fn sync_vector_catches_first_middle_and_final_worker_step_panics() {
    for panicked_worker in 0..3 {
        let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
        env.envs_mut()[panicked_worker].panic_step = true;
        // The legacy mutable door poisons the aggregate. Recover before injecting the provider
        // panic so the error proves worker-call containment rather than preflight rejection.
        env.reset(VectorResetOptions::new()).unwrap();

        let error = match env.step(actions(&[0, 0, 0])) {
            Ok(_) => panic!("injected worker panic unexpectedly succeeded"),
            Err(error) => error,
        };
        let committed = (0..panicked_worker).collect::<Vec<_>>();
        assert_operation_error(
            error,
            VectorOperation::Step,
            Some(panicked_worker),
            &committed,
            MutationDisposition::ProviderUnknown,
        );

        assert!(matches!(
            env.step(actions(&[0, 0, 0])),
            Err(GymnasiumError::VectorOperationError {
                operation: VectorOperation::Step,
                failed_worker: None,
                committed_workers,
                disposition: MutationDisposition::Poisoned,
                ..
            }) if committed_workers.is_empty()
        ));

        env.close()
            .expect("poisoned vector still closes every worker");
        assert_eq!(env.disposition(), MutationDisposition::Closed);
        assert!(env.envs().iter().all(|worker| worker.close_attempts == 1));
        assert!(matches!(
            env.step(actions(&[0, 0, 0])),
            Err(GymnasiumError::VectorOperationError {
                operation: VectorOperation::Step,
                disposition: MutationDisposition::Closed,
                ..
            })
        ));
        env.close().expect("successful close is idempotent");
        assert!(env.envs().iter().all(|worker| worker.close_attempts == 1));
    }
}

#[test]
fn sync_vector_poisoned_after_post_mutation_batching_failure() {
    let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
    env.envs_mut()[1].malformed_step_observation = true;
    env.reset(VectorResetOptions::new()).unwrap();

    let error = match env.step(actions(&[0, 0, 0])) {
        Ok(_) => panic!("malformed worker observation unexpectedly batched"),
        Err(error) => error,
    };
    assert_operation_error(
        error,
        VectorOperation::Step,
        None,
        &[0, 1, 2],
        MutationDisposition::Poisoned,
    );
    assert!(env.envs().iter().all(|worker| worker.state == Some(1)));
    assert!(matches!(
        env.step(actions(&[0, 0, 0])),
        Err(GymnasiumError::VectorOperationError {
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));

    env.envs_mut()[1].malformed_step_observation = false;
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 0, 0])).unwrap();
}

#[test]
fn sync_vector_final_observation_batching_failure_keeps_step_unpublished() {
    let mut env = sync_env_n(3, 1, VectorAutoResetMode::SameStep);
    env.envs_mut()[1].malformed_step_observation = true;
    env.reset(VectorResetOptions::new()).unwrap();

    let error = match env.step(actions(&[0, 0, 0])) {
        Ok(_) => panic!("a malformed final observation must fail batching"),
        Err(error) => error,
    };
    assert_operation_error(
        error,
        VectorOperation::Step,
        None,
        &[0, 1, 2],
        MutationDisposition::Poisoned,
    );
    assert_eq!(
        env.envs()
            .iter()
            .map(|worker| worker.state)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(0), Some(0)],
        "same-step reset providers commit, but the failed aggregate is not published"
    );

    env.envs_mut()[1].malformed_step_observation = false;
    env.reset(VectorResetOptions::new())
        .expect("a full reset recovers the poisoned vector");
    let step = env
        .step(actions(&[0, 0, 0]))
        .expect("final observation batching recovers after reset");
    assert_eq!(step.observations.shape(), &[3, 1]);
    assert_eq!(step.final_observation_mask, vec![true, true, true]);
}

#[test]
fn sync_vector_close_attempts_each_worker_at_most_once_and_reports_failures() {
    for failed_worker in 0..3 {
        let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
        env.envs_mut()[failed_worker].fail_close = true;
        let error = env.close().unwrap_err();
        let committed = (0..3)
            .filter(|worker| *worker != failed_worker)
            .collect::<Vec<_>>();
        assert_operation_error(
            error,
            VectorOperation::Close,
            Some(failed_worker),
            &committed,
            MutationDisposition::ProviderUnknown,
        );
        assert!(env.envs().iter().all(|worker| worker.close_attempts == 1));

        let second = env.close().unwrap_err();
        assert_operation_error(
            second,
            VectorOperation::Close,
            None,
            &[],
            MutationDisposition::Closed,
        );
        assert!(env.envs().iter().all(|worker| worker.close_attempts == 1));
    }
}
