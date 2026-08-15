//! Autoreset state machine: NextStep/SameStep/Disabled observation and info flows plus per-lane `VectorWorkerStepKind` classification.

use gymnasium_core::{
    InfoValue, VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorStepInfoSource,
    VectorStepObservationSource, VectorWorkerStepKind,
};

use crate::{actions, error_string, sync_env, values};

#[test]
fn next_step_autoreset_returns_final_observation_then_reset_observation() {
    let mut env = sync_env(1, VectorAutoResetMode::NextStep);
    env.reset(VectorResetOptions::new()).unwrap();

    let done_step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(values(&done_step.observations), vec![1.0, 1.0]);
    assert_eq!(done_step.terminations, vec![true, true]);
    assert_eq!(done_step.final_observation_mask, vec![true, true]);
    assert_eq!(
        values(done_step.final_observations.as_ref().unwrap()),
        vec![1.0, 1.0]
    );
    assert_eq!(
        done_step.infos.get("state").unwrap(),
        &[Some(InfoValue::U64(1)), Some(InfoValue::U64(1))]
    );

    let reset_step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(values(&reset_step.observations), vec![0.0, 0.0]);
    assert_eq!(reset_step.rewards, vec![0.0, 0.0]);
    assert_eq!(reset_step.terminations, vec![false, false]);
    assert_eq!(reset_step.auto_reset_mask, vec![true, true]);
}

#[test]
fn same_step_autoreset_preserves_final_observation_and_returns_reset_observation() {
    let mut env = sync_env(1, VectorAutoResetMode::SameStep);
    env.reset(VectorResetOptions::new()).unwrap();

    let step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(values(&step.observations), vec![0.0, 0.0]);
    assert_eq!(step.terminations, vec![true, true]);
    assert_eq!(step.auto_reset_mask, vec![true, true]);
    assert_eq!(step.final_observation_mask, vec![true, true]);
    assert_eq!(
        values(step.final_observations.as_ref().unwrap()),
        vec![1.0, 1.0]
    );
    assert_eq!(
        step.final_infos.get("state").unwrap(),
        &[Some(InfoValue::U64(1)), Some(InfoValue::U64(1))]
    );
    assert_eq!(
        step.infos.get("state").unwrap(),
        &[Some(InfoValue::U64(0)), Some(InfoValue::U64(0))]
    );
}

#[test]
fn worker_step_semantics_classify_same_step_autoreset() {
    let mut env = sync_env(1, VectorAutoResetMode::SameStep);
    env.reset(VectorResetOptions::new()).unwrap();

    let step = env.step(actions(&[0, 1])).unwrap();
    let worker = step.worker_step(0).unwrap();

    assert_eq!(worker.worker_index(), 0);
    assert_eq!(worker.kind(), VectorWorkerStepKind::SameStepAutoReset);
    assert!(worker.done());
    assert!(worker.records_transition());
    assert!(worker.records_reset());
    assert_eq!(
        worker.transition_observation_source(),
        Some(VectorStepObservationSource::FinalObservations),
    );
    assert_eq!(
        worker.transition_info_source(),
        Some(VectorStepInfoSource::FinalInfos),
    );
    assert_eq!(
        worker.reset_observation_source(),
        Some(VectorStepObservationSource::Observations),
    );
    assert_eq!(
        worker.reset_info_source(),
        Some(VectorStepInfoSource::Infos),
    );
}

#[test]
fn worker_step_semantics_classify_next_step_reset_placeholder() {
    let mut env = sync_env(1, VectorAutoResetMode::NextStep);
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 1])).unwrap();

    let reset_step = env.step(actions(&[0, 1])).unwrap();
    let worker = reset_step.worker_step(1).unwrap();

    assert_eq!(worker.worker_index(), 1);
    assert_eq!(worker.kind(), VectorWorkerStepKind::NextStepAutoReset);
    assert!(!worker.done());
    assert!(!worker.records_transition());
    assert!(worker.records_reset());
    assert_eq!(worker.transition_observation_source(), None);
    assert_eq!(worker.transition_info_source(), None);
    assert_eq!(
        worker.reset_observation_source(),
        Some(VectorStepObservationSource::Observations),
    );
    assert_eq!(
        worker.reset_info_source(),
        Some(VectorStepInfoSource::Infos),
    );
}

#[test]
fn disabled_autoreset_requires_reset_masks_after_worker_done() {
    let mut env = sync_env(1, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let done_step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(done_step.terminations, vec![true, true]);

    let err = error_string(env.step(actions(&[0, 1])));
    assert!(err.contains("reset with a reset mask"));

    let partial_reset = env
        .reset(VectorResetOptions::new().with_reset_mask([true, false]))
        .unwrap();
    assert_eq!(values(&partial_reset.observations), vec![0.0, 1.0]);
    assert_eq!(partial_reset.reset_mask, vec![true, false]);

    let err = error_string(env.step(actions(&[0, 1])));
    assert!(err.contains("reset with a reset mask"));

    env.reset(VectorResetOptions::new().with_reset_mask([false, true]))
        .unwrap();
    let step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(step.terminations, vec![true, true]);
}
