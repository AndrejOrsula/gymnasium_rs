//! Persistent-worker parity and cooperative lifecycle/error probes.

use crate::{
    CounterEnv, GymnasiumError, GymnasiumResult, Obs, SyncVectorEnv, VectorAutoResetMode,
    VectorEnv, VectorResetOptions, VectorStepReturn,
};
use gymnasium_core::{
    AsyncVectorEnv, CheckOptions, MutationDisposition, WrappedEnv, Wrapper, env as core_env,
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::thread::ThreadId;
use std::time::Duration;

const MODES: [VectorAutoResetMode; 3] = [
    VectorAutoResetMode::NextStep,
    VectorAutoResetMode::SameStep,
    VectorAutoResetMode::Disabled,
];

fn workers(lanes: usize) -> Vec<CounterEnv> {
    (0..lanes)
        .map(|lane| {
            CounterEnv::with(lane, 2 + lane % 3).expect("counter worker configuration is valid")
        })
        .collect()
}
fn bits(obs: &Obs) -> Vec<u32> {
    obs.iter().map(|v| v.to_bits()).collect()
}
fn assert_step<A, B>(a: VectorStepReturn<A>, b: VectorStepReturn<B>)
where
    A: VectorEnv<BatchedTensorLike = Obs, RewardType = f32>,
    B: VectorEnv<BatchedTensorLike = Obs, RewardType = f32>,
{
    assert_eq!(a.observations.shape(), b.observations.shape());
    assert_eq!(bits(&a.observations), bits(&b.observations));
    assert_eq!(
        a.rewards.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.rewards.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a.terminations, b.terminations);
    assert_eq!(a.truncations, b.truncations);
    assert_eq!(a.infos, b.infos);
    assert_eq!(a.auto_reset_mask, b.auto_reset_mask);
    assert_eq!(a.final_observation_mask, b.final_observation_mask);
    assert_eq!(
        a.final_observations.as_ref().map(bits),
        b.final_observations.as_ref().map(bits)
    );
    assert_eq!(a.final_infos, b.final_infos);
}
#[test]
fn bitwise_parity_all_modes_and_widths() {
    for mode in MODES {
        for lanes in [1, 8, 64] {
            let mut sync = SyncVectorEnv::from_envs(workers(lanes), mode).unwrap();
            let mut asynchronous = AsyncVectorEnv::from_envs(workers(lanes), mode).unwrap();
            let a = sync
                .reset(VectorResetOptions::new().with_base_seed(13))
                .unwrap();
            let b = asynchronous
                .reset(VectorResetOptions::new().with_base_seed(13))
                .unwrap();
            assert_eq!(bits(&a.observations), bits(&b.observations));
            assert_eq!(a.infos, b.infos);
            let mut ended = 0;
            for step in 0..16 {
                let action =
                    crate::actions(&(0..lanes).map(|lane| (lane + step) % 2).collect::<Vec<_>>());
                let a = sync.step(action.clone()).unwrap();
                let b = asynchronous.step(action).unwrap();
                let mask = a.final_observation_mask.clone();
                ended += mask.iter().filter(|&&v| v).count();
                assert_step(a, b);
                if mode == VectorAutoResetMode::Disabled && mask.iter().any(|&v| v) {
                    let opts = VectorResetOptions::new().with_reset_mask(mask);
                    let a = sync.reset(opts.clone()).unwrap();
                    let b = asynchronous.reset(opts).unwrap();
                    assert_eq!(bits(&a.observations), bits(&b.observations));
                    assert_eq!(a.infos, b.infos);
                    assert_eq!(a.reset_mask, b.reset_mask);
                }
            }
            assert!(ended >= lanes);
            asynchronous.close().unwrap();
            asynchronous.close().unwrap();
            sync.close().unwrap();
        }
    }
}
#[test]
fn conformance_and_reset_plan_admission() {
    for mode in MODES {
        let mut env = AsyncVectorEnv::from_envs(workers(8), mode).unwrap();
        let report =
            core_env::check_vector_env(&mut env, CheckOptions::strict().with_seed(13)).unwrap();
        assert!(report.is_ok(), "{report:?}");
        let mut env = AsyncVectorEnv::from_envs(workers(8), mode).unwrap();
        let first = env
            .reset(VectorResetOptions::new().with_base_seed(5))
            .unwrap();
        for options in [
            VectorResetOptions::new().with_reset_mask(vec![true]),
            VectorResetOptions::new().with_base_seed(u64::MAX),
            VectorResetOptions::new()
                .with_reset_mask(vec![false; 8])
                .with_worker_seeds(vec![Some(1); 8]),
        ] {
            let error = env.reset_async(options).unwrap_err();
            assert!(matches!(
                error,
                GymnasiumError::VectorOperationError {
                    disposition: MutationDisposition::Unchanged,
                    ..
                }
            ));
        }
        let mask = vec![true, false, true, false, true, false, true, false];
        let plan = VectorResetOptions::new()
            .with_reset_mask(mask.clone())
            .with_base_seed(42);
        let mut sync = SyncVectorEnv::from_envs(workers(8), mode).unwrap();
        sync.reset(VectorResetOptions::new().with_base_seed(5))
            .unwrap();
        let expected = sync.reset(plan.clone()).unwrap();
        env.reset_async(plan).unwrap();
        let actual = env.reset_wait(None).unwrap();
        assert_eq!(bits(&actual.observations), bits(&expected.observations));
        assert_eq!(actual.reset_mask, mask);
        assert_eq!(actual.infos, expected.infos);
        assert_eq!(actual.observations[[1, 0]], first.observations[[1, 0]]);
    }
}

#[derive(Default)]
struct Control {
    owner: Mutex<Option<ThreadId>>,
    reset_only: AtomicUsize,
    step_fault: AtomicUsize,
    reset_fault: AtomicUsize,
    closes: AtomicUsize,
    gate: Mutex<(bool, bool)>,
    wake: Condvar,
}
impl Control {
    fn record_thread(&self) {
        let current = thread::current().id();
        let mut owner = self.owner.lock().unwrap();
        if let Some(previous) = *owner {
            assert_eq!(previous, current);
        } else {
            *owner = Some(current);
        }
    }
    fn block(&self) {
        *self.gate.lock().unwrap() = (true, false);
    }
    fn enter(&self) {
        self.record_thread();
        let mut gate = self.gate.lock().unwrap();
        gate.1 = true;
        self.wake.notify_all();
        while gate.0 {
            gate = self.wake.wait(gate).unwrap();
        }
    }
    fn entered(&self) {
        let gate = self.gate.lock().unwrap();
        let (gate, timeout) = self
            .wake
            .wait_timeout_while(gate, Duration::from_secs(10), |g| !g.1)
            .unwrap();
        assert!(gate.1 && !timeout.timed_out());
    }
    fn release(&self) {
        self.gate.lock().unwrap().0 = false;
        self.wake.notify_all();
    }
}
struct Release(Arc<Control>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.release();
    }
}
struct Hooks(Arc<Control>);
fn fault(code: usize) -> GymnasiumResult<()> {
    match code {
        1 => Err(GymnasiumError::ValueError("injected fault".to_string())),
        2 => panic!("injected panic"),
        _ => Ok(()),
    }
}
impl Wrapper<CounterEnv> for Hooks {
    fn pre_step(&mut self, _: &CounterEnv) -> GymnasiumResult<()> {
        if self.0.reset_only.load(Ordering::SeqCst) == 0 {
            self.0.enter();
        }
        fault(self.0.step_fault.load(Ordering::SeqCst))
    }
    fn pre_reset(&mut self, _: &CounterEnv) -> GymnasiumResult<()> {
        self.0.enter();
        fault(self.0.reset_fault.load(Ordering::SeqCst))
    }
    fn pre_close(&mut self, _: &CounterEnv) -> GymnasiumResult<()> {
        self.0.record_thread();
        let _gate = self.0.gate.lock().unwrap();
        self.0.closes.fetch_add(1, Ordering::SeqCst);
        self.0.wake.notify_all();
        Ok(())
    }
}
type Controlled = AsyncVectorEnv<WrappedEnv<CounterEnv>>;
fn controlled_workers(lanes: usize) -> (Vec<WrappedEnv<CounterEnv>>, Vec<Arc<Control>>) {
    let controls = (0..lanes)
        .map(|_| Arc::new(Control::default()))
        .collect::<Vec<_>>();
    let envs = workers(lanes)
        .into_iter()
        .zip(&controls)
        .map(|(env, c)| WrappedEnv::new(env).with_wrapper(Hooks(Arc::clone(c))))
        .collect();
    (envs, controls)
}
fn controlled(lanes: usize, mode: VectorAutoResetMode) -> (Controlled, Vec<Arc<Control>>) {
    let (envs, controls) = controlled_workers(lanes);
    let mut env = AsyncVectorEnv::from_envs(envs, mode).unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    (env, controls)
}
#[test]
fn first_middle_last_provider_errors_and_panics_poison_then_recover() {
    for mode in MODES {
        for index in [0, 4, 7] {
            for code in [1, 2] {
                for reset in [false, true] {
                    let (mut env, controls) = controlled(8, mode);
                    let (sync_workers, sync_controls) = controlled_workers(8);
                    let mut sync = SyncVectorEnv::from_envs(sync_workers, mode).unwrap();
                    sync.reset(VectorResetOptions::new()).unwrap();
                    let sync_control = if reset {
                        &sync_controls[index].reset_fault
                    } else {
                        &sync_controls[index].step_fault
                    };
                    sync_control.store(code, Ordering::SeqCst);
                    let serial_error = if reset {
                        sync.reset(VectorResetOptions::new()).unwrap_err()
                    } else {
                        sync.step(crate::actions(&[0; 8])).unwrap_err()
                    };
                    let GymnasiumError::VectorOperationError {
                        failed_worker: serial_worker,
                        disposition: serial_disposition,
                        committed_workers: serial_committed,
                        source: serial_source,
                        ..
                    } = serial_error
                    else {
                        panic!("missing serial failure context")
                    };
                    assert_eq!(serial_committed, (0..index).collect::<Vec<_>>());
                    let control = if reset {
                        &controls[index].reset_fault
                    } else {
                        &controls[index].step_fault
                    };
                    control.store(code, Ordering::SeqCst);
                    let error = if reset {
                        env.reset(VectorResetOptions::new()).unwrap_err()
                    } else {
                        env.step(crate::actions(&[0; 8])).unwrap_err()
                    };
                    match error {
                        GymnasiumError::VectorOperationError {
                            failed_worker,
                            committed_workers,
                            disposition,
                            source,
                            ..
                        } => {
                            assert_eq!(failed_worker, serial_worker);
                            assert_eq!(disposition, serial_disposition);
                            assert_eq!(source.to_string(), serial_source.to_string());
                            assert_eq!(failed_worker, Some(index));
                            assert_eq!(committed_workers, (0..8).collect::<Vec<_>>());
                            assert_eq!(disposition, MutationDisposition::ProviderUnknown);
                        }
                        other => panic!("{other}"),
                    }
                    assert_eq!(env.disposition(), MutationDisposition::Poisoned);
                    assert!(env.step_async(crate::actions(&[0; 8])).is_err());
                    assert!(
                        env.reset_async(VectorResetOptions::new().with_reset_mask(vec![
                            true, false, false, false, false, false, false, false
                        ]))
                        .is_err()
                    );
                    control.store(0, Ordering::SeqCst);
                    sync_control.store(0, Ordering::SeqCst);
                    sync.reset(VectorResetOptions::new()).unwrap();
                    env.reset(VectorResetOptions::new()).unwrap();
                    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
                    assert_step(
                        sync.step(crate::actions(&[0; 8])).unwrap(),
                        env.step(crate::actions(&[0; 8])).unwrap(),
                    );
                    sync.close().unwrap();
                    env.close().unwrap();
                    assert!(
                        controls
                            .iter()
                            .all(|c| c.closes.load(Ordering::SeqCst) == 1)
                    );
                }
            }
        }
    }
}
#[test]
fn pending_errors_and_wait_deadlines_retain_step_and_reset() {
    for reset in [false, true] {
        let (mut env, controls) = controlled(2, VectorAutoResetMode::SameStep);
        let release = Release(Arc::clone(&controls[1]));
        assert!(matches!(
            env.step_wait(None),
            Err(GymnasiumError::NoAsyncCall(_))
        ));
        assert!(matches!(
            env.reset_wait(None),
            Err(GymnasiumError::NoAsyncCall(_))
        ));
        controls[1].block();
        if reset {
            env.reset_async(VectorResetOptions::new()).unwrap();
        } else {
            env.step_async(crate::actions(&[0, 1])).unwrap();
        }
        controls[1].entered();
        assert!(matches!(
            env.step_async(crate::actions(&[0, 1])),
            Err(GymnasiumError::AlreadyPendingCall(_))
        ));
        assert!(matches!(
            env.reset_async(VectorResetOptions::new()),
            Err(GymnasiumError::AlreadyPendingCall(_))
        ));
        for _ in 0..2 {
            let error = if reset {
                env.reset_wait(Some(Duration::ZERO)).unwrap_err()
            } else {
                env.step_wait(Some(Duration::ZERO)).unwrap_err()
            };
            assert!(matches!(error, GymnasiumError::AsyncTimeout(_)));
        }
        drop(release);
        if reset {
            assert_eq!(env.reset_wait(None).unwrap().reset_mask, [true, true]);
        } else {
            assert_eq!(env.step_wait(None).unwrap().rewards.len(), 2);
        }
    }
}
#[test]
fn close_timeout_then_join_and_drop_pending_close_exactly_once() {
    for reset in [false, true] {
        for drop_pending in [false, true] {
            let (mut env, controls) = controlled(2, VectorAutoResetMode::NextStep);
            let release = Release(Arc::clone(&controls[1]));
            controls[1].block();
            if reset {
                env.reset_async(VectorResetOptions::new()).unwrap();
            } else {
                env.step_async(crate::actions(&[0, 0])).unwrap();
            }
            controls[1].entered();
            assert!(matches!(
                env.close_timeout(Duration::ZERO),
                Err(GymnasiumError::AsyncTimeout(_))
            ));
            assert_eq!(env.disposition(), MutationDisposition::Closed);
            assert!(env.step_wait(None).is_err());
            assert!(env.reset_async(VectorResetOptions::new()).is_err());
            drop(release);
            if drop_pending {
                drop(env);
            } else {
                env.close().unwrap();
                env.close().unwrap();
            }
            assert!(
                controls
                    .iter()
                    .all(|c| c.closes.load(Ordering::SeqCst) == 1)
            );
        }
    }
    let (mut env, controls) = controlled(2, VectorAutoResetMode::NextStep);
    env.step_async(crate::actions(&[0, 0])).unwrap();
    drop(env);
    assert!(
        controls
            .iter()
            .all(|c| c.closes.load(Ordering::SeqCst) == 1)
    );
}

#[test]
fn same_step_reset_timeout_is_resumable_and_lowest_failure_wins() {
    let (mut env, controls) = controlled(8, VectorAutoResetMode::SameStep);
    env.step(crate::actions(&[0; 8])).unwrap();
    controls[0].reset_only.store(1, Ordering::SeqCst);
    controls[0].block();
    let release = Release(Arc::clone(&controls[0]));
    env.step_async(crate::actions(&[0; 8])).unwrap();
    assert!(matches!(
        env.step_wait(Some(Duration::from_millis(50))),
        Err(GymnasiumError::AsyncTimeout(_))
    ));
    controls[0].entered();
    drop(release);
    let step = env.step_wait(None).unwrap();
    assert!(step.auto_reset_mask[0]);
    assert!(step.final_observation_mask[0]);
    assert_eq!(step.rewards[0], 2.0);

    // Worker 0's autoreset fails while later worker steps also fail. Report worker 0.
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(crate::actions(&[0; 8])).unwrap();
    controls[0].reset_fault.store(2, Ordering::SeqCst);
    controls[7].step_fault.store(1, Ordering::SeqCst);
    match env.step(crate::actions(&[0; 8])).unwrap_err() {
        GymnasiumError::VectorOperationError {
            failed_worker,
            committed_workers,
            disposition,
            ..
        } => {
            assert_eq!(failed_worker, Some(0));
            assert_eq!(committed_workers, (0..8).collect::<Vec<_>>());
            assert_eq!(disposition, MutationDisposition::ProviderUnknown);
        }
        other => panic!("{other}"),
    }
}

#[test]
fn failed_publication_poisons_and_constructor_failure_closes_acquired_workers() {
    let mut envs = workers(8);
    envs[4].malformed_step_observation = true;
    let mut env = AsyncVectorEnv::from_envs(envs, VectorAutoResetMode::NextStep).unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    assert!(
        matches!(env.step(crate::actions(&[0; 8])), Err(GymnasiumError::VectorOperationError {
        disposition: MutationDisposition::Poisoned, committed_workers, ..
    }) if committed_workers == (0..8).collect::<Vec<_>>())
    );
    env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
    let controls = (0..3)
        .map(|_| Arc::new(Control::default()))
        .collect::<Vec<_>>();
    let factories = (0..4).map(|index| {
        let control = controls.get(index).cloned();
        move || {
            if let Some(control) = control.clone() {
                Ok(WrappedEnv::new(CounterEnv::with(index, 2)?).with_wrapper(Hooks(control)))
            } else {
                Err(GymnasiumError::ValueError("factory failure".to_string()))
            }
        }
    });
    assert!(AsyncVectorEnv::from_env_fns(factories, VectorAutoResetMode::NextStep).is_err());
    assert!(
        controls
            .iter()
            .all(|c| c.closes.load(Ordering::SeqCst) == 1)
    );
}

#[test]
fn close_failure_is_terminal_and_not_retried() {
    let mut envs = workers(8);
    envs[0].fail_close = true;
    envs[7].fail_close = true;
    let mut env = AsyncVectorEnv::from_envs(envs, VectorAutoResetMode::NextStep).unwrap();
    match env.close().unwrap_err() {
        GymnasiumError::VectorOperationError {
            failed_worker,
            committed_workers,
            disposition,
            ..
        } => {
            assert_eq!(failed_worker, Some(0));
            assert_eq!(committed_workers, (0..8).collect::<Vec<_>>());
            assert_eq!(disposition, MutationDisposition::ProviderUnknown);
        }
        other => panic!("{other}"),
    }
    assert!(env.close().is_err());
    assert!(env.reset_async(VectorResetOptions::new()).is_err());
}

#[test]
fn drop_queues_all_shutdowns_before_joining_a_blocked_first_worker() {
    let (mut env, controls) = controlled(2, VectorAutoResetMode::NextStep);
    controls[0].block();
    let release = Release(Arc::clone(&controls[0]));
    env.step_async(crate::actions(&[0, 0])).unwrap();
    controls[0].entered();
    let dropping = thread::spawn(move || drop(env));
    let gate = controls[1].gate.lock().unwrap();
    let (gate, timeout) = controls[1]
        .wake
        .wait_timeout_while(gate, Duration::from_secs(10), |_| {
            controls[1].closes.load(Ordering::SeqCst) == 0
        })
        .unwrap();
    drop(gate);
    let closed_other = !timeout.timed_out() && controls[1].closes.load(Ordering::SeqCst) == 1;
    drop(release);
    dropping.join().unwrap();
    assert!(
        closed_other,
        "the ready worker never received shutdown while worker 0 was blocked"
    );
    assert_eq!(controls[0].closes.load(Ordering::SeqCst), 1);
}

#[test]
fn each_provider_keeps_its_own_thread_through_reset_step_and_close() {
    let (mut env, controls) = controlled(8, VectorAutoResetMode::SameStep);
    for _ in 0..8 {
        env.step(crate::actions(&[0; 8])).unwrap();
    }
    env.close().unwrap();
    let owners = controls
        .iter()
        .map(|c| c.owner.lock().unwrap().unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(owners.len(), 8);
    assert!(!owners.contains(&thread::current().id()));
}
