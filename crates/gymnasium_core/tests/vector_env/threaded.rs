//! `SyncVectorEnv::step_threaded` against the serial `VectorEnv::step` over wrapped counters:
//! identical outputs on success; on failure the serial failing worker and source, with every
//! other worker whose inner step ran added to the committed workers.

use std::cell::Cell;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{self, ThreadId};

use gymnasium_core::{
    EnvironmentOperation, GymnasiumError, GymnasiumResult, MutationDisposition, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorOperation, VectorResetOptions, VectorStepReturn,
    WrappedEnv, Wrapper,
};

use crate::{Act, CounterEnv};

type Wrapped = SyncVectorEnv<WrappedEnv<CounterEnv>>;

/// Counts hooks and checks their thread even when native steps use scoped threads.
/// A `Cell` keeps this wrapper `!Sync`, proving only `Send` is required.
struct Hooks {
    post_steps: Arc<AtomicUsize>,
    caller: ThreadId,
    hook_calls: Cell<usize>,
    refuse_action: bool,
    refuse_reset: Option<usize>,
    resets: usize,
}

impl Hooks {
    fn assert_caller(&self) {
        assert_eq!(thread::current().id(), self.caller);
        self.hook_calls.set(self.hook_calls.get() + 1);
    }
}

impl Wrapper<CounterEnv> for Hooks {
    fn wrap_action(&self, _env: &CounterEnv, _action: &mut Act) -> GymnasiumResult<()> {
        self.assert_caller();
        if self.refuse_action {
            return Err(GymnasiumError::ValueError(
                "hook refused the action".to_string(),
            ));
        }
        Ok(())
    }

    fn pre_step(&mut self, _env: &CounterEnv) -> GymnasiumResult<()> {
        self.assert_caller();
        Ok(())
    }

    fn post_step(&mut self, _env: &CounterEnv) -> GymnasiumResult<()> {
        self.assert_caller();
        self.post_steps.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn pre_reset(&mut self, _env: &CounterEnv) -> GymnasiumResult<()> {
        self.assert_caller();
        self.resets += 1;
        if self.refuse_reset == Some(self.resets) {
            return Err(GymnasiumError::environment_operation(
                EnvironmentOperation::Reset,
                MutationDisposition::Unchanged,
                GymnasiumError::ValueError("hook refused the reset".to_string()),
            ));
        }
        Ok(())
    }
}

/// A reset vector of `lanes` wrapped counters, worker `w` ending after `3 + w % 4` steps unless
/// `configure` says otherwise, and the shared post-step count of its hooks.
fn wrapped(
    lanes: usize,
    mode: VectorAutoResetMode,
    configure: impl Fn(usize, &mut CounterEnv, &mut Hooks),
) -> (Wrapped, Arc<AtomicUsize>) {
    let post_steps = Arc::new(AtomicUsize::new(0));
    let envs = (0..lanes)
        .map(|worker| {
            let mut env = CounterEnv::with(worker, 3 + worker % 4).unwrap();
            let mut hooks = Hooks {
                post_steps: Arc::clone(&post_steps),
                caller: thread::current().id(),
                hook_calls: Cell::new(0),
                refuse_action: false,
                refuse_reset: None,
                resets: 0,
            };
            configure(worker, &mut env, &mut hooks);
            WrappedEnv::new(env).with_wrapper(hooks)
        })
        .collect();
    let mut env = SyncVectorEnv::from_envs(envs, mode).unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    (env, post_steps)
}

fn threads(count: usize) -> NonZeroUsize {
    NonZeroUsize::new(count).expect("thread count must be non-zero")
}

fn step_actions(lanes: usize, step: usize) -> Act {
    crate::actions(&(0..lanes).map(|lane| (lane + step) % 2).collect::<Vec<_>>())
}

fn assert_same_step(serial: &VectorStepReturn<Wrapped>, threaded: &VectorStepReturn<Wrapped>) {
    assert_eq!(
        crate::values(&serial.observations),
        crate::values(&threaded.observations)
    );
    assert_eq!(serial.rewards, threaded.rewards);
    assert_eq!(serial.terminations, threaded.terminations);
    assert_eq!(serial.truncations, threaded.truncations);
    assert_eq!(serial.infos, threaded.infos);
    assert_eq!(serial.auto_reset_mask, threaded.auto_reset_mask);
    assert_eq!(
        serial.final_observation_mask,
        threaded.final_observation_mask
    );
    assert_eq!(
        serial.final_observations.as_ref().map(crate::values),
        threaded.final_observations.as_ref().map(crate::values)
    );
    assert_eq!(serial.final_infos, threaded.final_infos);
}

fn counter_states(env: &Wrapped) -> Vec<Option<usize>> {
    env.envs()
        .iter()
        .map(|worker| worker.inner().state)
        .collect()
}

/// The failing worker, committed workers, disposition and source text of a vector step error.
fn step_failure(error: GymnasiumError) -> (Option<usize>, Vec<usize>, MutationDisposition, String) {
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            source,
        } => {
            assert_eq!(operation, VectorOperation::Step);
            (
                failed_worker,
                committed_workers,
                disposition,
                source.to_string(),
            )
        }
        error => panic!("expected a vector step error, got {error:?}"),
    }
}

fn step_error(result: GymnasiumResult<VectorStepReturn<Wrapped>>) -> GymnasiumError {
    match result {
        Ok(_) => panic!("the step unexpectedly succeeded"),
        Err(error) => error,
    }
}

fn assert_poisoned(env: &mut Wrapped, lanes: usize) {
    let (_, _, disposition, _) = step_failure(step_error(env.step(step_actions(lanes, 0))));
    assert_eq!(disposition, MutationDisposition::Poisoned);
}

#[test]
fn threaded_steps_match_serial_steps_across_autoresets() {
    for mode in [VectorAutoResetMode::NextStep, VectorAutoResetMode::SameStep] {
        for lanes in [1, 2, 5, 8] {
            for thread_count in [1, 2, 3, 8] {
                let (mut serial, serial_hooks) = wrapped(lanes, mode, |_, _, _| {});
                let (mut threaded, threaded_hooks) = wrapped(lanes, mode, |_, _, _| {});
                for step in 0..12 {
                    let serial_step = serial.step(step_actions(lanes, step)).unwrap();
                    let threaded_step = threaded
                        .step_threaded(step_actions(lanes, step), threads(thread_count))
                        .unwrap();
                    assert_same_step(&serial_step, &threaded_step);
                }
                assert_eq!(
                    serial_hooks.load(Ordering::Relaxed),
                    threaded_hooks.load(Ordering::Relaxed)
                );
                assert_eq!(counter_states(&serial), counter_states(&threaded));
            }
        }
    }
}

#[test]
fn a_threaded_step_failure_keeps_the_serial_worker_and_adds_every_worker_that_ran() {
    const LANES: usize = 4;
    for panics in [false, true] {
        for failed in 0..LANES {
            let configure = |worker: usize, env: &mut CounterEnv, _: &mut Hooks| {
                if worker == failed {
                    env.fail_step = !panics;
                    env.panic_step = panics;
                }
            };
            let (mut serial, _) = wrapped(LANES, VectorAutoResetMode::NextStep, configure);
            let (mut threaded, _) = wrapped(LANES, VectorAutoResetMode::NextStep, configure);

            let serial_failure = step_failure(step_error(serial.step(step_actions(LANES, 0))));
            let threaded_failure = step_failure(step_error(
                threaded.step_threaded(step_actions(LANES, 0), threads(3)),
            ));

            assert_eq!(serial_failure.0, Some(failed));
            assert_eq!(threaded_failure.0, Some(failed));
            assert_eq!(serial_failure.1, (0..failed).collect::<Vec<_>>());
            assert_eq!(
                threaded_failure.1,
                (0..LANES)
                    .filter(|&worker| worker != failed)
                    .collect::<Vec<_>>()
            );
            assert_eq!(serial_failure.2, MutationDisposition::ProviderUnknown);
            assert_eq!(threaded_failure.2, MutationDisposition::ProviderUnknown);
            assert_eq!(serial_failure.3, threaded_failure.3);
            assert_eq!(
                counter_states(&serial),
                (0..LANES)
                    .map(|worker| Some(usize::from(worker <= failed)))
                    .collect::<Vec<_>>()
            );
            assert_eq!(counter_states(&threaded), vec![Some(1); LANES]);
            assert_poisoned(&mut serial, LANES);
            assert_poisoned(&mut threaded, LANES);
        }
    }
}

#[test]
fn a_wrapper_refusal_stops_the_threaded_step_where_the_serial_step_stops() {
    const LANES: usize = 5;
    for refused in 0..LANES {
        let configure = |worker: usize, _: &mut CounterEnv, hooks: &mut Hooks| {
            hooks.refuse_action = worker == refused;
        };
        let (mut serial, serial_hooks) = wrapped(LANES, VectorAutoResetMode::NextStep, configure);
        let (mut threaded, threaded_hooks) =
            wrapped(LANES, VectorAutoResetMode::NextStep, configure);

        let serial_failure = step_failure(step_error(serial.step(step_actions(LANES, 0))));
        let threaded_failure = step_failure(step_error(
            threaded.step_threaded(step_actions(LANES, 0), threads(LANES)),
        ));

        assert_eq!(serial_failure, threaded_failure);
        assert_eq!(serial_failure.0, Some(refused));
        assert_eq!(serial_failure.1, (0..refused).collect::<Vec<_>>());
        assert_eq!(serial_hooks.load(Ordering::Relaxed), refused);
        assert_eq!(threaded_hooks.load(Ordering::Relaxed), refused);
        assert_eq!(counter_states(&serial), counter_states(&threaded));
    }
}

#[test]
fn a_refused_autoreset_poisons_a_threaded_step_whose_later_workers_ran() {
    const LANES: usize = 3;
    // Worker 0 ends on the first step; its wrapper refuses the second reset (the autoreset)
    // without changing anything.
    let configure = |worker: usize, env: &mut CounterEnv, hooks: &mut Hooks| {
        if worker == 0 {
            env.terminal_at = 1;
            hooks.refuse_reset = Some(2);
        }
    };
    let (mut serial, _) = wrapped(LANES, VectorAutoResetMode::NextStep, configure);
    let (mut threaded, _) = wrapped(LANES, VectorAutoResetMode::NextStep, configure);
    let serial_first = serial.step(step_actions(LANES, 0)).unwrap();
    let threaded_first = threaded
        .step_threaded(step_actions(LANES, 0), threads(2))
        .unwrap();
    assert_same_step(&serial_first, &threaded_first);
    assert_eq!(serial_first.terminations, [true, false, false]);

    // The serial step refuses at worker 0 before touching anything.
    let serial_failure = step_failure(step_error(serial.step(step_actions(LANES, 1))));
    assert_eq!(serial_failure.0, Some(0));
    assert_eq!(serial_failure.1, Vec::<usize>::new());
    assert_eq!(serial_failure.2, MutationDisposition::Unchanged);
    assert_eq!(counter_states(&serial), [Some(1), Some(1), Some(1)]);

    // The threaded step already ran workers 1 and 2, so the same refusal poisons.
    let threaded_failure = step_failure(step_error(
        threaded.step_threaded(step_actions(LANES, 1), threads(2)),
    ));
    assert_eq!(threaded_failure.0, Some(0));
    assert_eq!(threaded_failure.1, vec![1, 2]);
    assert_eq!(threaded_failure.2, MutationDisposition::ProviderUnknown);
    assert_eq!(threaded_failure.3, serial_failure.3);
    assert_eq!(counter_states(&threaded), [Some(1), Some(2), Some(2)]);
    assert_poisoned(&mut threaded, LANES);

    // The serial vector stays usable: the next step's autoreset succeeds.
    let serial_retry = serial.step(step_actions(LANES, 1)).unwrap();
    assert_eq!(serial_retry.auto_reset_mask, [true, false, false]);
}
