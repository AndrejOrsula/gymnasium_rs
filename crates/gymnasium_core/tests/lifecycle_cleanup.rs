#![cfg(feature = "ndarray")]

use std::{cell::RefCell, panic::AssertUnwindSafe, rc::Rc};

use gymnasium_core::{
    Env, EnvConfig, GymnasiumError, GymnasiumResult, MutationDisposition, ResetReturn, StepReturn,
    SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorWrapper, WrappedEnv, WrappedVectorEnv,
    Wrapper,
    space::{BoxSpace, DiscreteSpace, TextSpace},
};
use ndarray::{Array, IxDyn};

type Observation = Array<f32, IxDyn>;
type Action = Array<usize, IxDyn>;

#[derive(Clone, Copy)]
struct TestConfig;

impl EnvConfig for TestConfig {}

struct TrackedEnv {
    worker: usize,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    close_log: Rc<RefCell<Vec<String>>>,
    fail_close: bool,
    panic_close: bool,
}

impl TrackedEnv {
    fn new(worker: usize, action_n: usize, close_log: Rc<RefCell<Vec<String>>>) -> Self {
        Self {
            worker,
            action_space: DiscreteSpace::new(action_n).expect("valid action space"),
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)
                .expect("valid observation space"),
            close_log,
            fail_close: false,
            panic_close: false,
        }
    }

    fn with_close_failure(
        worker: usize,
        action_n: usize,
        close_log: Rc<RefCell<Vec<String>>>,
    ) -> Self {
        Self {
            fail_close: true,
            ..Self::new(worker, action_n, close_log)
        }
    }

    fn with_close_panic(
        worker: usize,
        action_n: usize,
        close_log: Rc<RefCell<Vec<String>>>,
    ) -> Self {
        Self {
            panic_close: true,
            ..Self::new(worker, action_n, close_log)
        }
    }
}

impl Env for TrackedEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = Action;
    type Config = TestConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = gymnasium_core::Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self::new(0, 2, Rc::new(RefCell::new(Vec::new()))))
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        Err(GymnasiumError::EnvLifecycleError(
            "step is not used by cleanup tests".to_string(),
        ))
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        Err(GymnasiumError::EnvLifecycleError(
            "reset is not used by cleanup tests".to_string(),
        ))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.close_log
            .borrow_mut()
            .push(format!("inner:{}", self.worker));
        if self.panic_close {
            panic!("worker {} close panicked", self.worker);
        }
        if self.fail_close {
            Err(GymnasiumError::ValueError(format!(
                "worker {} close failed",
                self.worker
            )))
        } else {
            Ok(())
        }
    }
}

fn tracked_env(worker: usize, action_n: usize, close_log: &Rc<RefCell<Vec<String>>>) -> TrackedEnv {
    TrackedEnv::new(worker, action_n, Rc::clone(close_log))
}

#[test]
fn vector_factory_failures_close_every_acquired_worker_in_order() {
    for failed_factory in 0..3 {
        let close_log = Rc::new(RefCell::new(Vec::new()));
        let factories = (0..3).map(|worker| {
            let close_log = Rc::clone(&close_log);
            move || {
                if worker == failed_factory {
                    Err(GymnasiumError::ValueError(format!(
                        "factory {worker} failed"
                    )))
                } else {
                    Ok(tracked_env(worker, 2, &close_log))
                }
            }
        });

        let result: GymnasiumResult<SyncVectorEnv<TrackedEnv>> =
            SyncVectorEnv::from_env_fns(factories, VectorAutoResetMode::Disabled);
        assert!(result.is_err());
        assert_eq!(
            *close_log.borrow(),
            (0..failed_factory)
                .map(|worker| format!("inner:{worker}"))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn vector_factory_failure_combines_primary_and_cleanup_errors() {
    let close_log = Rc::new(RefCell::new(Vec::new()));
    let factories = (0..2).map({
        let close_log = Rc::clone(&close_log);
        move |worker| {
            let close_log = Rc::clone(&close_log);
            move || {
                if worker == 1 {
                    Err(GymnasiumError::ValueError("factory failed".to_string()))
                } else {
                    Ok(TrackedEnv::with_close_failure(0, 2, Rc::clone(&close_log)))
                }
            }
        }
    });

    let result =
        SyncVectorEnv::<TrackedEnv>::from_env_fns(factories, VectorAutoResetMode::Disabled);
    let error = match result {
        Ok(_) => panic!("factory must fail"),
        Err(error) => error,
    };
    match error {
        GymnasiumError::PrimaryAndCleanupError { primary, cleanup } => {
            assert!(primary.to_string().contains("factory failed"));
            assert!(cleanup.to_string().contains("worker Some(0)"));
            assert!(cleanup.to_string().contains("worker 0 close failed"));
        }
        other => panic!("expected primary-plus-cleanup error, got {other:?}"),
    }
    assert_eq!(*close_log.borrow(), vec!["inner:0"]);
}

#[test]
fn supplied_incompatible_vector_workers_are_closed_in_order() {
    let close_log = Rc::new(RefCell::new(Vec::new()));
    let envs = vec![
        tracked_env(0, 2, &close_log),
        tracked_env(1, 3, &close_log),
        tracked_env(2, 2, &close_log),
    ];

    let result = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled);
    assert!(result.is_err());
    assert_eq!(*close_log.borrow(), vec!["inner:0", "inner:1", "inner:2"]);
}

#[test]
fn vector_cleanup_catches_a_middle_close_panic_and_continues() {
    let close_log = Rc::new(RefCell::new(Vec::new()));
    let envs = vec![
        tracked_env(0, 2, &close_log),
        TrackedEnv::with_close_panic(1, 2, Rc::clone(&close_log)),
        tracked_env(2, 3, &close_log),
    ];

    let error = match SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled) {
        Ok(_) => panic!("worker 2 incompatibility must fail construction"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("close provider panicked"));
    assert_eq!(*close_log.borrow(), vec!["inner:0", "inner:1", "inner:2"]);
}

struct UnbatchableEnv {
    worker: usize,
    action_space: TextSpace<u8>,
    observation_space: TextSpace<u8>,
    close_log: Rc<RefCell<Vec<String>>>,
}

impl UnbatchableEnv {
    fn new(worker: usize, close_log: Rc<RefCell<Vec<String>>>) -> Self {
        Self {
            worker,
            action_space: TextSpace::new(4).expect("valid text action space"),
            observation_space: TextSpace::new(4).expect("valid text observation space"),
            close_log,
        }
    }
}

impl Env for UnbatchableEnv {
    type DType = u8;
    type TensorLike = Array<u8, IxDyn>;
    type ActionDType = u8;
    type ActionTensorLike = Array<u8, IxDyn>;
    type Config = TestConfig;
    type ActionSpace = TextSpace<u8>;
    type ObservationSpace = TextSpace<u8>;
    type RewardType = f32;
    type InfoType = gymnasium_core::Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self::new(0, Rc::new(RefCell::new(Vec::new()))))
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        Err(GymnasiumError::EnvLifecycleError("unused".to_string()))
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        Err(GymnasiumError::EnvLifecycleError("unused".to_string()))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.close_log
            .borrow_mut()
            .push(format!("inner:{}", self.worker));
        Ok(())
    }
}

#[test]
fn unbatchable_vector_spaces_close_every_supplied_worker() {
    let close_log = Rc::new(RefCell::new(Vec::new()));
    let envs = vec![
        UnbatchableEnv::new(0, Rc::clone(&close_log)),
        UnbatchableEnv::new(1, Rc::clone(&close_log)),
    ];
    let result = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled);
    assert!(matches!(result, Err(GymnasiumError::SpaceError(_))));
    assert_eq!(*close_log.borrow(), vec!["inner:0", "inner:1"]);
}

struct CloseHook {
    id: usize,
    events: Rc<RefCell<Vec<String>>>,
    fail_pre: bool,
    fail_post: bool,
    panic_pre: bool,
    panic_post: bool,
}

impl CloseHook {
    fn new(id: usize, events: Rc<RefCell<Vec<String>>>, fail_pre: bool, fail_post: bool) -> Self {
        Self {
            id,
            events,
            fail_pre,
            fail_post,
            panic_pre: false,
            panic_post: false,
        }
    }
}

impl Wrapper<TrackedEnv> for CloseHook {
    fn pre_close(&mut self, _env: &TrackedEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().push(format!("pre:{}", self.id));
        if self.panic_pre {
            panic!("pre hook {} panicked", self.id);
        }
        if self.fail_pre {
            Err(GymnasiumError::ValueError(format!(
                "pre hook {} failed",
                self.id
            )))
        } else {
            Ok(())
        }
    }

    fn post_close(&mut self, _env: &TrackedEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().push(format!("post:{}", self.id));
        if self.panic_post {
            panic!("post hook {} panicked", self.id);
        }
        if self.fail_post {
            Err(GymnasiumError::ValueError(format!(
                "post hook {} failed",
                self.id
            )))
        } else {
            Ok(())
        }
    }
}

#[test]
fn scalar_wrapper_close_attempts_all_stages_and_is_terminal() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let inner = TrackedEnv::with_close_failure(0, 2, Rc::clone(&events));
    let mut wrapped = WrappedEnv::new(inner).with_wrappers(vec![
        CloseHook::new(0, Rc::clone(&events), true, true),
        CloseHook::new(1, Rc::clone(&events), true, true),
    ]);

    let error = wrapped.close().expect_err("close must aggregate failures");
    let rendered = error.to_string();
    for label in [
        "pre_close[0]",
        "pre_close[1]",
        "inner_close",
        "post_close[0]",
        "post_close[1]",
    ] {
        assert!(
            rendered.contains(label),
            "missing stage label {label}: {rendered}"
        );
    }
    let labels = [
        "pre_close[0]",
        "pre_close[1]",
        "inner_close",
        "post_close[0]",
        "post_close[1]",
    ];
    let positions = labels.map(|label| rendered.find(label).expect("stage label present"));
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(
        *events.borrow(),
        vec!["pre:0", "pre:1", "inner:0", "post:0", "post:1"]
    );

    let second = wrapped.close().expect_err("failed close is terminal");
    assert!(matches!(
        second,
        GymnasiumError::EnvironmentOperationError {
            disposition: MutationDisposition::Closed,
            ..
        }
    ));
    assert_eq!(
        *events.borrow(),
        vec!["pre:0", "pre:1", "inner:0", "post:0", "post:1"]
    );
}

#[test]
fn scalar_wrapper_close_catches_stage_panics_and_attempts_later_stages() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let inner = TrackedEnv::with_close_panic(0, 2, Rc::clone(&events));
    let mut wrapped = WrappedEnv::new(inner).with_wrappers(vec![
        CloseHook {
            id: 0,
            events: Rc::clone(&events),
            fail_pre: false,
            fail_post: false,
            panic_pre: true,
            panic_post: false,
        },
        CloseHook {
            id: 1,
            events: Rc::clone(&events),
            fail_pre: false,
            fail_post: false,
            panic_pre: false,
            panic_post: true,
        },
    ]);

    let error = wrapped.close().expect_err("close must aggregate panics");
    let rendered = error.to_string();
    for label in ["pre_close[0]", "inner_close", "post_close[1]"] {
        assert!(
            rendered.contains(label),
            "missing stage label {label}: {rendered}"
        );
    }
    assert!(rendered.contains("pre hook 0 panicked"));
    assert!(rendered.contains("post hook 1 panicked"));
    assert_eq!(
        *events.borrow(),
        vec!["pre:0", "pre:1", "inner:0", "post:0", "post:1"]
    );
    assert!(matches!(
        wrapped.close(),
        Err(GymnasiumError::EnvironmentOperationError {
            disposition: MutationDisposition::Closed,
            ..
        })
    ));
    assert_eq!(
        *events.borrow(),
        vec!["pre:0", "pre:1", "inner:0", "post:0", "post:1"]
    );
}

struct NestedScalarCloseHook {
    name: &'static str,
    events: Rc<RefCell<Vec<String>>>,
    fail_pre: bool,
    fail_post: bool,
}

impl<E: Env> Wrapper<E> for NestedScalarCloseHook {
    fn pre_close(&mut self, _env: &E) -> GymnasiumResult<()> {
        self.events.borrow_mut().push(format!("pre:{}", self.name));
        if self.fail_pre {
            Err(GymnasiumError::ValueError(format!(
                "{} scalar pre hook failed",
                self.name
            )))
        } else {
            Ok(())
        }
    }

    fn post_close(&mut self, _env: &E) -> GymnasiumResult<()> {
        self.events.borrow_mut().push(format!("post:{}", self.name));
        if self.fail_post {
            Err(GymnasiumError::ValueError(format!(
                "{} scalar post hook failed",
                self.name
            )))
        } else {
            Ok(())
        }
    }
}

#[test]
fn nested_scalar_wrapper_close_preserves_inner_and_outer_stage_failures() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let inner = WrappedEnv::new(TrackedEnv::new(0, 2, Rc::clone(&events))).with_wrapper(
        NestedScalarCloseHook {
            name: "inner",
            events: Rc::clone(&events),
            fail_pre: true,
            fail_post: true,
        },
    );
    let mut outer = WrappedEnv::new(inner).with_wrapper(NestedScalarCloseHook {
        name: "outer",
        events: Rc::clone(&events),
        fail_pre: true,
        fail_post: true,
    });

    let error = outer
        .close()
        .expect_err("nested close must aggregate failures");
    let rendered = error.to_string();
    assert!(rendered.contains("inner scalar pre hook failed"));
    assert!(rendered.contains("outer scalar pre hook failed"));
    assert!(rendered.contains("inner scalar post hook failed"));
    assert!(rendered.contains("outer scalar post hook failed"));
    assert_eq!(
        *events.borrow(),
        vec![
            "pre:outer",
            "pre:inner",
            "inner:0",
            "post:inner",
            "post:outer"
        ]
    );

    assert!(matches!(
        outer.close(),
        Err(GymnasiumError::EnvironmentOperationError {
            disposition: MutationDisposition::Closed,
            ..
        })
    ));
    assert_eq!(
        *events.borrow(),
        vec![
            "pre:outer",
            "pre:inner",
            "inner:0",
            "post:inner",
            "post:outer"
        ]
    );
}

struct VectorCloseHook {
    name: &'static str,
    events: Rc<RefCell<Vec<String>>>,
    fail_pre: bool,
    fail_post: bool,
    panic_pre: bool,
    panic_post: bool,
}

impl<V: VectorEnv> VectorWrapper<V> for VectorCloseHook {
    fn pre_close(&mut self, _env: &V) -> GymnasiumResult<()> {
        self.events.borrow_mut().push(format!("pre:{}", self.name));
        if self.panic_pre {
            panic!("{} vector pre hook panicked", self.name);
        }
        if self.fail_pre {
            Err(GymnasiumError::ValueError(format!(
                "{} vector pre hook failed",
                self.name
            )))
        } else {
            Ok(())
        }
    }

    fn post_close(&mut self, _env: &V) -> GymnasiumResult<()> {
        self.events.borrow_mut().push(format!("post:{}", self.name));
        if self.panic_post {
            panic!("{} vector post hook panicked", self.name);
        }
        if self.fail_post {
            Err(GymnasiumError::ValueError(format!(
                "{} vector post hook failed",
                self.name
            )))
        } else {
            Ok(())
        }
    }
}

#[test]
fn vector_wrapper_close_attempts_inner_and_post_after_pre_failure() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let env = SyncVectorEnv::from_envs(
        vec![
            TrackedEnv::with_close_failure(0, 2, Rc::clone(&events)),
            TrackedEnv::new(1, 2, Rc::clone(&events)),
        ],
        VectorAutoResetMode::Disabled,
    )
    .expect("valid vector env");
    let mut wrapped = WrappedVectorEnv::new(
        env,
        VectorCloseHook {
            name: "vector",
            events: Rc::clone(&events),
            fail_pre: true,
            fail_post: true,
            panic_pre: false,
            panic_post: false,
        },
    );

    let error = wrapped.close().expect_err("close must aggregate failures");
    let rendered = error.to_string();
    for label in ["pre_close[0]", "inner_close", "post_close[0]"] {
        assert!(
            rendered.contains(label),
            "missing stage label {label}: {rendered}"
        );
    }
    let labels = ["pre_close[0]", "inner_close", "post_close[0]"];
    let positions = labels.map(|label| rendered.find(label).expect("stage label present"));
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(
        *events.borrow(),
        vec!["pre:vector", "inner:0", "inner:1", "post:vector"]
    );
    assert!(matches!(
        wrapped.close(),
        Err(GymnasiumError::EnvironmentOperationError {
            disposition: MutationDisposition::Closed,
            ..
        })
    ));
    assert_eq!(
        *events.borrow(),
        vec!["pre:vector", "inner:0", "inner:1", "post:vector"]
    );
}

#[test]
fn vector_wrapper_close_catches_stage_and_worker_panics() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let env = SyncVectorEnv::from_envs(
        vec![
            TrackedEnv::new(0, 2, Rc::clone(&events)),
            TrackedEnv::with_close_panic(1, 2, Rc::clone(&events)),
            TrackedEnv::new(2, 2, Rc::clone(&events)),
        ],
        VectorAutoResetMode::Disabled,
    )
    .expect("valid vector env");
    let mut wrapped = WrappedVectorEnv::new(
        env,
        VectorCloseHook {
            name: "vector",
            events: Rc::clone(&events),
            fail_pre: false,
            fail_post: false,
            panic_pre: true,
            panic_post: true,
        },
    );

    let error = wrapped.close().expect_err("close must aggregate panics");
    let rendered = error.to_string();
    for label in ["pre_close[0]", "inner_close", "post_close[0]"] {
        assert!(
            rendered.contains(label),
            "missing stage label {label}: {rendered}"
        );
    }
    assert!(rendered.contains("vector vector pre hook panicked"));
    assert!(rendered.contains("worker 1 close panicked"));
    assert!(rendered.contains("vector vector post hook panicked"));
    assert_eq!(
        *events.borrow(),
        vec!["pre:vector", "inner:0", "inner:1", "inner:2", "post:vector"]
    );

    assert!(matches!(
        wrapped.close(),
        Err(GymnasiumError::EnvironmentOperationError {
            disposition: MutationDisposition::Closed,
            ..
        })
    ));
    assert_eq!(
        *events.borrow(),
        vec!["pre:vector", "inner:0", "inner:1", "inner:2", "post:vector"]
    );
}

#[test]
fn nested_vector_wrapper_close_preserves_inner_and_outer_stage_failures() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let env = SyncVectorEnv::from_envs(
        vec![
            TrackedEnv::new(0, 2, Rc::clone(&events)),
            TrackedEnv::new(1, 2, Rc::clone(&events)),
        ],
        VectorAutoResetMode::Disabled,
    )
    .expect("valid vector env");
    let inner = WrappedVectorEnv::new(
        env,
        VectorCloseHook {
            name: "inner",
            events: Rc::clone(&events),
            fail_pre: true,
            fail_post: true,
            panic_pre: false,
            panic_post: false,
        },
    );
    let mut outer = inner.wrap(VectorCloseHook {
        name: "outer",
        events: Rc::clone(&events),
        fail_pre: true,
        fail_post: true,
        panic_pre: false,
        panic_post: false,
    });

    let error = outer
        .close()
        .expect_err("nested close must aggregate failures");
    let rendered = error.to_string();
    assert!(rendered.contains("inner vector pre hook failed"));
    assert!(rendered.contains("outer vector pre hook failed"));
    assert!(rendered.contains("inner vector post hook failed"));
    assert!(rendered.contains("outer vector post hook failed"));
    assert_eq!(
        *events.borrow(),
        vec![
            "pre:outer",
            "pre:inner",
            "inner:0",
            "inner:1",
            "post:inner",
            "post:outer",
        ]
    );

    assert!(matches!(
        outer.close(),
        Err(GymnasiumError::EnvironmentOperationError {
            disposition: MutationDisposition::Closed,
            ..
        })
    ));
    assert_eq!(
        *events.borrow(),
        vec![
            "pre:outer",
            "pre:inner",
            "inner:0",
            "inner:1",
            "post:inner",
            "post:outer",
        ]
    );
}

#[test]
fn construction_drop_closes_acquired_workers_after_factory_panic() {
    let close_log = Rc::new(RefCell::new(Vec::new()));
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let factories = (0..2).map({
            let close_log = Rc::clone(&close_log);
            move |worker| {
                let close_log = Rc::clone(&close_log);
                move || {
                    if worker == 1 {
                        panic!("factory panic")
                    } else {
                        Ok(tracked_env(0, 2, &close_log))
                    }
                }
            }
        });
        let _: GymnasiumResult<SyncVectorEnv<TrackedEnv>> =
            SyncVectorEnv::from_env_fns(factories, VectorAutoResetMode::Disabled);
    }));
    assert!(result.is_err());
    assert_eq!(*close_log.borrow(), vec!["inner:0"]);
}

#[test]
fn construction_drop_catches_a_close_panic_and_continues() {
    let close_log = Rc::new(RefCell::new(Vec::new()));
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let factories = (0..3).map({
            let close_log = Rc::clone(&close_log);
            move |worker| {
                let close_log = Rc::clone(&close_log);
                move || {
                    if worker == 2 {
                        panic!("factory panic")
                    } else if worker == 0 {
                        Ok(TrackedEnv::with_close_panic(0, 2, Rc::clone(&close_log)))
                    } else {
                        Ok(tracked_env(worker, 2, &close_log))
                    }
                }
            }
        });
        let _: GymnasiumResult<SyncVectorEnv<TrackedEnv>> =
            SyncVectorEnv::from_env_fns(factories, VectorAutoResetMode::Disabled);
    }));
    assert!(result.is_err());
    assert_eq!(*close_log.borrow(), vec!["inner:0", "inner:1"]);
}
