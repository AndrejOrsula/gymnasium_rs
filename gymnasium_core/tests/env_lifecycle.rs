#![cfg(feature = "ndarray")]

use std::{borrow::Cow, cell::RefCell, rc::Rc};

use gymnasium_core::{
    space::{BoxBounds, BoxSpace},
    Env, EnvConfig, GymnasiumError, GymnasiumResult, RenderFrame, RenderMode, RenderOutput,
    ResetReturn, StepReturn, WrappedEnv, Wrapper,
};

type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;

fn array(data: Vec<f32>) -> ArrayF32 {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(&[data.len()]), data).expect("valid test array")
}

struct TestEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    fail_step: bool,
    fail_reset: bool,
    fail_render: bool,
    fail_close: bool,
}

#[derive(Clone, Copy)]
struct TestEnvConfig;

impl EnvConfig for TestEnvConfig {}

impl TestEnv {
    fn new_with_failures(
        fail_step: bool,
        fail_reset: bool,
        fail_render: bool,
        fail_close: bool,
    ) -> Self {
        Self {
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0).unwrap(),
            observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0).unwrap(),
            fail_step,
            fail_reset,
            fail_render,
            fail_close,
        }
    }
}

impl Env for TestEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = TestEnvConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ();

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
        Ok(Self::new_with_failures(false, false, false, false))
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        if self.fail_step {
            return Err(GymnasiumError::ValueError("step failed".to_string()));
        }

        Ok(StepReturn {
            observation: array(vec![2.0]),
            reward: 1.0,
            terminated: false,
            truncated: false,
            info: (),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        if self.fail_reset {
            return Err(GymnasiumError::ValueError("reset failed".to_string()));
        }

        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info: (),
        })
    }

    fn render(&mut self) -> GymnasiumResult<Box<dyn RenderOutput>> {
        if self.fail_render {
            return Err(GymnasiumError::ValueError("render failed".to_string()));
        }

        Ok(Box::new(String::from("frame")))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        if self.fail_close {
            return Err(GymnasiumError::ValueError("close failed".to_string()));
        }

        Ok(())
    }
}

#[derive(Default)]
struct Events {
    pre_step: usize,
    post_step: usize,
    pre_reset: usize,
    post_reset: usize,
    pre_render: usize,
    post_render: usize,
    pre_close: usize,
    post_close: usize,
}

struct RecordingWrapper {
    events: Rc<RefCell<Events>>,
}

impl RecordingWrapper {
    fn new(events: Rc<RefCell<Events>>) -> Self {
        Self { events }
    }
}

impl Wrapper<TestEnv> for RecordingWrapper {
    fn pre_step(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().pre_step += 1;
        Ok(())
    }

    fn post_step(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().post_step += 1;
        Ok(())
    }

    fn pre_reset(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().pre_reset += 1;
        Ok(())
    }

    fn post_reset(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().post_reset += 1;
        Ok(())
    }

    fn pre_render(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().pre_render += 1;
        Ok(())
    }

    fn post_render(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().post_render += 1;
        Ok(())
    }

    fn pre_close(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().pre_close += 1;
        Ok(())
    }

    fn post_close(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        self.events.borrow_mut().post_close += 1;
        Ok(())
    }
}

/// Trivial [`Wrapper`] that reports a shrunk observation space instead of the inner env's own,
/// leaving the action space at the default no-op.
struct ShrinkingObservationSpaceWrapper;

impl Wrapper<TestEnv> for ShrinkingObservationSpaceWrapper {
    fn observation_space<'a>(
        &self,
        _env: &'a TestEnv,
        _space: Cow<'a, BoxSpace<f32>>,
    ) -> Cow<'a, BoxSpace<f32>> {
        Cow::Owned(BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0).unwrap())
    }
}

/// Trivial no-op [`Wrapper`] that does not override either space hook, used to prove that a
/// non-overriding wrapper elsewhere in the stack does not discard an earlier wrapper's override
/// (i.e. the fold threads the accumulated space rather than re-deriving it from the raw env).
struct NoOpSpaceWrapper;

impl Wrapper<TestEnv> for NoOpSpaceWrapper {}

struct FailingPreStepWrapper;

impl Wrapper<TestEnv> for FailingPreStepWrapper {
    fn pre_step(&mut self, _env: &TestEnv) -> GymnasiumResult<()> {
        Err(GymnasiumError::ValueError(
            "wrapper pre_step failed".to_string(),
        ))
    }
}

#[test]
fn wrapped_env_lifecycle_returns_successful_results() {
    let events = Rc::new(RefCell::new(Events::default()));
    let env = TestEnv::new_with_failures(false, false, false, false);
    let mut wrapped = WrappedEnv::new(env).with_wrapper(RecordingWrapper::new(events.clone()));

    let reset = wrapped.reset().unwrap();
    assert_eq!(reset.observation.as_slice_memory_order(), Some(&[0.0][..]));

    let step = wrapped.step(array(vec![0.5])).unwrap();
    assert_eq!(step.reward, 1.0);

    let _render = wrapped.render().unwrap();
    wrapped.close().unwrap();

    let events = events.borrow();
    assert_eq!(events.pre_step, 1);
    assert_eq!(events.post_step, 1);
    assert_eq!(events.pre_reset, 1);
    assert_eq!(events.post_reset, 1);
    assert_eq!(events.pre_render, 1);
    assert_eq!(events.post_render, 1);
    assert_eq!(events.pre_close, 1);
    assert_eq!(events.post_close, 1);
}

#[test]
fn wrapped_env_wrapper_errors_propagate_before_env_step() {
    let env = TestEnv::new_with_failures(false, false, false, false);
    let mut wrapped = WrappedEnv::new(env).with_wrapper(FailingPreStepWrapper);

    let result = wrapped.step(array(vec![0.5]));

    assert!(result.is_err());
    assert!(result
        .err()
        .unwrap()
        .to_string()
        .contains("wrapper pre_step failed"));
}

#[test]
fn wrapped_env_step_error_skips_post_step_wrappers() {
    let events = Rc::new(RefCell::new(Events::default()));
    let env = TestEnv::new_with_failures(true, false, false, false);
    let mut wrapped = WrappedEnv::new(env).with_wrapper(RecordingWrapper::new(events.clone()));

    let result = wrapped.step(array(vec![0.5]));

    assert!(result.is_err());
    assert!(result.err().unwrap().to_string().contains("step failed"));

    let events = events.borrow();
    assert_eq!(events.pre_step, 1);
    assert_eq!(events.post_step, 0);
}

#[test]
fn wrapped_env_reset_render_and_close_propagate_errors() {
    let reset_env = TestEnv::new_with_failures(false, true, false, false);
    let mut reset_wrapped = WrappedEnv::new(reset_env);
    assert!(reset_wrapped
        .reset()
        .err()
        .unwrap()
        .to_string()
        .contains("reset failed"));

    let render_env = TestEnv::new_with_failures(false, false, true, false);
    let mut render_wrapped = WrappedEnv::new(render_env);
    assert!(render_wrapped
        .render()
        .err()
        .unwrap()
        .to_string()
        .contains("render failed"));

    let close_env = TestEnv::new_with_failures(false, false, false, true);
    let mut close_wrapped = WrappedEnv::new(close_env);
    assert!(close_wrapped
        .close()
        .err()
        .unwrap()
        .to_string()
        .contains("close failed"));
}

fn identical_bounds(space: &BoxSpace<f32>) -> (f32, f32) {
    match space.bounds() {
        BoxBounds::Identical(bounds) => *bounds,
        BoxBounds::Independent(_) => panic!("expected identical bounds"),
    }
}

#[test]
fn wrapped_env_observation_space_folds_wrapper_override() {
    let env = TestEnv::new_with_failures(false, false, false, false);
    let wrapped = WrappedEnv::new(env).with_wrapper(ShrinkingObservationSpaceWrapper);

    let space = wrapped.observation_space();
    assert_eq!(space.shape(), &[1]);
    assert_eq!(identical_bounds(&space), (-1.0, 1.0));

    // The action space has no overriding wrapper, so the fold reports the inner env's own space,
    // matching `WrappedEnv`'s default no-op behavior.
    let action_space = wrapped.action_space();
    assert_eq!(
        identical_bounds(&action_space),
        identical_bounds(wrapped.env.action_space()),
        "action space must be unaffected by a wrapper that only overrides observation_space()"
    );

    // The inner env's own observation space (and the `Env` trait impl, which cannot fold `Cow`s
    // into a plain reference) must stay untouched by the wrapper override.
    assert_eq!(
        identical_bounds(wrapped.env.observation_space()),
        (-10.0, 10.0)
    );
    assert_eq!(
        identical_bounds(Env::observation_space(&wrapped)),
        (-10.0, 10.0)
    );
}

#[test]
fn wrapped_env_observation_space_override_survives_later_noop_wrapper() {
    // Override first, then a non-overriding wrapper: the fold must thread the shrunk space
    // through the no-op rather than the no-op re-deriving it from the raw inner env.
    let env = TestEnv::new_with_failures(false, false, false, false);
    let wrapped = WrappedEnv::new(env)
        .with_wrapper(ShrinkingObservationSpaceWrapper)
        .with_wrapper(NoOpSpaceWrapper);

    let space = wrapped.observation_space();
    assert_eq!(space.shape(), &[1]);
    assert_eq!(identical_bounds(&space), (-1.0, 1.0));
}

#[test]
fn wrapped_env_observation_space_override_applies_after_earlier_noop_wrapper() {
    // Non-overriding wrapper first, then the override: the override must still take effect
    // regardless of its position in the stack.
    let env = TestEnv::new_with_failures(false, false, false, false);
    let wrapped = WrappedEnv::new(env)
        .with_wrapper(NoOpSpaceWrapper)
        .with_wrapper(ShrinkingObservationSpaceWrapper);

    let space = wrapped.observation_space();
    assert_eq!(space.shape(), &[1]);
    assert_eq!(identical_bounds(&space), (-1.0, 1.0));
}

#[test]
fn default_render_and_close_are_successful_noops() {
    struct DefaultLifecycleEnv(TestEnv);

    impl Env for DefaultLifecycleEnv {
        type DType = <TestEnv as Env>::DType;
        type TensorLike = <TestEnv as Env>::TensorLike;
        type ActionDType = <TestEnv as Env>::ActionDType;
        type ActionTensorLike = <TestEnv as Env>::ActionTensorLike;
        type Config = TestEnvConfig;
        type ActionSpace = <TestEnv as Env>::ActionSpace;
        type ObservationSpace = <TestEnv as Env>::ObservationSpace;
        type RewardType = <TestEnv as Env>::RewardType;
        type InfoType = <TestEnv as Env>::InfoType;

        fn action_space(&self) -> &Self::ActionSpace {
            self.0.action_space()
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            self.0.observation_space()
        }

        fn new(cfg: Self::Config) -> GymnasiumResult<Self>
        where
            Self: Sized,
        {
            Ok(Self(TestEnv::new(cfg)?))
        }

        fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
        where
            Self: Sized,
        {
            self.0.step(action).map(|step| StepReturn {
                observation: step.observation,
                reward: step.reward,
                terminated: step.terminated,
                truncated: step.truncated,
                info: step.info,
            })
        }

        fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
        where
            Self: Sized,
        {
            self.0.reset().map(|reset| ResetReturn {
                observation: reset.observation,
                info: reset.info,
            })
        }
    }

    let mut env = DefaultLifecycleEnv::new(TestEnvConfig).unwrap();

    let _render = env.render().unwrap();
    env.close().unwrap();
    assert_eq!(TestEnvConfig.render_mode(), RenderMode::None);
}

#[test]
fn render_frame_covers_core_non_gui_outputs() {
    let none = RenderFrame::None;
    let text = RenderFrame::text("cart=stable");
    let rgb = RenderFrame::rgb_array(vec![255, 0, 0, 0, 255, 0], 2, 1).unwrap();

    fn accepts_render_output(output: &dyn RenderOutput) -> bool {
        output.as_any().is::<RenderFrame>()
    }

    assert!(none.is_none());
    assert_eq!(text.as_text(), Some("cart=stable"));
    assert_eq!(rgb.rgb_shape(), Some((2, 1, 3)));
    assert!(accepts_render_output(&text));
    assert!(RenderFrame::rgb_array(vec![0, 1], 1, 1).is_err());
}
