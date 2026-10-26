//! Copy-spy adoption proof: hot paths pay zero copies over borrowed host views, still succeed through owned copies on absence, and propagate detected conflicts without silent fallback.

// ---------------------------------------------------------------------------
// Copy-spy proof that the owned-copy hot paths adopt the borrowed-host
// views.
//
// One spy tensor, three modes, covering the borrowed/absent/conflict tri-state at the ADOPTION
// sites (host_views covers it at the provider sites):
//   BORROWED  — real views: every hot path must complete with ZERO copies.
//   ABSENT    — `Ok(None)`: every hot path must still succeed, via owned copies.
//   ERRORING  — `Err(_)`: every hot path must propagate and pay ZERO copies,
//               i.e. a detected conflict never degrades into a silent copy.
// Together they make the adoption observable without a wall-clock benchmark.
// ---------------------------------------------------------------------------

mod copy_spy {
    use gymnasium_core::env::{
        Env, EnvConfig, ResetReturn, StepReturn, VectorAutoResetMode, VectorEnv,
        VectorResetOptions, VectorResetReturn, VectorStepReturn,
    };
    use gymnasium_core::space::BoxSpace;
    use gymnasium_core::{GymnasiumError, GymnasiumResult, TensorLike};
    use std::borrow::Cow;
    use std::cell::Cell;
    use std::marker::PhantomData;

    /// The backend offers real borrowed host views.
    pub(super) const BORROWED: u8 = 0;
    /// The backend has no sound borrowed path (`Ok(None)`).
    pub(super) const ABSENT: u8 = 1;
    /// The backend DETECTED an aliasing/borrow conflict (`Err`).
    pub(super) const ERRORING: u8 = 2;

    /// Message carried by every `ERRORING` spy refusal.
    pub(super) const CONFLICT: &str = "spy detected a borrow conflict";

    // Counters are thread-local, and libtest runs every `#[test]` on its own
    // thread, so each test observes only its own copies.
    thread_local! {
        static TO_VEC_CALLS: Cell<usize> = const { Cell::new(0) };
        static REPLACE_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn reset_counters() {
        TO_VEC_CALLS.with(|calls| calls.set(0));
        REPLACE_CALLS.with(|calls| calls.set(0));
    }

    pub(super) fn to_vec_calls() -> usize {
        TO_VEC_CALLS.with(Cell::get)
    }

    pub(super) fn replace_calls() -> usize {
        REPLACE_CALLS.with(Cell::get)
    }

    pub(super) fn copies() -> usize {
        to_vec_calls() + replace_calls()
    }

    /// A host-backed tensor that counts owned round-trips. `MODE` is one of
    /// [`BORROWED`], [`ABSENT`] or [`ERRORING`] and selects which of the three
    /// borrowed/absent/conflict outcomes the borrowed-view methods report.
    pub(super) struct CopySpyTensor<const MODE: u8> {
        shape: Vec<usize>,
        values: Vec<f32>,
    }

    impl<const MODE: u8> CopySpyTensor<MODE> {
        pub(super) fn new(shape: Vec<usize>, values: Vec<f32>) -> Self {
            Self { shape, values }
        }

        pub(super) fn values(&self) -> &[f32] {
            &self.values
        }
    }

    impl<const MODE: u8> TensorLike<f32> for CopySpyTensor<MODE> {
        fn shape(&self) -> Cow<'_, [usize]> {
            Cow::Borrowed(&self.shape)
        }

        fn from_shape_vec(shape: &[usize], data: Vec<f32>) -> GymnasiumResult<Self> {
            Ok(Self {
                shape: shape.to_vec(),
                values: data,
            })
        }

        fn is_contiguous(&self) -> bool {
            true
        }

        fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
            Ok(())
        }

        fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
            TO_VEC_CALLS.with(|calls| calls.set(calls.get() + 1));
            Ok(self.values.clone())
        }

        fn replace_from_vec(&mut self, data: Vec<f32>) -> GymnasiumResult<()> {
            REPLACE_CALLS.with(|calls| calls.set(calls.get() + 1));
            self.values = data;
            Ok(())
        }

        fn with_host_read<R>(&self, f: impl FnOnce(&[f32]) -> R) -> GymnasiumResult<Option<R>> {
            match MODE {
                BORROWED => Ok(Some(f(&self.values))),
                ABSENT => Ok(None),
                _ => Err(GymnasiumError::ValueError(CONFLICT.to_string())),
            }
        }

        fn with_host_write<R>(
            &mut self,
            f: impl FnOnce(&mut [f32]) -> R,
        ) -> GymnasiumResult<Option<R>> {
            match MODE {
                BORROWED => Ok(Some(f(&mut self.values))),
                ABSENT => Ok(None),
                _ => Err(GymnasiumError::ValueError(CONFLICT.to_string())),
            }
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct SpyEnvConfig;

    impl EnvConfig for SpyEnvConfig {}

    /// Minimal [`Env`] carrier: the wrappers under test are driven directly, so
    /// `step`/`reset` are never reached.
    pub(super) struct SpyEnv<T> {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        marker: PhantomData<fn() -> T>,
    }

    impl<T> Env for SpyEnv<T>
    where
        T: TensorLike<f32>,
    {
        type DType = f32;
        type TensorLike = T;
        type ActionDType = f32;
        type ActionTensorLike = T;
        type Config = SpyEnvConfig;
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

        fn new(_cfg: Self::Config) -> GymnasiumResult<Self> {
            Ok(Self {
                action_space: BoxSpace::new_identical_bounds(vec![4], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![4], -10.0, 10.0)?,
                marker: PhantomData,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
            unimplemented!("not exercised by the copy-spy tests")
        }

        fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
            unimplemented!("not exercised by the copy-spy tests")
        }
    }

    /// Minimal [`VectorEnv`] carrier for driving vector-wrapper hooks directly.
    pub(super) struct SpyVectorEnv<T> {
        num_envs: usize,
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        batched_action_space: BoxSpace<f32>,
        batched_observation_space: BoxSpace<f32>,
        marker: PhantomData<fn() -> T>,
    }

    impl<T> SpyVectorEnv<T>
    where
        T: TensorLike<f32>,
    {
        pub(super) fn new(num_envs: usize) -> Self {
            Self {
                num_envs,
                action_space: BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0)
                    .expect("valid action space"),
                observation_space: BoxSpace::new_identical_bounds(vec![2], -10.0, 10.0)
                    .expect("valid observation space"),
                batched_action_space: BoxSpace::new_identical_bounds(vec![num_envs, 2], -1.0, 1.0)
                    .expect("valid batched action space"),
                batched_observation_space: BoxSpace::new_identical_bounds(
                    vec![num_envs, 2],
                    -10.0,
                    10.0,
                )
                .expect("valid batched observation space"),
                marker: PhantomData,
            }
        }
    }

    impl<T> VectorEnv for SpyVectorEnv<T>
    where
        T: TensorLike<f32>,
    {
        type DType = f32;
        type TensorLike = T;
        type BatchedTensorLike = T;
        type ActionDType = f32;
        type ActionTensorLike = T;
        type BatchedActionTensorLike = T;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type BatchedActionSpace = BoxSpace<f32>;
        type BatchedObservationSpace = BoxSpace<f32>;
        type RewardType = f32;

        fn num_envs(&self) -> usize {
            self.num_envs
        }

        fn auto_reset_mode(&self) -> VectorAutoResetMode {
            VectorAutoResetMode::Disabled
        }

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn batched_action_space(&self) -> &Self::BatchedActionSpace {
            &self.batched_action_space
        }

        fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
            &self.batched_observation_space
        }

        fn reset(
            &mut self,
            _options: VectorResetOptions,
        ) -> GymnasiumResult<VectorResetReturn<Self>> {
            unimplemented!("not exercised by the copy-spy tests")
        }

        fn step(
            &mut self,
            _actions: Self::BatchedActionTensorLike,
        ) -> GymnasiumResult<VectorStepReturn<Self>> {
            unimplemented!("not exercised by the copy-spy tests")
        }
    }
}

/// Vector normalization must adopt the same borrowed-write contract as its scalar counterpart.
#[test]
fn vector_normalization_adopts_borrowed_writes_and_preserves_the_fallback_contract() {
    type AbsentSpy = CopySpyTensor<ABSENT>;

    type ErroringSpy = CopySpyTensor<ERRORING>;

    use copy_spy::{ABSENT, BORROWED, CONFLICT, CopySpyTensor, ERRORING, SpyVectorEnv};
    use gymnasium_core::{GymnasiumError, VectorNormalizeObservation, VectorWrapper};

    type BorrowedSpy = CopySpyTensor<BORROWED>;
    let borrowed_env = SpyVectorEnv::<BorrowedSpy>::new(2);
    let mut borrowed_wrapper = VectorNormalizeObservation::new();
    let mut borrowed = BorrowedSpy::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    copy_spy::reset_counters();
    borrowed_wrapper
        .wrap_batched_observation(&borrowed_env, &mut borrowed)
        .expect("borrowed vector normalization");
    assert_eq!(borrowed_wrapper.count(), 2);
    assert_eq!(
        copy_spy::copies(),
        0,
        "borrowed vector normalization must not export or replace storage"
    );

    copy_spy::reset_counters();
    let mut finals = BorrowedSpy::new(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    borrowed_wrapper
        .wrap_final_observations(&borrowed_env, &mut finals, &[true, false])
        .expect("borrowed final-observation normalization");
    assert_eq!(
        copy_spy::copies(),
        0,
        "the final-observation pass must use the borrowed path"
    );

    borrowed_wrapper.set_update_running_mean(false);
    copy_spy::reset_counters();
    let mut frozen = BorrowedSpy::new(vec![2, 2], vec![9.0, 10.0, 11.0, 12.0]);
    borrowed_wrapper
        .wrap_batched_observation(&borrowed_env, &mut frozen)
        .expect("borrowed frozen vector normalization");
    assert_eq!(
        copy_spy::copies(),
        0,
        "the frozen pass must use the borrowed path"
    );

    let absent_env = SpyVectorEnv::<AbsentSpy>::new(2);
    let mut absent_wrapper = VectorNormalizeObservation::new();
    let mut absent = AbsentSpy::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    copy_spy::reset_counters();
    absent_wrapper
        .wrap_batched_observation(&absent_env, &mut absent)
        .expect("owned fallback vector normalization");
    assert!(
        copy_spy::copies() > 0,
        "an absent borrowed path must use the owned fallback"
    );

    let erroring_env = SpyVectorEnv::<ErroringSpy>::new(2);
    let mut erroring_wrapper = VectorNormalizeObservation::new();
    let mut erroring = ErroringSpy::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    copy_spy::reset_counters();
    let error = erroring_wrapper
        .wrap_batched_observation(&erroring_env, &mut erroring)
        .expect_err("a detected conflict must propagate");
    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert!(error.to_string().contains(CONFLICT));
    assert_eq!(erroring_wrapper.count(), 0);
    assert_eq!(erroring.values(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        copy_spy::copies(),
        0,
        "a detected conflict must not fall back to owned copies"
    );
}

/// The three headline hot paths must complete with ZERO owned round-trips when
/// the backend offers borrowed host views.
#[test]
fn borrowed_host_views_eliminate_owned_copies_in_hot_paths() {
    use copy_spy::{CopySpyTensor, SpyEnv};
    use gymnasium_core::env::Env;
    use gymnasium_core::space::BoxSpace;
    use gymnasium_core::wrappers::normalize::NormalizeObservation;
    use gymnasium_core::{ActionClipping, Space, Wrapper};

    type Spy = CopySpyTensor<{ copy_spy::BORROWED }>;

    let env = SpyEnv::<Spy>::new(copy_spy::SpyEnvConfig).expect("env construction");

    // (1) `ActionClipping::wrap_action` — in-place clamp.
    copy_spy::reset_counters();
    let mut action = Spy::new(vec![4], vec![-2.0, -0.5, 0.5, 2.0]);
    ActionClipping::new(-1.0_f32, 1.0)
        .wrap_action(&env, &mut action)
        .expect("clipping must succeed over a borrowed view");
    assert_eq!(action.values(), [-1.0, -0.5, 0.5, 1.0]);
    assert_eq!(
        copy_spy::copies(),
        0,
        "ActionClipping must not copy: {} to_vec + {} replace_from_vec",
        copy_spy::to_vec_calls(),
        copy_spy::replace_calls()
    );

    // (2) `NormalizeObservation::wrap_observation` — read + normalized write-back.
    copy_spy::reset_counters();
    let mut wrapper = NormalizeObservation::<SpyEnv<Spy>>::new();
    let mut observation = Spy::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    wrapper
        .wrap_observation(&env, &mut observation)
        .expect("normalization must succeed over a borrowed view");
    assert_eq!(wrapper.count(), 1, "statistics must still be committed");
    assert_eq!(observation.values(), [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        copy_spy::copies(),
        0,
        "NormalizeObservation must not copy: {} to_vec + {} replace_from_vec",
        copy_spy::to_vec_calls(),
        copy_spy::replace_calls()
    );

    // (3) `BoxSpace::contains` — read-only bounds check.
    copy_spy::reset_counters();
    let space = BoxSpace::new_identical_bounds(vec![4], -1.0_f32, 1.0).expect("valid space");
    let inside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 1.0]);
    let outside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 7.0]);
    assert!(Space::contains(&space, &inside));
    assert!(!Space::contains(&space, &outside));
    assert_eq!(
        copy_spy::copies(),
        0,
        "BoxSpace::contains must not copy: {} to_vec + {} replace_from_vec",
        copy_spy::to_vec_calls(),
        copy_spy::replace_calls()
    );
}

/// The identical paths must still produce identical results against a backend
/// with no borrowed capability — through the owned fallback, copies and all.
///
/// Each path is counted SEPARATELY: one aggregate `copies() > 0` would be
/// satisfied by a single copying path while another had silently stopped
/// falling back.
#[test]
fn absent_host_views_still_drive_hot_paths_through_owned_copies() {
    use copy_spy::{CopySpyTensor, SpyEnv};
    use gymnasium_core::env::Env;
    use gymnasium_core::space::BoxSpace;
    use gymnasium_core::wrappers::normalize::NormalizeObservation;
    use gymnasium_core::{ActionClipping, Space, Wrapper};

    type Spy = CopySpyTensor<{ copy_spy::ABSENT }>;

    let env = SpyEnv::<Spy>::new(copy_spy::SpyEnvConfig).expect("env construction");

    // (1) `ActionClipping::wrap_action`.
    copy_spy::reset_counters();
    let mut action = Spy::new(vec![4], vec![-2.0, -0.5, 0.5, 2.0]);
    ActionClipping::new(-1.0_f32, 1.0)
        .wrap_action(&env, &mut action)
        .expect("clipping must succeed through the owned fallback");
    assert_eq!(action.values(), [-1.0, -0.5, 0.5, 1.0]);
    assert!(
        copy_spy::copies() > 0,
        "ActionClipping must have fallen back to the owned round-trip"
    );

    // (2) `NormalizeObservation::wrap_observation`.
    copy_spy::reset_counters();
    let mut wrapper = NormalizeObservation::<SpyEnv<Spy>>::new();
    let mut observation = Spy::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    wrapper
        .wrap_observation(&env, &mut observation)
        .expect("normalization must succeed through the owned fallback");
    assert_eq!(wrapper.count(), 1);
    assert_eq!(observation.values(), [0.0, 0.0, 0.0, 0.0]);
    assert!(
        copy_spy::copies() > 0,
        "NormalizeObservation must have fallen back to the owned round-trip"
    );

    // (3) `BoxSpace::contains`.
    copy_spy::reset_counters();
    let space = BoxSpace::new_identical_bounds(vec![4], -1.0_f32, 1.0).expect("valid space");
    let inside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 1.0]);
    let outside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 7.0]);
    assert!(Space::contains(&space, &inside));
    assert!(!Space::contains(&space, &outside));
    assert!(
        copy_spy::copies() > 0,
        "BoxSpace::contains must have fallen back to the owned round-trip"
    );
}

/// The conflict half at the adoption sites: a provider that DETECTED an
/// aliasing/borrow conflict must surface as a propagated error, never as a
/// silent retry through the owned copy path.
#[test]
fn detected_conflicts_propagate_from_hot_paths_without_falling_back_to_copies() {
    use copy_spy::{CopySpyTensor, SpyEnv};
    use gymnasium_core::env::Env;
    use gymnasium_core::space::BoxSpace;
    use gymnasium_core::wrappers::normalize::NormalizeObservation;
    use gymnasium_core::{
        ActionClipping, GymnasiumError, Space, SpaceCheck, SpaceCheckIssue, Wrapper,
    };

    type Spy = CopySpyTensor<{ copy_spy::ERRORING }>;

    let env = SpyEnv::<Spy>::new(copy_spy::SpyEnvConfig).expect("env construction");

    // (1) `ActionClipping::wrap_action` propagates and leaves the action alone.
    copy_spy::reset_counters();
    let mut action = Spy::new(vec![4], vec![-2.0, -0.5, 0.5, 2.0]);
    let error = ActionClipping::new(-1.0_f32, 1.0)
        .wrap_action(&env, &mut action)
        .expect_err("a detected conflict must propagate out of wrap_action");
    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert!(error.to_string().contains(copy_spy::CONFLICT));
    assert_eq!(
        action.values(),
        [-2.0, -0.5, 0.5, 2.0],
        "a refused write must leave the action untouched"
    );
    assert_eq!(
        copy_spy::copies(),
        0,
        "ActionClipping must not retry a detected conflict as a copy: {} to_vec + {} \
         replace_from_vec",
        copy_spy::to_vec_calls(),
        copy_spy::replace_calls()
    );

    // (2) `NormalizeObservation::wrap_observation` propagates without advancing state.
    copy_spy::reset_counters();
    let mut wrapper = NormalizeObservation::<SpyEnv<Spy>>::new();
    let mut observation = Spy::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let error = wrapper
        .wrap_observation(&env, &mut observation)
        .expect_err("a detected conflict must propagate out of wrap_observation");
    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert!(error.to_string().contains(copy_spy::CONFLICT));
    assert_eq!(
        observation.values(),
        [1.0, 2.0, 3.0, 4.0],
        "a refused write must leave the observation untouched"
    );
    assert_eq!(
        wrapper.count(),
        0,
        "a backend error must not advance the running statistics"
    );
    assert_eq!(
        copy_spy::copies(),
        0,
        "NormalizeObservation must not retry a detected conflict as a copy: {} to_vec + {} \
         replace_from_vec",
        copy_spy::to_vec_calls(),
        copy_spy::replace_calls()
    );

    // (3) `Space::check` cannot return a `Result`, so it reports the conflict as
    // the same `TensorReadError` diagnostic an owned export failure produces —
    // and still does not retry the read as a copy.
    copy_spy::reset_counters();
    let space = BoxSpace::new_identical_bounds(vec![4], -1.0_f32, 1.0).expect("valid space");
    let value = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 1.0]);
    let check = Space::check(&space, &value);
    assert!(
        matches!(
            check,
            SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { ref reason })
                if reason.contains(copy_spy::CONFLICT)
        ),
        "unexpected check outcome: {check:?}"
    );
    assert!(!Space::contains(&space, &value));
    assert_eq!(
        copy_spy::copies(),
        0,
        "BoxSpace::check must not retry a detected conflict as a copy: {} to_vec + {} \
         replace_from_vec",
        copy_spy::to_vec_calls(),
        copy_spy::replace_calls()
    );
}
