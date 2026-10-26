#![cfg(feature = "ndarray")]

//! Heap allocations of one `SyncVectorEnv` step at 1,024 lanes, counted by a global allocator
//! (this binary holds a single test, and only the measuring thread counts).
//!
//! A steady-state step allocates, per lane, only what the worker itself returns or receives
//! (its split action and its observation); everything else is a fixed number of allocations,
//! independent of the lane count: the buffers handed to the caller and the action split of
//! admission. The per-worker step buffers the vector does not publish (observations, infos,
//! final infos, committed workers and same-step final observations) are kept across steps and
//! allocate nothing once grown.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvConfig, GymnasiumResult, Info, ResetReturn, StepReturn, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorStepReturn,
};
use ndarray::{Array, IxDyn};

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

fn counting() -> bool {
    COUNTING.try_with(Cell::get).unwrap_or(false)
}

fn count() {
    if counting() {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: every method forwards its arguments unchanged to `System`; counting touches only an
// atomic and a const-initialized thread-local flag, neither of which allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's contract for `alloc` is forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's contract for `alloc_zeroed` is forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: the caller's contract for `realloc` is forwarded unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc` is forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Allocations (including reallocations) `call` makes on this thread. The result is dropped
/// after counting stops.
fn allocations<T>(call: impl FnOnce() -> T) -> (usize, T) {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.with(|flag| flag.set(true));
    let value = call();
    COUNTING.with(|flag| flag.set(false));
    (ALLOCATIONS.load(Ordering::Relaxed), value)
}

const EPISODE_LENGTH: u32 = 4;

#[derive(Clone, Copy, Debug)]
struct TickConfig;

impl EnvConfig for TickConfig {}

/// Counts its steps and terminates after [`EPISODE_LENGTH`] of them, with an empty info: its
/// only allocation per step or reset is its observation.
struct Tick {
    elapsed: u32,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
}

fn observation(elapsed: u32) -> Array<f32, IxDyn> {
    Array::from_shape_vec(IxDyn(&[1]), vec![elapsed as f32]).unwrap()
}

impl Env for Tick {
    type DType = f32;
    type TensorLike = Array<f32, IxDyn>;
    type ActionDType = usize;
    type ActionTensorLike = Array<usize, IxDyn>;
    type Config = TickConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self {
            elapsed: 0,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], 0.0, 1_000.0)?,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        self.elapsed += 1;
        Ok(StepReturn {
            observation: observation(self.elapsed),
            reward: 1.0,
            terminated: self.elapsed >= EPISODE_LENGTH,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.elapsed = 0;
        Ok(ResetReturn {
            observation: observation(0),
            info: Info::new(),
        })
    }
}

/// Which step of a vector's life to measure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Measured {
    /// Every lane mid-episode, after a whole episode and its autoresets already ran.
    MidEpisode,
    /// Every lane ending its second episode.
    Ending,
}

/// The allocations of the measured step of a fresh `lanes`-lane vector.
fn step_allocations(lanes: usize, mode: VectorAutoResetMode, measured: Measured) -> usize {
    let mut env =
        SyncVectorEnv::from_env_fns((0..lanes).map(|_| || Tick::new(TickConfig)), mode).unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    let actions = Array::from_shape_vec(IxDyn(&[lanes, 1]), vec![0_usize; lanes]).unwrap();
    // The first episode ends on step 4; under next-step autoreset step 5 resets every lane.
    let first_step_of_second_episode = match mode {
        VectorAutoResetMode::NextStep => 6,
        _ => 5,
    };
    let measured_step = first_step_of_second_episode
        + match measured {
            Measured::MidEpisode => 1,
            Measured::Ending => EPISODE_LENGTH as usize - 1,
        };
    for _ in 1..measured_step {
        env.step(actions.clone()).unwrap();
    }
    let batch = actions.clone();
    let (count, step) = allocations(|| env.step(batch));
    let step: VectorStepReturn<SyncVectorEnv<Tick>> = step.unwrap();
    let ending = matches!(measured, Measured::Ending);
    assert!(step.terminations.iter().all(|&ended| ended == ending));
    assert!(
        step.auto_reset_mask
            .iter()
            .all(|&reset| { reset == (ending && mode == VectorAutoResetMode::SameStep) })
    );
    count
}

/// Allocations each lane adds to a step, and the step's fixed allocations, from 512 and 1,024
/// lanes; the fixed part must not depend on the lane count.
fn per_lane_and_fixed(mode: VectorAutoResetMode, measured: Measured) -> (usize, usize) {
    let half = step_allocations(512, mode, measured);
    let full = step_allocations(1_024, mode, measured);
    assert_eq!(
        (full - half) % 512,
        0,
        "{mode:?} {measured:?}: {half} then {full}"
    );
    let per_lane = (full - half) / 512;
    let fixed = full - 1_024 * per_lane;
    assert_eq!(half - 512 * per_lane, fixed);
    (per_lane, fixed)
}

#[test]
fn a_1024_lane_step_allocates_only_per_lane_values_and_published_buffers() {
    let measured = [
        (VectorAutoResetMode::NextStep, Measured::MidEpisode),
        (VectorAutoResetMode::NextStep, Measured::Ending),
        (VectorAutoResetMode::SameStep, Measured::MidEpisode),
        (VectorAutoResetMode::SameStep, Measured::Ending),
    ]
    .map(|(mode, measured)| (mode, measured, per_lane_and_fixed(mode, measured)));
    eprintln!("allocations per (mode, step): (per lane, fixed) = {measured:?}");
    assert_eq!(measured, EXPECTED);
}

/// Per lane: the worker's split action and its observation (2), plus under same-step autoreset
/// at an ending step its reset observation (3).
///
/// Fixed, at a mid-episode step (11): the five published per-worker vectors (rewards,
/// terminations, truncations, autoreset mask, final-observation mask), the batched observation
/// tensor with its batched shape and a copy of the per-worker shape (3), and the action split of
/// admission (the per-worker action vector, its chunk vector and the expected shape, 3). An
/// ending step adds the batched final observation tensor the same way (3).
///
/// Before the step buffers were kept, every step also allocated the per-worker observation,
/// info and final-info vectors and the committed-worker list (4 more), plus the same-step final
/// observation slots at a same-step ending (5 more): 15, 18, 15 and 19 here.
const EXPECTED: [(VectorAutoResetMode, Measured, (usize, usize)); 4] = [
    (VectorAutoResetMode::NextStep, Measured::MidEpisode, (2, 11)),
    (VectorAutoResetMode::NextStep, Measured::Ending, (2, 14)),
    (VectorAutoResetMode::SameStep, Measured::MidEpisode, (2, 11)),
    (VectorAutoResetMode::SameStep, Measured::Ending, (3, 14)),
];
