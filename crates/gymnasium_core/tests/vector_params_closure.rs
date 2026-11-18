//! Closure coverage for the per-worker parameter doors on [`SyncVectorEnv`] and the map doors on
//! `AsyncVectorEnv`.
//!
//! The probe environment records provider writes and owns a deterministic reset stream. That
//! makes preflight errors observable even when the candidate is rejected before a provider call,
//! and makes a partial provider failure's committed prefix explicit.
#![cfg(feature = "ndarray")]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::{panic, thread};

use gymnasium_core::space::{BoxSpace, SpaceSemantics};
use gymnasium_core::{
    BatchSpace, Env, EnvConfig, EnvParams, GymnasiumError, GymnasiumResult, Info, InfoValue,
    MutationDisposition, ParamField, ParamKind, ParamMutability, ParamSchema, ParameterizedEnv,
    RenderOutput, ResetOptions, ResetReturn, Space, StepReturn, SyncVectorEnv, VectorAutoResetMode,
    VectorEnv, VectorOperation, VectorResetOptions, env as core_env,
};
use ndarray::{Array, IxDyn};

type Tensor = Array<f32, IxDyn>;

fn tensor(value: f32) -> Tensor {
    Array::from_shape_vec(IxDyn(&[1]), vec![value]).expect("one-element tensor")
}

#[derive(Debug, PartialEq)]
struct VectorParams {
    gain: f64,
    bias: f64,
    lanes: i64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum PreparationFault {
    Clone,
    Get,
    Decode,
}

thread_local! {
    static PREPARATION_FAULT: Cell<Option<(PreparationFault, usize)>> = const { Cell::new(None) };
}

fn inject_preparation_fault(stage: PreparationFault) {
    if let Some((selected, remaining)) = PREPARATION_FAULT.get()
        && selected == stage
    {
        if remaining == 0 {
            PREPARATION_FAULT.set(None);
            panic!("injected parameter {stage:?} failure");
        }
        PREPARATION_FAULT.set(Some((stage, remaining - 1)));
    }
}

impl Clone for VectorParams {
    fn clone(&self) -> Self {
        inject_preparation_fault(PreparationFault::Clone);
        Self {
            gain: self.gain,
            bias: self.bias,
            lanes: self.lanes,
        }
    }
}

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gain", ParamKind::F64, 1.0, (0.1, 10.0)),
    ParamField::new("bias", ParamKind::F64, 0.0, (-5.0, 5.0)),
    ParamField::new("lanes", ParamKind::I64, 1.0, (1.0, 4.0))
        .with_mutability(ParamMutability::Static),
];

const PARAM_SCHEMA: ParamSchema = ParamSchema::new(PARAM_FIELDS);

impl EnvParams for VectorParams {
    fn schema() -> ParamSchema {
        PARAM_SCHEMA
    }

    fn defaults() -> Self {
        Self {
            gain: 1.0,
            bias: 0.0,
            lanes: 1,
        }
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.gain, self.bias, self.lanes as f64]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        inject_preparation_fault(PreparationFault::Decode);
        Ok(Self {
            gain: values[0],
            bias: values[1],
            lanes: values[2] as i64,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct ProbeConfig;

impl EnvConfig for ProbeConfig {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Fault {
    None,
    Refuse,
    Panic,
}

struct ProbeEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    params: VectorParams,
    state: f64,
    rng_state: u64,
    provider_writes: usize,
    fault: Fault,
    closed: bool,
}

impl ProbeEnv {
    fn with_fault(fault: Fault) -> Self {
        let mut env = Self::new(ProbeConfig).expect("probe construction");
        env.fault = fault;
        env
    }

    fn with_lanes(lanes: i64) -> Self {
        let mut env = Self::new(ProbeConfig).expect("probe construction");
        env.params.lanes = lanes;
        env
    }
}

impl Env for ProbeEnv {
    type DType = f32;
    type TensorLike = Tensor;
    type ActionDType = f32;
    type ActionTensorLike = Tensor;
    type Config = ProbeConfig;
    type ActionSpace = BoxSpace<f32>;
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
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1000.0, 1000.0)?,
            params: VectorParams::defaults(),
            state: 0.0,
            rng_state: 0,
            provider_writes: 0,
            fault: Fault::None,
            closed: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        if self.closed {
            return Err(GymnasiumError::EnvLifecycleError(
                "probe step after close".to_string(),
            ));
        }
        if let Some(issue) = self.action_space.check(&action).issue() {
            return Err(GymnasiumError::SpaceError(issue.to_string()));
        }
        let action_value = action
            .as_slice()
            .and_then(|values| values.first().copied())
            .expect("probe action shape");
        self.state += self.params.gain * f64::from(action_value);
        Ok(StepReturn {
            observation: tensor(self.state as f32),
            reward: self.state as f32,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_with(ResetOptions::new())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        use gymnasium_core::ParamWritePolicy;

        let request = options.native_scalar_reset()?;
        if let Some(map) = request.params {
            let mut params = self.params.clone();
            params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
            self.params = params;
        }

        if let Some(initial_state) = request.initial_state {
            self.state = initial_state[0];
        } else {
            if let Some(seed) = request.seed {
                self.rng_state = seed;
            }
            self.rng_state = self
                .rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            self.state = self.params.bias + (self.rng_state % 1000) as f64 / 1000.0;
        }

        Ok(ResetReturn {
            observation: tensor(self.state as f32),
            info: Info::new(),
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::text(format!("probe:{:.3}", self.state)))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.closed = true;
        Ok(())
    }
}

impl ParameterizedEnv for ProbeEnv {
    type Params = VectorParams;

    fn params(&self) -> &Self::Params {
        inject_preparation_fault(PreparationFault::Get);
        &self.params
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.provider_writes += 1;
        match self.fault {
            Fault::None => {
                self.params = params;
                Ok(())
            }
            Fault::Refuse => {
                self.params.gain = 9.0;
                Err(GymnasiumError::ValueError(
                    "probe provider refused after mutation".to_string(),
                ))
            }
            Fault::Panic => {
                self.params.gain = 9.0;
                panic!("probe provider panic after mutation")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Snapshot {
    params: VectorParams,
    state: f64,
    rng_state: u64,
    provider_writes: usize,
    action_semantics: SpaceSemantics<f32>,
    observation_semantics: SpaceSemantics<f32>,
    aggregate_action_semantics: SpaceSemantics<f32>,
    aggregate_observation_semantics: SpaceSemantics<f32>,
    batched_action_semantics: SpaceSemantics<f32>,
    batched_observation_semantics: SpaceSemantics<f32>,
}

fn snapshots(vector: &SyncVectorEnv<ProbeEnv>) -> Vec<Snapshot> {
    vector
        .envs()
        .iter()
        .map(|env| Snapshot {
            params: env.params.clone(),
            state: env.state,
            rng_state: env.rng_state,
            provider_writes: env.provider_writes,
            action_semantics: <BoxSpace<f32> as Space<f32, Tensor>>::semantics(&env.action_space),
            observation_semantics: <BoxSpace<f32> as Space<f32, Tensor>>::semantics(
                &env.observation_space,
            ),
            aggregate_action_semantics: <BoxSpace<f32> as Space<f32, Tensor>>::semantics(
                vector.action_space(),
            ),
            aggregate_observation_semantics: <BoxSpace<f32> as Space<f32, Tensor>>::semantics(
                vector.observation_space(),
            ),
            batched_action_semantics: <BatchSpace<BoxSpace<f32>> as Space<f32, Tensor>>::semantics(
                vector.batched_action_space(),
            ),
            batched_observation_semantics:
                <BatchSpace<BoxSpace<f32>> as Space<f32, Tensor>>::semantics(
                    vector.batched_observation_space(),
                ),
        })
        .collect()
}

fn vector_with_faults(faults: &[Fault]) -> SyncVectorEnv<ProbeEnv> {
    SyncVectorEnv::from_envs(
        faults.iter().copied().map(ProbeEnv::with_fault).collect(),
        VectorAutoResetMode::NextStep,
    )
    .expect("probe vector construction")
}

fn reset_vector(vector: &mut SyncVectorEnv<ProbeEnv>) {
    let seeds = (0..vector.num_envs())
        .map(|index| Some(17 + index as u64))
        .collect::<Vec<_>>();
    VectorEnv::reset(vector, VectorResetOptions::new().with_worker_seeds(seeds))
        .expect("probe vector reset");
}

fn assert_unchanged_vector_error(result: GymnasiumResult<()>) {
    let error = result.expect_err("operation unexpectedly succeeded");
    match error {
        GymnasiumError::VectorOperationError {
            disposition: MutationDisposition::Unchanged,
            ..
        } => {}
        other => panic!("expected an unchanged vector error, got {other:?}"),
    }
}

fn assert_preparation_unwind(result: thread::Result<GymnasiumResult<()>>, worker: usize) {
    let error = result
        .expect("parameter preparation unwind must be contained")
        .unwrap_err();
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            source,
        } => {
            assert_eq!(operation, VectorOperation::SetParams);
            assert_eq!(failed_worker, Some(worker));
            assert_eq!(committed_workers, [] as [usize; 0]);
            assert_eq!(disposition, MutationDisposition::Unchanged);
            assert!(
                source.to_string().contains("injected parameter"),
                "{source}"
            );
        }
        other => panic!("expected unchanged parameter operation error, got {other:?}"),
    }
}

#[test]
fn candidate_clone_unwind_precedes_every_parameter_write() {
    for worker in [2, 0, 1] {
        let mut vector = vector_with_faults(&[Fault::None; 3]);
        reset_vector(&mut vector);
        let before = snapshots(&vector);
        let candidates = (0..3)
            .map(|_| VectorParams {
                gain: 3.0,
                ..VectorParams::defaults()
            })
            .collect::<Vec<_>>();
        PREPARATION_FAULT.set(Some((PreparationFault::Clone, worker)));
        let result = panic::catch_unwind(AssertUnwindSafe(|| vector.set_all_params(&candidates)));
        assert_eq!(PREPARATION_FAULT.get(), None);
        assert_eq!(
            snapshots(&vector),
            before,
            "no earlier candidate may commit before cloning completes"
        );
        assert_preparation_unwind(result, worker);
        assert_eq!(vector.disposition(), MutationDisposition::Unchanged);
        vector
            .set_all_params(&candidates)
            .expect("admission failure does not require reset");
        assert!(
            vector
                .envs()
                .iter()
                .all(|env| env.provider_writes == 1 && env.params.gain == 3.0)
        );
        VectorEnv::step(
            &mut vector,
            core_env::batch_tensors(&[tensor(0.25), tensor(-0.5), tensor(0.75)]).unwrap(),
        )
        .unwrap();
    }
}

#[test]
fn parameter_map_preparation_unwinds_preserve_all_lanes() {
    for stage in [
        PreparationFault::Get,
        PreparationFault::Clone,
        PreparationFault::Decode,
    ] {
        for all_workers in [true, false] {
            let mut vector = vector_with_faults(&[Fault::None; 3]);
            reset_vector(&mut vector);
            let before = snapshots(&vector);
            let map = BTreeMap::from([("gain".to_owned(), InfoValue::F64(3.0))]);
            PREPARATION_FAULT.set(Some((stage, if all_workers { 2 } else { 0 })));
            let result = panic::catch_unwind(AssertUnwindSafe(|| {
                if all_workers {
                    vector.set_all_params_map(&map)
                } else {
                    vector.set_worker_params_map(2, &map)
                }
            }));
            assert_eq!(PREPARATION_FAULT.get(), None);
            assert_eq!(snapshots(&vector), before);
            assert_preparation_unwind(result, 2);
            assert_eq!(vector.disposition(), MutationDisposition::Unchanged);
            vector
                .set_worker_params_map(2, &map)
                .expect("healthy retry without reset");
            assert_eq!(vector.envs()[2].provider_writes, 1);
        }
    }
}

#[test]
fn typed_and_map_doors_retarget_only_the_requested_lanes() {
    let mut vector = vector_with_faults(&[Fault::None, Fault::None, Fault::None]);

    let mut typed = VectorParams::defaults();
    typed.gain = 2.0;
    vector.set_worker_params(1, typed).unwrap();
    vector
        .set_worker_params_map(
            2,
            &BTreeMap::from([("bias".to_string(), InfoValue::F64(1.5))]),
        )
        .unwrap();

    let mut all = (0..3)
        .map(|lane| {
            let mut params = VectorParams::defaults();
            params.gain = 3.0 + lane as f64;
            params
        })
        .collect::<Vec<_>>();
    vector.set_all_params(&all).unwrap();
    vector
        .set_all_params_map(&BTreeMap::from([(
            "bias".to_string(),
            InfoValue::F64(-1.0),
        )]))
        .unwrap();

    for (lane, expected_gain) in [3.0, 4.0, 5.0].into_iter().enumerate() {
        assert_eq!(vector.worker_params(lane).unwrap().gain, expected_gain);
        assert_eq!(vector.worker_params(lane).unwrap().bias, -1.0);
    }
    all[0].bias = 2.0;
    vector.set_worker_params(0, all[0].clone()).unwrap();
    assert_eq!(vector.worker_params(0).unwrap().bias, 2.0);
    assert_eq!(vector.worker_params(1).unwrap().bias, -1.0);
}

#[test]
fn preflight_errors_preserve_state_spaces_rng_and_provider_write_counts() {
    let mut vector = vector_with_faults(&[Fault::None, Fault::None, Fault::None]);
    reset_vector(&mut vector);
    let actions = core_env::batch_tensors(&[tensor(0.25), tensor(-0.5), tensor(0.75)]).unwrap();
    VectorEnv::step(&mut vector, actions).unwrap();
    let before = snapshots(&vector);

    let mut bad = VectorParams::defaults();
    bad.gain = 100.0;
    assert_unchanged_vector_error(vector.set_worker_params(1, bad));
    assert_eq!(snapshots(&vector), before);

    assert_unchanged_vector_error(vector.set_worker_params_map(
        0,
        &BTreeMap::from([("lanes".to_string(), InfoValue::I64(2))]),
    ));
    assert_eq!(snapshots(&vector), before);

    let mut all = vec![VectorParams::defaults(); 3];
    all[0].gain = 2.0;
    all[1].gain = 100.0;
    assert_unchanged_vector_error(vector.set_all_params(&all));
    assert_eq!(snapshots(&vector), before);

    assert_unchanged_vector_error(
        vector.set_all_params_map(&BTreeMap::from([("lanes".to_string(), InfoValue::I64(2))])),
    );
    assert_eq!(snapshots(&vector), before);

    assert_unchanged_vector_error(vector.set_all_params(&[]));
    assert_unchanged_vector_error(vector.set_all_params(&[
        VectorParams::defaults(),
        VectorParams::defaults(),
        VectorParams::defaults(),
        VectorParams::defaults(),
    ]));
    assert!(vector.worker_params(3).is_err());
    assert_unchanged_vector_error(vector.set_worker_params(3, VectorParams::defaults()));
    assert_unchanged_vector_error(vector.set_worker_params_map(3, &BTreeMap::new()));
    assert_eq!(snapshots(&vector), before);
}

#[test]
fn heterogeneous_static_fields_are_preflighted_before_any_commit() {
    let mut vector = SyncVectorEnv::from_envs(
        vec![ProbeEnv::with_lanes(1), ProbeEnv::with_lanes(2)],
        VectorAutoResetMode::NextStep,
    )
    .unwrap();
    let before = snapshots(&vector);
    let mut first = VectorParams::defaults();
    first.gain = 2.0;
    let mut second = first.clone();
    second.lanes = 1;
    let error = vector.set_all_params(&[first.clone(), second]);
    match error {
        Err(GymnasiumError::VectorOperationError {
            failed_worker: Some(1),
            committed_workers,
            disposition: MutationDisposition::Unchanged,
            ..
        }) => assert_eq!(committed_workers, [] as [usize; 0]),
        other => panic!("expected worker 1 static preflight rejection, got {other:?}"),
    }
    assert_eq!(snapshots(&vector), before);

    let matching_first = first;
    let mut matching_second = matching_first.clone();
    matching_second.lanes = 2;
    vector
        .set_all_params(&[matching_first, matching_second])
        .unwrap();
    assert_eq!(vector.worker_params(0).unwrap().gain, 2.0);
    assert_eq!(vector.worker_params(1).unwrap().gain, 2.0);
}

#[test]
fn provider_refusal_and_panic_report_the_committed_prefix_and_poison_reuse() {
    for fault in [Fault::Refuse, Fault::Panic] {
        let mut vector = vector_with_faults(&[Fault::None, Fault::None, fault, Fault::None]);
        let mut params = VectorParams::defaults();
        params.gain = 4.0;
        let error = vector
            .set_all_params(&[
                params.clone(),
                params.clone(),
                params.clone(),
                params.clone(),
            ])
            .unwrap_err();
        match error {
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::SetParams,
                failed_worker: Some(2),
                committed_workers,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            } => assert_eq!(committed_workers, vec![0, 1]),
            other => panic!("expected a provider-unknown prefix error, got {other:?}"),
        }
        assert_eq!(vector.disposition(), MutationDisposition::Poisoned);
        assert_eq!(vector.worker_params(0).unwrap().gain, 4.0);
        assert_eq!(vector.worker_params(1).unwrap().gain, 4.0);
        assert_eq!(vector.worker_params(3).unwrap().gain, 1.0);
        assert_eq!(vector.envs()[0].provider_writes, 1);
        assert_eq!(vector.envs()[1].provider_writes, 1);
        assert_eq!(vector.envs()[3].provider_writes, 0);

        let poisoned = vector
            .set_worker_params(0, VectorParams::defaults())
            .unwrap_err();
        assert!(matches!(
            poisoned,
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::SetParams,
                disposition: MutationDisposition::Poisoned,
                ..
            }
        ));
        let poisoned = vector
            .set_worker_params_map(0, &BTreeMap::new())
            .unwrap_err();
        assert!(matches!(
            poisoned,
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::SetParams,
                disposition: MutationDisposition::Poisoned,
                ..
            }
        ));
        let poisoned = vector.set_all_params_map(&BTreeMap::new()).unwrap_err();
        assert!(matches!(
            poisoned,
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::SetParams,
                disposition: MutationDisposition::Poisoned,
                ..
            }
        ));

        VectorEnv::close(&mut vector).unwrap();
        assert_eq!(vector.disposition(), MutationDisposition::Closed);
        let closed = vector
            .set_worker_params(0, VectorParams::defaults())
            .unwrap_err();
        assert!(matches!(
            closed,
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::SetParams,
                disposition: MutationDisposition::Closed,
                ..
            }
        ));
    }
}

struct PlainEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    state: f32,
}

#[derive(Clone, Copy, Default)]
struct PlainConfig;

impl EnvConfig for PlainConfig {}

impl Env for PlainEnv {
    type DType = f32;
    type TensorLike = Tensor;
    type ActionDType = f32;
    type ActionTensorLike = Tensor;
    type Config = PlainConfig;
    type ActionSpace = BoxSpace<f32>;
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
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1000.0, 1000.0)?,
            state: 0.0,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        self.state += action.as_slice().expect("plain action")[0];
        Ok(StepReturn {
            observation: tensor(self.state),
            reward: self.state,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.state = 0.0;
        Ok(ResetReturn {
            observation: tensor(0.0),
            info: Info::new(),
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::text("plain"))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }
}

#[test]
fn non_parameterized_vectors_keep_the_ordinary_vector_contract() {
    let envs = (0..2)
        .map(|_| PlainEnv::new(PlainConfig).unwrap())
        .collect::<Vec<_>>();
    let mut vector = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::NextStep).unwrap();
    VectorEnv::reset(&mut vector, VectorResetOptions::new()).unwrap();
    let step = VectorEnv::step(
        &mut vector,
        core_env::batch_tensors(&[tensor(0.25), tensor(-0.5)]).unwrap(),
    )
    .unwrap();
    assert_eq!(step.rewards, vec![0.25, -0.5]);
}

#[cfg(not(target_arch = "wasm32"))]
fn async_vector_with_faults(faults: &[Fault]) -> gymnasium_core::AsyncVectorEnv<ProbeEnv> {
    gymnasium_core::AsyncVectorEnv::from_envs(
        faults.iter().copied().map(ProbeEnv::with_fault).collect(),
        VectorAutoResetMode::NextStep,
    )
    .expect("async probe vector construction")
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn async_parameter_map_doors_read_and_retarget_requested_lanes() {
    let mut vector = async_vector_with_faults(&[Fault::None; 3]);
    let defaults = vector.worker_params_map(0).unwrap();
    assert_eq!(defaults.get("gain"), Some(&InfoValue::F64(1.0)));
    assert_eq!(defaults.get("bias"), Some(&InfoValue::F64(0.0)));

    vector
        .set_worker_params_map(
            1,
            &BTreeMap::from([("gain".to_string(), InfoValue::F64(2.5))]),
        )
        .unwrap();
    assert_eq!(
        vector.worker_params_map(1).unwrap().get("gain"),
        Some(&InfoValue::F64(2.5))
    );
    assert_eq!(
        vector.worker_params_map(0).unwrap().get("gain"),
        Some(&InfoValue::F64(1.0))
    );

    vector
        .set_all_params_map(&BTreeMap::from([(
            "bias".to_string(),
            InfoValue::F64(-1.0),
        )]))
        .unwrap();
    for lane in 0..3 {
        assert_eq!(
            vector.worker_params_map(lane).unwrap().get("bias"),
            Some(&InfoValue::F64(-1.0))
        );
    }
    assert_eq!(vector.disposition(), MutationDisposition::Unchanged);
    VectorEnv::close(&mut vector).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn async_parameter_preflight_refusals_leave_every_lane_unchanged() {
    let mut vector = async_vector_with_faults(&[Fault::None; 3]);

    match vector.worker_params_map(3).unwrap_err() {
        GymnasiumError::ValueError(message) => {
            assert_eq!(message, "worker index 3 is out of range for 3 workers");
        }
        other => panic!("expected an out-of-range read error, got {other:?}"),
    }

    let assert_refused = |result: GymnasiumResult<()>, worker: usize| match result.unwrap_err() {
        GymnasiumError::VectorOperationError {
            operation: VectorOperation::SetParams,
            failed_worker,
            committed_workers,
            disposition: MutationDisposition::Unchanged,
            ..
        } => {
            assert_eq!(failed_worker, Some(worker));
            assert_eq!(committed_workers, [] as [usize; 0]);
        }
        other => panic!("expected an unchanged SetParams refusal, got {other:?}"),
    };
    assert_refused(vector.set_worker_params_map(3, &BTreeMap::new()), 3);
    // Static field: rejected by the provider preflight on the requested lane.
    assert_refused(
        vector.set_worker_params_map(
            1,
            &BTreeMap::from([("lanes".to_string(), InfoValue::I64(2))]),
        ),
        1,
    );
    // Out of the declared range: rejected on the first lane before any write.
    assert_refused(
        vector.set_all_params_map(&BTreeMap::from([(
            "gain".to_string(),
            InfoValue::F64(100.0),
        )])),
        0,
    );
    for lane in 0..3 {
        let map = vector.worker_params_map(lane).unwrap();
        assert_eq!(map.get("gain"), Some(&InfoValue::F64(1.0)));
        assert_eq!(map.get("lanes"), Some(&InfoValue::I64(1)));
    }
    assert_eq!(vector.disposition(), MutationDisposition::Unchanged);
    VectorEnv::close(&mut vector).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn async_parameter_doors_refuse_pending_and_closed_vectors() {
    let mut vector = async_vector_with_faults(&[Fault::None; 2]);
    vector.reset_async(VectorResetOptions::new()).unwrap();
    assert!(matches!(
        vector.worker_params_map(0),
        Err(GymnasiumError::AlreadyPendingCall("reset"))
    ));
    assert!(matches!(
        vector.set_worker_params_map(0, &BTreeMap::new()),
        Err(GymnasiumError::AlreadyPendingCall("reset"))
    ));
    assert!(matches!(
        vector.set_all_params_map(&BTreeMap::new()),
        Err(GymnasiumError::AlreadyPendingCall("reset"))
    ));
    vector.reset_wait(None).unwrap();
    vector.worker_params_map(0).unwrap();

    VectorEnv::close(&mut vector).unwrap();
    assert_eq!(vector.disposition(), MutationDisposition::Closed);
    for result in [
        vector.worker_params_map(0).map(|_| ()),
        vector.set_worker_params_map(0, &BTreeMap::new()),
        vector.set_all_params_map(&BTreeMap::new()),
    ] {
        assert!(
            matches!(
                &result,
                Err(GymnasiumError::EnvLifecycleError(message))
                    if message == "call after close began"
            ),
            "{result:?}"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn async_provider_refusal_and_panic_poison_later_parameter_writes() {
    for fault in [Fault::Refuse, Fault::Panic] {
        let mut vector = async_vector_with_faults(&[Fault::None, fault, Fault::None]);
        let error = vector
            .set_all_params_map(&BTreeMap::from([("gain".to_string(), InfoValue::F64(4.0))]))
            .unwrap_err();
        match error {
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::SetParams,
                failed_worker: Some(1),
                committed_workers,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            } => {
                // Like the sync writers: only lanes whose write succeeded are committed.
                assert_eq!(committed_workers, vec![0], "{fault:?}");
            }
            other => panic!("expected a provider-unknown SetParams error, got {other:?}"),
        }
        assert_eq!(vector.disposition(), MutationDisposition::Poisoned);
        assert_eq!(
            vector.worker_params_map(0).unwrap().get("gain"),
            Some(&InfoValue::F64(4.0))
        );
        assert_eq!(
            vector.worker_params_map(2).unwrap().get("gain"),
            Some(&InfoValue::F64(1.0))
        );

        match vector
            .set_worker_params_map(2, &BTreeMap::new())
            .unwrap_err()
        {
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::SetParams,
                failed_worker: None,
                disposition: MutationDisposition::Poisoned,
                source,
                ..
            } => assert!(
                source
                    .to_string()
                    .contains("parameter write requires a healthy vector environment"),
                "{source}"
            ),
            other => panic!("expected a poisoned SetParams refusal, got {other:?}"),
        }
        VectorEnv::close(&mut vector).unwrap();
    }
}
