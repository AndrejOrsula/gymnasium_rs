//! Conformance of the parameter contract, exercised through a real [`Env`] double.
//!
//! The suite deliberately contains a *misbehaving* environment alongside a well-behaved one. A
//! checker that only ever sees correct implementations proves nothing, so every rule the pass
//! enforces is paired with a double that breaks exactly that rule.

#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;

use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    CheckOptions, CheckReport, Env, EnvConfig, EnvParams, GymnasiumError, GymnasiumResult, Info,
    InfoValue, ParamField, ParamKind, ParamMutability, ParamSchema, ParameterizedEnv, RenderOutput,
    ResetOptions, ResetReturn, Scale, StepReturn, SyncVectorEnv, VectorAutoResetMode, WrappedEnv,
    env as core_env,
};
use ndarray::{Array, IxDyn};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

type ArrayF32 = Array<f32, IxDyn>;

fn array(data: Vec<f32>) -> ArrayF32 {
    Array::from_shape_vec(IxDyn(&[data.len()]), data).expect("valid test array")
}

/// A falling point mass: `gravity` accelerates it, `spawn_height` seeds it, `lanes` is structural.
#[derive(Clone, Debug, PartialEq)]
struct DropParams {
    gravity: f64,
    spawn_height: f64,
    lanes: i64,
}

const FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, 9.8, (0.1, 100.0))
        .with_aliases(&["g"])
        .with_default_range(5.0, 15.0)
        .with_scale(Scale::Log),
    ParamField::new("spawn_height", ParamKind::F64, 1.0, (0.0, 10.0)),
    ParamField::new("lanes", ParamKind::I64, 1.0, (1.0, 8.0))
        .with_mutability(ParamMutability::Static),
];

const SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

impl EnvParams for DropParams {
    fn schema() -> ParamSchema {
        SCHEMA
    }

    fn defaults() -> Self {
        Self {
            gravity: 9.8,
            spawn_height: 1.0,
            lanes: 1,
        }
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.gravity, self.spawn_height, self.lanes as f64]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        // A gravity of exactly 42 stands in for a parameter type whose rebuild panics.
        assert!(values[0] != 42.0, "params rebuild panic injection");
        Ok(Self {
            gravity: values[0],
            spawn_height: values[1],
            lanes: values[2] as i64,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct DropConfig;

impl EnvConfig for DropConfig {}

struct DropEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    params: DropParams,
    height: f64,
    /// Hidden state that a conforming `set_params` must never touch.
    drift: f64,
    /// Set by the misbehaving variant to break exactly one rule at a time.
    fault: Fault,
    rng: StdRng,
    use_rng: bool,
    reshaped_observation: bool,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Fault {
    #[default]
    None,
    /// Accepts writes to a `Static` field.
    AcceptsStaticWrites,
    /// Clamps out-of-domain values instead of rejecting them.
    ClampsDomain,
    /// Advances hidden state on every parameter write, standing in for a `set_params` that
    /// consumes a draw from the environment's random number generator.
    DisturbsRngOnWrite,
    ConsumesRngOnWrite,
    ConsumesRngOnChange,
    RefusesPerturbation,
    ChangesObservationShape,
    RefusesWrite,
    PanicsOnWrite,
    /// Refuses every reset as `Unchanged` after its preflight passed.
    RefusesReset,
    /// Fails `close`.
    FailsClose,
    /// Fails every `step` without a disposition.
    FailsStep,
}

impl DropEnv {
    fn with_fault(fault: Fault) -> Self {
        let mut env = Self::new(DropConfig).unwrap();
        env.fault = fault;
        env
    }
}

impl Env for DropEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = DropConfig;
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
            params: DropParams::defaults(),
            height: 0.0,
            drift: 0.0,
            fault: Fault::None,
            rng: StdRng::seed_from_u64(0),
            use_rng: false,
            reshaped_observation: false,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        if self.fault == Fault::FailsStep {
            return Err(GymnasiumError::ValueError("step failed".to_string()));
        }
        self.height -= self.params.gravity * 0.01;
        Ok(StepReturn {
            observation: array(vec![self.height as f32]),
            reward: 0.0,
            terminated: self.height <= 0.0,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_with(ResetOptions::new())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        use gymnasium_core::ParamWritePolicy;

        if self.fault == Fault::RefusesReset {
            return Err(GymnasiumError::EnvironmentOperationError {
                operation: gymnasium_core::EnvironmentOperation::Reset,
                disposition: gymnasium_core::MutationDisposition::Unchanged,
                source: Box::new(GymnasiumError::ValueError("reset refused".to_string())),
            });
        }
        let request = options.native_scalar_reset()?;
        if let Some(map) = request.params {
            let mut params = self.params.clone();
            params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
            self.params = params;
        }

        // A deterministic stand-in for a reset draw: the seed perturbs the spawn height, so a
        // parameter write that consumed randomness or moved state would show up as a different
        // observation for the same seed.
        let jitter = if self.use_rng {
            if let Some(seed) = request.seed {
                self.rng = StdRng::seed_from_u64(seed);
            }
            f64::from(self.rng.random::<f32>()) * 0.01
        } else {
            f64::from((request.seed.unwrap_or(0) % 7) as u32) * 0.01
        };
        self.height = request
            .initial_state
            .as_ref()
            .and_then(|state| state.first().copied())
            .unwrap_or(self.params.spawn_height + jitter + self.drift);

        let mut info = Info::new();
        let non_default = self.params.to_non_default_map();
        if !non_default.is_empty() {
            info.insert("params", InfoValue::Map(non_default));
        }
        if let Some(tag) = request.tag {
            info.insert("tag", InfoValue::String(tag.to_string()));
        }

        let observation = array(vec![self.height as f32]);
        let observation = if self.reshaped_observation {
            observation.into_shape_with_order(IxDyn(&[1, 1])).unwrap()
        } else {
            observation
        };
        Ok(ResetReturn { observation, info })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::text("drop"))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        if self.fault == Fault::FailsClose {
            return Err(GymnasiumError::EnvLifecycleError(
                "close failed".to_string(),
            ));
        }
        Ok(())
    }
}

impl ParameterizedEnv for DropEnv {
    type Params = DropParams;

    fn params(&self) -> &Self::Params {
        &self.params
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        if self.fault == Fault::ConsumesRngOnChange && params != self.params {
            let _ = self.rng.random::<f32>();
        }
        if self.fault == Fault::RefusesPerturbation && params.gravity == 4.0 {
            self.params = params;
            return Err(GymnasiumError::ValueError(
                "injected perturbation failure".into(),
            ));
        }
        if self.fault == Fault::RefusesWrite {
            self.params.gravity = 7.0;
            return Err(GymnasiumError::ValueError(
                "provider refused after mutation".to_string(),
            ));
        }
        assert!(self.fault != Fault::PanicsOnWrite, "provider panicked");
        let mut params = params;
        match self.fault {
            Fault::ClampsDomain => {
                params.gravity = params.gravity.clamp(0.1, 100.0);
            }
            Fault::DisturbsRngOnWrite => self.drift += 0.25,
            Fault::ConsumesRngOnWrite => {
                let _ = self.rng.random::<f32>();
            }
            Fault::ChangesObservationShape => self.reshaped_observation = true,
            _ => {}
        }
        DropParams::schema().check_values(&params.to_values())?;
        params.validate()?;
        self.params = params;
        Ok(())
    }

    fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        use gymnasium_core::ParamWritePolicy;

        let mut params = self.params.clone();
        // The faulty variant permits static writes; the correct one demands dynamic-only.
        params.apply_map(
            map,
            if self.fault == Fault::AcceptsStaticWrites {
                ParamWritePolicy::AllowStatic
            } else {
                ParamWritePolicy::DynamicOnly
            },
        )?;
        self.set_params(params)
    }
}

fn has(report: &CheckReport, check: &str) -> bool {
    report.issues().iter().any(|issue| issue.check == check)
}

#[test]
fn a_conforming_environment_passes_every_parameter_check() {
    let mut env = DropEnv::new(DropConfig).expect("valid parameterized test environment");
    let report = core_env::check_parameterized_env(&mut env, CheckOptions::warning())
        .expect("conforming environment passes the parameter checker");
    assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());

    let mut perturbed = DropParams::defaults();
    perturbed.gravity = 3.0;
    let report = core_env::check_params_reset_stability(
        &mut env,
        CheckOptions::warning().with_seed(5),
        perturbed,
    )
    .unwrap();
    assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
}

#[test]
fn strict_mode_turns_issues_into_an_error() {
    let mut env = DropEnv::with_fault(Fault::AcceptsStaticWrites);
    let result = core_env::check_parameterized_env(&mut env, CheckOptions::strict());
    assert!(
        result.is_err(),
        "strict mode must reject a static-write fault; got {result:?}"
    );
}

#[test]
fn accepting_a_static_write_is_reported() {
    let mut env = DropEnv::with_fault(Fault::AcceptsStaticWrites);
    let report = core_env::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
    assert!(has(&report, "params_static_write"), "{:?}", report.issues());
}

#[test]
fn clamping_instead_of_rejecting_is_reported() {
    let mut env = DropEnv::with_fault(Fault::ClampsDomain);
    let invalid = DropParams {
        gravity: 101.0,
        ..DropParams::defaults()
    };
    let report = core_env::check_parameterized_env_with_probes(
        &mut env,
        CheckOptions::warning(),
        &[invalid],
    )
    .unwrap();
    assert!(has(&report, "params_domain"), "{:?}", report.issues());
}

#[test]
fn a_parameter_write_that_disturbs_the_reset_stream_is_reported() {
    let mut env = DropEnv::with_fault(Fault::DisturbsRngOnWrite);
    let report = core_env::check_params_reset_stability(
        &mut env,
        CheckOptions::warning().with_seed(3),
        DropParams::defaults(),
    )
    .unwrap();
    assert!(
        has(&report, "params_reset_stability"),
        "the identity write advanced hidden state and must be caught: {:?}",
        report.issues()
    );
}

#[test]
fn reset_checker_detects_consumption_of_a_reseeded_rng() {
    for fault in [Fault::ConsumesRngOnWrite, Fault::ConsumesRngOnChange] {
        let mut env = DropEnv::with_fault(fault);
        env.use_rng = true;
        let perturbation = DropParams {
            gravity: 4.0,
            ..DropParams::defaults()
        };
        let report = core_env::check_params_reset_stability(
            &mut env,
            CheckOptions::warning().with_seed(11),
            perturbation.clone(),
        )
        .unwrap();
        assert!(
            has(&report, "params_reset_stability"),
            "a reseed must not hide setter RNG consumption: {:?}",
            report.issues()
        );
        assert!(matches!(
            core_env::check_params_reset_stability(
                &mut env,
                CheckOptions::strict().with_seed(11),
                perturbation
            ),
            Err(GymnasiumError::EnvCheckError(_))
        ));
    }
}

#[test]
fn reset_checker_accepts_unchanged_rng_continuations() {
    let mut env = DropEnv::new(DropConfig).expect("valid RNG continuation test environment");
    env.use_rng = true;
    let report = core_env::check_params_reset_stability(
        &mut env,
        CheckOptions::strict().with_seed(11),
        DropParams {
            gravity: 4.0,
            ..DropParams::defaults()
        },
    )
    .unwrap();
    assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    assert_eq!(env.params, DropParams::defaults());
}

#[test]
fn reset_checker_restores_parameters_after_a_mutating_probe_failure() {
    let mut env = DropEnv::with_fault(Fault::RefusesPerturbation);
    let error = core_env::check_params_reset_stability(
        &mut env,
        CheckOptions::warning(),
        DropParams {
            gravity: 4.0,
            ..DropParams::defaults()
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("injected perturbation failure"));
    assert_eq!(env.params, DropParams::defaults());
}

#[test]
fn reset_checker_preserves_primary_and_restoration_failures() {
    let mut env = DropEnv::with_fault(Fault::RefusesWrite);
    let error = core_env::check_params_reset_stability(
        &mut env,
        CheckOptions::warning(),
        DropParams {
            gravity: 4.0,
            ..DropParams::defaults()
        },
    )
    .unwrap_err();
    match error {
        GymnasiumError::PrimaryAndCleanupError { primary, cleanup } => {
            assert!(
                primary
                    .to_string()
                    .contains("provider refused after mutation")
            );
            assert!(
                cleanup
                    .to_string()
                    .contains("provider refused after mutation")
            );
        }
        error => panic!("both failures must survive: {error}"),
    }
    assert_eq!(env.params.gravity, 7.0);
}

#[test]
fn reset_checker_detects_shape_changes_with_identical_exported_values() {
    let mut env = DropEnv::with_fault(Fault::ChangesObservationShape);
    let report = core_env::check_params_reset_stability(
        &mut env,
        CheckOptions::warning(),
        DropParams::defaults(),
    )
    .unwrap();
    assert!(has(&report, "params_reset_stability"));
    assert_eq!(env.reset().unwrap().observation.shape(), &[1, 1]);
}

#[test]
fn reset_checker_refuses_invalid_perturbations_before_touching_state_or_rng() {
    let mut env = DropEnv::new(DropConfig).unwrap();
    env.use_rng = true;
    env.height = 123.0;
    let error = core_env::check_params_reset_stability(
        &mut env,
        CheckOptions::warning(),
        DropParams {
            gravity: f64::NAN,
            ..DropParams::defaults()
        },
    )
    .unwrap_err();
    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert_eq!(env.height, 123.0);
    assert_eq!(env.params, DropParams::defaults());
    let mut control = DropEnv::new(DropConfig).unwrap();
    control.use_rng = true;
    assert_eq!(
        env.reset().unwrap().observation,
        control.reset().unwrap().observation
    );
}

#[test]
fn parameters_are_sticky_across_resets() {
    let mut env = DropEnv::new(DropConfig).unwrap();
    env.set_params_map(&BTreeMap::from([(
        "spawn_height".to_string(),
        InfoValue::F64(4.0),
    )]))
    .unwrap();

    for _ in 0..3 {
        let reset = env.reset_with(ResetOptions::new().with_seed(0)).unwrap();
        assert_eq!(reset.observation.as_slice().unwrap(), &[4.0]);
        assert_eq!(env.params().spawn_height, 4.0);
    }
}

#[test]
fn reset_options_apply_parameters_pin_state_and_echo_the_tag() {
    let mut env = DropEnv::new(DropConfig).unwrap();
    let options = ResetOptions::new().with_seed(1).with_info(BTreeMap::from([
        (
            "params".to_string(),
            InfoValue::Map(BTreeMap::from([("g".to_string(), InfoValue::F64(3.5))])),
        ),
        (
            "initial_state".to_string(),
            InfoValue::List(vec![InfoValue::F64(7.5)]),
        ),
        ("tag".to_string(), InfoValue::String("level-42".to_string())),
    ]));

    let reset = env.reset_with(options).unwrap();
    assert_eq!(reset.observation.as_slice().unwrap(), &[7.5]);
    assert_eq!(env.params().gravity, 3.5);
    assert_eq!(
        reset.info.get("tag"),
        Some(&InfoValue::String("level-42".to_string()))
    );

    // Provenance is emitted only for what actually differs from the defaults.
    let Some(InfoValue::Map(params)) = reset.info.get("params") else {
        panic!("expected a params provenance map, got {:?}", reset.info);
    };
    assert_eq!(params.keys().collect::<Vec<_>>(), vec!["gravity"]);
}

#[test]
fn a_default_reset_emits_no_parameter_provenance() {
    let mut env = DropEnv::new(DropConfig).unwrap();
    let reset = env.reset_with(ResetOptions::new().with_seed(2)).unwrap();
    assert!(
        reset.info.is_empty(),
        "a default environment must record what it always recorded: {:?}",
        reset.info
    );
}

#[test]
fn only_the_retargeted_lane_changes() {
    let envs = (0..4)
        .map(|_| DropEnv::new(DropConfig).unwrap())
        .collect::<Vec<_>>();
    let mut vector = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::NextStep).unwrap();

    let mut retargeted = DropParams::defaults();
    retargeted.gravity = 2.5;
    vector.set_worker_params(2, retargeted).unwrap();

    for lane in 0..4 {
        let expected = if lane == 2 { 2.5 } else { 9.8 };
        assert_eq!(vector.worker_params(lane).unwrap().gravity, expected);
    }
}

#[test]
fn a_rejected_lane_leaves_every_lane_unchanged() {
    let envs = (0..3)
        .map(|_| DropEnv::new(DropConfig).unwrap())
        .collect::<Vec<_>>();
    let mut vector = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::NextStep).unwrap();

    let mut good = DropParams::defaults();
    good.gravity = 4.0;
    let mut bad = DropParams::defaults();
    bad.gravity = 500.0;

    let error = vector
        .set_all_params(&[good.clone(), good, bad])
        .unwrap_err();
    assert!(
        matches!(
            error,
            GymnasiumError::VectorOperationError {
                failed_worker: Some(2),
                ..
            }
        ),
        "{error:?}"
    );
    for lane in 0..3 {
        assert_eq!(
            vector.worker_params(lane).unwrap().gravity,
            9.8,
            "lane {lane} must be untouched after a rejected batch"
        );
    }
}

#[test]
fn out_of_range_lane_indices_are_rejected() {
    let envs = vec![DropEnv::new(DropConfig).unwrap()];
    let mut vector = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::NextStep).unwrap();
    assert!(vector.worker_params(1).is_err());
    assert!(vector.set_worker_params(1, DropParams::defaults()).is_err());
    assert!(vector.set_all_params(&[]).is_err());
}

#[test]
fn parameters_reach_through_wrapper_and_checker_stacks() {
    use gymnasium_core::{CheckedEnv, EnvExt};

    let mut checked: CheckedEnv<DropEnv> = DropEnv::new(DropConfig).unwrap().checked();
    checked
        .set_params_map(&BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(5.0),
        )]))
        .unwrap();
    assert_eq!(checked.params().gravity, 5.0);

    let mut wrapped = WrappedEnv::new(DropEnv::new(DropConfig).unwrap());
    wrapped
        .set_params_map(&BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(6.0),
        )]))
        .unwrap();
    assert_eq!(wrapped.params().gravity, 6.0);
}

/// A domain randomization that installed nothing passes an inner `Unchanged` reset refusal
/// through and stays usable, and a failed close stays an error when retried.
#[test]
fn domain_randomization_keeps_unchanged_reset_refusals_and_failed_closes_truthful() {
    use gymnasium_core::{DomainRandomization, MutationDisposition, ParamSampler};

    let mut refusing = DomainRandomization::new(
        DropEnv::with_fault(Fault::RefusesReset),
        ParamSampler::new(),
    );
    for _ in 0..2 {
        let Err(error) = refusing.reset() else {
            panic!("the refusing environment reset");
        };
        match error {
            GymnasiumError::EnvironmentOperationError {
                disposition,
                source,
                ..
            } => {
                assert_eq!(disposition, MutationDisposition::Unchanged);
                assert!(source.to_string().contains("reset refused"), "{source}");
            }
            other => panic!("expected the inner refusal, got {other}"),
        }
        assert_eq!(refusing.disposition(), MutationDisposition::Unchanged);
    }

    let mut failing =
        DomainRandomization::new(DropEnv::with_fault(Fault::FailsClose), ParamSampler::new());
    failing.reset().unwrap();
    assert!(failing.close().is_err());
    assert!(
        failing.close().is_err(),
        "a retried failed close must not report success"
    );
}

/// A provider failure leaves a domain randomization unusable until a reset, as for `WrappedEnv`:
/// the reset recovers it, and only a close makes the refusal permanent.
#[test]
fn domain_randomization_recovers_from_a_provider_failure_with_a_reset() {
    use gymnasium_core::{
        DomainRandomization, EnvironmentOperation, MutationDisposition, ParamSampler,
    };

    let mut env =
        DomainRandomization::new(DropEnv::with_fault(Fault::FailsStep), ParamSampler::new());
    env.reset().unwrap();
    assert!(env.step(array(vec![0.0])).is_err());
    assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
    match env.render().unwrap_err() {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Render,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        } => {}
        other => panic!("expected a refused render, got {other}"),
    }

    env.preflight_reset_with(&ResetOptions::new())
        .expect("a reset is the recovery path");
    env.reset().expect("a reset recovers the wrapper");
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
    env.render().expect("the recovered wrapper renders");

    env.close().unwrap();
    assert!(env.reset().is_err(), "a closed wrapper refuses reset");
}

/// A panic while a wrapper stages a parameter map or text is contained: the caller gets a typed
/// `SetParams` error, the parameters are untouched, and the environment stays usable.
#[test]
fn a_panic_while_staging_a_parameter_write_is_contained() {
    use gymnasium_core::{EnvironmentOperation, MutationDisposition};

    let mut wrapped = WrappedEnv::new(DropEnv::new(DropConfig).unwrap());
    wrapped.reset().unwrap();
    for result in [
        wrapped.set_params_map(&BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(42.0),
        )])),
        wrapped.set_params_text("gravity=42"),
    ] {
        match result.unwrap_err() {
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::SetParams,
                disposition: MutationDisposition::Unchanged,
                source,
            } => assert!(source.to_string().contains("panic"), "{source}"),
            other => panic!("expected a contained SetParams refusal, got {other}"),
        }
    }
    assert_eq!(wrapped.params().gravity, 9.8);
    wrapped
        .set_params_text("gravity=5")
        .expect("the environment stays writable");
    assert_eq!(wrapped.params().gravity, 5.0);
}

#[test]
fn later_static_rejection_preserves_all_workers() {
    let mut second = DropEnv::new(DropConfig).unwrap();
    second.params.lanes = 2;
    let mut vector = SyncVectorEnv::from_envs(
        vec![DropEnv::new(DropConfig).unwrap(), second],
        VectorAutoResetMode::NextStep,
    )
    .unwrap();
    let mut first = DropParams::defaults();
    first.gravity = 4.0;
    assert!(
        vector
            .set_all_params(&[first.clone(), first.clone()])
            .is_err()
    );
    assert_eq!(vector.worker_params(0).unwrap().gravity, 9.8);
    let mut second = first.clone();
    second.lanes = 2;
    vector.set_all_params(&[first, second]).unwrap();
    assert_eq!(vector.worker_params(0).unwrap().gravity, 4.0);
    assert_eq!(vector.worker_params(1).unwrap().lanes, 2);
}

#[test]
fn provider_parameter_failure_reports_progress_and_blocks_reuse() {
    use gymnasium_core::{MutationDisposition, VectorOperation};
    for fault in [Fault::RefusesWrite, Fault::PanicsOnWrite] {
        let mut vector = SyncVectorEnv::from_envs(
            vec![
                DropEnv::new(DropConfig).unwrap(),
                DropEnv::with_fault(fault),
            ],
            VectorAutoResetMode::NextStep,
        )
        .unwrap();
        let mut params = DropParams::defaults();
        params.gravity = 4.0;
        let error = vector
            .set_all_params(&[params.clone(), params.clone()])
            .unwrap_err();
        let GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            ..
        } = error
        else {
            panic!("unclassified error: {error:?}")
        };
        assert_eq!(operation, VectorOperation::SetParams);
        assert_eq!(failed_worker, Some(1));
        assert_eq!(committed_workers, vec![0]);
        assert_eq!(disposition, MutationDisposition::ProviderUnknown);
        assert_eq!(vector.worker_params(0).unwrap().gravity, 4.0);
        assert_eq!(vector.disposition(), MutationDisposition::Poisoned);
        assert!(matches!(
            vector.set_worker_params(0, params),
            Err(GymnasiumError::VectorOperationError {
                disposition: MutationDisposition::Poisoned,
                ..
            })
        ));
    }
}

#[test]
fn scalar_typed_map_text_and_erased_parameter_doors_agree() {
    let mut typed = DropEnv::new(DropConfig).unwrap();
    let mut target = DropParams::defaults();
    target.gravity = 4.0;
    target.spawn_height = 2.0;
    typed.set_params(target.clone()).unwrap();
    assert_eq!(typed.params(), &target);

    typed
        .set_params_map(&BTreeMap::from([("g".to_string(), InfoValue::F64(5.0))]))
        .unwrap();
    assert_eq!(typed.params().gravity, 5.0);
    typed.set_params_text("spawn_height=3.0").unwrap();
    assert_eq!(typed.params().spawn_height, 3.0);

    let mut erased: Box<dyn ParameterizedEnv<Params = DropParams>> =
        Box::new(DropEnv::new(DropConfig).unwrap());
    erased.set_params(target).unwrap();
    erased
        .set_params_map(&BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(5.0),
        )]))
        .unwrap();
    erased.set_params_text("spawn_height=3.0").unwrap();
    assert_eq!(erased.params().gravity, 5.0);
    assert_eq!(erased.params().spawn_height, 3.0);

    let before = erased.params().clone();
    assert!(
        erased
            .set_params_map(&BTreeMap::from([("lanes".to_string(), InfoValue::I64(2),)]))
            .is_err()
    );
    assert_eq!(erased.params(), &before);
    assert!(erased.set_params_text("lanes=2").is_err());
    assert_eq!(erased.params(), &before);
}
