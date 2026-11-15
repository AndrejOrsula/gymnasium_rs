//! Regression tests for parameter validation and mutation checks.
#![cfg(feature = "ndarray")]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::slice;

use gymnasium_core::space::{BoxBounds, BoxSpace, SpaceSemantics};
use gymnasium_core::{
    CheckOptions, Env, EnvConfig, EnvParams, GymnasiumError, GymnasiumResult, Info, InfoValue,
    ParamField, ParamKind, ParamMutability, ParamSchema, ParameterizedEnv, ResetReturn, Space,
    StepReturn,
};

#[derive(Clone, Debug)]
struct ProbeParams<const WIDE: bool>(Vec<f64>);

impl<const WIDE: bool> EnvParams for ProbeParams<WIDE> {
    fn schema() -> ParamSchema {
        const WIDE_FIELDS: &[ParamField] = &[
            ParamField::new("value", ParamKind::F64, 1.0e30, (0.0, 1.0e30)),
            ParamField::new("flag", ParamKind::Bool, 0.0, (0.0, 1.0))
                .with_mutability(ParamMutability::Static),
        ];
        const SMALL_FIELDS: &[ParamField] = &[
            ParamField::new("value", ParamKind::F64, 5.0, (0.0, 10.0)),
            ParamField::new("flag", ParamKind::Bool, 0.0, (0.0, 1.0))
                .with_mutability(ParamMutability::Static),
        ];
        ParamSchema::new(if WIDE { WIDE_FIELDS } else { SMALL_FIELDS })
    }

    fn defaults() -> Self {
        Self(Self::schema().default_values())
    }
    fn to_values(&self) -> Vec<f64> {
        self.0.clone()
    }
    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        // This is an explicitly permitted implementation of EnvParams: its
        // constructor may rely on schema admission having already happened.
        assert!(
            Self::schema().check_values(values).is_ok(),
            "from_values precondition violated"
        );
        Ok(Self(values.to_vec()))
    }
    fn validate(&self) -> GymnasiumResult<()> {
        if self.0[0] == 7.0 && self.0[1] == 0.0 {
            return Err(GymnasiumError::ValueError(
                "value 7 requires flag=true".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Fault {
    #[default]
    None,
    ClampTyped,
    AcceptInvalidMap,
    AcceptInvalidText,
    MutateRejectedMap,
    RefuseRestoration,
    IgnoreRestoration,
    ChangeFps,
    ChangeSharedSpace,
    TransientSharedSpace,
}

#[derive(Clone, Copy)]
struct Config;
impl EnvConfig for Config {}
type Tensor = ndarray::Array<f32, ndarray::IxDyn>;

#[derive(Clone)]
struct SharedSpace(Rc<Cell<f32>>);
impl Space<f32, Tensor> for SharedSpace {
    fn shape(&self) -> &[usize] {
        &[1]
    }
    fn contains(&self, tensor: &Tensor) -> bool {
        BoxSpace::new_identical_bounds(vec![1], -1.0, self.0.get())
            .unwrap()
            .contains(tensor)
    }
    fn semantics(&self) -> SpaceSemantics<f32> {
        SpaceSemantics::Box {
            shape: vec![1],
            bounds: BoxBounds::Identical((-1.0, self.0.get())),
        }
    }
    fn matches_semantics(&self, other: &SpaceSemantics<f32>) -> bool {
        self.semantics() == *other
    }
}

struct ProbeEnv<const WIDE: bool> {
    params: ProbeParams<WIDE>,
    space: SharedSpace,
    fault: Fault,
    writes: usize,
    maps: usize,
    texts: usize,
    fps: u32,
    refuse_restoration: bool,
}

impl<const WIDE: bool> Env for ProbeEnv<WIDE> {
    type DType = f32;
    type TensorLike = Tensor;
    type ActionDType = f32;
    type ActionTensorLike = Tensor;
    type Config = Config;
    type ActionSpace = SharedSpace;
    type ObservationSpace = SharedSpace;
    type RewardType = f32;
    type InfoType = Info;
    fn action_space(&self) -> &Self::ActionSpace {
        &self.space
    }
    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.space
    }
    fn new(_: Config) -> GymnasiumResult<Self> {
        Ok(Self {
            params: ProbeParams::defaults(),
            space: SharedSpace(Rc::new(Cell::new(1.0))),
            fault: Fault::None,
            writes: 0,
            maps: 0,
            texts: 0,
            fps: 60,
            refuse_restoration: false,
        })
    }
    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        Ok(ResetReturn {
            observation: Tensor::zeros(ndarray::IxDyn(&[1])),
            info: Info::new(),
        })
    }
    fn step(&mut self, _: Tensor) -> GymnasiumResult<StepReturn<Self>> {
        Ok(StepReturn {
            observation: Tensor::zeros(ndarray::IxDyn(&[1])),
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }
    fn render_fps(&self) -> Option<u32> {
        Some(self.fps)
    }
}

impl<const WIDE: bool> ParameterizedEnv for ProbeEnv<WIDE> {
    type Params = ProbeParams<WIDE>;
    fn params(&self) -> &Self::Params {
        &self.params
    }
    fn set_params(&mut self, mut params: Self::Params) -> GymnasiumResult<()> {
        self.writes += 1;
        if self.refuse_restoration {
            if self.fault == Fault::IgnoreRestoration {
                return Ok(());
            }
            return Err(GymnasiumError::ValueError(
                "injected restoration failure".into(),
            ));
        }
        if self.fault == Fault::ClampTyped {
            let domain = Self::Params::schema().fields()[0].domain;
            params.0[0] = params.0[0].clamp(domain.0, domain.1);
        }
        self.validate_params(&params)?;
        self.params = params;
        if self.fault == Fault::ChangeFps {
            self.fps += 1;
        }
        if self.fault == Fault::ChangeSharedSpace {
            self.space.0.set(2.0);
        }
        Ok(())
    }
    fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        use gymnasium_core::ParamWritePolicy;

        self.maps += 1;
        if self.fault == Fault::TransientSharedSpace {
            self.space.0.set(if self.maps == 1 { 2.0 } else { 1.0 });
        }
        let mut params = self.params.clone();
        match params.apply_map(map, ParamWritePolicy::DynamicOnly) {
            Ok(()) => self.set_params(params),
            Err(error) => {
                if self.fault == Fault::AcceptInvalidMap {
                    return Ok(());
                }
                if matches!(
                    self.fault,
                    Fault::MutateRejectedMap | Fault::RefuseRestoration | Fault::IgnoreRestoration
                ) {
                    self.params.0[0] = 0.0;
                    self.refuse_restoration = self.fault != Fault::MutateRejectedMap;
                }
                Err(error)
            }
        }
    }
    fn set_params_text(&mut self, text: &str) -> GymnasiumResult<()> {
        self.texts += 1;
        if self.fault == Fault::AcceptInvalidText {
            return Ok(());
        }
        let mut params = self.params.clone();
        params.apply_text(text, true)?;
        self.set_params(params)
    }
}

#[test]
fn automatic_checker_does_not_fabricate_invalid_typed_parameters() {
    let mut env = ProbeEnv::<false>::new(Config).unwrap();
    let report = gymnasium_core::check_parameterized_env(&mut env, CheckOptions::strict())
        .expect("checker must obey from_values admission");
    assert!(report.is_ok());
    assert_eq!(
        env.params.to_values(),
        ProbeParams::<false>::defaults().to_values()
    );
}

#[test]
fn automatic_checker_never_calls_a_rounded_boundary_outside_the_domain() {
    let mut env = ProbeEnv::<true>::new(Config).unwrap();
    let report =
        gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
    assert!(
        report.is_ok(),
        "a conforming large-domain provider was rejected: {:?}",
        report.issues()
    );
}

#[test]
fn malformed_current_parameter_width_is_reported_before_any_write() {
    for values in [vec![], vec![5.0], vec![5.0, 0.0, 7.0]] {
        let mut env = ProbeEnv::<false>::new(Config).unwrap();
        env.params = ProbeParams(values.clone());
        let report = gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning())
            .expect("checker should report malformed parameter width");
        assert!(report.has_issues());
        assert_eq!((env.writes, env.maps, env.texts), (0, 0, 0));
        assert_eq!(env.params.to_values(), values);
    }
}

#[test]
fn parameter_checker_reports_render_rate_mutation() {
    let mut env = ProbeEnv::<true>::new(Config).unwrap();
    env.fault = Fault::ChangeFps;
    let report =
        gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
    assert!(
        report
            .issues()
            .iter()
            .any(|issue| issue.check == "params_render_fps_stability")
    );
}

#[test]
fn automatic_checker_exercises_both_invalid_codec_doors_including_bool() {
    for fault in [Fault::AcceptInvalidMap, Fault::AcceptInvalidText] {
        let mut env = ProbeEnv::<false>::new(Config).unwrap();
        env.fault = fault;
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        let messages: Vec<_> = report
            .issues()
            .iter()
            .filter(|issue| issue.check == "params_domain")
            .map(|issue| issue.message.as_str())
            .collect();
        assert!(
            messages.iter().any(|message| message.contains("`value`")),
            "{messages:?}"
        );
        assert!(
            messages.iter().any(|message| message.contains("`flag`")),
            "{messages:?}"
        );
        assert!(
            report
                .issues()
                .iter()
                .any(|issue| issue.check == "params_static_write")
        );
        assert_eq!(
            env.params.to_values(),
            ProbeParams::<false>::defaults().to_values()
        );
        assert!(gymnasium_core::check_parameterized_env(&mut env, CheckOptions::strict()).is_err());
    }
}

#[test]
fn rejected_codec_mutation_is_restored_before_later_probes() {
    let mut env = ProbeEnv::<false>::new(Config).unwrap();
    env.fault = Fault::MutateRejectedMap;
    let report =
        gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
    assert!(
        report
            .issues()
            .iter()
            .any(|issue| issue.check == "params_rejection")
    );
    assert!(
        !report
            .issues()
            .iter()
            .any(|issue| issue.check == "params_restore")
    );
    assert_eq!(
        env.params.to_values(),
        ProbeParams::<false>::defaults().to_values()
    );
    assert_eq!((env.maps, env.texts), (3, 3));
    assert_eq!(
        env.writes, 4,
        "identity plus one restoration per failed map probe"
    );
}

#[test]
fn failed_restoration_preserves_both_diagnostics_and_stops_later_probes() {
    for fault in [Fault::RefuseRestoration, Fault::IgnoreRestoration] {
        let mut env = ProbeEnv::<false>::new(Config).unwrap();
        env.fault = fault;
        let report = gymnasium_core::check_parameterized_env_with_probes(
            &mut env,
            CheckOptions::warning(),
            &[ProbeParams(vec![11.0, 0.0])],
        )
        .unwrap();
        assert!(
            report
                .issues()
                .iter()
                .any(|issue| issue.check == "params_rejection"
                    && issue.message.contains("outside its domain"))
        );
        assert!(report.issues().iter().any(|issue| {
            issue.check == "params_restore"
                && issue
                    .message
                    .contains(if fault == Fault::RefuseRestoration {
                        "injected restoration failure"
                    } else {
                        "without restoring"
                    })
        }));
        assert_eq!((env.writes, env.maps, env.texts), (2, 1, 0));
        assert_eq!(
            env.params.0[0], 0.0,
            "failed restoration must not be reported as success"
        );
    }
}

#[test]
fn explicit_typed_candidates_detect_clamping_and_preserve_construction_invariants() {
    let invalid = ProbeParams(vec![11.0, 0.0]);
    let mut conforming = ProbeEnv::<false>::new(Config).unwrap();
    let report = gymnasium_core::check_parameterized_env_with_probes(
        &mut conforming,
        CheckOptions::strict(),
        &[
            invalid.clone(),
            ProbeParams(vec![5.0, 1.0]),
            ProbeParams(vec![7.0, 0.0]),
        ],
    )
    .unwrap();
    assert!(report.is_ok());
    assert_eq!(conforming.params.0, vec![5.0, 0.0]);

    let mut faulty = ProbeEnv::<false>::new(Config).unwrap();
    faulty.fault = Fault::ClampTyped;
    let report = gymnasium_core::check_parameterized_env_with_probes(
        &mut faulty,
        CheckOptions::warning(),
        slice::from_ref(&invalid),
    )
    .unwrap();
    assert!(
        report
            .issues()
            .iter()
            .any(|issue| issue.check == "params_domain")
    );
    assert!(
        report
            .issues()
            .iter()
            .any(|issue| issue.check == "params_rejection")
    );
    assert_eq!(faulty.params.0, vec![5.0, 0.0]);
    assert!(
        gymnasium_core::check_parameterized_env_with_probes(
            &mut faulty,
            CheckOptions::strict(),
            &[invalid]
        )
        .is_err()
    );
}

#[test]
fn valid_typed_candidates_are_reported_without_sending_them_to_the_setter() {
    let mut env = ProbeEnv::<false>::new(Config).unwrap();
    let report = gymnasium_core::check_parameterized_env_with_probes(
        &mut env,
        CheckOptions::warning(),
        &[ProbeParams(vec![4.0, 0.0])],
    )
    .unwrap();
    assert!(
        report
            .issues()
            .iter()
            .any(|issue| issue.check == "params_probe")
    );
    assert_eq!(
        env.writes, 1,
        "only the automatic identity write is expected"
    );
    assert_eq!(env.params.0, vec![5.0, 0.0]);
}

#[test]
fn parameter_checker_snapshots_shared_space_metadata_and_checks_each_probe() {
    for fault in [Fault::ChangeSharedSpace, Fault::TransientSharedSpace] {
        let mut env = ProbeEnv::<false>::new(Config).unwrap();
        env.fault = fault;
        let shared_clone = env.space.clone();
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        assert!(
            report
                .issues()
                .iter()
                .any(|issue| issue.check == "params_space_stability"),
            "metadata changes must not disappear through a shared clone or a later probe: {:?}",
            report.issues()
        );
        assert_eq!(shared_clone.0.get(), env.space.0.get());
    }
}
