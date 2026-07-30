#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;

use gymnasium_core::{
    space::BoxSpace, BoxDynEnv, DynEnvExt, Env, EnvConfig, EnvExt, GymnasiumResult, Info,
    InfoValue, ResetOptions, ResetReturn, StepReturn,
};

type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;

fn array(data: Vec<f32>) -> ArrayF32 {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(&[data.len()]), data).expect("valid test array")
}

#[derive(Clone, Copy)]
struct ScalarInfoConfig;

impl EnvConfig for ScalarInfoConfig {}

struct ScalarInfoEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    steps: usize,
}

impl ScalarInfoEnv {
    fn new_test() -> GymnasiumResult<Self> {
        Self::new(ScalarInfoConfig)
    }

    fn reset_info(&self) -> Info {
        let mut info = Info::new();
        info.insert("source", "reset");
        info.insert("steps", self.steps);
        info
    }

    fn step_info(&self, action: &ArrayF32) -> Info {
        let mut nested = BTreeMap::new();
        nested.insert("worker_count".to_string(), InfoValue::from(4_u64));
        nested.insert("batched_simulation".to_string(), InfoValue::from(true));

        let mut info = Info::new();
        info.insert("source", "step");
        info.insert("steps", self.steps);
        info.insert(
            "action",
            f64::from(action.as_slice_memory_order().unwrap()[0]),
        );
        info.insert("parallel", InfoValue::Map(nested));
        info
    }
}

impl Env for ScalarInfoEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = ScalarInfoConfig;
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

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
            steps: 0,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.steps += 1;
        Ok(StepReturn {
            observation: array(vec![self.steps as f32]),
            reward: 1.0,
            terminated: false,
            truncated: false,
            info: self.step_info(&action),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.steps = 0;
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info: self.reset_info(),
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.steps = 0;
        let mut info = self.reset_info();
        if let Some(seed) = options.seed() {
            info.insert("seed", seed);
        }
        for (key, value) in options.info() {
            info.insert(key, value.clone());
        }
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info,
        })
    }

    fn render_fps(&self) -> Option<u32> {
        Some(60)
    }
}

struct UnitInfoEnv(ScalarInfoEnv);

impl Env for UnitInfoEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = ScalarInfoConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ();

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
        Ok(Self(ScalarInfoEnv::new(cfg)?))
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.0.steps += 1;
        Ok(StepReturn {
            observation: action,
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: (),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info: (),
        })
    }
}

fn error_string<T>(result: GymnasiumResult<T>) -> String {
    match result {
        Ok(_) => panic!("expected error"),
        Err(err) => err.to_string(),
    }
}

#[test]
fn dyn_env_preserves_spaces_lifecycle_and_dynamic_info() {
    let mut env: BoxDynEnv<f32, ArrayF32, f32, ArrayF32, f32> =
        ScalarInfoEnv::new_test().unwrap().checked().boxed_dyn();

    assert_eq!(env.action_space().shape(), &[1]);
    assert_eq!(env.observation_space().shape(), &[1]);

    let error = error_string(env.step(array(vec![0.25])));
    assert!(error.contains("step called before reset"));

    assert_eq!(env.render_fps(), Some(60));
    let reset = env
        .reset_with(ResetOptions::new().with_seed(7).with_info(BTreeMap::from([(
            "difficulty".to_string(),
            InfoValue::String("hard".to_string()),
        )])))
        .unwrap();
    assert!(env.observation_space().contains(&reset.observation));
    assert_eq!(
        reset.info.get("source"),
        Some(&InfoValue::String("reset".to_string()))
    );
    assert_eq!(reset.info.get("seed"), Some(&InfoValue::U64(7)));
    assert_eq!(
        reset.info.get("difficulty"),
        Some(&InfoValue::String("hard".to_string()))
    );

    let step = env.step(array(vec![0.25])).unwrap();
    assert!(env.observation_space().contains(&step.observation));
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    assert_eq!(
        step.info.get("source"),
        Some(&InfoValue::String("step".to_string()))
    );
    assert_eq!(step.info.get("action"), Some(&InfoValue::F64(0.25)));
    assert_eq!(
        step.info.get("parallel"),
        Some(&InfoValue::Map(BTreeMap::from([
            ("batched_simulation".to_string(), InfoValue::Bool(true)),
            ("worker_count".to_string(), InfoValue::U64(4)),
        ])))
    );
}

#[test]
fn unit_info_erases_to_empty_dynamic_info() {
    let mut env: BoxDynEnv<f32, ArrayF32, f32, ArrayF32, f32> =
        UnitInfoEnv::new(ScalarInfoConfig).unwrap().boxed_dyn();

    assert_eq!(env.render_fps(), None);
    let reset = env.reset().unwrap();
    assert!(reset.info.is_empty());

    let error = error_string(env.reset_with(ResetOptions::new().with_seed(5)));
    assert!(error.contains("does not support reset options"));

    let step = env.step(array(vec![0.5])).unwrap();
    assert!(step.info.is_empty());
}
