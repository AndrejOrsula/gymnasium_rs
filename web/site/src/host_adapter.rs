//! Catalog scalar adapter for rows without a native host batch implementation.

use std::collections::BTreeMap;

use gymnasium::envs::{
    AnyNativeContinuousEnv, AnyNativeEnv, NativeEnvCatalog, NativeEnvConfig, NativeEnvDescriptor,
    Observation,
};
use gymnasium::{
    Env, GymnasiumError, GymnasiumResult, IS_SUCCESS_KEY, InfoValue, ParamSchema, ResetOptions,
    Scene, TensorLike,
};

enum LaneEnv {
    Discrete(AnyNativeEnv),
    Continuous(AnyNativeContinuousEnv),
}

pub(crate) struct StepSignals {
    pub rewards: Vec<f32>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    pub success: Vec<Option<bool>>,
}

/// Per-lane catalog scalar environments. Catalog wrappers own registered time limits; this
/// adapter supplies `SameStep` autoreset and retains flat observations for the bridge.
pub(crate) struct HostVector {
    env_id: String,
    discrete: bool,
    lanes: Vec<LaneEnv>,
    width: usize,
    schema: ParamSchema,
    params: Vec<Vec<f64>>,
    observations: Vec<f32>,
}

impl HostVector {
    pub(crate) fn new(
        descriptor: &NativeEnvDescriptor,
        seeds: Vec<Option<u64>>,
    ) -> GymnasiumResult<Self> {
        let maps = vec![BTreeMap::new(); seeds.len()];
        Self::new_with_maps(descriptor, seeds, &maps)
    }

    fn new_with_maps(
        descriptor: &NativeEnvDescriptor,
        seeds: Vec<Option<u64>>,
        maps: &[BTreeMap<String, InfoValue>],
    ) -> GymnasiumResult<Self> {
        if seeds.is_empty() || maps.len() != seeds.len() {
            return Err(GymnasiumError::ValueError(format!(
                "expected one parameter map and seed per lane; got {} seeds and {} maps",
                seeds.len(),
                maps.len()
            )));
        }
        let catalog = NativeEnvCatalog::new()?;
        let schema = descriptor.params_schema();
        let discrete = descriptor.action_schema().discrete_domain().is_some();
        let mut lanes = Vec::with_capacity(seeds.len());
        let mut params = Vec::with_capacity(seeds.len());
        let mut observations = Vec::new();
        let mut width = None;
        for (seed, map) in seeds.into_iter().zip(maps) {
            let config = NativeEnvConfig::new(descriptor.id())
                .with_optional_seed(seed)
                .with_params_map(map.clone());
            let (lane, row) = if discrete {
                let mut env = catalog.make_discrete(config)?;
                let row = env.reset()?.observation.to_vec()?;
                (LaneEnv::Discrete(env), row)
            } else {
                let mut env = catalog.make_continuous(config)?;
                let row = env.reset()?.observation.to_vec()?;
                (LaneEnv::Continuous(env), row)
            };
            if width.is_some_and(|expected| expected != row.len()) {
                return Err(GymnasiumError::ValueError(format!(
                    "{} produced inconsistent observation widths",
                    descriptor.id()
                )));
            }
            width = Some(row.len());
            observations.extend(row);
            params.push(lane_params(&lane, &schema)?);
            lanes.push(lane);
        }
        Ok(Self {
            env_id: descriptor.id().to_owned(),
            discrete,
            lanes,
            width: width.unwrap_or_default(),
            schema,
            params,
            observations,
        })
    }

    pub(crate) fn observation(&self, lane: usize) -> Option<&[f32]> {
        let start = lane.checked_mul(self.width)?;
        self.observations.get(start..start + self.width)
    }

    pub(crate) fn step_discrete(&mut self, actions: &[usize]) -> GymnasiumResult<StepSignals> {
        if !self.discrete || actions.len() != self.lanes.len() {
            return Err(wrong_family());
        }
        let mut rewards = Vec::with_capacity(self.lanes.len());
        let mut terminated = Vec::with_capacity(self.lanes.len());
        let mut truncated = Vec::with_capacity(self.lanes.len());
        let mut success = Vec::with_capacity(self.lanes.len());
        for (index, (lane, action)) in self.lanes.iter_mut().zip(actions).enumerate() {
            let LaneEnv::Discrete(env) = lane else {
                return Err(wrong_family());
            };
            let step = env.step(env.discrete_action(*action)?)?;
            rewards.push(step.reward);
            terminated.push(step.terminated);
            truncated.push(step.truncated);
            success.push(info_success(&step.info));
            let mut observation = step.observation.to_vec()?;
            if step.terminated || step.truncated {
                observation = env.reset()?.observation.to_vec()?;
            }
            let start = index * self.width;
            self.observations[start..start + self.width].copy_from_slice(&observation);
        }
        Ok(Self::signals(rewards, terminated, truncated, success))
    }

    pub(crate) fn step_continuous(
        &mut self,
        actions: &[f32],
        action_width: usize,
    ) -> GymnasiumResult<StepSignals> {
        if self.discrete
            || action_width == 0
            || actions.len() != self.lanes.len().saturating_mul(action_width)
        {
            return Err(wrong_family());
        }
        let mut rewards = Vec::with_capacity(self.lanes.len());
        let mut terminated = Vec::with_capacity(self.lanes.len());
        let mut truncated = Vec::with_capacity(self.lanes.len());
        let mut success = Vec::with_capacity(self.lanes.len());
        for (index, (lane, action)) in self
            .lanes
            .iter_mut()
            .zip(actions.chunks_exact(action_width))
            .enumerate()
        {
            let LaneEnv::Continuous(env) = lane else {
                return Err(wrong_family());
            };
            let action = env.continuous_action_values(action.to_vec())?;
            let step = env.step(action)?;
            rewards.push(step.reward);
            terminated.push(step.terminated);
            truncated.push(step.truncated);
            success.push(info_success(&step.info));
            let mut observation = step.observation.to_vec()?;
            if step.terminated || step.truncated {
                observation = env.reset()?.observation.to_vec()?;
            }
            let start = index * self.width;
            self.observations[start..start + self.width].copy_from_slice(&observation);
        }
        Ok(Self::signals(rewards, terminated, truncated, success))
    }

    pub(crate) fn reset(&mut self, seeds: Vec<Option<u64>>) -> GymnasiumResult<()> {
        self.reset_lanes(vec![true; self.lanes.len()], seeds)
    }

    pub(crate) fn reset_lanes(
        &mut self,
        mask: Vec<bool>,
        seeds: Vec<Option<u64>>,
    ) -> GymnasiumResult<()> {
        if mask.len() != self.lanes.len() || seeds.len() != self.lanes.len() {
            return Err(GymnasiumError::ValueError(
                "host scalar reset needs one mask and seed per lane".to_owned(),
            ));
        }
        for (index, ((lane, reset), seed)) in self.lanes.iter_mut().zip(mask).zip(seeds).enumerate()
        {
            if !reset {
                continue;
            }
            let observation = match lane {
                LaneEnv::Discrete(env) => reset_env(env, seed)?,
                LaneEnv::Continuous(env) => reset_env(env, seed)?,
            };
            let start = index * self.width;
            self.observations[start..start + self.width].copy_from_slice(&observation);
        }
        Ok(())
    }

    /// Reconstruct fresh scalar lanes with candidate params in their configs before their seeded
    /// reset draws state. A failed candidate drops the replacements and preserves this vector.
    pub(crate) fn rebuild(
        &mut self,
        maps: &[BTreeMap<String, InfoValue>],
        seeds: Vec<Option<u64>>,
    ) -> GymnasiumResult<()> {
        if maps.len() != self.lanes.len() || seeds.len() != self.lanes.len() {
            return Err(GymnasiumError::ValueError(
                "host scalar rebuild needs one parameter map and seed per lane".to_owned(),
            ));
        }
        let catalog = NativeEnvCatalog::new()?;
        let descriptor = catalog.descriptor(&self.env_id)?;
        let mut complete_maps = Vec::with_capacity(maps.len());
        for (lane, map) in maps.iter().enumerate() {
            let mut values = self.params[lane].clone();
            self.schema.apply_map(&mut values, map, true)?;
            complete_maps.push(schema_map(self.schema, &values));
        }
        *self = Self::new_with_maps(&descriptor, seeds, &complete_maps)?;
        Ok(())
    }

    pub(crate) fn write_lanes(
        &mut self,
        maps: &[BTreeMap<String, InfoValue>],
    ) -> GymnasiumResult<()> {
        if maps.len() != self.lanes.len() {
            return Err(GymnasiumError::ValueError(
                "host scalar parameter write needs one map per lane".to_owned(),
            ));
        }
        let mut candidates = Vec::with_capacity(maps.len());
        for (lane, map) in maps.iter().enumerate() {
            let mut values = self.params[lane].clone();
            self.schema.apply_map(&mut values, map, true)?;
            candidates.push(values);
        }

        let mut written: Vec<usize> = Vec::with_capacity(maps.len());
        for (lane, map) in maps.iter().enumerate() {
            if let Err(error) = set_lane_params(&mut self.lanes[lane], map) {
                let mut rollback_failures = Vec::new();
                for prior in written {
                    let old = values_map(self.schema, &self.params[prior], maps[prior].keys());
                    if let Err(rollback) = set_lane_params(&mut self.lanes[prior], &old) {
                        rollback_failures.push(format!("lane {prior}: {rollback}"));
                    }
                }
                if rollback_failures.is_empty() {
                    return Err(error);
                }
                return Err(GymnasiumError::ValueError(format!(
                    "{error}; restoring earlier lanes failed for {}",
                    rollback_failures.join("; ")
                )));
            }
            written.push(lane);
        }
        self.params = candidates;
        Ok(())
    }

    pub(crate) fn lane_params(&self, lane: usize) -> Option<&[f64]> {
        self.params.get(lane).map(Vec::as_slice)
    }

    pub(crate) fn scene(&self, short_name: &str, lane: usize) -> GymnasiumResult<Scene> {
        let observation = self
            .observation(lane)
            .ok_or_else(|| GymnasiumError::ValueError(format!("lane {lane} is out of range")))?;
        gymnasium::envs::scene_from_obs_with_params(
            short_name,
            observation,
            self.lane_params(lane).unwrap_or_default(),
        )
        .ok_or_else(|| {
            GymnasiumError::ValueError(format!("lane {lane}'s state row cannot be drawn"))
        })
    }

    pub(crate) fn render_fps(&self) -> Option<u32> {
        self.lanes.first().and_then(|lane| match lane {
            LaneEnv::Discrete(env) => env.render_fps(),
            LaneEnv::Continuous(env) => env.render_fps(),
        })
    }

    fn signals(
        rewards: Vec<f32>,
        terminated: Vec<bool>,
        truncated: Vec<bool>,
        success: Vec<Option<bool>>,
    ) -> StepSignals {
        StepSignals {
            rewards,
            terminated,
            truncated,
            success,
        }
    }
}

fn info_success(info: &gymnasium::Info) -> Option<bool> {
    match info.get(IS_SUCCESS_KEY) {
        Some(InfoValue::Bool(value)) => Some(*value),
        _ => None,
    }
}

fn reset_env<E: Env<TensorLike = Observation>>(
    env: &mut E,
    seed: Option<u64>,
) -> GymnasiumResult<Vec<f32>> {
    let reset = match seed {
        Some(seed) => env.reset_with(ResetOptions::new().with_seed(seed))?,
        None => env.reset()?,
    };
    reset.observation.to_vec()
}

fn lane_params(lane: &LaneEnv, schema: &ParamSchema) -> GymnasiumResult<Vec<f64>> {
    let map = match lane {
        LaneEnv::Discrete(env) => env.params_map(),
        LaneEnv::Continuous(env) => env.params_map(),
    };
    schema
        .fields()
        .iter()
        .map(|field| match map.get(field.name) {
            Some(InfoValue::F64(value)) => Ok(*value),
            Some(other) => Err(GymnasiumError::ValueError(format!(
                "{} has unsupported host scalar parameter {other:?}",
                field.name
            ))),
            None => Err(GymnasiumError::ValueError(format!(
                "{} is missing from the host scalar parameter map",
                field.name
            ))),
        })
        .collect()
}

fn set_lane_params(lane: &mut LaneEnv, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
    match lane {
        LaneEnv::Discrete(env) => env.set_params_map(map),
        LaneEnv::Continuous(env) => env.set_params_map(map),
    }
}

fn values_map<'a>(
    schema: ParamSchema,
    values: &[f64],
    names: impl Iterator<Item = &'a String>,
) -> BTreeMap<String, InfoValue> {
    names
        .filter_map(|name| {
            let index = schema.index_of(name)?;
            Some((name.clone(), InfoValue::F64(values[index])))
        })
        .collect()
}

fn schema_map(schema: ParamSchema, values: &[f64]) -> BTreeMap<String, InfoValue> {
    schema
        .fields()
        .iter()
        .zip(values)
        .map(|(field, value)| (field.name.to_owned(), InfoValue::F64(*value)))
        .collect()
}

fn wrong_family() -> GymnasiumError {
    GymnasiumError::ValueError("host scalar action family does not match environment".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_success_info_preserves_true_false_and_unknown() {
        let mut info = gymnasium::Info::new();
        assert_eq!(info_success(&info), None);
        info.insert(IS_SUCCESS_KEY, true);
        assert_eq!(info_success(&info), Some(true));
        info.insert(IS_SUCCESS_KEY, false);
        assert_eq!(info_success(&info), Some(false));
        info.insert(IS_SUCCESS_KEY, "unknown");
        assert_eq!(info_success(&info), None);
    }

    #[test]
    fn later_lane_relational_refusal_rolls_back_earlier_lanes_and_trace() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let descriptor = catalog.descriptor("rs/physics/reacher").unwrap();
        let mut changed = HostVector::new(&descriptor, vec![Some(8), Some(9)]).unwrap();
        let mut control = HostVector::new(&descriptor, vec![Some(8), Some(9)]).unwrap();
        let target = changed.observation(1).unwrap();
        let radius = f64::from(target[12]).hypot(f64::from(target[13]));
        let smaller = 0.05_f64.max(radius * 0.5);
        let maps = [
            BTreeMap::from([("max_torque".to_owned(), InfoValue::F64(0.25))]),
            BTreeMap::from([("goal_radius".to_owned(), InfoValue::F64(smaller))]),
        ];
        let before = changed.observations.clone();
        let params = changed.params.clone();
        assert!(changed.write_lanes(&maps).is_err());
        assert_eq!(changed.observations, before);
        assert_eq!(changed.params, params);
        let changed_signals = changed.step_continuous(&[0.2, -0.1, -0.3, 0.4], 2).unwrap();
        let control_signals = control.step_continuous(&[0.2, -0.1, -0.3, 0.4], 2).unwrap();
        assert_eq!(changed_signals.rewards, control_signals.rewards);
        assert_eq!(changed_signals.terminated, control_signals.terminated);
        assert_eq!(changed_signals.truncated, control_signals.truncated);
        assert_eq!(changed.observation(0), control.observation(0));
        assert_eq!(changed.observation(1), control.observation(1));
    }
}
