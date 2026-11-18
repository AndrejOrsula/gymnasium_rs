//! Catalog scalar adapter for rows without a native host batch implementation.

use std::collections::BTreeMap;

use gymnasium::envs::{
    AnyNativeContinuousEnv, NativeEnvCatalog, NativeEnvConfig, NativeEnvDescriptor, Observation,
};
use gymnasium::{
    Env, EnvIdentity, GymnasiumError, GymnasiumResult, IS_SUCCESS_KEY, Info, InfoValue,
    ParamSchema, ResetOptions, Scene, TensorLike, envs,
};

use crate::params;

pub(crate) struct StepSignals {
    pub rewards: Vec<f32>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    pub success: Vec<Option<bool>>,
}

/// Per-lane catalog scalar environments of a box-action row. Catalog wrappers own registered time
/// limits; this adapter supplies `SameStep` autoreset and retains flat observations for the
/// bridge.
pub(crate) struct HostVector {
    identity: EnvIdentity,
    lanes: Vec<AnyNativeContinuousEnv>,
    width: usize,
    schema: ParamSchema,
    params: Vec<Vec<f64>>,
    observations: Vec<f32>,
}

impl HostVector {
    pub(crate) fn try_new(
        descriptor: &NativeEnvDescriptor<'_>,
        seeds: Vec<Option<u64>>,
    ) -> GymnasiumResult<Self> {
        let maps = vec![BTreeMap::new(); seeds.len()];
        Self::try_new_with_maps(descriptor, seeds, &maps)
    }

    fn try_new_with_maps(
        descriptor: &NativeEnvDescriptor<'_>,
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
        if descriptor.action_schema().discrete_domain().is_some() {
            return Err(GymnasiumError::ValueError(format!(
                "{}: host scalar lanes need a box action space",
                descriptor.id()
            )));
        }
        let schema = descriptor.params_schema();
        let mut lanes = Vec::with_capacity(seeds.len());
        let mut params = Vec::with_capacity(seeds.len());
        let mut observations = Vec::new();
        let mut width = None;
        for (seed, map) in seeds.into_iter().zip(maps) {
            let config = NativeEnvConfig::new(descriptor.id())
                .with_options(descriptor.options().clone())
                .with_optional_seed(seed)
                .with_params_map(map.clone());
            let mut lane = catalog.make_continuous(config)?;
            let row = lane.reset()?.observation.to_vec()?;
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
            identity: descriptor.identity().clone(),
            lanes,
            width: width.unwrap_or_default(),
            schema,
            params,
            observations,
        })
    }

    #[must_use]
    pub(crate) fn observation(&self, lane: usize) -> Option<&[f32]> {
        let start = lane.checked_mul(self.width)?;
        self.observations.get(start..start + self.width)
    }

    pub(crate) fn step_continuous(
        &mut self,
        actions: &[f32],
        action_width: usize,
    ) -> GymnasiumResult<StepSignals> {
        if action_width == 0 || actions.len() != self.lanes.len().saturating_mul(action_width) {
            return Err(wrong_family());
        }
        let mut signals = StepSignals::with_capacity(self.lanes.len());
        for (index, (env, action)) in self
            .lanes
            .iter_mut()
            .zip(actions.chunks_exact(action_width))
            .enumerate()
        {
            let action = env.continuous_action_values(action.to_vec())?;
            let observation = absorb_step(env, action, &mut signals)?;
            let start = index * self.width;
            self.observations[start..start + self.width].copy_from_slice(&observation);
        }
        Ok(signals)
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
        let lanes = self.lanes.iter_mut().zip(mask).zip(seeds);
        for (index, ((lane, reset), seed)) in lanes.enumerate() {
            if !reset {
                continue;
            }
            let observation = reset_env(lane, seed)?;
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
        use gymnasium::ParamWritePolicy;

        if maps.len() != self.lanes.len() || seeds.len() != self.lanes.len() {
            return Err(GymnasiumError::ValueError(
                "host scalar rebuild needs one parameter map and seed per lane".to_owned(),
            ));
        }
        let catalog = NativeEnvCatalog::new()?;
        let descriptor =
            catalog.descriptor_with_options(self.identity.id(), self.identity.options())?;
        let mut complete_maps = Vec::with_capacity(maps.len());
        for (lane, map) in maps.iter().enumerate() {
            let mut values = self.params[lane].clone();
            self.schema
                .apply_map(&mut values, map, ParamWritePolicy::DynamicOnly)?;
            complete_maps.push(schema_map(self.schema, &values));
        }
        *self = Self::try_new_with_maps(&descriptor, seeds, &complete_maps)?;
        Ok(())
    }

    pub(crate) fn write_lanes(
        &mut self,
        maps: &[BTreeMap<String, InfoValue>],
    ) -> GymnasiumResult<()> {
        use gymnasium::ParamWritePolicy;

        if maps.len() != self.lanes.len() {
            return Err(GymnasiumError::ValueError(
                "host scalar parameter write needs one map per lane".to_owned(),
            ));
        }
        let mut candidates = Vec::with_capacity(maps.len());
        for (lane, map) in maps.iter().enumerate() {
            let mut values = self.params[lane].clone();
            self.schema
                .apply_map(&mut values, map, ParamWritePolicy::DynamicOnly)?;
            candidates.push(values);
        }

        params::write_lanes_all_or_nothing(
            self.lanes.as_mut_slice(),
            maps.len(),
            |_, _| Ok(()),
            |lanes, lane| set_lane_params(&mut lanes[lane], &maps[lane]),
            |lanes, prior, ()| {
                let old = values_map(self.schema, &self.params[prior], maps[prior].keys());
                set_lane_params(&mut lanes[prior], &old)
            },
            "restoring earlier lanes failed for",
        )?;
        self.params = candidates;
        Ok(())
    }

    #[must_use]
    pub(crate) fn lane_params(&self, lane: usize) -> Option<&[f64]> {
        self.params.get(lane).map(Vec::as_slice)
    }

    /// Draw `lane` by its implementation's scene key, which a catalog row with options does not
    /// share.
    pub(crate) fn scene(&self, lane: usize) -> GymnasiumResult<Scene> {
        let observation = self
            .observation(lane)
            .ok_or_else(|| GymnasiumError::ValueError(format!("lane {lane} is out of range")))?;
        envs::scene_from_identity(
            &self.identity,
            observation,
            Some(self.lane_params(lane).unwrap_or_default()),
        )
        .ok_or_else(|| {
            GymnasiumError::ValueError(format!("lane {lane}'s state row cannot be drawn"))
        })
    }

    #[must_use]
    pub(crate) fn render_fps(&self) -> Option<u32> {
        self.lanes
            .first()
            .and_then(AnyNativeContinuousEnv::render_fps)
    }
}

impl StepSignals {
    fn with_capacity(lanes: usize) -> Self {
        Self {
            rewards: Vec::with_capacity(lanes),
            terminated: Vec::with_capacity(lanes),
            truncated: Vec::with_capacity(lanes),
            success: Vec::with_capacity(lanes),
        }
    }
}

/// Steps one lane, records its signals, and returns the observation row to retain: the step's
/// own observation, or the fresh reset observation after a `SameStep` autoreset.
fn absorb_step<E>(
    env: &mut E,
    action: E::ActionTensorLike,
    signals: &mut StepSignals,
) -> GymnasiumResult<Vec<f32>>
where
    E: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
{
    let step = env.step(action)?;
    signals.rewards.push(step.reward);
    signals.terminated.push(step.terminated);
    signals.truncated.push(step.truncated);
    signals.success.push(info_success(&step.info));
    let mut observation = step.observation.to_vec()?;
    if step.terminated || step.truncated {
        observation = env.reset()?.observation.to_vec()?;
    }
    Ok(observation)
}

#[must_use]
fn info_success(info: &Info) -> Option<bool> {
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

fn lane_params(lane: &AnyNativeContinuousEnv, schema: &ParamSchema) -> GymnasiumResult<Vec<f64>> {
    let map = lane.params_map();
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

fn set_lane_params(
    lane: &mut AnyNativeContinuousEnv,
    map: &BTreeMap<String, InfoValue>,
) -> GymnasiumResult<()> {
    lane.set_params_map(map)
}

fn values_map<'name>(
    schema: ParamSchema,
    values: &[f64],
    names: impl Iterator<Item = &'name String>,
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
        let mut info = Info::new();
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
        let catalog = NativeEnvCatalog::new().expect("native catalog builds");
        let descriptor = catalog
            .descriptor("rs/physics/reacher")
            .expect("Reacher is in the native catalog");
        let mut changed = HostVector::try_new(&descriptor, vec![Some(8), Some(9)])
            .expect("changed host vector builds");
        let mut control = HostVector::try_new(&descriptor, vec![Some(8), Some(9)])
            .expect("control host vector builds");
        let target = changed
            .observation(1)
            .expect("second Reacher lane has an observation");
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
        let changed_signals = changed
            .step_continuous(&[0.2, -0.1, -0.3, 0.4], 2)
            .expect("changed vector accepts the paired actions");
        let control_signals = control
            .step_continuous(&[0.2, -0.1, -0.3, 0.4], 2)
            .expect("control vector accepts the paired actions");
        assert_eq!(changed_signals.rewards, control_signals.rewards);
        assert_eq!(changed_signals.terminated, control_signals.terminated);
        assert_eq!(changed_signals.truncated, control_signals.truncated);
        assert_eq!(changed.observation(0), control.observation(0));
        assert_eq!(changed.observation(1), control.observation(1));
    }
}
