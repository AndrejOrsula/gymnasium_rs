//! Fixed-width episode state of a device task.

use std::fmt::{self, Debug};
use std::marker::PhantomData;

use gymnasium_core::{GymnasiumError, GymnasiumResult};

use super::{DeviceTask, HEADER, STEP, TERMINAL};
use crate::device_tasks;
use crate::task_params::ResetState;

/// The episode state of a device-task row: its flat `f32` row, `S` = [`DeviceTask::STATE_DIM`]
/// values.
///
/// Its only reset field is `key`: an episode starts as a pure function of its key.
pub struct DeviceState<T, const S: usize> {
    /// The state row, laid out as the row's resident kernel holds it.
    pub values: [f32; S],
    task: PhantomData<T>,
}

impl<T, const S: usize> DeviceState<T, S> {
    /// The state row of the episode keyed `key`.
    #[must_use]
    pub fn spawned(key: u32) -> Self
    where
        T: DeviceTask,
    {
        let mut values = [0.0; S];
        T::spawn(key, &mut values);
        Self {
            values,
            task: PhantomData,
        }
    }

    /// The episode key.
    #[must_use]
    pub fn key(&self) -> u32 {
        device_tasks::key_of(&self.values)
    }

    /// The steps taken in the episode.
    #[must_use]
    pub fn steps(&self) -> u32 {
        self.values[STEP] as u32
    }
}

impl<T, const S: usize> Clone for DeviceState<T, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, const S: usize> Copy for DeviceState<T, S> {}

impl<T, const S: usize> PartialEq for DeviceState<T, S> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl<T, const S: usize> Debug for DeviceState<T, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceState")
            .field("key", &device_tasks::key_of(&self.values))
            .field("terminal", &(self.values[TERMINAL] > 0.5))
            .field("steps", &self.values[STEP])
            .field("values", &&self.values[HEADER..])
            .finish()
    }
}

impl<T: DeviceTask, const S: usize> AsRef<[f32]> for DeviceState<T, S> {
    fn as_ref(&self) -> &[f32] {
        &self.values
    }
}

impl<T: DeviceTask, const S: usize> AsMut<[f32]> for DeviceState<T, S> {
    fn as_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }
}

impl<T: DeviceTask, const S: usize> ResetState for DeviceState<T, S> {
    type Params = T::Params;
    const ENV_NAME: &'static str = T::NAME;
    const FIELD_NAMES: &'static [&'static str] = &["key"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [key] = *values else {
            return None;
        };
        if key.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&key) {
            Some(Self::spawned(key as u32))
        } else {
            None
        }
    }

    fn validate(&self, _params: &T::Params) -> GymnasiumResult<()> {
        if !self.values.iter().all(|value| value.is_finite()) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{}: state values must be finite",
                T::NAME
            )));
        }
        match T::invalid(&self.values) {
            None => Ok(()),
            Some(reason) => Err(GymnasiumError::InvalidConfigError(format!(
                "{}: {reason}",
                T::NAME
            ))),
        }
    }
}
