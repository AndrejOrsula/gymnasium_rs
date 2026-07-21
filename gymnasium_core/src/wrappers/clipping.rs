use crate::{
    backend::{DType, TensorLike},
    Env, GymnasiumError, Result, Wrapper,
};

/// Wrapper that clips actions to a fixed range.
pub struct ActionClipping<T: PartialOrd + Copy> {
    /// Minimum value for each action.
    min: T,
    /// Maximum value for each action.
    max: T,
}

impl<T: PartialOrd + Copy> ActionClipping<T> {
    /// Creates a new [`ActionClipping`] instance.
    ///
    /// # Arguments
    ///
    /// * `min` - The minimum value for each action.
    /// * `max` - The maximum value for each action.
    ///
    /// # Returns
    ///
    /// * The newly created [`ActionClipping`] instance.
    pub fn new(min: T, max: T) -> Self {
        Self { min, max }
    }
}

impl<E: Env<ActionDType = T>, T: PartialOrd + Copy + DType> Wrapper<E> for ActionClipping<T> {
    fn wrap_action(&self, _env: &E, action: &mut <E as Env>::ActionTensorLike) -> Result<()> {
        // SAFETY: `action` is an exclusive `&mut` reference for the duration of this
        // call; no other handle to the same underlying buffer is alive here.
        let action_slice = unsafe { action.as_slice_mut() };
        let Some(action) = action_slice else {
            return Err(GymnasiumError::ValueError(
                "ActionClipping requires a contiguous action tensor".to_string(),
            ));
        };

        action.iter_mut().for_each(|a| {
            if *a < self.min {
                *a = self.min;
            } else if *a > self.max {
                *a = self.max;
            }
        });

        Ok(())
    }
}
