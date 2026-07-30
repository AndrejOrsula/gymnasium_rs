use crate::{
    backend::{DType, TensorLike},
    Env, Result, Wrapper,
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

impl<T: PartialOrd + Copy> ActionClipping<T> {
    /// Clamps every element of `values` into `[min, max]`.
    fn clamp_slice(&self, values: &mut [T]) {
        values.iter_mut().for_each(|a| {
            if *a < self.min {
                *a = self.min;
            } else if *a > self.max {
                *a = self.max;
            }
        });
    }
}

impl<E: Env<ActionDType = T>, T: PartialOrd + Copy + DType> Wrapper<E> for ActionClipping<T> {
    fn wrap_action(&self, _env: &E, action: &mut <E as Env>::ActionTensorLike) -> Result<()> {
        // Borrowed-host fast path: clamp in place without an owned round-trip.
        // `Ok(None)` means the backend has no sound borrowed path, so fall back
        // to the owned export/import; an `Err` is a detected aliasing conflict
        // and must propagate rather than degrade into a silent copy.
        //
        // Zero-length caveat (documented in `with_host_write`): providers may
        // hand out an empty view without probing writeability, so an empty
        // read-only tensor returns here instead of rebinding through
        // `replace_from_vec`. Clamping no elements is a no-op either way.
        if action
            .with_host_write(|values| self.clamp_slice(values))?
            .is_some()
        {
            return Ok(());
        }

        let mut values = action.to_vec()?;
        self.clamp_slice(&mut values);
        action.replace_from_vec(values)
    }
}
