use std::borrow::Cow;

use crate::{
    Env, GymnasiumError, Result, Wrapper,
    backend::{DType, TensorLike},
    space::Space,
};

/// Wrapper that clips actions to a fixed range.
///
/// The wrapper accepts the full input domain of the inner action space and clamps each value
/// before stepping. When that space provides [`Space::unbounded_like`], the wrapper publishes its
/// unbounded counterpart so accepted out-of-bounds inputs are represented accurately; spaces
/// without such a counterpart remain unchanged. An unbounded box checks membership but cannot be
/// sampled, unlike Gymnasium's, which samples a normal distribution: a random policy samples
/// the inner environment's action space instead.
pub struct ActionClipping<T: PartialOrd + Copy> {
    /// Minimum value for each action.
    min: T,
    /// Maximum value for each action.
    max: T,
}

impl<T: PartialOrd + Copy> ActionClipping<T> {
    /// Creates a new [`ActionClipping`] instance.
    ///
    /// This legacy constructor retains source compatibility and does not
    /// validate the bounds. Use [`ActionClipping::try_new`] when an invalid
    /// range should be rejected at construction time; an invalid range supplied
    /// here is rejected by [`Wrapper::wrap_action`] before the action is
    /// touched.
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

    /// Creates a new [`ActionClipping`] instance, rejecting an invalid range
    /// immediately.
    ///
    /// The bounds must form an ordered range: `min <= max` and both comparable
    /// (a NaN float bound compares as unordered and is rejected). Infinite
    /// float bounds remain valid so one-sided clipping (e.g. `[0, +inf)`) stays
    /// expressible.
    pub fn try_new(min: T, max: T) -> Result<Self> {
        let clipping = Self { min, max };
        clipping.validate_bounds()?;
        Ok(clipping)
    }

    /// Validate the configured range without touching any action. The
    /// [`Wrapper::wrap_action`] implementation calls this before mutating, so a
    /// misconfigured wrapper fails instead of silently mis-clipping.
    fn validate_bounds(&self) -> Result<()> {
        match self.min.partial_cmp(&self.max) {
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal) => Ok(()),
            Some(std::cmp::Ordering::Greater) => Err(GymnasiumError::ValueError(
                "ActionClipping bounds are inverted (min > max); the action was not modified"
                    .to_string(),
            )),
            None => Err(GymnasiumError::ValueError(
                "ActionClipping bounds are unordered (NaN); the action was not modified"
                    .to_string(),
            )),
        }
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
    /// Clipping accepts values outside a bounded inner space, so publish an unbounded counterpart
    /// when the inner space can provide one and otherwise preserve the existing metadata.
    fn action_space<'a>(
        &self,
        _env: &'a E,
        space: Cow<'a, E::ActionSpace>,
    ) -> Cow<'a, E::ActionSpace>
    where
        E::ActionSpace: Clone,
    {
        match space.unbounded_like() {
            Some(unbounded) => Cow::Owned(unbounded),
            None => space,
        }
    }

    fn wrap_action(&self, _env: &E, action: &mut <E as Env>::ActionTensorLike) -> Result<()> {
        // An invalid range (inverted or NaN) is rejected before the action is
        // read or written, so the caller's action tensor is untouched on error.
        self.validate_bounds()?;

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
