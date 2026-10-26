use crate::backend::{DType, TensorLike};
use std::borrow::Cow;

use super::helpers;
use super::{SpaceCheck, SpaceCheckIssue};

/// Shared `check()` preamble: reject non-contiguous tensors, then read the values.
///
/// Callers run their (per-space) shape/rank check first, then call this to get the
/// flattened values or an early `SpaceCheck::Invalid` on `NonContiguous`/`TensorReadError`.
pub(crate) fn checked_tensor_values<A, T>(value: &T) -> Result<Cow<'_, [A]>, SpaceCheck>
where
    A: DType,
    T: TensorLike<A>,
{
    if !value.is_contiguous() {
        return Err(SpaceCheck::Invalid(SpaceCheckIssue::NonContiguous));
    }

    helpers::tensor_values(value)
        .map(Cow::Owned)
        .map_err(|reason| SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { reason }))
}

/// Borrowed-view flavour of [`checked_tensor_values`]: rejects non-contiguous tensors, then runs
/// `check` over the tensor's values without an owned export whenever the backend offers a
/// borrowed host view.
///
/// `check` is `Fn` rather than `FnOnce` so it can be handed to
/// [`TensorLike::with_host_read`] by reference and still be reusable for the owned fallback taken
/// on `Ok(None)` (no sound borrowed path). A provider-detected aliasing conflict (`Err`) is
/// surfaced as `TensorReadError` — exactly like an owned export failure — and never silently
/// retried as a copy.
pub(crate) fn with_checked_tensor_values<A, T>(
    value: &T,
    check: impl Fn(&[A]) -> SpaceCheck,
) -> SpaceCheck
where
    A: DType,
    T: TensorLike<A>,
{
    if !value.is_contiguous() {
        return SpaceCheck::Invalid(SpaceCheckIssue::NonContiguous);
    }

    match value.with_host_read(&check) {
        Ok(Some(result)) => result,
        Ok(None) => match helpers::tensor_values(value) {
            Ok(values) => check(&values),
            Err(reason) => SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { reason }),
        },
        Err(err) => SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
            reason: err.to_string(),
        }),
    }
}
