//! Tensor layout owners: stacking per-worker tensors into one batch and splitting a batch back
//! into per-worker tensors along the leading dimension.

use std::iter;

use crate::backend::{DType, TensorLike};
use crate::{GymnasiumError, Result, space};

/// Stack equally shaped per-worker tensors along a new leading dimension.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] when `tensors` is empty, a tensor's shape differs from
/// the first tensor's, a tensor is not contiguous, a tensor's values cannot be read or have the
/// wrong element count, or value storage cannot be reserved. Returns
/// [`GymnasiumError::SpaceError`] when an element or worker count overflows `usize`. Propagates
/// errors from [`TensorLike::from_shape_vec`] when building the batch.
pub fn batch_tensors<'tensor, A, T>(tensors: impl IntoIterator<Item = &'tensor T>) -> Result<T>
where
    A: DType,
    T: TensorLike<A> + 'tensor,
{
    let mut tensors = tensors.into_iter();
    let (minimum_tensor_count, maximum_tensor_count) = tensors.size_hint();
    let first = tensors.next().ok_or_else(|| {
        GymnasiumError::ValueError("Cannot batch an empty tensor collection".to_string())
    })?;
    let single_shape = first.shape().into_owned();
    let shape_capacity = single_shape.len().checked_add(1).ok_or_else(|| {
        GymnasiumError::ValueError(
            "Cannot represent a batched shape with this tensor rank".to_string(),
        )
    })?;
    let mut shape = space::try_reserve_space(shape_capacity, "a batched tensor shape")?;
    shape.push(0);
    shape.extend_from_slice(single_shape.as_slice());
    let single_len = num_elements(single_shape.as_slice())?;
    if minimum_tensor_count.checked_mul(single_len).is_none() {
        return Err(GymnasiumError::SpaceError(format!(
            "Batched tensor element count overflows usize ({minimum_tensor_count} * {single_len})"
        )));
    }
    // A finite upper bound is a trusted capacity hint, not a substitute for the per-worker
    // checks below: iterators may yield fewer entries, and a malformed tensor must still report
    // its worker-specific error in the incremental loop. If the hint's total overflows, leave
    // capacity growth to those incremental fallible reservations so a smaller actual iterator
    // can still succeed.
    let mut values = Vec::new();
    let mut upper_capacity_reserved = false;
    let mut worker_count = 0usize;

    let worker_tensors = iter::once(first).chain(tensors);
    for tensor in worker_tensors {
        let worker_index = worker_count;
        worker_count = worker_count.checked_add(1).ok_or_else(|| {
            GymnasiumError::SpaceError("Batched tensor worker count overflows usize".to_string())
        })?;
        if tensor.shape().as_ref() != single_shape.as_slice() {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch tensor for worker {worker_index}: expected shape {:?}, got {:?}",
                single_shape.as_slice(),
                tensor.shape()
            )));
        }
        if !tensor.is_contiguous() {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch non-contiguous tensor for worker {worker_index}"
            )));
        }
        if !upper_capacity_reserved {
            if let Some(capacity) =
                maximum_tensor_count.and_then(|tensor_count| tensor_count.checked_mul(single_len))
            {
                values.try_reserve_exact(capacity).map_err(|error| {
                    GymnasiumError::ValueError(format!(
                        "Cannot reserve {capacity} values for batched tensor: {error}"
                    ))
                })?;
            }
            upper_capacity_reserved = true;
        }
        values.try_reserve_exact(single_len).map_err(|error| {
            GymnasiumError::ValueError(format!(
                "Cannot reserve {single_len} values for batched tensor worker {worker_index}: {error}"
            ))
        })?;
        // Borrowed-host fast path: append straight from the backend's own storage. The closure
        // reports the observed element count so the (unchanged) mismatch diagnostic can be raised
        // after the provider guard has been released. `Ok(None)` = no sound borrowed path, so the
        // owned export below runs instead; `Err` propagates as a read failure rather than
        // degrading into a silent copy.
        let borrowed_len = tensor
            .with_host_read(|view| {
                if view.len() == single_len {
                    values.extend_from_slice(view);
                }
                view.len()
            })
            .map_err(|err| {
                GymnasiumError::ValueError(format!(
                    "Cannot read tensor values for worker {worker_index}: {err}"
                ))
            })?;
        if let Some(borrowed_len) = borrowed_len {
            if borrowed_len != single_len {
                return Err(GymnasiumError::ValueError(format!(
                    "Cannot batch tensor for worker {worker_index}: expected {single_len} values, \
                     got {borrowed_len}"
                )));
            }
            continue;
        }

        let tensor_values = tensor.to_vec().map_err(|err| {
            GymnasiumError::ValueError(format!(
                "Cannot read tensor values for worker {worker_index}: {err}"
            ))
        })?;
        if tensor_values.len() != single_len {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch tensor for worker {worker_index}: expected {single_len} values, got \
                 {}",
                tensor_values.len()
            )));
        }
        values.extend(tensor_values);
    }

    shape[0] = worker_count;
    T::from_shape_vec(&shape, values)
}

/// Split a batched tensor of shape `[num_envs, single_shape..]` into per-worker tensors.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] when `tensor`'s shape is not
/// `[num_envs, single_shape..]`, it is not contiguous, its values cannot be read or have the
/// wrong element count, or output storage cannot be reserved. Returns
/// [`GymnasiumError::SpaceError`] when the element count overflows `usize`. Propagates errors
/// from [`TensorLike::from_shape_vec`] when building each worker tensor.
pub fn split_batched_tensor<A, T>(
    tensor: &T,
    num_envs: usize,
    single_shape: &[usize],
) -> Result<Vec<T>>
where
    A: DType,
    T: TensorLike<A>,
{
    let shape_capacity = single_shape.len().checked_add(1).ok_or_else(|| {
        GymnasiumError::ValueError(
            "Cannot represent a batched shape with this tensor rank".to_string(),
        )
    })?;
    let mut expected_shape =
        space::try_reserve_space(shape_capacity, "a split batched tensor shape")?;
    expected_shape.push(num_envs);
    expected_shape.extend_from_slice(single_shape);
    if tensor.shape().as_ref() != expected_shape.as_slice() {
        return Err(GymnasiumError::ValueError(format!(
            "Batched tensor has wrong shape: expected {expected_shape:?}, got {:?}",
            tensor.shape()
        )));
    }
    if !tensor.is_contiguous() {
        return Err(GymnasiumError::ValueError(
            "Batched tensor must be contiguous".to_string(),
        ));
    }

    let single_len = num_elements(single_shape)?;
    let total_len = num_envs.checked_mul(single_len).ok_or_else(|| {
        GymnasiumError::SpaceError(format!(
            "Batched tensor element count overflows usize ({num_envs} * {single_len})"
        ))
    })?;
    let mut workers = space::try_reserve_space(num_envs, "split batched tensor outputs")?;

    // Borrowed-host fast path: carve the per-worker chunks directly out of the backend's storage,
    // paying one copy per chunk instead of a whole-tensor export plus a per-chunk copy. Tensor
    // construction deliberately happens after the provider guard is released. `Ok(None)` = no
    // sound borrowed path (owned export below); `Err` propagates.
    let borrowed_chunks = tensor
        .with_host_read(|view| {
            if view.len() != total_len {
                return Err(GymnasiumError::ValueError(format!(
                    "Batched tensor has wrong element count: expected {}, got {}",
                    total_len,
                    view.len()
                )));
            }
            let mut chunks = space::try_reserve_space(num_envs, "split batched tensor chunks")?;
            if single_len == 0 {
                chunks.resize_with(num_envs, Vec::new);
            } else {
                for chunk in view.chunks(single_len) {
                    let mut values =
                        space::try_reserve_space(chunk.len(), "a split batched tensor chunk")?;
                    values.extend_from_slice(chunk);
                    chunks.push(values);
                }
            }
            Ok(chunks)
        })
        .map_err(|err| {
            GymnasiumError::ValueError(format!("Batched tensor values are not available: {err}"))
        })?;
    if let Some(chunks) = borrowed_chunks {
        for chunk in chunks? {
            workers.push(T::from_shape_vec(single_shape, chunk)?);
        }
        return Ok(workers);
    }

    let values = tensor.to_vec().map_err(|err| {
        GymnasiumError::ValueError(format!("Batched tensor values are not available: {err}"))
    })?;
    if values.len() != total_len {
        return Err(GymnasiumError::ValueError(format!(
            "Batched tensor has wrong element count: expected {}, got {}",
            total_len,
            values.len()
        )));
    }

    if single_len == 0 {
        for _ in 0..num_envs {
            workers.push(T::from_shape_vec(single_shape, Vec::new())?);
        }
        return Ok(workers);
    }

    for chunk in values.chunks(single_len) {
        let mut chunk_values =
            space::try_reserve_space(chunk.len(), "a split batched tensor chunk")?;
        chunk_values.extend_from_slice(chunk);
        workers.push(T::from_shape_vec(single_shape, chunk_values)?);
    }
    Ok(workers)
}

pub(super) fn num_elements(shape: &[usize]) -> Result<usize> {
    space::checked_element_count(shape).ok_or_else(|| {
        GymnasiumError::SpaceError(format!(
            "Tensor shape element count overflows usize ({shape:?})"
        ))
    })
}
