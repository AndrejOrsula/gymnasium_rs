#[cfg(any(feature = "envs", feature = "python"))]
use gymnasium::TensorLike;

#[cfg(any(feature = "envs", feature = "python"))]
pub(super) fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
    A: TensorLike<T>,
{
    let shape = tensor.shape();
    // SAFETY: `tensor` is a shared reference exclusively borrowed by this call, used only
    // for this synchronous formatting read; no other handle to the same underlying buffer
    // is created or used here.
    let values = unsafe { tensor.as_slice() }
        .map(|values| {
            let preview = values
                .iter()
                .take(6)
                .map(|value| format!("{value:?}"))
                .collect::<Vec<_>>()
                .join(", ");
            if values.len() > 6 {
                format!("[{preview}, ...]")
            } else {
                format!("[{preview}]")
            }
        })
        .unwrap_or_else(|| "<non-contiguous>".to_string());

    format!("shape={:?} values={values}", shape.as_ref())
}
