#[cfg(any(feature = "envs", feature = "python"))]
use gymnasium::TensorLike;

#[cfg(any(feature = "envs", feature = "python"))]
pub(super) fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
    A: TensorLike<T>,
{
    let shape = tensor.shape();
    // SAFETY: `TensorLike::as_slice`'s contract is about the backing buffer, not the Rust
    // borrow of `tensor` (the borrow checker already guarantees that). For this immutable
    // read the operative requirement is that no other code writes to that buffer while the
    // returned slice is alive (concurrent readers are harmless). That holds here: the slice
    // never escapes -- it is read synchronously into `preview` and dropped before this
    // function returns -- and within that window this single-threaded formatting path does
    // not yield to any native or foreign-language (e.g. Python) code that could mutate the
    // buffer.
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
