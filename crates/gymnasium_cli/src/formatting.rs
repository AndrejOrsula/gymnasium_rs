#[cfg(any(feature = "envs", feature = "python"))]
use gymnasium::TensorLike;

#[cfg(any(feature = "envs", feature = "python"))]
pub(super) fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
    A: TensorLike<T>,
{
    fn preview<T: std::fmt::Debug>(values: &[T]) -> String {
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
    }

    let shape = tensor.shape();
    // Borrowed-host fast path: render straight from the backend's storage. `Ok(None)` means no
    // sound borrowed path, so fall back to the owned export; an `Err` is a detected aliasing
    // conflict and is reported, never retried as a copy.
    let values = match tensor.with_host_read(preview) {
        Ok(Some(rendered)) => rendered,
        Ok(None) => tensor
            .to_vec()
            .map(|values| preview(&values))
            .unwrap_or_else(|err| format!("<unavailable: {err}>")),
        Err(err) => format!("<unavailable: {err}>"),
    };

    format!("shape={:?} values={values}", shape.as_ref())
}
