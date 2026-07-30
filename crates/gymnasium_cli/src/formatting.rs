#[cfg(any(feature = "envs", feature = "python"))]
use gymnasium::TensorLike;

#[cfg(any(feature = "envs", feature = "python"))]
pub(super) fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
    A: TensorLike<T>,
{
    let shape = tensor.shape();
    let values = tensor
        .to_vec()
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
        .unwrap_or_else(|err| format!("<unavailable: {err}>"));

    format!("shape={:?} values={values}", shape.as_ref())
}
