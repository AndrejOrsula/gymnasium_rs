/// Escapes terminal control characters in text that crosses a human-output
/// boundary.
///
/// Rust's standard character escapes make every C0/C1/DEL code point visible
/// while leaving ordinary Unicode (including non-ASCII text) unchanged. This
/// helper is for human terminal sinks only; structured serializers must retain
/// their original values.
pub(super) fn escape_terminal_text(text: &str) -> String {
    escape_terminal_text_with_newline_policy(text, false)
}

/// Escapes terminal controls while retaining LF as the line separator for
/// intentionally multiline human-readable render output.
#[cfg_attr(not(any(feature = "envs", feature = "python")), allow(dead_code))]
pub(super) fn escape_terminal_text_preserving_newlines(text: &str) -> String {
    escape_terminal_text_with_newline_policy(text, true)
}

fn escape_terminal_text_with_newline_policy(text: &str, preserve_newlines: bool) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        if preserve_newlines && character == '\n' {
            escaped.push(character);
        } else if character.is_control() {
            escaped.extend(character.escape_default());
        } else {
            escaped.push(character);
        }
    }
    escaped
}

#[cfg(any(feature = "envs", feature = "python"))]
use gymnasium::{Env, GymnasiumResult, TensorLike};

#[cfg(any(feature = "envs", feature = "python"))]
pub(super) fn render_text_if_available<E: Env>(env: &mut E) -> GymnasiumResult<()> {
    let output = env.render()?;
    if let Some(text) = output.as_text() {
        if !text.is_empty() {
            println!("{}", escape_terminal_text_preserving_newlines(text));
        }
    }
    Ok(())
}

#[cfg(any(feature = "envs", feature = "python"))]
pub(super) fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
    A: TensorLike<T>,
{
    fn preview<T: std::fmt::Debug>(values: &[T]) -> String {
        use std::fmt::Write as _;

        // One buffer for the whole preview: the previous form allocated a `String`
        // per value plus a `Vec` plus the joined result.
        let mut preview = String::from("[");
        for (index, value) in values.iter().take(6).enumerate() {
            if index != 0 {
                preview.push_str(", ");
            }
            let _ = write!(preview, "{value:?}");
        }
        if values.len() > 6 {
            preview.push_str(", ...");
        }
        preview.push(']');
        preview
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
            .unwrap_or_else(|err| unavailable_tensor_values(&err)),
        Err(err) => unavailable_tensor_values(&err),
    };

    format!(
        "shape={:?} values={}",
        shape.as_ref(),
        escape_terminal_text(&values)
    )
}

#[cfg(any(feature = "envs", feature = "python"))]
fn unavailable_tensor_values(error: &impl std::fmt::Display) -> String {
    format!(
        "<unavailable: {}>",
        escape_terminal_text(&error.to_string())
    )
}

#[cfg(test)]
mod tests {
    use super::{escape_terminal_text, escape_terminal_text_preserving_newlines};

    #[test]
    fn terminal_escape_covers_all_c0_c1_and_del_boundaries() {
        let controls = (0..=0x1f)
            .chain(0x80..=0x9f)
            .chain(std::iter::once(0x7f))
            .map(|code| char::from_u32(code).expect("test code point is valid"))
            .collect::<String>();
        let expected_controls = controls
            .chars()
            .flat_map(char::escape_default)
            .collect::<String>();

        let input = format!("prefix{controls}suffix-é中😀");
        let escaped = escape_terminal_text(&input);

        assert_eq!(escaped, format!("prefix{expected_controls}suffix-é中😀"));
        assert!(!escaped.chars().any(char::is_control));
        assert!(escaped.contains(r"\t"));
        assert!(escaped.contains(r"\n"));
        assert!(escaped.contains(r"\r"));
        assert!(escaped.contains(r"\u{8}"), "backspace must be visible");
        assert!(escaped.contains(r"\u{1b}"), "ESC must be visible");
        assert!(escaped.contains(r"\u{7f}"), "DEL must be visible");
        assert!(escaped.contains(r"\u{80}"), "C1 must be visible");
        assert!(escaped.contains(r"\u{9f}"), "C1 must be visible");
    }

    #[test]
    fn terminal_escape_preserves_printable_unicode_and_punctuation() {
        let text = "plain / unicode-é中😀 / slash\\\\ / quote\\\"";

        assert_eq!(escape_terminal_text(text), text);
    }

    #[test]
    fn render_escape_preserves_lf_but_escapes_other_controls() {
        let text = "first\nsecond\r\u{1b}[31m\u{85}\u{7f}";

        assert_eq!(
            escape_terminal_text_preserving_newlines(text),
            "first\nsecond\\r\\u{1b}[31m\\u{85}\\u{7f}"
        );
    }

    #[cfg(any(feature = "envs", feature = "python"))]
    #[test]
    fn tensor_read_errors_are_terminal_safe() {
        use std::borrow::Cow;

        struct FailingTensor {
            borrowed_error: bool,
        }

        impl gymnasium::TensorLike<f32> for FailingTensor {
            fn shape(&self) -> Cow<'_, [usize]> {
                Cow::Owned(vec![1])
            }

            fn from_shape_vec(
                _shape: &[usize],
                _data: Vec<f32>,
            ) -> gymnasium::GymnasiumResult<Self> {
                Ok(Self {
                    borrowed_error: false,
                })
            }

            fn is_contiguous(&self) -> bool {
                true
            }

            fn ensure_contiguous(&mut self) -> gymnasium::GymnasiumResult<()> {
                Ok(())
            }

            fn to_vec(&self) -> gymnasium::GymnasiumResult<Vec<f32>> {
                Err(gymnasium::GymnasiumError::TypeError(
                    "provider failed\u{1b}[31m\r\u{85}".to_string(),
                ))
            }

            fn with_host_read<R>(
                &self,
                _f: impl FnOnce(&[f32]) -> R,
            ) -> gymnasium::GymnasiumResult<Option<R>> {
                if self.borrowed_error {
                    Err(gymnasium::GymnasiumError::TypeError(
                        "borrowed provider failed\u{1b}[32m\r\u{86}".to_string(),
                    ))
                } else {
                    Ok(None)
                }
            }
        }

        let owned_summary = super::summarize_tensor::<f32, FailingTensor>(&FailingTensor {
            borrowed_error: false,
        });
        assert!(
            owned_summary.contains(r"<unavailable: Type error: provider failed\u{1b}[31m\r\u{85}>"),
            "{owned_summary}"
        );
        assert!(
            owned_summary
                .chars()
                .all(|character| !character.is_control()),
            "summary contains a terminal control: {owned_summary:?}"
        );

        let borrowed_summary = super::summarize_tensor::<f32, FailingTensor>(&FailingTensor {
            borrowed_error: true,
        });
        assert!(
            borrowed_summary
                .contains(r"<unavailable: Type error: borrowed provider failed\u{1b}[32m\r\u{86}>"),
            "{borrowed_summary}"
        );
        assert!(
            borrowed_summary
                .chars()
                .all(|character| !character.is_control()),
            "summary contains a terminal control: {borrowed_summary:?}"
        );
    }
}
