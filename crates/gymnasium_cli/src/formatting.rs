use std::{fmt::Arguments, io};

#[cfg(feature = "arrow")]
use gymnasium::{ArrowIpcSummary, DatasetMetadata};
#[cfg(any(feature = "envs", feature = "arrow"))]
use std::collections::BTreeMap;
#[cfg(feature = "arrow")]
use std::collections::HashMap;
#[cfg(feature = "arrow")]
use std::path::Path;

/// Writes human output to stdout. A reader that has gone away (`gymnasium list | head -1`) is
/// not a command failure: the command still finishes, so a recording is still published, and
/// its remaining output is discarded. Any other write error panics, as `print!` does.
#[allow(dead_code, reason = "every caller is feature-gated")]
pub(super) fn write_stdout(arguments: Arguments<'_>) {
    use std::io::Write as _;

    if let Err(error) = io::stdout().lock().write_fmt(arguments)
        && error.kind() != io::ErrorKind::BrokenPipe
    {
        panic!("failed printing to stdout: {error}");
    }
}

/// Escapes terminal control characters in text that crosses a human-output
/// boundary.
///
/// Rust's standard character escapes make every C0/C1/DEL code point and every
/// Unicode format (Cf) character, such as a bidi override, visible while
/// leaving ordinary Unicode (including non-ASCII text) unchanged. This helper is
/// for human terminal sinks only; structured serializers must retain their
/// original values.
///
/// `gymnasium_tui::text` carries the same rule for the TUI's own render
/// intake. The TUI is an optional dependency here, so the CLI keeps its copy in
/// every build; a test pins the two to identical output when both are linked.
#[must_use]
pub(super) fn escape_terminal_text(text: &str) -> String {
    escape_terminal_text_with_newline_policy(text, false)
}

/// Escapes terminal controls while retaining LF as the line separator for
/// intentionally multiline human-readable output.
#[must_use]
pub(super) fn escape_terminal_text_preserving_newlines(text: &str) -> String {
    escape_terminal_text_with_newline_policy(text, true)
}

#[must_use]
fn escape_terminal_text_with_newline_policy(text: &str, preserve_newlines: bool) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        if preserve_newlines && character == '\n' {
            escaped.push(character);
        } else if character.is_control() || is_format_character(character) {
            escaped.extend(character.escape_default());
        } else {
            escaped.push(character);
        }
    }
    escaped
}

/// Whether `character` has Unicode general category Cf (format).
///
/// Format characters are invisible yet change how a terminal lays out the
/// surrounding text: bidi overrides and isolates (U+202A..U+202E,
/// U+2066..U+2069) can reorder a label so it spoofs other output, and
/// zero-width characters (U+200B, U+FEFF) hide differences between strings.
/// The standard library exposes no general-category query and no dependency in
/// the lockfile provides one, so this table lists every Cf code point from
/// Unicode 16.0 `DerivedGeneralCategory.txt` (170 code points). Escaping them
/// also splits emoji ZWJ sequences, an accepted cost for an untrusted sink.
const fn is_format_character(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

/// A resolved option map as `name=value` pairs in name order, comma-separated; `none` for a row
/// without options. The one text form of options in CLI output.
#[cfg(any(feature = "envs", feature = "arrow"))]
#[must_use]
pub(super) fn option_text(options: &BTreeMap<String, String>) -> String {
    if options.is_empty() {
        return "none".to_owned();
    }
    options
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Formats the human-readable summary shared by Arrow dataset inspection and watch mode.
#[cfg(feature = "arrow")]
#[must_use]
pub(super) fn format_arrow_summary(path: &Path, summary: &ArrowIpcSummary) -> String {
    use std::fmt::Write as _;

    let metadata = summary.metadata();
    let schema = metadata
        .get("gymnasium_rs.arrow_schema")
        .map_or("<missing>", String::as_str);
    let env_id = metadata
        .get("gymnasium_rs.env_id")
        .map_or("<missing>", String::as_str);
    let env_options = metadata
        .get("gymnasium_rs.dataset_metadata")
        .and_then(|encoded| serde_json::from_str::<DatasetMetadata>(encoded).ok())
        .map_or_else(
            || "none".to_owned(),
            |complete| option_text(complete.options()),
        );
    let dataset_name = metadata
        .get("gymnasium_rs.dataset_name")
        .map_or("<missing>", String::as_str);

    let mut rendered = String::new();
    let _ = writeln!(
        &mut rendered,
        "dataset: {}",
        escape_terminal_text(&path.to_string_lossy())
    );
    let _ = writeln!(&mut rendered, "format: arrow_ipc");
    let _ = writeln!(&mut rendered, "schema: {}", escape_terminal_text(schema));
    let _ = writeln!(&mut rendered, "env_id: {}", escape_terminal_text(env_id));
    let _ = writeln!(
        &mut rendered,
        "options: {}",
        escape_terminal_text(&env_options)
    );
    let _ = writeln!(
        &mut rendered,
        "dataset_name: {}",
        escape_terminal_text(dataset_name)
    );
    // The recorded world is part of the dataset's identity: a run whose environment parameters
    // were not the defaults is otherwise indistinguishable from one whose were, so the summary
    // surfaces the recorder's `env_params` tag next to the environment ID.
    if let Some(env_params) = recorded_env_params(metadata) {
        let _ = writeln!(
            &mut rendered,
            "env_params: {}",
            escape_terminal_text(&env_params)
        );
    }
    let _ = writeln!(&mut rendered, "batches: {}", summary.num_batches());
    let _ = writeln!(&mut rendered, "rows: {}", summary.num_rows());
    let _ = writeln!(&mut rendered, "reset_rows: {}", summary.num_reset_rows());
    let _ = writeln!(
        &mut rendered,
        "transition_rows: {}",
        summary.num_transition_rows()
    );
    let _ = writeln!(&mut rendered, "columns: {}", summary.columns().len());
    for column in summary.columns() {
        let _ = writeln!(
            &mut rendered,
            "{}",
            escape_terminal_text(&format!(
                "column: {} type={:?} nullable={}",
                column.name(),
                column.data_type(),
                column.nullable()
            ))
        );
    }

    rendered
}

/// Reads the recorder's `env_params` tag from the complete metadata record.
#[cfg(feature = "arrow")]
#[must_use]
fn recorded_env_params(metadata: &HashMap<String, String>) -> Option<String> {
    let complete = metadata.get("gymnasium_rs.dataset_metadata")?;
    let parsed: DatasetMetadata = serde_json::from_str(complete).ok()?;
    parsed.tags().get("env_params").cloned()
}

#[cfg(any(feature = "envs", feature = "python"))]
use gymnasium::{DType, Env, GymnasiumResult, TensorLike};
#[cfg(any(feature = "envs", feature = "python"))]
use std::fmt::{Debug, Display};

#[cfg(any(feature = "envs", feature = "python"))]
pub(super) fn render_text_if_available<E: Env>(env: &mut E) -> GymnasiumResult<()> {
    let output = env.render()?;
    if let Some(text) = output.as_text()
        && !text.is_empty()
    {
        outln!("{}", escape_terminal_text_preserving_newlines(text));
    }
    Ok(())
}

#[cfg(any(feature = "envs", feature = "python"))]
#[must_use]
pub(super) fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: DType + Debug,
    A: TensorLike<T>,
{
    fn preview<T: Debug>(values: &[T]) -> String {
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
        Ok(None) => tensor.to_vec().map_or_else(
            |err| unavailable_tensor_values(&err),
            |values| preview(&values),
        ),
        Err(err) => unavailable_tensor_values(&err),
    };

    format!(
        "shape={:?} values={}",
        shape.as_ref(),
        escape_terminal_text(&values)
    )
}

#[cfg(any(feature = "envs", feature = "python"))]
#[must_use]
fn unavailable_tensor_values(error: &impl Display) -> String {
    format!(
        "<unavailable: {}>",
        escape_terminal_text(&error.to_string())
    )
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::{
        escape_terminal_text, escape_terminal_text_preserving_newlines, is_format_character,
    };
    #[cfg(feature = "ratatui")]
    use gymnasium_tui::text;

    #[test]
    fn terminal_escape_covers_all_c0_c1_and_del_boundaries() {
        let controls = (0..=0x1f)
            .chain(0x80..=0x9f)
            .chain(iter::once(0x7f))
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
    fn terminal_escape_makes_unicode_format_characters_visible() {
        let cases = [
            ("\u{202e}", r"\u{202e}"),
            ("\u{2066}", r"\u{2066}"),
            ("\u{2067}", r"\u{2067}"),
            ("\u{2068}", r"\u{2068}"),
            ("\u{2069}", r"\u{2069}"),
            ("\u{200b}", r"\u{200b}"),
            ("\u{feff}", r"\u{feff}"),
            ("dataset-\u{202e}lmth.exe", r"dataset-\u{202e}lmth.exe"),
        ];

        for (input, expected) in cases {
            assert_eq!(escape_terminal_text(input), expected, "{input:?}");
            assert_eq!(
                escape_terminal_text_preserving_newlines(input),
                expected,
                "{input:?}"
            );
        }
    }

    #[test]
    fn format_character_table_matches_unicode_cf_boundaries() {
        let format_count = (0..=0x10_ffff_u32)
            .filter_map(char::from_u32)
            .filter(|&character| is_format_character(character))
            .count();
        assert_eq!(format_count, 170, "Unicode 16.0 lists 170 Cf code points");

        for character in [
            '\u{ad}',
            '\u{600}',
            '\u{605}',
            '\u{200f}',
            '\u{202a}',
            '\u{2064}',
            '\u{206f}',
            '\u{fffb}',
            '\u{1343f}',
            '\u{e0001}',
            '\u{e007f}',
        ] {
            assert!(is_format_character(character), "{character:?}");
        }
        // Neighbours in other categories: Zs, unassigned, Zs, So, Mn.
        for character in ['\u{200a}', '\u{2065}', '\u{202f}', '\u{fffc}', '\u{e0100}'] {
            assert!(!is_format_character(character), "{character:?}");
        }
    }

    #[test]
    fn terminal_escape_leaves_ordinary_non_ascii_text_unchanged() {
        for text in ["é", "日本", "naïve café", "Ελληνικά", "עברית", "😀"] {
            assert_eq!(escape_terminal_text(text), text);
            assert_eq!(escape_terminal_text_preserving_newlines(text), text);
        }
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

        use gymnasium::{GymnasiumError, GymnasiumResult, TensorLike};

        struct FailingTensor {
            borrowed_error: bool,
        }

        impl TensorLike<f32> for FailingTensor {
            fn shape(&self) -> Cow<'_, [usize]> {
                Cow::Owned(vec![1])
            }

            fn from_shape_vec(_shape: &[usize], _data: Vec<f32>) -> GymnasiumResult<Self> {
                Ok(Self {
                    borrowed_error: false,
                })
            }

            fn is_contiguous(&self) -> bool {
                true
            }

            fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
                Ok(())
            }

            fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
                Err(GymnasiumError::TypeError(
                    "provider failed\u{1b}[31m\r\u{85}".to_string(),
                ))
            }

            fn with_host_read<R>(
                &self,
                _f: impl FnOnce(&[f32]) -> R,
            ) -> GymnasiumResult<Option<R>> {
                if self.borrowed_error {
                    Err(GymnasiumError::TypeError(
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

    #[cfg(feature = "ratatui")]
    #[test]
    fn cli_escaping_matches_the_tui_render_intake() {
        let samples = (0..=0x10_ffff_u32)
            .filter_map(char::from_u32)
            .map(String::from)
            .chain(iter::once(
                "frame\nnext\r\u{1b}[31m\u{85}\u{7f}\u{202e}\u{2066}-é中😀".to_string(),
            ));

        for sample in samples {
            let sample = sample.as_str();
            assert_eq!(
                escape_terminal_text(sample),
                text::escape_terminal_text(sample),
                "{sample:?}"
            );
            assert_eq!(
                escape_terminal_text_preserving_newlines(sample),
                text::escape_terminal_text_preserving_newlines(sample),
                "{sample:?}"
            );
        }
    }
}
