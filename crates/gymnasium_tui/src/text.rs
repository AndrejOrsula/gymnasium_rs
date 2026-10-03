//! Terminal-safe text for untrusted strings crossing a human-output boundary.
//!
//! Environment IDs, render text, file paths, and provider error messages can
//! all carry terminal control sequences. These helpers make every C0/C1/DEL
//! code point visible with Rust's standard character escapes while leaving
//! ordinary Unicode (including non-ASCII text) unchanged. They are for human
//! terminal sinks only; structured serializers must retain original values.
//!
//! The widgets in this crate render their titles and labels verbatim, so a
//! caller that feeds them untrusted text escapes it here first.

/// Escapes every terminal control character, including LF, in `text`.
#[must_use]
pub fn escape_terminal_text(text: &str) -> String {
    escape_terminal_text_with_newline_policy(text, false)
}

/// Escapes terminal controls while retaining LF as the line separator for
/// intentionally multiline human-readable output.
#[must_use]
pub fn escape_terminal_text_preserving_newlines(text: &str) -> String {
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

        let escaped = escape_terminal_text(&format!("prefix{controls}suffix-é中😀"));

        assert_eq!(escaped, format!("prefix{expected_controls}suffix-é中😀"));
        assert!(!escaped.chars().any(char::is_control));
        assert!(escaped.contains(r"\n"));
        assert!(escaped.contains(r"\u{1b}"), "ESC must be visible");
    }

    #[test]
    fn terminal_escape_preserves_printable_unicode_and_punctuation() {
        let text = "plain / unicode-é中😀 / slash\\\\ / quote\\\"";

        assert_eq!(escape_terminal_text(text), text);
        assert_eq!(escape_terminal_text_preserving_newlines(text), text);
    }

    #[test]
    fn newline_preserving_escape_keeps_only_lf() {
        assert_eq!(
            escape_terminal_text_preserving_newlines("first\nsecond\r\u{1b}[31m\u{85}\u{7f}"),
            "first\nsecond\\r\\u{1b}[31m\\u{85}\\u{7f}"
        );
    }
}
