//! Terminal-safe text for untrusted strings crossing a human-output boundary.
//!
//! Environment IDs, render text, file paths, and provider error messages can
//! all carry terminal control sequences or invisible format characters. These
//! helpers make every C0/C1/DEL code point and every Unicode format (Cf)
//! character, such as a bidi override, visible with Rust's standard character
//! escapes while leaving ordinary Unicode (including non-ASCII text)
//! unchanged. They are for human terminal sinks only; structured serializers
//! must retain original values.
//!
//! The widgets in this crate render their titles and labels verbatim, so a
//! caller that feeds them untrusted text escapes it here first.

/// Escapes every terminal control and format character, including LF, in `text`.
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

#[cfg(test)]
mod tests {
    use super::{
        escape_terminal_text, escape_terminal_text_preserving_newlines, is_format_character,
    };
    use std::iter;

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
    fn newline_preserving_escape_keeps_only_lf() {
        assert_eq!(
            escape_terminal_text_preserving_newlines("first\nsecond\r\u{1b}[31m\u{85}\u{7f}"),
            "first\nsecond\\r\\u{1b}[31m\\u{85}\\u{7f}"
        );
    }
}
