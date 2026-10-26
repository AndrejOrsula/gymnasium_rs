use gymnasium::{RenderMode, VectorAutoResetMode};

use crate::formatting;

pub(crate) fn parse_render_mode(value: &str) -> Result<RenderMode, String> {
    use std::str::FromStr;

    RenderMode::from_str(value)
        .map_err(|()| formatting::escape_terminal_text(&format!("invalid render mode '{value}'")))
}

pub(crate) fn parse_vector_auto_reset_mode(value: &str) -> Result<VectorAutoResetMode, String> {
    match value {
        "next_step" => Ok(VectorAutoResetMode::NextStep),
        "same_step" => Ok(VectorAutoResetMode::SameStep),
        "disabled" => Ok(VectorAutoResetMode::Disabled),
        _ => Err(formatting::escape_terminal_text(&format!(
            "invalid vector autoreset mode '{value}'; expected next_step, same_step, or disabled"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_python_style_render_mode_aliases() {
        assert_eq!(
            parse_render_mode("rgb_array")
                .expect("known render mode alias must parse")
                .to_string(),
            "rgb_array"
        );
        assert_eq!(
            parse_render_mode("text").expect("known text render mode must parse"),
            RenderMode::Text
        );
    }
}
