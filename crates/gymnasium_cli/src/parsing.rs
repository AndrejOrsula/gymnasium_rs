use std::str::FromStr;

use gymnasium::{RenderMode, VectorAutoResetMode};

use crate::formatting::escape_terminal_text;

pub(crate) fn parse_render_mode(value: &str) -> Result<RenderMode, String> {
    RenderMode::from_str(value)
        .map_err(|()| escape_terminal_text(&format!("invalid render mode '{value}'")))
}

pub(crate) fn parse_vector_auto_reset_mode(value: &str) -> Result<VectorAutoResetMode, String> {
    match value {
        "next_step" => Ok(VectorAutoResetMode::NextStep),
        "same_step" => Ok(VectorAutoResetMode::SameStep),
        "disabled" => Ok(VectorAutoResetMode::Disabled),
        _ => Err(escape_terminal_text(&format!(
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
            parse_render_mode("rgb_array").unwrap().to_string(),
            "rgb_array"
        );
        assert_eq!(parse_render_mode("text").unwrap(), RenderMode::Text);
    }
}
