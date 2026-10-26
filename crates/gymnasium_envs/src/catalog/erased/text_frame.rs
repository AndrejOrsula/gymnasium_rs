//! The text-frame conversion capability policy behind every erased `render_text*` door.

use gymnasium_core::{GymnasiumResult, RenderOutput};

use crate::catalog::unsupported_capability;

/// Convert one typed render output into its text frame.
///
/// Non-text output is a capability error instead of a silent empty string:
/// typed values such as scenes are preserved on [`Env::render`](gymnasium_core::Env::render) until a caller
/// explicitly asks for text, and a caller that asks for text from an
/// environment whose configured render mode produces none gets an exact
/// diagnostic. The failed conversion only discards the returned render value;
/// it never mutates environment state.
pub(super) fn text_frame(environment_id: &str, output: RenderOutput) -> GymnasiumResult<String> {
    let RenderOutput::Text(text) = output else {
        return Err(unsupported_capability(
            environment_id,
            text_conversion_capability(&output),
        ));
    };
    Ok(text)
}

/// Exact per-kind capability description for a failed text conversion. Each
/// message names the produced render output, the fix, and that no environment
/// state was mutated.
const fn text_conversion_capability(output: &RenderOutput) -> &'static str {
    match output {
        RenderOutput::None => {
            "text conversion of its 'none' render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
        RenderOutput::RgbArray { .. } => {
            "text conversion of its 'rgb_array' render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
        RenderOutput::Scene(_) => {
            "text conversion of its typed 'scene' render output; read the scene through render() \
             or construct it with a text-producing render mode ('ansi' or 'human'). The render \
             output was discarded and no environment state was mutated"
        }
        RenderOutput::Opaque(_) => {
            "text conversion of its opaque provider render output; construct it with a \
             text-producing render mode ('ansi' or 'human'). The render output was discarded and \
             no environment state was mutated"
        }
        RenderOutput::Text(_) => generic_text_conversion_capability(),
        _ => {
            "text conversion of its non-text render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
    }
}

const fn generic_text_conversion_capability() -> &'static str {
    "text conversion of its non-text render output; construct it with a text-producing \
     render mode ('ansi' or 'human'). The render output was discarded and no environment \
     state was mutated"
}
