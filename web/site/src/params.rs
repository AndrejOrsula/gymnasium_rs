//! Parameter-value rules for values arriving from JavaScript numbers, and the all-or-nothing
//! per-lane parameter write.

use gymnasium::{GymnasiumError, GymnasiumResult, InfoValue, ParamKind, ParamSchema};

use crate::SweepAxis;

/// Centre of `cell` out of `cells` cells along `axis`.
pub(crate) fn axis_value(axis: &SweepAxis<'_>, log: bool, cell: usize, cells: usize) -> f64 {
    let t = (cell as f64 + 0.5) / cells as f64;
    if log {
        (axis.low.ln() + t * (axis.high / axis.low).ln()).exp()
    } else {
        axis.low + t * (axis.high - axis.low)
    }
}

/// The canonical name of `name` (which may be an alias) and its typed value for a JavaScript
/// number. Integer fields take integers and boolean fields 0 or 1; anything else, NaN included,
/// is refused rather than converted.
///
/// This deliberately does not delegate to `ParamField::check`/`encode`: the page refuses
/// integers of magnitude 2^53 or more, which a JavaScript number cannot hold exactly, and its
/// refusal text (`"{name} takes {kind} values, got {value}"`) is what the page shows. The core
/// rule accepts every exactly representable `i64` and words its errors differently. Domain
/// checks are not repeated here; the environments apply the core rule when the value is written.
pub(crate) fn param_value(
    schema: ParamSchema,
    name: &str,
    value: f64,
) -> GymnasiumResult<(&'static str, InfoValue)> {
    let field = schema
        .field(name)
        .ok_or_else(|| GymnasiumError::ValueError(format!("unknown parameter {name:?}")))?;
    let kind = field.kind;
    let refuse = || {
        GymnasiumError::ValueError(format!(
            "{name} takes {} values, got {value}",
            kind.as_str()
        ))
    };
    let value = match kind {
        ParamKind::I64 if value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 => {
            InfoValue::I64(value as i64)
        }
        ParamKind::Bool if value.fract() == 0.0 && (0.0..=1.0).contains(&value) => {
            InfoValue::Bool(value > 0.0)
        }
        ParamKind::F64 if value.is_finite() => InfoValue::F64(value),
        _ => return Err(refuse()),
    };
    Ok((field.name, value))
}

/// Write lanes `0..lanes` in order, or at the first refusal restore every lane already written
/// and return that refusal. `snapshot` runs just before each lane's `write` and captures what
/// `restore` needs. Every earlier lane is restored even when one restore fails; the error then
/// reads `"{refusal}; {restore_failed} lane {i}: {failure}; ..."`, naming the lanes left changed.
pub(crate) fn write_lanes_all_or_nothing<T: ?Sized, S>(
    target: &mut T,
    lanes: usize,
    mut snapshot: impl FnMut(&T, usize) -> GymnasiumResult<S>,
    mut write: impl FnMut(&mut T, usize) -> GymnasiumResult<()>,
    mut restore: impl FnMut(&mut T, usize, &S) -> GymnasiumResult<()>,
    restore_failed: &str,
) -> GymnasiumResult<()> {
    let mut previous = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let before = snapshot(target, lane)?;
        if let Err(error) = write(target, lane) {
            let stuck: Vec<String> = previous
                .iter()
                .enumerate()
                .filter_map(|(prior, before)| {
                    restore(target, prior, before)
                        .err()
                        .map(|rollback| format!("lane {prior}: {rollback}"))
                })
                .collect();
            if stuck.is_empty() {
                return Err(error);
            }
            return Err(GymnasiumError::ValueError(format!(
                "{error}; {restore_failed} {}",
                stuck.join("; ")
            )));
        }
        previous.push(before);
    }
    Ok(())
}
