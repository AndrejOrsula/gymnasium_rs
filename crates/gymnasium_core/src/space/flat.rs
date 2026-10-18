//! Flattening helpers for fixed numeric spaces.
//!
//! `DictSpace` uses its declared entry order. Python Gymnasium's default
//! `Dict` sorts keys when constructed from a plain mapping, so callers that
//! compare flattened values must construct both spaces with the same order.
//!
//! A text space flattens like Gymnasium's `Text`: one character index per
//! position up to `max_len`, padded with the charset size. Indices follow the
//! sorted charset (`0-9`, then `A-Z`, then `a-z`), the order Gymnasium uses from
//! `b415c4203` on; Gymnasium 1.3.0 orders its default charset by string hash, so
//! its indices change with `PYTHONHASHSEED`.
//!
//! Every function returns [`GymnasiumResult`](crate::GymnasiumResult). A space
//! without a fixed numeric flattening (external or batch spaces, or a text space
//! inside a tuple or dict) or with a flattened dimension that overflows `usize` is a
//! [`GymnasiumError::SpaceError`]; a malformed value or a failed allocation is a
//! [`GymnasiumError::ValueError`]; tensor errors propagate unchanged. Outputs are
//! reserved fallibly, so a space too large to materialize returns an error
//! instead of panicking.

use crate::space::{AlphanumericSpace, BoxSpace, TextAlphabet};
use crate::space::{DictSpace, DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace, TupleSpace};
use crate::{
    GymnasiumError, Result,
    backend::{DType, TensorLike},
    space::{Space, SpaceSemantics, checked_element_count, try_reserve_space},
};
use num_traits::{FromPrimitive, One, ToPrimitive, Zero};

/// Numeric tensor element supported by flat conversions.
pub trait FlatElement:
    DType + Copy + PartialOrd + ToPrimitive + FromPrimitive + Zero + One
{
}

/// Backend-independent description of a space used by [`flatdim`] and
/// [`flatten_space`].
pub trait FlatSpace {
    /// Element type of the original space.
    type Element: DType;

    /// Return the membership semantics needed by flat conversions.
    fn flat_semantics(&self) -> SpaceSemantics<Self::Element>;
}

impl FlatSpace for DiscreteSpace {
    type Element = usize;
    fn flat_semantics(&self) -> SpaceSemantics<usize> {
        SpaceSemantics::Discrete {
            n: self.end() - self.start(),
            start: self.start(),
        }
    }
}

impl FlatSpace for MultiBinarySpace {
    type Element = u8;
    fn flat_semantics(&self) -> SpaceSemantics<u8> {
        SpaceSemantics::MultiBinary {
            count: self.num_elements(),
            shape: self.shape().to_vec(),
        }
    }
}

impl<V> FlatSpace for MultiDiscreteSpace<V>
where
    V: DType + rand::distr::uniform::SampleUniform + num_traits::PrimInt + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type Element = V;
    fn flat_semantics(&self) -> SpaceSemantics<V> {
        SpaceSemantics::MultiDiscrete {
            shape: self.shape().to_vec(),
            nvec: self.nvec().to_vec(),
            start: self.start().to_vec(),
        }
    }
}

impl<V> FlatSpace for BoxSpace<V>
where
    V: DType + rand::distr::uniform::SampleUniform + PartialOrd + std::fmt::Debug + Copy,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type Element = V;
    fn flat_semantics(&self) -> SpaceSemantics<V> {
        SpaceSemantics::Box {
            shape: self.shape().to_vec(),
            bounds: self.bounds().clone(),
        }
    }
}

impl<A: DType, T: TensorLike<A>> FlatSpace for TupleSpace<A, T> {
    type Element = A;
    fn flat_semantics(&self) -> SpaceSemantics<A> {
        SpaceSemantics::Tuple {
            members: self.iter().map(Space::semantics).collect(),
        }
    }
}

impl<A: DType, T: TensorLike<A>> FlatSpace for DictSpace<A, T> {
    type Element = A;
    fn flat_semantics(&self) -> SpaceSemantics<A> {
        SpaceSemantics::Dict {
            entries: self
                .iter()
                .map(|(key, member)| (key.to_owned(), member.semantics()))
                .collect(),
        }
    }
}

impl<V> FlatSpace for AlphanumericSpace<V>
where
    V: DType
        + rand::distr::uniform::SampleUniform
        + num_traits::PrimInt
        + num_traits::ConstZero
        + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type Element = V;
    fn flat_semantics(&self) -> SpaceSemantics<V> {
        SpaceSemantics::Text {
            min_len: self.min_len(),
            max_len: self.max_len(),
            alphabet: TextAlphabet::AsciiAlphanumeric,
        }
    }
}
impl<T> FlatElement for T where
    T: DType + Copy + PartialOrd + ToPrimitive + FromPrimitive + Zero + One
{
}

/// Return the flattened element count of a supported fixed space.
///
/// # Errors
///
/// Returns [`GymnasiumError::SpaceError`] if the space (or a composite member)
/// is a nested text, external-shape, or batch space, a `MultiDiscrete` count
/// does not fit `usize`, or the total dimension overflows `usize`.
pub fn flatdim<S: FlatSpace>(space: &S) -> Result<usize>
where
    S::Element: ToPrimitive,
{
    match space.flat_semantics() {
        SpaceSemantics::Text { max_len, .. } => Ok(max_len),
        semantics => flatdim_semantics(&semantics),
    }
}

/// Flatten a value to a rank-one tensor, one-hot encoding discrete values.
///
/// Like Python Gymnasium's `flatten`, this is a layout conversion rather than a
/// membership test: `Box` and `MultiBinary` elements are copied unchanged, so
/// out-of-bounds, NaN, or non-binary values flatten successfully. The value must
/// have the space's shape. Only one-hot encoding needs a range check: each
/// `Discrete` and `MultiDiscrete` element must lie inside its declared range.
///
/// A text value is a rank-one tensor of at most `max_len` alphanumeric character codes, of any
/// length (the minimum length is not enforced, as in Gymnasium).
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] if `value` does not have the space's
/// shape (a text value must be rank one with at most `max_len` ASCII
/// alphanumeric codes), a `Discrete` or `MultiDiscrete` element lies outside
/// its range, or the output cannot be allocated. Returns
/// [`GymnasiumError::SpaceError`] under the conditions of [`flatdim`] or if the
/// text charset size does not fit the element type. Propagates tensor errors
/// from [`TensorLike::to_vec`] and [`TensorLike::from_vec`].
pub fn flatten<A: FlatElement, T: TensorLike<A>, S: Space<A, T>>(
    space: &S,
    value: &T,
) -> Result<T> {
    let semantics = space.semantics();
    if let SpaceSemantics::Text { max_len, .. } = semantics {
        return T::from_vec(flatten_text(max_len, value)?);
    }
    let actual = value.shape();
    if actual.as_ref() != space.shape() {
        return Err(invalid_value(format!(
            "expected shape {:?}, got {:?}",
            space.shape(),
            actual.as_ref()
        )));
    }
    let dim = flatdim_semantics(&semantics)?;
    let values = value.to_vec()?;
    if let SpaceSemantics::Box { shape, .. } | SpaceSemantics::MultiBinary { shape, .. } =
        &semantics
    {
        let n = checked_element_count(shape).ok_or_else(dimension_overflow)?;
        if values.len() != n {
            return Err(invalid_value(format!(
                "expected {n} source values, got {}",
                values.len()
            )));
        }
        return T::from_vec(values);
    }
    let mut output = try_reserve_space(dim, "flattened values")?;
    flatten_into(&semantics, &values, &mut output)?;
    T::from_vec(output)
}

/// Reverse [`flatten`] for values that contain a valid one-hot encoding.
///
/// A flattened text value yields the characters of every index below the charset size, in order,
/// skipping the padding index wherever it appears, as Gymnasium does; an index outside the
/// flattened box `[0, charset size]` is refused where Gymnasium would skip it or index from the
/// end.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] if `value` does not hold exactly the
/// flattened dimension of elements, a one-hot segment is all zero (otherwise
/// its first non-zero entry selects the index), a decoded index does not fit
/// the element type, a flattened text index lies outside `[0, 62]`, or the
/// output cannot be allocated. Returns [`GymnasiumError::SpaceError`] under the
/// conditions of [`flatdim`]. Propagates tensor errors from
/// [`TensorLike::to_vec`] and [`TensorLike::from_shape_vec`].
pub fn unflatten<A: FlatElement, T: TensorLike<A>, S: Space<A, T>>(
    space: &S,
    value: &T,
) -> Result<T> {
    let semantics = space.semantics();
    if let SpaceSemantics::Text { max_len, .. } = semantics {
        let output = unflatten_text(max_len, &value.to_vec()?)?;
        return T::from_shape_vec(&[output.len()], output);
    }
    let expected = flatdim_semantics(&semantics)?;
    let values = value.to_vec()?;
    if values.len() != expected {
        return Err(invalid_value(format!(
            "expected {expected} flattened values, got {}",
            values.len()
        )));
    }
    if matches!(
        &semantics,
        SpaceSemantics::Box { .. } | SpaceSemantics::MultiBinary { .. }
    ) {
        return T::from_shape_vec(space.shape(), values);
    }
    let mut output = try_reserve_space(native_dim(&semantics)?, "unflattened values")?;
    unflatten_into(&semantics, &values, &mut output)?;
    T::from_shape_vec(space.shape(), output)
}

/// Construct the flattened equivalent as a one-dimensional `BoxSpace`.
///
/// Discrete, `MultiDiscrete`, and `MultiBinary` components become `[0, 1]`
/// bounds; `Box` components keep their element bounds; a text space becomes
/// `max_len` elements bounded by `[0, charset size]`. The result always uses
/// independent bounds. Every bound vector is reserved fallibly, so a space too
/// large to materialize returns [`GymnasiumError::ValueError`] instead of
/// panicking.
///
/// # Errors
///
/// Returns [`GymnasiumError::SpaceError`] under the conditions of [`flatdim`] or
/// if the text charset size does not fit the element type, and
/// [`GymnasiumError::ValueError`] if the bound vector cannot be allocated.
/// Propagates errors from [`BoxSpace::new_independent_bounds`].
pub fn flatten_space<S: FlatSpace>(space: &S) -> Result<BoxSpace<S::Element>>
where
    S::Element: FlatElement + rand::distr::uniform::SampleUniform + std::fmt::Debug,
    <S::Element as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    let semantics = space.flat_semantics();
    if let SpaceSemantics::Text { max_len, .. } = semantics {
        let padding = S::Element::from_usize(TEXT_CHARSET_SIZE)
            .ok_or_else(|| unsupported("text charset size does not fit the element type"))?;
        let mut bounds = try_reserve_space(max_len, "flattened space bounds")?;
        bounds.extend(std::iter::repeat_n((S::Element::zero(), padding), max_len));
        return BoxSpace::new_independent_bounds(vec![max_len], bounds);
    }
    let dim = flatdim_semantics(&semantics)?;
    let mut bounds = try_reserve_space(dim, "flattened space bounds")?;
    push_flat_bounds(&semantics, &mut bounds)?;
    BoxSpace::new_independent_bounds(vec![dim], bounds)
}

/// Size of the ASCII-alphanumeric charset, which is also the flattened text padding index.
const TEXT_CHARSET_SIZE: usize = 62;

/// Index of an ASCII-alphanumeric character in the sorted charset `0-9`, `A-Z`, `a-z`.
fn text_char_index(code: u8) -> Option<usize> {
    match code {
        b'0'..=b'9' => Some(usize::from(code - b'0')),
        b'A'..=b'Z' => Some(10 + usize::from(code - b'A')),
        b'a'..=b'z' => Some(36 + usize::from(code - b'a')),
        _ => None,
    }
}

/// Character code at `index` of the sorted charset; the inverse of [`text_char_index`].
fn text_char_code(index: usize) -> Option<u8> {
    let index = u8::try_from(index).ok()?;
    match index {
        0..=9 => Some(b'0' + index),
        10..=35 => Some(b'A' + (index - 10)),
        36..=61 => Some(b'a' + (index - 36)),
        _ => None,
    }
}

fn flatten_text<A: FlatElement, T: TensorLike<A>>(max_len: usize, value: &T) -> Result<Vec<A>> {
    let shape = value.shape();
    if shape.len() != 1 {
        return Err(invalid_value(format!(
            "text value must be rank one, got shape {:?}",
            shape.as_ref()
        )));
    }
    let values = value.to_vec()?;
    if values.len() > max_len {
        return Err(invalid_value(format!(
            "text value has {} characters, more than max_len {max_len}",
            values.len()
        )));
    }
    let padding = A::from_usize(TEXT_CHARSET_SIZE)
        .ok_or_else(|| unsupported("text charset size does not fit the element type"))?;
    let mut output = try_reserve_space(max_len, "flattened values")?;
    for (position, code) in values.iter().enumerate() {
        let index = code
            .to_u8()
            .and_then(text_char_index)
            .and_then(A::from_usize)
            .ok_or_else(|| {
                invalid_value(format!(
                    "text character at position {position} is not ASCII alphanumeric"
                ))
            })?;
        output.push(index);
    }
    output.extend(std::iter::repeat_n(padding, max_len - values.len()));
    Ok(output)
}

fn unflatten_text<A: FlatElement>(max_len: usize, values: &[A]) -> Result<Vec<A>> {
    if values.len() != max_len {
        return Err(invalid_value(format!(
            "expected {max_len} flattened values, got {}",
            values.len()
        )));
    }
    let mut output = try_reserve_space(max_len, "unflattened values")?;
    for (position, value) in values.iter().enumerate() {
        let index = value.to_usize().filter(|index| *index <= TEXT_CHARSET_SIZE);
        let Some(index) = index else {
            return Err(invalid_value(format!(
                "flattened text index at position {position} is outside [0, {TEXT_CHARSET_SIZE}]"
            )));
        };
        if let Some(code) = text_char_code(index) {
            output.push(
                A::from_u8(code)
                    .ok_or_else(|| invalid_value("text character does not fit its dtype"))?,
            );
        }
    }
    Ok(output)
}

fn unsupported(what: &str) -> GymnasiumError {
    GymnasiumError::SpaceError(format!("space cannot be flattened: {what}"))
}

fn invalid_value(reason: impl std::fmt::Display) -> GymnasiumError {
    GymnasiumError::ValueError(format!("invalid flattening value: {reason}"))
}

fn dimension_overflow() -> GymnasiumError {
    GymnasiumError::SpaceError("flattened dimension overflows usize".into())
}

fn count_to_usize<A: ToPrimitive>(count: &A) -> Result<usize> {
    count
        .to_usize()
        .ok_or_else(|| unsupported("MultiDiscrete count does not fit usize"))
}

fn flatdim_semantics<A: DType + ToPrimitive>(semantics: &SpaceSemantics<A>) -> Result<usize> {
    match semantics {
        SpaceSemantics::Box { shape, .. } | SpaceSemantics::MultiBinary { shape, .. } => {
            checked_element_count(shape).ok_or_else(dimension_overflow)
        }
        SpaceSemantics::Discrete { n, .. } => Ok(*n),
        SpaceSemantics::MultiDiscrete { nvec, .. } => nvec.iter().try_fold(0usize, |sum, n| {
            sum.checked_add(count_to_usize(n)?)
                .ok_or_else(dimension_overflow)
        }),
        SpaceSemantics::Tuple { members } => members.iter().try_fold(0usize, |sum, member| {
            sum.checked_add(flatdim_semantics(member)?)
                .ok_or_else(dimension_overflow)
        }),
        SpaceSemantics::Dict { entries } => entries.iter().try_fold(0usize, |sum, (_, member)| {
            sum.checked_add(flatdim_semantics(member)?)
                .ok_or_else(dimension_overflow)
        }),
        SpaceSemantics::Text { .. } => Err(unsupported("TextSpace")),
        SpaceSemantics::Shape { .. } | SpaceSemantics::Batch { .. } => {
            Err(unsupported("external or batch space"))
        }
    }
}

/// Append the flattened form of `values` to `out`, which callers reserve with the full
/// flattened dimension so no append reallocates.
fn flatten_into<A: FlatElement>(
    sem: &SpaceSemantics<A>,
    values: &[A],
    out: &mut Vec<A>,
) -> Result<()> {
    match sem {
        SpaceSemantics::Box { shape, .. } | SpaceSemantics::MultiBinary { shape, .. } => {
            let n = checked_element_count(shape).ok_or_else(dimension_overflow)?;
            if values.len() != n {
                return Err(invalid_value(format!(
                    "expected {n} source values, got {}",
                    values.len()
                )));
            }
            out.extend_from_slice(values);
            Ok(())
        }
        SpaceSemantics::Discrete { n, start } => {
            let [value] = values else {
                return Err(invalid_value(format!(
                    "Discrete value must contain one element, got {}",
                    values.len()
                )));
            };
            let index = value
                .to_usize()
                .and_then(|x| x.checked_sub(*start))
                .filter(|index| index < n)
                .ok_or_else(|| invalid_value("Discrete value is outside its range"))?;
            push_one_hot(out, *n, index);
            Ok(())
        }
        SpaceSemantics::MultiDiscrete { nvec, start, .. } => {
            if values.len() != nvec.len() {
                return Err(invalid_value(format!(
                    "expected {} MultiDiscrete values, got {}",
                    nvec.len(),
                    values.len()
                )));
            }
            for ((value, n), start) in values.iter().zip(nvec).zip(start) {
                let n = count_to_usize(n)?;
                let index = integer_offset(*value, *start)
                    .filter(|index| *index < n)
                    .ok_or_else(|| invalid_value("MultiDiscrete value is outside its range"))?;
                push_one_hot(out, n, index);
            }
            Ok(())
        }
        SpaceSemantics::Tuple { members } => flatten_members(members.iter(), values, out),
        SpaceSemantics::Dict { entries } => {
            flatten_members(entries.iter().map(|(_, member)| member), values, out)
        }
        SpaceSemantics::Text { .. } => Err(unsupported("TextSpace")),
        SpaceSemantics::Shape { .. } | SpaceSemantics::Batch { .. } => {
            Err(unsupported("external or batch space"))
        }
    }
}

fn push_one_hot<A: FlatElement>(out: &mut Vec<A>, n: usize, index: usize) {
    let base = out.len();
    out.extend(std::iter::repeat_n(A::zero(), n));
    out[base + index] = A::one();
}

fn flatten_members<'a, A: FlatElement + 'a>(
    members: impl Iterator<Item = &'a SpaceSemantics<A>> + Clone,
    values: &[A],
    out: &mut Vec<A>,
) -> Result<()> {
    let total = members.clone().try_fold(0usize, |sum, member| {
        sum.checked_add(native_dim(member)?)
            .ok_or_else(dimension_overflow)
    })?;
    if values.len() != total {
        return Err(invalid_value(format!(
            "expected {total} composite values, got {}",
            values.len()
        )));
    }
    let mut cursor = 0;
    for member in members {
        let n = native_dim(member)?;
        flatten_into(member, &values[cursor..cursor + n], out)?;
        cursor += n;
    }
    Ok(())
}

/// Append the native form of the flattened `values` to `out`. Callers have checked that
/// `values` holds exactly `flatdim_semantics(sem)` elements.
fn unflatten_into<A: FlatElement>(
    sem: &SpaceSemantics<A>,
    values: &[A],
    out: &mut Vec<A>,
) -> Result<()> {
    match sem {
        SpaceSemantics::Box { .. } | SpaceSemantics::MultiBinary { .. } => {
            out.extend_from_slice(values);
            Ok(())
        }
        SpaceSemantics::Discrete { n, start } => {
            let index = one_index(values, *n)?;
            out.push(
                start
                    .checked_add(index)
                    .and_then(A::from_usize)
                    .ok_or_else(|| invalid_value("Discrete value does not fit its dtype"))?,
            );
            Ok(())
        }
        SpaceSemantics::MultiDiscrete { nvec, start, .. } => {
            let mut cursor = 0;
            for (n, start) in nvec.iter().zip(start) {
                let n = count_to_usize(n)?;
                let index = one_index(&values[cursor..cursor + n], n)?;
                out.push(
                    integer_add_index(*start, index).ok_or_else(|| {
                        invalid_value("MultiDiscrete value does not fit its dtype")
                    })?,
                );
                cursor += n;
            }
            Ok(())
        }
        SpaceSemantics::Tuple { members } => unflatten_members(members.iter(), values, out),
        SpaceSemantics::Dict { entries } => {
            unflatten_members(entries.iter().map(|(_, member)| member), values, out)
        }
        SpaceSemantics::Text { .. } => Err(unsupported("TextSpace")),
        SpaceSemantics::Shape { .. } | SpaceSemantics::Batch { .. } => {
            Err(unsupported("external or batch space"))
        }
    }
}

fn unflatten_members<'a, A: FlatElement + 'a>(
    members: impl Iterator<Item = &'a SpaceSemantics<A>>,
    values: &[A],
    out: &mut Vec<A>,
) -> Result<()> {
    let mut cursor = 0;
    for member in members {
        let n = flatdim_semantics(member)?;
        unflatten_into(member, &values[cursor..cursor + n], out)?;
        cursor += n;
    }
    Ok(())
}

fn one_index<A: FlatElement>(values: &[A], expected: usize) -> Result<usize> {
    if values.len() != expected {
        return Err(invalid_value(format!(
            "expected one-hot length {expected}, got {}",
            values.len()
        )));
    }
    values
        .iter()
        .position(|x| *x != A::zero())
        .ok_or_else(|| invalid_value("all-zero one-hot value"))
}

fn integer_offset<A: ToPrimitive>(value: A, start: A) -> Option<usize> {
    if let (Some(value), Some(start)) = (value.to_i128(), start.to_i128()) {
        return usize::try_from(value.checked_sub(start)?).ok();
    }
    usize::try_from(value.to_u128()?.checked_sub(start.to_u128()?)?).ok()
}

fn integer_add_index<A: FromPrimitive + ToPrimitive>(start: A, index: usize) -> Option<A> {
    if let Some(start) = start.to_i128()
        && let Ok(index) = i128::try_from(index)
    {
        return A::from_i128(start.checked_add(index)?);
    }
    let start = start.to_u128()?;
    A::from_u128(start.checked_add(index as u128)?)
}

/// Element count of a value in the space's native (unflattened) layout.
fn native_dim<A: DType>(sem: &SpaceSemantics<A>) -> Result<usize> {
    match sem {
        SpaceSemantics::Box { shape, .. }
        | SpaceSemantics::MultiBinary { shape, .. }
        | SpaceSemantics::MultiDiscrete { shape, .. } => {
            checked_element_count(shape).ok_or_else(dimension_overflow)
        }
        SpaceSemantics::Discrete { .. } => Ok(1),
        SpaceSemantics::Text { max_len, .. } => Ok(*max_len),
        SpaceSemantics::Tuple { members } => members.iter().try_fold(0usize, |n, m| {
            n.checked_add(native_dim(m)?).ok_or_else(dimension_overflow)
        }),
        SpaceSemantics::Dict { entries } => entries.iter().try_fold(0usize, |n, (_, m)| {
            n.checked_add(native_dim(m)?).ok_or_else(dimension_overflow)
        }),
        SpaceSemantics::Shape { .. } | SpaceSemantics::Batch { .. } => {
            Err(unsupported("external or batch space"))
        }
    }
}

/// Append the flattened `(low, high)` bounds of `sem` to `bounds`, which callers reserve with
/// the full flattened dimension so no append reallocates.
fn push_flat_bounds<A: FlatElement>(
    sem: &SpaceSemantics<A>,
    bounds: &mut Vec<(A, A)>,
) -> Result<()> {
    let unit = (A::zero(), A::one());
    match sem {
        SpaceSemantics::Box {
            shape,
            bounds: box_bounds,
        } => match box_bounds {
            crate::space::BoxBounds::Identical(pair) => {
                let n = checked_element_count(shape).ok_or_else(dimension_overflow)?;
                bounds.extend(std::iter::repeat_n(*pair, n));
            }
            crate::space::BoxBounds::Independent(pairs) => bounds.extend_from_slice(pairs),
        },
        SpaceSemantics::MultiBinary { shape, .. } => {
            let n = checked_element_count(shape).ok_or_else(dimension_overflow)?;
            bounds.extend(std::iter::repeat_n(unit, n));
        }
        SpaceSemantics::Discrete { n, .. } => bounds.extend(std::iter::repeat_n(unit, *n)),
        SpaceSemantics::MultiDiscrete { nvec, .. } => {
            for count in nvec {
                bounds.extend(std::iter::repeat_n(unit, count_to_usize(count)?));
            }
        }
        SpaceSemantics::Tuple { members } => {
            for member in members {
                push_flat_bounds(member, bounds)?;
            }
        }
        SpaceSemantics::Dict { entries } => {
            for (_, member) in entries {
                push_flat_bounds(member, bounds)?;
            }
        }
        SpaceSemantics::Text { .. } => return Err(unsupported("TextSpace")),
        SpaceSemantics::Shape { .. } | SpaceSemantics::Batch { .. } => {
            return Err(unsupported("external or batch space"));
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::space::{DynSpaceSampleUniform, SpaceSampleUniform};
    use ndarray::{ArrayD, IxDyn};

    fn tensor<T>(shape: &[usize], values: Vec<T>) -> ArrayD<T> {
        ArrayD::from_shape_vec(IxDyn(shape), values).expect("test tensor shape")
    }
    fn values<T: Copy>(value: &ArrayD<T>) -> Vec<T> {
        value.iter().copied().collect()
    }

    #[test]
    fn discrete_flatten_unflatten_matches_one_hot_reference() {
        let space = DiscreteSpace::new_at(3, 4).expect("valid space");
        let value = tensor(&[1], vec![5usize]);
        assert_eq!(
            values(&flatten(&space, &value).expect("flatten")),
            vec![0, 0, 1, 0]
        );
        assert_eq!(
            values(&unflatten(&space, &tensor(&[4], vec![0, 0, 1, 0])).expect("unflatten")),
            vec![5]
        );
        assert_eq!(flatdim(&space).expect("flat dimension"), 4);
        assert_eq!(flatten_space(&space).expect("flat space").shape(), &[4]);
    }

    #[test]
    fn multidiscrete_flatten_round_trips_each_component() {
        let space = MultiDiscreteSpace::new_at_with_shape(vec![2], vec![2usize, 3], vec![4, 7])
            .expect("valid space");
        let value = tensor(&[2], vec![5usize, 9]);
        let flat = flatten(&space, &value).expect("flatten");
        assert_eq!(values(&flat), vec![0, 1, 0, 0, 1]);
        assert_eq!(
            values(&unflatten(&space, &flat).expect("unflatten")),
            values(&value)
        );
    }

    #[test]
    fn signed_multidiscrete_starts_flatten_and_round_trip() {
        let space = MultiDiscreteSpace::new_at_with_shape(vec![2], vec![2i32, 3], vec![-4, -10])
            .expect("valid space");
        let value = tensor(&[2], vec![-3i32, -8]);
        let flat = flatten(&space, &value).expect("flatten");
        assert_eq!(values(&flat), vec![0, 1, 0, 0, 1]);
        assert_eq!(
            values(&unflatten(&space, &flat).expect("unflatten")),
            values(&value)
        );
    }

    #[test]
    fn box_flatten_preserves_f32_values_and_layout() {
        let space = BoxSpace::new_independent_bounds(vec![2, 2], vec![(0.0f32, 1.0); 4])
            .expect("valid box");
        let value = tensor(&[2, 2], vec![0.25f32, 0.5, 0.75, 1.0]);
        let flat = flatten(&space, &value).expect("flatten");
        assert_eq!(flat.shape(), &[4]);
        assert_eq!(unflatten(&space, &flat).expect("unflatten"), value);
    }

    #[test]
    fn tuple_and_dict_flatten_in_their_declared_order() {
        let tuple = TupleSpace::<usize, ArrayD<usize>>::new(vec![
            DynSpaceSampleUniform::new(DiscreteSpace::new(2).expect("space")),
            DynSpaceSampleUniform::new(DiscreteSpace::new_at(4, 3).expect("space")),
        ])
        .expect("tuple");
        let value = tensor(&[2], vec![1usize, 6]);
        let flat = flatten(&tuple, &value).expect("flatten tuple");
        assert_eq!(values(&flat), vec![0, 1, 0, 0, 1]);
        assert_eq!(
            values(&unflatten(&tuple, &flat).expect("unflatten tuple")),
            values(&value)
        );

        let dict = DictSpace::<usize, ArrayD<usize>>::new(vec![
            (
                "z".into(),
                DynSpaceSampleUniform::new(DiscreteSpace::new(2).expect("space")),
            ),
            (
                "a".into(),
                DynSpaceSampleUniform::new(DiscreteSpace::new_at(4, 3).expect("space")),
            ),
        ])
        .expect("dict");
        let flat = flatten(&dict, &value).expect("flatten dict");
        assert_eq!(values(&flat), vec![0, 1, 0, 0, 1]);
        assert_eq!(
            values(&unflatten(&dict, &flat).expect("unflatten dict")),
            values(&value)
        );
    }

    /// Expected values come from Gymnasium `b415c4203` (`utils.flatten(Text(5), "a0Z")` and
    /// friends), which sorts the default charset and so gives the same indices under every
    /// `PYTHONHASHSEED`.
    #[test]
    fn text_flattens_to_sorted_charset_indices_like_gymnasium() {
        let space = crate::space::TextSpace::<u8>::new(5).expect("valid text space");
        assert_eq!(flatdim(&space).expect("flatdim"), 5);
        let flat_space = flatten_space(&space).expect("flatten_space");
        assert_eq!(Space::<u8, ArrayD<u8>>::shape(&flat_space), &[5]);
        assert_eq!(
            flat_space.bounds(),
            &crate::space::BoxBounds::Independent(vec![(0, 62); 5])
        );

        let text = tensor(&[3], b"a0Z".to_vec());
        let flat = flatten(&space, &text).expect("flatten");
        assert_eq!(values(&flat), vec![36, 0, 35, 62, 62]);
        assert!(flat_space.contains(&flat));
        assert_eq!(
            values(&unflatten(&space, &flat).expect("unflatten")),
            b"a0Z"
        );

        let empty = tensor::<u8>(&[0], vec![]);
        assert_eq!(
            values(&flatten(&space, &empty).expect("empty")),
            vec![62; 5]
        );
        let restored = unflatten(&space, &tensor(&[5], vec![62; 5])).expect("all padding");
        assert_eq!(restored.shape(), &[0]);
        assert_eq!(
            values(&unflatten(&space, &tensor(&[5], vec![61, 62, 35, 9, 62])).expect("gaps")),
            b"zZ9",
            "padding is skipped wherever it appears"
        );

        // Every character of the charset round-trips through its own index.
        let charset = (b'0'..=b'9')
            .chain(b'A'..=b'Z')
            .chain(b'a'..=b'z')
            .collect::<Vec<u8>>();
        let wide = crate::space::TextSpace::<u8>::new(62).expect("valid text space");
        let flat = flatten(&wide, &tensor(&[62], charset.clone())).expect("charset");
        assert_eq!(values(&flat), (0..62).collect::<Vec<u8>>());
        assert_eq!(
            values(&unflatten(&wide, &flat).expect("charset back")),
            charset
        );
    }

    #[test]
    fn text_flattening_refuses_values_outside_the_encoding() {
        let space = crate::space::TextSpace::<u8>::new(3).expect("valid text space");
        for bad in [
            tensor(&[4], b"abcd".to_vec()),
            tensor(&[2], b"a-".to_vec()),
            tensor(&[1, 2], b"ab".to_vec()),
        ] {
            assert!(matches!(
                flatten(&space, &bad),
                Err(GymnasiumError::ValueError(_))
            ));
        }
        for bad in [vec![0, 63, 62], vec![0, 255, 62]] {
            assert!(matches!(
                unflatten(&space, &tensor(&[3], bad)),
                Err(GymnasiumError::ValueError(_))
            ));
        }
        assert!(matches!(
            unflatten(&space, &tensor(&[2], vec![0, 1])),
            Err(GymnasiumError::ValueError(_))
        ));
    }

    /// A composite needs a fixed segment per member, which variable-length text does not have.
    #[test]
    fn text_inside_a_composite_keeps_a_typed_unsupported_error() {
        let tuple = TupleSpace::<u8, ArrayD<u8>>::new(vec![DynSpaceSampleUniform::new(
            crate::space::TextSpace::<u8>::new(4).expect("valid text space"),
        )])
        .expect("tuple");
        assert!(matches!(
            flatdim(&tuple),
            Err(GymnasiumError::SpaceError(message)) if message.contains("TextSpace")
        ));
        assert!(matches!(
            flatten_space(&tuple),
            Err(GymnasiumError::SpaceError(message)) if message.contains("TextSpace")
        ));
    }

    #[test]
    fn masked_sampling_validates_and_does_not_change_unmasked_streams() {
        use rand::SeedableRng;
        let discrete = DiscreteSpace::new_at(2, 4).expect("valid space");
        let mut a = rand::rngs::StdRng::seed_from_u64(7);
        let mut b = rand::rngs::StdRng::seed_from_u64(7);
        assert_eq!(
            values(
                &discrete
                    .sample_with_mask::<ArrayD<usize>>(&mut a, None, None)
                    .expect("sample")
            ),
            values(
                &SpaceSampleUniform::<usize, ArrayD<usize>>::sample(&discrete, &mut b)
                    .expect("sample")
            )
        );
        assert_eq!(
            values(
                &discrete
                    .sample_with_mask::<ArrayD<usize>>(&mut a, Some(&[false; 4]), None)
                    .expect("empty mask")
            ),
            vec![2]
        );
        assert_eq!(
            values(
                &discrete
                    .sample_with_mask::<ArrayD<usize>>(&mut a, None, Some(&[0.0, 0.5, 0.0, 0.5]))
                    .expect("probability")
            )[0] % 2,
            1
        );
        assert!(
            discrete
                .sample_with_mask::<ArrayD<usize>>(&mut a, None, Some(&[0.1, 0.1, 0.1, 0.1]))
                .is_err()
        );
    }

    #[test]
    fn multi_discrete_mask_and_multibinary_probability_work() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let discrete = MultiDiscreteSpace::new_at_with_shape(vec![2], vec![2usize, 3], vec![5, 9])
            .expect("valid space");
        let mut expected_rng = rand::rngs::StdRng::seed_from_u64(11);
        assert_eq!(
            values(
                &discrete
                    .sample_with_mask::<ArrayD<usize>>(&mut rng, None, None)
                    .expect("ordinary sample")
            ),
            values(
                &SpaceSampleUniform::<usize, ArrayD<usize>>::sample(&discrete, &mut expected_rng)
                    .expect("ordinary sample")
            )
        );
        let mut binary_rng = rand::rngs::StdRng::seed_from_u64(12);
        let mut expected_binary_rng = rand::rngs::StdRng::seed_from_u64(12);
        let binary = MultiBinarySpace::new(vec![3]).expect("valid space");
        assert_eq!(
            values(
                &binary
                    .sample_with_mask::<ArrayD<u8>>(&mut binary_rng, None, None)
                    .expect("ordinary sample")
            ),
            values(
                &SpaceSampleUniform::<u8, ArrayD<u8>>::sample(&binary, &mut expected_binary_rng)
                    .expect("ordinary sample")
            )
        );
        assert_eq!(
            values(
                &discrete
                    .sample_with_mask::<ArrayD<usize>>(
                        &mut rng,
                        Some(&[false, false, false, false, true]),
                        None
                    )
                    .expect("mask")
            ),
            vec![5, 11]
        );
        assert_eq!(
            values(
                &binary
                    .sample_with_mask::<ArrayD<u8>>(&mut rng, None, Some(&[0.0, 1.0, 0.0]))
                    .expect("probability")
            ),
            vec![0, 1, 0]
        );
        assert!(
            binary
                .sample_with_mask::<ArrayD<u8>>(&mut rng, Some(&[0, 3, 1]), None)
                .is_err()
        );
    }

    #[test]
    fn flatten_space_reports_unallocatable_spaces_instead_of_panicking() {
        let huge_box = BoxSpace::new_identical_bounds(vec![1 << 62], 0f32, 1f32).expect("box");
        assert_eq!(flatdim(&huge_box).expect("flat dimension"), 1 << 62);
        assert!(matches!(
            flatten_space(&huge_box),
            Err(GymnasiumError::ValueError(message)) if message.contains("Cannot reserve")
        ));
        let huge_multi = MultiDiscreteSpace::<u64>::new(vec![1 << 62]).expect("space");
        assert_eq!(flatdim(&huge_multi).expect("flat dimension"), 1 << 62);
        assert!(matches!(
            flatten_space(&huge_multi),
            Err(GymnasiumError::ValueError(message)) if message.contains("Cannot reserve")
        ));
    }

    #[test]
    fn flatten_space_concatenates_unit_and_box_bounds() {
        let multi = MultiDiscreteSpace::new(vec![2u8, 3]).expect("space");
        let flat = flatten_space(&multi).expect("flat space");
        assert_eq!(flat.shape(), &[5]);
        assert_eq!(
            flat.bounds(),
            &crate::space::BoxBounds::Independent(vec![(0, 1); 5])
        );
        let boxed = BoxSpace::new_identical_bounds(vec![2], -2.0f32, 3.0).expect("box");
        assert_eq!(
            flatten_space(&boxed).expect("flat space").bounds(),
            &crate::space::BoxBounds::Independent(vec![(-2.0, 3.0); 2])
        );
    }

    #[test]
    fn flatten_copies_box_and_multibinary_values_without_membership_checks() {
        let space = BoxSpace::new_identical_bounds(vec![2, 2], 0.0f32, 1.0).expect("box");
        let value = tensor(&[2, 2], vec![2.0f32, f32::NAN, -1.0, f32::INFINITY]);
        let flat = values(&flatten(&space, &value).expect("out-of-bounds values flatten"));
        assert_eq!(flat.len(), 4);
        assert_eq!((flat[0], flat[2], flat[3]), (2.0, -1.0, f32::INFINITY));
        assert!(flat[1].is_nan());
        let binary = MultiBinarySpace::new(vec![3]).expect("space");
        assert_eq!(
            values(&flatten(&binary, &tensor(&[3], vec![0u8, 3, 1])).expect("flatten")),
            vec![0, 3, 1]
        );
        // Structure is still validated: the value must have the space's shape.
        assert!(matches!(
            flatten(&space, &tensor(&[4], vec![0.0f32; 4])),
            Err(GymnasiumError::ValueError(_))
        ));
        assert!(matches!(
            flatten(&binary, &tensor(&[2], vec![0u8; 2])),
            Err(GymnasiumError::ValueError(_))
        ));
    }

    #[test]
    fn flatten_rejects_discrete_values_outside_one_hot_range() {
        let discrete = DiscreteSpace::new_at(3, 4).expect("space");
        for value in [2usize, 7] {
            assert!(matches!(
                flatten(&discrete, &tensor(&[1], vec![value])),
                Err(GymnasiumError::ValueError(_))
            ));
        }
        let multi = MultiDiscreteSpace::new_at(vec![2i32, 3], vec![-1, 0]).expect("space");
        for value in [vec![-2i32, 0], vec![0, 3]] {
            assert!(matches!(
                flatten(&multi, &tensor(&[2], value)),
                Err(GymnasiumError::ValueError(_))
            ));
        }
    }

    #[test]
    fn unmasked_sampling_streams_match_sample_over_many_draws() {
        use rand::SeedableRng;
        let discrete = DiscreteSpace::new_at(2, 7).expect("space");
        let multi = MultiDiscreteSpace::new_at(vec![3i64, 5, 2], vec![-4, 0, 9]).expect("space");
        let binary = MultiBinarySpace::new(vec![2, 3]).expect("space");
        let mut masked = rand::rngs::StdRng::seed_from_u64(21);
        let mut plain = rand::rngs::StdRng::seed_from_u64(21);
        for _ in 0..500 {
            assert_eq!(
                discrete
                    .sample_with_mask::<ArrayD<usize>>(&mut masked, None, None)
                    .expect("sample"),
                SpaceSampleUniform::<usize, ArrayD<usize>>::sample(&discrete, &mut plain)
                    .expect("sample")
            );
            assert_eq!(
                multi
                    .sample_with_mask::<ArrayD<i64>>(&mut masked, None, None)
                    .expect("sample"),
                SpaceSampleUniform::<i64, ArrayD<i64>>::sample(&multi, &mut plain).expect("sample")
            );
            assert_eq!(
                binary
                    .sample_with_mask::<ArrayD<u8>>(&mut masked, None, None)
                    .expect("sample"),
                SpaceSampleUniform::<u8, ArrayD<u8>>::sample(&binary, &mut plain).expect("sample")
            );
        }
    }

    #[test]
    fn masked_and_probability_sampling_draw_only_allowed_values() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(33);
        let discrete = DiscreteSpace::new_at(10, 4).expect("space");
        let multi = MultiDiscreteSpace::new_at(vec![3usize, 2], vec![0, 5]).expect("space");
        let mut discrete_counts = [0usize; 4];
        let mut multi_counts = [0usize; 3];
        for _ in 0..4000 {
            let value = values(
                &discrete
                    .sample_with_mask::<ArrayD<usize>>(
                        &mut rng,
                        Some(&[true, false, true, true]),
                        None,
                    )
                    .expect("mask"),
            )[0];
            discrete_counts[value - 10] += 1;
            let value = values(
                &multi
                    .sample_with_mask::<ArrayD<usize>>(
                        &mut rng,
                        None,
                        Some(&[0.25, 0.0, 0.75, 0.0, 1.0]),
                    )
                    .expect("probability"),
            );
            assert_eq!(value[1], 6);
            multi_counts[value[0]] += 1;
        }
        assert_eq!(discrete_counts[1], 0);
        assert!(
            discrete_counts
                .iter()
                .enumerate()
                .all(|(index, count)| index == 1 || (1150..=1520).contains(count)),
            "{discrete_counts:?}"
        );
        assert_eq!(multi_counts[1], 0);
        assert!((850..=1150).contains(&multi_counts[0]), "{multi_counts:?}");
        let binary = MultiBinarySpace::new(vec![2]).expect("space");
        let mut ones = 0usize;
        for _ in 0..4000 {
            let value = values(
                &binary
                    .sample_with_mask::<ArrayD<u8>>(&mut rng, None, Some(&[0.25, 0.0]))
                    .expect("probability"),
            );
            assert_eq!(value[1], 0);
            ones += usize::from(value[0]);
        }
        assert!((850..=1150).contains(&ones), "{ones}");
    }

    #[test]
    fn masked_sampling_rejects_malformed_inputs() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let discrete = DiscreteSpace::new(3).expect("space");
        for (mask, probability) in [
            (Some(&[true, true, true][..]), Some(&[0.5, 0.5, 0.0][..])),
            (Some(&[true, true][..]), None),
            (None, Some(&[f64::NAN, 0.5, 0.5][..])),
            (None, Some(&[-0.5, 1.0, 0.5][..])),
            (None, Some(&[0.5, 0.5][..])),
            (None, Some(&[0.0, 0.0, 0.0][..])),
        ] {
            assert!(matches!(
                discrete.sample_with_mask::<ArrayD<usize>>(&mut rng, mask, probability),
                Err(GymnasiumError::ValueError(_))
            ));
        }
        let multi = MultiDiscreteSpace::new(vec![2u32, 2]).expect("space");
        for (mask, probability) in [
            (Some(&[true; 4][..]), Some(&[0.5; 4][..])),
            (Some(&[true; 3][..]), None),
            (None, Some(&[0.5, 0.5, f64::NAN, 1.0][..])),
            (None, Some(&[0.5, 0.5, -1.0, 2.0][..])),
            (None, Some(&[0.5; 5][..])),
            (None, Some(&[0.5, 0.5, 0.0, 0.0][..])),
        ] {
            assert!(matches!(
                multi.sample_with_mask::<ArrayD<u32>>(&mut rng, mask, probability),
                Err(GymnasiumError::ValueError(_))
            ));
        }
        let binary = MultiBinarySpace::new(vec![2]).expect("space");
        for (mask, probability) in [
            (Some(&[2u8, 2][..]), Some(&[0.5, 0.5][..])),
            (Some(&[2u8][..]), None),
            (None, Some(&[0.5, f64::NAN][..])),
            (None, Some(&[0.5, -0.1][..])),
            (None, Some(&[0.5, 1.1][..])),
            (None, Some(&[0.5][..])),
        ] {
            assert!(matches!(
                binary.sample_with_mask::<ArrayD<u8>>(&mut rng, mask, probability),
                Err(GymnasiumError::ValueError(_))
            ));
        }
    }

    #[test]
    fn rejected_component_inputs_leave_the_rng_stream_unchanged() {
        use rand::SeedableRng;
        let multi = MultiDiscreteSpace::new(vec![2u32, 3, 2]).expect("space");
        let binary = MultiBinarySpace::new(vec![3]).expect("space");
        let mut rng = rand::rngs::StdRng::seed_from_u64(77);
        // The first component would draw before the invalid last component is reached.
        assert!(
            multi
                .sample_with_mask::<ArrayD<u32>>(
                    &mut rng,
                    None,
                    Some(&[0.5, 0.5, 0.2, 0.3, 0.5, 0.7, 0.7]),
                )
                .is_err()
        );
        assert!(
            binary
                .sample_with_mask::<ArrayD<u8>>(&mut rng, Some(&[2, 2, 3]), None)
                .is_err()
        );
        assert!(
            binary
                .sample_with_mask::<ArrayD<u8>>(&mut rng, None, Some(&[0.5, 0.5, f64::NAN]))
                .is_err()
        );
        let mut fresh = rand::rngs::StdRng::seed_from_u64(77);
        assert_eq!(
            SpaceSampleUniform::<u32, ArrayD<u32>>::sample(&multi, &mut rng).expect("sample"),
            SpaceSampleUniform::<u32, ArrayD<u32>>::sample(&multi, &mut fresh).expect("sample")
        );
        let (mut rng, mut fresh) = (
            rand::rngs::StdRng::seed_from_u64(78),
            rand::rngs::StdRng::seed_from_u64(78),
        );
        assert!(
            multi
                .sample_with_mask::<ArrayD<u32>>(
                    &mut rng,
                    None,
                    Some(&[0.5, 0.5, 0.2, 0.3, 0.5, 0.0, 0.0]),
                )
                .is_err()
        );
        assert_eq!(
            SpaceSampleUniform::<u8, ArrayD<u8>>::sample(&binary, &mut rng).expect("sample"),
            SpaceSampleUniform::<u8, ArrayD<u8>>::sample(&binary, &mut fresh).expect("sample")
        );
    }
}
