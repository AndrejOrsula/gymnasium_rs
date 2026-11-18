//! Implementation of the ordered tuple composite space.

use crate::backend::{DType, TensorLike};
use crate::space::{
    DynSpaceSampleUniform, SpaceBatchabilityIssue, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform,
    SpaceSemantics, contracts as space_contracts, helpers as space_helpers,
    validation as space_validation,
};
use crate::{GymnasiumError, Result, Space};
use rand::rngs::StdRng;
use std::borrow::Cow;
use std::{result, slice};

/// Ordered tuple-style composite space backed by flattened homogeneous tensors.
///
/// Every member occupies a fixed segment of the flattened value, so sampling refuses members
/// without a fixed tensor shape (see [`Space::fixed_tensor_shape`]).
#[derive(Debug)]
pub struct TupleSpace<A: DType, T: TensorLike<A>> {
    members: Vec<DynSpaceSampleUniform<A, T>>,
    member_shapes: Vec<Vec<usize>>,
    offsets: Vec<(usize, usize)>,
    shape: Vec<usize>,
}

impl<A: DType, T: TensorLike<A>> Clone for TupleSpace<A, T> {
    fn clone(&self) -> Self {
        Self {
            members: self.members.clone(),
            member_shapes: self.member_shapes.clone(),
            offsets: self.offsets.clone(),
            shape: self.shape.clone(),
        }
    }
}

impl<A: DType, T: TensorLike<A>> TupleSpace<A, T> {
    /// Creates an ordered tuple space.
    ///
    /// The public tensor representation is a flat tensor whose elements are the member tensors
    /// concatenated in tuple order.
    ///
    /// # Errors
    ///
    /// Returns an error if any member shape overflows the flattened element count.
    pub fn new(members: Vec<DynSpaceSampleUniform<A, T>>) -> Result<Self> {
        let member_shapes = snapshot_member_shapes(members.iter(), "TupleSpace")?;
        let (offsets, element_count) = member_offsets(member_shapes.iter().map(Vec::as_slice))?;
        Ok(Self {
            members,
            member_shapes,
            offsets,
            shape: vec![element_count],
        })
    }

    /// Return the number of member spaces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Return whether the tuple has no members.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Return the member at `index`, if it exists.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&DynSpaceSampleUniform<A, T>> {
        self.members.get(index)
    }

    /// Iterate over member spaces in tuple order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &DynSpaceSampleUniform<A, T>> {
        self.members.iter()
    }
}

impl<'space, A: DType, T: TensorLike<A>> IntoIterator for &'space TupleSpace<A, T> {
    type Item = &'space DynSpaceSampleUniform<A, T>;
    type IntoIter = slice::Iter<'space, DynSpaceSampleUniform<A, T>>;

    fn into_iter(self) -> Self::IntoIter {
        self.members.iter()
    }
}

impl<A: DType, T: TensorLike<A>> Space<A, T> for TupleSpace<A, T> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn unbounded_like(&self) -> Option<Self> {
        let members = self
            .members
            .iter()
            .map(Space::unbounded_like)
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            members,
            member_shapes: self.member_shapes.clone(),
            offsets: self.offsets.clone(),
            shape: self.shape.clone(),
        })
    }

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        let actual_shape = value.shape();
        if actual_shape.as_ref() != self.shape.as_slice() {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongShape {
                expected: self.shape.clone(),
                actual: actual_shape.into_owned(),
            });
        }

        let member_shapes = match snapshot_member_shapes(self.members.iter(), "TupleSpace") {
            Ok(shapes) => shapes,
            Err(err) => {
                return SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                    reason: err.to_string(),
                });
            }
        };
        if member_shapes != self.member_shapes {
            return SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                reason: "TupleSpace member shape changed after construction".to_string(),
            });
        }
        let values =
            match validate_ordered_members(value, &self.shape, self.offsets.iter(), |index| {
                member_shapes[index].as_slice()
            }) {
                Ok(values) => values,
                Err(check) => return check,
            };

        for (index, member) in self.members.iter().enumerate() {
            let (start, end) = self.offsets[index];
            let member_value = match T::from_shape_vec(
                member_shapes[index].as_slice(),
                values[start..end].to_vec(),
            ) {
                Ok(value) => value,
                Err(err) => {
                    return SpaceCheck::Invalid(SpaceCheckIssue::Nested {
                        path: format!("[{index}]"),
                        issue: Box::new(SpaceCheckIssue::TensorReadError {
                            reason: err.to_string(),
                        }),
                    });
                }
            };
            if let SpaceCheck::Invalid(issue) = member.check(&member_value) {
                return SpaceCheck::Invalid(SpaceCheckIssue::Nested {
                    path: format!("[{index}]"),
                    issue: Box::new(issue),
                });
            }
        }

        SpaceCheck::Valid
    }

    fn semantics(&self) -> SpaceSemantics<A> {
        SpaceSemantics::Tuple {
            members: self.members.iter().map(Space::semantics).collect(),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<A>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Tuple { members } => {
                self.members.len() == members.len()
                    && self.members.iter().zip(members).all(|(member, semantics)| {
                        semantics.matches_tensor_shape(member.shape())
                            && member.matches_semantics(semantics)
                    })
            }
            SpaceSemantics::Box { .. }
            | SpaceSemantics::Discrete { .. }
            | SpaceSemantics::MultiBinary { .. }
            | SpaceSemantics::MultiDiscrete { .. }
            | SpaceSemantics::Text { .. }
            | SpaceSemantics::Dict { .. }
            | SpaceSemantics::Batch { .. } => false,
        }
    }

    fn fixed_tensor_shape(&self) -> result::Result<&[usize], SpaceBatchabilityIssue> {
        for (index, member) in self.members.iter().enumerate() {
            if let Err(issue) = member.fixed_tensor_shape() {
                return Err(SpaceBatchabilityIssue::Nested {
                    path: format!("[{index}]"),
                    issue: Box::new(issue),
                });
            }
        }

        Ok(&self.shape)
    }
}

impl<A: DType, T: TensorLike<A>> SpaceSampleUniform<A, T> for TupleSpace<A, T> {
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let member_shapes = snapshot_member_shapes(self.members.iter(), "TupleSpace")?;
        if member_shapes != self.member_shapes {
            return Err(GymnasiumError::SpaceError(
                "TupleSpace member shape changed after construction".to_string(),
            ));
        }
        let (offsets, element_count) = member_offsets(member_shapes.iter().map(Vec::as_slice))?;
        if offsets != self.offsets || element_count != self.shape[0] {
            return Err(GymnasiumError::SpaceError(
                "TupleSpace member shape changed after construction".to_string(),
            ));
        }

        let mut values = space_helpers::try_reserve_space(element_count, "a TupleSpace sample")?;
        for (index, member) in self.members.iter().enumerate() {
            // The flattened layout reserves a fixed segment per member, so a
            // variable-length member (Text) would fit only when it happened to
            // sample its capacity. Refuse it before drawing instead.
            if let Err(issue) = member.fixed_tensor_shape() {
                return Err(GymnasiumError::SpaceError(format!(
                    "TupleSpace member {index} cannot be sampled into a flattened value: {issue}"
                )));
            }
            let sampled = member.sample(rng)?;
            let sampled_shape = sampled.shape();
            if sampled_shape.as_ref() != member_shapes[index].as_slice() {
                return Err(GymnasiumError::SpaceError(format!(
                    "TupleSpace member {index} sample has wrong shape: expected {:?}, got {:?}",
                    member_shapes[index],
                    sampled_shape.as_ref(),
                )));
            }

            let member_values = sampled.to_vec()?;
            let expected_len = offsets[index].1 - offsets[index].0;
            if member_values.len() != expected_len {
                return Err(GymnasiumError::SpaceError(format!(
                    "TupleSpace member {index} sample has wrong element count: expected {expected_len}, got {}",
                    member_values.len(),
                )));
            }
            values.extend(member_values);
        }
        T::from_shape_vec(&self.shape, values)
    }
}

pub(super) fn snapshot_member_shapes<'space, A, T, I>(
    members: I,
    description: &str,
) -> Result<Vec<Vec<usize>>>
where
    A: DType,
    T: TensorLike<A> + 'space,
    I: Iterator<Item = &'space DynSpaceSampleUniform<A, T>>,
{
    let mut shapes = space_helpers::try_reserve_space(members.size_hint().0, description)?;
    for member in members {
        let shape = member.shape();
        let mut snapshot =
            space_helpers::try_reserve_space(shape.len(), "a composite member shape")?;
        snapshot.extend_from_slice(shape.as_ref());
        shapes.push(snapshot);
    }
    Ok(shapes)
}

pub(super) fn member_offsets<'space>(
    shapes: impl Iterator<Item = &'space [usize]>,
) -> Result<(Vec<(usize, usize)>, usize)> {
    let mut offsets =
        space_helpers::try_reserve_space(shapes.size_hint().0, "composite member offsets")?;
    let mut start = 0usize;
    for shape in shapes {
        let len = space_contracts::checked_element_count(shape).ok_or_else(|| {
            GymnasiumError::SpaceError("composite space shape overflow".to_string())
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            GymnasiumError::SpaceError("composite space shape overflow".to_string())
        })?;
        offsets.push((start, end));
        start = end;
    }
    Ok((offsets, start))
}

pub(super) fn validate_ordered_members<'space, A, T, I, F>(
    value: &'space T,
    shape: &[usize],
    offsets: I,
    mut member_shape: F,
) -> result::Result<Cow<'space, [A]>, SpaceCheck>
where
    A: DType,
    T: TensorLike<A>,
    I: Iterator<Item = &'space (usize, usize)> + Clone,
    F: FnMut(usize) -> &'space [usize],
{
    if value.shape().as_ref() != shape {
        return Err(SpaceCheck::Invalid(SpaceCheckIssue::WrongShape {
            expected: shape.to_vec(),
            actual: value.shape().into_owned(),
        }));
    }

    for (index, (start, end)) in offsets.clone().enumerate() {
        let Some(expected) = space_contracts::checked_element_count(member_shape(index)) else {
            return Err(SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                reason: format!("composite member {index} shape element count overflows usize"),
            }));
        };
        let Some(actual) = end.checked_sub(*start) else {
            return Err(SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                reason: format!("composite member {index} offset range is invalid"),
            }));
        };
        if actual != expected {
            return Err(SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                expected,
                actual,
            }));
        }
    }

    // Refuse a non-contiguous tensor before reading it, as the fundamental spaces do, so a value
    // is accepted or refused the same way inside a composite as on its own.
    let values = space_validation::checked_tensor_values::<A, T>(value)?;

    let Some(expected_total) = space_contracts::checked_element_count(shape) else {
        return Err(SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
            reason: "composite tensor shape element count overflows usize".to_string(),
        }));
    };
    if values.len() != expected_total {
        return Err(SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
            expected: expected_total,
            actual: values.len(),
        }));
    }

    for (start, end) in offsets {
        if *end > values.len() {
            return Err(SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                expected: end - start,
                actual: values.len().saturating_sub(*start),
            }));
        }
    }

    Ok(values)
}
