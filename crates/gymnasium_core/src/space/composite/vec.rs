use crate::{
    backend::{DType, TensorLike},
    space::{
        tensor_values, DynSpaceSampleUniform, SpaceBatchabilityIssue, SpaceCheck, SpaceCheckIssue,
        SpaceSampleUniform, SpaceSemantics,
    },
    GymnasiumError, Result, Space,
};
use std::borrow::Cow;

/// Ordered tuple-style composite space backed by flattened homogeneous tensors.
pub struct TupleSpace<A: DType, T: TensorLike<A>> {
    members: Vec<DynSpaceSampleUniform<A, T>>,
    offsets: Vec<(usize, usize)>,
    shape: Vec<usize>,
}

impl<A: DType, T: TensorLike<A>> Clone for TupleSpace<A, T> {
    fn clone(&self) -> Self {
        Self {
            members: self.members.clone(),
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
        let (offsets, element_count) = member_offsets(members.iter().map(Space::shape))?;
        Ok(Self {
            members,
            offsets,
            shape: vec![element_count],
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    #[must_use]
    pub fn get(&self, index: usize) -> Option<&DynSpaceSampleUniform<A, T>> {
        self.members.get(index)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &DynSpaceSampleUniform<A, T>> {
        self.members.iter()
    }
}

impl<A: DType, T: TensorLike<A>> Space<A, T> for TupleSpace<A, T> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        let values =
            match validate_ordered_members(value, &self.shape, self.offsets.iter(), |index| {
                self.members[index].shape()
            }) {
                Ok(values) => values,
                Err(check) => return check,
            };

        for (index, member) in self.members.iter().enumerate() {
            let (start, end) = self.offsets[index];
            let member_value = match T::from_shape_vec(member.shape(), values[start..end].to_vec())
            {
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
            members: self
                .members
                .iter()
                .map(|member| member.semantics())
                .collect(),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<A>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Tuple { members } => {
                self.members.len() == members.len()
                    && self
                        .members
                        .iter()
                        .zip(members)
                        .all(|(member, semantics)| member.matches_semantics(semantics))
            }
            _ => false,
        }
    }

    fn fixed_tensor_shape(&self) -> std::result::Result<&[usize], SpaceBatchabilityIssue> {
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
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T> {
        let mut values = Vec::with_capacity(self.shape[0]);
        for member in &self.members {
            values.extend(member.sample(rng)?.to_vec()?);
        }
        T::from_shape_vec(&self.shape, values)
    }
}

pub(super) fn member_offsets<'a>(
    shapes: impl Iterator<Item = &'a [usize]>,
) -> Result<(Vec<(usize, usize)>, usize)> {
    let mut offsets = Vec::new();
    let mut start = 0usize;
    for shape in shapes {
        let len = shape.iter().try_fold(1usize, |acc, dim| {
            acc.checked_mul(*dim).ok_or_else(|| {
                GymnasiumError::SpaceError("composite space shape overflow".to_string())
            })
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            GymnasiumError::SpaceError("composite space shape overflow".to_string())
        })?;
        offsets.push((start, end));
        start = end;
    }
    Ok((offsets, start))
}

pub(super) fn validate_ordered_members<'a, A, T, I, F>(
    value: &'a T,
    shape: &[usize],
    offsets: I,
    mut member_shape: F,
) -> std::result::Result<Cow<'a, [A]>, SpaceCheck>
where
    A: DType,
    T: TensorLike<A>,
    I: Iterator<Item = &'a (usize, usize)>,
    F: FnMut(usize) -> &'a [usize],
{
    if value.shape().as_ref() != shape {
        return Err(SpaceCheck::Invalid(SpaceCheckIssue::WrongShape {
            expected: shape.to_vec(),
            actual: value.shape().into_owned(),
        }));
    }

    let values = match tensor_values::<A, T>(value) {
        Ok(values) => values,
        Err(reason) => {
            return Err(SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                reason,
            }))
        }
    };

    for (index, (start, end)) in offsets.enumerate() {
        let expected = member_shape(index).iter().product::<usize>();
        if end - start != expected || *end > values.len() {
            return Err(SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                expected,
                actual: end - start,
            }));
        }
    }

    Ok(values)
}
