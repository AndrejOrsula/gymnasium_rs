//! Implementation of the ordered dictionary composite space.

use super::tuple_space as composite_vec;
use crate::backend::{DType, TensorLike};
use crate::space::{
    DynSpaceSampleUniform, SpaceBatchabilityIssue, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform,
    SpaceSemantics, helpers as space_helpers,
};
use crate::{GymnasiumError, Result, Space};
use rand::rngs::StdRng;
use std::collections::HashSet;
use std::result;

/// Ordered dict-style composite space backed by flattened homogeneous tensors.
///
/// Every entry occupies a fixed segment of the flattened value, so sampling refuses entries
/// without a fixed tensor shape (see [`Space::fixed_tensor_shape`]).
#[derive(Debug)]
pub struct DictSpace<A: DType, T: TensorLike<A>> {
    entries: Vec<(String, DynSpaceSampleUniform<A, T>)>,
    member_shapes: Vec<Vec<usize>>,
    offsets: Vec<(usize, usize)>,
    shape: Vec<usize>,
}

impl<A: DType, T: TensorLike<A>> Clone for DictSpace<A, T> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            member_shapes: self.member_shapes.clone(),
            offsets: self.offsets.clone(),
            shape: self.shape.clone(),
        }
    }
}

impl<A: DType, T: TensorLike<A>> DictSpace<A, T> {
    /// Creates an ordered dictionary space.
    ///
    /// The public tensor representation is a flat tensor whose elements are the member tensors
    /// concatenated in insertion order.
    ///
    /// # Errors
    ///
    /// Returns an error if keys are duplicated or any member shape overflows the flattened
    /// element count.
    pub fn new(entries: Vec<(String, DynSpaceSampleUniform<A, T>)>) -> Result<Self> {
        let mut keys = HashSet::with_capacity(entries.len());
        for (key, _) in &entries {
            if !keys.insert(key.as_str()) {
                return Err(GymnasiumError::SpaceError(format!(
                    "duplicate DictSpace key: {key}"
                )));
            }
        }

        let member_shapes = composite_vec::snapshot_member_shapes(
            entries.iter().map(|(_, member)| member),
            "DictSpace",
        )?;
        let (offsets, element_count) =
            composite_vec::member_offsets(member_shapes.iter().map(Vec::as_slice))?;
        Ok(Self {
            entries,
            member_shapes,
            offsets,
            shape: vec![element_count],
        })
    }

    /// Return the number of named member spaces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return whether the dictionary has no members.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over member keys in insertion order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.entries.iter().map(|(key, _)| key.as_str())
    }

    /// Iterate over member keys and spaces in insertion order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &DynSpaceSampleUniform<A, T>)> {
        self.entries
            .iter()
            .map(|(key, space)| (key.as_str(), space))
    }

    /// Return the space for `key`, if the dictionary contains it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&DynSpaceSampleUniform<A, T>> {
        self.entries
            .iter()
            .find_map(|(entry_key, space)| (entry_key == key).then_some(space))
    }
}

impl<A: DType, T: TensorLike<A>> Space<A, T> for DictSpace<A, T> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn unbounded_like(&self) -> Option<Self> {
        let entries = self
            .entries
            .iter()
            .map(|(key, member)| Some((key.clone(), member.unbounded_like()?)))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            entries,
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

        let member_shapes = match composite_vec::snapshot_member_shapes(
            self.entries.iter().map(|(_, member)| member),
            "DictSpace",
        ) {
            Ok(shapes) => shapes,
            Err(err) => {
                return SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                    reason: err.to_string(),
                });
            }
        };
        if member_shapes != self.member_shapes {
            return SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                reason: "DictSpace member shape changed after construction".to_string(),
            });
        }
        let values = match composite_vec::validate_ordered_members(
            value,
            &self.shape,
            self.offsets.iter(),
            |index| member_shapes[index].as_slice(),
        ) {
            Ok(values) => values,
            Err(check) => return check,
        };

        for (index, (key, member)) in self.entries.iter().enumerate() {
            let (start, end) = self.offsets[index];
            let member_value = match T::from_shape_vec(
                member_shapes[index].as_slice(),
                values[start..end].to_vec(),
            ) {
                Ok(value) => value,
                Err(err) => {
                    return SpaceCheck::Invalid(SpaceCheckIssue::Nested {
                        path: key.clone(),
                        issue: Box::new(SpaceCheckIssue::TensorReadError {
                            reason: err.to_string(),
                        }),
                    });
                }
            };
            if let SpaceCheck::Invalid(issue) = member.check(&member_value) {
                return SpaceCheck::Invalid(SpaceCheckIssue::Nested {
                    path: key.clone(),
                    issue: Box::new(issue),
                });
            }
        }

        SpaceCheck::Valid
    }

    fn semantics(&self) -> SpaceSemantics<A> {
        SpaceSemantics::Dict {
            entries: self
                .entries
                .iter()
                .map(|(key, member)| (key.clone(), member.semantics()))
                .collect(),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<A>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Dict { entries } => {
                self.entries.len() == entries.len()
                    && self.entries.iter().zip(entries).all(
                        |((key, member), (other_key, semantics))| {
                            key == other_key
                                && semantics.matches_tensor_shape(member.shape())
                                && member.matches_semantics(semantics)
                        },
                    )
            }
            SpaceSemantics::Box { .. }
            | SpaceSemantics::Discrete { .. }
            | SpaceSemantics::MultiBinary { .. }
            | SpaceSemantics::MultiDiscrete { .. }
            | SpaceSemantics::Text { .. }
            | SpaceSemantics::Tuple { .. }
            | SpaceSemantics::Batch { .. } => false,
        }
    }

    fn fixed_tensor_shape(&self) -> result::Result<&[usize], SpaceBatchabilityIssue> {
        for (key, member) in &self.entries {
            if let Err(issue) = member.fixed_tensor_shape() {
                return Err(SpaceBatchabilityIssue::Nested {
                    path: key.clone(),
                    issue: Box::new(issue),
                });
            }
        }

        Ok(&self.shape)
    }
}

impl<A: DType, T: TensorLike<A>> SpaceSampleUniform<A, T> for DictSpace<A, T> {
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let member_shapes = composite_vec::snapshot_member_shapes(
            self.entries.iter().map(|(_, member)| member),
            "DictSpace",
        )?;
        if member_shapes != self.member_shapes {
            return Err(GymnasiumError::SpaceError(
                "DictSpace member shape changed after construction".to_string(),
            ));
        }
        let (offsets, element_count) =
            composite_vec::member_offsets(member_shapes.iter().map(Vec::as_slice))?;
        if offsets != self.offsets || element_count != self.shape[0] {
            return Err(GymnasiumError::SpaceError(
                "DictSpace member shape changed after construction".to_string(),
            ));
        }

        let mut values = space_helpers::try_reserve_space(element_count, "a DictSpace sample")?;
        for (index, (key, member)) in self.entries.iter().enumerate() {
            // The flattened layout reserves a fixed segment per member, so a
            // variable-length member (Text) would fit only when it happened to
            // sample its capacity. Refuse it before drawing instead.
            if let Err(issue) = member.fixed_tensor_shape() {
                return Err(GymnasiumError::SpaceError(format!(
                    "DictSpace member {key:?} cannot be sampled into a flattened value: {issue}"
                )));
            }
            let sampled = member.sample(rng)?;
            let sampled_shape = sampled.shape();
            if sampled_shape.as_ref() != member_shapes[index].as_slice() {
                return Err(GymnasiumError::SpaceError(format!(
                    "DictSpace member {key:?} sample has wrong shape: expected {:?}, got {:?}",
                    member_shapes[index],
                    sampled_shape.as_ref(),
                )));
            }

            let member_values = sampled.to_vec()?;
            let expected_len = offsets[index].1 - offsets[index].0;
            if member_values.len() != expected_len {
                return Err(GymnasiumError::SpaceError(format!(
                    "DictSpace member {key:?} sample has wrong element count: expected {expected_len}, got {}",
                    member_values.len(),
                )));
            }
            values.extend(member_values);
        }
        T::from_shape_vec(&self.shape, values)
    }
}
