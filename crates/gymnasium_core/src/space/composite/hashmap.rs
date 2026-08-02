use crate::{
    backend::{DType, TensorLike},
    space::{
        composite::vec::{member_offsets, validate_ordered_members},
        DynSpaceSampleUniform, SpaceBatchabilityIssue, SpaceCheck, SpaceCheckIssue,
        SpaceSampleUniform, SpaceSemantics,
    },
    GymnasiumError, Result, Space,
};
use std::collections::HashSet;

/// Ordered dict-style composite space backed by flattened homogeneous tensors.
pub struct DictSpace<A: DType, T: TensorLike<A>> {
    entries: Vec<(String, DynSpaceSampleUniform<A, T>)>,
    offsets: Vec<(usize, usize)>,
    shape: Vec<usize>,
}

impl<A: DType, T: TensorLike<A>> Clone for DictSpace<A, T> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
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
            if !keys.insert(key.clone()) {
                return Err(GymnasiumError::SpaceError(format!(
                    "duplicate DictSpace key: {key}"
                )));
            }
        }

        let (offsets, element_count) =
            member_offsets(entries.iter().map(|(_, space)| space.shape()))?;
        Ok(Self {
            entries,
            offsets,
            shape: vec![element_count],
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.entries.iter().map(|(key, _)| key.as_str())
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &DynSpaceSampleUniform<A, T>)> {
        self.entries
            .iter()
            .map(|(key, space)| (key.as_str(), space))
    }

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

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        let values =
            match validate_ordered_members(value, &self.shape, self.offsets.iter(), |index| {
                self.entries[index].1.shape()
            }) {
                Ok(values) => values,
                Err(check) => return check,
            };

        for (index, (key, member)) in self.entries.iter().enumerate() {
            let (start, end) = self.offsets[index];
            let member_value = match T::from_shape_vec(member.shape(), values[start..end].to_vec())
            {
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
                            key == other_key && member.matches_semantics(semantics)
                        },
                    )
            }
            _ => false,
        }
    }

    fn fixed_tensor_shape(&self) -> std::result::Result<&[usize], SpaceBatchabilityIssue> {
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
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T> {
        let mut values = Vec::with_capacity(self.shape[0]);
        for (_, member) in &self.entries {
            values.extend(member.sample(rng)?.to_vec()?);
        }
        T::from_shape_vec(&self.shape, values)
    }
}
