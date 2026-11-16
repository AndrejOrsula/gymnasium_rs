//! One observation-backed action mask shared by random play, heuristics and neural argmax.

#[derive(Clone, Copy, Debug)]
pub(crate) struct LegalActions<'obs> {
    mask: Option<&'obs [f32]>,
}

impl<'obs> LegalActions<'obs> {
    pub(crate) fn from_observation(env: &str, observation: &'obs [f32]) -> Option<Self> {
        let (width, actions) = match env {
            "fourinarow" => (91, 7),
            "tsp" => (100, 20),
            _ => return Some(Self { mask: None }),
        };
        if observation.len() != width {
            return None;
        }
        let mask = &observation[width - actions..];
        if mask.iter().any(|value| !matches!(*value, 0.0 | 1.0))
            || !mask.iter().any(|value| *value > 0.5)
        {
            return None;
        }
        Some(Self { mask: Some(mask) })
    }

    pub(crate) fn contains(self, index: usize) -> bool {
        self.mask
            .is_none_or(|mask| mask.get(index).is_some_and(|value| *value > 0.5))
    }

    pub(crate) fn iter(self, count: usize) -> impl Iterator<Item = usize> {
        (0..count).filter(move |index| self.contains(*index))
    }

    pub(crate) fn best(self, scores: &[f32]) -> Option<usize> {
        let mut legal = self.iter(scores.len());
        let first = legal.next()?;
        Some(legal.fold(first, |best, index| {
            if scores[index] > scores[best] {
                index
            } else {
                best
            }
        }))
    }
}
