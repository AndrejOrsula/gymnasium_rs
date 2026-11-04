//! 0-1 knapsack packing over 30 items.
//!
//! Each reset draws a fresh instance (every item's weight then value uniform in `[0, 1)`, item by
//! item) with the knapsack's capacity taken from the `capacity` parameter, or uses the pinned
//! instance. Action `i` packs the unpacked item `i`, legal while it fits in the remaining
//! capacity, and pays its value. The episode ends when no unpacked item fits, so an episode's
//! return is the packed value. A forfeit (an item already packed or too heavy) pays
//! `illegal_reward`; since values are non-negative, forfeiting never beats packing on.
//!
//! Observation `Box([122])` in `[0, 1]`: item weights (30), values (30), packed flags (30), the
//! remaining capacity as a fraction of the capacity, the capacity over the item count, then the
//! 30-item action mask. Instances are `f32`; the used capacity sums the packed weights in `f64`
//! in item order. The scalar info reports `packed_value`, `remaining_capacity` and, at the end,
//! `greedy_value`, the value the greedy value-per-weight rule packs, as a baseline.

use gymnasium_core::{GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Scene};
use rand::rngs::StdRng;

use crate::masked::{MaskedConfig, MaskedEnv, MaskedTask};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the knapsack row.
pub const KNAPSACK_ID: &str = "rs/combinatorial/knapsack";

const NAME: &str = "Knapsack";
/// Items per instance.
pub const KNAPSACK_ITEMS: usize = 30;
const ITEMS: usize = KNAPSACK_ITEMS;
const CAPACITY_RANGE: (f64, f64) = (1.0, 15.0);

task_params! {
    /// Knapsack instance and reward parameters.
    KnapsackParams {
        /// Capacity of the knapsack in each freshly drawn instance (the sum of 30 weights averages 15).
        capacity: f64 = (F64, 7.5, (1.0, 15.0), (5.0, 10.0), Dynamic, "capacity of each freshly drawn knapsack"),
        /// Reward of a step whose illegal pick forfeits the episode.
        illegal_reward: f64 = (F64, -1.0, (-1.0, 0.0), (-1.0, 0.0), Dynamic, "reward of a forfeiting illegal pick"),
    }
}

/// A partly packed knapsack instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnapsackState {
    /// Item weights.
    pub weights: [f32; ITEMS],
    /// Item values.
    pub values: [f32; ITEMS],
    /// Packed items as a bit set.
    pub packed: u32,
    /// The knapsack's capacity.
    pub capacity: f32,
}

impl KnapsackState {
    /// The empty knapsack over an instance.
    #[must_use]
    pub const fn start(weights: [f32; ITEMS], values: [f32; ITEMS], capacity: f32) -> Self {
        Self {
            weights,
            values,
            packed: 0,
            capacity,
        }
    }

    fn sum_packed(&self, of: &[f32; ITEMS]) -> f64 {
        (0..ITEMS)
            .filter(|item| self.packed >> item & 1 == 1)
            .map(|item| f64::from(of[item]))
            .sum()
    }

    /// Capacity not yet used.
    #[must_use]
    pub fn remaining(&self) -> f64 {
        f64::from(self.capacity) - self.sum_packed(&self.weights)
    }

    /// Value packed so far.
    #[must_use]
    pub fn packed_value(&self) -> f64 {
        self.sum_packed(&self.values)
    }

    /// Unpacked items that fit.
    #[must_use]
    pub fn fitting(&self) -> u32 {
        let remaining = self.remaining();
        (0..ITEMS)
            .filter(|item| {
                self.packed >> item & 1 == 0 && f64::from(self.weights[*item]) <= remaining
            })
            .fold(0, |set, item| set | 1 << item)
    }

    /// The value the greedy rule packs into the empty knapsack: items by decreasing value per
    /// weight (ties to the lower index), each packed if it still fits.
    #[must_use]
    pub fn greedy_value(&self) -> f64 {
        let mut items: Vec<usize> = (0..ITEMS).collect();
        let density = |item: usize| f64::from(self.values[item]) / f64::from(self.weights[item]);
        items.sort_by(|a, b| density(*b).total_cmp(&density(*a)).then(a.cmp(b)));
        let (mut remaining, mut value) = (f64::from(self.capacity), 0.0);
        for item in items {
            let weight = f64::from(self.weights[item]);
            if weight <= remaining {
                remaining -= weight;
                value += f64::from(self.values[item]);
            }
        }
        value
    }

    fn check(&self, fresh: bool) -> Result<(), &'static str> {
        if self
            .weights
            .iter()
            .chain(&self.values)
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err("every weight and value must be finite and within [0, 1]");
        }
        let capacity = f64::from(self.capacity);
        if !capacity.is_finite() || !(CAPACITY_RANGE.0..=CAPACITY_RANGE.1).contains(&capacity) {
            return Err("capacity must be within [1, 15]");
        }
        if self.packed & !((1 << ITEMS) - 1) != 0 || self.remaining() < 0.0 {
            return Err("the packed items must fit");
        }
        if fresh && self.packed != 0 {
            return Err("a pinned instance starts empty");
        }
        Ok(())
    }
}

/// The knapsack task marker; see [`KnapsackEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Knapsack;

/// 0-1 knapsack packing: `Discrete(30)`, `Box([122])` observation whose last 30 values are the
/// action mask, reward in `[-1, 1]`.
pub type KnapsackEnv = MaskedEnv<Knapsack>;
/// Construction options for [`KnapsackEnv`].
pub type KnapsackConfig = MaskedConfig<Knapsack>;

macro_rules! item_fields {
    ($($index:literal)*) => {
        &[$(concat!("weight_", $index), concat!("value_", $index),)* "capacity"]
    };
}

impl ResetState for KnapsackState {
    type Params = KnapsackParams;
    const ENV_NAME: &'static str = NAME;
    /// The pinned instance: `weight_<item>`, `value_<item>` per item, then `capacity`.
    const FIELD_NAMES: &'static [&'static str] = item_fields!(
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29
    );

    fn from_fields(values: &[f64]) -> Option<Self> {
        if values.len() != 2 * ITEMS + 1 {
            return None;
        }
        let weights = std::array::from_fn(|item| values[2 * item] as f32);
        let item_values = std::array::from_fn(|item| values[2 * item + 1] as f32);
        let mut state = Self::start(weights, item_values, values[2 * ITEMS] as f32);
        // A value that does not survive narrowing to `f32` fails `validate` instead of moving.
        if values
            .iter()
            .zip(
                weights
                    .iter()
                    .zip(&item_values)
                    .flat_map(|(w, v)| [w, v])
                    .chain([&state.capacity]),
            )
            .any(|(value, narrowed)| f64::from(*narrowed) != *value)
        {
            state.capacity = f32::NAN;
        }
        Some(state)
    }

    fn validate(&self, _params: &KnapsackParams) -> GymnasiumResult<()> {
        self.check(true).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!(
                "{NAME} initial_state: {reason} (values must also be exact f32 values)"
            ))
        })
    }
}

impl MaskedTask for Knapsack {
    type Params = KnapsackParams;
    type State = KnapsackState;

    const ID: &'static str = KNAPSACK_ID;
    const NAME: &'static str = NAME;
    const NUM_ACTIONS: usize = ITEMS;
    const FEATURE_LEN: usize = 3 * ITEMS + 2;
    const OBSERVATION_SHAPE: &'static [usize] = &[4 * ITEMS + 2];
    const MAX_EPISODE_STEPS: u64 = ITEMS as u64;
    // Release-build cloud-host host-batch timing (8 lanes, one thread, legal random actions),
    // 2026-11-04, where CartPole ran 72 ns against its 19 ns; not a reference-host record. Sizes
    // splits only.
    const LANE_STEP_NS: u64 = 1_000;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(1.0));
    const FRAME_RATE: u32 = 4;
    const RENDER_SIZE: (usize, usize) = (480, 360);

    fn illegal_reward(params: &KnapsackParams, _state: &KnapsackState) -> f64 {
        params.illegal_reward
    }

    fn sample(params: &KnapsackParams, rng: &mut StdRng) -> KnapsackState {
        use rand::RngExt;

        let mut weights = [0.0; ITEMS];
        let mut values = [0.0; ITEMS];
        for item in 0..ITEMS {
            weights[item] = rng.random_range(0.0..1.0_f64) as f32;
            values[item] = rng.random_range(0.0..1.0_f64) as f32;
        }
        KnapsackState::start(weights, values, params.capacity as f32)
    }

    fn legal_actions(_params: &KnapsackParams, state: &KnapsackState) -> u128 {
        u128::from(state.fitting())
    }

    fn advance(
        _params: &KnapsackParams,
        state: &KnapsackState,
        item: usize,
        _rng: &mut StdRng,
    ) -> (KnapsackState, f64) {
        let mut next = *state;
        next.packed |= 1 << item;
        (next, f64::from(state.values[item]))
    }

    fn write_features(_params: &KnapsackParams, state: &KnapsackState, out: &mut [f32]) {
        let (weights, rest) = out.split_at_mut(ITEMS);
        let (values, rest) = rest.split_at_mut(ITEMS);
        let (packed, rest) = rest.split_at_mut(ITEMS);
        weights.copy_from_slice(&state.weights);
        values.copy_from_slice(&state.values);
        for (item, flag) in packed.iter_mut().enumerate() {
            *flag = f32::from(u8::from(state.packed >> item & 1 == 1));
        }
        let capacity = f64::from(state.capacity);
        rest[0] = (state.remaining() / capacity).clamp(0.0, 1.0) as f32;
        rest[1] = (capacity / ITEMS as f64) as f32;
    }

    fn info(_params: &KnapsackParams, state: &KnapsackState, info: &mut Info) {
        info.insert("packed_value", InfoValue::F64(state.packed_value()));
        info.insert("remaining_capacity", InfoValue::F64(state.remaining()));
        if state.fitting() == 0 {
            info.insert("greedy_value", InfoValue::F64(state.greedy_value()));
        }
    }

    fn text(_params: &KnapsackParams, state: &KnapsackState) -> String {
        let packed: Vec<String> = (0..ITEMS)
            .filter(|item| state.packed >> item & 1 == 1)
            .map(|item| item.to_string())
            .collect();
        format!(
            "{NAME} value={:.6} remaining={:.6}/{:.6}\npacked: {}\n",
            state.packed_value(),
            state.remaining(),
            state.capacity,
            packed.join(" ")
        )
    }

    /// One bar per item (height its weight, brightness its value, packed items highlighted)
    /// above a gauge of the used capacity.
    fn scene(_params: &KnapsackParams, state: &KnapsackState) -> Scene {
        // The panel fills 95% of the frame, leaving the background visible around it.
        let width = 1.9 / ITEMS as f32;
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.9,
            height: 1.9,
            color: [235, 240, 245, 255],
        }];
        let fits = state.fitting();
        for item in 0..ITEMS {
            let height = 1.4 * state.weights[item];
            let shade = (60.0 + 180.0 * state.values[item]) as u8;
            let color = if state.packed >> item & 1 == 1 {
                [235, 90, 55, 255]
            } else if fits >> item & 1 == 1 {
                [40, shade, 90, 255]
            } else {
                [150, 150, 160, 255]
            };
            primitives.push(Primitive::Rect {
                x: -0.95 + (item as f32 + 0.5) * width,
                y: -0.6 + height / 2.0,
                width: 0.8 * width,
                height,
                color,
            });
        }
        let used = (1.0 - state.remaining() / f64::from(state.capacity)).clamp(0.0, 1.0) as f32;
        primitives.push(Primitive::Rect {
            x: 0.0,
            y: -0.85,
            width: 1.8,
            height: 0.12,
            color: [200, 205, 215, 255],
        });
        primitives.push(Primitive::Rect {
            x: -0.9 + 0.9 * used,
            y: -0.85,
            width: 1.8 * used,
            height: 0.12,
            color: [60, 110, 200, 255],
        });
        Scene {
            primitives,
            aspect_ratio: 4.0 / 3.0,
        }
    }

    fn state_from_features(_params: &KnapsackParams, features: &[f32]) -> Option<KnapsackState> {
        let weights: [f32; ITEMS] = features[..ITEMS].try_into().ok()?;
        let values: [f32; ITEMS] = features[ITEMS..2 * ITEMS].try_into().ok()?;
        let mut packed = 0;
        for (item, flag) in features[2 * ITEMS..3 * ITEMS].iter().enumerate() {
            match flag {
                0.0 => {}
                1.0 => packed |= 1 << item,
                _ => return None,
            }
        }
        // The capacity is published as `capacity / 30` in `f32`; recover the `f32` capacity
        // whose quotient narrows to the published value.
        let published = features[3 * ITEMS + 1];
        let guess = (f64::from(published) * ITEMS as f64) as f32;
        let capacity = [guess, guess.next_down(), guess.next_up()]
            .into_iter()
            .find(|candidate| (f64::from(*candidate) / ITEMS as f64) as f32 == published)?;
        let state = KnapsackState {
            weights,
            values,
            packed,
            capacity,
        };
        state.check(false).ok().map(|()| state)
    }
}

/// Stateless scene entry point: the knapsack an observation encodes, or `None` for a malformed
/// one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    KnapsackEnv::scene_from_observation(observation, params)
}

/// Register [`KnapsackEnv`] under [`KNAPSACK_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut gymnasium_core::Registry) -> GymnasiumResult<()> {
    crate::masked::register_task::<Knapsack>(registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn packing_until_nothing_fits_returns_the_packed_value() {
        let params = KnapsackParams::default();
        let mut rng = StdRng::seed_from_u64(9);
        let mut state = Knapsack::sample(&params, &mut rng);
        let mut total = 0.0;
        while let Some(item) =
            crate::masked::legal_iter(Knapsack::legal_actions(&params, &state)).next()
        {
            let (next, reward) = Knapsack::advance(&params, &state, item, &mut rng);
            total += reward;
            state = next;
        }
        assert!((total - state.packed_value()).abs() < 1.0e-9);
        assert!(state.remaining() >= 0.0);
        let remaining = state.remaining();
        for item in 0..ITEMS {
            if state.packed >> item & 1 == 0 {
                assert!(f64::from(state.weights[item]) > remaining);
            }
        }
    }

    #[test]
    fn greedy_packs_the_densest_items_first() {
        let mut weights = [1.0; ITEMS];
        let mut values = [0.0; ITEMS];
        weights[3] = 0.5;
        values[3] = 1.0;
        weights[7] = 0.75;
        values[7] = 0.75;
        let state = KnapsackState::start(weights, values, 1.25);
        assert!((state.greedy_value() - 1.75).abs() < 1.0e-9);
    }

    #[test]
    fn features_decode_back_to_the_state_for_awkward_capacities() {
        let mut rng = StdRng::seed_from_u64(2);
        for capacity in [1.0, 7.3, 9.999, 14.7, 15.0] {
            let params = KnapsackParams {
                capacity,
                ..KnapsackParams::default()
            };
            let mut state = Knapsack::sample(&params, &mut rng);
            state.packed = state.fitting() & 0b1;
            let mut features = vec![0.0; 3 * ITEMS + 2];
            Knapsack::write_features(&params, &state, &mut features);
            assert_eq!(
                Knapsack::state_from_features(&params, &features),
                Some(state)
            );
        }
    }
}
