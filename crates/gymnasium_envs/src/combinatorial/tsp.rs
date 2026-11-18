//! Euclidean travelling-salesperson tour construction over 20 cities in the unit square.
//!
//! Each reset draws a fresh instance (every city uniform in `[0, 1]^2`, `x` then `y`, city by
//! city) or uses the pinned one. The tour starts at city `0`; action `c` travels to the unvisited
//! city `c` and pays minus the distance travelled. The step that visits the last city also pays
//! the closing leg back to city `0` and terminates, so an episode's return is minus the tour
//! length. A forfeit (travelling to a visited city) pays `-illegal_penalty` for every leg left,
//! at least the cost of finishing with legs no longer than `illegal_penalty`.
//!
//! Observation `Box([100])` in `[0, 1]`: city `x` (20), city `y` (20), visit order (20: `k / 20`
//! for the `k`-th city visited, city `0` first, `0` for unvisited), the current city one-hot (20),
//! then the 20-city action mask. Instances are drawn and stored as `f32`, so the observation is
//! the instance exactly; distances are `f64`. The scalar info reports `tour_length` (the legs so
//! far, closed at the end) and, at the end, `nearest_neighbour_length`, the tour the greedy
//! nearest-neighbour rule builds from city `0`, as a baseline.

use std::array;
use std::f64::consts as f64_consts;

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use crate::masked::{self, MaskedConfig, MaskedEnv, MaskedTask};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the TSP row.
pub const TSP_ID: &str = "rs/combinatorial/tsp";

const NAME: &str = "Tsp";
/// Cities per instance.
pub const TSP_CITIES: usize = 20;
const CITIES: usize = TSP_CITIES;
const ALL: u32 = (1 << CITIES) - 1;

task_params! {
    /// TSP reward parameters.
    TspParams {
        /// Penalty per remaining leg (including the closing leg) of a forfeited tour.
        illegal_penalty: f64 = (F64, f64_consts::SQRT_2, (0.0, 2.0), (1.0, 2.0), Dynamic, "penalty per remaining leg of a forfeited tour"),
    }
}

/// A partial tour over a fixed instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TspState {
    /// City `x` coordinates.
    pub x: [f32; CITIES],
    /// City `y` coordinates.
    pub y: [f32; CITIES],
    /// Visit rank per city: `k` for the `k`-th city visited (city `0` is `1`), `0` if unvisited.
    pub order: [u8; CITIES],
    /// The city the tour is at.
    pub current: u8,
}

impl TspState {
    /// The fresh tour over an instance: only city `0` visited.
    #[must_use]
    pub fn start(x: [f32; CITIES], y: [f32; CITIES]) -> Self {
        let mut order = [0; CITIES];
        order[0] = 1;
        Self {
            x,
            y,
            order,
            current: 0,
        }
    }

    /// Visited cities as a bit set.
    #[must_use]
    pub fn visited(&self) -> u32 {
        self.order
            .iter()
            .enumerate()
            .filter(|(_, rank)| **rank != 0)
            .fold(0, |set, (city, _)| set | 1 << city)
    }

    /// Cities visited so far.
    #[must_use]
    pub fn visited_count(&self) -> usize {
        self.order.iter().filter(|rank| **rank != 0).count()
    }

    /// Distance between two cities.
    #[must_use]
    pub fn distance(&self, a: usize, b: usize) -> f64 {
        let dx = f64::from(self.x[a]) - f64::from(self.x[b]);
        let dy = f64::from(self.y[a]) - f64::from(self.y[b]);
        dx.hypot(dy)
    }

    /// The cities in visit order.
    #[must_use]
    pub fn tour(&self) -> Vec<usize> {
        let mut tour: Vec<usize> = (0..CITIES).filter(|c| self.order[*c] != 0).collect();
        tour.sort_by_key(|c| self.order[*c]);
        tour
    }

    /// Length of the legs so far, plus the closing leg once every city is visited.
    #[must_use]
    pub fn tour_length(&self) -> f64 {
        let tour = self.tour();
        let mut length: f64 = tour
            .windows(2)
            .map(|leg| self.distance(leg[0], leg[1]))
            .sum();
        if tour.len() == CITIES {
            length += self.distance(tour[CITIES - 1], 0);
        }
        length
    }

    /// The closed tour the nearest-neighbour rule builds from city `0` (ties to the lower index).
    #[must_use]
    pub fn nearest_neighbour_length(&self) -> f64 {
        let (mut at, mut left, mut length) = (0, ALL & !1, 0.0);
        while left != 0 {
            let next = masked::legal_iter(u128::from(left))
                .min_by(|a, b| self.distance(at, *a).total_cmp(&self.distance(at, *b)))
                .unwrap_or(0);
            length += self.distance(at, next);
            left &= !(1 << next);
            at = next;
        }
        length + self.distance(at, 0)
    }

    fn check(&self, fresh: bool) -> Result<(), &'static str> {
        if self
            .x
            .iter()
            .chain(&self.y)
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err("every city coordinate must be finite and within [0, 1]");
        }
        let count = self.visited_count();
        let mut ranks: Vec<u8> = self.order.iter().copied().filter(|r| *r != 0).collect();
        ranks.sort_unstable();
        if self.order[0] != 1 || ranks.iter().zip(1..).any(|(rank, k)| *rank != k) {
            return Err("visit ranks must run 1, 2, ... from city 0");
        }
        let current_rank = self.order.get(usize::from(self.current)).copied();
        if current_rank.map(usize::from) != Some(count) {
            return Err("the current city must be the last one visited");
        }
        if fresh && count != 1 {
            return Err("a pinned instance starts at city 0");
        }
        Ok(())
    }
}

/// The TSP task marker; see [`TspEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Tsp;

/// TSP tour construction: `Discrete(20)`, `Box([100])` observation whose last 20 values are the
/// action mask.
pub type TspEnv = MaskedEnv<Tsp>;
/// Construction options for [`TspEnv`].
pub type TspConfig = MaskedConfig<Tsp>;

macro_rules! city_fields {
    ($($index:literal)*) => {
        &[$(concat!("x_", $index), concat!("y_", $index)),*]
    };
}

impl ResetState for TspState {
    type Params = TspParams;
    const ENV_NAME: &'static str = NAME;
    /// The pinned instance: `x_<city>`, `y_<city>` per city.
    const FIELD_NAMES: &'static [&'static str] =
        city_fields!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19);

    fn from_fields(values: &[f64]) -> Option<Self> {
        if values.len() != 2 * CITIES {
            return None;
        }
        let x = array::from_fn(|c| values[2 * c] as f32);
        let y = array::from_fn(|c| values[2 * c + 1] as f32);
        let mut state = Self::start(x, y);
        // A value that does not survive narrowing to `f32` fails `validate` instead of moving.
        if values
            .iter()
            .zip(x.iter().zip(&y).flat_map(|(x, y)| [x, y]))
            .any(|(value, narrowed)| f64::from(*narrowed) != *value)
        {
            state.x[0] = f32::NAN;
        }
        Some(state)
    }

    fn validate(&self, _params: &TspParams) -> GymnasiumResult<()> {
        self.check(true).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!(
                "{NAME} initial_state: {reason} (coordinates must also be exact f32 values)"
            ))
        })
    }
}

impl MaskedTask for Tsp {
    type Params = TspParams;
    type State = TspState;

    const ID: &'static str = TSP_ID;
    const NAME: &'static str = NAME;
    const NUM_ACTIONS: usize = CITIES;
    const FEATURE_LEN: usize = 4 * CITIES;
    const OBSERVATION_SHAPE: &'static [usize] = &[5 * CITIES];
    const MAX_EPISODE_STEPS: u64 = CITIES as u64;
    // Release-build cloud-host host-batch timing (8 lanes, one thread, legal random actions),
    // 2026-11-04, where CartPole ran 72 ns against its 19 ns; not a reference-host record. Sizes
    // splits only.
    const LANE_STEP_NS: u64 = 300;
    // A leg plus the closing leg is at most `2 sqrt 2`; a forfeit at most `2` per leg left.
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-2.0 * CITIES as f64), Some(0.0));
    const FRAME_RATE: u32 = 4;
    const RENDER_SIZE: (usize, usize) = (480, 480);

    fn illegal_reward(params: &TspParams, state: &TspState) -> f64 {
        let legs_left = CITIES - state.visited_count() + 1;
        -params.illegal_penalty * legs_left as f64
    }

    fn sample(_params: &TspParams, rng: &mut StdRng) -> TspState {
        use rand::RngExt;

        let mut x = [0.0; CITIES];
        let mut y = [0.0; CITIES];
        for city in 0..CITIES {
            x[city] = rng.random_range(0.0..1.0_f64) as f32;
            y[city] = rng.random_range(0.0..1.0_f64) as f32;
        }
        TspState::start(x, y)
    }

    fn legal_actions(_params: &TspParams, state: &TspState) -> u128 {
        u128::from(ALL & !state.visited())
    }

    fn advance(
        _params: &TspParams,
        state: &TspState,
        city: usize,
        _rng: &mut StdRng,
    ) -> (TspState, f64) {
        let mut next = *state;
        let mut reward = -state.distance(usize::from(state.current), city);
        next.order[city] = (state.visited_count() + 1) as u8;
        next.current = city as u8;
        if next.visited_count() == CITIES {
            reward -= next.distance(city, 0);
        }
        (next, reward)
    }

    fn write_features(_params: &TspParams, state: &TspState, out: &mut [f32]) {
        let (x, rest) = out.split_at_mut(CITIES);
        let (y, rest) = rest.split_at_mut(CITIES);
        let (order, current) = rest.split_at_mut(CITIES);
        x.copy_from_slice(&state.x);
        y.copy_from_slice(&state.y);
        for city in 0..CITIES {
            order[city] = f32::from(state.order[city]) / CITIES as f32;
            current[city] = f32::from(u8::from(usize::from(state.current) == city));
        }
    }

    fn info(_params: &TspParams, state: &TspState, info: &mut Info) {
        info.insert("tour_length", InfoValue::F64(state.tour_length()));
        if state.visited_count() == CITIES {
            info.insert(
                "nearest_neighbour_length",
                InfoValue::F64(state.nearest_neighbour_length()),
            );
        }
    }

    fn text(_params: &TspParams, state: &TspState) -> String {
        let tour: Vec<String> = state.tour().iter().map(ToString::to_string).collect();
        format!(
            "{NAME} visited {}/{CITIES} length={:.6}\ntour: {}\n",
            state.visited_count(),
            state.tour_length(),
            tour.join(" ")
        )
    }

    fn scene(_params: &TspParams, state: &TspState) -> Scene {
        // The unit square fills 90% of the frame, leaving the background visible around it.
        let at = |city: usize| (1.8 * state.x[city] - 0.9, 1.8 * state.y[city] - 0.9);
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.9,
            height: 1.9,
            color: [235, 240, 245, 255],
        }];
        let tour = state.tour();
        let mut legs: Vec<(usize, usize)> = tour.windows(2).map(|leg| (leg[0], leg[1])).collect();
        if tour.len() == CITIES {
            legs.push((tour[CITIES - 1], 0));
        }
        for (a, b) in legs {
            let ((x1, y1), (x2, y2)) = (at(a), at(b));
            primitives.push(Primitive::Line {
                x1,
                y1,
                x2,
                y2,
                width: 0.012,
                color: [60, 110, 200, 255],
            });
        }
        for city in 0..CITIES {
            let (x, y) = at(city);
            let color = if city == usize::from(state.current) {
                [235, 90, 55, 255]
            } else if city == 0 {
                [55, 170, 90, 255]
            } else if state.order[city] != 0 {
                [60, 110, 200, 255]
            } else {
                [90, 95, 110, 255]
            };
            primitives.push(Primitive::Circle {
                x,
                y,
                radius: 0.035,
                color,
            });
        }
        Scene {
            primitives,
            aspect_ratio: 1.0,
        }
    }

    fn state_from_features(_params: &TspParams, features: &[f32]) -> Option<TspState> {
        let x: [f32; CITIES] = features[..CITIES].try_into().ok()?;
        let y: [f32; CITIES] = features[CITIES..2 * CITIES].try_into().ok()?;
        let mut state = TspState::start(x, y);
        for city in 0..CITIES {
            let rank = f64::from(features[2 * CITIES + city]) * CITIES as f64;
            if (rank - rank.round()).abs() > 1.0e-3 {
                return None;
            }
            state.order[city] = rank.round() as u8;
        }
        let current = features[3 * CITIES..]
            .iter()
            .position(|flag| *flag == 1.0)?;
        state.current = current as u8;
        state.check(false).ok().map(|()| state)
    }
}

/// Stateless scene entry point: the tour an observation encodes, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    TspEnv::scene_from_observation(observation, params)
}

/// Register [`TspEnv`] under [`TSP_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    masked::register_task::<Tsp>(registry)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    fn square() -> TspState {
        // Twenty cities on the unit square's boundary, counter-clockwise from the origin.
        let mut x = [0.0; CITIES];
        let mut y = [0.0; CITIES];
        for city in 0..CITIES {
            let t = city as f32 / 5.0;
            let (side, offset) = ((t as usize) % 4, t.fract());
            (x[city], y[city]) = match side {
                0 => (offset, 0.0),
                1 => (1.0, offset),
                2 => (1.0 - offset, 1.0),
                _ => (0.0, 1.0 - offset),
            };
        }
        TspState::start(x, y)
    }

    #[test]
    fn the_perimeter_tour_returns_minus_its_length() {
        let params = TspParams::default();
        let mut state = square();
        let mut rng = StdRng::seed_from_u64(0);
        let mut total = 0.0;
        for city in 1..CITIES {
            assert_ne!(Tsp::legal_actions(&params, &state) >> city & 1, 0);
            let (next, reward) = Tsp::advance(&params, &state, city, &mut rng);
            total += reward;
            state = next;
        }
        assert_eq!(Tsp::legal_actions(&params, &state), 0);
        assert!((total + 4.0).abs() < 1.0e-6, "{total}");
        assert!((state.tour_length() - 4.0).abs() < 1.0e-6);
        assert!((state.nearest_neighbour_length() - 4.0).abs() < 1.0e-6);
    }

    #[test]
    fn features_decode_back_to_the_state() {
        let params = TspParams::default();
        let mut rng = StdRng::seed_from_u64(5);
        let mut state = Tsp::sample(&params, &mut rng);
        for city in [7, 3, 12] {
            state = Tsp::advance(&params, &state, city, &mut rng).0;
        }
        let mut features = vec![0.0; 4 * CITIES];
        Tsp::write_features(&params, &state, &mut features);
        assert_eq!(Tsp::state_from_features(&params, &features), Some(state));
        assert_eq!(state.tour(), vec![0, 7, 3, 12]);
    }
}
