//! The catalog rows a swarm runs, how many lanes each admits, and each lane's parameters: single
//! writes, randomization and sweeps, applied to every lane or to none.

use std::collections::BTreeMap;

use gymnasium::envs::AnyNativeBatchEnv;
use gymnasium::{GymnasiumError, GymnasiumResult, InfoValue, ParamSchema};

use super::swarm::{Simulator, Swarm};
use crate::params;
use crate::rng::SplitMix64;

/// Largest lane ceiling (a 128 x 128 map); Rapier and Shepherd cap at 1,024, RGB rows at 256.
pub const MAX_LANES: usize = 16_384;
const RAPIER_MAX_LANES: usize = 1_024;
/// Lane cap of the pixel-observation rows (`maze`, `wildfire`), whose 3,072-value frames make
/// each lane far larger than a state-vector row.
const PIXEL_MAX_LANES: usize = 256;

/// One environment the page runs: the short name it uses and the public catalog row behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DemoEnvironment {
    /// The page's short name, such as `cartpole`.
    pub short: &'static str,
    /// The public catalog row ID, such as `rs/classic_control/cart_pole`.
    pub id: &'static str,
}

/// The environments the page runs, by short name and public catalog row ID. Each row runs its
/// default option combination: the continuous form of `cartpole` (balance), `acrobot` (the
/// Control Suite swing-up), `mountaincar` and `lander`, the default `gridworld` map and the
/// `maze` beacon task.
pub const ENVIRONMENTS: &[DemoEnvironment] = &[
    DemoEnvironment {
        short: "cartpole",
        id: "rs/classic_control/cart_pole",
    },
    DemoEnvironment {
        short: "mountaincar",
        id: "rs/classic_control/mountain_car",
    },
    DemoEnvironment {
        short: "acrobot",
        id: "rs/classic_control/acrobot",
    },
    DemoEnvironment {
        short: "pendulum",
        id: "rs/classic_control/pendulum",
    },
    DemoEnvironment {
        short: "flappy",
        id: "rs/classic_control/flappy",
    },
    DemoEnvironment {
        short: "pointmass",
        id: "rs/classic_control/point_mass",
    },
    DemoEnvironment {
        short: "taxi",
        id: "rs/toy_text/taxi",
    },
    DemoEnvironment {
        short: "blackjack",
        id: "rs/toy_text/blackjack",
    },
    DemoEnvironment {
        short: "gridworld",
        id: "rs/toy_text/grid_world",
    },
    DemoEnvironment {
        short: "lander",
        id: "rs/physics/lander",
    },
    DemoEnvironment {
        short: "reacher",
        id: "rs/physics/reacher",
    },
    DemoEnvironment {
        short: "pusher",
        id: "rs/physics/pusher",
    },
    DemoEnvironment {
        short: "maze",
        id: "rs/maze/maze",
    },
    DemoEnvironment {
        short: "wildfire",
        id: "rs/fields/wildfire",
    },
    DemoEnvironment {
        short: "shepherd",
        id: "rs/swarm/shepherd",
    },
    DemoEnvironment {
        short: "fourinarow",
        id: "rs/board_games/four_in_a_row",
    },
    DemoEnvironment {
        short: "tsp",
        id: "rs/combinatorial/tsp",
    },
    DemoEnvironment {
        short: "volleyball",
        id: "rs/arcade/volleyball",
    },
];

/// One axis of [`Swarm::sweep`]: a Dynamic `F64` parameter and the range its cells cover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepAxis<'name> {
    /// Canonical Dynamic `F64` field name.
    pub name: &'name str,
    /// Inclusive lower bound used to generate sweep values.
    pub low: f64,
    /// Inclusive upper bound used to generate sweep values.
    pub high: f64,
}

impl Swarm {
    /// The environment's published parameter schema.
    #[must_use]
    pub fn schema(&self) -> ParamSchema {
        self.schema
    }

    /// Write one parameter on every lane, or on none: the environments validate the value and
    /// refuse Static fields, and if any lane refuses, every lane keeps its previous value.
    /// Nothing is clamped here. Like every parameter write, it clears the return statistics,
    /// which describe the old parameters, leaves the episodes in flight unrecorded, and redraws
    /// the start of lanes that have not stepped. Returns the canonical name of the field written.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `name` is neither a field nor an alias of
    /// [`Swarm::schema`], or if `value` does not fit the field's kind: an integer field needs an
    /// integer of magnitude below 2^53, a boolean field 0 or 1, and an `F64` field a finite value.
    /// Propagates a lane's refusal of the write (a Static field or a domain violation), after which
    /// every lane keeps its previous value; if restoring an earlier lane then also fails, the
    /// [`GymnasiumError::ValueError`] names the lanes left changed. Also propagates errors from
    /// redrawing the start of lanes that have not stepped, and a resident swarm's device
    /// refusals and failures.
    pub fn set_param(&mut self, name: &str, value: f64) -> GymnasiumResult<&'static str> {
        let (name, value) = params::param_value(self.schema, name, value)?;
        let map = BTreeMap::from([(name.to_owned(), value)]);
        self.write_lanes(&vec![map; self.lanes.len()])?;
        Ok(name)
    }

    /// Apply `maps[i]` to lane `i` for every lane, or to none. Keys must be canonical names.
    fn write_lanes(&mut self, maps: &[BTreeMap<String, InfoValue>]) -> GymnasiumResult<()> {
        let untouched = self.tally.total_steps == 0;
        match &mut self.sim {
            Simulator::Host(batch) => write_host_lanes(batch, maps)?,
            Simulator::Scalar(vector) => {
                if untouched {
                    let seeds = self.lanes.iter().map(|lane| Some(lane.seed)).collect();
                    vector.rebuild(maps, seeds)?;
                } else {
                    vector.write_lanes(maps)?;
                }
            }
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => resident.write_lanes(self.schema, maps)?,
        }
        // Before anything has stepped, the redraw starts from each lane's construction seed, so
        // a reset swarm still replays a new one written the same way.
        match &mut self.sim {
            Simulator::Host(batch) => {
                for (index, lane) in self.lanes.iter_mut().enumerate() {
                    if lane.episode_steps == 0 {
                        // Its start was drawn under the old parameters; draw it again under the
                        // new ones.
                        batch.reset_lane(index, untouched.then_some(lane.seed))?;
                        lane.begin_episode();
                    } else {
                        lane.memory.retune();
                        lane.straddles_write = true;
                    }
                }
            }
            Simulator::Scalar(vector) => {
                if !untouched {
                    let mask = self
                        .lanes
                        .iter()
                        .map(|lane| lane.episode_steps == 0)
                        .collect();
                    vector.reset_lanes(mask, vec![None; self.lanes.len()])?;
                }
                for lane in &mut self.lanes {
                    if untouched || lane.episode_steps == 0 {
                        lane.begin_episode();
                    } else {
                        lane.memory.retune();
                        lane.straddles_write = true;
                    }
                }
            }
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => {
                // The device resets every lane or none. Untouched, that is the same redraw; once
                // lanes have stepped, an ended lane draws its next start under the new values
                // anyway, and every other episode in flight straddles the write.
                if untouched {
                    resident.reset()?;
                }
                for (index, lane) in self.lanes.iter_mut().enumerate() {
                    if untouched {
                        lane.begin_episode();
                    } else if !resident.ended[index] {
                        lane.memory.retune();
                        lane.straddles_write = true;
                    }
                }
            }
        }
        self.clear_returns();
        Ok(())
    }

    /// Give each lane its own values for every Dynamic `F64` field, drawn uniformly from the
    /// schema's default randomization range. `spread` in `[0, 1]` shrinks that range around the
    /// default, so 0 restores the defaults. Draws depend only on the swarm seed and `roll`, so a
    /// `(spread, roll)` pair always reproduces the same lanes. All lanes change or none do.
    ///
    /// # Errors
    ///
    /// Propagates the same write errors as [`Swarm::set_param`] after its name and value checks:
    /// a lane's refusal of its drawn values (a NaN `spread` draws NaN), a failed rollback, a failed
    /// redraw, and a resident swarm's device refusals and failures.
    pub fn randomize(&mut self, spread: f64, roll: u64) -> GymnasiumResult<()> {
        let spread = spread.clamp(0.0, 1.0);
        let mut rng = SplitMix64(
            self.seed ^ 0xd1b5_4a32_d192_ed03 ^ roll.wrapping_mul(0x9e37_79b9_7f4a_7c15),
        );
        let mut maps = Vec::with_capacity(self.lanes.len());
        for _ in 0..self.lanes.len() {
            let mut map = BTreeMap::new();
            for field in self.schema.searchable_fields() {
                let (low, high) = field.default_range;
                let low = field.default + (low - field.default) * spread;
                let high = field.default + (high - field.default) * spread;
                let value = low + (high - low) * rng.unit();
                map.insert(field.name.to_owned(), InfoValue::F64(value));
            }
            maps.push(map);
        }
        self.write_lanes(&maps)
    }

    /// Lay the lanes out as a grid `columns` cells wide over two Dynamic `F64` parameters: lane
    /// `i` takes the centre of x cell `i % columns` and y cell `i / columns`, spaced
    /// geometrically for log-scale fields. The axes may have different cell counts. Every other
    /// searchable parameter returns to its default, then all lanes and statistics reset. If any
    /// lane refuses its cell, no lane changes and nothing resets. Returns the row count.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] before anything changes if `columns` is zero or does
    /// not divide the lane count, if both axes name the same field, if an axis does not name a
    /// Dynamic `F64` field (aliases are not resolved), or if an axis range is not finite, is empty
    /// or reversed, or starts at or below zero on a log-scale field. Propagates the same write
    /// errors as [`Swarm::set_param`] and then any error from [`Swarm::reset`].
    pub fn sweep(
        &mut self,
        x: &SweepAxis<'_>,
        y: &SweepAxis<'_>,
        columns: usize,
    ) -> GymnasiumResult<usize> {
        let lanes = self.lanes.len();
        if columns == 0 || !lanes.is_multiple_of(columns) {
            return Err(GymnasiumError::ValueError(format!(
                "a sweep needs a lane count divisible by its column count, got {lanes} lanes \
                 in {columns} columns"
            )));
        }
        let rows = lanes / columns;
        if x.name == y.name {
            return Err(GymnasiumError::ValueError(format!(
                "sweep axes must differ, both are {:?}",
                x.name
            )));
        }
        let x_log = self.sweep_axis_is_log(x)?;
        let y_log = self.sweep_axis_is_log(y)?;
        let defaults: BTreeMap<String, InfoValue> = self
            .schema
            .searchable_fields()
            .map(|field| (field.name.to_owned(), InfoValue::F64(field.default)))
            .collect();
        let maps = (0..self.lanes.len())
            .map(|index| {
                let mut map = defaults.clone();
                let cell_x = params::axis_value(x, x_log, index % columns, columns);
                let cell_y = params::axis_value(y, y_log, index / columns, rows);
                map.insert(x.name.to_owned(), InfoValue::F64(cell_x));
                map.insert(y.name.to_owned(), InfoValue::F64(cell_y));
                map
            })
            .collect::<Vec<_>>();
        self.write_lanes(&maps)?;
        self.reset()?;
        Ok(rows)
    }

    /// Whether `axis` names a searchable (Dynamic `F64`) field with log scale; errors for any
    /// other field or an empty or non-finite range. Domain checks stay with the environment.
    fn sweep_axis_is_log(&self, axis: &SweepAxis<'_>) -> GymnasiumResult<bool> {
        let field = self
            .schema
            .searchable_fields()
            .find(|field| field.name == axis.name)
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "{:?} is not a Dynamic f64 parameter of {}",
                    axis.name, self.env_id
                ))
            })?;
        let log = field.scale.as_str() == "log";
        if !(axis.low.is_finite() && axis.high.is_finite() && axis.low < axis.high)
            || (log && axis.low <= 0.0)
        {
            return Err(GymnasiumError::ValueError(format!(
                "invalid sweep range {}..{} for {:?}",
                axis.low, axis.high, axis.name
            )));
        }
        Ok(log)
    }

    /// Current value of one parameter on one lane, by canonical name or alias.
    #[must_use]
    pub fn param(&self, lane: usize, name: &str) -> Option<f64> {
        match &self.sim {
            Simulator::Host(batch) => {
                let map = batch.lane_params_map(lane).ok()?;
                let name = self.schema.field(name).map_or(name, |field| field.name);
                match map.get(name)? {
                    InfoValue::F64(value) => Some(*value),
                    InfoValue::I64(value) => Some(*value as f64),
                    InfoValue::U64(value) => Some(*value as f64),
                    InfoValue::Bool(value) => Some(f64::from(u8::from(*value))),
                    InfoValue::Null
                    | InfoValue::String(_)
                    | InfoValue::List(_)
                    | InfoValue::Map(_) => None,
                }
            }
            Simulator::Scalar(vector) => {
                let params = vector.lane_params(lane)?;
                let field = self.schema.field(name)?;
                params.get(self.schema.index_of(field.name)?).copied()
            }
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => {
                Some(resident.params.get(lane)?[self.schema.index_of(name)?])
            }
        }
    }
}

/// Check the lane budget and resolve `env` to its short name and canonical ID.
pub(super) fn admit(env: &str, lanes: usize) -> GymnasiumResult<DemoEnvironment> {
    if lanes == 0 {
        return Err(GymnasiumError::ValueError(format!(
            "lane count must be positive, got {lanes}"
        )));
    }
    let resolved = resolve(env)?;
    let maximum = max_lanes(env)?;
    if lanes > maximum {
        return Err(GymnasiumError::ValueError(format!(
            "lane count for {} must be in 1..={maximum}, got {lanes}",
            resolved.id
        )));
    }
    Ok(resolved)
}

/// Maximum simultaneous lanes admitted for a short name or canonical environment ID.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] if `env` is neither a short name nor a canonical ID in
/// [`ENVIRONMENTS`].
pub fn max_lanes(env: &str) -> GymnasiumResult<usize> {
    let id = resolve(env)?.id;
    Ok(if id == "rs/maze/maze" || id == "rs/fields/wildfire" {
        PIXEL_MAX_LANES
    } else if uses_scalar_vector(id) || id == "rs/swarm/shepherd" {
        RAPIER_MAX_LANES
    } else {
        MAX_LANES
    })
}

pub(super) fn uses_scalar_vector(id: &str) -> bool {
    matches!(
        id,
        "rs/classic_control/acrobot"
            | "rs/physics/lander"
            | "rs/physics/reacher"
            | "rs/physics/pusher"
    )
}

fn resolve(env: &str) -> GymnasiumResult<DemoEnvironment> {
    ENVIRONMENTS
        .iter()
        .copied()
        .find(|environment| environment.short == env || environment.id == env)
        .ok_or_else(|| GymnasiumError::ValueError(format!("unknown demo environment {env:?}")))
}

/// Apply `maps[i]` to lane `i` of a host batch for every lane, or roll the lanes already written
/// back to their previous values of the written fields and return the refusal. Keys must be
/// canonical names, which is how the previous values are read back. Each lane validates its whole
/// map before storing any of it, and a lane's previous values passed that check, so the rollback
/// is not expected to be refused; if it is, every lane is still tried and the error names the
/// lanes left changed.
fn write_host_lanes(
    batch: &mut AnyNativeBatchEnv,
    maps: &[BTreeMap<String, InfoValue>],
) -> GymnasiumResult<()> {
    params::write_lanes_all_or_nothing(
        batch,
        maps.len(),
        |batch, index| {
            let current = batch.lane_params_map(index)?;
            Ok(maps[index]
                .keys()
                .filter_map(|name| Some((name.clone(), current.get(name)?.clone())))
                .collect::<BTreeMap<String, InfoValue>>())
        },
        |batch, index| batch.set_lane_params_map(index, &maps[index]),
        AnyNativeBatchEnv::set_lane_params_map,
        "restoring the earlier lanes then failed for",
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::Policy;

    #[test]
    fn bridge_roster_has_eighteen_distinct_public_rows() {
        let ids: BTreeSet<_> = ENVIRONMENTS
            .iter()
            .map(|environment| environment.id)
            .collect();
        assert_eq!(ENVIRONMENTS.len(), 18);
        assert_eq!(ids.len(), 18);
        assert!(!ids.contains("rs/meta/hidden_lander"));
        assert!(resolve("hiddenlander").is_err());
    }

    fn seeded_return(short: &str, seed: u64, policy: &Policy) -> f32 {
        let mut swarm = Swarm::try_new(short, 16, seed).unwrap();
        let mut returns = [0.0; 16];
        let mut finished = [false; 16];
        let limit = swarm.host_batch().max_episode_steps().unwrap();
        for _ in 0..limit {
            swarm.step(policy).unwrap();
            for lane in 0..16 {
                if !finished[lane] {
                    let transition = swarm.last_transition(lane).unwrap();
                    returns[lane] += transition.reward;
                    finished[lane] = transition.terminated || transition.truncated;
                }
            }
            if finished.iter().all(|done| *done) {
                break;
            }
        }
        assert!(finished.iter().all(|done| *done), "{short} did not finish");
        returns.iter().sum::<f32>() / 16.0
    }

    fn beats_random(short: &str, minimum: f32, margin: f32) {
        let scores = [3, 7, 19].map(|seed| {
            let heuristic = seeded_return(short, seed, &Policy::Controller);
            let random = seeded_return(short, seed, &Policy::Random);
            println!("{short} seed {seed}: heuristic {heuristic:.6}, random {random:.6}");
            (seed, heuristic, random)
        });
        for (seed, heuristic, random) in scores {
            assert!(
                heuristic > minimum,
                "{short} seed {seed}: {heuristic} <= bar {minimum}"
            );
            assert!(
                heuristic > random + margin,
                "{short} seed {seed}: {heuristic} <= random {random} + {margin}"
            );
        }
    }

    fn draws_host_row(short: &str, id: &str, width: usize) {
        for name in [short, id] {
            let mut swarm = Swarm::try_new(name, 2, 7).unwrap();
            assert_eq!(swarm.env_id(), id);
            assert_eq!(swarm.observation(0).unwrap().len(), width);
            for policy in [Policy::Controller, Policy::Random, Policy::Editable] {
                swarm.step(&policy).unwrap();
                for lane in 0..2 {
                    assert!(
                        swarm
                            .observation(lane)
                            .unwrap()
                            .iter()
                            .all(|v| v.is_finite())
                    );
                    assert_ne!(swarm.scene(lane).unwrap().primitives.len(), 0);
                }
            }
        }
    }

    #[test]
    fn volleyball_bridge_draws_and_beats_random() {
        draws_host_row("volleyball", "rs/arcade/volleyball", 12);
        let swarm = Swarm::try_new("volleyball", 2, 7).unwrap();
        assert_eq!(swarm.discrete_actions(), 6);
        beats_random("volleyball", -1.0, 3.0);
    }

    fn pixel_editor_fits_share_budget(short: &str) {
        let swarm = Swarm::try_new(short, 1, 7).unwrap();
        // JS serializes f32 weights as f64 numbers. The complete export must fit 64 KiB,
        // including metadata; keep 4 KiB spare rather than raising the bounded pc1 limit.
        let weights: Vec<f64> = swarm
            .editable_weights()
            .iter()
            .map(|value| f64::from(*value))
            .collect();
        assert!(serde_json::to_vec(&weights).unwrap().len() < 60 * 1024);
        assert!(weights.len() < 4096);
        assert_eq!(max_lanes(short).unwrap(), 256);
        assert!(Swarm::try_new(short, 257, 7).is_err());
    }

    #[test]
    fn wildfire_bridge_draws_and_beats_random_with_bounded_editor() {
        draws_host_row("wildfire", "rs/fields/wildfire", 3072);
        pixel_editor_fits_share_budget("wildfire");
        beats_random("wildfire", -8.5, 0.1);
    }

    #[test]
    fn maze_bridge_draws_and_beats_random_with_bounded_editor() {
        draws_host_row("maze", "rs/maze/maze", 3072);
        pixel_editor_fits_share_budget("maze");
        beats_random("maze", -4.8, 0.1);
    }

    #[test]
    fn shepherd_bridge_draws_and_beats_random() {
        draws_host_row("shepherd", "rs/swarm/shepherd", 103);
        assert_eq!(max_lanes("shepherd").unwrap(), 1024);
        assert!(Swarm::try_new("shepherd", 1025, 7).is_err());
        beats_random("shepherd", 0.25, 0.15);
    }

    #[test]
    fn tsp_seeded_heuristic_beats_legal_random() {
        // Sixteen first episodes per seed; short tours must beat legal random by two units.
        beats_random("tsp", -7.0, 2.0);
    }

    #[test]
    fn fourinarow_bridge_plays_legal_moves_and_beats_random() {
        for policy in [Policy::Random, Policy::Controller, Policy::Editable] {
            let mut swarm = Swarm::try_new("fourinarow", 2, 7).unwrap();
            assert_eq!(swarm.env_id(), "rs/board_games/four_in_a_row");
            for _ in 0..84 {
                let masks: Vec<Vec<f32>> = (0..2)
                    .map(|lane| swarm.observation(lane).unwrap()[84..].to_vec())
                    .collect();
                swarm.step(&policy).unwrap();
                for (lane, mask) in masks.iter().enumerate() {
                    assert!(mask[swarm.last_transition(lane).unwrap().action[0] as usize] > 0.5);
                    assert_ne!(swarm.scene(lane).unwrap().primitives.len(), 0);
                }
            }
        }
        beats_random("fourinarow", -0.8, 0.15);
    }

    #[test]
    fn tsp_bridge_completes_legal_tours_and_draws() {
        for policy in [Policy::Random, Policy::Controller, Policy::Editable] {
            let mut swarm = Swarm::try_new("tsp", 2, 7).unwrap();
            assert_eq!(swarm.env_id(), "rs/combinatorial/tsp");
            for _ in 0..38 {
                let masks: Vec<Vec<f32>> = (0..2)
                    .map(|lane| swarm.observation(lane).unwrap()[80..].to_vec())
                    .collect();
                swarm.step(&policy).unwrap();
                for (lane, mask) in masks.iter().enumerate() {
                    let transition = swarm.last_transition(lane).unwrap();
                    assert!(mask[transition.action[0] as usize] > 0.5);
                    assert_ne!(swarm.scene(lane).unwrap().primitives.len(), 0);
                }
            }
            assert!(swarm.lane_episodes().all(|count| count == 2));
        }
    }

    #[test]
    fn continuous_cartpole_constructs_a_host_swarm() {
        let (short, id) = ("cartpole", "rs/classic_control/cart_pole");
        for name in [short, id] {
            let mut swarm = Swarm::try_new(name, 2, 7).unwrap();
            assert_eq!(swarm.env_id(), id);
            assert!(matches!(swarm.sim, Simulator::Host(_)));
            assert_eq!(max_lanes(name).unwrap(), MAX_LANES);
            assert_eq!(swarm.action_bounds(), vec![-1.0, 1.0]);
            for policy in [Policy::Controller, Policy::Random] {
                swarm.step(&policy).unwrap();
                for lane in 0..2 {
                    let obs = swarm.observation(lane).unwrap();
                    assert_eq!(obs.len(), 5);
                    assert!(obs.iter().all(|v| v.is_finite()));
                    assert_ne!(
                        swarm.scene(lane).unwrap().primitives.len(),
                        0,
                        "lane {lane} drew nothing"
                    );
                }
            }
        }
    }

    #[test]
    fn continuous_acrobot_constructs_a_scalar_swarm() {
        let (short, id, width, bound) = ("acrobot", "rs/classic_control/acrobot", 6, 1.0);
        for name in [short, id] {
            let mut swarm = Swarm::try_new(name, 2, 7).unwrap();
            assert_eq!(swarm.env_id(), id);
            assert!(matches!(swarm.sim, Simulator::Scalar(_)));
            assert_eq!(max_lanes(name).unwrap(), RAPIER_MAX_LANES);
            assert!(Swarm::try_new(name, RAPIER_MAX_LANES + 1, 7).is_err());
            let expected = [-bound, bound].map(f32::to_bits);
            assert!(
                swarm
                    .action_bounds()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|pair| pair.map(f32::to_bits) == expected)
            );
            for policy in [Policy::Random, Policy::Controller] {
                swarm.step(&policy).unwrap();
                for lane in 0..2 {
                    let obs = swarm.observation(lane).unwrap();
                    assert_eq!(obs.len(), width);
                    assert!(obs.iter().all(|v| v.is_finite()));
                    assert_ne!(
                        swarm.scene(lane).unwrap().primitives.len(),
                        0,
                        "lane {lane} drew nothing"
                    );
                }
            }
        }
    }

    #[test]
    fn lane_counts_outside_the_budget_are_refused() {
        assert!(Swarm::try_new("cartpole", 0, 0).is_err());
        assert!(Swarm::try_new("cartpole", MAX_LANES + 1, 0).is_err());
        for env in ["lander", "acrobot", "reacher", "pusher"] {
            assert!(
                Swarm::try_new(env, RAPIER_MAX_LANES + 1, 0).is_err(),
                "{env}"
            );
            assert_eq!(max_lanes(env).unwrap(), RAPIER_MAX_LANES, "{env}");
        }
        assert!(Swarm::try_new("no_such_env", 1, 0).is_err());
        assert_eq!(max_lanes("taxi").unwrap(), MAX_LANES);
    }

    #[test]
    fn default_randomization_works_for_every_row_at_ui_lane_counts() {
        for &DemoEnvironment { short, .. } in ENVIRONMENTS {
            for lanes in [1, 7] {
                for (spread, roll) in [(0.5, 3), (1.0, 29)] {
                    let mut swarm = Swarm::try_new(short, lanes, 41).unwrap();
                    swarm.randomize(spread, roll).unwrap_or_else(|error| {
                        panic!("{short} randomize spread={spread}, lanes={lanes}: {error}")
                    });
                    assert_eq!(swarm.lanes(), lanes, "{short}");
                    for lane in 0..lanes {
                        assert!(swarm.observation(lane).is_some(), "{short} lane {lane}");
                    }
                }
            }
        }
    }

    #[test]
    fn rapier_lane_ceiling_is_admitted_without_a_throughput_claim() {
        let swarm = Swarm::try_new("lander", RAPIER_MAX_LANES, 101).unwrap();
        assert_eq!(swarm.lanes(), RAPIER_MAX_LANES);
        assert!(swarm.observation(RAPIER_MAX_LANES - 1).is_some());
    }

    #[test]
    fn rapier_fallback_reseeds_after_parameter_writes_and_refused_writes_are_atomic() {
        for short in ["lander", "acrobot", "reacher", "pusher"] {
            let mut swarm = Swarm::try_new(short, 2, 19).unwrap();
            let field = swarm.schema().searchable_fields().next().unwrap();
            let value = f64::midpoint(field.default_range.0, field.default_range.1);
            swarm.set_param(field.name, value).unwrap();
            let written_observations = (0..2)
                .map(|lane| swarm.observation(lane).unwrap().to_vec())
                .collect::<Vec<_>>();
            let params_before = (0..2)
                .map(|lane| swarm.param(lane, field.name).unwrap())
                .collect::<Vec<_>>();
            assert!(swarm.set_param(field.name, f64::NAN).is_err(), "{short}");
            assert_eq!(swarm.total_steps(), 0, "{short}");
            for (lane, previous) in params_before.iter().enumerate() {
                let current = swarm.param(lane, field.name).unwrap();
                assert_eq!(
                    current.to_bits(),
                    previous.to_bits(),
                    "{current} != {previous}"
                );
            }

            let mut replay = Swarm::try_new(short, 2, 19).unwrap();
            replay.set_param(field.name, value).unwrap();
            assert_eq!(
                (0..2)
                    .map(|lane| replay.observation(lane).unwrap().to_vec())
                    .collect::<Vec<_>>(),
                written_observations,
                "{short} reset after parameter write"
            );

            swarm.step(&Policy::Random).unwrap();
            replay.step(&Policy::Random).unwrap();
            for lane in 0..2 {
                assert_eq!(
                    swarm.last_transition(lane),
                    replay.last_transition(lane),
                    "{short}"
                );
                assert_eq!(swarm.observation(lane), replay.observation(lane), "{short}");
            }
        }
    }

    #[test]
    fn rapier_fresh_rebuild_preserves_sequential_and_randomized_parameters() {
        for short in ["lander", "reacher", "pusher"] {
            let mut swarm = Swarm::try_new(short, 3, 53).unwrap();
            let fields: Vec<_> = swarm.schema().searchable_fields().collect();
            assert!(fields.len() >= 2, "{short}");
            let first = fields[0];
            let second = fields[1];
            let first_value = f64::midpoint(first.default_range.0, first.default_range.1);
            let second_value = f64::midpoint(second.default_range.0, second.default_range.1);
            swarm.set_param(first.name, first_value).unwrap();
            swarm.set_param(second.name, second_value).unwrap();
            for lane in 0..swarm.lanes() {
                assert_eq!(swarm.param(lane, first.name), Some(first_value), "{short}");
                assert_eq!(
                    swarm.param(lane, second.name),
                    Some(second_value),
                    "{short}"
                );
            }

            swarm.randomize(0.7, 91).unwrap();
            let overridden = fields[0];
            let kept: Vec<Vec<f64>> = (0..swarm.lanes())
                .map(|lane| {
                    fields
                        .iter()
                        .map(|field| swarm.param(lane, field.name).unwrap())
                        .collect()
                })
                .collect();
            swarm
                .set_param(overridden.name, overridden.default)
                .unwrap();
            for (lane, lane_kept) in kept.iter().enumerate() {
                for (index, field) in fields.iter().enumerate() {
                    let expected = if field.name == overridden.name {
                        overridden.default
                    } else {
                        lane_kept[index]
                    };
                    assert_eq!(swarm.param(lane, field.name), Some(expected), "{short}");
                }
            }

            swarm.reset().unwrap();
            let mut replay = Swarm::try_new(short, 3, 53).unwrap();
            replay.randomize(0.7, 91).unwrap();
            replay
                .set_param(overridden.name, overridden.default)
                .unwrap();
            replay.reset().unwrap();
            for lane in 0..swarm.lanes() {
                assert_eq!(swarm.observation(lane), replay.observation(lane), "{short}");
            }
        }
    }

    #[test]
    fn parameter_writes_reach_every_lane_and_randomize_stays_in_range() {
        let mut swarm = Swarm::try_new("cartpole", 4, 3).unwrap();
        swarm.set_param("pole_length", 0.9).unwrap();
        for lane in 0..4 {
            assert_eq!(swarm.param(lane, "pole_length"), Some(0.9));
        }
        swarm.randomize(1.0, 0).unwrap();
        let field = swarm
            .schema()
            .fields()
            .iter()
            .find(|field| field.name == "pole_length")
            .unwrap();
        for lane in 0..4 {
            let value = swarm.param(lane, "pole_length").unwrap();
            assert!((field.default_range.0..=field.default_range.1).contains(&value));
        }
        swarm.randomize(0.0, 5).unwrap();
        assert_eq!(swarm.param(0, "pole_length"), Some(field.default));
        assert!(swarm.set_param("no_such_param", 1.0).is_err());
    }

    #[test]
    fn randomize_rolls_are_reproducible_and_distinct() {
        let lengths = |swarm: &Swarm| -> Vec<f64> {
            (0..4)
                .map(|lane| swarm.param(lane, "pole_length").unwrap())
                .collect()
        };
        let mut a = Swarm::try_new("cartpole", 4, 11).unwrap();
        let mut b = Swarm::try_new("cartpole", 4, 11).unwrap();
        a.randomize(1.0, 3).unwrap();
        b.randomize(1.0, 1).unwrap();
        assert_ne!(lengths(&a), lengths(&b));
        b.randomize(1.0, 3).unwrap();
        assert_eq!(lengths(&a), lengths(&b));
        // Stepping with random actions does not disturb later parameter draws.
        for _ in 0..10 {
            a.step(&Policy::Random).unwrap();
        }
        let before = lengths(&a);
        a.randomize(1.0, 3).unwrap();
        assert_eq!(lengths(&a), before);
    }

    #[test]
    fn sweep_lays_out_a_grid_and_tracks_lane_statistics() {
        let mut swarm = Swarm::try_new("mountaincar", 16, 5).unwrap();
        swarm.randomize(1.0, 2).unwrap();
        let x = SweepAxis {
            name: "power",
            low: 0.0005,
            high: 0.005,
        };
        let y = SweepAxis {
            name: "gravity",
            low: 0.001,
            high: 0.005,
        };
        assert_eq!(swarm.sweep(&x, &y, 4).unwrap(), 4);
        // `power` is log-scale: cell centres are geometric; `gravity` is linear.
        let force = |lane| swarm.param(lane, "power").unwrap();
        let gravity = |lane| swarm.param(lane, "gravity").unwrap();
        let ratio = (0.005_f64 / 0.0005).powf(1.0 / 4.0);
        assert!((force(0) - 0.0005 * ratio.sqrt()).abs() < 1e-12);
        assert!((force(1) / force(0) - ratio).abs() < 1e-9);
        assert_eq!(force(4).to_bits(), force(0).to_bits());
        assert!((gravity(0) - 0.0015).abs() < 1e-12);
        assert!((gravity(15) - 0.0045).abs() < 1e-12);
        assert_eq!(gravity(3).to_bits(), gravity(0).to_bits());
        // Fields off the axes return to their defaults.
        let goal = swarm
            .schema()
            .fields()
            .iter()
            .find(|field| field.name == "goal_position")
            .unwrap()
            .default;
        assert!((0..16).all(|lane| swarm.param(lane, "goal_position") == Some(goal)));

        assert!(swarm.lane_mean_returns().all(|mean| mean.is_none()));
        let limit = swarm.host_batch().max_episode_steps().unwrap();
        for _ in 0..limit {
            swarm.step(&Policy::Controller).unwrap();
        }
        assert!(swarm.lane_episodes().all(|episodes| episodes >= 1));
        let means: Vec<f32> = swarm.lane_mean_returns().map(Option::unwrap).collect();
        // A lane that never escapes pays only its action cost; an escape adds 100.
        assert!(means.iter().all(|mean| (-100.0..100.0).contains(mean)));
        // Strong engine, weak gravity escapes faster than weak engine, strong gravity.
        assert!(means[3] > means[12], "{means:?}");
        swarm.reset().unwrap();
        assert!(swarm.lane_episodes().all(|episodes| episodes == 0));
    }

    #[test]
    fn sweep_refuses_bad_axes() {
        let mut square = Swarm::try_new("pendulum", 4, 0).unwrap();
        let axis = |name, low, high| SweepAxis { name, low, high };
        let mass = axis("mass", 0.5, 2.0);
        assert!(square.sweep(&mass, &mass, 2).is_err());
        assert!(square.sweep(&mass, &axis("no_such", 0.0, 1.0), 2).is_err());
        assert!(square.sweep(&mass, &axis("length", 2.0, 1.0), 2).is_err());
        assert!(
            square.sweep(&mass, &axis("length", 0.0, 1.0), 2).is_err(),
            "log axis at zero"
        );
        assert!(
            square
                .sweep(&mass, &axis("length", 0.5, f64::NAN), 2)
                .is_err()
        );
        assert!(square.sweep(&mass, &axis("gravity", 5.0, 15.0), 2).is_ok());
        let gravity = axis("gravity", 5.0, 15.0);
        let mut oblong = Swarm::try_new("pendulum", 6, 0).unwrap();
        assert!(
            oblong.sweep(&mass, &gravity, 4).is_err(),
            "6 lanes in 4 columns"
        );
        assert!(oblong.sweep(&mass, &gravity, 0).is_err(), "no columns");
        assert_eq!(oblong.sweep(&mass, &gravity, 3).unwrap(), 2);
        let mut blackjack = Swarm::try_new("blackjack", 4, 0).unwrap();
        assert!(
            blackjack
                .sweep(&axis("natural", 0.0, 1.0), &axis("sab", 0.0, 1.0), 2)
                .is_err(),
            "bool fields are not sweepable"
        );
    }

    #[test]
    fn sweep_takes_unequal_axis_resolutions() {
        let mut swarm = Swarm::try_new("pendulum", 8, 0).unwrap();
        let mass = SweepAxis {
            name: "mass",
            low: 0.5,
            high: 2.0,
        };
        let gravity = SweepAxis {
            name: "gravity",
            low: 4.0,
            high: 12.0,
        };
        // Four mass cells across, two gravity cells down.
        assert_eq!(swarm.sweep(&mass, &gravity, 4).unwrap(), 2);
        let gravity_of = |lane| swarm.param(lane, "gravity").unwrap();
        assert!((gravity_of(0) - 6.0).abs() < 1e-12);
        assert!((gravity_of(3) - 6.0).abs() < 1e-12);
        assert!((gravity_of(4) - 10.0).abs() < 1e-12);
        let masses: Vec<f64> = (0..4)
            .map(|lane| swarm.param(lane, "mass").unwrap())
            .collect();
        assert!(
            masses.windows(2).all(|pair| pair[0] < pair[1]),
            "{masses:?}"
        );
        assert_eq!(
            swarm.param(5, "mass").unwrap().to_bits(),
            masses[1].to_bits()
        );
        // One column is a single vertical strip.
        assert_eq!(swarm.sweep(&mass, &gravity, 1).unwrap(), 8);
        assert!((0..8).all(|lane| swarm.param(lane, "mass") == swarm.param(0, "mass")));
    }

    #[test]
    fn a_refused_write_leaves_every_lane_as_it_was() {
        let span = |swarm: &Swarm| -> Vec<f64> {
            (0..swarm.lanes())
                .map(|lane| swarm.param(lane, "gap_draw_span").unwrap())
                .collect()
        };
        let mut swarm = Swarm::try_new("flappy", 16, 2).unwrap();
        swarm.randomize(1.0, 0).unwrap();
        let before = span(&swarm);
        // With gap_draw_low drawn from 2-4, a span of 12.25 fits some lanes and not others; the
        // first lane accepts it, so the refusal comes after a write that must be rolled back.
        let fits = |lane: usize| swarm.param(lane, "gap_draw_low").unwrap() + 12.25 <= 16.0;
        assert!(fits(0) && !(0..swarm.lanes()).all(fits));
        assert!(swarm.set_param("gap_draw_span", 12.25).is_err());
        assert_eq!(span(&swarm), before);

        // A sweep whose late cells are refused changes no lane and resets nothing.
        for _ in 0..600 {
            swarm.step(&Policy::Controller).unwrap();
        }
        let (episodes, means): (Vec<u32>, Vec<Option<f32>>) = (
            swarm.lane_episodes().collect(),
            swarm.lane_mean_returns().collect(),
        );
        let low = SweepAxis {
            name: "gap_draw_low",
            low: 2.0,
            high: 8.0,
        };
        let wide = SweepAxis {
            name: "gap_draw_span",
            low: 6.0,
            high: 12.0,
        };
        assert!(swarm.sweep(&low, &wide, 4).is_err());
        assert_eq!(span(&swarm), before);
        assert_eq!(swarm.lane_episodes().collect::<Vec<_>>(), episodes);
        assert_eq!(swarm.lane_mean_returns().collect::<Vec<_>>(), means);
        assert!(swarm.total_steps() > 0);

        // An accepted write clears the returns, which describe the old parameters.
        swarm.set_param("gravity", 0.6).unwrap();
        assert!(swarm.lane_episodes().all(|episodes| episodes == 0));
        assert_eq!(swarm.recent_returns().len(), 0);
    }

    #[test]
    fn writes_resolve_aliases_and_skip_episodes_that_straddle_them() {
        let mut flappy = Swarm::try_new("flappy", 4, 3).unwrap();
        flappy.set_param("g", 0.75).unwrap();
        assert!((0..4).all(|lane| flappy.param(lane, "gravity") == Some(0.75)));

        let mut swarm = Swarm::try_new("cartpole", 1, 0).unwrap();
        swarm.step(&Policy::Random).unwrap();
        swarm.set_param("gravity", 9.0).unwrap();
        // The episode in flight began under the old gravity: it ends unrecorded.
        while swarm.episodes() == 0 {
            swarm.step(&Policy::Random).unwrap();
        }
        assert_eq!(swarm.recent_returns().len(), 0);
        assert_eq!(swarm.lane_episodes().next(), Some(0));
        while swarm.episodes() == 1 {
            swarm.step(&Policy::Random).unwrap();
        }
        assert_eq!(swarm.recent_returns().len(), 1);
        assert_eq!(swarm.lane_episodes().next(), Some(1));
    }

    #[test]
    fn parameter_values_are_refused_rather_than_converted() {
        let mut swarm = Swarm::try_new("blackjack", 2, 0).unwrap();
        for bad in [f64::NAN, 0.5, 2.0, f64::INFINITY] {
            assert!(swarm.set_param("natural", bad).is_err(), "{bad}");
        }
        swarm.set_param("natural", 1.0).unwrap();
        assert_eq!(swarm.param(1, "natural"), Some(1.0));
        let mut cartpole = Swarm::try_new("cartpole", 2, 0).unwrap();
        assert!(cartpole.set_param("pole_length", f64::NAN).is_err());
    }

    #[test]
    fn a_write_before_the_first_step_redraws_the_start() {
        // Flappy draws its first gap at reset, so a write that moves the gap must redraw lanes
        // that have not stepped; a new swarm written to then matches one reset afterwards.
        let write = |swarm: &mut Swarm| {
            swarm.set_param("gap_draw_span", 0.0).unwrap();
            swarm.set_param("gap_draw_low", 3.0).unwrap();
        };
        let mut written = Swarm::try_new("flappy", 4, 9).unwrap();
        let untouched: Vec<Vec<f32>> = (0..4)
            .map(|lane| written.observation(lane).unwrap().to_vec())
            .collect();
        write(&mut written);
        let mut reset = Swarm::try_new("flappy", 4, 9).unwrap();
        write(&mut reset);
        reset.reset().unwrap();
        for lane in 0..4 {
            assert_eq!(
                written.observation(lane),
                reset.observation(lane),
                "lane {lane}"
            );
        }
        assert!(
            (0..4).any(|lane| written.observation(lane).unwrap() != untouched[lane].as_slice())
        );
        assert_eq!(written.param(0, "g"), written.param(0, "gravity"));
        assert_eq!(written.set_param("g", 0.5).unwrap(), "gravity");
        assert!(written.param(0, "g").is_some());
    }
}
