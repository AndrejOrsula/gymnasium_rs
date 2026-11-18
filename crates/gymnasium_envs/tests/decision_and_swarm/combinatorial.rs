//! The combinatorial rows against optima computed independently of them: a convex tour whose
//! length is closed-form, a nearest-neighbour agent that reads only the observation, and a 0-1
//! knapsack solved exactly by dynamic programming over exactly representable weights.

use gymnasium_core::{Env, ResetOptions};
use gymnasium_envs::{
    KNAPSACK_ITEMS, KnapsackConfig, KnapsackEnv, TSP_CITIES, TspConfig, TspEnv, TspState,
};
use std::f64::consts::TAU;

use super::Mix;

const CITIES: usize = TSP_CITIES;
const ITEMS: usize = KNAPSACK_ITEMS;

fn distance(a: (f32, f32), b: (f32, f32)) -> f64 {
    (f64::from(a.0) - f64::from(b.0)).hypot(f64::from(a.1) - f64::from(b.1))
}

/// A pinned instance as reset options: `x_<city>`, `y_<city>` per city.
fn tsp_instance(cities: &[(f32, f32)]) -> ResetOptions {
    ResetOptions::new().with_initial_state(
        cities
            .iter()
            .flat_map(|(x, y)| [f64::from(*x), f64::from(*y)])
            .collect::<Vec<f64>>(),
    )
}

#[test]
fn a_pinned_state_with_an_out_of_range_current_city_is_rejected() {
    let mut state = TspState::start([0.0; CITIES], [0.0; CITIES]);
    state.current = CITIES as u8;
    let error = TspEnv::new(TspConfig::default().with_initial_state(state))
        .expect_err("the current city must index a city");
    assert!(error.to_string().contains("current city"), "{error}");
}

#[test]
fn a_convex_tour_returns_minus_its_perimeter() {
    // Twenty cities on a circle, numbered in a scrambled order; the optimal tour visits them
    // by angle, and its length is the polygon's perimeter.
    let order: Vec<usize> = (0..CITIES).map(|k| (k * 7) % CITIES).collect();
    let mut cities = vec![(0.0_f32, 0.0_f32); CITIES];
    for (angle_rank, city) in order.iter().enumerate() {
        let angle = TAU * angle_rank as f64 / CITIES as f64;
        cities[*city] = (
            (0.5 + 0.4 * angle.cos()) as f32,
            (0.5 + 0.4 * angle.sin()) as f32,
        );
    }
    let perimeter: f64 = (0..CITIES)
        .map(|rank| distance(cities[order[rank]], cities[order[(rank + 1) % CITIES]]))
        .sum();
    let mut env = TspEnv::new(TspConfig::default().with_seed(0)).expect("environment");
    let reset = env.reset_with(tsp_instance(&cities)).expect("pinned reset");
    let observation = super::values(&reset.observation);
    for city in 0..CITIES {
        assert_eq!(
            (observation[city], observation[CITIES + city]),
            cities[city]
        );
    }
    let mut total = 0.0_f64;
    let mut info = reset.info;
    for city in order.iter().skip(1) {
        assert!(super::mask_of(&info)[*city]);
        let step = env
            .step(TspEnv::action(*city).expect("action"))
            .expect("step");
        total += f64::from(step.reward);
        info = step.info;
        assert_eq!(step.terminated, *city == order[CITIES - 1]);
    }
    assert!((total + perimeter).abs() < 1.0e-5, "{total} vs {perimeter}");
    assert!((super::float_of(&info, "tour_length") - perimeter).abs() < 1.0e-9);
    // Nearest neighbour from city 0 follows the circle, so the baseline is optimal too.
    assert!((super::float_of(&info, "nearest_neighbour_length") - perimeter).abs() < 1.0e-9);
}

#[test]
fn a_nearest_neighbour_agent_reading_the_observation_matches_the_published_baseline() {
    for seed in 0..20 {
        let mut env = TspEnv::new(TspConfig::default().with_seed(seed)).expect("environment");
        let mut observation = super::values(&env.reset().expect("reset").observation);
        let city_at =
            |observation: &[f32], city: usize| (observation[city], observation[CITIES + city]);
        let mut total = 0.0_f64;
        loop {
            let current = (0..CITIES)
                .find(|city| observation[3 * CITIES + city] == 1.0)
                .expect("one current city");
            let here = city_at(&observation, current);
            let next = (0..CITIES)
                .filter(|city| observation[4 * CITIES + city] == 1.0)
                .min_by(|a, b| {
                    distance(here, city_at(&observation, *a))
                        .total_cmp(&distance(here, city_at(&observation, *b)))
                })
                .expect("a legal city");
            let step = env
                .step(TspEnv::action(next).expect("action"))
                .expect("step");
            total += f64::from(step.reward);
            observation = super::values(&step.observation);
            if step.terminated {
                let baseline = super::float_of(&step.info, "nearest_neighbour_length");
                assert!((total + baseline).abs() < 1.0e-5, "seed {seed}");
                // Visit ranks run 1..=20 and publish as rank / 20.
                let mut ranks: Vec<u32> = observation[2 * CITIES..3 * CITIES]
                    .iter()
                    .map(|rank| (rank * CITIES as f32).round() as u32)
                    .collect();
                ranks.sort_unstable();
                assert_eq!(ranks, (1..=CITIES as u32).collect::<Vec<_>>());
                break;
            }
        }
    }
}

/// An instance with weights in multiples of `1/8` (exact in `f32`) and positive values.
fn knapsack_instance(seed: u64) -> (Vec<f32>, Vec<f32>, f32) {
    let mut mix = Mix(seed);
    let weights = (0..ITEMS)
        .map(|_| (1 + mix.below(8)) as f32 / 8.0)
        .collect();
    let values = (0..ITEMS)
        .map(|_| (1 + mix.below(64)) as f32 / 64.0)
        .collect();
    (weights, values, 3.0)
}

/// The exact optimum by dynamic programming over capacity in eighths; returns the chosen items.
fn optimal_items(weights: &[f32], values: &[f32], capacity: f32) -> (f64, Vec<usize>) {
    let units = (capacity * 8.0) as usize;
    let cost: Vec<usize> = weights
        .iter()
        .map(|weight| (weight * 8.0) as usize)
        .collect();
    // best[i][c]: the best value of items `i..` within `c` units.
    let mut best = vec![vec![0.0_f64; units + 1]; ITEMS + 1];
    for item in (0..ITEMS).rev() {
        for room in 0..=units {
            let skip = best[item + 1][room];
            best[item][room] = if cost[item] <= room {
                skip.max(f64::from(values[item]) + best[item + 1][room - cost[item]])
            } else {
                skip
            };
        }
    }
    let (mut room, mut chosen) = (units, Vec::new());
    for item in 0..ITEMS {
        if best[item][room] != best[item + 1][room] {
            chosen.push(item);
            room -= cost[item];
        }
    }
    (best[0][units], chosen)
}

#[test]
fn packing_the_dynamic_programming_optimum_returns_its_value_and_ends_the_episode() {
    for seed in 0..10 {
        let (weights, item_values, capacity) = knapsack_instance(seed);
        let (optimum, chosen) = optimal_items(&weights, &item_values, capacity);
        let mut fields: Vec<f64> = weights
            .iter()
            .zip(&item_values)
            .flat_map(|(w, v)| [f64::from(*w), f64::from(*v)])
            .collect();
        fields.push(f64::from(capacity));
        let mut env =
            KnapsackEnv::new(KnapsackConfig::default().with_seed(seed)).expect("environment");
        env.reset_with(ResetOptions::new().with_initial_state(fields))
            .expect("pinned reset");
        let mut total = 0.0_f64;
        for (index, item) in chosen.iter().enumerate() {
            let step = env
                .step(KnapsackEnv::action(*item).expect("action"))
                .expect("step");
            total += f64::from(step.reward);
            // An optimum leaves no room for another item, so its last pick ends the episode.
            assert_eq!(step.terminated, index + 1 == chosen.len(), "seed {seed}");
            if step.terminated {
                assert!((super::float_of(&step.info, "packed_value") - optimum).abs() < 1.0e-9);
                let greedy = super::float_of(&step.info, "greedy_value");
                assert!(
                    greedy <= optimum + 1.0e-9,
                    "seed {seed}: greedy beat the optimum"
                );
            }
        }
        assert!(
            (total - optimum).abs() < 1.0e-6,
            "seed {seed}: {total} vs {optimum}"
        );
    }
}

#[test]
fn the_knapsack_mask_is_exactly_the_items_that_still_fit() {
    for seed in 0..10 {
        let mut env =
            KnapsackEnv::new(KnapsackConfig::default().with_seed(seed)).expect("environment");
        let reset = env.reset().expect("reset");
        let mut observation = super::values(&reset.observation);
        let mut mask = super::mask_of(&reset.info);
        let mut mix = Mix(seed);
        let capacity = f64::from(observation[3 * ITEMS + 1]) * ITEMS as f64;
        let mut used = 0.0_f64;
        loop {
            for item in 0..ITEMS {
                let packed = observation[2 * ITEMS + item] == 1.0;
                let fits = f64::from(observation[item]) <= capacity - used + 1.0e-5;
                let tight = (f64::from(observation[item]) - (capacity - used)).abs() < 1.0e-5;
                if !tight {
                    assert_eq!(mask[item], !packed && fits, "seed {seed} item {item}");
                }
            }
            let item = mix.legal(&mask);
            used += f64::from(observation[item]);
            let step = env
                .step(KnapsackEnv::action(item).expect("action"))
                .expect("step");
            assert_eq!(f64::from(step.reward), f64::from(observation[ITEMS + item]));
            observation = super::values(&step.observation);
            mask = super::mask_of(&step.info);
            if step.terminated {
                break;
            }
        }
    }
}
