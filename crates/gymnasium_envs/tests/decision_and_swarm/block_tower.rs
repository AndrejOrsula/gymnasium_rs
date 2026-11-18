//! The block tower against an independent statics oracle: every published observation is
//! decoded into blocks, its contact patches rebuilt corner by corner, and each interface's
//! margin recomputed from a brute-force convex hull (every pair of corners that all others lie
//! beside), sharing no code with the row's monotone-chain hulls. Every transition must move
//! exactly one block from below to the top in fill order, loose blocks must slide out without
//! disturbing the tower, and careful play must outlast random play.

use gymnasium_core::{Env, ResetOptions};
use gymnasium_envs::{BlockTowerConfig, BlockTowerEnv, BlockTowerParams};

use super::Mix;

const LEVELS: usize = 36;
const SLOTS: usize = 108;
const BLOCKS: usize = 54;

/// One decoded observation.
#[derive(Clone, Debug, PartialEq)]
struct Tower {
    /// `Some(grade)` per present slot.
    grades: Vec<Option<u8>>,
    /// Long-axis offsets per slot, in 1/64 widths.
    long: Vec<i32>,
    /// Load share per slot.
    load: Vec<f32>,
    /// Level offsets, in 1/64 widths.
    spread: Vec<i32>,
    /// Published margin features.
    margins: Vec<f32>,
    /// `0` standing, `1` toppled by the agent, `2` by the opponent.
    outcome: u8,
    mask: Vec<bool>,
}

fn offset_units(feature: f32) -> i32 {
    let units = f64::from(feature) * 256.0 - 128.0;
    assert_eq!(units.fract(), 0.0, "offset feature {feature}");
    units as i32
}

fn decode(observation: &[f32]) -> Tower {
    assert_eq!(observation.len(), 505);
    let grades = observation[..SLOTS]
        .iter()
        .map(|value| match value * 4.0 {
            0.0 => None,
            code @ (1.0 | 2.0 | 3.0 | 4.0) => Some(code as u8 - 1),
            other => panic!("block feature {other}"),
        })
        .collect();
    Tower {
        grades,
        long: observation[SLOTS..2 * SLOTS]
            .iter()
            .copied()
            .map(offset_units)
            .collect(),
        load: observation[2 * SLOTS..3 * SLOTS].to_vec(),
        spread: observation[3 * SLOTS..3 * SLOTS + LEVELS]
            .iter()
            .copied()
            .map(offset_units)
            .collect(),
        margins: observation[3 * SLOTS + LEVELS..3 * SLOTS + 2 * LEVELS].to_vec(),
        outcome: match observation[3 * SLOTS + 2 * LEVELS] {
            0.0 => 0,
            0.5 => 1,
            1.0 => 2,
            other => panic!("outcome feature {other}"),
        },
        mask: observation[397..]
            .iter()
            .map(|value| *value == 1.0)
            .collect(),
    }
}

impl Tower {
    fn present(&self, slot: usize) -> bool {
        self.grades[slot].is_some()
    }

    fn height(&self) -> usize {
        (0..SLOTS)
            .rev()
            .find(|slot| self.present(*slot))
            .map_or(0, |slot| slot / 3 + 1)
    }

    fn blocks(&self) -> usize {
        self.grades.iter().flatten().count()
    }

    fn level(&self, level: usize) -> Vec<usize> {
        (3 * level..3 * level + 3)
            .filter(|slot| self.present(*slot))
            .collect()
    }

    fn centre(&self, slot: usize) -> (f64, f64) {
        let level = slot / 3;
        let across = f64::from(self.spread[level]) / 64.0 + (slot % 3) as f64 - 1.0;
        let along = f64::from(self.long[slot]) / 64.0;
        if level.is_multiple_of(2) {
            (along, across)
        } else {
            (across, along)
        }
    }

    /// `(x0, x1, y0, y1)`: even levels run along x, three widths long and one wide.
    fn footprint(&self, slot: usize) -> (f64, f64, f64, f64) {
        let (x, y) = self.centre(slot);
        let (hx, hy) = if (slot / 3).is_multiple_of(2) {
            (1.5, 0.5)
        } else {
            (0.5, 1.5)
        };
        (x - hx, x + hx, y - hy, y + hy)
    }

    /// Margin of every interface up to the top, from a brute-force hull of the patch corners.
    fn oracle_margins(&self) -> Vec<f64> {
        (0..self.height())
            .map(|level| {
                let above: Vec<usize> = (3 * level..SLOTS).filter(|s| self.present(*s)).collect();
                let count = above.len() as f64;
                let com = above.iter().fold((0.0, 0.0), |(sx, sy), slot| {
                    let (x, y) = self.centre(*slot);
                    (sx + x, sy + y)
                });
                let com = (com.0 / count, com.1 / count);
                let mut patches = Vec::new();
                for upper in self.level(level) {
                    let u = self.footprint(upper);
                    if level == 0 {
                        patches.push(u);
                        continue;
                    }
                    for lower in self.level(level - 1) {
                        let l = self.footprint(lower);
                        let patch = (u.0.max(l.0), u.1.min(l.1), u.2.max(l.2), u.3.min(l.3));
                        if patch.1 > patch.0 && patch.3 > patch.2 {
                            patches.push(patch);
                        }
                    }
                }
                let corners: Vec<(f64, f64)> = patches
                    .iter()
                    .flat_map(|(x0, x1, y0, y1)| [(*x0, *y0), (*x1, *y0), (*x1, *y1), (*x0, *y1)])
                    .collect();
                brute_force_margin(&corners, com)
            })
            .collect()
    }
}

/// The signed distance from `point` to the hull of `corners`: the minimum over every directed
/// pair of distinct corners with all corners on or left of it.
fn brute_force_margin(corners: &[(f64, f64)], point: (f64, f64)) -> f64 {
    let side = |a: (f64, f64), b: (f64, f64), p: (f64, f64)| {
        (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)
    };
    let mut margin = f64::NEG_INFINITY;
    let mut found = false;
    for &a in corners {
        for &b in corners {
            let length = (b.0 - a.0).hypot(b.1 - a.1);
            if length == 0.0 || corners.iter().any(|q| side(a, b, *q) < -1e-12) {
                continue;
            }
            let distance = side(a, b, point) / length;
            margin = if found {
                margin.min(distance)
            } else {
                distance
            };
            found = true;
        }
    }
    margin
}

fn margin_feature(margin: f64) -> f32 {
    (margin / 3.0 + 0.5).clamp(0.0, 1.0) as f32
}

fn tower_env(seed: u64, params: BlockTowerParams) -> BlockTowerEnv {
    BlockTowerEnv::new(
        BlockTowerConfig::default()
            .with_seed(seed)
            .with_params(params),
    )
    .expect("environment")
}

/// Check one published tower against the oracle and the outcome it reports.
fn check_statics(tower: &Tower, context: &str) {
    let margins = tower.oracle_margins();
    for (level, published) in tower.margins.iter().enumerate() {
        let expected = margins
            .get(level)
            .map_or(0.0, |margin| margin_feature(*margin));
        assert!(
            (published - expected).abs() < 1e-6,
            "{context} level {level}: published {published}, oracle {expected}"
        );
    }
    let lowest = margins.iter().copied().fold(f64::INFINITY, f64::min);
    if tower.outcome == 0 {
        assert_eq!(tower.blocks(), BLOCKS, "{context}");
        assert!(lowest >= -1e-9, "{context}: standing with margin {lowest}");
    } else {
        assert!(tower.blocks() + 1 >= BLOCKS, "{context}");
        assert!(lowest < 1e-9, "{context}: toppled with margin {lowest}");
        assert!(
            tower.mask.iter().all(|legal| !legal),
            "{context}: mask after topple"
        );
    }
}

/// Present blocks below the highest complete level.
fn rule_mask(tower: &Tower) -> Vec<bool> {
    if tower.outcome != 0 {
        return vec![false; SLOTS];
    }
    let top = tower.height() - 1;
    let full = tower.level(top).len() == 3;
    if full && top == LEVELS - 1 {
        return vec![false; SLOTS];
    }
    let limit = if full { top } else { top - 1 };
    (0..SLOTS)
        .map(|slot| slot / 3 < limit && tower.present(slot))
        .collect()
}

/// The slot the next block fills: the top level's centre, left, right, then a new level.
fn next_slot(tower: &Tower) -> usize {
    let top = tower.height() - 1;
    [1, 0, 2]
        .into_iter()
        .map(|slot| 3 * top + slot)
        .find(|slot| !tower.present(*slot))
        .unwrap_or(3 * top + 4)
}

#[test]
fn every_published_margin_matches_a_brute_force_statics_oracle() {
    let variants = [
        BlockTowerParams::default(),
        BlockTowerParams {
            versus: true,
            ..BlockTowerParams::default()
        },
        BlockTowerParams {
            extraction_drag: 1.5,
            placement_noise: 0.2,
            ..BlockTowerParams::default()
        },
    ];
    let mut topples = 0;
    for (variant, params) in variants.into_iter().enumerate() {
        for seed in 0..16_u64 {
            let mut env = tower_env(seed, params);
            let reset = env.reset().expect("reset");
            let mut tower = decode(&super::values(&reset.observation));
            check_statics(&tower, &format!("variant {variant} seed {seed} reset"));
            assert_eq!(tower.mask, super::mask_of(&reset.info));
            let mut mix = Mix(seed);
            for step_index in 0.. {
                let step = env
                    .step(BlockTowerEnv::action(mix.legal(&tower.mask)).expect("action"))
                    .expect("step");
                tower = decode(&super::values(&step.observation));
                let context = format!("variant {variant} seed {seed} step {step_index}");
                check_statics(&tower, &context);
                assert_eq!(tower.mask, rule_mask(&tower), "{context}");
                assert_eq!(tower.mask, super::mask_of(&step.info), "{context}");
                assert_eq!(step.terminated, tower.mask.iter().all(|l| !l), "{context}");
                let published = super::float_of(&step.info, "min_margin");
                let oracle = tower
                    .oracle_margins()
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                // An emptied level has no support at all: both sides say `-inf`.
                assert!(
                    published == oracle || (published - oracle).abs() < 1e-9,
                    "{context}: {published} vs {oracle}"
                );
                if step.terminated {
                    topples += usize::from(tower.outcome != 0);
                    break;
                }
            }
        }
    }
    assert!(topples > 30, "{topples} topples");
}

#[test]
fn each_solo_move_restacks_exactly_the_pulled_block_and_loose_blocks_disturb_nothing() {
    let mut loose_pulls = 0;
    for seed in 0..24_u64 {
        let mut env = tower_env(seed, BlockTowerParams::default());
        let mut tower = decode(&super::values(&env.reset().expect("reset").observation));
        let mut mix = Mix(seed + 100);
        loop {
            let pulled = mix.legal(&tower.mask);
            let target = next_slot(&tower);
            let step = env
                .step(BlockTowerEnv::action(pulled).expect("action"))
                .expect("step");
            let next = decode(&super::values(&step.observation));
            if next.outcome != 0 {
                assert_eq!(step.reward, 0.0, "seed {seed}: a topple pays nothing solo");
                assert!(step.terminated);
                assert_eq!(super::float_of(&step.info, "outcome"), -1.0);
                break;
            }
            assert_eq!(step.reward, 1.0, "seed {seed}");
            for slot in 0..SLOTS {
                let expected = if slot == pulled {
                    None
                } else if slot == target {
                    tower.grades[pulled]
                } else {
                    tower.grades[slot]
                };
                assert_eq!(next.grades[slot], expected, "seed {seed} slot {slot}");
            }
            if tower.load[pulled] == 0.0 {
                loose_pulls += 1;
                // Only the restacked block (and a level it opens) may sit anywhere new.
                for slot in (0..SLOTS).filter(|slot| *slot != pulled && *slot != target) {
                    assert_eq!(next.long[slot], tower.long[slot], "seed {seed} slot {slot}");
                }
                for level in (0..LEVELS).filter(|level| *level != target / 3) {
                    assert_eq!(next.spread[level], tower.spread[level], "seed {seed}");
                }
            }
            if step.terminated {
                break;
            }
            tower = next;
        }
    }
    assert!(loose_pulls > 20, "{loose_pulls}");
}

/// Mean solo return of `policy` over `episodes` seeds.
fn solo_return(episodes: u64, mut policy: impl FnMut(&Tower, &mut Mix) -> usize) -> f64 {
    let mut total = 0.0;
    for seed in 0..episodes {
        let mut env = tower_env(200 + seed, BlockTowerParams::default());
        let mut tower = decode(&super::values(&env.reset().expect("reset").observation));
        let mut mix = Mix(seed);
        loop {
            let step = env
                .step(BlockTowerEnv::action(policy(&tower, &mut mix)).expect("action"))
                .expect("step");
            total += f64::from(step.reward);
            if step.terminated {
                break;
            }
            tower = decode(&super::values(&step.observation));
        }
    }
    total / episodes as f64
}

#[test]
fn pulling_loose_blocks_from_full_levels_outlasts_random_play() {
    let random = solo_return(30, |tower, mix| mix.legal(&tower.mask));
    // Prefer a loose block whose level keeps two others, the centre first; else any loose one.
    let careful = solo_return(30, |tower, mix| {
        let legal: Vec<usize> = (0..SLOTS).filter(|slot| tower.mask[*slot]).collect();
        let loose = |slot: &usize| tower.load[*slot] == 0.0;
        let full = |slot: &usize| tower.level(slot / 3).len() == 3;
        legal
            .iter()
            .copied()
            .filter(|slot| loose(slot) && full(slot) && slot % 3 == 1)
            .chain(
                legal
                    .iter()
                    .copied()
                    .filter(|slot| loose(slot) && full(slot)),
            )
            .chain(legal.iter().copied().filter(loose))
            .next()
            .unwrap_or_else(|| legal[mix.below(legal.len())])
    });
    assert!(random < 15.0, "random {random}");
    assert!(careful > random + 8.0, "careful {careful} random {random}");
}

#[test]
fn the_versus_opponent_beats_a_random_agent_and_rewards_name_the_toppler() {
    let params = BlockTowerParams {
        versus: true,
        ..BlockTowerParams::default()
    };
    let mut total = 0.0;
    for seed in 0..30_u64 {
        let mut env = tower_env(seed, params);
        let mut tower = decode(&super::values(&env.reset().expect("reset").observation));
        let mut mix = Mix(seed);
        loop {
            let step = env
                .step(BlockTowerEnv::action(mix.legal(&tower.mask)).expect("action"))
                .expect("step");
            let next = decode(&super::values(&step.observation));
            if step.terminated {
                let outcome = super::float_of(&step.info, "outcome");
                assert_eq!(f64::from(step.reward), outcome, "seed {seed}");
                let expected = match next.outcome {
                    1 => -1.0,
                    2 => 1.0,
                    _ => 0.0,
                };
                assert_eq!(outcome, expected, "seed {seed}");
                total += outcome;
                break;
            }
            assert_eq!(step.reward, 0.0);
            // Both players restacked a block.
            assert_eq!(next.blocks(), BLOCKS);
            // Placements so far: the fill positions above the 18 starting levels.
            let placed = |t: &Tower| 3 * (t.height() - 1) + t.level(t.height() - 1).len() - BLOCKS;
            assert_eq!(placed(&next), placed(&tower) + 2, "seed {seed}");
            tower = next;
        }
    }
    assert!(total / 30.0 < -0.4, "random agent mean {}", total / 30.0);
}

/// Reset fields of a tower: `block_<slot>`, `long_<slot>`, `spread_<level>`.
fn fields(blocks: &[f64; SLOTS]) -> Vec<f64> {
    let mut values = blocks.to_vec();
    values.extend([0.0; SLOTS + LEVELS]);
    values
}

#[test]
fn pinned_towers_must_hold_54_blocks_in_fill_order_and_stand() {
    let mut aligned = [0.0; SLOTS];
    aligned[..BLOCKS].fill(1.0);
    let mut env = tower_env(1, BlockTowerParams::default());
    let reset = env
        .reset_with(ResetOptions::new().with_initial_state(fields(&aligned)))
        .expect("aligned tower");
    let tower = decode(&super::values(&reset.observation));
    assert!(
        tower.margins[..18].iter().all(|m| *m == 1.0),
        "1.5-width margins"
    );
    assert!(
        tower.load[..BLOCKS]
            .iter()
            .all(|share| (*share - 1.0 / 3.0).abs() < 1e-7)
    );

    // Both side blocks of level 4 moved to a new top level: the centre carries it alone.
    let mut thinned = aligned;
    thinned[12] = 0.0;
    thinned[14] = 0.0;
    thinned[54] = 1.0;
    thinned[55] = 1.0;
    assert!(
        env.reset_with(ResetOptions::new().with_initial_state(fields(&thinned)))
            .is_ok()
    );
    // A level left with one side block cannot carry the tower above it.
    let mut one_sided = aligned;
    one_sided[12] = 0.0;
    one_sided[13] = 0.0;
    one_sided[54] = 1.0;
    one_sided[55] = 1.0;
    let error = env
        .reset_with(ResetOptions::new().with_initial_state(fields(&one_sided)))
        .expect_err("a one-sided level");
    assert!(error.to_string().contains("does not stand"), "{error}");
    // The top level fills the centre first.
    let mut out_of_order = aligned;
    out_of_order[12] = 0.0;
    out_of_order[54] = 1.0;
    assert!(
        env.reset_with(ResetOptions::new().with_initial_state(fields(&out_of_order)))
            .is_err()
    );
    let mut extra = aligned;
    extra[55] = 1.0;
    assert!(
        env.reset_with(ResetOptions::new().with_initial_state(fields(&extra)))
            .is_err()
    );
    let mut off_grid = fields(&aligned);
    off_grid[SLOTS] = 0.01;
    assert!(
        env.reset_with(ResetOptions::new().with_initial_state(off_grid))
            .is_err()
    );
}
