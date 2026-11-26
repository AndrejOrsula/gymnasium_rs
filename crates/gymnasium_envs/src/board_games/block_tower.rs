//! A tumbling block tower: pull a block from below, stack it on top, and keep the tower standing.
//!
//! The tower starts as 18 levels of three blocks (54 blocks, each 3 widths long, 1 wide), each
//! level laid crosswise on the one below. A move pulls one block out of any level under the
//! highest complete level and places it on top, filling the top level centre first, then left,
//! then right; a full top level starts a new one. Action `3 * level + slot` (level `0` on the
//! table, slot `0..3` across the level) pulls that block; it is legal while the block is present
//! and its level is below the highest complete one. The tower is capped at 36 levels (108
//! actions); a full 36th level leaves no legal move.
//!
//! # Statics
//!
//! Every block's centre is stored as integer offsets in 1/64 of a block width: each level has
//! one offset across its blocks, each block one along its length. After the pull and again
//! after the placement, the row checks every interface: the centre of mass of everything at and
//! above level `k` must lie inside the convex hull of the contact patches between level `k` and
//! level `k - 1` (the table under level `0`). The signed distance to that hull is the level's
//! *stability margin*; a negative margin anywhere topples the tower, which ends the episode.
//!
//! # Imperfection and disturbance
//!
//! - **Thickness grades.** Each block has one of four thickness grades. Within a level the
//!   thickest blocks are *load-bearing*: they grip the levels above, so pulling one drags them;
//!   thinner ones are loose and slide out freely. Grades govern only this drag: the statics
//!   below treat every present block as a contact, whatever its grade. The load-bearing set of all 36 levels is one bit-parallel reduction over the tower's `u128`
//!   occupancy and grade bitboards.
//! - **Extraction drag.** Pulling a load-bearing block drags everything above it along the pull
//!   by up to `extraction_drag * blocks_above / (54 * carriers)` block widths, where `carriers`
//!   is the number of load-bearing blocks in the level; the fraction and the pull direction are
//!   drawn per move. Loose blocks slide out without disturbing anything.
//! - **Placement error.** A placed block is aligned to the level below it, off by a triangular
//!   error of half-width `placement_noise` along each axis, so the tower's lean is a random walk.
//!
//! A state is one value: occupancy and two grade bitboards (`u128` each, bit `3 * level +
//! slot`), 108 + 36 offsets as `i8`, and the outcome. Every step uses integer state and the
//! IEEE-exact operations `+ - * / sqrt`, so seeded episodes reproduce on every target.
//!
//! # Modes
//!
//! Solo (the default): every move that leaves the tower standing pays `+1`, so the return is the
//! number of blocks restacked; toppling pays `0`. With `versus`, the built-in opponent moves
//! after each agent move within the same step. Whoever topples the tower loses: the step pays
//! `-1` when the agent topples it and `+1` when the opponent does. The opponent plays the move
//! whose worst case (full drag in either direction, exact placement) keeps the largest minimum
//! margin, and with probability `opponent_noise` plays a uniformly random legal move instead.
//!
//! Observation `Box([505])` in `[0, 1]`, slot-major (`3 * level + slot`), then level-major:
//! the block plane (`0` empty, `(grade + 1) / 4`), the long-axis offsets, the load share (`1 /
//! carriers` for a load-bearing block, else `0`), the level offsets, the stability margins
//! (`margin / 3 + 0.5`, clamped, `0` above the top), the outcome (`0` standing, `0.5` toppled
//! by the agent, `1` by the opponent), then the 108-action mask. Offsets encode as `(units +
//! 128) / 256`.

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use crate::masked;
use crate::masked::{MaskedConfig, MaskedEnv, MaskedTask};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the block-tower row.
pub const BLOCK_TOWER_ID: &str = "rs/board_games/block_tower";
/// The tower's level cap.
pub const TOWER_LEVELS: usize = 36;
/// Block slots (and actions): three per level.
pub const TOWER_SLOTS: usize = 3 * TOWER_LEVELS;
/// Blocks in the tower.
pub const TOWER_BLOCKS: usize = 54;
/// Offset units per block width.
pub const OFFSET_UNITS: f64 = 64.0;

const NAME: &str = "BlockTower";
const INITIAL_LEVELS: usize = TOWER_BLOCKS / 3;
const OFFSET_LIMIT: f64 = 127.0;
const HALF_LENGTH: f64 = 1.5;
const HALF_WIDTH: f64 = 0.5;
/// Block height in widths, for drawing only (the statics are planar).
const BLOCK_HEIGHT: f32 = 0.6;
/// The order slots of a new top level fill: centre, then left, then right.
const FILL_ORDER: [usize; 3] = [1, 0, 2];
/// The first slot of every level.
const LANE0: u128 = {
    let mut mask = 0;
    let mut level = 0;
    while level < TOWER_LEVELS {
        mask |= 1 << (3 * level);
        level += 1;
    }
    mask
};
const ALL_SLOTS: u128 = (1 << TOWER_SLOTS) - 1;
const FEATURE_LEN: usize = 3 * TOWER_SLOTS + 2 * TOWER_LEVELS + 1;
/// Patch corners of one interface: three blocks on three blocks, four corners each.
const MAX_CORNERS: usize = 36;

task_params! {
    /// Block-tower mode, disturbance and reward parameters.
    BlockTowerParams {
        /// Play against the built-in opponent; whoever topples the tower loses.
        versus: bool = (Bool, false, (0.0, 1.0), (0.0, 1.0), Dynamic, "play against the built-in opponent; whoever topples the tower loses"),
        /// Probability the opponent plays a uniformly random legal move instead of the safest.
        opponent_noise: f64 = (F64, 0.1, (0.0, 1.0), (0.0, 0.5), Dynamic, "probability the opponent plays a random legal move instead of the safest"),
        /// Probability the agent moves first in versus mode.
        agent_first_probability: f64 = (F64, 0.5, (0.0, 1.0), (0.0, 1.0), Dynamic, "probability the agent moves first in versus mode"),
        /// Half-width of each placed block's triangular alignment error, in block widths.
        placement_noise: f64 = (F64, 0.08, (0.0, 0.25), (0.0, 0.15), Dynamic, "half-width of a placed block's triangular alignment error, in block widths"),
        /// Largest drag of the tower above a pulled sole carrier under the full tower, in block widths.
        extraction_drag: f64 = (F64, 0.5, (0.0, 2.0), (0.0, 1.0), Dynamic, "largest drag, in block widths, of the tower above a pulled load-bearing block"),
        /// Reward of a step whose illegal move forfeits the episode.
        illegal_reward: f64 = (F64, -1.0, (-1.0, 0.0), (-1.0, 0.0), Dynamic, "reward of a forfeiting illegal move"),
    }
}

/// Whether the tower stands, and who toppled it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TowerOutcome {
    /// The tower stands.
    #[default]
    Standing,
    /// The agent's move toppled it.
    ToppledByAgent,
    /// The opponent's move toppled it.
    ToppledByOpponent,
}

impl TowerOutcome {
    const fn code(self) -> u8 {
        match self {
            Self::Standing => 0,
            Self::ToppledByAgent => 1,
            Self::ToppledByOpponent => 2,
        }
    }
}

/// One tower: occupancy and grade bitboards (bit `3 * level + slot`), integer offsets in
/// [`OFFSET_UNITS`] per block width, and the outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockTowerState {
    /// Present blocks.
    pub occupied: u128,
    /// High bit of each present block's thickness grade (`0..4`).
    pub grade_high: u128,
    /// Low bit of each present block's thickness grade.
    pub grade_low: u128,
    /// Each block's offset along its length; `0` for an empty slot.
    pub long_offset: [i8; TOWER_SLOTS],
    /// Each level's offset across its blocks; `0` above the tower.
    pub spread_offset: [i8; TOWER_LEVELS],
    /// Whether the tower stands.
    pub outcome: TowerOutcome,
}

/// An axis-aligned rectangle in block widths.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl Rect {
    const EMPTY: Self = Self {
        x0: 0.0,
        x1: 0.0,
        y0: 0.0,
        y1: 0.0,
    };

    fn intersect(self, other: Self) -> Option<Self> {
        let rect = Self {
            x0: self.x0.max(other.x0),
            x1: self.x1.min(other.x1),
            y0: self.y0.max(other.y0),
            y1: self.y1.min(other.y1),
        };
        (rect.x1 > rect.x0 && rect.y1 > rect.y0).then_some(rect)
    }

    fn shifted(self, d: [f64; 2]) -> Self {
        Self {
            x0: self.x0 + d[0],
            x1: self.x1 + d[0],
            y0: self.y0 + d[1],
            y1: self.y1 + d[1],
        }
    }
}

/// The footprint of a block of `level` centred at `centre`: even levels run along x.
fn footprint(level: usize, centre: [f64; 2]) -> Rect {
    let (hx, hy) = if level.is_multiple_of(2) {
        (HALF_LENGTH, HALF_WIDTH)
    } else {
        (HALF_WIDTH, HALF_LENGTH)
    };
    Rect {
        x0: centre[0] - hx,
        x1: centre[0] + hx,
        y0: centre[1] - hy,
        y1: centre[1] + hy,
    }
}

/// The present blocks of one level: their footprints and the sum of their centres.
#[derive(Clone, Copy, Debug)]
struct LevelGeometry {
    rects: [Rect; 3],
    len: usize,
    sum: [f64; 2],
}

impl LevelGeometry {
    const EMPTY: Self = Self {
        rects: [Rect::EMPTY; 3],
        len: 0,
        sum: [0.0; 2],
    };

    fn rects(&self) -> &[Rect] {
        &self.rects[..self.len]
    }
}

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Lexicographic order on points, for the monotone chain.
fn precedes(a: [f64; 2], b: [f64; 2]) -> bool {
    a[0] < b[0] || (a[0] == b[0] && a[1] < b[1])
}

/// Insertion sort: linear on the nearly sorted corner lists [`Hull::support`] emits.
fn insertion_sort(points: &mut [[f64; 2]]) {
    for index in 1..points.len() {
        let point = points[index];
        let mut hole = index;
        while hole > 0 && precedes(point, points[hole - 1]) {
            points[hole] = points[hole - 1];
            hole -= 1;
        }
        points[hole] = point;
    }
}

/// A convex polygon as its edges' inward unit normals and offsets, in the interface frame:
/// `a` along the upper level's blocks, `b` across them (`swap` when `a` is world y).
#[derive(Clone, Copy, Debug)]
struct Hull {
    /// `[n_a, n_b, n . vertex]` per edge.
    edges: [[f64; 3]; MAX_CORNERS],
    len: usize,
    swap: bool,
}

impl Hull {
    const EMPTY: Self = Self {
        edges: [[0.0; 3]; MAX_CORNERS],
        len: 0,
        swap: false,
    };

    /// The convex hull of `points` (Andrew's monotone chain), collinear points dropped.
    fn of(points: &mut [[f64; 2]], swap: bool) -> Self {
        insertion_sort(points);
        let mut chain = [[0.0; 2]; 2 * MAX_CORNERS];
        let mut len = 0;
        for &point in points.iter() {
            while len >= 2 && cross(chain[len - 2], chain[len - 1], point) <= 0.0 {
                len -= 1;
            }
            chain[len] = point;
            len += 1;
        }
        let lower = len + 1;
        for &point in points.iter().rev().skip(1) {
            while len >= lower && cross(chain[len - 2], chain[len - 1], point) <= 0.0 {
                len -= 1;
            }
            chain[len] = point;
            len += 1;
        }
        // The chain closes on its first point.
        let len = len.saturating_sub(1).min(MAX_CORNERS);
        let mut hull = Self {
            swap,
            ..Self::EMPTY
        };
        if len < 3 {
            return hull;
        }
        for index in 0..len {
            let (a, b) = (chain[index], chain[index + 1]);
            let (da, db) = (b[0] - a[0], b[1] - a[1]);
            // Most edges are axis-aligned: their unit normal needs no square root.
            let normal = if da == 0.0 {
                [-db.signum(), 0.0]
            } else if db == 0.0 {
                [0.0, da.signum()]
            } else {
                let length = (da * da + db * db).sqrt();
                [-db / length, da / length]
            };
            hull.edges[index] = [normal[0], normal[1], normal[0] * a[0] + normal[1] * a[1]];
        }
        hull.len = len;
        hull
    }

    /// The support polygon of the blocks `upper` (of a level whose blocks run along y when
    /// `swap`) resting on `lower` (on the table when `None`): the hull of every contact patch.
    ///
    /// The lower blocks sit side by side along `a` in slot order, and each patch lies inside
    /// its lower block's column, so emitting the columns in order (left corners, then right)
    /// leaves the corners nearly sorted.
    fn support(upper: &[Rect], lower: Option<&[Rect]>, swap: bool) -> Self {
        let frame = |rect: Rect| {
            if swap {
                [rect.y0, rect.y1, rect.x0, rect.x1]
            } else {
                [rect.x0, rect.x1, rect.y0, rect.y1]
            }
        };
        let mut points = [[0.0; 2]; MAX_CORNERS];
        let mut len = 0;
        let mut column = |patches: &[[f64; 4]]| {
            let Some(first) = patches.first() else {
                return;
            };
            for side in [0, 1] {
                let a = first[side];
                if patches.iter().all(|patch| patch[side] == a) {
                    // Corners on one line along `b`: only its two ends can be hull vertices.
                    let low = patches
                        .iter()
                        .map(|patch| patch[2])
                        .fold(f64::INFINITY, f64::min);
                    let high = patches
                        .iter()
                        .map(|patch| patch[3])
                        .fold(f64::NEG_INFINITY, f64::max);
                    points[len] = [a, low];
                    points[len + 1] = [a, high];
                    len += 2;
                } else {
                    for patch in patches {
                        points[len] = [patch[side], patch[2]];
                        points[len + 1] = [patch[side], patch[3]];
                        len += 2;
                    }
                }
            }
        };
        match lower {
            None => {
                let mut patches = [[0.0; 4]; 3];
                for (patch, block) in patches.iter_mut().zip(upper) {
                    *patch = frame(*block);
                }
                column(&patches[..upper.len()]);
            }
            Some(lower) => {
                for under in lower {
                    let mut patches = [[0.0; 4]; 3];
                    let mut count = 0;
                    for block in upper {
                        if let Some(patch) = block.intersect(*under) {
                            patches[count] = frame(patch);
                            count += 1;
                        }
                    }
                    column(&patches[..count]);
                }
            }
        }
        Self::of(&mut points[..len], swap)
    }

    /// Signed distance from `point` (world frame) to the boundary: positive inside, `-inf`
    /// without area.
    fn margin(&self, point: [f64; 2]) -> f64 {
        if self.len < 3 {
            return f64::NEG_INFINITY;
        }
        let [a, b] = if self.swap {
            [point[1], point[0]]
        } else {
            point
        };
        self.edges[..self.len]
            .iter()
            .map(|[na, nb, offset]| na * a + nb * b - offset)
            .fold(f64::INFINITY, f64::min)
    }
}

fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn scale(a: [f64; 2], factor: f64) -> [f64; 2] {
    [a[0] * factor, a[1] * factor]
}

/// Round and clamp a value in offset units to the stored `i8` range.
fn quantize(units: f64) -> i8 {
    // The clamp keeps the value inside `i8`, so the cast is exact.
    units.round().clamp(-OFFSET_LIMIT, OFFSET_LIMIT) as i8
}

fn shift_offset(offset: i8, units: i32) -> i8 {
    quantize(f64::from(i32::from(offset) + units))
}

/// A triangular draw on `[-half_width, half_width]`: two uniform draws.
fn triangular(half_width: f64, rng: &mut StdRng) -> f64 {
    use rand::RngExt;

    half_width * (rng.random_range(0.0..1.0) - rng.random_range(0.0..1.0))
}

impl BlockTowerState {
    /// No blocks.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            occupied: 0,
            grade_high: 0,
            grade_low: 0,
            long_offset: [0; TOWER_SLOTS],
            spread_offset: [0; TOWER_LEVELS],
            outcome: TowerOutcome::Standing,
        }
    }

    /// The perfectly aligned 18-level tower with every block of grade `grade` (`0..4`).
    #[must_use]
    pub const fn aligned(grade: u8) -> Self {
        let mut state = Self::empty();
        let full = (1 << (3 * INITIAL_LEVELS)) - 1;
        state.occupied = full;
        if grade & 2 != 0 {
            state.grade_high = full;
        }
        if grade & 1 != 0 {
            state.grade_low = full;
        }
        state
    }

    /// Occupancy of `level` as three bits, slot `0` lowest.
    #[must_use]
    pub const fn level_bits(&self, level: usize) -> u32 {
        ((self.occupied >> (3 * level)) & 7) as u32
    }

    /// Levels holding at least one block, counted up to the highest one.
    #[must_use]
    pub const fn height(&self) -> usize {
        if self.occupied == 0 {
            0
        } else {
            (127 - self.occupied.leading_zeros() as usize) / 3 + 1
        }
    }

    /// Blocks in the tower.
    #[must_use]
    pub const fn blocks(&self) -> u32 {
        self.occupied.count_ones()
    }

    /// The thickness grade (`0..4`) of the block in `slot`, or `None` for an empty slot.
    #[must_use]
    pub const fn grade(&self, slot: usize) -> Option<u8> {
        if slot >= TOWER_SLOTS || self.occupied >> slot & 1 == 0 {
            return None;
        }
        Some((2 * (self.grade_high >> slot & 1) + (self.grade_low >> slot & 1)) as u8)
    }

    /// The load-bearing blocks: in every level, the present blocks of the highest grade. One
    /// pass per grade bit narrows each level's candidates to those with the bit set, unless
    /// none of the level's candidates has it.
    #[must_use]
    pub const fn load_bearing(&self) -> u128 {
        let mut candidates = self.occupied;
        let planes = [self.grade_high, self.grade_low];
        let mut index = 0;
        while index < planes.len() {
            let set = candidates & planes[index];
            // Spread "the level has a set candidate" to all three slots of each level.
            let levels = ((set | set >> 1 | set >> 2) & LANE0) * 7;
            candidates = set | (candidates & !levels);
            index += 1;
        }
        candidates
    }

    /// The centre of the block in `slot` (present or not), in block widths.
    #[must_use]
    pub fn centre(&self, slot: usize) -> [f64; 2] {
        let level = slot / 3;
        let spread = f64::from(self.spread_offset[level]) / OFFSET_UNITS + (slot % 3) as f64 - 1.0;
        let long = f64::from(self.long_offset[slot]) / OFFSET_UNITS;
        if level.is_multiple_of(2) {
            [long, spread]
        } else {
            [spread, long]
        }
    }

    fn geometry(&self, level: usize, skip: Option<usize>) -> LevelGeometry {
        let mut geometry = LevelGeometry::EMPTY;
        for slot in 3 * level..3 * level + 3 {
            if self.occupied >> slot & 1 == 1 && Some(slot) != skip {
                let centre = self.centre(slot);
                geometry.rects[geometry.len] = footprint(level, centre);
                geometry.len += 1;
                geometry.sum = add(geometry.sum, centre);
            }
        }
        geometry
    }

    /// The stability margin of every interface, in block widths: entry `k` is the signed
    /// distance from the centre of mass of everything at and above level `k` to the hull of
    /// level `k`'s contacts with level `k - 1` (the table for `k = 0`). `+inf` above the top.
    #[must_use]
    pub fn margins(&self) -> [f64; TOWER_LEVELS] {
        self.margins_below(TOWER_LEVELS)
    }

    /// [`Self::margins`] of the interfaces below `limit` only; `+inf` from `limit` up.
    fn margins_below(&self, limit: usize) -> [f64; TOWER_LEVELS] {
        let mut margins = [f64::INFINITY; TOWER_LEVELS];
        let height = self.height();
        let mut levels = [LevelGeometry::EMPTY; TOWER_LEVELS];
        for (level, geometry) in levels.iter_mut().enumerate().take(height) {
            *geometry = self.geometry(level, None);
        }
        let mut sum = [0.0; 2];
        let mut count = 0;
        for level in (0..height).rev() {
            sum = add(sum, levels[level].sum);
            count += levels[level].len;
            if level >= limit {
                continue;
            }
            let lower = level.checked_sub(1).map(|below| levels[below].rects());
            margins[level] = if count == 0 {
                f64::NEG_INFINITY
            } else {
                Hull::support(levels[level].rects(), lower, level % 2 == 1)
                    .margin(scale(sum, 1.0 / count as f64))
            };
        }
        margins
    }

    /// The smallest stability margin; `+inf` for an empty tower.
    #[must_use]
    pub fn min_margin(&self) -> f64 {
        self.margins().into_iter().fold(f64::INFINITY, f64::min)
    }

    /// Whether every interface has a non-negative margin.
    #[must_use]
    pub fn stands(&self) -> bool {
        self.min_margin() >= 0.0
    }

    /// The blocks the rules let the next move pull: present blocks below the highest complete
    /// level. Empty once the tower has toppled or its 36th level is full.
    #[must_use]
    pub const fn extractable(&self) -> u128 {
        let height = self.height();
        if !matches!(self.outcome, TowerOutcome::Standing) || height < 2 {
            return 0;
        }
        let top = height - 1;
        let full = self.level_bits(top) == 7;
        if full && height == TOWER_LEVELS {
            return 0;
        }
        let limit = if full { top } else { top - 1 };
        self.occupied & ((1 << (3 * limit)) - 1)
    }

    /// Pull the block in `slot`, dragging every level above by `units` offset units along its
    /// length (levels laid the same way move along their blocks, crosswise ones across).
    #[cfg(test)]
    fn extract_with(&self, slot: usize, units: i32) -> Self {
        self.extract_checked(slot, units).0
    }

    /// `extract_with`, and whether the drag saturated an offset at the `i8` limit (so
    /// the levels above did not move rigidly).
    fn extract_checked(&self, slot: usize, units: i32) -> (Self, bool) {
        let mut saturated = false;
        let mut shift = |offset: i8| {
            let moved = i32::from(offset) + units;
            saturated |= f64::from(moved.abs()) > OFFSET_LIMIT;
            shift_offset(offset, units)
        };
        let mut next = *self;
        let bit = 1 << slot;
        next.occupied &= !bit;
        next.grade_high &= !bit;
        next.grade_low &= !bit;
        next.long_offset[slot] = 0;
        let level = slot / 3;
        if units != 0 {
            for above in level + 1..self.height() {
                if (above - level).is_multiple_of(2) {
                    for moved in 3 * above..3 * above + 3 {
                        if next.occupied >> moved & 1 == 1 {
                            next.long_offset[moved] = shift(next.long_offset[moved]);
                        }
                    }
                } else {
                    next.spread_offset[above] = shift(next.spread_offset[above]);
                }
            }
        }
        (next, saturated)
    }

    /// The slot the next placement fills.
    const fn next_slot(&self) -> usize {
        let height = self.height();
        if height == 0 {
            return FILL_ORDER[0];
        }
        let top = height - 1;
        let bits = self.level_bits(top);
        if bits == 7 {
            return 3 * height + FILL_ORDER[0];
        }
        let mut index = 0;
        while index < FILL_ORDER.len() {
            if bits >> FILL_ORDER[index] & 1 == 0 {
                return 3 * top + FILL_ORDER[index];
            }
            index += 1;
        }
        3 * top
    }

    /// Place a block of `grade` in the next slot, aligned to the level below it (the table for
    /// level `0`) and off by `error` block widths across and along. Returns the slot filled.
    fn place_with(&self, grade: u8, error: [f64; 2]) -> (Self, usize) {
        let slot = self.next_slot();
        let level = slot / 3;
        let mut next = *self;
        let (across, along) = match level.checked_sub(1) {
            None => (0.0, 0.0),
            Some(below) => {
                // The level below runs crosswise: its blocks' long offsets centre this level
                // across, and its own offset centres this block along.
                let mut sum = 0.0;
                let mut count = 0.0;
                for under in 3 * below..3 * below + 3 {
                    if self.occupied >> under & 1 == 1 {
                        sum += f64::from(self.long_offset[under]);
                        count += 1.0;
                    }
                }
                let across = if count > 0.0 { sum / count } else { 0.0 };
                (across, f64::from(self.spread_offset[below]))
            }
        };
        if self.level_bits(level) == 0 {
            next.spread_offset[level] = quantize(across + error[0] * OFFSET_UNITS);
        }
        next.long_offset[slot] = quantize(along + error[1] * OFFSET_UNITS);
        let bit = 1 << slot;
        next.occupied |= bit;
        if grade & 2 != 0 {
            next.grade_high |= bit;
        }
        if grade & 1 != 0 {
            next.grade_low |= bit;
        }
        (next, slot)
    }

    /// The drag, in offset units, of pulling the block in `slot` with drawn fraction `fraction`
    /// (`0` for a loose block).
    fn drag_units(&self, params: &BlockTowerParams, slot: usize, fraction: f64) -> i32 {
        let carriers = self.load_bearing();
        if carriers >> slot & 1 == 0 {
            return 0;
        }
        let level = slot / 3;
        let sharing = ((carriers >> (3 * level)) & 7).count_ones();
        let above = (self.occupied >> (3 * (level + 1))).count_ones();
        let widths = params.extraction_drag * f64::from(above)
            / (f64::from(sharing) * TOWER_BLOCKS as f64)
            * fraction;
        i32::from(quantize(widths * OFFSET_UNITS))
    }

    /// Check the tower: blocks only in the 108 slots, offsets and grades only on present
    /// blocks, the top level filled centre-first above a complete level, 54 blocks (53 after a
    /// topple during the pull) and, while standing, every margin non-negative. Unless finished
    /// positions are allowed, a toppled tower or one with no block left to pull is refused.
    fn check(&self, allow_toppled: bool) -> Result<(), &'static str> {
        if self.occupied & !ALL_SLOTS != 0 {
            return Err(
                "blocks must be 0 (empty) to 4, offsets multiples of 1/64 within +-127/64 widths",
            );
        }
        if (self.grade_high | self.grade_low) & !self.occupied != 0 {
            return Err("an empty slot has a grade");
        }
        if self.long_offset.contains(&i8::MIN) || self.spread_offset.contains(&i8::MIN) {
            return Err("offsets must lie within +-127/64 widths");
        }
        if (0..TOWER_SLOTS)
            .any(|slot| self.occupied >> slot & 1 == 0 && self.long_offset[slot] != 0)
        {
            return Err("an empty slot has an offset");
        }
        let height = self.height();
        if self.spread_offset[height..]
            .iter()
            .any(|offset| *offset != 0)
        {
            return Err("a level above the tower has an offset");
        }
        if height < 2 {
            return Err("the tower needs at least two levels");
        }
        let top = self.level_bits(height - 1);
        if !matches!(top, 0b010 | 0b011 | 0b111) {
            return Err("the top level fills centre first, then left, then right");
        }
        if top != 0b111 && self.level_bits(height - 2) != 0b111 {
            return Err("the level under an incomplete top level must be complete");
        }
        let standing = self.outcome == TowerOutcome::Standing;
        let blocks = self.blocks() as usize;
        if blocks != TOWER_BLOCKS && (standing || blocks + 1 != TOWER_BLOCKS) {
            return Err("the tower holds 54 blocks");
        }
        if !standing && !allow_toppled {
            return Err("the tower has already toppled");
        }
        // A standing tower with nothing left to pull is over too.
        if standing && !allow_toppled && self.extractable() == 0 {
            return Err("the game is already over: no block can be pulled");
        }
        if standing && !self.stands() {
            return Err("the tower does not stand");
        }
        Ok(())
    }
}

/// One move by `by`: pull `slot` with a drawn drag, then stack the block on top. Draws six
/// uniform values whatever happens.
fn play(
    params: &BlockTowerParams,
    state: &BlockTowerState,
    slot: usize,
    by: TowerOutcome,
    rng: &mut StdRng,
) -> BlockTowerState {
    use rand::RngExt;

    let fraction = rng.random_range(0.0..1.0);
    let backwards = rng.random_range(0.0..1.0) < 0.5;
    let error = [
        triangular(params.placement_noise, rng),
        triangular(params.placement_noise, rng),
    ];
    let units = state.drag_units(params, slot, fraction);
    let grade = state.grade(slot).unwrap_or(0);
    let (mut pulled, saturated) =
        state.extract_checked(slot, if backwards { -units } else { units });
    // The levels two and more above the pulled one moved rigidly and gained nothing, so they
    // still stand; only the interfaces up to the one resting on the pulled level can fail.
    let limit = if saturated {
        TOWER_LEVELS
    } else {
        slot / 3 + 2
    };
    if pulled
        .margins_below(limit)
        .into_iter()
        .fold(f64::INFINITY, f64::min)
        < 0.0
    {
        pulled.outcome = by;
        return pulled;
    }
    let (mut placed, _) = pulled.place_with(grade, error);
    if !placed.stands() {
        placed.outcome = by;
    }
    placed
}

/// The worst-case minimum margin after each legal move (`-inf` for illegal slots): full drag
/// in either direction, then an exact placement, scored on the tower after the placement.
///
/// Incremental: interfaces two or more levels above the pulled block only shift with the drag,
/// so their margins are those of the tower with just the placement, computed once; the pulled
/// level and the one above it get new support hulls; interfaces below keep their hulls and only
/// see the centre of mass move.
fn move_scores(params: &BlockTowerParams, state: &BlockTowerState) -> [f64; TOWER_SLOTS] {
    let mut scores = [f64::NEG_INFINITY; TOWER_SLOTS];
    let legal = state.extractable();
    if legal == 0 {
        return scores;
    }
    let height = state.height();
    let mut levels = [LevelGeometry::EMPTY; TOWER_LEVELS];
    let mut suffix_sum = [[0.0; 2]; TOWER_LEVELS + 1];
    let mut suffix_count = [0_usize; TOWER_LEVELS + 1];
    for level in (0..height).rev() {
        levels[level] = state.geometry(level, None);
        suffix_sum[level] = add(suffix_sum[level + 1], levels[level].sum);
        suffix_count[level] = suffix_count[level + 1] + levels[level].len;
    }
    let hulls: Vec<Hull> = (0..height)
        .map(|level| {
            let lower = level.checked_sub(1).map(|below| levels[below].rects());
            Hull::support(levels[level].rects(), lower, level % 2 == 1)
        })
        .collect();
    let (placed, new_slot) = state.place_with(0, [0.0; 2]);
    let placed_margins = placed.margins();
    let placed_centre = placed.centre(new_slot);
    for slot in masked::legal_iter(legal) {
        let level = slot / 3;
        let centre = state.centre(slot);
        let units = state.drag_units(params, slot, 1.0);
        let thinned = state.geometry(level, Some(slot));
        let lower = level.checked_sub(1).map(|below| levels[below].rects());
        let pulled_hull = Hull::support(thinned.rects(), lower, level % 2 == 1);
        let untouched = placed_margins[level + 2..placed.height().max(level + 2)]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let above = suffix_count[level + 1] as f64;
        let mut score = f64::INFINITY;
        for sign in if units == 0 { &[0][..] } else { &[1, -1][..] } {
            let mut drag = [0.0; 2];
            drag[level % 2] = f64::from(sign * units) / OFFSET_UNITS;
            // Everything above the pulled level moves with the drag, the new block with it.
            let moved = add(scale(drag, above + 1.0), placed_centre);
            let mut upper = levels[level + 1];
            for rect in &mut upper.rects[..upper.len] {
                *rect = rect.shifted(drag);
            }
            let resting = Hull::support(
                upper.rects(),
                Some(thinned.rects()),
                level.is_multiple_of(2),
            );
            let mut worst = untouched.min(resting.margin(scale(
                add(suffix_sum[level + 1], moved),
                1.0 / (above + 1.0),
            )));
            let removed = add(suffix_sum[level], scale(centre, -1.0));
            worst = worst.min(
                pulled_hull.margin(scale(add(removed, moved), 1.0 / suffix_count[level] as f64)),
            );
            for below in 0..level {
                let sum = add(add(suffix_sum[below], scale(centre, -1.0)), moved);
                worst =
                    worst.min(hulls[below].margin(scale(sum, 1.0 / suffix_count[below] as f64)));
            }
            score = score.min(worst);
        }
        scores[slot] = score;
    }
    scores
}

/// The opponent's move: uniformly random with probability `opponent_noise`, otherwise
/// uniformly among the moves with the best worst-case margin. Draws one `f64` when the noise
/// is positive, then one index.
fn opponent_move(params: &BlockTowerParams, state: &BlockTowerState, rng: &mut StdRng) -> usize {
    use rand::RngExt;

    let legal = state.extractable();
    debug_assert_ne!(legal, 0, "a live tower must have an extractable block");
    if params.opponent_noise > 0.0 && rng.random_range(0.0..1.0) < params.opponent_noise {
        return masked::uniform_member(legal, rng);
    }
    let scores = move_scores(params, state);
    let best = masked::legal_iter(legal)
        .map(|slot| scores[slot])
        .fold(f64::NEG_INFINITY, f64::max);
    let ties = masked::legal_iter(legal)
        .filter(|slot| scores[*slot] == best)
        .fold(0, |set, slot| set | 1 << slot);
    masked::uniform_member(ties, rng)
}

/// The block-tower task marker; see [`BlockTowerEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockTower;

/// The tumbling block tower: `Discrete(108)` pulls, `Box([505])` observation whose last 108
/// values are the action mask; reward `+1` per standing move solo, `-1`/`+1` for toppling in
/// versus mode.
pub type BlockTowerEnv = MaskedEnv<BlockTower>;
/// Construction options for [`BlockTowerEnv`].
pub type BlockTowerConfig = MaskedConfig<BlockTower>;

/// Reset-option fields: `block_<slot>` (`0` empty, `grade + 1`), `long_<slot>` and
/// `spread_<level>` offsets in block widths.
macro_rules! tower_fields {
    ([$($slot:literal)*] [$($level:literal)*]) => {
        &[
            $(concat!("block_", $slot),)*
            $(concat!("long_", $slot),)*
            $(concat!("spread_", $level),)*
        ]
    };
}

/// An offset field in block widths as stored units, if it is an exact in-range multiple.
fn decode_offset(value: f64) -> Option<i8> {
    let units = value * OFFSET_UNITS;
    (units.fract() == 0.0 && units.abs() <= OFFSET_LIMIT).then(|| quantize(units))
}

/// A `[0, 1]` offset feature as stored units.
fn decode_offset_feature(value: f32) -> Option<i8> {
    let units = f64::from(value) * 256.0 - 128.0;
    (units.fract() == 0.0 && units.abs() <= OFFSET_LIMIT).then(|| quantize(units))
}

fn offset_feature(offset: i8) -> f32 {
    (f32::from(offset) + 128.0) / 256.0
}

impl ResetState for BlockTowerState {
    type Params = BlockTowerParams;
    const ENV_NAME: &'static str = NAME;
    const FIELD_NAMES: &'static [&'static str] = tower_fields!(
        [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32
        33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62
        63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92
        93 94 95 96 97 98 99 100 101 102 103 104 105 106 107]
        [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32
        33 34 35]
    );

    fn from_fields(values: &[f64]) -> Option<Self> {
        if values.len() != 2 * TOWER_SLOTS + TOWER_LEVELS {
            return None;
        }
        let (blocks, rest) = values.split_at(TOWER_SLOTS);
        let (long, spread) = rest.split_at(TOWER_SLOTS);
        let mut state = Self::empty();
        let mut valid = true;
        for (slot, value) in blocks.iter().enumerate() {
            match *value {
                0.0 => {}
                1.0 | 2.0 | 3.0 | 4.0 => {
                    let grade = *value as u8 - 1;
                    state.occupied |= 1 << slot;
                    state.grade_high |= u128::from(grade >> 1) << slot;
                    state.grade_low |= u128::from(grade & 1) << slot;
                }
                _ => valid = false,
            }
        }
        for (offset, value) in state.long_offset.iter_mut().zip(long) {
            *offset = decode_offset(*value).unwrap_or_else(|| {
                valid = false;
                0
            });
        }
        for (offset, value) in state.spread_offset.iter_mut().zip(spread) {
            *offset = decode_offset(*value).unwrap_or_else(|| {
                valid = false;
                0
            });
        }
        if !valid {
            // A block outside the 108 slots, which `validate` names.
            state.occupied |= 1 << 127;
        }
        Some(state)
    }

    fn validate(&self, _params: &BlockTowerParams) -> GymnasiumResult<()> {
        self.check(false).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!("{NAME} initial_state: {reason}"))
        })
    }
}

impl MaskedTask for BlockTower {
    type Params = BlockTowerParams;
    type State = BlockTowerState;

    const ID: &'static str = BLOCK_TOWER_ID;
    const NAME: &'static str = NAME;
    const NUM_ACTIONS: usize = TOWER_SLOTS;
    const FEATURE_LEN: usize = FEATURE_LEN;
    const OBSERVATION_SHAPE: &'static [usize] = &[FEATURE_LEN + TOWER_SLOTS];
    // Each step places one agent block above the 18 starting levels; the cap holds 54 more.
    const MAX_EPISODE_STEPS: u64 = 54;
    // Release-build cloud-host timing (legal random actions, features included), 2026-11-04,
    // 25-44 us between runs; not a reference-host record. Sizes thread splits only.
    const LANE_STEP_NS: u64 = 25_000;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(1.0));
    const FRAME_RATE: u32 = 4;
    const RENDER_SIZE: (usize, usize) = (480, 640);

    fn illegal_reward(params: &BlockTowerParams, _state: &Self::State) -> f64 {
        params.illegal_reward
    }

    /// Stack the 54 blocks with drawn grades and placement errors, then in versus mode let the
    /// opponent open when the draw says so; a tower that does not stand is redrawn.
    fn sample(params: &BlockTowerParams, rng: &mut StdRng) -> BlockTowerState {
        use rand::RngExt;

        for _ in 0..16 {
            let mut tower = BlockTowerState::empty();
            for _ in 0..TOWER_BLOCKS {
                let grade = rng.random_range(0..4_u8);
                let error = [
                    triangular(params.placement_noise, rng),
                    triangular(params.placement_noise, rng),
                ];
                tower = tower.place_with(grade, error).0;
            }
            let opponent_opens =
                rng.random_range(0.0..1.0) >= params.agent_first_probability && params.versus;
            if !tower.stands() {
                continue;
            }
            if opponent_opens {
                let reply = opponent_move(params, &tower, rng);
                tower = play(params, &tower, reply, TowerOutcome::ToppledByOpponent, rng);
                if tower.outcome != TowerOutcome::Standing {
                    continue;
                }
            }
            return tower;
        }
        BlockTowerState::aligned(0)
    }

    fn legal_actions(_params: &BlockTowerParams, state: &BlockTowerState) -> u128 {
        state.extractable()
    }

    fn advance(
        params: &BlockTowerParams,
        state: &BlockTowerState,
        slot: usize,
        rng: &mut StdRng,
    ) -> (BlockTowerState, f64) {
        let next = play(params, state, slot, TowerOutcome::ToppledByAgent, rng);
        if next.outcome != TowerOutcome::Standing {
            return (next, if params.versus { -1.0 } else { 0.0 });
        }
        if !params.versus {
            return (next, 1.0);
        }
        if next.extractable() == 0 {
            return (next, 0.0);
        }
        let reply = opponent_move(params, &next, rng);
        let next = play(params, &next, reply, TowerOutcome::ToppledByOpponent, rng);
        let reward = if next.outcome == TowerOutcome::Standing {
            0.0
        } else {
            1.0
        };
        (next, reward)
    }

    fn write_features(_params: &BlockTowerParams, state: &BlockTowerState, out: &mut [f32]) {
        let (blocks, rest) = out.split_at_mut(TOWER_SLOTS);
        let (long, rest) = rest.split_at_mut(TOWER_SLOTS);
        let (load, rest) = rest.split_at_mut(TOWER_SLOTS);
        let (spread, rest) = rest.split_at_mut(TOWER_LEVELS);
        let (margins, outcome) = rest.split_at_mut(TOWER_LEVELS);
        let carriers = state.load_bearing();
        for slot in 0..TOWER_SLOTS {
            blocks[slot] = state
                .grade(slot)
                .map_or(0.0, |grade| f32::from(grade + 1) / 4.0);
            long[slot] = offset_feature(state.long_offset[slot]);
            load[slot] = if carriers >> slot & 1 == 1 {
                let sharing = (carriers >> (slot / 3 * 3) & 7).count_ones();
                1.0 / sharing as f32
            } else {
                0.0
            };
        }
        for (feature, offset) in spread.iter_mut().zip(state.spread_offset) {
            *feature = offset_feature(offset);
        }
        for (feature, margin) in margins.iter_mut().zip(state.margins()) {
            // `+inf` marks a level above the top.
            *feature = if margin == f64::INFINITY {
                0.0
            } else {
                (margin / 3.0 + 0.5).clamp(0.0, 1.0) as f32
            };
        }
        outcome[0] = f32::from(state.outcome.code()) / 2.0;
    }

    fn info(params: &BlockTowerParams, state: &BlockTowerState, info: &mut Info) {
        info.insert(
            "height",
            InfoValue::I64(i64::try_from(state.height()).unwrap_or(i64::MAX)),
        );
        info.insert("min_margin", InfoValue::F64(state.min_margin()));
        if state.extractable() == 0 {
            let outcome = match state.outcome {
                TowerOutcome::ToppledByAgent => -1,
                TowerOutcome::ToppledByOpponent => 1,
                // The 36th level is full: a win alone, a draw against the opponent.
                TowerOutcome::Standing => i64::from(!params.versus),
            };
            info.insert("outcome", InfoValue::I64(outcome));
        }
    }

    fn text(params: &BlockTowerParams, state: &BlockTowerState) -> String {
        use std::fmt::Write;

        let mut text = format!("{NAME} (grades 1-4, * load-bearing, margin in widths)\n");
        let mode = if params.versus { "versus" } else { "solo" };
        let status = match state.outcome {
            TowerOutcome::Standing => "standing",
            TowerOutcome::ToppledByAgent => "toppled by the agent",
            TowerOutcome::ToppledByOpponent => "toppled by the opponent",
        };
        let _ = writeln!(
            text,
            "{mode}, {status}, height {}, {} blocks",
            state.height(),
            state.blocks()
        );
        let carriers = state.load_bearing();
        let margins = state.margins();
        for level in (0..state.height()).rev() {
            let axis = if level.is_multiple_of(2) { 'x' } else { 'y' };
            let _ = write!(text, "{level:>2} {axis} [");
            for slot in 3 * level..3 * level + 3 {
                match state.grade(slot) {
                    Some(grade) => {
                        text.push(char::from(b'1' + grade));
                        text.push(if carriers >> slot & 1 == 1 { '*' } else { ' ' });
                    }
                    None => text.push_str(". "),
                }
            }
            let _ = writeln!(text, "] {:+.3}", margins[level]);
        }
        text
    }

    /// Front (x) and side (y) elevations side by side above a table; block shades follow the
    /// grade, a toppled tower turns red.
    fn scene(_params: &BlockTowerParams, state: &BlockTowerState) -> Scene {
        const ASPECT: f32 = 0.75;
        // World height: the 36-level cap plus the table, in 95% of the frame.
        let unit_y = 1.8 / (TOWER_LEVELS as f32 * BLOCK_HEIGHT + 0.8);
        let unit_x = unit_y / ASPECT;
        let table_top = -0.9 + 0.8 * unit_y;
        let toppled = state.outcome != TowerOutcome::Standing;
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: -0.9 + 0.4 * unit_y,
            width: 1.9,
            height: 0.8 * unit_y,
            color: [110, 80, 55, 255],
        }];
        for (panel, axis) in [(-0.48_f32, 0_usize), (0.48, 1)] {
            for level in 0..state.height() {
                let along = level % 2 == axis;
                for slot in 3 * level..3 * level + 3 {
                    let Some(grade) = state.grade(slot) else {
                        continue;
                    };
                    let centre = state.centre(slot);
                    let half = if along { HALF_LENGTH } else { HALF_WIDTH };
                    let shade = 200 - 25 * grade;
                    let color = if toppled {
                        [220, shade / 2, shade / 3, 255]
                    } else {
                        [shade + 30, shade, shade / 2 + 40, 255]
                    };
                    primitives.push(Primitive::Rect {
                        x: panel + centre[axis] as f32 * unit_x,
                        y: table_top + (level as f32 + 0.5) * BLOCK_HEIGHT * unit_y,
                        width: (2.0 * half) as f32 * unit_x * 0.97,
                        height: BLOCK_HEIGHT * unit_y * 0.9,
                        color,
                    });
                }
            }
        }
        Scene {
            primitives,
            aspect_ratio: ASPECT,
        }
    }

    fn state_from_features(
        _params: &BlockTowerParams,
        features: &[f32],
    ) -> Option<BlockTowerState> {
        let (blocks, rest) = features.split_at(TOWER_SLOTS);
        let (long, rest) = rest.split_at(TOWER_SLOTS);
        let (_load, rest) = rest.split_at(TOWER_SLOTS);
        let (spread, rest) = rest.split_at(TOWER_LEVELS);
        let outcome = rest[TOWER_LEVELS];
        let mut state = BlockTowerState::empty();
        for (slot, value) in blocks.iter().enumerate() {
            let code = *value * 4.0;
            match code {
                0.0 => {}
                1.0 | 2.0 | 3.0 | 4.0 => {
                    let grade = code as u8 - 1;
                    state.occupied |= 1 << slot;
                    state.grade_high |= u128::from(grade >> 1) << slot;
                    state.grade_low |= u128::from(grade & 1) << slot;
                }
                _ => return None,
            }
        }
        for (offset, value) in state.long_offset.iter_mut().zip(long) {
            *offset = decode_offset_feature(*value)?;
        }
        for (offset, value) in state.spread_offset.iter_mut().zip(spread) {
            *offset = decode_offset_feature(*value)?;
        }
        state.outcome = match outcome {
            0.0 => TowerOutcome::Standing,
            0.5 => TowerOutcome::ToppledByAgent,
            1.0 => TowerOutcome::ToppledByOpponent,
            _ => return None,
        };
        state.check(true).ok().map(|()| state)
    }
}

/// Stateless scene entry point: the tower an observation encodes, or `None` for a malformed or
/// unreachable observation.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    BlockTowerEnv::scene_from_observation(observation, params)
}

/// Register [`BlockTowerEnv`] under [`BLOCK_TOWER_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    masked::register_task::<BlockTower>(registry)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    /// The highest-grade present blocks of each level, slot by slot.
    fn naive_load_bearing(state: &BlockTowerState) -> u128 {
        let mut set = 0;
        for level in 0..TOWER_LEVELS {
            let grades: Vec<(usize, u8)> = (3 * level..3 * level + 3)
                .filter_map(|slot| state.grade(slot).map(|grade| (slot, grade)))
                .collect();
            let best = grades.iter().map(|(_, grade)| *grade).max();
            for (slot, grade) in grades {
                if Some(grade) == best {
                    set |= 1 << slot;
                }
            }
        }
        set
    }

    fn random_tower(seed: u64) -> BlockTowerState {
        BlockTower::sample(
            &BlockTowerParams::default(),
            &mut StdRng::seed_from_u64(seed),
        )
    }

    #[test]
    fn the_aligned_tower_has_full_margins_and_its_lower_levels_are_legal() {
        let tower = BlockTowerState::aligned(2);
        assert_eq!(tower.height(), 18);
        assert_eq!(tower.blocks(), 54);
        assert!(tower.check(false).is_ok());
        for margin in &tower.margins()[..18] {
            assert!((margin - 1.5).abs() < 1e-12, "{margin}");
        }
        // The full top level locks itself only.
        assert_eq!(tower.extractable(), (1 << 51) - 1);
        assert_eq!(tower.load_bearing(), tower.occupied);
    }

    #[test]
    fn the_bitwise_load_bearing_set_matches_a_per_level_maximum() {
        for seed in 0..40 {
            let tower = random_tower(seed);
            assert_eq!(
                tower.load_bearing(),
                naive_load_bearing(&tower),
                "seed {seed}"
            );
            // Thin out some levels and check again.
            let mut thinned = tower;
            for slot in (0..51).step_by(4) {
                thinned = thinned.extract_with(slot, 0);
            }
            assert_eq!(thinned.load_bearing(), naive_load_bearing(&thinned));
        }
    }

    /// Restacking side blocks until the 36th level is full leaves a standing tower with no legal
    /// pull: `scene_from_observation` draws this finished position, but reset cannot start from it.
    #[test]
    fn a_tower_with_nothing_left_to_pull_is_over() {
        let mut tower = BlockTowerState::aligned(0);
        for _ in 0..200 {
            let legal = tower.extractable();
            if legal == 0 {
                break;
            }
            let sides = legal & !(0..TOWER_LEVELS).fold(0_u128, |m, l| m | 1 << (3 * l + 1));
            let pick = if sides == 0 { legal } else { sides };
            let slot = pick.trailing_zeros() as usize;
            tower = tower.extract_with(slot, 0).place_with(0, [0.0; 2]).0;
        }
        assert_eq!(tower.extractable(), 0);
        assert_eq!(tower.height(), TOWER_LEVELS);
        assert!(tower.stands());
        assert!(tower.check(true).is_ok());
        assert_eq!(
            tower.check(false),
            Err("the game is already over: no block can be pulled")
        );
    }

    #[test]
    fn placement_fills_centre_left_right_and_locks_the_level_below() {
        let tower = BlockTowerState::aligned(0).extract_with(1, 0);
        let (one, slot) = tower.place_with(0, [0.0; 2]);
        assert_eq!(slot, 3 * 18 + 1);
        // An incomplete top locks the complete level under it too.
        assert_eq!(one.extractable(), one.occupied & ((1 << 51) - 1));
        let (two, slot) = one.place_with(0, [0.0; 2]);
        assert_eq!(slot, 3 * 18);
        let (three, slot) = two.place_with(0, [0.0; 2]);
        assert_eq!(slot, 3 * 18 + 2);
        assert_eq!(three.extractable(), three.occupied & ((1 << 54) - 1));
        assert!(three.check(false).is_err(), "56 blocks");
    }

    #[test]
    fn statics_follow_the_support_hull() {
        // Pulling both side blocks of level 4 leaves a centred tower on one centre block.
        let tower = BlockTowerState::aligned(0)
            .extract_with(12, 0)
            .extract_with(14, 0);
        let margins = tower.margins();
        assert!((margins[4] - 0.5).abs() < 1e-12);
        assert!((margins[5] - 0.5).abs() < 1e-12);
        assert!(tower.stands());
        let leaning = tower.extract_with(13, 0);
        assert!(!leaning.stands(), "an empty level cannot carry the tower");
        // A one-sided level carries the tower only while the load stays over it.
        let side = BlockTowerState::aligned(0)
            .extract_with(12, 0)
            .extract_with(13, 0);
        assert!(!side.stands());
    }

    #[test]
    fn pulling_a_sole_carrier_drags_the_tower_above_and_loose_blocks_do_not() {
        let mut tower = BlockTowerState::aligned(0);
        // Level 2's centre block is the only grade-3 block: it alone carries the tower.
        tower.grade_high |= 1 << 7;
        tower.grade_low |= 1 << 7;
        let params = BlockTowerParams {
            extraction_drag: 1.0,
            ..BlockTowerParams::default()
        };
        let units = tower.drag_units(&params, 7, 1.0);
        assert_eq!(units, i32::from(quantize(45.0 / 54.0 * OFFSET_UNITS)));
        assert_eq!(tower.drag_units(&params, 6, 1.0), 0, "a loose block");
        let pulled = tower.extract_with(7, units);
        // Level 3 runs crosswise: it shifts across; level 4 runs the same way: along.
        assert_eq!(i32::from(pulled.spread_offset[3]), units);
        assert_eq!(i32::from(pulled.long_offset[12]), units);
        assert_eq!(pulled.spread_offset[2], 0);
    }

    #[test]
    fn incremental_move_scores_match_simulating_each_move() {
        let params = BlockTowerParams {
            extraction_drag: 1.5,
            ..BlockTowerParams::default()
        };
        let mut compared = 0;
        for seed in 0..12 {
            let mut tower = random_tower(seed);
            let mut rng = StdRng::seed_from_u64(seed);
            for _ in 0..(seed as usize * 2) {
                let legal = tower.extractable();
                let next = play(
                    &params,
                    &tower,
                    masked::uniform_member(legal, &mut rng),
                    TowerOutcome::ToppledByAgent,
                    &mut rng,
                );
                if next.outcome != TowerOutcome::Standing {
                    break;
                }
                tower = next;
            }
            let scores = move_scores(&params, &tower);
            for (slot, &score) in scores.iter().enumerate() {
                if tower.extractable() >> slot & 1 == 0 {
                    assert_eq!(score, f64::NEG_INFINITY);
                    continue;
                }
                let units = tower.drag_units(&params, slot, 1.0);
                let grade = tower.grade(slot).unwrap_or(0);
                let after: Vec<BlockTowerState> = [units, -units]
                    .into_iter()
                    .map(|units| {
                        tower
                            .extract_with(slot, units)
                            .place_with(grade, [0.0; 2])
                            .0
                    })
                    .collect();
                // A drag that saturates an offset at the `i8` limit is no longer a rigid shift.
                if after.iter().any(|state| {
                    state
                        .long_offset
                        .iter()
                        .chain(&state.spread_offset)
                        .any(|o| o.abs() == 127)
                }) {
                    continue;
                }
                compared += 1;
                let simulated = after
                    .iter()
                    .map(BlockTowerState::min_margin)
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    score == simulated || (score - simulated).abs() < 1e-9,
                    "seed {seed} slot {slot}: {score} vs {simulated}"
                );
            }
        }
        assert!(compared > 500, "{compared}");
    }

    #[test]
    fn features_round_trip_and_fields_decode() {
        let params = BlockTowerParams::default();
        for seed in 0..10 {
            let tower = random_tower(seed);
            let mut features = vec![0.0; FEATURE_LEN];
            BlockTower::write_features(&params, &tower, &mut features);
            assert!(features.iter().all(|value| (0.0..=1.0).contains(value)));
            assert_eq!(
                BlockTower::state_from_features(&params, &features),
                Some(tower)
            );
            let mut fields = Vec::new();
            fields.extend(
                (0..TOWER_SLOTS).map(|slot| tower.grade(slot).map_or(0.0, |g| f64::from(g + 1))),
            );
            fields.extend(
                tower
                    .long_offset
                    .iter()
                    .map(|offset| f64::from(*offset) / OFFSET_UNITS),
            );
            fields.extend(
                tower
                    .spread_offset
                    .iter()
                    .map(|offset| f64::from(*offset) / OFFSET_UNITS),
            );
            let decoded = <BlockTowerState as ResetState>::from_fields(&fields).unwrap();
            assert_eq!(decoded, tower);
            assert!(decoded.check(false).is_ok());
        }
        let mut bad = vec![0.0; 2 * TOWER_SLOTS + TOWER_LEVELS];
        bad[TOWER_SLOTS] = 0.01;
        let decoded = <BlockTowerState as ResetState>::from_fields(&bad).unwrap();
        assert!(decoded.check(false).is_err());
    }
}
