//! Shared state-row layout and counter-based random draws.

/// State slot: 1 once the episode reached a terminal state, else 0.
pub const TERMINAL: usize = 0;
/// State slot: the episode key's low 16 bits.
pub const KEY_LOW: usize = 1;
/// State slot: the episode key's high 16 bits.
pub const KEY_HIGH: usize = 2;
/// State slot: the number of steps taken in the episode.
pub const STEP: usize = 3;
/// Slots every state row starts with.
pub const HEADER: usize = 4;

/// The resident kernels' murmur3 finalizer (`hash_draw`'s mixing, without the draw).
#[must_use]
pub const fn mix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// The 32-bit counter hash every in-episode draw uses: `mix(key ^ mix(a · φ ^ b))`.
#[must_use]
pub const fn hash3(key: u32, a: u32, b: u32) -> u32 {
    mix(key ^ mix(a.wrapping_mul(0x9e37_79b9) ^ b))
}

/// A uniform draw in `[lo, lo + span)` from a hashed counter: the host twin of the resident
/// kernels' `hash_draw`, operation for operation (24 retained bits).
#[must_use]
pub fn draw(counter: u32, lo: f32, span: f32) -> f32 {
    let masked = mix(counter) & 0x00ff_ffff;
    lo + (masked as f32 / 16_777_216.0) * span
}

/// A uniform draw in `[0, 1)` from an already mixed hash (24 retained bits).
#[must_use]
pub fn unit(hash: u32) -> f32 {
    (hash & 0x00ff_ffff) as f32 / 16_777_216.0
}

/// The episode key the resident kernels give lane `lane`'s `episode`-th episode under the folded
/// `u32` seed `seed`: the same base every resident row derives its reset draws from.
#[must_use]
pub const fn resident_key(seed: u32, lane: u32, episode: u32) -> u32 {
    seed ^ lane.wrapping_mul(2_654_435_761) ^ episode.wrapping_mul(40_503)
}

/// The key stored in a state row's header.
#[must_use]
pub fn key_of(state: &[f32]) -> u32 {
    (state[KEY_LOW] as u32) | ((state[KEY_HIGH] as u32) << 16)
}

/// Write the header of a fresh episode with `key` and return the rest of the row zeroed.
pub fn start_row(key: u32, state: &mut [f32]) {
    state.fill(0.0);
    state[KEY_LOW] = (key & 0xffff) as f32;
    state[KEY_HIGH] = (key >> 16) as f32;
}

/// `value` clamped into `[low, high]`, NaN to `low` (the kernels' nested `select` clamp).
#[must_use]
pub fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if value > high {
        high
    } else if value >= low {
        value
    } else {
        low
    }
}

/// Whether `state[slot]` is a whole number in `[0, high]`: a grid index the step uses.
pub(crate) fn whole_in(state: &[f32], slot: usize, high: usize) -> bool {
    let value = state[slot];
    value.fract() == 0.0 && (0.0..=high as f32).contains(&value)
}

/// An `f32` parameter row slot as a count (for `u32` fields).
#[must_use]
pub fn row_count(value: f32) -> u32 {
    if value >= 0.0 { value as u32 } else { 0 }
}
