//! Board-cell decoding and opponent search selection.

use rand::rngs::StdRng;

use crate::masked;

/// A cell value of a reset-option board: `0` empty, `1` the agent's stone, `2` the opponent's.
pub(crate) fn decode_cell(value: f64) -> Option<u8> {
    match value {
        0.0 => Some(0),
        1.0 => Some(1),
        2.0 => Some(2),
        _ => None,
    }
}

/// Score bound beyond every heuristic evaluation; decided games score past it.
pub(crate) const WIN_SCORE: i32 = 1 << 20;

/// The opponent's move: uniformly random with probability `noise` (or always at depth `0`),
/// otherwise uniformly among the moves the search scores best.
///
/// `legal` is the non-empty bit set of the opponent's legal moves and `score` the negamax value
/// of playing one, from the opponent's side, searched with a window whose lower bound is
/// `alpha`. Draws: one `f64` when `noise > 0` and `depth > 0`, then one index draw.
pub(crate) fn choose_move(
    legal: u64,
    depth: u32,
    noise: f64,
    order: &[usize],
    rng: &mut StdRng,
    mut score: impl FnMut(usize, i32) -> i32,
) -> usize {
    use rand::RngExt;

    debug_assert_ne!(legal, 0, "opponent move selection requires a legal move");
    if depth == 0 || (noise > 0.0 && rng.random_range(0.0..1.0) < noise) {
        return masked::uniform_bit(legal, rng);
    }
    let mut best = i32::MIN;
    let mut ties = 0_u64;
    for &mv in order {
        if legal >> mv & 1 == 0 {
            continue;
        }
        // A fail-hard window whose floor is one below the best so far scores every move that
        // ties or beats it exactly, so the tie set is exact.
        let value = score(mv, best.saturating_sub(1).max(-WIN_SCORE * 4));
        if value > best {
            best = value;
            ties = 1 << mv;
        } else if value == best {
            ties |= 1 << mv;
        }
    }
    masked::uniform_bit(ties, rng)
}
