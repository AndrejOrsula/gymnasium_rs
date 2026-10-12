//! Hand-written demo controllers, one per catalog row.
//!
//! These are small textbook heuristics (a linear balance law, energy pumping, a PD law, a short
//! lookahead search) tuned for the default parameters so the page has something purposeful to
//! show before anyone trains anything. They are not learned policies and make no optimality
//! claim; learning belongs to Oniro, whose playground the site embeds separately.

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};

/// A lane's controller state, carried across its steps and cleared when its episode resets. Steps
/// another policy chooses still reach it through [`follow`], so the controller can take over in
/// the middle of an episode. Only controllers that cannot act on one observation keep any.
#[derive(Clone, Debug, Default)]
pub enum Memory {
    #[default]
    Empty,
    Flappy(FlappyMemory),
}

impl Memory {
    pub fn clear(&mut self) {
        *self = Self::Empty;
    }

    /// Forget what was fitted to the old parameters after a parameter write, keeping what the
    /// frames have shown.
    pub fn retune(&mut self) {
        if let Self::Flappy(state) = self {
            state.retune();
        }
    }
}

/// Working storage for controller decisions, shared by a swarm's lanes: each decision starts it
/// afresh, so one allocation serves every lane instead of one per lane.
#[derive(Debug, Default)]
pub struct Scratch {
    /// Flappy search states that failed, or were cut off once the search budget ran out.
    failed: FailedStates,
}

/// Search states, by step and position and velocity to a quarter row.
type FailedStates = HashSet<(usize, i32, i32), BuildHasherDefault<KeyHasher>>;

/// A small multiplicative hasher for the search's integer keys. The memo is only queried for
/// membership, so the hash affects speed but never a decision; std's default `SipHash` guards
/// against adversarial keys these internal states cannot be.
#[derive(Debug, Default)]
struct KeyHasher(u64);

impl KeyHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.add(u64::from(byte));
        }
    }

    fn write_usize(&mut self, word: usize) {
        self.add(word as u64);
    }

    fn write_i32(&mut self, word: i32) {
        self.add(u64::from(word as u32));
    }
}

/// Whether `env` has a controller. [`act`] answers for exactly these environments; the page
/// falls back to random actions for any other.
pub fn covers(env: &str) -> bool {
    matches!(
        env,
        "cartpole" | "mountaincar" | "acrobot" | "pendulum" | "pointmass" | "flappy"
    )
}

/// Replace `action` with the controller's action for `env`'s observation and return true, or
/// return false, leaving `action` empty, when the observation does not match the layout.
pub fn act(
    env: &str,
    obs: &[f32],
    memory: &mut Memory,
    scratch: &mut Scratch,
    action: &mut Vec<f32>,
) -> bool {
    action.clear();
    match (env, obs) {
        ("cartpole", &[x, x_dot, theta, theta_dot]) => {
            action.push(cart_pole(x, x_dot, theta, theta_dot));
        }
        ("mountaincar", &[_, velocity]) => action.push(if velocity >= 0.0 { 2.0 } else { 0.0 }),
        ("acrobot", &[_, _, _, _, dtheta1, _]) => action.push(acrobot(dtheta1)),
        ("pendulum", &[cos, sin, theta_dot]) => action.push(pendulum(cos, sin, theta_dot)),
        ("pointmass", &[x, y, vx, vy]) => action.extend([point_mass(x, vx), point_mass(y, vy)]),
        ("flappy", frame) if frame.len() == FLAPPY_FRAME * FLAPPY_FRAME => {
            action.push(flappy(frame, memory, FlappyTurn::Plan(scratch)));
        }
        _ => return false,
    }
    true
}

/// Fold a step whose `action` another policy chose (the visitor, random play) into
/// `memory`, as if the controller had chosen it.
pub fn follow(env: &str, obs: &[f32], action: &[f32], memory: &mut Memory) {
    if env == "flappy" && obs.len() == FLAPPY_FRAME * FLAPPY_FRAME {
        let flap = action.first().is_some_and(|&value| value >= 0.5);
        flappy(obs, memory, FlappyTurn::Chosen(flap));
    }
}

/// Push towards the side the pole is falling, with weak cart-centering terms.
fn cart_pole(x: f32, x_dot: f32, theta: f32, theta_dot: f32) -> f32 {
    let drive = 0.05 * x + 0.3 * x_dot + 10.0 * theta + 1.5 * theta_dot;
    if drive > 0.0 { 1.0 } else { 0.0 }
}

/// Pump energy by torquing the elbow against the shoulder's swing (action 0 is -1, 2 is +1).
fn acrobot(dtheta1: f32) -> f32 {
    if dtheta1 > 0.0 { 0.0 } else { 2.0 }
}

/// Energy-shaping swing-up, then a PD hold near the top (theta = 0 is upright). With the default
/// gravity 10, length 1 and mass 1 the dynamics are `theta'' = 15 sin(theta) + 3 u`.
fn pendulum(cos: f32, sin: f32, theta_dot: f32) -> f32 {
    const MAX_TORQUE: f32 = 2.0;
    let theta = sin.atan2(cos);
    if cos > 0.9 {
        return (-(10.0 * theta + 2.0 * theta_dot)).clamp(-MAX_TORQUE, MAX_TORQUE);
    }
    let energy = 0.5 * theta_dot * theta_dot + 15.0 * cos;
    let pump = (15.0 - energy) * theta_dot;
    if pump >= 0.0 { MAX_TORQUE } else { -MAX_TORQUE }
}

/// Underdamped PD pull towards the origin on one axis, clamped to the action bound.
fn point_mass(position: f32, velocity: f32) -> f32 {
    (-(2.0 * position + 1.5 * velocity)).clamp(-1.0, 1.0)
}

/// Edge of Flappy's square observation frame, in pixels; pipes respawn on its far edge.
const FLAPPY_FRAME: usize = 16;
const FLAPPY_EDGE: f32 = FLAPPY_FRAME as f32;
/// Flappy's default gravity, flap velocity and pipe scroll, which seed the estimates.
const FLAPPY_GRAVITY: f32 = 0.5;
const FLAPPY_FLAP: f32 = -2.0;
const FLAPPY_SCROLL: f32 = 1.0;
/// Rows the plan keeps from the floor and ceiling, covering the bird row's rounding.
const FLAPPY_MARGIN: f32 = 0.5;
/// Most search nodes one Flappy decision may expand; bounds per-frame work.
const FLAPPY_SEARCH_BUDGET: usize = 4096;

/// What one Flappy frame shows. The bird is a 3x3 block in columns 3 to 5, read from a column the
/// pipe leaves free. A column is pipe when any of its rows is lit outside the bird's columns, or
/// more than 3 within them, so a pipe whose gap leaves only a row or two still shows. Its gap is
/// the unlit run between the top and bottom runs, read from a pipe column the bird cannot share.
struct FlappyView {
    /// Bird row, when it was read whole: not under the pipe and not clipped by a frame edge.
    bird: Option<f32>,
    /// Bird row however it was read, for the first frame of an episode.
    bird_any: Option<f32>,
    /// Inclusive gap rows; `hint` stands in when the pipe covers every column the gap is read
    /// from.
    gap: Option<(f32, f32)>,
    pipe_x: Option<f32>,
    /// Whether all three pipe columns are inside the frame, so `pipe_x` is exact to a half.
    pipe_whole: bool,
}

impl FlappyView {
    fn read(frame: &[f32], hint: Option<(f32, f32)>) -> Self {
        const N: usize = FLAPPY_FRAME;
        let lit = |row: usize, col: usize| frame[row * N + col] > 0.5;
        let pipe: [bool; N] = std::array::from_fn(|col| {
            let rows = (0..N).filter(|&row| lit(row, col)).count();
            rows > 3 || (rows > 0 && !(3..=5).contains(&col))
        });
        let gap = match (0..N).find(|&col| pipe[col] && !(3..=5).contains(&col)) {
            Some(col) => {
                let top = (0..N).take_while(|&row| lit(row, col)).count();
                let bottom = (0..N).rev().take_while(|&row| lit(row, col)).count();
                Some((top as f32, (N - 1) as f32 - bottom as f32))
            }
            None if pipe.contains(&true) => hint,
            None => None,
        };
        // A pipe clipped by a frame edge is narrower than its 3 columns; its centre is 1 inside.
        let first = pipe.iter().position(|&is_pipe| is_pipe);
        let last = pipe.iter().rposition(|&is_pipe| is_pipe);
        let (pipe_x, pipe_whole) = match (first, last) {
            (Some(lo), Some(hi)) if hi == N - 1 => (Some(lo as f32 + 1.0), false),
            (Some(0), Some(hi)) => (Some(hi as f32 - 1.0), false),
            // Fewer than 3 columns away from the edges means the bird hid one; not exact.
            (Some(lo), Some(hi)) => (Some((lo + hi) as f32 / 2.0), hi - lo == 2),
            _ => (None, false),
        };
        let free = (3..=5).find(|&col| !pipe[col]);
        let bird_row = |row: usize| match free {
            Some(col) => lit(row, col),
            None => gap
                .is_some_and(|(top, bottom)| (top..=bottom).contains(&(row as f32)) && lit(row, 4)),
        };
        let (sum, rows) = (0..N)
            .filter(|&row| bird_row(row))
            .fold((0_usize, 0_usize), |(sum, rows), row| (sum + row, rows + 1));
        let bird_any = (rows > 0).then(|| sum as f32 / rows as f32);
        Self {
            bird: bird_any.filter(|&row| free.is_some() && row > 1.0 && row < FLAPPY_EDGE - 1.5),
            bird_any,
            gap,
            pipe_x,
            pipe_whole,
        }
    }
}

/// Flappy's controller state. One frame shows positions but not velocities, and the physics may
/// differ from the defaults, so the controller tracks the bird's flight since its last flap and
/// fits gravity, flap velocity and scroll to what it has seen.
#[derive(Clone, Debug)]
pub struct FlappyMemory {
    /// Gap rows last read, standing in while the pipe hides them.
    gap: (f32, f32),
    /// Bird row last decided from, whether the frame showed it, and the move predicted next.
    bird: f32,
    bird_seen: bool,
    next_move: f32,
    flapped: bool,
    flight: Flight,
    /// Least-squares sums `[aa, ab, bb, ad, bd]` for a flight's displacement `d = a * flap +
    /// b * gravity` after `k` steps, where `a = k` and `b = k (k - 1) / 2` from a flap, and
    /// `a = 0` and `b = k (k + 1) / 2` from rest. Seeded with a default flight.
    fit: [f64; 5],
    gravity: f32,
    flap: f32,
    /// Pipe column last read, steps since it respawned, whether that count started at an observed
    /// respawn under the current parameters, and least-squares sums for the scroll.
    pipe_x: Option<f32>,
    pipe_steps: f32,
    pipe_tracked: bool,
    scroll_fit: (f64, f64),
    scroll: f32,
}

/// The bird's current flight: from a flap, or from rest at the reset. Its start row, whether that
/// row was seen, and the steps since.
#[derive(Clone, Debug)]
struct Flight {
    flapped: bool,
    start: f32,
    seen: bool,
    steps: f32,
}

impl FlappyMemory {
    fn new(view: &FlappyView) -> Self {
        let mut memory = Self {
            gap: (0.0, (FLAPPY_FRAME - 1) as f32),
            bird: view.bird_any.unwrap_or(FLAPPY_EDGE / 2.0),
            bird_seen: view.bird.is_some(),
            next_move: 0.0,
            flapped: false,
            flight: Flight {
                flapped: false,
                start: view.bird_any.unwrap_or(FLAPPY_EDGE / 2.0),
                seen: view.bird.is_some(),
                steps: 0.0,
            },
            fit: [0.0; 5],
            gravity: FLAPPY_GRAVITY,
            flap: FLAPPY_FLAP,
            pipe_x: view.pipe_x,
            pipe_steps: 0.0,
            pipe_tracked: true,
            scroll_fit: (0.0, 0.0),
            scroll: FLAPPY_SCROLL,
        };
        memory.seed_fits();
        memory
    }

    /// Restart the physics and scroll estimates from the defaults.
    fn seed_fits(&mut self) {
        self.fit = [0.0; 5];
        for k in 1..=3 {
            let (a, b) = (f64::from(k), f64::from(k * (k - 1)) / 2.0);
            self.add_flight(
                a,
                b,
                a * f64::from(FLAPPY_FLAP) + b * f64::from(FLAPPY_GRAVITY),
            );
        }
        self.gravity = FLAPPY_GRAVITY;
        self.flap = FLAPPY_FLAP;
        self.scroll_fit = (4.0, 4.0 * f64::from(FLAPPY_SCROLL));
        self.scroll = FLAPPY_SCROLL;
    }

    /// The parameters changed: refit from the defaults, and take no sample from a flight or a
    /// pipe pass that began under the old ones.
    fn retune(&mut self) {
        self.seed_fits();
        // A flap committed before the write starts its flight on the next observation; it ran
        // under the old parameters, so that flight must not count as seen either.
        self.bird_seen = false;
        self.flight.seen = false;
        self.pipe_tracked = false;
    }

    fn add_flight(&mut self, a: f64, b: f64, d: f64) {
        let [aa, ab, bb, ad, bd] = &mut self.fit;
        *aa += a * a;
        *ab += a * b;
        *bb += b * b;
        *ad += a * d;
        *bd += b * d;
    }

    /// Fold in the frame after the last decision.
    fn observe(&mut self, view: &FlappyView) {
        match view.pipe_x {
            Some(x) if self.pipe_x.is_none_or(|last| x > last + 0.5) => {
                self.pipe_steps = 0.0;
                self.pipe_tracked = true;
            }
            x => {
                self.pipe_steps += 1.0;
                if let Some(x) = x.filter(|_| view.pipe_whole && self.pipe_tracked) {
                    let steps = f64::from(self.pipe_steps);
                    self.scroll_fit.0 += steps * steps;
                    self.scroll_fit.1 += steps * f64::from(FLAPPY_EDGE - x);
                }
            }
        }
        self.pipe_x = view.pipe_x;
        self.scroll = (self.scroll_fit.1 / self.scroll_fit.0).clamp(0.1, 4.0) as f32;

        if self.flapped {
            self.flight = Flight {
                flapped: true,
                start: self.bird,
                seen: self.bird_seen,
                steps: 1.0,
            };
        } else {
            self.flight.steps += 1.0;
        }
        if let Some(row) = view.bird.filter(|_| self.flight.seen) {
            let k = f64::from(self.flight.steps);
            let (a, b) = if self.flight.flapped {
                (k, k * (k - 1.0) / 2.0)
            } else {
                (0.0, k * (k + 1.0) / 2.0)
            };
            self.add_flight(a, b, f64::from(row - self.flight.start));
            let [aa, ab, bb, ad, bd] = self.fit;
            let det = aa * bb - ab * ab;
            if det > 1e-9 {
                self.flap = ((ad * bb - bd * ab) / det).clamp(-6.0, -0.3) as f32;
                self.gravity = ((aa * bd - ab * ad) / det).clamp(0.05, 3.0) as f32;
            }
        }
        self.bird = view.bird.unwrap_or(self.bird + self.next_move);
        self.bird_seen = view.bird.is_some();
    }

    /// The bird's estimated velocity before the next step.
    fn fall(&self) -> f32 {
        if self.flight.flapped {
            self.flap + (self.flight.steps - 1.0) * self.gravity
        } else {
            self.flight.steps * self.gravity
        }
    }

    /// Whether to flap: the first action from which some flap sequence clears the pipe and
    /// survives three steps past it, preferring not to flap.
    fn plan(&self, view: &FlappyView, scratch: &mut Scratch) -> bool {
        let fall = self.fall();
        // With no pipe in view, a far pipe lets the search check only the floor and ceiling.
        let pipe_x = view.pipe_x.unwrap_or(-100.0);
        let mut horizon = 1;
        while pipe_x - horizon as f32 * self.scroll >= 2.5 && horizon < 64 {
            horizon += 1;
        }
        scratch.failed.clear();
        let mut search = FlappySearch {
            memory: self,
            pipe_x,
            horizon: horizon + 3,
            failed: &mut scratch.failed,
            budget: FLAPPY_SEARCH_BUDGET,
        };
        [false, true]
            .into_iter()
            .find(|&flap| search.survives(1, self.bird, fall, flap))
            .unwrap_or(self.bird > FLAPPY_EDGE / 2.0)
    }

    /// Record the action taken, whoever chose it, to predict the next frame.
    fn commit(&mut self, flap: bool) {
        let fall = self.fall();
        self.flapped = flap;
        self.next_move = if flap { self.flap } else { fall + self.gravity };
    }
}

/// Whose action a Flappy step takes: another policy's flap, or the controller's own plan.
enum FlappyTurn<'a> {
    Chosen(bool),
    Plan(&'a mut Scratch),
}

/// Fold in `frame`, then take the flap `turn` names.
fn flappy(frame: &[f32], memory: &mut Memory, turn: FlappyTurn) -> f32 {
    let hint = match memory {
        Memory::Flappy(state) => Some(state.gap),
        Memory::Empty => None,
    };
    let view = FlappyView::read(frame, hint);
    match memory {
        Memory::Flappy(state) => state.observe(&view),
        Memory::Empty => *memory = Memory::Flappy(FlappyMemory::new(&view)),
    }
    let Memory::Flappy(state) = memory else {
        unreachable!("Flappy memory was just written")
    };
    state.gap = view.gap.unwrap_or((0.0, (FLAPPY_FRAME - 1) as f32));
    let flap = match turn {
        FlappyTurn::Chosen(flap) => flap,
        FlappyTurn::Plan(scratch) => state.plan(&view, scratch),
    };
    state.commit(flap);
    if flap { 1.0 } else { 0.0 }
}

/// Depth-first search over Flappy's flap sequences under the fitted physics, memoising states
/// (to a quarter row) that failed. Once the budget runs out every further state counts as failed,
/// so the decision falls back to the default flap.
struct FlappySearch<'a> {
    memory: &'a FlappyMemory,
    pipe_x: f32,
    horizon: usize,
    failed: &'a mut FailedStates,
    budget: usize,
}

impl FlappySearch<'_> {
    /// Whether taking `flap` at step `step` from `(row, fall)` leaves some sequence that survives
    /// to the horizon. Step `step` meets the pipe at `pipe_x - step * scroll`.
    fn survives(&mut self, step: usize, row: f32, fall: f32, flap: bool) -> bool {
        let memory = self.memory;
        let fall = if flap {
            memory.flap
        } else {
            fall + memory.gravity
        };
        let row = row + fall;
        let in_pipe = (self.pipe_x - step as f32 * memory.scroll - 4.0).abs() < 1.5;
        let (top, bottom) = memory.gap;
        if !(FLAPPY_MARGIN..=FLAPPY_EDGE - FLAPPY_MARGIN).contains(&row)
            || (in_pipe && !(top..=bottom).contains(&row))
        {
            return false;
        }
        if step >= self.horizon {
            return true;
        }
        let key = (
            step,
            (row * 4.0).round() as i32,
            (fall * 4.0).round() as i32,
        );
        if self.budget == 0 || self.failed.contains(&key) {
            return false;
        }
        self.budget -= 1;
        let survives = [false, true]
            .into_iter()
            .any(|flap| self.survives(step + 1, row, fall, flap));
        if !survives {
            self.failed.insert(key);
        }
        survives
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Flappy frame under the environment's pixel tests: bird at `bird_y` in column 4, a pipe
    /// three columns wide centred at `pipe_x`, unlit within `gap_half` of `gap_y`.
    fn frame(bird_y: f32, pipe_x: f32, gap_y: f32, gap_half: f32) -> Vec<f32> {
        let mut frame = vec![0.0; FLAPPY_FRAME * FLAPPY_FRAME];
        for (index, pixel) in frame.iter_mut().enumerate() {
            let (r, c) = ((index / FLAPPY_FRAME) as f32, (index % FLAPPY_FRAME) as f32);
            let bird = (c - 4.0).abs() < 1.5 && (r - bird_y).abs() < 1.5;
            let in_gap = (gap_y - gap_half..=gap_y + gap_half).contains(&r);
            if bird || (!in_gap && (c - pipe_x).abs() < 1.5) {
                *pixel = 1.0;
            }
        }
        frame
    }

    #[test]
    fn a_tall_gap_still_shows_its_pipe() {
        // Half-height 6.5 around row 8 leaves the pipe rows 0, 1 and 15 only.
        let view = FlappyView::read(&frame(8.0, 10.0, 8.0, 6.5), None);
        assert_eq!(view.pipe_x, Some(10.0));
        assert!(view.pipe_whole);
        assert_eq!(view.gap, Some((2.0, 14.0)));
        assert_eq!(view.bird, Some(8.0));
        // Inside the bird's columns a pipe still needs more rows than the bird has.
        let view = FlappyView::read(&frame(8.0, 4.0, 8.0, 3.0), None);
        assert_eq!(view.pipe_x, Some(4.0));
        assert_eq!(view.gap, None);
    }

    /// The fields of a [`FlappyView`], for comparison.
    type ViewFields = (
        Option<f32>,
        Option<f32>,
        Option<(f32, f32)>,
        Option<f32>,
        bool,
    );

    /// [`FlappyView::read`] as it was first written, collecting the pipe columns and the bird
    /// rows into `Vec`s.
    fn read_with_vecs(frame: &[f32], hint: Option<(f32, f32)>) -> ViewFields {
        const N: usize = FLAPPY_FRAME;
        let lit = |row: usize, col: usize| frame[row * N + col] > 0.5;
        let pipe: Vec<usize> = (0..N)
            .filter(|&col| {
                let rows = (0..N).filter(|&row| lit(row, col)).count();
                rows > 3 || (rows > 0 && !(3..=5).contains(&col))
            })
            .collect();
        let gap = match pipe.iter().find(|col| !(3..=5).contains(*col)) {
            Some(&col) => {
                let top = (0..N).take_while(|&row| lit(row, col)).count();
                let bottom = (0..N).rev().take_while(|&row| lit(row, col)).count();
                Some((top as f32, (N - 1) as f32 - bottom as f32))
            }
            None if !pipe.is_empty() => hint,
            None => None,
        };
        let (pipe_x, pipe_whole) = match (pipe.first(), pipe.last()) {
            (Some(&lo), Some(&hi)) if hi == N - 1 => (Some(lo as f32 + 1.0), false),
            (Some(&0), Some(&hi)) => (Some(hi as f32 - 1.0), false),
            (Some(&lo), Some(&hi)) => (Some((lo + hi) as f32 / 2.0), hi - lo == 2),
            _ => (None, false),
        };
        let free = (3..=5).find(|col| !pipe.contains(col));
        let rows: Vec<usize> = match free {
            Some(col) => (0..N).filter(|&row| lit(row, col)).collect(),
            None => gap.map_or_else(Vec::new, |(top, bottom)| {
                (0..N)
                    .filter(|&row| (top..=bottom).contains(&(row as f32)) && lit(row, 4))
                    .collect()
            }),
        };
        let bird_any =
            (!rows.is_empty()).then(|| rows.iter().sum::<usize>() as f32 / rows.len() as f32);
        let bird = bird_any.filter(|&row| free.is_some() && row > 1.0 && row < FLAPPY_EDGE - 1.5);
        (bird, bird_any, gap, pipe_x, pipe_whole)
    }

    #[test]
    fn the_frame_reading_matches_its_vec_form() {
        let fields = |view: FlappyView| -> ViewFields {
            (
                view.bird,
                view.bird_any,
                view.gap,
                view.pipe_x,
                view.pipe_whole,
            )
        };
        let mut frames = Vec::new();
        // Every bird row and pipe column, clipped pipes and hidden birds included.
        for bird_y in -2..=17 {
            for pipe_x in -2..=17 {
                for (gap_y, gap_half) in [(8.0, 3.0), (3.0, 2.0), (12.5, 1.5), (8.0, 6.5)] {
                    frames.push(frame(bird_y as f32, pipe_x as f32, gap_y, gap_half));
                }
            }
        }
        // And noise at several densities, for the frames no environment draws.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for density in [2, 8, 32, 128, 224] {
            for _ in 0..2000 {
                frames.push(
                    (0..FLAPPY_FRAME * FLAPPY_FRAME)
                        .map(|_| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            if state % 256 < density { 1.0 } else { 0.0 }
                        })
                        .collect(),
                );
            }
        }
        for frame in &frames {
            for hint in [None, Some((4.0, 10.0))] {
                assert_eq!(
                    fields(FlappyView::read(frame, hint)),
                    read_with_vecs(frame, hint)
                );
            }
        }
    }

    #[test]
    fn a_parameter_write_refits_without_forgetting_the_frames() {
        let mut memory = Memory::Empty;
        let first = frame(8.0, 16.0, 8.0, 3.0);
        act(
            "flappy",
            &first,
            &mut memory,
            &mut Scratch::default(),
            &mut Vec::new(),
        );
        let Memory::Flappy(state) = &mut memory else {
            panic!("no Flappy memory")
        };
        state.gravity = 1.4;
        state.scroll = 2.5;
        // A flap committed just before the write ran under the old parameters.
        state.commit(true);
        memory.retune();
        let Memory::Flappy(state) = &memory else {
            panic!("retune dropped the memory")
        };
        assert_eq!((state.gravity, state.flap, state.scroll), (0.5, -2.0, 1.0));
        assert!(!state.flight.seen && !state.pipe_tracked);
        assert_eq!(state.pipe_x, Some(16.0));
        let seeded = state.fit;
        // Its flight is observed next, and must not be fitted.
        follow("flappy", &frame(6.0, 15.0, 8.0, 3.0), &[0.0], &mut memory);
        let Memory::Flappy(state) = &memory else {
            panic!("follow dropped the memory")
        };
        // Bit for bit: no sample may have been added at all.
        assert_eq!(
            state.fit.map(f64::to_bits),
            seeded.map(f64::to_bits),
            "the old flap leaked into the new fit"
        );
    }
}
