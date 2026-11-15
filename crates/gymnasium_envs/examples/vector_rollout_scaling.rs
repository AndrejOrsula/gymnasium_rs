//! Lane-scaling harness for one catalog row: the same `--lanes` x `--steps` random play stepped
//! through the sync vector door, lane by lane through the scalar door, and (where the row has
//! one) through the host batch door, each reduced to one trace digest so the three paths can be
//! held to each other at any lane count and episode length. With `--record` it first streams a
//! recorded vector rollout of the same shape to a JSONL dataset through the chunked recorder,
//! which is the memory-bound case: every lane keeps one active episode in memory until it ends.
//!
//! The harness answers two questions the test suite leaves open: whether a lane split or an
//! optimized serial loop still reproduces the scalar trace at full lane count and full episode
//! length, and what a 1,024-lane streamed rollout actually costs in resident memory on a given
//! host. It reports the process's peak resident set (`VmHWM` from `/proc/self/status`, so Linux
//! only; `null` elsewhere) once after the recording phase and once at the end.
//!
//! # Trace digest
//!
//! Every path resets all lanes from the same seeds (lane `i` is seeded `seed + i` at
//! construction, the catalog's own rule for a base seed) and then plays the same action stream:
//! step `k`'s actions for all lanes come from a SplitMix64 generator keyed by `seed` and `k`, so
//! the stream does not depend on the `rand` crate or on how many lanes a path steps at once. The
//! digest is FNV-1a 64 over, in order, every lane's reset observation and then for every step
//! and every lane the observation, reward, termination and truncation flags, each number as its
//! little-endian bytes. Auto-reset follows the vector's default `NextStep` mode: the step after
//! a lane's episode ends resets it and reports the reset observation with zero reward and clear
//! flags; the scalar path replays the same rule. A matching digest means the paths agree bit for
//! bit on every published number; a mismatch exits with status 2 after the JSON report.
//!
//! # Output
//!
//! One JSON object on stdout. `vector`, `serial` and `batch` each carry `wall_ms` and `digest`
//! (`serial` is `null` under `--no-serial`, `batch` under `--no-batch` or for a row without a
//! host batch); `parity` names which references matched; `record` carries the streamed
//! recorder's report, the dataset's size and the peak resident set measured right after it.
//!
//! Run (the row's episode length is reported as `max_episode_steps`; `--steps` at or above it
//! makes every lane end at least once):
//!
//! ```text
//! cargo run -p gymnasium_envs --release --features rapier,dataset --example vector_rollout_scaling -- \
//!     --env rs/physics/lander --lanes 1024 --steps 1000 --record "$HOME/.cache/lander.jsonl"
//! ```
//!
//! `--record` needs the `dataset` feature; `rs/physics/*` rows need `rapier`. `--record-only`
//! skips the three stepping paths so the peak resident set belongs to the recorder alone.
//!
//! # Per-lane trace
//!
//! `--lane-digests <PATH>` also writes the vector path's rows to a JSON Lines file, one line per
//! published step (`step` 0 is the reset): `lane_digests` holds every lane's FNV-1a 64 digest of
//! that step's row alone, in lane order, so two hosts' files localize the first differing lane
//! and step where the whole-trace digests only say that some row differs. `--dump-lane <L>` adds
//! one line per step with lane `L`'s published numbers as exact `f32` bit patterns. The
//! whole-trace digests are unchanged by either option.

use std::borrow::Cow;
use std::env;
use std::fmt;
use std::fs;
use std::io;
use std::path;
use std::path::{Path, PathBuf};
use std::process;
use std::str::FromStr;
use std::time::Instant;

use gymnasium_core::{Env, GymnasiumError, GymnasiumResult, VectorEnv, VectorResetOptions};
use gymnasium_envs::{
    NativeActionKind, NativeBoxBounds, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig,
    Observation,
};

/// Exit status when the stepping paths disagree.
const PARITY_FAILURE_STATUS: i32 = 2;

fn main() {
    let args = match Args::parse(env::args().skip(1)) {
        Ok(Some(args)) => args,
        Ok(None) => {
            print!("{USAGE}");
            return;
        }
        Err(message) => {
            eprintln!("error: {message}\n\n{USAGE}");
            process::exit(1);
        }
    };
    match run(&args) {
        Ok(report) => {
            println!("{}", report.to_json());
            if !report.parity_holds() {
                process::exit(PARITY_FAILURE_STATUS);
            }
        }
        Err(error) => {
            eprintln!("error: {error}");
            process::exit(1);
        }
    }
}

const USAGE: &str = "\
usage: vector_rollout_scaling --env <ID> [--lanes <N>] [--steps <K>] [--seed <S>]
                              [--record <PATH>] [--record-only] [--no-serial] [--no-batch]
                              [--lane-digests <PATH> [--dump-lane <L>]]

  --env <ID>       catalog ID or alias (required)
  --lanes <N>      lane count, at least 1 (default 1024)
  --steps <K>      vector steps, at least 1 (default 1000)
  --seed <S>       base seed; lane i is seeded S + i (default 0)
  --record <PATH>  first stream a recorded vector rollout of the same shape to this JSONL file
                   (needs the `dataset` feature)
  --record-only    skip the vector, serial and batch stepping paths
  --no-serial      skip the lane-by-lane scalar reference
  --no-batch       skip the host batch path
  --lane-digests <PATH>
                   write every vector step's per-lane row digests to this JSON Lines file
  --dump-lane <L>  with --lane-digests, also write lane L's numbers as f32 bit patterns
";

#[derive(Debug)]
struct Args {
    env: String,
    lanes: usize,
    steps: u64,
    seed: u64,
    record: Option<PathBuf>,
    record_only: bool,
    no_serial: bool,
    no_batch: bool,
    lane_digests: Option<PathBuf>,
    dump_lane: Option<usize>,
}

impl Args {
    /// `Ok(None)` asks for the usage text.
    fn parse(args: impl Iterator<Item = String>) -> Result<Option<Self>, String> {
        let mut env = None;
        let mut lanes = 1024_usize;
        let mut steps = 1000_u64;
        let mut seed = 0_u64;
        let mut record = None;
        let mut record_only = false;
        let mut no_serial = false;
        let mut no_batch = false;
        let mut lane_digests = None;
        let mut dump_lane = None;
        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            let mut value = |flag: &str| args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--help" | "-h" => return Ok(None),
                "--env" => env = Some(value("--env")?),
                "--lanes" => lanes = parse_number(&value("--lanes")?, "--lanes")?,
                "--steps" => steps = parse_number(&value("--steps")?, "--steps")?,
                "--seed" => seed = parse_number(&value("--seed")?, "--seed")?,
                "--record" => record = Some(PathBuf::from(value("--record")?)),
                "--record-only" => record_only = true,
                "--no-serial" => no_serial = true,
                "--no-batch" => no_batch = true,
                "--lane-digests" => lane_digests = Some(PathBuf::from(value("--lane-digests")?)),
                "--dump-lane" => {
                    dump_lane = Some(parse_number(&value("--dump-lane")?, "--dump-lane")?);
                }
                other => return Err(format!("unknown argument '{other}'")),
            }
        }
        let env = env.ok_or_else(|| "--env is required".to_string())?;
        if lanes == 0 {
            return Err("--lanes must be at least 1".to_string());
        }
        if steps == 0 {
            return Err("--steps must be at least 1".to_string());
        }
        if record_only && record.is_none() {
            return Err("--record-only needs --record".to_string());
        }
        if record_only && lane_digests.is_some() {
            return Err(
                "--lane-digests traces the vector path, which --record-only skips".to_string(),
            );
        }
        if let (Some(record), Some(trace)) = (&record, &lane_digests)
            && same_output(record, trace)
        {
            return Err("--record and --lane-digests must name different files".to_string());
        }
        if let Some(lane) = dump_lane {
            if lane_digests.is_none() {
                return Err("--dump-lane needs --lane-digests".to_string());
            }
            if lane >= lanes {
                return Err(format!("--dump-lane {lane} is not below --lanes {lanes}"));
            }
        }
        Ok(Some(Self {
            env,
            lanes,
            steps,
            seed,
            record,
            record_only,
            no_serial,
            no_batch,
            lane_digests,
            dump_lane,
        }))
    }
}

/// Whether two output paths name one file: the same absolute path, or the same resolved file.
fn same_output(first: &Path, second: &Path) -> bool {
    let absolute = |path: &Path| path::absolute(path).ok();
    // A file that does not exist yet cannot be canonicalized, so resolve its parent
    // instead: two spellings through a symlinked directory still name one file.
    let resolved = |path: &Path| {
        let path = path::absolute(path).ok()?;
        path.canonicalize().ok().or_else(|| {
            let parent = path.parent()?.canonicalize().ok()?;
            Some(parent.join(path.file_name()?))
        })
    };
    absolute(first).is_some_and(|path| Some(path) == absolute(second))
        || resolved(first).is_some_and(|path| Some(path) == resolved(second))
}

fn parse_number<T: FromStr>(text: &str, flag: &str) -> Result<T, String> {
    text.replace('_', "")
        .parse()
        .map_err(|_| format!("{flag} expects a non-negative integer, got '{text}'"))
}

/// What every path plays: the resolved row and the shared action stream parameters.
#[derive(Debug)]
struct Plan {
    env_id: String,
    lanes: usize,
    steps: u64,
    seed: u64,
    kind: Kind,
    domain: Domain,
}

/// The two action families the catalog's doors are split by.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Discrete,
    Continuous,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Continuous => "continuous",
        }
    }
}

/// One row's action domain, read from its published schema.
#[derive(Debug)]
enum Domain {
    Discrete(usize),
    /// Lane-major bounds, one `(low, high)` per action element.
    Box(Vec<(f32, f32)>),
}

impl Domain {
    fn action_len(&self) -> usize {
        match self {
            Self::Discrete(_) => 1,
            Self::Box(bounds) => bounds.len(),
        }
    }
}

/// SplitMix64: a dependency-free action stream.
struct Mix(u64);

impl Mix {
    /// Keyed by the base seed and the step index, so every path draws the same stream.
    fn for_step(seed: u64, step: u64) -> Self {
        Self(seed ^ step.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 24 significant bits.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 24) as f32
    }
}

/// Every lane's actions for one step, lane-major.
#[derive(Debug)]
enum Actions {
    Discrete(Vec<usize>),
    Continuous(Vec<f32>),
}

impl Plan {
    fn actions_for_step(&self, step: u64) -> Actions {
        let mut mix = Mix::for_step(self.seed, step);
        match &self.domain {
            Domain::Discrete(n) => {
                let mut actions = Vec::with_capacity(self.lanes);
                for _ in 0..self.lanes {
                    actions.push((mix.next() % *n as u64) as usize);
                }
                Actions::Discrete(actions)
            }
            Domain::Box(bounds) => {
                let mut actions = Vec::new();
                for _ in 0..self.lanes {
                    for &(low, high) in bounds {
                        // Unbounded elements play inside the unit interval instead.
                        let low = if low.is_finite() { low } else { -1.0 };
                        let high = if high.is_finite() { high } else { 1.0 };
                        actions.push((low + (high - low) * mix.unit()).clamp(low, high));
                    }
                }
                Actions::Continuous(actions)
            }
        }
    }

    fn lane_seed(&self, lane: usize) -> GymnasiumResult<u64> {
        self.seed
            .checked_add(lane as u64)
            .ok_or_else(|| GymnasiumError::ValueError("lane seed overflows u64".to_string()))
    }
}

/// FNV-1a 64 over the little-endian bytes of every published number.
#[derive(Debug)]
struct Digest(u64);

impl Digest {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn floats(&mut self, values: &[f32]) {
        for value in values {
            self.bytes(&value.to_le_bytes());
        }
    }

    fn reset_row(&mut self, observation: &[f32]) {
        self.floats(observation);
    }

    fn step_row(&mut self, observation: &[f32], reward: f32, terminated: bool, truncated: bool) {
        self.floats(observation);
        self.bytes(&reward.to_le_bytes());
        self.bytes(&[u8::from(terminated), u8::from(truncated)]);
    }

    fn finish(self) -> String {
        format!("{:016x}", self.0)
    }
}

/// The `--lane-digests` writer: one JSON line per published vector step.
struct LaneTrace {
    path: PathBuf,
    out: io::BufWriter<fs::File>,
    dump_lane: Option<usize>,
    digests: Vec<String>,
    pending_dump: Option<String>,
}

impl LaneTrace {
    fn create(path: &Path, dump_lane: Option<usize>) -> GymnasiumResult<Self> {
        let file = fs::File::create(path).map_err(|error| io_error(path, &error))?;
        Ok(Self {
            path: path.to_path_buf(),
            out: io::BufWriter::new(file),
            dump_lane,
            digests: Vec::new(),
            pending_dump: None,
        })
    }

    /// Record one lane's row of the current step; `step` is `None` for a reset row.
    fn row(&mut self, lane: usize, observation: &[f32], step: Option<(f32, bool, bool)>) {
        let mut digest = Digest::new();
        match step {
            None => digest.reset_row(observation),
            Some((reward, terminated, truncated)) => {
                digest.step_row(observation, reward, terminated, truncated);
            }
        }
        self.digests.push(digest.finish());
        if self.dump_lane == Some(lane) {
            let mut json = String::from("{");
            push_field(&mut json, "lane", lane.to_string());
            push_field(&mut json, "observation_bits", bits_json(observation));
            if let Some((reward, terminated, truncated)) = step {
                push_field(
                    &mut json,
                    "reward_bits",
                    json_string(&format!("{:08x}", reward.to_bits())),
                );
                push_field(&mut json, "terminated", terminated.to_string());
                push_field(&mut json, "truncated", truncated.to_string());
            }
            self.pending_dump = Some(json);
        }
    }

    /// Write the current step's digest line (and the dumped lane's line) and start the next step.
    fn end_step(&mut self, step: u64) -> GymnasiumResult<()> {
        use std::io::Write as _;
        let mut line = String::from("{");
        push_field(&mut line, "step", step.to_string());
        let digests = self
            .digests
            .drain(..)
            .map(|digest| json_string(&digest))
            .collect::<Vec<_>>()
            .join(",");
        push_field(&mut line, "lane_digests", format!("[{digests}]"));
        line.pop();
        line.push_str("}\n");
        if let Some(mut dump) = self.pending_dump.take() {
            dump.insert_str(1, &format!("\"step\":{step},"));
            dump.pop();
            line.push_str(&dump);
            line.push_str("}\n");
        }
        self.out
            .write_all(line.as_bytes())
            .map_err(|error| io_error(&self.path, &error))
    }

    fn finish(mut self) -> GymnasiumResult<PathBuf> {
        use std::io::Write as _;
        self.out
            .flush()
            .map_err(|error| io_error(&self.path, &error))?;
        Ok(self.path)
    }
}

fn io_error(path: &Path, error: &io::Error) -> GymnasiumError {
    GymnasiumError::ValueError(format!("{}: {error}", path.display()))
}

/// Exact `f32` values as zero-padded hexadecimal bit patterns.
fn bits_json(values: &[f32]) -> String {
    let bits = values
        .iter()
        .map(|value| json_string(&format!("{:08x}", value.to_bits())))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{bits}]")
}

/// A contiguous view of an observation tensor, copying only a non-standard layout.
fn flat(observation: &Observation) -> Cow<'_, [f32]> {
    observation.as_slice().map_or_else(
        || Cow::Owned(observation.iter().copied().collect()),
        Cow::Borrowed,
    )
}

fn lane_width(total: usize, lanes: usize, what: &str) -> GymnasiumResult<usize> {
    if lanes == 0 || !total.is_multiple_of(lanes) {
        return Err(GymnasiumError::ValueError(format!(
            "{what}: {total} elements do not split over {lanes} lanes"
        )));
    }
    Ok(total / lanes)
}

/// One stepping path's result.
#[derive(Debug)]
struct PathReport {
    wall_ms: f64,
    digest: String,
    /// Lane rows that ended an episode, summed over every step.
    episode_ends: u64,
    /// One-based step at which the first lane ended, if any did.
    first_end_step: Option<u64>,
}

/// Build one step's batched action tensor for a vector door.
fn batched_tensor<T: Clone>(
    values: Vec<T>,
    lanes: usize,
    width: usize,
) -> GymnasiumResult<ndarray::Array<T, ndarray::IxDyn>> {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(&[lanes, width]), values)
        .map_err(|error| GymnasiumError::ValueError(format!("batched action shape: {error}")))
}

fn lane_tensor<T: Clone>(values: &[T]) -> GymnasiumResult<ndarray::Array<T, ndarray::IxDyn>> {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(&[values.len()]), values.to_vec())
        .map_err(|error| GymnasiumError::ValueError(format!("lane action shape: {error}")))
}

/// Step a sync vector env through the plan and digest its published rows.
fn run_vector<V>(
    env: &mut V,
    plan: &Plan,
    mut trace: Option<&mut LaneTrace>,
    build: impl Fn(Actions) -> GymnasiumResult<V::BatchedActionTensorLike>,
) -> GymnasiumResult<PathReport>
where
    V: VectorEnv<BatchedTensorLike = Observation, RewardType = f32>,
{
    let started = Instant::now();
    let mut digest = Digest::new();
    let mut episode_ends = 0_u64;
    let mut first_end_step = None;
    let reset = env.reset(VectorResetOptions::new())?;
    let observations = flat(&reset.observations);
    let width = lane_width(observations.len(), plan.lanes, "vector reset observations")?;
    for (index, lane) in observations.chunks_exact(width).enumerate() {
        digest.reset_row(lane);
        if let Some(trace) = trace.as_deref_mut() {
            trace.row(index, lane, None);
        }
    }
    if let Some(trace) = trace.as_deref_mut() {
        trace.end_step(0)?;
    }
    for step in 0..plan.steps {
        let actions = build(plan.actions_for_step(step))?;
        let result = env.step(actions)?;
        let observations = flat(&result.observations);
        let width = lane_width(observations.len(), plan.lanes, "vector step observations")?;
        for (index, lane) in observations.chunks_exact(width).enumerate() {
            let terminated = result.terminations[index];
            let truncated = result.truncations[index];
            digest.step_row(lane, result.rewards[index], terminated, truncated);
            if let Some(trace) = trace.as_deref_mut() {
                trace.row(
                    index,
                    lane,
                    Some((result.rewards[index], terminated, truncated)),
                );
            }
            if terminated || truncated {
                episode_ends += 1;
                first_end_step.get_or_insert(step + 1);
            }
        }
        if let Some(trace) = trace.as_deref_mut() {
            trace.end_step(step + 1)?;
        }
    }
    env.close()?;
    Ok(PathReport {
        wall_ms: started.elapsed().as_secs_f64() * 1e3,
        digest: digest.finish(),
        episode_ends,
        first_end_step,
    })
}

/// Step every lane's scalar env in the vector's order, replaying `NextStep` auto-reset by hand.
fn run_serial<E>(
    envs: &mut [E],
    plan: &Plan,
    build: impl Fn(&Actions, usize) -> GymnasiumResult<E::ActionTensorLike>,
) -> GymnasiumResult<PathReport>
where
    E: Env<TensorLike = Observation, RewardType = f32>,
{
    let started = Instant::now();
    let mut digest = Digest::new();
    let mut episode_ends = 0_u64;
    let mut first_end_step = None;
    let mut pending_reset = vec![false; envs.len()];
    for env in envs.iter_mut() {
        let reset = env.reset()?;
        digest.reset_row(&flat(&reset.observation));
    }
    for step in 0..plan.steps {
        let actions = plan.actions_for_step(step);
        for (lane, env) in envs.iter_mut().enumerate() {
            if pending_reset[lane] {
                let reset = env.reset()?;
                digest.step_row(&flat(&reset.observation), 0.0, false, false);
                pending_reset[lane] = false;
                continue;
            }
            let result = env.step(build(&actions, lane)?)?;
            digest.step_row(
                &flat(&result.observation),
                result.reward,
                result.terminated,
                result.truncated,
            );
            if result.terminated || result.truncated {
                episode_ends += 1;
                first_end_step.get_or_insert(step + 1);
                pending_reset[lane] = true;
            }
        }
    }
    for env in envs.iter_mut() {
        env.close()?;
    }
    Ok(PathReport {
        wall_ms: started.elapsed().as_secs_f64() * 1e3,
        digest: digest.finish(),
        episode_ends,
        first_end_step,
    })
}

/// Step the row's host batch (lane `i` claims worker `i`'s trace) and digest its published rows.
fn run_batch(
    batch: &mut gymnasium_envs::AnyNativeBatchEnv,
    plan: &Plan,
) -> GymnasiumResult<PathReport> {
    let started = Instant::now();
    let mut digest = Digest::new();
    let mut episode_ends = 0_u64;
    let mut first_end_step = None;
    batch.reset()?;
    let width = lane_width(
        batch.observations().len(),
        plan.lanes,
        "batch reset observations",
    )?;
    for lane in batch.observations().chunks_exact(width) {
        digest.reset_row(lane);
    }
    for step in 0..plan.steps {
        match plan.actions_for_step(step) {
            Actions::Discrete(actions) => batch.step_discrete(&actions)?,
            Actions::Continuous(actions) => batch.step_continuous(&actions)?,
        }
        let width = lane_width(
            batch.observations().len(),
            plan.lanes,
            "batch step observations",
        )?;
        for (index, lane) in batch.observations().chunks_exact(width).enumerate() {
            let terminated = batch.terminations()[index];
            let truncated = batch.truncations()[index];
            digest.step_row(lane, batch.rewards()[index], terminated, truncated);
            if terminated || truncated {
                episode_ends += 1;
                first_end_step.get_or_insert(step + 1);
            }
        }
    }
    Ok(PathReport {
        wall_ms: started.elapsed().as_secs_f64() * 1e3,
        digest: digest.finish(),
        episode_ends,
        first_end_step,
    })
}

fn vector_config(plan: &Plan) -> NativeVectorEnvConfig {
    NativeVectorEnvConfig::new(&plan.env_id, plan.lanes).with_seed(plan.seed)
}

fn vector_path(
    catalog: &NativeEnvCatalog,
    plan: &Plan,
    trace: Option<&mut LaneTrace>,
) -> GymnasiumResult<PathReport> {
    let lanes = plan.lanes;
    let width = plan.domain.action_len();
    match plan.kind {
        Kind::Discrete => {
            let mut env = catalog.make_discrete_vector(vector_config(plan))?;
            run_vector(&mut env, plan, trace, |actions| match actions {
                Actions::Discrete(values) => batched_tensor(values, lanes, width),
                Actions::Continuous(_) => Err(wrong_family()),
            })
        }
        Kind::Continuous => {
            let mut env = catalog.make_continuous_vector(vector_config(plan))?;
            run_vector(&mut env, plan, trace, |actions| match actions {
                Actions::Continuous(values) => batched_tensor(values, lanes, width),
                Actions::Discrete(_) => Err(wrong_family()),
            })
        }
    }
}

fn serial_path(catalog: &NativeEnvCatalog, plan: &Plan) -> GymnasiumResult<PathReport> {
    let width = plan.domain.action_len();
    let configs = (0..plan.lanes)
        .map(|lane| Ok(NativeEnvConfig::new(&plan.env_id).with_seed(plan.lane_seed(lane)?)))
        .collect::<GymnasiumResult<Vec<_>>>()?;
    match plan.kind {
        Kind::Discrete => {
            let mut envs = configs
                .into_iter()
                .map(|config| catalog.make_discrete(config))
                .collect::<GymnasiumResult<Vec<_>>>()?;
            run_serial(&mut envs, plan, |actions, lane| match actions {
                Actions::Discrete(values) => lane_tensor(&values[lane * width..(lane + 1) * width]),
                Actions::Continuous(_) => Err(wrong_family()),
            })
        }
        Kind::Continuous => {
            let mut envs = configs
                .into_iter()
                .map(|config| catalog.make_continuous(config))
                .collect::<GymnasiumResult<Vec<_>>>()?;
            run_serial(&mut envs, plan, |actions, lane| match actions {
                Actions::Continuous(values) => {
                    lane_tensor(&values[lane * width..(lane + 1) * width])
                }
                Actions::Discrete(_) => Err(wrong_family()),
            })
        }
    }
}

fn batch_path(catalog: &NativeEnvCatalog, plan: &Plan) -> GymnasiumResult<PathReport> {
    let mut batch = catalog.make_batch(vector_config(plan))?;
    run_batch(&mut batch, plan)
}

fn wrong_family() -> GymnasiumError {
    GymnasiumError::ValueError("action stream does not match the row's action kind".to_string())
}

/// The streamed recorder's report for the memory-bound case.
#[derive(Debug)]
struct RecordReport {
    path: PathBuf,
    bytes: u64,
    wall_ms: f64,
    recorded_steps: u64,
    chunks_written: usize,
    episodes_written: usize,
    peak_buffered_completed_episodes: usize,
    peak_active_episode_transitions: usize,
    peak_active_episode_bytes: usize,
    peak_rss_kib: Option<u64>,
}

#[cfg(feature = "dataset")]
fn record_path(
    catalog: &NativeEnvCatalog,
    plan: &Plan,
    path: &Path,
) -> GymnasiumResult<RecordReport> {
    use gymnasium_core::JsonlTrajectoryWriter;
    use gymnasium_envs::{NativeRolloutChunking, NativeRolloutRecorder, NativeVectorRolloutConfig};

    let recorder = NativeRolloutRecorder::new(catalog);
    let config =
        NativeVectorRolloutConfig::new(&plan.env_id, plan.lanes, plan.steps).with_seed(plan.seed);
    let chunking =
        NativeRolloutChunking::new(NativeRolloutChunking::DEFAULT_COMPLETED_EPISODES_PER_CHUNK)?;
    let started = Instant::now();
    let mut writer = JsonlTrajectoryWriter::create(path)?;
    let report = match plan.kind {
        Kind::Discrete => recorder.record_vector_rollout_to(config, chunking, &mut writer)?,
        Kind::Continuous => recorder.record_continuous_vector_rollout_to_with_observer(
            config,
            chunking,
            &mut writer,
            |_observations, _render_texts| Ok(()),
            |_step| Ok(()),
        )?,
    };
    writer.finish()?;
    let wall_ms = started.elapsed().as_secs_f64() * 1e3;
    let bytes = fs::metadata(path)
        .map_err(|error| GymnasiumError::ValueError(format!("{}: {error}", path.display())))?
        .len();
    Ok(RecordReport {
        path: path.to_path_buf(),
        bytes,
        wall_ms,
        recorded_steps: report.recorded_steps(),
        chunks_written: report.chunks_written(),
        episodes_written: report.episodes_written(),
        peak_buffered_completed_episodes: report.peak_buffered_completed_episodes(),
        peak_active_episode_transitions: report.peak_active_episode_transitions(),
        peak_active_episode_bytes: report.peak_active_episode_bytes(),
        peak_rss_kib: peak_rss_kib(),
    })
}

#[cfg(not(feature = "dataset"))]
fn record_path(
    _catalog: &NativeEnvCatalog,
    _plan: &Plan,
    path: &Path,
) -> GymnasiumResult<RecordReport> {
    Err(GymnasiumError::ValueError(format!(
        "--record {} needs the `dataset` feature: rebuild with `--features dataset`",
        path.display()
    )))
}

/// `VmHWM` from `/proc/self/status` in KiB; `None` where the file or the field is absent.
fn peak_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        let rest = line.strip_prefix("VmHWM:")?;
        rest.trim().strip_suffix("kB")?.trim().parse().ok()
    })
}

#[derive(Debug)]
struct Report {
    plan: Plan,
    max_episode_steps: Option<u64>,
    record: Option<RecordReport>,
    vector: Option<PathReport>,
    serial: Option<PathReport>,
    batch: Option<PathReport>,
    batch_supported: bool,
    lane_digests: Option<PathBuf>,
    peak_rss_kib: Option<u64>,
}

impl Report {
    fn parity(&self, reference: Option<&PathReport>) -> Option<bool> {
        Some(self.vector.as_ref()?.digest == reference?.digest)
    }

    /// Every reference that ran agrees with the vector path.
    fn parity_holds(&self) -> bool {
        self.parity(self.serial.as_ref()) != Some(false)
            && self.parity(self.batch.as_ref()) != Some(false)
    }

    fn to_json(&self) -> String {
        let plan = &self.plan;
        let mut json = String::from("{");
        push_field(&mut json, "env", json_string(&plan.env_id));
        push_field(&mut json, "lanes", plan.lanes.to_string());
        push_field(&mut json, "steps", plan.steps.to_string());
        push_field(&mut json, "seed", plan.seed.to_string());
        push_field(
            &mut json,
            "lane_steps",
            (plan.lanes as u64 * plan.steps).to_string(),
        );
        push_field(&mut json, "action_kind", json_string(plan.kind.name()));
        push_field(
            &mut json,
            "max_episode_steps",
            json_option(self.max_episode_steps),
        );
        push_field(
            &mut json,
            "record",
            self.record
                .as_ref()
                .map_or_else(|| "null".to_string(), record_json),
        );
        push_field(&mut json, "vector", path_json(self.vector.as_ref()));
        push_field(&mut json, "serial", path_json(self.serial.as_ref()));
        push_field(&mut json, "batch", path_json(self.batch.as_ref()));
        push_field(
            &mut json,
            "batch_supported",
            self.batch_supported.to_string(),
        );
        push_field(
            &mut json,
            "parity_serial",
            json_option(self.parity(self.serial.as_ref())),
        );
        push_field(
            &mut json,
            "parity_batch",
            json_option(self.parity(self.batch.as_ref())),
        );
        push_field(
            &mut json,
            "lane_digests",
            self.lane_digests.as_ref().map_or_else(
                || "null".to_string(),
                |path| json_string(&path.display().to_string()),
            ),
        );
        push_field(&mut json, "peak_rss_kib", json_option(self.peak_rss_kib));
        json.pop();
        json.push('}');
        json
    }
}

fn push_field(json: &mut String, key: &str, value: String) {
    json.push_str(&json_string(key));
    json.push(':');
    json.push_str(&value);
    json.push(',');
}

fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => {
                let code = u32::from(ch);
                out.push_str("\\u");
                for shift in [12, 8, 4, 0] {
                    out.push(char::from_digit((code >> shift) & 0xf, 16).unwrap_or('0'));
                }
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn json_option<T: fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "null".to_string(), |value| value.to_string())
}

fn path_json(path: Option<&PathReport>) -> String {
    let Some(path) = path else {
        return "null".to_string();
    };
    let mut json = String::from("{");
    push_field(&mut json, "wall_ms", format!("{:.3}", path.wall_ms));
    push_field(&mut json, "digest", json_string(&path.digest));
    push_field(&mut json, "episode_ends", path.episode_ends.to_string());
    push_field(
        &mut json,
        "first_end_step",
        json_option(path.first_end_step),
    );
    json.pop();
    json.push('}');
    json
}

fn record_json(record: &RecordReport) -> String {
    let mut json = String::from("{");
    push_field(
        &mut json,
        "path",
        json_string(&record.path.display().to_string()),
    );
    push_field(&mut json, "bytes", record.bytes.to_string());
    push_field(&mut json, "wall_ms", format!("{:.3}", record.wall_ms));
    push_field(
        &mut json,
        "recorded_steps",
        record.recorded_steps.to_string(),
    );
    push_field(
        &mut json,
        "chunks_written",
        record.chunks_written.to_string(),
    );
    push_field(
        &mut json,
        "episodes_written",
        record.episodes_written.to_string(),
    );
    push_field(
        &mut json,
        "peak_buffered_completed_episodes",
        record.peak_buffered_completed_episodes.to_string(),
    );
    push_field(
        &mut json,
        "peak_active_episode_transitions",
        record.peak_active_episode_transitions.to_string(),
    );
    push_field(
        &mut json,
        "peak_active_episode_bytes",
        record.peak_active_episode_bytes.to_string(),
    );
    push_field(&mut json, "peak_rss_kib", json_option(record.peak_rss_kib));
    json.pop();
    json.push('}');
    json
}

fn resolve_plan(catalog: &NativeEnvCatalog, args: &Args) -> GymnasiumResult<(Plan, Option<u64>)> {
    let descriptor = catalog.descriptor(&args.env)?;
    let env_id = descriptor.id().to_owned();
    let kind = match descriptor.action_kind() {
        NativeActionKind::Discrete => Kind::Discrete,
        NativeActionKind::Continuous => Kind::Continuous,
        other => {
            return Err(GymnasiumError::ValueError(format!(
                "{env_id}: unsupported action kind {other:?}"
            )));
        }
    };
    let schema = descriptor.action_schema();
    let domain = if let Some(domain) = schema.discrete_domain() {
        Domain::Discrete(domain.n())
    } else {
        let len: usize = schema.shape().iter().product();
        match schema.bounds() {
            Some(NativeBoxBounds::Identical { low, high }) => Domain::Box(vec![(low, high); len]),
            Some(NativeBoxBounds::Independent { bounds }) => Domain::Box(bounds.to_vec()),
            other => {
                return Err(GymnasiumError::ValueError(format!(
                    "{env_id}: unexpected action bounds {other:?}"
                )));
            }
        }
    };
    let max_episode_steps = catalog.spec(&env_id)?.max_episode_steps();
    Ok((
        Plan {
            env_id,
            lanes: args.lanes,
            steps: args.steps,
            seed: args.seed,
            kind,
            domain,
        },
        max_episode_steps,
    ))
}

fn run(args: &Args) -> GymnasiumResult<Report> {
    let catalog = NativeEnvCatalog::new()?;
    let (plan, max_episode_steps) = resolve_plan(&catalog, args)?;
    let batch_supported = catalog.supports_batch(&plan.env_id)?;
    let record = args
        .record
        .as_deref()
        .map(|path| record_path(&catalog, &plan, path))
        .transpose()?;
    let mut trace = args
        .lane_digests
        .as_deref()
        .map(|path| LaneTrace::create(path, args.dump_lane))
        .transpose()?;
    let (vector, serial, batch) = if args.record_only {
        (None, None, None)
    } else {
        let vector = vector_path(&catalog, &plan, trace.as_mut())?;
        let serial = if args.no_serial {
            None
        } else {
            Some(serial_path(&catalog, &plan)?)
        };
        let batch = if args.no_batch || !batch_supported {
            None
        } else {
            Some(batch_path(&catalog, &plan)?)
        };
        (Some(vector), serial, batch)
    };
    let lane_digests = trace.map(LaneTrace::finish).transpose()?;
    Ok(Report {
        plan,
        max_episode_steps,
        record,
        vector,
        serial,
        batch,
        batch_supported,
        lane_digests,
        peak_rss_kib: peak_rss_kib(),
    })
}
