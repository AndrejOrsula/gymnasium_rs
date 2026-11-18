//! Harness-free classic-control throughput benchmark.
//!
//! Every case runs the same work: `GYMNASIUM_BENCH_STEPS` (default 10,000) rounded up to whole
//! rounds of the [`BATCH_LANES`]-lane batch, so a scalar case steps one env `lane_steps` times and
//! the batch case steps `lane_steps / BATCH_LANES` rounds. Actions come from seeded traces built
//! before timing: the scalar and batch CartPole cases consume the same trace (the scalar env in
//! order, the batch round-major), and scalar action tensors are built in bounded chunks outside
//! the timed region. Each case runs `GYMNASIUM_BENCH_SAMPLES` (default 5) samples from a fresh env
//! seeded 0, and every sample must reproduce the first sample's reward sum.
//!
//! Each case prints one JSON line with schema id `gymnasium_rs.bench/1`: `bench`, `case`,
//! `env_id`, `lanes`, `requested_steps`, `lane_steps`, `samples`, `elapsed_ns` (every sample, in
//! run order), `elapsed_ns_min`, `elapsed_ns_median` (the mean of the two middle samples when the
//! count is even), `elapsed_ns_max`, `lane_steps_per_s_median`, `reward_sum`, and `host`. The host
//! record holds `os`, `arch`, `cpu_model`, `logical_cpus`, `allowed_cpus` (this process's affinity
//! list), `cpufreq_governor` (governor name to the allowed CPUs using it), `build_profile`
//! (`release` without debug assertions, else `debug`) and `target_features` (the enabled subset of
//! a fixed compile-time list: an indicator of `-Ctarget-cpu=native` or similar flags, not proof of
//! which flag enabled them). Values
//! read from `/proc` and sysfs are the string `"unknown"` off Linux or when unreadable. Pinning and
//! governor policy belong to the caller.

use std::collections::BTreeMap;
use std::env::VarError;
use std::fmt::Write as _;
use std::time::{Duration, Instant};
use std::{env, fs, hint};

use gymnasium_core::{Env, VectorAutoResetMode};
use gymnasium_envs::{
    CART_POLE_ID, CartPoleConfig, CartPoleEnv, DiscreteAction, MOUNTAIN_CAR_ID, MountainCarConfig,
    MountainCarEnv, NativeEnvCatalog, NativeVectorEnvConfig,
};
use rand::rngs::StdRng;
const SCHEMA: &str = "gymnasium_rs.bench/1";
const DEFAULT_STEPS: usize = 10_000;
const DEFAULT_SAMPLES: usize = 5;
/// Lanes of the host batch case; every case runs a whole number of its rounds in lane-steps.
const BATCH_LANES: usize = 1_024;
/// Scalar action tensors are built this many at a time outside the timed region, which bounds
/// their memory at large step counts.
const SCALAR_CHUNK: usize = 64 * BATCH_LANES;
const TRACE_SEED: u64 = 0;
const ENV_SEED: u64 = 0;

/// Compile-time target features whose presence the host record reports.
const TARGET_FEATURES: [(&str, bool); 8] = [
    ("sse4.2", cfg!(target_feature = "sse4.2")),
    ("avx", cfg!(target_feature = "avx")),
    ("avx2", cfg!(target_feature = "avx2")),
    ("fma", cfg!(target_feature = "fma")),
    ("avx512f", cfg!(target_feature = "avx512f")),
    ("neon", cfg!(target_feature = "neon")),
    ("sve", cfg!(target_feature = "sve")),
    ("sve2", cfg!(target_feature = "sve2")),
];

/// The workload and host record every case shares.
struct Plan {
    requested_steps: usize,
    lane_steps: usize,
    samples: usize,
    host: String,
}

fn main() {
    let requested_steps = env_count("GYMNASIUM_BENCH_STEPS", DEFAULT_STEPS);
    let plan = Plan {
        requested_steps,
        lane_steps: requested_steps
            .div_ceil(BATCH_LANES)
            .checked_mul(BATCH_LANES)
            .unwrap_or_else(|| {
                panic!(
                    "GYMNASIUM_BENCH_STEPS={requested_steps} cannot be rounded up to whole \
                     {BATCH_LANES}-lane rounds"
                )
            }),
        samples: env_count("GYMNASIUM_BENCH_SAMPLES", DEFAULT_SAMPLES),
        host: host_record(),
    };
    let cart_pole_trace = discrete_trace(2, plan.lane_steps);
    let mountain_car_trace = discrete_trace(3, plan.lane_steps);
    let catalog = NativeEnvCatalog::new().unwrap();

    run_case(&plan, "cart_pole", CART_POLE_ID, 1, || {
        let env = CartPoleEnv::new(CartPoleConfig::default().with_seed(ENV_SEED)).unwrap();
        scalar_sample(env, &cart_pole_trace, |action| {
            CartPoleEnv::action(action).unwrap()
        })
    });
    run_case(&plan, "mountain_car", MOUNTAIN_CAR_ID, 1, || {
        let env = MountainCarEnv::new(MountainCarConfig::default().with_seed(ENV_SEED)).unwrap();
        scalar_sample(env, &mountain_car_trace, |action| {
            MountainCarEnv::action(action).unwrap()
        })
    });
    run_case(&plan, "cart_pole_batch", CART_POLE_ID, BATCH_LANES, || {
        batch_sample(&catalog, &cart_pole_trace)
    });
}

/// A positive count from the environment variable `name`, or `default` when it is unset.
fn env_count(name: &str, default: usize) -> usize {
    match env::var(name) {
        Err(VarError::NotPresent) => default,
        Ok(value) => match value.parse() {
            Ok(count) if count > 0 => count,
            _ => panic!("{name} must be a positive integer, got {value:?}"),
        },
        Err(error) => panic!("{name} is not valid Unicode: {error}"),
    }
}

/// A seeded uniform trace of `len` discrete actions in `0..actions`.
fn discrete_trace(actions: usize, len: usize) -> Vec<usize> {
    use rand::{RngExt, SeedableRng};

    let mut rng = StdRng::seed_from_u64(TRACE_SEED);
    (0..len).map(|_| rng.random_range(0..actions)).collect()
}

/// One scalar sample: the whole trace through `env`, resetting on episode end. Only the step
/// loops are timed, including the episode-end resets inside them; env creation, the initial
/// reset and each chunk's action tensors stay outside the timed region.
fn scalar_sample<E>(
    mut env: E,
    trace: &[usize],
    to_action: impl Fn(usize) -> DiscreteAction,
) -> (Duration, f32)
where
    E: Env<ActionTensorLike = DiscreteAction, RewardType = f32>,
{
    env.reset().unwrap();
    let mut elapsed = Duration::ZERO;
    let mut reward_sum = 0.0_f32;
    for chunk in trace.chunks(SCALAR_CHUNK) {
        let actions: Vec<DiscreteAction> = chunk.iter().map(|&action| to_action(action)).collect();
        let started_at = Instant::now();
        for action in actions {
            let step = env.step(action).unwrap();
            reward_sum += step.reward;
            if step.terminated || step.truncated {
                env.reset().unwrap();
            }
        }
        elapsed += started_at.elapsed();
    }
    env.close().unwrap();
    (elapsed, hint::black_box(reward_sum))
}

/// One batch sample: CartPole lanes stepped together through the host batch door, one trace
/// slice of `BATCH_LANES` actions per round.
fn batch_sample(catalog: &NativeEnvCatalog, trace: &[usize]) -> (Duration, f32) {
    let mut batch = catalog
        .make_batch(
            NativeVectorEnvConfig::new(CART_POLE_ID, BATCH_LANES)
                .with_seed(ENV_SEED)
                .with_auto_reset_mode(VectorAutoResetMode::SameStep),
        )
        .unwrap();
    batch.reset().unwrap();

    let (rounds, rest) = trace.as_chunks::<BATCH_LANES>();
    assert!(rest.is_empty(), "the trace holds whole batch rounds");

    let started_at = Instant::now();
    let mut reward_sum = 0.0_f32;
    for actions in rounds {
        batch.step_discrete(actions).unwrap();
        reward_sum += batch.rewards().iter().sum::<f32>();
    }
    (started_at.elapsed(), hint::black_box(reward_sum))
}

/// Run `plan.samples` samples of one case and print its JSON report line.
fn run_case(
    plan: &Plan,
    case: &str,
    env_id: &str,
    lanes: usize,
    mut sample: impl FnMut() -> (Duration, f32),
) {
    let mut elapsed_ns = Vec::with_capacity(plan.samples);
    let mut reward_sum = None;
    for _ in 0..plan.samples {
        let (elapsed, sum) = sample();
        elapsed_ns.push(u64::try_from(elapsed.as_nanos()).expect("elapsed time fits in u64 ns"));
        let first = *reward_sum.get_or_insert(sum);
        assert_eq!(
            first.to_bits(),
            sum.to_bits(),
            "{case}: every sample must repeat the same work"
        );
    }
    let mut sorted = elapsed_ns.clone();
    sorted.sort_unstable();
    let middle = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        u64::midpoint(sorted[middle - 1], sorted[middle])
    } else {
        sorted[middle]
    };
    let rate = plan.lane_steps as f64 / (median.max(1) as f64 / 1e9);
    let samples = elapsed_ns
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "{{\"schema\":{},\"bench\":\"classic_control\",\"case\":{},\"env_id\":{},\"lanes\":{lanes},\
         \"requested_steps\":{},\"lane_steps\":{},\"samples\":{},\"elapsed_ns\":[{samples}],\
         \"elapsed_ns_min\":{},\"elapsed_ns_median\":{median},\"elapsed_ns_max\":{},\
         \"lane_steps_per_s_median\":{rate:.0},\"reward_sum\":{},\"host\":{}}}",
        json_string(SCHEMA),
        json_string(case),
        json_string(env_id),
        plan.requested_steps,
        plan.lane_steps,
        plan.samples,
        sorted[0],
        sorted[sorted.len() - 1],
        json_number(f64::from(reward_sum.unwrap_or_default())),
        plan.host,
    );
}

/// The host record as a JSON object.
fn host_record() -> String {
    let cpuinfo = read_linux("/proc/cpuinfo");
    let cpu_model = cpuinfo.as_deref().and_then(|text| {
        text.lines()
            .find_map(|line| field(line, "model name"))
            .map(str::to_owned)
    });
    let logical_cpus = cpuinfo.as_deref().map(|text| {
        text.lines()
            .filter(|line| field(line, "processor").is_some())
            .count()
    });
    let allowed = read_linux("/proc/self/status").and_then(|text| {
        text.lines()
            .find_map(|line| field(line, "Cpus_allowed_list"))
            .and_then(parse_cpu_list)
    });

    let mut host = String::from("{");
    let _ = write!(
        host,
        "\"os\":{},\"arch\":{},\"cpu_model\":{},\"logical_cpus\":{}",
        json_string(env::consts::OS),
        json_string(env::consts::ARCH),
        json_string(cpu_model.as_deref().unwrap_or("unknown")),
        logical_cpus.map_or_else(|| json_string("unknown"), |count| count.to_string()),
    );
    match &allowed {
        Some(cpus) => {
            let mut governors: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for &cpu in cpus {
                let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor");
                let governor = read_linux(&path).map_or_else(
                    || "unknown".to_owned(),
                    |governor| governor.trim().to_owned(),
                );
                governors.entry(governor).or_default().push(cpu);
            }
            let governors = governors
                .iter()
                .map(|(governor, cpus)| {
                    format!("{}:{}", json_string(governor), json_string(&cpu_list(cpus)))
                })
                .collect::<Vec<_>>()
                .join(",");
            let _ = write!(
                host,
                ",\"allowed_cpus\":{},\"cpufreq_governor\":{{{governors}}}",
                json_string(&cpu_list(cpus)),
            );
        }
        None => host.push_str(",\"allowed_cpus\":\"unknown\",\"cpufreq_governor\":\"unknown\""),
    }
    let features = TARGET_FEATURES
        .iter()
        .filter(|(_, enabled)| *enabled)
        .map(|(name, _)| json_string(name))
        .collect::<Vec<_>>()
        .join(",");
    let _ = write!(
        host,
        ",\"build_profile\":{},\"target_features\":[{features}]}}",
        json_string(if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }),
    );
    host
}

/// The contents of `path` on Linux; `None` elsewhere or when it cannot be read.
fn read_linux(path: &str) -> Option<String> {
    if cfg!(target_os = "linux") {
        fs::read_to_string(path).ok()
    } else {
        None
    }
}

/// The trimmed value of a `key: value` line from `/proc` when the key matches.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let (name, value) = line.split_once(':')?;
    (name.trim() == key).then(|| value.trim())
}

/// Parse a kernel CPU list such as `0-3,8,10-11`.
fn parse_cpu_list(list: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    let parts = list
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty());
    for part in parts {
        match part.split_once('-') {
            Some((first, last)) => {
                let (first, last): (usize, usize) = (first.parse().ok()?, last.parse().ok()?);
                cpus.extend(first..=last);
            }
            None => cpus.push(part.parse().ok()?),
        }
    }
    Some(cpus)
}

/// Format ascending CPU ids as a kernel CPU list such as `0-3,8,10-11`.
fn cpu_list(cpus: &[usize]) -> String {
    let mut list = String::new();
    let mut index = 0;
    while index < cpus.len() {
        let first = cpus[index];
        let mut last = first;
        while index + 1 < cpus.len() && cpus[index + 1] == last + 1 {
            index += 1;
            last = cpus[index];
        }
        if !list.is_empty() {
            list.push(',');
        }
        if first == last {
            let _ = write!(list, "{first}");
        } else {
            let _ = write!(list, "{first}-{last}");
        }
        index += 1;
    }
    list
}

/// A JSON number, or `null` when `value` is not finite.
fn json_number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".to_owned()
    }
}

/// A JSON string literal holding `value`.
fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
