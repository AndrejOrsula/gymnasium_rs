#![cfg(feature = "rapier")]

//! Pinned short-run trace digests for the Rapier physics environments.
//!
//! Each test makes one catalog row's scalar environment for every seed in [`SEEDS`], resets it,
//! and plays [`STEPS`] steps of a fixed SplitMix64 action stream keyed by seed and step, resetting
//! again after an episode ends. Every published f32 observation and reward and both episode-end
//! flags fold into one FNV-1a 64 digest over little-endian bytes, the rule the
//! `vector_rollout_scaling` harness uses.
//!
//! The pinned digests are cross-architecture contracts: this file also runs on aarch64,
//! so a digest that holds on one architecture and fails on the other means platform math
//! reached a trace (see the `physics` module documentation). Reacher seed 2 is included because
//! x86_64 glibc and `libm` place its reset links differently, which this action stream carries
//! into the published trace at step 110.

use gymnasium_core::Env;
use gymnasium_envs::{NativeEnvCatalog, NativeEnvConfig, Observation};

const SEEDS: [u64; 3] = [0, 1, 2];
const STEPS: u64 = 150;
const LANDER_ACTIONS: u64 = 4;

/// FNV-1a 64 over the little-endian bytes of every published number.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xCBF2_9CE4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    fn observation(&mut self, observation: &Observation) {
        for value in observation {
            self.bytes(&value.to_le_bytes());
        }
    }

    fn step(&mut self, observation: &Observation, reward: f32, terminated: bool, truncated: bool) {
        self.observation(observation);
        self.bytes(&reward.to_le_bytes());
        self.bytes(&[u8::from(terminated), u8::from(truncated)]);
    }

    fn finish(&self) -> String {
        format!("{:016x}", self.0)
    }
}

/// SplitMix64 keyed by seed and step.
struct Mix(u64);

impl Mix {
    fn new(seed: u64, step: u64) -> Self {
        Self(seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Exactly representable in `[-1, 1)`: a 24-bit integer over 2^23, minus one.
    fn signed_unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 23) as f32 - 1.0
    }
}

/// Roll every seed's environment and digest its published rows.
fn digest_rollouts<E>(
    mut make: impl FnMut(u64) -> E,
    mut action: impl FnMut(&E, &mut Mix) -> E::ActionTensorLike,
) -> String
where
    E: Env<TensorLike = Observation, RewardType = f32>,
{
    let mut digest = Digest::new();
    for seed in SEEDS {
        let mut env = make(seed);
        digest.observation(&env.reset().expect("reset succeeds").observation);
        for step in 0..STEPS {
            let action = action(&env, &mut Mix::new(seed, step));
            let result = env.step(action).expect("step succeeds");
            digest.step(
                &result.observation,
                result.reward,
                result.terminated,
                result.truncated,
            );
            if result.terminated || result.truncated {
                digest.observation(&env.reset().expect("reset succeeds").observation);
            }
        }
    }
    digest.finish()
}

fn continuous_digest(id: &str) -> String {
    continuous_digest_n(id, 2)
}

/// [`continuous_digest`] for an `n`-element action.
fn continuous_digest_n(id: &str, n: usize) -> String {
    let catalog = NativeEnvCatalog::new().expect("native catalog constructs");
    digest_rollouts(
        |seed| {
            catalog
                .make_continuous(NativeEnvConfig::new(id).with_seed(seed))
                .expect("environment construction succeeds")
        },
        |env, mix| {
            env.continuous_action_values((0..n).map(|_| mix.signed_unit()).collect())
                .expect("continuous action values are valid")
        },
    )
}

#[test]
fn reacher_trace_digest_is_pinned() {
    assert_eq!(continuous_digest("rs/physics/reacher"), "3d2184eefdd47e6e");
}

#[test]
fn lander_trace_digest_is_pinned() {
    let catalog = NativeEnvCatalog::new().expect("native catalog constructs");
    let digest = digest_rollouts(
        |seed| {
            catalog
                .make_discrete(NativeEnvConfig::new("rs/physics/lander").with_seed(seed))
                .expect("environment construction succeeds")
        },
        |env, mix| {
            env.discrete_action((mix.next() % LANDER_ACTIONS) as usize)
                .expect("discrete action is valid")
        },
    );
    assert_eq!(digest, "8aca01ba20bc5f01");
}

#[test]
fn pusher_trace_digest_is_pinned() {
    assert_eq!(continuous_digest("rs/physics/pusher"), "a788d54874d5864a");
}

#[test]
fn half_cheetah_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/half_cheetah", 6),
        "f91f3f07bce209c1"
    );
}

#[test]
fn hopper_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/hopper", 3),
        "6ff8f8496bf3f231"
    );
}

#[test]
fn walker2d_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/walker2d", 6),
        "dda0c4d2597417b1"
    );
}

#[test]
fn cheetah_run_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/cheetah_run", 6),
        "da6ffbc6311f0bf2"
    );
}

#[test]
fn walker_walk_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/walker_walk", 6),
        "d9e3de3152bd1721"
    );
}

#[test]
fn walker_run_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/walker_run", 6),
        "15f589d045f805e9"
    );
}

#[test]
fn finger_spin_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/finger_spin", 2),
        "740c5f8df13955dc"
    );
}

#[test]
fn inverted_pendulum_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/inverted_pendulum", 1),
        "6f61393ff7a01a0a"
    );
}

#[test]
fn inverted_double_pendulum_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/inverted_double_pendulum", 1),
        "a1581a3944da6f76"
    );
}

#[test]
fn swimmer_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/swimmer", 2),
        "6c1c4349c97c12d9"
    );
}

#[test]
fn walker_stand_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/walker_stand", 6),
        "58255c5041846416"
    );
}

#[test]
fn pendulum_swingup_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/pendulum_swingup", 1),
        "93d34d407ca533bc"
    );
}

#[test]
fn acrobot_swingup_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/acrobot_swingup", 1),
        "ff954df04b25f9b1"
    );
}

#[test]
fn acrobot_swingup_sparse_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/acrobot_swingup_sparse", 1),
        "879a977721f89ec1"
    );
}

// Reacher-hard shares reacher-easy's dynamics and observation; under this action stream
// neither fingertip touches its target, so its digest would repeat this one.
#[test]
fn reacher_easy_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/reacher_easy", 2),
        "4d98c7e5f5ab82b0"
    );
}

#[test]
fn point_mass_easy_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/point_mass_easy", 2),
        "4f8c296ca9e95ac5"
    );
}

#[test]
fn swimmer6_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/swimmer_swimmer6", 5),
        "adf156e18f5b2096"
    );
}

#[test]
fn swimmer15_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/swimmer_swimmer15", 14),
        "c98f09f6f3ee969b"
    );
}

#[test]
fn cartpole_two_poles_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/cartpole_two_poles", 1),
        "1118377cfb5b8d74"
    );
}

#[test]
fn cartpole_three_poles_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/cartpole_three_poles", 1),
        "4cb0307a936272ff"
    );
}

#[test]
fn hopper_stand_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/hopper_stand", 4),
        "0d7fcdbc190fd00b"
    );
}

#[test]
fn hopper_hop_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/control_suite/hopper_hop", 4),
        "7ce3235fdcc69702"
    );
}

#[cfg(feature = "rapier3d")]
#[test]
fn ant_trace_digest_is_pinned() {
    assert_eq!(continuous_digest_n("rs/physics/ant", 8), "5e24bbe179a1fad6");
}

#[cfg(feature = "rapier3d")]
#[test]
fn humanoid_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/humanoid", 17),
        "829dc3392db5337c"
    );
}

#[cfg(feature = "rapier3d")]
#[test]
fn humanoid_standup_trace_digest_is_pinned() {
    assert_eq!(
        continuous_digest_n("rs/physics/humanoid_standup", 17),
        "a3c05324bcc2ee9f"
    );
}
