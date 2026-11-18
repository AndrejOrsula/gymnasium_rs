//! DeepMind Control Suite `finger-spin` on a planar Rapier finger and spinner.
//!
//! A two-link finger hinged to the world must flick a free spinner in a gravity-free plane (see
//! `crate::physics::models::finger`). Reset draws both finger hinges within their ranges and the
//! spinner angle in `[-pi, pi)`, redrawing until no colliding finger capsule overlaps the spinner,
//! as the suite does (where the suite raises after 1,000 failed draws, this layer keeps the last
//! one). The observation is the suite's: `position` (the two finger angles, then the
//! spinner tip relative to its hinge, 4), `velocity` (the two finger rates and the spinner rate,
//! 3) and `touch` (`log1p` of the normal contact force on the fingertip's two faces, 2). The
//! reward is `1` while the spinner turns at `spin_velocity` or faster in the negative sense,
//! else `0`. The task never terminates; 1,000 steps of 0.02 s.

use std::f64::consts as f64_consts;

use gymnasium_core::Info;
use rand::rngs::StdRng;

use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, task_params, task_state,
};
use crate::physics::models;
use crate::physics::planar::{self, Model, PlanarSim};

/// Registration ID of the suite's finger spinning task.
pub const FINGER_SPIN_ID: &str = "rs/control_suite/finger_spin";

/// Distance from the spinner hinge to its tracked tip, along its long arm.
const TIP_RADIUS: f64 = 0.13;
/// Observation bound on each tip coordinate, just beyond [`TIP_RADIUS`].
const TIP_BOUND: f32 = 0.14;
const PROXIMAL: usize = 0;
const DISTAL: usize = 1;
const SPINNER: usize = 2;
const MAX_RESET_DRAWS: usize = 1000;

task_params! {
    /// Finger-spin reward and spinner parameters.
    FingerSpinParams {
        /// Spinner speed (in the negative sense) at or beyond which a step is rewarded.
        spin_velocity: f64 = (F64, 15.0, (1.0, 50.0), (10.0, 20.0), Dynamic, "spinner speed at or beyond which a step is rewarded"),
        /// Viscous damping of the spinner hinge.
        spinner_damping: f64 = (F64, 0.03, (0.0, 1.0), (0.0, 0.1), Static, "viscous damping of the spinner hinge"),
    }
}

task_state! {
    /// Finger generalized coordinates: proximal and distal finger hinges, then the spinner hinge.
    FingerSpinState, 3,
    ["proximal", "distal", "hinge"]
}

/// The finger-spin task marker; see [`FingerSpinEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FingerSpin;

/// DeepMind Control finger-spin: two finger hinges in `[-1, 1]`, 9-value observation, reward in
/// `{0, 1}`.
pub type FingerSpinEnv = LocomotionEnv<FingerSpin>;
/// Construction options for [`FingerSpinEnv`].
pub type FingerSpinConfig = LocomotionConfig<FingerSpin>;

/// The spinner tip relative to its hinge for spinner angle `q` (the tip points up at `q = 0`).
fn tip_offset(q: f64) -> [f64; 2] {
    [-TIP_RADIUS * libm::sin(q), TIP_RADIUS * libm::cos(q)]
}

/// Closest distance between segments `p1 q1` and `p2 q2`.
fn segment_distance(p1: [f64; 2], q1: [f64; 2], p2: [f64; 2], q2: [f64; 2]) -> f64 {
    let point_segment = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        let ab = [b[0] - a[0], b[1] - a[1]];
        let length = ab[0] * ab[0] + ab[1] * ab[1];
        let t = if length > 0.0 {
            (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        libm::hypot(p[0] - a[0] - t * ab[0], p[1] - a[1] - t * ab[1])
    };
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let intersect =
        cross(p1, q1, p2) * cross(p1, q1, q2) < 0.0 && cross(p2, q2, p1) * cross(p2, q2, q1) < 0.0;
    if intersect {
        return 0.0;
    }
    point_segment(p1, p2, q2)
        .min(point_segment(q1, p2, q2))
        .min(point_segment(p2, p1, q1))
        .min(point_segment(q2, p1, q1))
}

/// Whether any colliding finger capsule overlaps a spinner capsule at `qpos`.
fn finger_overlaps_spinner(model: &Model, qpos: &[f64]) -> bool {
    let poses = planar::forward_kinematics(model, qpos, &[0.0; 3]);
    let spinner = &model.links[SPINNER];
    [PROXIMAL, DISTAL].iter().any(|&finger| {
        model.links[finger]
            .capsules
            .iter()
            .filter(|a| a.contact)
            .any(|a| {
                spinner.capsules.iter().any(|b| {
                    let pa = poses[finger].0;
                    let pb = poses[SPINNER].0;
                    segment_distance(
                        pa.apply(a.from),
                        pa.apply(a.to),
                        pb.apply(b.from),
                        pb.apply(b.to),
                    ) < a.radius + b.radius
                })
            })
    })
}

/// `log1p` of the normal force on the fingertip's two faces (`[top, bottom]`), split by the side
/// of the finger the contact normal points from.
fn touch(sim: &PlanarSim) -> [f64; 2] {
    let pose = sim.pose(DISTAL);
    // At angle 0 the distal link points along +x; its top face (the suite's `touchtop` side)
    // faces the rotated +z.
    let lateral = [-libm::sin(pose.angle), libm::cos(pose.angle)];
    let mut faces = [0.0, 0.0];
    for (normal, force) in sim.contact_forces(DISTAL, SPINNER) {
        let side = usize::from(normal[0] * lateral[0] + normal[1] * lateral[1] < 0.0);
        faces[side] += force;
    }
    [libm::log1p(faces[0]), libm::log1p(faces[1])]
}

impl LocomotionTask for FingerSpin {
    type Params = FingerSpinParams;
    type State = FingerSpinState;
    type Mechanism = Model;

    const ID: &'static str = FINGER_SPIN_ID;
    const NAME: &'static str = "FingerSpin";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 10;
    const SUBSTEP_DT: f64 = 0.002;
    // Release-build cloud-host timing, 2026-11-04; not a reference-host record.
    const LANE_STEP_NS: u64 = 73_000;
    const RENDER_SIZE: (usize, usize) = (320, 240);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
    const VIEW: (f64, f64) = (0.05, 0.65);

    fn model(params: &Self::Params) -> Model {
        models::finger(params.spinner_damping)
    }

    fn sample(_params: &Self::Params, model: &Model, rng: &mut StdRng) -> Self::State {
        use rand::RngExt;

        let mut qpos = [0.0; 3];
        for _ in 0..MAX_RESET_DRAWS {
            for (index, link) in model.links.iter().enumerate() {
                qpos[index] = match link.range {
                    Some((low, high)) => rng.random_range(low..high),
                    None => rng.random_range(-f64_consts::PI..f64_consts::PI),
                };
            }
            if !finger_overlaps_spinner(model, &qpos) {
                break;
            }
        }
        FingerSpinState::new(qpos, [0.0; 3])
    }

    fn observation(_params: &Self::Params, model: &Model, sim: &PlanarSim) -> Vec<f64> {
        let qpos = sim.qpos(model);
        let qvel = sim.qvel(model);
        let tip = tip_offset(qpos[SPINNER]);
        let [top, bottom] = touch(sim);
        vec![
            qpos[PROXIMAL],
            qpos[DISTAL],
            tip[0],
            tip[1],
            qvel[PROXIMAL],
            qvel[DISTAL],
            qvel[SPINNER],
            top,
            bottom,
        ]
    }

    fn observation_bounds(_params: &Self::Params, _model: &Model) -> Vec<(f32, f32)> {
        let unbounded = (f32::NEG_INFINITY, f32::INFINITY);
        let tip = (-TIP_BOUND, TIP_BOUND);
        vec![
            unbounded,
            unbounded,
            tip,
            tip,
            unbounded,
            unbounded,
            unbounded,
            (0.0, f32::INFINITY),
            (0.0, f32::INFINITY),
        ]
    }

    fn transition(
        params: &Self::Params,
        model: &Model,
        _before: &Before,
        sim: &PlanarSim,
        _ctrl: &[f64],
    ) -> Transition {
        let hinge_velocity = sim.qvel(model)[SPINNER];
        let mut info = Info::new();
        info.insert("hinge_velocity", hinge_velocity);
        Transition {
            reward: if hinge_velocity <= -params.spin_velocity {
                1.0
            } else {
                0.0
            },
            terminated: false,
            info,
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        _model: &Model,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        if obs.len() != 9 {
            return None;
        }
        let (dx, dz) = (f64::from(obs[2]), f64::from(obs[3]));
        if (libm::hypot(dx, dz) - TIP_RADIUS).abs() > 1.0e-4 {
            return None;
        }
        Some(vec![
            f64::from(obs[0]),
            f64::from(obs[1]),
            libm::atan2(-dx, dz),
        ])
    }
}
