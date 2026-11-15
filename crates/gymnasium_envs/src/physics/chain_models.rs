//! The contact-free planar models, transcribed from their MuJoCo sources into
//! [`super::chain`]'s description. Positions are body-frame plane coordinates in meters; angles
//! are radians.

use super::chain::{Body, Chain, Fluid, Geom, Joint, Plane, Role};
use std::f64::consts as f64_consts;

const DEG: f64 = f64_consts::PI / 180.0;
/// Gravitational acceleration of every vertical chain, in meters per second squared.
const GRAVITY: f64 = 9.81;

/// Gymnasium `swimmer.xml`: three 1 m capsule segments in the horizontal plane, a free planar root
/// (two slides and a rotation) and two actuated hinges (gear 150, `[-100, 100]` degrees); every
/// joint has armature 0.1; the fluid has density 4000 and viscosity 0.1.
pub(crate) fn swimmer() -> Chain {
    let segment = |name, parent, offset, joint| {
        Body::new(
            name,
            Some(parent),
            offset,
            vec![
                Joint::hinge(joint)
                    .range(-100.0 * DEG, 100.0 * DEG)
                    .armature(0.1)
                    .gear(150.0),
            ],
            vec![Geom::capsule([0.0, 0.0], [-1.0, 0.0], 0.1)],
        )
    };
    Chain::new(
        "Swimmer",
        Plane::Xy,
        vec![
            Body::new(
                "torso",
                None,
                [0.0, 0.0],
                vec![
                    Joint::slide("slider1", [1.0, 0.0]).armature(0.1),
                    Joint::slide("slider2", [0.0, 1.0]).armature(0.1),
                    Joint::hinge("free_body_rot").armature(0.1),
                ],
                vec![Geom::capsule([1.5, 0.0], [0.5, 0.0], 0.1)],
            ),
            segment("mid", 0, [0.5, 0.0], "motor1_rot"),
            segment("back", 1, [-1.0, 0.0], "motor2_rot"),
        ],
        Vec::new(),
        0.0,
        Some(Fluid {
            density: 4000.0,
            viscosity: 0.1,
        }),
    )
    .tracking(&[0, 1])
}

/// DeepMind Control `acrobot.xml`: two 1 m, 1 kg capsule links (radii 0.05 and 0.049) hanging
/// from a shoulder 2 m up, hinges damped at 0.05, only the elbow actuated (gear 2). The target
/// site (radius [`ACROBOT_TARGET_RADIUS`]) is 4 m up; the tip is `(0, 1)` on the lower arm.
pub(crate) fn dmc_acrobot() -> Chain {
    Chain::new(
        "Acrobot",
        Plane::Xz,
        vec![
            Body::new(
                "upper_arm",
                None,
                [0.0, 2.0],
                vec![Joint::hinge("shoulder").damping(0.05)],
                vec![Geom::capsule([0.0, 0.0], [0.0, 1.0], 0.05).mass(1.0)],
            ),
            Body::new(
                "lower_arm",
                Some(0),
                [0.0, 1.0],
                vec![Joint::hinge("elbow").damping(0.05).gear(2.0)],
                vec![Geom::capsule([0.0, 0.0], [0.0, 1.0], 0.049).mass(1.0)],
            ),
        ],
        vec![
            Geom::sphere(ACROBOT_TARGET, ACROBOT_TARGET_RADIUS)
                .mass(0.0)
                .role(Role::Target),
        ],
        GRAVITY,
        None,
    )
}

/// The acrobot's target site in the world.
pub(crate) const ACROBOT_TARGET: [f64; 2] = [0.0, 4.0];
/// The acrobot's target radius.
pub(crate) const ACROBOT_TARGET_RADIUS: f64 = 0.2;
/// The acrobot's tip site on the lower arm.
pub(crate) const ACROBOT_TIP: [f64; 2] = [0.0, 1.0];
