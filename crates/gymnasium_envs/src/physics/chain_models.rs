//! The contact-free planar models, transcribed from their MuJoCo sources into
//! [`super::chain`]'s description. Positions are body-frame plane coordinates in meters; angles
//! are radians.

use super::chain::{Body, Chain, Fluid, Geom, Joint, Plane, Role};

const DEG: f64 = std::f64::consts::PI / 180.0;
/// Gravitational acceleration of every vertical chain, in meters per second squared.
const GRAVITY: f64 = 9.81;

/// A cart (capsule along `x`) on a slider, with a rail drawn from `-1` to `1`.
fn cart(slider: Joint) -> Body {
    Body::new(
        "cart",
        None,
        [0.0, 0.0],
        vec![slider],
        vec![Geom::capsule([-0.1, 0.0], [0.1, 0.0], 0.1)],
    )
}

/// The four walls of a square arena of half-width `half`, drawn only.
fn arena(half: f64) -> Vec<Geom> {
    let wall = |from, to| Geom::capsule(from, to, 0.004).role(Role::Decor);
    vec![
        wall([-half, -half], [half, -half]),
        wall([half, -half], [half, half]),
        wall([half, half], [-half, half]),
        wall([-half, half], [-half, -half]),
    ]
}

fn rail() -> Vec<Geom> {
    vec![Geom::capsule([-1.0, 0.0], [1.0, 0.0], 0.02).role(Role::Decor)]
}

/// Gymnasium `inverted_pendulum.xml`: a cart on a `[-1, 1]` slider (gear 100) and a 0.6 m pole
/// limited to `[-90, 90]` degrees; both joints damped at 1.
pub(crate) fn inverted_pendulum() -> Chain {
    Chain::new(
        "InvertedPendulum",
        Plane::Xz,
        vec![
            cart(
                Joint::slide("slider", [1.0, 0.0])
                    .range(-1.0, 1.0)
                    .damping(1.0)
                    .gear(100.0),
            ),
            Body::new(
                "pole",
                Some(0),
                [0.0, 0.0],
                vec![
                    Joint::hinge("hinge")
                        .range(-90.0 * DEG, 90.0 * DEG)
                        .damping(1.0),
                ],
                vec![Geom::capsule([0.0, 0.0], [0.001, 0.6], 0.049)],
            ),
        ],
        rail(),
        GRAVITY,
        None,
    )
}

/// Gymnasium `inverted_double_pendulum.xml`: a cart on a `[-1, 1]` slider (margin 0.01, gear 500)
/// carrying two 0.6 m poles on unlimited hinges; every joint damped at 0.05. The tip site is
/// [`IDP_TIP`] on the second pole.
pub(crate) fn inverted_double_pendulum() -> Chain {
    let pole = |name, parent, offset, joint| {
        Body::new(
            name,
            Some(parent),
            offset,
            vec![Joint::hinge(joint).damping(0.05)],
            vec![Geom::capsule([0.0, 0.0], [0.0, 0.6], 0.045)],
        )
    };
    Chain::new(
        "InvertedDoublePendulum",
        Plane::Xz,
        vec![
            cart(
                Joint::slide("slider", [1.0, 0.0])
                    .range(-1.0, 1.0)
                    .margin(0.01)
                    .damping(0.05)
                    .gear(500.0),
            ),
            pole("pole", 0, [0.0, 0.0], "hinge"),
            pole("pole2", 1, [0.0, 0.6], "hinge2"),
        ],
        rail(),
        GRAVITY,
        None,
    )
}

/// The double pendulum's tip site, on body 2.
pub(crate) const IDP_TIP: [f64; 2] = [0.0, 0.6];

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

/// DeepMind Control `pendulum.xml`: a 1 kg bob on a 0.5 m pole (0.1 kg) hinged 0.6 m up, hinge
/// damping 0.1, unit torque gear. The pole is upright at `hinge = 0`.
pub(crate) fn dmc_pendulum() -> Chain {
    Chain::new(
        "Pendulum",
        Plane::Xz,
        vec![Body::new(
            "pole",
            None,
            [0.0, 0.6],
            vec![Joint::hinge("hinge").damping(0.1).gear(1.0)],
            vec![
                Geom::capsule([0.0, 0.0], [0.0, 0.5], 0.02).mass(0.1),
                Geom::sphere([0.0, 0.5], 0.05)
                    .mass(1.0)
                    .role(Role::Effector),
            ],
        )],
        vec![Geom::capsule([-0.3, 0.0], [0.3, 0.0], 0.01).role(Role::Decor)],
        GRAVITY,
        None,
    )
}

/// DeepMind Control `acrobot.xml`: two 1 m capsule links (radius 0.049, density 1000) hanging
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
                vec![Geom::capsule([0.0, 0.0], [0.0, 1.0], 0.049)],
            ),
            Body::new(
                "lower_arm",
                Some(0),
                [0.0, 1.0],
                vec![Joint::hinge("elbow").damping(0.05).gear(2.0)],
                vec![Geom::capsule([0.0, 0.0], [0.0, 1.0], 0.049)],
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

/// DeepMind Control `reacher.xml`: a two-link arm in the horizontal plane (0.12 m and 0.1 m
/// capsules of radius 0.01, a 0.01 m fingertip 0.12 m along the hand), hinges damped at 0.01,
/// the wrist limited to `[-160, 160]` degrees, both actuated with gear 0.05. The target is a
/// massless body on two frozen slides, so its position is part of the state.
pub(crate) fn dmc_reacher(target_size: f64) -> Chain {
    Chain::new(
        "Reacher",
        Plane::Xy,
        vec![
            Body::new(
                "arm",
                None,
                [0.0, 0.0],
                vec![Joint::hinge("shoulder").damping(0.01).gear(0.05)],
                vec![Geom::capsule([0.0, 0.0], [0.12, 0.0], 0.01)],
            ),
            Body::new(
                "hand",
                Some(0),
                [0.12, 0.0],
                vec![
                    Joint::hinge("wrist")
                        .range(-160.0 * DEG, 160.0 * DEG)
                        .damping(0.01)
                        .gear(0.05),
                ],
                vec![Geom::capsule([0.0, 0.0], [0.1, 0.0], 0.01)],
            ),
            Body::new(
                "finger",
                Some(1),
                [0.12, 0.0],
                Vec::new(),
                vec![Geom::sphere([0.0, 0.0], REACHER_FINGER_SIZE).role(Role::Effector)],
            ),
            Body::new(
                "target",
                None,
                [0.0, 0.0],
                vec![
                    Joint::slide("target_x", [1.0, 0.0]).frozen(),
                    Joint::slide("target_y", [0.0, 1.0]).frozen(),
                ],
                vec![
                    Geom::sphere([0.0, 0.0], target_size)
                        .mass(0.0)
                        .role(Role::Target),
                ],
            ),
        ],
        arena(0.3),
        0.0,
        None,
    )
}

/// The reacher's fingertip radius.
pub(crate) const REACHER_FINGER_SIZE: f64 = 0.01;
/// The reacher's fingertip body index.
pub(crate) const REACHER_FINGER: usize = 2;

/// DeepMind Control `point_mass.xml`: a 0.3 kg point mass on two slides in the horizontal plane,
/// each limited to `[-0.29, 0.29]`, damped at 1 and driven with gear 0.1 (the easy task's
/// identity tendons). The target, of radius [`POINT_MASS_TARGET_SIZE`], sits at the origin.
pub(crate) fn dmc_point_mass() -> Chain {
    let slide = |name, axis| {
        Joint::slide(name, axis)
            .range(-0.29, 0.29)
            .damping(1.0)
            .gear(0.1)
    };
    Chain::new(
        "PointMass",
        Plane::Xy,
        vec![Body::new(
            "pointmass",
            None,
            [0.0, 0.0],
            vec![slide("root_x", [1.0, 0.0]), slide("root_y", [0.0, 1.0])],
            vec![
                Geom::sphere([0.0, 0.0], 0.01)
                    .mass(0.3)
                    .role(Role::Effector),
            ],
        )],
        {
            let mut scenery = arena(0.3);
            scenery.push(
                Geom::sphere([0.0, 0.0], POINT_MASS_TARGET_SIZE)
                    .mass(0.0)
                    .role(Role::Target),
            );
            scenery
        },
        0.0,
        None,
    )
}

/// The point mass's target radius.
pub(crate) const POINT_MASS_TARGET_SIZE: f64 = 0.015;
