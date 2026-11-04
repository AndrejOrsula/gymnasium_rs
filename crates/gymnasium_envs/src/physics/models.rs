//! The planar models, transcribed from their MuJoCo sources into [`super::planar`]'s reference-pose
//! description. Positions are world `(x, z)` in meters at the reference pose; angles are radians.

use super::planar::{Capsule, GRAVITY, Link, Model};

const DEFAULT_DENSITY: f64 = 1000.0;

/// HalfCheetah (Gymnasium `half_cheetah.xml`): a torso with a head and two three-link legs; six
/// actuated hinges about `+y`. The model weighs 14 kg, as the file's `settotalmass` sets.
pub(crate) fn cheetah() -> Model {
    const R: f64 = 0.046;
    const F: f64 = 0.4;
    let joint = |name, parent, hinge, range, gear, stiffness, damping, capsule| {
        Link::hinge(
            name,
            parent,
            hinge,
            1.0,
            range,
            gear,
            (stiffness, damping, 0.1),
            vec![capsule],
        )
    };
    let model = Model {
        links: vec![
            Link::root(
                "torso",
                [0.0, 0.7],
                1.0,
                vec![
                    Capsule::new([-0.5, 0.7], [0.5, 0.7], R, F),
                    Capsule::rotated([0.6, 0.8], 0.87, R, 0.15, F),
                ],
            ),
            joint(
                "bthigh",
                0,
                [-0.5, 0.7],
                (-0.52, 1.05),
                120.0,
                240.0,
                6.0,
                Capsule::rotated([-0.4, 0.57], -3.8, R, 0.145, F),
            ),
            joint(
                "bshin",
                1,
                [-0.34, 0.45],
                (-0.785, 0.785),
                90.0,
                180.0,
                4.5,
                Capsule::rotated([-0.48, 0.38], -2.03, R, 0.15, F),
            ),
            joint(
                "bfoot",
                2,
                [-0.62, 0.31],
                (-0.4, 0.785),
                60.0,
                120.0,
                3.0,
                Capsule::rotated([-0.59, 0.213], -0.27, R, 0.094, F),
            ),
            joint(
                "fthigh",
                0,
                [0.5, 0.7],
                (-1.0, 0.7),
                120.0,
                180.0,
                4.5,
                Capsule::rotated([0.43, 0.58], 0.52, R, 0.133, F),
            ),
            joint(
                "fshin",
                4,
                [0.36, 0.46],
                (-1.2, 0.87),
                60.0,
                120.0,
                3.0,
                Capsule::rotated([0.425, 0.37], -0.6, R, 0.106, F),
            ),
            joint(
                "ffoot",
                5,
                [0.49, 0.28],
                (-0.5, 0.5),
                30.0,
                60.0,
                1.5,
                Capsule::rotated([0.535, 0.21], -0.6, R, 0.07, F),
            ),
        ],
        root_reference: [0.0, 0.0],
        density: DEFAULT_DENSITY,
        gravity: GRAVITY,
        ground_friction: F,
        ground: true,
        fixed_root: false,
        self_collision: false,
    };
    model.with_total_mass(14.0)
}

/// Hopper (Gymnasium `hopper.xml`, global coordinates): torso, thigh, leg and foot in a vertical
/// chain; three actuated hinges about `-y` with gear 200. The root pitch turns about `+y` at the
/// torso center, as `rooty` does, and `rootz` reads the absolute torso height (`ref = 1.25`).
/// The floor's default friction of 1 wins MuJoCo's maximum against the capsules' 0.9.
pub(crate) fn hopper() -> Model {
    let hinge = |name, parent, at: f64, range, capsule| {
        Link::hinge(
            name,
            parent,
            [0.0, at],
            -1.0,
            range,
            200.0,
            (0.0, 1.0, 1.0),
            vec![capsule],
        )
    };
    let deg = std::f64::consts::PI / 180.0;
    Model {
        links: vec![
            Link::root(
                "torso",
                [0.0, 1.25],
                1.0,
                vec![Capsule::new([0.0, 1.45], [0.0, 1.05], 0.05, 0.9)],
            ),
            hinge(
                "thigh",
                0,
                1.05,
                (-150.0 * deg, 0.0),
                Capsule::new([0.0, 1.05], [0.0, 0.6], 0.05, 0.9),
            ),
            hinge(
                "leg",
                1,
                0.6,
                (-150.0 * deg, 0.0),
                Capsule::new([0.0, 0.6], [0.0, 0.1], 0.04, 0.9),
            ),
            hinge(
                "foot",
                2,
                0.1,
                (-45.0 * deg, 45.0 * deg),
                Capsule::new([-0.13, 0.1], [0.26, 0.1], 0.06, 2.0),
            ),
        ],
        root_reference: [0.0, 1.25],
        density: DEFAULT_DENSITY,
        gravity: GRAVITY,
        ground_friction: 1.0,
        ground: true,
        fixed_root: false,
        self_collision: false,
    }
}

/// Walker2d (Gymnasium `walker2d.xml`, global coordinates): torso and two thigh-leg-foot chains;
/// six actuated hinges about `-y` with gear 100. Root conventions match [`hopper`].
pub(crate) fn walker() -> Model {
    let deg = std::f64::consts::PI / 180.0;
    let mut links = vec![Link::root(
        "torso",
        [0.0, 1.25],
        1.0,
        vec![Capsule::new([0.0, 1.45], [0.0, 1.05], 0.05, 0.9)],
    )];
    for (side, foot_friction) in [("right", 0.9), ("left", 1.9)] {
        let base = links.len();
        let names: [&'static str; 3] = if side == "right" {
            ["thigh", "leg", "foot"]
        } else {
            ["thigh_left", "leg_left", "foot_left"]
        };
        links.push(Link::hinge(
            names[0],
            0,
            [0.0, 1.05],
            -1.0,
            (-150.0 * deg, 0.0),
            100.0,
            (0.0, 0.1, 0.01),
            vec![Capsule::new([0.0, 1.05], [0.0, 0.6], 0.05, 0.9)],
        ));
        links.push(Link::hinge(
            names[1],
            base,
            [0.0, 0.6],
            -1.0,
            (-150.0 * deg, 0.0),
            100.0,
            (0.0, 0.1, 0.01),
            vec![Capsule::new([0.0, 0.6], [0.0, 0.1], 0.04, 0.9)],
        ));
        links.push(Link::hinge(
            names[2],
            base + 1,
            [0.0, 0.1],
            -1.0,
            (-45.0 * deg, 45.0 * deg),
            100.0,
            (0.0, 0.1, 0.01),
            vec![Capsule::new([0.0, 0.1], [0.2, 0.1], 0.06, foot_friction)],
        ));
    }
    Model {
        links,
        root_reference: [0.0, 1.25],
        density: DEFAULT_DENSITY,
        gravity: GRAVITY,
        ground_friction: 0.9,
        ground: true,
        fixed_root: false,
        self_collision: false,
    }
}

/// DeepMind Control `walker.xml` (global coordinates): a 0.6 m torso centered 1.3 m up and two
/// thigh-leg-foot chains; six actuated hinges about `-y` (hips gear 100 within `[-20, 100]`
/// degrees, knees 50, ankles 20), damping 0.1 and armature 0.01, every geometry and the floor at
/// friction 0.7. The root pitch turns about `+y` at the torso center and `rootz` is the torso's
/// rise above its reference height. `walker.xml` declares `rootz` before `rootx`; the planar state
/// keeps `[rootx, rootz, rooty]` and the task reorders its velocity observation.
pub(crate) fn dmc_walker() -> Model {
    const F: f64 = 0.7;
    let deg = std::f64::consts::PI / 180.0;
    let mut links = vec![Link::root(
        "torso",
        [0.0, 1.3],
        1.0,
        vec![Capsule::new([0.0, 1.6], [0.0, 1.0], 0.07, F)],
    )];
    for side in ["right", "left"] {
        let base = links.len();
        let names: [&'static str; 3] = if side == "right" {
            ["right_thigh", "right_leg", "right_foot"]
        } else {
            ["left_thigh", "left_leg", "left_foot"]
        };
        links.push(Link::hinge(
            names[0],
            0,
            [0.0, 1.0],
            -1.0,
            (-20.0 * deg, 100.0 * deg),
            100.0,
            (0.0, 0.1, 0.01),
            vec![Capsule::new([0.0, 1.0], [0.0, 0.55], 0.05, F)],
        ));
        links.push(Link::hinge(
            names[1],
            base,
            [0.0, 0.55],
            -1.0,
            (-150.0 * deg, 0.0),
            50.0,
            (0.0, 0.1, 0.01),
            vec![Capsule::new([0.0, 0.55], [0.0, 0.05], 0.04, F)],
        ));
        links.push(Link::hinge(
            names[2],
            base + 1,
            [0.0, 0.05],
            -1.0,
            (-45.0 * deg, 45.0 * deg),
            20.0,
            (0.0, 0.1, 0.01),
            vec![Capsule::new([-0.04, 0.05], [0.16, 0.05], 0.05, F)],
        ));
    }
    Model {
        links,
        root_reference: [0.0, 0.0],
        density: DEFAULT_DENSITY,
        gravity: GRAVITY,
        ground_friction: F,
        ground: true,
        fixed_root: false,
        self_collision: false,
    }
}

/// DeepMind Control `cheetah.xml`: the HalfCheetah morphology with the suite's joint ranges and
/// gears (front thigh 90), every hinge's stiffness, damping and armature 0.1, 14 kg in all
/// (`settotalmass`), the floor's friction of 1 against the capsules' 0.4 and contacts between
/// non-adjacent links. MuJoCo allows the back foot to `-230` degrees; Rapier hinge limits stay
/// within a half turn, so that bound is cut to `-176` degrees.
pub(crate) fn dmc_cheetah() -> Model {
    const R: f64 = 0.046;
    const F: f64 = 0.4;
    let deg = std::f64::consts::PI / 180.0;
    let joint =
        |name, parent, hinge, (low, high): (f64, f64), gear, stiffness, damping, capsule| {
            Link::hinge(
                name,
                parent,
                hinge,
                1.0,
                (low * deg, high * deg),
                gear,
                (stiffness, damping, 0.1),
                vec![capsule],
            )
        };
    let model = Model {
        links: vec![
            Link::root(
                "torso",
                [0.0, 0.7],
                1.0,
                vec![
                    Capsule::new([-0.5, 0.7], [0.5, 0.7], R, F),
                    Capsule::rotated([0.6, 0.8], 50.0 * deg, R, 0.15, F),
                ],
            ),
            joint(
                "bthigh",
                0,
                [-0.5, 0.7],
                (-30.0, 60.0),
                120.0,
                240.0,
                6.0,
                Capsule::rotated([-0.4, 0.57], -218.0 * deg, R, 0.145, F),
            ),
            joint(
                "bshin",
                1,
                [-0.34, 0.45],
                (-50.0, 50.0),
                90.0,
                180.0,
                4.5,
                Capsule::rotated([-0.48, 0.38], -116.0 * deg, R, 0.15, F),
            ),
            joint(
                "bfoot",
                2,
                [-0.62, 0.31],
                (-176.0, 50.0),
                60.0,
                120.0,
                3.0,
                Capsule::rotated([-0.59, 0.213], -15.0 * deg, R, 0.094, F),
            ),
            joint(
                "fthigh",
                0,
                [0.5, 0.7],
                (-57.0, 0.4),
                90.0,
                180.0,
                4.5,
                Capsule::rotated([0.43, 0.58], 30.0 * deg, R, 0.133, F),
            ),
            joint(
                "fshin",
                4,
                [0.36, 0.46],
                (-70.0, 50.0),
                60.0,
                120.0,
                3.0,
                Capsule::rotated([0.425, 0.37], -34.0 * deg, R, 0.106, F),
            ),
            joint(
                "ffoot",
                5,
                [0.49, 0.28],
                (-28.0, 28.0),
                30.0,
                60.0,
                1.5,
                Capsule::rotated([0.535, 0.21], -34.0 * deg, R, 0.07, F),
            ),
        ],
        root_reference: [0.0, 0.0],
        density: DEFAULT_DENSITY,
        gravity: GRAVITY,
        ground_friction: 1.0,
        ground: true,
        fixed_root: false,
        self_collision: true,
    };
    model.with_total_mass(14.0)
}

/// DeepMind Control `hopper.xml` (global coordinates): torso (with a nose), pelvis, thigh, calf
/// and foot in a vertical chain from a torso centered 1 m up; four actuated hinges about `+y`
/// (waist gear 30 within `[-30, 30]` degrees, hip 40 within `[-170, 10]`, knee 30 within `[5,
/// 150]`, ankle 10 within `[-45, 45]`), damping 0.05 and armature 0.2, friction 1 and contacts
/// between non-adjacent links. The toe and heel touch sites, of radius
/// [`DMC_HOPPER_TOUCH_RADIUS`], are [`DMC_HOPPER_TOE`] and [`DMC_HOPPER_HEEL`] on the foot.
pub(crate) fn dmc_hopper() -> Model {
    let deg = std::f64::consts::PI / 180.0;
    let hinge = |name, parent, at: f64, (low, high): (f64, f64), gear, capsule| {
        Link::hinge(
            name,
            parent,
            [0.0, at],
            1.0,
            (low * deg, high * deg),
            gear,
            (0.0, 0.05, 0.2),
            vec![capsule],
        )
    };
    Model {
        links: vec![
            Link::root(
                "torso",
                [0.0, 1.0],
                1.0,
                vec![
                    Capsule::new([0.0, 0.95], [0.0, 1.2], 0.0653, 1.0),
                    Capsule::new([0.08, 1.13], [0.15, 1.14], 0.03, 1.0),
                ],
            ),
            hinge(
                "pelvis",
                0,
                0.95,
                (-30.0, 30.0),
                30.0,
                Capsule::new([0.0, 0.95], [0.0, 0.8], 0.065, 1.0),
            ),
            hinge(
                "thigh",
                1,
                0.75,
                (-170.0, 10.0),
                40.0,
                Capsule::new([0.0, 0.75], [0.0, 0.42], 0.04, 1.0),
            ),
            hinge(
                "calf",
                2,
                0.42,
                (5.0, 150.0),
                30.0,
                Capsule::new([0.0, 0.42], [0.0, 0.1], 0.03, 1.0),
            ),
            hinge(
                "foot",
                3,
                0.1,
                (-45.0, 45.0),
                10.0,
                Capsule::new(DMC_HOPPER_HEEL, DMC_HOPPER_TOE, 0.04, 1.0),
            ),
        ],
        root_reference: [0.0, 0.0],
        density: DEFAULT_DENSITY,
        gravity: GRAVITY,
        ground_friction: 1.0,
        ground: true,
        fixed_root: false,
        self_collision: true,
    }
}

/// The suite hopper's toe touch site on the foot, in reference-world coordinates.
pub(crate) const DMC_HOPPER_TOE: [f64; 2] = [0.17, 0.1];
/// The suite hopper's heel touch site on the foot, in reference-world coordinates.
pub(crate) const DMC_HOPPER_HEEL: [f64; 2] = [-0.08, 0.1];
/// Radius of the suite hopper's touch sites.
pub(crate) const DMC_HOPPER_TOUCH_RADIUS: f64 = 0.05;

/// DeepMind Control `finger.xml`, without gravity (the file disables it): a two-link finger hinged
/// to the world at `(-0.2, 0.4)` and a free spinner hinged at `(0.2, 0.4)`; every hinge turns
/// about `-y`. The proximal hinge's `ref` is `-90` degrees, so at `qpos = 0` the finger points
/// straight at the spinner (`+x`) and hangs at `-pi / 2`; both finger hinges are limited to
/// `[-110, 110]` degrees, damped at 2.5 and driven with gears 30 and 15. The distal capsule only
/// weighs; its fingertip capsule collides. The spinner is two 0.04 m capsules 0.04 m apart,
/// symmetric about its hinge, with dry friction 0.1 and viscous damping `spinner_damping`.
pub(crate) fn finger(spinner_damping: f64) -> Model {
    let deg = std::f64::consts::PI / 180.0;
    Model {
        links: vec![
            Link::hinge(
                "proximal",
                usize::MAX,
                [-0.2, 0.4],
                -1.0,
                (-110.0 * deg, 110.0 * deg),
                30.0,
                (0.0, 2.5, 0.0),
                vec![Capsule::new([-0.2, 0.4], [-0.03, 0.4], 0.03, 1.0)],
            )
            .world_hinged(),
            Link::hinge(
                "distal",
                0,
                [-0.02, 0.4],
                -1.0,
                (-110.0 * deg, 110.0 * deg),
                15.0,
                (0.0, 2.5, 0.0),
                vec![
                    Capsule::new([-0.02, 0.4], [0.14, 0.4], 0.028, 1.0).without_contact(),
                    Capsule::new([0.11, 0.4], [0.141, 0.4], 0.03, 1.0),
                ],
            ),
            Link::hinge(
                "hinge",
                usize::MAX,
                [0.2, 0.4],
                -1.0,
                (-1.0e9, 1.0e9),
                0.0,
                (0.0, spinner_damping, 0.0),
                vec![
                    Capsule::new([0.22, 0.31], [0.22, 0.49], 0.04, 1.0),
                    Capsule::new([0.18, 0.31], [0.18, 0.49], 0.04, 1.0),
                ],
            )
            .world_hinged()
            .unlimited()
            .frictionloss(0.1),
        ],
        root_reference: [0.0, 0.0],
        density: DEFAULT_DENSITY,
        gravity: 0.0,
        ground_friction: 1.0,
        ground: false,
        fixed_root: true,
        self_collision: true,
    }
}
