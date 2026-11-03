//! The planar models, transcribed from their MuJoCo sources into [`super::planar`]'s reference-pose
//! description. Positions are world `(x, z)` in meters at the reference pose; angles are radians.

use super::planar::{Capsule, Link, Model};

const DEFAULT_DENSITY: f64 = 1000.0;

/// HalfCheetah (Gymnasium `half_cheetah.xml`, also DeepMind Control's `cheetah.xml`): a torso
/// with a head and two three-link legs; six actuated hinges about `+y`.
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
    Model {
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
        ground_friction: F,
        ground: true,
        fixed_root: false,
        self_collision: false,
    }
}

/// Hopper (Gymnasium `hopper.xml`, global coordinates): torso, thigh, leg and foot in a vertical
/// chain; three actuated hinges about `-y` with gear 200. The root pivot is the world origin at
/// the reference pose and `rootz` reads the absolute torso offset (`ref = 1.25`).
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
                [0.0, 0.0],
                -1.0,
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
        ground_friction: 0.9,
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
        [0.0, 0.0],
        -1.0,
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
        ground_friction: 0.9,
        ground: true,
        fixed_root: false,
        self_collision: false,
    }
}

/// The Walker2d morphology with its root pivot at the torso center and `rootz` relative to it,
/// as DeepMind Control's `walker.xml` places its root joints, so a randomized root pitch turns the
/// body about its torso instead of about the ground.
pub(crate) fn walker_torso_rooted() -> Model {
    let mut model = walker();
    model.links[0].hinge = [0.0, 1.25];
    model.root_reference = [0.0, 0.0];
    model
}

/// Finger (after DeepMind Control's `finger.xml`): a two-link finger hinged to the world at
/// `(-0.2, 0.4)` and a free-spinning body hinged at `(0.2, 0.4)`. The finger's two hinges are
/// actuated; the spinner is passive with hinge damping. Hinges turn about `-y`; at `qpos = 0`
/// the finger hangs straight down and the spinner's long arm points up.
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
                3.0,
                (0.0, 0.05, 0.0),
                vec![Capsule::new([-0.2, 0.4], [-0.2, 0.23], 0.03, 1.0)],
            )
            .world_hinged(),
            Link::hinge(
                "distal",
                0,
                [-0.2, 0.22],
                -1.0,
                (-110.0 * deg, 110.0 * deg),
                1.5,
                (0.0, 0.05, 0.0),
                vec![
                    Capsule::new([-0.2, 0.22], [-0.2, 0.09], 0.025, 1.0),
                    Capsule::new([-0.2, 0.075], [-0.2, 0.075], 0.0151, 1.0),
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
                    Capsule::new([0.2, 0.4], [0.2, 0.53], 0.03, 1.0),
                    Capsule::new([0.2, 0.4], [0.2, 0.29], 0.03, 1.0),
                ],
            )
            .world_hinged()
            .unlimited(),
        ],
        root_reference: [0.0, 0.0],
        density: DEFAULT_DENSITY,
        ground_friction: 1.0,
        ground: false,
        fixed_root: true,
        self_collision: true,
    }
}
