//! Planar articulated bodies on the Rapier 2D solver, described the way MuJoCo's planar
//! locomotion models are: a floating root (`rootx`, `rootz` slides and a `rooty` hinge) and a tree
//! of hinge-jointed links built from capsules.
//!
//! # Conventions
//!
//! A model is written in its *reference pose* (every generalized coordinate at its reference
//! value) in world coordinates `(x, z)`, `x` forward and `z` up, which map to Rapier's `(x, y)`.
//! Each Rapier body's local frame IS that reference-world frame: a body at the reference pose sits
//! at the identity transform, its capsules carry reference-world coordinates, and a revolute
//! joint's two anchors are the same reference point. Forward kinematics is then a chain of
//! rotations about hinge points.
//!
//! Generalized coordinates follow MuJoCo: `qpos = [rootx, rootz, rooty, joints...]` and `qvel`
//! the matching rates. A MuJoCo hinge about `(0, a, 0)` with `a = ±1` turns a body by Rapier
//! angle `-a * q` (MuJoCo's `+y` points into the `x`-`z` plane), and a joint torque `tau` is a
//! Rapier torque of `-a * tau` on the child and its opposite on the parent. `rootx`/`rootz` are
//! the slide coordinates of the `rooty` pivot point, so their rates are that point's velocity.
//!
//! Joints are Rapier impulse joints stepped at a small fixed substep, as for the other Rapier
//! rows. MuJoCo joint stiffness, damping, dry friction (`frictionloss`, regularized near zero
//! rate) and actuator gear are applied as torques; MuJoCo's joint armature is approximated by
//! extra rotational inertia on the child link. Links collide with the ground and, in models with
//! self-collision, with each other (never with the link they are jointed to); a capsule without
//! contact only weighs. Gravity is the model's own (zero where the source disables it).
//!
//! Trace-path math calls `libm` (see the module docs of [`super`]).

use rapier2d_f64::math::Vector;
use rapier2d_f64::prelude::{
    CoefficientCombineRule, ColliderBuilder, ColliderHandle, Group, IntegrationParameters,
    InteractionGroups, InteractionTestMode, MassProperties, RevoluteJointBuilder, RigidBodyBuilder,
    RigidBodyHandle,
};

use super::world::PhysicsWorld;

/// A capsule between two reference-world points (a sphere when they coincide).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Capsule {
    pub(crate) from: [f64; 2],
    pub(crate) to: [f64; 2],
    pub(crate) radius: f64,
    pub(crate) friction: f64,
    /// Whether the capsule collides (MuJoCo `contype="0" conaffinity="0"` geoms only weigh).
    pub(crate) contact: bool,
}

impl Capsule {
    pub(crate) const fn new(from: [f64; 2], to: [f64; 2], radius: f64, friction: f64) -> Self {
        Self {
            from,
            to,
            radius,
            friction,
            contact: true,
        }
    }

    /// The capsule weighs but never collides.
    pub(crate) const fn without_contact(mut self) -> Self {
        self.contact = false;
        self
    }

    /// A capsule of MuJoCo `size = [radius, half_length]` centered at `center` whose axis is
    /// MuJoCo's `z` axis turned by `axisangle = (0, 1, 0, angle)`.
    pub(crate) fn rotated(
        center: [f64; 2],
        angle: f64,
        radius: f64,
        half_length: f64,
        friction: f64,
    ) -> Self {
        // Turning (0, 0, 1) about +y by `angle` gives (sin angle, cos angle) in (x, z).
        let (sin, cos) = (libm::sin(angle), libm::cos(angle));
        Self::new(
            [center[0] - half_length * sin, center[1] - half_length * cos],
            [center[0] + half_length * sin, center[1] + half_length * cos],
            radius,
            friction,
        )
    }

    fn center(&self) -> [f64; 2] {
        [
            f64::midpoint(self.from[0], self.to[0]),
            f64::midpoint(self.from[1], self.to[1]),
        ]
    }

    /// Mass of the solid 3D capsule at `density`, so masses match MuJoCo's volume-based defaults.
    pub(crate) fn mass(&self, density: f64) -> f64 {
        let length = libm::hypot(self.to[0] - self.from[0], self.to[1] - self.from[1]);
        let r = self.radius;
        density * std::f64::consts::PI * r * r * (length + 4.0 / 3.0 * r)
    }
}

/// One rigid link: the root (no parent) or a hinge-jointed child.
#[derive(Clone, Debug)]
pub(crate) struct Link {
    pub(crate) name: &'static str,
    /// Parent link index, `None` only for the root at index 0.
    pub(crate) parent: Option<usize>,
    /// Reference-world hinge point; for the root, the `rooty` pivot.
    pub(crate) hinge: [f64; 2],
    /// The `y` component (`±1`) of the MuJoCo hinge axis.
    pub(crate) axis: f64,
    /// MuJoCo-convention joint limits, in radians.
    pub(crate) range: Option<(f64, f64)>,
    /// Actuator gear, or zero for an unactuated joint.
    pub(crate) gear: f64,
    pub(crate) stiffness: f64,
    pub(crate) damping: f64,
    pub(crate) armature: f64,
    /// MuJoCo's joint `frictionloss`: the largest dry-friction torque, in newton meters.
    pub(crate) frictionloss: f64,
    pub(crate) capsules: Vec<Capsule>,
}

impl Link {
    pub(crate) fn root(
        name: &'static str,
        pivot: [f64; 2],
        axis: f64,
        capsules: Vec<Capsule>,
    ) -> Self {
        Self {
            name,
            parent: None,
            hinge: pivot,
            axis,
            range: None,
            gear: 0.0,
            stiffness: 0.0,
            damping: 0.0,
            armature: 0.0,
            frictionloss: 0.0,
            capsules,
        }
    }

    /// Hinge this link to the world instead of a parent (fixed-base models only).
    pub(crate) fn world_hinged(mut self) -> Self {
        self.parent = None;
        self
    }

    /// Drop the joint limits (a continuous hinge).
    pub(crate) fn unlimited(mut self) -> Self {
        self.range = None;
        self
    }

    /// Add MuJoCo's dry joint friction of at most `torque`.
    pub(crate) fn frictionloss(mut self, torque: f64) -> Self {
        self.frictionloss = torque;
        self
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per MuJoCo joint attribute, as the model files spell them"
    )]
    pub(crate) fn hinge(
        name: &'static str,
        parent: usize,
        hinge: [f64; 2],
        axis: f64,
        range: (f64, f64),
        gear: f64,
        (stiffness, damping, armature): (f64, f64, f64),
        capsules: Vec<Capsule>,
    ) -> Self {
        Self {
            name,
            parent: Some(parent),
            hinge,
            axis,
            range: Some(range),
            gear,
            stiffness,
            damping,
            armature,
            frictionloss: 0.0,
            capsules,
        }
    }
}

/// A planar model: links in topological order (parents before children) and the world settings
/// its MuJoCo source fixes.
#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) links: Vec<Link>,
    /// `qpos[0..2]` (`rootx`, `rootz`) at the reference pose.
    pub(crate) root_reference: [f64; 2],
    pub(crate) density: f64,
    /// Gravitational acceleration along `-z`, zero when the source disables gravity.
    pub(crate) gravity: f64,
    pub(crate) ground_friction: f64,
    /// Whether the model stands on a ground plane at `z = 0`.
    pub(crate) ground: bool,
    /// Whether the root is welded to the world (a fixed-base model such as Finger).
    pub(crate) fixed_root: bool,
    /// Whether links collide with each other (jointed pairs never do).
    pub(crate) self_collision: bool,
}

impl Model {
    /// Number of generalized coordinates (and of rates): three root coordinates per floating root,
    /// none for a fixed one, plus one per hinge.
    pub(crate) fn nq(&self) -> usize {
        if self.fixed_root {
            self.links.len()
        } else {
            self.links.len() + 2
        }
    }

    /// The `qpos` index of link `index`'s hinge, or `None` for a floating root (whose three
    /// coordinates are `qpos[0..3]`).
    pub(crate) fn coordinate(&self, index: usize) -> Option<usize> {
        match (self.fixed_root, index) {
            (true, _) => Some(index),
            (false, 0) => None,
            (false, _) => Some(index + 2),
        }
    }

    /// Link indices of the actuated joints, in actuator order.
    pub(crate) fn actuated(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.links.len()).filter(|&index| self.links[index].gear != 0.0)
    }

    pub(crate) fn nu(&self) -> usize {
        self.actuated().count()
    }

    /// Set the density so the model weighs `total` kilograms, as MuJoCo's
    /// `<compiler settotalmass>` rescales a uniformly dense model.
    pub(crate) fn with_total_mass(mut self, total: f64) -> Self {
        let volume: f64 = self
            .links
            .iter()
            .flat_map(|link| &link.capsules)
            .map(|capsule| capsule.mass(1.0))
            .sum();
        self.density = total / volume;
        self
    }

    fn local_center_of_mass(&self, link: &Link) -> ([f64; 2], f64) {
        let mut mass = 0.0;
        let mut center = [0.0, 0.0];
        for capsule in &link.capsules {
            let m = capsule.mass(self.density);
            let c = capsule.center();
            mass += m;
            center[0] += m * c[0];
            center[1] += m * c[1];
        }
        if mass > 0.0 {
            center = [center[0] / mass, center[1] / mass];
        }
        (center, mass)
    }
}

/// One body's world pose: Rapier angle and the translation mapping reference-world points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose2 {
    pub(crate) angle: f64,
    pub(crate) translation: [f64; 2],
}

impl Pose2 {
    pub(crate) fn apply(&self, point: [f64; 2]) -> [f64; 2] {
        let (sin, cos) = (libm::sin(self.angle), libm::cos(self.angle));
        [
            cos * point[0] - sin * point[1] + self.translation[0],
            sin * point[0] + cos * point[1] + self.translation[1],
        ]
    }
}

/// World poses and twists of every link for generalized coordinates `qpos`, `qvel`: each entry is
/// the link's pose, the velocity of its frame origin (the image of the reference-world origin)
/// and its angular velocity.
pub(crate) fn forward_kinematics(
    model: &Model,
    qpos: &[f64],
    qvel: &[f64],
) -> Vec<(Pose2, [f64; 2], f64)> {
    let world = (
        Pose2 {
            angle: 0.0,
            translation: [0.0, 0.0],
        },
        [0.0, 0.0],
        0.0,
    );
    let mut out: Vec<(Pose2, [f64; 2], f64)> = Vec::with_capacity(model.links.len());
    for (index, link) in model.links.iter().enumerate() {
        let h = link.hinge;
        let entry = match model.coordinate(index) {
            None => {
                // The floating root: slides move the pivot, `rooty` turns about it.
                let angle = -link.axis * qpos[2];
                let omega = -link.axis * qvel[2];
                let pivot_now = [
                    h[0] + qpos[0] - model.root_reference[0],
                    h[1] + qpos[1] - model.root_reference[1],
                ];
                let turned = rotate(angle, h);
                let pose = Pose2 {
                    angle,
                    translation: [pivot_now[0] - turned[0], pivot_now[1] - turned[1]],
                };
                let origin_velocity =
                    rigid_velocity([qvel[0], qvel[1]], omega, pivot_now, pose.translation);
                (pose, origin_velocity, omega)
            }
            Some(coordinate) => {
                let (parent_pose, parent_origin_velocity, parent_omega) =
                    link.parent.map_or(world, |parent| out[parent]);
                let psi = -link.axis * qpos[coordinate];
                let psi_dot = -link.axis * qvel[coordinate];
                let turned = rotate(psi, h);
                let offset = rotate(parent_pose.angle, [h[0] - turned[0], h[1] - turned[1]]);
                let pose = Pose2 {
                    angle: parent_pose.angle + psi,
                    translation: [
                        parent_pose.translation[0] + offset[0],
                        parent_pose.translation[1] + offset[1],
                    ],
                };
                let hinge_now = parent_pose.apply(h);
                let hinge_velocity = rigid_velocity(
                    parent_origin_velocity,
                    parent_omega,
                    parent_pose.translation,
                    hinge_now,
                );
                let omega = parent_omega + psi_dot;
                let origin_velocity =
                    rigid_velocity(hinge_velocity, omega, hinge_now, pose.translation);
                (pose, origin_velocity, omega)
            }
        };
        out.push(entry);
    }
    out
}

/// The lowest capsule surface point of `model` at `qpos`, in world meters.
pub(crate) fn lowest_point_at(model: &Model, qpos: &[f64]) -> f64 {
    let zeros = vec![0.0; qpos.len()];
    let mut lowest = f64::INFINITY;
    for (link, (pose, _, _)) in model
        .links
        .iter()
        .zip(forward_kinematics(model, qpos, &zeros))
    {
        for capsule in &link.capsules {
            for end in [capsule.from, capsule.to] {
                lowest = lowest.min(pose.apply(end)[1] - capsule.radius);
            }
        }
    }
    lowest
}

/// `point` turned by `angle` about the origin.
fn rotate(angle: f64, point: [f64; 2]) -> [f64; 2] {
    Pose2 {
        angle,
        translation: [0.0, 0.0],
    }
    .apply(point)
}

/// Velocity of `point` on a body whose point `base` moves at `base_velocity`, turning at `omega`.
fn rigid_velocity(
    base_velocity: [f64; 2],
    omega: f64,
    base: [f64; 2],
    point: [f64; 2],
) -> [f64; 2] {
    [
        base_velocity[0] - omega * (point[1] - base[1]),
        base_velocity[1] + omega * (point[0] - base[0]),
    ]
}

const GROUND_HALF_WIDTH: f64 = 1.0e4;
const GROUND_HALF_DEPTH: f64 = 1.0;
const ROBOT_GROUP: Group = Group::GROUP_1;
const GROUND_GROUP: Group = Group::GROUP_2;

/// A live planar model in its own Rapier world.
#[derive(Debug)]
pub struct PlanarSim {
    world: PhysicsWorld,
    pub(crate) bodies: Vec<RigidBodyHandle>,
    pub(crate) colliders: Vec<Vec<ColliderHandle>>,
    ground: Option<ColliderHandle>,
    /// Continuous `rooty` (Rapier wraps body angles).
    rooty: f64,
    local_coms: Vec<[f64; 2]>,
    substep_dt: f64,
}

impl PlanarSim {
    /// Build `model` at `qpos`, `qvel` with fixed substep `substep_dt`.
    pub(crate) fn new(
        model: &Model,
        qpos: &[f64],
        qvel: &[f64],
        gravity: f64,
        substep_dt: f64,
    ) -> Self {
        let parameters = IntegrationParameters {
            dt: substep_dt,
            num_solver_iterations: 8,
            ..IntegrationParameters::default()
        };
        let mut world =
            PhysicsWorld::with_integration_parameters(Vector::new(0.0, -gravity), parameters);
        let ground = model.ground.then(|| {
            // A slab whose top face is the plane `z = 0`, far wider than any episode travels.
            let body = world.bodies.insert(
                RigidBodyBuilder::fixed().translation(Vector::new(0.0, -GROUND_HALF_DEPTH)),
            );
            world.colliders.insert_with_parent(
                ColliderBuilder::cuboid(GROUND_HALF_WIDTH, GROUND_HALF_DEPTH)
                    .friction(model.ground_friction)
                    .friction_combine_rule(CoefficientCombineRule::Max)
                    .collision_groups(InteractionGroups::new(
                        GROUND_GROUP,
                        ROBOT_GROUP,
                        InteractionTestMode::And,
                    )),
                body,
                &mut world.bodies,
            )
        });
        let anchor = model
            .fixed_root
            .then(|| world.bodies.insert(RigidBodyBuilder::fixed()));
        let kinematics = forward_kinematics(model, qpos, qvel);
        let mut bodies = Vec::with_capacity(model.links.len());
        let mut colliders = Vec::with_capacity(model.links.len());
        let mut local_coms = Vec::with_capacity(model.links.len());
        for (link, (pose, origin_velocity, omega)) in model.links.iter().zip(&kinematics) {
            let (local_com, _) = model.local_center_of_mass(link);
            let com = pose.apply(local_com);
            let linvel = [
                origin_velocity[0] - omega * (com[1] - pose.translation[1]),
                origin_velocity[1] + omega * (com[0] - pose.translation[0]),
            ];
            let mut builder = RigidBodyBuilder::dynamic()
                .translation(Vector::new(pose.translation[0], pose.translation[1]))
                .rotation(pose.angle)
                .linvel(Vector::new(linvel[0], linvel[1]))
                .angvel(*omega)
                .can_sleep(false);
            if link.armature > 0.0 {
                builder = builder.additional_mass_properties(MassProperties::new(
                    Vector::new(local_com[0], local_com[1]),
                    0.0,
                    link.armature,
                ));
            }
            let body = world.bodies.insert(builder);
            let mut handles = Vec::with_capacity(link.capsules.len());
            for capsule in &link.capsules {
                let shape = if capsule.from == capsule.to {
                    ColliderBuilder::ball(capsule.radius)
                        .translation(Vector::new(capsule.from[0], capsule.from[1]))
                } else {
                    ColliderBuilder::capsule_from_endpoints(
                        Vector::new(capsule.from[0], capsule.from[1]),
                        Vector::new(capsule.to[0], capsule.to[1]),
                        capsule.radius,
                    )
                };
                handles.push(
                    world.colliders.insert_with_parent(
                        shape
                            .mass(capsule.mass(model.density))
                            .friction(capsule.friction)
                            .friction_combine_rule(CoefficientCombineRule::Max)
                            .collision_groups(InteractionGroups::new(
                                ROBOT_GROUP,
                                match (capsule.contact, model.self_collision) {
                                    (false, _) => Group::NONE,
                                    (true, true) => GROUND_GROUP | ROBOT_GROUP,
                                    (true, false) => GROUND_GROUP,
                                },
                                InteractionTestMode::And,
                            )),
                        body,
                        &mut world.bodies,
                    ),
                );
            }
            colliders.push(handles);
            bodies.push(body);
            local_coms.push(local_com);
        }
        for (index, link) in model.links.iter().enumerate() {
            let parent = match (link.parent, anchor) {
                (Some(parent), _) => bodies[parent],
                (None, Some(anchor)) => anchor,
                (None, None) => continue,
            };
            let mut joint = RevoluteJointBuilder::new()
                .contacts_enabled(false)
                .local_anchor1(Vector::new(link.hinge[0], link.hinge[1]))
                .local_anchor2(Vector::new(link.hinge[0], link.hinge[1]));
            if let Some((low, high)) = link.range {
                // Rapier's relative angle is `-axis * q`.
                let (a, b) = (-link.axis * low, -link.axis * high);
                joint = joint.limits([a.min(b), a.max(b)]);
            }
            world
                .impulse_joints
                .insert(parent, bodies[index], joint, true);
        }
        Self {
            world,
            bodies,
            colliders,
            ground,
            rooty: if model.fixed_root { 0.0 } else { qpos[2] },
            local_coms,
            substep_dt,
        }
    }

    /// The world pose of link `index`.
    pub(crate) fn pose(&self, index: usize) -> Pose2 {
        let body = &self.world.bodies[self.bodies[index]];
        Pose2 {
            angle: body.rotation().angle(),
            translation: [body.translation().x, body.translation().y],
        }
    }

    /// World center of mass, its velocity and the angular velocity of link `index`.
    pub(crate) fn link_motion(&self, index: usize) -> ([f64; 2], [f64; 2], f64) {
        let body = &self.world.bodies[self.bodies[index]];
        let com = self.pose(index).apply(self.local_coms[index]);
        (com, [body.linvel().x, body.linvel().y], body.angvel())
    }

    /// Velocity of the world point `point` rigidly attached to link `index`.
    pub(crate) fn point_velocity(&self, index: usize, point: [f64; 2]) -> [f64; 2] {
        let (com, v, omega) = self.link_motion(index);
        [
            v[0] - omega * (point[1] - com[1]),
            v[1] + omega * (point[0] - com[0]),
        ]
    }

    /// Mass-weighted center of mass and its velocity over every link (MuJoCo's subtree COM of the
    /// root).
    pub(crate) fn center_of_mass(&self, model: &Model) -> ([f64; 2], [f64; 2]) {
        let mut mass = 0.0;
        let (mut c, mut v) = ([0.0, 0.0], [0.0, 0.0]);
        for (index, link) in model.links.iter().enumerate() {
            let (_, m) = model.local_center_of_mass(link);
            let (com, velocity, _) = self.link_motion(index);
            mass += m;
            for axis in 0..2 {
                c[axis] += m * com[axis];
                v[axis] += m * velocity[axis];
            }
        }
        ([c[0] / mass, c[1] / mass], [v[0] / mass, v[1] / mass])
    }

    /// Generalized coordinates in MuJoCo convention; `rooty` is continuous across steps.
    pub(crate) fn qpos(&self, model: &Model) -> Vec<f64> {
        let mut qpos = Vec::with_capacity(model.nq());
        if model.coordinate(0).is_none() {
            let root = &model.links[0];
            let pivot = self.pose(0).apply(root.hinge);
            qpos.extend([
                pivot[0] - root.hinge[0] + model.root_reference[0],
                pivot[1] - root.hinge[1] + model.root_reference[1],
                self.rooty,
            ]);
        }
        for (index, link) in model.links.iter().enumerate() {
            if model.coordinate(index).is_none() {
                continue;
            }
            let parent_angle = link.parent.map_or(0.0, |parent| self.pose(parent).angle);
            qpos.push(-link.axis * wrap(self.pose(index).angle - parent_angle));
        }
        qpos
    }

    /// Generalized rates in MuJoCo convention.
    pub(crate) fn qvel(&self, model: &Model) -> Vec<f64> {
        let mut qvel = Vec::with_capacity(model.nq());
        if model.coordinate(0).is_none() {
            let root = &model.links[0];
            let pivot = self.pose(0).apply(root.hinge);
            let velocity = self.point_velocity(0, pivot);
            let (_, _, omega) = self.link_motion(0);
            qvel.extend([velocity[0], velocity[1], -root.axis * omega]);
        }
        for (index, link) in model.links.iter().enumerate() {
            if model.coordinate(index).is_none() {
                continue;
            }
            let parent_omega = link.parent.map_or(0.0, |parent| self.link_motion(parent).2);
            qvel.push(-link.axis * (self.link_motion(index).2 - parent_omega));
        }
        qvel
    }

    /// Advance `substeps` fixed substeps with actuator controls `ctrl` (clipped by the caller),
    /// one per actuated joint in [`Model::actuated`] order, plus each joint's passive stiffness
    /// and damping.
    pub(crate) fn step(&mut self, model: &Model, ctrl: &[f64], substeps: usize) {
        let mut gear_torque = vec![0.0; model.links.len()];
        for (actuator, link) in model.actuated().enumerate() {
            gear_torque[link] = model.links[link].gear * ctrl[actuator];
        }
        for _ in 0..substeps {
            let qpos = self.qpos(model);
            let qvel = self.qvel(model);
            for handle in &self.bodies {
                self.world.bodies[*handle].reset_torques(false);
            }
            for (index, link) in model.links.iter().enumerate() {
                let Some(coordinate) = model.coordinate(index) else {
                    continue;
                };
                let rate = qvel[coordinate];
                // Dry friction regularized over `FRICTIONLOSS_RATE` so it never chatters.
                let dry = link.frictionloss * rate / rate.abs().max(FRICTIONLOSS_RATE);
                let tau = gear_torque[index]
                    - link.stiffness * qpos[coordinate]
                    - link.damping * rate
                    - dry;
                let torque = -link.axis * tau;
                self.world.bodies[self.bodies[index]].add_torque(torque, true);
                if let Some(parent) = link.parent {
                    self.world.bodies[self.bodies[parent]].add_torque(-torque, true);
                }
            }
            let before = self.pose(0).angle;
            self.world.step();
            if model.coordinate(0).is_none() {
                let root = &model.links[0];
                self.rooty += -root.axis * wrap(self.pose(0).angle - before);
            }
        }
        for handle in &self.bodies {
            self.world.bodies[*handle].reset_torques(false);
        }
    }

    /// Whether any collider of link `index` touches the ground.
    pub(crate) fn touches_ground(&self, index: usize) -> bool {
        let Some(ground) = self.ground else {
            return false;
        };
        self.colliders[index].iter().any(|collider| {
            self.world
                .narrow_phase
                .contact_pair(ground, *collider)
                .is_some_and(rapier2d_f64::geometry::ContactPair::has_any_active_contact)
        })
    }

    /// Ground contacts of link `index`: each contact point on the link, in world coordinates, and
    /// the normal force it carried over the last substep, in newtons.
    pub(crate) fn ground_contacts(&self, index: usize) -> Vec<([f64; 2], f64)> {
        let Some(ground) = self.ground else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for collider in &self.colliders[index] {
            let Some(pair) = self.world.narrow_phase.contact_pair(ground, *collider) else {
                continue;
            };
            let first = pair.collider1 == *collider;
            let pose = self.world.colliders[*collider].position();
            for manifold in pair.manifolds() {
                for point in &manifold.points {
                    if point.data.impulse <= 0.0 {
                        continue;
                    }
                    let local = if first {
                        point.local_p1
                    } else {
                        point.local_p2
                    };
                    let world = pose.transform_point(local);
                    out.push(([world.x, world.y], point.data.impulse / self.substep_dt));
                }
            }
        }
        out
    }

    /// Contacts between links `a` and `b`: each manifold's world normal (pointing from `a` toward
    /// `b`) and the normal force it carried over the last substep, in newtons.
    pub(crate) fn contact_forces(&self, a: usize, b: usize) -> Vec<([f64; 2], f64)> {
        let mut out = Vec::new();
        for collider_a in &self.colliders[a] {
            for collider_b in &self.colliders[b] {
                let Some(pair) = self
                    .world
                    .narrow_phase
                    .contact_pair(*collider_a, *collider_b)
                else {
                    continue;
                };
                let sign = if pair.collider1 == *collider_a {
                    1.0
                } else {
                    -1.0
                };
                for manifold in pair.manifolds() {
                    let impulse: f64 = manifold.points.iter().map(|point| point.data.impulse).sum();
                    if impulse > 0.0 {
                        let normal = manifold.data.normal;
                        out.push((
                            [sign * normal.x, sign * normal.y],
                            impulse / self.substep_dt,
                        ));
                    }
                }
            }
        }
        out
    }
}

/// Wrap an angle into `[-pi, pi)`.
pub(crate) fn wrap(angle: f64) -> f64 {
    use std::f64::consts::PI;

    (angle + PI).rem_euclid(2.0 * PI) - PI
}

impl super::locomotion::Mechanism for Model {
    type Sim = PlanarSim;

    fn nq(&self) -> usize {
        Self::nq(self)
    }

    fn nv(&self) -> usize {
        Self::nq(self)
    }

    fn nu(&self) -> usize {
        Self::nu(self)
    }

    fn ranges(&self) -> Vec<(usize, (f64, f64))> {
        self.links
            .iter()
            .enumerate()
            .filter_map(|(index, link)| Some((self.coordinate(index)?, link.range?)))
            .collect()
    }

    fn build(&self, qpos: &[f64], qvel: &[f64], substep_dt: f64) -> PlanarSim {
        PlanarSim::new(self, qpos, qvel, self.gravity, substep_dt)
    }

    fn step(&self, sim: &mut PlanarSim, ctrl: &[f64], substeps: usize) {
        sim.step(self, ctrl, substeps);
    }

    fn qpos(&self, sim: &PlanarSim) -> Vec<f64> {
        sim.qpos(self)
    }

    fn qvel(&self, sim: &PlanarSim) -> Vec<f64> {
        sim.qvel(self)
    }

    fn center_of_mass(&self, sim: &PlanarSim) -> [f64; 3] {
        let (c, _) = sim.center_of_mass(self);
        [c[0], 0.0, c[1]]
    }

    fn describe(&self, qpos: &[f64]) -> String {
        if self.fixed_root {
            qpos.iter()
                .zip(&self.links)
                .map(|(value, link)| format!("{}={value:.3}", link.name))
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            format!("x={:.3} z={:.3} pitch={:.3}", qpos[0], qpos[1], qpos[2])
        }
    }

    fn contact_strip(&self, sim: &PlanarSim) -> String {
        (0..self.links.len())
            .map(|index| if sim.touches_ground(index) { '#' } else { '.' })
            .collect()
    }

    /// Draw the ground and every capsule at `qpos`, with a camera that follows the root (or the
    /// world origin for a fixed-base model). The view uses only `qpos[1..]`, which observations
    /// carry, so the stateless replay and `render()` draw the same scene.
    fn scene(&self, qpos: &[f64], view: (f64, f64), aspect: f32) -> gymnasium_core::Scene {
        use crate::classic_control::visual;
        use gymnasium_core::Primitive;

        let mut qpos = qpos.to_vec();
        let camera_x = if self.fixed_root {
            0.0
        } else {
            qpos[0] = self.root_reference[0];
            self.links[0].hinge[0]
        };
        let zeros = vec![0.0; qpos.len()];
        let poses = forward_kinematics(self, &qpos, &zeros);
        let (bottom, top) = view;
        let scale = (2.0 / (top - bottom)) as f32;
        let to_scene = |p: [f64; 2]| {
            (
                ((p[0] - camera_x) as f32 * scale / aspect).clamp(-1.0, 1.0),
                (-1.0 + (p[1] - bottom) as f32 * scale).clamp(-1.0, 1.0),
            )
        };
        let mut primitives = Vec::new();
        if self.ground {
            let (_, ground_y) = to_scene([camera_x, 0.0]);
            primitives.push(Primitive::Rect {
                x: 0.0,
                y: (ground_y - 1.0) / 2.0,
                width: 2.0,
                height: (ground_y + 1.0).max(0.0),
                color: visual::HILL_GREY,
            });
        }
        for (index, (link, (pose, _, _))) in self.links.iter().zip(&poses).enumerate() {
            let color = match index {
                0 if !self.fixed_root => visual::BODY_BLUE,
                _ if link.gear == 0.0 => visual::GOAL_GREEN,
                _ => visual::ACCENT_ORANGE,
            };
            for capsule in &link.capsules {
                let (x1, y1) = to_scene(pose.apply(capsule.from));
                let (x2, y2) = to_scene(pose.apply(capsule.to));
                let width = 2.0 * capsule.radius as f32 * scale;
                primitives.push(Primitive::Line {
                    x1,
                    y1,
                    x2,
                    y2,
                    width,
                    color,
                });
                for (x, y) in [(x1, y1), (x2, y2)] {
                    primitives.push(Primitive::Circle {
                        x,
                        y,
                        radius: 0.5 * width,
                        color,
                    });
                }
            }
            if link.gear != 0.0 || link.parent.is_some() {
                let (x, y) = to_scene(pose.apply(link.hinge));
                primitives.push(Primitive::Circle {
                    x,
                    y,
                    radius: 0.35 * 2.0 * link.capsules[0].radius as f32 * scale,
                    color: visual::PIVOT_DARK,
                });
            }
        }
        gymnasium_core::Scene {
            primitives,
            aspect_ratio: aspect,
        }
    }
}

/// Gravitational acceleration of every planar model with gravity, in meters per second squared.
pub(crate) const GRAVITY: f64 = 9.81;

/// Joint rate, in radians per second, below which dry friction scales down linearly.
const FRICTIONLOSS_RATE: f64 = 0.05;

/// DeepMind Control's `randomize_limited_and_rotational_joints` for a planar model: each limited
/// hinge uniform within its range, each unlimited hinge (the root pitch included) uniform in
/// `[-pi, pi)`, slides at their reference values. The suite leaves an interpenetrating pose for
/// MuJoCo's soft contacts to push apart; Rapier's stiffer contacts would launch the body, so the
/// root is then lifted until no capsule is below the ground. Rates are zero.
pub(crate) fn randomized_joints(model: &Model, rng: &mut rand::rngs::StdRng) -> Vec<f64> {
    randomized(model, rng, true)
}

/// [`randomized_joints`] for a task that randomizes only the limited hinges (the suite's
/// cheetah): the root pitch stays at zero.
pub(crate) fn randomized_limited_joints(model: &Model, rng: &mut rand::rngs::StdRng) -> Vec<f64> {
    randomized(model, rng, false)
}

fn randomized(model: &Model, rng: &mut rand::rngs::StdRng, root_pitch: bool) -> Vec<f64> {
    use rand::RngExt;
    use std::f64::consts::PI;

    let mut qpos = vec![0.0; model.nq()];
    if model.coordinate(0).is_none() {
        qpos[0] = model.root_reference[0];
        qpos[1] = model.root_reference[1];
        if root_pitch {
            qpos[2] = rng.random_range(-PI..PI);
        }
    }
    for (index, link) in model.links.iter().enumerate() {
        let Some(coordinate) = model.coordinate(index) else {
            continue;
        };
        qpos[coordinate] = match link.range {
            Some((low, high)) => rng.random_range(low..high),
            None if root_pitch => rng.random_range(-PI..PI),
            None => 0.0,
        };
    }
    if model.ground && model.coordinate(0).is_none() {
        let lowest = lowest_point_at(model, &qpos);
        if lowest < 0.0 {
            qpos[1] -= lowest;
        }
    }
    qpos
}

#[cfg(test)]
mod tests {
    use super::super::models;
    use super::*;

    fn models() -> Vec<(&'static str, Model)> {
        vec![
            ("cheetah", models::cheetah()),
            ("hopper", models::hopper()),
            ("walker", models::walker()),
            ("finger", models::finger(0.01)),
        ]
    }

    #[test]
    fn building_at_a_configuration_reads_the_same_configuration_back() {
        for (name, model) in models() {
            let nq = model.nq();
            let mut qpos: Vec<f64> = (0..nq).map(|i| 0.05 * (i as f64 + 1.0).sin()).collect();
            if !model.fixed_root {
                qpos[0] = 0.3;
                qpos[1] = model.root_reference[1] + 0.2;
                qpos[2] = 0.4;
            }
            let qvel: Vec<f64> = (0..nq).map(|i| 0.3 * (i as f64 * 1.7).cos()).collect();
            let sim = PlanarSim::new(&model, &qpos, &qvel, 9.81, 0.002);
            for (index, (read, written)) in sim.qpos(&model).iter().zip(&qpos).enumerate() {
                assert!(
                    (read - written).abs() < 1.0e-12,
                    "{name} qpos[{index}]: {read} vs {written}"
                );
            }
            for (index, (read, written)) in sim.qvel(&model).iter().zip(&qvel).enumerate() {
                assert!(
                    (read - written).abs() < 1.0e-12,
                    "{name} qvel[{index}]: {read} vs {written}"
                );
            }
        }
    }

    #[test]
    fn joint_limits_hold_under_full_actuation() {
        for (name, model) in models() {
            let nq = model.nq();
            let mut qpos = vec![0.0; nq];
            if !model.fixed_root {
                qpos[1] = model.root_reference[1] + 1.0;
            }
            let mut sim = PlanarSim::new(&model, &qpos, &vec![0.0; nq], 0.0, 0.002);
            for sign in [1.0, -1.0] {
                let ctrl = vec![sign; model.nu()];
                sim.step(&model, &ctrl, 400);
                let q = sim.qpos(&model);
                for (index, link) in model.links.iter().enumerate() {
                    let (Some(coordinate), Some((low, high))) =
                        (model.coordinate(index), link.range)
                    else {
                        continue;
                    };
                    assert!(
                        q[coordinate] >= low - 0.05 && q[coordinate] <= high + 0.05,
                        "{name} {} at {} outside [{low}, {high}]",
                        link.name,
                        q[coordinate]
                    );
                }
            }
        }
    }

    #[test]
    fn cheetah_settles_on_the_ground_and_an_open_loop_gait_moves_it() {
        let model = models::cheetah();
        let nq = model.nq();
        let mut sim = PlanarSim::new(&model, &vec![0.0; nq], &vec![0.0; nq], 9.81, 0.005);
        sim.step(&model, &[0.0; 6], 400);
        let q = sim.qpos(&model);
        let lowest = lowest_point_at(&model, &sim.qpos(&model));
        assert!(lowest > -0.02, "sank {lowest}");
        assert!(q[1].abs() < 0.2 && q[2].abs() < 0.5, "rested at {q:?}");
        let start = q[0];
        for step in 0..200 {
            let t = step as f64 * 0.05;
            let phase = 2.0 * std::f64::consts::PI * 2.0 * t;
            let ctrl: Vec<f64> = (0..6)
                .map(|j| libm::sin(phase + if j < 3 { 0.0 } else { std::f64::consts::PI }) * 0.8)
                .collect();
            sim.step(&model, &ctrl, 10);
        }
        let q = sim.qpos(&model);
        eprintln!("cheetah moved {} m, rooty {}", q[0] - start, q[2]);
        assert!(q.iter().all(|v| v.is_finite()));
        assert!(
            (q[0] - start).abs() > 0.5,
            "the gait did not move the cheetah: {q:?}"
        );
    }
}
