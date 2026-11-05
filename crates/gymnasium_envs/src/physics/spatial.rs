//! Spatial articulated bodies on the Rapier 3D solver, described the way MuJoCo's spatial
//! locomotion models are: a floating root (a `free` joint) and a tree of bodies, each turned
//! relative to its parent by one to three orthogonal hinges about a common anchor.
//!
//! # Conventions
//!
//! As in [`super::planar`], a model is written in its reference pose in world coordinates
//! (`z` up) and every Rapier body's local frame IS that reference-world frame, so joint anchors
//! coincide and forward kinematics is a chain of rotations about anchors.
//!
//! Generalized coordinates follow MuJoCo: `qpos = [x, y, z, qw, qx, qy, qz, hinges...]` (the root
//! frame origin and orientation quaternion, then each body's hinges in tree order), and `qvel =
//! [vx, vy, vz, wx, wy, wz, hinge rates...]` with the root's linear velocity in the world frame
//! and its angular velocity in the root's local frame. A body's hinges are applied in their
//! declared order about axes fixed in the body (intrinsic rotations), as MuJoCo composes several
//! joints in one body; their coordinates are read back by decomposing the relative rotation in
//! that order. The published quaternion keeps the hemisphere of the previous step, so it is
//! continuous.
//!
//! One hinge is a Rapier revolute joint, two are a generic joint with the third axis locked, and
//! three are a spherical joint, each framed on the hinge axes. Actuator torques, MuJoCo joint
//! stiffness and MuJoCo's soft joint limits (a spring-damper beyond the range, sized per model to
//! stay inside the explicit-integration stability margin) act along each hinge's current axis as
//! torques; MuJoCo joint damping is a Rapier force-based joint motor with zero target velocity,
//! solved implicitly (explicit damping torques are unstable on light links such as Ant's).
//! MuJoCo joint armature is approximated by extra rotational inertia of the child body about each
//! of its hinge axes. Bodies collide only with the ground.
//!
//! Trace-path math calls `libm` (see [`super`]).

use rapier3d_f64::math::{Pose, Rotation, Vector};
use rapier3d_f64::prelude::{BroadPhaseBvh, CCDSolver, ColliderSet, SoftBodySet};
use rapier3d_f64::prelude::{
    CoefficientCombineRule, ColliderBuilder, ColliderHandle, GenericJointBuilder, Group,
    ImpulseJointSet, IntegrationParameters, InteractionGroups, InteractionTestMode, IslandManager,
    JointAxesMask, JointAxis, MassProperties, MotorModel, MultibodyJointSet, NarrowPhase,
    PhysicsPipeline, RevoluteJointBuilder, RigidBodyBuilder, RigidBodyHandle, RigidBodySet,
    SphericalJointBuilder,
};

pub(crate) type V3 = [f64; 3];
/// A unit quaternion `[w, x, y, z]`.
pub(crate) type Q = [f64; 4];
type M3 = [[f64; 3]; 3];

pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub(crate) fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub(crate) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn normalize(a: V3) -> V3 {
    scale(a, 1.0 / libm::sqrt(dot(a, a)))
}

fn mat_vec(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}
fn transpose(m: &M3) -> M3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}
fn mat_mul(a: &M3, b: &M3) -> M3 {
    let bt = transpose(b);
    [
        [dot(a[0], bt[0]), dot(a[0], bt[1]), dot(a[0], bt[2])],
        [dot(a[1], bt[0]), dot(a[1], bt[1]), dot(a[1], bt[2])],
        [dot(a[2], bt[0]), dot(a[2], bt[1]), dot(a[2], bt[2])],
    ]
}
fn axis_rotation(axis: usize, angle: f64) -> M3 {
    let (s, c) = (libm::sin(angle), libm::cos(angle));
    match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

pub(crate) fn quat_to_mat(q: Q) -> M3 {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn mat_to_quat(m: &M3) -> Q {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let q = if trace > 0.0 {
        let s = 2.0 * libm::sqrt(trace + 1.0);
        [
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = 2.0 * libm::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]);
        [
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = 2.0 * libm::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]);
        [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        ]
    } else {
        let s = 2.0 * libm::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]);
        [
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        ]
    };
    let n = libm::sqrt(q.iter().map(|v| v * v).sum());
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

/// A capsule between two reference-world points (a sphere when they coincide).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geom {
    pub(crate) from: V3,
    pub(crate) to: V3,
    pub(crate) radius: f64,
}

impl Geom {
    pub(crate) const fn capsule(from: V3, to: V3, radius: f64) -> Self {
        Self { from, to, radius }
    }
    pub(crate) const fn sphere(center: V3, radius: f64) -> Self {
        Self {
            from: center,
            to: center,
            radius,
        }
    }
    fn center(&self) -> V3 {
        scale(add(self.from, self.to), 0.5)
    }
    fn mass(&self, density: f64) -> f64 {
        let d = sub(self.to, self.from);
        let length = libm::sqrt(dot(d, d));
        let r = self.radius;
        density * std::f64::consts::PI * r * r * (length + 4.0 / 3.0 * r)
    }
}

/// One MuJoCo hinge: axis (reference-world), limits, passive terms and actuator gear.
#[derive(Clone, Debug)]
pub(crate) struct Hinge {
    #[expect(
        dead_code,
        reason = "the MuJoCo joint name, kept to map the model to its source"
    )]
    pub(crate) name: &'static str,
    pub(crate) axis: V3,
    pub(crate) range: Option<(f64, f64)>,
    pub(crate) stiffness: f64,
    pub(crate) damping: f64,
    pub(crate) armature: f64,
}

impl Hinge {
    pub(crate) fn new(
        name: &'static str,
        axis: V3,
        range_degrees: (f64, f64),
        (stiffness, damping, armature): (f64, f64, f64),
    ) -> Self {
        let deg = std::f64::consts::PI / 180.0;
        Self {
            name,
            axis: normalize(axis),
            range: Some((range_degrees.0 * deg, range_degrees.1 * deg)),
            stiffness,
            damping,
            armature,
        }
    }
}

/// One rigid body: the root (no parent, a free joint) or a child turned by `hinges` about
/// `anchor` relative to its parent.
#[derive(Clone, Debug)]
pub(crate) struct Body {
    #[expect(
        dead_code,
        reason = "the MuJoCo body name, kept to map the model to its source"
    )]
    pub(crate) name: &'static str,
    pub(crate) parent: Option<usize>,
    pub(crate) anchor: V3,
    pub(crate) hinges: Vec<Hinge>,
    pub(crate) geoms: Vec<Geom>,
}

/// A spatial model: bodies in topological order, its actuators and world settings.
#[derive(Clone, Debug)]
pub struct SpatialModel {
    pub(crate) bodies: Vec<Body>,
    /// `(body, hinge within the body, gear)` per actuator, in actuator order.
    pub(crate) actuators: Vec<(usize, usize, f64)>,
    /// The root frame origin at the reference pose (`qpos[0..3]`).
    pub(crate) root_origin: V3,
    pub(crate) density: f64,
    pub(crate) friction: f64,
    /// Whether MuJoCo joint armature is approximated as child inertia about the hinge axes.
    pub(crate) armature: bool,
}

/// A body's hinge basis: orthonormal columns starting with its hinge axes, and the sign of the
/// third column relative to a declared third hinge (`-1` when the declared axes are left-handed).
fn hinge_basis(hinges: &[Hinge]) -> (M3, f64) {
    let a1 = hinges[0].axis;
    let a2 = hinges.get(1).map_or_else(
        || {
            let helper = if a1[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            normalize(cross(a1, helper))
        },
        |hinge| hinge.axis,
    );
    let a3 = cross(a1, a2);
    let sign = match hinges.get(2) {
        Some(hinge) if dot(hinge.axis, a3) < 0.0 => -1.0,
        _ => 1.0,
    };
    // Columns are the axes.
    (
        [
            [a1[0], a2[0], a3[0]],
            [a1[1], a2[1], a3[1]],
            [a1[2], a2[2], a3[2]],
        ],
        sign,
    )
}

impl SpatialModel {
    pub(crate) fn hinge_count(&self) -> usize {
        self.bodies.iter().map(|body| body.hinges.len()).sum()
    }

    /// The `qpos` index of each body's first hinge (the `qvel` index is one less).
    fn first_coordinate(&self) -> Vec<usize> {
        let mut next = 7;
        self.bodies
            .iter()
            .map(|body| {
                let first = next;
                next += body.hinges.len();
                first
            })
            .collect()
    }

    fn local_center_of_mass(&self, body: &Body) -> (V3, f64) {
        let mut mass = 0.0;
        let mut center = [0.0; 3];
        for geom in &body.geoms {
            let m = geom.mass(self.density);
            mass += m;
            center = add(center, scale(geom.center(), m));
        }
        (scale(center, 1.0 / mass), mass)
    }

    /// The relative rotation and child-frame angular velocity a body's hinge coordinates make.
    fn hinge_motion(body: &Body, q: &[f64], q_dot: &[f64]) -> (M3, V3) {
        let (basis, sign) = hinge_basis(&body.hinges);
        let mut angles = [0.0; 3];
        let mut rates = [0.0; 3];
        for (index, (value, rate)) in q.iter().zip(q_dot).enumerate() {
            let s = if index == 2 { sign } else { 1.0 };
            angles[index] = s * value;
            rates[index] = s * rate;
        }
        let local = mat_mul(
            &mat_mul(&axis_rotation(0, angles[0]), &axis_rotation(1, angles[1])),
            &axis_rotation(2, angles[2]),
        );
        let rotation = mat_mul(&mat_mul(&basis, &local), &transpose(&basis));
        let w = add(
            add(
                scale(euler_column(0, angles), rates[0]),
                scale(euler_column(1, angles), rates[1]),
            ),
            scale([0.0, 0.0, 1.0], rates[2]),
        );
        (rotation, mat_vec(&basis, w))
    }

    /// Hinge coordinates and rates of a body from its relative rotation `rotation` (parent-local)
    /// and relative angular velocity `omega` (child-local).
    fn hinge_coordinates(body: &Body, rotation: &M3, omega: V3) -> (Vec<f64>, Vec<f64>) {
        let (basis, sign) = hinge_basis(&body.hinges);
        let m = mat_mul(&mat_mul(&transpose(&basis), rotation), &basis);
        let b = libm::asin(m[0][2].clamp(-1.0, 1.0));
        let a = libm::atan2(-m[1][2], m[2][2]);
        let c = libm::atan2(-m[0][1], m[0][0]);
        let angles = [a, b, c];
        let w = mat_vec(&transpose(&basis), omega);
        // Solve [col0 col1 e_z] rates = w by Cramer's rule.
        let columns = [
            euler_column(0, angles),
            euler_column(1, angles),
            [0.0, 0.0, 1.0],
        ];
        let det = dot(columns[0], cross(columns[1], columns[2]));
        let rates = [
            dot(w, cross(columns[1], columns[2])) / det,
            dot(columns[0], cross(w, columns[2])) / det,
            dot(columns[0], cross(columns[1], w)) / det,
        ];
        let count = body.hinges.len();
        let signed = |index: usize, value: f64| if index == 2 { sign * value } else { value };
        (
            (0..count)
                .map(|index| signed(index, angles[index]))
                .collect(),
            (0..count)
                .map(|index| signed(index, rates[index]))
                .collect(),
        )
    }

    /// World axis of a body's hinge `index` for its parent rotation and hinge coordinates.
    fn hinge_world_axis(body: &Body, parent: &M3, q: &[f64], index: usize) -> V3 {
        let (basis, sign) = hinge_basis(&body.hinges);
        let mut frame = mat_mul(parent, &basis);
        for (previous, value) in q.iter().enumerate().take(index) {
            frame = mat_mul(&frame, &axis_rotation(previous, *value));
        }
        let column = [frame[0][index], frame[1][index], frame[2][index]];
        if index == 2 {
            scale(column, sign)
        } else {
            column
        }
    }

    /// World rotation, translation (of the reference origin), origin velocity and angular velocity
    /// of every body at `qpos`, `qvel`.
    fn forward_kinematics(&self, qpos: &[f64], qvel: &[f64]) -> Vec<(M3, V3, V3, V3)> {
        let first = self.first_coordinate();
        let mut out: Vec<(M3, V3, V3, V3)> = Vec::with_capacity(self.bodies.len());
        for (index, body) in self.bodies.iter().enumerate() {
            let entry = match body.parent {
                None => {
                    let rotation = quat_to_mat([qpos[3], qpos[4], qpos[5], qpos[6]]);
                    let position = [qpos[0], qpos[1], qpos[2]];
                    let translation = sub(position, mat_vec(&rotation, self.root_origin));
                    let omega = mat_vec(&rotation, [qvel[3], qvel[4], qvel[5]]);
                    let origin_velocity = add(
                        [qvel[0], qvel[1], qvel[2]],
                        cross(omega, sub(translation, position)),
                    );
                    (rotation, translation, origin_velocity, omega)
                }
                Some(parent) => {
                    let (parent_rotation, parent_translation, parent_velocity, parent_omega) =
                        out[parent];
                    let count = body.hinges.len();
                    let at = first[index];
                    let (relative, omega_local) = Self::hinge_motion(
                        body,
                        &qpos[at..at + count],
                        &qvel[at - 1..at - 1 + count],
                    );
                    let rotation = mat_mul(&parent_rotation, &relative);
                    let anchor = add(mat_vec(&parent_rotation, body.anchor), parent_translation);
                    let translation = sub(anchor, mat_vec(&rotation, body.anchor));
                    let anchor_velocity = add(
                        parent_velocity,
                        cross(parent_omega, sub(anchor, parent_translation)),
                    );
                    let omega = add(parent_omega, mat_vec(&rotation, omega_local));
                    let origin_velocity =
                        add(anchor_velocity, cross(omega, sub(translation, anchor)));
                    (rotation, translation, origin_velocity, omega)
                }
            };
            out.push(entry);
        }
        out
    }
}

/// Column `k` of the intrinsic X-Y-Z Euler rate matrix for `angles`.
fn euler_column(k: usize, angles: [f64; 3]) -> V3 {
    let rz_t = transpose(&axis_rotation(2, angles[2]));
    match k {
        0 => mat_vec(
            &rz_t,
            mat_vec(&transpose(&axis_rotation(1, angles[1])), [1.0, 0.0, 0.0]),
        ),
        _ => mat_vec(&rz_t, [0.0, 1.0, 0.0]),
    }
}

const GROUND_HALF_EXTENT: f64 = 1.0e4;
const ROBOT_GROUP: Group = Group::GROUP_1;
const GROUND_GROUP: Group = Group::GROUP_2;
/// Gravitational acceleration of every spatial task, in meters per second squared.
const GRAVITY: f64 = 9.81;

/// A live spatial model in its own Rapier 3D world.
pub struct SpatialSim {
    parameters: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd: CCDSolver,
    handles: Vec<RigidBodyHandle>,
    geoms: Vec<Vec<ColliderHandle>>,
    ground: ColliderHandle,
    local_coms: Vec<V3>,
    masses: Vec<f64>,
    /// The last published root quaternion, for hemisphere continuity.
    last_quat: Q,
}

impl std::fmt::Debug for SpatialSim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpatialSim")
            .field("bodies", &self.handles.len())
            .finish_non_exhaustive()
    }
}

impl SpatialSim {
    pub(crate) fn new(model: &SpatialModel, qpos: &[f64], qvel: &[f64], substep_dt: f64) -> Self {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut impulse_joints = ImpulseJointSet::new();
        let ground_body =
            bodies.insert(RigidBodyBuilder::fixed().translation(Vector::new(0.0, 0.0, -1.0)));
        let ground = colliders.insert_with_parent(
            ColliderBuilder::cuboid(GROUND_HALF_EXTENT, GROUND_HALF_EXTENT, 1.0)
                .friction(model.friction)
                .friction_combine_rule(CoefficientCombineRule::Max)
                .collision_groups(InteractionGroups::new(
                    GROUND_GROUP,
                    ROBOT_GROUP,
                    InteractionTestMode::And,
                )),
            ground_body,
            &mut bodies,
        );
        let kinematics = model.forward_kinematics(qpos, qvel);
        let mut handles = Vec::with_capacity(model.bodies.len());
        let mut geoms = Vec::with_capacity(model.bodies.len());
        let mut local_coms = Vec::with_capacity(model.bodies.len());
        let mut masses = Vec::with_capacity(model.bodies.len());
        for (body, (rotation, translation, origin_velocity, omega)) in
            model.bodies.iter().zip(&kinematics)
        {
            let (local_com, mass) = model.local_center_of_mass(body);
            let com = add(mat_vec(rotation, local_com), *translation);
            let linvel = add(*origin_velocity, cross(*omega, sub(com, *translation)));
            let q = mat_to_quat(rotation);
            let mut builder = RigidBodyBuilder::dynamic()
                .pose(Pose::from_parts(
                    Vector::new(translation[0], translation[1], translation[2]),
                    Rotation::from_xyzw(q[1], q[2], q[3], q[0]),
                ))
                .linvel(Vector::new(linvel[0], linvel[1], linvel[2]))
                .angvel(Vector::new(omega[0], omega[1], omega[2]))
                .can_sleep(false);
            if model.armature && body.hinges.iter().any(|hinge| hinge.armature > 0.0) {
                let (basis, _) = hinge_basis(&body.hinges);
                let frame = mat_to_quat(&basis);
                let armature = |k: usize| body.hinges.get(k).map_or(0.0, |hinge| hinge.armature);
                builder = builder.additional_mass_properties(
                    MassProperties::with_principal_inertia_frame(
                        Vector::new(local_com[0], local_com[1], local_com[2]),
                        0.0,
                        Vector::new(armature(0), armature(1), armature(2)),
                        Rotation::from_xyzw(frame[1], frame[2], frame[3], frame[0]),
                    ),
                );
            }
            let handle = bodies.insert(builder);
            let mut body_geoms = Vec::with_capacity(body.geoms.len());
            for geom in &body.geoms {
                let shape = if geom.from == geom.to {
                    ColliderBuilder::ball(geom.radius).translation(Vector::new(
                        geom.from[0],
                        geom.from[1],
                        geom.from[2],
                    ))
                } else {
                    ColliderBuilder::capsule_from_endpoints(
                        Vector::new(geom.from[0], geom.from[1], geom.from[2]),
                        Vector::new(geom.to[0], geom.to[1], geom.to[2]),
                        geom.radius,
                    )
                };
                body_geoms.push(
                    colliders.insert_with_parent(
                        shape
                            .mass(geom.mass(model.density))
                            .friction(model.friction)
                            .friction_combine_rule(CoefficientCombineRule::Max)
                            .collision_groups(InteractionGroups::new(
                                ROBOT_GROUP,
                                GROUND_GROUP,
                                InteractionTestMode::And,
                            )),
                        handle,
                        &mut bodies,
                    ),
                );
            }
            handles.push(handle);
            geoms.push(body_geoms);
            local_coms.push(local_com);
            masses.push(mass);
        }
        for (index, body) in model.bodies.iter().enumerate() {
            let Some(parent) = body.parent else {
                continue;
            };
            let anchor = Vector::new(body.anchor[0], body.anchor[1], body.anchor[2]);
            let (basis, sign) = hinge_basis(&body.hinges);
            let q = mat_to_quat(&basis);
            let frame = Pose::from_parts(anchor, Rotation::from_xyzw(q[1], q[2], q[3], q[0]));
            let parent_handle = handles[parent];
            // The joint frame's X, Y, Z are the hinge basis, so axis `k` is hinge `k` (the third
            // with `sign`). Rapier limits are on the frame's angles.
            let limits = |k: usize| {
                body.hinges[k].range.map(|(low, high)| {
                    let s = if k == 2 { sign } else { 1.0 };
                    let (a, b) = (s * low, s * high);
                    [a.min(b), a.max(b)]
                })
            };
            let axes = [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ];
            match body.hinges.len() {
                1 => {
                    let a = body.hinges[0].axis;
                    let mut joint = RevoluteJointBuilder::new(Vector::new(a[0], a[1], a[2]))
                        .contacts_enabled(false)
                        .local_anchor1(anchor)
                        .local_anchor2(anchor)
                        .motor_model(MotorModel::ForceBased)
                        .motor_velocity(0.0, body.hinges[0].damping);
                    if let Some(range) = limits(0) {
                        joint = joint.limits(range);
                    }
                    impulse_joints.insert(parent_handle, handles[index], joint, true);
                }
                2 => {
                    let mut joint =
                        GenericJointBuilder::new(JointAxesMask::LIN_AXES | JointAxesMask::ANG_Z)
                            .contacts_enabled(false)
                            .local_frame1(frame)
                            .local_frame2(frame);
                    for (k, axis) in axes.into_iter().enumerate().take(2) {
                        joint = joint
                            .motor_model(axis, MotorModel::ForceBased)
                            .motor_velocity(axis, 0.0, body.hinges[k].damping);
                        if let Some(range) = limits(k) {
                            joint = joint.limits(axis, range);
                        }
                    }
                    impulse_joints.insert(parent_handle, handles[index], joint, true);
                }
                _ => {
                    let mut joint = SphericalJointBuilder::new()
                        .contacts_enabled(false)
                        .local_frame1(frame)
                        .local_frame2(frame);
                    for (k, axis) in axes.into_iter().enumerate() {
                        joint = joint
                            .motor_model(axis, MotorModel::ForceBased)
                            .motor_velocity(axis, 0.0, body.hinges[k].damping);
                        if let Some(range) = limits(k) {
                            joint = joint.limits(axis, range);
                        }
                    }
                    impulse_joints.insert(parent_handle, handles[index], joint, true);
                }
            }
        }
        let parameters = IntegrationParameters {
            dt: substep_dt,
            num_solver_iterations: 8,
            ..IntegrationParameters::default()
        };
        Self {
            parameters,
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies,
            colliders,
            impulse_joints,
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd: CCDSolver::new(),
            handles,
            geoms,
            ground,
            local_coms,
            masses,
            last_quat: [qpos[3], qpos[4], qpos[5], qpos[6]],
        }
    }

    fn rotation(&self, index: usize) -> M3 {
        let r = self.bodies[self.handles[index]].rotation();
        quat_to_mat([r.w, r.x, r.y, r.z])
    }

    fn translation(&self, index: usize) -> V3 {
        let t = self.bodies[self.handles[index]].translation();
        [t.x, t.y, t.z]
    }

    fn omega(&self, index: usize) -> V3 {
        let w = self.bodies[self.handles[index]].angvel();
        [w.x, w.y, w.z]
    }

    /// World center of mass and its velocity of body `index`.
    fn body_motion(&self, index: usize) -> (V3, V3) {
        let com = add(
            mat_vec(&self.rotation(index), self.local_coms[index]),
            self.translation(index),
        );
        let v = self.bodies[self.handles[index]].linvel();
        (com, [v.x, v.y, v.z])
    }

    /// Velocity of the world point `point` attached to body `index`.
    fn point_velocity(&self, index: usize, point: V3) -> V3 {
        let (com, v) = self.body_motion(index);
        add(v, cross(self.omega(index), sub(point, com)))
    }

    /// Mass-weighted center of mass and velocity over every body.
    pub(crate) fn center_of_mass(&self) -> (V3, V3) {
        let (mut c, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
        for index in 0..self.handles.len() {
            let (com, velocity) = self.body_motion(index);
            c = add(c, scale(com, self.masses[index]));
            v = add(v, scale(velocity, self.masses[index]));
            mass += self.masses[index];
        }
        (scale(c, 1.0 / mass), scale(v, 1.0 / mass))
    }

    fn root_quat(&self) -> Q {
        let r = self.bodies[self.handles[0]].rotation();
        let q = [r.w, r.x, r.y, r.z];
        let same: f64 = q.iter().zip(&self.last_quat).map(|(a, b)| a * b).sum();
        if same < 0.0 { q.map(|v| -v) } else { q }
    }

    pub(crate) fn qpos(&self, model: &SpatialModel) -> Vec<f64> {
        let rotation = self.rotation(0);
        let position = add(mat_vec(&rotation, model.root_origin), self.translation(0));
        let q = self.root_quat();
        let mut qpos = vec![
            position[0],
            position[1],
            position[2],
            q[0],
            q[1],
            q[2],
            q[3],
        ];
        for (index, body) in model.bodies.iter().enumerate() {
            let Some(parent) = body.parent else {
                continue;
            };
            let relative = mat_mul(&transpose(&self.rotation(parent)), &self.rotation(index));
            let (angles, _) = SpatialModel::hinge_coordinates(body, &relative, [0.0; 3]);
            qpos.extend(angles);
        }
        qpos
    }

    pub(crate) fn qvel(&self, model: &SpatialModel) -> Vec<f64> {
        let rotation = self.rotation(0);
        let position = add(mat_vec(&rotation, model.root_origin), self.translation(0));
        let v = self.point_velocity(0, position);
        let w = mat_vec(&transpose(&rotation), self.omega(0));
        let mut qvel = vec![v[0], v[1], v[2], w[0], w[1], w[2]];
        for (index, body) in model.bodies.iter().enumerate() {
            let Some(parent) = body.parent else {
                continue;
            };
            let child = self.rotation(index);
            let relative = mat_mul(&transpose(&self.rotation(parent)), &child);
            let omega_local = mat_vec(
                &transpose(&child),
                sub(self.omega(index), self.omega(parent)),
            );
            let (_, rates) = SpatialModel::hinge_coordinates(body, &relative, omega_local);
            qvel.extend(rates);
        }
        qvel
    }

    /// Advance `substeps` substeps under actuator controls `ctrl`, plus joint stiffness torques
    /// (damping and limits are the joints' own implicit motors and limits).
    pub(crate) fn step(&mut self, model: &SpatialModel, ctrl: &[f64], substeps: usize) {
        let first = model.first_coordinate();
        let mut gear_torque = vec![Vec::new(); model.bodies.len()];
        for (index, body) in model.bodies.iter().enumerate() {
            gear_torque[index] = vec![0.0; body.hinges.len()];
        }
        for ((body, hinge, gear), u) in model.actuators.iter().zip(ctrl) {
            gear_torque[*body][*hinge] = gear * u;
        }
        for _ in 0..substeps {
            let qpos = self.qpos(model);
            for handle in &self.handles {
                self.bodies[*handle].reset_torques(false);
            }
            for (index, body) in model.bodies.iter().enumerate() {
                let Some(parent) = body.parent else {
                    continue;
                };
                let at = first[index];
                let q = &qpos[at..at + body.hinges.len()];
                let parent_rotation = self.rotation(parent);
                let mut torque = [0.0; 3];
                for (k, hinge) in body.hinges.iter().enumerate() {
                    let tau = gear_torque[index][k] - hinge.stiffness * q[k];
                    let axis = SpatialModel::hinge_world_axis(body, &parent_rotation, q, k);
                    torque = add(torque, scale(axis, tau));
                }
                let torque = Vector::new(torque[0], torque[1], torque[2]);
                self.bodies[self.handles[index]].add_torque(torque, true);
                self.bodies[self.handles[parent]].add_torque(-torque, true);
            }
            self.last_quat = self.root_quat();
            self.pipeline.step(
                Vector::new(0.0, 0.0, -GRAVITY),
                &self.parameters,
                &mut self.islands,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.bodies,
                &mut self.colliders,
                &mut self.impulse_joints,
                &mut self.multibody_joints,
                &mut self.soft_bodies,
                &mut self.ccd,
                &(),
                &(),
            );
        }
        self.last_quat = self.root_quat();
        for handle in &self.handles {
            self.bodies[*handle].reset_torques(false);
        }
    }

    pub(crate) fn touches_ground(&self, index: usize) -> bool {
        self.geoms[index].iter().any(|collider| {
            self.narrow_phase
                .contact_pair(self.ground, *collider)
                .is_some_and(rapier3d_f64::geometry::ContactPair::has_any_active_contact)
        })
    }
}

impl super::locomotion::Mechanism for SpatialModel {
    type Sim = SpatialSim;

    fn nq(&self) -> usize {
        7 + self.hinge_count()
    }

    fn nv(&self) -> usize {
        6 + self.hinge_count()
    }

    fn nu(&self) -> usize {
        self.actuators.len()
    }

    /// Joint ranges widened to include the reference value zero: MuJoCo's own reference pose
    /// (Ant's ankles) can lie outside a range, and the soft limits pull it in.
    fn ranges(&self) -> Vec<(usize, (f64, f64))> {
        let first = self.first_coordinate();
        let mut out = Vec::new();
        for (index, body) in self.bodies.iter().enumerate() {
            for (k, hinge) in body.hinges.iter().enumerate() {
                if let Some((low, high)) = hinge.range {
                    out.push((first[index] + k, (low.min(0.0), high.max(0.0))));
                }
            }
        }
        out
    }

    fn build(&self, qpos: &[f64], qvel: &[f64], substep_dt: f64) -> SpatialSim {
        SpatialSim::new(self, qpos, qvel, substep_dt)
    }

    fn step(&self, sim: &mut SpatialSim, ctrl: &[f64], substeps: usize) {
        sim.step(self, ctrl, substeps);
    }

    fn qpos(&self, sim: &SpatialSim) -> Vec<f64> {
        sim.qpos(self)
    }

    fn qvel(&self, sim: &SpatialSim) -> Vec<f64> {
        sim.qvel(self)
    }

    fn center_of_mass(&self, sim: &SpatialSim) -> [f64; 3] {
        sim.center_of_mass().0
    }

    fn describe(&self, qpos: &[f64]) -> String {
        format!("x={:.3} y={:.3} z={:.3}", qpos[0], qpos[1], qpos[2])
    }

    fn contact_strip(&self, sim: &SpatialSim) -> String {
        (0..self.bodies.len())
            .map(|index| if sim.touches_ground(index) { '#' } else { '.' })
            .collect()
    }

    /// A side view (`x` right, `z` up) that tracks the root, drawing far bodies (larger `y`)
    /// first. The view uses only `qpos[2..]`, which observations carry.
    fn scene(&self, qpos: &[f64], view: (f64, f64), aspect: f32) -> gymnasium_core::Scene {
        use crate::classic_control::visual;
        use gymnasium_core::Primitive;

        let mut qpos = qpos.to_vec();
        qpos[0] = 0.0;
        qpos[1] = 0.0;
        let qvel = vec![0.0; self.nv()];
        let kinematics = self.forward_kinematics(&qpos, &qvel);
        let (bottom, top) = view;
        let scale_factor = (2.0 / (top - bottom)) as f32;
        let to_scene = |p: V3| {
            (
                (p[0] as f32 * scale_factor / aspect).clamp(-1.0, 1.0),
                (-1.0 + (p[2] - bottom) as f32 * scale_factor).clamp(-1.0, 1.0),
            )
        };
        let (_, ground_y) = to_scene([0.0, 0.0, 0.0]);
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: (ground_y - 1.0) / 2.0,
            width: 2.0,
            height: (ground_y + 1.0).max(0.0),
            color: visual::HILL_GREY,
        }];
        let mut items: Vec<(f64, usize, Geom)> = Vec::new();
        for (index, (body, (rotation, translation, _, _))) in
            self.bodies.iter().zip(&kinematics).enumerate()
        {
            for geom in &body.geoms {
                let from = add(mat_vec(rotation, geom.from), *translation);
                let to = add(mat_vec(rotation, geom.to), *translation);
                let depth = f64::midpoint(from[1], to[1]);
                items.push((depth, index, Geom::capsule(from, to, geom.radius)));
            }
        }
        // Far (larger y) first, ties by body order, so the view is deterministic.
        items.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (_, index, geom) in items {
            let color = if index == 0 {
                visual::BODY_BLUE
            } else {
                visual::ACCENT_ORANGE
            };
            let (x1, y1) = to_scene(geom.from);
            let (x2, y2) = to_scene(geom.to);
            let width = 2.0 * geom.radius as f32 * scale_factor;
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
        gymnasium_core::Scene {
            primitives,
            aspect_ratio: aspect,
        }
    }
}

/// Ant's link density. MuJoCo's `ant.xml` uses density 5 with joint armature 1, a joint-space
/// rotor inertia that dominates each leg's response to its gear-150 motor; impulse-jointed rigid
/// bodies cannot carry joint-space inertia, and at density 5 the bare links fly off under
/// ordinary actions. Density 100 gives each leg an inertia about its hip of the same order as
/// that armature, so the legs respond comparably.
const ANT_DENSITY: f64 = 100.0;

/// Ant (Gymnasium `ant.xml`): a spherical torso and four two-hinge legs; eight actuators with
/// gear 150 in Gymnasium's actuator order (`hip_4, ankle_4, hip_1, ankle_1, ...`). Geoms use
/// [`ANT_DENSITY`] in place of MuJoCo's density and armature.
pub(crate) fn ant() -> SpatialModel {
    let torso_z = 0.75;
    let passive = (0.0, 1.0, 1.0);
    let mut bodies = vec![Body {
        name: "torso",
        parent: None,
        anchor: [0.0, 0.0, torso_z],
        hinges: Vec::new(),
        geoms: vec![Geom::sphere([0.0, 0.0, torso_z], 0.25)],
    }];
    // (leg direction, ankle axis, ankle range in degrees), in body (and qpos) order.
    let legs: [([f64; 2], V3, (f64, f64)); 4] = [
        ([1.0, 1.0], [-1.0, 1.0, 0.0], (30.0, 70.0)),
        ([-1.0, 1.0], [1.0, 1.0, 0.0], (-70.0, -30.0)),
        ([-1.0, -1.0], [-1.0, 1.0, 0.0], (-70.0, -30.0)),
        ([1.0, -1.0], [1.0, 1.0, 0.0], (30.0, 70.0)),
    ];
    let names: [(&str, &str, &str, &str); 4] = [
        ("aux_1", "hip_1", "front_left_foot", "ankle_1"),
        ("aux_2", "hip_2", "front_right_foot", "ankle_2"),
        ("aux_3", "hip_3", "left_back_foot", "ankle_3"),
        ("aux_4", "hip_4", "right_back_foot", "ankle_4"),
    ];
    for (([dx, dy], ankle_axis, ankle_range), (leg, hip, foot, ankle)) in
        legs.into_iter().zip(names)
    {
        let hip_at = [0.2 * dx, 0.2 * dy, torso_z];
        let knee_at = [0.4 * dx, 0.4 * dy, torso_z];
        // The fixed `aux` geom from the torso center belongs to the torso.
        bodies[0]
            .geoms
            .push(Geom::capsule([0.0, 0.0, torso_z], hip_at, 0.08));
        let hip_body = bodies.len();
        bodies.push(Body {
            name: leg,
            parent: Some(0),
            anchor: hip_at,
            hinges: vec![Hinge::new(hip, [0.0, 0.0, 1.0], (-30.0, 30.0), passive)],
            geoms: vec![Geom::capsule(hip_at, knee_at, 0.08)],
        });
        bodies.push(Body {
            name: foot,
            parent: Some(hip_body),
            anchor: knee_at,
            hinges: vec![Hinge::new(ankle, ankle_axis, ankle_range, passive)],
            geoms: vec![Geom::capsule(knee_at, [0.8 * dx, 0.8 * dy, torso_z], 0.08)],
        });
    }
    // Actuators in Gymnasium's order: hip_4, ankle_4, hip_1, ankle_1, hip_2, ankle_2, hip_3,
    // ankle_3 (bodies 1-2 are leg 1, ..., 7-8 leg 4).
    let actuators = [7, 8, 1, 2, 3, 4, 5, 6]
        .into_iter()
        .map(|body| (body, 0, 150.0))
        .collect();
    SpatialModel {
        bodies,
        actuators,
        root_origin: [0.0, 0.0, torso_z],
        density: ANT_DENSITY,
        friction: 1.0,
        armature: false,
    }
}

/// Humanoid (Gymnasium `humanoid.xml`): torso, waist, pelvis, two three-hinge hips with knees and
/// two two-hinge shoulders with elbows; seventeen actuators in Gymnasium's order and gears.
/// Bodies without joints (the feet) are welded to their parents.
pub(crate) fn humanoid() -> SpatialModel {
    let s6 = 6.0_f64.sqrt();
    let s2 = 2.0_f64.sqrt();
    // `humanoid.xml` damps the abdomen and hips at 5; the knees, shoulders and elbows take the
    // default damping of 1.
    let hinge = |name: &'static str, axis, range, stiffness, armature| {
        let damping = if name.starts_with("abdomen") || name.contains("_hip_") {
            5.0
        } else {
            1.0
        };
        Hinge::new(name, axis, range, (stiffness, damping, armature))
    };
    let bodies = vec![
        Body {
            name: "torso",
            parent: None,
            anchor: [0.0, 0.0, 1.4],
            hinges: Vec::new(),
            geoms: vec![
                Geom::capsule([0.0, -0.07, 1.4], [0.0, 0.07, 1.4], 0.07),
                Geom::sphere([0.0, 0.0, 1.59], 0.09),
                Geom::capsule([-0.01, -0.06, 1.28], [-0.01, 0.06, 1.28], 0.06),
            ],
        },
        Body {
            name: "lwaist",
            parent: Some(0),
            anchor: [-0.01, 0.0, 1.205],
            hinges: vec![
                hinge("abdomen_z", [0.0, 0.0, 1.0], (-45.0, 45.0), 20.0, 0.02),
                hinge("abdomen_y", [0.0, 1.0, 0.0], (-75.0, 30.0), 10.0, 0.02),
            ],
            geoms: vec![Geom::capsule(
                [-0.01, -0.06, 1.14],
                [-0.01, 0.06, 1.14],
                0.06,
            )],
        },
        Body {
            name: "pelvis",
            parent: Some(1),
            anchor: [-0.01, 0.0, 1.075],
            hinges: vec![hinge(
                "abdomen_x",
                [1.0, 0.0, 0.0],
                (-35.0, 35.0),
                10.0,
                0.02,
            )],
            geoms: vec![Geom::capsule(
                [-0.03, -0.07, 0.975],
                [-0.03, 0.07, 0.975],
                0.09,
            )],
        },
        Body {
            name: "right_thigh",
            parent: Some(2),
            anchor: [-0.01, -0.1, 0.935],
            hinges: vec![
                hinge("right_hip_x", [1.0, 0.0, 0.0], (-25.0, 5.0), 10.0, 0.01),
                hinge("right_hip_z", [0.0, 0.0, 1.0], (-60.0, 35.0), 10.0, 0.01),
                hinge("right_hip_y", [0.0, 1.0, 0.0], (-110.0, 20.0), 20.0, 0.008),
            ],
            geoms: vec![Geom::capsule(
                [-0.01, -0.1, 0.935],
                [-0.01, -0.09, 0.595],
                0.06,
            )],
        },
        Body {
            name: "right_shin",
            parent: Some(3),
            anchor: [-0.01, -0.09, 0.552],
            hinges: vec![hinge(
                "right_knee",
                [0.0, -1.0, 0.0],
                (-160.0, -2.0),
                0.0,
                0.006,
            )],
            geoms: vec![
                Geom::capsule([-0.01, -0.09, 0.532], [-0.01, -0.09, 0.232], 0.049),
                Geom::sphere([-0.01, -0.09, 0.182], 0.075),
            ],
        },
        Body {
            name: "left_thigh",
            parent: Some(2),
            anchor: [-0.01, 0.1, 0.935],
            hinges: vec![
                hinge("left_hip_x", [-1.0, 0.0, 0.0], (-25.0, 5.0), 10.0, 0.01),
                hinge("left_hip_z", [0.0, 0.0, -1.0], (-60.0, 35.0), 10.0, 0.01),
                hinge("left_hip_y", [0.0, 1.0, 0.0], (-110.0, 20.0), 20.0, 0.01),
            ],
            geoms: vec![Geom::capsule(
                [-0.01, 0.1, 0.935],
                [-0.01, 0.09, 0.595],
                0.06,
            )],
        },
        Body {
            name: "left_shin",
            parent: Some(5),
            anchor: [-0.01, 0.09, 0.552],
            hinges: vec![hinge(
                "left_knee",
                [0.0, -1.0, 0.0],
                (-160.0, -2.0),
                1.0,
                0.006,
            )],
            geoms: vec![
                Geom::capsule([-0.01, 0.09, 0.532], [-0.01, 0.09, 0.232], 0.049),
                Geom::sphere([-0.01, 0.09, 0.182], 0.075),
            ],
        },
        Body {
            name: "right_upper_arm",
            parent: Some(0),
            anchor: [0.0, -0.17, 1.46],
            hinges: vec![
                hinge(
                    "right_shoulder1",
                    [2.0 / s6, 1.0 / s6, 1.0 / s6],
                    (-85.0, 60.0),
                    1.0,
                    0.0068,
                ),
                hinge(
                    "right_shoulder2",
                    [0.0, -1.0 / s2, 1.0 / s2],
                    (-85.0, 60.0),
                    1.0,
                    0.0051,
                ),
            ],
            geoms: vec![Geom::capsule([0.0, -0.17, 1.46], [0.16, -0.33, 1.30], 0.04)],
        },
        Body {
            name: "right_lower_arm",
            parent: Some(7),
            anchor: [0.18, -0.35, 1.28],
            hinges: vec![hinge(
                "right_elbow",
                [0.0, -1.0, 1.0],
                (-90.0, 50.0),
                0.0,
                0.0028,
            )],
            geoms: vec![
                Geom::capsule([0.19, -0.34, 1.29], [0.35, -0.18, 1.45], 0.031),
                Geom::sphere([0.36, -0.17, 1.46], 0.04),
            ],
        },
        Body {
            name: "left_upper_arm",
            parent: Some(0),
            anchor: [0.0, 0.17, 1.46],
            hinges: vec![
                hinge(
                    "left_shoulder1",
                    [2.0 / s6, -1.0 / s6, 1.0 / s6],
                    (-60.0, 85.0),
                    1.0,
                    0.0068,
                ),
                hinge(
                    "left_shoulder2",
                    [0.0, 1.0 / s2, 1.0 / s2],
                    (-60.0, 85.0),
                    1.0,
                    0.0051,
                ),
            ],
            geoms: vec![Geom::capsule([0.0, 0.17, 1.46], [0.16, 0.33, 1.30], 0.04)],
        },
        Body {
            name: "left_lower_arm",
            parent: Some(9),
            anchor: [0.18, 0.35, 1.28],
            hinges: vec![hinge(
                "left_elbow",
                [0.0, -1.0, -1.0],
                (-90.0, 50.0),
                0.0,
                0.0028,
            )],
            geoms: vec![
                Geom::capsule([0.19, 0.34, 1.29], [0.35, 0.18, 1.45], 0.031),
                Geom::sphere([0.36, 0.17, 1.46], 0.04),
            ],
        },
    ];
    // Gymnasium's actuator order with gears: abdomen_y, abdomen_z, abdomen_x, right hip x/z/y,
    // right knee, left hip x/z/y, left knee, right shoulder1/2, right elbow, left shoulder1/2,
    // left elbow.
    let actuators = vec![
        (1, 1, 100.0),
        (1, 0, 100.0),
        (2, 0, 100.0),
        (3, 0, 100.0),
        (3, 1, 100.0),
        (3, 2, 300.0),
        (4, 0, 200.0),
        (5, 0, 100.0),
        (5, 1, 100.0),
        (5, 2, 300.0),
        (6, 0, 200.0),
        (7, 0, 25.0),
        (7, 1, 25.0),
        (8, 0, 25.0),
        (9, 0, 25.0),
        (9, 1, 25.0),
        (10, 0, 25.0),
    ];
    SpatialModel {
        bodies,
        actuators,
        root_origin: [0.0, 0.0, 1.4],
        density: 1000.0,
        friction: 1.0,
        armature: true,
    }
}

/// HumanoidStandup's model (Gymnasium `humanoidstandup.xml`): the Humanoid's bodies, joints
/// and actuators laid out lying on the floor, the torso 0.105 m up with the head toward `-x`, the
/// legs along `+x` and the arms in their standing-model offsets (so the hands start slightly
/// below the floor, as in the file); the left hip's pitch reaches `-120` degrees.
pub(crate) fn humanoid_standup() -> SpatialModel {
    let s6 = 6.0_f64.sqrt();
    let s2 = 2.0_f64.sqrt();
    // `humanoid.xml` damps the abdomen and hips at 5; the knees, shoulders and elbows take the
    // default damping of 1.
    let hinge = |name: &'static str, axis, range, stiffness, armature| {
        let damping = if name.starts_with("abdomen") || name.contains("_hip_") {
            5.0
        } else {
            1.0
        };
        Hinge::new(name, axis, range, (stiffness, damping, armature))
    };
    let bodies = vec![
        Body {
            name: "torso",
            parent: None,
            anchor: [0.0, 0.0, 0.105],
            hinges: Vec::new(),
            geoms: vec![
                Geom::capsule([0.0, -0.07, 0.105], [0.0, 0.07, 0.105], 0.07),
                Geom::sphere([-0.15, 0.0, 0.105], 0.09),
                Geom::capsule([0.11, -0.06, 0.105], [0.11, 0.06, 0.105], 0.06),
            ],
        },
        Body {
            name: "lwaist",
            parent: Some(0),
            anchor: [0.21, 0.0, 0.17],
            hinges: vec![
                hinge("abdomen_z", [0.0, 0.0, 1.0], (-45.0, 45.0), 20.0, 0.02),
                hinge("abdomen_y", [0.0, 1.0, 0.0], (-75.0, 30.0), 10.0, 0.02),
            ],
            geoms: vec![Geom::capsule(
                [0.21, -0.06, 0.105],
                [0.21, 0.06, 0.105],
                0.06,
            )],
        },
        Body {
            name: "pelvis",
            parent: Some(1),
            anchor: [0.375, 0.0, 0.205],
            hinges: vec![hinge(
                "abdomen_x",
                [1.0, 0.0, 0.0],
                (-35.0, 35.0),
                10.0,
                0.02,
            )],
            geoms: vec![Geom::capsule(
                [0.355, -0.07, 0.105],
                [0.355, 0.07, 0.105],
                0.09,
            )],
        },
        Body {
            name: "right_thigh",
            parent: Some(2),
            anchor: [0.375, -0.1, 0.105],
            hinges: vec![
                hinge("right_hip_x", [1.0, 0.0, 0.0], (-25.0, 5.0), 10.0, 0.01),
                hinge("right_hip_z", [0.0, 0.0, 1.0], (-60.0, 35.0), 10.0, 0.01),
                hinge("right_hip_y", [0.0, 1.0, 0.0], (-110.0, 20.0), 20.0, 0.008),
            ],
            geoms: vec![Geom::capsule(
                [0.375, -0.1, 0.105],
                [0.715, -0.09, 0.105],
                0.06,
            )],
        },
        Body {
            name: "right_shin",
            parent: Some(3),
            anchor: [0.778, -0.09, 0.125],
            hinges: vec![hinge(
                "right_knee",
                [0.0, -1.0, 0.0],
                (-160.0, -2.0),
                0.0,
                0.006,
            )],
            geoms: vec![
                Geom::capsule([0.778, -0.09, 0.105], [1.078, -0.09, 0.105], 0.049),
                Geom::sphere([1.128, -0.09, 0.105], 0.075),
            ],
        },
        Body {
            name: "left_thigh",
            parent: Some(2),
            anchor: [0.375, 0.1, 0.105],
            hinges: vec![
                hinge("left_hip_x", [-1.0, 0.0, 0.0], (-25.0, 5.0), 10.0, 0.01),
                hinge("left_hip_z", [0.0, 0.0, -1.0], (-60.0, 35.0), 10.0, 0.01),
                hinge("left_hip_y", [0.0, 1.0, 0.0], (-120.0, 20.0), 20.0, 0.01),
            ],
            geoms: vec![Geom::capsule(
                [0.375, 0.1, 0.105],
                [0.715, 0.09, 0.105],
                0.06,
            )],
        },
        Body {
            name: "left_shin",
            parent: Some(5),
            anchor: [0.778, 0.09, 0.125],
            hinges: vec![hinge(
                "left_knee",
                [0.0, -1.0, 0.0],
                (-160.0, -2.0),
                1.0,
                0.006,
            )],
            geoms: vec![
                Geom::capsule([0.778, 0.09, 0.105], [1.078, 0.09, 0.105], 0.049),
                Geom::sphere([1.128, 0.09, 0.105], 0.075),
            ],
        },
        Body {
            name: "right_upper_arm",
            parent: Some(0),
            anchor: [0.0, -0.17, 0.165],
            hinges: vec![
                hinge(
                    "right_shoulder1",
                    [2.0 / s6, 1.0 / s6, 1.0 / s6],
                    (-85.0, 60.0),
                    1.0,
                    0.0068,
                ),
                hinge(
                    "right_shoulder2",
                    [0.0, -1.0 / s2, 1.0 / s2],
                    (-85.0, 60.0),
                    1.0,
                    0.0051,
                ),
            ],
            geoms: vec![Geom::capsule(
                [0.0, -0.17, 0.165],
                [0.16, -0.33, 0.005],
                0.04,
            )],
        },
        Body {
            name: "right_lower_arm",
            parent: Some(7),
            anchor: [0.18, -0.35, -0.015],
            hinges: vec![hinge(
                "right_elbow",
                [0.0, -1.0, 1.0],
                (-90.0, 50.0),
                0.0,
                0.0028,
            )],
            geoms: vec![
                Geom::capsule([0.19, -0.34, -0.005], [0.35, -0.18, 0.155], 0.031),
                Geom::sphere([0.36, -0.17, 0.165], 0.04),
            ],
        },
        Body {
            name: "left_upper_arm",
            parent: Some(0),
            anchor: [0.0, 0.17, 0.165],
            hinges: vec![
                hinge(
                    "left_shoulder1",
                    [2.0 / s6, -1.0 / s6, 1.0 / s6],
                    (-60.0, 85.0),
                    1.0,
                    0.0068,
                ),
                hinge(
                    "left_shoulder2",
                    [0.0, 1.0 / s2, 1.0 / s2],
                    (-60.0, 85.0),
                    1.0,
                    0.0051,
                ),
            ],
            geoms: vec![Geom::capsule([0.0, 0.17, 0.165], [0.16, 0.33, 0.005], 0.04)],
        },
        Body {
            name: "left_lower_arm",
            parent: Some(9),
            anchor: [0.18, 0.35, -0.015],
            hinges: vec![hinge(
                "left_elbow",
                [0.0, -1.0, -1.0],
                (-90.0, 50.0),
                0.0,
                0.0028,
            )],
            geoms: vec![
                Geom::capsule([0.19, 0.34, -0.005], [0.35, 0.18, 0.155], 0.031),
                Geom::sphere([0.36, 0.17, 0.165], 0.04),
            ],
        },
    ];
    // Gymnasium's actuator order with gears: abdomen_y, abdomen_z, abdomen_x, right hip x/z/y,
    // right knee, left hip x/z/y, left knee, right shoulder1/2, right elbow, left shoulder1/2,
    // left elbow.
    let actuators = vec![
        (1, 1, 100.0),
        (1, 0, 100.0),
        (2, 0, 100.0),
        (3, 0, 100.0),
        (3, 1, 100.0),
        (3, 2, 300.0),
        (4, 0, 200.0),
        (5, 0, 100.0),
        (5, 1, 100.0),
        (5, 2, 300.0),
        (6, 0, 200.0),
        (7, 0, 25.0),
        (7, 1, 25.0),
        (8, 0, 25.0),
        (9, 0, 25.0),
        (9, 1, 25.0),
        (10, 0, 25.0),
    ];
    SpatialModel {
        bodies,
        actuators,
        root_origin: [0.0, 0.0, 0.105],
        density: 1000.0,
        friction: 1.0,
        armature: true,
    }
}

#[cfg(test)]
mod tests {
    use super::super::locomotion::Mechanism;
    use super::*;

    #[test]
    fn building_at_a_configuration_reads_the_same_configuration_back() {
        for (name, model) in [("ant", ant()), ("humanoid", humanoid())] {
            let nq = model.nq();
            let nv = model.nv();
            let mut qpos: Vec<f64> = (0..nq).map(|i| 0.1 * (i as f64 + 1.0).sin()).collect();
            let quat = normalize([0.9, 0.1, -0.2]);
            let half = 0.3_f64;
            qpos[..7].copy_from_slice(&[
                0.2,
                -0.1,
                1.5,
                libm::cos(half),
                libm::sin(half) * quat[0],
                libm::sin(half) * quat[1],
                libm::sin(half) * quat[2],
            ]);
            let qvel: Vec<f64> = (0..nv).map(|i| 0.4 * (i as f64 * 1.3).cos()).collect();
            let sim = SpatialSim::new(&model, &qpos, &qvel, 0.002);
            for (index, (read, written)) in sim.qpos(&model).iter().zip(&qpos).enumerate() {
                assert!(
                    (read - written).abs() < 1.0e-9,
                    "{name} qpos[{index}]: {read} vs {written}"
                );
            }
            for (index, (read, written)) in sim.qvel(&model).iter().zip(&qvel).enumerate() {
                assert!(
                    (read - written).abs() < 1.0e-9,
                    "{name} qvel[{index}]: {read} vs {written}"
                );
            }
        }
    }

    #[test]
    fn models_fall_onto_the_ground_and_stay_finite() {
        for (name, model, steps) in [("ant", ant(), 400), ("humanoid", humanoid(), 400)] {
            let mut qpos = vec![0.0; model.nq()];
            qpos[..3].copy_from_slice(&model.root_origin);
            qpos[3] = 1.0;
            let mut sim = SpatialSim::new(&model, &qpos, &vec![0.0; model.nv()], 0.005);
            sim.step(&model, &vec![0.0; model.nu()], steps);
            let q = sim.qpos(&model);
            assert!(q.iter().all(|v| v.is_finite()), "{name}: {q:?}");
            assert!(
                q[2] > 0.0 && q[2] < model.root_origin[2] + 0.1,
                "{name} root z {}",
                q[2]
            );
            let quat_norm: f64 = q[3..7].iter().map(|v| v * v).sum();
            assert!((quat_norm - 1.0).abs() < 1.0e-9);
        }
    }
}
