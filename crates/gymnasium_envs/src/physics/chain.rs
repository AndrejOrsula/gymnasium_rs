//! Analytic planar multibody chains: the contact-free MuJoCo models (cart-poles, pendulums,
//! acrobots, reaching arms, point masses and the viscous-fluid swimmer) in reduced coordinates.
//!
//! # Model
//!
//! A [`Chain`] is a tree of rigid bodies in a plane, written as MuJoCo writes it: each body sits
//! at an offset in its parent's frame and carries an ordered list of joints at its frame origin,
//! each a slide along an axis or a hinge about the plane normal. Plane coordinates are `(x, z)` for
//! a vertical model (gravity along `-z`, MuJoCo hinges about `+y`, which turn bodies clockwise in
//! the plane) or `(x, y)` for a horizontal one (no in-plane gravity, hinges about `+z`, turning
//! counter-clockwise). Generalized coordinates are the joint values in model order, as MuJoCo
//! orders `qpos`, and rates match them one for one.
//!
//! # Dynamics
//!
//! Each evaluation builds the joint-space mass matrix and bias forces from body Jacobians
//! (`M = sum m Jc^T Jc + I Jphi^T Jphi + armature`), adds actuator, damping, joint-limit and fluid
//! forces, and solves for the accelerations by Cholesky factorization; fixed substeps advance
//! the state by fourth-order Runge-Kutta, MuJoCo's `RK4` integrator. Geometry masses and
//! inertias follow MuJoCo's volume-based rules for capsules, spheres and body-aligned boxes.
//!
//! Joint limits are soft and unilateral: past `range` (less `margin`) a joint feels a critically
//! damped spring with the joint's `solreflimit` time constant (MuJoCo's default 0.02 s unless the
//! model sets one), scaled by the joint's effective inertia. This approximates, and does not reproduce, MuJoCo's constraint solver. The fluid
//! forces are MuJoCo's inertia-box model (Stokes viscosity plus quadratic drag of each body's
//! equivalent inertia box). *Frozen* coordinates (a task target's position) are part of `qpos`
//! but never move. There is no MuJoCo trajectory-parity claim.
//!
//! Trace-path math calls `libm` (see [`super`]).

use gymnasium_core::{Primitive, Scene};

/// Which plane the model moves in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plane {
    /// Vertical `(x, z)`: gravity acts, hinges are about MuJoCo `+y`.
    Xz,
    /// Horizontal `(x, y)`: no in-plane gravity, hinges are about MuJoCo `+z`.
    Xy,
}

impl Plane {
    /// Planar angle per unit hinge coordinate.
    fn hinge_sign(self) -> f64 {
        match self {
            Self::Xz => -1.0,
            Self::Xy => 1.0,
        }
    }
}

/// A joint's motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum JointKind {
    /// Translation along a unit axis of the body frame.
    Slide([f64; 2]),
    /// Rotation about the plane normal at the body origin.
    Hinge,
}

/// One joint with its MuJoCo attributes.
#[derive(Clone, Debug)]
pub(crate) struct Joint {
    pub(crate) name: &'static str,
    pub(crate) kind: JointKind,
    /// MuJoCo-convention limits, or `None` for an unlimited joint.
    pub(crate) range: Option<(f64, f64)>,
    /// Distance inside the range at which the limit engages (MuJoCo's joint `margin`).
    pub(crate) margin: f64,
    pub(crate) damping: f64,
    pub(crate) armature: f64,
    /// Actuator gear, or zero for an unactuated joint.
    pub(crate) gear: f64,
    /// A frozen coordinate is part of the state but never moves.
    pub(crate) frozen: bool,
    /// Time constant of the soft limit (MuJoCo's `solreflimit[0]`).
    pub(crate) limit_time_constant: f64,
}

impl Joint {
    pub(crate) const fn slide(name: &'static str, axis: [f64; 2]) -> Self {
        Self::new(name, JointKind::Slide(axis))
    }

    pub(crate) const fn hinge(name: &'static str) -> Self {
        Self::new(name, JointKind::Hinge)
    }

    const fn new(name: &'static str, kind: JointKind) -> Self {
        Self {
            name,
            kind,
            range: None,
            margin: 0.0,
            damping: 0.0,
            armature: 0.0,
            gear: 0.0,
            frozen: false,
            limit_time_constant: LIMIT_TIME_CONSTANT,
        }
    }

    pub(crate) const fn range(mut self, low: f64, high: f64) -> Self {
        self.range = Some((low, high));
        self
    }

    pub(crate) const fn margin(mut self, margin: f64) -> Self {
        self.margin = margin;
        self
    }

    pub(crate) const fn damping(mut self, damping: f64) -> Self {
        self.damping = damping;
        self
    }

    pub(crate) const fn armature(mut self, armature: f64) -> Self {
        self.armature = armature;
        self
    }

    pub(crate) const fn gear(mut self, gear: f64) -> Self {
        self.gear = gear;
        self
    }

    pub(crate) const fn frozen(mut self) -> Self {
        self.frozen = true;
        self
    }

    /// Soften the limit to time constant `seconds` (MuJoCo's `solreflimit="seconds 1"`).
    pub(crate) const fn limit_time_constant(mut self, seconds: f64) -> Self {
        self.limit_time_constant = seconds;
        self
    }
}

/// How a geometry is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// The actuated or passive body itself.
    Body,
    /// An end effector (a fingertip, a pendulum bob, a point mass).
    Effector,
    /// A goal region.
    Target,
    /// Scenery (a rail).
    Decor,
}

/// A geometry's solid: what its mass and inertia are computed from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Solid {
    /// A capsule of radius `radius` between `from` and `to` (a sphere when they coincide).
    Capsule,
    /// A box centered between `from` and `to`, aligned with the body frame, of half-sizes
    /// `[x, y, normal]` (the two plane axes, then the plane normal).
    Cuboid([f64; 3]),
}

/// A body geometry. It is drawn as a capsule between two body-frame points; [`Solid`] says
/// which solid it weighs as.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geom {
    pub(crate) from: [f64; 2],
    pub(crate) to: [f64; 2],
    pub(crate) radius: f64,
    /// Explicit mass, or `None` for the model density times the volume.
    pub(crate) mass: Option<f64>,
    pub(crate) role: Role,
    pub(crate) solid: Solid,
}

/// One geometry's mass, moment about the plane normal through its center, and MuJoCo
/// equivalent inertia box `[along, across, normal]` with the body-frame unit `axis` of `along`.
#[derive(Clone, Copy, Debug)]
struct GeomInertia {
    mass: f64,
    moment: f64,
    box_dims: [f64; 3],
    axis: [f64; 2],
}

impl Geom {
    pub(crate) const fn capsule(from: [f64; 2], to: [f64; 2], radius: f64) -> Self {
        Self {
            from,
            to,
            radius,
            mass: None,
            role: Role::Body,
            solid: Solid::Capsule,
        }
    }

    /// A body-aligned box centered at `center` with half-sizes `[x, y, normal]`, drawn as a bar
    /// along its longer plane axis.
    pub(crate) const fn cuboid(center: [f64; 2], half: [f64; 3]) -> Self {
        let (along, radius) = if half[0] >= half[1] {
            ([half[0] - half[1], 0.0], half[1])
        } else {
            ([0.0, half[1] - half[0]], half[0])
        };
        Self {
            from: [center[0] - along[0], center[1] - along[1]],
            to: [center[0] + along[0], center[1] + along[1]],
            radius,
            mass: None,
            role: Role::Body,
            solid: Solid::Cuboid(half),
        }
    }

    pub(crate) const fn sphere(at: [f64; 2], radius: f64) -> Self {
        Self::capsule(at, at, radius)
    }

    pub(crate) const fn mass(mut self, mass: f64) -> Self {
        self.mass = Some(mass);
        self
    }

    pub(crate) const fn role(mut self, role: Role) -> Self {
        self.role = role;
        self
    }

    fn length(&self) -> f64 {
        libm::hypot(self.to[0] - self.from[0], self.to[1] - self.from[1])
    }

    fn center(&self) -> [f64; 2] {
        [
            f64::midpoint(self.from[0], self.to[0]),
            f64::midpoint(self.from[1], self.to[1]),
        ]
    }

    /// Mass, planar moment and equivalent inertia box (see [`GeomInertia`]).
    fn inertia(&self, density: f64) -> GeomInertia {
        let empty = GeomInertia {
            mass: 0.0,
            moment: 0.0,
            box_dims: [0.0; 3],
            axis: [1.0, 0.0],
        };
        match self.solid {
            Solid::Cuboid([x, y, normal]) => {
                let mass = self.mass.unwrap_or(density * 8.0 * x * y * normal);
                if mass <= 0.0 {
                    return empty;
                }
                GeomInertia {
                    mass,
                    moment: mass * (x * x + y * y) / 3.0,
                    box_dims: [2.0 * x, 2.0 * y, 2.0 * normal],
                    axis: [1.0, 0.0],
                }
            }
            Solid::Capsule => {
                let (mass, axial, perpendicular) = self.inertial(density);
                if mass <= 0.0 {
                    return empty;
                }
                // MuJoCo's box of a body with moments (Ia, Ip, Ip): each side
                // sqrt(6 (I_j + I_k - I_i) / m).
                let side = |value: f64| libm::sqrt((6.0 * value / mass).max(1.0e-15));
                let length = self.length();
                let axis = if length > 0.0 {
                    [
                        (self.to[0] - self.from[0]) / length,
                        (self.to[1] - self.from[1]) / length,
                    ]
                } else {
                    [1.0, 0.0]
                };
                GeomInertia {
                    mass,
                    moment: perpendicular,
                    box_dims: [side(2.0 * perpendicular - axial), side(axial), side(axial)],
                    axis,
                }
            }
        }
    }

    /// Capsule mass and principal moments `(axial, perpendicular)` about the center, MuJoCo's
    /// capsule rule: a cylinder of the segment's length plus two hemispherical caps.
    fn inertial(&self, density: f64) -> (f64, f64, f64) {
        use std::f64::consts::PI;

        let (r, h) = (self.radius, self.length());
        let sphere_volume = 4.0 / 3.0 * PI * r * r * r;
        let cylinder_volume = PI * r * r * h;
        let volume = sphere_volume + cylinder_volume;
        let mass = self.mass.unwrap_or(density * volume);
        if mass <= 0.0 || volume <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let sphere_mass = mass * sphere_volume / volume;
        let cylinder_mass = mass - sphere_mass;
        let axial = cylinder_mass * r * r / 2.0 + sphere_mass * 2.0 * r * r / 5.0;
        let perpendicular = cylinder_mass * (3.0 * r * r + h * h) / 12.0
            + sphere_mass * (2.0 * r * r / 5.0 + h * h / 4.0 + 3.0 * h * r / 8.0);
        (mass, axial, perpendicular)
    }
}

/// One rigid body.
#[derive(Clone, Debug)]
pub(crate) struct Body {
    pub(crate) name: &'static str,
    /// Parent body, or `None` for a body on the world.
    pub(crate) parent: Option<usize>,
    /// Origin in the parent's (or the world's) frame.
    pub(crate) offset: [f64; 2],
    /// Joints at the body origin, applied in order.
    pub(crate) joints: Vec<Joint>,
    pub(crate) geoms: Vec<Geom>,
}

impl Body {
    pub(crate) fn new(
        name: &'static str,
        parent: Option<usize>,
        offset: [f64; 2],
        joints: Vec<Joint>,
        geoms: Vec<Geom>,
    ) -> Self {
        Self {
            name,
            parent,
            offset,
            joints,
            geoms,
        }
    }
}

/// A body's lumped inertial properties in its own frame.
#[derive(Clone, Copy, Debug)]
struct Inertial {
    mass: f64,
    com: [f64; 2],
    /// Moment about the plane normal through the center of mass.
    inertia: f64,
    /// MuJoCo's equivalent inertia box `[along, across, normal]` of the heaviest geometry, and
    /// that geometry's unit axis in the body frame.
    box_dims: [f64; 3],
    axis: [f64; 2],
}

/// The fluid a model moves through (MuJoCo's `density` and `viscosity` options).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fluid {
    pub(crate) density: f64,
    pub(crate) viscosity: f64,
}

/// A planar multibody model; see the module docs.
#[derive(Clone, Debug)]
pub struct Chain {
    pub(crate) plane: Plane,
    pub(crate) bodies: Vec<Body>,
    /// Massless world geometry drawn behind the bodies (rails, targets).
    pub(crate) scenery: Vec<Geom>,
    pub(crate) gravity: f64,
    pub(crate) fluid: Option<Fluid>,
    /// `qpos` indices the camera follows; drawing zeroes them.
    pub(crate) tracked: Vec<usize>,
    inertials: Vec<Inertial>,
    /// Index of each body's first joint.
    first_joint: Vec<usize>,
    /// The coordinates that move each body (its own and its ancestors' joints), ascending: the
    /// only nonzero columns of its Jacobians.
    dependencies: Vec<Vec<usize>>,
}

/// Soft joint-limit time constant, MuJoCo's default `solref`.
const LIMIT_TIME_CONSTANT: f64 = 0.02;

impl Chain {
    /// Assemble a model; bodies must be listed parents first.
    pub(crate) fn new(
        name: &'static str,
        plane: Plane,
        bodies: Vec<Body>,
        scenery: Vec<Geom>,
        gravity: f64,
        fluid: Option<Fluid>,
    ) -> Self {
        let density = 1000.0;
        let mut first_joint = Vec::with_capacity(bodies.len());
        let mut count = 0;
        for (index, body) in bodies.iter().enumerate() {
            assert!(
                body.parent.is_none_or(|parent| parent < index),
                "{name}: body {} is listed before its parent",
                body.name
            );
            first_joint.push(count);
            count += body.joints.len();
        }
        let inertials = bodies
            .iter()
            .map(|body| Self::lump(body, density))
            .collect();
        let mut dependencies: Vec<Vec<usize>> = Vec::with_capacity(bodies.len());
        for (index, body) in bodies.iter().enumerate() {
            let mut own = body
                .parent
                .map_or_else(Vec::new, |parent| dependencies[parent].clone());
            own.extend(first_joint[index]..first_joint[index] + body.joints.len());
            dependencies.push(own);
        }
        Self {
            plane,
            bodies,
            scenery,
            gravity,
            fluid,
            tracked: Vec::new(),
            inertials,
            first_joint,
            dependencies,
        }
    }

    /// Follow `qpos` indices with the camera.
    pub(crate) fn tracking(mut self, coordinates: &[usize]) -> Self {
        self.tracked = coordinates.to_vec();
        self
    }

    fn lump(body: &Body, density: f64) -> Inertial {
        let mut mass = 0.0;
        let mut com = [0.0, 0.0];
        let parts: Vec<_> = body
            .geoms
            .iter()
            .map(|geom| (geom, geom.inertia(density)))
            .collect();
        for (geom, part) in &parts {
            let c = geom.center();
            mass += part.mass;
            com[0] += part.mass * c[0];
            com[1] += part.mass * c[1];
        }
        if mass > 0.0 {
            com = [com[0] / mass, com[1] / mass];
        }
        let mut inertia = 0.0;
        for (geom, part) in &parts {
            let c = geom.center();
            let (dx, dy) = (c[0] - com[0], c[1] - com[1]);
            inertia += part.moment + part.mass * (dx * dx + dy * dy);
        }
        // The fluid sees the heaviest geometry's box (every fluid model here has one massive
        // geometry per body, where this is MuJoCo's body box exactly).
        let (box_dims, axis) = parts
            .iter()
            .filter(|(_, part)| part.mass > 0.0)
            .max_by(|a, b| a.1.mass.total_cmp(&b.1.mass))
            .map_or(([0.0; 3], [1.0, 0.0]), |(_, part)| {
                (part.box_dims, part.axis)
            });
        Inertial {
            mass,
            com,
            inertia,
            box_dims,
            axis,
        }
    }

    /// Every joint in `qpos` order.
    pub(crate) fn joints(&self) -> impl Iterator<Item = &Joint> + '_ {
        self.bodies.iter().flat_map(|body| body.joints.iter())
    }

    pub(crate) fn nq(&self) -> usize {
        self.joints().count()
    }

    pub(crate) fn nu(&self) -> usize {
        self.joints().filter(|joint| joint.gear != 0.0).count()
    }

    /// World frames of every body at `qpos` with zero rates.
    pub(crate) fn frames(&self, qpos: &[f64]) -> Vec<Frame> {
        self.kinematics(qpos, &vec![0.0; qpos.len()])
    }

    /// The world position of body-frame point `local` on body `body` at `qpos`.
    pub(crate) fn point(&self, qpos: &[f64], body: usize, local: [f64; 2]) -> [f64; 2] {
        self.frames(qpos)[body].apply(local)
    }

    /// World frames of every body at `q` moving at rates `qd`.
    pub(crate) fn kinematics(&self, q: &[f64], qd: &[f64]) -> Vec<Frame> {
        let n = q.len();
        let sign = self.plane.hinge_sign();
        let mut frames: Vec<Frame> = Vec::with_capacity(self.bodies.len());
        for (index, body) in self.bodies.iter().enumerate() {
            let mut frame = match body.parent {
                Some(parent) => frames[parent].clone(),
                None => Frame::world(n),
            };
            frame.translate(body.offset);
            for (offset, joint) in body.joints.iter().enumerate() {
                let k = self.first_joint[index] + offset;
                match joint.kind {
                    JointKind::Hinge => {
                        frame.angle += sign * q[k];
                        frame.omega += sign * qd[k];
                        frame.jphi[k] += sign;
                    }
                    JointKind::Slide(axis) => {
                        let ax = rotate(frame.angle, axis);
                        let disp = [ax[0] * q[k], ax[1] * q[k]];
                        frame.translate_world(disp);
                        let perp_ax = perp(ax);
                        for axis_index in 0..2 {
                            frame.velocity[axis_index] += ax[axis_index] * qd[k];
                            frame.bias[axis_index] +=
                                2.0 * frame.omega * perp_ax[axis_index] * qd[k];
                        }
                        frame.jo[k][0] += ax[0];
                        frame.jo[k][1] += ax[1];
                    }
                }
            }
            frames.push(frame);
        }
        frames
    }

    /// Accelerations and joint-limit forces at `q`, `qd` under actuator controls `ctrl`.
    fn accelerations(&self, q: &[f64], qd: &[f64], ctrl: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = q.len();
        let frames = self.kinematics(q, qd);
        let mut mass = vec![0.0; n * n];
        let mut rhs = vec![0.0; n];
        let gravity = match self.plane {
            Plane::Xz => [0.0, -self.gravity],
            Plane::Xy => [0.0, 0.0],
        };
        // The center-of-mass Jacobian columns of one body, for its moving coordinates only.
        let mut columns: Vec<[f64; 2]> = Vec::with_capacity(n);
        for ((frame, inertial), moving) in
            frames.iter().zip(&self.inertials).zip(&self.dependencies)
        {
            if inertial.mass <= 0.0 {
                continue;
            }
            // The center of mass relative to the frame origin, and its motion.
            let r = rotate(frame.angle, inertial.com);
            let pr = perp(r);
            let omega = frame.omega;
            let velocity = [
                frame.velocity[0] + omega * pr[0],
                frame.velocity[1] + omega * pr[1],
            ];
            let bias = [
                frame.bias[0] - omega * omega * r[0],
                frame.bias[1] - omega * omega * r[1],
            ];
            columns.clear();
            columns.extend(moving.iter().map(|&k| {
                let (jo, rate) = (frame.jo[k], frame.jphi[k]);
                [jo[0] + rate * pr[0], jo[1] + rate * pr[1]]
            }));
            let load = [
                inertial.mass * (gravity[0] - bias[0]),
                inertial.mass * (gravity[1] - bias[1]),
            ];
            for (a, &i) in moving.iter().enumerate() {
                for (b, &j) in moving.iter().enumerate() {
                    mass[i * n + j] += inertial.mass * dot(columns[a], columns[b])
                        + inertial.inertia * frame.jphi[i] * frame.jphi[j];
                }
                rhs[i] += dot(columns[a], load);
            }
            if let Some(fluid) = self.fluid {
                let (force, torque) = fluid_force(fluid, inertial, frame, velocity);
                for (a, &i) in moving.iter().enumerate() {
                    rhs[i] += dot(columns[a], force) + frame.jphi[i] * torque;
                }
            }
        }
        let mut actuator = 0;
        for (k, joint) in self.joints().enumerate() {
            mass[k * n + k] += joint.armature;
            rhs[k] -= joint.damping * qd[k];
            if joint.gear != 0.0 {
                rhs[k] += joint.gear * ctrl[actuator];
                actuator += 1;
            }
            if joint.frozen {
                for other in 0..n {
                    mass[k * n + other] = 0.0;
                    mass[other * n + k] = 0.0;
                }
                mass[k * n + k] = 1.0;
                rhs[k] = 0.0;
            }
        }
        let factor = cholesky(&mass, n);
        let mut limits = vec![0.0; n];
        for (k, joint) in self.joints().enumerate() {
            let Some((low, high)) = joint.range else {
                continue;
            };
            if joint.frozen {
                continue;
            }
            let upper = q[k] - (high - joint.margin);
            let lower = (low + joint.margin) - q[k];
            if upper <= 0.0 && lower <= 0.0 {
                continue;
            }
            let mut unit = vec![0.0; n];
            unit[k] = 1.0;
            let effective = 1.0 / solve(&factor, n, &unit)[k];
            let tau = joint.limit_time_constant;
            let (stiffness, damping) = (1.0 / (tau * tau), 2.0 / tau);
            limits[k] = if upper > 0.0 {
                (effective * (-stiffness * upper - damping * qd[k])).min(0.0)
            } else {
                (effective * (stiffness * lower - damping * qd[k])).max(0.0)
            };
            rhs[k] += limits[k];
        }
        (solve(&factor, n, &rhs), limits)
    }

    /// Whole-model center of mass in plane coordinates.
    fn center_of_mass_planar(&self, qpos: &[f64]) -> [f64; 2] {
        let frames = self.frames(qpos);
        let (mut total, mut c) = (0.0, [0.0, 0.0]);
        for (frame, inertial) in frames.iter().zip(&self.inertials) {
            let p = frame.apply(inertial.com);
            total += inertial.mass;
            c[0] += inertial.mass * p[0];
            c[1] += inertial.mass * p[1];
        }
        if total > 0.0 {
            [c[0] / total, c[1] / total]
        } else {
            c
        }
    }
}

/// MuJoCo's inertia-box fluid force on one body: world force at the center of mass and torque
/// about the plane normal.
fn fluid_force(
    fluid: Fluid,
    inertial: &Inertial,
    frame: &Frame,
    velocity: [f64; 2],
) -> ([f64; 2], f64) {
    use std::f64::consts::PI;

    let [along_dim, across_dim, normal_dim] = inertial.box_dims;
    let along = rotate(frame.angle, inertial.axis);
    let across = perp(along);
    let (v_along, v_across, omega) = (dot(velocity, along), dot(velocity, across), frame.omega);
    let diameter = (along_dim + across_dim + normal_dim) / 3.0;
    let linear = 3.0 * PI * diameter * fluid.viscosity;
    let f_along =
        -linear * v_along - 0.5 * fluid.density * across_dim * normal_dim * v_along.abs() * v_along;
    let f_across = -linear * v_across
        - 0.5 * fluid.density * along_dim * normal_dim * v_across.abs() * v_across;
    let torque = -PI * diameter * diameter * diameter * fluid.viscosity * omega
        - fluid.density * normal_dim * (quartic(along_dim) + quartic(across_dim)) / 64.0
            * omega.abs()
            * omega;
    (
        [
            f_along * along[0] + f_across * across[0],
            f_along * along[1] + f_across * across[1],
        ],
        torque,
    )
}

/// A body frame's world pose, motion, velocity-product (bias) acceleration and Jacobians.
#[derive(Clone, Debug)]
pub(crate) struct Frame {
    /// Counter-clockwise plane angle.
    pub(crate) angle: f64,
    omega: f64,
    pub(crate) origin: [f64; 2],
    velocity: [f64; 2],
    /// Origin acceleration at zero joint accelerations.
    bias: [f64; 2],
    /// Origin Jacobian, one column per coordinate.
    jo: Vec<[f64; 2]>,
    /// Angle Jacobian.
    jphi: Vec<f64>,
}

impl Frame {
    fn world(n: usize) -> Self {
        Self {
            angle: 0.0,
            omega: 0.0,
            origin: [0.0, 0.0],
            velocity: [0.0, 0.0],
            bias: [0.0, 0.0],
            jo: vec![[0.0, 0.0]; n],
            jphi: vec![0.0; n],
        }
    }

    pub(crate) fn apply(&self, local: [f64; 2]) -> [f64; 2] {
        let d = rotate(self.angle, local);
        [self.origin[0] + d[0], self.origin[1] + d[1]]
    }

    /// Counter-clockwise plane angular velocity.
    pub(crate) fn omega(&self) -> f64 {
        self.omega
    }

    /// World velocity of body-frame point `local`.
    pub(crate) fn velocity_at(&self, local: [f64; 2]) -> [f64; 2] {
        let arm = perp(rotate(self.angle, local));
        [
            self.velocity[0] + self.omega * arm[0],
            self.velocity[1] + self.omega * arm[1],
        ]
    }

    /// World vector `v` in body-frame components.
    pub(crate) fn to_local(&self, v: [f64; 2]) -> [f64; 2] {
        rotate(-self.angle, v)
    }

    /// Move the origin by body-frame offset `local`.
    fn translate(&mut self, local: [f64; 2]) {
        self.translate_world(rotate(self.angle, local));
    }

    /// Move the origin rigidly by world displacement `d`.
    fn translate_world(&mut self, d: [f64; 2]) {
        let p = perp(d);
        for axis in 0..2 {
            self.origin[axis] += d[axis];
            self.velocity[axis] += self.omega * p[axis];
            self.bias[axis] -= self.omega * self.omega * d[axis];
        }
        for (column, rate) in self.jo.iter_mut().zip(&self.jphi) {
            column[0] += rate * p[0];
            column[1] += rate * p[1];
        }
    }
}

/// `x^4` by plain multiplication, identical on every target.
fn quartic(x: f64) -> f64 {
    let square = x * x;
    square * square
}

fn rotate(angle: f64, v: [f64; 2]) -> [f64; 2] {
    let (sin, cos) = (libm::sin(angle), libm::cos(angle));
    [cos * v[0] - sin * v[1], sin * v[0] + cos * v[1]]
}

fn perp(v: [f64; 2]) -> [f64; 2] {
    [-v[1], v[0]]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// Lower Cholesky factor of the symmetric positive-definite `n x n` matrix `a` (row-major).
fn cholesky(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j {
                libm::sqrt(sum.max(1.0e-12))
            } else {
                sum / l[j * n + j]
            };
        }
    }
    l
}

/// Solve `L L^T x = b`.
fn solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in i + 1..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    x
}

/// A live chain: its state and fixed substep.
#[derive(Clone, Debug)]
pub struct ChainSim {
    pub(crate) qpos: Vec<f64>,
    pub(crate) qvel: Vec<f64>,
    substep_dt: f64,
}

impl ChainSim {
    /// Joint-limit generalized forces at the current state (MuJoCo's `qfrc_constraint` for a
    /// model whose only constraints are joint limits).
    pub(crate) fn constraint_forces(&self, model: &Chain) -> Vec<f64> {
        model
            .accelerations(&self.qpos, &self.qvel, &vec![0.0; model.nu()])
            .1
    }
}

impl super::locomotion::Mechanism for Chain {
    type Sim = ChainSim;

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
        self.joints()
            .enumerate()
            .filter(|(_, joint)| !joint.frozen)
            .filter_map(|(index, joint)| Some((index, joint.range?)))
            .collect()
    }

    fn build(&self, qpos: &[f64], qvel: &[f64], substep_dt: f64) -> ChainSim {
        let qvel = self
            .joints()
            .zip(qvel)
            .map(|(joint, rate)| if joint.frozen { 0.0 } else { *rate })
            .collect();
        ChainSim {
            qpos: qpos.to_vec(),
            qvel,
            substep_dt,
        }
    }

    fn step(&self, sim: &mut ChainSim, ctrl: &[f64], substeps: usize) {
        let n = sim.qpos.len();
        let h = sim.substep_dt;
        for _ in 0..substeps {
            let (q0, v0) = (sim.qpos.clone(), sim.qvel.clone());
            let eval = |q: &[f64], v: &[f64]| self.accelerations(q, v, ctrl).0;
            let shifted = |base: &[f64], rate: &[f64], scale: f64| -> Vec<f64> {
                base.iter().zip(rate).map(|(b, r)| b + scale * r).collect()
            };
            let a1 = eval(&q0, &v0);
            let (q2, v2) = (shifted(&q0, &v0, 0.5 * h), shifted(&v0, &a1, 0.5 * h));
            let a2 = eval(&q2, &v2);
            let (q3, v3) = (shifted(&q0, &v2, 0.5 * h), shifted(&v0, &a2, 0.5 * h));
            let a3 = eval(&q3, &v3);
            let (q4, v4) = (shifted(&q0, &v3, h), shifted(&v0, &a3, h));
            let a4 = eval(&q4, &v4);
            for k in 0..n {
                sim.qpos[k] = q0[k] + h / 6.0 * (v0[k] + 2.0 * v2[k] + 2.0 * v3[k] + v4[k]);
                sim.qvel[k] = v0[k] + h / 6.0 * (a1[k] + 2.0 * a2[k] + 2.0 * a3[k] + a4[k]);
            }
        }
    }

    fn qpos(&self, sim: &ChainSim) -> Vec<f64> {
        sim.qpos.clone()
    }

    fn qvel(&self, sim: &ChainSim) -> Vec<f64> {
        sim.qvel.clone()
    }

    fn center_of_mass(&self, sim: &ChainSim) -> [f64; 3] {
        let c = self.center_of_mass_planar(&sim.qpos);
        match self.plane {
            Plane::Xz => [c[0], 0.0, c[1]],
            Plane::Xy => [c[0], c[1], 0.0],
        }
    }

    fn describe(&self, qpos: &[f64]) -> String {
        self.joints()
            .zip(qpos)
            .map(|(joint, value)| format!("{}={value:.3}", joint.name))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn contact_strip(&self, _sim: &ChainSim) -> String {
        // Contact-free models: one `.` per body.
        ".".repeat(self.bodies.len())
    }

    /// Draw the scenery and every geometry at `qpos` with the tracked coordinates zeroed, so the
    /// camera follows them and the drawing uses only what observations carry.
    fn scene(&self, qpos: &[f64], view: (f64, f64), aspect: f32) -> Scene {
        use crate::classic_control::visual;

        let mut qpos = qpos.to_vec();
        for &index in &self.tracked {
            qpos[index] = 0.0;
        }
        let frames = self.frames(&qpos);
        let (bottom, top) = view;
        let scale = (2.0 / (top - bottom)) as f32;
        let to_scene = |p: [f64; 2]| {
            (
                (p[0] as f32 * scale / aspect).clamp(-1.0, 1.0),
                (-1.0 + (p[1] - bottom) as f32 * scale).clamp(-1.0, 1.0),
            )
        };
        let mut primitives = Vec::new();
        let mut draw = |geom: &Geom, place: &dyn Fn([f64; 2]) -> [f64; 2], fallback| {
            let color = match geom.role {
                Role::Body => fallback,
                Role::Effector => visual::ACCENT_ORANGE,
                Role::Target => visual::GOAL_GREEN,
                Role::Decor => visual::TRACK_GREY,
            };
            let (x1, y1) = to_scene(place(geom.from));
            let (x2, y2) = to_scene(place(geom.to));
            let width = (2.0 * geom.radius as f32 * scale).max(0.004);
            if geom.from != geom.to {
                primitives.push(Primitive::Line {
                    x1,
                    y1,
                    x2,
                    y2,
                    width,
                    color,
                });
                primitives.push(Primitive::Circle {
                    x: x2,
                    y: y2,
                    radius: 0.5 * width,
                    color,
                });
            }
            primitives.push(Primitive::Circle {
                x: x1,
                y: y1,
                radius: 0.5 * width,
                color,
            });
        };
        for geom in &self.scenery {
            draw(geom, &|p| p, visual::TRACK_GREY);
        }
        // Goal regions first, so the bodies reaching for them draw on top.
        for targets in [true, false] {
            for (frame, body) in frames.iter().zip(&self.bodies) {
                for geom in &body.geoms {
                    if (geom.role == Role::Target) == targets {
                        draw(geom, &|p| frame.apply(p), visual::BODY_BLUE);
                    }
                }
            }
        }
        for (frame, body) in frames.iter().zip(&self.bodies) {
            if body
                .joints
                .iter()
                .any(|joint| joint.kind == JointKind::Hinge)
            {
                let (x, y) = to_scene(frame.origin);
                let radius = body
                    .geoms
                    .first()
                    .map_or(0.01, |geom| 0.35 * 2.0 * geom.radius as f32 * scale)
                    .max(0.006);
                primitives.push(Primitive::Circle {
                    x,
                    y,
                    radius,
                    color: visual::PIVOT_DARK,
                });
            }
        }
        Scene {
            primitives,
            aspect_ratio: aspect,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::locomotion::Mechanism;
    use super::*;

    /// A frictionless point mass on a massless rod: the small-angle period is `2 pi sqrt(l/g)`.
    fn pendulum(plane: Plane) -> Chain {
        Chain::new(
            "pendulum",
            plane,
            vec![Body::new(
                "bob",
                None,
                [0.0, 0.0],
                vec![Joint::hinge("hinge")],
                vec![Geom::sphere([0.0, -1.0], 1.0e-3).mass(1.0)],
            )],
            Vec::new(),
            9.81,
            None,
        )
    }

    #[test]
    fn a_hanging_point_pendulum_keeps_its_period_and_energy() {
        let model = pendulum(Plane::Xz);
        let mut sim = model.build(&[0.05], &[0.0], 0.001);
        let period = 2.0 * std::f64::consts::PI * (1.0_f64 / 9.81).sqrt();
        let steps = (period / 0.001).round() as usize;
        model.step(&mut sim, &[], steps);
        assert!((sim.qpos[0] - 0.05).abs() < 2.0e-4, "{:?}", sim.qpos);
        // Hinges about +y turn clockwise in (x, z): positive q swings the hanging bob to -x.
        let bob = model.point(&[0.3], 0, [0.0, -1.0]);
        assert!(bob[0] < 0.0 && bob[1] < 0.0, "{bob:?}");
    }

    #[test]
    fn a_horizontal_model_feels_no_gravity_and_turns_counter_clockwise() {
        let model = pendulum(Plane::Xy);
        let mut sim = model.build(&[0.3], &[0.0], 0.01);
        model.step(&mut sim, &[], 100);
        assert!((sim.qpos[0] - 0.3).abs() < 1.0e-12);
        let tip = model.point(&[std::f64::consts::FRAC_PI_2], 0, [1.0, 0.0]);
        assert!(tip[0].abs() < 1.0e-12 && (tip[1] - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn a_cart_pole_conserves_momentum_and_energy_without_damping() {
        let model = Chain::new(
            "cartpole",
            Plane::Xz,
            vec![
                Body::new(
                    "cart",
                    None,
                    [0.0, 0.0],
                    vec![Joint::slide("slider", [1.0, 0.0])],
                    vec![Geom::capsule([-0.1, 0.0], [0.1, 0.0], 0.1)],
                ),
                Body::new(
                    "pole",
                    Some(0),
                    [0.0, 0.0],
                    vec![Joint::hinge("hinge")],
                    vec![Geom::capsule([0.0, 0.0], [0.0, 0.6], 0.049)],
                ),
            ],
            Vec::new(),
            9.81,
            None,
        );
        let energy = |sim: &ChainSim| {
            // Kinetic energy of every body, potential from the center of mass.
            let frames = model.kinematics(&sim.qpos, &sim.qvel);
            let mut kinetic = 0.0;
            let mut momentum = 0.0;
            for (frame, inertial) in frames.iter().zip(&model.inertials) {
                let v = frame.velocity_at(inertial.com);
                kinetic += 0.5 * inertial.mass * dot(v, v)
                    + 0.5 * inertial.inertia * frame.omega * frame.omega;
                momentum += inertial.mass * v[0];
            }
            let height = model.center_of_mass_planar(&sim.qpos)[1];
            let total_mass: f64 = model.inertials.iter().map(|i| i.mass).sum();
            (kinetic + total_mass * 9.81 * height, momentum)
        };
        let mut sim = model.build(&[0.0, 0.4], &[0.0, 0.0], 0.005);
        let (e0, p0) = energy(&sim);
        model.step(&mut sim, &[], 400);
        let (e1, p1) = energy(&sim);
        assert!((e1 - e0).abs() < 1.0e-6 * e0.abs().max(1.0), "{e0} -> {e1}");
        assert!((p1 - p0).abs() < 1.0e-6, "{p0} -> {p1}");
    }

    #[test]
    fn capsule_inertia_matches_the_closed_form_limits() {
        // A thin rod: m h^2 / 12.
        let rod = Geom::capsule([0.0, 0.0], [1.0, 0.0], 1.0e-4).mass(2.0);
        let (_, _, perpendicular) = rod.inertial(1000.0);
        assert!((perpendicular - 2.0 / 12.0).abs() < 1.0e-4);
        // A sphere: 2/5 m r^2.
        let ball = Geom::sphere([0.0, 0.0], 0.5).mass(3.0);
        let (_, axial, perpendicular) = ball.inertial(1000.0);
        assert!((axial - 0.3).abs() < 1.0e-12 && (perpendicular - 0.3).abs() < 1.0e-12);
        // Density-derived capsule mass: pi r^2 (h + 4 r / 3).
        let (mass, _, _) = Geom::capsule([0.0, 0.0], [0.0, 0.6], 0.045).inertial(1000.0);
        let expected = 1000.0 * std::f64::consts::PI * 0.045 * 0.045 * (0.6 + 0.06);
        assert!((mass - expected).abs() < 1.0e-9);
    }

    #[test]
    fn cuboid_inertia_and_box_match_the_solid() {
        let plate = Geom::cuboid([0.0, 0.5], [0.001, 0.05, 0.01]).mass(0.01);
        let part = plate.inertia(1000.0);
        assert!(
            (part.moment - 0.01 * (0.001_f64.powi(2) + 0.05_f64.powi(2)) / 3.0).abs() < 1.0e-15
        );
        assert_eq!(part.box_dims, [0.002, 0.1, 0.02]);
        // Drawn along its longer plane axis, centered where it was placed.
        assert!(plate.from[0] == 0.0 && plate.to[0] == 0.0);
        assert!((plate.center()[1] - 0.5).abs() < 1.0e-15);
        // A capsule's box recovers a solid whose principal moments are the capsule's.
        let rod = Geom::capsule([0.0, 0.0], [1.0, 0.0], 0.1).mass(2.0);
        let (_, axial, perpendicular) = rod.inertial(1000.0);
        let [a, b, c] = rod.inertia(1000.0).box_dims;
        assert!((2.0 * (b * b + c * c) / 12.0 - axial).abs() < 1.0e-12);
        assert!((2.0 * (a * a + c * c) / 12.0 - perpendicular).abs() < 1.0e-12);
    }

    #[test]
    fn body_point_velocities_follow_the_rates() {
        // A unit rod turning at 2 rad/s about the origin of a horizontal plane.
        let model = pendulum(Plane::Xy);
        let frames = model.kinematics(&[0.0], &[2.0]);
        let v = frames[0].velocity_at([1.0, 0.0]);
        assert!(
            v[0].abs() < 1.0e-12 && (v[1] - 2.0).abs() < 1.0e-12,
            "{v:?}"
        );
        assert!((frames[0].omega() - 2.0).abs() < 1.0e-12);
        let quarter = model.kinematics(&[std::f64::consts::FRAC_PI_2], &[0.0]);
        let local = quarter[0].to_local([0.0, 1.0]);
        assert!((local[0] - 1.0).abs() < 1.0e-12 && local[1].abs() < 1.0e-12);
    }

    #[test]
    fn soft_limits_stop_a_driven_slide_near_its_range() {
        let model = Chain::new(
            "slider",
            Plane::Xy,
            vec![Body::new(
                "mass",
                None,
                [0.0, 0.0],
                vec![
                    Joint::slide("x", [1.0, 0.0])
                        .range(-0.3, 0.3)
                        .damping(1.0)
                        .gear(5.0),
                ],
                vec![Geom::sphere([0.0, 0.0], 0.01).mass(0.3)],
            )],
            Vec::new(),
            0.0,
            None,
        );
        let mut sim = model.build(&[0.0], &[0.0], 0.005);
        model.step(&mut sim, &[1.0], 1000);
        assert!(
            sim.qpos[0] > 0.29 && sim.qpos[0] < 0.32,
            "limit failed: {:?}",
            sim.qpos
        );
        let force = sim.constraint_forces(&model)[0];
        assert!(force < -4.0, "the limit should carry the push: {force}");
    }

    #[test]
    fn frozen_coordinates_never_move() {
        let model = Chain::new(
            "target",
            Plane::Xz,
            vec![Body::new(
                "target",
                None,
                [0.0, 0.0],
                vec![
                    Joint::slide("target_x", [1.0, 0.0]).frozen(),
                    Joint::slide("target_z", [0.0, 1.0]).frozen(),
                ],
                vec![Geom::sphere([0.0, 0.0], 0.05).mass(0.0)],
            )],
            Vec::new(),
            9.81,
            None,
        );
        let mut sim = model.build(&[0.1, 0.2], &[1.0, 1.0], 0.01);
        model.step(&mut sim, &[], 50);
        assert_eq!(sim.qpos, vec![0.1, 0.2]);
        assert_eq!(sim.qvel, vec![0.0, 0.0]);
    }
}
