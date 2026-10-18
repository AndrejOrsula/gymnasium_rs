//! Private, owned Rapier state for one 2D environment instance.

use rapier2d_f64::math::Vector;
use rapier2d_f64::prelude::{
    BroadPhaseBvh, CCDSolver, ColliderSet, ImpulseJointSet, IntegrationParameters, IslandManager,
    MultibodyJointSet, NarrowPhase, PhysicsPipeline, RigidBodySet, SoftBodySet,
};

/// Owns the solver state for one fixed-step 2D physics environment.
///
/// The simulation state is per environment instance. Solver settings and pipeline state remain
/// private, while tasks can construct and inspect bodies, colliders, joints, and contacts.
pub(super) struct PhysicsWorld {
    pub(super) gravity: Vector,
    integration_parameters: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    pub(super) narrow_phase: NarrowPhase,
    pub(super) bodies: RigidBodySet,
    pub(super) colliders: ColliderSet,
    pub(super) impulse_joints: ImpulseJointSet,
    pub(super) multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
}

impl std::fmt::Debug for PhysicsWorld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhysicsWorld")
            .field("gravity", &self.gravity)
            .field("bodies", &self.bodies.len())
            .field("colliders", &self.colliders.len())
            .finish_non_exhaustive()
    }
}

impl PhysicsWorld {
    /// Create an isolated physics world with a fixed, finite, positive timestep.
    pub(super) fn new(gravity: Vector, dt: f64) -> Self {
        assert!(
            dt.is_finite() && dt > 0.0,
            "physics timestep must be finite and positive"
        );

        Self::with_integration_parameters(
            gravity,
            IntegrationParameters {
                dt,
                ..IntegrationParameters::default()
            },
        )
    }

    /// Create an isolated physics world with task-specific solver parameters.
    pub(super) fn with_integration_parameters(
        gravity: Vector,
        integration_parameters: IntegrationParameters,
    ) -> Self {
        assert!(
            integration_parameters.dt.is_finite() && integration_parameters.dt > 0.0,
            "physics timestep must be finite and positive"
        );

        Self {
            gravity,
            integration_parameters,
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
        }
    }

    /// Advance the world by exactly one configured timestep without event callbacks.
    pub(super) fn step(&mut self) {
        self.pipeline.step(
            self.gravity,
            &self.integration_parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
    }
}

#[cfg(test)]
mod tests {
    use rapier2d_f64::math::Vector;
    use rapier2d_f64::prelude::{ColliderBuilder, RigidBodyBuilder};

    use super::PhysicsWorld;

    #[test]
    fn fixed_step_applies_gravity_once() {
        let dt = 0.01;
        let gravity = Vector::new(0.0, -9.81);
        let mut world = PhysicsWorld::new(gravity, dt);
        let body = world.bodies.insert(RigidBodyBuilder::dynamic());
        world
            .colliders
            .insert_with_parent(ColliderBuilder::ball(0.5), body, &mut world.bodies);

        world.step();

        let body = &world.bodies[body];
        assert!((body.linvel().y - gravity.y * dt).abs() < 1.0e-12);
        assert!(body.translation().y < 0.0);
    }

    #[test]
    fn free_flight_state_remains_finite() {
        let mut world = PhysicsWorld::new(Vector::new(0.0, -9.81), 1.0 / 120.0);
        let body = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(2.0, 8.0))
                .linvel(Vector::new(-1.5, 0.25)),
        );
        world
            .colliders
            .insert_with_parent(ColliderBuilder::ball(0.5), body, &mut world.bodies);

        for _ in 0..120 {
            world.step();
            let body = &world.bodies[body];
            assert!(body.translation().x.is_finite());
            assert!(body.translation().y.is_finite());
            assert!(body.linvel().x.is_finite());
            assert!(body.linvel().y.is_finite());
        }
    }
}
