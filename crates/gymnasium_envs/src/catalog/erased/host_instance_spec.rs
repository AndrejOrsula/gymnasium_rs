//! Instance-spec derivation rules for erased host rows.

use gymnasium_core::{EnvSpec, GymnasiumResult};

use crate::classic_control::{
    AcrobotEnv, BallBeamEnv, CartPoleEnv, CartPoleSwingUpEnv, DoubleCartPoleEnv, FlappyEnv,
    FurutaPendulumEnv, MountainCarContinuousEnv, MountainCarEnv, PendulumEnv, PointMassEnv,
    Quadrotor2DEnv,
};
#[cfg(feature = "rapier")]
use crate::physics::{LanderContinuousEnv, LanderEnv, PusherEnv, ReacherEnv};
use crate::toy_text::{BlackjackEnv, CliffWalkingEnv, FrozenLakeEnv, GridWorldEnv, TaxiEnv};

/// How a constructed host environment derives its instance spec from the registered template.
///
/// The default is the template unchanged, which is truthful for a row whose parameters never
/// change a published spec field. Rows whose parameters do (the integration step sets the
/// decision interval) override it with their own `instance_spec_from` derivation.
pub(in crate::catalog) trait HostInstanceSpec {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        Ok(spec)
    }
}

impl HostInstanceSpec for MountainCarEnv {}
impl HostInstanceSpec for FlappyEnv {}
impl HostInstanceSpec for FrozenLakeEnv {}
impl HostInstanceSpec for CliffWalkingEnv {}
impl HostInstanceSpec for TaxiEnv {}
impl HostInstanceSpec for BlackjackEnv {}
impl HostInstanceSpec for GridWorldEnv {}
impl<V: crate::control_suite::CartpoleTask> HostInstanceSpec
    for crate::control_suite::CartpoleEnv<V>
{
}
impl<T: crate::masked::MaskedTask> HostInstanceSpec for crate::masked::MaskedEnv<T> {}
impl<T: crate::swarm::SwarmTask> HostInstanceSpec for crate::swarm::SwarmEnv<T> {}
impl<T: crate::task_env::HostTask> HostInstanceSpec for crate::task_env::HostTaskEnv<T> {}
#[cfg(feature = "rapier")]
impl<T: crate::physics::locomotion::LocomotionTask> HostInstanceSpec
    for crate::physics::locomotion::LocomotionEnv<T>
{
}
#[cfg(feature = "rapier")]
impl HostInstanceSpec for ReacherEnv {}
#[cfg(feature = "rapier")]
impl HostInstanceSpec for PusherEnv {}

impl HostInstanceSpec for CartPoleEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for DoubleCartPoleEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for BallBeamEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for FurutaPendulumEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for Quadrotor2DEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for CartPoleSwingUpEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for AcrobotEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for PendulumEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for MountainCarContinuousEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

impl HostInstanceSpec for PointMassEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

#[cfg(feature = "rapier")]
impl HostInstanceSpec for LanderEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}

#[cfg(feature = "rapier")]
impl HostInstanceSpec for LanderContinuousEnv {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        self.instance_spec_from(spec)
    }
}
