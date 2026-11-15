//! Instance-spec derivation rules for erased host rows.

use gymnasium_core::{EnvSpec, GymnasiumResult};

use crate::classic_control::{
    AcrobotEnv, BallBeamEnv, CartPoleEnv, FlappyEnv, FurutaPendulumEnv, MountainCarContinuousEnv,
    MountainCarEnv, PendulumEnv, PointMassEnv, Quadrotor2DEnv,
};
use crate::control_suite::{CartpoleEnv, CartpoleTask};
use crate::masked::{MaskedEnv, MaskedTask};
#[cfg(feature = "rapier")]
use crate::physics::locomotion::{LocomotionEnv, LocomotionTask};
#[cfg(feature = "rapier")]
use crate::physics::{LanderContinuousEnv, LanderEnv, PusherEnv, ReacherEnv};
use crate::swarm::{SwarmEnv, SwarmTask};
use crate::task_env::{HostTask, HostTaskEnv};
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
impl<V: CartpoleTask> HostInstanceSpec for CartpoleEnv<V> {}
impl<T: MaskedTask> HostInstanceSpec for MaskedEnv<T> {}
impl<T: SwarmTask> HostInstanceSpec for SwarmEnv<T> {}
impl<T: HostTask> HostInstanceSpec for HostTaskEnv<T> {}
#[cfg(feature = "rapier")]
impl<T: LocomotionTask> HostInstanceSpec for LocomotionEnv<T> {}
#[cfg(feature = "rapier")]
impl HostInstanceSpec for ReacherEnv {}
#[cfg(feature = "rapier")]
impl HostInstanceSpec for PusherEnv {}

impl HostInstanceSpec for CartPoleEnv {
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
