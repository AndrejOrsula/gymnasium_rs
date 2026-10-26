//! Schema and space access shared by the erased scalar and vector families.

use gymnasium_core::{Env, ParamSchema, ParameterizedEnv, WrappedEnv};

use super::CatalogVector;

pub(super) trait ScalarHostAccess {
    type ActionSpace;
    type ObservationSpace;

    fn action_space_ref(&self) -> &Self::ActionSpace;
    fn observation_space_ref(&self) -> &Self::ObservationSpace;
    fn params_schema(&self) -> ParamSchema;
}

impl<E> ScalarHostAccess for WrappedEnv<E>
where
    E: Env + ParameterizedEnv,
{
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;

    fn action_space_ref(&self) -> &Self::ActionSpace {
        Env::action_space(self)
    }

    fn observation_space_ref(&self) -> &Self::ObservationSpace {
        Env::observation_space(self)
    }

    fn params_schema(&self) -> ParamSchema {
        E::params_schema()
    }
}

impl<E> ScalarHostAccess for Box<WrappedEnv<E>>
where
    E: Env + ParameterizedEnv,
{
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;

    fn action_space_ref(&self) -> &Self::ActionSpace {
        Env::action_space(self.as_ref())
    }

    fn observation_space_ref(&self) -> &Self::ObservationSpace {
        Env::observation_space(self.as_ref())
    }

    fn params_schema(&self) -> ParamSchema {
        E::params_schema()
    }
}

/// The schema a scalar row publishes, read from the variant's environment type.
pub(super) fn params_schema_of<E: ScalarHostAccess>(env: &E) -> ParamSchema {
    env.params_schema()
}

pub(super) fn action_space_of<E: ScalarHostAccess>(env: &E) -> &E::ActionSpace {
    env.action_space_ref()
}

pub(super) fn observation_space_of<E: ScalarHostAccess>(env: &E) -> &E::ObservationSpace {
    env.observation_space_ref()
}

/// The schema every lane of a vector row publishes, read from the variant's environment type.
pub(super) fn worker_params_schema_of<E>(_envs: &CatalogVector<WrappedEnv<E>>) -> ParamSchema
where
    E: Env + ParameterizedEnv,
    WrappedEnv<E>: Env<InfoType = gymnasium_core::Info>,
{
    E::params_schema()
}
