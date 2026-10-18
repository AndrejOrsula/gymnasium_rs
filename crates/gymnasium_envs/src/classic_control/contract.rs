//! The per-environment contract the seven host classic-control environments share: how a reset
//! request's `initial_state` list becomes a typed state, which rules a state must satisfy, how a
//! scalar reset decodes, validates and publishes its candidate, and what the reset `Info` carries.
//!
//! Each environment still owns everything that differs: its state fields and their domains, its
//! reset distribution and the draws it makes, its env-specific configuration checks, and its
//! observation. Only the sequencing, which must be identical across the roster, lives here.

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, Info, InfoValue, PARAMS_KEY, ParameterizedEnv,
    ResetOptions, TAG_KEY,
};
use rand::rngs::StdRng;

use super::seeded_rng;

/// Hard domain shared by the physics magnitudes of the classic-control parameter schemas.
///
/// The bound is wide rather than physical on purpose: an environment-design loop is allowed to
/// ask for a world nobody would build, and the schema's job is to reject values that are not
/// numbers, not values that are unusual. It is finite because an optimiser needs a finite range
/// to search and because a non-finite parameter would silently poison every later step.
pub(crate) const MAGNITUDE_MAX: f64 = 1.0e6;

/// A host environment's typed state, as a reset request names it and construction validates it.
///
/// One implementation per state type keeps the three places a state enters an environment
/// (construction, `validate_reset_candidate`, and the pinned reset) on one decoder and one set of
/// rules, so their messages and check order cannot drift apart.
pub(crate) trait ClassicState: Copy {
    /// Parameter set whose bounds the state is validated against.
    type Params: EnvParams;

    /// Environment name that prefixes every message.
    const ENV_NAME: &'static str;

    /// State fields in reset-option order.
    const FIELD_NAMES: &'static [&'static str];

    /// Build the state from exactly [`Self::FIELD_NAMES`]`.len()` values, else `None`.
    fn from_fields(values: &[f64]) -> Option<Self>;

    /// Check the state against the same rules construction applies, under `params`.
    fn validate(&self, params: &Self::Params) -> GymnasiumResult<()>;

    /// Decode a reset-option `initial_state` list, naming the expected layout on a length mismatch.
    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Self::from_fields(values).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "{} initial_state needs exactly {} values [{}], got {}",
                Self::ENV_NAME,
                Self::FIELD_NAMES.len(),
                Self::FIELD_NAMES.join(", "),
                values.len()
            ))
        })
    }

    /// The state half of `validate_reset_candidate`: decode, then validate under `params`.
    fn validate_values(values: Option<&[f64]>, params: &Self::Params) -> GymnasiumResult<()> {
        match values {
            Some(values) => Self::from_values(values)?.validate(params),
            None => Ok(()),
        }
    }
}

/// The construction checks that follow each environment's own pre-schema checks: the declared
/// per-field domains, the cross-field rules, then the configured initial state.
pub(crate) fn validate_params_and_state<S: ClassicState>(
    params: &S::Params,
    initial_state: Option<S>,
) -> GymnasiumResult<()> {
    <S::Params as EnvParams>::schema().check_values(&params.to_values())?;
    params.validate()?;
    match initial_state {
        Some(state) => state.validate(params),
        None => Ok(()),
    }
}

/// The scalar `ParameterizedEnv::validate_params` rule: schema domain, the set's own validation,
/// and no change to a `Static` field.
pub(crate) fn validate_write<P: EnvParams>(current: &P, next: &P) -> GymnasiumResult<()> {
    let schema = P::schema();
    let values = next.to_values();
    schema.check_values(&values)?;
    next.validate()?;
    let current = current.to_values();
    schema.check_values(&current)?;
    for ((field, value), previous) in schema.fields().iter().zip(values).zip(current) {
        if !field.mutability.is_dynamic() && value != previous {
            return Err(GymnasiumError::ValueError(format!(
                "parameter `{}` is static and is fixed at construction",
                field.name
            )));
        }
    }
    Ok(())
}

/// A reset request for an environment whose configured initial state stands in for a missing
/// requested one, decoded and validated but not yet published.
#[cfg(feature = "rapier")]
pub(crate) struct ConfiguredReset<'a, S: ClassicState> {
    /// The current parameters with the request's partial map applied.
    pub(crate) params: S::Params,
    /// Whether the request carried a parameter map.
    pub(crate) params_supplied: bool,
    /// The requested state, else the configured one.
    pub(crate) state: Option<S>,
    pub(crate) seed: Option<u64>,
    pub(crate) tag: Option<&'a str>,
}

/// Decode and validate a scalar reset request against `current` parameters, falling back to the
/// `configured` initial state when the request names none.
///
/// The order is part of the contract: reserved-key decoding, the partial parameter map, the
/// `initial_state` shape, then [`validate_params_and_state`] on the resulting pair.
#[cfg(feature = "rapier")]
pub(crate) fn decode_configured_reset<S: ClassicState>(
    options: &ResetOptions,
    current: S::Params,
    configured: Option<S>,
) -> GymnasiumResult<ConfiguredReset<'_, S>> {
    let request = options.native_scalar_reset()?;
    let mut params = current;
    if let Some(map) = request.params {
        params.apply_map(map, true)?;
    }
    let requested = request
        .initial_state
        .as_deref()
        .map(S::from_values)
        .transpose()?;
    let state = requested.or(configured);
    validate_params_and_state(&params, state)?;
    Ok(ConfiguredReset {
        params,
        params_supplied: request.params.is_some(),
        state,
        seed: request.seed,
        tag: request.tag,
    })
}

/// A scalar reset request that has been decoded and validated but not yet published.
pub(crate) struct ResetCandidate<'a, S, P> {
    seed: Option<u64>,
    /// `Some` only when the request carried a parameter map.
    params: Option<P>,
    pinned: Option<S>,
    tag: Option<&'a str>,
}

impl<'a, S, P> ResetCandidate<'a, S, P> {
    /// Publish the candidate: reseed, then install the parameters it was validated with.
    ///
    /// Returns the pinned state and the tag for the environment's own reset.
    pub(crate) fn commit(self, rng: &mut StdRng, params: &mut P) -> (Option<S>, Option<&'a str>) {
        if let Some(seed) = self.seed {
            *rng = seeded_rng(Some(seed));
        }
        if let Some(candidate) = self.params {
            // Validated with the candidate, against these same current parameters.
            *params = candidate;
        }
        (self.pinned, self.tag)
    }
}

/// Decode and validate a whole scalar reset request before anything is reseeded or published.
///
/// The order is part of the contract: reserved-key decoding, the partial parameter map, the
/// `initial_state` shape, and only then `validate_reset_candidate`.
pub(crate) fn decode_reset_request<'a, E, S>(
    env: &E,
    options: &'a ResetOptions,
) -> GymnasiumResult<ResetCandidate<'a, S, E::Params>>
where
    E: ParameterizedEnv,
    S: ClassicState<Params = E::Params>,
{
    let request = options.native_scalar_reset()?;
    let mut params = env.params().clone();
    if let Some(map) = request.params {
        params.apply_map(map, true)?;
    }
    let pinned = request
        .initial_state
        .as_deref()
        .map(S::from_values)
        .transpose()?;
    env.validate_reset_candidate(&params, request.initial_state.as_deref())?;
    Ok(ResetCandidate {
        seed: request.seed,
        params: request.params.map(|_| params),
        pinned,
        tag: request.tag,
    })
}

/// The `Info` every host reset returns: the non-default parameters and the caller's tag.
///
/// Provenance is emitted only for what actually differs from the schema defaults, so a default
/// run records exactly what it recorded before parameters existed.
pub(crate) fn reset_info<P: EnvParams>(params: &P, tag: Option<&str>) -> Info {
    let mut info = Info::new();
    let non_default = params.to_non_default_map();
    if !non_default.is_empty() {
        info.insert(PARAMS_KEY, InfoValue::Map(non_default));
    }
    if let Some(tag) = tag {
        info.insert(TAG_KEY, InfoValue::String(tag.to_string()));
    }
    info
}

/// The schema-contract tests every parameter owner carries: a well-formed schema, a default
/// randomization box whose corners are all accepted levels, and, for owners whose index constants
/// are a device-buffer contract, an index table matching the declaration order.
#[cfg(test)]
macro_rules! params_contract_tests {
    (
        $params:ty, $env:literal
        $(, index_table: [$(($index:expr, $name:literal)),+ $(,)?] $(, count: $count:expr)?)?
        $(,)?
    ) => {
        #[test]
        fn schema_is_well_formed() {
            <$params as gymnasium_core::EnvParams>::schema()
                .validate_schema()
                .expect(concat!($env, " schema is well formed"));
        }

        /// A sampler told to draw from the declared default ranges must never produce a level the
        /// environment then refuses; that would make randomization silently lossy.
        #[test]
        fn every_corner_of_the_default_randomization_box_is_valid() {
            let schema = <$params as gymnasium_core::EnvParams>::schema();
            let low: Vec<f64> = schema
                .fields()
                .iter()
                .map(|field| field.default_range.0)
                .collect();
            let high: Vec<f64> = schema
                .fields()
                .iter()
                .map(|field| field.default_range.1)
                .collect();
            for corner in [low, high] {
                <$params as gymnasium_core::EnvParams>::from_values_checked(&corner)
                    .expect("every corner of the default randomization box must be valid");
            }
        }

        $(
            /// The kernels index the device buffer by these constants, so a reordering of the
            /// schema that left them alone would silently feed every kernel the wrong field.
            #[test]
            fn the_index_table_matches_the_schema_declaration_order() {
                let schema = <$params as gymnasium_core::EnvParams>::schema();
                let expected = [$(($index, $name)),+];
                $(assert_eq!(schema.fields().len(), $count);)?
                assert_eq!(
                    schema.fields().len(),
                    expected.len(),
                    "every field has an index constant"
                );
                for (index, name) in expected {
                    assert_eq!(schema.fields()[index].name, name);
                    assert_eq!(schema.index_of(name), Some(index));
                }
            }
        )?
    };
}
#[cfg(test)]
pub(crate) use params_contract_tests;

#[cfg(test)]
mod tests {
    use gymnasium_core::GymnasiumError;

    use super::ClassicState;
    use crate::classic_control::{
        AcrobotState, CartPoleState, FlappyState, MountainCarContinuousState, MountainCarState,
        PendulumState, PointMassState,
    };

    fn length_message<S: ClassicState>(values: &[f64]) -> String {
        let Err(GymnasiumError::ValueError(message)) = S::from_values(values) else {
            panic!("{} accepted {} values", S::ENV_NAME, values.len());
        };
        message
    }

    /// The shared decoder must reproduce, byte for byte, the messages each environment used to
    /// format by hand, since callers and recorded failures match on them.
    #[test]
    fn the_shared_decoder_keeps_every_environment_s_length_message() {
        let three = [0.0; 3];
        let one = [0.0; 1];
        assert_eq!(
            length_message::<CartPoleState>(&three),
            "CartPole initial_state needs exactly 4 values [x, x_dot, theta, theta_dot], got 3"
        );
        assert_eq!(
            length_message::<AcrobotState>(&three),
            "Acrobot initial_state needs exactly 4 values [theta1, theta2, dtheta1, dtheta2], got 3"
        );
        assert_eq!(
            length_message::<MountainCarState>(&three),
            "MountainCar initial_state needs exactly 2 values [position, velocity], got 3"
        );
        assert_eq!(
            length_message::<MountainCarContinuousState>(&one),
            "MountainCarContinuous initial_state needs exactly 2 values [position, velocity], got 1"
        );
        assert_eq!(
            length_message::<PendulumState>(&three),
            "Pendulum initial_state needs exactly 2 values [theta, thetadot], got 3"
        );
        assert_eq!(
            length_message::<PointMassState>(&one),
            "PointMass initial_state needs exactly 4 values [x, y, vx, vy], got 1"
        );
        assert_eq!(
            length_message::<FlappyState>(&three),
            "Flappy initial_state needs exactly 4 values [bird_y, bird_vy, pipe_x, gap_y], got 3"
        );
    }

    #[test]
    fn a_matching_length_decodes_in_field_order() {
        assert_eq!(
            CartPoleState::from_values(&[1.0, 2.0, 3.0, 4.0]).unwrap(),
            CartPoleState::new(1.0, 2.0, 3.0, 4.0)
        );
        assert_eq!(
            PendulumState::from_values(&[1.0, 2.0]).unwrap(),
            PendulumState::new(1.0, 2.0)
        );
    }
}
