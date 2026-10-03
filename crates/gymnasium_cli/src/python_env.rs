use gymnasium::{
    CheckOptions, Env, GymnasiumError, PythonSpaceKind, RenderMode, space::SpaceSampleUniform,
};

use crate::{
    CliResult, cleanup::run_with_cleanup, formatting::escape_terminal_text,
    rollout::print_random_rollout,
};

pub(super) fn check_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    let cfg = gymnasium::PythonEnvConfig {
        env_id: env_id.to_string(),
        seed: Some(seed),
        render_mode: RenderMode::None,
    };
    match gymnasium::PythonEnv::<f32>::new(cfg) {
        Ok(mut env) => {
            check_env_instance(env_id, seed, strict, &mut env)?;
        }
        Err(err) => match classify_integer_action_space_error(&err) {
            Some(PythonActionSpaceFallback::Discrete) => {
                let mut env =
                    gymnasium::PythonDiscreteActionEnv::<f32>::new(gymnasium::PythonEnvConfig {
                        env_id: env_id.to_string(),
                        seed: Some(seed),
                        render_mode: RenderMode::None,
                    })?;
                check_env_instance(env_id, seed, strict, &mut env)?;
            }
            Some(PythonActionSpaceFallback::MultiDiscrete) => {
                let mut env = gymnasium::PythonMultiDiscreteActionEnv::<f32>::new(
                    gymnasium::PythonEnvConfig {
                        env_id: env_id.to_string(),
                        seed: Some(seed),
                        render_mode: RenderMode::None,
                    },
                )?;
                check_env_instance(env_id, seed, strict, &mut env)?;
            }
            Some(PythonActionSpaceFallback::MultiBinary) => {
                let mut env = gymnasium::PythonMultiBinaryActionEnv::<f32>::new(
                    gymnasium::PythonEnvConfig {
                        env_id: env_id.to_string(),
                        seed: Some(seed),
                        render_mode: RenderMode::None,
                    },
                )?;
                check_env_instance(env_id, seed, strict, &mut env)?;
            }
            None => return Err(err.into()),
        },
    }

    Ok(())
}

fn check_env_instance<E>(env_id: &str, seed: u64, strict: bool, env: &mut E) -> CliResult<()>
where
    E: Env<RewardType = f32, Config = gymnasium::PythonEnvConfig>,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    let options = if strict {
        CheckOptions::strict()
    } else {
        CheckOptions::warning()
    }
    .with_seed(seed);
    let report = gymnasium::check_env(env, options)?;

    println!("env_id: {}", escape_terminal_text(env_id));
    println!(
        "check: {}",
        if report.is_ok() { "ok" } else { "issues-found" }
    );
    println!("issues: {}", report.issues().len());
    for issue in report.issues() {
        println!("issue: {}", escape_terminal_text(&issue.to_string()));
    }
    Ok(())
}

pub(super) fn rollout(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
) -> CliResult<()> {
    let cfg = gymnasium::PythonEnvConfig {
        env_id: env_id.to_string(),
        seed: Some(seed),
        render_mode: render_mode.clone(),
    };
    match gymnasium::PythonEnv::<f32>::new(cfg) {
        Ok(env) => run_with_cleanup(
            env,
            |env| print_random_rollout(env, env_id, steps, seed, &render_mode, None),
            Env::close,
        )?,
        Err(err) => match classify_integer_action_space_error(&err) {
            Some(PythonActionSpaceFallback::Discrete) => {
                let env =
                    gymnasium::PythonDiscreteActionEnv::<f32>::new(gymnasium::PythonEnvConfig {
                        env_id: env_id.to_string(),
                        seed: Some(seed),
                        render_mode: render_mode.clone(),
                    })?;
                run_with_cleanup(
                    env,
                    |env| print_random_rollout(env, env_id, steps, seed, &render_mode, None),
                    Env::close,
                )?;
            }
            Some(PythonActionSpaceFallback::MultiDiscrete) => {
                let env = gymnasium::PythonMultiDiscreteActionEnv::<f32>::new(
                    gymnasium::PythonEnvConfig {
                        env_id: env_id.to_string(),
                        seed: Some(seed),
                        render_mode: render_mode.clone(),
                    },
                )?;
                run_with_cleanup(
                    env,
                    |env| print_random_rollout(env, env_id, steps, seed, &render_mode, None),
                    Env::close,
                )?;
            }
            Some(PythonActionSpaceFallback::MultiBinary) => {
                let env = gymnasium::PythonMultiBinaryActionEnv::<f32>::new(
                    gymnasium::PythonEnvConfig {
                        env_id: env_id.to_string(),
                        seed: Some(seed),
                        render_mode: render_mode.clone(),
                    },
                )?;
                run_with_cleanup(
                    env,
                    |env| print_random_rollout(env, env_id, steps, seed, &render_mode, None),
                    Env::close,
                )?;
            }
            None => return Err(err.into()),
        },
    }

    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PythonActionSpaceFallback {
    Discrete,
    MultiBinary,
    MultiDiscrete,
}

fn classify_integer_action_space_error(err: &GymnasiumError) -> Option<PythonActionSpaceFallback> {
    let GymnasiumError::UnsupportedPythonSpace {
        space_label,
        space_kind,
        ..
    } = err
    else {
        return None;
    };
    if space_label != "action_space" {
        return None;
    }

    match space_kind {
        PythonSpaceKind::Discrete => Some(PythonActionSpaceFallback::Discrete),
        PythonSpaceKind::MultiBinary => Some(PythonActionSpaceFallback::MultiBinary),
        PythonSpaceKind::MultiDiscrete => Some(PythonActionSpaceFallback::MultiDiscrete),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_discrete_action_space_fallback_error() {
        let err = unsupported_python_space("action_space", PythonSpaceKind::Discrete);

        assert_eq!(
            classify_integer_action_space_error(&err),
            Some(PythonActionSpaceFallback::Discrete)
        );
    }

    #[test]
    fn classifies_multidiscrete_action_space_fallback_error() {
        let err = unsupported_python_space("action_space", PythonSpaceKind::MultiDiscrete);

        assert_eq!(
            classify_integer_action_space_error(&err),
            Some(PythonActionSpaceFallback::MultiDiscrete)
        );
    }

    #[test]
    fn classifies_multibinary_action_space_fallback_error() {
        let err = unsupported_python_space("action_space", PythonSpaceKind::MultiBinary);

        assert_eq!(
            classify_integer_action_space_error(&err),
            Some(PythonActionSpaceFallback::MultiBinary)
        );
    }

    #[test]
    fn ignores_integer_observation_space_errors_for_action_fallback() {
        for space_kind in [
            PythonSpaceKind::Discrete,
            PythonSpaceKind::MultiBinary,
            PythonSpaceKind::MultiDiscrete,
        ] {
            let err = unsupported_python_space("observation_space", space_kind);

            assert_eq!(classify_integer_action_space_error(&err), None);
        }
    }

    #[test]
    fn ignores_human_error_text_that_looks_like_adapter_control_data() {
        let err = GymnasiumError::SpaceError(
            "action_space: Discrete Python spaces need typed integer action support".to_owned(),
        );

        assert_eq!(classify_integer_action_space_error(&err), None);
    }

    #[test]
    fn does_not_fallback_when_discarded_provider_cleanup_failed() {
        let err = GymnasiumError::PrimaryAndCleanupError {
            primary: Box::new(unsupported_python_space(
                "action_space",
                PythonSpaceKind::Discrete,
            )),
            cleanup: Box::new(GymnasiumError::ValueError(
                "injected close failure".to_string(),
            )),
        };

        assert_eq!(classify_integer_action_space_error(&err), None);
    }

    fn unsupported_python_space(space_label: &str, space_kind: PythonSpaceKind) -> GymnasiumError {
        GymnasiumError::UnsupportedPythonSpace {
            space_label: space_label.to_owned(),
            space_kind,
            adapter: "PythonEnv<T>",
        }
    }
}
