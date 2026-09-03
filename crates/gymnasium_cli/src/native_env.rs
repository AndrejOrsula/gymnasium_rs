use gymnasium::{
    space::SpaceSampleUniform, CheckOptions, Env, EnvExt, GymnasiumResult, RenderMode,
};

use crate::{
    availability::python_envs_unavailable,
    cleanup::run_with_cleanup,
    formatting::{escape_terminal_text, render_text_if_available, summarize_tensor},
    pacing::{frame_interval, Pacer},
    CliResult,
};

pub(super) fn catalog() -> CliResult<gymnasium::envs::NativeEnvCatalog> {
    Ok(gymnasium::envs::NativeEnvCatalog::new()?)
}

pub(super) fn list_envs(aliases: bool) -> CliResult<()> {
    let catalog = catalog()?;

    for id in catalog.ids() {
        println!("{}", escape_terminal_text(id));
    }

    if aliases {
        for (alias, id) in catalog.aliases() {
            println!("{}", escape_terminal_text(&format!("{alias} -> {id}")));
        }
    }

    Ok(())
}

pub(super) fn check_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    let catalog = catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let descriptor = catalog.descriptor(&canonical_id)?;
    let options = if strict {
        CheckOptions::strict()
    } else {
        CheckOptions::warning()
    }
    .with_seed(seed);
    let report = match descriptor.action_kind() {
        gymnasium::envs::NativeActionKind::Discrete => {
            let env = catalog
                .make_discrete(gymnasium::envs::NativeEnvConfig::new(env_id).with_seed(seed))?;
            check_typed_env(env, options)?
        }
        gymnasium::envs::NativeActionKind::Continuous => {
            let env = catalog
                .make_continuous(gymnasium::envs::NativeEnvConfig::new(env_id).with_seed(seed))?;
            check_typed_env(env, options)?
        }
        _ => {
            return Err(crate::CliError::unsupported(format!(
                "native action family '{}' is not supported by this CLI",
                descriptor.action_kind().as_str()
            )));
        }
    };

    println!("env_id: {}", escape_terminal_text(descriptor.id()));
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
    let catalog = catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let descriptor = catalog.descriptor(&canonical_id)?;
    let cfg = gymnasium::envs::NativeEnvConfig::new(env_id)
        .with_seed(seed)
        .with_render_mode(render_mode.clone());
    match descriptor.action_kind() {
        gymnasium::envs::NativeActionKind::Discrete => rollout_typed_env(
            catalog.make_discrete(cfg)?,
            descriptor.id(),
            steps,
            seed,
            render_mode,
        ),
        gymnasium::envs::NativeActionKind::Continuous => rollout_typed_env(
            catalog.make_continuous(cfg)?,
            descriptor.id(),
            steps,
            seed,
            render_mode,
        ),
        _ => Err(crate::CliError::unsupported(format!(
            "native action family '{}' is not supported by this CLI",
            descriptor.action_kind().as_str()
        ))),
    }
}

fn check_typed_env<E>(env: E, options: CheckOptions) -> GymnasiumResult<gymnasium::CheckReport>
where
    E: Env,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    let mut env = env.checked();
    gymnasium::check_env(&mut env, options)
}

fn rollout_typed_env<E>(
    env: E,
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
) -> CliResult<()>
where
    E: Env<DType = f32, TensorLike = gymnasium::envs::Observation, RewardType = f32>,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    run_with_cleanup(
        env,
        |env| rollout_typed_env_body(env, env_id, steps, seed, &render_mode),
        Env::close,
    )
}

fn rollout_typed_env_body<E>(
    env: &mut E,
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: &RenderMode,
) -> CliResult<()>
where
    E: Env<DType = f32, TensorLike = gymnasium::envs::Observation, RewardType = f32>,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    use rand::SeedableRng;

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let frame_interval = frame_interval(env.render_fps(), render_mode);
    let mut pacer = Pacer::new(frame_interval);

    let reset = env.reset()?;
    println!("env_id: {}", escape_terminal_text(env_id));
    println!(
        "reset: {}",
        summarize_tensor::<f32, gymnasium::envs::Observation>(&reset.observation)
    );
    render_text_if_available(env)?;
    pacer.pace();

    for step_index in 1..=steps {
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action)?;
        println!(
            "step={step_index} reward={} terminated={} truncated={} observation={}",
            step.reward,
            step.terminated,
            step.truncated,
            summarize_tensor::<f32, gymnasium::envs::Observation>(&step.observation)
        );
        render_text_if_available(env)?;
        pacer.pace();

        if step.terminated || step.truncated {
            break;
        }
    }

    Ok(())
}

pub(super) fn canonical_env_id(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    env_id: &str,
) -> CliResult<String> {
    match catalog.spec(env_id) {
        Ok(spec) => Ok(spec.id().to_string()),
        Err(_) if !catalog.owns_env_id(env_id) => Err(python_envs_unavailable(env_id)),
        Err(err) => Err(err.into()),
    }
}
