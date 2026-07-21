use std::time::Instant;

use gymnasium::{
    space::SpaceSampleUniform, CheckOptions, Env, EnvExt, GymnasiumResult, RenderMode,
};

use crate::{
    availability::python_envs_unavailable,
    formatting::summarize_tensor,
    pacing::{frame_interval, pace_frame},
    CliResult,
};

pub(super) fn catalog() -> CliResult<gymnasium::envs::NativeEnvCatalog> {
    Ok(gymnasium::envs::NativeEnvCatalog::new()?)
}

pub(super) fn list_envs(aliases: bool) -> CliResult<()> {
    let catalog = catalog()?;

    for id in catalog.ids() {
        println!("{id}");
    }

    if aliases {
        for (alias, id) in catalog.aliases() {
            println!("{alias} -> {id}");
        }
    }

    Ok(())
}

pub(super) fn check_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    let catalog = catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let spec = catalog.spec(&canonical_id)?;
    let mut env = catalog
        .make(gymnasium::envs::NativeEnvConfig::new(env_id).with_seed(seed))?
        .checked();
    let options = if strict {
        CheckOptions::strict()
    } else {
        CheckOptions::warning()
    }
    .with_seed(seed);
    let report = gymnasium::check_env(&mut env, options)?;

    println!("env_id: {}", spec.id());
    println!(
        "check: {}",
        if report.is_ok() { "ok" } else { "issues-found" }
    );
    println!("issues: {}", report.issues().len());
    for issue in report.issues() {
        println!("issue: {issue}");
    }
    Ok(())
}

pub(super) fn rollout(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
) -> CliResult<()> {
    use rand::SeedableRng;

    let catalog = catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let spec = catalog.spec(&canonical_id)?;
    let mut env = catalog.make(
        gymnasium::envs::NativeEnvConfig::new(env_id)
            .with_seed(seed)
            .with_render_mode(render_mode.clone()),
    )?;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let frame_interval = frame_interval(env.render_fps(), &render_mode);

    let frame_started = Instant::now();
    let reset = env.reset()?;
    println!("env_id: {}", spec.id());
    println!(
        "reset: {}",
        summarize_tensor::<f32, gymnasium::envs::Observation>(&reset.observation)
    );
    render_text_if_available(&mut env)?;
    pace_frame(frame_interval, frame_started);

    for step_index in 1..=steps {
        let frame_started = Instant::now();
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action)?;
        println!(
            "step={step_index} reward={} terminated={} truncated={} observation={}",
            step.reward,
            step.terminated,
            step.truncated,
            summarize_tensor::<f32, gymnasium::envs::Observation>(&step.observation)
        );
        render_text_if_available(&mut env)?;
        pace_frame(frame_interval, frame_started);

        if step.terminated || step.truncated {
            break;
        }
    }

    env.close()?;
    Ok(())
}

pub(super) fn canonical_env_id(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    env_id: &str,
) -> CliResult<String> {
    match catalog.spec(env_id) {
        Ok(spec) => Ok(spec.id().to_string()),
        Err(_) if !is_native_env_id(env_id) => Err(python_envs_unavailable(env_id)),
        Err(err) => Err(err.into()),
    }
}

pub(super) fn is_native_env_id(env_id: &str) -> bool {
    env_id.starts_with("rs/")
}

fn render_text_if_available(env: &mut gymnasium::envs::AnyNativeEnv) -> GymnasiumResult<()> {
    let text = env.render_text()?;
    if !text.is_empty() {
        println!("{text}");
    }
    Ok(())
}
