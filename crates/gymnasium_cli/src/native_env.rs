use gymnasium::{
    space::SpaceSampleUniform, CheckOptions, Env, EnvExt, GymnasiumResult, RenderMode,
};

use crate::{
    availability::python_envs_unavailable,
    cleanup::run_with_cleanup,
    formatting::{escape_terminal_text, render_text_if_available, summarize_tensor},
    pacing::{frame_interval, Pacer},
    params::{self, ParamAssignment},
    CliResult,
};

pub(super) fn catalog() -> CliResult<gymnasium::envs::NativeEnvCatalog> {
    Ok(gymnasium::envs::NativeEnvCatalog::new()?)
}

pub(super) fn list_envs(aliases: bool, schemas: bool) -> CliResult<()> {
    let catalog = catalog()?;

    for id in catalog.ids() {
        println!("{}", escape_terminal_text(id));
        print_listed_schema(&catalog, id, schemas)?;
    }

    // Rows with no host implementation are listed too, marked, so `list` answers "what does this
    // crate ship" without ever implying that an unmarked row might fail to construct.
    for id in catalog.resident_only_ids() {
        println!("{}", escape_terminal_text(&format!("{id} [resident-only]")));
        print_listed_schema(&catalog, id, schemas)?;
    }

    if aliases {
        for (alias, id) in catalog.aliases() {
            println!("{}", escape_terminal_text(&format!("{alias} -> {id}")));
        }
    }

    Ok(())
}

/// Print one environment's schema under its `list` row, indented, when asked.
///
/// Indentation is what separates a schema line from an ID line, so a consumer
/// that only wants IDs keeps reading `list` exactly as before.
fn print_listed_schema(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    id: &str,
    schemas: bool,
) -> CliResult<()> {
    if !schemas {
        return Ok(());
    }
    let descriptor = catalog.descriptor(id)?;
    let schema = descriptor.params_schema();
    for field in schema.fields() {
        println!(
            "{}",
            escape_terminal_text(&format!("  {}", params::dsl_line(field)))
        );
    }
    Ok(())
}

/// `params <id>`: print the published schema as optimiser-DSL lines.
pub(super) fn print_params(env_id: &str, all: bool) -> CliResult<()> {
    let catalog = catalog()?;
    // Deliberately not `canonical_env_id`: that resolves through the registry, and the
    // resident-only rows are absent from it on purpose. A schema is discovery, not construction,
    // so every row this catalog knows can answer `params`, including the rows the erased `make_*`
    // doors refuse.
    let canonical_id = discovered_env_id(&catalog, env_id)?;
    let descriptor = catalog.descriptor(&canonical_id)?;
    params::print_schema_dsl(&descriptor.params_schema(), !all);
    Ok(())
}

/// Resolve `--param` assignments against one environment's published schema.
///
/// Resolution happens once per command, before construction, so a rejected
/// override never leaves a half-built environment or a partially written
/// dataset behind.
pub(super) fn resolve_overrides(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    canonical_id: &str,
    overrides: &[ParamAssignment],
) -> CliResult<std::collections::BTreeMap<String, gymnasium::InfoValue>> {
    if overrides.is_empty() {
        return Ok(std::collections::BTreeMap::new());
    }
    let descriptor = catalog.descriptor(canonical_id)?;
    params::override_map(canonical_id, &descriptor.params_schema(), overrides)
}

pub(super) fn check_env(
    env_id: &str,
    seed: u64,
    strict: bool,
    overrides: &[ParamAssignment],
) -> CliResult<()> {
    let catalog = catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let descriptor = catalog.descriptor(&canonical_id)?;
    let param_overrides = resolve_overrides(&catalog, &canonical_id, overrides)?;
    let options = if strict {
        CheckOptions::strict()
    } else {
        CheckOptions::warning()
    }
    .with_seed(seed);
    let report = match descriptor.action_kind() {
        gymnasium::envs::NativeActionKind::Discrete => {
            let env = catalog.make_discrete(
                gymnasium::envs::NativeEnvConfig::new(env_id)
                    .with_seed(seed)
                    .with_params_map(param_overrides.clone()),
            )?;
            check_typed_env(env, options)?
        }
        gymnasium::envs::NativeActionKind::Continuous => {
            let env = catalog.make_continuous(
                gymnasium::envs::NativeEnvConfig::new(env_id)
                    .with_seed(seed)
                    .with_params_map(param_overrides.clone()),
            )?;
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
    print_param_line(&descriptor.params_schema(), &param_overrides);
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

/// Echo the applied overrides on the display surfaces, once, in schema order.
///
/// Nothing is printed when nothing was overridden, so existing output is
/// byte-identical for a command that passes no `--param`.
fn print_param_line(
    schema: &gymnasium::ParamSchema,
    overrides: &std::collections::BTreeMap<String, gymnasium::InfoValue>,
) {
    if overrides.is_empty() {
        return;
    }
    println!(
        "params: {}",
        escape_terminal_text(&params::summarize_overrides(schema, overrides))
    );
}

pub(super) fn rollout(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    overrides: &[ParamAssignment],
) -> CliResult<()> {
    let catalog = catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let descriptor = catalog.descriptor(&canonical_id)?;
    let param_overrides = resolve_overrides(&catalog, &canonical_id, overrides)?;
    let param_line = if param_overrides.is_empty() {
        None
    } else {
        Some(params::summarize_overrides(
            &descriptor.params_schema(),
            &param_overrides,
        ))
    };
    let cfg = gymnasium::envs::NativeEnvConfig::new(env_id)
        .with_seed(seed)
        .with_render_mode(render_mode.clone())
        .with_params_map(param_overrides);
    match descriptor.action_kind() {
        gymnasium::envs::NativeActionKind::Discrete => rollout_typed_env(
            catalog.make_discrete(cfg)?,
            descriptor.id(),
            steps,
            seed,
            render_mode,
            param_line.as_deref(),
        ),
        gymnasium::envs::NativeActionKind::Continuous => rollout_typed_env(
            catalog.make_continuous(cfg)?,
            descriptor.id(),
            steps,
            seed,
            render_mode,
            param_line.as_deref(),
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
    param_line: Option<&str>,
) -> CliResult<()>
where
    E: Env<DType = f32, TensorLike = gymnasium::envs::Observation, RewardType = f32>,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    run_with_cleanup(
        env,
        |env| rollout_typed_env_body(env, env_id, steps, seed, &render_mode, param_line),
        Env::close,
    )
}

fn rollout_typed_env_body<E>(
    env: &mut E,
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: &RenderMode,
    param_line: Option<&str>,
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
    if let Some(line) = param_line {
        println!("params: {}", escape_terminal_text(line));
    }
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

/// Resolve an ID or alias through DISCOVERY, including the resident-only rows.
///
/// [`canonical_env_id`] resolves through the registry, which is the right door for anything that
/// then constructs a host environment. A surface that only needs the row — a schema, a
/// device-resident view — uses this one instead.
pub(super) fn discovered_env_id(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    env_id: &str,
) -> CliResult<String> {
    if !catalog.owns_env_id(env_id) {
        return Err(python_envs_unavailable(env_id));
    }
    Ok(catalog.descriptor(env_id)?.id().to_string())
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
