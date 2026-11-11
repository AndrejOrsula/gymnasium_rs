use std::collections::BTreeMap;

use gymnasium::envs::{
    AnyNativeFamilyEnv, NativeEnvCatalog, NativeEnvConfig, NativeEnvDescriptor, NativeEnvVariant,
    Observation,
};
use gymnasium::space::SpaceSampleUniform;
use gymnasium::{CheckOptions, CheckReport, Env, EnvExt, GymnasiumResult, InfoValue, RenderMode};

use crate::CliResult;
use crate::args::{OptionArgs, ParamArgs};
use crate::availability::python_envs_unavailable;
use crate::cleanup::run_with_cleanup;
use crate::formatting::escape_terminal_text;
use crate::params::{self, ParamAssignment};
use crate::rollout::{print_check_report, print_random_rollout};

pub(super) fn catalog() -> CliResult<NativeEnvCatalog> {
    Ok(NativeEnvCatalog::new()?)
}

pub(super) fn list_envs(aliases: bool, schemas: bool) -> CliResult<()> {
    let catalog = catalog()?;

    for id in catalog.ids() {
        outln!("{}", escape_terminal_text(id));
        print_listed_schema(&catalog, id, schemas)?;
    }

    // Rows with no host implementation are listed too, marked, so `list` answers "what does this
    // crate ship" without ever implying that an unmarked row might fail to construct.
    for id in catalog.resident_only_ids() {
        outln!("{}", escape_terminal_text(&format!("{id} [resident-only]")));
        print_listed_schema(&catalog, id, schemas)?;
    }

    if aliases {
        for (alias, id) in catalog.aliases() {
            outln!("{}", escape_terminal_text(&format!("{alias} -> {id}")));
        }
        // Retired IDs still resolve and construct, as the row combination they were merged into.
        for (retired, variant) in catalog.deprecated_aliases() {
            outln!(
                "{}",
                escape_terminal_text(&format!(
                    "{retired} -> {} {} [deprecated]",
                    variant.row_id(),
                    option_text(variant.options())
                ))
            );
        }
    }

    Ok(())
}

/// Print one environment's schema under its `list` row, indented, when asked.
///
/// Indentation is what separates a schema line from an ID line, so a consumer
/// that only wants IDs keeps reading `list` exactly as before.
fn print_listed_schema(catalog: &NativeEnvCatalog, id: &str, schemas: bool) -> CliResult<()> {
    if !schemas {
        return Ok(());
    }
    let descriptor = catalog.descriptor(id)?;
    let schema = descriptor.params_schema();
    for field in schema.fields() {
        outln!(
            "{}",
            escape_terminal_text(&format!("  {}", params::dsl_line(field)))
        );
    }
    Ok(())
}

/// `params <id>`: print the row's options, then the selected combination's published schema,
/// as optimiser-DSL lines.
///
/// A row that declares options leads with one `# option NAME=V1|V2 default=V` line per option
/// and a `# variant <options> -> <implementation>` line naming what the selection resolves to.
/// The DSL skips `#` comment lines, so the output still parses; a row without options prints
/// exactly the field lines.
pub(super) fn print_params(env_id: &str, all: bool, options: &OptionArgs) -> CliResult<()> {
    let catalog = catalog()?;
    // Deliberately not `resolve_env`: that resolves through the registry, and the resident-only
    // rows are absent from it on purpose. A schema is discovery, not construction, so every row
    // this catalog knows can answer `params`, including the rows the erased `make_*` doors refuse.
    let descriptor = discovered_descriptor(&catalog, env_id, options)?;
    let declared = catalog.options(env_id)?;
    if !declared.is_empty() {
        for option in declared {
            outln!(
                "{}",
                escape_terminal_text(&format!(
                    "# option {}={} default={}",
                    option.name(),
                    option.values().join("|"),
                    option.default()
                ))
            );
        }
        let variant = catalog.resolve(env_id, &params::option_map(&options.option)?)?;
        outln!(
            "{}",
            escape_terminal_text(&format!(
                "# variant {} -> {}",
                option_text(variant.options()),
                variant.implementation_id()
            ))
        );
    }
    params::print_schema_dsl(&descriptor.params_schema(), !all);
    Ok(())
}

/// A resolved option map as `name=value` pairs in name order, comma-separated.
fn option_text(options: &BTreeMap<String, String>) -> String {
    options
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Resolve `--param` assignments against one environment's published schema.
///
/// Resolution happens once per command, before construction, so a rejected
/// override never leaves a half-built environment or a partially written
/// dataset behind.
pub(super) fn resolve_overrides(
    descriptor: &NativeEnvDescriptor<'_>,
    overrides: &[ParamAssignment],
) -> CliResult<BTreeMap<String, InfoValue>> {
    if overrides.is_empty() {
        return Ok(BTreeMap::new());
    }
    params::override_map(descriptor.id(), &descriptor.params_schema(), overrides)
}

pub(super) fn check_env(env_id: &str, seed: u64, strict: bool, args: &ParamArgs) -> CliResult<()> {
    let catalog = catalog()?;
    let variant = resolve_env(&catalog, env_id, &args.option)?;
    let descriptor = variant_descriptor(&catalog, &variant)?;
    let param_overrides = resolve_overrides(&descriptor, &args.param)?;
    let param_line = (!param_overrides.is_empty())
        .then(|| params::summarize_overrides(&descriptor.params_schema(), &param_overrides));
    let options = if strict {
        CheckOptions::strict()
    } else {
        CheckOptions::warning()
    }
    .with_seed(seed);
    // The checker drives the typed `Env`, so the family handle is opened back up here.
    let report = match catalog.make_family(
        env_config(&variant)
            .with_seed(seed)
            .with_params_map(param_overrides),
    )? {
        AnyNativeFamilyEnv::Discrete(env) => check_typed_env(env, options)?,
        AnyNativeFamilyEnv::Continuous(env) => check_typed_env(env, options)?,
    };

    print_check_report(descriptor.id(), param_line.as_deref(), &report);
    Ok(())
}

pub(super) fn rollout(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    args: &ParamArgs,
) -> CliResult<()> {
    let catalog = catalog()?;
    let variant = resolve_env(&catalog, env_id, &args.option)?;
    let descriptor = variant_descriptor(&catalog, &variant)?;
    let param_overrides = resolve_overrides(&descriptor, &args.param)?;
    let param_line = if param_overrides.is_empty() {
        None
    } else {
        Some(params::summarize_overrides(
            &descriptor.params_schema(),
            &param_overrides,
        ))
    };
    let cfg = env_config(&variant)
        .with_seed(seed)
        .with_render_mode(render_mode.clone())
        .with_params_map(param_overrides);
    // The rollout printer samples the typed action space, so the family handle is opened back up.
    let param_line = param_line.as_deref();
    match catalog.make_family(cfg)? {
        AnyNativeFamilyEnv::Discrete(env) => {
            rollout_typed_env(env, descriptor.id(), steps, seed, render_mode, param_line)
        }
        AnyNativeFamilyEnv::Continuous(env) => {
            rollout_typed_env(env, descriptor.id(), steps, seed, render_mode, param_line)
        }
    }
}

fn check_typed_env<E>(env: E, options: CheckOptions) -> GymnasiumResult<CheckReport>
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
    E: Env<DType = f32, TensorLike = Observation, RewardType = f32>,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    run_with_cleanup(
        env,
        |env| print_random_rollout(env, env_id, steps, seed, &render_mode, param_line),
        Env::close,
    )
}

/// Resolve an ID or alias and its `--option`s through DISCOVERY, including the resident-only
/// rows, to the selected implementation's descriptor.
///
/// [`resolve_env`] resolves through the registry, which is the right door for anything that then
/// constructs a host environment. A surface that only needs the row — a schema, a
/// device-resident view — uses this one instead.
pub(super) fn discovered_descriptor<'catalog>(
    catalog: &'catalog NativeEnvCatalog,
    env_id: &str,
    options: &OptionArgs,
) -> CliResult<NativeEnvDescriptor<'catalog>> {
    if !catalog.owns_env_id(env_id) {
        return Err(python_envs_unavailable(env_id));
    }
    Ok(catalog.descriptor_with_options(env_id, &params::option_map(&options.option)?)?)
}

/// Resolve an ID or alias and its `--option`s, once, to the host implementation they select.
///
/// The variant's implementation ID is what a command reports and records; its full option map
/// selects the same implementation again at every construction door (see [`env_config`]).
pub(super) fn resolve_env(
    catalog: &NativeEnvCatalog,
    env_id: &str,
    options: &OptionArgs,
) -> CliResult<NativeEnvVariant> {
    let options = params::option_map(&options.option)?;
    match catalog.resolve(env_id, &options) {
        Ok(variant) => Ok(variant),
        Err(_) if !catalog.owns_env_id(env_id) => Err(python_envs_unavailable(env_id)),
        Err(err) => Err(err.into()),
    }
}

/// The descriptor of a resolved variant's implementation.
pub(super) fn variant_descriptor<'catalog>(
    catalog: &'catalog NativeEnvCatalog,
    variant: &NativeEnvVariant,
) -> CliResult<NativeEnvDescriptor<'catalog>> {
    Ok(catalog.descriptor_with_options(variant.row_id(), variant.options())?)
}

/// A scalar config that builds exactly the resolved variant.
pub(super) fn env_config(variant: &NativeEnvVariant) -> NativeEnvConfig {
    NativeEnvConfig::new(variant.row_id()).with_options(variant.options().clone())
}
