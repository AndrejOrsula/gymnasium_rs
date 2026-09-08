//! Environment-parameter arguments and output across every command that constructs an
//! environment, driven as subprocesses so the tested surface is the shipped one.

#[cfg(all(feature = "envs", feature = "dataset"))]
use crate::temp_path;
#[cfg(all(feature = "python", not(feature = "envs")))]
use crate::{gymnasium, stderr};
#[cfg(feature = "envs")]
use crate::{gymnasium, stderr, stdout};

/// `params <id>` prints the searchable axes as optimiser-DSL lines.
#[test]
#[cfg(feature = "envs")]
fn params_prints_the_searchable_axes_as_dsl_lines() {
    let output = gymnasium(&["params", "rs/classic_control/cart_pole"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);

    assert!(
        stdout.contains("gravity=uniform(5, 15)"),
        "stdout: {stdout}"
    );
    assert!(
        stdout.contains("mass_cart=loguniform(0.5, 2)"),
        "stdout: {stdout}"
    );
    // Static fields and non-`F64` kinds are not axes of the searchable space, so the default
    // output omits them rather than advertising a search that cannot run.
    assert!(!stdout.contains("x_threshold"), "stdout: {stdout}");
    assert!(!stdout.contains("sutton_barto_reward"), "stdout: {stdout}");
}

/// `params --all` prints every field, with the non-searchable ones as fixed literals.
#[test]
#[cfg(feature = "envs")]
fn params_all_prints_every_field_with_fixed_literals_for_the_rest() {
    let output = gymnasium(&["params", "rs/classic_control/cart_pole", "--all"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);

    assert!(
        stdout.contains("gravity=uniform(5, 15)"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("x_threshold=2.4"), "stdout: {stdout}");
    assert!(
        stdout.contains("sutton_barto_reward=bool"),
        "stdout: {stdout}"
    );
}

/// An alias resolves, and a resident-only row answers too: a schema is discovery, not
/// construction.
#[test]
#[cfg(feature = "envs")]
fn params_accepts_an_alias_and_a_resident_only_row() {
    let aliased = gymnasium(&["params", "rs/classic_control/cartpole"]);
    assert!(aliased.status.success(), "stderr: {}", stderr(&aliased));
    assert!(stdout(&aliased).contains("gravity=uniform(5, 15)"));

    let resident = gymnasium(&["params", "rs/classic_control/flappy"]);
    assert!(resident.status.success(), "stderr: {}", stderr(&resident));
    let resident = stdout(&resident);
    assert!(resident.contains("gravity=uniform("), "stdout: {resident}");
    assert!(
        resident.contains("flap_velocity=uniform("),
        "stdout: {resident}"
    );
}

/// `list --params` prints each row's schema indented under its ID.
#[test]
#[cfg(feature = "envs")]
fn list_params_prints_each_schema_under_its_id() {
    let output = gymnasium(&["list", "--params"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let listed = stdout(&output);
    assert!(
        listed.contains("rs/classic_control/cart_pole\n  gravity=uniform(5, 15)"),
        "stdout: {listed}"
    );
    // Plain `list` is unchanged, so a consumer that only wants IDs keeps reading it as before.
    let plain = stdout(&gymnasium(&["list"]));
    assert!(!plain.contains("gravity="), "stdout: {plain}");
}

/// `--param` is accepted by check, rollout, record, and view, and is echoed once.
#[test]
#[cfg(feature = "envs")]
fn every_constructing_command_accepts_a_parameter_override() {
    let checked = gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--seed",
        "1",
        "--param",
        "gravity=5",
    ]);
    assert!(checked.status.success(), "stderr: {}", stderr(&checked));
    let checked = stdout(&checked);
    assert!(checked.contains("params: gravity=5"), "stdout: {checked}");
    assert!(checked.contains("check: ok"), "stdout: {checked}");

    let rolled = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--param",
        "gravity=5",
    ]);
    assert!(rolled.status.success(), "stderr: {}", stderr(&rolled));
    assert!(stdout(&rolled).contains("params: gravity=5"));

    #[cfg(feature = "dataset")]
    {
        let path = temp_path("gymnasium-param-record", "jsonl");
        let recorded = gymnasium(&[
            "record",
            "rs/classic_control/cart_pole",
            path.to_str().expect("utf-8 temp path"),
            "--steps",
            "2",
            "--param",
            "gravity=5",
        ]);
        assert!(recorded.status.success(), "stderr: {}", stderr(&recorded));
        assert!(stdout(&recorded).contains("params: gravity=5"));
        let contents = std::fs::read_to_string(&path).expect("recorded dataset");
        assert!(
            contents.contains("\"env_params\":\"gravity=5\""),
            "the recorded world is part of the dataset's identity: {contents}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(feature = "ratatui")]
    {
        let viewed = gymnasium(&[
            "view",
            "rs/classic_control/cart_pole",
            "--count",
            "1",
            "--param",
            "gravity=5",
        ]);
        assert!(viewed.status.success(), "stderr: {}", stderr(&viewed));
    }
}

/// An override changes the simulated world, not just the printed line.
#[test]
#[cfg(feature = "envs")]
fn an_override_changes_the_transitions_a_rollout_produces() {
    let default = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "3",
        "--seed",
        "5",
    ]);
    let overridden = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "3",
        "--seed",
        "5",
        "--param",
        "gravity=15",
    ]);
    assert!(default.status.success(), "stderr: {}", stderr(&default));
    assert!(
        overridden.status.success(),
        "stderr: {}",
        stderr(&overridden)
    );
    assert_ne!(stdout(&default), stdout(&overridden));
}

/// A static field is writable at construction through `--param`, which no later door allows.
#[test]
#[cfg(feature = "envs")]
fn a_static_field_is_writable_at_construction() {
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--param",
        "x_threshold=1.5",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(stdout(&output).contains("params: x_threshold=1.5"));
}

/// A rejected override names the field and constructs nothing.
#[test]
#[cfg(feature = "envs")]
fn a_rejected_override_fails_before_construction() {
    let unknown = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--param",
        "not_a_parameter=1",
    ]);
    assert!(!unknown.status.success());
    assert!(
        stderr(&unknown).contains("not_a_parameter"),
        "stderr: {}",
        stderr(&unknown)
    );

    let out_of_domain = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--param",
        "gravity=-1",
    ]);
    assert!(!out_of_domain.status.success());
    assert!(
        stderr(&out_of_domain).contains("gravity"),
        "stderr: {}",
        stderr(&out_of_domain)
    );

    let malformed = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--param",
        "gravity",
    ]);
    assert!(!malformed.status.success());
    assert!(
        stderr(&malformed).contains("NAME=VALUE"),
        "stderr: {}",
        stderr(&malformed)
    );
}

/// Every catalog row accepts an override of its first searchable field.
///
/// Driving the whole catalog is the point: a per-environment schema that publishes a name the
/// CLI cannot then write would be a contract that only looks complete.
#[test]
#[cfg(feature = "envs")]
fn every_host_row_accepts_an_override_of_its_first_searchable_field() {
    let catalog = gymnasium::envs::NativeEnvCatalog::new().expect("native catalog");
    for id in catalog.ids() {
        let schema = catalog.descriptor(id).expect("descriptor").params_schema();
        let field = schema
            .searchable_fields()
            .next()
            .unwrap_or_else(|| panic!("{id} publishes no searchable field"));
        let assignment = format!("{}={}", field.name, field.format(field.default_range.0));
        let output = gymnasium(&["rollout", id, "--steps", "1", "--param", &assignment]);
        assert!(
            output.status.success(),
            "{id} rejected {assignment}: {}",
            stderr(&output)
        );
        assert!(
            stdout(&output).contains(&format!("params: {assignment}")),
            "{id} did not echo {assignment}"
        );
    }
}

/// `--param` is refused for a Python-hosted environment rather than silently ignored.
#[test]
#[cfg(all(feature = "python", not(feature = "envs")))]
fn python_hosted_environments_refuse_parameter_overrides() {
    let output = gymnasium(&["rollout", "CartPole-v1", "--param", "gravity=5"]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("Rust-native"),
        "stderr: {}",
        stderr(&output)
    );
}
