//! Environment-parameter arguments and output across every command that constructs an
//! environment, driven as subprocesses so the tested surface is the shipped one.

#[cfg(feature = "envs")]
use gymnasium::envs::NativeEnvCatalog;
#[cfg(feature = "envs")]
use std::collections::BTreeSet;
#[cfg(feature = "envs")]
use std::env;
#[cfg(any(feature = "envs", feature = "dataset"))]
use std::fs;
#[cfg(feature = "dataset")]
use std::io;
#[cfg(feature = "envs")]
use std::path::Path;

/// `params <id>` prints the searchable axes as optimiser-DSL lines.
#[test]
#[cfg(feature = "envs")]
fn params_prints_the_searchable_axes_as_dsl_lines() {
    let output = crate::gymnasium(&[
        "params",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);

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

/// Rewrites every fixture under `tests/fixtures/params/` when set (to any value), in this test and
/// in the `gymnasium.params/1` JSON emitter's unit test, instead of comparing against them.
#[cfg(feature = "envs")]
const BLESS_PARAMS_FIXTURES: &str = "GYMNASIUM_BLESS_PARAMS_FIXTURES";

/// The text DSL that `params <id>` and `params <id> --all` print is pinned byte for byte for every
/// native row, so a structured emitter added beside it cannot change it unnoticed.
///
/// Each fixture `tests/fixtures/params/<id with '/' as "__">.dsl.txt` is a transcript: a
/// `$ gymnasium params <id>[ --all]` header line followed by that command's exact stdout bytes.
/// Without the `rapier` and `rapier3d` features the catalog lacks the physics rows, so a fixture
/// without a catalog row can only be judged stale by a `rapier3d` build.
#[test]
#[cfg(feature = "envs")]
fn params_text_output_matches_its_byte_golden_for_every_native_row() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/params");
    let bless = env::var_os(BLESS_PARAMS_FIXTURES).is_some();
    let catalog = NativeEnvCatalog::new().expect("native catalog");
    let mut expected = BTreeSet::new();
    let mut mismatched = Vec::new();
    for id in catalog.all_ids() {
        assert!(
            !id.contains("__"),
            "{id}: the fixture name mapping ('/' to \"__\") needs IDs without \"__\""
        );
        let name = format!("{}.dsl.txt", id.replace('/', "__"));
        let mut actual = Vec::new();
        for args in [&["params", id][..], &["params", id, "--all"][..]] {
            let output = crate::gymnasium(args);
            assert!(
                output.status.success(),
                "{}: {}",
                args.join(" "),
                crate::stderr(&output)
            );
            actual.extend_from_slice(format!("$ gymnasium {}\n", args.join(" ")).as_bytes());
            actual.extend_from_slice(&output.stdout);
        }
        let path = directory.join(&name);
        if bless {
            fs::create_dir_all(&directory).expect("create the params fixture directory");
            fs::write(&path, &actual).expect("rewrite a params text fixture");
        } else if fs::read(&path).ok().as_deref() != Some(actual.as_slice()) {
            mismatched.push(format!("{id} ({name})"));
        }
        expected.insert(name);
    }
    assert!(
        mismatched.is_empty(),
        "the `params` text output differs from its byte golden for: {}\nThe DSL text is a \
         published contract. If the change is intentional, rerun with {BLESS_PARAMS_FIXTURES}=1 \
         and review the fixture diff under tests/fixtures/params/ as a contract change.",
        mismatched.join(", ")
    );
    let present: BTreeSet<String> = fs::read_dir(&directory)
        .expect("read the params fixture directory")
        .map(|entry| {
            entry
                .expect("params fixture entry")
                .file_name()
                .into_string()
                .expect("UTF-8 fixture name")
        })
        .filter(|name| name.ends_with(".dsl.txt"))
        .collect();
    let missing: Vec<&String> = expected.difference(&present).collect();
    assert!(
        missing.is_empty(),
        "missing params text fixtures: {missing:?}"
    );
    #[cfg(feature = "rapier3d")]
    {
        let stale: Vec<&String> = present.difference(&expected).collect();
        assert!(
            stale.is_empty(),
            "params text fixtures without a native catalog row (delete them): {stale:?}"
        );
    }
}

/// `params --all` prints every field, with the non-searchable ones as fixed literals.
#[test]
#[cfg(feature = "envs")]
fn params_all_prints_every_field_with_fixed_literals_for_the_rest() {
    let output = crate::gymnasium(&[
        "params",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--all",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);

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

/// An alias resolves, and Flappy, once the resident-only row, answers like any other.
#[test]
#[cfg(feature = "envs")]
fn params_accepts_an_alias_and_flappy() {
    let aliased = crate::gymnasium(&["params", "rs/classic_control/cartpole"]);
    assert!(
        aliased.status.success(),
        "stderr: {}",
        crate::stderr(&aliased)
    );
    assert!(crate::stdout(&aliased).contains("gravity=uniform(5, 15)"));

    let resident = crate::gymnasium(&["params", "rs/classic_control/flappy"]);
    assert!(
        resident.status.success(),
        "stderr: {}",
        crate::stderr(&resident)
    );
    let resident = crate::stdout(&resident);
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
    let output = crate::gymnasium(&["list", "--params"]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let listed = crate::stdout(&output);
    assert!(
        listed.contains("rs/classic_control/cart_pole\n  gravity=uniform(5, 15)"),
        "stdout: {listed}"
    );
    // Plain `list` is unchanged, so a consumer that only wants IDs keeps reading it as before.
    let plain = crate::stdout(&crate::gymnasium(&["list"]));
    assert!(!plain.contains("gravity="), "stdout: {plain}");
}

/// `--param` is accepted by check, rollout, record, and view, and is echoed once.
#[test]
#[cfg(feature = "envs")]
fn every_constructing_command_accepts_a_parameter_override() {
    let checked = crate::gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--seed",
        "1",
        "--param",
        "gravity=5",
    ]);
    assert!(
        checked.status.success(),
        "stderr: {}",
        crate::stderr(&checked)
    );
    let checked = crate::stdout(&checked);
    assert!(checked.contains("params: gravity=5"), "stdout: {checked}");
    assert!(checked.contains("check: ok"), "stdout: {checked}");

    let rolled = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--steps",
        "2",
        "--param",
        "gravity=5",
    ]);
    assert!(
        rolled.status.success(),
        "stderr: {}",
        crate::stderr(&rolled)
    );
    assert!(crate::stdout(&rolled).contains("params: gravity=5"));

    #[cfg(feature = "dataset")]
    {
        let path = crate::temp_path("gymnasium-param-record", "jsonl");
        let recorded = crate::gymnasium(&[
            "record",
            "rs/classic_control/cart_pole",
            "--option",
            "action=discrete",
            path.to_str().expect("utf-8 temp path"),
            "--steps",
            "2",
            "--param",
            "gravity=5",
        ]);
        assert!(
            recorded.status.success(),
            "stderr: {}",
            crate::stderr(&recorded)
        );
        assert!(crate::stdout(&recorded).contains("params: gravity=5"));
        let contents = fs::read_to_string(&path).expect("recorded dataset");
        assert!(
            contents.contains("\"env_params\":\"gravity=5\""),
            "the recorded world is part of the dataset's identity: {contents}"
        );
        let _ = fs::remove_file(&path);
    }

    #[cfg(feature = "ratatui")]
    {
        let viewed = crate::gymnasium(&[
            "view",
            "rs/classic_control/cart_pole",
            "--option",
            "action=discrete",
            "--count",
            "1",
            "--param",
            "gravity=5",
        ]);
        assert!(
            viewed.status.success(),
            "stderr: {}",
            crate::stderr(&viewed)
        );
    }
}

/// The recorder supplies the same canonical provenance to JSONL and delayed Arrow writers,
/// including zero-step recordings and both scalar/vector action families.
#[test]
#[cfg(feature = "dataset")]
fn recorded_parameter_provenance_round_trips_for_every_recording_branch() {
    for (id, options, explicit_default, expected) in [
        (
            "rs/classic_control/cart_pole",
            &["--option", "action=discrete"][..],
            "tau=0.02",
            "gravity=5,tau=0.02",
        ),
        (
            "rs/classic_control/pendulum",
            &[][..],
            "dt=0.05",
            "gravity=5,dt=0.05",
        ),
    ] {
        for num_envs in ["1", "2"] {
            for steps in ["0", "2"] {
                let path = crate::temp_path("gymnasium-parameter-provenance", "jsonl");
                #[cfg(feature = "arrow")]
                let arrow_path = path.with_extension("arrow");
                let mut args = vec![
                    "record",
                    id,
                    path.to_str().expect("temporary dataset path must be UTF-8"),
                    "--num-envs",
                    num_envs,
                    "--steps",
                    steps,
                    "--param",
                    explicit_default,
                    "--param",
                    "g=5",
                ];
                args.extend(options);
                #[cfg(feature = "arrow")]
                let args = {
                    let mut args = args;
                    args.extend([
                        "--arrow",
                        arrow_path
                            .to_str()
                            .expect("temporary dataset path must be UTF-8"),
                    ]);
                    args
                };
                let output = crate::gymnasium(&args);
                assert!(
                    output.status.success(),
                    "stderr: {}",
                    crate::stderr(&output)
                );
                assert!(crate::stdout(&output).contains(&format!("params: {expected}")));

                let mut reader = gymnasium::JsonlTrajectoryReader::new(io::BufReader::new(
                    fs::File::open(&path).expect("failed to open recorded JSONL dataset"),
                ));
                let batch = reader
                    .next_batch::<f32, serde_json::Value, f32>()
                    .expect("failed to read recorded JSONL batch")
                    .expect("one recorded batch");
                assert_eq!(
                    batch
                        .metadata()
                        .tags()
                        .get("env_params")
                        .map(String::as_str),
                    Some(expected)
                );
                assert!(
                    reader
                        .next_batch::<f32, serde_json::Value, f32>()
                        .expect("failed to read recorded JSONL batch")
                        .is_none()
                );
                drop(reader);

                #[cfg(feature = "arrow")]
                {
                    let summary = gymnasium::summarize_arrow_ipc(&arrow_path)
                        .expect("failed to summarize Arrow IPC dataset");
                    let metadata: gymnasium::DatasetMetadata =
                        serde_json::from_str(&summary.metadata()["gymnasium_rs.dataset_metadata"])
                            .expect("failed to deserialize dataset metadata");
                    assert_eq!(&metadata, batch.metadata());
                    fs::remove_file(arrow_path).expect("failed to remove temporary dataset");
                }
                fs::remove_file(path).expect("failed to remove temporary dataset");
            }
        }
    }
}

/// An override changes the simulated world, not just the printed line.
#[test]
#[cfg(feature = "envs")]
fn an_override_changes_the_transitions_a_rollout_produces() {
    let default = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--steps",
        "3",
        "--seed",
        "5",
    ]);
    let overridden = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--steps",
        "3",
        "--seed",
        "5",
        "--param",
        "gravity=15",
    ]);
    assert!(
        default.status.success(),
        "stderr: {}",
        crate::stderr(&default)
    );
    assert!(
        overridden.status.success(),
        "stderr: {}",
        crate::stderr(&overridden)
    );
    assert_ne!(crate::stdout(&default), crate::stdout(&overridden));
}

/// A static field is writable at construction through `--param`, which no later door allows.
#[test]
#[cfg(feature = "envs")]
fn a_static_field_is_writable_at_construction() {
    let output = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--steps",
        "1",
        "--param",
        "x_threshold=1.5",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    assert!(crate::stdout(&output).contains("params: x_threshold=1.5"));
}

/// A rejected override names the field and constructs nothing.
#[test]
#[cfg(feature = "envs")]
fn a_rejected_override_fails_before_construction() {
    let unknown = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--param",
        "not_a_parameter=1",
    ]);
    assert!(!unknown.status.success());
    assert!(
        crate::stderr(&unknown).contains("not_a_parameter"),
        "stderr: {}",
        crate::stderr(&unknown)
    );

    let out_of_domain = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--param",
        "gravity=-1",
    ]);
    assert!(!out_of_domain.status.success());
    assert!(
        crate::stderr(&out_of_domain).contains("gravity"),
        "stderr: {}",
        crate::stderr(&out_of_domain)
    );

    let malformed = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--param",
        "gravity",
    ]);
    assert!(!malformed.status.success());
    assert!(
        crate::stderr(&malformed).contains("NAME=VALUE"),
        "stderr: {}",
        crate::stderr(&malformed)
    );
}

/// Every catalog row accepts an override of its first searchable field.
///
/// Driving the whole catalog is the point: a per-environment schema that publishes a name the
/// CLI cannot then write would be a contract that only looks complete.
#[test]
#[cfg(feature = "envs")]
fn every_host_row_accepts_an_override_of_its_first_searchable_field() {
    let catalog = NativeEnvCatalog::new().expect("native catalog");
    for id in catalog.ids() {
        let schema = catalog.descriptor(id).expect("descriptor").params_schema();
        let (field, value) = if let Some(field) = schema.searchable_fields().next() {
            (field, field.default_range.0)
        } else {
            // A schema with only discrete controls (Blackjack's bool switches) has no box-search
            // axes, but dynamic fields are still writable through the map codec and CLI.
            let field = schema
                .fields()
                .iter()
                .find(|field| field.mutability.is_dynamic())
                .unwrap_or_else(|| panic!("{id} has no searchable or dynamic parameter"));
            let value = match field.kind {
                gymnasium::ParamKind::Bool => 1.0 - field.default,
                gymnasium::ParamKind::I64 => {
                    let lower = field.domain.0.ceil();
                    let upper = field.domain.1.floor();
                    [lower, upper]
                        .into_iter()
                        .find(|candidate| {
                            *candidate != field.default && field.check(*candidate).is_ok()
                        })
                        .unwrap_or_else(|| {
                            panic!("{id} has no alternate valid value for {}", field.name)
                        })
                }
                gymnasium::ParamKind::F64 => {
                    panic!("{id} has a dynamic F64 parameter missing from searchable fields")
                }
            };
            assert_ne!(
                value, field.default,
                "{id} override must change {}",
                field.name
            );
            (field, value)
        };
        assert!(
            field.mutability.is_dynamic(),
            "{id}: {} must be dynamic",
            field.name
        );
        let assignment = format!("{}={}", field.name, field.format(value));
        let output = crate::gymnasium(&["rollout", id, "--steps", "1", "--param", &assignment]);
        assert!(
            output.status.success(),
            "{id} rejected {assignment}: {}",
            crate::stderr(&output)
        );
        assert!(
            crate::stdout(&output).contains(&format!("params: {assignment}")),
            "{id} did not echo {assignment}"
        );
    }
}

/// `--param` is refused for a Python-hosted environment rather than silently ignored.
#[test]
#[cfg(all(feature = "python", not(feature = "envs")))]
fn python_hosted_environments_refuse_parameter_overrides() {
    let output = crate::gymnasium(&["rollout", "CartPole-v1", "--param", "gravity=5"]);
    assert!(!output.status.success());
    assert!(
        crate::stderr(&output).contains("Rust-native"),
        "stderr: {}",
        crate::stderr(&output)
    );
}
