use std::{
    env,
    error::Error,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const MODULE_NAME: &str = "gymnasium.envs.registration";
const DEFAULT_OUTPUT: &str = "generated/gymnasium_envs_registration.rs";
const DEFAULT_REPORT: &str = "generated/gymnasium_envs_registration.report.json";
const DEFAULT_PACKAGE_VERSION: &str = "generated/gymnasium_package_version.txt";
const DEFAULT_GENERATOR_COMMIT: &str = "generated/pyo3_bindgen_commit.txt";

#[derive(Debug)]
struct Args {
    output: PathBuf,
    report: PathBuf,
    package_version: PathBuf,
    generator_commit: PathBuf,
    check: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse(env::args_os().skip(1))?;

    if args.check {
        let temp_output = env::temp_dir().join(format!(
            "gymnasium_sys_registration_{}_generated.rs",
            std::process::id()
        ));
        let temp_report = env::temp_dir().join(format!(
            "gymnasium_sys_registration_{}_report.json",
            std::process::id()
        ));
        run_pyo3_bindgen_cli(&temp_output, &temp_report)?;
        let formatted = fs::read_to_string(&temp_output)?;
        let existing = fs::read_to_string(&args.output)?;
        let _ = fs::remove_file(&temp_output);
        let _ = fs::remove_file(&temp_report);
        if existing != formatted {
            return Err(format!(
                "generated Gymnasium registration bindings are stale: {}",
                args.output.display()
            )
            .into());
        }
        check_generator_commit_pin(&args.generator_commit)?;
        println!(
            "checked generated Gymnasium registration bindings at {}",
            args.output.display()
        );
        return Ok(());
    }

    run_pyo3_bindgen_cli(&args.output, &args.report)?;
    println!(
        "wrote generated Gymnasium registration bindings to {}",
        args.output.display()
    );
    println!(
        "wrote pyo3_bindgen generation report to {}",
        args.report.display()
    );

    let package_version = augment_report_with_package_version(&args.report)?;
    if let Some(parent) = args.package_version.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.package_version, &package_version)?;
    println!(
        "wrote pinned Gymnasium package version ({package_version}) to {}",
        args.package_version.display()
    );

    match resolve_generator_revision() {
        Some(revision) => {
            write_generator_commit_pin(&args.generator_commit, &revision)?;
            println!(
                "wrote pinned pyo3_bindgen generator revision ({revision}) to {}",
                args.generator_commit.display()
            );
        }
        None => {
            eprintln!(
                "warning: could not resolve the current pyo3_bindgen generator revision \
(PYO3_BINDGEN_BIN is set, or git resolution failed); leaving {} unchanged",
                args.generator_commit.display()
            );
        }
    }

    Ok(())
}

impl Args {
    fn parse(mut raw_args: impl Iterator<Item = OsString>) -> Result<Self, Box<dyn Error>> {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut output = manifest_dir.join(DEFAULT_OUTPUT);
        let mut report = manifest_dir.join(DEFAULT_REPORT);
        let mut package_version = manifest_dir.join(DEFAULT_PACKAGE_VERSION);
        let mut generator_commit = manifest_dir.join(DEFAULT_GENERATOR_COMMIT);
        let mut check = false;

        while let Some(arg) = raw_args.next() {
            match arg.to_string_lossy().as_ref() {
                "--output" | "-o" => {
                    output = path_arg(raw_args.next(), "--output")?;
                }
                "--report" => {
                    report = path_arg(raw_args.next(), "--report")?;
                }
                "--package-version" => {
                    package_version = path_arg(raw_args.next(), "--package-version")?;
                }
                "--generator-commit" => {
                    generator_commit = path_arg(raw_args.next(), "--generator-commit")?;
                }
                "--check" => check = true,
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other => {
                    return Err(
                        format!("unknown argument '{other}'; run with --help for usage").into(),
                    );
                }
            }
        }

        Ok(Self {
            output,
            report,
            package_version,
            generator_commit,
            check,
        })
    }
}

fn path_arg(value: Option<OsString>, flag: &str) -> Result<PathBuf, Box<dyn Error>> {
    let value = value.ok_or_else(|| format!("{flag} requires a path argument"))?;
    Ok(PathBuf::from(value))
}

fn run_pyo3_bindgen_cli(output: &Path, report: &Path) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    if let Some(parent) = report.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut command = pyo3_bindgen_command();
    let output = command
        .args(["-m", MODULE_NAME, "-o"])
        .arg(output)
        .arg("--report")
        .arg(report)
        .output()?;

    if !output.status.success() {
        return Err(format!(
            "pyo3_bindgen failed with status {}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }

    Ok(())
}

fn pyo3_bindgen_command() -> Command {
    if let Some(binary) = env::var_os("PYO3_BINDGEN_BIN") {
        return Command::new(binary);
    }

    let mut command = Command::new(env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo")));
    command
        .arg("run")
        .arg("--quiet")
        .arg("--manifest-path")
        .arg(pyo3_bindgen_manifest_path())
        .arg("-p")
        .arg("pyo3_bindgen_cli")
        .arg("--");
    command
}

fn pyo3_bindgen_manifest_path() -> PathBuf {
    env::var_os("PYO3_BINDGEN_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../pyo3_bindgen/Cargo.toml")
        })
}

/// Resolves the current revision of the `pyo3_bindgen` checkout that produces
/// these bindings. A clean checkout is represented by its commit. A dirty
/// checkout appends a fingerprint of its binary diff and porcelain status, so
/// an uncommitted generator is never misreported as the clean HEAD commit.
fn resolve_generator_revision() -> Option<String> {
    if env::var_os("PYO3_BINDGEN_BIN").is_some() {
        return None;
    }

    let manifest_dir = pyo3_bindgen_manifest_path().parent()?.to_path_buf();
    let commit_output = Command::new("git")
        .arg("-C")
        .arg(&manifest_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !commit_output.status.success() {
        return None;
    }

    let commit = String::from_utf8(commit_output.stdout)
        .ok()?
        .trim()
        .to_string();
    if commit.is_empty() {
        return None;
    }

    let status = Command::new("git")
        .arg("-C")
        .arg(&manifest_dir)
        .args(["status", "--porcelain=v1", "--untracked-files=all"])
        .output()
        .ok()?;
    let diff = Command::new("git")
        .arg("-C")
        .arg(&manifest_dir)
        .args(["diff", "--binary", "HEAD", "--"])
        .output()
        .ok()?;
    if !status.status.success() || !diff.status.success() {
        return None;
    }
    if status.stdout.is_empty() {
        return Some(commit);
    }

    let mut fingerprint = fnv1a64(&diff.stdout);
    fingerprint = fnv1a64_continue(fingerprint, &status.stdout);
    Some(format!("{commit}-dirty-fnv1a64-{fingerprint:016x}"))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_continue(0xcbf29ce484222325, bytes)
}

fn fnv1a64_continue(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn write_generator_commit_pin(path: &Path, revision: &str) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, format!("{revision}\n"))?;
    Ok(())
}

/// Compares the committed generator-revision pin against the currently
/// resolvable `pyo3_bindgen` revision. Mismatches are hard errors (the artifact
/// may have been produced by a different generator state than the one
/// pinned, which the byte comparison alone cannot detect). Missing pin files
/// or an unresolvable current revision are environmental gaps, not drift, so
/// they only produce a warning and the comparison is skipped.
fn check_generator_commit_pin(path: &Path) -> Result<(), Box<dyn Error>> {
    let pinned_revision = match fs::read_to_string(path) {
        Ok(contents) => contents.trim().to_string(),
        Err(_) => {
            eprintln!(
                "warning: pinned pyo3_bindgen generator revision file {} not found; skipping the generator-revision check",
                path.display()
            );
            return Ok(());
        }
    };

    let Some(current_revision) = resolve_generator_revision() else {
        eprintln!(
            "warning: could not resolve the current pyo3_bindgen generator revision \
(PYO3_BINDGEN_BIN is set, or git resolution failed); skipping the generator-revision check"
        );
        return Ok(());
    };

    if pinned_revision != current_revision {
        return Err(format!(
            "generated Gymnasium registration bindings are pinned to pyo3_bindgen revision {pinned_revision}, \
but the current generator is at revision {current_revision}; regenerate with \
`cargo run -p gymnasium_sys --example generate_registration --features python` to update the pin"
        )
        .into());
    }

    Ok(())
}

/// Reads the just-written `report`, resolves the installed `gymnasium` PyPI
/// package version via the same Python interpreter `pyo3_bindgen` introspected
/// (recorded as `python.executable`), and appends it to the report JSON as
/// `gymnasium_package_version`. This field is not produced by `pyo3_bindgen`
/// itself, so it is spliced in as a sibling of the report's top-level object
/// rather than requiring the report schema to be modeled and re-serialized
/// here (that schema lives upstream in the `pyo3_bindgen` checkout).
fn augment_report_with_package_version(report: &Path) -> Result<String, Box<dyn Error>> {
    let contents = fs::read_to_string(report)?;
    let value: serde_json::Value = serde_json::from_str(&contents)?;
    let python_executable = value
        .get("python")
        .and_then(|python| python.get("executable"))
        .and_then(|executable| executable.as_str())
        .ok_or("generation report is missing python.executable")?;

    let package_version = capture_gymnasium_package_version(python_executable)?;

    let insert_at = contents
        .rfind('}')
        .ok_or("generation report is not a JSON object")?;
    let (before, after) = contents.split_at(insert_at);
    let escaped_version = package_version.replace('\\', "\\\\").replace('"', "\\\"");
    let patched = format!(
        "{},\n  \"gymnasium_package_version\": \"{escaped_version}\"\n{after}",
        before.trim_end()
    );
    fs::write(report, &patched)?;

    Ok(package_version)
}

fn capture_gymnasium_package_version(python_executable: &str) -> Result<String, Box<dyn Error>> {
    let output = Command::new(python_executable)
        .args([
            "-c",
            "import importlib.metadata as metadata; print(metadata.version('gymnasium'), end='')",
        ])
        .output()?;

    if !output.status.success() {
        return Err(format!(
            "failed to read the installed Gymnasium package version via '{python_executable}'\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }

    let version = String::from_utf8(output.stdout)?.trim().to_string();
    if version.is_empty() {
        return Err("installed Gymnasium package version is empty".into());
    }

    Ok(version)
}

fn print_help() {
    println!(
        "Generate packaged Gymnasium registration bindings.\n\n\
Usage:\n  cargo run -p gymnasium_sys --example generate_registration --features python -- [OPTIONS]\n\n\
Options:\n  -o, --output <PATH>          Rust binding output path\n      --report <PATH>          JSON generation report output path\n      --package-version <PATH> Pinned Gymnasium package version output path\n      --generator-commit <PATH> Pinned pyo3_bindgen generator revision output path\n      --check                  Verify the Rust binding output without writing files\n  -h, --help                   Show this help"
    );
}
