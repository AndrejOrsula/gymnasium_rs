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

#[derive(Debug)]
struct Args {
    output: PathBuf,
    report: PathBuf,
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

    Ok(())
}

impl Args {
    fn parse(mut raw_args: impl Iterator<Item = OsString>) -> Result<Self, Box<dyn Error>> {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut output = manifest_dir.join(DEFAULT_OUTPUT);
        let mut report = manifest_dir.join(DEFAULT_REPORT);
        let mut check = false;

        while let Some(arg) = raw_args.next() {
            match arg.to_string_lossy().as_ref() {
                "--output" | "-o" => {
                    output = path_arg(raw_args.next(), "--output")?;
                }
                "--report" => {
                    report = path_arg(raw_args.next(), "--report")?;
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
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../pyo3_bindgen/Cargo.toml")
        })
}

fn print_help() {
    println!(
        "Generate packaged Gymnasium registration bindings.\n\n\
Usage:\n  cargo run -p gymnasium_sys --example generate_registration --features python -- [OPTIONS]\n\n\
Options:\n  -o, --output <PATH>  Rust binding output path\n      --report <PATH>  JSON generation report output path\n      --check          Verify the Rust binding output without writing files\n  -h, --help           Show this help"
    );
}
