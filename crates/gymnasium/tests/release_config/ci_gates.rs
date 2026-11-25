//! Owned policy: CI workflow gate composition — supported feature profiles,
//! publish ordering, provenance provisioning, and the Docker truth table.

use std::fs;

fn job_block(workflow: &str, name: &str) -> String {
    let marker = format!("  {name}:\n");
    let (_, rest) = workflow
        .split_once(&marker)
        .unwrap_or_else(|| panic!("workflow should define the {name} job"));
    let mut block = String::new();
    for line in rest.lines() {
        if line.starts_with("  ") && !line.starts_with("    ") {
            break;
        }
        block.push_str(line);
        block.push('\n');
    }
    block
}

#[test]
fn rust_ci_checks_gymnasium_tui_supported_profiles() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");

    for required in [
        "TUI_LIB_PACKAGE_NAME: gymnasium_tui",
        "cargo check --locked -p ${{ env.TUI_LIB_PACKAGE_NAME }} --all-targets --verbose",
        "cargo check --locked -p ${{ env.TUI_LIB_PACKAGE_NAME }} --no-default-features --all-targets --verbose",
        "cargo check --locked -p ${{ env.TUI_LIB_PACKAGE_NAME }} --no-default-features --features runner --all-targets --verbose",
        "cargo check --locked -p ${{ env.TUI_LIB_PACKAGE_NAME }} --no-default-features --features graphics --all-targets --verbose",
        "cargo test --locked -p ${{ env.CORE_LIB_PACKAGE_NAME }} --no-default-features --features dataset --lib jsonl_reader --verbose",
        "cargo test --locked -p gymnasium_cli --no-default-features --features ratatui,dataset watch --verbose",
        "cargo test --locked -p gymnasium_cli --no-default-features --features ratatui,dataset,arrow watch --verbose",
        "cargo test --locked -p gymnasium_cli --no-default-features --features dataset watch_requires_precise --verbose",
        "cargo test --locked -p gymnasium_cli --no-default-features --features ratatui watch_requires_precise --verbose",
    ] {
        assert!(
            workflow.contains(required),
            "Rust CI should check each supported gymnasium_tui profile: {required}"
        );
    }
}

#[test]
fn stable_linux_ci_runs_the_node_resident_harness_once() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let cargo = job_block(&workflow, "cargo");

    for required in [
        "runs-on: ${{ fromJSON(matrix.toolchain == 'stable' && '[\"self-hosted\",\"Linux\",\"X64\",\"ubuntu-latest\",\"trusted\"]' || '[\"self-hosted\",\"Linux\",\"X64\",\"ubuntu-latest\"]') }}",
        "if: ${{ github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository }}",
        "      - uses: actions/setup-node@949feb2413d6458794dcd2491c4babbbce0c15c1 # v7.1.0\n        if: ${{ matrix.toolchain == 'stable' }}\n        with:\n          node-version: \"26.13.1\"",
        "      - name: stable | Node resident harness regression\n        if: ${{ matrix.toolchain == 'stable' }}\n        run: node --test .github/scripts/test_resident_webgpu.mjs",
    ] {
        assert!(
            cargo.contains(required),
            "stable Linux CI must provision the pinned Node version and run the resident harness under the existing PR guard: {required}"
        );
    }
    assert_eq!(
        cargo
            .matches("node --test .github/scripts/test_resident_webgpu.mjs")
            .count(),
        1,
        "the non-GPU Node resident harness should run exactly once in the stable matrix lane"
    );
}

#[test]
fn stable_linux_ci_runs_the_web_gate_unit_tests_once() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let cargo = job_block(&workflow, "cargo");

    // A bare `node --test web/` resolves the directory as one module path and
    // fails; the quoted glob lets Node expand it and find every test file.
    let step = "      - name: stable | Node web gate unit tests\n        if: ${{ matrix.toolchain == 'stable' }}\n        run: node --test 'web/**/*.test.mjs'";
    assert!(
        cargo.contains(step),
        "stable Linux CI must run the web gate's node:test files with the configured Node runtime: {step}"
    );
    assert_eq!(
        cargo.matches("node --test 'web/**/*.test.mjs'").count(),
        1,
        "the web gate unit tests should run exactly once in the stable matrix lane"
    );
    assert!(
        root.join("web/check_resident_failure.test.mjs").is_file(),
        "the web gate glob must match at least one node:test file"
    );
}

#[test]
fn wasm_ci_lints_the_wasm_only_targets_with_stable_clippy() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let wasm = job_block(&workflow, "wasm");

    let msrv = wasm
        .find("toolchain: ${{ env.MSRV }}")
        .expect("the wasm job should check its targets on the MSRV toolchain");
    let stable = wasm
        .find("      - uses: dtolnay/rust-toolchain@39008827e6b4319a349e9a42dfc90579dd25f1ca # stable, 2026-11-25\n        with:\n          targets: wasm32-unknown-unknown\n          components: clippy\n")
        .expect("the wasm job should install stable Clippy with the wasm32 target");
    let consumer = wasm
        .find("--features dataset,envs --target wasm32-unknown-unknown\n")
        .expect("the wasm job should keep its MSRV consumer-profile check");
    assert!(
        msrv < consumer && consumer < stable,
        "stable Clippy must be installed after the MSRV checks so they keep their toolchain"
    );
    let lint = wasm[stable..].to_owned();
    for required in [
        "cargo clippy --locked --no-deps -p gymnasium_envs --no-default-features --features cubecl-wgpu --target wasm32-unknown-unknown --test resident_async_wasm -- --deny warnings",
        "cargo clippy --locked --no-deps -p gymnasium_envs --no-default-features --features ndarray,rapier --target wasm32-unknown-unknown --test native_cpu_wasm -- --deny warnings",
        "cargo clippy --locked --no-deps -p gymnasium --no-default-features --features dataset,envs --target wasm32-unknown-unknown -- --deny warnings",
    ] {
        assert!(
            lint.contains(required),
            "the wasm job should lint each WASM-only target set after installing stable Clippy: {required}"
        );
    }
}

#[test]
fn rust_ci_owns_every_cargo_pre_commit_hook() {
    let root = crate::workspace_root();
    let config = fs::read_to_string(root.join(".pre-commit-config.yaml"))
        .expect(".pre-commit-config.yaml should be readable");
    let pre_commit = fs::read_to_string(root.join(".github/workflows/pre-commit.yml"))
        .expect(".github/workflows/pre-commit.yml should be readable");
    let rust = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");

    // The pre-commit workflow is the non-Rust lint job: it provisions no Rust
    // toolchain, so a hook that runs Cargo there depends on whatever the
    // self-hosted runner happens to carry on PATH.
    assert!(
        !pre_commit.contains("rust-toolchain"),
        "the pre-commit workflow should stay the non-Rust lint job"
    );
    let skipped: Vec<&str> = pre_commit
        .lines()
        .find_map(|line| line.trim().strip_prefix("SKIP: "))
        .expect("the pre-commit workflow should skip the Cargo hooks")
        .split(',')
        .collect();

    let mut cargo_hooks = Vec::new();
    let mut current = None;
    for line in config.lines() {
        let line = line.trim();
        if let Some(id) = line.strip_prefix("- id: ") {
            current = Some(id);
            if id.starts_with("cargo-") {
                cargo_hooks.push(id);
            }
        } else if let (Some(id), Some(entry)) = (current, line.strip_prefix("entry: "))
            && entry.starts_with("cargo ")
            && !cargo_hooks.contains(&id)
        {
            cargo_hooks.push(id);
        }
    }
    assert!(
        cargo_hooks.contains(&"site-cargo-metadata-locked"),
        "the detached site's lock hook runs Cargo: {cargo_hooks:?}"
    );
    for hook in &cargo_hooks {
        assert!(
            skipped.contains(hook),
            "the pre-commit workflow should skip the Cargo hook {hook}; Rust CI owns it"
        );
    }

    let cargo = job_block(&rust, "cargo");
    assert!(
        cargo.contains(
            "run: cargo metadata --locked --format-version 1 --manifest-path web/site/Cargo.toml > /dev/null"
        ),
        "Rust CI should run the detached site's locked-metadata check the skipped hook runs locally"
    );
}

#[test]
fn rust_ci_selects_and_cleans_the_software_vulkan_runtime() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let cargo = job_block(&workflow, "cargo");
    let setup = cargo
        .find("name: configure software Vulkan adapter (lavapipe)")
        .expect("CI must select the software adapter, not merely enumerate devices");
    let resident = cargo
        .find("name: cargo test gymnasium_core (cubecl-wgpu all targets)")
        .expect(
            "workflow should contain name: cargo test gymnasium_core (cubecl-wgpu all targets)",
        );
    assert!(
        setup < resident,
        "software adapter admission must precede resident tests"
    );
    for required in [
        "VK_DRIVER_FILES=",
        "VK_ICD_FILENAMES=",
        "CUBECL_WGPU_DEFAULT_DEVICE=Cpu",
        "XDG_RUNTIME_DIR=",
        "GITHUB_ENV",
        "lvp_icd.x86_64.json",
        "lvp_icd.json",
        "PHYSICAL_DEVICE_TYPE_CPU",
        "if ! vulkaninfo=\"$(command -v vulkaninfo)\"; then",
        "(cd \"$tools\" && apt-get download vulkan-tools)",
        "\"$vulkaninfo\" --summary > \"$XDG_RUNTIME_DIR/vulkan-summary.txt\"",
        "name: clean software Vulkan runtime",
        "if: ${{ always() && steps.vulkan.outputs.runtime != '' }}",
        "rmdir -- \"$CI_VULKAN_RUNTIME\"",
    ] {
        assert!(
            cargo.contains(required),
            "missing software Vulkan isolation: {required}"
        );
    }
    let cleanup = cargo
        .find("name: clean software Vulkan runtime")
        .expect("workflow should contain name: clean software Vulkan runtime");
    assert!(
        cleanup
            > cargo
                .find("name: stable | Generate coverage")
                .expect("workflow should contain name: stable | Generate coverage")
    );
}

#[test]
fn rust_ci_cargo_job_links_with_cc_on_x64() {
    // The trusted runner's account Cargo config reaches the checkout through
    // Cargo's parent-directory walk and links with clang 14, whose binaries hang
    // in cubecl-cpu's LLVM JIT and write no .profraw under llvm-cov.
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let cargo = job_block(&workflow, "cargo");
    let steps = cargo
        .find("    steps:\n")
        .expect("cargo job should have steps");
    assert!(
        cargo[..steps].contains("    env:\n")
            && cargo[..steps].contains("      CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER: cc\n"),
        "the cargo job must override the trusted runner's inherited clang linker for every step"
    );
}

#[test]
fn ci_builds_with_cargo_dev_defaults_and_bounded_parallelism_on_trusted_runner() {
    // The trusted runner's account Cargo config also raises every dependency to
    // opt-level 3 and wraps rustc in sccache; both multiply compile memory on the shared host.
    let root = crate::workspace_root();
    let read = |path: &str| {
        fs::read_to_string(root.join(path)).unwrap_or_else(|_| panic!("{path} should be readable"))
    };
    for path in [".github/workflows/rust.yml", ".github/workflows/python.yml"] {
        let workflow = read(path);
        let anchor = workflow
            .find("      - &rust-home\n")
            .unwrap_or_else(|| panic!("{path} should define the rust-home step"));
        let end = anchor
            + workflow[anchor..]
                .find("      - uses: ")
                .unwrap_or_else(|| panic!("{path} rust-home step should end"));
        assert!(
            workflow[anchor..end].contains(
                "printf '%s\\n' '[profile.dev.package.\"*\"]' 'opt-level = 0' '[profile.dev.build-override]' 'opt-level = 0' \\\n            > \"$RUNNER_WORKSPACE/.cargo/config.toml\"\n"
            ),
            "{path} rust-home must restore Cargo's dev opt-levels above the checkout"
        );
    }

    let rust = read(".github/workflows/rust.yml");
    let cargo = job_block(&rust, "cargo");
    let steps = cargo
        .find("    steps:\n")
        .expect("cargo job should have steps");
    for setting in [
        "      RUSTC_WRAPPER: \"\"\n",
        "      CARGO_BUILD_JOBS: \"16\"\n",
    ] {
        assert!(
            cargo[..steps].contains(setting),
            "the X64 cargo job must set {setting:?} for every step"
        );
    }

    let dockerfile = read("Dockerfile");
    let arg = dockerfile
        .find("ARG CARGO_BUILD_JOBS=\"default\"\n")
        .expect("Dockerfile should accept a Cargo job bound defaulting to one per CPU");
    let build = dockerfile
        .find("RUN cargo build ")
        .expect("Dockerfile should build the workspace with cargo");
    assert!(
        arg < build,
        "the job bound must be in scope for the image build"
    );
    assert!(
        read(".github/workflows/docker.yml")
            .contains("          build-args: |\n            CARGO_BUILD_JOBS=8\n"),
        "the CI image build must bound its fat-LTO jobs"
    );
}

#[test]
fn pages_refuses_a_stale_oniro_pin_before_compiling() {
    // The pin cycle needs only git; it used to fail after the bridge's lints and
    // native tests had spent minutes on the trusted runner.
    let root = crate::workspace_root();
    let read = |path: &str| {
        fs::read_to_string(root.join(path)).unwrap_or_else(|_| panic!("{path} should be readable"))
    };
    let workflow = read(".github/workflows/pages.yml");
    // Dev pushes and pull requests build and check the site over the same paths.
    let triggers = &workflow[workflow
        .find("\non:\n")
        .expect("Pages should declare triggers")
        ..workflow
            .find("\nconcurrency:")
            .expect("Pages should declare concurrency")];
    let paths = "    paths:\n      - \"web/**\"\n      - \"crates/gymnasium/**\"\n      - \"crates/gymnasium_core/**\"\n      - \"crates/gymnasium_envs/**\"\n      - \"Cargo.toml\"\n      - \".github/workflows/pages.yml\"\n";
    assert!(
        triggers.contains(&format!("\n  push:\n    branches:\n      - dev\n{paths}"))
            && triggers.contains(&format!("\n  pull_request:\n{paths}")),
        "Pages should build dev pushes and pull requests over the same paths"
    );
    assert!(
        workflow.contains(
            "      - &check-pins\n        name: Check the Oniro pin cycle\n        run: gymnasium_rs/web/build_site.sh --check-pins\n"
        ),
        "Pages should run build_site.sh's pin checks as their own step"
    );
    for (job, sigil) in [("build", '&'), ("publish", '*')] {
        let block = job_block(&workflow, job);
        let step = |name: &str| {
            block
                .find(&format!("      - {sigil}{name}\n"))
                .unwrap_or_else(|| panic!("Pages {job} should run {sigil}{name}"))
        };
        assert!(
            step("checkout-oniro") < step("check-pins")
                && step("check-pins") < step("install-rust"),
            "Pages {job} should check the pins after checking out Oniro and before installing Rust"
        );
    }
    let script = read("web/build_site.sh");
    let check_exit = script
        .find("    printf 'build_site: pins agree: Oniro %s, gymnasium_rs %s\\n' \"$oniro_rev\" \"$gym_pin\"\n    exit 0\n")
        .expect("--check-pins should exit once the pins agree");
    assert!(
        script.contains("--check-pins) CHECK_PINS=1; shift ;;"),
        "build_site.sh should accept --check-pins"
    );
    assert!(
        script
            .find("cargo ")
            .is_some_and(|cargo| check_exit < cargo),
        "--check-pins should stop before anything compiles"
    );
}

#[test]
fn publish_job_publishes_crates_in_dependency_order() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let propagation_script = fs::read_to_string(root.join(".github/scripts/wait-for-crate.sh"))
        .expect("registry propagation script should exist");

    assert!(
        workflow.contains("Publish crate (envs library)"),
        "publish job should publish gymnasium_envs before the gymnasium facade crate"
    );
    assert!(
        workflow.contains("--package ${{ env.ENVS_LIB_PACKAGE_NAME }}"),
        "publish job should publish gymnasium_envs via ENVS_LIB_PACKAGE_NAME"
    );

    // crates.io requires every path/version dependency to already be published,
    // so the publish steps must run in dependency order: sys, core, envs, gymnasium
    // (facade), tui, cli.
    let publish_order = [
        "--package ${{ env.SYS_LIB_PACKAGE_NAME }}",
        "--package ${{ env.CORE_LIB_PACKAGE_NAME }}",
        "--package ${{ env.ENVS_LIB_PACKAGE_NAME }}",
        "--package ${{ env.LIB_PACKAGE_NAME }}",
        "--package ${{ env.TUI_LIB_PACKAGE_NAME }}",
        "--package ${{ env.CLI_PACKAGE_NAME }}",
    ];

    let indices: Vec<usize> = publish_order
        .iter()
        .map(|needle| {
            workflow
                .find(needle)
                .unwrap_or_else(|| panic!("publish job should contain a step publishing {needle}"))
        })
        .collect();

    assert!(
        indices.windows(2).all(|pair| pair[0] < pair[1]),
        "publish steps should run in dependency order sys, core, envs, gymnasium, tui, cli: {indices:?}"
    );

    assert!(
        !workflow.contains("cargo publish --no-verify"),
        "release publication must retain Cargo's package verification"
    );
    for pair in publish_order.windows(2) {
        let current_package = pair[0]
            .strip_prefix("--package ")
            .expect("publish assertion should start with --package");
        let wait = format!("wait-for-crate.sh \"{current_package}\"");
        let wait_index = workflow
            .find(&wait)
            .unwrap_or_else(|| panic!("publish job should wait for {current_package}"));
        let current_index = workflow
            .find(pair[0])
            .expect("workflow should contain the current package marker");
        let next_index = workflow
            .find(pair[1])
            .expect("workflow should contain the next package marker");
        assert!(
            current_index < wait_index && wait_index < next_index,
            "publish job must wait for {current_package} before publishing {}",
            pair[1]
        );
    }

    for required in [
        "cargo metadata --locked --no-deps --format-version 1",
        "cargo info \"${crate_name}@${crate_version}\" --registry crates-io --locked",
        "attempts=\"${2:-30}\"",
        "delay_seconds=\"${3:-10}\"",
        "did not propagate",
        "exit 1",
    ] {
        assert!(
            propagation_script.contains(required),
            "registry propagation script should contain {required}"
        );
    }
}

#[test]
fn rust_ci_provisions_the_pinned_generator_and_requests_the_provenance_gate() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");

    for required in [
        "crates/gymnasium_sys/generated/pyo3_bindgen_commit.txt",
        "repository: AndrejOrsula/pyo3_bindgen",
        "token: ${{ secrets.PYO3_BINDGEN_CHECKOUT_TOKEN || secrets.GH_PAT || github.token }}",
        "persist-credentials: false",
        "ref: ${{ steps.generator_pin.outputs.revision }}",
        "PYO3_BINDGEN_MANIFEST_DIR: ${{ github.workspace }}/pyo3_bindgen_pinned/Cargo.toml",
        "GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test -p ${{ env.SYS_LIB_PACKAGE_NAME }} --features python --locked",
        "--example generate_registration --features python --locked -- --check",
    ] {
        assert!(
            workflow.contains(required),
            "rust CI must provision the pinned pyo3_bindgen generator and run the unified \
             provenance gate against it (missing inputs fail, nothing skips): {required}"
        );
    }

    // A separate job keeps toolchain jobs eligible as required status checks; the release
    // must still wait for it so publishing requires current generated bindings.
    assert!(
        workflow.contains("\n  provenance:"),
        "the provenance gate should be its own job, not steps inside the toolchain matrix"
    );
    let publish = workflow
        .split_once("\n  publish:")
        .expect("rust CI should define a publish job")
        .1;
    for required in ["- cargo", "- deny", "- provenance"] {
        assert!(
            publish.contains(required),
            "the publish job must wait for the `{required}` job so a release cannot skip it"
        );
    }
}

#[test]
fn deny_ci_checks_locked_default_and_all_feature_graphs() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let deny = workflow
        .split_once("\n  deny:")
        .expect("Rust workflow should define the cargo-deny job")
        .1
        .split_once("\n  release_credentials:")
        .expect("cargo-deny job should end before release credentials")
        .0;

    assert!(
        deny.contains(
            "uses: taiki-e/install-action@fe3acb53a98b62c772db35de75ce0e4595e7ca8c # v2.90.8"
        ) && deny.contains("tool: cargo-deny@0.22.1\n"),
        "cargo-deny should be one pinned, hash-checked release binary"
    );
    assert!(
        !deny.contains("EmbarkStudios/cargo-deny-action"),
        "the Docker-based cargo-deny action would pin the job to the Docker host"
    );
    for required in [
        "- name: cargo-deny (default feature graph)",
        "- name: cargo-deny (all-feature graph)",
        "run: cargo deny --locked check advisories bans licenses sources\n",
        "run: cargo deny --all-features --locked check advisories bans licenses sources\n",
    ] {
        assert!(
            deny.contains(required),
            "cargo-deny should keep both locked graph checks explicit: {required}"
        );
    }
}

#[test]
fn rust_ci_runs_the_declared_gymnasium_py_feature_profiles() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let python_job = workflow
        .split_once("\n  gymnasium_py:")
        .expect("Rust workflow should define the gymnasium_py job")
        .1
        .split_once("\n  deny:")
        .expect("gymnasium_py job should end before the deny job")
        .0;
    let run_commands: Vec<&str> = python_job
        .lines()
        .filter_map(|line| line.trim().strip_prefix("run: "))
        .collect();
    for required in [
        "cargo clippy --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features python --all-targets --no-deps --verbose -- --deny warnings",
        "cargo clippy --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features numpy --all-targets --no-deps --verbose -- --deny warnings",
        "cargo clippy --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features ndarray --all-targets --no-deps --verbose -- --deny warnings",
        "cargo clippy --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features envs --all-targets --no-deps --verbose -- --deny warnings",
        "cargo clippy --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --all-features --all-targets --no-deps --verbose -- --deny warnings",
        "cargo test --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --features python --lib --bins --tests --examples",
        "cargo test --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features envs --lib --bins --tests --examples",
        "cargo test --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features numpy --lib --bins --tests --examples",
        "cargo test --locked -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features ndarray --lib --bins --tests --examples",
    ] {
        assert!(
            run_commands
                .iter()
                .any(|command| command.contains(required)),
            "rust CI must run the declared gymnasium_py feature profiles, including the \
             standalone `envs` implication proof: {required}"
        );
    }
    // Portable runners have no system libpython for PYTHON_VERSION, and the
    // tool-cache Python reports a stale LIBDIR, so linking needs its real lib.
    let setup_python = python_job
        .find("actions/setup-python@")
        .expect("gymnasium_py should set up Python");
    let library_path = python_job
        .find(r#"run: echo "LIBRARY_PATH=${pythonLocation}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}" >> "$GITHUB_ENV""#)
        .expect("gymnasium_py must link test binaries against the selected Python");
    let first_cargo = python_job
        .find("run: cargo ")
        .expect("gymnasium_py should run Cargo");
    assert!(
        setup_python < library_path && library_path < first_cargo,
        "gymnasium_py must export LIBRARY_PATH after setup-python and before Cargo"
    );
}

#[test]
fn docker_image_builds_only_on_main_releases_and_dispatch() {
    // The image build holds the trusted X64 runner for 40-80 minutes.
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/docker.yml"))
        .expect(".github/workflows/docker.yml should be readable");
    let gate = "if: ${{ github.event_name == 'release' || github.event_name == 'workflow_dispatch' || (github.event_name == 'push' && github.ref == 'refs/heads/main') }}";
    for job in ["release_credentials", "docker"] {
        assert!(
            job_block(&workflow, job).contains(gate),
            "{job} must skip dev pushes and pull requests"
        );
    }
}

#[test]
fn docker_ci_runs_the_image_resolution_truth_table() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/docker.yml"))
        .expect(".github/workflows/docker.yml should be readable");
    assert!(
        workflow.contains("bash .docker/test_image_resolution.bash"),
        "Docker CI must exercise the local-or-remote image-resolution truth table"
    );
    let run_script = fs::read_to_string(root.join(".docker/run.bash"))
        .expect(".docker/run.bash should be readable");
    assert!(
        run_script.contains("source \"${SCRIPT_DIR}/image_resolution.bash\"")
            && run_script.contains("resolve_image_name")
            && run_script.contains("resolve_tag_argument"),
        ".docker/run.bash must resolve images and tags through the tested policy functions"
    );
}

#[test]
fn docker_inputs_are_immutable_and_the_built_image_is_smoked_before_publish() {
    let root = crate::workspace_root();
    let dockerfile =
        fs::read_to_string(root.join("Dockerfile")).expect("Dockerfile should be readable");
    let dockerignore =
        fs::read_to_string(root.join(".dockerignore")).expect(".dockerignore should be readable");
    let workflow = fs::read_to_string(root.join(".github/workflows/docker.yml"))
        .expect(".github/workflows/docker.yml should be readable");
    let container_smoke = fs::read_to_string(root.join(".github/scripts/container_smoke.py"))
        .expect(".github/scripts/container_smoke.py should be readable");

    for required in [
        "python:3.10.22-bookworm@sha256:f72a86806f92fe13a49f49aeca1db0b19ea5cf4a0470b842a01b0e14314945b8",
        "rust:1.95.0-bookworm@sha256:6258907abe69656e41cd992e0b705cdcfabcbbe3db374f92ed2d47121282d4a1",
        "gymnasium==${GYMNASIUM_VERSION}",
        "numpy==${NUMPY_VERSION}",
        "maturin==${MATURIN_VERSION}",
        "cargo build --release --workspace --all-targets --locked",
        "python3 -m maturin build --release --locked",
        "python3 -m pip install --no-cache-dir --no-deps",
    ] {
        assert!(
            dockerfile.contains(required),
            "Dockerfile must retain its immutable build/runtime contract: {required}"
        );
    }
    assert!(
        !dockerfile.contains("apt-get") && !dockerfile.contains("FROM rust:${"),
        "the image must not reintroduce mutable apt inputs or an unpinned Rust base"
    );
    for included in [
        "!.github/scripts/check_release_artifacts.py",
        "!.github/scripts/container_smoke.py",
        "!.github/scripts/wheel_smoke.py",
    ] {
        assert!(
            dockerignore.lines().any(|line| line.trim() == included),
            "Docker context must retain the installed-package smoke input: {included}"
        );
    }

    for required in [
        "Build and load image",
        "load: true",
        "push: false",
        "Smoke container startup, CLI, installed Python, and WGPU boundary",
        "docker run --rm \"${image}\" true",
        "gymnasium list | grep -Fx rs/classic_control/point_mass",
        "python3 .github/scripts/container_smoke.py",
        "container_wgpu_runtime_is_operational_or_fails_closed",
        "Push exact smoked image to GHCR",
        "docker push \"${image}\"",
        "does not match smoked image",
    ] {
        assert!(
            workflow.contains(required),
            "Docker CI must smoke the exact image before publication: {required}"
        );
    }
    let smoke_index = workflow
        .find("Smoke container startup, CLI, installed Python, and WGPU boundary")
        .expect("workflow should contain Smoke container startup, CLI, installed Python, and WGPU boundary");
    let login_index = workflow
        .find("Login to GitHub container registry")
        .expect("workflow should contain Login to GitHub container registry");
    let push_index = workflow
        .find("Push exact smoked image to GHCR")
        .expect("workflow should contain Push exact smoked image to GHCR");
    assert!(
        smoke_index < login_index && login_index < push_index,
        "container smoke must complete before registry login and mutation"
    );
    assert!(
        container_smoke.contains("from wheel_smoke import SMOKE")
            && container_smoke.contains("exec(compile(SMOKE"),
        "container Python smoke must reuse the exact wheel PointMass contract"
    );
}

#[test]
fn native_wheel_smoke_can_run_manually_without_enabling_publication() {
    const BUILD_CONDITION: &str =
        "if: ${{ github.event_name == 'release' || github.event_name == 'workflow_dispatch' }}";
    // Releases publish Linux wheels and the sdist only; Windows and macOS wheels
    // build only when a manual run opts in.
    const DEFERRED_CONDITION: &str =
        "if: ${{ github.event_name == 'workflow_dispatch' && inputs.include_deferred_platforms }}";

    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
    let dispatch = workflow
        .split_once("\n  workflow_dispatch:\n")
        .expect("Python workflow should support manual runs")
        .1
        .split_once("\nconcurrency:\n")
        .expect("manual input definitions should end before concurrency")
        .0;
    assert!(
        dispatch.contains("      include_deferred_platforms:\n")
            && dispatch.contains("        type: boolean\n")
            && dispatch.contains("        default: false\n"),
        "manual runs must skip unavailable native platforms unless explicitly selected"
    );
    for job in ["wheels_sdist", "wheels_linux"] {
        assert!(
            job_block(&workflow, job).contains(BUILD_CONDITION),
            "{job} must run for both releases and default manual verification"
        );
    }
    for job in ["wheels_windows", "wheels_macos"] {
        assert!(
            job_block(&workflow, job).contains(DEFERRED_CONDITION),
            "{job} must run only on manual opt-in while releases waive it"
        );
    }
    let credentials = workflow
        .split_once("\n  release_credentials:")
        .expect("Python workflow should define release_credentials")
        .1
        .split_once("\n  pytest:")
        .expect("release_credentials should end before pytest")
        .0;
    assert!(
        credentials.contains("if: ${{ github.event_name == 'release' }}"),
        "credential validation must remain release-only"
    );
    assert!(
        credentials.contains(
            "    if: ${{ github.event_name == 'release' || github.event_name == 'workflow_dispatch' }}\n"
        ),
        "the credential preflight serves only release and dispatch wheel jobs"
    );
    let publication = workflow
        .split_once("\n  pypi_release:")
        .expect("Python workflow should define pypi_release")
        .1;
    assert!(
        publication.contains("if: ${{ github.event_name == 'release' }}")
            && !publication.contains(BUILD_CONDITION),
        "manual wheel evidence must never enable PyPI publication"
    );
    let publication_needs = publication
        .split_once("    needs:\n")
        .expect("pypi_release should declare needs")
        .1
        .split_once("    runs-on:")
        .expect("pypi_release needs should end before runs-on")
        .0;
    for dependency in ["wheels_sdist", "wheels_linux", "release_credentials"] {
        assert!(
            publication_needs.contains(&format!("      - {dependency}\n")),
            "publication must still require {dependency}"
        );
    }
    for waived in ["wheels_windows", "wheels_macos"] {
        assert!(
            !publication_needs.contains(waived),
            "publication must not wait for the waived {waived} rows"
        );
    }
}

#[test]
fn python_rust_jobs_provision_stable_toolchain_before_cargo_use() {
    const TOOLCHAIN: &str = "dtolnay/rust-toolchain@39008827e6b4319a349e9a42dfc90579dd25f1ca";

    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
    for (job, cargo_marker) in [
        ("pytest", "maturin build --release --locked"),
        ("wheels_sdist", "PyO3/maturin-action@"),
        ("wheels_linux", "PyO3/maturin-action@"),
        ("wheels_windows", "PyO3/maturin-action@"),
        ("wheels_macos", "PyO3/maturin-action@"),
    ] {
        let block = job_block(&workflow, job);
        let toolchain_index = block
            .find(TOOLCHAIN)
            .unwrap_or_else(|| panic!("{job} should provision the pinned stable Rust toolchain"));
        let stable_input_index = block
            .find("toolchain: stable")
            .unwrap_or_else(|| panic!("{job} should select the stable toolchain explicitly"));
        let cargo_index = block
            .find(cargo_marker)
            .unwrap_or_else(|| panic!("{job} should retain its Rust-dependent build step"));
        assert!(
            toolchain_index < stable_input_index && stable_input_index < cargo_index,
            "{job} must select stable Rust before its Cargo/Maturin build"
        );
    }

    let sdist = job_block(&workflow, "wheels_sdist");
    assert!(
        sdist.find(TOOLCHAIN).expect("sdist job should contain the Rust toolchain step")
            < sdist
                .find("python .github/scripts/sdist_smoke.py --dist dist --version")
                .expect("workflow should contain python .github/scripts/sdist_smoke.py --dist dist --version"),
        "wheels_sdist must provision Rust before its source-build smoke test"
    );
    // A runner account's ~/.local/bin/maturin must not shadow the pin.
    let userbase = sdist
        .find("echo \"PYTHONUSERBASE=$userbase\" >> \"$GITHUB_ENV\"")
        .expect("wheels_sdist should select an empty Python user base");
    assert!(
        userbase
            < sdist
                .find("run: python -m pip install maturin==1.16.0")
                .expect("wheels_sdist should install the pinned maturin"),
        "wheels_sdist must empty the user base before installing maturin"
    );
}

#[test]
fn python_pytest_tests_each_candidate_wheel_in_owned_venvs() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
    let pytest = job_block(&workflow, "pytest");

    for required in [
        "runs-on: [self-hosted, Linux]\n",
        "if: ${{ github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository }}",
        "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7\n        with:\n          python-version: ${{ matrix.python-version }}\n",
        "      - name: Create job-owned pytest virtual environments",
        "venv_root=\"$(mktemp -d \"${RUNNER_TEMP}/gymnasium-rs-pytest-venvs.XXXXXX\")\"",
        "printf 'PYTEST_VENV_ROOT=%s\\n' \"${venv_root}\" >> \"${GITHUB_ENV}\"",
        "printf 'PYTEST_PYTHON=%s/build/bin/python\\n' \"${venv_root}\" >> \"${GITHUB_ENV}\"",
        "mkdir \"${venv_root}/userbase\"",
        "printf 'PYTHONUSERBASE=%s/userbase\\n' \"${venv_root}\" >> \"${GITHUB_ENV}\"",
        "MATURIN_INTERPRETER: ${{ matrix.maturin-interpreter }}",
        "\"${MATURIN_INTERPRETER}\" -m venv \"${venv_root}/build\"",
        "\"${PYTEST_PYTHON}\" -m pip install maturin==1.16.0",
        "\"${PYTEST_PYTHON}\" -m maturin build --release --locked",
        "--interpreter \"${PYTEST_PYTHON}\" --out dist",
        "GYMNASIUM_RS_EXPECT_ENVS: \"1\"",
        "TEST_PYTHONS: ${{ matrix.python-version }}",
        "for version in ${TEST_PYTHONS}; do",
        "venv_dir=\"${PYTEST_VENV_ROOT}/test-${version}\"",
        "echo \"::error::pytest failed on Python ${version}\"",
        "failed+=(\"${version}\")",
        "if (( ${#failed[@]} > 0 )); then\n            echo \"::error::pytest failed on Python ${failed[*]}\"\n            exit 1\n          fi",
        "      - name: Remove job-owned pytest virtual environments\n        if: ${{ always() }}\n",
        "\"${RUNNER_TEMP}\"/gymnasium-rs-pytest-venvs.*) ;;",
        "echo \"::error::refusing to remove non-owned pytest environments: ${venv_root}\"",
        "rm -rf -- \"${venv_root}\"",
        "test ! -e \"${venv_root}\"",
    ] {
        assert!(
            pytest.contains(required),
            "pytest must test each candidate wheel through job-owned venvs: {required}"
        );
    }

    // One cp310 leg and one abi3 leg; the abi3 wheel is built once with 3.11
    // and tested under every listed interpreter.
    assert_eq!(
        pytest.matches("          - python-version:").count(),
        2,
        "pytest must keep exactly the cp310 and abi3 legs"
    );
    for leg in [
        "          - python-version: \"3.10\"\n            python-tag: cp310\n            abi-tag: cp310\n            maturin-interpreter: python3.10\n            maturin-features: \"\"\n",
        "          - python-version: |\n              3.11\n              3.12\n              3.13\n              3.14\n            python-tag: cp311\n            abi-tag: abi3\n            maturin-interpreter: python3.11\n            maturin-features: --features python,envs,pyo3/extension-module,pyo3/abi3-py311\n",
    ] {
        assert!(pytest.contains(leg), "pytest matrix leg changed: {leg}");
    }

    // Every interpreter runs; a failure is recorded instead of exiting under
    // `set -e`, because the whole chain is the `if` condition.
    let per_interpreter = concat!(
        "            if \"python${version}\" -m venv \"${venv_dir}\" \\\n",
        "              && \"${test_python}\" -c \"import sys; assert '%d.%d' % sys.version_info[:2] == '${version}', sys.version\" \\\n",
        "              && \"${test_python}\" -m pip install \"gymnasium>=1.4.0,<2.0\" \"numpy>=2.0\" pytest \\\n",
        "              && \"${test_python}\" -m pip install --no-cache-dir --no-deps --force-reinstall dist/*.whl \\\n",
        "              && \"${test_python}\" -m pytest; then\n",
    );
    assert!(
        pytest.contains(per_interpreter),
        "each interpreter must get a fresh owned venv, the pinned test dependencies, the candidate wheel and pytest, in that order"
    );
    let test_step = pytest
        .split_once("      - name: pytest\n        shell: bash\n")
        .expect("pytest step should run under bash -eo pipefail")
        .1;
    assert!(
        test_step.contains("        run: |\n          set -euo pipefail\n          failed=()\n"),
        "pytest step must collect failures under strict bash"
    );

    let position = |marker: &str| {
        pytest
            .find(marker)
            .unwrap_or_else(|| panic!("pytest should contain {marker}"))
    };
    let order = [
        position("actions/setup-python@"),
        position("Create job-owned pytest virtual environments"),
        position("Install pinned build tool"),
        position("Check the pinned maturin runs"),
        position("Build locked ${{ matrix.python-tag }}-${{ matrix.abi-tag }} Python wheel"),
        position("      - name: pytest\n"),
        position("Remove job-owned pytest virtual environments"),
    ];
    assert!(
        order.windows(2).all(|pair| pair[0] < pair[1]),
        "pytest venv setup, pinned build, candidate tests, and cleanup must remain ordered"
    );
    assert!(
        !pytest.contains("run: python -m pip install")
            && !pytest.contains("run: pytest\n")
            && !pytest.contains("continue-on-error")
            && !pytest.contains("|| true"),
        "pytest must not fall back to the runner's Python or pytest, or mask a failure"
    );
    assert!(
        !pytest.contains("3.15")
            && !pytest.to_ascii_lowercase().contains("free-thread")
            && !pytest.to_ascii_lowercase().contains("freethread")
            && !pytest.contains("maturin-features: --features pyo3/abi3-py311"),
        "Python wheel CI must not imply untested newer or free-threaded interpreter support"
    );
}

#[test]
fn linux_wheel_job_uses_private_rust_home_and_runner_owned_output_parent() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
    let linux = job_block(&workflow, "wheels_linux");

    let rust_home = linux
        .find("      - *rust-home")
        .expect("Linux wheel builds must use runner-private Rust home");
    let toolchain = linux
        .find("uses: dtolnay/rust-toolchain@")
        .expect("Linux wheel builds must install the pinned toolchain");
    assert!(
        rust_home < toolchain,
        "runner-private Rust home must be configured before rustup runs"
    );

    let output = linux
        .find("name: Prepare runner-owned Linux wheel output directory")
        .expect("Linux wheel output parent must be created by the runner");
    let build = linux
        .find("name: Build ${{ matrix.python-tag }}-${{ matrix.abi-tag }} wheel")
        .expect("Linux wheel action must follow output preparation");
    assert!(
        output < build,
        "owned output path must precede the Docker build"
    );
    assert!(
        linux.contains("run: mkdir -p \"dist/${{ matrix.python-tag }}-${{ matrix.abi-tag }}\""),
        "Linux wheel output parent must exist before the container creates files"
    );
}

#[test]
fn release_publication_fails_closed_and_verifies_every_registry_result() {
    const MATURIN_ACTION_REVISION: &str = "e83996d129638aa358a18fbd1dfb82f0b0fb5d3b";

    let root = crate::workspace_root();
    let rust_workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let python_workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
    let docker_workflow = fs::read_to_string(root.join(".github/workflows/docker.yml"))
        .expect(".github/workflows/docker.yml should be readable");

    for job in [
        job_block(&rust_workflow, "publish"),
        job_block(&python_workflow, "pypi_release"),
        job_block(&docker_workflow, "docker"),
    ] {
        assert!(
            job.lines()
                .any(|line| line.contains("check_release_version.py")
                    && line.contains("--publication")),
            "publication must reject workspace patch overrides"
        );
    }

    for required in [
        "release_credentials:",
        "CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}",
        "Require crates.io credential",
        "Verify all six Cargo crates in crates.io",
        "bash .github/scripts/verify_cargo_release.sh",
        "check_release_version.py --version",
        "bash .github/scripts/wait-for-crate.sh \"${{ env.CLI_PACKAGE_NAME }}\"",
    ] {
        assert!(
            rust_workflow.contains(required),
            "Rust release workflow must fail closed and verify Cargo results: {required}"
        );
    }

    let publish = rust_workflow
        .split_once("\n  publish:")
        .expect("Rust workflow should define publish")
        .1;
    assert!(
        !publish.contains("if: ${{ env.CARGO_REGISTRY_TOKEN != '' }}"),
        "Cargo publish steps must not turn absent credentials into successful skips"
    );
    assert!(
        publish
            .find("check_release_version.py --version")
            .expect("Cargo publish must run the version check")
            < publish
                .find("cargo publish")
                .expect("Cargo publish should contain a cargo publish command"),
        "Cargo release metadata must be checked before registry mutation"
    );

    for required in [
        "release_credentials:",
        "PYPI_TOKEN: ${{ secrets.PYPI_TOKEN }}",
        "Require PyPI credential",
        "check_release_artifacts.py --dist dist --version",
        "pattern: release-artifacts-*",
        "merge-multiple: true",
        "args: dist/*",
        "verify_pypi_release.py --dist dist --version",
        "Install and smoke wheel (native Linux x86_64)",
        "--target linux-x86_64",
        "Install and smoke wheel (native Windows x86_64)",
        "--target windows-x86_64",
        "Install and smoke wheel (native macOS",
        "--target \"${{ matrix.smoke_target }}\"",
        "target: x86_64",
        "runner: [self-hosted, macos, x64]",
        "runner: [self-hosted, macos, arm64]",
        "runner_arch: x86_64",
        "runner_arch: arm64",
        "smoke_target: macos-x86_64",
        "smoke_target: macos-aarch64",
        "Assert native macOS ${{ matrix.runner_arch }} runner",
        "test \"$(uname -m)\" = \"${{ matrix.runner_arch }}\"",
        "self-hosted macos/x64 label must be registered on a native Intel runner",
        "self-hosted macos/arm64 label must be registered on a native arm64 runner",
        "maturin-version: v1.16.0",
        "run: test \"$(\"${PYTEST_PYTHON}\" -m maturin --version)\" = \"maturin 1.16.0\"",
        "run: test \"$(python -m maturin --version)\" = \"maturin 1.16.0\"",
        "maturin-features: --features python,envs,pyo3/extension-module,pyo3/abi3-py311",
        "--release --locked --compatibility pypi -i ${{ matrix.maturin-interpreter }} --out dist/${{ matrix.python-tag }}-${{ matrix.abi-tag }} ${{ matrix.maturin-features }}",
        "--python-tag \"${{ matrix.python-tag }}\" --abi-tag \"${{ matrix.abi-tag }}\"",
        "release-artifacts-linux-x86_64-${{ matrix.python-tag }}-${{ matrix.abi-tag }}",
        "release-artifacts-windows-x86_64-${{ matrix.python-tag }}-${{ matrix.abi-tag }}",
        "release-artifacts-${{ matrix.artifact }}-${{ matrix.python-tag }}-${{ matrix.abi-tag }}",
        "manylinux: \"2_28\"",
        "Test release checkers",
    ] {
        assert!(
            python_workflow.contains(required),
            "Python release workflow must build, smoke, and verify exact artifacts: {required}"
        );
    }
    for (job, platform) in [
        ("wheels_linux", "linux-x86_64"),
        ("wheels_windows", "windows-x86_64"),
        ("wheels_macos", "macos-x86_64/macOS-aarch64"),
    ] {
        let block = job_block(&python_workflow, job);
        for (python_tag, abi_tag, python_version) in
            [("cp310", "cp310", "3.10"), ("cp311", "abi3", "3.11")]
        {
            let profile = format!(
                "python-version: \"{python_version}\"\n            python-tag: {python_tag}\n            abi-tag: {abi_tag}"
            );
            assert!(
                block.contains(&profile),
                "{job} must build the {python_tag}-{abi_tag} wheel for {platform}"
            );
        }
        assert!(
            !block.contains("3.15")
                && !block.to_ascii_lowercase().contains("freethread")
                && !block.contains("maturin-features: --features pyo3/abi3-py311"),
            "{job} must not advertise untested Python wheel profiles"
        );
    }
    assert!(
        !python_workflow.contains("if: ${{ env.MATURIN_PYPI_TOKEN != '' }}")
            && !python_workflow.contains("--skip-existing")
            && !python_workflow.contains("--find-interpreter"),
        "PyPI publication must not skip because a token is absent or an artifact already exists"
    );
    let maturin_action_shas: Vec<&str> = python_workflow
        .lines()
        .filter_map(|line| line.split_once("PyO3/maturin-action@"))
        .map(|(_, revision)| {
            revision
                .split_whitespace()
                .next()
                .expect("maturin action pin should include a revision")
        })
        .collect();
    assert_ne!(maturin_action_shas, [] as [&str; 0]);
    assert!(
        python_workflow
            .contains("PyO3/maturin-action@e83996d129638aa358a18fbd1dfb82f0b0fb5d3b # v1.51.0"),
        "maturin action pin must retain its v1.51.0 tag association"
    );
    assert!(
        maturin_action_shas
            .iter()
            .all(|revision| *revision == MATURIN_ACTION_REVISION),
        "every maturin action use must use the audited immutable v1.51.0 commit"
    );
    assert!(
        !python_workflow.contains("runner: macos-14"),
        "retired macOS 14 arm64 label must not remain in the release matrix"
    );
    let pypi_release = python_workflow
        .split_once("\n  pypi_release:")
        .expect("Python workflow should define pypi_release")
        .1;
    assert!(
        pypi_release
            .find("check_release_version.py --version")
            .expect("PyPI publication must run the version check")
            < pypi_release
                .find("command: upload")
                .expect("PyPI publication should contain an upload command"),
        "PyPI release metadata must be checked before registry mutation"
    );

    for required in [
        "release_credentials:",
        "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}",
        "GHCR is the required release container target",
        "images: ghcr.io/${{ github.repository }}",
        "type=raw,value=${{ env.PACKAGE_VERSION }}",
        "id: build_image",
        "id: publish_image",
        "docker buildx imagetools inspect",
        "EXPECTED_DIGEST: ${{ steps.publish_image.outputs.digest }}",
        "--format '{{json .Manifest.Digest}}'",
        "jq -er '.'",
        "actual_digest",
        "does not match published digest",
        "Docker Hub is deliberately not a release target",
    ] {
        assert!(
            docker_workflow.contains(required),
            "Docker release workflow must make GHCR decisive: {required}"
        );
    }
    assert!(
        !docker_workflow.contains("DOCKERHUB_")
            && !docker_workflow.contains("login-dockerhub")
            && !docker_workflow.contains("steps.login-dockerhub.outcome"),
        "Docker Hub must not be an implicit token-conditioned release target"
    );
    let docker_release = docker_workflow
        .split_once("\n  docker:")
        .expect("Docker workflow should define docker")
        .1;
    assert!(
        docker_release
            .find("check_release_version.py --version")
            .expect("Docker release must run the version check")
            < docker_release
                .find("docker/login-action@")
                .expect("Docker release should log in before pushing"),
        "Docker release metadata must be checked before registry mutation"
    );
}

#[test]
fn release_artifact_and_wheel_smoke_helpers_are_checked_in() {
    let root = crate::workspace_root();
    let artifact_checker = root.join(".github/scripts/check_release_artifacts.py");
    let wheel_smoke = root.join(".github/scripts/wheel_smoke.py");
    let pypi_checker = root.join(".github/scripts/verify_pypi_release.py");
    let cargo_checker = root.join(".github/scripts/verify_cargo_release.sh");
    let version_checker = root.join(".github/scripts/check_release_version.py");
    let script_tests = root.join(".github/scripts/test_release_scripts.py");

    for helper in [
        &artifact_checker,
        &wheel_smoke,
        &pypi_checker,
        &cargo_checker,
        &version_checker,
        &script_tests,
    ] {
        assert!(
            helper.is_file(),
            "release helper should be checked in: {}",
            helper.display()
        );
    }

    let artifact_source =
        fs::read_to_string(artifact_checker).expect("artifact checker source should be readable");
    for required in [
        "EXPECTED_WHEEL_TARGETS",
        "linux-x86_64",
        "windows-x86_64",
        "macos-x86_64",
        "macos-aarch64",
        "METADATA",
        "WHEEL",
        "RECORD",
        "licenses/LICENSE-APACHE",
        "licenses/LICENSE-MIT",
        "sboms/gymnasium_py.cyclonedx.json",
        "Root-Is-Purelib",
        ">=1.4.0",
        "<2.0",
        "Cargo.lock",
        "validate_manifest",
        "validate_sdist",
        "PurePosixPath",
        "member.issparse()",
        "member.isdev()",
        "member.type",
        "not in",
        "duplicate member names",
        "absolute or traversal path",
        "non-regular member",
    ] {
        assert!(
            artifact_source.contains(required),
            "artifact checker must enforce deterministic manifest/content checks: {required}"
        );
    }
    assert!(
        !artifact_source.contains(".extract("),
        "sdist validation must inspect untrusted archives without extracting them"
    );

    let smoke_source =
        fs::read_to_string(wheel_smoke).expect("wheel smoke source should be readable");
    for required in [
        "python",
        "venv",
        "pip",
        "gymnasium_rs.HAS_ENVS",
        "rs/classic_control/point_mass",
        "available_env_ids",
        "np.asarray([0.25, -0.5]",
        "np.asarray([[0.25, -0.5]",
        "malformed scalar action shape",
        "malformed vector action shape",
        ".close()",
    ] {
        assert!(
            smoke_source.contains(required),
            "wheel smoke must cover the PointMass release contract: {required}"
        );
    }

    let cargo_source =
        fs::read_to_string(cargo_checker).expect("cargo checker source should be readable");
    for crate_name in [
        "gymnasium_sys",
        "gymnasium_core",
        "gymnasium_envs",
        "gymnasium",
        "gymnasium_tui",
        "gymnasium_cli",
    ] {
        assert!(
            cargo_source.contains(crate_name),
            "Cargo registry checker must verify {crate_name}"
        );
    }
    let pypi_source =
        fs::read_to_string(pypi_checker).expect("pypi checker source should be readable");
    for required in [
        "https://pypi.org/pypi/gymnasium_rs/{version}/json",
        "hashlib.sha256",
        "expected_files",
        "expected_digests",
        "actual_files",
        "actual_digests",
        "digests",
        "SHA-256",
        "info.get(\"version\")",
    ] {
        assert!(
            pypi_source.contains(required),
            "PyPI registry checker must compare exact release files/version: {required}"
        );
    }
    let version_source =
        fs::read_to_string(version_checker).expect("version checker source should be readable");
    for required in [
        "validate_release_version",
        "workspace.package",
        "_cargo_metadata",
        "--no-deps",
        "--offline",
        "_workspace_packages",
        "workspace_members",
        "_validate_internal_dependencies",
        "manifest_path",
        "dependency_path",
        "dependency_source",
        "dependency_name",
        "dependency_key",
        "rename",
        "dynamic",
        "manifest-path",
        "gymnasium_py",
    ] {
        assert!(
            version_source.contains(required),
            "release version checker must cross-check Cargo and pyproject metadata: {required}"
        );
    }
    let script_test_source =
        fs::read_to_string(script_tests).expect("script tests source should be readable");
    for required in [
        "test_sdist_rejects_absolute_and_traversal_paths",
        "test_sdist_rejects_duplicate_and_special_members",
        "test_sdist_rejects_pax_sparse_regular_member",
        "test_release_version_rejects_independent_crate_version",
        "test_release_version_rejects_internal_dependency_drift_in_all_tables",
        "test_release_version_rejects_internal_dependency_aliases",
        "build-dependencies",
        "dev-dependencies",
        "target . 'cfg(unix)' . dependencies",
        "workspace.dependencies.core_alias",
        "workspace.dependencies.evil_core",
        "core_alias.workspace",
        "evil_core.workspace",
        "package = \"gymnasium_core\"",
        "package = \"evil_core\"",
        "path-removed-registry",
        "validate_sdist",
        "assertRaises(ValueError)",
    ] {
        assert!(
            script_test_source.contains(required),
            "release helper semantic tests must cover adversarial inputs: {required}"
        );
    }
}

#[test]
fn claimed_non_wheel_platform_surfaces_are_explicitly_narrowed() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    for required in [
        "Platform support policy: Rust, dataset, and PTY evidence is claimed on",
        "Linux self-hosted only",
        "Windows/macOS release claims are limited to their",
        "Linux-only dataset and PTY release evidence",
        "--features dataset,ndarray --test dataset",
        "--features envs,runner --test dashboard_pty",
    ] {
        assert!(
            workflow.contains(required),
            "Rust workflow must make the narrowed platform claim explicit: {required}"
        );
    }
}

#[test]
fn cli_feature_test_lanes_use_distinct_target_directories() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    for (name, target_dir) in [
        (
            "watch without Arrow",
            "CARGO_TARGET_DIR: ${{ runner.temp }}/gymnasium-cli-watch-without-arrow-${{ matrix.toolchain }}",
        ),
        (
            "watch with Arrow",
            "CARGO_TARGET_DIR: ${{ runner.temp }}/gymnasium-cli-watch-with-arrow-${{ matrix.toolchain }}",
        ),
        (
            "watch missing ratatui",
            "CARGO_TARGET_DIR: ${{ runner.temp }}/gymnasium-cli-watch-missing-ratatui-${{ matrix.toolchain }}",
        ),
        (
            "watch missing dataset",
            "CARGO_TARGET_DIR: ${{ runner.temp }}/gymnasium-cli-watch-missing-dataset-${{ matrix.toolchain }}",
        ),
    ] {
        let marker = format!("      - name: cargo test gymnasium_cli ({name})");
        let (_, after_step) = workflow
            .split_once(&marker)
            .unwrap_or_else(|| panic!("CLI feature lane is missing: {name}"));
        let step = after_step
            .split_once("\n      - name:")
            .map_or(after_step, |(step, _)| step);
        assert!(
            step.contains(target_dir),
            "CLI feature lane must use its isolated target directory: {name}"
        );
    }
}

#[test]
fn ci_builds_are_locked_and_runtime_tests_exclude_benchmarks() {
    let root = crate::workspace_root();
    let rust_workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let python_workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");

    for workflow in [&rust_workflow, &python_workflow] {
        for line in workflow.lines() {
            let command_line = line.trim_start().starts_with("run: ")
                || line.trim_start().starts_with("cargo ")
                || line
                    .trim_start()
                    .starts_with("GYMNASIUM_RS_CHECK_GENERATED_SYS=");
            let cargo_command = command_line
                && (line.contains("cargo check ")
                    || line.contains("cargo test ")
                    || line.contains("cargo run ")
                    || line.contains("cargo clippy ")
                    || line.contains("cargo doc ")
                    || line.contains("cargo llvm-cov ")
                    || line.contains("cargo publish "));
            if cargo_command {
                assert!(
                    line.contains("--locked"),
                    "Cargo workflow command must use the committed lockfile: {line}"
                );
            }
            if line.contains("cargo test ") {
                assert!(
                    !line.contains("--all-targets"),
                    "runtime Cargo tests must not execute benchmark harnesses: {line}"
                );
            }
        }
    }

    assert!(
        python_workflow.contains("\"${PYTEST_PYTHON}\" -m maturin build --release --locked")
            && python_workflow.contains("--interpreter \"${PYTEST_PYTHON}\" --out dist")
            && !python_workflow.contains("pip install '.[test]'")
            && !python_workflow.contains("pip install \".[test]\""),
        "Python CI must build the extension through an explicit locked Maturin command"
    );
}

#[test]
fn python_pytest_harness_build_uses_the_committed_lockfile() {
    let root = crate::workspace_root();
    let harness = fs::read_to_string(root.join("crates/gymnasium_py/tests/pytest.rs"))
        .expect("Python pytest harness should exist");
    let cargo_invocation = harness
        .split_once("Command::new(\"cargo\")")
        .map(|(_, rest)| rest)
        .expect("Python pytest harness should invoke Cargo explicitly");
    let build_arguments = cargo_invocation
        .split_once(".args([")
        .map(|(_, rest)| rest)
        .and_then(|rest| rest.split_once("])"))
        .map(|(arguments, _)| arguments)
        .expect("Python pytest harness should keep Cargo build arguments in an array");

    assert!(
        build_arguments.contains("\"build\"") && build_arguments.contains("\"--locked\""),
        "Python pytest harness Cargo build must require the committed lockfile"
    );
}

#[test]
fn trusted_development_helpers_require_opt_in_and_preserve_argument_boundaries() {
    let root = crate::workspace_root();
    for path in [
        ".docker/build.bash",
        ".docker/join.bash",
        ".docker/run.bash",
    ] {
        let source = fs::read_to_string(root.join(path))
            .unwrap_or_else(|error| panic!("cannot read {path}: {error}"));
        assert!(
            source.contains("DOCKER_USE_SUDO"),
            "{path} must expose explicit sudo opt-in"
        );
        assert!(
            !source.contains("WITH_SUDO")
                && !source.contains("exec ${")
                && !source.contains("CMD=${*:")
                && !source.contains("BUILD_ARGS=${*:")
                && !source.contains("DOCKER_RUN_CMD[*]"),
            "{path} must keep Docker command arguments in quoted arrays"
        );
    }

    let devcontainer = fs::read_to_string(root.join(".devcontainer/devcontainer.json"))
        .expect(".devcontainer/devcontainer.json should be readable");
    for forbidden in [
        "--network=host",
        "--ipc=host",
        "--gpus=all",
        "--device=/dev/dri",
        "/dev/input",
        "/tmp/.X11-unix",
        "initializeCommand",
    ] {
        assert!(
            !devcontainer.contains(forbidden),
            "devcontainer must not grant trusted-host access by default: {forbidden}"
        );
    }

    let host_installer = fs::read_to_string(root.join(".docker/host/install_docker.bash"))
        .expect(".docker/host/install_docker.bash should be readable");
    for required in [
        "DOCKER_INSTALL_ALLOW_SUDO",
        "DOCKER_INSTALL_COMMIT=\"2b32480025b223ebfddae9a3a8bef09027680f53\"",
        "DOCKER_INSTALL_SHA256=\"fefa50ccd50efb42f438b506fc3a88574118f314aaf2a7cd5b6e1ffb1bffcf26\"",
        "raw.githubusercontent.com/docker/docker-install/${DOCKER_INSTALL_COMMIT}/install.sh",
        "sha256sum --check --status",
        "\"${SUDO[@]}\" bash \"${INSTALLER_FILE}\"",
        "NVIDIA_REPO_COMMIT=\"69f4ab797b0c6df3892f9136f7c734dac72d67fe\"",
        "NVIDIA_GPG_SHA256=\"c880576d6cf75a48e5027a871bac70fd0421ab07d2b55f30877b21f1c87959c9\"",
        "raw.githubusercontent.com/NVIDIA/libnvidia-container/${NVIDIA_REPO_COMMIT}/gpgkey",
    ] {
        assert!(
            host_installer.contains(required),
            "host Docker installer must use explicit privilege and immutable content checks: {required}"
        );
    }
    assert!(
        !host_installer.contains("https://get.docker.com | sh"),
        "host Docker installer must not execute a moving remote shell pipeline"
    );
}

#[test]
fn self_hosted_workflows_keep_platform_labels_and_reject_untrusted_pull_requests() {
    let root = crate::workspace_root();
    let rust = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let python = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
    let docker = fs::read_to_string(root.join(".github/workflows/docker.yml"))
        .expect(".github/workflows/docker.yml should be readable");
    let pre_commit = fs::read_to_string(root.join(".github/workflows/pre-commit.yml"))
        .expect(".github/workflows/pre-commit.yml should be readable");
    let dependabot = fs::read_to_string(root.join(".github/workflows/dependabot.yml"))
        .expect(".github/workflows/dependabot.yml should be readable");

    for (name, workflow) in [
        ("Rust", &rust),
        ("Python", &python),
        ("Docker", &docker),
        ("pre-commit", &pre_commit),
        ("Dependabot", &dependabot),
    ] {
        assert!(
            !workflow.contains("runs-on: ubuntu-"),
            "{name} workflow must select a self-hosted runner"
        );
        for line in workflow.lines().filter(|line| line.contains("runs-on:")) {
            assert!(
                [
                    "runs-on: [self-hosted, Linux]",
                    "runs-on: [self-hosted, Linux, X64, ubuntu-latest]",
                    "runs-on: [self-hosted, Linux, X64, ubuntu-latest, trusted]",
                    "runs-on: ${{ fromJSON(matrix.toolchain == 'stable' && '[\"self-hosted\",\"Linux\",\"X64\",\"ubuntu-latest\",\"trusted\"]' || '[\"self-hosted\",\"Linux\",\"X64\",\"ubuntu-latest\"]') }}",
                    "runs-on: [self-hosted, windows, x64]",
                    "runs-on: ${{ matrix.runner }}",
                ]
                .contains(&line.trim()),
                "{name} workflow must select a known self-hosted runner class: {line}"
            );
        }
    }
    // Portable jobs take any idle Linux runner (the trusted X64 runner, a throwaway
    // VM or an ARM64 container without Docker, sudo or GPU). `x64` jobs take the
    // trusted runner or a throwaway VM; `trusted` jobs hold a long-lived secret or
    // need the trusted runner's host.
    let portable = "    runs-on: [self-hosted, Linux]\n";
    let x64 = "    runs-on: [self-hosted, Linux, X64, ubuntu-latest]\n";
    let trusted = "    runs-on: [self-hosted, Linux, X64, ubuntu-latest, trusted]\n";
    let cargo = "    runs-on: ${{ fromJSON(matrix.toolchain == 'stable' && '[\"self-hosted\",\"Linux\",\"X64\",\"ubuntu-latest\",\"trusted\"]' || '[\"self-hosted\",\"Linux\",\"X64\",\"ubuntu-latest\"]') }}\n";
    for (workflow, job, selector) in [
        (&rust, "rustfmt", portable),
        (&rust, "wasm", portable),
        (&rust, "gymnasium_py", portable),
        (&rust, "deny", portable),
        (&python, "pytest", portable),
        (&python, "wheels_sdist", portable),
        (&docker, "release_credentials", portable),
        (&dependabot, "dependabot_automation", portable),
        (&rust, "cargo", cargo),
        (&rust, "provenance", trusted),
        (&rust, "release_credentials", trusted),
        (&rust, "publish", trusted),
        (&python, "release_credentials", trusted),
        (&python, "wheels_linux", trusted),
        (&python, "pypi_release", trusted),
        (&docker, "docker", trusted),
        (&pre_commit, "pre-commit", x64),
    ] {
        assert!(
            job_block(workflow, job).contains(selector),
            "{job} must keep its runner class: {selector}"
        );
    }
    assert!(
        job_block(&python, "wheels_windows").contains("    runs-on: [self-hosted, windows, x64]\n"),
        "wheels_windows must keep its native Windows runner"
    );
    let macos = job_block(&python, "wheels_macos");
    assert!(
        macos.contains("    runs-on: ${{ matrix.runner }}\n")
            && !macos.contains("runner: [self-hosted, Linux"),
        "wheels_macos must select only its native macOS matrix runners"
    );
    for workflow in [&rust, &python, &pre_commit] {
        assert!(
            workflow.contains("github.event.pull_request.head.repo.full_name == github.repository"),
            "self-hosted code execution must skip pull requests from another repository"
        );
    }
    // Docker's jobs skip every pull request, a superset of the fork guard.
    assert!(
        docker.matches("    if: ${{ github.event_name == 'release' || github.event_name == 'workflow_dispatch' || (github.event_name == 'push' && github.ref == 'refs/heads/main') }}\n").count() == 2,
        "self-hosted Docker jobs must not run for pull requests"
    );
    assert!(
        dependabot.contains("github.actor == 'dependabot[bot]'")
            && dependabot
                .contains("github.event.pull_request.head.repo.full_name == github.repository"),
        "credentialed Dependabot automation must require the internal bot pull request"
    );
    for required in [
        "runs-on: [self-hosted, windows, x64]",
        "runner: [self-hosted, macos, x64]",
        "runner: [self-hosted, macos, arm64]",
    ] {
        assert!(
            python.contains(required),
            "Python release workflow must keep a native self-hosted platform gate: {required}"
        );
    }
}

#[test]
fn dependabot_remains_read_only_until_required_checks_are_established() {
    let root = crate::workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/dependabot.yml"))
        .expect(".github/workflows/dependabot.yml should be readable");
    let active: String = workflow
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .flat_map(|line| [line, "\n"])
        .collect();

    assert!(
        active.contains("permissions:\n  contents: read\n  pull-requests: read\n"),
        "Dependabot metadata must use explicit read-only token permissions until required CI is enforced"
    );
    for forbidden in [
        ": write",
        "write-all",
        "gh pr ",
        "GH_TOKEN:",
        "GH_PAT",
        "pull_request_target",
        "actions/checkout@",
    ] {
        assert!(
            !active.contains(forbidden),
            "read-only Dependabot reporting must not restore mutation, elevated credentials or PR code execution: {forbidden}"
        );
    }
    for line in active.lines().filter(|line| line.contains("secrets.")) {
        assert_eq!(
            line.trim(),
            "github-token: \"${{ secrets.GITHUB_TOKEN }}\"",
            "only the read-only workflow token may reach the metadata action"
        );
    }
    for required in [
        "on: pull_request\n",
        "id: metadata\n",
        "github-token: \"${{ secrets.GITHUB_TOKEN }}\"",
        "UPDATE_TYPE: ${{ steps.metadata.outputs.update-type }}",
        "\"Update type: $UPDATE_TYPE\"",
    ] {
        assert!(
            active.contains(required),
            "Dependabot metadata must reach the summary as quoted data: {required}"
        );
    }
    assert!(
        active.contains("$GITHUB_STEP_SUMMARY"),
        "manual-review disposition must be visible in the job summary"
    );
}

#[test]
fn workflows_write_no_actions_storage() {
    // CI keeps no caches, build records or non-release artifacts.
    let root = crate::workspace_root();
    let workflows = root.join(".github/workflows");
    let mut entries: Vec<_> = fs::read_dir(&workflows)
        .expect("workflow directory should be readable")
        .map(|entry| {
            entry
                .expect("workflow directory entry should be readable")
                .path()
        })
        .filter(|path| path.extension().is_some_and(|ext| ext == "yml"))
        .collect();
    entries.sort();
    assert!(entries.len() >= 6, "every workflow should be scanned");
    for path in &entries {
        let workflow = fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        let name = path
            .file_name()
            .expect("workflow path should have a file name")
            .to_string_lossy();
        for forbidden in [
            "actions/cache@",
            "actions/cache/",
            "Swatinem/rust-cache@",
            "pre-commit/action@",
            "sccache:",
            "cache-to:",
            "cache-from:",
            "upload-pages-artifact@",
            "pre-commit-ci/lite-action@",
        ] {
            assert!(
                !workflow.contains(forbidden),
                "{name} must not write GitHub Actions storage: {forbidden}"
            );
        }
        let lines: Vec<&str> = workflow.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let input = line.trim_start();
            assert!(
                !input.starts_with("cache:") && !input.starts_with("cache-dependency-path:"),
                "{name} must not enable an action's dependency cache (line {})",
                index + 1
            );
            if line.contains("actions/upload-artifact@") {
                assert!(
                    index > 0
                        && lines[index - 1].trim() == "if: ${{ github.event_name == 'release' }}",
                    "{name} may upload artifacts only on release events (line {})",
                    index + 1
                );
            }
            if line.contains("actions/setup-node@") {
                assert!(
                    workflow.contains("package-manager-cache: false"),
                    "{name} must disable setup-node's automatic cache"
                );
            }
            if line.contains("docker/build-push-action@") {
                assert!(
                    workflow.contains("DOCKER_BUILD_RECORD_UPLOAD: \"false\""),
                    "{name} must not upload Docker build records as artifacts"
                );
            }
        }
    }

    let python =
        fs::read_to_string(workflows.join("python.yml")).expect("python.yml should be readable");
    let sdist = job_block(&python, "wheels_sdist");
    for required in [
        "      - &retain-outputs\n",
        "        shell: python\n",
        "os.environ",
        "\"RUNNER_WORKSPACE\"], \"release-outputs\"",
        "refusing to overwrite",
        "hashlib.sha256",
    ] {
        assert!(
            sdist.contains(required),
            "the retention step must keep hashed outputs beside the checkout: {required}"
        );
    }
    for (job, dist, pattern, marker) in [
        (
            "wheels_sdist",
            "RETAIN_DIST: dist\n",
            "RETAIN_PATTERN: \"*.tar.gz\"\n",
            "      - &retain-outputs\n",
        ),
        (
            "wheels_linux",
            "RETAIN_DIST: dist/${{ matrix.python-tag }}-${{ matrix.abi-tag }}\n",
            "RETAIN_PATTERN: \"*.whl\"\n",
            "      - *retain-outputs\n",
        ),
        (
            "wheels_windows",
            "RETAIN_DIST: dist/${{ matrix.python-tag }}-${{ matrix.abi-tag }}\n",
            "RETAIN_PATTERN: \"*.whl\"\n",
            "      - *retain-outputs\n",
        ),
        (
            "wheels_macos",
            "RETAIN_DIST: dist/${{ matrix.python-tag }}-${{ matrix.abi-tag }}\n",
            "RETAIN_PATTERN: \"*.whl\"\n",
            "      - *retain-outputs\n",
        ),
    ] {
        let block = job_block(&python, job);
        assert!(
            block.contains(dist) && block.contains(pattern),
            "{job} must name the outputs it retains"
        );
        let retain = block
            .find(marker)
            .unwrap_or_else(|| panic!("{job} must keep its outputs on the runner"));
        let smoke = block
            .find("_smoke.py --dist")
            .unwrap_or_else(|| panic!("{job} must smoke its outputs"));
        let upload = block
            .find("actions/upload-artifact@")
            .unwrap_or_else(|| panic!("{job} must keep its release upload"));
        assert!(
            smoke < retain && retain < upload,
            "{job} must retain only smoked outputs, before the release-only upload"
        );
    }
}
