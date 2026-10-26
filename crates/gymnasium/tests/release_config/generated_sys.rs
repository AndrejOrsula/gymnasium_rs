//! Owned policy: the generated `gymnasium_sys` artifact directory stays
//! generator-owned and its Gymnasium pin matches CI and Docker inputs.

#[test]
fn generated_gymnasium_pin_matches_ci_and_docker_inputs() {
    let root = crate::workspace_root();
    let pin = std::fs::read_to_string(
        root.join("crates/gymnasium_sys/generated/gymnasium_package_version.txt"),
    )
    .expect("the committed Gymnasium generation pin should exist")
    .trim()
    .to_string();
    assert!(
        !pin.is_empty(),
        "the committed Gymnasium generation pin should not be empty"
    );

    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect("Rust workflow should be readable");
    let dockerfile =
        std::fs::read_to_string(root.join("Dockerfile")).expect("Dockerfile should be readable");
    assert_eq!(
        crate::quoted_value(&workflow, "GYMNASIUM_VERSION"),
        pin,
        "CI must install exactly the committed Gymnasium generation pin (generation-time \
         provenance is exact-pin; the pyproject.toml range is a separate runtime claim)"
    );
    assert_eq!(
        crate::docker_arg(&dockerfile, "GYMNASIUM_VERSION"),
        pin,
        "the Docker image must install exactly the committed Gymnasium generation pin"
    );
}

#[test]
fn generated_sys_directory_contains_only_generator_owned_artifacts() {
    let root = crate::workspace_root();
    let generated = root.join("crates/gymnasium_sys/generated");
    let mut actual = std::fs::read_dir(&generated)
        .expect("gymnasium_sys generated directory should exist")
        .map(|entry| {
            entry
                .expect("generated directory entry should be readable")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect::<Vec<_>>();
    actual.sort();

    assert_eq!(
        actual,
        vec![
            "gymnasium_envs_registration.report.json",
            "gymnasium_envs_registration.rs",
            "gymnasium_package_version.txt",
            "pyo3_bindgen_commit.txt",
        ],
        "hand-maintained documentation belongs outside the generated artifact directory"
    );
    assert!(
        root.join("crates/gymnasium_sys/README.md").is_file(),
        "gymnasium_sys generation documentation should remain crate-local"
    );
}
