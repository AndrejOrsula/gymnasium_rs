//! Native environment listing and checks, including builds without native support.

#[cfg(feature = "envs")]
use ::gymnasium::envs::NativeEnvCatalog;

#[test]
#[cfg(feature = "envs")]
fn check_runs_against_native_cart_pole() {
    let output = crate::gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--seed",
        "1",
    ]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(stdout.contains("env_id: rs/classic_control/cart_pole"));
    assert!(stdout.contains("check: ok"));
    assert!(stdout.contains("issues: 0"));

    let strict = crate::gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--seed",
        "1",
        "--strict",
    ]);
    assert!(
        strict.status.success(),
        "stderr: {}",
        crate::stderr(&strict)
    );
}

#[test]
#[cfg(feature = "envs")]
fn native_discovery_check_and_rollout_cover_catalog_continuous_action_envs() {
    let listed = crate::gymnasium(&["list"]);
    assert!(
        listed.status.success(),
        "stderr: {}",
        crate::stderr(&listed)
    );
    let listed = crate::stdout(&listed);
    assert!(
        listed.contains("rs/classic_control/pendulum"),
        "stdout: {listed}"
    );
    assert!(
        listed.contains("rs/classic_control/mountain_car"),
        "stdout: {listed}"
    );
    assert!(
        listed.contains("rs/classic_control/point_mass"),
        "stdout: {listed}"
    );

    let catalog = NativeEnvCatalog::new().expect("native environment catalog should construct");
    for env_id in catalog.continuous_ids() {
        let checked = crate::gymnasium(&["check", env_id, "--seed", "1"]);
        assert!(
            checked.status.success(),
            "{env_id} stderr: {}",
            crate::stderr(&checked)
        );
        assert!(
            crate::stdout(&checked).contains("check: ok"),
            "{env_id}: {}",
            crate::stdout(&checked)
        );

        let rollout = crate::gymnasium(&["rollout", env_id, "--steps", "2", "--seed", "2"]);
        assert!(
            rollout.status.success(),
            "{env_id} stderr: {}",
            crate::stderr(&rollout)
        );
        let rollout = crate::stdout(&rollout);
        let expected_shape = match env_id {
            "rs/classic_control/pendulum" => "[3]".to_owned(),
            "rs/classic_control/mountain_car" => "[2]".to_owned(),
            "rs/classic_control/point_mass" => "[4]".to_owned(),
            // Keep the original classic-control contracts above explicit. New
            // continuous catalog rows use their published descriptor shape.
            other => {
                let shape = catalog
                    .descriptor(other)
                    .expect("continuous catalog descriptor")
                    .observation_schema()
                    .shape();
                format!("{shape:?}")
            }
        };
        assert!(
            rollout.contains(&format!("reset: shape={expected_shape}")),
            "{env_id} stdout: {rollout}"
        );
        assert!(rollout.contains("step=1"), "{env_id} stdout: {rollout}");
    }
}

#[test]
#[cfg(not(feature = "envs"))]
fn native_commands_report_missing_envs_feature() {
    let output = crate::gymnasium(&["check", "rs/classic_control/cart_pole"]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    assert!(
        crate::stderr(&output).contains("rebuild the CLI with the envs feature"),
        "stderr: {}",
        crate::stderr(&output)
    );
}

/// `list` names every environment the crate ships and marks the ones it cannot build here.
///
/// A bare ID in this listing is a promise that the row constructs; a `[resident-only]` marker is
/// what would keep that promise true for a row with no host implementation. Flappy was that row
/// until it gained a host twin, so every row now lists bare and builds.
#[test]
#[cfg(feature = "envs")]
fn list_leaves_every_host_row_bare_and_flappy_builds() {
    let listed = crate::gymnasium(&["list"]);
    assert!(
        listed.status.success(),
        "stderr: {}",
        crate::stderr(&listed)
    );
    let listed = crate::stdout(&listed);

    assert!(!listed.contains("[resident-only]"), "stdout: {listed}");

    let catalog = NativeEnvCatalog::new().expect("native environment catalog should construct");
    assert!(catalog.ids().contains(&"rs/classic_control/flappy"));
    for id in catalog.ids() {
        let line = listed
            .lines()
            .find(|line| line.split_whitespace().next() == Some(id))
            .unwrap_or_else(|| panic!("{id} missing from list: {listed}"));
        assert_eq!(line.trim(), id, "a host-constructible row must list bare");
    }

    let checked = crate::gymnasium(&["check", "rs/classic_control/flappy", "--seed", "1"]);
    assert!(
        checked.status.success(),
        "stderr: {}",
        crate::stderr(&checked)
    );
    assert!(!crate::stdout(&checked).is_empty(), "check printed nothing");
}
