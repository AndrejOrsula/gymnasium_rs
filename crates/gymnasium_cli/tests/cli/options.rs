//! Row options (`--option NAME=VALUE`): discovery, selection, refusal, and the retired IDs that
//! are refused at every command door, driven as subprocesses.
#![cfg(feature = "envs")]

fn listed_ids() -> Vec<String> {
    let output = crate::gymnasium(&["list"]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    crate::stdout(&output)
        .lines()
        .filter(|line| !line.ends_with("[resident-only]"))
        .map(|line| line.split_whitespace().next().unwrap().to_owned())
        .collect()
}

#[test]
fn list_names_public_rows_and_ordinary_aliases() {
    let ids = listed_ids();
    assert!(ids.iter().any(|id| id == "rs/maze/maze"));
    assert!(ids.iter().any(|id| id == "rs/classic_control/cart_pole"));
    let output = crate::gymnasium(&["list", "--aliases"]);
    assert!(output.status.success(), "{}", crate::stderr(&output));
    assert!(
        crate::stdout(&output)
            .contains("rs/classic_control/cartpole -> rs/classic_control/cart_pole")
    );
    assert!(!crate::stdout(&output).contains("[deprecated]"));
}

#[test]
fn an_option_selects_the_combination_a_command_builds() {
    let default = crate::gymnasium(&["check", "rs/classic_control/cart_pole", "--seed", "1"]);
    assert!(
        default.status.success(),
        "stderr: {}",
        crate::stderr(&default)
    );
    assert!(
        crate::stdout(&default).contains("env_id: rs/classic_control/cart_pole"),
        "{}",
        crate::stdout(&default)
    );

    assert!(crate::stdout(&default).contains("options: action=continuous,task=balance\n"));
    let discrete = crate::gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--seed",
        "1",
    ]);
    assert!(
        discrete.status.success(),
        "stderr: {}",
        crate::stderr(&discrete)
    );
    assert!(
        crate::stdout(&discrete).contains("env_id: rs/classic_control/cart_pole"),
        "{}",
        crate::stdout(&discrete)
    );

    let keys = crate::gymnasium(&[
        "rollout",
        "rs/maze/maze",
        "--option",
        "task=keys",
        "--steps",
        "2",
        "--render-mode",
        "text",
    ]);
    assert!(keys.status.success(), "stderr: {}", crate::stderr(&keys));
    assert!(
        crate::stdout(&keys).contains("MazeKeys"),
        "{}",
        crate::stdout(&keys)
    );
}

#[test]
fn an_unlisted_combination_unknown_option_or_repeated_option_is_refused() {
    let unlisted = crate::gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--option",
        "task=swingup",
    ]);
    assert!(!unlisted.status.success());
    let message = crate::stderr(&unlisted);
    assert!(message.contains("legal combinations"), "{message}");
    assert!(
        message.contains("action=discrete,task=balance"),
        "{message}"
    );

    let hidden_discrete = crate::gymnasium(&[
        "check",
        "rs/physics/lander",
        "--option",
        "action=discrete",
        "--option",
        "dynamics=hidden",
    ]);
    assert!(!hidden_discrete.status.success());
    assert!(
        crate::stderr(&hidden_discrete).contains("legal combinations"),
        "{}",
        crate::stderr(&hidden_discrete)
    );

    let unknown = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/pendulum",
        "--option",
        "action=discrete",
    ]);
    assert!(!unknown.status.success());
    assert!(
        crate::stderr(&unknown).contains("declares no options"),
        "{}",
        crate::stderr(&unknown)
    );

    let repeated = crate::gymnasium(&[
        "check",
        "rs/toy_text/grid_world",
        "--option",
        "map=frozen_lake",
        "--option",
        "map=cliff_walking",
    ]);
    assert!(!repeated.status.success());
    assert!(
        crate::stderr(&repeated).contains("option 'map' is given more than once"),
        "{}",
        crate::stderr(&repeated)
    );

    let malformed = crate::gymnasium(&["check", "rs/toy_text/grid_world", "--option", "map"]);
    assert!(!malformed.status.success());
    assert!(
        crate::stderr(&malformed).contains("expected NAME=VALUE"),
        "{}",
        crate::stderr(&malformed)
    );
}

#[test]
fn retired_ids_are_unknown_for_every_command() {
    for id in [
        "rs/meta/hidden_lander",
        "rs/control_suite/cartpole_balance",
        "rs/control_suite/cartpole_swingup",
        "rs/control_suite/acrobot_swingup",
        "rs/classic_control/mountain_car_continuous",
        "rs/physics/lander_continuous",
        "rs/maze/beacon",
        "rs/maze/keys",
        "rs/maze/recall",
        "rs/toy_text/frozen_lake",
        "rs/toy_text/cliff_walking",
    ] {
        for command in ["params", "check", "rollout"] {
            let output = crate::gymnasium(&[command, id]);
            assert!(!output.status.success(), "{command} {id}");
            assert!(
                crate::stderr(&output).contains("not found in registry"),
                "{}",
                crate::stderr(&output)
            );
        }
        #[cfg(feature = "ratatui")]
        {
            let output = crate::gymnasium(&["view", id, "--count", "1"]);
            assert!(!output.status.success(), "view {id}");
            assert!(
                crate::stderr(&output).contains("not found in registry"),
                "{}",
                crate::stderr(&output)
            );
        }
        #[cfg(feature = "dataset")]
        {
            let path = crate::temp_path("retired-id", "jsonl");
            let output = crate::gymnasium(&["record", id, path.to_str().unwrap()]);
            assert!(!output.status.success(), "record {id}");
            assert!(
                crate::stderr(&output).contains("not found in registry"),
                "{}",
                crate::stderr(&output)
            );
            assert!(!path.exists(), "a refused ID must not publish a recording");
        }
    }
}

#[test]
fn params_lists_the_row_options_and_prints_the_selected_combination() {
    let output = crate::gymnasium(&["params", "rs/classic_control/cart_pole", "--all"]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let default = crate::stdout(&output);
    assert!(
        default.starts_with(
            "# option action=continuous|discrete default=continuous\n\
             # option task=balance|swingup default=balance\n\
             # variant action=continuous,task=balance\n"
        ),
        "{default}"
    );
    assert!(!default.contains("sutton_barto_reward"), "{default}");

    let output = crate::gymnasium(&[
        "params",
        "rs/classic_control/cart_pole",
        "--all",
        "--option",
        "action=discrete",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let discrete = crate::stdout(&output);
    assert!(
        discrete.contains("# variant action=discrete,task=balance\n"),
        "{discrete}"
    );
    assert!(discrete.contains("sutton_barto_reward="), "{discrete}");

    // A row without options prints no option lines, exactly as before.
    let output = crate::gymnasium(&["params", "rs/classic_control/pendulum"]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    assert!(
        !crate::stdout(&output).contains('#'),
        "{}",
        crate::stdout(&output)
    );
}
