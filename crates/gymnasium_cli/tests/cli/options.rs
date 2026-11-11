//! Row options (`--option NAME=VALUE`): discovery, selection, refusal, and the retired IDs that
//! stay deprecated aliases of one combination, driven as subprocesses.
#![cfg(feature = "envs")]

use crate::{gymnasium, stderr, stdout};

fn listed_ids() -> Vec<String> {
    let output = gymnasium(&["list"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    stdout(&output)
        .lines()
        .filter(|line| !line.ends_with("[resident-only]"))
        .map(str::to_owned)
        .collect()
}

#[test]
fn list_names_public_rows_only_and_aliases_name_each_retired_combination() {
    let ids = listed_ids();
    assert!(ids.iter().any(|id| id == "rs/maze/maze"), "{ids:?}");
    assert!(ids.iter().any(|id| id == "rs/classic_control/cart_pole"));
    for retired in [
        "rs/control_suite/cartpole_balance",
        "rs/control_suite/cartpole_swingup",
        "rs/classic_control/mountain_car_continuous",
        "rs/maze/beacon",
        "rs/maze/keys",
        "rs/maze/recall",
        "rs/toy_text/frozen_lake",
        "rs/toy_text/cliff_walking",
    ] {
        assert!(!ids.iter().any(|id| id == retired), "{retired} is listed");
    }

    let output = gymnasium(&["list", "--aliases"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let listed = stdout(&output);
    assert!(
        listed.contains(
            "rs/control_suite/cartpole_swingup -> rs/classic_control/cart_pole \
             action=continuous,task=swingup [deprecated]"
        ),
        "{listed}"
    );
    assert!(
        listed.contains(
            "rs/toy_text/frozen_lake -> rs/toy_text/grid_world map=frozen_lake [deprecated]"
        ),
        "{listed}"
    );
}

#[test]
fn an_option_selects_the_combination_a_command_builds() {
    let default = gymnasium(&["check", "rs/classic_control/cart_pole", "--seed", "1"]);
    assert!(default.status.success(), "stderr: {}", stderr(&default));
    assert!(
        stdout(&default).contains("env_id: rs/control_suite/cartpole_balance"),
        "{}",
        stdout(&default)
    );

    let discrete = gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--seed",
        "1",
    ]);
    assert!(discrete.status.success(), "stderr: {}", stderr(&discrete));
    assert!(
        stdout(&discrete).contains("env_id: rs/classic_control/cart_pole"),
        "{}",
        stdout(&discrete)
    );

    let keys = gymnasium(&[
        "rollout",
        "rs/maze/maze",
        "--option",
        "task=keys",
        "--steps",
        "2",
        "--render-mode",
        "text",
    ]);
    assert!(keys.status.success(), "stderr: {}", stderr(&keys));
    assert!(stdout(&keys).contains("MazeKeys"), "{}", stdout(&keys));
}

#[test]
fn an_unlisted_combination_unknown_option_or_repeated_option_is_refused() {
    let unlisted = gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--option",
        "task=swingup",
    ]);
    assert!(!unlisted.status.success());
    let message = stderr(&unlisted);
    assert!(message.contains("legal combinations"), "{message}");
    assert!(
        message.contains("action=discrete,task=balance"),
        "{message}"
    );

    let unknown = gymnasium(&[
        "rollout",
        "rs/classic_control/pendulum",
        "--option",
        "action=discrete",
    ]);
    assert!(!unknown.status.success());
    assert!(
        stderr(&unknown).contains("declares no options"),
        "{}",
        stderr(&unknown)
    );

    let repeated = gymnasium(&[
        "check",
        "rs/toy_text/grid_world",
        "--option",
        "map=frozen_lake",
        "--option",
        "map=cliff_walking",
    ]);
    assert!(!repeated.status.success());
    assert!(
        stderr(&repeated).contains("option 'map' is given more than once"),
        "{}",
        stderr(&repeated)
    );

    let malformed = gymnasium(&["check", "rs/toy_text/grid_world", "--option", "map"]);
    assert!(!malformed.status.success());
    assert!(
        stderr(&malformed).contains("expected NAME=VALUE"),
        "{}",
        stderr(&malformed)
    );
}

#[test]
fn retired_ids_still_build_their_combination() {
    let output = gymnasium(&["check", "rs/toy_text/frozen_lake", "--seed", "1"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stdout(&output).contains("env_id: rs/toy_text/frozen_lake"),
        "{}",
        stdout(&output)
    );

    // A requested option overrides only that option of the retired combination.
    let balance = gymnasium(&[
        "check",
        "rs/control_suite/cartpole_swingup",
        "--option",
        "task=balance",
        "--seed",
        "1",
    ]);
    assert!(balance.status.success(), "stderr: {}", stderr(&balance));
    assert!(
        stdout(&balance).contains("env_id: rs/control_suite/cartpole_balance"),
        "{}",
        stdout(&balance)
    );
}

#[test]
fn params_lists_the_row_options_and_prints_the_selected_combination() {
    let output = gymnasium(&["params", "rs/classic_control/cart_pole", "--all"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let default = stdout(&output);
    assert!(
        default.starts_with(
            "# option action=continuous|discrete default=continuous\n\
             # option task=balance|swingup default=balance\n\
             # variant action=continuous,task=balance -> rs/control_suite/cartpole_balance\n"
        ),
        "{default}"
    );
    assert!(!default.contains("sutton_barto_reward"), "{default}");

    let output = gymnasium(&[
        "params",
        "rs/classic_control/cart_pole",
        "--all",
        "--option",
        "action=discrete",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let discrete = stdout(&output);
    assert!(
        discrete
            .contains("# variant action=discrete,task=balance -> rs/classic_control/cart_pole\n"),
        "{discrete}"
    );
    assert!(discrete.contains("sutton_barto_reward="), "{discrete}");

    // A row without options prints no option lines, exactly as before.
    let output = gymnasium(&["params", "rs/classic_control/pendulum"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(!stdout(&output).contains('#'), "{}", stdout(&output));
}
