"""Row options through the Python wrappers: keyword selection, refusal, retired IDs, and the
Gymnasium registration's default-combination limits."""

from __future__ import annotations

import gymnasium as gym
import pytest

import gymnasium_rs

pytestmark = pytest.mark.skipif(
    not gymnasium_rs.HAS_ENVS, reason="native environments are not built"
)

_RETIRED = [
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
]


def test_available_ids_are_public_rows_and_retired_ids_are_unlisted() -> None:
    ids = gymnasium_rs.available_env_ids()
    assert "rs/maze/maze" in ids
    assert "rs/classic_control/cart_pole" in ids
    for retired in _RETIRED:
        assert retired not in ids
        public = gymnasium_rs._native_id_to_public_id(retired)
        assert public not in gym.envs.registry


def test_an_option_keyword_selects_the_combination() -> None:
    default = gymnasium_rs.make("rs/classic_control/cart_pole")
    assert default.unwrapped._inner.env_id == "rs/control_suite/cartpole_balance"
    assert isinstance(default.action_space, gym.spaces.Box)

    discrete = gymnasium_rs.make("rs/classic_control/cart_pole", action="discrete")
    assert discrete.unwrapped._inner.env_id == "rs/classic_control/cart_pole"
    assert isinstance(discrete.action_space, gym.spaces.Discrete)

    # Options and parameters mix freely as keyword arguments.
    cliff = gymnasium_rs.make("rs/toy_text/grid_world", map="cliff_walking", seed=3)
    assert cliff.unwrapped._inner.env_id == "rs/toy_text/cliff_walking"

    vector = gymnasium_rs.make_vec("rs/maze/maze", num_envs=2, task="keys")
    assert vector._inner.env_id == "rs/maze/keys"
    vector.close()


def test_a_seeded_reset_rebuilds_the_selected_combination() -> None:
    env = gymnasium_rs.make("rs/classic_control/cart_pole", action="discrete")
    env.reset(seed=4)
    assert env.unwrapped._inner.env_id == "rs/classic_control/cart_pole"
    assert isinstance(env.action_space, gym.spaces.Discrete)
    env.step(0)
    env.close()


def test_unknown_values_and_unlisted_combinations_are_value_errors() -> None:
    with pytest.raises(ValueError, match="must be one of: continuous, discrete"):
        gymnasium_rs.make("rs/classic_control/cart_pole", action="binary")
    with pytest.raises(ValueError, match="legal combinations"):
        gymnasium_rs.make(
            "rs/classic_control/cart_pole", action="discrete", task="swingup"
        )
    with pytest.raises(TypeError, match="option 'map' must be a string"):
        gymnasium_rs.NativeEnv("rs/toy_text/grid_world", options={"map": 1})
    with pytest.raises(ValueError, match="declares no options"):
        gymnasium_rs.NativeEnv(
            "rs/classic_control/pendulum", options={"action": "discrete"}
        )


def test_retired_ids_construct_their_own_combination() -> None:
    env = gymnasium_rs.make("rs/toy_text/frozen_lake")
    assert env.unwrapped._inner.env_id == "rs/toy_text/frozen_lake"
    # A requested option overrides only that option of the retired combination.
    balance = gymnasium_rs.make("rs/control_suite/cartpole_swingup", task="balance")
    assert balance.unwrapped._inner.env_id == "rs/control_suite/cartpole_balance"


def test_gym_make_runs_matching_combinations_and_refuses_other_limits() -> None:
    public = gymnasium_rs._native_id_to_public_id("rs/classic_control/cart_pole")
    swingup = gym.make(public, task="swingup")
    assert swingup.unwrapped._inner.env_id == "rs/control_suite/cartpole_swingup"
    assert swingup.spec.max_episode_steps == 1000
    swingup.close()

    with pytest.raises(ValueError, match="gymnasium_rs.make"):
        gym.make(public, action="discrete")


def test_option_names_follow_the_row() -> None:
    assert gymnasium_rs._sys._option_names("rs/toy_text/grid_world") == ["map"]
    assert gymnasium_rs._sys._option_names("rs/toy_text/frozen_lake") == ["map"]
    assert gymnasium_rs._sys._option_names("rs/classic_control/pendulum") == []
