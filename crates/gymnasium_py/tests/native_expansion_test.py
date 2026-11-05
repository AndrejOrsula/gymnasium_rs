"""Python adapter coverage for the expanded native environment catalog."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_rs

# (native ID, observation shape, action kind, action shape/count, episode horizon)
_NATIVE_CASES = [
    ("rs/toy_text/frozen_lake", (16,), "discrete", 4, 100),
    ("rs/toy_text/cliff_walking", (1,), "discrete", 4, 200),
    ("rs/toy_text/taxi", (4,), "discrete", 6, 200),
    ("rs/toy_text/blackjack", (3,), "discrete", 2, 100),
    ("rs/toy_text/grid_world", (5, 5, 5), "discrete", 4, 100),
    ("rs/classic_control/cart_pole_swing_up", (5,), "box", (1,), 500),
    ("rs/classic_control/double_cart_pole", (8,), "box", (1,), 500),
    ("rs/classic_control/ball_beam", (5,), "box", (1,), 500),
    ("rs/classic_control/furuta_pendulum", (6,), "box", (1,), 500),
    ("rs/classic_control/quadrotor_2d", (9,), "box", (2,), 500),
    ("rs/control_suite/cartpole_swingup", (5,), "box", (1,), 1000),
    ("rs/control_suite/cartpole_swingup_sparse", (5,), "box", (1,), 1000),
    ("rs/control_suite/cartpole_balance", (5,), "box", (1,), 1000),
    ("rs/control_suite/cartpole_balance_sparse", (5,), "box", (1,), 1000),
    ("rs/board_games/four_in_a_row", (91,), "discrete", 7, 50),
    ("rs/board_games/reversi", (193,), "discrete", 65, 100),
    ("rs/combinatorial/tsp", (100,), "discrete", 20, 20),
    ("rs/combinatorial/knapsack", (122,), "discrete", 30, 30),
    ("rs/board_games/block_tower", (505,), "discrete", 108, 54),
    ("rs/swarm/flocking", (64, 34), "box", (64, 2), 500),
    ("rs/swarm/target_tracking", (16, 36), "box", (16, 2), 500),
    ("rs/arcade/volleyball", (12,), "discrete", 6, 3000),
    ("rs/arcade/air_hockey", (15,), "box", (2,), 3600),
    ("rs/arcade/paddle_ball", (11,), "discrete", 3, 10000),
    ("rs/maze/beacon", (3, 32, 32), "discrete", 3, 500),
    ("rs/maze/keys", (3, 32, 32), "discrete", 3, 500),
    ("rs/maze/recall", (3, 32, 32), "discrete", 3, 500),
    ("rs/fields/fluid_herding", (3, 32, 32), "box", (4,), 300),
    ("rs/fields/wildfire", (3, 32, 32), "discrete", 5, 400),
    ("rs/fields/pattern_sculpting", (3, 32, 32), "box", (3,), 400),
    ("rs/fields/cell_garden", (3, 32, 32), "discrete", 6, 600),
    ("rs/fields/echo_locate", (35,), "box", (3,), 400),
    ("rs/swarm/shepherd", (103,), "box", (2,), 600),
    ("rs/meta/hidden_lander", (7,), "box", (2,), 500),
    ("rs/physics/lander", (9,), "discrete", 4, 600),
    ("rs/physics/lander_continuous", (9,), "box", (2,), 600),
    ("rs/physics/reacher", (14,), "box", (2,), 200),
    ("rs/physics/pusher", (10,), "box", (2,), 300),
    ("rs/physics/half_cheetah", (17,), "box", (6,), 1000),
    ("rs/physics/hopper", (11,), "box", (3,), 1000),
    ("rs/physics/walker2d", (17,), "box", (6,), 1000),
    ("rs/control_suite/cheetah_run", (17,), "box", (6,), 1000),
    ("rs/control_suite/walker_walk", (24,), "box", (6,), 1000),
    ("rs/control_suite/walker_run", (24,), "box", (6,), 1000),
    ("rs/control_suite/finger_spin", (9,), "box", (2,), 1000),
    ("rs/physics/inverted_pendulum", (4,), "box", (1,), 1000),
    ("rs/physics/inverted_double_pendulum", (11,), "box", (1,), 1000),
    ("rs/physics/swimmer", (8,), "box", (2,), 1000),
    ("rs/control_suite/walker_stand", (24,), "box", (6,), 1000),
    ("rs/control_suite/pendulum_swingup", (3,), "box", (1,), 1000),
    ("rs/control_suite/acrobot_swingup", (6,), "box", (1,), 1000),
    ("rs/control_suite/acrobot_swingup_sparse", (6,), "box", (1,), 1000),
    ("rs/control_suite/reacher_easy", (6,), "box", (2,), 1000),
    ("rs/control_suite/reacher_hard", (6,), "box", (2,), 1000),
    ("rs/control_suite/point_mass_easy", (4,), "box", (2,), 1000),
    ("rs/control_suite/swimmer_swimmer6", (25,), "box", (5,), 1000),
    ("rs/control_suite/swimmer_swimmer15", (61,), "box", (14,), 1000),
    ("rs/control_suite/cartpole_two_poles", (8,), "box", (1,), 1000),
    ("rs/control_suite/cartpole_three_poles", (11,), "box", (1,), 1000),
    ("rs/control_suite/hopper_stand", (15,), "box", (4,), 1000),
    ("rs/control_suite/hopper_hop", (15,), "box", (4,), 1000),
    ("rs/physics/ant", (27,), "box", (8,), 1000),
    ("rs/physics/humanoid", (45,), "box", (17,), 1000),
    ("rs/physics/humanoid_standup", (45,), "box", (17,), 1000),
]
_OPTIONAL_RAPIER3D_IDS = {
    "rs/physics/ant",
    "rs/physics/humanoid",
    "rs/physics/humanoid_standup",
}
# The analytic single-pole cartpoles build without Rapier; every other Control Suite row needs it.
_DEFAULT_CONTROL_SUITE_IDS = {
    "rs/control_suite/cartpole_swingup",
    "rs/control_suite/cartpole_swingup_sparse",
    "rs/control_suite/cartpole_balance",
    "rs/control_suite/cartpole_balance_sparse",
}
_OPTIONAL_RAPIER_IDS = {
    case[0]
    for case in _NATIVE_CASES
    if case[0].startswith("rs/physics/")
    or (
        case[0].startswith("rs/control_suite/")
        and case[0] not in _DEFAULT_CONTROL_SUITE_IDS
    )
} - _OPTIONAL_RAPIER3D_IDS


# Rows whose reset and step info is not empty: the masked rows publish their action mask, the
# swarm rows their per-agent rewards, both their task metrics, the arcade rows their score, and
# the device-task rows their episode key and task metrics.
_RESET_INFO_KEYS = {
    "rs/board_games/four_in_a_row": {"action_mask"},
    "rs/board_games/reversi": {"action_mask", "agent_discs", "opponent_discs"},
    "rs/combinatorial/tsp": {"action_mask", "tour_length"},
    "rs/combinatorial/knapsack": {"action_mask", "packed_value", "remaining_capacity"},
    "rs/board_games/block_tower": {"action_mask", "height", "min_margin"},
    "rs/swarm/flocking": {
        "agent_rewards",
        "polarization",
        "collisions",
        "mean_neighbours",
    },
    "rs/swarm/target_tracking": {
        "agent_rewards",
        "coverage",
        "collisions",
        "mean_nearest_distance",
    },
    "rs/arcade/volleyball": {
        "lives",
        "opponent_lives",
        "serve_delay",
        "opponent_action",
        "opponent_observation",
    },
    "rs/arcade/air_hockey": {"score", "opponent_score", "touched"},
    "rs/arcade/paddle_ball": {"score", "opponent_score", "hit"},
    "rs/maze/beacon": {"key", "tile_x", "tile_y"},
    "rs/maze/keys": {"has_key", "key", "tile_x", "tile_y"},
    "rs/maze/recall": {"cue", "cue_steps_left", "key", "tile_x", "tile_y"},
    "rs/fields/fluid_herding": {"key", "target_fraction"},
    "rs/fields/wildfire": {"burning", "ignited", "key"},
    "rs/fields/pattern_sculpting": {"key", "score", "shape"},
    "rs/fields/cell_garden": {"garden_alive", "key", "ring_alive", "ticks"},
    "rs/fields/echo_locate": {"key", "reflector_distance"},
    "rs/swarm/shepherd": {"key", "penned"},
    "rs/meta/hidden_lander": {"key", "outcome"},
}


def _assert_reset_info(native_id: str, info: dict, control: dict) -> None:
    expected = _RESET_INFO_KEYS.get(native_id, set())
    assert set(info) == set(control) == expected
    for key in expected:
        np.testing.assert_array_equal(np.asarray(info[key]), np.asarray(control[key]))


def _assert_vector_reset_info(native_id: str, info: dict, control: dict) -> None:
    expected = _RESET_INFO_KEYS.get(native_id, set())
    assert set(info) == set(control) == expected | {f"_{key}" for key in expected}
    for key in expected:
        assert info[f"_{key}"].all()
        for lane, control_lane in zip(info[key], control[key]):
            np.testing.assert_array_equal(np.asarray(lane), np.asarray(control_lane))


def _require_case_available(native_id: str) -> None:
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")
    if (
        native_id in _OPTIONAL_RAPIER_IDS | _OPTIONAL_RAPIER3D_IDS
        and native_id not in set(gymnasium_rs.available_env_ids())
    ):
        pytest.skip("rapier feature is not enabled")


def _assert_observation(observation: np.ndarray, shape: tuple[int, ...]) -> None:
    assert isinstance(observation, np.ndarray)
    assert observation.shape == shape
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()


def _assert_step_matches(first: tuple, second: tuple) -> None:
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1:4] == second[1:4]


def _cases_with_ids():
    return [
        pytest.param(*case, id=case[0].removeprefix("rs/")) for case in _NATIVE_CASES
    ]


def test_optional_rapier_catalog_is_all_or_none() -> None:
    if not gymnasium_rs.HAS_ENVS:
        assert gymnasium_rs.available_env_ids() == []
        return

    available = set(gymnasium_rs.available_env_ids())
    present = available & _OPTIONAL_RAPIER_IDS
    assert not present or present == _OPTIONAL_RAPIER_IDS
    present_3d = available & _OPTIONAL_RAPIER3D_IDS
    assert not present_3d or (present_3d == _OPTIONAL_RAPIER3D_IDS and present)


@pytest.mark.parametrize(
    "native_id, observation_shape, action_kind, action_spec, horizon",
    _cases_with_ids(),
)
def test_expanded_native_scalar_and_vector_adapters(
    native_id: str,
    observation_shape: tuple[int, ...],
    action_kind: str,
    action_spec: int | tuple[int, ...],
    horizon: int,
) -> None:
    _require_case_available(native_id)
    public_id = gymnasium_rs._native_id_to_public_id(native_id)

    scalar = gymnasium_rs.make(native_id, seed=731)
    scalar_control = gymnasium_rs.make(native_id, seed=731)
    vector = gymnasium_rs.make_vec(native_id, num_envs=2, seed=[731, 947])
    vector_control = gymnasium_rs.make_vec(native_id, num_envs=2, seed=[731, 947])
    try:
        assert scalar.observation_space.shape == observation_shape
        assert scalar.observation_space.dtype == np.float32
        assert gym.spec(public_id).max_episode_steps == horizon

        if action_kind == "discrete":
            assert isinstance(scalar.action_space, gym.spaces.Discrete)
            assert scalar.action_space.n == action_spec
        else:
            assert isinstance(scalar.action_space, gym.spaces.Box)
            assert scalar.action_space.shape == action_spec
            assert scalar.action_space.dtype == np.float32

        observation, info = scalar.reset(seed=183)
        control_observation, control_info = scalar_control.reset(seed=183)
        _assert_observation(observation, observation_shape)
        np.testing.assert_array_equal(observation, control_observation)
        _assert_reset_info(native_id, info, control_info)

        action = scalar.action_space.sample()
        assert scalar.action_space.contains(action)
        first_step = scalar.step(action)
        control_step = scalar_control.step(action)
        _assert_observation(first_step[0], observation_shape)
        _assert_step_matches(first_step, control_step)
        assert isinstance(first_step[1], float)
        assert isinstance(first_step[2], bool)
        assert isinstance(first_step[3], bool)

        vector_observation, vector_info = vector.reset(seed=[183, 229])
        vector_control_observation, vector_control_info = vector_control.reset(
            seed=[183, 229]
        )
        assert vector.observation_space.shape == (2, *observation_shape)
        assert vector.observation_space.dtype == np.float32
        _assert_observation(vector_observation, (2, *observation_shape))
        np.testing.assert_array_equal(vector_observation, vector_control_observation)
        _assert_vector_reset_info(native_id, vector_info, vector_control_info)

        vector_action = vector.action_space.sample()
        assert vector.action_space.contains(vector_action)
        vector_step = vector.step(vector_action)
        vector_control_step = vector_control.step(vector_action)
        _assert_observation(vector_step[0], (2, *observation_shape))
        np.testing.assert_array_equal(vector_step[0], vector_control_step[0])
        np.testing.assert_array_equal(vector_step[1], vector_control_step[1])
        np.testing.assert_array_equal(vector_step[2], vector_control_step[2])
        np.testing.assert_array_equal(vector_step[3], vector_control_step[3])
    finally:
        scalar.close()
        scalar_control.close()
        vector.close()
        vector_control.close()


@pytest.mark.parametrize(
    "native_id, _observation_shape, action_kind, action_spec, _horizon",
    _cases_with_ids(),
)
def test_expanded_native_adapters_reject_invalid_actions(
    native_id: str,
    _observation_shape: tuple[int, ...],
    action_kind: str,
    action_spec: int | tuple[int, ...],
    _horizon: int,
) -> None:
    _require_case_available(native_id)
    env = gymnasium_rs.make(native_id, seed=59)
    try:
        env.reset(seed=59)
        if action_kind == "discrete":
            invalid_action = action_spec
        else:
            invalid_action = np.full(action_spec, np.nan, dtype=np.float32)
        with pytest.raises(ValueError):
            env.step(invalid_action)
    finally:
        env.close()
