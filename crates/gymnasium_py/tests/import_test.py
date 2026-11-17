import os
import re
import warnings

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_rs

# Step-info keys of the locomotion and Control Suite rows; every value is a float.
# Gymnasium v4's planar-position keys of Ant, Humanoid and Swimmer.
_PLANE_INFO_KEYS = {
    "y_position",
    "distance_from_origin",
    "y_velocity",
    "forward_reward",
}
_HEALTHY_LOCOMOTION_INFO_KEYS = {
    "x_position",
    "x_velocity",
    "reward_forward",
    "reward_ctrl",
    "reward_survive",
}
_LOCOMOTION_INFO_KEYS = {
    "rs/physics/half_cheetah": {
        "x_position",
        "x_velocity",
        "reward_run",
        "reward_ctrl",
    },
    "rs/physics/hopper": _HEALTHY_LOCOMOTION_INFO_KEYS,
    "rs/physics/walker2d": _HEALTHY_LOCOMOTION_INFO_KEYS,
    "rs/physics/ant": _HEALTHY_LOCOMOTION_INFO_KEYS | _PLANE_INFO_KEYS,
    "rs/physics/humanoid": {
        "x_position",
        "x_velocity",
        "reward_linvel",
        "reward_quadctrl",
        "reward_alive",
    }
    | _PLANE_INFO_KEYS,
    "rs/control_suite/finger_spin": {"hinge_velocity"},
    "rs/physics/swimmer": {
        "x_position",
        "y_position",
        "distance_from_origin",
        "x_velocity",
        "y_velocity",
        "reward_fwd",
        "reward_ctrl",
        "forward_reward",
    },
    "rs/classic_control/acrobot": {"to_target"},
}


# Info of the masked decision and swarm rows: `(keys on every reset and step, keys a step may
# add)`. The masked rows publish their action mask, the swarm rows their per-agent rewards.
_DECISION_INFO_KEYS = {
    "rs/board_games/four_in_a_row": ({"action_mask"}, {"outcome", "illegal_action"}),
    "rs/board_games/reversi": (
        {"action_mask", "agent_discs", "opponent_discs"},
        {"outcome", "illegal_action"},
    ),
    "rs/combinatorial/tsp": (
        {"action_mask", "tour_length"},
        {"nearest_neighbour_length", "illegal_action"},
    ),
    "rs/combinatorial/knapsack": (
        {"action_mask", "packed_value", "remaining_capacity"},
        {"greedy_value", "illegal_action"},
    ),
    "rs/board_games/block_tower": (
        {"action_mask", "height", "min_margin"},
        {"outcome", "illegal_action"},
    ),
    "rs/swarm/flocking": (
        {"agent_rewards", "polarization", "collisions", "mean_neighbours"},
        set(),
    ),
    "rs/swarm/target_tracking": (
        {"agent_rewards", "coverage", "collisions", "mean_nearest_distance"},
        set(),
    ),
    "rs/arcade/volleyball": (
        {
            "lives",
            "opponent_lives",
            "serve_delay",
            "opponent_action",
            "opponent_observation",
        },
        set(),
    ),
    "rs/arcade/air_hockey": ({"score", "opponent_score", "touched"}, set()),
    "rs/arcade/paddle_ball": ({"score", "opponent_score", "hit"}, set()),
    "maze_beacon": ({"key", "tile_x", "tile_y"}, set()),
    "maze_keys": ({"has_key", "key", "tile_x", "tile_y"}, set()),
    "maze_recall": ({"cue", "cue_steps_left", "key", "tile_x", "tile_y"}, set()),
    "rs/fields/fluid_herding": ({"key", "target_fraction"}, set()),
    "rs/fields/wildfire": ({"burning", "ignited", "key"}, set()),
    "rs/fields/pattern_sculpting": ({"key", "score", "shape"}, set()),
    "rs/fields/cell_garden": ({"garden_alive", "key", "ring_alive", "ticks"}, set()),
    "rs/fields/echo_locate": ({"key", "reflector_distance"}, set()),
    "rs/swarm/shepherd": ({"key", "penned"}, set()),
    "lander_hidden": ({"key", "outcome"}, set()),
}


# Every non-default combination of an option row; each listed row's default is its plain ID.
_NON_DEFAULT_COMBINATIONS = [
    ("rs/classic_control/cart_pole", {"task": "swingup"}),
    ("rs/classic_control/cart_pole", {"action": "discrete"}),
    ("rs/classic_control/acrobot", {"action": "discrete"}),
    ("rs/classic_control/mountain_car", {"action": "discrete"}),
    ("rs/physics/lander", {"action": "discrete"}),
    ("rs/physics/lander", {"dynamics": "hidden"}),
    ("rs/maze/maze", {"task": "keys"}),
    ("rs/maze/maze", {"task": "recall"}),
    ("rs/toy_text/grid_world", {"map": "frozen_lake"}),
    ("rs/toy_text/grid_world", {"map": "cliff_walking"}),
]


def _catalog_combinations() -> list[tuple[str, dict]]:
    available = gymnasium_rs.available_env_ids()
    return [(row_id, {}) for row_id in available] + [
        case
        for case in _NON_DEFAULT_COMBINATIONS
        if case[0] in available or case[1].get("dynamics") == "hidden"
    ]


def _assert_decision_info(info_key: str, keys: set, *, step: bool) -> None:
    required, optional = _DECISION_INFO_KEYS[info_key]
    assert required <= keys <= (required | optional if step else required), (
        env_id,
        keys,
    )


def test_import_exports_python_wrapper():
    assert hasattr(gymnasium_rs, "NativeEnv")
    assert hasattr(gymnasium_rs, "NativeVectorEnv")
    assert hasattr(gymnasium_rs, "RustEnv")
    assert hasattr(gymnasium_rs, "RustVectorEnv")
    assert callable(gymnasium_rs.make)
    assert callable(gymnasium_rs.make_vec)


def test_built_profile_matches_the_expected_envs_feature():
    # Feature-gated tests skip when `envs` is absent, so a build that silently
    # dropped the feature would otherwise pass; CI and the Cargo harness pin it.
    expected = os.environ.get("GYMNASIUM_RS_EXPECT_ENVS")
    if expected is None:
        pytest.skip("GYMNASIUM_RS_EXPECT_ENVS is not set")
    assert expected in (
        "0",
        "1",
    ), f"GYMNASIUM_RS_EXPECT_ENVS must be 0 or 1, got {expected!r}"
    assert gymnasium_rs.HAS_ENVS is (expected == "1")


def test_envs_feature_diagnostic_when_unavailable():
    if gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is enabled")

    with pytest.raises(RuntimeError, match="envs"):
        gymnasium_rs.make("rs/classic_control/cart_pole")


def test_vector_envs_unavailable_does_not_inspect_seed_or_allocate_workers():
    if gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is enabled")

    class SelfToList:
        def __init__(self):
            self.calls = 0

        def __index__(self):
            self.calls += 1
            raise AssertionError("seed provider was inspected")

        def tolist(self):
            self.calls += 1
            return self

    seed = SelfToList()
    with pytest.raises(RuntimeError, match="envs"):
        gymnasium_rs.make_vec(
            "rs/classic_control/cart_pole",
            num_envs=10**12,
            seed=seed,
        )
    assert seed.calls == 0


def test_vector_envs_unavailable_does_not_coerce_auto_reset_mode():
    if gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is enabled")

    class HostileAutoResetMode:
        def __init__(self):
            self.calls = 0

        def __str__(self):
            self.calls += 1
            raise AssertionError("auto-reset mode was coerced")

    auto_reset_mode = HostileAutoResetMode()
    with pytest.raises(RuntimeError, match="envs"):
        gymnasium_rs.make_vec(
            "rs/classic_control/cart_pole",
            num_envs=1,
            auto_reset_mode=auto_reset_mode,
        )
    assert auto_reset_mode.calls == 0


def test_envs_unavailable_refuses_before_parameter_merge_hooks():
    if gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is enabled")

    class HostileDict(dict):
        def __iter__(self):
            raise AssertionError("parameter mapping iterator was inspected")

        def items(self):
            raise AssertionError("parameter mapping items hook was inspected")

    params = HostileDict({"gravity": 5.0})
    with pytest.raises(RuntimeError, match="envs"):
        gymnasium_rs.make("rs/classic_control/cart_pole", params=params)
    with pytest.raises(RuntimeError, match="envs"):
        gymnasium_rs.make_vec(
            "rs/classic_control/cart_pole", num_envs=10**12, params=params
        )


def test_unknown_env_reports_useful_error_when_envs_enabled():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    with pytest.raises(ValueError, match="not found"):
        gymnasium_rs.make("rs/classic_control/does_not_exist")


def test_rust_cart_pole_env_matches_gymnasium_scalar_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make(
        "rs/classic_control/cart_pole", seed=7, render_mode="ansi", action="discrete"
    )
    assert isinstance(env, gym.Env)
    assert env.render_mode == "ansi"
    assert "ansi" in env.metadata["render_modes"]
    assert env.action_space.n == 2
    assert env.observation_space.shape == (4,)

    observation, info = env.reset(seed=11)
    assert isinstance(observation, np.ndarray)
    assert observation.shape == (4,)
    assert observation.dtype == np.float32
    assert info == {}

    observation, reward, terminated, truncated, info = env.step(0)
    assert isinstance(observation, np.ndarray)
    assert observation.shape == (4,)
    assert isinstance(float(reward), float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info == {}

    rendered = env.render()
    assert isinstance(rendered, str)
    assert re.search(r"CartPole", rendered)
    env.close()


def test_rust_scene_render_mode_uses_typed_python_schema():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make(
        "rs/classic_control/cart_pole", seed=7, render_mode="scene", action="discrete"
    )
    try:
        assert env.render_mode == "scene"
        assert "scene" in env.metadata["render_modes"]
        env.reset()
        scene = env.render()
        assert set(scene) == {"aspect_ratio", "primitives"}
        assert scene["aspect_ratio"] > 0.0
        assert scene["primitives"]
        assert all(
            primitive["type"] in {"line", "circle", "rect", "polygon"}
            for primitive in scene["primitives"]
        )
        assert all(len(primitive["color"]) == 4 for primitive in scene["primitives"])
    finally:
        env.close()

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=2,
        seed=7,
        render_mode="scene",
        action="discrete",
    )
    try:
        envs.reset()
        scenes = envs.render()
        assert isinstance(scenes, tuple)
        assert len(scenes) == 2
        assert all(scene["primitives"] for scene in scenes)
    finally:
        envs.close()


def test_rust_rgb_render_mode_returns_uint8_image():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make(
        "rs/classic_control/cart_pole",
        seed=7,
        render_mode="rgb_array",
        action="discrete",
    )
    try:
        assert env.render_mode == "rgb_array"
        assert "rgb_array" in env.metadata["render_modes"]
        env.reset()
        image = env.render()
        assert isinstance(image, np.ndarray)
        assert image.shape == (400, 600, 3)
        assert image.dtype == np.uint8
        assert np.any(np.all(image == 0, axis=-1))
        assert np.unique(image.reshape(-1, 3), axis=0).shape[0] > 1
    finally:
        env.close()


def test_rust_pendulum_env_exposes_continuous_gymnasium_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/pendulum", seed=7)
    try:
        assert isinstance(env.action_space, gym.spaces.Box)
        assert env.action_space.shape == (1,)
        assert env.action_space.dtype == np.float32
        assert env.observation_space.shape == (3,)

        observation, info = env.reset(seed=11)
        assert observation.shape == (3,)
        assert info == {}
        with warnings.catch_warnings(record=True) as action_warnings:
            warnings.simplefilter("always", DeprecationWarning)
            observation, reward, terminated, truncated, info = env.step(
                np.array([0.25], dtype=np.float32)
            )
            assert observation.shape == (3,)
            assert isinstance(float(reward), float)
            assert not terminated
            assert not truncated
            assert info == {}
            with pytest.raises(TypeError, match="not booleans"):
                env.step(True)
            with pytest.raises(ValueError, match="must be finite"):
                env.step(np.array([np.nan], dtype=np.float32))
        assert not action_warnings, action_warnings
    finally:
        env.close()


def test_rust_point_mass_scalar_actions_follow_the_advertised_shape():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/point_mass", seed=7)
    try:
        assert isinstance(env.action_space, gym.spaces.Box)
        assert env.action_space.shape == (2,)
        assert np.array_equal(
            env.action_space.low, np.array([-1.0, -2.0], dtype=np.float32)
        )
        assert np.array_equal(
            env.action_space.high, np.array([1.0, 2.0], dtype=np.float32)
        )
        assert env.observation_space.shape == (4,)

        observation, info = env.reset(seed=11)
        assert observation.shape == (4,)
        assert info == {}

        observation, reward, terminated, truncated, info = env.step(
            np.array([0.25, -0.5], dtype=np.float32)
        )
        assert observation.shape == (4,)
        assert isinstance(float(reward), float)
        assert not terminated
        assert not truncated
        assert info == {}

        observation, reward, terminated, truncated, info = env.step([0.25, -0.5])
        assert observation.shape == (4,)
        assert isinstance(float(reward), float)
        assert not terminated
        assert not truncated
        assert info == {}

        observation, reward, terminated, truncated, info = env.step((0.25, -0.5))
        assert observation.shape == (4,)
        assert isinstance(float(reward), float)
        assert not terminated
        assert not truncated
        assert info == {}

        with pytest.raises(ValueError, match=r"shape.*\[2\]"):
            env.step(np.array([0.25], dtype=np.float32))
        with pytest.raises(ValueError, match=r"shape.*\[2\]"):
            env.step(np.array([0.25, -0.5, 0.75], dtype=np.float32))
    finally:
        env.close()


def test_rust_point_mass_vector_actions_follow_the_advertised_shape():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/point_mass",
        num_envs=2,
        seed=7,
    )
    try:
        assert isinstance(envs.single_action_space, gym.spaces.Box)
        assert envs.single_action_space.shape == (2,)
        assert np.array_equal(
            envs.single_action_space.low, np.array([-1.0, -2.0], dtype=np.float32)
        )
        assert np.array_equal(
            envs.single_action_space.high, np.array([1.0, 2.0], dtype=np.float32)
        )
        assert envs.action_space.shape == (2, 2)
        assert envs.single_observation_space.shape == (4,)
        assert envs.observation_space.shape == (2, 4)

        observations, infos = envs.reset(seed=[11, 13])
        assert observations.shape == (2, 4)
        assert infos == {}

        observations, rewards, terminations, truncations, infos = envs.step(
            np.array([[0.25, -0.5], [-0.75, 1.5]], dtype=np.float32)
        )
        assert observations.shape == (2, 4)
        assert rewards.shape == (2,)
        assert terminations.shape == (2,)
        assert truncations.shape == (2,)
        assert isinstance(infos, dict)

        observations, rewards, terminations, truncations, infos = envs.step(
            [[0.25, -0.5], [-0.75, 1.5]]
        )
        assert observations.shape == (2, 4)
        assert rewards.shape == (2,)
        assert terminations.shape == (2,)
        assert truncations.shape == (2,)
        assert isinstance(infos, dict)

        observations, rewards, terminations, truncations, infos = envs.step(
            ((0.25, -0.5), (-0.75, 1.5))
        )
        assert observations.shape == (2, 4)
        assert rewards.shape == (2,)
        assert terminations.shape == (2,)
        assert truncations.shape == (2,)
        assert isinstance(infos, dict)

        with pytest.raises(ValueError, match=r"index 1.*shape.*\[2\]"):
            envs.step(np.array([[0.0, 0.0], [0.5]], dtype=object))
        with pytest.raises(ValueError, match="exactly 2 actions"):
            envs.step(np.array([[0.0, 0.0]], dtype=np.float32))
    finally:
        envs.close()


def test_catalog_native_envs_follow_scalar_and_vector_python_action_contracts():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    lander_ids = {
        "rs/physics/lander",
    }
    pusher_id = "rs/physics/pusher"

    # Info expectations are keyed by the implementation each combination resolves to.
    for row_id, options in _catalog_combinations():
        env = gymnasium_rs.make(row_id, seed=101, **options)
        env_id = env.unwrapped._inner.env_id
        info_key = (
            ("maze_" + env.options["task"]) if env_id == "rs/maze/maze" else env_id
        )
        if (
            env_id == "rs/classic_control/acrobot"
            and env.options["action"] == "discrete"
        ):
            info_key = "acrobot_discrete"
        if env_id == "rs/physics/lander" and env.options["dynamics"] == "hidden":
            info_key = "lander_hidden"
        is_lander = env_id in lander_ids and info_key != "lander_hidden"
        try:
            assert isinstance(env.action_space, (gym.spaces.Box, gym.spaces.Discrete))
            assert isinstance(env.observation_space, gym.spaces.Box)

            observation, info = env.reset(seed=103)
            assert isinstance(observation, np.ndarray)
            assert observation.shape == env.observation_space.shape
            assert observation.dtype == np.float32
            if info_key in _DECISION_INFO_KEYS:
                _assert_decision_info(info_key, set(info), step=False)
            else:
                assert info == {}

            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            assert observation.shape == env.observation_space.shape
            assert observation.dtype == np.float32
            assert isinstance(float(reward), float)
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            if is_lander:
                base_info_keys = {
                    "left_contact",
                    "right_contact",
                    "fuel_used",
                    "steps",
                }
                assert set(info) in (
                    base_info_keys,
                    base_info_keys | {"termination_reason"},
                    base_info_keys | {"termination_reason", "is_success"},
                )
                assert isinstance(info["left_contact"], bool)
                assert isinstance(info["right_contact"], bool)
                assert isinstance(info["fuel_used"], float)
                assert info["fuel_used"] >= 0.0
                assert isinstance(info["steps"], int)
                assert info["steps"] == 1

                if "termination_reason" in info:
                    assert terminated
                    assert info["termination_reason"] in {
                        "landed",
                        "impact",
                        "out_of_bounds",
                    }
                if "is_success" in info:
                    assert info["is_success"] is True
                    assert terminated
                    assert info["termination_reason"] == "landed"
                if terminated:
                    assert "termination_reason" in info
            elif env_id == pusher_id:
                assert set(info) == {"is_success"}
                assert isinstance(info["is_success"], bool)
                assert terminated is info["is_success"]
            elif info_key in _LOCOMOTION_INFO_KEYS:
                assert set(info) == _LOCOMOTION_INFO_KEYS[info_key]
                assert all(isinstance(value, float) for value in info.values())
            elif info_key in _DECISION_INFO_KEYS:
                _assert_decision_info(info_key, set(info), step=True)
                mask = info.get("action_mask")
                if mask is not None:
                    assert len(mask) == env.action_space.n
                    np.testing.assert_array_equal(
                        np.asarray(mask, dtype=np.float32),
                        observation[-env.action_space.n :],
                    )
            else:
                assert info == {}
        finally:
            env.close()

        envs = gymnasium_rs.make_vec(row_id, num_envs=2, seed=[107, 109], **options)
        try:
            assert envs._inner.env_id == env_id
            assert isinstance(
                envs.single_action_space, (gym.spaces.Box, gym.spaces.Discrete)
            )
            assert isinstance(envs.single_observation_space, gym.spaces.Box)
            sampled_batch = envs.action_space.sample()
            assert sampled_batch.shape == envs.action_space.shape
            actions = np.stack(
                [envs.single_action_space.sample() for _ in range(envs.num_envs)]
            )
            assert actions.shape == envs.action_space.shape

            observations, infos = envs.reset(seed=[113, 127])
            assert isinstance(observations, np.ndarray)
            assert observations.shape == envs.observation_space.shape
            assert observations.dtype == np.float32
            if info_key in _DECISION_INFO_KEYS:
                keys = {key for key in infos if not key.startswith("_")}
                _assert_decision_info(info_key, keys, step=False)
                assert all(np.all(infos[f"_{key}"]) for key in keys)
            else:
                assert infos == {}

            observations, rewards, terminations, truncations, infos = envs.step(actions)
            assert observations.shape == envs.observation_space.shape
            assert observations.dtype == np.float32
            assert rewards.shape == (envs.num_envs,)
            assert rewards.dtype == np.float32
            assert terminations.shape == (envs.num_envs,)
            assert truncations.shape == (envs.num_envs,)
            assert isinstance(infos, dict)
            if is_lander:
                base_info_keys = {
                    "left_contact",
                    "right_contact",
                    "fuel_used",
                    "steps",
                    "_left_contact",
                    "_right_contact",
                    "_fuel_used",
                    "_steps",
                }
                terminal_info_keys = {
                    "termination_reason",
                    "_termination_reason",
                    "is_success",
                    "_is_success",
                }
                assert base_info_keys <= set(infos)
                assert set(infos) <= base_info_keys | terminal_info_keys
                assert ("termination_reason" in infos) == (
                    "_termination_reason" in infos
                )
                assert ("is_success" in infos) == ("_is_success" in infos)
                for key in (
                    "left_contact",
                    "right_contact",
                    "fuel_used",
                    "steps",
                ):
                    values = infos[key]
                    mask = infos[f"_{key}"]
                    assert values.shape == (envs.num_envs,)
                    assert mask.dtype == np.bool_
                    assert np.all(mask)
                    if key in ("left_contact", "right_contact"):
                        assert all(isinstance(value, bool) for value in values)
                    elif key == "fuel_used":
                        assert all(
                            isinstance(value, float) and value >= 0.0
                            for value in values
                        )
                    else:
                        assert all(
                            isinstance(value, int) and value == 1 for value in values
                        )

                reason_mask = infos.get("_termination_reason")
                success_mask = infos.get("_is_success")
                if reason_mask is None:
                    assert not np.any(terminations)
                    assert success_mask is None
                else:
                    assert reason_mask.dtype == np.bool_
                    assert infos["termination_reason"].shape == (envs.num_envs,)
                    np.testing.assert_array_equal(reason_mask, terminations)
                    for lane, has_reason in enumerate(reason_mask):
                        if has_reason:
                            assert infos["termination_reason"][lane] in {
                                "landed",
                                "impact",
                                "out_of_bounds",
                            }
                if success_mask is not None:
                    assert success_mask.dtype == np.bool_
                    assert reason_mask is not None
                    assert infos["is_success"].shape == (envs.num_envs,)
                    landed_mask = np.array(
                        [
                            reason == "landed" if present else False
                            for reason, present in zip(
                                infos["termination_reason"], reason_mask, strict=True
                            )
                        ],
                        dtype=np.bool_,
                    )
                    np.testing.assert_array_equal(success_mask, landed_mask)
                    for lane, has_success in enumerate(success_mask):
                        if has_success:
                            assert infos["is_success"][lane] is True
                            assert terminations[lane]
            elif env_id == pusher_id:
                assert set(infos) == {"is_success", "_is_success"}
                assert infos["is_success"].shape == (envs.num_envs,)
                assert infos["_is_success"].dtype == np.bool_
                assert np.all(infos["_is_success"])
                np.testing.assert_array_equal(infos["is_success"], terminations)
            elif info_key in _LOCOMOTION_INFO_KEYS:
                keys = _LOCOMOTION_INFO_KEYS[info_key]
                assert set(infos) == keys | {f"_{key}" for key in keys}
                for key in keys:
                    assert infos[key].shape == (envs.num_envs,)
                    assert infos[f"_{key}"].dtype == np.bool_
                    assert np.all(infos[f"_{key}"])
            elif info_key in _DECISION_INFO_KEYS:
                keys = {key for key in infos if not key.startswith("_")}
                # Under next-step autoreset a lane's terminal-only keys may be absent.
                required, optional = _DECISION_INFO_KEYS[info_key]
                assert keys <= required | optional, (env_id, keys)
                for key in keys:
                    assert infos[key].shape == (envs.num_envs,)
                    assert infos[f"_{key}"].dtype == np.bool_
            else:
                assert infos == {}
        finally:
            envs.close()


def test_native_env_ids_are_registered_under_gym_id_re_compliant_public_ids():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    public_id = gymnasium_rs._native_id_to_public_id("rs/classic_control/cart_pole")
    assert public_id == "rs/ClassicControlCartPole-v0"
    assert gym.envs.registration.ENV_ID_RE.fullmatch(public_id)
    assert public_id in gym.envs.registry


def test_gym_make_constructs_a_registered_native_env_and_round_trips_a_step():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    public_id = "rs/ToyTextTaxi-v0"
    spec = gym.spec(public_id)
    assert spec.order_enforce is True
    assert spec.disable_env_checker is False

    env = gym.make(public_id, seed=7)
    try:
        assert isinstance(env, gym.Env)
        wrappers = []
        current = env
        while isinstance(current, gym.Wrapper):
            wrappers.append(type(current))
            current = current.env
        assert gym.wrappers.OrderEnforcing in wrappers
        assert gym.wrappers.PassiveEnvChecker in wrappers
        with pytest.raises(
            gym.error.ResetNeeded,
            match=re.escape("Cannot call env.step() before calling env.reset()"),
        ):
            env.step(0)

        assert env.action_space.n == 6
        assert env.observation_space.shape == (4,)

        observation, info = env.reset(seed=11)
        assert isinstance(observation, np.ndarray)
        assert observation.shape == (4,)
        assert observation.dtype == np.float32

        observation, reward, terminated, truncated, info = env.step(0)
        assert isinstance(observation, np.ndarray)
        assert observation.shape == (4,)
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_make_opt_in_order_enforcing_and_checker(monkeypatch):
    class ProbeEnv(gym.Env):
        def __init__(self, env_id, *, invalid_step=False, **kwargs):
            super().__init__()
            self.env_id = env_id
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Discrete(2)
            self.invalid_step = invalid_step

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return 0, {}

        def step(self, action):
            if self.invalid_step:
                return 0, 0.0, 1, False, {}
            return 0, 0.0, False, False, {}

    monkeypatch.setattr(gymnasium_rs, "RustEnv", ProbeEnv)

    # The existing direct make default remains the unwrapped native env.
    plain = gymnasium_rs.make("rs/test")
    assert type(plain) is ProbeEnv
    assert plain.env_id == "rs/test"

    env = gymnasium_rs.make(
        "rs/test", order_enforce=True, disable_env_checker=False, invalid_step=True
    )
    assert isinstance(env, gym.wrappers.OrderEnforcing)
    assert isinstance(env.env, gym.wrappers.PassiveEnvChecker)
    with pytest.raises(
        gym.error.ResetNeeded,
        match=re.escape("Cannot call env.step() before calling env.reset()"),
    ):
        env.step(0)

    env.reset()
    with pytest.warns(
        UserWarning,
        match=re.escape(
            "Expects `terminated` signal to be a boolean, actual type: <class 'int'>"
        ),
    ):
        env.step(0)


def test_make_checker_raises_gymnasium_error_on_invalid_first_step(monkeypatch):
    class InvalidStepEnv(gym.Env):
        def __init__(self, env_id, **kwargs):
            super().__init__()
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Discrete(2)
            self.reset_calls = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.reset_calls += 1
            if self.reset_calls == 1:
                return 0
            return 0, {}

        def step(self, action):
            return 0, 0.0, False

    monkeypatch.setattr(gymnasium_rs, "RustEnv", InvalidStepEnv)
    env = gymnasium_rs.make("rs/test", disable_env_checker=False)
    assert isinstance(env, gym.wrappers.PassiveEnvChecker)
    with pytest.warns(
        UserWarning,
        match=re.escape(
            "The result returned by `env.reset()` was not a tuple of the form"
        ),
    ):
        env.reset()
    env.reset()
    with pytest.raises(
        gym.error.Error,
        match=re.escape(
            "Expected `Env.step` to return a four or five element tuple, "
            "actual number of elements returned: 3."
        ),
    ):
        env.step(0)


def test_make_opt_in_wrappers_run_cleanly_around_a_native_env():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make(
        "rs/classic_control/cart_pole",
        seed=7,
        order_enforce=True,
        disable_env_checker=False,
        action="discrete",
    )
    try:
        assert isinstance(env, gym.wrappers.OrderEnforcing)
        assert isinstance(env.env, gym.wrappers.PassiveEnvChecker)
        assert type(env.unwrapped) is gymnasium_rs.RustEnv
        with pytest.raises(
            gym.error.ResetNeeded,
            match=re.escape("Cannot call env.step() before calling env.reset()"),
        ):
            env.step(0)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            observation, _ = env.reset(seed=11)
            assert observation.shape == (4,)
            env.step(0)
        checker_warnings = [str(w.message) for w in caught if "WARN:" in str(w.message)]
        assert checker_warnings == []
    finally:
        env.close()


def _steps_until_done(env, limit: int) -> tuple[int, bool]:
    for step in range(1, limit + 1):
        _, _, terminated, truncated, _ = env.step(np.zeros(1, dtype=np.float32))
        if terminated or truncated:
            return step, bool(truncated)
    return limit, False


def test_gym_make_owns_the_time_limit_like_gymnasium_environments():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    public_id = "rs/ClassicControlPendulum-v0"
    assert gym.spec(public_id).max_episode_steps == 200

    # The registered limit applies by default and an override replaces it, in
    # either direction and across a seeded reset that rebuilds the native env.
    for max_episode_steps, expected in ((None, 200), (300, 300), (50, 50)):
        env = gym.make(public_id, max_episode_steps=max_episode_steps)
        try:
            assert env.spec.max_episode_steps == expected
            for seed in (0, 1):
                env.reset(seed=seed)
                assert _steps_until_done(env, 400) == (expected, True)
        finally:
            env.close()

    # -1 disables the limit, as it does for Gymnasium's own environments.
    env = gym.make(public_id, max_episode_steps=-1)
    try:
        env.reset(seed=0)
        assert _steps_until_done(env, 400) == (400, False)
    finally:
        env.close()

    envs = gym.make_vec(public_id, num_envs=2, max_episode_steps=300)
    try:
        envs.reset(seed=0)
        for step in range(1, 301):
            _, _, terminated, truncated, _ = envs.step(
                np.zeros((2, 1), dtype=np.float32)
            )
            assert not terminated.any()
            assert truncated.all() == (step == 300)
    finally:
        envs.close()

    # The direct constructor keeps the native limit.
    env = gymnasium_rs.make("rs/classic_control/pendulum")
    try:
        env.reset(seed=0)
        assert _steps_until_done(env, 400) == (200, True)
    finally:
        env.close()


def test_rust_cart_pole_vector_env_matches_gymnasium_vector_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=3,
        seed=7,
        render_mode="ansi",
        action="discrete",
    )
    assert isinstance(envs, gym.vector.VectorEnv)
    assert envs.num_envs == 3
    assert envs.render_mode == "ansi"
    assert envs.metadata["autoreset_mode"] == gym.vector.AutoresetMode.NEXT_STEP
    assert envs.single_action_space.n == 2
    assert envs.action_space.shape == (3,)
    assert envs.single_observation_space.shape == (4,)
    assert envs.observation_space.shape == (3, 4)

    observations, infos = envs.reset(seed=[11, 12, 13])
    assert isinstance(observations, np.ndarray)
    assert observations.shape == (3, 4)
    assert observations.dtype == np.float32
    assert infos == {}

    reset_mask = np.array([True, False, True], dtype=np.bool_)
    observations, infos = envs.reset(options={"reset_mask": reset_mask})
    assert observations.shape == (3, 4)
    assert infos == {}

    actions = np.array([0, 1, 0], dtype=np.int64)
    observations, rewards, terminations, truncations, infos = envs.step(actions)
    assert observations.shape == (3, 4)
    assert rewards.shape == (3,)
    assert rewards.dtype == np.float32
    assert terminations.shape == (3,)
    assert terminations.dtype == np.bool_
    assert truncations.shape == (3,)
    assert truncations.dtype == np.bool_
    assert isinstance(infos, dict)

    rendered = envs.render()
    assert isinstance(rendered, tuple)
    assert len(rendered) == 3
    assert all(re.search(r"CartPole", frame) for frame in rendered)
    envs.close()
    envs.close()


def test_rust_continuous_vector_env_exposes_batched_box_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    # The `mountain_car` row's default combination is the continuous one.
    envs = gymnasium_rs.make_vec(
        "rs/classic_control/mountain_car",
        num_envs=2,
        seed=7,
    )
    try:
        assert isinstance(envs.single_action_space, gym.spaces.Box)
        assert envs.single_action_space.shape == (1,)
        assert envs.action_space.shape == (2, 1)
        assert envs.single_observation_space.shape == (2,)
        assert envs.observation_space.shape == (2, 2)

        observations, infos = envs.reset(seed=[11, 13])
        assert observations.shape == (2, 2)
        assert infos == {}
        observations, rewards, terminations, truncations, infos = envs.step(
            np.array([[0.25], [-0.5]], dtype=np.float32)
        )
        assert observations.shape == (2, 2)
        assert rewards.shape == (2,)
        assert terminations.shape == (2,)
        assert truncations.shape == (2,)
        assert isinstance(infos, dict)
        with pytest.raises(ValueError, match="exactly 2"):
            envs.step(np.array([[0.0], [0.5], [1.0]], dtype=np.float32))
    finally:
        envs.close()


def test_vector_partial_reset_forwards_per_worker_seeds_without_reconstruction():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=2,
        seed=[3, 5],
        action="discrete",
    )
    envs.reset()
    before = envs.step(np.array([0, 1], dtype=np.int64))[0]

    reference = gymnasium_rs.make(
        "rs/classic_control/cart_pole", seed=101, action="discrete"
    )
    expected, _ = reference.reset(seed=101)
    try:
        observations, infos = envs.reset(
            seed=[101, None],
            options={"reset_mask": np.array([True, False], dtype=np.bool_)},
        )
        assert np.array_equal(observations[0], expected)
        assert np.array_equal(observations[1], before[1])
        assert infos == {}

        with pytest.raises(
            ValueError, match=r"Vector worker 1.*reset option validation"
        ):
            envs.reset(
                seed=[None, 103],
                options={"reset_mask": np.array([True, False], dtype=np.bool_)},
            )

        # An int seed expands per lane; the kept lane's share is ignored, as in Gymnasium.
        expected, _ = reference.reset(seed=105)
        observations, _ = envs.reset(
            seed=105,
            options={"reset_mask": np.array([True, False], dtype=np.bool_)},
        )
        assert np.array_equal(observations[0], expected)
        assert np.array_equal(observations[1], before[1])
    finally:
        reference.close()
        envs.close()


def test_reset_option_maps_are_bounded_before_copy_or_native_reset(monkeypatch):
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole", num_envs=2, seed=[3, 5], action="discrete"
    )
    scalar = gymnasium_rs.make(
        "rs/classic_control/cart_pole", seed=3, action="discrete"
    )
    envs.reset()
    scalar.reset()
    element_limit = gymnasium_rs.PYTHON_CONVERSION_MAX_ELEMENTS
    string_limit = gymnasium_rs.PYTHON_CONVERSION_MAX_STRING_BYTES
    try:
        monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_ELEMENTS", 2)
        with pytest.raises(ValueError, match="reset options element budget exceeded"):
            envs.reset(options={"reset_mask": [True, False], "a": 1, "b": 2})
        with pytest.raises(ValueError, match="reset options element budget exceeded"):
            scalar.reset(options={"a": 1, "b": 2, "c": 3})

        monkeypatch.setattr(
            gymnasium_rs, "PYTHON_CONVERSION_MAX_ELEMENTS", element_limit
        )
        monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_STRING_BYTES", 4)
        with pytest.raises(
            ValueError, match="reset options string byte budget exceeded"
        ):
            scalar.reset(options={"ééé": None})

        class DictSubclassWithHostileHooks(dict):
            def __iter__(self):
                raise AssertionError("dict subclass iterator must not run")

            def keys(self):
                raise AssertionError("dict subclass keys hook must not run")

            def get(self, *_args, **_kwargs):
                raise AssertionError("dict subclass get hook must not run")

            def items(self):
                raise AssertionError("dict subclass items hook must not run")

        class StringSubclassWithHostileHooks(str):
            def __len__(self):
                raise AssertionError("string subclass length hook must not run")

            def encode(self, *_args, **_kwargs):
                raise AssertionError("string subclass encode hook must not run")

            def __eq__(self, _other):
                raise AssertionError("string subclass equality hook must not run")

            def __format__(self, _format_spec):
                raise AssertionError("string subclass format hook must not run")

            __hash__ = str.__hash__

        monkeypatch.setattr(
            gymnasium_rs, "PYTHON_CONVERSION_MAX_STRING_BYTES", string_limit
        )
        observations, infos = envs.reset(
            options=DictSubclassWithHostileHooks(
                {StringSubclassWithHostileHooks("reset_mask"): [True, False]}
            )
        )
        assert observations.shape == (2, 4)
        assert infos == {}
    finally:
        scalar.close()
        envs.close()


def test_rust_vector_next_step_terminal_info_matches_latest_gymnasium_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=2,
        seed=11,
        auto_reset_mode=gym.vector.AutoresetMode.NEXT_STEP,
        action="discrete",
    )
    envs.reset()

    try:
        for _ in range(1_000):
            (
                observations,
                rewards,
                terminations,
                truncations,
                infos,
            ) = envs.step(np.ones(envs.num_envs, dtype=np.int64))
            if np.any(np.logical_or(terminations, truncations)):
                break
        else:
            pytest.fail("CartPole did not terminate under repeated action 1")

        assert observations.shape == (2, 4)
        assert rewards.shape == (2,)
        assert "final_obs" not in infos
        assert "_final_obs" not in infos
        assert "final_info" not in infos
        assert "_final_info" not in infos
    finally:
        envs.close()


def test_rust_vector_same_step_terminal_info_matches_latest_gymnasium_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=2,
        seed=11,
        auto_reset_mode=gym.vector.AutoresetMode.SAME_STEP,
        action="discrete",
    )
    envs.reset()

    try:
        for _ in range(1_000):
            (
                observations,
                rewards,
                terminations,
                truncations,
                infos,
            ) = envs.step(np.ones(envs.num_envs, dtype=np.int64))
            if np.any(np.logical_or(terminations, truncations)):
                break
        else:
            pytest.fail("CartPole did not terminate under repeated action 1")

        done = np.logical_or(terminations, truncations)
        assert observations.shape == (2, 4)
        assert rewards.shape == (2,)
        assert np.array_equal(infos["_final_obs"], done)
        assert np.array_equal(infos["_final_info"], done)
        assert isinstance(infos["final_info"], dict)
        for final_observation, is_done in zip(infos["final_obs"], done, strict=True):
            if is_done:
                assert final_observation.shape == (4,)
                assert final_observation.dtype == np.float32
            else:
                assert final_observation is None
    finally:
        envs.close()


@pytest.mark.parametrize("num_envs", [1, 2])
def test_same_step_simultaneous_terminal_observations_keep_worker_shape(num_envs):
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=num_envs,
        seed=[11] * num_envs,
        auto_reset_mode=gym.vector.AutoresetMode.SAME_STEP,
        action="discrete",
    )
    reference = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=num_envs,
        seed=[11] * num_envs,
        auto_reset_mode=gym.vector.AutoresetMode.DISABLED,
        action="discrete",
    )
    try:
        envs.reset()
        reference.reset()
        actions = np.ones(num_envs, dtype=np.int64)
        for _ in range(1_000):
            observations, rewards, terminated, truncated, infos = envs.step(actions)
            terminal, ref_rewards, ref_terminated, ref_truncated, _ = reference.step(
                actions
            )
            np.testing.assert_array_equal(rewards, ref_rewards)
            np.testing.assert_array_equal(terminated, ref_terminated)
            np.testing.assert_array_equal(truncated, ref_truncated)
            done = np.logical_or(terminated, truncated)
            if np.any(done):
                break
        else:
            pytest.fail("CartPole did not terminate under repeated action 1")

        assert np.all(done), "identically seeded lanes must finish together"
        assert infos["final_obs"].shape == (num_envs,)
        assert infos["final_obs"].dtype == object
        np.testing.assert_array_equal(infos["_final_obs"], done)
        np.testing.assert_array_equal(infos["_final_info"], done)
        for lane, final_observation in enumerate(infos["final_obs"]):
            assert final_observation.shape == (4,)
            assert final_observation.dtype == np.float32
            np.testing.assert_array_equal(final_observation, terminal[lane])
        expected_reset, _ = reference.reset()
        np.testing.assert_array_equal(observations, expected_reset)
    finally:
        envs.close()
        reference.close()


def test_vector_invalid_action_shape_becomes_python_value_error():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole", num_envs=2, seed=3, action="discrete"
    )
    envs.reset()
    with pytest.raises(ValueError, match="exactly 2"):
        envs.step(np.array([0, 1, 0], dtype=np.int64))
    envs.close()


def test_invalid_action_becomes_python_value_error():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/cart_pole", seed=3, action="discrete")
    env.reset()
    with pytest.raises(ValueError, match="action rejected"):
        env.step(99)
    env.close()


def test_rejected_actions_leave_the_episode_usable():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/cart_pole", seed=3, action="discrete")
    env.reset(seed=3)
    with pytest.raises(ValueError, match="unchanged"):
        env.step(2)
    for action in (-1, 2**70):
        with pytest.raises(ValueError, match="outside the action space"):
            env.step(action)
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated and not truncated
    env.close()

    env = gymnasium_rs.make("rs/classic_control/pendulum", seed=3)
    env.reset(seed=3)
    with pytest.raises(ValueError, match="finite"):
        env.step(np.array([np.nan], dtype=np.float32))
    # Gymnasium clips an out-of-range torque instead of rejecting it.
    env.step(np.array([3.0], dtype=np.float32))
    env.close()


def test_seeded_reset_seeds_the_python_np_random():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/cart_pole", action="discrete")
    env.reset(seed=3)
    assert env.np_random_seed == 3
    first = env.np_random.integers(1 << 30)
    env.reset(seed=3)
    assert env.np_random.integers(1 << 30) == first
    env.close()


def test_recursive_action_cycle_is_rejected_without_process_failure():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/cart_pole", seed=3, action="discrete")
    try:
        env.reset()
        action = []
        action.append(action)
        with pytest.raises(ValueError, match="cyclic"):
            env.step(action)

        first = []
        second = [first]
        first.append(second)
        with pytest.raises(ValueError, match="cyclic"):
            env.step(first)
    finally:
        env.close()


def test_human_rendering_follows_the_gymnasium_checker_contract(capsys):
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        env = gym.make("rs/ClassicControlCartPole-v0", render_mode="human")
        try:
            env.reset(seed=0)
            assert env.render() is None
        finally:
            env.close()
    messages = [str(warning.message) for warning in caught]
    assert not [m for m in messages if "render" in m.lower()], messages
    # The registration is the row's default combination, the Control Suite balance task.
    assert env.unwrapped.metadata["render_fps"] == 100
    assert "CartpoleBalance" in capsys.readouterr().out

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=2,
        seed=7,
        render_mode="human",
        action="discrete",
    )
    try:
        envs.reset()
        assert envs.render() == (None, None)
        assert envs.metadata["render_fps"] == 50
    finally:
        envs.close()
    assert capsys.readouterr().out.count("CartPole") == 2


def test_registered_specs_carry_gymnasium_reward_thresholds():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    # Gymnasium registers these thresholds for the same tasks; environments
    # without one (Pendulum, PointMass, Flappy) keep ``None`` like Pendulum-v1.
    # A registration is its row's default combination (continuous Mountain Car);
    # the Gymnasium discrete forms are `action="discrete"` combinations.
    expected = {
        "rs/ClassicControlMountainCar-v0": 90.0,
        "rs/ClassicControlPendulum-v0": None,
    }
    for public_id, threshold in expected.items():
        assert gym.spec(public_id).reward_threshold == threshold, public_id
    discrete = {"action": "discrete"}
    expected_combinations = {
        "rs/classic_control/cart_pole": 475.0,
        "rs/classic_control/mountain_car": -110.0,
        "rs/classic_control/acrobot": -100.0,
    }
    for row_id, threshold in expected_combinations.items():
        assert gymnasium_rs._sys._reward_threshold(row_id, discrete) == threshold
