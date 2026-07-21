import re

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_rs


def test_import_exports_python_wrapper():
    assert hasattr(gymnasium_rs, "NativeEnv")
    assert hasattr(gymnasium_rs, "NativeVectorEnv")
    assert hasattr(gymnasium_rs, "RustEnv")
    assert hasattr(gymnasium_rs, "RustVectorEnv")
    assert callable(gymnasium_rs.make)
    assert callable(gymnasium_rs.make_vec)


def test_envs_feature_diagnostic_when_unavailable():
    if gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is enabled")

    with pytest.raises(RuntimeError, match="envs"):
        gymnasium_rs.make("rs/classic_control/cart_pole")


def test_unknown_env_reports_useful_error_when_envs_enabled():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    with pytest.raises(ValueError, match="not found"):
        gymnasium_rs.make("rs/classic_control/does_not_exist")


def test_rust_cart_pole_env_matches_gymnasium_scalar_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/cart_pole", seed=7, render_mode="ansi")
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

    env = gym.make("rs/ClassicControlCartPole-v0", seed=7)
    try:
        assert isinstance(env, gym.Env)
        assert env.action_space.n == 2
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


def test_rust_cart_pole_vector_env_matches_gymnasium_vector_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=3,
        seed=7,
        render_mode="ansi",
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


def test_rust_vector_next_step_terminal_info_matches_latest_gymnasium_contract():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=2,
        seed=11,
        auto_reset_mode=gym.vector.AutoresetMode.NEXT_STEP,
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


def test_vector_invalid_action_shape_becomes_python_value_error():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    envs = gymnasium_rs.make_vec("rs/classic_control/cart_pole", num_envs=2, seed=3)
    envs.reset()
    with pytest.raises(ValueError, match="exactly 2"):
        envs.step(np.array([0, 1, 0], dtype=np.int64))
    envs.close()


def test_invalid_action_becomes_python_value_error():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    env = gymnasium_rs.make("rs/classic_control/cart_pole", seed=3)
    env.reset()
    with pytest.raises(ValueError, match="action rejected"):
        env.step(99)
    env.close()
