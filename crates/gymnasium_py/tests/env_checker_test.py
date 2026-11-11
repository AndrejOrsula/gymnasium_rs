"""Gymnasium's environment checker and fresh-result contract for the wrappers.

Gymnasium 1.4's ``check_env`` requires observation and info objects to stay
distinct across ``reset`` and ``step``. ``check_env`` covers single
environments only and Gymnasium 1.3's checker did not test the property, so
the scalar and vector tests below pin it directly, independent of the
installed checker.
"""

import itertools
import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import gymnasium_rs


def _require_envs():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")


def _shares_objects(left, right):
    """Whether two results share a mutable object, as Gymnasium 1.4 checks."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left is right or any(
            _shares_objects(left[key], right[key]) for key in left.keys() & right.keys()
        )
    if isinstance(left, (list, tuple)):
        return (isinstance(left, list) and left is right) or any(
            _shares_objects(item, other) for item, other in zip(left, right)
        )
    if isinstance(left, np.ndarray):
        if left.dtype == object:
            return left is right or any(
                _shares_objects(item, other)
                for item, other in zip(left.flat, right.flat)
            )
        return np.shares_memory(left, right)
    return False


def _assert_results_are_fresh(results):
    for (label, left), (other_label, right) in itertools.combinations(results, 2):
        observation, info = left
        other_observation, other_info = right
        assert isinstance(info, dict)
        assert not _shares_objects(observation, other_observation), (label, other_label)
        assert not _shares_objects(info, other_info), (label, other_label)


def _checker_warnings(env):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env, skip_render_check=True)
    finally:
        env.close()
    return [(warning.category, str(warning.message)) for warning in caught]


def test_cart_pole_passes_the_gymnasium_env_checker():
    _require_envs()

    native = _checker_warnings(
        gymnasium_rs.make("rs/classic_control/cart_pole", action="discrete")
    )
    # Gymnasium's own CartPole warns about its infinite velocity bounds; the
    # native port may warn about exactly that and nothing else.
    reference = _checker_warnings(gym.make("CartPole-v1").unwrapped)
    assert native == reference


def _wrapper_types(env):
    types = []
    while isinstance(env, gym.Wrapper):
        types.append(type(env))
        env = env.env
    return types


def _made_checker_warnings(env_id):
    """Checker warnings for a ``gymnasium.make`` result, with its reprs named."""

    env = gym.make(env_id)
    wrappers = _wrapper_types(env)
    names = {str(env): "{env}", str(env.unwrapped): "{unwrapped}"}
    caught = []
    for category, message in _checker_warnings(env):
        for text, name in names.items():
            message = message.replace(text, name)
        caught.append((category, message))
    return wrappers, caught


def test_registered_make_route_passes_the_gymnasium_env_checker():
    _require_envs()

    # ``gymnasium.make`` must wrap the native port exactly as it wraps
    # Gymnasium's own CartPole, and the checker must then see the same
    # warnings, including its notice that the environment is wrapped.
    native = _made_checker_warnings("rs/ClassicControlCartPole-v0")
    reference = _made_checker_warnings("CartPole-v1")
    assert native == reference


def test_scalar_reset_and_step_return_fresh_observation_and_info_objects():
    _require_envs()

    env = gymnasium_rs.make("rs/classic_control/cart_pole", action="discrete")
    try:
        results = [("reset 0", env.reset(seed=11)), ("reset 1", env.reset(seed=11))]
        np.testing.assert_array_equal(results[0][1][0], results[1][1][0])
        snapshot = results[0][1][0].copy()
        for index in range(3):
            observation, _, _, _, info = env.step(0)
            results.append((f"step {index}", (observation, info)))
        results.append(("reset 2", env.reset(seed=11)))
        _assert_results_are_fresh(results)
        np.testing.assert_array_equal(results[0][1][0], snapshot)
    finally:
        env.close()


@pytest.mark.parametrize("auto_reset_mode", ["next_step", "same_step", "disabled"])
def test_vector_reset_and_step_return_fresh_observation_and_info_objects(
    auto_reset_mode,
):
    _require_envs()

    envs = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=3,
        seed=7,
        auto_reset_mode=auto_reset_mode,
        action="discrete",
    )
    try:
        seeds = [11, 13, 17]
        results = [
            ("reset 0", envs.reset(seed=seeds)),
            ("reset 1", envs.reset(seed=seeds)),
        ]
        np.testing.assert_array_equal(results[0][1][0], results[1][1][0])
        snapshot = results[0][1][0].copy()
        actions = np.zeros(envs.num_envs, dtype=np.int64)
        # A constant push ends every CartPole episode well within 40 steps, so
        # the comparison covers terminal entries such as SAME_STEP's
        # ``final_obs`` and ``final_info`` as well as empty infos.
        for index in range(40):
            observations, _, terminations, truncations, infos = envs.step(actions)
            results.append((f"step {index}", (observations, infos)))
            done = terminations | truncations
            if auto_reset_mode == "disabled" and np.any(done):
                results.append(
                    (f"masked reset {index}", envs.reset(options={"reset_mask": done}))
                )
        if auto_reset_mode == "same_step":
            assert any("final_obs" in infos for _, (_, infos) in results)
        _assert_results_are_fresh(results)
        np.testing.assert_array_equal(results[0][1][0], snapshot)
    finally:
        envs.close()
