"""Independent native owners retain exact trajectories across Python callers."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Thread

import numpy as np
import pytest

import gymnasium_rs

pytestmark = pytest.mark.skipif(
    not gymnasium_rs.HAS_ENVS, reason="envs feature is not enabled"
)


def _snapshot(value):
    """Own every value so subsequent steps cannot hide changed or aliased outputs."""
    if isinstance(value, np.ndarray):
        payload = (
            tuple(_snapshot(item) for item in value.flat)
            if value.dtype == object
            else value.tobytes()
        )
        return value.dtype.str, value.shape, payload
    if isinstance(value, dict):
        return tuple((key, _snapshot(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_snapshot(item) for item in value)
    return value


def _trajectory(vector, continuous, seed, barrier=None):
    """Construct, use and close each owner entirely on its calling thread."""
    env_id = (
        "rs/classic_control/pendulum" if continuous else "rs/classic_control/cart_pole"
    )
    lanes = 8 if vector else 1
    env = (
        gymnasium_rs.NativeVectorEnv(env_id, lanes, seed=seed)
        if vector
        else gymnasium_rs.NativeEnv(env_id, seed=seed)
    )
    try:
        if barrier is not None:
            barrier.wait(timeout=30)
        trajectory = [_snapshot(env.reset(seed=seed))]
        # Exercise unseeded reset as well as explicit seeding. Scalar seeded
        # replacement remains attached; ordinary reset and step detach.
        trajectory.append(_snapshot(env.reset()))
        for step in range(80):
            if barrier is not None:
                barrier.wait(timeout=30)
            if continuous:
                action = [((step % 9) - 4) * 0.25]
                actions = [action for _ in range(lanes)] if vector else action
            else:
                actions = (
                    [(step + lane) % 2 for lane in range(lanes)] if vector else step % 2
                )
            result = env.step(actions)
            trajectory.append(_snapshot(result))
            if not vector and (result[2] or result[3]):
                trajectory.append(_snapshot(env.reset()))
        return trajectory
    finally:
        env.close()


@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector"])
@pytest.mark.parametrize("continuous", [False, True], ids=["discrete", "continuous"])
def test_concurrent_callers_match_sequential_trajectories(vector, continuous):
    seeds = [11, 29, 47, 83]
    sequential = [_trajectory(vector, continuous, seed) for seed in seeds]
    # Different seeds must produce different evidence: a seed mix-up cannot pass.
    assert len({repr(trajectory) for trajectory in sequential}) == len(seeds)
    barrier = Barrier(len(seeds))
    with ThreadPoolExecutor(max_workers=len(seeds)) as executor:
        futures = [
            executor.submit(_trajectory, vector, continuous, seed, barrier)
            for seed in seeds
        ]
        concurrent = [future.result(timeout=120) for future in futures]
    assert concurrent == sequential


def _foreign_thread_error(env):
    try:
        env.reset()
    except BaseException as error:  # PyO3 PanicException inherits BaseException.
        return type(error).__name__, str(error)
    raise AssertionError("an unsendable native owner crossed threads")


@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector"])
def test_native_owner_stays_on_its_creating_thread(vector):
    env_id = "rs/classic_control/cart_pole"
    env = (
        gymnasium_rs.NativeVectorEnv(env_id, 2, seed=7)
        if vector
        else gymnasium_rs.NativeEnv(env_id, seed=7)
    )
    try:
        expected = _snapshot(env.reset(seed=7))
        with ThreadPoolExecutor(max_workers=1) as executor:
            error_type, message = executor.submit(_foreign_thread_error, env).result(
                timeout=30
            )
        assert error_type == "PanicException"
        assert "is unsendable, but sent to another thread" in message
        # Rejection happened before native mutation; the creator still owns it.
        assert _snapshot(env.reset(seed=7)) == expected
    finally:
        env.close()


def test_native_vector_step_releases_the_gil():
    """Another Python thread runs while a native vector step is in flight.

    With forced GIL switches effectively disabled, the observer thread can only
    run while the stepping thread gives up the GIL itself; between setting the
    phase marker and clearing it, that happens only if the native step detaches.
    """
    lanes = 1024
    env = gymnasium_rs.NativeVectorEnv("rs/classic_control/pendulum", lanes, seed=5)
    actions = np.full((lanes, 1), 0.5, dtype=np.float32)
    phase = ["idle"]
    seen = []
    ready = Event()
    stop = Event()

    def observe():
        ready.set()
        while not stop.is_set():
            seen.append(phase[0])
            time.sleep(0.0002)

    observer = Thread(target=observe)
    previous_interval = sys.getswitchinterval()
    try:
        env.reset(seed=5)
        sys.setswitchinterval(100.0)
        observer.start()
        assert ready.wait(timeout=30)
        for _ in range(2000):
            phase[0] = "step"
            env.step(actions)
            phase[0] = "idle"
            if "step" in seen:
                break
    finally:
        stop.set()
        sys.setswitchinterval(previous_interval)
        observer.join(timeout=30)
        env.close()
    assert "step" in seen
