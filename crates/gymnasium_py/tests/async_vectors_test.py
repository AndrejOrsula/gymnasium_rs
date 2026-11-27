"""Persistent native workers: exact outputs, split calls, error classes and GIL waits."""

import multiprocessing
import sys
import time
from threading import Event, Thread

import gymnasium as gym
import numpy as np
import pytest
from concurrent_callers_test import _snapshot

import gymnasium_rs

pytestmark = pytest.mark.skipif(
    not gymnasium_rs.HAS_ENVS, reason="envs feature is not enabled"
)


@pytest.mark.parametrize("mode", ["next_step", "same_step", "disabled"])
@pytest.mark.parametrize("continuous", [False, True])
def test_sync_async_parity_and_split_calls(mode, continuous):
    env_id = (
        "rs/classic_control/pendulum" if continuous else "rs/classic_control/cart_pole"
    )
    sync = gymnasium_rs.make_vec(env_id, num_envs=8, auto_reset_mode=mode, seed=7)
    asynchronous = gymnasium_rs.make_vec(
        env_id, num_envs=8, auto_reset_mode=mode, seed=7, vectorization_mode="async"
    )
    try:
        asynchronous.reset_async(seed=21)
        assert _snapshot(sync.reset(seed=21)) == _snapshot(asynchronous.reset_wait())
        for step in range(80):
            actions = (
                np.full((8, 1), (step % 3 - 1) * 0.25, dtype=np.float32)
                if continuous
                else np.arange(8) % 2
            )
            asynchronous.step_async(actions)
            a, b = sync.step(actions), asynchronous.step_wait()
            assert _snapshot(a) == _snapshot(b)
            if mode == "disabled" and np.any(a[2] | a[3]):
                options = {"reset_mask": a[2] | a[3]}
                asynchronous.reset_async(seed=99, options=options)
                assert _snapshot(sync.reset(seed=99, options=options)) == _snapshot(
                    asynchronous.reset_wait()
                )
        assert _snapshot(sync.reset(seed=4)) == _snapshot(asynchronous.reset(seed=4))
        assert _snapshot(sync.step(actions)) == _snapshot(asynchronous.step(actions))
    finally:
        sync.close()
        asynchronous.close()
        asynchronous.close()


def test_split_phase_error_types_and_close_pending():
    env = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=8,
        vectorization_mode="async",
        action="discrete",
    )
    try:
        for method in [env.step_wait, env.reset_wait]:
            with pytest.raises(gym.error.NoAsyncCallError):
                method()
        env.reset_async(seed=7)
        with pytest.raises(gym.error.AlreadyPendingCallError) as caught:
            env.step_async([0] * 8)
        assert caught.value.name == "reset"
        del caught  # Its traceback retains this thread's environment.
        with pytest.raises(gym.error.NoAsyncCallError):
            env.step_wait()
        env.reset_wait()
        env.step_async([0] * 8)
        with pytest.raises(gym.error.AlreadyPendingCallError):
            env.reset_async()
        env.close()  # Collect provider completion and join even without step_wait.
        for method, args in [
            (env.step_async, ([0] * 8,)),
            (env.step_wait, ()),
            (env.reset_async, ()),
            (env.reset_wait, ()),
            (env.step, ([0] * 8,)),
            (env.reset, ()),
        ]:
            with pytest.raises(gym.error.ClosedEnvironmentError):
                method(*args)
    finally:
        env.close()


def test_gymnasium_vectorize_mode_and_positional_reset_async():
    sync = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole", num_envs=4, action="discrete"
    )
    env = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=4,
        vectorization_mode=gym.VectorizeMode.ASYNC,
        action="discrete",
    )
    try:
        env.reset_async(5, None)
        assert _snapshot(sync.reset(seed=5)) == _snapshot(env.reset_wait())
        with pytest.raises(ValueError, match="timeout"):
            env.reset_wait(timeout=-1.0)
    finally:
        sync.close()
        env.close()


def test_sync_split_methods_and_unknown_mode_are_explicit_errors():
    for mode in ["other", gym.VectorizeMode.VECTOR_ENTRY_POINT]:
        with pytest.raises(ValueError, match="vectorization_mode"):
            gymnasium_rs.make_vec(
                "rs/classic_control/cart_pole",
                num_envs=1,
                vectorization_mode=mode,
                action="discrete",
            )
    env = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole", num_envs=1, action="discrete"
    )
    try:
        for method, args in [
            (env.step_async, ([0],)),
            (env.step_wait, ()),
            (env.reset_async, ()),
            (env.reset_wait, ()),
        ]:
            with pytest.raises(ValueError, match="vectorization_mode=async"):
                method(*args)
    finally:
        env.close()


def test_timeout_retains_the_same_pending_result():
    env = gymnasium_rs.make_vec(
        "rs/classic_control/cart_pole",
        num_envs=1,
        auto_reset_mode="same_step",
        vectorization_mode="async",
        action="discrete",
    )
    # A cheap initial command can finish during Python's GIL reacquisition.
    # Same-step termination dispatches fresh reset work inside native step_wait,
    # so the zero-deadline probe also exercises that second collection phase.
    actions = np.zeros(1, dtype=np.int64)
    observed_timeout = False
    try:
        env.reset(seed=3)
        for _ in range(200):
            env.step_async(actions)
            try:
                result = env.step_wait(timeout=0.0)
            except multiprocessing.TimeoutError:
                observed_timeout = True
                with pytest.raises(gym.error.AlreadyPendingCallError):
                    env.reset_async()
                result = env.step_wait(timeout=30.0)
            assert result[0].shape == (1, 4)
            if observed_timeout:
                break
        assert (
            observed_timeout
        ), "no wait timed out; timeout retention was not exercised"
        with pytest.raises(ValueError, match="timeout"):
            env.step_wait(timeout=float("nan"))
    finally:
        env.close()


@pytest.mark.parametrize("wait", ["reset_wait", "step_wait"])
def test_native_step_and_reset_wait_release_the_gil(wait):
    # Under a 100 s switch interval the GIL changes hands only where a thread
    # releases it, and each loop below releases it only in the wait under test,
    # so an observer that wakes needing the GIL can take it only there. With
    # both waits in one loop the observer's sleep could lock onto one of them
    # and miss the other for hundreds of rounds.
    env = gymnasium_rs.make_vec(
        "rs/classic_control/pendulum", num_envs=128, vectorization_mode="async"
    )
    actions = np.zeros((128, 1), dtype=np.float32)
    phase = ["idle"]
    seen = set()
    ready, stop = Event(), Event()

    def observe():
        ready.set()
        while not stop.is_set():
            seen.add(phase[0])
            time.sleep(0.0002)

    observer = Thread(target=observe)
    previous = sys.getswitchinterval()
    try:
        env.reset(seed=7)
        sys.setswitchinterval(100.0)
        observer.start()
        assert ready.wait(timeout=30)
        for _ in range(500):
            if wait == "reset_wait":
                env.reset_async(seed=7)
                phase[0] = wait
                env.reset_wait()
            else:
                env.step_async(actions)
                phase[0] = wait
                env.step_wait()
            phase[0] = "idle"
            if wait in seen:
                break
    finally:
        stop.set()
        sys.setswitchinterval(previous)
        observer.join(timeout=30)
        env.close()
    assert wait in seen
    assert not observer.is_alive()
