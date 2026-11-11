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
        # Exercise unseeded reset as well as explicit seeding. Scalar calls stay
        # attached; vector resets and steps this short stay attached too.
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


def _observe_phases(env, calls, iterations, pause=0.0):
    """Record which phase an observer thread sees while ``calls`` run in turn.

    With forced GIL switches effectively disabled, the observer thread can only
    run while the calling thread gives up the GIL itself: during ``pause`` with
    the phase ``"idle"``, or during a call that detaches. The observer starts
    after the owner was built, so the switch interval it read stays in force.
    Returns early once every call's phase has been seen.
    """
    phase = ["idle"]
    seen = set()
    ready = Event()
    stop = Event()

    def observe():
        ready.set()
        while not stop.is_set():
            seen.add(phase[0])
            time.sleep(0.0002)

    observer = Thread(target=observe)
    previous_interval = sys.getswitchinterval()
    try:
        sys.setswitchinterval(100.0)
        observer.start()
        assert ready.wait(timeout=30)
        for _ in range(iterations):
            for name, call in calls:
                phase[0] = name
                call()
                phase[0] = "idle"
            if {name for name, _ in calls} <= seen:
                break
            if pause:
                time.sleep(pause)
    finally:
        stop.set()
        sys.setswitchinterval(previous_interval)
        observer.join(timeout=30)
        env.close()
    assert not observer.is_alive()
    return seen


def test_long_native_vector_calls_release_the_gil():
    """A vector step or reset releases the GIL once the previous one outlasted the
    switch interval read at construction, set here to one microsecond."""
    lanes = 1024
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        env = gymnasium_rs.NativeVectorEnv("rs/classic_control/pendulum", lanes, seed=5)
    finally:
        sys.setswitchinterval(previous_interval)
    actions = np.full((lanes, 1), 0.5, dtype=np.float32)
    env.reset(seed=5)
    seen = _observe_phases(
        env,
        [("reset", lambda: env.reset()), ("step", lambda: env.step(actions))],
        iterations=2000,
    )
    assert {"reset", "step"} <= seen


@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector"])
def test_short_native_calls_stay_attached(vector):
    """Calls shorter than the switch interval keep the GIL: releasing it would let
    a busy Python thread hold it for a whole interval before the call returns.

    The owner reads a one-second interval, so that a call the OS preempts on a
    loaded host still stays far below it.
    """
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1.0)
    try:
        env = (
            gymnasium_rs.NativeVectorEnv(
                "rs/classic_control/cart_pole",
                8,
                seed=5,
                options={"action": "discrete"},
            )
            if vector
            else gymnasium_rs.NativeEnv(
                "rs/classic_control/cart_pole", seed=5, options={"action": "discrete"}
            )
        )
    finally:
        sys.setswitchinterval(previous_interval)
    actions = [0] * 8 if vector else 0
    env.reset(seed=5)
    seen = _observe_phases(
        env,
        [("reset", lambda: env.reset()), ("step", lambda: env.step(actions))],
        iterations=200,
        pause=0.0005,
    )
    # The observer ran during the pauses, but never inside a call.
    assert "idle" in seen
    assert not {"reset", "step"} & seen


def _calls_in(window, call):
    calls = 0
    deadline = time.perf_counter() + window
    while time.perf_counter() < deadline:
        call()
        calls += 1
    return calls


@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector"])
def test_short_native_calls_beside_a_busy_thread_keep_their_speed(vector):
    """A busy Python thread costs short calls no switch interval each.

    A thread running bytecode yields the GIL only at its switch interval, so
    once it asks for the GIL, a call that released it waits up to one interval
    to reattach. Attached calls instead share the GIL about evenly with the
    busy thread and keep about half their rate alone, not a few percent.
    """
    window = 0.2
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(0.005)
    stop = Event()

    def spin():
        while not stop.is_set():
            pass

    spinner = Thread(target=spin)
    env = (
        gymnasium_rs.NativeVectorEnv(
            "rs/classic_control/cart_pole", 8, seed=5, options={"action": "discrete"}
        )
        if vector
        else gymnasium_rs.NativeEnv(
            "rs/classic_control/cart_pole", seed=5, options={"action": "discrete"}
        )
    )
    try:
        env.reset(seed=5)
        if vector:

            def call():
                env.step([0] * 8)

        else:

            def call():
                # A scalar episode ends within the window; start the next one.
                _, _, terminated, truncated, _ = env.step(0)
                if terminated or truncated:
                    env.reset()

        alone = _calls_in(window, call)
        spinner.start()
        beside = _calls_in(window, call)
    finally:
        stop.set()
        if spinner.ident is not None:
            spinner.join(timeout=30)
        sys.setswitchinterval(previous_interval)
        env.close()
    assert not spinner.is_alive()
    assert beside > alone / 10, (alone, beside)
