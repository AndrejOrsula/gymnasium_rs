"""Vector actions given as NumPy arrays convert exactly like their list form.

Exact, C-contiguous, native-order ``int64``/``float32`` arrays are read
directly from their buffer; every other array takes the generic ``tolist``
walk. Both routes must yield identical trajectories and identical errors.
"""

import numpy as np
import pytest

import gymnasium_rs


class _SlowPathArray(np.ndarray):
    """An ndarray subclass, which always takes the generic conversion walk."""


def _require_envs():
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")


def _assert_same_value(left, right):
    if isinstance(left, dict):
        assert isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            _assert_same_value(left[key], right[key])
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray)
        assert left.dtype == right.dtype
        assert left.shape == right.shape
        if left.dtype == object:
            for a, b in zip(left.ravel(), right.ravel()):
                _assert_same_value(a, b)
        else:
            assert left.tobytes() == right.tobytes()
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_same_value(a, b)
    else:
        assert type(left) is type(right)
        assert left == right or (left is None and right is None)


def _outcome(envs, actions):
    try:
        return ("ok", envs.step(actions))
    except Exception as error:  # noqa: BLE001 - the outcome itself is compared
        return ("error", (type(error), str(error)))


def _assert_same_outcome(left, right):
    assert left[0] == right[0], (left, right)
    if left[0] == "error":
        assert left[1] == right[1]
    else:
        _assert_same_value(left[1], right[1])


# The discrete-action rows these tests drive; `cart_pole` defaults to its continuous form.
_ROW_OPTIONS = {"rs/classic_control/cart_pole": {"action": "discrete"}}


def _paired_envs(env_id, num_envs, seed):
    options = _ROW_OPTIONS.get(env_id)
    first = gymnasium_rs.NativeVectorEnv(env_id, num_envs, seed=seed, options=options)
    second = gymnasium_rs.NativeVectorEnv(env_id, num_envs, seed=seed, options=options)
    _assert_same_value(first.reset(), second.reset())
    return first, second


def _assert_matches_list_path(env_id, num_envs, batches, *, seed=5):
    """Steps one env with each array and a twin with its list form."""
    arrays, lists = _paired_envs(env_id, num_envs, seed)
    try:
        for batch in batches:
            _assert_same_outcome(
                _outcome(arrays, batch), _outcome(lists, batch.tolist())
            )
    finally:
        arrays.close()
        lists.close()


def _assert_matches_slow_path(env_id, num_envs, batch, *, seed=5):
    """Steps one env with the exact array and a twin with a subclass view."""
    exact, slow = _paired_envs(env_id, num_envs, seed)
    try:
        assert type(batch) is np.ndarray
        exact_outcome = _outcome(exact, batch)
        _assert_same_outcome(exact_outcome, _outcome(slow, batch.view(_SlowPathArray)))
        return exact_outcome
    finally:
        exact.close()
        slow.close()


@pytest.mark.parametrize("num_envs", [1, 3])
def test_int64_discrete_batches_match_the_list_path(num_envs):
    _require_envs()
    rng = np.random.default_rng(0)
    batches = [rng.integers(0, 2, size=num_envs, dtype=np.int64) for _ in range(120)]
    assert all(batch.flags.c_contiguous for batch in batches)
    _assert_matches_list_path("rs/classic_control/cart_pole", num_envs, batches)


@pytest.mark.parametrize(
    ("env_id", "num_envs", "worker_shape"),
    [
        ("rs/classic_control/point_mass", 2, (2,)),
        ("rs/classic_control/pendulum", 3, (1,)),
        ("rs/classic_control/pendulum", 3, ()),
        ("rs/classic_control/pendulum", 1, (1,)),
        ("rs/classic_control/pendulum", 1, ()),
        # The `mountain_car` row's default combination is the continuous one.
        ("rs/classic_control/mountain_car", 2, (1,)),
    ],
)
def test_float32_continuous_batches_match_the_list_path(env_id, num_envs, worker_shape):
    _require_envs()
    rng = np.random.default_rng(1)
    batches = [
        rng.uniform(-2.5, 2.5, size=(num_envs, *worker_shape)).astype(np.float32)
        for _ in range(120)
    ]
    batches.append(np.full((num_envs, *worker_shape), -0.0, dtype=np.float32))
    assert all(batch.flags.c_contiguous for batch in batches)
    _assert_matches_list_path(env_id, num_envs, batches)


def test_other_discrete_dtypes_and_layouts_match_the_list_path():
    _require_envs()
    base = np.array([1, 0, 1, 1, 0, 0], dtype=np.int64)
    batches = [
        base.astype(np.int32)[:3],
        base.astype(np.uint8)[3:],
        base[::2],  # non-contiguous view
        base[:3].astype(">i8"),  # non-native byte order
        base[:3].astype("<i8"),
        base[:3].reshape(3, 1),  # one-element worker rows
        base[:3].astype(np.float64),
    ]
    assert not batches[2].flags.c_contiguous
    _assert_matches_list_path("rs/classic_control/cart_pole", 3, batches)


def test_other_continuous_dtypes_and_layouts_match_the_list_path():
    _require_envs()
    base = np.array([[0.25, -0.5, 9.0, 9.0], [-0.75, 1.5, 9.0, 9.0]], dtype=np.float32)
    batches = [
        base[:, :2].astype(np.float64) + 1e-9,  # rounded to float32 per value
        base[:, :2],  # non-contiguous view
        np.asfortranarray(base[:, :2]),
        base[:, :2].astype(">f4"),
        base[:, :2].astype("<f4"),
        base[:, :2].astype(np.float16),
        base[:, :2].astype(np.int64),
    ]
    assert not batches[1].flags.c_contiguous
    assert not batches[2].flags.c_contiguous
    _assert_matches_list_path("rs/classic_control/point_mass", 2, batches)


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        (np.array([-1, 0], dtype=np.int64), "outside the action space"),
        (np.array([0, 1, 0], dtype=np.int64), "exactly 2 actions, got 3"),
        (np.array([0], dtype=np.int64), "exactly 2 actions, got 1"),
        (np.array([[0, 1]], dtype=np.int64), "exactly 2 actions, got 1"),
        (np.array([True, False]), "not booleans"),
        (np.array([0.0, 1.0], dtype=np.float32), "Invalid vector action"),
        (np.array([0, 2], dtype=np.int64), "action rejected"),
        (np.zeros((0,), dtype=np.int64), "exactly 2 actions, got 0"),
    ],
)
def test_invalid_discrete_arrays_keep_the_generic_errors(batch, message):
    _require_envs()
    status, payload = _assert_matches_slow_path(
        "rs/classic_control/cart_pole", 2, batch
    )
    assert status == "error"
    assert payload[0] is ValueError
    assert message in payload[1], payload[1]


def test_invalid_single_worker_discrete_arrays_keep_the_generic_errors():
    _require_envs()
    for batch in (
        np.array([-3], dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        np.array(-1, dtype=np.int64),
    ):
        status, payload = _assert_matches_slow_path(
            "rs/classic_control/cart_pole", 1, batch
        )
        assert status == "error"
        assert payload[0] is ValueError


@pytest.mark.parametrize(
    "batch",
    [
        np.zeros((2, 3), dtype=np.float32),
        np.zeros((2,), dtype=np.float32),
        np.zeros((3, 2), dtype=np.float32),
        np.zeros((2, 0), dtype=np.float32),
        np.zeros((2, 2, 1), dtype=np.float32),
        np.zeros((), dtype=np.float32),
        np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.array([[np.inf, 0.0], [0.0, -np.inf]], dtype=np.float32),
        np.array([[True, False], [False, True]]),
    ],
)
def test_invalid_continuous_arrays_keep_the_generic_outcome(batch):
    _require_envs()
    _assert_matches_slow_path("rs/classic_control/point_mass", 2, batch)


def test_continuous_shape_errors_report_the_generic_message():
    _require_envs()
    status, payload = _assert_matches_slow_path(
        "rs/classic_control/point_mass", 2, np.zeros((2, 3), dtype=np.float32)
    )
    assert status == "error"
    assert payload[0] is ValueError
    assert payload[1] == (
        "Vector continuous actions must contain exactly 2 actions with per-action "
        "shape [2]; got shape [2, 3], expected shape [2, 2]"
    )


def test_direct_reads_do_not_retain_or_mutate_the_action_buffer():
    _require_envs()
    envs = gymnasium_rs.NativeVectorEnv("rs/classic_control/point_mass", 2, seed=5)
    try:
        envs.reset()
        batch = np.array([[0.25, -0.5], [-0.75, 1.5]], dtype=np.float32)
        snapshot = batch.copy()
        observations, *_ = envs.step(batch)
        assert np.array_equal(batch, snapshot)
        assert not np.shares_memory(observations, batch)
    finally:
        envs.close()


def test_vector_observations_are_writeable_independent_c_order_float32():
    _require_envs()
    envs = gymnasium_rs.NativeVectorEnv(
        "rs/classic_control/cart_pole", 3, seed=5, options={"action": "discrete"}
    )
    try:
        first, _ = envs.reset(seed=[1, 2, 3])
        second, _ = envs.reset(seed=[1, 2, 3])
        stepped, *_ = envs.step(np.zeros(3, dtype=np.int64))
        for observations in (first, second, stepped):
            assert type(observations) is np.ndarray
            assert observations.dtype == np.float32
            assert observations.shape == (3, 4)
            assert observations.flags.c_contiguous
            assert observations.flags.writeable
        assert np.array_equal(first, second)
        first[...] = 7.0
        assert not np.array_equal(second, first)
        assert not np.shares_memory(first, second)
        assert not np.shares_memory(second, stepped)
    finally:
        envs.close()
