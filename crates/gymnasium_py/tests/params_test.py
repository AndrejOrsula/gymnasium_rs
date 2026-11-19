"""Environment parameters through the Python surface.

A Python consumer never holds the typed Rust environment: it holds ``RustEnv``
or ``RustVectorEnv``. These tests drive the parameter contract only through
that surface, so a door that exists in Rust but is unreachable from Python
fails here.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import gymnasium_rs

pytestmark = pytest.mark.skipif(
    not gymnasium_rs.HAS_ENVS, reason="native parameter tests require the envs feature"
)

CART_POLE = "rs/classic_control/cart_pole"
PENDULUM = "rs/classic_control/pendulum"
# The `mountain_car` row's default combination is the continuous implementation.
MOUNTAIN_CAR = "rs/classic_control/mountain_car"
MOUNTAIN_CAR_CONTINUOUS = "rs/classic_control/mountain_car"


@pytest.mark.parametrize(
    ("env_id", "options", "params", "expected"),
    [
        (
            PENDULUM,
            {},
            {"reset_theta_bound": 0.0, "reset_thetadot_bound": 0.0},
            [1.0, 0.0, 0.0],
        ),
        (
            "rs/classic_control/acrobot",
            {"action": "discrete"},
            {"reset_bound": 0.0},
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ),
    ],
)
@pytest.mark.parametrize("door", ["constructor", "setter", "reset"])
@pytest.mark.parametrize("vector", [False, True])
def test_zero_reset_widths_through_python_and_catalog(
    env_id, options, params, expected, door, vector
):
    kwargs = {**options, **(params if door == "constructor" else {})}
    env = (
        gymnasium_rs.make_vec(env_id, num_envs=2, **kwargs)
        if vector
        else gymnasium_rs.make(env_id, **kwargs)
    )
    try:
        if door == "setter":
            env.set_params(params)
        observation, _ = env.reset(
            seed=7, options={"params": params} if door == "reset" else None
        )
        expected = np.asarray(expected, dtype=np.float32)
        if vector:
            expected = np.tile(expected, (2, 1))
        np.testing.assert_array_equal(observation, expected)
    finally:
        env.close()


def test_make_accepts_a_schema_name_and_an_alias() -> None:
    with gymnasium_rs.make(CART_POLE, seed=0, gravity=5.0, action="discrete") as env:
        assert env.params["gravity"] == pytest.approx(5.0)

    # `g` is Pendulum's declared Gymnasium-spelling alias for `gravity`; an alias is
    # input-only, so the read door answers with the canonical name.
    with gymnasium_rs.make(PENDULUM, seed=0, g=5.0) as env:
        assert env.params["gravity"] == pytest.approx(5.0)
        assert "g" not in env.params


@pytest.mark.parametrize(
    ("max_torque", "max_speed"),
    [(4.0, 16.0), (1.0, 2.0)],
    ids=["expanded", "narrow"],
)
def test_pendulum_custom_static_parameters_publish_instance_spaces(
    max_torque: float, max_speed: float
) -> None:
    with gymnasium_rs.make(
        PENDULUM,
        seed=0,
        dt=0.1,
        max_torque=max_torque,
        max_speed=max_speed,
        reset_thetadot_bound=min(0.5, max_speed),
    ) as env:
        reset_thetadot_bound = min(0.5, max_speed)
        assert env.params["dt"] == pytest.approx(0.1)
        np.testing.assert_allclose(
            env.action_space.low, np.array([-max_torque], dtype=np.float32)
        )
        np.testing.assert_allclose(
            env.action_space.high, np.array([max_torque], dtype=np.float32)
        )
        np.testing.assert_allclose(
            env.observation_space.low,
            np.array([-1.0, -1.0, -max_speed], dtype=np.float32),
        )
        np.testing.assert_allclose(
            env.observation_space.high,
            np.array([1.0, 1.0, max_speed], dtype=np.float32),
        )
        observation, _ = env.reset(seed=1)
        assert abs(float(observation[2])) <= reset_thetadot_bound


def test_mountain_car_continuous_custom_speed_and_reset_bounds_reach_python_spaces() -> (
    None
):
    with gymnasium_rs.make(
        MOUNTAIN_CAR,
        seed=7,
        max_speed=0.05,
        reset_low=-0.8,
        reset_high=-0.6,
    ) as env:
        np.testing.assert_allclose(
            env.observation_space.low, np.array([-1.2, -0.05], dtype=np.float32)
        )
        np.testing.assert_allclose(
            env.observation_space.high, np.array([0.6, 0.05], dtype=np.float32)
        )
        observation, _ = env.reset(seed=7)
        assert -0.8 <= float(observation[0]) < -0.6
        assert observation[1] == pytest.approx(0.0)


def test_catalog_metadata_is_instance_local_on_python_wrappers() -> None:
    with (
        gymnasium_rs.make(
            PENDULUM, seed=0, dt=0.1, max_torque=4.0, max_speed=16.0
        ) as pendulum,
        gymnasium_rs.make(MOUNTAIN_CAR, seed=0, max_speed=0.05) as mountain_car,
    ):
        assert pendulum.params["dt"] == pytest.approx(0.1)
        assert pendulum.params["max_torque"] == pytest.approx(4.0)
        assert pendulum.params["max_speed"] == pytest.approx(16.0)
        assert mountain_car.params["max_speed"] == pytest.approx(0.05)
        assert pendulum.metadata["gymnasium_rs_id"] == PENDULUM
        assert mountain_car.metadata["gymnasium_rs_id"] == MOUNTAIN_CAR_CONTINUOUS
        assert pendulum.metadata["entry_point"] != mountain_car.metadata["entry_point"]
        assert pendulum.metadata["render_modes"] == [
            "ansi",
            "human",
            "scene",
            "rgb_array",
        ]
        assert mountain_car.metadata["render_modes"] == [
            "ansi",
            "human",
            "scene",
            "rgb_array",
        ]
        assert pendulum.metadata is not mountain_car.metadata


def test_mountain_car_continuous_reset_rejects_initial_velocity_above_custom_speed_before_effects() -> (
    None
):
    with (
        gymnasium_rs.make(
            MOUNTAIN_CAR,
            seed=17,
            max_speed=0.05,
            gravity=0.003,
        ) as env,
        gymnasium_rs.make(
            MOUNTAIN_CAR,
            seed=17,
            max_speed=0.05,
            gravity=0.003,
        ) as control,
    ):
        before = dict(env.params)
        with pytest.raises(ValueError, match="initial_state velocity"):
            env.reset(
                seed=23,
                options={
                    "params": {"gravity": 0.004},
                    "initial_state": [-0.5, 0.06],
                },
            )
        assert env.params == before

        rejected_observation, _ = env.reset()
        control_observation, _ = control.reset()
        np.testing.assert_array_equal(rejected_observation, control_observation)


def test_mountain_car_continuous_python_reset_accepts_a_pinned_state_and_tag() -> None:
    with gymnasium_rs.make(MOUNTAIN_CAR, seed=0, max_speed=0.05) as env:
        observation, info = env.reset(
            options={"initial_state": [-0.5, 0.04], "tag": "level-a"}
        )
        np.testing.assert_array_equal(
            observation, np.array([-0.5, 0.04], dtype=np.float32)
        )
        assert info["tag"] == "level-a"


@pytest.mark.parametrize("character", ["x", "é"])
def test_direct_native_reset_rejects_oversized_tag_before_state_effects(
    character: str,
) -> None:
    limit = gymnasium_rs.PYTHON_CONVERSION_MAX_STRING_BYTES

    class HostileTag(str):
        def __len__(self):
            raise AssertionError("tag length hook must not run")

        def encode(self, *_args, **_kwargs):
            raise AssertionError("tag encode hook must not run")

        def __str__(self):
            raise AssertionError("tag string hook must not run")

    native = gymnasium_rs.NativeEnv(MOUNTAIN_CAR, seed=17)
    control = gymnasium_rs.NativeEnv(MOUNTAIN_CAR, seed=17)
    try:
        with pytest.raises(ValueError, match="reset tag string byte budget exceeded"):
            native.reset(
                seed=23,
                tag=HostileTag(character * (limit // len(character.encode()) + 1)),
            )
        rejected_observation, _ = native.reset()
        control_observation, _ = control.reset()
        np.testing.assert_array_equal(rejected_observation, control_observation)
    finally:
        native.close()
        control.close()


def test_direct_native_constructor_rejects_oversized_parameter_key_before_utf8_cache() -> (
    None
):
    limit = gymnasium_rs.PYTHON_CONVERSION_MAX_STRING_BYTES
    key = "\u0100" * (limit + 1)
    before = sys.getsizeof(key)

    with pytest.raises(ValueError, match="parameter map string byte budget exceeded"):
        gymnasium_rs.NativeEnv(
            CART_POLE,
            seed=17,
            params={key: 1.0},
            options={"action": "discrete"},
        )

    # CPython's cached UTF-8 representation is included in the Unicode object's
    # size. The code-point preflight must reject this key before creating that
    # cached representation.
    assert sys.getsizeof(key) == before


def test_direct_native_parameter_keys_charge_exact_cumulative_utf8_bytes() -> None:
    limit = gymnasium_rs.PYTHON_CONVERSION_MAX_STRING_BYTES
    cases = (
        ("a" * limit, "b"),
        ("\u0100" * (limit // 2), bytes((0xC4, 0x80)).decode()),
    )
    native = gymnasium_rs.NativeEnv(CART_POLE, seed=17, options={"action": "discrete"})
    try:
        for first, second in cases:
            assert len(first.encode()) == limit
            before = sys.getsizeof(second)
            with pytest.raises(
                ValueError, match="parameter map string byte budget exceeded"
            ):
                native.set_params({first: 1.0, second: 1.0})
            # The second key cannot fit in the remaining zero-byte budget and
            # must be rejected before its UTF-8 cache or owned copy is made.
            assert sys.getsizeof(second) == before
    finally:
        native.close()


def test_direct_native_multibyte_key_uses_exact_utf8_budget_before_schema_lookup() -> (
    None
):
    limit = gymnasium_rs.PYTHON_CONVERSION_MAX_STRING_BYTES
    key = "\u0100" * (limit // 2 + 1)
    assert len(key) < limit
    assert len(key.encode()) > limit

    native = gymnasium_rs.NativeEnv(CART_POLE, seed=17, options={"action": "discrete"})
    try:
        with pytest.raises(
            ValueError, match="parameter map string byte budget exceeded"
        ):
            native.set_params({key: 1.0})
    finally:
        native.close()


def test_direct_native_parameter_key_rejection_preserves_state_on_reset_and_setter() -> (
    None
):
    limit = gymnasium_rs.PYTHON_CONVERSION_MAX_STRING_BYTES
    oversized = "x" * (limit + 1)
    native = gymnasium_rs.NativeEnv(CART_POLE, seed=17, options={"action": "discrete"})
    control = gymnasium_rs.NativeEnv(CART_POLE, seed=17, options={"action": "discrete"})
    try:
        native.reset(seed=23)
        control.reset(seed=23)
        before = dict(native.params)

        with pytest.raises(
            ValueError, match="parameter map string byte budget exceeded"
        ):
            native.set_params({oversized: 1.0})
        assert native.params == before

        with pytest.raises(
            ValueError, match="parameter map string byte budget exceeded"
        ):
            native.reset(params={oversized: 1.0})
        assert native.params == before

        rejected_observation, _ = native.reset()
        control_observation, _ = control.reset()
        np.testing.assert_array_equal(rejected_observation, control_observation)
    finally:
        native.close()
        control.close()


def test_direct_native_parameter_keys_preserve_aliases_and_bypass_string_hooks() -> (
    None
):
    class HostileParameterKey(str):
        __hash__ = str.__hash__

        def __len__(self):
            raise AssertionError("parameter key length hook must not run")

        def encode(self, *_args, **_kwargs):
            raise AssertionError("parameter key encode hook must not run")

        def __eq__(self, _other):
            raise AssertionError("parameter key equality hook must not run")

        def __str__(self):
            raise AssertionError("parameter key string hook must not run")

    native = gymnasium_rs.NativeEnv(
        PENDULUM,
        seed=17,
        params={HostileParameterKey("g"): 5.0},
    )
    try:
        assert native.params["gravity"] == pytest.approx(5.0)
        native.reset(params={HostileParameterKey("gravity"): 6.0})
        assert native.params["gravity"] == pytest.approx(6.0)
        native.set_params({HostileParameterKey("gravity"): 7.0})
        assert native.params["gravity"] == pytest.approx(7.0)
    finally:
        native.close()


def test_make_accepts_an_explicit_params_mapping_and_rejects_a_duplicate() -> None:
    with gymnasium_rs.make(
        CART_POLE, seed=0, params={"gravity": 5.0}, action="discrete"
    ) as env:
        assert env.params["gravity"] == pytest.approx(5.0)

    with pytest.raises(ValueError, match="gravity"):
        gymnasium_rs.make(
            CART_POLE, seed=0, params={"gravity": 5.0}, gravity=6.0, action="discrete"
        )


def test_parameter_merge_accepts_dict_subclasses_without_running_hooks() -> None:
    class HostileDict(dict):
        def __len__(self):
            raise AssertionError("dict subclass length hook must not run")

        def __iter__(self):
            raise AssertionError("dict subclass iterator must not run")

        def keys(self):
            raise AssertionError("dict subclass keys hook must not run")

        def items(self):
            raise AssertionError("dict subclass items hook must not run")

        def get(self, *_args, **_kwargs):
            raise AssertionError("dict subclass get hook must not run")

        def update(self, *_args, **_kwargs):
            raise AssertionError("dict subclass update hook must not run")

    class HostileString(str):
        __hash__ = str.__hash__

        def __len__(self):
            raise AssertionError("string subclass length hook must not run")

        def encode(self, *_args, **_kwargs):
            raise AssertionError("string subclass encode hook must not run")

        def __eq__(self, _other):
            raise AssertionError("string subclass equality hook must not run")

        def __str__(self):
            raise AssertionError("string subclass string hook must not run")

    merged = gymnasium_rs._merge_params(
        HostileDict({HostileString("gravity"): 5.0}), {}
    )

    assert merged == {"gravity": 5.0}
    assert type(next(iter(merged))) is str


def test_parameter_merge_checks_types_and_combined_budgets_before_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError, match="parameter names must be strings"):
        gymnasium_rs._merge_params({1: 5.0}, {"1": 6.0})
    with pytest.raises(TypeError, match="parameter 'gravity'"):
        gymnasium_rs._merge_params({"gravity": object()}, {})

    monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_ELEMENTS", 2)
    assert gymnasium_rs._merge_params({"gravity": 5.0}, {}) == {"gravity": 5.0}
    monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_ELEMENTS", 3)
    with pytest.raises(ValueError, match="parameter map element budget exceeded"):
        gymnasium_rs._merge_params({"gravity": 5.0}, {"mass_pole": 0.3})

    class HostileLongString(str):
        __hash__ = str.__hash__

        def __len__(self):
            raise AssertionError("long string length hook must not run")

        def encode(self, *_args, **_kwargs):
            raise AssertionError("long string encode hook must not run")

        def __str__(self):
            raise AssertionError("long string conversion hook must not run")

    monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_ELEMENTS", 2)
    monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_STRING_BYTES", 4)
    with pytest.raises(ValueError, match="parameter map string byte budget exceeded"):
        gymnasium_rs._merge_params({HostileLongString("gravity"): 5.0}, {})

    monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_ELEMENTS", 4)
    monkeypatch.setattr(gymnasium_rs, "PYTHON_CONVERSION_MAX_STRING_BYTES", 10)
    with pytest.raises(ValueError, match="parameter map string byte budget exceeded"):
        gymnasium_rs._merge_params({"gravity": 5.0}, {"mass_pole": 0.3})


def test_make_rejects_an_unknown_parameter_before_construction() -> None:
    with pytest.raises(ValueError, match="not_a_parameter"):
        gymnasium_rs.make(CART_POLE, seed=0, not_a_parameter=1.0, action="discrete")


def test_a_static_field_is_writable_at_construction_and_never_after() -> None:
    with gymnasium_rs.make(
        CART_POLE, seed=0, x_threshold=1.5, action="discrete"
    ) as env:
        assert env.params["x_threshold"] == pytest.approx(1.5)
        with pytest.raises(ValueError, match="x_threshold"):
            env.set_params({"x_threshold": 2.0})


def test_set_params_changes_the_next_transition() -> None:
    def first_step(**kwargs):
        with gymnasium_rs.make(CART_POLE, seed=7, **kwargs, action="discrete") as env:
            env.reset(seed=7)
            observation, _, _, _, _ = env.step(1)
            return list(observation)

    default = first_step()
    heavier = first_step(gravity=15.0)
    assert default != heavier

    with gymnasium_rs.make(CART_POLE, seed=7, action="discrete") as env:
        env.reset(seed=7)
        env.set_params({"gravity": 15.0})
        observation, _, _, _, _ = env.step(1)
        assert list(observation) == heavier


def test_reset_options_params_change_the_next_transition() -> None:
    with gymnasium_rs.make(CART_POLE, seed=7, action="discrete") as env:
        env.reset(seed=7, options={"params": {"gravity": 15.0}})
        assert env.params["gravity"] == pytest.approx(15.0)
        observation, _, _, _, _ = env.step(1)

    with gymnasium_rs.make(
        CART_POLE, seed=7, gravity=15.0, action="discrete"
    ) as constructed:
        constructed.reset(seed=7)
        expected, _, _, _, _ = constructed.step(1)

    assert list(observation) == list(expected)


def test_reset_options_refuse_a_static_field() -> None:
    with gymnasium_rs.make(CART_POLE, seed=7, action="discrete") as env:
        with pytest.raises(ValueError, match="x_threshold"):
            env.reset(seed=7, options={"params": {"x_threshold": 1.5}})


def test_a_seeded_replacement_reset_preserves_the_current_parameters() -> None:
    with gymnasium_rs.make(CART_POLE, seed=7, gravity=15.0, action="discrete") as env:
        env.set_params({"mass_pole": 0.3})
        env.reset(seed=11)
        assert env.params["gravity"] == pytest.approx(15.0)
        assert env.params["mass_pole"] == pytest.approx(0.3)


def test_params_schema_is_published_in_schema_order() -> None:
    with gymnasium_rs.make(CART_POLE, seed=0, action="discrete") as env:
        schema = env.params_schema()
    names = [field["name"] for field in schema]
    assert names[0] == "gravity"
    assert "x_threshold" in names
    gravity = schema[0]
    assert gravity["kind"] == "f64"
    assert gravity["mutability"] == "dynamic"
    assert gravity["default"] == pytest.approx(9.8)
    assert len(gravity["domain"]) == 2
    assert len(gravity["default_range"]) == 2
    static = next(field for field in schema if field["name"] == "x_threshold")
    assert static["mutability"] == "static"


def test_vector_construction_applies_one_level_to_every_lane() -> None:
    env = gymnasium_rs.make_vec(
        CART_POLE, num_envs=3, seed=1, gravity=5.0, action="discrete"
    )
    try:
        assert [lane["gravity"] for lane in env.params] == pytest.approx([5.0] * 3)
    finally:
        env.close()


def test_vector_reset_options_write_one_level_per_lane() -> None:
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=3, seed=1, action="discrete")
    try:
        env.reset(
            seed=1,
            options={"params": [{"gravity": 5.0}, None, {"gravity": 12.0}]},
        )
        gravities = [lane["gravity"] for lane in env.params]
        assert gravities[0] == pytest.approx(5.0)
        assert gravities[1] == pytest.approx(9.8)
        assert gravities[2] == pytest.approx(12.0)
    finally:
        env.close()


def test_vector_reset_options_accept_a_tuple_of_lane_levels() -> None:
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=2, seed=1, action="discrete")
    try:
        env.reset(seed=1, options={"params": ({"gravity": 5.0}, None)})
        gravities = [lane["gravity"] for lane in env.params]
        assert gravities[0] == pytest.approx(5.0)
        assert gravities[1] == pytest.approx(9.8)
    finally:
        env.close()


def test_vector_reset_options_reject_a_mismatched_lane_count() -> None:
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=3, seed=1, action="discrete")
    try:
        with pytest.raises(ValueError, match="exactly 3"):
            env.reset(seed=1, options={"params": [{"gravity": 5.0}]})
    finally:
        env.close()


@pytest.mark.parametrize("env_id", [CART_POLE, PENDULUM])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("broadcast", [False, True])
def test_vector_reset_parameter_budget_rejects_before_state_or_rng_changes(
    env_id, direct, broadcast
) -> None:
    constructor = gymnasium_rs.NativeVectorEnv if direct else gymnasium_rs.make_vec
    options = {"action": "discrete"} if env_id == CART_POLE else {}
    selection = {"options": options} if direct else options
    native = constructor(env_id, num_envs=2, seed=17, **selection)
    control = constructor(env_id, num_envs=2, seed=17, **selection)
    try:
        native.reset()
        control.reset()
        native.set_params({"gravity": 7.0}, index=0)
        control.set_params({"gravity": 7.0}, index=0)
        before = native.params
        # Each map fits the byte limit, but both owned copies exceed it. A multibyte
        # key ensures the aggregate check counts UTF-8 bytes, not code points.
        key = "é" * (gymnasium_rs.PYTHON_CONVERSION_MAX_STRING_BYTES // 4 + 1)
        shared = {key: 1.0}
        params = shared if broadcast else [shared, shared]
        with pytest.raises(ValueError, match="string byte budget exceeded"):
            if direct:
                native.reset(seed=41, params=params)
            else:
                native.reset(seed=41, options={"params": params})
        assert native.params == before

        actions = [0, 1] if env_id == CART_POLE else [[0.0], [0.0]]
        for actual, expected in zip(
            native.step(actions)[:4], control.step(actions)[:4]
        ):
            np.testing.assert_array_equal(actual, expected)
        actual, _ = native.reset()
        expected, _ = control.reset()
        np.testing.assert_array_equal(actual, expected)
    finally:
        native.close()
        control.close()


def test_vector_set_params_writes_one_lane_or_every_lane() -> None:
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=3, seed=1, action="discrete")
    try:
        env.reset(seed=1)
        env.set_params({"gravity": 5.0}, index=1)
        assert [lane["gravity"] for lane in env.params] == pytest.approx(
            [9.8, 5.0, 9.8]
        )
        env.set_params({"gravity": 12.0})
        assert [lane["gravity"] for lane in env.params] == pytest.approx([12.0] * 3)
    finally:
        env.close()


def test_unsupported_reset_option_keys_are_still_refused() -> None:
    with gymnasium_rs.make(CART_POLE, seed=0, action="discrete") as env:
        with pytest.raises(NotImplementedError, match="not_a_reset_option"):
            env.reset(options={"not_a_reset_option": 1})
