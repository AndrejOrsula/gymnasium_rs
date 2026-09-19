"""Environment parameters through the Python surface.

A Python consumer never holds the typed Rust environment: it holds ``RustEnv``
or ``RustVectorEnv``. These tests drive the parameter contract only through
that surface, so a door that exists in Rust but is unreachable from Python
fails here.
"""

from __future__ import annotations

import pytest

import gymnasium_rs

pytestmark = pytest.mark.skipif(
    not gymnasium_rs.HAS_ENVS, reason="native parameter tests require the envs feature"
)

CART_POLE = "rs/classic_control/cart_pole"
PENDULUM = "rs/classic_control/pendulum"


def test_make_accepts_a_schema_name_and_an_alias() -> None:
    with gymnasium_rs.make(CART_POLE, seed=0, gravity=5.0) as env:
        assert env.params["gravity"] == pytest.approx(5.0)

    # `g` is Pendulum's declared Gymnasium-spelling alias for `gravity`; an alias is
    # input-only, so the read door answers with the canonical name.
    with gymnasium_rs.make(PENDULUM, seed=0, g=5.0) as env:
        assert env.params["gravity"] == pytest.approx(5.0)
        assert "g" not in env.params


def test_make_accepts_an_explicit_params_mapping_and_rejects_a_duplicate() -> None:
    with gymnasium_rs.make(CART_POLE, seed=0, params={"gravity": 5.0}) as env:
        assert env.params["gravity"] == pytest.approx(5.0)

    with pytest.raises(ValueError, match="gravity"):
        gymnasium_rs.make(CART_POLE, seed=0, params={"gravity": 5.0}, gravity=6.0)


def test_make_rejects_an_unknown_parameter_before_construction() -> None:
    with pytest.raises(ValueError, match="not_a_parameter"):
        gymnasium_rs.make(CART_POLE, seed=0, not_a_parameter=1.0)


def test_a_static_field_is_writable_at_construction_and_never_after() -> None:
    with gymnasium_rs.make(CART_POLE, seed=0, x_threshold=1.5) as env:
        assert env.params["x_threshold"] == pytest.approx(1.5)
        with pytest.raises(ValueError, match="x_threshold"):
            env.set_params({"x_threshold": 2.0})


def test_set_params_changes_the_next_transition() -> None:
    def first_step(**kwargs):
        with gymnasium_rs.make(CART_POLE, seed=7, **kwargs) as env:
            env.reset(seed=7)
            observation, _, _, _, _ = env.step(1)
            return list(observation)

    default = first_step()
    heavier = first_step(gravity=15.0)
    assert default != heavier

    with gymnasium_rs.make(CART_POLE, seed=7) as env:
        env.reset(seed=7)
        env.set_params({"gravity": 15.0})
        observation, _, _, _, _ = env.step(1)
        assert list(observation) == heavier


def test_reset_options_params_change_the_next_transition() -> None:
    with gymnasium_rs.make(CART_POLE, seed=7) as env:
        env.reset(seed=7, options={"params": {"gravity": 15.0}})
        assert env.params["gravity"] == pytest.approx(15.0)
        observation, _, _, _, _ = env.step(1)

    with gymnasium_rs.make(CART_POLE, seed=7, gravity=15.0) as constructed:
        constructed.reset(seed=7)
        expected, _, _, _, _ = constructed.step(1)

    assert list(observation) == list(expected)


def test_reset_options_refuse_a_static_field() -> None:
    with gymnasium_rs.make(CART_POLE, seed=7) as env:
        with pytest.raises(ValueError, match="x_threshold"):
            env.reset(seed=7, options={"params": {"x_threshold": 1.5}})


def test_a_seeded_replacement_reset_preserves_the_current_parameters() -> None:
    with gymnasium_rs.make(CART_POLE, seed=7, gravity=15.0) as env:
        env.set_params({"mass_pole": 0.3})
        env.reset(seed=11)
        assert env.params["gravity"] == pytest.approx(15.0)
        assert env.params["mass_pole"] == pytest.approx(0.3)


def test_params_schema_is_published_in_schema_order() -> None:
    with gymnasium_rs.make(CART_POLE, seed=0) as env:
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
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=3, seed=1, gravity=5.0)
    try:
        assert [lane["gravity"] for lane in env.params] == pytest.approx([5.0] * 3)
    finally:
        env.close()


def test_vector_reset_options_write_one_level_per_lane() -> None:
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=3, seed=1)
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


def test_vector_reset_options_reject_a_mismatched_lane_count() -> None:
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=3, seed=1)
    try:
        with pytest.raises(ValueError, match="exactly 3"):
            env.reset(seed=1, options={"params": [{"gravity": 5.0}]})
    finally:
        env.close()


def test_vector_set_params_writes_one_lane_or_every_lane() -> None:
    env = gymnasium_rs.make_vec(CART_POLE, num_envs=3, seed=1)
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
    with gymnasium_rs.make(CART_POLE, seed=0) as env:
        with pytest.raises(NotImplementedError, match="not_a_reset_option"):
            env.reset(options={"not_a_reset_option": 1})
