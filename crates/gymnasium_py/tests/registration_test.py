"""Tests for native Gymnasium registry ownership and rollback."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import gymnasium as gym
import pytest

import gymnasium_rs

_MISSING = object()

_DEFAULT_NATIVE_IDS = {
    "rs/classic_control/cart_pole",
    "rs/classic_control/mountain_car",
    "rs/classic_control/acrobot",
    "rs/classic_control/pendulum",
    "rs/classic_control/mountain_car_continuous",
    "rs/classic_control/point_mass",
    "rs/classic_control/flappy",
    "rs/toy_text/frozen_lake",
    "rs/toy_text/cliff_walking",
    "rs/toy_text/taxi",
    "rs/toy_text/blackjack",
    "rs/toy_text/grid_world",
    "rs/classic_control/cart_pole_swing_up",
    "rs/classic_control/double_cart_pole",
    "rs/classic_control/ball_beam",
    "rs/classic_control/furuta_pendulum",
    "rs/classic_control/quadrotor_2d",
    "rs/control_suite/cartpole_swingup",
    "rs/control_suite/cartpole_swingup_sparse",
    "rs/control_suite/cartpole_balance",
    "rs/control_suite/cartpole_balance_sparse",
    "rs/board_games/four_in_a_row",
    "rs/board_games/reversi",
    "rs/combinatorial/tsp",
    "rs/combinatorial/knapsack",
    "rs/board_games/block_tower",
    "rs/swarm/flocking",
    "rs/swarm/target_tracking",
    "rs/arcade/volleyball",
    "rs/arcade/air_hockey",
    "rs/arcade/paddle_ball",
    "rs/maze/beacon",
    "rs/maze/keys",
    "rs/maze/recall",
    "rs/fields/fluid_herding",
    "rs/fields/wildfire",
    "rs/fields/pattern_sculpting",
    "rs/fields/cell_garden",
    "rs/fields/echo_locate",
    "rs/swarm/shepherd",
    "rs/meta/hidden_lander",
}
_RAPIER_NATIVE_IDS = {
    "rs/physics/lander",
    "rs/physics/lander_continuous",
    "rs/physics/reacher",
    "rs/physics/pusher",
    "rs/physics/half_cheetah",
    "rs/physics/hopper",
    "rs/physics/walker2d",
    "rs/control_suite/cheetah_run",
    "rs/control_suite/walker_walk",
    "rs/control_suite/walker_run",
    "rs/control_suite/finger_spin",
    "rs/physics/inverted_pendulum",
    "rs/physics/inverted_double_pendulum",
    "rs/physics/swimmer",
    "rs/control_suite/walker_stand",
    "rs/control_suite/pendulum_swingup",
    "rs/control_suite/acrobot_swingup",
    "rs/control_suite/acrobot_swingup_sparse",
    "rs/control_suite/reacher_easy",
    "rs/control_suite/reacher_hard",
    "rs/control_suite/point_mass_easy",
    "rs/control_suite/swimmer_swimmer6",
    "rs/control_suite/swimmer_swimmer15",
    "rs/control_suite/cartpole_two_poles",
    "rs/control_suite/cartpole_three_poles",
    "rs/control_suite/hopper_stand",
    "rs/control_suite/hopper_hop",
}
# Present only when the wheel is built with the `rapier3d` feature (which implies `rapier`).
_RAPIER3D_NATIVE_IDS = {
    "rs/physics/ant",
    "rs/physics/humanoid",
    "rs/physics/humanoid_standup",
}
_EXPECTED_PUBLIC_IDS = {
    "rs/ClassicControlCartPole-v0",
    "rs/ClassicControlMountainCar-v0",
    "rs/ClassicControlAcrobot-v0",
    "rs/ClassicControlPendulum-v0",
    "rs/ClassicControlMountainCarContinuous-v0",
    "rs/ClassicControlPointMass-v0",
    "rs/ClassicControlFlappy-v0",
    "rs/ToyTextFrozenLake-v0",
    "rs/ToyTextCliffWalking-v0",
    "rs/ToyTextTaxi-v0",
    "rs/ToyTextBlackjack-v0",
    "rs/ToyTextGridWorld-v0",
    "rs/ClassicControlCartPoleSwingUp-v0",
    "rs/ClassicControlDoubleCartPole-v0",
    "rs/ClassicControlBallBeam-v0",
    "rs/ClassicControlFurutaPendulum-v0",
    "rs/ClassicControlQuadrotor2d-v0",
    "rs/ControlSuiteCartpoleSwingup-v0",
    "rs/ControlSuiteCartpoleSwingupSparse-v0",
    "rs/ControlSuiteCartpoleBalance-v0",
    "rs/ControlSuiteCartpoleBalanceSparse-v0",
    "rs/BoardGamesFourInARow-v0",
    "rs/BoardGamesReversi-v0",
    "rs/CombinatorialTsp-v0",
    "rs/CombinatorialKnapsack-v0",
    "rs/BoardGamesBlockTower-v0",
    "rs/SwarmFlocking-v0",
    "rs/SwarmTargetTracking-v0",
    "rs/ArcadeVolleyball-v0",
    "rs/ArcadeAirHockey-v0",
    "rs/ArcadePaddleBall-v0",
    "rs/MazeBeacon-v0",
    "rs/MazeKeys-v0",
    "rs/MazeRecall-v0",
    "rs/FieldsFluidHerding-v0",
    "rs/FieldsWildfire-v0",
    "rs/FieldsPatternSculpting-v0",
    "rs/FieldsCellGarden-v0",
    "rs/FieldsEchoLocate-v0",
    "rs/SwarmShepherd-v0",
    "rs/MetaHiddenLander-v0",
}
_EXPECTED_RAPIER_PUBLIC_IDS = {
    "rs/PhysicsLander-v0",
    "rs/PhysicsLanderContinuous-v0",
    "rs/PhysicsReacher-v0",
    "rs/PhysicsPusher-v0",
    "rs/PhysicsHalfCheetah-v0",
    "rs/PhysicsHopper-v0",
    "rs/PhysicsWalker2d-v0",
    "rs/ControlSuiteCheetahRun-v0",
    "rs/ControlSuiteWalkerWalk-v0",
    "rs/ControlSuiteWalkerRun-v0",
    "rs/ControlSuiteFingerSpin-v0",
    "rs/PhysicsInvertedPendulum-v0",
    "rs/PhysicsInvertedDoublePendulum-v0",
    "rs/PhysicsSwimmer-v0",
    "rs/ControlSuiteWalkerStand-v0",
    "rs/ControlSuitePendulumSwingup-v0",
    "rs/ControlSuiteAcrobotSwingup-v0",
    "rs/ControlSuiteAcrobotSwingupSparse-v0",
    "rs/ControlSuiteReacherEasy-v0",
    "rs/ControlSuiteReacherHard-v0",
    "rs/ControlSuitePointMassEasy-v0",
    "rs/ControlSuiteSwimmerSwimmer6-v0",
    "rs/ControlSuiteSwimmerSwimmer15-v0",
    "rs/ControlSuiteCartpoleTwoPoles-v0",
    "rs/ControlSuiteCartpoleThreePoles-v0",
    "rs/ControlSuiteHopperStand-v0",
    "rs/ControlSuiteHopperHop-v0",
}
_EXPECTED_RAPIER3D_PUBLIC_IDS = {
    "rs/PhysicsAnt-v0",
    "rs/PhysicsHumanoid-v0",
    "rs/PhysicsHumanoidStandup-v0",
}


@pytest.fixture(autouse=True)
def _fake_ids_have_no_native_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``rs/test/...`` IDs below are not in the native catalog."""

    real = gymnasium_rs._registered_max_episode_steps
    monkeypatch.setattr(
        gymnasium_rs,
        "_registered_max_episode_steps",
        lambda native_id: None if native_id.startswith("rs/test/") else real(native_id),
    )
    real_threshold = gymnasium_rs._registered_reward_threshold
    monkeypatch.setattr(
        gymnasium_rs,
        "_registered_reward_threshold",
        lambda native_id: (
            None if native_id.startswith("rs/test/") else real_threshold(native_id)
        ),
    )


@contextmanager
def _isolated_registry_ids(*ids: str) -> Iterator[None]:
    """Restore only the IDs touched by a registration test."""

    originals = {env_id: gym.envs.registry.get(env_id, _MISSING) for env_id in ids}
    try:
        yield
    finally:
        for env_id, original in originals.items():
            current = gym.envs.registry.get(env_id, _MISSING)
            if original is _MISSING:
                if current is not _MISSING:
                    gym.envs.registry.pop(env_id, None)
            elif current is not original:
                gym.envs.registry[env_id] = original


def test_real_native_catalog_registers_all_ids_idempotently() -> None:
    if not gymnasium_rs.HAS_ENVS:
        assert gymnasium_rs.available_env_ids() == []
        return

    native_ids = gymnasium_rs.available_env_ids()
    native_set = set(native_ids)
    assert native_set in (
        _DEFAULT_NATIVE_IDS,
        _DEFAULT_NATIVE_IDS | _RAPIER_NATIVE_IDS,
        _DEFAULT_NATIVE_IDS | _RAPIER_NATIVE_IDS | _RAPIER3D_NATIVE_IDS,
    )
    assert len(native_ids) == len(native_set), "native catalog IDs must be unique"
    public_ids = [
        gymnasium_rs._native_id_to_public_id(native_id) for native_id in native_ids
    ]
    expected_public_ids = (
        _EXPECTED_PUBLIC_IDS
        | (_EXPECTED_RAPIER_PUBLIC_IDS if native_set & _RAPIER_NATIVE_IDS else set())
        | (
            _EXPECTED_RAPIER3D_PUBLIC_IDS
            if native_set & _RAPIER3D_NATIVE_IDS
            else set()
        )
    )
    assert len(public_ids) == len(set(public_ids)), "folded public IDs must be unique"
    assert set(public_ids) == expected_public_ids
    before = {public_id: gym.envs.registry[public_id] for public_id in public_ids}

    gymnasium_rs._register_public_env_ids()

    assert all(
        gym.envs.registry[public_id] is spec for public_id, spec in before.items()
    )
    assert all(
        gymnasium_rs._is_owned_spec(gym.envs.registry[public_id], native_id, public_id)
        for native_id, public_id in zip(native_ids, public_ids)
    )


def test_duplicate_public_mapping_fails_before_registry_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_ids = ["rs/test/foo_bar", "rs/test/foo/bar"]
    public_id = gymnasium_rs._native_id_to_public_id(native_ids[0])
    assert gymnasium_rs._native_id_to_public_id(native_ids[1]) == public_id

    with _isolated_registry_ids(public_id):
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: native_ids)
        with pytest.raises(gym.error.RegistrationError, match="multiple native IDs"):
            gymnasium_rs._register_public_env_ids()
        assert public_id not in gym.envs.registry


@pytest.mark.parametrize(
    "foreign_entry_point",
    ["foreign.module:make", lambda **kwargs: object()],
    ids=["string", "callable"],
)
def test_foreign_collision_preflight_leaves_all_native_ids_unregistered(
    monkeypatch: pytest.MonkeyPatch,
    foreign_entry_point: str | Callable[..., object],
) -> None:
    native_ids = ["rs/test/first", "rs/test/second"]
    first_public_id, second_public_id = [
        gymnasium_rs._native_id_to_public_id(native_id) for native_id in native_ids
    ]

    with _isolated_registry_ids(first_public_id, second_public_id):
        gym.register(id=second_public_id, entry_point=foreign_entry_point)
        foreign_spec = gym.envs.registry[second_public_id]
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: native_ids)

        with pytest.raises(gym.error.RegistrationError, match="not owned"):
            gymnasium_rs._register_public_env_ids()

        assert first_public_id not in gym.envs.registry
        assert gym.envs.registry[second_public_id] is foreign_spec


def test_owned_registration_is_idempotent_without_reinvoking_gym_register(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_id = "rs/test/idempotent"
    public_id = gymnasium_rs._native_id_to_public_id(native_id)

    with _isolated_registry_ids(public_id):
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: [native_id])
        gymnasium_rs._register_public_env_ids()
        owned_spec = gym.envs.registry[public_id]

        def unexpected_register(*args: object, **kwargs: object) -> None:
            raise AssertionError("owned registration was not idempotent")

        monkeypatch.setattr(gym, "register", unexpected_register)
        gymnasium_rs._register_public_env_ids()
        assert gym.envs.registry[public_id] is owned_spec


def test_stale_owned_marker_is_rejected_as_a_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_id = "rs/test/stale"
    public_id = gymnasium_rs._native_id_to_public_id(native_id)

    def entry_point(**kwargs: object) -> object:
        return object()

    with _isolated_registry_ids(public_id):
        gym.register(id=public_id, entry_point=entry_point)
        spec = gym.envs.registry[public_id]
        marker = "__gymnasium_rs_registration__"
        setattr(entry_point, marker, ("gymnasium_rs", native_id))
        setattr(spec, marker, ("gymnasium_rs", "rs/test/other"))
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: [native_id])

        with pytest.raises(gym.error.RegistrationError, match="not owned"):
            gymnasium_rs._register_public_env_ids()
        assert gym.envs.registry[public_id] is spec


def test_forged_matching_markers_do_not_authorize_foreign_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_id = "rs/test/forged"
    public_id = gymnasium_rs._native_id_to_public_id(native_id)

    def foreign_entry_point(**kwargs: object) -> object:
        return object()

    with _isolated_registry_ids(public_id):
        gym.register(id=public_id, entry_point=foreign_entry_point)
        foreign_spec = gym.envs.registry[public_id]
        marker = "__gymnasium_rs_registration__"
        setattr(foreign_entry_point, marker, ("gymnasium_rs", native_id))
        setattr(foreign_spec, marker, ("gymnasium_rs", native_id))
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: [native_id])

        with pytest.raises(gym.error.RegistrationError, match="not owned"):
            gymnasium_rs._register_public_env_ids()

        assert gym.envs.registry[public_id] is foreign_spec


def test_registration_exception_rolls_back_only_this_call_insertions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_ids = ["rs/test/first", "rs/test/second", "rs/test/third"]
    public_ids = [
        gymnasium_rs._native_id_to_public_id(native_id) for native_id in native_ids
    ]
    real_register = gym.register

    def register_then_fail(*args: object, **kwargs: object) -> None:
        env_id = kwargs.get("id", args[0] if args else None)
        real_register(*args, **kwargs)
        if env_id == public_ids[1]:
            raise RuntimeError("injected registration failure")

    with _isolated_registry_ids(*public_ids):
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: native_ids)
        monkeypatch.setattr(gym, "register", register_then_fail)
        with pytest.raises(RuntimeError, match="injected registration failure"):
            gymnasium_rs._register_public_env_ids()
        assert all(public_id not in gym.envs.registry for public_id in public_ids)
        assert all(
            public_id not in gymnasium_rs._REGISTRATION_LEDGER
            for public_id in public_ids
        )


def test_rollback_preserves_a_foreign_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_ids = ["rs/test/first", "rs/test/second"]
    first_public_id, second_public_id = [
        gymnasium_rs._native_id_to_public_id(native_id) for native_id in native_ids
    ]
    real_register = gym.register
    foreign_entry_point = "foreign.module:make"

    def register_then_replace(*args: object, **kwargs: object) -> None:
        env_id = kwargs.get("id", args[0] if args else None)
        real_register(*args, **kwargs)
        if env_id == second_public_id:
            gym.envs.registry[second_public_id] = gym.envs.registration.EnvSpec(
                id=second_public_id,
                entry_point=foreign_entry_point,
            )
            raise RuntimeError("injected replacement failure")

    with _isolated_registry_ids(first_public_id, second_public_id):
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: native_ids)
        monkeypatch.setattr(gym, "register", register_then_replace)
        with pytest.raises(RuntimeError, match="injected replacement failure"):
            gymnasium_rs._register_public_env_ids()
        assert first_public_id not in gym.envs.registry
        assert gym.envs.registry[second_public_id].entry_point == foreign_entry_point
        assert first_public_id not in gymnasium_rs._REGISTRATION_LEDGER
        assert second_public_id not in gymnasium_rs._REGISTRATION_LEDGER


def test_owned_registration_survives_module_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    native_id = gymnasium_rs.available_env_ids()[0]
    public_id = gymnasium_rs._native_id_to_public_id(native_id)
    owned_spec = gym.envs.registry[public_id]
    ledger = gymnasium_rs._REGISTRATION_LEDGER

    def unexpected_register(*args: object, **kwargs: object) -> None:
        raise AssertionError("module reload re-registered an owned environment")

    monkeypatch.setattr(gym, "register", unexpected_register)
    reloaded = importlib.reload(gymnasium_rs)

    assert reloaded is gymnasium_rs
    assert reloaded._REGISTRATION_LEDGER is ledger
    assert gym.envs.registry[public_id] is owned_spec
    assert reloaded._is_owned_spec(owned_spec, native_id, public_id)


def test_concurrent_registration_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_id = "rs/test/concurrent"
    public_id = gymnasium_rs._native_id_to_public_id(native_id)
    real_register = gym.register
    register_calls = 0

    def register_and_count(*args: object, **kwargs: object) -> None:
        nonlocal register_calls
        register_calls += 1
        real_register(*args, **kwargs)

    with _isolated_registry_ids(public_id):
        monkeypatch.setattr(gymnasium_rs, "available_env_ids", lambda: [native_id])
        monkeypatch.setattr(gym, "register", register_and_count)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(
                executor.map(
                    lambda _: gymnasium_rs._register_public_env_ids(), range(4)
                )
            )

        assert register_calls == 1
        assert public_id in gym.envs.registry


def test_pre_import_foreign_collision_fails_in_child_process() -> None:
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    script = textwrap.dedent("""
        import gymnasium as gym

        public_id = "rs/ClassicControlCartPole-v0"
        gym.register(id=public_id, entry_point="foreign.module:make")
        try:
            import gymnasium_rs
        except gym.error.RegistrationError as error:
            assert "not owned" in str(error)
            assert gym.envs.registry[public_id].entry_point == "foreign.module:make"
            assert "RegistrationError" in type(error).__name__
        else:
            raise AssertionError("foreign registration collision was accepted")
        """)
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_pre_import_forged_marker_collision_fails_in_child_process() -> None:
    if not gymnasium_rs.HAS_ENVS:
        pytest.skip("envs feature is not enabled")

    script = textwrap.dedent("""
        import gymnasium as gym

        native_id = "rs/classic_control/cart_pole"
        public_id = "rs/ClassicControlCartPole-v0"

        def foreign_entry_point(**kwargs):
            raise AssertionError("foreign entry point was invoked")

        gym.register(id=public_id, entry_point=foreign_entry_point)
        foreign_spec = gym.envs.registry[public_id]
        marker = "__gymnasium_rs_registration__"
        setattr(foreign_entry_point, marker, ("gymnasium_rs", native_id))
        setattr(foreign_spec, marker, ("gymnasium_rs", native_id))

        try:
            import gymnasium_rs
        except gym.error.RegistrationError as error:
            assert "not owned" in str(error)
            assert gym.envs.registry[public_id] is foreign_spec
        else:
            raise AssertionError("forged registration marker was accepted")
        """)
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
