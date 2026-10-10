#!/usr/bin/env python3
"""Install one release wheel profile in a clean venv and exercise PointMass."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
from check_release_artifacts import (  # noqa: E402
    EXPECTED_WHEEL_PROFILES,
    EXPECTED_WHEEL_TARGETS,
    validate_wheel,
)

SMOKE = r"""
import gymnasium_rs
import numpy as np

assert gymnasium_rs.HAS_ENVS is True
point_mass_id = "rs/classic_control/point_mass"
assert point_mass_id in gymnasium_rs.available_env_ids()

scalar = gymnasium_rs.make(point_mass_id, seed=7)
try:
    observation, info = scalar.reset(seed=11)
    assert observation.shape == (4,)
    assert info == {}
    observation, reward, terminated, truncated, info = scalar.step(
        np.asarray([0.25, -0.5], dtype=np.float32)
    )
    assert observation.shape == (4,)
    assert isinstance(float(reward), float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info == {}

    try:
        scalar.step(np.asarray([0.25], dtype=np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("PointMass accepted malformed scalar action shape")
finally:
    scalar.close()

num_envs = 3
vector = gymnasium_rs.make_vec(point_mass_id, num_envs=num_envs, seed=7)
try:
    observations, infos = vector.reset(seed=[11, 13, 17])
    assert observations.shape == (num_envs, 4)
    assert infos == {}
    observations, rewards, terminations, truncations, infos = vector.step(
        np.asarray([[0.25, -0.5], [-0.75, 1.5], [0.0, 0.25]], dtype=np.float32)
    )
    assert observations.shape == (num_envs, 4)
    assert rewards.shape == (num_envs,)
    assert terminations.shape == (num_envs,)
    assert truncations.shape == (num_envs,)
    assert isinstance(infos, dict)

    for malformed in (
        np.zeros((num_envs - 1, 2), dtype=np.float32),
        np.zeros((num_envs, 1), dtype=np.float32),
    ):
        try:
            vector.step(malformed)
        except ValueError:
            pass
        else:
            raise AssertionError("PointMass accepted malformed vector action shape")
finally:
    vector.close()
"""


def _venv_python(root: Path) -> Path:
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def _run(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print("$", " ".join(command))
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _check_interpreter_profile(python_tag: str, abi_tag: str) -> None:
    if (python_tag, abi_tag) not in EXPECTED_WHEEL_PROFILES:
        raise ValueError(
            f"wheel profile must be one of {EXPECTED_WHEEL_PROFILES}, "
            f"got {python_tag}-{abi_tag}"
        )
    if sys.implementation.name != "cpython":
        raise ValueError("wheel smoke requires a CPython interpreter")
    gil_disabled = sysconfig.get_config_var("Py_GIL_DISABLED")
    if gil_disabled not in (None, 0, False, "", "0"):
        raise ValueError("wheel smoke does not support free-threaded CPython")
    version = sys.version_info[:2]
    if (python_tag, abi_tag) == ("cp310", "cp310") and version != (3, 10):
        raise ValueError(f"cp310-cp310 smoke requires CPython 3.10, got {version}")
    if (python_tag, abi_tag) == ("cp311", "abi3") and version < (3, 11):
        raise ValueError(
            f"cp311-abi3 smoke requires CPython 3.11 or newer, got {version}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--target", choices=EXPECTED_WHEEL_TARGETS, required=True)
    parser.add_argument("--python-tag", required=True)
    parser.add_argument("--abi-tag", required=True)
    args = parser.parse_args(argv)

    try:
        _check_interpreter_profile(args.python_tag, args.abi_tag)
        wheels = sorted(path for path in args.dist.iterdir() if path.suffix == ".whl")
        if len(wheels) != 1:
            raise ValueError(
                f"wheel smoke needs exactly one wheel, found {len(wheels)}"
            )
        wheel = wheels[0].resolve()
        detected = validate_wheel(
            wheel,
            args.version,
            args.target,
            args.python_tag,
            args.abi_tag,
        )
        print(
            f"validated {wheel.name} for {detected} ({args.python_tag}-{args.abi_tag})"
        )

        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_wheel_smoke_") as temp:
            root = Path(temp)
            venv = root / "venv"
            _run(
                [sys.executable, "-m", "venv", str(venv)],
                cwd=root,
                env=os.environ.copy(),
            )
            python = _venv_python(venv)
            if not python.is_file():
                raise ValueError(f"venv Python executable was not created: {python}")
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["PYTHONNOUSERSITE"] = "1"
            env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
            _run(
                [str(python), "-m", "pip", "install", "--upgrade", "pip"],
                cwd=root,
                env=env,
            )
            _run(
                [str(python), "-m", "pip", "install", "--force-reinstall", str(wheel)],
                cwd=root,
                env=env,
            )
            _run([str(python), "-c", SMOKE], cwd=root, env=env)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"wheel smoke failed: {error}", file=sys.stderr)
        return 1
    print(f"wheel smoke passed: {wheel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
