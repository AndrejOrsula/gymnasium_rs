#!/usr/bin/env python3
"""Build and test a validated source archive in an isolated directory."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from check_release_artifacts import validate_sdist
from wheel_smoke import SMOKE, _run, _venv_python

PACKAGE_NAME = "gymnasium_rs"


def _single_sdist(directory: Path) -> Path:
    if not directory.is_dir():
        raise ValueError(f"sdist directory does not exist: {directory}")
    entries = sorted(directory.iterdir())
    files = [entry for entry in entries if entry.is_file()]
    if len(files) != len(entries):
        raise ValueError(f"sdist directory contains a subdirectory: {directory}")
    sdists = [path for path in files if path.name.endswith(".tar.gz")]
    if len(sdists) != 1:
        raise ValueError(
            f"source archive check needs exactly one .tar.gz file, found {len(sdists)}"
        )
    return sdists[0]


def _extract_sdist(path: Path, version: str, destination: Path) -> Path:
    # validate_sdist rejects traversal, aliases, and special members before the
    # Python 3.10 tarfile extraction below.
    validate_sdist(path, version)
    with tarfile.open(path, mode="r:gz") as archive:
        archive.extractall(destination)

    source = destination / f"{PACKAGE_NAME}-{version}"
    if not source.is_dir():
        raise ValueError(f"sdist did not extract its expected root: {source}")
    return source


def _single_wheel(directory: Path, version: str) -> Path:
    entries = sorted(directory.iterdir())
    files = [entry for entry in entries if entry.is_file()]
    wheels = [path for path in files if path.suffix == ".whl"]
    if len(wheels) != 1 or len(files) != 1:
        raise ValueError(
            f"source archive check needs exactly one wheel output, found "
            f"{[path.name for path in files]}"
        )
    wheel = wheels[0]
    if not wheel.name.startswith(f"{PACKAGE_NAME}-{version}-"):
        raise ValueError(f"sdist wheel has an unexpected filename: {wheel.name}")
    return wheel


def run_sdist_smoke(sdist: Path, version: str) -> None:
    with tempfile.TemporaryDirectory(prefix="gymnasium_rs_sdist_smoke_") as temp:
        root = Path(temp)
        extracted = root / "source"
        extracted.mkdir()
        source = _extract_sdist(sdist, version, extracted)

        wheel_dist = root / "wheel"
        wheel_dist.mkdir()
        build_env = os.environ.copy()
        build_env["CARGO_TARGET_DIR"] = str(root / "target")
        # The wheel's Python/envs profile excludes dataset modules. Compile
        # their JSONL and Arrow owners from the extracted archive as well, so
        # a missing optional source cannot hide behind a successful wheel.
        _run(
            [
                "cargo",
                "check",
                "--locked",
                "-p",
                "gymnasium_core",
                "--no-default-features",
                "--features",
                "arrow",
                "--lib",
            ],
            cwd=source,
            env=build_env,
        )
        _run(
            [
                sys.executable,
                "-m",
                "maturin",
                "build",
                "--release",
                "--locked",
                "--interpreter",
                sys.executable,
                "--out",
                str(wheel_dist),
            ],
            cwd=source,
            env=build_env,
        )
        wheel = _single_wheel(wheel_dist, version)
        print(f"Built native wheel from source archive {sdist.name}: {wheel.name}")

        venv = root / "venv"
        _run(
            [sys.executable, "-m", "venv", str(venv)],
            cwd=root,
            env=os.environ.copy(),
        )
        python = _venv_python(venv)
        if not python.is_file():
            raise ValueError(f"venv Python executable was not created: {python}")
        smoke_env = os.environ.copy()
        smoke_env.pop("PYTHONPATH", None)
        smoke_env["PYTHONNOUSERSITE"] = "1"
        smoke_env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        _run(
            [str(python), "-m", "pip", "install", "--force-reinstall", str(wheel)],
            cwd=root,
            env=smoke_env,
        )
        _run([str(python), "-c", SMOKE], cwd=root, env=smoke_env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)

    try:
        sdist = _single_sdist(args.dist).resolve()
        run_sdist_smoke(sdist, args.version)
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as error:
        print(f"Source archive test failed: {error}", file=sys.stderr)
        return 1
    print(f"Source archive passed build and install tests: {sdist.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
