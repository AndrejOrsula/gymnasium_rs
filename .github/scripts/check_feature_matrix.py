#!/usr/bin/env python3
"""Check every workspace package against its declared Cargo feature profiles."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Profile:
    name: str
    flags: tuple[str, ...]


def profiles_for(features: dict[str, Any]) -> tuple[Profile, ...]:
    """Return deterministic baseline and individually declared feature profiles."""
    profiles = [
        Profile("no-default", ("--no-default-features",)),
        Profile("default", ()),
    ]
    profiles.extend(
        Profile(
            f"feature:{feature}",
            ("--no-default-features", "--features", feature),
        )
        for feature in sorted(features)
        if feature != "default"
    )
    profiles.append(Profile("all-features", ("--all-features",)))
    return tuple(profiles)


def workspace_packages(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    packages = {package["id"]: package for package in metadata["packages"]}
    return [packages[package_id] for package_id in metadata["workspace_members"]]


def command_for(mode: str, package: str, profile: Profile) -> list[str]:
    command = [mode, "--locked", "-p", package, "--all-targets", *profile.flags]
    if mode == "clippy":
        command.extend(("--no-deps", "--", "--deny", "warnings"))
    return ["cargo", *command]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "clippy"), default="check")
    parser.add_argument("--package", action="append", dest="packages")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser.parse_args(argv)


def _metadata() -> dict[str, Any]:
    result = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(result.stdout)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        packages = workspace_packages(_metadata())
    except (
        OSError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
        KeyError,
    ) as error:
        print(
            f"feature matrix: cannot read Cargo workspace metadata: {error}",
            file=sys.stderr,
        )
        return 2

    by_name = {package["name"]: package for package in packages}
    requested = args.packages or list(by_name)
    unknown = [name for name in requested if name not in by_name]
    if unknown:
        print(
            f"feature matrix: package is not a workspace member: {', '.join(unknown)}",
            file=sys.stderr,
        )
        return 2
    selected = list(dict.fromkeys(requested))

    results: list[tuple[str, str, str]] = []
    stopped = False
    for package_name in selected:
        for profile in profiles_for(by_name[package_name].get("features", {})):
            command = command_for(args.mode, package_name, profile)
            print(f"$ {shlex.join(command)}", flush=True)
            if args.dry_run:
                status = "DRY-RUN"
            elif stopped:
                status = "SKIP"
            else:
                try:
                    completed = subprocess.run(command, cwd=ROOT, check=False)
                    status = "PASS" if completed.returncode == 0 else "FAIL"
                except OSError as error:
                    print(
                        f"feature matrix: could not run command: {error}",
                        file=sys.stderr,
                    )
                    status = "FAIL"
                if status == "FAIL" and not args.keep_going:
                    stopped = True
            results.append((package_name, profile.name, status))

    print("\nPackage | Profile | Result")
    print("--- | --- | ---")
    for package_name, profile_name, status in results:
        print(f"{package_name} | {profile_name} | {status}")
    return int(any(status == "FAIL" for _, _, status in results))


if __name__ == "__main__":
    raise SystemExit(main())
