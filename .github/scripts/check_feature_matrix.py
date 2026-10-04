#!/usr/bin/env python3
"""Check every workspace package against its declared Cargo feature profiles.

Profiles: no default features, default features, each feature alone, the
combinations a manifest declares under `[package.metadata.feature-matrix]`, and all
features. Modes: `check`, `clippy` (warnings denied), `doc` (rustdoc warnings
denied) and `test`.
"""

from __future__ import annotations

import argparse
import json
import os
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


def profiles_for(
    features: dict[str, Any], combinations: list[list[str]] | None = None
) -> tuple[Profile, ...]:
    """Return deterministic baseline, single-feature and declared combination profiles.

    Combinations come from `[package.metadata.feature-matrix] combinations` and cover
    `cfg(all(...))` code that neither a single feature nor all features compile (an
    `all-features` build also enables every `not(...)` branch's opposite).
    """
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
    for combination in combinations or ():
        unknown = [name for name in combination if name not in features]
        if len(combination) < 2 or unknown or "default" in combination:
            raise ValueError(
                f"feature combination {combination!r} must name two or more declared "
                f"non-default features (unknown: {unknown!r})"
            )
        joined = ",".join(combination)
        profiles.append(
            Profile(
                f"features:{joined}", ("--no-default-features", "--features", joined)
            )
        )
    profiles.append(Profile("all-features", ("--all-features",)))
    return tuple(profiles)


def combinations_for(package: dict[str, Any]) -> list[list[str]]:
    metadata = package.get("metadata") or {}
    return (metadata.get("feature-matrix") or {}).get("combinations", [])


def workspace_packages(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    packages = {package["id"]: package for package in metadata["packages"]}
    return [packages[package_id] for package_id in metadata["workspace_members"]]


MODES = ("check", "clippy", "doc", "test")


def command_for(
    mode: str, package: str, profile: Profile, *, private_items: bool = False
) -> list[str]:
    """Return the Cargo command for one package profile.

    `doc` documents only the package (`--no-deps`) because targets other than the
    library carry no rustdoc; `--document-private-items` applies to it alone.
    """
    if mode == "doc":
        command = [mode, "--locked", "-p", package, "--no-deps", *profile.flags]
        if private_items:
            command.append("--document-private-items")
        return ["cargo", *command]
    command = [mode, "--locked", "-p", package, "--all-targets", *profile.flags]
    if mode == "clippy":
        command.extend(("--no-deps", "--", "--deny", "warnings"))
    return ["cargo", *command]


def environment_for(mode: str) -> dict[str, str]:
    """Deny rustdoc warnings in doc mode, as the workspace documentation gate does.

    The deny flag is appended last so it overrides any inherited `-A warnings`.
    """
    environment = dict(os.environ)
    if mode == "doc":
        flags = environment.get("RUSTDOCFLAGS", "").split()
        environment["RUSTDOCFLAGS"] = " ".join((*flags, "--deny", "warnings"))
    return environment


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="check")
    parser.add_argument(
        "--document-private-items",
        action="store_true",
        help="doc mode only: also document private items",
    )
    parser.add_argument("--package", action="append", dest="packages")
    parser.add_argument(
        "--profile",
        action="append",
        dest="profiles",
        help="run only profiles with this name (e.g. default, features:envs,python)",
    )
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
    if args.document_private_items and args.mode != "doc":
        print(
            "feature matrix: --document-private-items needs --mode doc",
            file=sys.stderr,
        )
        return 2
    environment = environment_for(args.mode)

    try:
        package_profiles = {
            name: profiles_for(
                by_name[name].get("features", {}), combinations_for(by_name[name])
            )
            for name in selected
        }
    except ValueError as error:
        print(f"feature matrix: {error}", file=sys.stderr)
        return 2

    if args.profiles:
        known = {
            profile.name
            for profiles in package_profiles.values()
            for profile in profiles
        }
        unknown_profiles = [name for name in args.profiles if name not in known]
        if unknown_profiles:
            print(
                "feature matrix: no selected package has profile "
                f"{', '.join(unknown_profiles)}",
                file=sys.stderr,
            )
            return 2

    results: list[tuple[str, str, str]] = []
    stopped = False
    for package_name in selected:
        for profile in package_profiles[package_name]:
            if args.profiles and profile.name not in args.profiles:
                continue
            command = command_for(
                args.mode,
                package_name,
                profile,
                private_items=args.document_private_items,
            )
            print(f"$ {shlex.join(command)}", flush=True)
            if args.dry_run:
                status = "DRY-RUN"
            elif stopped:
                status = "SKIP"
            else:
                try:
                    completed = subprocess.run(
                        command, cwd=ROOT, env=environment, check=False
                    )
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
