#!/usr/bin/env python3
"""Fail closed when release metadata or effective workspace dependencies drift."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PACKAGE_NAME = "gymnasium_rs"
WORKSPACE_CRATES = (
    "gymnasium",
    "gymnasium_cli",
    "gymnasium_core",
    "gymnasium_envs",
    "gymnasium_py",
    "gymnasium_sys",
    "gymnasium_tui",
)


def _fail(message: str) -> None:
    raise ValueError(message)


def _section(contents: str, heading: str) -> str:
    match = re.search(rf"(?ms)^\[{re.escape(heading)}\]\s*(.*?)(?=^\[|\Z)", contents)
    if match is None:
        _fail(f"metadata is missing [{heading}]")
    return match.group(1)


def _quoted(section: str, key: str) -> str | None:
    match = re.search(
        rf"(?m)^\s*{re.escape(key)}\s*=\s*(['\"])([^'\"]+)\1\s*$", section
    )
    return match.group(2) if match else None


def _cargo_metadata(root: Path) -> dict[str, object]:
    """Load Cargo's effective manifest graph without resolving dependencies."""

    try:
        result = subprocess.run(
            [
                "cargo",
                "metadata",
                "--manifest-path",
                str(root / "Cargo.toml"),
                "--no-deps",
                "--locked",
                "--offline",
                "--format-version",
                "1",
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        _fail(f"cargo metadata failed: {error}")
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() if isinstance(error.stderr, str) else str(error)
        _fail(f"cargo metadata failed: {detail or error}")
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        _fail(f"cargo metadata returned invalid JSON: {error}")
    if not isinstance(metadata, dict):
        _fail("cargo metadata returned a non-object JSON response")
    return metadata


def _workspace_packages(
    root: Path, metadata: dict[str, object], expected_version: str
) -> tuple[list[dict[str, object]], dict[str, Path], dict[Path, str]]:
    packages = metadata.get("packages")
    workspace_members = metadata.get("workspace_members")
    if not isinstance(packages, list) or not isinstance(workspace_members, list):
        _fail("cargo metadata omitted workspace package information")
    if not all(isinstance(member, str) for member in workspace_members):
        _fail("cargo metadata contains an invalid workspace member id")
    member_ids = set(workspace_members)
    selected = [
        package
        for package in packages
        if isinstance(package, dict) and package.get("id") in member_ids
    ]
    selected_ids = {
        package.get("id") for package in selected if isinstance(package.get("id"), str)
    }
    if selected_ids != member_ids:
        _fail("cargo metadata did not describe every workspace member")

    crates_root = (root / "crates").resolve()
    member_by_name: dict[str, Path] = {}
    member_by_manifest: dict[Path, str] = {}
    for package in selected:
        name = package.get("name")
        version = package.get("version")
        manifest_path = package.get("manifest_path")
        if not isinstance(name, str) or not isinstance(version, str):
            _fail("cargo metadata contains an incomplete workspace package")
        if not isinstance(manifest_path, str):
            _fail(f"cargo metadata has no manifest path for {name}")
        manifest = Path(manifest_path).resolve()
        try:
            manifest.relative_to(crates_root)
        except ValueError:
            _fail(f"workspace package {name} is outside {crates_root}")
        if not manifest.is_file():
            _fail(f"workspace package manifest is missing: {manifest}")
        if version != expected_version:
            _fail(
                f"{name} Cargo version {version!r} does not equal "
                f"{expected_version!r}"
            )
        if name in member_by_name or manifest in member_by_manifest:
            _fail(f"cargo metadata contains a duplicate workspace package: {name}")
        member_by_name[name] = manifest
        member_by_manifest[manifest] = name

    if set(member_by_name) != set(WORKSPACE_CRATES):
        _fail(
            "workspace package set does not equal the release set: "
            f"{sorted(member_by_name)}"
        )
    return selected, member_by_name, member_by_manifest


def _validate_internal_dependencies(
    packages: list[dict[str, object]],
    expected_version: str,
    member_by_name: dict[str, Path],
    member_by_manifest: dict[Path, str],
) -> None:
    """Require effective local workspace dependencies and exact release reqs."""

    expected_req = f"^{expected_version}"
    for package in packages:
        owner = package.get("name")
        owner_manifest = package.get("manifest_path")
        dependencies = package.get("dependencies")
        if not isinstance(owner, str) or not isinstance(owner_manifest, str):
            _fail("cargo metadata contains an incomplete package dependency owner")
        if member_by_manifest.get(Path(owner_manifest).resolve()) != owner:
            _fail(f"cargo metadata package owner path is not in the workspace: {owner}")
        if not isinstance(dependencies, list):
            _fail(f"cargo metadata has no dependencies for {owner}")
        for dependency in dependencies:
            if not isinstance(dependency, dict):
                _fail(f"cargo metadata contains an invalid dependency for {owner}")
            dependency_name = dependency.get("name")
            dependency_key = dependency.get("rename") or dependency_name
            dependency_path = dependency.get("path")
            dependency_source = dependency.get("source")
            if not isinstance(dependency_name, str) or not isinstance(
                dependency_key, str
            ):
                _fail(f"cargo metadata contains an unnamed dependency for {owner}")
            internal_name = (
                dependency_name if dependency_name in member_by_name else None
            )
            if dependency_key in member_by_name:
                if internal_name is not None and internal_name != dependency_key:
                    _fail(
                        f"{owner} dependency key {dependency_key} and package "
                        f"{dependency_name} name different workspace members"
                    )
                internal_name = dependency_key
            if internal_name is None:
                continue
            if dependency_key != internal_name or dependency_name != internal_name:
                _fail(
                    f"{owner} dependency key {dependency_key} and package "
                    f"{dependency_name} must name workspace package {internal_name}"
                )
            target_manifest = None
            if isinstance(dependency_path, str):
                target_manifest = (Path(dependency_path) / "Cargo.toml").resolve()
            if target_manifest is None:
                _fail(
                    f"{owner} dependency {dependency_name} resolves without a local path"
                )
            if target_manifest != member_by_name[internal_name]:
                _fail(
                    f"{owner} dependency {dependency_name} points outside the workspace"
                )
            if dependency_source is not None:
                _fail(
                    f"{owner} dependency {dependency_name} has a registry/source "
                    "instead of the workspace path"
                )
            requirement = dependency.get("req")
            if requirement != expected_req:
                _fail(
                    f"{owner} dependency {dependency_name} requirement "
                    f"{requirement!r} does not equal {expected_req!r}"
                )


def validate_release_version(root: Path, expected_version: str) -> None:
    """Validate Cargo package versions and the dynamic maturin project contract."""

    if not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?", expected_version
    ):
        _fail(f"invalid release version: {expected_version!r}")

    cargo_path = root / "Cargo.toml"
    cargo_contents = cargo_path.read_text(encoding="utf-8")
    workspace_version = _quoted(
        _section(cargo_contents, "workspace.package"), "version"
    )
    if workspace_version != expected_version:
        _fail(
            f"workspace Cargo version {workspace_version!r} does not equal release "
            f"version {expected_version!r}"
        )

    metadata = _cargo_metadata(root)
    packages, member_by_name, member_by_manifest = _workspace_packages(
        root, metadata, expected_version
    )
    _validate_internal_dependencies(
        packages, expected_version, member_by_name, member_by_manifest
    )

    pyproject_path = root / "pyproject.toml"
    pyproject = pyproject_path.read_text(encoding="utf-8")
    project = _section(pyproject, "project")
    if _quoted(project, "name") != PACKAGE_NAME:
        _fail(f"pyproject package name must be {PACKAGE_NAME}")
    if not re.search(r"(?m)^\s*dynamic\s*=\s*\[[^\]]*\"version\"", project):
        _fail("pyproject must source its version dynamically from Cargo")
    if re.search(r"(?m)^\s*version\s*=", project):
        _fail("pyproject must not add an independent static version")

    build_system = _section(pyproject, "build-system")
    if not re.search(r"(?m)^\s*requires\s*=.*\bmaturin", build_system):
        _fail("pyproject build-system must require maturin")
    maturin = _section(pyproject, "tool.maturin")
    manifest_path = _quoted(maturin, "manifest-path")
    if manifest_path != "crates/gymnasium_py/Cargo.toml":
        _fail(
            "pyproject maturin manifest-path must target crates/gymnasium_py/Cargo.toml"
        )

    print(f"Release version matches workspace manifests: {expected_version}")


def validate_publication(root: Path) -> None:
    """Published crates must resolve without root `[patch]` overrides."""
    manifest = (root / "Cargo.toml").read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*\[patch(?:\.|\])", manifest):
        _fail("publication is disabled while the root manifest has [patch] sections")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--publication", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.publication:
            validate_publication(args.root.resolve())
        validate_release_version(args.root.resolve(), args.version)
    except (OSError, ValueError) as error:
        print(f"release version check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
