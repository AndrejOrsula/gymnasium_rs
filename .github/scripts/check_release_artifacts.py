#!/usr/bin/env python3
"""Validate the release artifact manifest before publication.

This script intentionally uses only the Python standard library.  Release CI
builds one native wheel per executable runner and one source distribution; the
set is checked here again after artifact download so an upload cannot silently
publish a partial or unrelated directory.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import sys
import tarfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

PACKAGE_NAME = "gymnasium_rs"
PYTHON_TAG = "cp310"
EXPECTED_WHEEL_TARGETS = (
    "linux-x86_64",
    "windows-x86_64",
    "macos-x86_64",
    "macos-aarch64",
)
_RECORD_HASH_ALGORITHMS = frozenset(
    {
        "blake2b",
        "blake2s",
        "sha256",
        "sha384",
        "sha3_256",
        "sha3_384",
        "sha3_512",
        "sha512",
    }
)
_RECORD_READ_SIZE = 1024 * 1024


def _fail(message: str) -> None:
    raise ValueError(message)


def _wheel_parts(path: Path, version: str) -> tuple[str, str, str, str, str]:
    if path.suffix != ".whl":
        _fail(f"expected a wheel, got {path.name}")

    parts = path.name[: -len(path.suffix)].split("-")
    if len(parts) != 5:
        _fail(f"wheel filename does not have five PEP 427 fields: {path.name}")
    distribution, wheel_version, python_tag, abi_tag, platform_tag = parts
    if distribution != PACKAGE_NAME:
        _fail(f"wheel distribution must be {PACKAGE_NAME}: {path.name}")
    if wheel_version != version:
        _fail(
            f"wheel version {wheel_version!r} does not equal {version!r}: {path.name}"
        )
    if python_tag != PYTHON_TAG or abi_tag != PYTHON_TAG:
        _fail(f"wheel must target {PYTHON_TAG}-{PYTHON_TAG}: {path.name}")
    return distribution, wheel_version, python_tag, abi_tag, platform_tag


def _target_for_platform(platform_tag: str) -> str:
    if platform_tag == "manylinux_2_28_x86_64":
        return "linux-x86_64"
    if platform_tag == "win_amd64":
        return "windows-x86_64"
    if platform_tag.startswith("macosx_") and platform_tag.endswith("_x86_64"):
        return "macos-x86_64"
    if platform_tag.startswith("macosx_") and platform_tag.endswith("_arm64"):
        return "macos-aarch64"
    _fail(f"unsupported wheel platform tag: {platform_tag}")


def _required_extension(target: str) -> str:
    if target == "windows-x86_64":
        return ".pyd"
    return ".so"


def _metadata_headers(contents: str) -> dict[str, list[str]]:
    headers: dict[str, list[str]] = {}
    for line in contents.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        headers.setdefault(key, []).append(value.strip())
    return headers


def _record_payload_digest(
    archive: zipfile.ZipFile, name: str, algorithm: str
) -> tuple[str, int]:
    try:
        digest = hashlib.new(algorithm)
        size = 0
        with archive.open(name, mode="r") as payload:
            while chunk := payload.read(_RECORD_READ_SIZE):
                digest.update(chunk)
                size += len(chunk)
    except (
        EOFError,
        OSError,
        RuntimeError,
        ValueError,
        zlib.error,
        zipfile.BadZipFile,
    ) as error:
        _fail(f"wheel RECORD payload cannot be read for {name}: {error}")
    encoded = base64.urlsafe_b64encode(digest.digest()).decode("ascii").rstrip("=")
    return encoded, size


def _validate_wheel_records(
    archive: zipfile.ZipFile, names: list[str], record_name: str
) -> None:
    try:
        records = archive.read(record_name).decode("utf-8")
    except (
        EOFError,
        OSError,
        RuntimeError,
        UnicodeDecodeError,
        ValueError,
        zlib.error,
        zipfile.BadZipFile,
    ) as error:
        _fail(f"wheel RECORD is not valid UTF-8: {error}")
    try:
        rows = list(csv.reader(io.StringIO(records), strict=True))
    except csv.Error as error:
        _fail(f"wheel RECORD is not valid CSV: {error}")
    if any(len(row) != 3 for row in rows):
        _fail("wheel RECORD rows must have exactly three fields")

    record_names = [row[0] for row in rows]
    if len(record_names) != len(set(record_names)):
        _fail("wheel RECORD contains duplicate member rows")
    if set(record_names) != set(names):
        _fail("wheel RECORD does not cover exactly the archive members")

    for name, encoded_digest, encoded_size in rows:
        if name == record_name:
            if encoded_digest or encoded_size:
                _fail("wheel RECORD self-row must have empty hash and size")
            continue
        if not encoded_digest or "=" not in encoded_digest:
            _fail(f"wheel RECORD has no supported digest for {name}")
        algorithm, digest = encoded_digest.split("=", 1)
        if algorithm not in _RECORD_HASH_ALGORITHMS:
            _fail(f"wheel RECORD uses an unsupported or weak hash for {name}")
        if (
            not digest
            or "=" in digest
            or any(
                character
                not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                for character in digest
            )
        ):
            _fail(f"wheel RECORD digest is not canonical for {name}")
        if (
            not encoded_size
            or not encoded_size.isascii()
            or not encoded_size.isdecimal()
        ):
            _fail(f"wheel RECORD size is not a nonnegative decimal for {name}")
        expected_digest, actual_size = _record_payload_digest(archive, name, algorithm)
        if actual_size != int(encoded_size):
            _fail(f"wheel RECORD size does not match payload for {name}")
        if digest != expected_digest:
            _fail(f"wheel RECORD digest does not match payload for {name}")


def validate_wheel(path: Path, version: str, expected_target: str | None = None) -> str:
    """Validate one wheel and return its detected release target."""

    distribution, _, python_tag, abi_tag, platform_tag = _wheel_parts(path, version)
    target = _target_for_platform(platform_tag)
    if target not in EXPECTED_WHEEL_TARGETS:
        _fail(f"wheel target is not in the release manifest: {target}")
    if expected_target is not None and target != expected_target:
        _fail(f"{path.name} is {target}, expected {expected_target}")

    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as error:
        _fail(f"cannot read wheel {path}: {error}")

    with archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            _fail(f"wheel contains duplicate member names: {path.name}")
        if any(
            name.startswith(("/", "\\")) or ".." in Path(name).parts or "\\" in name
            for name in names
        ):
            _fail(f"wheel contains an unsafe member path: {path.name}")

        info_dir = f"{distribution}-{version}.dist-info"
        required = {
            f"{distribution}/__init__.py",
            f"{info_dir}/METADATA",
            f"{info_dir}/WHEEL",
            f"{info_dir}/RECORD",
            f"{info_dir}/licenses/LICENSE-APACHE",
            f"{info_dir}/licenses/LICENSE-MIT",
            f"{info_dir}/sboms/gymnasium_py.cyclonedx.json",
        }
        missing = sorted(required.difference(names))
        if missing:
            _fail(f"wheel is missing required members: {', '.join(missing)}")

        extension_members = [
            name
            for name in names
            if name.startswith(f"{distribution}/")
            and name.endswith(_required_extension(target))
        ]
        if len(extension_members) != 1:
            _fail(
                f"wheel must contain exactly one {_required_extension(target)} extension, "
                f"found {extension_members}"
            )

        metadata = archive.read(f"{info_dir}/METADATA").decode("utf-8")
        headers = _metadata_headers(metadata)
        if headers.get("Name") != [PACKAGE_NAME]:
            _fail(f"wheel METADATA Name is not {PACKAGE_NAME}")
        if headers.get("Version") != [version]:
            _fail(f"wheel METADATA Version is not {version}")
        if not any(
            value.startswith(">=3.10") for value in headers.get("Requires-Python", [])
        ):
            _fail("wheel METADATA must require Python >=3.10")
        if not any(
            value.startswith("gymnasium") and ">=1.3.0" in value and "<2.0" in value
            for value in headers.get("Requires-Dist", [])
        ):
            _fail("wheel METADATA must require gymnasium >=1.3.0,<2.0")

        try:
            sbom = json.loads(
                archive.read(f"{info_dir}/sboms/gymnasium_py.cyclonedx.json").decode(
                    "utf-8"
                )
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            _fail(f"wheel SBOM is not valid JSON: {error}")
        metadata = sbom.get("metadata") if isinstance(sbom, dict) else None
        component = metadata.get("component") if isinstance(metadata, dict) else None
        if not isinstance(component, dict):
            _fail("wheel SBOM must contain metadata.component")
        if (
            component.get("name") != "gymnasium_py"
            or component.get("version") != version
        ):
            _fail(
                "wheel SBOM component must identify gymnasium_py at the release version"
            )

        wheel_metadata = archive.read(f"{info_dir}/WHEEL").decode("utf-8")
        wheel_headers = _metadata_headers(wheel_metadata)
        expected_tag = f"{python_tag}-{abi_tag}-{platform_tag}"
        if wheel_headers.get("Tag") != [expected_tag]:
            _fail(f"wheel WHEEL Tag must be exactly {expected_tag}")
        if wheel_headers.get("Root-Is-Purelib") != ["false"]:
            _fail("native wheel must declare Root-Is-Purelib: false")

        _validate_wheel_records(archive, names, f"{info_dir}/RECORD")

    return target


def validate_sdist(path: Path, version: str) -> None:
    expected_name = f"{PACKAGE_NAME}-{version}.tar.gz"
    if path.name != expected_name:
        _fail(f"sdist must be named {expected_name}, got {path.name}")

    try:
        archive = tarfile.open(path, mode="r:gz")
    except (OSError, tarfile.TarError) as error:
        _fail(f"cannot read sdist {path}: {error}")

    root = f"{PACKAGE_NAME}-{version}"
    required = {
        f"{root}/Cargo.toml",
        f"{root}/Cargo.lock",
        f"{root}/pyproject.toml",
        f"{root}/crates/gymnasium_py/python/gymnasium_rs/__init__.py",
    }
    with archive:
        members = archive.getmembers()
        names: set[str] = set()
        for member in members:
            raw_name = member.name
            if not raw_name or "\\" in raw_name:
                _fail(f"sdist contains an unsafe member path: {raw_name!r}")
            path = PurePosixPath(raw_name)
            if path.is_absolute() or ".." in path.parts:
                _fail(f"sdist contains an absolute or traversal path: {raw_name!r}")
            name = "/".join(path.parts)
            if name in names:
                _fail(f"sdist contains duplicate member names: {raw_name!r}")
            names.add(name)
            if not (name == root or name.startswith(f"{root}/")):
                _fail("sdist contains a member outside its versioned root")
            if (
                member.issparse()
                or member.isdev()
                or member.type
                not in {
                    tarfile.REGTYPE,
                    tarfile.AREGTYPE,
                    tarfile.DIRTYPE,
                }
            ):
                _fail(f"sdist contains a non-regular member: {raw_name!r}")
        if any(
            part in {"target", ".git"} for name in names for part in Path(name).parts
        ):
            _fail("sdist contains checkout-only target/.git material")
        missing = sorted(required.difference(names))
        if missing:
            _fail(f"sdist is missing required members: {', '.join(missing)}")


def _files_in(directory: Path) -> list[Path]:
    if not directory.is_dir():
        _fail(f"artifact directory does not exist: {directory}")
    files = sorted(path for path in directory.iterdir() if path.is_file())
    if len(files) != len(list(directory.iterdir())):
        _fail(f"artifact directory contains a subdirectory: {directory}")
    return files


def validate_manifest(directory: Path, version: str) -> None:
    files = _files_in(directory)
    sdist = [path for path in files if path.name.endswith(".tar.gz")]
    wheels = [path for path in files if path.suffix == ".whl"]
    if len(sdist) != 1:
        _fail(f"release manifest needs exactly one sdist, found {len(sdist)}")
    if len(wheels) != len(EXPECTED_WHEEL_TARGETS):
        _fail(
            f"release manifest needs {len(EXPECTED_WHEEL_TARGETS)} wheels, "
            f"found {len(wheels)}"
        )
    if len(files) != 1 + len(EXPECTED_WHEEL_TARGETS):
        _fail(
            f"release manifest contains unexpected files: {[path.name for path in files]}"
        )

    validate_sdist(sdist[0], version)
    detected: list[str] = []
    for wheel in wheels:
        detected.append(validate_wheel(wheel, version))
    if sorted(detected) != sorted(EXPECTED_WHEEL_TARGETS):
        _fail(
            f"release wheel targets are {sorted(detected)}, expected {EXPECTED_WHEEL_TARGETS}"
        )


def _single_wheel(directory: Path) -> Path:
    wheels = [path for path in _files_in(directory) if path.suffix == ".whl"]
    if len(wheels) != 1:
        _fail(
            f"wheel smoke needs exactly one wheel in {directory}, found {len(wheels)}"
        )
    return wheels[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--mode", choices=("all", "wheel", "sdist"), default="all")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--target")
    args = parser.parse_args(argv)

    try:
        if args.mode == "all":
            if args.wheel is not None or args.target is not None:
                _fail("--wheel/--target are only valid with --mode wheel")
            validate_manifest(args.dist, args.version)
            print(f"release artifact manifest passed: {args.dist}")
        elif args.mode == "sdist":
            if args.wheel is not None or args.target is not None:
                _fail("--wheel/--target are not valid with --mode sdist")
            files = _files_in(args.dist)
            if len(files) != 1 or not files[0].name.endswith(".tar.gz"):
                _fail("sdist check needs exactly one .tar.gz artifact")
            validate_sdist(files[0], args.version)
            print(f"sdist artifact passed: {files[0].name}")
        else:
            if args.target not in EXPECTED_WHEEL_TARGETS:
                _fail(f"--target must be one of {EXPECTED_WHEEL_TARGETS}")
            wheel = args.wheel if args.wheel is not None else _single_wheel(args.dist)
            if not wheel.is_file():
                _fail(f"wheel does not exist: {wheel}")
            detected = validate_wheel(wheel, args.version, args.target)
            print(f"wheel artifact passed: {wheel.name} ({detected})")
    except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"release artifact check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
