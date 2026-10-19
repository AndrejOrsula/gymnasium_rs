#!/usr/bin/env python3
"""Semantic tests for release metadata and archive validation helpers."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import verify_pypi_release
from cargo_test_hook import isolated_environment
from check_release_artifacts import (
    EXPECTED_WHEEL_PROFILES,
    _target_for_platform,
    validate_manifest,
    validate_sdist,
    validate_wheel,
)
from check_release_version import (
    WORKSPACE_CRATES,
    validate_publication,
    validate_release_version,
)
from sdist_smoke import run_sdist_smoke
from wheel_smoke import _check_interpreter_profile

VERSION = "0.1.0"
ROOT_NAME = f"gymnasium_rs-{VERSION}"
REQUIRED_SDIST_MEMBERS = (
    f"{ROOT_NAME}/PKG-INFO",
    f"{ROOT_NAME}/Cargo.toml",
    f"{ROOT_NAME}/Cargo.lock",
    f"{ROOT_NAME}/pyproject.toml",
    f"{ROOT_NAME}/crates/gymnasium_py/python/gymnasium_rs/__init__.py",
)
WHEEL_NAME = f"gymnasium_rs-{VERSION}-cp310-cp310-manylinux_2_28_x86_64.whl"
WHEEL_INFO_DIR = f"gymnasium_rs-{VERSION}.dist-info"
WHEEL_RECORD_NAME = f"{WHEEL_INFO_DIR}/RECORD"
SDIST_PKG_INFO = (
    b"Metadata-Version: 2.4\n"
    b"Name: gymnasium_rs\n"
    b"Version: 0.1.0\n"
    b"Description-Content-Type: text/markdown; charset=UTF-8\n"
    b"\n"
    b"# Gymnasium RS\n\nRelease test description.\n"
)


def _regular(name: str, data: bytes = b"payload") -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


def _directory(name: str) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE
    return info, b""


def _write_sdist(
    path: Path,
    *extra: tuple[tarfile.TarInfo, bytes],
    pkg_info: bytes = SDIST_PKG_INFO,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [_directory(ROOT_NAME)]
    entries.extend(
        _regular(name, pkg_info if name.endswith("/PKG-INFO") else b"payload")
        for name in REQUIRED_SDIST_MEMBERS
    )
    entries.extend(extra)
    with tarfile.open(path, mode="w:gz") as archive:
        for info, data in entries:
            archive.addfile(info, io.BytesIO(data) if info.isreg() else None)


def _copy_workspace_metadata(source_root: Path, destination: Path) -> Path:
    root = destination / "repo"
    (root / "crates").mkdir(parents=True)
    shutil.copy2(source_root / "Cargo.toml", root / "Cargo.toml")
    shutil.copy2(source_root / "Cargo.lock", root / "Cargo.lock")
    shutil.copy2(source_root / "pyproject.toml", root / "pyproject.toml")
    for crate_name in WORKSPACE_CRATES:
        crate = root / "crates" / crate_name
        crate.mkdir()
        shutil.copy2(
            source_root / "crates" / crate_name / "Cargo.toml",
            crate / "Cargo.toml",
        )
        source = crate / "src"
        source.mkdir()
        (
            source / ("main.rs" if crate_name == "gymnasium_cli" else "lib.rs")
        ).write_text(
            "",
            encoding="utf-8",
        )
    return root


def _wheel_payloads() -> dict[str, bytes]:
    return _wheel_payloads_for_profile(("cp310", "cp310"), "manylinux_2_28_x86_64")


def _wheel_payloads_for_profile(
    profile: tuple[str, str], platform_tag: str
) -> dict[str, bytes]:
    python_tag, abi_tag = profile
    extension = ".pyd" if platform_tag == "win_amd64" else ".so"
    return {
        "gymnasium_rs/__init__.py": b"__version__ = '0.1.0'\n",
        f"gymnasium_rs/_gymnasium_rs{extension}": b"native extension\n",
        "gymnasium_rs/empty.dat": b"",
        f"{WHEEL_INFO_DIR}/METADATA": (
            b"Metadata-Version: 2.1\n"
            b"Name: gymnasium_rs\n"
            b"Version: 0.1.0\n"
            b"Requires-Python: >=3.10\n"
            b"Requires-Dist: gymnasium>=1.3.0,<2.0\n"
            b"Description-Content-Type: text/markdown; charset=UTF-8\n"
            b"\n"
            b"# Gymnasium RS\n\nRelease test description.\n"
        ),
        f"{WHEEL_INFO_DIR}/WHEEL": (
            (
                "Wheel-Version: 1.0\n"
                "Generator: release-script-test\n"
                "Root-Is-Purelib: false\n"
                f"Tag: {python_tag}-{abi_tag}-{platform_tag}\n"
            ).encode("utf-8")
        ),
        f"{WHEEL_INFO_DIR}/licenses/LICENSE-APACHE": b"Apache\n",
        f"{WHEEL_INFO_DIR}/licenses/LICENSE-MIT": b"MIT\n",
        f"{WHEEL_INFO_DIR}/sboms/gymnasium_py.cyclonedx.json": json.dumps(
            {"metadata": {"component": {"name": "gymnasium_py", "version": VERSION}}}
        ).encode("utf-8"),
    }


def _wheel_record_rows(
    payloads: dict[str, bytes], algorithms: dict[str, str] | None = None
) -> list[list[str]]:
    algorithms = algorithms or {}
    rows = []
    for name, data in payloads.items():
        algorithm = algorithms.get(name, "sha256")
        digest = hashlib.new(algorithm, data).digest()
        encoded = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
        rows.append([name, f"{algorithm}={encoded}", str(len(data))])
    rows.append([WHEEL_RECORD_NAME, "", ""])
    return rows


def _csv_bytes(rows: list[list[str]]) -> bytes:
    contents = io.StringIO(newline="")
    csv.writer(contents, lineterminator="\n").writerows(rows)
    return contents.getvalue().encode("utf-8")


def _write_wheel(
    path: Path,
    *,
    profile: tuple[str, str] = ("cp310", "cp310"),
    platform_tag: str = "manylinux_2_28_x86_64",
    record_rows: list[list[str]] | None = None,
    record_bytes: bytes | None = None,
    algorithms: dict[str, str] | None = None,
    metadata: bytes | None = None,
) -> None:
    payloads = _wheel_payloads_for_profile(profile, platform_tag)
    if metadata is not None:
        payloads[f"{WHEEL_INFO_DIR}/METADATA"] = metadata
    if record_bytes is None:
        rows = (
            _wheel_record_rows(payloads, algorithms)
            if record_rows is None
            else record_rows
        )
        record_bytes = _csv_bytes(rows)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in payloads.items():
            archive.writestr(name, data)
        archive.writestr(WHEEL_RECORD_NAME, record_bytes)


def _pypi_payload(artifacts: dict[str, bytes]) -> dict[str, object]:
    return {
        "info": {"version": VERSION},
        "releases": {
            VERSION: [
                {
                    "filename": name,
                    "digests": {"sha256": hashlib.sha256(data).hexdigest()},
                }
                for name, data in artifacts.items()
            ]
        },
    }


class ReleaseScriptTests(unittest.TestCase):
    def test_wheel_accepts_cp311_stable_abi_profile(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / (
                f"gymnasium_rs-{VERSION}-cp311-abi3-manylinux_2_28_x86_64.whl"
            )
            _write_wheel(path, profile=("cp311", "abi3"))
            self.assertEqual(
                validate_wheel(path, VERSION, "linux-x86_64", "cp311", "abi3"),
                "linux-x86_64",
            )

    def test_wheel_rejects_unsupported_profile_and_embedded_tag_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            root = Path(temp)
            unsupported = root / (
                f"gymnasium_rs-{VERSION}-cp312-abi3-manylinux_2_28_x86_64.whl"
            )
            _write_wheel(unsupported, profile=("cp311", "abi3"))
            with self.assertRaisesRegex(ValueError, "profile"):
                validate_wheel(unsupported, VERSION)

            mismatch = root / (
                f"gymnasium_rs-{VERSION}-cp311-abi3-manylinux_2_28_x86_64.whl"
            )
            _write_wheel(mismatch, profile=("cp310", "cp310"))
            with self.assertRaisesRegex(ValueError, "WHEEL Tag"):
                validate_wheel(mismatch, VERSION)

    def test_wheel_requires_markdown_description_header_and_body(self) -> None:
        valid = _wheel_payloads()[f"{WHEEL_INFO_DIR}/METADATA"]
        cases = {
            "missing header with body spoof": (
                valid.replace(
                    b"Description-Content-Type: text/markdown; charset=UTF-8\n", b""
                ).replace(
                    b"# Gymnasium RS",
                    b"Description-Content-Type: text/markdown\n# Gymnasium RS",
                ),
                "Description-Content-Type",
            ),
            "non-markdown": (
                valid.replace(b"text/markdown", b"text/plain"),
                "text/markdown",
            ),
            "empty body": (
                valid.split(b"\n\n", 1)[0] + b"\n\n  \n",
                "description body is empty",
            ),
        }
        for case, (metadata, error) in cases.items():
            with (
                self.subTest(case=case),
                tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp,
            ):
                path = Path(temp) / WHEEL_NAME
                _write_wheel(path, metadata=metadata)
                with self.assertRaisesRegex(ValueError, error):
                    validate_wheel(path, VERSION)

    def test_wheel_smoke_checks_profile_interpreter_compatibility(self) -> None:
        with patch("wheel_smoke.sys.version_info", (3, 11, 0)):
            _check_interpreter_profile("cp311", "abi3")
            with self.assertRaisesRegex(ValueError, "requires CPython 3.10"):
                _check_interpreter_profile("cp310", "cp310")
        with patch("wheel_smoke.sys.version_info", (3, 10, 0)):
            with self.assertRaisesRegex(ValueError, "3.11 or newer"):
                _check_interpreter_profile("cp311", "abi3")
        with self.assertRaisesRegex(ValueError, "wheel profile"):
            _check_interpreter_profile("cp312", "abi3")

    def test_wheel_smoke_rejects_free_threaded_cpython_abi3_build(self) -> None:
        with (
            patch("wheel_smoke.sys.version_info", (3, 13, 0)),
            patch("wheel_smoke.sysconfig.get_config_var", return_value=1) as config_var,
            patch(
                "wheel_smoke.sys._is_gil_enabled", return_value=True, create=True
            ) as gil_enabled,
        ):
            self.assertTrue(gil_enabled())
            with self.assertRaisesRegex(ValueError, "free-threaded CPython"):
                _check_interpreter_profile("cp311", "abi3")
        config_var.assert_called_once_with("Py_GIL_DISABLED")

        with (
            patch("wheel_smoke.sys.version_info", (3, 13, 0)),
            patch("wheel_smoke.sysconfig.get_config_var", return_value=0),
        ):
            _check_interpreter_profile("cp311", "abi3")

    def test_release_manifest_requires_every_platform_profile_pair(self) -> None:
        platform_tags = {
            "linux-x86_64": "manylinux_2_28_x86_64",
            "windows-x86_64": "win_amd64",
            "macos-x86_64": "macosx_10_12_x86_64",
            "macos-aarch64": "macosx_11_0_arm64",
        }
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            root = Path(temp)
            _write_sdist(root / f"{ROOT_NAME}.tar.gz")
            for target, platform_tag in platform_tags.items():
                for profile in EXPECTED_WHEEL_PROFILES:
                    python_tag, abi_tag = profile
                    filename = (
                        f"gymnasium_rs-{VERSION}-{python_tag}-{abi_tag}-"
                        f"{platform_tag}.whl"
                    )
                    _write_wheel(
                        root / filename, profile=profile, platform_tag=platform_tag
                    )
            validate_manifest(root, VERSION)

    def test_release_manifest_rejects_missing_and_duplicate_profiles(self) -> None:
        platform_tags = {
            "linux-x86_64": "manylinux_2_28_x86_64",
            "windows-x86_64": "win_amd64",
            "macos-x86_64": "macosx_10_12_x86_64",
            "macos-aarch64": "macosx_11_0_arm64",
        }
        for duplicate in (False, True):
            with (
                self.subTest(duplicate=duplicate),
                tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp,
            ):
                root = Path(temp)
                _write_sdist(root / f"{ROOT_NAME}.tar.gz")
                for target, platform_tag in platform_tags.items():
                    profiles = (
                        EXPECTED_WHEEL_PROFILES if duplicate else (("cp310", "cp310"),)
                    )
                    for profile in profiles:
                        wheel_profile = profile
                        wheel_platform_tag = platform_tag
                        if (
                            duplicate
                            and target == "macos-x86_64"
                            and profile == ("cp311", "abi3")
                        ):
                            wheel_profile = ("cp310", "cp310")
                            wheel_platform_tag = "macosx_14_0_x86_64"
                        python_tag, abi_tag = wheel_profile
                        filename = (
                            f"gymnasium_rs-{VERSION}-{python_tag}-{abi_tag}-"
                            f"{wheel_platform_tag}.whl"
                        )
                        _write_wheel(
                            root / filename,
                            profile=wheel_profile,
                            platform_tag=wheel_platform_tag,
                        )
                expected_error = (
                    "incomplete or duplicated" if duplicate else "needs 8 wheels"
                )
                with self.assertRaisesRegex(ValueError, expected_error):
                    validate_manifest(root, VERSION)

    def test_release_manifest_rejects_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            root = Path(temp)
            _write_sdist(root / f"{ROOT_NAME}.tar.gz")
            (root / "nested").mkdir()
            (root / "nested" / WHEEL_NAME).write_bytes(b"nested wheel")
            with self.assertRaisesRegex(ValueError, "contains a subdirectory"):
                validate_manifest(root, VERSION)

    def test_pypi_verification_matches_flat_release_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            root = Path(temp)
            artifacts = {
                WHEEL_NAME: b"wheel bytes",
                f"{ROOT_NAME}.tar.gz": b"sdist bytes",
            }
            for name, data in artifacts.items():
                (root / name).write_bytes(data)
            with patch.object(
                verify_pypi_release,
                "_fetch",
                return_value=_pypi_payload(artifacts),
            ) as fetch:
                self.assertEqual(
                    verify_pypi_release.main(
                        ["--dist", str(root), "--version", VERSION, "--attempts", "1"]
                    ),
                    0,
                )
            fetch.assert_called_once_with(VERSION)

    def test_pypi_verification_rejects_nested_entries_before_fetching(self) -> None:
        artifacts = {
            WHEEL_NAME: b"wheel bytes",
            f"{ROOT_NAME}.tar.gz": b"sdist bytes",
        }
        # PyPI lists exactly the top-level artifacts, so only the nested entry
        # distinguishes these directories from a verified release.
        for nested_directory, nested_file in (
            ("nested", "unexpected.txt"),
            ("nested", WHEEL_NAME),
            ("extra.whl", "unexpected.txt"),
            ("empty", None),
        ):
            with (
                self.subTest(directory=nested_directory, file=nested_file),
                tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp,
            ):
                root = Path(temp)
                for name, data in artifacts.items():
                    (root / name).write_bytes(data)
                (root / nested_directory).mkdir()
                if nested_file is not None:
                    (root / nested_directory / nested_file).write_bytes(b"nested")
                with (
                    patch.object(
                        verify_pypi_release,
                        "_fetch",
                        return_value=_pypi_payload(artifacts),
                    ) as fetch,
                    self.assertRaisesRegex(ValueError, "non-file entry"),
                ):
                    verify_pypi_release.main(
                        ["--dist", str(root), "--version", VERSION, "--attempts", "1"]
                    )
                fetch.assert_not_called()

    def test_publication_rejects_workspace_patches(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "Cargo.toml"
            manifest.write_text("[workspace]\nmembers = []\n", encoding="utf-8")
            validate_publication(root)
            manifest.write_text(
                "[workspace]\nmembers = []\n[patch.crates-io]\n"
                'serde = { path = "../serde" }\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "publication is disabled"):
                validate_publication(root)

    def test_cargo_hook_removes_only_repository_local_git_environment(self) -> None:
        original = {
            "GIT_DIR": "/parent/repo/.git",
            "GIT_WORK_TREE": "/parent/repo",
            "GIT_INDEX_FILE": "/parent/repo/index",
            "CARGO_TARGET_DIR": "/isolated/target",
            "GIT_SSH_COMMAND": "ssh",
        }
        self.assertEqual(
            isolated_environment(original),
            {"CARGO_TARGET_DIR": "/isolated/target", "GIT_SSH_COMMAND": "ssh"},
        )
        self.assertIn("GIT_DIR", original)

    def test_wait_for_crate_stops_on_metadata_failure(self) -> None:
        script = Path(__file__).with_name("wait-for-crate.sh").resolve()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cargo = root / "cargo"
            cargo.write_text(
                '#!/bin/sh\nif [ "$1" = metadata ]; then exit 9; fi\n'
                "echo unexpected-registry-call >&2\nexit 0\n",
                encoding="utf-8",
            )
            jq = root / "jq"
            jq.write_text("#!/bin/sh\ncat >/dev/null\nexit 0\n", encoding="utf-8")
            cargo.chmod(0o755)
            jq.chmod(0o755)
            result = subprocess.run(
                ["bash", str(script), "gymnasium", "1", "0"],
                env={**os.environ, "PATH": f"{root}:{os.environ['PATH']}"},
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
            self.assertNotIn("unexpected-registry-call", result.stderr)
            self.assertNotIn("visible", result.stdout)

    def test_linux_wheel_platform_is_exactly_manylinux_2_28_x86_64(self) -> None:
        self.assertEqual(
            _target_for_platform("manylinux_2_28_x86_64"),
            "linux-x86_64",
        )
        for platform_tag in (
            "manylinux_2_17_x86_64",
            "manylinux_2_35_x86_64",
            "manylinux2014_x86_64",
            "musllinux_1_2_x86_64",
        ):
            with self.subTest(platform_tag=platform_tag):
                with self.assertRaises(ValueError):
                    _target_for_platform(platform_tag)

    def test_macos_wheel_platform_requires_full_ascii_version_and_arch(self) -> None:
        for platform_tag, target in (
            ("macosx_10_12_x86_64", "macos-x86_64"),
            ("macosx_11_0_arm64", "macos-aarch64"),
            ("macosx_14_0_x86_64", "macos-x86_64"),
            ("macosx_14_0_arm64", "macos-aarch64"),
        ):
            with self.subTest(platform_tag=platform_tag):
                self.assertEqual(_target_for_platform(platform_tag), target)

        for platform_tag in (
            "macosx_bad_x86_64",
            "macosx_13_x86_64",
            "macosx_13_0_extra_x86_64",
            "macosx_١٣_0_x86_64",
            "macosx_13_0_",
        ):
            with self.subTest(platform_tag=platform_tag):
                with self.assertRaises(ValueError):
                    _target_for_platform(platform_tag)

    def test_wheel_record_accepts_strong_hashes_and_empty_payload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / WHEEL_NAME
            payloads = _wheel_payloads()
            algorithms = {
                "gymnasium_rs/__init__.py": "sha3_256",
                "gymnasium_rs/_gymnasium_rs.so": "sha512",
                "gymnasium_rs/empty.dat": "blake2s",
                f"{WHEEL_INFO_DIR}/METADATA": "sha384",
                f"{WHEEL_INFO_DIR}/WHEEL": "blake2b",
            }
            _write_wheel(path, algorithms=algorithms)
            self.assertEqual(
                validate_wheel(path, VERSION, "linux-x86_64"), "linux-x86_64"
            )

    def test_wheel_record_rejects_duplicate_missing_and_extra_rows(self) -> None:
        payloads = _wheel_payloads()
        valid_rows = _wheel_record_rows(payloads)
        cases = {
            "duplicate": valid_rows + [valid_rows[0][:]],
            "missing": valid_rows[1:],
            "extra": valid_rows + [["gymnasium_rs/ghost", "sha256=AAAA", "0"]],
        }
        for case, rows in cases.items():
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp:
                    path = Path(temp) / WHEEL_NAME
                    _write_wheel(path, record_rows=rows)
                    with self.assertRaisesRegex(ValueError, "RECORD"):
                        validate_wheel(path, VERSION, "linux-x86_64")

    def test_wheel_record_rejects_malformed_rows_encoding_and_hashes(self) -> None:
        payloads = _wheel_payloads()
        valid_rows = _wheel_record_rows(payloads)
        malformed = {
            "short-row": _csv_bytes([valid_rows[0][:2]] + valid_rows[1:]),
            "long-row": _csv_bytes([valid_rows[0] + ["extra"]] + valid_rows[1:]),
            "weak-algorithm": _csv_bytes(
                [[valid_rows[0][0], "sha1=AAAA", valid_rows[0][2]]] + valid_rows[1:]
            ),
            "padded-digest": _csv_bytes(
                [
                    [
                        valid_rows[0][0],
                        f"sha256={valid_rows[0][1].split('=', 1)[1]}=",
                        valid_rows[0][2],
                    ]
                ]
                + valid_rows[1:]
            ),
            "negative-size": _csv_bytes(
                [[valid_rows[0][0], valid_rows[0][1], "-1"]] + valid_rows[1:]
            ),
            "signed-size": _csv_bytes(
                [[valid_rows[0][0], valid_rows[0][1], "+1"]] + valid_rows[1:]
            ),
            "nondigit-size": _csv_bytes(
                [[valid_rows[0][0], valid_rows[0][1], "1.0"]] + valid_rows[1:]
            ),
            "empty-hash": _csv_bytes(
                [[valid_rows[0][0], "", valid_rows[0][2]]] + valid_rows[1:]
            ),
            "malformed-quote": b'"unterminated\n' + _csv_bytes(valid_rows),
            "invalid-encoding": b"\xff\n",
        }
        for case, record_bytes in malformed.items():
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp:
                    path = Path(temp) / WHEEL_NAME
                    _write_wheel(path, record_bytes=record_bytes)
                    with self.assertRaises(ValueError):
                        validate_wheel(path, VERSION, "linux-x86_64")

    def test_wheel_record_rejects_wrong_digest_and_size(self) -> None:
        payloads = _wheel_payloads()
        for field in ("digest", "size"):
            with self.subTest(field=field):
                rows = _wheel_record_rows(payloads)
                if field == "digest":
                    wrong = (
                        base64.urlsafe_b64encode(b"\x00" * 32)
                        .decode("ascii")
                        .rstrip("=")
                    )
                    rows[0][1] = f"sha256={wrong}"
                else:
                    rows[0][2] = str(len(payloads[rows[0][0]]) + 1)
                with tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp:
                    path = Path(temp) / WHEEL_NAME
                    _write_wheel(path, record_rows=rows)
                    with self.assertRaisesRegex(ValueError, "RECORD"):
                        validate_wheel(path, VERSION, "linux-x86_64")

    def test_wheel_record_requires_empty_self_record_fields(self) -> None:
        rows = _wheel_record_rows(_wheel_payloads())
        rows[-1] = [WHEEL_RECORD_NAME, "sha256=AAAA", "0"]
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / WHEEL_NAME
            _write_wheel(path, record_rows=rows)
            with self.assertRaisesRegex(ValueError, "RECORD"):
                validate_wheel(path, VERSION, "linux-x86_64")

    def test_valid_sdist_passes_without_extraction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / f"{ROOT_NAME}.tar.gz"
            _write_sdist(path)
            validate_sdist(path, VERSION)

    def test_sdist_requires_markdown_description_header_and_body(self) -> None:
        cases = {
            "missing header with body spoof": (
                SDIST_PKG_INFO.replace(
                    b"Description-Content-Type: text/markdown; charset=UTF-8\n", b""
                ).replace(
                    b"# Gymnasium RS",
                    b"Description-Content-Type: text/markdown\n# Gymnasium RS",
                ),
                "Description-Content-Type",
            ),
            "non-markdown": (
                SDIST_PKG_INFO.replace(b"text/markdown", b"text/html"),
                "text/markdown",
            ),
            "empty body": (
                SDIST_PKG_INFO.split(b"\n\n", 1)[0] + b"\n\n  \n",
                "description body is empty",
            ),
        }
        for case, (pkg_info, error) in cases.items():
            with (
                self.subTest(case=case),
                tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp,
            ):
                path = Path(temp) / f"{ROOT_NAME}.tar.gz"
                _write_sdist(path, pkg_info=pkg_info)
                with self.assertRaisesRegex(ValueError, error):
                    validate_sdist(path, VERSION)

    def test_sdist_rejects_unapproved_source_paths(self) -> None:
        for name in (
            f"{ROOT_NAME}/deny.toml",
            f"{ROOT_NAME}/.github/workflows/python.yml",
            f"{ROOT_NAME}/web/site/index.html",
            f"{ROOT_NAME}/crates/gymnasium/tests/release_config/ci_gates.rs",
        ):
            with (
                self.subTest(name=name),
                tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp,
            ):
                path = Path(temp) / f"{ROOT_NAME}.tar.gz"
                _write_sdist(path, _regular(name))
                with self.assertRaisesRegex(ValueError, "unapproved source path"):
                    validate_sdist(path, VERSION)

    def test_sdist_rejects_private_route_identifiers_in_allowed_source(self) -> None:
        path_name = f"{ROOT_NAME}/crates/gymnasium_core/src/lib.rs"
        for identifier in (b"PYO3_BINDGEN_CHECKOUT_TOKEN",):
            with (
                self.subTest(identifier=identifier),
                tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp,
            ):
                path = Path(temp) / f"{ROOT_NAME}.tar.gz"
                _write_sdist(path, _regular(path_name, b"source " + identifier))
                with self.assertRaisesRegex(
                    ValueError, "private repository or credential identifier"
                ):
                    validate_sdist(path, VERSION)

    def test_sdist_allows_unrelated_private_word_in_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / f"{ROOT_NAME}.tar.gz"
            _write_sdist(
                path,
                _regular(
                    f"{ROOT_NAME}/crates/gymnasium_core/src/lib.rs",
                    b"fn _private_copy() {} // private helper\n",
                ),
            )
            validate_sdist(path, VERSION)

    def test_sdist_rejects_absolute_and_traversal_paths(self) -> None:
        malicious = (
            _regular("/absolute"),
            _regular(f"{ROOT_NAME}/../escape"),
            _regular(f"{ROOT_NAME}/nested/../../escape"),
        )
        for entry in malicious:
            with self.subTest(name=entry[0].name):
                with tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp:
                    path = Path(temp) / f"{ROOT_NAME}.tar.gz"
                    _write_sdist(path, entry)
                    with self.assertRaises(ValueError):
                        validate_sdist(path, VERSION)

    def test_sdist_rejects_duplicate_and_special_members(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            duplicate = Path(temp) / f"{ROOT_NAME}.tar.gz"
            duplicate_entry = _regular(f"{ROOT_NAME}/duplicate")
            _write_sdist(duplicate, duplicate_entry, _regular(duplicate_entry[0].name))
            with self.assertRaises(ValueError):
                validate_sdist(duplicate, VERSION)

        for member_type in (
            tarfile.SYMTYPE,
            tarfile.LNKTYPE,
            tarfile.FIFOTYPE,
            tarfile.CHRTYPE,
            tarfile.BLKTYPE,
            tarfile.GNUTYPE_SPARSE,
        ):
            with self.subTest(member_type=member_type):
                with tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_release_test_"
                ) as temp:
                    path = Path(temp) / f"{ROOT_NAME}.tar.gz"
                    info = tarfile.TarInfo(f"{ROOT_NAME}/special")
                    info.type = member_type
                    info.linkname = f"{ROOT_NAME}/Cargo.toml"
                    _write_sdist(path, (info, b""))
                    with self.assertRaises(ValueError):
                        validate_sdist(path, VERSION)

    def test_sdist_rejects_pax_sparse_regular_member(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / f"{ROOT_NAME}.tar.gz"
            sparse, _ = _regular(f"{ROOT_NAME}/sparse", b"x")
            sparse.pax_headers = {
                "GNU.sparse.map": "0,1",
                "GNU.sparse.size": "1",
            }
            _write_sdist(path, (sparse, b"x"))
            with self.assertRaises(ValueError):
                validate_sdist(path, VERSION)

    def test_sdist_smoke_rejects_unsafe_archive_before_build(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / f"{ROOT_NAME}.tar.gz"
            link = tarfile.TarInfo(f"{ROOT_NAME}/link")
            link.type = tarfile.SYMTYPE
            link.linkname = f"{ROOT_NAME}/Cargo.toml"
            _write_sdist(path, (link, b""))
            with patch(
                "sdist_smoke._run", side_effect=AssertionError("build ran")
            ) as run:
                with self.assertRaises(ValueError):
                    run_sdist_smoke(path, VERSION)
            run.assert_not_called()

    def test_sdist_smoke_build_failure_reaches_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / f"{ROOT_NAME}.tar.gz"
            _write_sdist(path)
            failure = subprocess.CalledProcessError(
                17,
                ["python", "-m", "maturin", "build", "--locked"],
            )
            with patch("sdist_smoke._run", side_effect=[None, failure]) as run:
                with self.assertRaises(subprocess.CalledProcessError) as raised:
                    run_sdist_smoke(path, VERSION)
            self.assertEqual(raised.exception.returncode, 17)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args_list[0].args[0][:2], ["cargo", "check"])
            self.assertEqual(
                run.call_args_list[1].args[0][1:4], ["-m", "maturin", "build"]
            )

    def test_sdist_dataset_check_failure_stops_before_wheel(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_release_test_") as temp:
            path = Path(temp) / f"{ROOT_NAME}.tar.gz"
            _write_sdist(path)
            failure = subprocess.CalledProcessError(23, ["cargo", "check"])
            with patch("sdist_smoke._run", side_effect=[failure]) as run:
                with self.assertRaises(subprocess.CalledProcessError) as raised:
                    run_sdist_smoke(path, VERSION)
            self.assertEqual(raised.exception.returncode, 23)
            self.assertEqual(run.call_count, 1)
            check = run.call_args_list[0]
            self.assertEqual(
                check.args[0],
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
            )
            self.assertEqual(check.kwargs["cwd"].name, ROOT_NAME)
            self.assertNotIn(
                "maturin", " ".join(str(call.args[0]) for call in run.call_args_list)
            )

    def test_release_version_matches_current_workspace(self) -> None:
        root = Path(__file__).resolve().parents[2]
        validate_release_version(root, VERSION)
        with self.assertRaises(ValueError):
            validate_release_version(root, "9.9.9")

    def test_release_version_rejects_independent_crate_version(self) -> None:
        source_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="gymnasium_rs_version_test_") as temp:
            root = _copy_workspace_metadata(source_root, Path(temp))
            manifest = root / "crates" / "gymnasium_py" / "Cargo.toml"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    "\nversion.workspace = true", '\nversion = "9.9.9"', 1
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                validate_release_version(root, VERSION)

    def test_release_version_rejects_internal_dependency_drift_in_all_tables(
        self,
    ) -> None:
        source_root = Path(__file__).resolve().parents[2]

        def normal(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8").replace(
                "gymnasium_core = { workspace = true, default-features = false }",
                'gymnasium_core = { path = "../gymnasium_core", version = "9.9.9" }',
                1,
            )

        def build(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium_core" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8") + (
                '\n[build-dependencies]\ngymnasium_sys = { path = "../gymnasium_sys", version = "9.9.9" }\n'
            )

        def dev(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium_core" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8") + (
                '\n[dev-dependencies.gymnasium_envs]\npath = "../gymnasium_envs"\nversion = "9.9.9"\n'
            )

        def target(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium_core" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8") + (
                "\n[ target . 'cfg(unix)' . dependencies . 'gymnasium' ] # spaced target table\npath = \"../gymnasium\"\nversion = \"9.9.9\"\n"
            )

        def quoted_spaced_dotted(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return (
                manifest,
                manifest.read_text(encoding="utf-8").replace(
                    "gymnasium_core = { workspace = true, default-features = false }",
                    "",
                    1,
                )
                + "\n[ dependencies . 'gymnasium_core' ]\npath = '../gymnasium_core'\nversion = '9.9.9'\n",
            )

        def alias_package_and_dotted_workspace(root: Path) -> tuple[Path, str]:
            root_manifest = root / "Cargo.toml"
            root_manifest.write_text(
                root_manifest.read_text(encoding="utf-8")
                + '\n[workspace.dependencies.core_alias]\npackage = "gymnasium_core"\npath = "crates/gymnasium_core"\nversion = "9.9.9"\n',
                encoding="utf-8",
            )
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8").replace(
                "gymnasium_core = { workspace = true, default-features = false }",
                "core_alias.workspace = true",
                1,
            ).replace("gymnasium_core/", "core_alias/")

        def path_removed_registry(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8").replace(
                "gymnasium_core = { workspace = true, default-features = false }",
                'gymnasium_core = { version = "0.1.0", default-features = false }',
                1,
            )

        fixtures = (
            ("normal", normal),
            ("build", build),
            ("dev", dev),
            ("target", target),
            ("quoted-spaced-dotted", quoted_spaced_dotted),
            ("alias-package-and-dotted-workspace", alias_package_and_dotted_workspace),
            ("path-removed-registry", path_removed_registry),
        )
        for table, fixture in fixtures:
            with self.subTest(table=table):
                with tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_dependency_version_test_"
                ) as temp:
                    root = _copy_workspace_metadata(source_root, Path(temp))
                    manifest, contents = fixture(root)
                    manifest.write_text(contents, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        validate_release_version(root, VERSION)

    def test_release_version_rejects_internal_dependency_aliases(self) -> None:
        source_root = Path(__file__).resolve().parents[2]

        def add_external_package(root: Path) -> None:
            package = root.parent / "evil_core"
            (package / "src").mkdir(parents=True)
            (package / "Cargo.toml").write_text(
                '[package]\nname = "evil_core"\nversion = "0.1.0"\nedition = "2021"\n',
                encoding="utf-8",
            )
            (package / "src" / "lib.rs").write_text("", encoding="utf-8")

        def direct_internal_key_external_package(root: Path) -> tuple[Path, str]:
            add_external_package(root)
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8").replace(
                "gymnasium_core = { workspace = true, default-features = false }",
                'gymnasium_core = { package = "evil_core", path = "../../../evil_core", version = "0.1.0", default-features = false }',
                1,
            )

        def direct_external_key_internal_package(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8").replace(
                "gymnasium_core = { workspace = true, default-features = false }",
                'evil_core = { package = "gymnasium_core", path = "../gymnasium_core", version = "0.1.0", default-features = false }',
                1,
            ).replace("gymnasium_core/", "evil_core/")

        def target_external_key_internal_package(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium_core" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8") + (
                "\n[target.'cfg(unix)'.dependencies.evil_gymnasium]\n"
                'package = "gymnasium"\npath = "../gymnasium"\nversion = "0.1.0"\n'
            )

        def build_external_key_internal_package(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium_core" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8") + (
                "\n[build-dependencies.evil_sys]\n"
                'package = "gymnasium_sys"\npath = "../gymnasium_sys"\nversion = "0.1.0"\n'
            )

        def dev_external_key_internal_package(root: Path) -> tuple[Path, str]:
            manifest = root / "crates" / "gymnasium_core" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8") + (
                "\n[dev-dependencies.evil_envs]\n"
                'package = "gymnasium_envs"\npath = "../gymnasium_envs"\nversion = "0.1.0"\n'
            )

        def workspace_internal_key_external_package(root: Path) -> tuple[Path, str]:
            add_external_package(root)
            root_manifest = root / "Cargo.toml"
            root_manifest.write_text(
                root_manifest.read_text(encoding="utf-8").replace(
                    'gymnasium_core = { path = "crates/gymnasium_core", version = "0.1.0", default-features = false }',
                    'gymnasium_core = { package = "evil_core", path = "../evil_core", version = "0.1.0", default-features = false }',
                    1,
                ),
                encoding="utf-8",
            )
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8").replace(
                "gymnasium_core = { workspace = true, default-features = false }",
                "gymnasium_core.workspace = true",
                1,
            )

        def workspace_external_key_internal_package(root: Path) -> tuple[Path, str]:
            root_manifest = root / "Cargo.toml"
            root_manifest.write_text(
                root_manifest.read_text(encoding="utf-8")
                + "\n[workspace.dependencies.evil_core]\n"
                'package = "gymnasium_core"\npath = "crates/gymnasium_core"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
            manifest = root / "crates" / "gymnasium" / "Cargo.toml"
            return manifest, manifest.read_text(encoding="utf-8").replace(
                "gymnasium_core = { workspace = true, default-features = false }",
                "evil_core.workspace = true",
                1,
            ).replace("gymnasium_core/", "evil_core/")

        fixtures = (
            (
                "direct-internal-key-external-package",
                direct_internal_key_external_package,
            ),
            (
                "direct-external-key-internal-package",
                direct_external_key_internal_package,
            ),
            (
                "target-external-key-internal-package",
                target_external_key_internal_package,
            ),
            (
                "build-external-key-internal-package",
                build_external_key_internal_package,
            ),
            ("dev-external-key-internal-package", dev_external_key_internal_package),
            (
                "workspace-internal-key-external-package",
                workspace_internal_key_external_package,
            ),
            (
                "workspace-external-key-internal-package",
                workspace_external_key_internal_package,
            ),
        )
        for alias, fixture in fixtures:
            with self.subTest(alias=alias):
                with tempfile.TemporaryDirectory(
                    prefix="gymnasium_rs_dependency_alias_test_"
                ) as temp:
                    root = _copy_workspace_metadata(source_root, Path(temp))
                    manifest, contents = fixture(root)
                    manifest.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "dependency key"):
                        validate_release_version(root, VERSION)


if __name__ == "__main__":
    unittest.main()
