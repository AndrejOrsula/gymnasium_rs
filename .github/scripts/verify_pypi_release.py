#!/usr/bin/env python3
"""Verify that PyPI exposes exactly the downloaded release artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PYPI_JSON = "https://pypi.org/pypi/gymnasium_rs/{version}/json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_files(directory: Path) -> dict[str, str]:
    # The release directory is flat, as check_release_artifacts.py requires; a
    # nested entry is unexpected content that PyPI's file list cannot reveal.
    entries = list(directory.iterdir())
    non_files = sorted(path.name for path in entries if not path.is_file())
    if non_files:
        raise ValueError(f"unexpected non-file entry in {directory}: {non_files}")
    paths = {path.name: path for path in entries}
    files = set(paths)
    if not files:
        raise ValueError(f"no downloaded artifacts in {directory}")
    if any(not (name.endswith(".whl") or name.endswith(".tar.gz")) for name in files):
        raise ValueError(f"unexpected non-release file in {directory}: {sorted(files)}")
    return {name: _sha256(path) for name, path in paths.items()}


def _fetch(version: str) -> dict[str, object]:
    request = urllib.request.Request(
        PYPI_JSON.format(version=version),
        headers={
            "Accept": "application/json",
            "User-Agent": "gymnasium_rs-release-check",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError("PyPI returned a non-object JSON response")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--delay-seconds", type=float, default=10.0)
    args = parser.parse_args(argv)
    if args.attempts < 1 or args.delay_seconds < 0:
        parser.error(
            "--attempts must be positive and --delay-seconds must be non-negative"
        )

    expected_digests = _expected_files(args.dist)
    expected_files = set(expected_digests)
    url = PYPI_JSON.format(version=args.version)
    last_error: Exception | None = None
    for attempt in range(1, args.attempts + 1):
        try:
            payload = _fetch(args.version)
            info = payload.get("info")
            releases = payload.get("releases")
            if not isinstance(info, dict) or info.get("version") != args.version:
                raise ValueError(f"PyPI version mismatch at {url}")
            if not isinstance(releases, dict) or args.version not in releases:
                raise ValueError(f"PyPI release is missing at {url}")
            records = releases[args.version]
            if not isinstance(records, list):
                raise ValueError("PyPI release file list is malformed")
            actual_digests = {
                record.get("filename"): record.get("digests", {}).get("sha256")
                for record in records
                if isinstance(record, dict)
                and isinstance(record.get("filename"), str)
                and isinstance(record.get("digests"), dict)
                and isinstance(record.get("digests", {}).get("sha256"), str)
            }
            actual_files = set(actual_digests)
            if len(actual_digests) != len(records):
                raise ValueError(
                    "PyPI release contains duplicate or incomplete file records"
                )
            if actual_files != expected_files:
                raise ValueError(
                    f"PyPI files {sorted(actual_files)} do not equal local artifacts "
                    f"{sorted(expected_files)}"
                )
            if actual_digests != expected_digests:
                raise ValueError(
                    f"PyPI SHA-256 digests {actual_digests} do not equal local artifact "
                    f"digests {expected_digests}"
                )
            print(
                f"PyPI release verified: gymnasium_rs {args.version} "
                f"({len(actual_files)} files, SHA-256 matched)"
            )
            return 0
        except (
            OSError,
            ValueError,
            urllib.error.URLError,
            json.JSONDecodeError,
        ) as error:
            last_error = error
            if attempt < args.attempts:
                print(
                    f"waiting for PyPI {args.version}: attempt {attempt}/{args.attempts}"
                )
                time.sleep(args.delay_seconds)

    print(f"PyPI release verification failed: {last_error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
