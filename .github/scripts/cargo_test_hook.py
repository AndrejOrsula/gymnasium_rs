#!/usr/bin/env python3
"""Run Cargo tests without the invoking Git hook's repository-local environment."""

from __future__ import annotations

import os
import subprocess
import sys


def isolated_environment(environ: dict[str, str]) -> dict[str, str]:
    """Keep credentials/toolchain settings while removing Git's local repo selectors."""
    local_names = subprocess.check_output(
        ["git", "rev-parse", "--local-env-vars"], text=True
    ).splitlines()
    return {name: value for name, value in environ.items() if name not in local_names}


if __name__ == "__main__":
    cargo_args = list(sys.argv[1:])
    if "--locked" not in cargo_args:
        cargo_args.insert(0, "--locked")
    result = subprocess.run(
        ["cargo", "test", *cargo_args],
        env=isolated_environment(dict(os.environ)),
        check=False,
    )
    sys.exit(result.returncode)
