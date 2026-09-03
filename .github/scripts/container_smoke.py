#!/usr/bin/env python3
"""Exercise the installed container package with the release wheel smoke."""

from __future__ import annotations

from wheel_smoke import SMOKE


def main() -> int:
    exec(compile(SMOKE, "<container-smoke>", "exec"), {})
    print("container Python PointMass scalar/vector smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
