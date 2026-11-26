#!/usr/bin/env python3
"""Test the installed Python package inside the container."""

from __future__ import annotations

from wheel_smoke import SMOKE


def main() -> int:
    exec(compile(SMOKE, "<container-smoke>", "exec"), {})
    print("Container Python package passed PointMass scalar and vector tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
