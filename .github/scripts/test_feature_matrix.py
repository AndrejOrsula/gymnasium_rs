#!/usr/bin/env python3
"""Unit tests for Cargo feature-profile enumeration and command construction."""

import unittest

from check_feature_matrix import Profile, command_for, profiles_for, workspace_packages


class FeatureMatrixTests(unittest.TestCase):
    def test_profiles_include_baselines_and_each_non_default_feature(self):
        self.assertEqual(
            profiles_for({"default": ["std"], "zeta": [], "alpha": ["std"]}),
            (
                Profile("no-default", ("--no-default-features",)),
                Profile("default", ()),
                Profile(
                    "feature:alpha",
                    ("--no-default-features", "--features", "alpha"),
                ),
                Profile(
                    "feature:zeta",
                    ("--no-default-features", "--features", "zeta"),
                ),
                Profile("all-features", ("--all-features",)),
            ),
        )

    def test_empty_feature_map_keeps_baseline_profiles(self):
        self.assertEqual(
            [profile.name for profile in profiles_for({})],
            ["no-default", "default", "all-features"],
        )

    def test_workspace_package_order_uses_workspace_members(self):
        metadata = {
            "packages": [
                {"id": "b", "name": "b"},
                {"id": "external", "name": "external"},
                {"id": "a", "name": "a"},
            ],
            "workspace_members": ["a", "b"],
        }
        self.assertEqual(
            [package["name"] for package in workspace_packages(metadata)], ["a", "b"]
        )

    def test_clippy_adds_warning_denial_and_no_deps(self):
        self.assertEqual(
            command_for("clippy", "demo", Profile("default", ())),
            [
                "cargo",
                "clippy",
                "--locked",
                "-p",
                "demo",
                "--all-targets",
                "--no-deps",
                "--",
                "--deny",
                "warnings",
            ],
        )


if __name__ == "__main__":
    unittest.main()
