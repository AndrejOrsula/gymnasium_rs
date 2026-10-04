#!/usr/bin/env python3
"""Unit tests for Cargo feature-profile enumeration and command construction."""

import os
import unittest
from unittest import mock

from check_feature_matrix import (
    Profile,
    combinations_for,
    command_for,
    environment_for,
    main,
    profiles_for,
    workspace_packages,
)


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

    def test_doc_documents_only_the_package_without_all_targets(self):
        profile = Profile("feature:cpu", ("--no-default-features", "--features", "cpu"))
        self.assertEqual(
            command_for("doc", "demo", profile),
            [
                "cargo",
                "doc",
                "--locked",
                "-p",
                "demo",
                "--no-deps",
                "--no-default-features",
                "--features",
                "cpu",
            ],
        )
        self.assertEqual(
            command_for("doc", "demo", Profile("default", ()), private_items=True)[-1],
            "--document-private-items",
        )

    def test_test_mode_runs_all_targets_of_the_profile(self):
        self.assertEqual(
            command_for(
                "test", "demo", Profile("no-default", ("--no-default-features",))
            ),
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "demo",
                "--all-targets",
                "--no-default-features",
            ],
        )

    def test_doc_environment_appends_the_rustdoc_warning_denial_last(self):
        with mock.patch.dict(os.environ, {"RUSTDOCFLAGS": "--cfg docsrs"}, clear=True):
            self.assertEqual(
                environment_for("doc")["RUSTDOCFLAGS"], "--cfg docsrs --deny warnings"
            )
        with mock.patch.dict(os.environ, {"RUSTDOCFLAGS": "-A warnings"}, clear=True):
            self.assertEqual(
                environment_for("doc")["RUSTDOCFLAGS"], "-A warnings --deny warnings"
            )
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(environment_for("doc")["RUSTDOCFLAGS"], "--deny warnings")
            self.assertNotIn("RUSTDOCFLAGS", environment_for("check"))

    def test_declared_combinations_precede_all_features(self):
        names = [
            profile.name
            for profile in profiles_for({"a": [], "b": [], "c": []}, [["a", "b"]])
        ]
        self.assertEqual(names[-2:], ["features:a,b", "all-features"])
        self.assertEqual(
            profiles_for({"a": [], "b": []}, [["b", "a"]])[-2].flags,
            ("--no-default-features", "--features", "b,a"),
        )

    def test_combinations_must_name_two_declared_features(self):
        for combination in (["a"], ["a", "missing"], ["default", "a"]):
            with self.assertRaises(ValueError):
                profiles_for({"default": [], "a": [], "b": []}, [combination])

    def test_combinations_are_read_from_package_metadata(self):
        package = {"metadata": {"feature-matrix": {"combinations": [["a", "b"]]}}}
        self.assertEqual(combinations_for(package), [["a", "b"]])
        self.assertEqual(combinations_for({"metadata": None}), [])

    def test_unknown_profile_filter_fails_instead_of_running_nothing(self):
        metadata = {
            "packages": [{"id": "a", "name": "a", "features": {}, "metadata": None}],
            "workspace_members": ["a"],
        }
        with mock.patch("check_feature_matrix._metadata", return_value=metadata):
            with mock.patch("sys.stderr"):
                self.assertEqual(
                    main(["--dry-run", "--profile", "feature:misspelled"]), 2
                )
            with mock.patch("sys.stdout"):
                self.assertEqual(main(["--dry-run", "--profile", "default"]), 0)


if __name__ == "__main__":
    unittest.main()
