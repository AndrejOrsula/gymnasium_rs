"""Check every workflow runner selector and its literal matrix values."""

import unittest
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
RUNNERS = (
    "ubuntu-24.04",
    "ubuntu-latest",
    "windows-2025",
    "macos-15",
    "macos-15-intel",
)
MATRIX_RUNNER = "${{ matrix.runner }}"


def normalized_expression(value: str) -> str:
    return " ".join(value.split())


def has_valid_runner_matrix(job: dict) -> bool:
    strategy = job.get("strategy")
    matrix = strategy.get("matrix") if isinstance(strategy, dict) else None
    if not isinstance(matrix, dict) or set(matrix) != {"include"}:
        return False
    rows = matrix["include"]
    return (
        isinstance(rows, list)
        and bool(rows)
        and all(isinstance(row, dict) and row.get("runner") in RUNNERS for row in rows)
    )


def validate_workflow(name: str, workflow: dict) -> int:
    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        raise AssertionError(f"{name}: jobs must be a non-empty mapping")
    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            raise AssertionError(f"{name}/{job_name}: job must be a mapping")
        selector = job.get("runs-on")
        if selector in RUNNERS:
            continue
        if selector != MATRIX_RUNNER or not has_valid_runner_matrix(job):
            raise AssertionError(
                f"{name}/{job_name}: unreviewed runner selector or matrix"
            )
    return len(jobs)


def matrix_job(*runners: str, **axes: list) -> dict:
    return {
        "runs-on": MATRIX_RUNNER,
        "strategy": {"matrix": {"include": [{"runner": r} for r in runners], **axes}},
    }


class RunnerInventoryTests(unittest.TestCase):
    def assert_rejected(self, jobs: dict) -> None:
        with self.assertRaises(AssertionError):
            validate_workflow("fixture.yml", {"jobs": jobs})

    def test_accepts_static_and_literal_matrix_hosted_labels(self) -> None:
        jobs = {
            "linux": {"runs-on": "ubuntu-24.04"},
            "macos_intel": {"runs-on": "macos-15-intel"},
            "macos_arm": {"runs-on": "macos-15"},
            "matrix": matrix_job("ubuntu-latest", "windows-2025"),
        }
        self.assertEqual(validate_workflow("fixture.yml", {"jobs": jobs}), 4)

    def test_rejects_unsafe_and_unresolved_runner_forms(self) -> None:
        cases = [
            {"check": {"runs-on": selector}}
            for selector in (
                ["self-hosted", "Linux"],
                '${{ fromJSON(\'["self-hosted","Linux"]\') }}',
                "${{ matrix.os }}",
                "internal-trusted",
                "ubuntu-*",
                {"group": "internal", "labels": "Linux"},
            )
        ]
        cases += [
            {},
            {"check": None},
            {"check": matrix_job()},
            {"check": {"runs-on": MATRIX_RUNNER}},
            {"check": matrix_job("ubuntu-latest", runner=["self-hosted"])},
            {
                "check": {
                    "runs-on": MATRIX_RUNNER,
                    "strategy": {"matrix": {"include": [{"os": "ubuntu-24.04"}]}},
                }
            },
            {
                "check": {
                    "runs-on": "${{ matrix.os }}",
                    "strategy": {"matrix": {"include": [{"runner": "ubuntu-24.04"}]}},
                }
            },
            {"check": matrix_job("macos-15", ["self-hosted"])},
        ]
        for jobs in cases:
            with self.subTest(jobs=jobs):
                self.assert_rejected(jobs)

    def test_every_yaml_workflow_has_a_reviewed_runner_for_each_job(self) -> None:
        paths = sorted((*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")))
        self.assertTrue(paths, "workflow inventory must not be empty")
        jobs = 0
        for path in paths:
            with self.subTest(workflow=path.name):
                parsed = yaml.safe_load(path.read_text())
                jobs += validate_workflow(path.name, parsed)
        self.assertGreater(jobs, 0, "inventory must inspect actual jobs")

    def test_pages_workflow_requires_boolean_publish_opt_in(self) -> None:
        workflow = yaml.safe_load((WORKFLOWS / "pages.yml").read_text())
        triggers = workflow.get("on", workflow.get(True))
        self.assertIsInstance(triggers, dict)
        dispatch = triggers.get("workflow_dispatch")
        self.assertEqual(dispatch["inputs"]["publish"]["type"], "boolean")
        self.assertIs(dispatch["inputs"]["publish"]["default"], False)

        jobs = workflow["jobs"]
        trusted_ref = (
            "github.ref == format('refs/heads/{0}', "
            "github.event.repository.default_branch)"
        )
        source_actor = (
            "github.repository_id == '1241024826' && "
            "github.actor != 'dependabot[bot]' && "
        )
        self.assertEqual(
            normalized_expression(jobs["build"]["if"]),
            "${{ " + source_actor + trusted_ref + " && "
            "(github.event_name == 'push' || "
            "(github.event_name == 'workflow_dispatch' && inputs.publish != true)) }}",
        )
        self.assertEqual(
            normalized_expression(jobs["publish"]["if"]),
            "${{ " + source_actor + "github.event_name == 'workflow_dispatch' && "
            "inputs.publish == true && " + trusted_ref + " }}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
