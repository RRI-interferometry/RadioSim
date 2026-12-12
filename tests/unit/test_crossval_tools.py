"""The cross-validation runners' own rules, checked without any simulator.

The comparisons are in ``tests/crossvalidation/`` and never gate.  What gates
here is that a run which did not happen cannot be reported as a success, and
that the scheduled workflow stays off pushes and pull requests.
"""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_TOOL = _REPO / "tests" / "crossvalidation" / "summarize_results.py"
_WORKFLOW = _REPO / ".github" / "workflows" / "crossval.yml"
_CHECKPOINT = _REPO / "tests" / "crossvalidation" / "checkpoint.sbatch"

_PASS = (
    '<testcase name="ok"><system-out>noise\n'
    '{"case": "c", "headline_relative": 1.5e-14}\n</system-out></testcase>'
)
_FAIL = '<testcase name="bad"><failure message="assert 2 &lt; 1">x</failure></testcase>'
_ERROR = '<testcase name="err"><error message="boom">x</error></testcase>'
_SKIP = '<testcase name="sk"><skipped type="pytest.skip" message="absent"/></testcase>'
_XFAIL = '<testcase name="xf"><skipped type="pytest.xfail" message="known"/></testcase>'


def _summarize(tmp_path: Path, cases: str | None, meta: str = "", *extra: str):
    if cases is not None:
        (tmp_path / "ref.xml").write_text(
            f'<testsuites><testsuite time="3.0">{cases}</testsuite></testsuites>'
        )
    if meta:
        (tmp_path / "ref.meta").write_text(meta)
    run = subprocess.run(
        [sys.executable, "-I", str(_TOOL), str(tmp_path), "ref", *extra],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.stderr == ""
    return run, json.loads((tmp_path / "ref.json").read_text())


@pytest.mark.parametrize(
    ("cases", "meta", "status"),
    [
        (_PASS, "", "passed"),
        (_PASS + _XFAIL, "exit=0\nwall_s=7", "passed"),
        (_PASS + _FAIL, "", "FAILED"),
        (_PASS + _ERROR, "", "FAILED"),
        (_PASS, "exit=3", "FAILED"),
        (_PASS + _SKIP, "", "SKIPPED"),
        (_SKIP, "exit=5", "FAILED"),
        (_XFAIL, "", "no result"),
        ("", "", "no result"),
        (None, "", "no result"),
        (None, "error=build failed", "no result"),
    ],
)
def test_only_a_run_that_tested_something_passes(tmp_path, cases, meta, status):
    run, result = _summarize(tmp_path, cases, meta)
    assert result["status"] == status
    assert run.returncode == (0 if status == "passed" else 1)
    assert f"| ref | {status} |" in run.stdout
    assert bool(result["problems"]) is (status != "passed")


def test_the_summary_carries_the_measured_residual_and_the_allowed_skip(tmp_path):
    run, result = _summarize(tmp_path, _PASS + _SKIP, "", "--allow-skips", "ref")
    assert run.returncode == 0
    assert "| ref | passed | 1 | 0 | 1 | 0 | 3 | 1.5e-14 |" in run.stdout
    assert result["residuals"] == [1.5e-14]
    assert result["metrics"] == [{"case": "c", "headline_relative": 1.5e-14}]


def test_a_failure_message_with_a_pipe_does_not_break_the_table(tmp_path):
    render = runpy.run_path(str(_TOOL))["render"]
    (tmp_path / "ref.meta").write_text("reference=a|b")
    item = runpy.run_path(str(_TOOL))["read_result"](tmp_path, "ref", False)
    assert "ref (a\\|b)" in render([item])


def test_the_workflow_never_runs_on_a_push_or_pull_request():
    document: dict[Any, Any] = yaml.safe_load(_WORKFLOW.read_text("utf-8"))
    # YAML 1.1 reads the bare key `on` as the boolean True.
    assert set(document[True]) == {"schedule", "workflow_dispatch"}
    assert document["permissions"] == {"contents": "read"}
    (job,) = document["jobs"].values()
    assert "permissions" not in job
    assert "secrets." not in _WORKFLOW.read_text("utf-8")
    ci = (_REPO / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    for step in job["steps"]:
        if "uses" in step:
            assert f"uses: {step['uses']}\n" in ci


def test_every_checkpoint_name_is_an_environment_with_its_task():
    names = next(
        line[len("ALL=(") : -1].split()
        for line in _CHECKPOINT.read_text("utf-8").splitlines()
        if line.startswith("ALL=(")
    )
    manifest = tomllib.loads((_REPO / "pixi.toml").read_text("utf-8"))
    tasks = {"crossval" if name == "pyuvsim" else f"crossval-{name}" for name in names}
    environments = {name for name in manifest["environments"] if "crossval" in name}
    assert tasks == environments
    for task in tasks:
        assert task in manifest["feature"][task]["tasks"]


def test_the_residual_column_leaves_out_expected_failures(tmp_path):
    known = _XFAIL.replace(
        "</testcase>",
        '<system-out>{"case": "x", "residual": 4.5e-5}\n</system-out></testcase>',
    )
    run, result = _summarize(tmp_path, _PASS + known)
    assert "| 1.5e-14 |" in run.stdout
    assert [record["case"] for record in result["metrics"]] == ["c", "x"]
