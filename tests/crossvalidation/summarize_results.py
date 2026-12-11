"""Turn the JUnit files of cross-validation runs into result files and a summary.

Standard library only, so it runs under any Python, including one that has
neither RadioSim nor a reference simulator.  Both callers use it: the scheduled
workflow ``.github/workflows/crossval.yml`` and the Slurm job
``tests/crossvalidation/checkpoint.sbatch``.

    python summarize_results.py DIRECTORY NAME [NAME ...] [--allow-skips NAME]

For each ``NAME`` it reads ``DIRECTORY/NAME.xml`` (``pytest --junitxml``, run with
``-o junit_logging=system-out`` so the metric lines are inside) and the optional
``DIRECTORY/NAME.meta`` (``key=value`` lines: ``exit``, ``wall_s``, ``reference``,
``error``), writes ``DIRECTORY/NAME.json``, and prints one Markdown table for all
of them.  The exit status is 0 only when every name passed.

A name passes when its run left a JUnit file, at least one test passed, none
failed, none was skipped, and pytest's own exit status (when recorded) was 0.
Skips count against it because every comparison module skips at import when its
simulator is missing: a broken install would otherwise read as a success.  An
expected failure (``xfail``) is not a skip here, although JUnit stores it as one.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

#: Metric keys shown in the table; the JSON file keeps every metric.
_HEADLINE_KEYS = ("headline_relative", "residual")


def _meta(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    pairs = (line.partition("=") for line in path.read_text("utf-8").splitlines())
    return {key.strip(): value.strip() for key, sep, value in pairs if sep}


def _metrics(text: str) -> list[dict[str, Any]]:
    """Return the JSON lines ``RADIOSIM_CROSSVAL_METRICS=1`` makes a test print."""
    found: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "case" in record and record not in found:
            found.append(record)
    return found


def _first_line(element: ET.Element) -> str:
    text = element.get("message") or element.text or ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " ".join(lines[:2])[:300]


def read_result(directory: Path, name: str, allow_skips: bool) -> dict[str, Any]:
    """Classify one run from its files."""
    meta = _meta(directory / f"{name}.meta")
    result: dict[str, Any] = {
        "name": name,
        "status": "no result",
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "xfailed": 0,
        "seconds": float(meta["wall_s"]) if "wall_s" in meta else None,
        "reference": meta.get("reference", ""),
        "problems": [meta["error"]] if "error" in meta else [],
        "metrics": [],
    }
    junit = directory / f"{name}.xml"
    if not junit.is_file():
        if not result["problems"]:
            result["problems"].append("pytest left no JUnit file")
        return result
    try:
        root = ET.parse(junit).getroot()
    except ET.ParseError as error:
        result["problems"].append(f"unreadable JUnit file: {error}")
        return result

    for case in root.iter("testcase"):
        label = case.get("name", "?")
        # A test that fails and then errors in teardown carries both elements.
        bad = case.findall("failure") + case.findall("error")
        skip = case.find("skipped")
        if bad:
            result["failed"] += 1
            result["problems"] += [f"{label}: {_first_line(item)}" for item in bad]
        elif skip is None:
            result["passed"] += 1
        elif skip.get("type") == "pytest.xfail":
            result["xfailed"] += 1
        else:
            result["skipped"] += 1
            if not allow_skips:
                result["problems"].append(f"{label} skipped: {_first_line(skip)}")
        result["metrics"] += _metrics(case.findtext("system-out") or "")
    if result["seconds"] is None:
        result["seconds"] = sum(
            float(suite.get("time", 0.0)) for suite in root.iter("testsuite")
        )

    if result["failed"]:
        result["status"] = "FAILED"
    elif meta.get("exit", "0") != "0":
        result["status"] = "FAILED"
        result["problems"].append(f"pytest exited with status {meta['exit']}")
    elif result["skipped"] and not allow_skips:
        result["status"] = "SKIPPED"
    elif not result["passed"]:
        result["status"] = "no result"
        result["problems"].append("no test ran")
    else:
        result["status"] = "passed"
    return result


def _headlines(metrics: list[dict[str, Any]]) -> str:
    values = [
        float(value)
        for record in metrics
        for key, value in record.items()
        if key in _HEADLINE_KEYS or key.startswith("measured_")
        if isinstance(value, int | float)
    ]
    if not values:
        return ""
    low, high = min(values), max(values)
    return f"{high:.1e}" if low == high else f"{low:.1e} to {high:.1e}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render(results: list[dict[str, Any]]) -> str:
    """Render the Markdown table and, below it, one line per problem."""
    lines = [
        "| Run | Status | Passed | Failed | Skipped | xfail | Seconds | Residuals |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in results:
        label = item["name"]
        if item["reference"]:
            label += f" ({item['reference']})"
        seconds = "" if item["seconds"] is None else f"{item['seconds']:.0f}"
        counts = (item[key] for key in ("passed", "failed", "skipped", "xfailed"))
        cells = [label, item["status"], *map(str, counts), seconds]
        cells.append(_headlines(item["metrics"]))
        lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    problems = [
        f"- **{item['name']}**: {problem}"
        for item in results
        for problem in item["problems"]
    ]
    if problems:
        lines += ["", *problems]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("names", nargs="+", metavar="NAME")
    parser.add_argument("--allow-skips", action="append", default=[], metavar="NAME")
    options = parser.parse_args(argv)

    results = [
        read_result(options.directory, name, name in options.allow_skips)
        for name in options.names
    ]
    for item in results:
        path = options.directory / f"{item['name']}.json"
        path.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(render(results))
    return 0 if all(item["status"] == "passed" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
