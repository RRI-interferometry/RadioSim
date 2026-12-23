"""Shared fixtures for the config builder tests.

The page's document model (``assets/core.js``) is run under the ``node``
binary of the project environment: nodejs is locked in every pixi
environment (pyright depends on it), so its absence is a broken environment
and fails these tests instead of skipping them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from radiosim.visualization.config_builder.page import asset_path
from radiosim.visualization.config_builder.spec import build_spec

REPO = Path(__file__).resolve().parents[3]
CONFIG_EXAMPLES = sorted((REPO / "configs").glob("*.yaml"))

_HARNESS = r"""
const fs = require("fs");
const core = require(process.argv[2]);
const spec = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const jobs = JSON.parse(fs.readFileSync(0, "utf8"));
const results = [];
for (const job of jobs) {
  try {
    if (job.op === "parse") {
      results.push({ tree: core.treeJson(core.parseYaml(job.text, spec.yaml)) });
    } else if (job.op === "roundtrip") {
      const tree = core.parseYaml(job.text, spec.yaml);
      const state = core.bindDocument(spec, tree);
      const emitted = core.emitDocument(spec, state);
      const again = core.emitDocument(
        spec, core.bindDocument(spec, core.parseYaml(emitted, spec.yaml)));
      results.push({
        unbound: core.unboundPaths(spec, spec.root, state),
        emitted: emitted,
        again: again,
        problems: core.check(spec, state),
      });
    } else if (job.op === "check_number") {
      // Write `text` into a number field and run the structure check.
      const tree = core.parseYaml(job.text, spec.yaml);
      const state = core.bindDocument(spec, tree);
      const obs = state.props.obs_time.inner;
      obs.props.duration_seconds = {
        k: "scalar",
        node: core.scalar(core.makeResolver(spec.yaml)(job.number), job.number, false),
      };
      results.push({
        problems: core.check(spec, state),
        emitted: core.emitDocument(spec, state),
      });
    } else if (job.op === "fresh") {
      const state = core.fresh(spec, spec.root);
      results.push({
        emitted: core.emitDocument(spec, state),
        problems: core.check(spec, state),
      });
    } else {
      throw new Error("unknown op " + job.op);
    }
  } catch (error) {
    results.push({ error: String(error.message || error), name: error.name });
  }
}
process.stdout.write(JSON.stringify(results));
"""


def node_binary() -> Path:
    node = Path(sys.executable).parent / "node"
    if not node.exists():
        pytest.fail(
            f"no node binary next to {sys.executable}; nodejs is locked in the "
            "pixi environments (as a dependency of pyright)"
        )
    return node


@pytest.fixture(scope="session")
def spec() -> dict[str, Any]:
    return build_spec()


@pytest.fixture(scope="session")
def run_core(tmp_path_factory: pytest.TempPathFactory, spec: dict[str, Any]):
    """Run jobs through the page's ``core.js`` under node."""
    folder = tmp_path_factory.mktemp("config-builder-node")
    spec_path = folder / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    harness = folder / "harness.js"
    harness.write_text(_HARNESS, encoding="utf-8")
    core = asset_path("core.js")

    def run(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        completed = subprocess.run(
            [str(node_binary()), str(harness), str(core), str(spec_path)],
            input=json.dumps(jobs),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert completed.returncode == 0, completed.stderr
        results = json.loads(completed.stdout)
        assert len(results) == len(jobs)
        return results

    return run
