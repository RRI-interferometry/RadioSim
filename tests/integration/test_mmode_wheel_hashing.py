"""M-mode certificates hash installed wheel sources outside the checkout."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    build = tmp_path_factory.mktemp("wheel-build")
    shutil.copytree(
        root / "src" / "radiosim",
        build / "src" / "radiosim",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(root / name, build / name)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-index",
            "--no-build-isolation",
            "--wheel-dir",
            str(build / "wheels"),
            str(build),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return next((build / "wheels").glob("pyradiosim-*.whl"))


_PROBE = r"""
import hashlib, json, pathlib, sys
sys.path.insert(0, sys.argv[1])
from radiosim.core.mmode import frame, solver
package = pathlib.Path(sys.argv[1]).resolve()
for module in (frame, solver):
    assert pathlib.Path(module.__file__).resolve().is_relative_to(package)
if sys.argv[2] == "scan":
    import numpy as np
    scan = frame.OperationalHorizonScan(
        crossing_rows=(), summary_rows=(), ledger_sha256="0"*64, roots=(),
        centre_values=np.empty((0,0)), evaluator=None, guard_count=0,
        evaluation_count=0, isolation_interval_count=0,
        astropy_version="test", erfa_version="test", iers_table_sha256="0"*64,
    )
    manifest = scan.manifest()
else:
    manifest, digest = solver._enclosure_manifest(
        input_identity_sha256="0"*64, frame_matrix_sha256="0"*64)
    assert digest == solver.object_digest(
        "radiosim.mmode-direct-integrand-enclosure.v1", manifest)
for row in manifest["implementation_files"]:
    local = package / pathlib.Path(row["path"]).relative_to("src")
    assert row["sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
print(json.dumps(manifest, sort_keys=True))
"""


@pytest.mark.parametrize(
    "kind,changed_file", [("scan", "time.py"), ("enclosure", "transfer.py")]
)
def test_installed_wheel_manifests_are_relocatable_and_bind_source_bytes(
    tmp_path, wheel, kind, changed_file
):
    manifests = []
    outside = tmp_path / "outside-checkout"
    outside.mkdir()
    for name in ("first-install", "second-install"):
        target = tmp_path / name
        installed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--no-compile",
                "--target",
                str(target),
                str(wheel),
            ],
            capture_output=True,
            text=True,
        )
        assert installed.returncode == 0, installed.stdout + installed.stderr
        assert not (target / "src").exists()

        def probe(target=target):
            result = subprocess.run(
                [sys.executable, "-I", "-c", _PROBE, str(target), kind],
                cwd=outside,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            return json.loads(result.stdout)

        manifests.append(probe())
        source = target / "radiosim" / "core" / "mmode" / changed_file
        source.write_bytes(
            source.read_bytes() + b"\n# source hashing regression probe\n"
        )
        changed = probe()
        assert changed != manifests[-1]
        old = {
            row["path"]: row["sha256"] for row in manifests[-1]["implementation_files"]
        }
        new = {row["path"]: row["sha256"] for row in changed["implementation_files"]}
        assert [path for path in old if old[path] != new[path]] == [
            "src/radiosim/core/mmode/" + changed_file
        ]
    assert manifests[0] == manifests[1]
