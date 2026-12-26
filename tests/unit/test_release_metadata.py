"""Release metadata and Pixi lock-format safeguards."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

import radiosim

ROOT = Path(__file__).resolve().parents[2]
LOCK_ENVIRONMENTS = {"default": "3.11", "py312": "3.12"}
LOCK_PLATFORMS = ("linux-64", "osx-64", "osx-arm64")


def _read_toml(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _read_pixi_lock() -> dict[str, Any]:
    lock = yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8"))
    assert isinstance(lock, dict), "pixi.lock must contain a top-level mapping"
    return lock


def _selected_lock_package_refs(
    lock: dict[str, Any],
    *,
    environment: str,
    platform: str,
    package: str,
) -> list[tuple[str, str]]:
    refs = lock["environments"][environment]["packages"][platform]
    selected: list[tuple[str, str]] = []
    for ref in refs:
        assert isinstance(ref, dict) and len(ref) == 1
        provenance, url = next(iter(ref.items()))
        assert isinstance(provenance, str)
        assert isinstance(url, str)
        filename = url.rsplit("/", maxsplit=1)[-1]
        if filename.startswith(f"{package}-"):
            selected.append((provenance, url))
    return selected


def _read_string_assignments(path: Path, names: set[str]) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in names:
            continue
        value = ast.literal_eval(node.value)
        if not isinstance(value, str):
            raise AssertionError(f"{path}:{target.id} must be a string literal")
        values[target.id] = value

    missing = names - values.keys()
    if missing:
        raise AssertionError(f"{path} is missing assignments for: {sorted(missing)}")
    return values


def _read_citation() -> dict[str, Any]:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert isinstance(citation, dict), "CITATION.cff must contain a top-level mapping"
    return citation


def _read_prose_version(path: Path, pattern: str) -> str:
    """Return the version a prose file states, from the one line ``pattern`` matches."""
    matches = re.findall(pattern, path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    if len(matches) != 1:
        raise AssertionError(
            f"{path} must state the release version on exactly one line matching "
            f"{pattern!r}; found {len(matches)}"
        )
    return str(matches[0])


def _assert_release_versions(canonical: str, observed: dict[str, str]) -> None:
    mismatches = {
        source: value for source, value in observed.items() if value != canonical
    }
    if not mismatches:
        return

    details = "\n".join(
        f"- {source}: {value!r}" for source, value in sorted(mismatches.items())
    )
    raise AssertionError(
        "Release metadata drifted from the canonical pyproject.toml "
        f"project.version {canonical!r}:\n{details}\n"
        "Update every listed source in the same release change."
    )


def test_release_metadata_matches_canonical_project_version() -> None:
    pyproject = _read_toml(ROOT / "pyproject.toml")
    pixi = _read_toml(ROOT / "pixi.toml")
    about = _read_string_assignments(
        ROOT / "src/radiosim/__about__.py", {"__version__"}
    )
    sphinx = _read_string_assignments(ROOT / "docs/conf.py", {"version", "release"})

    canonical = str(pyproject["project"]["version"])
    observed = {
        "pixi.toml workspace.version": str(pixi["workspace"]["version"]),
        "src/radiosim/__about__.py __version__": about["__version__"],
        "docs/conf.py version": sphinx["version"],
        "docs/conf.py release": sphinx["release"],
        "radiosim.__version__": radiosim.__version__,
        "README.md status line": _read_prose_version(
            ROOT / "README.md", r"^Version (\S+), beta\."
        ),
        "CLAUDE.md project overview": _read_prose_version(
            ROOT / "CLAUDE.md", r"Version (\S+) \(Beta\), Python"
        ),
        "CITATION.cff version": str(_read_citation()["version"]),
    }

    _assert_release_versions(canonical, observed)


def test_distribution_is_named_pyradiosim_everywhere() -> None:
    """The index name is ``pyradiosim``; ``radiosim`` on PyPI is another project.

    The import name and the console script stay ``radiosim``. The installed
    version a result records is read through ``__distribution__``, so a
    mismatch here would record ``unknown`` instead of the release.
    """
    project = _read_toml(ROOT / "pyproject.toml")["project"]
    assert isinstance(project, dict)
    about = _read_string_assignments(
        ROOT / "src/radiosim/__about__.py", {"__distribution__"}
    )
    pixi = _read_toml(ROOT / "pixi.toml")
    pypi_dependencies = pixi["pypi-dependencies"]
    assert isinstance(pypi_dependencies, dict)

    assert project["name"] == "pyradiosim"
    assert about["__distribution__"] == "pyradiosim"
    assert radiosim.__about__.__distribution__ == "pyradiosim"
    assert pypi_dependencies["pyradiosim"] == {"path": ".", "editable": True}
    assert "radiosim" not in pypi_dependencies
    assert project["optional-dependencies"]["all"] == [
        "pyradiosim[jax,dask,ms,dev,docs]"
    ]
    assert project["scripts"] == {"radiosim": "radiosim.cli.main:main"}


def test_operating_system_classifiers_match_atomic_publication_support() -> None:
    project = _read_toml(ROOT / "pyproject.toml")["project"]
    assert isinstance(project, dict)
    classifiers = project["classifiers"]
    assert isinstance(classifiers, list)

    assert "Operating System :: OS Independent" not in classifiers
    assert {
        "Operating System :: MacOS :: MacOS X",
        "Operating System :: POSIX :: Linux",
    } <= set(classifiers)


def test_no_accelerator_named_extra_is_published() -> None:
    """No installable extra may be named for a device RadioSim never measured.

    The compiled kernels are the direct-sum contraction inside host-side
    Python loops and the m-mode solver's two dense stages, and measured JAX
    runs are slower than NumPy on small problems, so an extra such as
    ``gpu-cuda`` would be a packaging-level capability claim with nothing
    behind it. A device-named extra may return when a measured
    accelerator run exists.
    """
    pyproject = _read_toml(ROOT / "pyproject.toml")
    project = pyproject["project"]
    assert isinstance(project, dict)

    extras = project["optional-dependencies"]
    assert isinstance(extras, dict)
    device_named = sorted(
        name
        for name in extras
        if re.search(r"gpu|tpu|cuda|rocm|metal|accelerat", name, re.IGNORECASE)
    )
    assert not device_named, (
        f"pyproject.toml publishes the extras {device_named}, which name "
        f"hardware. Offer the library under the `jax` extra instead: one NVIDIA "
        f"GPU has been measured, through the locked Pixi `gpu` environment and "
        f"not through an extra."
    )

    keywords = project["keywords"]
    assert isinstance(keywords, list)
    device_keywords = sorted(
        keyword
        for keyword in keywords
        if re.search(r"gpu|tpu|cuda|rocm", str(keyword), re.IGNORECASE)
    )
    assert not device_keywords, (
        f"pyproject.toml lists the keywords {device_keywords}. Package metadata "
        f"is a claim like any other, and one measured GPU that loses to NumPy on "
        f"small problems does not support an unqualified one."
    )

    assert "jax" in extras, (
        "the JAX stack must stay installable under one honest extra name"
    )


def test_the_changelog_has_a_section_for_the_canonical_version() -> None:
    """The version in the metadata must be the version the changelog describes.

    Shipping a package under a version string whose changelog entry is missing
    or retracted leaves bug reports against that version unanswerable. This test
    ties the two together, so a future bump that forgets the notes fails here
    rather than at a release.
    """
    canonical = str(_read_toml(ROOT / "pyproject.toml")["project"]["version"])
    changelog = (ROOT / "docs/changelog.rst").read_text(encoding="utf-8")
    heading = re.compile(rf"(?m)^\[{re.escape(canonical)}\] - \d{{4}}-\d{{2}}-\d{{2}}$")
    assert heading.search(changelog), (
        f"docs/changelog.rst has no dated `[{canonical}]` section, but "
        f"pyproject.toml declares that version. Move the [Unreleased] content "
        f"into a dated section for it before or with the version bump."
    )


def test_citation_release_date_matches_the_changelog_section() -> None:
    """``CITATION.cff`` must carry the date of the version it cites.

    The version itself is checked with the other release metadata above. The
    release date has one source, the dated changelog heading for the canonical
    version, so a bump that moves the version and the changelog but forgets
    the citation file fails here.
    """
    canonical = str(_read_toml(ROOT / "pyproject.toml")["project"]["version"])
    changelog = (ROOT / "docs/changelog.rst").read_text(encoding="utf-8")
    headings = re.findall(
        rf"(?m)^\[{re.escape(canonical)}\] - (\d{{4}}-\d{{2}}-\d{{2}})$", changelog
    )
    assert len(headings) == 1, (
        f"docs/changelog.rst must have exactly one dated `[{canonical}]` section; "
        f"found {len(headings)}"
    )

    citation = _read_citation()
    assert citation.get("cff-version") == "1.2.0"
    # YAML reads an unquoted date as datetime.date; str() gives ISO either way.
    released = str(citation["date-released"])
    assert released == headings[0], (
        f"CITATION.cff date-released is {released!r}, but docs/changelog.rst "
        f"dates [{canonical}] {headings[0]!r}. Update CITATION.cff in the same "
        f"release change."
    )


def test_release_metadata_failure_is_actionable() -> None:
    with pytest.raises(AssertionError) as exc_info:
        _assert_release_versions(
            "1.2.3",
            {
                "pixi.toml workspace.version": "1.2.2",
                "docs/conf.py release": "1.0.0",
                "radiosim.__version__": "1.2.3",
            },
        )

    message = str(exc_info.value)
    assert "pixi.toml workspace.version: '1.2.2'" in message
    assert "docs/conf.py release: '1.0.0'" in message
    assert "radiosim.__version__" not in message


def test_pixi_lock_uses_v7_format() -> None:
    lock_path = ROOT / "pixi.lock"
    header = "\n".join(lock_path.read_text(encoding="utf-8").splitlines()[:20])
    match = re.search(r"(?m)^version:\s*(\d+)\s*$", header)
    assert match is not None, "pixi.lock has no top-level version in its header"
    actual = int(match.group(1))
    assert actual == 7, f"pixi.lock format drifted: expected v7, found v{actual}"


@pytest.mark.parametrize(("environment", "python_version"), LOCK_ENVIRONMENTS.items())
@pytest.mark.parametrize("platform", LOCK_PLATFORMS)
@pytest.mark.parametrize("package", ("numba", "llvmlite"))
def test_pixi_lock_selects_python_compatible_conda_numba_stack(
    environment: str,
    python_version: str,
    platform: str,
    package: str,
) -> None:
    lock = _read_pixi_lock()
    context = f"{environment}/{platform}/{package}"
    assert lock.get("version") == 7, f"{context}: pixi.lock must remain v7"

    selected = _selected_lock_package_refs(
        lock,
        environment=environment,
        platform=platform,
        package=package,
    )
    assert selected, f"{context}: package is not selected"

    if platform == "osx-64":
        source_fallbacks = [
            url
            for provenance, url in selected
            if provenance == "pypi" and url.endswith(".tar.gz")
        ]
        assert not source_fallbacks, (
            f"{context}: unsupported Intel macOS PyPI source fallback selected: "
            f"{source_fallbacks}"
        )

    assert len(selected) == 1, (
        f"{context}: expected exactly one selected package, found {selected}"
    )
    provenance, url = selected[0]
    assert provenance == "conda", (
        f"{context}: expected Conda provenance, found {provenance}: {url}"
    )
    assert f"/{platform}/" in url, (
        f"{context}: Conda package targets the wrong platform: {url}"
    )

    python_tag = python_version.replace(".", "")
    filename = url.rsplit("/", maxsplit=1)[-1]
    assert f"-py{python_tag}" in filename, (
        f"{context}: Conda build is incompatible with Python {python_version}: "
        f"{filename}"
    )
