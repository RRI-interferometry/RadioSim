"""The two opt-in file-preparation settings of the full-efield subset.

An electromagnetic-solver export (a CST E-field file such as HERA's) differs
from an accepted ``uvbeam_peak_common_v1`` file in exactly two ways: it is
labelled ``data_normalization == 'physical'``, and its ``za = 0`` row -- one
physical direction stored at every azimuth -- is single-valued after de-spin
only to about ``1e-4`` of its scale.  ``file_normalization: physical`` and
``zenith_row_tolerance`` accept such a file by changing the private copy only.

**Oracle.**  The expected beam is built here by the conversion a user would
otherwise apply with pyuvdata before loading: replace the ``za = 0`` row by the azimuth mean of
``J(az) R(az)^T`` spun back with ``R(az)``, divide each channel by its maximum
over both vector axes, both feeds and the whole stored grid, label it
``'peak'`` with a unit bandpass, and write it as its own file.  The raw file
loaded with both settings must evaluate to that file's response to rounding.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.core.beam.errors import (
    BeamNormalizationError,
    UnsupportedBeamCoordinateError,
)
from radiosim.core.beam.models import definition_fingerprint
from radiosim.io.beam_config import FITSBeamSourceConfig
from tests.fixtures.beamfits import build_efield_uvbeam, canonical_frequency_grid
from tests.unit.test_core.test_sci005_full_efield import (
    CHAIN_CONVERSION,
    PROBE_ALTITUDE_RAD,
    PROBE_AZIMUTH_RAD,
    despin_rotation,
    evaluate,
    load_efield_system,
    receptors_block,
    resolve_document,
)

FULL = "uvbeam_peak_common_v1"
#: Per-channel physical gains: a 'physical' file's channels differ in scale.
GAINS = np.array([37.5, 41.0, 44.25, 50.0])
#: The relative zenith-row error this synthetic export carries, as a CST
#: export does (HERA NicCST measures 1.3e-4).
ZENITH_ERROR = 1.0e-4
ZENITH_PROBES = (
    np.array([np.pi / 2.0, np.pi / 2.0, np.pi / 2.0 - 1e-3]),
    np.array([0.0, 1.1, 2.3]),
)


def _native(components: np.ndarray) -> np.ndarray:
    """``J[..., f, c] = sum_a data[a, f, ...] M[a, c]`` (test-side oracle)."""
    return np.einsum("af...,ac->...fc", components, CHAIN_CONVERSION)


def physical_export_data() -> np.ndarray:
    """A crossed-dipole beam as a solver exports it: physical scale, noisy zenith."""
    peak = np.asarray(build_efield_uvbeam().data_array, dtype=np.complex128)
    data = peak * GAINS[None, None, :, None, None]
    azimuth = np.asarray(build_efield_uvbeam().axis1_array)
    ripple = np.cos(3.0 * azimuth) + 0.5j * np.sin(2.0 * azimuth)
    scale = np.abs(data[:, :, :, 0, :]).max(axis=(0, 1, 3))
    data[0, 0, :, 0, :] += ZENITH_ERROR * scale[:, None] * ripple[None, :]
    data[1, 1, :, 0, :] -= 0.5 * ZENITH_ERROR * scale[:, None] * ripple[None, :]
    return data


def converted_by_oracle(data: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """The deck's pyuvdata-side conversion, written independently of fits.py."""
    out = np.array(data, dtype=np.complex128, copy=True)
    rotation = despin_rotation(azimuth)
    inverse = np.linalg.inv(CHAIN_CONVERSION)
    for index in range(out.shape[2]):
        row = _native(out[:, :, index, 0, :])
        mean = (row @ np.transpose(rotation, (0, 2, 1))).mean(axis=0)
        out[:, :, index, 0, :] = np.einsum(
            "yfc,ca->afy", mean[None] @ rotation, inverse
        )
    out /= np.abs(out).max(axis=(0, 1, 3, 4))[None, None, :, None, None]
    return out


def write(directory: Path, name: str, **kwargs: Any) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    build_efield_uvbeam(**kwargs).write_beamfits(path, clobber=True)
    return path


def beams_block(path: Path, **options: Any) -> dict[str, Any]:
    return {
        "mode": "shared_fits",
        "beam": {
            "kind": "fits",
            "angular_interpolation": "bilinear",
            "path": str(path),
            "normalization": FULL,
            "frequency_interpolation": "linear",
            **options,
        },
    }


@pytest.fixture
def physical_export(tmp_path: Path) -> Path:
    return write(
        tmp_path / "raw",
        "export.beamfits",
        data_array=physical_export_data(),
        data_normalization="physical",
        # A per-channel scalar cancels in the division; it need not be one.
        bandpass_array=np.full(canonical_frequency_grid().size, 2.0),
    )


def load(tmp_path: Path, path: Path, **options: Any) -> Any:
    system, _receptors, _state = load_efield_system(
        tmp_path,
        beams=beams_block(path, **options),
        receptors=receptors_block(),
    )
    return system


def test_the_strict_default_refuses_a_solver_zenith_row_and_names_the_option(
    tmp_path: Path, physical_export: Path
) -> None:
    with pytest.raises(UnsupportedBeamCoordinateError, match="zenith_row_tolerance"):
        load(tmp_path / "a", physical_export, file_normalization="physical")


def test_a_physical_file_is_refused_without_the_option_and_the_message_names_it(
    tmp_path: Path, physical_export: Path
) -> None:
    with pytest.raises(BeamNormalizationError, match="file_normalization: physical"):
        load(tmp_path / "a", physical_export, zenith_row_tolerance=1e-3)


def test_file_normalization_physical_refuses_a_file_labelled_peak(
    tmp_path: Path,
) -> None:
    path = write(tmp_path / "raw", "peak.beamfits")
    with pytest.raises(BeamNormalizationError, match="must declare 'physical'"):
        load(tmp_path / "a", path, file_normalization="physical")


def test_a_tolerance_below_the_measured_spread_still_refuses(
    tmp_path: Path, physical_export: Path
) -> None:
    with pytest.raises(UnsupportedBeamCoordinateError, match="Raise zenith_row"):
        load(
            tmp_path / "a",
            physical_export,
            file_normalization="physical",
            zenith_row_tolerance=1e-5,
        )


def test_the_prepared_raw_file_evaluates_to_the_pre_converted_file(
    tmp_path: Path, physical_export: Path
) -> None:
    before = hashlib.sha256(physical_export.read_bytes()).hexdigest()
    raw = load(
        tmp_path / "raw_load",
        physical_export,
        file_normalization="physical",
        zenith_row_tolerance=1e-3,
        # The export's zenith noise is complex; the rest of the beam is real.
        time_convention="exp_plus_i_omega_t",
    )
    azimuth = np.asarray(build_efield_uvbeam().axis1_array)
    converted = write(
        tmp_path / "conv",
        "converted.beamfits",
        data_array=converted_by_oracle(physical_export_data(), azimuth),
    )
    reference = load(
        tmp_path / "conv_load", converted, time_convention="exp_plus_i_omega_t"
    )

    for frequency_hz in (100e6, 115e6, 130e6):
        for altitude, azimuth_probe in (
            (PROBE_ALTITUDE_RAD, PROBE_AZIMUTH_RAD),
            ZENITH_PROBES,
        ):
            got = evaluate(
                raw,
                frequency_hz=frequency_hz,
                altitude_rad=altitude,
                azimuth_rad=azimuth_probe,
            )
            want = evaluate(
                reference,
                frequency_hz=frequency_hz,
                altitude_rad=altitude,
                azimuth_rad=azimuth_probe,
            )
            np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-14)
    # The zenith is one physical matrix: equal from every requested azimuth
    # after the de-spin the runtime applies.
    zenith = evaluate(
        raw,
        frequency_hz=110e6,
        altitude_rad=np.full(3, np.pi / 2.0),
        azimuth_rad=np.array([0.0, 1.1, 2.3]),
    )
    assert np.all(np.isfinite(zenith))

    handler = raw.state.handlers[0]
    assert handler.file.data_normalization == "peak"
    assert handler.file.file_normalization == "physical"
    assert handler.file.zenith_row_tolerance == 1e-3
    assert all(peak == 1.0 for _f, peak in handler.file.stored_grid_peak_by_frequency)
    assert hashlib.sha256(physical_export.read_bytes()).hexdigest() == before


def test_a_tolerance_on_an_exact_file_changes_the_response_only_by_rounding(
    tmp_path: Path,
) -> None:
    path = write(tmp_path / "raw", "exact.beamfits")
    strict = load(tmp_path / "strict", path)
    tolerant = load(tmp_path / "tolerant", path, zenith_row_tolerance=1e-3)
    np.testing.assert_allclose(
        evaluate(tolerant, frequency_hz=110e6),
        evaluate(strict, frequency_hz=110e6),
        rtol=0.0,
        atol=1e-15,
    )
    strict_handler = strict.state.handlers[0]
    tolerant_handler = tolerant.state.handlers[0]
    assert strict_handler.file.zenith_row_tolerance is None
    assert tolerant_handler.file.zenith_row_tolerance == 1e-3
    assert (
        strict_handler.scientific_fingerprint != tolerant_handler.scientific_fingerprint
    )
    assert (
        strict_handler.definition_fingerprint != tolerant_handler.definition_fingerprint
    )


def test_an_unauthored_definition_keeps_its_three_key_fingerprint(
    tmp_path: Path,
) -> None:
    path = write(tmp_path / "raw", "exact.beamfits")
    legacy = definition_fingerprint(
        "fits",
        {
            "normalization": FULL,
            "angular_interpolation": "bilinear",
            "frequency_interpolation": "linear",
        },
    )
    for name, options in (("plain", {}), ("explicit", {"file_normalization": "peak"})):
        definition = resolve_document(
            tmp_path / name, beams_block(path, **options), receptors=receptors_block()
        ).runtime.beams.beam
        assert definition.file_normalization is None
        assert definition.zenith_row_tolerance is None
        assert definition.definition_fingerprint == legacy
        assert "file_normalization" not in definition.to_snapshot()
        assert "zenith_row_tolerance" not in definition.to_snapshot()

    authored = resolve_document(
        tmp_path / "authored",
        beams_block(path, file_normalization="physical", zenith_row_tolerance=1e-3),
        receptors=receptors_block(),
    ).runtime.beams.beam
    assert authored.file_normalization == "physical"
    assert authored.zenith_row_tolerance == 1e-3
    assert authored.definition_fingerprint != legacy
    snapshot = authored.to_snapshot()
    assert snapshot["file_normalization"] == "physical"
    assert snapshot["zenith_row_tolerance"] == 1e-3


@pytest.mark.parametrize(
    "options",
    [
        {"normalization": "peak", "file_normalization": "physical"},
        {"normalization": "peak", "zenith_row_tolerance": 1e-3},
        {"normalization": FULL, "zenith_row_tolerance": 0.0},
        {"normalization": FULL, "zenith_row_tolerance": 0.5},
        {"normalization": FULL, "zenith_row_tolerance": float("nan")},
        {"normalization": "peak", "file_normalization": "solid_angle"},
        {"normalization": FULL, "file_normalization": "unit_peak"},
    ],
)
def test_the_config_rejects_preparation_outside_the_full_efield_subset(
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        FITSBeamSourceConfig.model_validate(
            {
                "kind": "fits",
                "angular_interpolation": "bilinear",
                "path": "beam.beamfits",
                **options,
            }
        )


def _mentions_preparation(tree: Any) -> bool:
    from collections.abc import Mapping

    if isinstance(tree, Mapping):
        return any(
            key in {"file_normalization", "zenith_row_tolerance"}
            or _mentions_preparation(value)
            for key, value in tree.items()  # pyright: ignore[reportUnknownVariableType]
        )
    if isinstance(tree, (list, tuple)):
        return any(_mentions_preparation(item) for item in tree)  # pyright: ignore[reportUnknownVariableType]
    return False


def _run(work: Path, beam: dict[str, Any]) -> Any:
    from radiosim.api.simulator import Simulator
    from tests.fixtures.configs import valid_config_mapping

    mapping = valid_config_mapping(
        work,
        beams={
            "mode": "shared_fits",
            "beam": {"kind": "fits", "angular_interpolation": "bilinear", **beam},
        },
    )
    mapping["workflow"]["save_results"] = False
    simulator = Simulator.from_mapping(mapping, base_dir=work)
    simulator.setup()
    return simulator.run(progress=False)


def test_an_unauthored_fits_document_keeps_both_result_hashes(tmp_path: Path) -> None:
    """Neither echo of the configuration carries the two settings unless they
    are authored, so a document that authors neither has the same
    ``scientific_sha256`` and ``provenance_sha256`` as before they existed.
    Measured against ``main`` when they were added: equal, for this document as
    it was before ``time_convention`` was required of its complex file.
    Writing out the default ``file_normalization: peak`` changes nothing.
    """
    from tests.fixtures.beamfits import write_scalar_efield_beamfits

    path = write_scalar_efield_beamfits(tmp_path / "beam").path
    beam = {"path": str(path), "time_convention": "exp_plus_i_omega_t"}
    plain = _run(tmp_path, beam)
    explicit = _run(tmp_path, {**beam, "file_normalization": "peak"})

    for result in (plain, explicit):
        assert not _mentions_preparation(result.resolved_config)
        assert not _mentions_preparation(result.configuration_provenance)
    assert plain.scientific_sha256 == explicit.scientific_sha256
    assert plain.provenance_sha256 == explicit.provenance_sha256


def test_an_authored_setting_enters_both_echoes_and_both_hashes(
    tmp_path: Path,
) -> None:
    path = write(tmp_path / "raw", "exact.beamfits")
    receptors = receptors_block()
    beam = {"path": str(path), "normalization": FULL}
    from radiosim.api.simulator import Simulator
    from tests.fixtures.configs import valid_config_mapping

    def run(extra: dict[str, Any]) -> Any:
        mapping = valid_config_mapping(
            tmp_path,
            beams={
                "mode": "shared_fits",
                "beam": {
                    "kind": "fits",
                    "angular_interpolation": "bilinear",
                    **beam,
                    **extra,
                },
            },
            receptors=receptors,
        )
        mapping["workflow"]["save_results"] = False
        simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
        simulator.setup()
        return simulator.run(progress=False)

    plain = run({})
    tolerant = run({"zenith_row_tolerance": 1e-3})
    assert not _mentions_preparation(plain.resolved_config)
    assert _mentions_preparation(tolerant.resolved_config)
    assert _mentions_preparation(tolerant.configuration_provenance)
    assert plain.scientific_sha256 != tolerant.scientific_sha256
    assert plain.provenance_sha256 != tolerant.provenance_sha256


def test_a_peak_file_losing_its_zenith_maximum_says_the_tolerance_did_it(
    tmp_path: Path,
) -> None:
    # A scalar ripple on the zenith row lifts its maximum above every other
    # row, and averages to exactly the unrippled row after de-spin.
    beam = build_efield_uvbeam()
    data = np.array(beam.data_array, dtype=np.complex128)
    ripple = 1.0 + 2e-4 * np.cos(4.0 * np.asarray(beam.axis1_array))
    data[:, :, :, 0, :] *= ripple
    data /= np.abs(data).max(axis=(0, 1, 3, 4))[None, None, :, None, None]
    assert np.abs(data[:, :, :, 1:, :]).max() < 1.0 - 1e-4
    path = write(tmp_path / "raw", "noisy-peak.beamfits", data_array=data)
    with pytest.raises(BeamNormalizationError, match="replaced by its de-spun"):
        load(tmp_path / "a", path, zenith_row_tolerance=1e-3)
