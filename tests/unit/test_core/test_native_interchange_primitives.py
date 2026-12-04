"""Independent transport words/declaration controls; no completed export claim."""

import hashlib
import importlib
import json
import struct
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from radiosim.core.sky.containers._native_interchange import (
    NativeChainEvidence,
    NativePyradioskyExport,
    NativeTransferEvidence,
    SerializedNativePayload,
    basis_profile_conversion_bytes,
    bind_native_pyradiosky_export,
    bind_serialized_native,
    bind_sorted_canonical_child,
    build_native_export,
    copy_frequency_sorted_healpix,
    copy_sorted_healpix_for_pyradiosky,
    export_declaration_bytes,
    frequency_permutation_bytes,
    from_pyradiosky_with_materialization,
    import_declaration_bytes,
    load_native_pyradiosky_export,
    pack_sorted_pyradiosky_stokes,
    require_bound_pyradiosky_endpoint,
    require_native_export,
    require_native_materialization,
    save_native_pyradiosky_export,
    to_pyradiosky_with_materialization,
    transfer_record_bytes,
    wrap_packed_pyradiosky_stokes,
)
from radiosim.core.sky.containers._polarization_materialization import (
    complete_native_identity,
    require_native_identity,
)
from radiosim.core.sky.containers._polarization_payload import bind_healpix_payload
from radiosim.core.sky.containers.constants import BrightnessConversion
from radiosim.core.sky.containers.healpix import HealpixData
from radiosim.core.sky.containers.point import TangentPolarizationFrame
from radiosim.core.sky.containers.polarization_materialization import (
    PolarizationMaterializationEvidence,
)


def _named(owner: object, name: str) -> Any:
    return getattr(owner, name)


_WORDS = (
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    11.0,
    12.0,
    -13.0,
    -14.0,
    -15.0,
    -16.0,
    -17.0,
    -0.0,
    19.0,
    20.0,
    21.0,
    22.0,
    23.0,
    24.0,
)


def _endpoint() -> SerializedNativePayload:
    arrays = (
        np.array([80e6, 120e6], dtype="<f8"),
        np.array([4, 0, 9], dtype="<i8"),
        np.array(_WORDS, dtype="<f8").reshape(4, 2, 3),
    )
    for array in arrays:
        array.flags.writeable = False
    return SerializedNativePayload(
        1,
        *arrays,
        "pyradiosky_1_1_0_file_ne_iau_v2",
        "icrs",
        "ring",
        "healpix",
        "full",
        "Hz",
        "K",
        "rayleigh-jeans",
    )


def test_serialized_endpoint_independent_complete_preimage() -> None:
    owner = _endpoint()
    metadata = {
        "schema_version": "radiosim.pyradiosky-healpix-payload-metadata.v1",
        "profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "component_type": "healpix",
        "spectral_type": "full",
        "coordinate_frame": "icrs",
        "ordering": "ring",
        "nside": 1,
        "units": {"frequencies": "Hz", "pixel_ids": "1", "stokes": "K"},
        "brightness_conversion": "rayleigh-jeans",
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "arrays": [
            {"name": "frequencies", "dtype": "<f8", "shape": [2], "byte_count": 16},
            {"name": "pixel_ids", "dtype": "<i8", "shape": [3], "byte_count": 24},
            {"name": "stokes", "dtype": "<f8", "shape": [4, 2, 3], "byte_count": 192},
        ],
    }
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    preimage = b"RADIOSIM_PYRADIOSKY_HEALPIX_PAYLOAD_V1\n"
    for value in (
        encoded,
        struct.pack("<2d", 80e6, 120e6),
        struct.pack("<3q", 4, 0, 9),
        struct.pack("<24d", *_WORDS),
    ):
        preimage += struct.pack("<Q", len(value)) + value
    arrays = (owner.frequencies, owner.pixel_ids, owner.stokes)
    before = [(id(a), a.dtype.str, a.shape, a.strides, a.tobytes()) for a in arrays]
    result = bind_serialized_native(owner)
    assert result.metadata_json == encoded
    assert result.preimage_byte_count == len(preimage)
    assert result.payload_sha256 == hashlib.sha256(preimage).hexdigest()
    assert before == [
        (id(a), a.dtype.str, a.shape, a.strides, a.tobytes()) for a in arrays
    ]
    assert all(not a.flags.writeable for a in arrays)
    # Zero's sign is a payload word, even when numeric array equality holds.
    changed = owner.stokes.copy()
    changed[2, 1, 2] = 0.0
    changed.flags.writeable = False
    assert np.array_equal(changed, owner.stokes)
    assert bind_serialized_native(replace(owner, stokes=changed)) != result


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate_id",
        "id_range",
        "frequency_order",
        "frequency_nan",
        "stokes_nan",
        "dtype",
        "writeable",
        "shape",
        "profile",
        "context",
        "nside",
    ],
)
def test_serialized_endpoint_refuses_invalid_actual_input(mutation: str) -> None:
    owner = _endpoint()
    if mutation in ("profile", "context", "nside"):
        key, value = {
            "profile": ("profile", "radiosim_ne_iau_v1"),
            "context": ("brightness_conversion", "planck"),
            "nside": ("nside", 3),
        }[mutation]
        owner = replace(owner, **{key: value})
    else:
        name = (
            "pixel_ids"
            if mutation.startswith("id_") or mutation == "duplicate_id"
            else "frequencies"
            if mutation.startswith("frequency")
            else "stokes"
        )
        array = getattr(owner, name).copy()
        if mutation == "duplicate_id":
            array[1] = 4
        elif mutation == "id_range":
            array[1] = 12
        elif mutation == "frequency_order":
            array[:] = [120e6, 80e6]
        elif mutation in ("frequency_nan", "stokes_nan"):
            array.flat[0] = np.nan
        elif mutation == "dtype":
            array = array.astype("<f4")
        elif mutation == "shape":
            array = array[:3]
        if mutation != "writeable":
            array.flags.writeable = False
        owner = replace(owner, **{name: array})
    with pytest.raises(ValueError):
        _ = bind_serialized_native(owner)


def test_import_declaration_matches_independent_literal_bytes() -> None:
    expected = {
        "schema_version": "radiosim.native-import-declaration.v1",
        "source_attribute": "radiosim_polarization_materialization",
        "source_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "output_profile": "radiosim_ne_iau_v1",
        "coordinate_frame": "icrs",
        "producer": {
            "library": "pyradiosky",
            "version": "1.1.0",
            "writer_contract": "radiosim-native-skyh5-v2",
        },
        "transfer_id": "11" * 32,
        "parent_materialization_id": "33" * 32,
        "serialized_payload_sha256": "22" * 32,
    }
    actual = import_declaration_bytes(
        transfer_id="11" * 32,
        parent_materialization_id="33" * 32,
        serialized_payload_sha256="22" * 32,
    )
    assert (
        actual == json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    )
    assert (
        hashlib.sha256(actual).hexdigest()
        == "f941ed878820641ff6bd92d3705a0b4f2f70ed4b06e1e8ce8bad08a00ebd7313"
    )
    # Symbolic digest-label oracle only; neither call authenticates a graph.
    assert (
        import_declaration_bytes(
            transfer_id="11" * 32,
            parent_materialization_id="44" * 32,
            serialized_payload_sha256="22" * 32,
        )
        != actual
    )


@pytest.mark.parametrize("value", ["A" * 64, "0" * 63, "g" * 64])
def test_import_declaration_refuses_noncanonical_digest(value: str) -> None:
    with pytest.raises(ValueError, match="lowercase SHA256"):
        _ = import_declaration_bytes(
            transfer_id=value,
            parent_materialization_id="33" * 32,
            serialized_payload_sha256="22" * 32,
        )


def test_transfer_record_matches_independent_literal_bytes() -> None:
    parent = "11" * 32
    incoming = "22" * 32
    outgoing = "33" * 32
    parameters = "44" * 32
    nine = {
        "schema_version": "radiosim.native-pyradiosky-transfer.v1",
        "component_kind": "healpix",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "parent_materialization_id": parent,
        "input_payload_sha256": incoming,
        "output_payload_sha256": outgoing,
        "operation": {
            "kind": "basis_profile_conversion",
            "input_sha256": incoming,
            "output_sha256": outgoing,
            "parameters_sha256": parameters,
        },
    }
    encoded = json.dumps(
        nine,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    preimage = (
        b"RADIOSIM_NATIVE_PYRADIOSKY_TRANSFER_V1\n"
        + struct.pack("<Q", len(encoded))
        + encoded
    )
    transfer_id = hashlib.sha256(preimage).hexdigest()
    expected = dict(nine)
    expected["transfer_id"] = transfer_id
    actual = transfer_record_bytes(
        parent_materialization_id=parent,
        input_payload_sha256=incoming,
        output_payload_sha256=outgoing,
        parameters_sha256=parameters,
    )
    assert actual == json.dumps(
        expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert json.loads(actual)["operation"]["input_sha256"] == incoming
    assert json.loads(actual)["operation"]["output_sha256"] == outgoing
    # Symbolic digest-label oracle only; neither call authenticates a graph.
    assert (
        transfer_record_bytes(
            parent_materialization_id="55" * 32,
            input_payload_sha256=incoming,
            output_payload_sha256=outgoing,
            parameters_sha256=parameters,
        )
        != actual
    )


@pytest.mark.parametrize(
    "field",
    [
        "parent_materialization_id",
        "input_payload_sha256",
        "output_payload_sha256",
        "parameters_sha256",
    ],
)
@pytest.mark.parametrize("value", ["A" * 64, "0" * 63, "g" * 64])
def test_transfer_record_refuses_noncanonical_digest(field: str, value: str) -> None:
    kwargs = {
        "parent_materialization_id": "11" * 32,
        "input_payload_sha256": "22" * 32,
        "output_payload_sha256": "33" * 32,
        "parameters_sha256": "44" * 32,
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match="lowercase SHA256"):
        _ = transfer_record_bytes(**kwargs)


def test_frequency_permutation_matches_independent_literal_bytes() -> None:
    frequencies = (120e6, 80e6, 100e6)
    words = tuple(struct.pack("<d", value).hex() for value in frequencies)
    indices = (1, 2, 0)
    expected = {
        "schema_version": "radiosim.native-frequency-permutation.v1",
        "algorithm": "stable_frequency_sort_v1",
        "axis": "frequency",
        "source_indices": [1, 2, 0],
        "input_frequency_words": list(words),
        "output_frequency_words": [words[1], words[2], words[0]],
        "pixel_order": "preserve_physical_id_sequence",
        "arithmetic": "none",
    }
    actual = frequency_permutation_bytes(
        source_indices=indices, input_frequency_words=words
    )
    assert actual == json.dumps(
        expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    identity = tuple(struct.pack("<d", value).hex() for value in (80e6, 100e6, 120e6))
    assert (
        frequency_permutation_bytes(
            source_indices=(0, 1, 2), input_frequency_words=identity
        )
        != actual
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_index",
        "duplicate_frequency",
        "wrong_permutation",
        "uppercase_hex",
        "short_hex",
        "frequency_nan",
        "frequency_nonpositive",
        "empty",
        "length_mismatch",
    ],
)
def test_frequency_permutation_refuses_invalid_actual_input(mutation: str) -> None:
    words = tuple(struct.pack("<d", value).hex() for value in (120e6, 80e6, 100e6))
    indices: object = (1, 2, 0)
    payload: object = words
    if mutation == "bool_index":
        indices = (True, 2, 0)
    elif mutation == "duplicate_frequency":
        payload = (words[0], words[0], words[2])
        indices = (0, 1, 2)
    elif mutation == "wrong_permutation":
        indices = (2, 1, 0)
    elif mutation == "uppercase_hex":
        payload = (words[0].upper(), words[1], words[2])
    elif mutation == "short_hex":
        payload = (words[0][:15], words[1], words[2])
    elif mutation == "frequency_nan":
        payload = (struct.pack("<d", float("nan")).hex(), words[1], words[2])
    elif mutation == "frequency_nonpositive":
        payload = (struct.pack("<d", 0.0).hex(), words[1], words[2])
    elif mutation == "empty":
        indices = ()
        payload = ()
    else:
        payload = words[:2]
    with pytest.raises(ValueError):
        _ = frequency_permutation_bytes(
            source_indices=indices, input_frequency_words=payload
        )


def test_basis_profile_conversion_matches_independent_literal_bytes() -> None:
    export_expected = {
        "schema_version": "radiosim.native-basis-profile-conversion.v1",
        "algorithm": "pyradiosky_1_1_0_ne_iau_identity_v2",
        "direction": "export",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "signs": [1, 1, 1, 1],
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "frequency_action": "preserve",
        "pixel_action": "preserve",
        "units_action": "preserve_K_RJ",
        "storage_action": "preserve_f64le",
        "tensor_layout": "stokes_frequency_pixel",
    }
    import_expected = dict(export_expected)
    import_expected["direction"] = "import"
    import_expected["input_profile"] = "pyradiosky_1_1_0_file_ne_iau_v2"
    import_expected["output_profile"] = "radiosim_ne_iau_v1"
    export_actual = basis_profile_conversion_bytes(direction="export")
    import_actual = basis_profile_conversion_bytes(direction="import")
    assert export_actual == json.dumps(
        export_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert import_actual == json.dumps(
        import_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert export_actual != import_actual
    assert json.loads(export_actual)["signs"] == [1, 1, 1, 1]
    assert json.loads(export_actual)["stokes_axis_order"] == ["I", "Q", "U", "V"]


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_direction",
        "uppercase",
        "empty",
        "unknown",
        "bytes_direction",
        "whitespace",
    ],
)
def test_basis_profile_conversion_refuses_invalid_actual_input(mutation: str) -> None:
    payload: object = "export"
    if mutation == "bool_direction":
        payload = True
    elif mutation == "uppercase":
        payload = "Export"
    elif mutation == "empty":
        payload = ""
    elif mutation == "unknown":
        payload = "convert"
    elif mutation == "bytes_direction":
        payload = b"export"
    else:
        payload = "export "
    with pytest.raises(ValueError):
        _ = basis_profile_conversion_bytes(direction=payload)


def test_export_declaration_matches_independent_literal_bytes() -> None:
    expected = {
        "schema_version": "radiosim.native-export-declaration.v1",
        "parent_materialization_id": "33" * 32,
        "source_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
    }
    actual = export_declaration_bytes(parent_materialization_id="33" * 32)
    assert actual == json.dumps(
        expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert (
        hashlib.sha256(actual).hexdigest()
        == "78a64c17fd9e512aa839b55a2c9196626c992c2624711c9c7d8d7b55e284b09a"
    )
    # Symbolic digest-label oracle only; neither call authenticates a graph.
    assert export_declaration_bytes(parent_materialization_id="11" * 32) != actual


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_parent",
        "uppercase",
        "short",
        "invalid_hex",
        "bytes_parent",
        "empty",
        "whitespace",
    ],
)
def test_export_declaration_refuses_invalid_actual_input(mutation: str) -> None:
    payload: object = "33" * 32
    if mutation == "bool_parent":
        payload = True
    elif mutation == "uppercase":
        payload = "A" * 64
    elif mutation == "short":
        payload = "0" * 63
    elif mutation == "invalid_hex":
        payload = "g" * 64
    elif mutation == "bytes_parent":
        payload = b"33" * 32
    elif mutation == "empty":
        payload = ""
    else:
        payload = "33" * 32 + " "
    with pytest.raises(ValueError):
        _ = export_declaration_bytes(parent_materialization_id=payload)


def _sorted_child_owner() -> tuple[
    HealpixData, PolarizationMaterializationEvidence, TangentPolarizationFrame
]:
    maps = np.array(
        [[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [12.0, 22.0, 32.0]], dtype="<f8"
    )
    q_maps = np.array([[2.0, 0.0, 1.0], [2.1, 0.1, 1.1], [2.2, 0.2, 1.2]], dtype="<f8")
    u_maps = np.array(
        [[3.0, -1.0, 0.5], [3.1, -1.1, 0.6], [3.2, -1.2, 0.7]], dtype="<f8"
    )
    v_maps = np.array([[4.0, 5.0, 6.0], [4.1, 5.1, 6.1], [4.2, 5.2, 6.2]], dtype="<f8")
    owner = HealpixData(
        maps=maps,
        q_maps=q_maps,
        u_maps=u_maps,
        v_maps=v_maps,
        frequencies=np.array([120e6, 80e6, 100e6], dtype="<f8"),
        nside=1,
        hpx_inds=np.array([4, 0, 9], dtype="<i8"),
        coordinate_frame="icrs",
        ordering="ring",
        i_brightness_conversion="rayleigh-jeans",
    )
    frame = TangentPolarizationFrame.canonical("icrs")
    parent = complete_native_identity(
        owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
    )
    return owner, parent, frame


def test_sorted_child_matches_independent_literal_records() -> None:
    owner, parent, frame = _sorted_child_owner()
    outgoing = "aa" * 32
    metadata = json.dumps(
        {"schema_version": "radiosim.sorted-child-output-metadata.v1"},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    frequencies = (120e6, 80e6, 100e6)
    words = tuple(struct.pack("<d", value).hex() for value in frequencies)
    permutation_expected = {
        "schema_version": "radiosim.native-frequency-permutation.v1",
        "algorithm": "stable_frequency_sort_v1",
        "axis": "frequency",
        "source_indices": [1, 2, 0],
        "input_frequency_words": list(words),
        "output_frequency_words": [words[1], words[2], words[0]],
        "pixel_order": "preserve_physical_id_sequence",
        "arithmetic": "none",
    }
    permutation = json.dumps(
        permutation_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    declaration_expected = {
        "schema_version": "radiosim.native-export-declaration.v1",
        "parent_materialization_id": parent.record.materialization_id,
        "source_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
    }
    declaration = json.dumps(
        declaration_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    incoming = parent.record.output_payload_sha256
    operation = {
        "kind": "frequency_selection",
        "input_sha256": incoming,
        "output_sha256": outgoing,
        "parameters_sha256": hashlib.sha256(permutation).hexdigest(),
    }
    body = {
        "schema_version": "radiosim.polarization-materialization.v1",
        "component_kind": "healpix",
        "source_profile": "radiosim_ne_iau_v1",
        "declaration_origin": "inherited_normalized",
        "declaration_digest": hashlib.sha256(declaration).hexdigest(),
        "source_frame": "icrs",
        "output_frame": "icrs",
        "input_payload_sha256": incoming,
        "output_payload_sha256": outgoing,
        "operations": [operation],
        "parent_materialization_ids": [parent.record.materialization_id],
    }
    encoded = json.dumps(
        body,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    child_id = hashlib.sha256(
        b"RADIOSIM_POLARIZATION_MATERIALIZATION_V1\n"
        + struct.pack("<Q", len(encoded))
        + encoded
    ).hexdigest()
    actual = bind_sorted_canonical_child(
        owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        parent_evidence=parent,
        source_indices=(1, 2, 0),
        output_payload_sha256=outgoing,
        output_payload_metadata_json=metadata,
    )
    assert actual.declaration_json == declaration
    assert actual.operation_parameters_json == (permutation,)
    assert actual.record.materialization_id == child_id
    assert actual.record.declaration_origin == "inherited_normalized"
    assert actual.record.operations[0].kind == "frequency_selection"
    assert actual.record.parent_materialization_ids == (
        parent.record.materialization_id,
    )
    assert actual.transfer_evidence is None
    assert actual.parent_evidence is parent
    assert actual.input_payload_metadata_json == parent.payload_metadata_json
    assert actual.output_payload_metadata_json == metadata
    assert owner.polarization_materialization is None


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_owner",
        "bool_parent",
        "wrong_permutation",
        "uppercase_digest",
        "bytes_metadata",
        "planck",
        "missing_frame",
    ],
)
def test_sorted_child_refuses_invalid_actual_input(mutation: str) -> None:
    owner, parent, frame = _sorted_child_owner()
    kwargs: dict[str, object] = {
        "brightness_conversion": BrightnessConversion.RAYLEIGH_JEANS,
        "source_profile": "radiosim_ne_iau_v1",
        "tangent_frame": frame,
        "parent_evidence": parent,
        "source_indices": (1, 2, 0),
        "output_payload_sha256": "aa" * 32,
        "output_payload_metadata_json": b"{}",
    }
    target: object = owner
    if mutation == "bool_owner":
        target = True
    elif mutation == "bool_parent":
        kwargs["parent_evidence"] = True
    elif mutation == "wrong_permutation":
        kwargs["source_indices"] = (2, 1, 0)
    elif mutation == "uppercase_digest":
        kwargs["output_payload_sha256"] = "AA" * 32
    elif mutation == "bytes_metadata":
        kwargs["output_payload_metadata_json"] = True
    elif mutation == "planck":
        kwargs["brightness_conversion"] = BrightnessConversion.PLANCK
    else:
        kwargs["tangent_frame"] = None
    with pytest.raises(ValueError):
        _ = bind_sorted_canonical_child(target, **kwargs)


def _frequency_sorted_owner(
    owner: HealpixData, indices: tuple[int, ...]
) -> HealpixData:
    order = np.asarray(indices, dtype=np.int64)

    def take(array: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(array[order])

    assert owner.q_maps is not None
    assert owner.u_maps is not None
    assert owner.v_maps is not None
    return HealpixData(
        maps=take(owner.maps),
        q_maps=take(owner.q_maps),
        u_maps=take(owner.u_maps),
        v_maps=take(owner.v_maps),
        frequencies=take(owner.frequencies),
        nside=owner.nside,
        hpx_inds=owner.hpx_inds,
        coordinate_frame=owner.coordinate_frame,
        ordering=owner.ordering,
        i_brightness_conversion=owner.i_brightness_conversion,
    )


def _attach(
    owner: HealpixData,
    *,
    frame: TangentPolarizationFrame,
    evidence: PolarizationMaterializationEvidence | NativeChainEvidence,
) -> HealpixData:
    return HealpixData(
        maps=owner.maps,
        q_maps=owner.q_maps,
        u_maps=owner.u_maps,
        v_maps=owner.v_maps,
        frequencies=owner.frequencies,
        nside=owner.nside,
        hpx_inds=owner.hpx_inds,
        coordinate_frame=owner.coordinate_frame,
        ordering=owner.ordering,
        i_brightness_conversion=owner.i_brightness_conversion,
        tangent_polarization_frame=frame,
        polarization_materialization=evidence,
    )


def test_identity_attachment_dispatches_through_materialization_consumer() -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    assert attached.polarization_materialization is parent
    require_native_materialization(
        attached,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        expected=parent,
    )
    require_native_identity(
        attached,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        expected=parent,
    )


def test_sorted_child_attachment_replays_identity_parent_and_payload() -> None:
    owner, parent, frame = _sorted_child_owner()
    indices = (1, 2, 0)
    sorted_owner = _frequency_sorted_owner(owner, indices)
    payload = bind_healpix_payload(
        sorted_owner, brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS
    )
    child = bind_sorted_canonical_child(
        owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        parent_evidence=parent,
        source_indices=indices,
        output_payload_sha256=payload.payload_sha256,
        output_payload_metadata_json=payload.metadata_json,
    )
    attached = _attach(sorted_owner, frame=frame, evidence=child)
    assert attached.polarization_materialization is child
    require_native_materialization(
        attached,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        expected=child,
    )
    with pytest.raises(ValueError):
        require_native_identity(
            attached,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=frame,
            expected=parent,
        )
    with pytest.raises(ValueError):
        require_native_identity(
            attached,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=frame,
            expected=child,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "mutation",
    ["unsorted_owner", "mutated_maps", "planck_context", "bool_expected"],
)
def test_sorted_child_attachment_refuses_invalid_actual_input(mutation: str) -> None:
    owner, parent, frame = _sorted_child_owner()
    indices = (1, 2, 0)
    sorted_owner = _frequency_sorted_owner(owner, indices)
    payload = bind_healpix_payload(
        sorted_owner, brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS
    )
    child = bind_sorted_canonical_child(
        owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        parent_evidence=parent,
        source_indices=indices,
        output_payload_sha256=payload.payload_sha256,
        output_payload_metadata_json=payload.metadata_json,
    )
    with pytest.raises(ValueError):
        if mutation == "unsorted_owner":
            _ = _attach(owner, frame=frame, evidence=child)
        elif mutation == "mutated_maps":
            changed = sorted_owner.maps.copy()
            changed[0, 0] += 1
            _ = HealpixData(
                maps=changed,
                q_maps=sorted_owner.q_maps,
                u_maps=sorted_owner.u_maps,
                v_maps=sorted_owner.v_maps,
                frequencies=sorted_owner.frequencies,
                nside=sorted_owner.nside,
                hpx_inds=sorted_owner.hpx_inds,
                coordinate_frame="icrs",
                ordering="ring",
                i_brightness_conversion="rayleigh-jeans",
                tangent_polarization_frame=frame,
                polarization_materialization=child,
            )
        elif mutation == "planck_context":
            attached = _attach(sorted_owner, frame=frame, evidence=child)
            attached.validate_polarization_materialization(
                brightness_conversion=BrightnessConversion.PLANCK
            )
        else:
            require_native_materialization(
                sorted_owner,
                brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
                expected=True,
            )


def test_frequency_sorted_copy_matches_independent_literals() -> None:
    owner, _, _ = _sorted_child_owner()
    parent_maps = owner.maps.tobytes()
    parent_q = owner.q_maps.tobytes() if owner.q_maps is not None else b""
    parent_u = owner.u_maps.tobytes() if owner.u_maps is not None else b""
    parent_v = owner.v_maps.tobytes() if owner.v_maps is not None else b""
    parent_freq = owner.frequencies.tobytes()
    parent_ids = owner.hpx_inds.tobytes() if owner.hpx_inds is not None else b""
    copied = copy_frequency_sorted_healpix(owner)
    expected_i = np.array(
        [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]], dtype="<f8"
    )
    expected_q = np.array(
        [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]], dtype="<f8"
    )
    expected_u = np.array(
        [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]], dtype="<f8"
    )
    expected_v = np.array(
        [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]], dtype="<f8"
    )
    expected_freq = np.array([80e6, 100e6, 120e6], dtype="<f8")
    expected_ids = np.array([4, 0, 9], dtype="<i8")
    assert copied.q_maps is not None
    assert copied.u_maps is not None
    assert copied.v_maps is not None
    assert copied.hpx_inds is not None
    assert copied.maps.tobytes() == expected_i.tobytes()
    assert copied.q_maps.tobytes() == expected_q.tobytes()
    assert copied.u_maps.tobytes() == expected_u.tobytes()
    assert copied.v_maps.tobytes() == expected_v.tobytes()
    assert copied.frequencies.tobytes() == expected_freq.tobytes()
    assert copied.hpx_inds.tobytes() == expected_ids.tobytes()
    assert copied.polarization_materialization is None
    assert copied.tangent_polarization_frame is None
    assert owner.maps.tobytes() == parent_maps
    assert owner.q_maps is not None and owner.q_maps.tobytes() == parent_q
    assert owner.u_maps is not None and owner.u_maps.tobytes() == parent_u
    assert owner.v_maps is not None and owner.v_maps.tobytes() == parent_v
    assert owner.frequencies.tobytes() == parent_freq
    assert owner.hpx_inds is not None and owner.hpx_inds.tobytes() == parent_ids
    assert not np.shares_memory(copied.maps, owner.maps)
    assert not np.shares_memory(copied.frequencies, owner.frequencies)


@pytest.mark.parametrize(
    "mutation",
    ["bool_owner", "missing_q", "planck", "galactic", "nest", "dense"],
)
def test_frequency_sorted_copy_refuses_invalid_actual_input(mutation: str) -> None:
    owner, _, _ = _sorted_child_owner()
    target: object = owner
    if mutation == "bool_owner":
        target = True
    elif mutation == "missing_q":
        target = HealpixData(
            maps=owner.maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "planck":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="planck",
        )
    elif mutation == "galactic":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="galactic",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "nest":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="nest",
            i_brightness_conversion="rayleigh-jeans",
        )
    else:
        dense_i = np.zeros((3, 12), dtype="<f8")
        dense_q = np.zeros((3, 12), dtype="<f8")
        dense_u = np.zeros((3, 12), dtype="<f8")
        dense_v = np.zeros((3, 12), dtype="<f8")
        dense_i[:, :3] = owner.maps
        dense_q[:, :3] = owner.q_maps
        dense_u[:, :3] = owner.u_maps
        dense_v[:, :3] = owner.v_maps
        target = HealpixData(
            maps=dense_i,
            q_maps=dense_q,
            u_maps=dense_u,
            v_maps=dense_v,
            frequencies=owner.frequencies,
            nside=1,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    with pytest.raises(ValueError):
        _ = copy_frequency_sorted_healpix(target)


def _frequency_sorted_unbound_owner() -> HealpixData:
    return HealpixData(
        maps=np.array(
            [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]], dtype="<f8"
        ),
        q_maps=np.array(
            [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]], dtype="<f8"
        ),
        u_maps=np.array(
            [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]], dtype="<f8"
        ),
        v_maps=np.array(
            [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]], dtype="<f8"
        ),
        frequencies=np.array([80e6, 100e6, 120e6], dtype="<f8"),
        nside=1,
        hpx_inds=np.array([4, 0, 9], dtype="<i8"),
        coordinate_frame="icrs",
        ordering="ring",
        i_brightness_conversion="rayleigh-jeans",
    )


def test_sorted_copy_matches_independent_literals() -> None:
    owner = _frequency_sorted_unbound_owner()
    parent_maps = owner.maps.tobytes()
    parent_q = owner.q_maps.tobytes() if owner.q_maps is not None else b""
    parent_u = owner.u_maps.tobytes() if owner.u_maps is not None else b""
    parent_v = owner.v_maps.tobytes() if owner.v_maps is not None else b""
    parent_freq = owner.frequencies.tobytes()
    parent_ids = owner.hpx_inds.tobytes() if owner.hpx_inds is not None else b""
    adapted = copy_sorted_healpix_for_pyradiosky(owner)
    # The file stores IAU U unchanged (profile signs [1, 1, 1, 1]).
    expected_u = np.array(
        [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]], dtype="<f8"
    )
    assert adapted.q_maps is not None
    assert adapted.u_maps is not None
    assert adapted.v_maps is not None
    assert adapted.hpx_inds is not None
    assert adapted.maps.tobytes() == parent_maps
    assert adapted.q_maps.tobytes() == parent_q
    assert adapted.u_maps.tobytes() == expected_u.tobytes()
    assert adapted.v_maps.tobytes() == parent_v
    assert adapted.frequencies.tobytes() == parent_freq
    assert adapted.hpx_inds.tobytes() == parent_ids
    assert adapted.polarization_materialization is None
    assert adapted.tangent_polarization_frame is None
    assert owner.maps.tobytes() == parent_maps
    assert owner.q_maps is not None and owner.q_maps.tobytes() == parent_q
    assert owner.u_maps is not None and owner.u_maps.tobytes() == parent_u
    assert owner.v_maps is not None and owner.v_maps.tobytes() == parent_v
    assert owner.frequencies.tobytes() == parent_freq
    assert owner.hpx_inds is not None and owner.hpx_inds.tobytes() == parent_ids
    assert not np.shares_memory(adapted.u_maps, owner.u_maps)


def test_sorted_copy_keeps_signed_zero_word() -> None:
    owner = HealpixData(
        maps=np.array([[10.0]], dtype="<f8"),
        q_maps=np.array([[2.0]], dtype="<f8"),
        u_maps=np.array([[0.0]], dtype="<f8"),
        v_maps=np.array([[4.0]], dtype="<f8"),
        frequencies=np.array([80e6], dtype="<f8"),
        nside=1,
        hpx_inds=np.array([4], dtype="<i8"),
        coordinate_frame="icrs",
        ordering="ring",
        i_brightness_conversion="rayleigh-jeans",
    )
    adapted = copy_sorted_healpix_for_pyradiosky(owner)
    expected_u = np.array([[0.0]], dtype="<f8")
    assert adapted.u_maps is not None
    assert adapted.u_maps.tobytes() == expected_u.tobytes()
    assert owner.u_maps is not None
    assert owner.u_maps.tobytes() == np.array([[0.0]], dtype="<f8").tobytes()
    assert not np.shares_memory(adapted.u_maps, owner.u_maps)


@pytest.mark.parametrize(
    "mutation",
    ["bool_owner", "missing_q", "planck", "galactic", "nest", "dense", "unsorted"],
)
def test_sorted_copy_refuses_invalid_actual_input(mutation: str) -> None:
    owner = _frequency_sorted_unbound_owner()
    target: object = owner
    if mutation == "bool_owner":
        target = True
    elif mutation == "missing_q":
        target = HealpixData(
            maps=owner.maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "planck":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="planck",
        )
    elif mutation == "galactic":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="galactic",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "nest":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="nest",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "dense":
        dense_i = np.zeros((3, 12), dtype="<f8")
        dense_q = np.zeros((3, 12), dtype="<f8")
        dense_u = np.zeros((3, 12), dtype="<f8")
        dense_v = np.zeros((3, 12), dtype="<f8")
        dense_i[:, :3] = owner.maps
        dense_q[:, :3] = owner.q_maps
        dense_u[:, :3] = owner.u_maps
        dense_v[:, :3] = owner.v_maps
        target = HealpixData(
            maps=dense_i,
            q_maps=dense_q,
            u_maps=dense_u,
            v_maps=dense_v,
            frequencies=owner.frequencies,
            nside=1,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    else:
        unsorted, _, _ = _sorted_child_owner()
        target = unsorted
    with pytest.raises(ValueError):
        _ = copy_sorted_healpix_for_pyradiosky(target)


def _pyradiosky_sorted_owner() -> HealpixData:
    return HealpixData(
        maps=np.array(
            [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]], dtype="<f8"
        ),
        q_maps=np.array(
            [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]], dtype="<f8"
        ),
        u_maps=np.array(
            [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]], dtype="<f8"
        ),
        v_maps=np.array(
            [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]], dtype="<f8"
        ),
        frequencies=np.array([80e6, 100e6, 120e6], dtype="<f8"),
        nside=1,
        hpx_inds=np.array([4, 0, 9], dtype="<i8"),
        coordinate_frame="icrs",
        ordering="ring",
        i_brightness_conversion="rayleigh-jeans",
    )


def test_pyradiosky_pack_matches_independent_literals() -> None:
    owner = _pyradiosky_sorted_owner()
    parent_maps = owner.maps.tobytes()
    parent_q = owner.q_maps.tobytes() if owner.q_maps is not None else b""
    parent_u = owner.u_maps.tobytes() if owner.u_maps is not None else b""
    parent_v = owner.v_maps.tobytes() if owner.v_maps is not None else b""
    parent_freq = owner.frequencies.tobytes()
    parent_ids = owner.hpx_inds.tobytes() if owner.hpx_inds is not None else b""
    payload = pack_sorted_pyradiosky_stokes(owner)
    expected_stokes = np.array(
        [
            [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]],
            [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]],
            [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]],
            [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]],
        ],
        dtype="<f8",
    )
    expected_freq = np.array([80e6, 100e6, 120e6], dtype="<f8")
    expected_ids = np.array([4, 0, 9], dtype="<i8")
    assert payload.stokes.tobytes() == expected_stokes.tobytes()
    assert payload.frequencies.tobytes() == expected_freq.tobytes()
    assert payload.pixel_ids.tobytes() == expected_ids.tobytes()
    assert (
        payload.stokes[:, 2, 0].tobytes()
        == np.array([10.0, 2.0, 3.0, 4.0], dtype="<f8").tobytes()
    )
    assert payload.profile == "pyradiosky_1_1_0_file_ne_iau_v2"
    assert payload.nside == 1
    metadata = {
        "schema_version": "radiosim.pyradiosky-healpix-payload-metadata.v1",
        "profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "component_type": "healpix",
        "spectral_type": "full",
        "coordinate_frame": "icrs",
        "ordering": "ring",
        "nside": 1,
        "units": {"frequencies": "Hz", "pixel_ids": "1", "stokes": "K"},
        "brightness_conversion": "rayleigh-jeans",
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "arrays": [
            {"name": "frequencies", "dtype": "<f8", "shape": [3], "byte_count": 24},
            {"name": "pixel_ids", "dtype": "<i8", "shape": [3], "byte_count": 24},
            {"name": "stokes", "dtype": "<f8", "shape": [4, 3, 3], "byte_count": 288},
        ],
    }
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    preimage = b"RADIOSIM_PYRADIOSKY_HEALPIX_PAYLOAD_V1\n"
    for value in (
        encoded,
        expected_freq.tobytes(),
        expected_ids.tobytes(),
        expected_stokes.tobytes(),
    ):
        preimage += struct.pack("<Q", len(value)) + value
    binding = bind_serialized_native(payload)
    assert binding.metadata_json == encoded
    assert binding.payload_sha256 == hashlib.sha256(preimage).hexdigest()
    assert binding.preimage_byte_count == len(preimage)
    assert owner.maps.tobytes() == parent_maps
    assert owner.q_maps is not None and owner.q_maps.tobytes() == parent_q
    assert owner.u_maps is not None and owner.u_maps.tobytes() == parent_u
    assert owner.v_maps is not None and owner.v_maps.tobytes() == parent_v
    assert owner.frequencies.tobytes() == parent_freq
    assert owner.hpx_inds is not None and owner.hpx_inds.tobytes() == parent_ids
    assert not np.shares_memory(payload.stokes, owner.maps)


@pytest.mark.parametrize(
    "mutation",
    ["bool_owner", "missing_q", "planck", "galactic", "nest", "dense", "unsorted"],
)
def test_pyradiosky_pack_refuses_invalid_actual_input(mutation: str) -> None:
    owner = _pyradiosky_sorted_owner()
    target: object = owner
    if mutation == "bool_owner":
        target = True
    elif mutation == "missing_q":
        target = HealpixData(
            maps=owner.maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "planck":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="planck",
        )
    elif mutation == "galactic":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="galactic",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "nest":
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="nest",
            i_brightness_conversion="rayleigh-jeans",
        )
    elif mutation == "dense":
        dense_i = np.zeros((3, 12), dtype="<f8")
        dense_q = np.zeros((3, 12), dtype="<f8")
        dense_u = np.zeros((3, 12), dtype="<f8")
        dense_v = np.zeros((3, 12), dtype="<f8")
        dense_i[:, :3] = owner.maps
        dense_q[:, :3] = owner.q_maps
        dense_u[:, :3] = owner.u_maps
        dense_v[:, :3] = owner.v_maps
        target = HealpixData(
            maps=dense_i,
            q_maps=dense_q,
            u_maps=dense_u,
            v_maps=dense_v,
            frequencies=owner.frequencies,
            nside=1,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    else:
        unsorted, _, _ = _sorted_child_owner()
        target = unsorted
    with pytest.raises(ValueError):
        _ = pack_sorted_pyradiosky_stokes(target)


def _pyradiosky_payload() -> SerializedNativePayload:
    arrays = (
        np.array([80e6, 100e6, 120e6], dtype="<f8"),
        np.array([4, 0, 9], dtype="<i8"),
        np.array(
            [
                [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]],
                [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]],
                [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]],
                [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]],
            ],
            dtype="<f8",
        ),
    )
    for array in arrays:
        array.flags.writeable = False
    return SerializedNativePayload(
        1,
        *arrays,
        "pyradiosky_1_1_0_file_ne_iau_v2",
        "icrs",
        "ring",
        "healpix",
        "full",
        "Hz",
        "K",
        "rayleigh-jeans",
    )


def test_pyradiosky_wrap_matches_independent_literals() -> None:
    payload = _pyradiosky_payload()
    parent_freq = payload.frequencies.tobytes()
    parent_ids = payload.pixel_ids.tobytes()
    parent_stokes = payload.stokes.tobytes()
    owner = wrap_packed_pyradiosky_stokes(payload)
    expected_stokes = np.array(
        [
            [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]],
            [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]],
            [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]],
            [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]],
        ],
        dtype="<f8",
    )
    expected_freq = np.array([80e6, 100e6, 120e6], dtype="<f8")
    expected_ids = np.array([4, 0, 9], dtype="<i8")
    assert type(owner).__module__ == "pyradiosky.skymodel"
    assert type(owner).__name__ == "SkyModel"
    observed_stokes = _named(_named(owner, "stokes"), "value")
    observed_freq = _named(_named(owner, "freq_array"), "value")
    observed_ids = _named(owner, "hpx_inds")
    assert observed_stokes.tobytes() == expected_stokes.tobytes()
    assert observed_freq.tobytes() == expected_freq.tobytes()
    assert observed_ids.tobytes() == expected_ids.tobytes()
    assert (
        observed_stokes[:, 2, 0].tobytes()
        == np.array([10.0, 2.0, 3.0, 4.0], dtype="<f8").tobytes()
    )
    assert _named(owner, "nside") == 1
    assert _named(owner, "hpx_order") == "ring"
    assert _named(owner, "frame") == "icrs"
    assert _named(owner, "component_type") == "healpix"
    assert _named(owner, "spectral_type") == "full"
    metadata = {
        "schema_version": "radiosim.pyradiosky-healpix-payload-metadata.v1",
        "profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "component_type": "healpix",
        "spectral_type": "full",
        "coordinate_frame": "icrs",
        "ordering": "ring",
        "nside": 1,
        "units": {"frequencies": "Hz", "pixel_ids": "1", "stokes": "K"},
        "brightness_conversion": "rayleigh-jeans",
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "arrays": [
            {"name": "frequencies", "dtype": "<f8", "shape": [3], "byte_count": 24},
            {"name": "pixel_ids", "dtype": "<i8", "shape": [3], "byte_count": 24},
            {"name": "stokes", "dtype": "<f8", "shape": [4, 3, 3], "byte_count": 288},
        ],
    }
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    preimage = b"RADIOSIM_PYRADIOSKY_HEALPIX_PAYLOAD_V1\n"
    for value in (
        encoded,
        expected_freq.tobytes(),
        expected_ids.tobytes(),
        expected_stokes.tobytes(),
    ):
        preimage += struct.pack("<Q", len(value)) + value
    binding = bind_serialized_native(payload)
    assert binding.metadata_json == encoded
    assert binding.payload_sha256 == hashlib.sha256(preimage).hexdigest()
    require_bound_pyradiosky_endpoint(owner, payload)
    assert payload.frequencies.tobytes() == parent_freq
    assert payload.pixel_ids.tobytes() == parent_ids
    assert payload.stokes.tobytes() == parent_stokes
    assert not np.shares_memory(observed_stokes, payload.stokes)
    assert not np.shares_memory(observed_freq, payload.frequencies)
    assert not np.shares_memory(observed_ids, payload.pixel_ids)


def test_pyradiosky_bound_endpoint_refuses_constructor_mutation() -> None:
    payload = _pyradiosky_payload()
    parent_stokes = payload.stokes.tobytes()
    owner = wrap_packed_pyradiosky_stokes(payload)
    _named(_named(owner, "stokes"), "value")[2, 2, 0] = 99.0
    with pytest.raises(ValueError):
        require_bound_pyradiosky_endpoint(owner, payload)
    assert payload.stokes.tobytes() == parent_stokes


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_payload",
        "profile",
        "context",
        "galactic",
        "nest",
        "frequency_order",
        "writeable",
    ],
)
def test_pyradiosky_wrap_refuses_invalid_actual_input(mutation: str) -> None:
    payload = _pyradiosky_payload()
    target: object = payload
    if mutation == "bool_payload":
        target = True
    elif mutation == "profile":
        target = replace(payload, profile="radiosim_ne_iau_v1")
    elif mutation == "context":
        target = replace(payload, brightness_conversion="planck")
    elif mutation == "galactic":
        target = replace(payload, coordinate_frame="galactic")
    elif mutation == "nest":
        target = replace(payload, ordering="nest")
    elif mutation == "frequency_order":
        array = payload.frequencies.copy()
        array[:] = [120e6, 100e6, 80e6]
        array.flags.writeable = False
        target = replace(payload, frequencies=array)
    else:
        array = payload.stokes.copy()
        target = replace(payload, stokes=array)
    with pytest.raises(ValueError):
        _ = wrap_packed_pyradiosky_stokes(target)


def _sorted_child_evidence() -> NativeChainEvidence:
    owner, parent, frame = _sorted_child_owner()
    outgoing = "aa" * 32
    metadata = json.dumps(
        {"schema_version": "radiosim.sorted-child-output-metadata.v1"},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return bind_sorted_canonical_child(
        owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        parent_evidence=parent,
        source_indices=(1, 2, 0),
        output_payload_sha256=outgoing,
        output_payload_metadata_json=metadata,
    )


def _independent_e_digest() -> tuple[str, bytes]:
    # The file holds IAU U unchanged: the same words as the sorted child P1.
    expected_stokes = np.array(
        [
            [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]],
            [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]],
            [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]],
            [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]],
        ],
        dtype="<f8",
    )
    expected_freq = np.array([80e6, 100e6, 120e6], dtype="<f8")
    expected_ids = np.array([4, 0, 9], dtype="<i8")
    metadata = {
        "schema_version": "radiosim.pyradiosky-healpix-payload-metadata.v1",
        "profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "component_type": "healpix",
        "spectral_type": "full",
        "coordinate_frame": "icrs",
        "ordering": "ring",
        "nside": 1,
        "units": {"frequencies": "Hz", "pixel_ids": "1", "stokes": "K"},
        "brightness_conversion": "rayleigh-jeans",
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "arrays": [
            {"name": "frequencies", "dtype": "<f8", "shape": [3], "byte_count": 24},
            {"name": "pixel_ids", "dtype": "<i8", "shape": [3], "byte_count": 24},
            {"name": "stokes", "dtype": "<f8", "shape": [4, 3, 3], "byte_count": 288},
        ],
    }
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    preimage = b"RADIOSIM_PYRADIOSKY_HEALPIX_PAYLOAD_V1\n"
    for value in (
        encoded,
        expected_freq.tobytes(),
        expected_ids.tobytes(),
        expected_stokes.tobytes(),
    ):
        preimage += struct.pack("<Q", len(value)) + value
    return hashlib.sha256(preimage).hexdigest(), encoded


def test_native_pyradiosky_export_matches_independent_transfer() -> None:
    payload = _pyradiosky_payload()
    parent_stokes = payload.stokes.tobytes()
    owner = wrap_packed_pyradiosky_stokes(payload)
    child = _sorted_child_evidence()
    e_digest, e_metadata = _independent_e_digest()
    parameters_expected = {
        "schema_version": "radiosim.native-basis-profile-conversion.v1",
        "algorithm": "pyradiosky_1_1_0_ne_iau_identity_v2",
        "direction": "export",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "signs": [1, 1, 1, 1],
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "frequency_action": "preserve",
        "pixel_action": "preserve",
        "units_action": "preserve_K_RJ",
        "storage_action": "preserve_f64le",
        "tensor_layout": "stokes_frequency_pixel",
    }
    parameters = json.dumps(
        parameters_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    nine = {
        "schema_version": "radiosim.native-pyradiosky-transfer.v1",
        "component_kind": "healpix",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "parent_materialization_id": child.record.materialization_id,
        "input_payload_sha256": child.record.output_payload_sha256,
        "output_payload_sha256": e_digest,
        "operation": {
            "kind": "basis_profile_conversion",
            "input_sha256": child.record.output_payload_sha256,
            "output_sha256": e_digest,
            "parameters_sha256": hashlib.sha256(parameters).hexdigest(),
        },
    }
    encoded = json.dumps(
        nine,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    preimage = (
        b"RADIOSIM_NATIVE_PYRADIOSKY_TRANSFER_V1\n"
        + struct.pack("<Q", len(encoded))
        + encoded
    )
    transfer_id = hashlib.sha256(preimage).hexdigest()
    export = bind_native_pyradiosky_export(owner, payload, child)
    assert type(export) is NativePyradioskyExport
    assert export.model is owner
    evidence = export.evidence
    assert type(evidence) is NativeTransferEvidence
    assert evidence.parent_evidence is child
    assert evidence.parameters_json == parameters
    assert evidence.output_payload_metadata_json == e_metadata
    assert evidence.input_payload_metadata_json == child.output_payload_metadata_json
    assert evidence.record.transfer_id == transfer_id
    assert evidence.record.output_payload_sha256 == e_digest
    assert evidence.record.input_payload_sha256 == "aa" * 32
    assert evidence.record.parent_materialization_id == child.record.materialization_id
    require_native_export(export)
    assert payload.stokes.tobytes() == parent_stokes


def test_native_export_refuses_constructor_mutation() -> None:
    payload = _pyradiosky_payload()
    parent_stokes = payload.stokes.tobytes()
    owner = wrap_packed_pyradiosky_stokes(payload)
    export = bind_native_pyradiosky_export(owner, payload, _sorted_child_evidence())
    _named(_named(export.model, "stokes"), "value")[2, 2, 0] = 99.0
    with pytest.raises(ValueError):
        require_native_export(export)
    assert payload.stokes.tobytes() == parent_stokes


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_owner",
        "bool_payload",
        "bool_parent",
        "identity_parent",
        "transfer_already_set",
        "mutated_model",
        "wrong_profile",
    ],
)
def test_native_pyradiosky_export_refuses_invalid_actual_input(mutation: str) -> None:
    payload = _pyradiosky_payload()
    owner: object = wrap_packed_pyradiosky_stokes(payload)
    child: object = _sorted_child_evidence()
    target: object = payload
    if mutation == "bool_owner":
        owner = True
    elif mutation == "bool_payload":
        target = True
    elif mutation == "bool_parent":
        child = True
    elif mutation == "identity_parent":
        _, parent, _ = _sorted_child_owner()
        child = parent
    elif mutation == "transfer_already_set":
        assert type(child) is NativeChainEvidence
        child = NativeChainEvidence(
            child.record,
            child.tangent_frame,
            child.declaration_json,
            child.operation_parameters_json,
            child.input_payload_metadata_json,
            child.output_payload_metadata_json,
            child.brightness_conversion,
            child.parent_evidence,
            True,
        )
    elif mutation == "mutated_model":
        _named(_named(owner, "stokes"), "value")[2, 2, 0] = 99.0
    else:
        target = replace(payload, profile="radiosim_ne_iau_v1")
    with pytest.raises(ValueError):
        _ = bind_native_pyradiosky_export(owner, target, child)


def _independent_p1_digest() -> tuple[str, bytes]:
    expected_i = np.array(
        [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0], [10.0, 20.0, 30.0]], dtype="<f8"
    )
    expected_q = np.array(
        [[2.1, 0.1, 1.1], [2.2, 0.2, 1.2], [2.0, 0.0, 1.0]], dtype="<f8"
    )
    expected_u = np.array(
        [[3.1, -1.1, 0.6], [3.2, -1.2, 0.7], [3.0, -1.0, 0.5]], dtype="<f8"
    )
    expected_v = np.array(
        [[4.1, 5.1, 6.1], [4.2, 5.2, 6.2], [4.0, 5.0, 6.0]], dtype="<f8"
    )
    expected_freq = np.array([80e6, 100e6, 120e6], dtype="<f8")
    expected_ids = np.array([4, 0, 9], dtype="<i8")
    names = ["frequencies", "pixel_ids", "I", "Q", "U", "V"]
    arrays = (
        expected_freq,
        expected_ids,
        expected_i,
        expected_q,
        expected_u,
        expected_v,
    )
    descriptors = [
        {
            "name": name,
            "present": True,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "byte_count": array.nbytes,
        }
        for name, array in zip(names, arrays, strict=True)
    ]
    metadata = {
        "schema_version": "radiosim.polarization-payload-metadata.v1",
        "component_kind": "healpix",
        "coordinate_frame": "icrs",
        "ordering": "ring",
        "nside": 1,
        "units": dict(zip(names, ["Hz", "1", "K", "K", "K", "K"], strict=True)),
        "conversion": {
            "sky_I": "rayleigh-jeans",
            "map_I": "rayleigh-jeans",
            "map_Q": "rayleigh-jeans",
            "map_U": "rayleigh-jeans",
            "map_V": "rayleigh-jeans",
            "effective_Q": "rayleigh-jeans",
            "effective_U": "rayleigh-jeans",
            "effective_V": "rayleigh-jeans",
        },
        "arrays": descriptors,
    }
    encoded = json.dumps(
        metadata,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    preimage = b"RADIOSIM_POLARIZATION_PAYLOAD_V1\n" + struct.pack("<Q", len(encoded))
    preimage += encoded
    for array in arrays:
        blob = array.tobytes()
        preimage += struct.pack("<Q", len(blob)) + blob
    return hashlib.sha256(preimage).hexdigest(), encoded


def test_native_export_factory_matches_independent_transfer() -> None:
    owner, parent, frame = _sorted_child_owner()
    parent_maps = owner.maps.tobytes()
    assert owner.q_maps is not None and owner.u_maps is not None
    assert owner.v_maps is not None and owner.hpx_inds is not None
    parent_q = owner.q_maps.tobytes()
    parent_u = owner.u_maps.tobytes()
    parent_v = owner.v_maps.tobytes()
    parent_freq = owner.frequencies.tobytes()
    parent_ids = owner.hpx_inds.tobytes()
    p1_digest, p1_metadata = _independent_p1_digest()
    e_digest, e_metadata = _independent_e_digest()
    frequencies = (120e6, 80e6, 100e6)
    words = tuple(struct.pack("<d", value).hex() for value in frequencies)
    permutation_expected = {
        "schema_version": "radiosim.native-frequency-permutation.v1",
        "algorithm": "stable_frequency_sort_v1",
        "axis": "frequency",
        "source_indices": [1, 2, 0],
        "input_frequency_words": list(words),
        "output_frequency_words": [words[1], words[2], words[0]],
        "pixel_order": "preserve_physical_id_sequence",
        "arithmetic": "none",
    }
    permutation = json.dumps(
        permutation_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    declaration_expected = {
        "schema_version": "radiosim.native-export-declaration.v1",
        "parent_materialization_id": parent.record.materialization_id,
        "source_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
    }
    declaration = json.dumps(
        declaration_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    incoming = parent.record.output_payload_sha256
    operation = {
        "kind": "frequency_selection",
        "input_sha256": incoming,
        "output_sha256": p1_digest,
        "parameters_sha256": hashlib.sha256(permutation).hexdigest(),
    }
    body = {
        "schema_version": "radiosim.polarization-materialization.v1",
        "component_kind": "healpix",
        "source_profile": "radiosim_ne_iau_v1",
        "declaration_origin": "inherited_normalized",
        "declaration_digest": hashlib.sha256(declaration).hexdigest(),
        "source_frame": "icrs",
        "output_frame": "icrs",
        "input_payload_sha256": incoming,
        "output_payload_sha256": p1_digest,
        "operations": [operation],
        "parent_materialization_ids": [parent.record.materialization_id],
    }
    encoded = json.dumps(
        body,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    child_id = hashlib.sha256(
        b"RADIOSIM_POLARIZATION_MATERIALIZATION_V1\n"
        + struct.pack("<Q", len(encoded))
        + encoded
    ).hexdigest()
    parameters_expected = {
        "schema_version": "radiosim.native-basis-profile-conversion.v1",
        "algorithm": "pyradiosky_1_1_0_ne_iau_identity_v2",
        "direction": "export",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "signs": [1, 1, 1, 1],
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "frequency_action": "preserve",
        "pixel_action": "preserve",
        "units_action": "preserve_K_RJ",
        "storage_action": "preserve_f64le",
        "tensor_layout": "stokes_frequency_pixel",
    }
    parameters = json.dumps(
        parameters_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    nine = {
        "schema_version": "radiosim.native-pyradiosky-transfer.v1",
        "component_kind": "healpix",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "parent_materialization_id": child_id,
        "input_payload_sha256": p1_digest,
        "output_payload_sha256": e_digest,
        "operation": {
            "kind": "basis_profile_conversion",
            "input_sha256": p1_digest,
            "output_sha256": e_digest,
            "parameters_sha256": hashlib.sha256(parameters).hexdigest(),
        },
    }
    nine_encoded = json.dumps(
        nine,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    transfer_id = hashlib.sha256(
        b"RADIOSIM_NATIVE_PYRADIOSKY_TRANSFER_V1\n"
        + struct.pack("<Q", len(nine_encoded))
        + nine_encoded
    ).hexdigest()
    export = build_native_export(
        owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        parent_evidence=parent,
    )
    assert type(export) is NativePyradioskyExport
    evidence = export.evidence
    assert type(evidence) is NativeTransferEvidence
    assert type(evidence.parent_evidence) is NativeChainEvidence
    assert evidence.parent_evidence.record.materialization_id == child_id
    assert evidence.parent_evidence.output_payload_metadata_json == p1_metadata
    assert evidence.input_payload_metadata_json == p1_metadata
    assert evidence.output_payload_metadata_json == e_metadata
    assert evidence.parameters_json == parameters
    assert evidence.record.transfer_id == transfer_id
    assert evidence.record.input_payload_sha256 == p1_digest
    assert evidence.record.output_payload_sha256 == e_digest
    assert evidence.record.parent_materialization_id == child_id
    require_native_export(export)
    assert owner.maps.tobytes() == parent_maps
    assert owner.q_maps.tobytes() == parent_q
    assert owner.u_maps.tobytes() == parent_u
    assert owner.v_maps.tobytes() == parent_v
    assert owner.frequencies.tobytes() == parent_freq
    assert owner.hpx_inds.tobytes() == parent_ids


def test_native_export_factory_refuses_constructor_mutation() -> None:
    owner, parent, frame = _sorted_child_owner()
    parent_u = owner.u_maps.tobytes() if owner.u_maps is not None else b""
    export = build_native_export(
        owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        parent_evidence=parent,
    )
    _named(_named(export.model, "stokes"), "value")[2, 2, 0] = 99.0
    with pytest.raises(ValueError):
        require_native_export(export)
    assert owner.u_maps is not None and owner.u_maps.tobytes() == parent_u


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_owner",
        "bool_parent",
        "chain_parent",
        "planck",
        "missing_frame",
        "missing_q",
        "galactic",
    ],
)
def test_native_export_factory_refuses_invalid_actual_input(mutation: str) -> None:
    owner, parent, frame = _sorted_child_owner()
    target: object = owner
    conversion: object = BrightnessConversion.RAYLEIGH_JEANS
    profile: object = "radiosim_ne_iau_v1"
    tangent: object = frame
    evidence: object = parent
    if mutation == "bool_owner":
        target = True
    elif mutation == "bool_parent":
        evidence = True
    elif mutation == "chain_parent":
        evidence = _sorted_child_evidence()
    elif mutation == "planck":
        conversion = BrightnessConversion.PLANCK
    elif mutation == "missing_frame":
        tangent = None
    elif mutation == "missing_q":
        target = HealpixData(
            maps=owner.maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    else:
        target = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="galactic",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
    with pytest.raises(ValueError):
        _ = build_native_export(
            target,
            brightness_conversion=conversion,
            source_profile=profile,
            tangent_frame=tangent,
            parent_evidence=evidence,
        )


def test_native_materialization_export_matches_independent_transfer() -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    parent_maps = attached.maps.tobytes()
    assert attached.q_maps is not None and attached.u_maps is not None
    assert attached.v_maps is not None and attached.hpx_inds is not None
    parent_q = attached.q_maps.tobytes()
    parent_u = attached.u_maps.tobytes()
    parent_v = attached.v_maps.tobytes()
    parent_freq = attached.frequencies.tobytes()
    parent_ids = attached.hpx_inds.tobytes()
    p1_digest, p1_metadata = _independent_p1_digest()
    e_digest, e_metadata = _independent_e_digest()
    frequencies = (120e6, 80e6, 100e6)
    words = tuple(struct.pack("<d", value).hex() for value in frequencies)
    permutation_expected = {
        "schema_version": "radiosim.native-frequency-permutation.v1",
        "algorithm": "stable_frequency_sort_v1",
        "axis": "frequency",
        "source_indices": [1, 2, 0],
        "input_frequency_words": list(words),
        "output_frequency_words": [words[1], words[2], words[0]],
        "pixel_order": "preserve_physical_id_sequence",
        "arithmetic": "none",
    }
    permutation = json.dumps(
        permutation_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    declaration_expected = {
        "schema_version": "radiosim.native-export-declaration.v1",
        "parent_materialization_id": parent.record.materialization_id,
        "source_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
    }
    declaration = json.dumps(
        declaration_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    incoming = parent.record.output_payload_sha256
    operation = {
        "kind": "frequency_selection",
        "input_sha256": incoming,
        "output_sha256": p1_digest,
        "parameters_sha256": hashlib.sha256(permutation).hexdigest(),
    }
    body = {
        "schema_version": "radiosim.polarization-materialization.v1",
        "component_kind": "healpix",
        "source_profile": "radiosim_ne_iau_v1",
        "declaration_origin": "inherited_normalized",
        "declaration_digest": hashlib.sha256(declaration).hexdigest(),
        "source_frame": "icrs",
        "output_frame": "icrs",
        "input_payload_sha256": incoming,
        "output_payload_sha256": p1_digest,
        "operations": [operation],
        "parent_materialization_ids": [parent.record.materialization_id],
    }
    encoded = json.dumps(
        body,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    child_id = hashlib.sha256(
        b"RADIOSIM_POLARIZATION_MATERIALIZATION_V1\n"
        + struct.pack("<Q", len(encoded))
        + encoded
    ).hexdigest()
    parameters_expected = {
        "schema_version": "radiosim.native-basis-profile-conversion.v1",
        "algorithm": "pyradiosky_1_1_0_ne_iau_identity_v2",
        "direction": "export",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "signs": [1, 1, 1, 1],
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "frequency_action": "preserve",
        "pixel_action": "preserve",
        "units_action": "preserve_K_RJ",
        "storage_action": "preserve_f64le",
        "tensor_layout": "stokes_frequency_pixel",
    }
    parameters = json.dumps(
        parameters_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    nine = {
        "schema_version": "radiosim.native-pyradiosky-transfer.v1",
        "component_kind": "healpix",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "parent_materialization_id": child_id,
        "input_payload_sha256": p1_digest,
        "output_payload_sha256": e_digest,
        "operation": {
            "kind": "basis_profile_conversion",
            "input_sha256": p1_digest,
            "output_sha256": e_digest,
            "parameters_sha256": hashlib.sha256(parameters).hexdigest(),
        },
    }
    nine_encoded = json.dumps(
        nine,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    transfer_id = hashlib.sha256(
        b"RADIOSIM_NATIVE_PYRADIOSKY_TRANSFER_V1\n"
        + struct.pack("<Q", len(nine_encoded))
        + nine_encoded
    ).hexdigest()
    export = to_pyradiosky_with_materialization(attached)
    assert type(export) is NativePyradioskyExport
    evidence = export.evidence
    assert type(evidence) is NativeTransferEvidence
    assert type(evidence.parent_evidence) is NativeChainEvidence
    assert evidence.parent_evidence.record.materialization_id == child_id
    assert evidence.parent_evidence.output_payload_metadata_json == p1_metadata
    assert evidence.input_payload_metadata_json == p1_metadata
    assert evidence.output_payload_metadata_json == e_metadata
    assert evidence.parameters_json == parameters
    assert evidence.record.transfer_id == transfer_id
    assert evidence.record.input_payload_sha256 == p1_digest
    assert evidence.record.output_payload_sha256 == e_digest
    assert evidence.record.parent_materialization_id == child_id
    require_native_export(export)
    assert attached.polarization_materialization is parent
    assert attached.maps.tobytes() == parent_maps
    assert attached.q_maps.tobytes() == parent_q
    assert attached.u_maps.tobytes() == parent_u
    assert attached.v_maps.tobytes() == parent_v
    assert attached.frequencies.tobytes() == parent_freq
    assert attached.hpx_inds.tobytes() == parent_ids


def test_native_materialization_export_refuses_constructor_mutation() -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    parent_u = attached.u_maps.tobytes() if attached.u_maps is not None else b""
    export = to_pyradiosky_with_materialization(attached)
    _named(_named(export.model, "stokes"), "value")[2, 2, 0] = 99.0
    with pytest.raises(ValueError):
        require_native_export(export)
    assert attached.polarization_materialization is parent
    assert attached.u_maps is not None and attached.u_maps.tobytes() == parent_u


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_owner",
        "unbound",
        "chain_parent",
        "planck",
        "missing_frame",
        "missing_q",
        "galactic",
    ],
)
def test_native_materialization_export_refuses_invalid_actual_input(
    mutation: str,
) -> None:
    owner, parent, frame = _sorted_child_owner()
    target: object = _attach(owner, frame=frame, evidence=parent)
    if mutation == "bool_owner":
        target = True
    elif mutation == "unbound":
        target = owner
    elif mutation == "chain_parent":
        indices = (1, 2, 0)
        sorted_owner = _frequency_sorted_owner(owner, indices)
        payload = bind_healpix_payload(
            sorted_owner, brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS
        )
        child = bind_sorted_canonical_child(
            owner,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=frame,
            parent_evidence=parent,
            source_indices=indices,
            output_payload_sha256=payload.payload_sha256,
            output_payload_metadata_json=payload.metadata_json,
        )
        target = _attach(sorted_owner, frame=frame, evidence=child)
    elif mutation == "planck":
        planck = complete_native_identity(
            owner,
            brightness_conversion=BrightnessConversion.PLANCK,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=frame,
        )
        target = _attach(owner, frame=frame, evidence=planck)
    elif mutation == "missing_frame":
        quiet = HealpixData(
            maps=owner.maps,
            q_maps=np.zeros_like(owner.maps),
            u_maps=np.zeros_like(owner.maps),
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
        quiet_parent = complete_native_identity(
            quiet,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=None,
        )
        target = HealpixData(
            maps=quiet.maps,
            q_maps=quiet.q_maps,
            u_maps=quiet.u_maps,
            v_maps=quiet.v_maps,
            frequencies=quiet.frequencies,
            nside=quiet.nside,
            hpx_inds=quiet.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
            polarization_materialization=quiet_parent,
        )
    elif mutation == "missing_q":
        missing = HealpixData(
            maps=owner.maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
        missing_parent = complete_native_identity(
            missing,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=frame,
        )
        target = HealpixData(
            maps=missing.maps,
            u_maps=missing.u_maps,
            v_maps=missing.v_maps,
            frequencies=missing.frequencies,
            nside=missing.nside,
            hpx_inds=missing.hpx_inds,
            coordinate_frame="icrs",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
            tangent_polarization_frame=frame,
            polarization_materialization=missing_parent,
        )
    else:
        galactic = HealpixData(
            maps=owner.maps,
            q_maps=owner.q_maps,
            u_maps=owner.u_maps,
            v_maps=owner.v_maps,
            frequencies=owner.frequencies,
            nside=owner.nside,
            hpx_inds=owner.hpx_inds,
            coordinate_frame="galactic",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
        )
        galactic_frame = TangentPolarizationFrame.canonical("galactic")
        galactic_parent = complete_native_identity(
            galactic,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=galactic_frame,
        )
        target = HealpixData(
            maps=galactic.maps,
            q_maps=galactic.q_maps,
            u_maps=galactic.u_maps,
            v_maps=galactic.v_maps,
            frequencies=galactic.frequencies,
            nside=galactic.nside,
            hpx_inds=galactic.hpx_inds,
            coordinate_frame="galactic",
            ordering="ring",
            i_brightness_conversion="rayleigh-jeans",
            tangent_polarization_frame=galactic_frame,
            polarization_materialization=galactic_parent,
        )
    with pytest.raises(ValueError):
        _ = to_pyradiosky_with_materialization(target)


def test_native_skyh5_roundtrip_matches_independent_transfer(tmp_path: Any) -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    parent_maps = attached.maps.tobytes()
    assert attached.q_maps is not None and attached.u_maps is not None
    assert attached.v_maps is not None and attached.hpx_inds is not None
    parent_q = attached.q_maps.tobytes()
    parent_u = attached.u_maps.tobytes()
    parent_v = attached.v_maps.tobytes()
    parent_freq = attached.frequencies.tobytes()
    parent_ids = attached.hpx_inds.tobytes()
    p1_digest, p1_metadata = _independent_p1_digest()
    e_digest, e_metadata = _independent_e_digest()
    frequencies = (120e6, 80e6, 100e6)
    words = tuple(struct.pack("<d", value).hex() for value in frequencies)
    permutation_expected = {
        "schema_version": "radiosim.native-frequency-permutation.v1",
        "algorithm": "stable_frequency_sort_v1",
        "axis": "frequency",
        "source_indices": [1, 2, 0],
        "input_frequency_words": list(words),
        "output_frequency_words": [words[1], words[2], words[0]],
        "pixel_order": "preserve_physical_id_sequence",
        "arithmetic": "none",
    }
    permutation = json.dumps(
        permutation_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    declaration_expected = {
        "schema_version": "radiosim.native-export-declaration.v1",
        "parent_materialization_id": parent.record.materialization_id,
        "source_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
    }
    declaration = json.dumps(
        declaration_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    incoming = parent.record.output_payload_sha256
    operation = {
        "kind": "frequency_selection",
        "input_sha256": incoming,
        "output_sha256": p1_digest,
        "parameters_sha256": hashlib.sha256(permutation).hexdigest(),
    }
    body = {
        "schema_version": "radiosim.polarization-materialization.v1",
        "component_kind": "healpix",
        "source_profile": "radiosim_ne_iau_v1",
        "declaration_origin": "inherited_normalized",
        "declaration_digest": hashlib.sha256(declaration).hexdigest(),
        "source_frame": "icrs",
        "output_frame": "icrs",
        "input_payload_sha256": incoming,
        "output_payload_sha256": p1_digest,
        "operations": [operation],
        "parent_materialization_ids": [parent.record.materialization_id],
    }
    encoded = json.dumps(
        body,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    child_id = hashlib.sha256(
        b"RADIOSIM_POLARIZATION_MATERIALIZATION_V1\n"
        + struct.pack("<Q", len(encoded))
        + encoded
    ).hexdigest()
    parameters_expected = {
        "schema_version": "radiosim.native-basis-profile-conversion.v1",
        "algorithm": "pyradiosky_1_1_0_ne_iau_identity_v2",
        "direction": "export",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "signs": [1, 1, 1, 1],
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "frequency_action": "preserve",
        "pixel_action": "preserve",
        "units_action": "preserve_K_RJ",
        "storage_action": "preserve_f64le",
        "tensor_layout": "stokes_frequency_pixel",
    }
    parameters = json.dumps(
        parameters_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    nine = {
        "schema_version": "radiosim.native-pyradiosky-transfer.v1",
        "component_kind": "healpix",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "parent_materialization_id": child_id,
        "input_payload_sha256": p1_digest,
        "output_payload_sha256": e_digest,
        "operation": {
            "kind": "basis_profile_conversion",
            "input_sha256": p1_digest,
            "output_sha256": e_digest,
            "parameters_sha256": hashlib.sha256(parameters).hexdigest(),
        },
    }
    nine_encoded = json.dumps(
        nine,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    transfer_id = hashlib.sha256(
        b"RADIOSIM_NATIVE_PYRADIOSKY_TRANSFER_V1\n"
        + struct.pack("<Q", len(nine_encoded))
        + nine_encoded
    ).hexdigest()
    export = to_pyradiosky_with_materialization(attached)
    history = _named(export.model, "history")
    path = str(tmp_path / "native.skyh5")
    save_native_pyradiosky_export(export, path)
    with open(path, "rb") as handle:
        signature = handle.read(8)
    assert signature == b"\x89HDF\r\n\x1a\n"
    loaded = load_native_pyradiosky_export(path)
    assert type(loaded) is NativePyradioskyExport
    evidence = loaded.evidence
    assert type(evidence) is NativeTransferEvidence
    assert type(evidence.parent_evidence) is NativeChainEvidence
    assert evidence.parent_evidence.record.materialization_id == child_id
    assert evidence.parent_evidence.output_payload_metadata_json == p1_metadata
    assert evidence.input_payload_metadata_json == p1_metadata
    assert evidence.output_payload_metadata_json == e_metadata
    assert evidence.parameters_json == parameters
    assert evidence.record.transfer_id == transfer_id
    assert evidence.record.input_payload_sha256 == p1_digest
    assert evidence.record.output_payload_sha256 == e_digest
    assert evidence.record.parent_materialization_id == child_id
    require_native_export(loaded)
    require_native_export(export)
    assert _named(export.model, "history") == history
    assert attached.polarization_materialization is parent
    assert attached.maps.tobytes() == parent_maps
    assert attached.q_maps.tobytes() == parent_q
    assert attached.u_maps.tobytes() == parent_u
    assert attached.v_maps.tobytes() == parent_v
    assert attached.frequencies.tobytes() == parent_freq
    assert attached.hpx_inds.tobytes() == parent_ids


def test_native_skyh5_refuses_constructor_mutation(tmp_path: Any) -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    parent_u = attached.u_maps.tobytes() if attached.u_maps is not None else b""
    export = to_pyradiosky_with_materialization(attached)
    path = str(tmp_path / "native.skyh5")
    save_native_pyradiosky_export(export, path)
    loaded = load_native_pyradiosky_export(path)
    _named(_named(loaded.model, "stokes"), "value")[2, 2, 0] = 99.0
    with pytest.raises(ValueError):
        require_native_export(loaded)
    require_native_export(load_native_pyradiosky_export(path))
    assert attached.polarization_materialization is parent
    assert attached.u_maps is not None and attached.u_maps.tobytes() == parent_u


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_export",
        "bool_path",
        "empty_path",
        "missing_suffix",
        "existing",
        "missing_parent",
        "tampered_file",
    ],
)
def test_native_skyh5_refuses_invalid_actual_input(
    tmp_path: Any, mutation: str
) -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    export: object = to_pyradiosky_with_materialization(attached)
    path: object = str(tmp_path / "native.skyh5")
    if mutation == "bool_export":
        export = True
    elif mutation == "bool_path":
        path = True
    elif mutation == "empty_path":
        path = ""
    elif mutation == "missing_suffix":
        path = str(tmp_path / "native.h5")
    elif mutation == "existing":
        assert type(path) is str
        with open(path, "wb") as handle:
            _ = handle.write(b"existing destination must survive")
    elif mutation == "missing_parent":
        path = str(tmp_path / "missing" / "native.skyh5")
    else:
        assert type(path) is str
        save_native_pyradiosky_export(export, path)
        file_cls: Any = _named(importlib.import_module("h5py"), "File")
        with file_cls(path, "r+") as handle:
            dataset = handle["Data/stokes"]
            dataset[2, 2, 0] = 99.0
        with pytest.raises(ValueError):
            _ = load_native_pyradiosky_export(path)
        return
    with pytest.raises(ValueError):
        save_native_pyradiosky_export(export, path)
    if mutation == "existing":
        assert type(path) is str
        with open(path, "rb") as handle:
            assert handle.read() == b"existing destination must survive"
        assert not (tmp_path / "native.h5").exists()
    if mutation == "missing_suffix":
        assert not (tmp_path / "native.h5").exists()
    if mutation == "missing_parent":
        assert not (tmp_path / "missing").exists()


def test_native_materialization_import_matches_independent_transfer() -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    parent_maps = attached.maps.tobytes()
    assert attached.q_maps is not None and attached.u_maps is not None
    assert attached.v_maps is not None and attached.hpx_inds is not None
    parent_q = attached.q_maps.tobytes()
    parent_u = attached.u_maps.tobytes()
    parent_v = attached.v_maps.tobytes()
    parent_freq = attached.frequencies.tobytes()
    parent_ids = attached.hpx_inds.tobytes()
    p1_digest, p1_metadata = _independent_p1_digest()
    e_digest, e_metadata = _independent_e_digest()
    frequencies = (120e6, 80e6, 100e6)
    words = tuple(struct.pack("<d", value).hex() for value in frequencies)
    permutation_expected = {
        "schema_version": "radiosim.native-frequency-permutation.v1",
        "algorithm": "stable_frequency_sort_v1",
        "axis": "frequency",
        "source_indices": [1, 2, 0],
        "input_frequency_words": list(words),
        "output_frequency_words": [words[1], words[2], words[0]],
        "pixel_order": "preserve_physical_id_sequence",
        "arithmetic": "none",
    }
    permutation = json.dumps(
        permutation_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    declaration_expected = {
        "schema_version": "radiosim.native-export-declaration.v1",
        "parent_materialization_id": parent.record.materialization_id,
        "source_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
    }
    declaration = json.dumps(
        declaration_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    incoming = parent.record.output_payload_sha256
    operation = {
        "kind": "frequency_selection",
        "input_sha256": incoming,
        "output_sha256": p1_digest,
        "parameters_sha256": hashlib.sha256(permutation).hexdigest(),
    }
    body = {
        "schema_version": "radiosim.polarization-materialization.v1",
        "component_kind": "healpix",
        "source_profile": "radiosim_ne_iau_v1",
        "declaration_origin": "inherited_normalized",
        "declaration_digest": hashlib.sha256(declaration).hexdigest(),
        "source_frame": "icrs",
        "output_frame": "icrs",
        "input_payload_sha256": incoming,
        "output_payload_sha256": p1_digest,
        "operations": [operation],
        "parent_materialization_ids": [parent.record.materialization_id],
    }
    encoded = json.dumps(
        body,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    child_id = hashlib.sha256(
        b"RADIOSIM_POLARIZATION_MATERIALIZATION_V1\n"
        + struct.pack("<Q", len(encoded))
        + encoded
    ).hexdigest()
    parameters_expected = {
        "schema_version": "radiosim.native-basis-profile-conversion.v1",
        "algorithm": "pyradiosky_1_1_0_ne_iau_identity_v2",
        "direction": "export",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "signs": [1, 1, 1, 1],
        "stokes_axis_order": ["I", "Q", "U", "V"],
        "frequency_action": "preserve",
        "pixel_action": "preserve",
        "units_action": "preserve_K_RJ",
        "storage_action": "preserve_f64le",
        "tensor_layout": "stokes_frequency_pixel",
    }
    parameters = json.dumps(
        parameters_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    nine = {
        "schema_version": "radiosim.native-pyradiosky-transfer.v1",
        "component_kind": "healpix",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "coordinate_frame": "icrs",
        "parent_materialization_id": child_id,
        "input_payload_sha256": p1_digest,
        "output_payload_sha256": e_digest,
        "operation": {
            "kind": "basis_profile_conversion",
            "input_sha256": p1_digest,
            "output_sha256": e_digest,
            "parameters_sha256": hashlib.sha256(parameters).hexdigest(),
        },
    }
    nine_encoded = json.dumps(
        nine,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    transfer_id = hashlib.sha256(
        b"RADIOSIM_NATIVE_PYRADIOSKY_TRANSFER_V1\n"
        + struct.pack("<Q", len(nine_encoded))
        + nine_encoded
    ).hexdigest()
    import_expected = {
        "schema_version": "radiosim.native-import-declaration.v1",
        "source_attribute": "radiosim_polarization_materialization",
        "source_profile": "pyradiosky_1_1_0_file_ne_iau_v2",
        "output_profile": "radiosim_ne_iau_v1",
        "coordinate_frame": "icrs",
        "producer": {
            "library": "pyradiosky",
            "version": "1.1.0",
            "writer_contract": "radiosim-native-skyh5-v2",
        },
        "transfer_id": transfer_id,
        "parent_materialization_id": child_id,
        "serialized_payload_sha256": e_digest,
    }
    import_declaration = json.dumps(
        import_expected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    export = to_pyradiosky_with_materialization(attached)
    history = _named(export.model, "history")
    restored = from_pyradiosky_with_materialization(export)
    assert type(restored) is HealpixData
    assert restored.polarization_materialization is parent
    assert restored.tangent_polarization_frame == frame
    assert restored.maps.tobytes() == parent_maps
    assert restored.q_maps is not None and restored.q_maps.tobytes() == parent_q
    assert restored.u_maps is not None and restored.u_maps.tobytes() == parent_u
    assert restored.v_maps is not None and restored.v_maps.tobytes() == parent_v
    assert restored.frequencies.tobytes() == parent_freq
    assert restored.hpx_inds is not None and restored.hpx_inds.tobytes() == parent_ids
    assert restored.u_maps[0, 0] == 3.0
    require_native_identity(
        restored,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        expected=parent,
    )
    evidence = export.evidence
    assert evidence.parent_evidence.record.materialization_id == child_id
    assert evidence.parent_evidence.output_payload_metadata_json == p1_metadata
    assert evidence.output_payload_metadata_json == e_metadata
    assert evidence.record.transfer_id == transfer_id
    assert evidence.record.output_payload_sha256 == e_digest
    assert (
        import_declaration_bytes(
            transfer_id=transfer_id,
            parent_materialization_id=child_id,
            serialized_payload_sha256=e_digest,
        )
        == import_declaration
    )
    require_native_export(export)
    assert _named(export.model, "history") == history
    assert attached.polarization_materialization is parent
    assert attached.maps.tobytes() == parent_maps
    assert attached.q_maps.tobytes() == parent_q
    assert attached.u_maps.tobytes() == parent_u
    assert attached.v_maps.tobytes() == parent_v
    assert attached.frequencies.tobytes() == parent_freq
    assert attached.hpx_inds.tobytes() == parent_ids


def test_native_materialization_import_refuses_constructor_mutation() -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    parent_u = attached.u_maps.tobytes() if attached.u_maps is not None else b""
    export = to_pyradiosky_with_materialization(attached)
    _named(_named(export.model, "stokes"), "value")[2, 2, 0] = 99.0
    with pytest.raises(ValueError):
        _ = from_pyradiosky_with_materialization(export)
    require_native_identity(
        attached,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
        expected=parent,
    )
    assert attached.polarization_materialization is parent
    assert attached.u_maps is not None and attached.u_maps.tobytes() == parent_u


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_export",
        "healpix_owner",
        "wrapped_model",
        "payload",
        "chain_evidence",
        "identity_evidence",
        "mutated_model",
    ],
)
def test_native_materialization_import_refuses_invalid_actual_input(
    mutation: str,
) -> None:
    owner, parent, frame = _sorted_child_owner()
    attached = _attach(owner, frame=frame, evidence=parent)
    export: object = to_pyradiosky_with_materialization(attached)
    if mutation == "bool_export":
        export = True
    elif mutation == "healpix_owner":
        export = attached
    elif mutation == "wrapped_model":
        export = wrap_packed_pyradiosky_stokes(
            pack_sorted_pyradiosky_stokes(
                copy_sorted_healpix_for_pyradiosky(copy_frequency_sorted_healpix(owner))
            )
        )
    elif mutation == "payload":
        export = _endpoint()
    elif mutation == "chain_evidence":
        indices = (1, 2, 0)
        sorted_owner = _frequency_sorted_owner(owner, indices)
        payload = bind_healpix_payload(
            sorted_owner, brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS
        )
        export = bind_sorted_canonical_child(
            owner,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=frame,
            parent_evidence=parent,
            source_indices=indices,
            output_payload_sha256=payload.payload_sha256,
            output_payload_metadata_json=payload.metadata_json,
        )
    elif mutation == "identity_evidence":
        export = parent
    else:
        _named(_named(export.model, "stokes"), "value")[2, 2, 0] = 99.0
    with pytest.raises(ValueError):
        _ = from_pyradiosky_with_materialization(export)
