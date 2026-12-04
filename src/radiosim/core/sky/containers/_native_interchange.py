"""Native polarization-materialization interchange for HEALPix payloads.

Finite transport primitives, sorted-child consumer, frequency-sorted copy,
sorted pyradiosky copy, Stokes pack, pyradiosky wrap, transfer wrapper, export
factory, identity-attached materialization export, staged native skyh5
save/load, and identity-restoring materialization import; no attached-refusal
replacement.

The module is wired into the runtime. ``HealpixData`` uses its evidence type
and calls :func:`require_native_materialization` from
``validate_polarization_materialization``, which ``HealpixData.replace``,
``SkyModel.replace`` and ``prepare_sky_model`` run for every attached
materialization. ``io/serialization.py`` routes ``to_pyradiosky``,
``save_skyh5`` and ``load_skyh5`` through its export, staged save/load and
import whenever a payload carries a materialization or a file carries the
native attribute.
"""

import hashlib
import importlib
import json
import math
import os
import struct
from dataclasses import dataclass
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import NDArray

from ._polarization_materialization import require_native_identity
from ._polarization_payload import bind_healpix_payload
from .constants import BrightnessConversion
from .healpix import HealpixData
from .point import TangentPolarizationFrame
from .polarization_materialization import (
    PolarizationMaterialization,
    PolarizationMaterializationEvidence,
    PolarizationOperation,
)

_PROFILE = "pyradiosky_1_1_0_file_ne_iau_v2"
#: The profile written before 2026-12-04, which stored ``-U``. A file that
#: carries it is refused on import (:func:`require_current_native_attribute`).
_RETIRED_PROFILE = "pyradiosky_1_1_0_theta_phi_v1"
_CANONICAL = "radiosim_ne_iau_v1"
_DOMAIN = b"RADIOSIM_PYRADIOSKY_HEALPIX_PAYLOAD_V1\n"
_TRANSFER_DOMAIN = b"RADIOSIM_NATIVE_PYRADIOSKY_TRANSFER_V1\n"
_MATERIALIZATION_DOMAIN = b"RADIOSIM_POLARIZATION_MATERIALIZATION_V1\n"
_FILE_SCHEMA = "radiosim-native-skyh5-v2"
_RETIRED_FILE_SCHEMA = "radiosim-native-skyh5-v1"
_FILE_ATTRIBUTE = "radiosim_polarization_materialization"


@dataclass(frozen=True, slots=True)
class SerializedNativePayload:
    """Untrusted actual endpoint observations; callers exclude alias mutation."""

    nside: int
    frequencies: NDArray[np.float64]
    pixel_ids: NDArray[np.int64]
    stokes: NDArray[np.float64]
    profile: str
    coordinate_frame: str
    ordering: str
    component_type: str
    spectral_type: str
    frequency_unit: str
    stokes_unit: str
    brightness_conversion: str


@dataclass(frozen=True, slots=True)
class SerializedPayloadBinding:
    """Computed word identity; neither producer trust nor a completed transfer."""

    metadata_json: bytes
    payload_sha256: str
    preimage_byte_count: int


def _json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_exact_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return type(value) is tuple


def _is_object_dict(value: object) -> TypeGuard[dict[object, object]]:
    return type(value) is dict


def _is_object_list(value: object) -> TypeGuard[list[object]]:
    return type(value) is list


def _is_healpix(value: object) -> TypeGuard[HealpixData]:
    return isinstance(value, HealpixData)


def _is_identity_parent(
    value: object,
) -> TypeGuard[PolarizationMaterializationEvidence]:
    return type(value) is PolarizationMaterializationEvidence


def _is_tangent_frame(value: object) -> TypeGuard[TangentPolarizationFrame]:
    return type(value) is TangentPolarizationFrame


def _is_brightness_conversion(value: object) -> TypeGuard[BrightnessConversion]:
    return type(value) is BrightnessConversion


def _is_rayleigh_jeans(value: object) -> TypeGuard[BrightnessConversion]:
    return (
        type(value) is BrightnessConversion
        and value is BrightnessConversion.RAYLEIGH_JEANS
    )


def bind_serialized_native(value: SerializedNativePayload) -> SerializedPayloadBinding:
    """Hash finite actual sorted pyradiosky arrays without a tensor-sized copy.

    This is identity only. No parent, profile truth or transform is authenticated.
    Exact ndarray owners are readonly and C-contiguous; caller excludes mutation
    or rebinding through all aliases for this entire call. No snapshot is acquired.
    """
    _require(type(value) is SerializedNativePayload, "expected exact endpoint type")
    for actual, expected in (
        (value.profile, _PROFILE),
        (value.coordinate_frame, "icrs"),
        (value.ordering, "ring"),
        (value.component_type, "healpix"),
        (value.spectral_type, "full"),
        (value.frequency_unit, "Hz"),
        (value.stokes_unit, "K"),
        (value.brightness_conversion, "rayleigh-jeans"),
    ):
        _require(
            type(actual) is str and actual == expected, "unsupported endpoint metadata"
        )
    ns = value.nside
    _require(
        type(ns) is int and 1 <= ns <= 2**29 and ns & (ns - 1) == 0, "invalid nside"
    )
    arrays = (value.frequencies, value.pixel_ids, value.stokes)
    for array, dtype in zip(arrays, ("<f8", "<i8", "<f8"), strict=True):
        _require(type(array) is np.ndarray, "expected exact ndarray")
        _require(array.dtype.str == dtype, "unsupported endpoint dtype")
        _require(
            not array.flags.writeable and array.flags.c_contiguous,
            "readonly C owner required",
        )
    frequency, ids, stokes = arrays
    _require(frequency.ndim == ids.ndim == 1, "one-dimensional axes required")
    f, n = frequency.size, ids.size
    _require(1 <= f <= 1024 and 1 <= n <= 65536, "endpoint dimension limit")
    _require(stokes.shape == (4, f, n), "stokes shape differs")
    _require(stokes.nbytes <= 2**31, "tensor exceeds 2 GiB")
    names = ("frequencies", "pixel_ids", "stokes")
    metadata = _json(
        {
            "schema_version": "radiosim.pyradiosky-healpix-payload-metadata.v1",
            "profile": value.profile,
            "component_type": value.component_type,
            "spectral_type": value.spectral_type,
            "coordinate_frame": value.coordinate_frame,
            "ordering": value.ordering,
            "nside": ns,
            "units": {
                "frequencies": value.frequency_unit,
                "pixel_ids": "1",
                "stokes": value.stokes_unit,
            },
            "brightness_conversion": value.brightness_conversion,
            "stokes_axis_order": ["I", "Q", "U", "V"],
            "arrays": [
                {
                    "name": name,
                    "dtype": array.dtype.str,
                    "shape": list(array.shape),
                    "byte_count": array.nbytes,
                }
                for name, array in zip(names, arrays, strict=True)
            ],
        }
    )
    sizes = (len(metadata), *(array.nbytes for array in arrays))
    total = len(_DOMAIN) + sum(8 + size for size in sizes)
    _require(
        all(0 <= size < 2**64 for size in (*sizes, total)), "preimage exceeds uint64"
    )
    _require(
        bool(np.all(np.isfinite(frequency))) and bool(np.all(frequency > 0)),
        "invalid frequencies",
    )
    _require(
        bool(np.all(frequency[1:] > frequency[:-1])), "frequencies not strictly sorted"
    )
    _require(
        bool(np.all(ids >= 0)) and bool(np.all(ids < 12 * ns**2)),
        "pixel ID outside grid",
    )
    sorted_ids = np.sort(ids, kind="heapsort")
    _require(bool(np.all(sorted_ids[1:] != sorted_ids[:-1])), "duplicate pixel ID")
    del sorted_ids
    digest = hashlib.sha256(_DOMAIN + struct.pack("<Q", len(metadata)) + metadata)
    for index, array in enumerate(arrays):
        digest.update(struct.pack("<Q", array.nbytes))
        flat = array.reshape(-1)
        for start in range(0, flat.size, 65536):
            block = flat[start : start + 65536]
            if index != 1:
                _require(bool(np.all(np.isfinite(block))), "nonfinite endpoint words")
            digest.update(block.tobytes())
    _require(
        all(not array.flags.writeable for array in arrays), "owner became writeable"
    )
    return SerializedPayloadBinding(metadata, digest.hexdigest(), total)


def export_declaration_bytes(*, parent_materialization_id: object) -> bytes:
    """Encode the fixed sorted-child export declaration from a parent ID.

    This primitive does not verify a graph. Its future consumer must pass the
    actual recomputed P0 materialization ID after checking identity replay,
    and compare supplied declaration bytes to this result before acceptance.
    """
    if type(parent_materialization_id) is not str:
        raise ValueError("expected lowercase SHA256")
    _require(
        len(parent_materialization_id) == 64
        and all(c in "0123456789abcdef" for c in parent_materialization_id),
        "expected lowercase SHA256",
    )
    return _json(
        {
            "schema_version": "radiosim.native-export-declaration.v1",
            "parent_materialization_id": parent_materialization_id,
            "source_profile": "radiosim_ne_iau_v1",
            "output_profile": _PROFILE,
            "coordinate_frame": "icrs",
        }
    )


def import_declaration_bytes(
    *, transfer_id: str, parent_materialization_id: str, serialized_payload_sha256: str
) -> bytes:
    """Encode the fixed lane declaration from already verified graph digests.

    This primitive does not verify a graph. Its future consumer must pass actual
    recomputed transfer/P1/E IDs after checking profile/frame/producer joins,
    and compare supplied declaration bytes to this result before acceptance.
    """
    for value in (transfer_id, parent_materialization_id, serialized_payload_sha256):
        _require(
            type(value) is str
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value),
            "expected lowercase SHA256",
        )
    return _json(
        {
            "schema_version": "radiosim.native-import-declaration.v1",
            "source_attribute": "radiosim_polarization_materialization",
            "source_profile": _PROFILE,
            "output_profile": "radiosim_ne_iau_v1",
            "coordinate_frame": "icrs",
            "producer": {
                "library": "pyradiosky",
                "version": "1.1.0",
                "writer_contract": _FILE_SCHEMA,
            },
            "transfer_id": transfer_id,
            "parent_materialization_id": parent_materialization_id,
            "serialized_payload_sha256": serialized_payload_sha256,
        }
    )


def transfer_record_bytes(
    *,
    parent_materialization_id: str,
    input_payload_sha256: str,
    output_payload_sha256: str,
    parameters_sha256: str,
) -> bytes:
    """Encode the ten-field transfer record from already verified digest labels.

    This primitive does not verify a graph. Its future consumer must pass actual
    recomputed P1/E IDs and the basis-parameter digest after checking profile
    joins, and compare supplied record bytes to this result before acceptance.
    Operation endpoints are bound to the supplied payload digests.
    """
    labels = (
        parent_materialization_id,
        input_payload_sha256,
        output_payload_sha256,
        parameters_sha256,
    )
    for value in labels:
        _require(
            type(value) is str
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value),
            "expected lowercase SHA256",
        )
    parent, incoming, outgoing, parameters = labels
    record = {
        "schema_version": "radiosim.native-pyradiosky-transfer.v1",
        "component_kind": "healpix",
        "input_profile": "radiosim_ne_iau_v1",
        "output_profile": _PROFILE,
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
    encoded = _json(record)
    record["transfer_id"] = hashlib.sha256(
        _TRANSFER_DOMAIN + struct.pack("<Q", len(encoded)) + encoded
    ).hexdigest()
    return _json(record)


def frequency_permutation_bytes(
    *, source_indices: object, input_frequency_words: object
) -> bytes:
    """Encode the closed frequency-permutation parameters from actual labels.

    This primitive does not permute arrays or authenticate a parent. The
    consumer must pass the actual stable argsort and little-endian word hex
    of the unsorted frequencies, then compare supplied parameter bytes to
    this result before acceptance.
    """
    if not _is_exact_tuple(source_indices):
        raise ValueError("expected exact index tuple")
    if not _is_exact_tuple(input_frequency_words):
        raise ValueError("expected exact word tuple")
    count = len(source_indices)
    _require(count == len(input_frequency_words), "permutation length differs")
    _require(1 <= count <= 1024, "endpoint dimension limit")
    indices: list[int] = []
    for index in source_indices:
        if type(index) is not int:
            raise ValueError("invalid source index")
        _require(0 <= index < count, "invalid source index")
        indices.append(index)
    checked = tuple(indices)
    _require(len(set(checked)) == count, "source indices are not a bijection")
    values: list[float] = []
    words: list[str] = []
    for word in input_frequency_words:
        if type(word) is not str:
            raise ValueError("expected lowercase <f8 word hex")
        _require(
            len(word) == 16
            and all(character in "0123456789abcdef" for character in word),
            "expected lowercase <f8 word hex",
        )
        value = struct.unpack("<d", bytes.fromhex(word))[0]
        _require(math.isfinite(value) and value > 0, "invalid frequencies")
        values.append(value)
        words.append(word)
    expected = tuple(sorted(range(count), key=values.__getitem__))
    _require(checked == expected, "source indices are not the stable sort")
    output_words = [words[index] for index in checked]
    output_values = [values[index] for index in checked]
    _require(
        all(
            left < right
            for left, right in zip(output_values, output_values[1:], strict=False)
        ),
        "frequencies not strictly sorted",
    )
    return _json(
        {
            "schema_version": "radiosim.native-frequency-permutation.v1",
            "algorithm": "stable_frequency_sort_v1",
            "axis": "frequency",
            "source_indices": list(checked),
            "input_frequency_words": list(words),
            "output_frequency_words": output_words,
            "pixel_order": "preserve_physical_id_sequence",
            "arithmetic": "none",
        }
    )


def basis_profile_conversion_bytes(*, direction: object) -> bytes:
    """Encode closed basis-profile-conversion parameters from a direction.

    This primitive does not adapt arrays or authenticate a parent. The
    consumer must pass the actual export or import direction after checking
    profile joins, then compare supplied parameter bytes to this result
    before acceptance.
    """
    if type(direction) is not str:
        raise ValueError("expected exact direction")
    _require(direction in ("export", "import"), "unsupported conversion direction")
    canonical = "radiosim_ne_iau_v1"
    stored = _PROFILE
    if direction == "export":
        incoming, outgoing = canonical, stored
    else:
        incoming, outgoing = stored, canonical
    return _json(
        {
            "schema_version": "radiosim.native-basis-profile-conversion.v1",
            "algorithm": "pyradiosky_1_1_0_ne_iau_identity_v2",
            "direction": direction,
            "input_profile": incoming,
            "output_profile": outgoing,
            "coordinate_frame": "icrs",
            "signs": [1, 1, 1, 1],
            "stokes_axis_order": ["I", "Q", "U", "V"],
            "frequency_action": "preserve",
            "pixel_action": "preserve",
            "units_action": "preserve_K_RJ",
            "storage_action": "preserve_f64le",
            "tensor_layout": "stokes_frequency_pixel",
        }
    )


@dataclass(frozen=True, slots=True)
class NativeChainEvidence:
    """Untrusted depth-1 sorted-child carrier; bind_sorted_canonical_child validates."""

    record: PolarizationMaterialization
    tangent_frame: TangentPolarizationFrame | None
    declaration_json: bytes
    operation_parameters_json: tuple[bytes, ...]
    input_payload_metadata_json: bytes
    output_payload_metadata_json: bytes
    brightness_conversion: BrightnessConversion
    parent_evidence: PolarizationMaterializationEvidence
    transfer_evidence: object


def _is_chain_evidence(value: object) -> TypeGuard[NativeChainEvidence]:
    return type(value) is NativeChainEvidence


@dataclass(frozen=True, slots=True)
class NativeTransferRecord:
    """Closed ten-field transfer identity; construction does not bind E."""

    schema_version: str
    component_kind: str
    input_profile: str
    output_profile: str
    coordinate_frame: str
    parent_materialization_id: str
    input_payload_sha256: str
    output_payload_sha256: str
    operation: PolarizationOperation
    transfer_id: str

    def as_mapping(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "component_kind": self.component_kind,
            "input_profile": self.input_profile,
            "output_profile": self.output_profile,
            "coordinate_frame": self.coordinate_frame,
            "parent_materialization_id": self.parent_materialization_id,
            "input_payload_sha256": self.input_payload_sha256,
            "output_payload_sha256": self.output_payload_sha256,
            "operation": self.operation.as_mapping(),
            "transfer_id": self.transfer_id,
        }


@dataclass(frozen=True, slots=True)
class NativeTransferEvidence:
    """Untrusted P1-to-E transfer carrier; bind_native_pyradiosky_export validates."""

    record: NativeTransferRecord
    parameters_json: bytes
    input_payload_metadata_json: bytes
    output_payload_metadata_json: bytes
    parent_evidence: NativeChainEvidence


@dataclass(frozen=True, slots=True)
class NativePyradioskyExport:
    """Frozen wrapper around a mutable upstream model and transfer evidence."""

    model: object
    evidence: NativeTransferEvidence


def _is_transfer_evidence(value: object) -> TypeGuard[NativeTransferEvidence]:
    return type(value) is NativeTransferEvidence


def _is_native_export(value: object) -> TypeGuard[NativePyradioskyExport]:
    return type(value) is NativePyradioskyExport


def bind_sorted_canonical_child(
    owner: object,
    *,
    brightness_conversion: object,
    source_profile: object,
    tangent_frame: object,
    parent_evidence: object,
    source_indices: object,
    output_payload_sha256: object,
    output_payload_metadata_json: object,
) -> NativeChainEvidence:
    """Bind a depth-1 sorted child after replaying identity on the parent owner.

    This factory does not permute arrays, attach evidence, or dispatch owner
    validation. The caller still excludes alias mutation for the full call.
    """
    if not _is_healpix(owner):
        raise ValueError("expected HealpixData")
    if not _is_identity_parent(parent_evidence):
        raise ValueError("expected identity parent evidence")
    if not _is_rayleigh_jeans(brightness_conversion):
        raise ValueError("sorted child requires rayleigh-jeans")
    if type(source_profile) is not str or source_profile != _CANONICAL:
        raise ValueError("identity requires the explicit canonical source profile")
    if not _is_tangent_frame(tangent_frame):
        raise ValueError("expected a canonical tangent frame")
    if type(output_payload_metadata_json) is not bytes:
        raise ValueError("expected output payload metadata bytes")
    _require(
        output_payload_metadata_json != b"", "expected output payload metadata bytes"
    )
    if type(output_payload_sha256) is not str:
        raise ValueError("expected lowercase SHA256")
    _require(
        len(output_payload_sha256) == 64
        and all(c in "0123456789abcdef" for c in output_payload_sha256),
        "expected lowercase SHA256",
    )
    require_native_identity(
        owner,
        brightness_conversion=brightness_conversion,
        source_profile=_CANONICAL,
        tangent_frame=tangent_frame,
        expected=parent_evidence,
    )
    _require(owner.coordinate_frame == "icrs", "expected icrs owner")
    frequencies = owner.frequencies
    _require(type(frequencies) is np.ndarray, "expected exact ndarray")
    _require(frequencies.dtype.str == "<f8", "unsupported endpoint dtype")
    _require(
        not frequencies.flags.writeable and frequencies.flags.c_contiguous,
        "readonly C owner required",
    )
    blob = bytes(frequencies.tobytes())
    words = tuple(blob[index : index + 8].hex() for index in range(0, len(blob), 8))
    permutation = frequency_permutation_bytes(
        source_indices=source_indices, input_frequency_words=words
    )
    parent_id = parent_evidence.record.materialization_id
    incoming = parent_evidence.record.output_payload_sha256
    declaration = export_declaration_bytes(parent_materialization_id=parent_id)
    operation = PolarizationOperation(
        "frequency_selection",
        incoming,
        output_payload_sha256,
        hashlib.sha256(permutation).hexdigest(),
    )
    declaration_digest = hashlib.sha256(declaration).hexdigest()
    body = {
        "schema_version": "radiosim.polarization-materialization.v1",
        "component_kind": "healpix",
        "source_profile": _CANONICAL,
        "declaration_origin": "inherited_normalized",
        "declaration_digest": declaration_digest,
        "source_frame": "icrs",
        "output_frame": "icrs",
        "input_payload_sha256": incoming,
        "output_payload_sha256": output_payload_sha256,
        "operations": [operation.as_mapping()],
        "parent_materialization_ids": [parent_id],
    }
    encoded = _json(body)
    _require(len(encoded) < 2**64, "materialization preimage length exceeds uint64")
    child_id = hashlib.sha256(
        _MATERIALIZATION_DOMAIN + struct.pack("<Q", len(encoded)) + encoded
    ).hexdigest()
    record = PolarizationMaterialization(
        "radiosim.polarization-materialization.v1",
        "healpix",
        _CANONICAL,
        "inherited_normalized",
        declaration_digest,
        "icrs",
        "icrs",
        incoming,
        output_payload_sha256,
        (operation,),
        (parent_id,),
        child_id,
    )
    return NativeChainEvidence(
        record,
        tangent_frame,
        declaration,
        (permutation,),
        parent_evidence.payload_metadata_json,
        output_payload_metadata_json,
        BrightnessConversion.RAYLEIGH_JEANS,
        parent_evidence,
        None,
    )


def _take_frequency_axis(array: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    return np.ascontiguousarray(array[np.asarray(indices, dtype=np.int64)])


def copy_frequency_sorted_healpix(owner: object) -> HealpixData:
    """Copy Stokes and frequency axes into stable frequency order.

    Parent arrays are not mutated. The copy is unbound: no tangent or
    materialization is attached. This does not pack a pyradiosky tensor,
    wrap pyradiosky, or publish export.
    """
    if not _is_healpix(owner):
        raise ValueError("expected HealpixData")
    if owner.coordinate_frame != "icrs":
        raise ValueError("expected icrs owner")
    if owner.ordering != "ring":
        raise ValueError("expected ring owner")
    if (
        type(owner.i_unit) is not str
        or owner.i_unit != "K"
        or type(owner.q_unit) is not str
        or owner.q_unit != "K"
        or type(owner.u_unit) is not str
        or owner.u_unit != "K"
        or type(owner.v_unit) is not str
        or owner.v_unit != "K"
    ):
        raise ValueError("stored units must be K, including absent components")
    if (
        owner.i_brightness_conversion != "rayleigh-jeans"
        or owner.q_brightness_conversion != "rayleigh-jeans"
        or owner.u_brightness_conversion != "rayleigh-jeans"
        or owner.v_brightness_conversion != "rayleigh-jeans"
    ):
        raise ValueError("sorted child requires rayleigh-jeans")
    maps = owner.maps
    q_maps = owner.q_maps
    u_maps = owner.u_maps
    v_maps = owner.v_maps
    frequencies = owner.frequencies
    pixel_ids = owner.hpx_inds
    if q_maps is None or u_maps is None or v_maps is None:
        raise ValueError("sorted child requires all Stokes components")
    if pixel_ids is None:
        raise ValueError("sorted child requires explicit pixel IDs")
    arrays = (maps, q_maps, u_maps, v_maps, frequencies)
    for array in arrays:
        _require(type(array) is np.ndarray, "expected exact ndarray")
        _require(array.dtype.str == "<f8", "unsupported endpoint dtype")
        _require(
            not array.flags.writeable and array.flags.c_contiguous,
            "readonly C owner required",
        )
    _require(type(pixel_ids) is np.ndarray, "expected exact ndarray")
    _require(pixel_ids.dtype.str == "<i8", "unsupported endpoint dtype")
    _require(
        not pixel_ids.flags.writeable and pixel_ids.flags.c_contiguous,
        "readonly C owner required",
    )
    blob = bytes(frequencies.tobytes())
    words = tuple(blob[index : index + 8].hex() for index in range(0, len(blob), 8))
    values = [struct.unpack("<d", bytes.fromhex(word))[0] for word in words]
    indices = tuple(sorted(range(len(values)), key=values.__getitem__))
    _ = frequency_permutation_bytes(source_indices=indices, input_frequency_words=words)
    parent_words = (
        maps.tobytes(),
        q_maps.tobytes(),
        u_maps.tobytes(),
        v_maps.tobytes(),
        frequencies.tobytes(),
        pixel_ids.tobytes(),
    )
    copied = HealpixData(
        maps=_take_frequency_axis(maps, indices),
        q_maps=_take_frequency_axis(q_maps, indices),
        u_maps=_take_frequency_axis(u_maps, indices),
        v_maps=_take_frequency_axis(v_maps, indices),
        frequencies=_take_frequency_axis(frequencies, indices),
        nside=owner.nside,
        hpx_inds=pixel_ids,
        coordinate_frame=owner.coordinate_frame,
        ordering=owner.ordering,
        i_unit=owner.i_unit,
        q_unit=owner.q_unit,
        u_unit=owner.u_unit,
        v_unit=owner.v_unit,
        i_brightness_conversion=owner.i_brightness_conversion,
        q_brightness_conversion=owner.q_brightness_conversion,
        u_brightness_conversion=owner.u_brightness_conversion,
        v_brightness_conversion=owner.v_brightness_conversion,
    )
    _require(
        (
            owner.maps.tobytes(),
            q_maps.tobytes(),
            u_maps.tobytes(),
            v_maps.tobytes(),
            owner.frequencies.tobytes(),
            pixel_ids.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    _require(copied.polarization_materialization is None, "copy must stay unbound")
    _require(copied.tangent_polarization_frame is None, "copy must stay unbound")
    copied_q = copied.q_maps
    copied_u = copied.u_maps
    copied_v = copied.v_maps
    if copied_q is None or copied_u is None or copied_v is None:
        raise ValueError("sorted child requires all Stokes components")
    _require(
        not np.shares_memory(copied.maps, maps)
        and not np.shares_memory(copied_q, q_maps)
        and not np.shares_memory(copied_u, u_maps)
        and not np.shares_memory(copied_v, v_maps)
        and not np.shares_memory(copied.frequencies, frequencies),
        "copy shares parent storage",
    )
    return copied


def _copy_f64le(array: np.ndarray) -> np.ndarray:
    copied = np.frombuffer(bytes(array.tobytes()), dtype="<f8").reshape(array.shape)
    return np.ascontiguousarray(copied)


def _copy_i8le(array: np.ndarray) -> np.ndarray:
    copied = np.frombuffer(bytes(array.tobytes()), dtype="<i8").reshape(array.shape)
    return np.ascontiguousarray(copied)


def _lock(array: np.ndarray) -> np.ndarray:
    locked = np.ascontiguousarray(array)
    locked.setflags(write=False)
    return locked


def copy_sorted_healpix_for_pyradiosky(owner: object) -> HealpixData:
    """Copy an already frequency-sorted owner for the pyradiosky file.

    The file stores IAU North-through-East Stokes in the file frame's
    (North, East) tangent basis, the convention RadioSim holds them in, so
    every Stokes word, U included, is copied unchanged (the profile's signs
    are ``[1, 1, 1, 1]``). The profile written before 2026-12-04 negated U
    here; files that carry it are refused on import.

    I, Q, V, frequencies and physical IDs stay byte-identical. Parent arrays
    are not mutated. The result is unbound. This does not pack a tensor,
    wrap pyradiosky, or publish export.
    """
    if not _is_healpix(owner):
        raise ValueError("expected HealpixData")
    if owner.coordinate_frame != "icrs":
        raise ValueError("expected icrs owner")
    if owner.ordering != "ring":
        raise ValueError("expected ring owner")
    if owner.tangent_polarization_frame is not None:
        raise ValueError("copy must stay unbound")
    if owner.polarization_materialization is not None:
        raise ValueError("copy must stay unbound")
    if (
        type(owner.i_unit) is not str
        or owner.i_unit != "K"
        or type(owner.q_unit) is not str
        or owner.q_unit != "K"
        or type(owner.u_unit) is not str
        or owner.u_unit != "K"
        or type(owner.v_unit) is not str
        or owner.v_unit != "K"
    ):
        raise ValueError("stored units must be K, including absent components")
    if (
        owner.i_brightness_conversion != "rayleigh-jeans"
        or owner.q_brightness_conversion != "rayleigh-jeans"
        or owner.u_brightness_conversion != "rayleigh-jeans"
        or owner.v_brightness_conversion != "rayleigh-jeans"
    ):
        raise ValueError("sorted child requires rayleigh-jeans")
    maps = owner.maps
    q_maps = owner.q_maps
    u_maps = owner.u_maps
    v_maps = owner.v_maps
    frequencies = owner.frequencies
    pixel_ids = owner.hpx_inds
    if q_maps is None or u_maps is None or v_maps is None:
        raise ValueError("sorted child requires all Stokes components")
    if pixel_ids is None:
        raise ValueError("sorted child requires explicit pixel IDs")
    arrays = (maps, q_maps, u_maps, v_maps, frequencies)
    for array in arrays:
        _require(type(array) is np.ndarray, "expected exact ndarray")
        _require(array.dtype.str == "<f8", "unsupported endpoint dtype")
        _require(
            not array.flags.writeable and array.flags.c_contiguous,
            "readonly C owner required",
        )
    _require(type(pixel_ids) is np.ndarray, "expected exact ndarray")
    _require(pixel_ids.dtype.str == "<i8", "unsupported endpoint dtype")
    _require(
        not pixel_ids.flags.writeable and pixel_ids.flags.c_contiguous,
        "readonly C owner required",
    )
    blob = bytes(frequencies.tobytes())
    words = tuple(blob[index : index + 8].hex() for index in range(0, len(blob), 8))
    values = [struct.unpack("<d", bytes.fromhex(word))[0] for word in words]
    indices = tuple(sorted(range(len(values)), key=values.__getitem__))
    _require(indices == tuple(range(len(values))), "frequencies not strictly sorted")
    _ = frequency_permutation_bytes(source_indices=indices, input_frequency_words=words)
    _ = basis_profile_conversion_bytes(direction="export")
    parent_words = (
        maps.tobytes(),
        q_maps.tobytes(),
        u_maps.tobytes(),
        v_maps.tobytes(),
        frequencies.tobytes(),
        pixel_ids.tobytes(),
    )
    adapted = HealpixData(
        maps=_copy_f64le(maps),
        q_maps=_copy_f64le(q_maps),
        u_maps=_copy_f64le(u_maps),
        v_maps=_copy_f64le(v_maps),
        frequencies=_copy_f64le(frequencies),
        nside=owner.nside,
        hpx_inds=pixel_ids,
        coordinate_frame=owner.coordinate_frame,
        ordering=owner.ordering,
        i_unit=owner.i_unit,
        q_unit=owner.q_unit,
        u_unit=owner.u_unit,
        v_unit=owner.v_unit,
        i_brightness_conversion=owner.i_brightness_conversion,
        q_brightness_conversion=owner.q_brightness_conversion,
        u_brightness_conversion=owner.u_brightness_conversion,
        v_brightness_conversion=owner.v_brightness_conversion,
    )
    _require(
        (
            owner.maps.tobytes(),
            q_maps.tobytes(),
            u_maps.tobytes(),
            v_maps.tobytes(),
            owner.frequencies.tobytes(),
            pixel_ids.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    _require(adapted.polarization_materialization is None, "copy must stay unbound")
    _require(adapted.tangent_polarization_frame is None, "copy must stay unbound")
    adapted_q = adapted.q_maps
    adapted_u = adapted.u_maps
    adapted_v = adapted.v_maps
    if adapted_q is None or adapted_u is None or adapted_v is None:
        raise ValueError("sorted child requires all Stokes components")
    _require(adapted.maps.tobytes() == maps.tobytes(), "I words must be preserved")
    _require(adapted_q.tobytes() == q_maps.tobytes(), "Q words must be preserved")
    _require(adapted_v.tobytes() == v_maps.tobytes(), "V words must be preserved")
    _require(
        adapted.frequencies.tobytes() == frequencies.tobytes(),
        "frequency words must be preserved",
    )
    _require(adapted_u.tobytes() == u_maps.tobytes(), "U words must be preserved")
    _require(
        not np.shares_memory(adapted.maps, maps)
        and not np.shares_memory(adapted_q, q_maps)
        and not np.shares_memory(adapted_u, u_maps)
        and not np.shares_memory(adapted_v, v_maps)
        and not np.shares_memory(adapted.frequencies, frequencies),
        "copy shares parent storage",
    )
    return adapted


def pack_sorted_pyradiosky_stokes(owner: object) -> SerializedNativePayload:
    """Pack sorted IAU Stokes into the [4, F, N] pyradiosky file tensor.

    Parent arrays are not mutated. This does not wrap pyradiosky, write HDF5,
    or publish export.
    """
    if not _is_healpix(owner):
        raise ValueError("expected HealpixData")
    if owner.coordinate_frame != "icrs":
        raise ValueError("expected icrs owner")
    if owner.ordering != "ring":
        raise ValueError("expected ring owner")
    if owner.tangent_polarization_frame is not None:
        raise ValueError("copy must stay unbound")
    if owner.polarization_materialization is not None:
        raise ValueError("copy must stay unbound")
    if (
        type(owner.i_unit) is not str
        or owner.i_unit != "K"
        or type(owner.q_unit) is not str
        or owner.q_unit != "K"
        or type(owner.u_unit) is not str
        or owner.u_unit != "K"
        or type(owner.v_unit) is not str
        or owner.v_unit != "K"
    ):
        raise ValueError("stored units must be K, including absent components")
    if (
        owner.i_brightness_conversion != "rayleigh-jeans"
        or owner.q_brightness_conversion != "rayleigh-jeans"
        or owner.u_brightness_conversion != "rayleigh-jeans"
        or owner.v_brightness_conversion != "rayleigh-jeans"
    ):
        raise ValueError("sorted child requires rayleigh-jeans")
    maps = owner.maps
    q_maps = owner.q_maps
    u_maps = owner.u_maps
    v_maps = owner.v_maps
    frequencies = owner.frequencies
    pixel_ids = owner.hpx_inds
    if q_maps is None or u_maps is None or v_maps is None:
        raise ValueError("sorted child requires all Stokes components")
    if pixel_ids is None:
        raise ValueError("sorted child requires explicit pixel IDs")
    arrays = (maps, q_maps, u_maps, v_maps, frequencies)
    for array in arrays:
        _require(type(array) is np.ndarray, "expected exact ndarray")
        _require(array.dtype.str == "<f8", "unsupported endpoint dtype")
        _require(
            not array.flags.writeable and array.flags.c_contiguous,
            "readonly C owner required",
        )
    _require(type(pixel_ids) is np.ndarray, "expected exact ndarray")
    _require(pixel_ids.dtype.str == "<i8", "unsupported endpoint dtype")
    _require(
        not pixel_ids.flags.writeable and pixel_ids.flags.c_contiguous,
        "readonly C owner required",
    )
    _require(maps.ndim == 2, "stokes shape differs")
    _require(
        q_maps.shape == maps.shape
        and u_maps.shape == maps.shape
        and v_maps.shape == maps.shape,
        "stokes shape differs",
    )
    _require(frequencies.shape == (maps.shape[0],), "permutation length differs")
    _require(pixel_ids.shape == (maps.shape[1],), "stokes shape differs")
    blob = bytes(frequencies.tobytes())
    words = tuple(blob[index : index + 8].hex() for index in range(0, len(blob), 8))
    values = [struct.unpack("<d", bytes.fromhex(word))[0] for word in words]
    indices = tuple(sorted(range(len(values)), key=values.__getitem__))
    _require(indices == tuple(range(len(values))), "frequencies not strictly sorted")
    _ = frequency_permutation_bytes(source_indices=indices, input_frequency_words=words)
    _ = basis_profile_conversion_bytes(direction="export")
    parent_words = (
        maps.tobytes(),
        q_maps.tobytes(),
        u_maps.tobytes(),
        v_maps.tobytes(),
        frequencies.tobytes(),
        pixel_ids.tobytes(),
    )
    packed_frequencies = _lock(_copy_f64le(frequencies))
    packed_ids = _lock(_copy_i8le(pixel_ids))
    stokes = np.empty((4, maps.shape[0], maps.shape[1]), dtype="<f8")
    stokes[0, :, :] = maps
    stokes[1, :, :] = q_maps
    stokes[2, :, :] = u_maps
    stokes[3, :, :] = v_maps
    packed_stokes = _lock(stokes)
    payload = SerializedNativePayload(
        owner.nside,
        packed_frequencies,
        packed_ids,
        packed_stokes,
        _PROFILE,
        "icrs",
        "ring",
        "healpix",
        "full",
        "Hz",
        "K",
        "rayleigh-jeans",
    )
    _ = bind_serialized_native(payload)
    _require(
        (
            owner.maps.tobytes(),
            q_maps.tobytes(),
            u_maps.tobytes(),
            v_maps.tobytes(),
            owner.frequencies.tobytes(),
            pixel_ids.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    _require(
        not np.shares_memory(packed_stokes, maps)
        and not np.shares_memory(packed_stokes, q_maps)
        and not np.shares_memory(packed_stokes, u_maps)
        and not np.shares_memory(packed_stokes, v_maps)
        and not np.shares_memory(packed_frequencies, frequencies)
        and not np.shares_memory(packed_ids, pixel_ids),
        "copy shares parent storage",
    )
    return payload


def _load_attr(module_name: str, name: str) -> Any:
    return getattr(importlib.import_module(module_name), name)


def _named(owner: object, name: str) -> Any:
    return getattr(owner, name)


def _observed_pyradiosky_payload(owner: object) -> SerializedNativePayload:
    if type(owner) is not _load_attr("pyradiosky.skymodel", "SkyModel"):
        raise ValueError("expected pyradiosky SkyModel")
    kelvin = _load_attr("astropy.units", "K")
    hertz = _load_attr("astropy.units", "Hz")
    stokes = _named(owner, "stokes")
    frequencies = _named(owner, "freq_array")
    pixel_ids = _named(owner, "hpx_inds")
    _require(_named(stokes, "unit") == kelvin, "expected Kelvin Stokes")
    _require(_named(frequencies, "unit") == hertz, "expected Hz frequencies")
    stokes_value = _named(stokes, "value")
    frequency_value = _named(frequencies, "value")
    if type(stokes_value) is not np.ndarray:
        raise ValueError("expected exact ndarray")
    if type(frequency_value) is not np.ndarray:
        raise ValueError("expected exact ndarray")
    if type(pixel_ids) is not np.ndarray:
        raise ValueError("expected exact ndarray")
    nside = _named(owner, "nside")
    if type(nside) is not int:
        raise ValueError("constructor changed nside")
    _require(stokes_value.dtype.str == "<f8", "constructor changed dtype")
    _require(frequency_value.dtype.str == "<f8", "constructor changed dtype")
    _require(pixel_ids.dtype.str == "<i8", "constructor changed dtype")
    _require(_named(owner, "hpx_order") == "ring", "constructor changed ordering")
    _require(
        _named(owner, "component_type") == "healpix",
        "constructor changed component type",
    )
    _require(
        _named(owner, "spectral_type") == "full", "constructor changed spectral type"
    )
    _require(_named(owner, "frame") == "icrs", "constructor changed frame")
    return SerializedNativePayload(
        nside,
        _lock(_copy_f64le(frequency_value)),
        _lock(_copy_i8le(pixel_ids)),
        _lock(_copy_f64le(stokes_value)),
        _PROFILE,
        "icrs",
        "ring",
        "healpix",
        "full",
        "Hz",
        "K",
        "rayleigh-jeans",
    )


def require_bound_pyradiosky_endpoint(owner: object, payload: object) -> None:
    """Re-read an actual pyradiosky owner and require exact packed E words.

    This does not wrap a new model, write HDF5, or publish export.
    """
    if type(payload) is not SerializedNativePayload:
        raise ValueError("expected exact endpoint type")
    binding = bind_serialized_native(payload)
    observed = _observed_pyradiosky_payload(owner)
    _require(observed.nside == payload.nside, "constructor changed nside")
    _require(
        observed.stokes.tobytes() == payload.stokes.tobytes(),
        "constructor changed Stokes words",
    )
    _require(
        observed.frequencies.tobytes() == payload.frequencies.tobytes(),
        "constructor changed frequency words",
    )
    _require(
        observed.pixel_ids.tobytes() == payload.pixel_ids.tobytes(),
        "constructor changed pixel IDs",
    )
    rebound = bind_serialized_native(observed)
    _require(rebound.payload_sha256 == binding.payload_sha256, "bound digest differs")
    _require(rebound.metadata_json == binding.metadata_json, "bound metadata differs")


def wrap_packed_pyradiosky_stokes(payload: object) -> object:
    """Construct actual pyradiosky 1.1.0 owner and bind its E endpoint.

    Packed payload arrays are not mutated. This does not create a transfer
    wrapper, write HDF5, or replace the attached export refusal.
    """
    if type(payload) is not SerializedNativePayload:
        raise ValueError("expected exact endpoint type")
    binding = bind_serialized_native(payload)
    parent_words = (
        payload.frequencies.tobytes(),
        payload.pixel_ids.tobytes(),
        payload.stokes.tobytes(),
    )
    frequencies = _copy_f64le(payload.frequencies)
    pixel_ids = _copy_i8le(payload.pixel_ids)
    stokes = _copy_f64le(payload.stokes)
    sky_model = _load_attr("pyradiosky.skymodel", "SkyModel")
    owner = sky_model(
        nside=payload.nside,
        hpx_order="ring",
        hpx_inds=pixel_ids,
        stokes=stokes * _load_attr("astropy.units", "K"),
        spectral_type="full",
        freq_array=frequencies * _load_attr("astropy.units", "Hz"),
        component_type="healpix",
        frame=_load_attr("astropy.coordinates", "ICRS")(),
        history="RadioSim native pyradiosky endpoint",
    )
    require_bound_pyradiosky_endpoint(owner, payload)
    _require(
        (
            payload.frequencies.tobytes(),
            payload.pixel_ids.tobytes(),
            payload.stokes.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    observed_stokes = _named(_named(owner, "stokes"), "value")
    observed_freq = _named(_named(owner, "freq_array"), "value")
    observed_ids = _named(owner, "hpx_inds")
    _require(
        not np.shares_memory(observed_stokes, payload.stokes)
        and not np.shares_memory(observed_freq, payload.frequencies)
        and not np.shares_memory(observed_ids, payload.pixel_ids),
        "copy shares parent storage",
    )
    _require(
        bind_serialized_native(payload).payload_sha256 == binding.payload_sha256,
        "parent mutated",
    )
    return owner


def _transfer_record_from_bytes(encoded: bytes) -> NativeTransferRecord:
    decoded: object = json.loads(encoded.decode("utf-8"))
    if not _is_object_dict(decoded):
        raise ValueError("expected transfer record object")
    expected = {
        "schema_version",
        "component_kind",
        "input_profile",
        "output_profile",
        "coordinate_frame",
        "parent_materialization_id",
        "input_payload_sha256",
        "output_payload_sha256",
        "operation",
        "transfer_id",
    }
    _require(set(decoded) == expected, "unsupported transfer record")
    fields: list[str] = []
    for key in (
        "schema_version",
        "component_kind",
        "input_profile",
        "output_profile",
        "coordinate_frame",
        "parent_materialization_id",
        "input_payload_sha256",
        "output_payload_sha256",
        "transfer_id",
    ):
        value = decoded[key]
        if type(value) is not str:
            raise ValueError("unsupported transfer record")
        fields.append(value)
    operation = decoded["operation"]
    if not _is_object_dict(operation):
        raise ValueError("unsupported transfer record")
    _require(
        set(operation)
        == {"kind", "input_sha256", "output_sha256", "parameters_sha256"},
        "unsupported transfer record",
    )
    kinds: list[str] = []
    for key in ("kind", "input_sha256", "output_sha256", "parameters_sha256"):
        value = operation[key]
        if type(value) is not str:
            raise ValueError("unsupported transfer record")
        kinds.append(value)
    record = NativeTransferRecord(
        fields[0],
        fields[1],
        fields[2],
        fields[3],
        fields[4],
        fields[5],
        fields[6],
        fields[7],
        PolarizationOperation(kinds[0], kinds[1], kinds[2], kinds[3]),
        fields[8],
    )
    _require(_json(record.as_mapping()) == encoded, "unsupported transfer record")
    return record


def require_native_export(export: object) -> None:
    """Re-read a wrapped model and require the stored P1-to-E transfer joins.

    This does not write HDF5 or replace the attached export refusal.
    """
    if not _is_native_export(export):
        raise ValueError("expected NativePyradioskyExport")
    evidence = export.evidence
    if not _is_transfer_evidence(evidence):
        raise ValueError("expected NativeTransferEvidence")
    parent = evidence.parent_evidence
    if not _is_chain_evidence(parent):
        raise ValueError("expected NativeChainEvidence")
    _require(parent.transfer_evidence is None, "sorted child transfer must be empty")
    _require(
        type(evidence.record) is NativeTransferRecord, "expected NativeTransferRecord"
    )
    if type(evidence.parameters_json) is not bytes:
        raise ValueError("expected conversion parameter bytes")
    if type(evidence.input_payload_metadata_json) is not bytes:
        raise ValueError("expected input payload metadata bytes")
    if type(evidence.output_payload_metadata_json) is not bytes:
        raise ValueError("expected output payload metadata bytes")
    parameters = basis_profile_conversion_bytes(direction="export")
    _require(evidence.parameters_json == parameters, "conversion parameters differ")
    observed = _observed_pyradiosky_payload(export.model)
    binding = bind_serialized_native(observed)
    record = evidence.record
    _require(
        record.schema_version == "radiosim.native-pyradiosky-transfer.v1",
        "unsupported transfer record",
    )
    _require(record.component_kind == "healpix", "unsupported transfer record")
    _require(record.input_profile == _CANONICAL, "unsupported transfer record")
    _require(record.output_profile == _PROFILE, "unsupported transfer record")
    _require(record.coordinate_frame == "icrs", "unsupported transfer record")
    _require(
        record.parent_materialization_id == parent.record.materialization_id,
        "transfer parent id differs",
    )
    _require(
        record.input_payload_sha256 == parent.record.output_payload_sha256,
        "transfer input digest differs",
    )
    _require(
        record.output_payload_sha256 == binding.payload_sha256,
        "transfer output digest differs",
    )
    _require(
        evidence.output_payload_metadata_json == binding.metadata_json,
        "bound metadata differs",
    )
    _require(
        evidence.input_payload_metadata_json == parent.output_payload_metadata_json,
        "transfer input metadata differs",
    )
    parameters_sha256 = hashlib.sha256(parameters).hexdigest()
    encoded = transfer_record_bytes(
        parent_materialization_id=parent.record.materialization_id,
        input_payload_sha256=parent.record.output_payload_sha256,
        output_payload_sha256=binding.payload_sha256,
        parameters_sha256=parameters_sha256,
    )
    _require(_json(record.as_mapping()) == encoded, "transfer record differs")
    _require(
        record.operation.kind == "basis_profile_conversion",
        "unsupported transfer record",
    )
    _require(
        record.operation.input_sha256 == record.input_payload_sha256,
        "operation input differs",
    )
    _require(
        record.operation.output_sha256 == record.output_payload_sha256,
        "operation output differs",
    )
    _require(
        record.operation.parameters_sha256 == parameters_sha256,
        "operation parameters differ",
    )


def bind_native_pyradiosky_export(
    owner: object, payload: object, parent_evidence: object
) -> NativePyradioskyExport:
    """Bind an actual wrapped owner to a P1-to-E transfer wrapper.

    Packed payload arrays are not mutated. This does not write HDF5 or replace
    the attached export refusal.
    """
    if type(payload) is not SerializedNativePayload:
        raise ValueError("expected exact endpoint type")
    if not _is_chain_evidence(parent_evidence):
        raise ValueError("expected NativeChainEvidence")
    _require(
        parent_evidence.transfer_evidence is None, "sorted child transfer must be empty"
    )
    _require(
        parent_evidence.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS,
        "sorted child requires rayleigh-jeans",
    )
    _require(
        parent_evidence.record.source_profile == _CANONICAL,
        "identity requires the explicit canonical source profile",
    )
    _require(
        parent_evidence.record.component_kind == "healpix",
        "unsupported transfer record",
    )
    _require(parent_evidence.record.output_frame == "icrs", "expected icrs owner")
    require_bound_pyradiosky_endpoint(owner, payload)
    binding = bind_serialized_native(payload)
    parameters = basis_profile_conversion_bytes(direction="export")
    encoded = transfer_record_bytes(
        parent_materialization_id=parent_evidence.record.materialization_id,
        input_payload_sha256=parent_evidence.record.output_payload_sha256,
        output_payload_sha256=binding.payload_sha256,
        parameters_sha256=hashlib.sha256(parameters).hexdigest(),
    )
    record = _transfer_record_from_bytes(encoded)
    export = NativePyradioskyExport(
        owner,
        NativeTransferEvidence(
            record,
            parameters,
            parent_evidence.output_payload_metadata_json,
            binding.metadata_json,
            parent_evidence,
        ),
    )
    require_native_export(export)
    return export


def build_native_export(
    owner: object,
    *,
    brightness_conversion: object,
    source_profile: object,
    tangent_frame: object,
    parent_evidence: object,
) -> NativePyradioskyExport:
    """Compose P1 copy, pack, wrap, and P1-to-E transfer from identity.

    Parent arrays are not mutated. This does not write HDF5 or replace the
    attached export refusal.
    """
    if not _is_healpix(owner):
        raise ValueError("expected HealpixData")
    if not _is_identity_parent(parent_evidence):
        raise ValueError("expected identity parent evidence")
    if not _is_rayleigh_jeans(brightness_conversion):
        raise ValueError("sorted child requires rayleigh-jeans")
    if type(source_profile) is not str or source_profile != _CANONICAL:
        raise ValueError("identity requires the explicit canonical source profile")
    if not _is_tangent_frame(tangent_frame):
        raise ValueError("expected a canonical tangent frame")
    frequencies = owner.frequencies
    q_maps = owner.q_maps
    u_maps = owner.u_maps
    v_maps = owner.v_maps
    pixel_ids = owner.hpx_inds
    if q_maps is None or u_maps is None or v_maps is None:
        raise ValueError("sorted child requires all Stokes components")
    if pixel_ids is None:
        raise ValueError("sorted child requires explicit pixel IDs")
    parent_words = (
        owner.maps.tobytes(),
        q_maps.tobytes(),
        u_maps.tobytes(),
        v_maps.tobytes(),
        frequencies.tobytes(),
        pixel_ids.tobytes(),
    )
    copied = copy_frequency_sorted_healpix(owner)
    _require(type(frequencies) is np.ndarray, "expected exact ndarray")
    blob = bytes(frequencies.tobytes())
    words = tuple(blob[index : index + 8].hex() for index in range(0, len(blob), 8))
    values = [struct.unpack("<d", bytes.fromhex(word))[0] for word in words]
    indices = tuple(sorted(range(len(values)), key=values.__getitem__))
    payload = bind_healpix_payload(
        copied, brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS
    )
    child = bind_sorted_canonical_child(
        owner,
        brightness_conversion=brightness_conversion,
        source_profile=source_profile,
        tangent_frame=tangent_frame,
        parent_evidence=parent_evidence,
        source_indices=indices,
        output_payload_sha256=payload.payload_sha256,
        output_payload_metadata_json=payload.metadata_json,
    )
    packed = pack_sorted_pyradiosky_stokes(copy_sorted_healpix_for_pyradiosky(copied))
    export = bind_native_pyradiosky_export(
        wrap_packed_pyradiosky_stokes(packed), packed, child
    )
    _require(
        (
            owner.maps.tobytes(),
            q_maps.tobytes(),
            u_maps.tobytes(),
            v_maps.tobytes(),
            owner.frequencies.tobytes(),
            pixel_ids.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    require_native_export(export)
    return export


def to_pyradiosky_with_materialization(owner: object) -> NativePyradioskyExport:
    """Export identity-attached stored-native HealpixData through the P1-to-E factory.

    Parent arrays are not mutated. This does not write HDF5 or replace the
    attached export refusal.
    """
    if not _is_healpix(owner):
        raise ValueError("expected HealpixData")
    evidence = owner.polarization_materialization
    if not _is_identity_parent(evidence):
        raise ValueError("expected identity parent evidence")
    conversion = evidence.brightness_conversion
    if not _is_rayleigh_jeans(conversion):
        raise ValueError("sorted child requires rayleigh-jeans")
    frame = owner.tangent_polarization_frame
    if not _is_tangent_frame(frame):
        raise ValueError("expected a canonical tangent frame")
    require_native_materialization(
        owner,
        brightness_conversion=conversion,
        expected=evidence,
    )
    frequencies = owner.frequencies
    q_maps = owner.q_maps
    u_maps = owner.u_maps
    v_maps = owner.v_maps
    pixel_ids = owner.hpx_inds
    parent_words = (
        owner.maps.tobytes(),
        None if q_maps is None else q_maps.tobytes(),
        None if u_maps is None else u_maps.tobytes(),
        None if v_maps is None else v_maps.tobytes(),
        frequencies.tobytes(),
        None if pixel_ids is None else pixel_ids.tobytes(),
    )
    export = build_native_export(
        owner,
        brightness_conversion=conversion,
        source_profile=evidence.record.source_profile,
        tangent_frame=frame,
        parent_evidence=evidence,
    )
    _require(
        (
            owner.maps.tobytes(),
            None if owner.q_maps is None else owner.q_maps.tobytes(),
            None if owner.u_maps is None else owner.u_maps.tobytes(),
            None if owner.v_maps is None else owner.v_maps.tobytes(),
            owner.frequencies.tobytes(),
            None if owner.hpx_inds is None else owner.hpx_inds.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    _require(owner.polarization_materialization is evidence, "parent mutated")
    require_native_export(export)
    return export


def _unpack_sorted_pyradiosky_stokes(payload: object) -> HealpixData:
    if type(payload) is not SerializedNativePayload:
        raise ValueError("expected exact endpoint type")
    _ = bind_serialized_native(payload)
    parent_words = (
        payload.frequencies.tobytes(),
        payload.pixel_ids.tobytes(),
        payload.stokes.tobytes(),
    )
    stokes = payload.stokes
    owner = HealpixData(
        maps=_lock(_copy_f64le(stokes[0])),
        q_maps=_lock(_copy_f64le(stokes[1])),
        u_maps=_lock(_copy_f64le(stokes[2])),
        v_maps=_lock(_copy_f64le(stokes[3])),
        frequencies=_lock(_copy_f64le(payload.frequencies)),
        nside=payload.nside,
        hpx_inds=_lock(_copy_i8le(payload.pixel_ids)),
        coordinate_frame="icrs",
        ordering="ring",
        i_brightness_conversion="rayleigh-jeans",
    )
    _require(
        (
            payload.frequencies.tobytes(),
            payload.pixel_ids.tobytes(),
            payload.stokes.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    _require(owner.polarization_materialization is None, "copy must stay unbound")
    _require(owner.tangent_polarization_frame is None, "copy must stay unbound")
    return owner


def from_pyradiosky_with_materialization(export: object) -> HealpixData:
    """Restore identity-attached stored-native HealpixData from a P1-to-E export.

    Wrapped-model science words are not mutated. This does not write HDF5 or
    replace the attached export refusal.
    """
    if not _is_native_export(export):
        raise ValueError("expected NativePyradioskyExport")
    require_native_export(export)
    evidence = export.evidence
    if not _is_transfer_evidence(evidence):
        raise ValueError("expected NativeTransferEvidence")
    chain = evidence.parent_evidence
    if not _is_chain_evidence(chain):
        raise ValueError("expected NativeChainEvidence")
    identity = chain.parent_evidence
    if not _is_identity_parent(identity):
        raise ValueError("expected identity parent evidence")
    frame = chain.tangent_frame
    if not _is_tangent_frame(frame):
        raise ValueError("expected a canonical tangent frame")
    _require(chain.transfer_evidence is None, "sorted child transfer must be empty")
    _require(identity.tangent_frame == frame, "tangent frame differs")
    parameters = chain.operation_parameters_json
    if not _is_exact_tuple(parameters) or len(parameters) != 1:
        raise ValueError("sorted child requires one frequency permutation")
    permutation = parameters[0]
    if type(permutation) is not bytes:
        raise ValueError("sorted child requires one frequency permutation")
    observed = _observed_pyradiosky_payload(export.model)
    parent_words = (
        observed.frequencies.tobytes(),
        observed.pixel_ids.tobytes(),
        observed.stokes.tobytes(),
    )
    history = _named(export.model, "history")
    _ = import_declaration_bytes(
        transfer_id=evidence.record.transfer_id,
        parent_materialization_id=chain.record.materialization_id,
        serialized_payload_sha256=evidence.record.output_payload_sha256,
    )
    _ = basis_profile_conversion_bytes(direction="import")
    stored = _unpack_sorted_pyradiosky_stokes(observed)
    p1 = copy_sorted_healpix_for_pyradiosky(stored)
    child_owner = HealpixData(
        maps=p1.maps,
        q_maps=p1.q_maps,
        u_maps=p1.u_maps,
        v_maps=p1.v_maps,
        frequencies=p1.frequencies,
        nside=p1.nside,
        hpx_inds=p1.hpx_inds,
        coordinate_frame=p1.coordinate_frame,
        ordering=p1.ordering,
        i_unit=p1.i_unit,
        q_unit=p1.q_unit,
        u_unit=p1.u_unit,
        v_unit=p1.v_unit,
        i_brightness_conversion=p1.i_brightness_conversion,
        q_brightness_conversion=p1.q_brightness_conversion,
        u_brightness_conversion=p1.u_brightness_conversion,
        v_brightness_conversion=p1.v_brightness_conversion,
        tangent_polarization_frame=frame,
        polarization_materialization=chain,
    )
    require_native_materialization(
        child_owner,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        expected=chain,
    )
    restored = _identity_owner_from_sorted(p1, _permutation_source_indices(permutation))
    attached = HealpixData(
        maps=restored.maps,
        q_maps=restored.q_maps,
        u_maps=restored.u_maps,
        v_maps=restored.v_maps,
        frequencies=restored.frequencies,
        nside=restored.nside,
        hpx_inds=restored.hpx_inds,
        coordinate_frame=restored.coordinate_frame,
        ordering=restored.ordering,
        i_unit=restored.i_unit,
        q_unit=restored.q_unit,
        u_unit=restored.u_unit,
        v_unit=restored.v_unit,
        i_brightness_conversion=restored.i_brightness_conversion,
        q_brightness_conversion=restored.q_brightness_conversion,
        u_brightness_conversion=restored.u_brightness_conversion,
        v_brightness_conversion=restored.v_brightness_conversion,
        tangent_polarization_frame=frame,
        polarization_materialization=identity,
    )
    require_native_identity(
        attached,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        source_profile=_CANONICAL,
        tangent_frame=frame,
        expected=identity,
    )
    after = _observed_pyradiosky_payload(export.model)
    _require(
        (
            after.frequencies.tobytes(),
            after.pixel_ids.tobytes(),
            after.stokes.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    _require(_named(export.model, "history") == history, "parent mutated")
    require_native_export(export)
    return attached


def _json_object(blob: object) -> object:
    if type(blob) is not bytes:
        raise ValueError("expected json bytes")
    decoded: object = json.loads(blob.decode("utf-8"))
    _require(_json(decoded) == blob, "noncanonical json")
    return decoded


def _materialization_from_object(value: object) -> PolarizationMaterialization:
    if not _is_object_dict(value):
        raise ValueError("unsupported materialization")
    expected = {
        "schema_version",
        "component_kind",
        "source_profile",
        "declaration_origin",
        "declaration_digest",
        "source_frame",
        "output_frame",
        "input_payload_sha256",
        "output_payload_sha256",
        "operations",
        "parent_materialization_ids",
        "materialization_id",
    }
    _require(set(value) == expected, "unsupported materialization")
    fields: list[str] = []
    for key in (
        "schema_version",
        "component_kind",
        "source_profile",
        "declaration_origin",
        "declaration_digest",
        "source_frame",
        "output_frame",
        "input_payload_sha256",
        "output_payload_sha256",
        "materialization_id",
    ):
        item = value[key]
        if type(item) is not str:
            raise ValueError("unsupported materialization")
        fields.append(item)
    raw_ops = value["operations"]
    if not _is_object_list(raw_ops):
        raise ValueError("unsupported materialization")
    operations: list[PolarizationOperation] = []
    for item in raw_ops:
        if not _is_object_dict(item):
            raise ValueError("unsupported materialization")
        _require(
            set(item) == {"kind", "input_sha256", "output_sha256", "parameters_sha256"},
            "unsupported materialization",
        )
        kinds: list[str] = []
        for key in ("kind", "input_sha256", "output_sha256", "parameters_sha256"):
            text = item[key]
            if type(text) is not str:
                raise ValueError("unsupported materialization")
            kinds.append(text)
        operations.append(PolarizationOperation(kinds[0], kinds[1], kinds[2], kinds[3]))
    raw_parents = value["parent_materialization_ids"]
    if not _is_object_list(raw_parents):
        raise ValueError("unsupported materialization")
    parents: list[str] = []
    for item in raw_parents:
        if type(item) is not str:
            raise ValueError("unsupported materialization")
        parents.append(item)
    record = PolarizationMaterialization(
        fields[0],
        fields[1],
        fields[2],
        fields[3],
        fields[4],
        fields[5],
        fields[6],
        fields[7],
        fields[8],
        tuple(operations),
        tuple(parents),
        fields[9],
    )
    _require(_json(record.as_mapping()) == _json(value), "unsupported materialization")
    return record


def _native_skyh5_attribute_bytes(evidence: object) -> bytes:
    if not _is_transfer_evidence(evidence):
        raise ValueError("expected NativeTransferEvidence")
    chain = evidence.parent_evidence
    if not _is_chain_evidence(chain):
        raise ValueError("expected NativeChainEvidence")
    identity = chain.parent_evidence
    if not _is_identity_parent(identity):
        raise ValueError("expected identity parent evidence")
    frame = chain.tangent_frame
    if not _is_tangent_frame(frame):
        raise ValueError("expected a canonical tangent frame")
    _require(chain.transfer_evidence is None, "sorted child transfer must be empty")
    _require(
        chain.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS,
        "sorted child requires rayleigh-jeans",
    )
    _require(
        identity.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS,
        "sorted child requires rayleigh-jeans",
    )
    _require(identity.tangent_frame == frame, "tangent frame differs")
    parameters = chain.operation_parameters_json
    if not _is_exact_tuple(parameters) or len(parameters) != 1:
        raise ValueError("sorted child requires one frequency permutation")
    permutation = parameters[0]
    if type(permutation) is not bytes:
        raise ValueError("sorted child requires one frequency permutation")
    return _json(
        {
            "schema_version": _FILE_SCHEMA,
            "transfer": evidence.record.as_mapping(),
            "parameters": _json_object(evidence.parameters_json),
            "input_payload_metadata": _json_object(
                evidence.input_payload_metadata_json
            ),
            "output_payload_metadata": _json_object(
                evidence.output_payload_metadata_json
            ),
            "chain_record": chain.record.as_mapping(),
            "chain_declaration": _json_object(chain.declaration_json),
            "chain_operation_parameters": [_json_object(permutation)],
            "chain_input_payload_metadata": _json_object(
                chain.input_payload_metadata_json
            ),
            "chain_output_payload_metadata": _json_object(
                chain.output_payload_metadata_json
            ),
            "identity_record": identity.record.as_mapping(),
            "identity_declaration": _json_object(identity.declaration_json),
            "identity_parameters": _json_object(identity.identity_parameters_json),
            "identity_payload_metadata": _json_object(identity.payload_metadata_json),
            "tangent_frame": frame.as_mapping(),
            "brightness_conversion": "rayleigh-jeans",
        }
    )


def _native_skyh5_evidence_from_bytes(encoded: object) -> NativeTransferEvidence:
    if type(encoded) is not bytes:
        raise ValueError("expected json bytes")
    decoded: object = json.loads(encoded.decode("utf-8"))
    if not _is_object_dict(decoded):
        raise ValueError("unsupported native skyh5 attribute")
    expected = {
        "schema_version",
        "transfer",
        "parameters",
        "input_payload_metadata",
        "output_payload_metadata",
        "chain_record",
        "chain_declaration",
        "chain_operation_parameters",
        "chain_input_payload_metadata",
        "chain_output_payload_metadata",
        "identity_record",
        "identity_declaration",
        "identity_parameters",
        "identity_payload_metadata",
        "tangent_frame",
        "brightness_conversion",
    }
    _require(set(decoded) == expected, "unsupported native skyh5 attribute")
    _require(
        decoded["schema_version"] == _FILE_SCHEMA, "unsupported native skyh5 attribute"
    )
    _require(
        decoded["brightness_conversion"] == "rayleigh-jeans",
        "sorted child requires rayleigh-jeans",
    )
    frame = TangentPolarizationFrame.from_mapping(decoded["tangent_frame"])
    if not _is_tangent_frame(frame):
        raise ValueError("expected a canonical tangent frame")
    _require(
        _json(frame.as_mapping()) == _json(decoded["tangent_frame"]),
        "expected a canonical tangent frame",
    )
    operations = decoded["chain_operation_parameters"]
    if not _is_object_list(operations) or len(operations) != 1:
        raise ValueError("sorted child requires one frequency permutation")
    permutation = _json(operations[0])
    identity = PolarizationMaterializationEvidence(
        _materialization_from_object(decoded["identity_record"]),
        frame,
        _json(decoded["identity_declaration"]),
        _json(decoded["identity_parameters"]),
        _json(decoded["identity_payload_metadata"]),
        BrightnessConversion.RAYLEIGH_JEANS,
    )
    chain = NativeChainEvidence(
        _materialization_from_object(decoded["chain_record"]),
        frame,
        _json(decoded["chain_declaration"]),
        (permutation,),
        _json(decoded["chain_input_payload_metadata"]),
        _json(decoded["chain_output_payload_metadata"]),
        BrightnessConversion.RAYLEIGH_JEANS,
        identity,
        None,
    )
    transfer = decoded["transfer"]
    if not _is_object_dict(transfer):
        raise ValueError("unsupported transfer record")
    evidence = NativeTransferEvidence(
        _transfer_record_from_bytes(_json(transfer)),
        _json(decoded["parameters"]),
        _json(decoded["input_payload_metadata"]),
        _json(decoded["output_payload_metadata"]),
        chain,
    )
    _require(_native_skyh5_attribute_bytes(evidence) == encoded, "attribute differs")
    return evidence


def _require_skyh5_destination(destination: object) -> str:
    if type(destination) is not str or destination == "" or "\x00" in destination:
        raise ValueError("expected .skyh5 destination")
    _require(destination.endswith(".skyh5"), "expected .skyh5 destination")
    return destination


class RetiredNativeProfileError(ValueError):
    """A native skyh5 file written with the retired ``-U`` profile."""


def require_current_native_attribute(raw: object, *, source: str) -> bytes:
    """Return the native attribute's bytes, refusing a retired profile by name.

    Files written before 2026-12-04 carry the schema
    ``radiosim-native-skyh5-v1`` and the profile
    ``pyradiosky_1_1_0_theta_phi_v1``, which stored ``-U`` (the opposite of
    the IAU North-through-East U every other skyh5 route writes). Such a file
    is refused with :class:`RetiredNativeProfileError` rather than read with
    either sign.
    """
    if type(raw) is str:
        encoded = raw.encode("utf-8")
    elif type(raw) is bytes:
        encoded = raw
    else:
        raise ValueError(f"{source}: unreadable {_FILE_ATTRIBUTE} attribute")
    text = encoded.decode("utf-8", errors="replace")
    if _RETIRED_PROFILE in text or f'"{_RETIRED_FILE_SCHEMA}"' in text:
        raise RetiredNativeProfileError(
            f"{source} was written by RadioSim's native skyh5 route with the "
            f"retired profile {_RETIRED_PROFILE!r} (schema "
            f"{_RETIRED_FILE_SCHEMA!r}), which stored Stokes U negated. The "
            "profile was renamed to "
            f"{_PROFILE!r}, which stores IAU North-through-East U in the file "
            "frame's (North, East) basis like every other skyh5 route. The old "
            "file is not read with either sign; write it again from its source "
            "data with this version of save_skyh5 (see the migration guide)."
        )
    return encoded


def load_native_pyradiosky_export(destination: object) -> NativePyradioskyExport:
    """Read a staged native skyh5 file and rebind the P1-to-E transfer.

    A file written with the retired ``-U`` profile is refused by
    :func:`require_current_native_attribute`. This does not replace the
    attached export refusal.
    """
    path = _require_skyh5_destination(destination)
    if not os.path.isfile(path):
        raise ValueError("destination missing")
    file_cls = _load_attr("h5py", "File")
    handle = file_cls(path, "r")
    try:
        _require(_FILE_ATTRIBUTE in handle.attrs, "missing native skyh5 attribute")
        raw = handle.attrs[_FILE_ATTRIBUTE]
    finally:
        handle.close()
    encoded = require_current_native_attribute(raw, source=f"native skyh5 {path!r}")
    evidence = _native_skyh5_evidence_from_bytes(encoded)
    owner = _named(_load_attr("pyradiosky.skymodel", "SkyModel"), "from_skyh5")(path)
    export = NativePyradioskyExport(owner, evidence)
    require_native_export(export)
    return export


def save_native_pyradiosky_export(export: object, destination: object) -> None:
    """Stage a native skyh5 file and verify inverse joins before publish.

    Wrapped-model science words are not mutated. This does not replace the
    attached export refusal.
    """
    if not _is_native_export(export):
        raise ValueError("expected NativePyradioskyExport")
    path = _require_skyh5_destination(destination)
    require_native_export(export)
    observed = _observed_pyradiosky_payload(export.model)
    parent_words = (
        observed.frequencies.tobytes(),
        observed.pixel_ids.tobytes(),
        observed.stokes.tobytes(),
    )
    history = _named(export.model, "history")
    if os.path.lexists(path):
        raise ValueError("destination exists")
    parent_dir = os.path.dirname(path)
    if parent_dir == "":
        parent_dir = "."
    if not os.path.isdir(parent_dir):
        raise ValueError("destination directory missing")
    encoded = _native_skyh5_attribute_bytes(export.evidence)
    token = os.urandom(8).hex()
    temporary = os.path.join(
        parent_dir, "." + os.path.basename(path) + "." + token + ".skyh5"
    )
    if os.path.lexists(temporary):
        raise ValueError("destination exists")
    published = False
    try:
        writer = wrap_packed_pyradiosky_stokes(observed)
        _named(writer, "write_skyh5")(temporary, clobber=False, data_compression=None)
        file_cls = _load_attr("h5py", "File")
        handle = file_cls(temporary, "a")
        try:
            handle.attrs[_FILE_ATTRIBUTE] = encoded.decode("utf-8")
            handle.flush()
        finally:
            handle.close()
        descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        staged = load_native_pyradiosky_export(temporary)
        require_native_export(staged)
        _require(
            staged.evidence.record.transfer_id == export.evidence.record.transfer_id,
            "staged transfer differs",
        )
        _require(
            staged.evidence.record.output_payload_sha256
            == export.evidence.record.output_payload_sha256,
            "staged payload differs",
        )
        if os.path.lexists(path):
            raise ValueError("destination exists")
        os.replace(temporary, path)
        published = True
    finally:
        if not published and os.path.lexists(temporary):
            os.unlink(temporary)
    _require(os.path.isfile(path), "publish failed")
    after = _observed_pyradiosky_payload(export.model)
    _require(
        (
            after.frequencies.tobytes(),
            after.pixel_ids.tobytes(),
            after.stokes.tobytes(),
        )
        == parent_words,
        "parent mutated",
    )
    _require(_named(export.model, "history") == history, "parent mutated")
    require_native_export(export)


def _permutation_source_indices(permutation: bytes) -> tuple[int, ...]:
    decoded: object = json.loads(permutation.decode("utf-8"))
    if not _is_object_dict(decoded):
        raise ValueError("expected frequency permutation object")
    raw: object = decoded["source_indices"] if "source_indices" in decoded else None
    if not _is_object_list(raw):
        raise ValueError("invalid source index")
    checked: list[int] = []
    for item in raw:
        if type(item) is not int:
            raise ValueError("invalid source index")
        checked.append(item)
    return tuple(checked)


def _restore_frequency_axis(array: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    restored = np.empty_like(array)
    restored[np.asarray(indices, dtype=np.int64)] = array
    return np.ascontiguousarray(restored)


def _identity_owner_from_sorted(
    owner: HealpixData, indices: tuple[int, ...]
) -> HealpixData:
    maps = owner.maps
    q_maps = owner.q_maps
    u_maps = owner.u_maps
    v_maps = owner.v_maps
    if q_maps is None or u_maps is None or v_maps is None:
        raise ValueError("sorted child requires all Stokes components")
    _require(maps.shape[0] == len(indices), "permutation length differs")
    return HealpixData(
        maps=_restore_frequency_axis(maps, indices),
        q_maps=_restore_frequency_axis(q_maps, indices),
        u_maps=_restore_frequency_axis(u_maps, indices),
        v_maps=_restore_frequency_axis(v_maps, indices),
        frequencies=_restore_frequency_axis(owner.frequencies, indices),
        nside=owner.nside,
        hpx_inds=owner.hpx_inds,
        coordinate_frame=owner.coordinate_frame,
        ordering=owner.ordering,
        i_unit=owner.i_unit,
        q_unit=owner.q_unit,
        u_unit=owner.u_unit,
        v_unit=owner.v_unit,
        i_brightness_conversion=owner.i_brightness_conversion,
        q_brightness_conversion=owner.q_brightness_conversion,
        u_brightness_conversion=owner.u_brightness_conversion,
        v_brightness_conversion=owner.v_brightness_conversion,
    )


def _require_sorted_child(
    owner: HealpixData,
    *,
    brightness_conversion: BrightnessConversion,
    expected: NativeChainEvidence,
) -> None:
    transfer: object = expected.transfer_evidence
    if transfer is not None:
        raise ValueError("sorted child has no transfer")
    if not _is_identity_parent(expected.parent_evidence):
        raise ValueError("expected identity parent evidence")
    if not _is_tangent_frame(expected.tangent_frame):
        raise ValueError("expected a canonical tangent frame")
    if expected.brightness_conversion is not brightness_conversion:
        raise ValueError("native identity materialization mismatch")
    if owner.tangent_polarization_frame != expected.tangent_frame:
        raise ValueError("native identity materialization mismatch")
    parameters = expected.operation_parameters_json
    if not _is_exact_tuple(parameters) or len(parameters) != 1:
        raise ValueError("sorted child requires one frequency permutation")
    permutation = parameters[0]
    if type(permutation) is not bytes:
        raise ValueError("sorted child requires one frequency permutation")
    indices = _permutation_source_indices(permutation)
    parent_owner = _identity_owner_from_sorted(owner, indices)
    require_native_identity(
        parent_owner,
        brightness_conversion=brightness_conversion,
        source_profile=_CANONICAL,
        tangent_frame=expected.tangent_frame,
        expected=expected.parent_evidence,
    )
    payload = bind_healpix_payload(owner, brightness_conversion=brightness_conversion)
    rebuilt = bind_sorted_canonical_child(
        parent_owner,
        brightness_conversion=brightness_conversion,
        source_profile=_CANONICAL,
        tangent_frame=expected.tangent_frame,
        parent_evidence=expected.parent_evidence,
        source_indices=indices,
        output_payload_sha256=payload.payload_sha256,
        output_payload_metadata_json=payload.metadata_json,
    )
    if expected != rebuilt:
        raise ValueError("native chain materialization mismatch")


def require_native_materialization(
    owner: object,
    *,
    brightness_conversion: object,
    expected: object,
) -> None:
    """Dispatch identity or depth-1 sorted-child evidence by exact type.

    require_native_identity stays identity-only. This consumer does not export,
    permute a published owner, or accept a bag of operations without replay.
    """
    if not _is_healpix(owner):
        raise ValueError("expected HealpixData")
    if _is_identity_parent(expected):
        if not _is_brightness_conversion(brightness_conversion):
            raise ValueError("native identity materialization mismatch")
        require_native_identity(
            owner,
            brightness_conversion=brightness_conversion,
            source_profile=_CANONICAL,
            tangent_frame=owner.tangent_polarization_frame,
            expected=expected,
        )
        return
    if not _is_chain_evidence(expected):
        raise ValueError("native materialization requires typed evidence")
    if not _is_rayleigh_jeans(brightness_conversion):
        raise ValueError("sorted child requires rayleigh-jeans")
    _require_sorted_child(
        owner,
        brightness_conversion=brightness_conversion,
        expected=expected,
    )
