"""Row 49: the disjointness gate's policy for every pair of inputs.

Every input contributes a diffuse layer (HEALPix payload) and/or a point
layer; a hybrid contributes both. The truth table below covers every pair of
input kinds (point, map, hybrid) against every state of footprint knowledge
(disjoint, overlapping, unknown), with provenance that proves nothing about
double counting (maps not source-subtracted, catalogue bands that overlap).
Separate tests show each remaining rule passing when its provenance does
prove disjointness, and the monopole and CMB rules.
"""

from __future__ import annotations

import warnings

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    CmbBrightness,
    HealpixData,
    MonopoleConvention,
    SkyCoverage,
    SkyFootprint,
    SkyModel,
    SkyProvenance,
    SourceSubtractionStatus,
    create_from_arrays,
    prepare_sky_model,
)
from radiosim.core.sky.combine.disjointness import (
    check_physical_disjointness,
    footprint_relation,
)
from radiosim.core.sky.combine.merge import (
    _merge_angular_resolution,
    merge_monopole_in_intensity,
    merge_provenance,
)
from radiosim.core.sky.containers.constants import BrightnessConversion

PRECISION = PrecisionConfig.double()
NSIDE = 8
NPIX = hp.nside2npix(NSIDE)
FREQS = np.array([150e6, 160e6])
NORTH = SkyFootprint(nside=NSIDE, hpx_inds=np.arange(NPIX // 2))
SOUTH = SkyFootprint(nside=NSIDE, hpx_inds=np.arange(NPIX // 2, NPIX))


def _coverage(footprint_state: str, side: str) -> dict[str, object]:
    """Coverage kwargs: 'disjoint' puts the two sides in opposite hemispheres,
    'overlapping' both in the north, 'unknown' declares partial sky only."""
    if footprint_state == "unknown":
        return {"sky_coverage": SkyCoverage.PARTIAL_SKY}
    if footprint_state == "overlapping" or side == "a":
        return {"coverage_footprint": NORTH}
    return {"coverage_footprint": SOUTH}


def _point_payload(side: str, *, flux_lo: float = 1.0, flux_hi: float = 10.0):
    dec = np.array([0.4, 0.6]) if side == "a" else np.array([-0.4, -0.6])
    return create_from_arrays(
        ra_rad=np.array([0.5, 1.5]),
        dec_rad=dec,
        flux=np.array([flux_lo, flux_hi]),
        reference_frequency=150e6,
        precision=PRECISION,
    ).point


def _healpix_payload(footprint: SkyFootprint | None, value: float = 1.0):
    if footprint is None:
        return HealpixData(
            maps=np.full((FREQS.size, NPIX), value),
            nside=NSIDE,
            frequencies=FREQS,
            coordinate_frame="icrs",
        )
    return HealpixData(
        maps=np.full((FREQS.size, footprint.hpx_inds.size), value),
        nside=NSIDE,
        frequencies=FREQS,
        coordinate_frame="icrs",
        hpx_inds=footprint.hpx_inds,
    )


def _model(kind: str, footprint_state: str, side: str, **provenance) -> SkyModel:
    """A point, map or hybrid input whose provenance proves no disjointness."""
    coverage = _coverage(footprint_state, side)
    fields: dict[str, object] = {
        "monopole_convention": MonopoleConvention.ABSOLUTE_NO_CMB,
        "source_subtraction": SourceSubtractionStatus.NONE,
        "flux_completeness_jy": (1.0, 10.0),
        "flux_completeness_freq_hz": 150e6,
        **coverage,
    }
    fields.update(provenance)
    footprint = coverage.get("coverage_footprint")
    # An unknown footprint still needs a payload: use the side's hemisphere.
    payload_footprint = (
        footprint
        if isinstance(footprint, SkyFootprint)
        else (NORTH if side == "a" else SOUTH)
    )
    return SkyModel(
        point=None if kind == "map" else _point_payload(side),
        healpix=None if kind == "point" else _healpix_payload(payload_footprint),
        model_name=f"{kind}_{side}",
        provenance=SkyProvenance(**fields),
        precision=PRECISION,
    )


def _gate(models, policy="error", **kwargs) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            check_physical_disjointness(models, policy, **kwargs)
    except ValueError as exc:
        return "refuse: " + str(exc)
    return "pass"


# (kind_a, kind_b) -> outcome when the footprints overlap or are unknown.
# Disjoint footprints share no sky and pass in every cell.
SHARED_SKY_OUTCOME = {
    ("point", "point"): "refuse",  # rule P: overlapping bands
    ("point", "map"): "refuse",  # rules 2.1/2.2: map not subtracted
    ("point", "hybrid"): "refuse",  # both of the above
    ("map", "map"): "pass",  # no double-counting rule for two maps
    ("map", "hybrid"): "refuse",  # map vs the hybrid's points
    ("hybrid", "hybrid"): "refuse",  # each map vs the other's points
}


@pytest.mark.parametrize("footprint_state", ["disjoint", "overlapping", "unknown"])
@pytest.mark.parametrize(("kind_a", "kind_b"), list(SHARED_SKY_OUTCOME))
def test_truth_table(kind_a, kind_b, footprint_state):
    a = _model(kind_a, footprint_state, "a")
    b = _model(kind_b, footprint_state, "b")
    expected = (
        "pass"
        if footprint_state == "disjoint"
        else SHARED_SKY_OUTCOME[(kind_a, kind_b)]
    )
    outcome = _gate([a, b])
    assert outcome.split(":")[0] == expected, outcome
    # The order of the inputs does not matter.
    assert _gate([b, a]).split(":")[0] == expected


def test_truth_table_reasons_name_the_layers_and_the_footprints():
    a = _model("hybrid", "unknown", "a")
    b = _model("point", "unknown", "b")
    outcome = _gate([a, b])
    assert "hybrid_a (diffuse) + point_b (point)" in outcome
    assert "hybrid_a (point) + point_b (point)" in outcome
    assert "footprints not known to be disjoint" in outcome
    outcome = _gate([_model("map", "overlapping", "a"), b.replace()])
    # map_a overlaps point_b's unknown footprint: still not known disjoint.
    assert "footprints not known to be disjoint" in outcome


def test_a_hybrid_map_is_checked_against_another_catalogue():
    """Audit medium 31: the hybrid's map was never treated as diffuse."""
    hybrid = _model("hybrid", "overlapping", "a")
    catalogue = _model("point", "overlapping", "b", flux_completeness_jy=(10.0, np.inf))
    # Bands tile, so rule P passes; the hybrid's unsubtracted map still fails.
    outcome = _gate([hybrid, catalogue])
    assert "hybrid_a (diffuse) + point_b (point)" in outcome
    assert "hybrid_a (point) + point_b (point)" not in outcome


class TestFootprintRelation:
    def test_full_sky_overlaps_anything(self):
        full = _model("map", "overlapping", "a").replace(
            provenance=SkyProvenance(sky_coverage=SkyCoverage.FULL_SKY)
        )
        assert footprint_relation(full, _model("point", "unknown", "b")) == (
            "overlapping"
        )

    def test_different_nsides_are_compared_on_the_coarser_grid(self):
        # NSIDE 16 children of the north half vs the south half at NSIDE 8.
        fine_north = SkyFootprint(
            nside=16,
            hpx_inds=hp.nest2ring(
                16,
                np.concatenate(
                    [
                        np.arange(4 * p, 4 * p + 4)
                        for p in hp.ring2nest(NSIDE, NORTH.hpx_inds)
                    ]
                ),
            ),
        )
        a = _model("map", "overlapping", "a")
        a = a.replace(provenance=SkyProvenance(coverage_footprint=fine_north))
        b = _model("map", "disjoint", "b")
        assert footprint_relation(a, b) == "disjoint"
        one_shared = SkyFootprint(nside=16, hpx_inds=fine_north.hpx_inds[:1])
        c = a.replace(provenance=SkyProvenance(coverage_footprint=one_shared))
        assert footprint_relation(c, _model("map", "overlapping", "b")) == (
            "overlapping"
        )

    def test_different_frames_are_unknown(self):
        galactic = SkyFootprint(
            nside=NSIDE, hpx_inds=SOUTH.hpx_inds, coordinate_frame="galactic"
        )
        a = _model("map", "disjoint", "a")
        b = a.replace(provenance=SkyProvenance(coverage_footprint=galactic))
        assert footprint_relation(a, b) == "unknown"


class TestRulesThatPass:
    def test_rule_p_bands_that_tile_pass(self):
        confusion = _model(
            "point", "overlapping", "a", flux_completeness_jy=(0.01, 5.0)
        )
        catalogue = _model(
            "point", "overlapping", "b", flux_completeness_jy=(5.0, np.inf)
        )
        assert _gate([confusion, catalogue]) == "pass"

    def test_rule_p_scales_the_band_to_one_frequency(self):
        # 5 Jy at 300 MHz is 5 * 2**0.7 = 8.12 Jy at 150 MHz (alpha -0.7).
        a = _model("point", "overlapping", "a", flux_completeness_jy=(8.0, np.inf))
        b = _model(
            "point",
            "overlapping",
            "b",
            flux_completeness_jy=(0.1, 5.0),
            flux_completeness_freq_hz=300e6,
        )
        assert "overlap in [8, 8.1" in _gate([a, b])
        assert _gate([a, b], alpha=0.0) == "pass"

    def test_rule_2_1_fully_subtracted_map_passes(self):
        m = _model(
            "map", "overlapping", "a", source_subtraction=SourceSubtractionStatus.ALL
        )
        assert _gate([m, _model("point", "overlapping", "b")]) == "pass"

    @pytest.mark.parametrize(
        ("floor", "expected"),
        [(4.0, "pass"), (5.0, "coverage gap"), (3.0, "double-counted")],
    )
    def test_rule_2_2_passes_only_at_the_floor(self, floor, expected):
        m = _model(
            "map",
            "overlapping",
            "a",
            source_subtraction=SourceSubtractionStatus.ABOVE_THRESHOLD,
            source_subtraction_threshold_jy=4.0,
            source_subtraction_freq_hz=150e6,
            source_subtraction_gate_mode="reference",
        )
        p = _model("point", "overlapping", "b", flux_completeness_jy=(floor, 50.0))
        outcome = _gate([m, p])
        assert (outcome == "pass") if expected == "pass" else expected in outcome

    @pytest.mark.parametrize(
        ("relative_offset", "expected"),
        [
            (0.0, "pass"),
            (1e-13, "pass"),
            (-1e-13, "pass"),
            (1e-11, "coverage gap"),
            (-1e-11, "double-counted"),
        ],
    )
    def test_rule_2_2_tolerance_is_1e_12(self, relative_offset, expected):
        """The gate forgives rounding of the scaled cut and nothing larger."""
        scaled_cut = 2.0 * (200e6 / 408e6) ** -0.7
        m = _model(
            "map",
            "overlapping",
            "a",
            source_subtraction=SourceSubtractionStatus.ABOVE_THRESHOLD,
            source_subtraction_threshold_jy=2.0,
            source_subtraction_freq_hz=408e6,
            source_subtraction_gate_mode="reference",
        )
        p = _model(
            "point",
            "overlapping",
            "b",
            flux_completeness_jy=(scaled_cut * (1.0 + relative_offset), 50.0),
            flux_completeness_freq_hz=200e6,
        )
        outcome = _gate([m, p])
        assert (outcome == "pass") if expected == "pass" else expected in outcome


class TestProvenanceRanges:
    @pytest.mark.parametrize(
        "band",
        [(5.0, 3.0), (-1.0, 3.0), (np.nan, 3.0), (1.0, np.nan), (np.inf, np.inf)],
    )
    def test_bad_flux_band_is_refused(self, band):
        with pytest.raises(ValueError, match="flux_completeness_jy"):
            SkyProvenance(flux_completeness_jy=band)

    @pytest.mark.parametrize("band", [(0.0, 0.0), (1.0, np.inf), (2.0, 2.0)])
    def test_ordered_flux_band_is_kept(self, band):
        assert SkyProvenance(flux_completeness_jy=band).flux_completeness_jy == band

    @pytest.mark.parametrize("scales", [(1.0, 0.1), (-0.1, 1.0), (0.0, np.inf)])
    def test_bad_angular_range_is_refused(self, scales):
        with pytest.raises(ValueError, match="angular_resolution_rad"):
            SkyProvenance(angular_resolution_rad=scales)

    def test_merged_angular_range_is_the_union(self):
        """Audit medium 33: (1 deg, pi) + (2', 10') gave (2', 10')."""
        a = _model(
            "point", "overlapping", "a", angular_resolution_rad=(np.radians(1.0), np.pi)
        )
        b = _model(
            "point",
            "overlapping",
            "b",
            angular_resolution_rad=(np.radians(2 / 60), np.radians(10 / 60)),
        )
        assert _merge_angular_resolution([a, b]) == (np.radians(2 / 60), np.pi)


class TestMonopoleDeclarations:
    def test_point_only_input_need_not_declare(self):
        """cmp-design-5: a catalogue has no diffuse sky-average level."""
        m = _model(
            "map", "overlapping", "a", source_subtraction=SourceSubtractionStatus.ALL
        )
        p = _model("point", "overlapping", "b", monopole_convention="unknown")
        assert _gate([m, p]) == "pass"

    def test_map_that_declares_nothing_is_refused_under_error(self):
        m = _model(
            "map",
            "overlapping",
            "a",
            monopole_convention="unknown",
            source_subtraction=SourceSubtractionStatus.ALL,
        )
        p = _model("point", "overlapping", "b")
        assert "have monopole_convention=UNKNOWN. Each carries a HEALPix map" in _gate(
            [m, p]
        )
        with pytest.warns(UserWarning, match="monopole_convention=UNKNOWN"):
            check_physical_disjointness([m, p], "warn")
        assert _gate([m, p], policy="allow") == "pass"

    def test_hybrid_that_declares_nothing_is_refused(self):
        h = _model(
            "hybrid",
            "disjoint",
            "a",
            monopole_convention="unknown",
        )
        assert "monopole_convention=UNKNOWN" in _gate(
            [h, _model("map", "disjoint", "b")]
        )

    def test_point_declared_convention_still_checked(self):
        m = _model("map", "disjoint", "a", monopole_convention="mean_subtracted")
        p = _model("point", "disjoint", "b", monopole_convention="absolute_no_cmb")
        assert "incompatible monopole conventions" in _gate([m, p], policy="allow")

    @pytest.mark.parametrize(
        "other", ["absolute_with_cmb", "absolute_no_cmb", "mean_subtracted"]
    )
    def test_no_monopole_combines_with_every_convention(self, other):
        """Row 73 review: a CMB-only PySM3 load was refused against templates."""
        anisotropy = _model(
            "map", "overlapping", "a", monopole_convention="no_monopole"
        )
        template = _model("map", "overlapping", "b", monopole_convention=other)
        assert _gate([anisotropy, template]) == "pass"
        merged = merge_provenance([anisotropy, template])
        assert merged.monopole_convention == MonopoleConvention(other)

    def test_mean_subtracted_is_still_refused_against_absolute(self):
        a = _model("map", "overlapping", "a", monopole_convention="mean_subtracted")
        b = _model("map", "overlapping", "b")
        assert "incompatible monopole conventions" in _gate([a, b], policy="allow")

    def test_only_no_monopole_inputs_merge_to_no_monopole(self):
        a = _model("map", "overlapping", "a", monopole_convention="no_monopole")
        b = _model("map", "overlapping", "b", monopole_convention="no_monopole")
        assert merge_provenance([a, b]).monopole_convention == (
            MonopoleConvention.NO_MONOPOLE
        )


def _cmb_patch(footprint_state, side, form="rayleigh_jeans", **extra):
    return _model(
        "map",
        footprint_state,
        side,
        monopole_convention="absolute_with_cmb",
        cmb_brightness=form,
        **extra,
    )


class TestCmbMonopoleFollowsFootprints:
    """Row 48 review: two disjoint absolute_with_cmb patches were refused."""

    @pytest.mark.parametrize("policy", ["error", "warn", "allow"])
    @pytest.mark.parametrize("assume_disjoint", [False, True])
    def test_disjoint_patches_pass(self, policy, assume_disjoint):
        a, b = _cmb_patch("disjoint", "a"), _cmb_patch("disjoint", "b")
        assert _gate([a, b], policy, assume_disjoint=assume_disjoint) == "pass"

    def test_disjoint_patches_keep_their_own_values(self):
        a = _cmb_patch("disjoint", "a").replace(healpix=_healpix_payload(NORTH, 3.0))
        b = _cmb_patch("disjoint", "b").replace(healpix=_healpix_payload(SOUTH, 4.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = prepare_sky_model([a, b], precision=PRECISION, assume_disjoint=True)
        dense = out.healpix.to_dense() if out.healpix.is_sparse else out.healpix
        np.testing.assert_array_equal(dense.maps[0, : NPIX // 2], 3.0)
        np.testing.assert_array_equal(dense.maps[0, NPIX // 2 :], 4.0)
        # The union covers the sky with one CMB per pixel; it is not refused.
        assert out.provenance.sky_coverage is SkyCoverage.FULL_SKY
        assert out.provenance.cmb_brightness is CmbBrightness.RAYLEIGH_JEANS

    @pytest.mark.parametrize("assume_disjoint", [False, True])
    @pytest.mark.parametrize("policy", ["error", "warn", "allow"])
    @pytest.mark.parametrize(
        ("state", "why"),
        [
            ("overlapping", "their footprints overlap"),
            ("unknown", "not known to be disjoint"),
        ],
    )
    def test_shared_or_unknown_sky_is_refused(
        self, state, why, policy, assume_disjoint
    ):
        a, b = _cmb_patch(state, "a"), _cmb_patch(state, "b")
        outcome = _gate([a, b], policy, assume_disjoint=assume_disjoint)
        assert outcome.startswith("refuse") and why in outcome

    def test_full_sky_input_is_refused_next_to_a_patch(self):
        full = _model(
            "map",
            "overlapping",
            "a",
            monopole_convention="absolute_with_cmb",
            cmb_brightness="rayleigh_jeans",
            coverage_footprint=None,
            sky_coverage=SkyCoverage.FULL_SKY,
        ).replace(healpix=_healpix_payload(None))
        outcome = _gate([full, _cmb_patch("disjoint", "b")], "allow")
        assert "count the CMB twice" in outcome


class TestCmbForm:
    """Row 73 review: the gate could not tell RJ from thermodynamic CMB."""

    @pytest.mark.parametrize(
        ("form_a", "form_b"),
        [
            ("rayleigh_jeans", "thermodynamic"),
            ("linearized", "thermodynamic"),
            ("rayleigh_jeans", "linearized"),
        ],
    )
    @pytest.mark.parametrize("policy", ["error", "warn", "allow"])
    def test_different_forms_are_refused_under_every_policy(
        self, policy, form_a, form_b
    ):
        a = _cmb_patch("disjoint", "a", form_a)
        b = _cmb_patch("disjoint", "b", form_b)
        assert "different brightness forms" in _gate([a, b], policy)

    def test_anisotropy_and_monopole_must_share_the_form(self):
        anisotropy = _model(
            "map",
            "overlapping",
            "a",
            monopole_convention="no_monopole",
            cmb_brightness="rayleigh_jeans",
        )
        monopole = _model(
            "map",
            "overlapping",
            "b",
            monopole_convention="absolute_with_cmb",
            cmb_brightness="thermodynamic",
        )
        assert "different brightness forms" in _gate([anisotropy, monopole], "allow")
        same = monopole.replace(
            provenance=monopole.provenance.replace(cmb_brightness="rayleigh_jeans")
        )
        assert _gate([anisotropy, same]) == "pass"

    def test_undeclared_form_follows_the_policy(self):
        a = _cmb_patch("disjoint", "a")
        b = _cmb_patch("disjoint", "b", None)
        assert "declare no cmb_brightness" in _gate([a, b], "error")
        with pytest.warns(UserWarning, match="declare no cmb_brightness"):
            check_physical_disjointness([a, b], "warn")
        assert _gate([a, b], "allow") == "pass"

    def test_a_single_carrier_needs_no_form(self):
        a = _cmb_patch("overlapping", "a", None)
        assert _gate([a, _model("map", "overlapping", "b")]) == "pass"

    def test_form_round_trips_through_the_provenance_dict(self):
        prov = SkyProvenance(
            monopole_convention="absolute_with_cmb", cmb_brightness="thermodynamic"
        )
        assert SkyProvenance.from_dict(prov.to_dict()).cmb_brightness is (
            CmbBrightness.THERMODYNAMIC
        )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "label", [BrightnessConversion.RAYLEIGH_JEANS, BrightnessConversion.PLANCK]
)
def test_non_finite_monopole_gives_none(bad, label):
    """Row 48 review: a non-finite RJ value with a Planck target raised."""
    a = _model("map", "overlapping", "a").replace(brightness_conversion=label)
    a = a.replace(provenance=SkyProvenance(monopole_k=bad, sky_coverage="full_sky"))
    b = _model("map", "overlapping", "b")
    b = b.replace(provenance=SkyProvenance(monopole_k=1.0, sky_coverage="full_sky"))
    for target in BrightnessConversion:
        assert (
            merge_monopole_in_intensity([a, b], frequency_hz=150e6, target=target)
            is None
        )


def test_single_hybrid_prepared_as_a_map_bins_its_sources():
    """Row 48 review: a lone hybrid kept its point payload and never binned it."""
    k_b, c = 1.380649e-23, 299792458.0
    flux = np.array([100.0, 30.0])
    points = create_from_arrays(
        ra_rad=np.array([0.5, 2.0]),
        dec_rad=np.array([0.3, -0.8]),
        flux=flux,
        reference_frequency=150e6,
        precision=PRECISION,
    ).point
    base_k = 2.0
    hybrid = SkyModel(
        point=points,
        healpix=_healpix_payload(None, base_k),
        model_name="lone",
        provenance=SkyProvenance(
            monopole_convention="absolute_no_cmb", sky_coverage="full_sky"
        ),
        precision=PRECISION,
    )
    out = prepare_sky_model([hybrid], representation="healpix_map", precision=PRECISION)
    assert out.point is None or out.point.is_empty
    assert out.model_name == "lone"
    omega = 4 * np.pi / NPIX
    for channel, nu in enumerate(FREQS):
        # Rayleigh-Jeans: S = 2 k T nu^2 / c^2 * Omega per pixel.
        jy = 2 * k_b * (out.healpix.maps[channel] - base_k) * nu**2 / c**2 * omega
        np.testing.assert_allclose(jy.sum() / 1e-26, flux.sum(), rtol=1e-12)
