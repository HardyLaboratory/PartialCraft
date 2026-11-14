"""Tests for the per-position ProteinMPNN composition bias.

The bias is only worth having if it lands where the mask says and nowhere else,
which is the same property the masked hydrophobicity term turned on: the
unmasked version of that term stripped 12.8 points of interface hydrophobicity.
So the tests here are mostly about *where* the matrix is non-zero, and about it
being added to — never replacing — the ``omit_AAs`` and fixed-position biases
ColabDesign puts in the same input.
"""

import types

import numpy as np
import pytest
from conftest import load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def mbias():
    return load_module("mpnn_bias")


@pytest.fixture(scope="module")
def hyd():
    return load_module("hydrophobicity")


def _two_chains(n_b=40, n_t=40, seed=41):
    """A binder and a target close enough to form a contact interface."""
    rng = np.random.default_rng(seed)
    pb = rng.normal(0, 6.5, (n_b, 3)).astype(np.float32)
    pt = rng.normal(0, 5.0, (n_t, 3)).astype(np.float32) + np.array([18.0, 0, 0], np.float32)

    def backbone(p):
        x = np.zeros((len(p), 4, 3), np.float32)
        x[:, 0] = p + rng.normal(0, 0.4, p.shape)      # N
        x[:, 1] = p                                     # CA
        x[:, 2] = p + rng.normal(0, 0.4, p.shape)      # C
        x[:, 3] = p + rng.normal(0, 0.4, p.shape)      # O
        return x

    return backbone(pt), backbone(pb)


def _fake_model(x_target, x_binder, seq_idx=None, omit=None, fix_pos=None):
    """The parts of a prepped ``mk_mpnn_model`` that the bias builder reads."""
    X = np.concatenate([x_target, x_binder], 0)
    L = X.shape[0]
    S = np.zeros((L,), np.int32) if seq_idx is None else np.asarray(seq_idx, np.int32)
    bias = np.zeros((L, 20), np.float32)
    inputs = {"X": X, "S": S, "bias": bias,
              "mask": np.ones((L,), np.float32),
              "chain_idx": np.concatenate([np.zeros(len(x_target)), np.ones(len(x_binder))])}
    if omit is not None:
        for aa in omit:
            bias[..., aa] -= 1e6
    if fix_pos is not None:
        fix_pos = np.asarray(fix_pos, np.int32)
        inputs["fix_pos"] = fix_pos
        bias[fix_pos] = 1e7 * np.eye(21, dtype=np.float32)[S][fix_pos, :20]
    return types.SimpleNamespace(
        _inputs=inputs, _lengths=np.array([len(x_target), len(x_binder)]))


def _weights(mbias, x_target, x_binder):
    return mbias.backbone_weights(_fake_model(x_target, x_binder))


# ---------------------------------------------------------------------------
# The property vectors, where a wrong entry moves the target silently
# ---------------------------------------------------------------------------


def test_charge_vector_matches_the_formal_charges(mbias):
    v = mbias.charge_vector(ph=7.4)
    by_aa = dict(zip(mbias.RESTYPES, v, strict=False))
    for aa in "KR":
        assert by_aa[aa] == pytest.approx(1.0)
    for aa in "DE":
        assert by_aa[aa] == pytest.approx(-1.0)
    for aa in "AGLIVFWYSTNQMCP":
        assert by_aa[aa] == 0.0
    # histidine is fractional at neutral pH and half protonated at its pKa
    assert by_aa["H"] == pytest.approx(0.0388, abs=1e-3)
    assert dict(zip(mbias.RESTYPES, mbias.charge_vector(ph=6.0), strict=False))[
        "H"
    ] == pytest.approx(0.5)


def test_oxidation_vector_selects_methionine_and_tryptophan(mbias):
    v = mbias.oxidation_vector()
    assert {aa for aa, f in zip(mbias.RESTYPES, v, strict=False) if f > 0} == set("MW")


def test_hydrophobicity_axis_reuses_the_hallucination_term_vector(mbias, hyd):
    np.testing.assert_array_equal(mbias.property_vector("hydrophobicity"),
                                  hyd.apolar_vector())


def test_unknown_property_or_mask_is_rejected_at_spec_time(mbias):
    with pytest.raises(KeyError):
        mbias.BiasAxis(property="not_a_property", weight=1.0)
    with pytest.raises(KeyError):
        mbias.BiasAxis(property="charge", weight=1.0, mask="not_a_mask")
    with pytest.raises(ValueError):
        mbias.BiasAxis(property="charge", weight=1.0, mode="band")


# ---------------------------------------------------------------------------
# The masks, which must be the hallucination term's masks
# ---------------------------------------------------------------------------


def test_masks_come_from_the_shared_position_weights(mbias, hyd):
    """A second, divergent implementation of burial or interface contact is the
    failure this pins: both hooks must read the same geometry."""
    x_t, x_b = _two_chains()
    got = mbias.backbone_weights(_fake_model(x_t, x_b))
    want = hyd.position_weights(
        jnp.asarray(x_b[:, 0]), jnp.asarray(x_b[:, 1]), jnp.asarray(x_b[:, 2]),
        jnp.asarray(x_t[:, 0]), jnp.asarray(x_t[:, 1]), jnp.asarray(x_t[:, 2]),
        temperature=0.25, surface_cutoff=2.0, interface_cutoff=8.0)
    for key in ("burial", "exposure", "interface"):
        np.testing.assert_allclose(got[key], np.asarray(want[key]), atol=1e-5)


def test_exposed_and_buried_masks_partition_the_chain(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    np.testing.assert_allclose(mbias.mask_vector("exposed", w)
                               + mbias.mask_vector("buried", w),
                               np.ones(len(x_b), np.float32), atol=1e-5)


def test_the_interface_mask_is_non_trivial_on_this_geometry(mbias):
    """Guards every masking assertion below: if nothing were at the interface
    the "zero at the interface" tests would pass vacuously."""
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    assert (w["interface"] > 0.9).sum() >= 3
    assert (w["interface"] < 0.1).sum() >= 3
    assert (w["exposure"] > 0.5).sum() >= 3


# ---------------------------------------------------------------------------
# Where the matrix is zero and where it is not
# ---------------------------------------------------------------------------


def test_bias_is_zero_at_interface_positions_and_negative_elsewhere(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    axis = mbias.BiasAxis(property="hydrophobicity", weight=3.0,
                          mask="exposed_non_interface")
    bias = mbias.build_bias_matrix([axis], w)

    apolar = mbias.property_vector("hydrophobicity") > 0
    iface = w["interface"] > 0.99
    open_surface = (w["interface"] < 0.01) & (w["exposure"] > 0.5)
    assert iface.sum() >= 3 and open_surface.sum() >= 3

    assert np.abs(bias[iface]).max() < 1e-2, "the interface must not be pushed on"
    assert bias[open_surface][:, apolar].max() < -1.0
    # polar columns are untouched everywhere: the axis penalises, it does not reward
    assert np.abs(bias[:, ~apolar]).max() == 0.0


def test_a_buried_mask_moves_the_bias_to_the_core(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    surface = mbias.build_bias_matrix(
        [mbias.BiasAxis("hydrophobicity", 3.0, mask="exposed")], w)
    core = mbias.build_bias_matrix(
        [mbias.BiasAxis("hydrophobicity", 3.0, mask="buried")], w)
    exposed = w["exposure"] > 0.9
    buried = w["exposure"] < 0.1
    assert np.abs(surface[exposed]).max() > np.abs(core[exposed]).max()
    assert np.abs(core[buried]).max() > np.abs(surface[buried]).max()


def test_the_bias_never_exceeds_the_axis_weight(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    bias = mbias.build_bias_matrix(
        [mbias.BiasAxis("hydrophobicity", 2.5, mask="all")], w)
    assert np.abs(bias).max() == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Band mode
#
# A band on a linear aggregate is measured on the sequence being decoded, so it
# has no entry in a matrix fixed before decoding starts. Its behaviour is in
# tests/test_mpnn_running_band.py; what belongs here is that it does not end up
# in the matrix by any route.
# ---------------------------------------------------------------------------


def _reference(mbias, seq):
    idx = {a: i for i, a in enumerate(mbias.RESTYPES)}
    out = np.zeros((len(seq), 20), np.float32)
    for i, a in enumerate(seq):
        out[i, idx[a]] = 1.0
    return out


def test_the_matrix_refuses_a_band_on_a_running_aggregate(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    axis = mbias.BiasAxis("charge", 4.0, mask="non_interface",
                          mode="band", target=(-6.0, 0.0))
    seq = "D" * 3 + "A" * (len(x_b) - 3)
    with pytest.raises(ValueError, match="apply_band_bias"):
        mbias.build_bias_matrix([axis], w, _reference(mbias, seq))


def test_a_running_band_does_not_reach_the_model_inputs(mbias):
    """The static installer skips it rather than writing a zero row, so ``bias``
    is the identical object afterwards and no float operation touched it."""
    x_t, x_b = _two_chains()
    model = _fake_model(x_t, x_b, omit=[4])
    before = model._inputs["bias"]
    axis = mbias.BiasAxis("charge", 5.0, mask="all", mode="band",
                          target=(-6.0, 0.0))
    assert mbias.apply_composition_bias(model, [axis]) is None
    assert model._inputs["bias"] is before


def test_a_band_on_a_non_linear_aggregate_still_uses_the_matrix(mbias):
    """The isoelectric point has no partial sum to track during decoding, so a
    band on it stays on the static path and keeps needing a reference."""
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    axis = mbias.BiasAxis("charge", 4.0, mask="all", mode="band",
                          aggregate="pi", target=(9.0, 11.0), scale=1.0)
    assert not mbias.is_running_band(axis)
    acidic = "D" * 12 + "A" * (len(x_b) - 12)
    bias = mbias.build_bias_matrix([axis], w, _reference(mbias, acidic))
    assert np.abs(bias).max() > 0.0


# ---------------------------------------------------------------------------
# Isoelectric point: a banded quantity that is not a linear aggregate
# ---------------------------------------------------------------------------


def _counts(mbias, seq):
    return _reference(mbias, seq).sum(0)


def test_isoelectric_point_matches_biopython():
    """The pI is a root of the titration curve, so it is worth checking against
    an independent implementation rather than only against itself. Skipped where
    Biopython is absent.

    Biopython bisects only within [4.05, 12.0] and returns the boundary for
    compositions whose pI falls outside it, so those are excluded — that is its
    search window, not a disagreement, and the next test pins that this
    implementation deliberately has no such window. The residual elsewhere is
    the position-specific terminal correction Biopython applies from the actual
    N- and C-terminal residues, which a composition-only calculation cannot.
    """
    ip = pytest.importorskip("Bio.SeqUtils.IsoelectricPoint")
    mbias = load_module("mpnn_bias")
    checked = 0
    for seq in ("DEEDKKRAAGGLLW", "AAAAAAAAAAGGGG", "DEKRHAAGGYYCCLL",
                "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP",
                "SLEELRERLLKLAEEAKRLAEELKRRGDPEAIRLLEEAVRLLEEAARLLGG"):
        want = ip.IsoelectricPoint(seq).pi()
        if want <= 4.06 or want >= 11.99:
            continue
        got = mbias.isoelectric_point(_counts(mbias, seq))
        assert got == pytest.approx(want, abs=0.06), seq
        checked += 1
    assert checked >= 4, "every case hit Biopython's clamp; the test proved nothing"


def test_the_isoelectric_point_is_not_clamped_to_a_search_window(mbias):
    """A pI pinned to a boundary would make the repel band mis-fire on exactly
    the compositions furthest from the formulation pH — the ones it should
    leave alone."""
    assert mbias.isoelectric_point(_counts(mbias, "DDDDEEEECCYY")) < 4.0
    assert mbias.isoelectric_point(_counts(mbias, "KKKKRRRRHHAAAA")) > 12.0


def test_isoelectric_point_moves_the_right_way(mbias):
    acidic = mbias.isoelectric_point(_counts(mbias, "DDDDEEEEAAAA"))
    basic = mbias.isoelectric_point(_counts(mbias, "KKKKRRRRAAAA"))
    assert acidic < 5.0 < 9.0 < basic
    assert 0.0 <= acidic <= 14.0 and 0.0 <= basic <= 14.0


def test_the_titration_curve_is_zero_at_the_isoelectric_point(mbias):
    counts = _counts(mbias, "DEKRHAAGGYYCC")
    pi = mbias.isoelectric_point(counts)
    assert mbias.titration_charge(counts, pi) == pytest.approx(0.0, abs=1e-3)
    assert mbias.titration_charge(counts, pi - 2.0) > 0
    assert mbias.titration_charge(counts, pi + 2.0) < 0


def _pi_axis(mbias, weight=4.0, prefer="low"):
    return mbias.BiasAxis("charge", weight, mask="non_interface",
                          mode="repel_band", aggregate="pi",
                          target=(6.4, 8.4), scale=1.0, prefer=prefer)


def test_a_pi_outside_the_avoided_band_is_left_alone(mbias):
    """The inverse of the charge band: outside is where it wants to be, so the
    contribution must be exactly zero."""
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    acidic = "D" * 12 + "E" * 8 + "A" * (len(x_b) - 20)
    assert mbias.isoelectric_point(_counts(mbias, acidic)) < 6.4
    bias = mbias.build_bias_matrix([_pi_axis(mbias)], w, _reference(mbias, acidic))
    assert np.array_equal(bias, np.zeros_like(bias))


def test_a_pi_inside_the_avoided_band_is_pushed_out(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    idx = {a: i for i, a in enumerate(mbias.RESTYPES)}
    # histidine titrates inside the avoided band, so the pI lands mid-band
    # rather than a hair from an edge
    neutral = "D" * 4 + "K" * 4 + "H" * 9 + "A" * (len(x_b) - 17)
    assert 6.4 < mbias.isoelectric_point(_counts(mbias, neutral)) < 8.4
    free = int(np.argmax(w["interface"] < 0.01))

    down = mbias.build_bias_matrix([_pi_axis(mbias)], w, _reference(mbias, neutral))
    assert down[free, idx["K"]] < 0 and down[free, idx["D"]] > 0

    up = mbias.build_bias_matrix([_pi_axis(mbias, prefer="high")], w,
                                 _reference(mbias, neutral))
    assert up[free, idx["K"]] > 0 and up[free, idx["D"]] < 0


def test_the_pi_axis_pushes_along_charge_but_is_measured_on_pi(mbias):
    """The point of separating the two: the direction is the charge vector, the
    quantity banded is not a linear function of composition."""
    axis = _pi_axis(mbias)
    assert axis.property == "charge" and axis.aggregate == "pi"
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    # histidine titrates inside the avoided band, so the pI lands mid-band
    # rather than a hair from an edge
    neutral = "D" * 4 + "K" * 4 + "H" * 9 + "A" * (len(x_b) - 17)
    bias = mbias.build_bias_matrix([axis], w, _reference(mbias, neutral))
    charge = mbias.property_vector("charge")
    touched = np.abs(bias).sum(0) > 0
    np.testing.assert_array_equal(touched, np.abs(charge) > 0)


def test_charge_and_pi_axes_are_independent_settings(mbias):
    def get(k, d):
        return 3.0 if k == "mpnn_bias_weight_pi" else d
    axes = mbias.axes_from_settings(get)
    live = [a for a in axes if a.weight]
    assert len(live) == 1 and live[0].aggregate == "pi"
    assert "pi" in mbias.describe(axes, mbias.motif_weights_from_settings(get))


def test_an_unknown_aggregate_or_prefer_is_rejected_at_spec_time(mbias):
    with pytest.raises(KeyError):
        mbias.BiasAxis("charge", 1.0, mode="band", aggregate="nope", target=(0.0, 1.0))
    with pytest.raises(ValueError):
        mbias.BiasAxis("charge", 1.0, mode="repel_band", target=(0.0, 1.0),
                       prefer="sideways")
    with pytest.raises(ValueError):
        mbias.BiasAxis("charge", 1.0, mode="band", target=(5.0, 1.0))


def test_a_repel_band_needs_a_reference(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    with pytest.raises(ValueError):
        mbias.build_bias_matrix([_pi_axis(mbias)], w)


# ---------------------------------------------------------------------------
# Zero weight -- the control arm
# ---------------------------------------------------------------------------


def test_zero_weight_axes_give_an_exactly_zero_matrix(mbias):
    x_t, x_b = _two_chains()
    w = _weights(mbias, x_t, x_b)
    axes = [mbias.BiasAxis("hydrophobicity", 0.0),
            mbias.BiasAxis("charge", 0.0, mode="band", target=(-6.0, 0.0)),
            mbias.BiasAxis("oxidation", 0.0, mask="exposed")]
    bias = mbias.build_bias_matrix(axes, w)
    assert np.array_equal(bias, np.zeros_like(bias))


def test_an_inert_repel_band_also_leaves_the_model_inputs_untouched(mbias):
    """A band axis at a real weight, on a design already where it should be,
    must be as inert as one at weight 0 — same object, not just the same
    values."""
    x_t, x_b = _two_chains()
    idx = {a: i for i, a in enumerate(mbias.RESTYPES)}
    seq_idx = np.full(len(x_t) + len(x_b), idx["D"], np.int32)   # pI far below
    model = _fake_model(x_t, x_b, seq_idx=seq_idx)
    before = model._inputs["bias"]
    assert mbias.apply_composition_bias(model, [_pi_axis(mbias, weight=5.0)]) is None
    assert model._inputs["bias"] is before


def test_zero_weight_leaves_the_model_inputs_untouched(mbias):
    """The strongest form of the control-arm guarantee: not "adds zero" but
    "does not write". The bias array must still be the identical object, so no
    float operation can have perturbed it."""
    x_t, x_b = _two_chains()
    model = _fake_model(x_t, x_b, omit=[4])
    before = model._inputs["bias"]
    delta = mbias.apply_composition_bias(model, mbias.axes_from_settings(lambda k, d: d))
    assert delta is None
    assert model._inputs["bias"] is before


def test_default_settings_switch_everything_off(mbias):
    def get(k, d):
        return d
    assert all(axis.weight == 0.0 for axis in mbias.axes_from_settings(get))
    assert not any(mbias.motif_weights_from_settings(get).values())
    assert mbias.describe(mbias.axes_from_settings(get),
                          mbias.motif_weights_from_settings(get)) == "none"


# ---------------------------------------------------------------------------
# Composition with the biases ColabDesign already puts in the same input
# ---------------------------------------------------------------------------


def test_the_omit_aa_bias_survives_the_composition_bias(mbias):
    """``rm_aa`` is ``bias[..., aa] -= 1e6``. A composition term of a few logit
    units must not be able to bring an omitted residue back."""
    x_t, x_b = _two_chains()
    cys = mbias.RESTYPES.index("C")
    model = _fake_model(x_t, x_b, omit=[cys])
    axes = [mbias.BiasAxis("hydrophobicity", 5.0, mask="all")]
    mbias.apply_composition_bias(model, axes)
    bias = model._inputs["bias"]
    assert bias[:, cys].max() < -1e5
    # every other column carries the composition term, unmodified by the omit
    other = [i for i in range(20) if i != cys]
    assert np.abs(bias[:, other]).max() <= 5.0


def test_fixed_positions_keep_their_pin_and_take_no_composition_bias(mbias):
    """``fix_pos`` is ``bias[p] = 1e7 * eye(21)[S][p, :20]``. Those residues are
    not being chosen, so the composition term must be exactly zero there."""
    x_t, x_b = _two_chains()
    L = len(x_t) + len(x_b)
    seq_idx = np.arange(L) % 20
    fix = np.array([0, 1, 2, len(x_t), len(x_t) + 5], np.int32)
    model = _fake_model(x_t, x_b, seq_idx=seq_idx, fix_pos=fix)
    pinned_before = model._inputs["bias"][fix].copy()

    delta = mbias.apply_composition_bias(
        model, [mbias.BiasAxis("hydrophobicity", 5.0, mask="all")])

    np.testing.assert_array_equal(delta[fix], np.zeros_like(delta[fix]))
    np.testing.assert_array_equal(model._inputs["bias"][fix], pinned_before)
    for p in fix:
        assert model._inputs["bias"][p, seq_idx[p]] == pytest.approx(1e7)


def test_the_composition_bias_is_added_not_assigned(mbias):
    """Two axes, applied one at a time, must equal both applied together."""
    x_t, x_b = _two_chains()
    axes = [mbias.BiasAxis("hydrophobicity", 2.0, mask="exposed_non_interface"),
            mbias.BiasAxis("oxidation", 3.0, mask="exposed")]

    together = _fake_model(x_t, x_b)
    mbias.apply_composition_bias(together, axes)

    stepwise = _fake_model(x_t, x_b)
    mbias.apply_composition_bias(stepwise, [axes[0]])
    mbias.apply_composition_bias(stepwise, [axes[1]])

    np.testing.assert_allclose(stepwise._inputs["bias"], together._inputs["bias"],
                               atol=1e-6)


def test_no_bias_reaches_the_target_chain(mbias):
    """Only the binder is designed; the target rows are pinned and must stay at
    whatever ColabDesign put there."""
    x_t, x_b = _two_chains()
    model = _fake_model(x_t, x_b)
    delta = mbias.apply_composition_bias(
        model, [mbias.BiasAxis("hydrophobicity", 4.0, mask="all")])
    assert np.abs(delta[:len(x_t)]).max() == 0.0
    assert np.abs(delta[len(x_t):]).max() > 0.0


def test_a_monomer_has_no_interface_and_the_mask_falls_back(mbias):
    _, x_b = _two_chains()
    model = types.SimpleNamespace(
        _inputs={"X": x_b, "S": np.zeros(len(x_b), np.int32),
                 "bias": np.zeros((len(x_b), 20), np.float32)},
        _lengths=np.array([len(x_b)]))
    w = mbias.backbone_weights(model)
    assert np.abs(w["interface"]).max() == 0.0
    delta = mbias.apply_composition_bias(
        model, [mbias.BiasAxis("hydrophobicity", 2.0, mask="exposed_non_interface")])
    assert np.abs(delta).max() > 0.0
