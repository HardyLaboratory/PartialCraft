"""Tests for the running-aggregate band bias — the binder's net charge.

The defect these pin: a band written into the static ``[L, 20]`` matrix has to
read its aggregate off some sequence, and the only one available then is the
sequence the backbone arrived with. ProteinMPNN performs inverse folding and
does not carry that sequence forward, so the band was calibrated against a
starting point the sampler never sees — measured, the pool arrives at -2.5 e and
ProteinMPNN decodes to -6.0 e.

So the load-bearing tests here are the ones that say *which* sequence the
running sum is over: the decoded carry, never an input. Everything else — the
sign of the push, saturation, masking — carries over from the static band and is
retested against the kernel that replaced it.
"""

import numpy as np
import pytest
from conftest import load_module, load_mpnn_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def bb():
    return load_mpnn_module("band_bias")


@pytest.fixture(scope="module")
def mbias():
    return load_module("mpnn_bias")


# ---------------------------------------------------------------------------
# Helpers: a partially decoded sequence and a one-band spec
# ---------------------------------------------------------------------------


def _carry(bb, length, placed):
    """``[L, 21]`` scan carry with ``placed`` = {position: residue} decoded."""
    S = np.zeros((length, len(bb.MPNN_ALPHABET)), np.float32)
    for pos, aa in placed.items():
        S[pos, bb.MPNN_ALPHABET.index(aa)] = 1.0
    return jnp.asarray(S)


def _charge_20(mbias):
    return mbias.charge_vector(ph=7.4)


def _spec(mbias, length, low, high, weight=4.0, scale=5.0,
          member=None, mask=None):
    charge = _charge_20(mbias)
    return {
        "member": np.ones(length, np.float32) if member is None else member,
        "mask": np.ones(length, np.float32) if mask is None else mask,
        "value": charge,
        "direction": charge,
        "low": low,
        "high": high,
        "scale": scale,
        "weight": weight,
    }


def _col(bb, bias, aa):
    return float(np.asarray(bias)[0, bb.MPNN_ALPHABET.index(aa)])


# ---------------------------------------------------------------------------
# The alphabet, where a silent permutation error moves the wrong residues
# ---------------------------------------------------------------------------


def test_af_to_mpnn_puts_the_charges_on_the_right_columns(bb, mbias):
    got = bb.af_to_mpnn(_charge_20(mbias))
    by_aa = dict(zip(bb.MPNN_ALPHABET, got, strict=False))
    assert by_aa["K"] == pytest.approx(1.0) and by_aa["R"] == pytest.approx(1.0)
    assert by_aa["D"] == pytest.approx(-1.0) and by_aa["E"] == pytest.approx(-1.0)
    assert by_aa["A"] == 0.0 and by_aa["X"] == 0.0


def test_af_to_mpnn_matches_colabdesigns_own_conversion(bb):
    """The kernel runs after ColabDesign has permuted its inputs, so the two
    permutations have to be the same one. Skipped outside the container."""
    pytest.importorskip("colabdesign")
    from colabdesign.mpnn.model import _aa_convert

    vector = np.arange(20, dtype=np.float32) + 1.0
    want = np.asarray(_aa_convert(jnp.asarray(vector)[None]))[0]
    np.testing.assert_array_equal(bb.af_to_mpnn(vector), want)


# ---------------------------------------------------------------------------
# Which sequence the running sum is over -- the defect
# ---------------------------------------------------------------------------


def test_the_running_sum_is_over_the_decoded_carry(bb, mbias):
    """The aggregate the band acts on is a function of ``S`` and nothing else."""
    L = 20
    arrays = bb.build_band_arrays([_spec(mbias, L, -6.0, 0.0)])

    empty, fraction = bb.running_aggregate(_carry(bb, L, {}), arrays)
    assert float(empty[0]) == 0.0 and float(fraction[0]) == 0.0

    acidic = dict.fromkeys(range(5), "D")
    total, fraction = bb.running_aggregate(_carry(bb, L, acidic), arrays)
    assert float(total[0]) == pytest.approx(-5.0)
    assert float(fraction[0]) == pytest.approx(5 / L)

    basic = dict.fromkeys(range(5), "K")
    basic[5] = "D"
    total, _ = bb.running_aggregate(_carry(bb, L, basic), arrays)
    assert float(total[0]) == pytest.approx(4.0)


def test_nothing_is_pushed_before_anything_is_decoded(bb, mbias):
    """At the first step the band and the running sum are both zero, so there is
    no deviation to correct yet whatever the target."""
    L = 20
    for low, high in ((-6.0, 0.0), (10.0, 20.0), (-30.0, -20.0)):
        arrays = bb.build_band_arrays([_spec(mbias, L, low, high)])
        bias = np.asarray(bb.band_logit_bias(_carry(bb, L, {}), jnp.asarray([3]), arrays))
        assert np.abs(bias).max() == 0.0


def test_only_member_positions_enter_the_aggregate(bb, mbias):
    """The band is the *binder's* net charge; the target chain is decoded into
    the same carry and must not count."""
    L, binder_len = 20, 8
    member = np.zeros(L, np.float32)
    member[-binder_len:] = 1.0
    arrays = bb.build_band_arrays(
        [_spec(mbias, L, -6.0, 0.0, member=member)])

    target_only = _carry(bb, L, dict.fromkeys(range(6), "K"))
    total, fraction = bb.running_aggregate(target_only, arrays)
    assert float(total[0]) == 0.0 and float(fraction[0]) == 0.0

    placed = dict.fromkeys(range(6), "K")
    placed[L - 1] = "D"
    total, fraction = bb.running_aggregate(_carry(bb, L, placed), arrays)
    assert float(total[0]) == pytest.approx(-1.0)
    assert float(fraction[0]) == pytest.approx(1 / binder_len)


# ---------------------------------------------------------------------------
# The band itself: inert inside, pushing outside, saturating
# ---------------------------------------------------------------------------


def test_a_chain_tracking_the_band_is_not_pushed_on(bb, mbias):
    """Half decoded at half the band's charge is on target, so the pro-rata test
    finds no deviation."""
    L = 20
    arrays = bb.build_band_arrays([_spec(mbias, L, -8.0, -4.0)])
    placed = dict.fromkeys(range(3), "D")                 # -3 e over 10 positions
    placed.update(dict.fromkeys(range(3, 10), "A"))
    S = _carry(bb, L, placed)
    total, fraction = bb.running_aggregate(S, arrays)
    assert float(total[0]) == pytest.approx(-3.0) and float(fraction[0]) == 0.5
    bias = np.asarray(bb.band_logit_bias(S, jnp.asarray([12]), arrays))
    assert np.abs(bias).max() == 0.0


def test_the_push_closes_the_gap_from_either_side(bb, mbias):
    L = 20
    arrays = bb.build_band_arrays([_spec(mbias, L, -6.0, 0.0)])

    # decoded far more positive than the pro-rata band allows
    S = _carry(bb, L, dict.fromkeys(range(10), "K"))
    bias = bb.band_logit_bias(S, jnp.asarray([12]), arrays)
    assert _col(bb, bias, "K") < 0 and _col(bb, bias, "R") < 0
    assert _col(bb, bias, "D") > 0 and _col(bb, bias, "E") > 0
    assert _col(bb, bias, "A") == 0.0

    # decoded far more negative
    S = _carry(bb, L, dict.fromkeys(range(10), "D"))
    bias = bb.band_logit_bias(S, jnp.asarray([12]), arrays)
    assert _col(bb, bias, "K") > 0 and _col(bb, bias, "D") < 0


def test_the_push_grows_with_the_accumulated_deviation(bb, mbias):
    """The consequence of testing a partial sum against a pro-rata band: the
    correction is near zero early and firms up as the deviation accumulates."""
    L = 40
    arrays = bb.build_band_arrays([_spec(mbias, L, -6.0, 0.0)])
    magnitudes = []
    for n in (2, 8, 20):
        S = _carry(bb, L, dict.fromkeys(range(n), "K"))
        magnitudes.append(abs(_col(bb, bb.band_logit_bias(S, jnp.asarray([30]), arrays), "K")))
    assert magnitudes[0] < magnitudes[1] < magnitudes[2]


def test_the_push_never_exceeds_the_axis_weight(bb, mbias):
    L = 40
    arrays = bb.build_band_arrays([_spec(mbias, L, -6.0, 0.0, weight=4.0, scale=5.0)])
    S = _carry(bb, L, dict.fromkeys(range(35), "K"))
    bias = np.asarray(bb.band_logit_bias(S, jnp.asarray([38]), arrays))
    assert 3.0 < np.abs(bias).max() <= 4.0


def test_the_mask_decides_where_the_push_lands(bb, mbias):
    L = 20
    mask = np.zeros(L, np.float32)
    mask[10:] = 1.0
    arrays = bb.build_band_arrays([_spec(mbias, L, -6.0, 0.0, mask=mask)])
    S = _carry(bb, L, dict.fromkeys(range(10), "K"))
    assert np.abs(np.asarray(bb.band_logit_bias(S, jnp.asarray([5]), arrays))).max() == 0.0
    assert np.abs(np.asarray(bb.band_logit_bias(S, jnp.asarray([15]), arrays))).max() > 0.0


# ---------------------------------------------------------------------------
# Zero weight -- the control arm
# ---------------------------------------------------------------------------


def test_zero_weight_produces_no_arrays_at_all(bb, mbias):
    assert bb.build_band_arrays([_spec(mbias, 20, -6.0, 0.0, weight=0.0)]) is None
    assert bb.build_band_arrays([]) is None


def test_a_zero_weight_band_contributes_exactly_zero(bb, mbias):
    """The sampler skips the hook at weight 0; this pins the kernel so the two
    routes cannot disagree."""
    arrays = bb.build_band_arrays([_spec(mbias, 20, -6.0, 0.0)])
    arrays = dict(arrays, weight=np.zeros_like(arrays["weight"]))
    S = _carry(bb, 20, dict.fromkeys(range(10), "K"))
    bias = np.asarray(bb.band_logit_bias(S, jnp.asarray([12]), arrays))
    assert np.array_equal(bias, np.zeros_like(bias))


def test_a_malformed_band_is_rejected_at_build_time(bb, mbias):
    with pytest.raises(ValueError):
        bb.build_band_arrays([_spec(mbias, 20, 0.0, -6.0)])          # inverted
    with pytest.raises(ValueError):
        bb.build_band_arrays([_spec(mbias, 20, -6.0, 0.0, scale=0.0)])
    with pytest.raises(ValueError):
        bb.build_band_arrays([_spec(mbias, 20, -6.0, 0.0,
                                    member=np.zeros(20, np.float32))])
    with pytest.raises(ValueError):
        bb.build_band_arrays([_spec(mbias, 20, -6.0, 0.0),
                              _spec(mbias, 24, -6.0, 0.0)])


# ---------------------------------------------------------------------------
# Shape and compilation, which the sampler depends on
# ---------------------------------------------------------------------------


def test_kernel_output_matches_the_decoder_logit_shape(bb, mbias):
    arrays = bb.build_band_arrays([_spec(mbias, 20, -6.0, 0.0)])
    S = _carry(bb, 20, dict.fromkeys(range(6), "K"))
    assert bb.band_logit_bias(S, jnp.asarray([6]), arrays).shape == (1, 21)
    assert bb.band_logit_bias(S, jnp.asarray([6, 12]), arrays).shape == (2, 21)


def test_two_bands_add(bb, mbias):
    L = 20
    one = _spec(mbias, L, -6.0, 0.0, weight=2.0)
    two = _spec(mbias, L, -6.0, 0.0, weight=3.0)
    S = _carry(bb, L, dict.fromkeys(range(10), "K"))
    both = bb.band_logit_bias(S, jnp.asarray([12]), bb.build_band_arrays([one, two]))
    single = bb.band_logit_bias(S, jnp.asarray([12]),
                                bb.build_band_arrays([_spec(mbias, L, -6.0, 0.0, weight=5.0)]))
    np.testing.assert_allclose(np.asarray(both), np.asarray(single), atol=1e-6)


def test_kernel_is_jittable(bb, mbias):
    arrays = bb.build_band_arrays([_spec(mbias, 24, -6.0, 0.0)])
    f = jax.jit(lambda S, t: bb.band_logit_bias(S, t, arrays))
    S = _carry(bb, 24, dict.fromkeys(range(12), "K"))
    assert _col(bb, f(S, jnp.asarray([15])), "K") < 0


# ---------------------------------------------------------------------------
# Installation: which axes route here, and onto which model
# ---------------------------------------------------------------------------


def _fake_model(mbias, target_len=12, binder_len=10, fix_pos=None, patched=True):
    """The parts of a prepped model the band installer reads."""
    import types

    rng = np.random.default_rng(3)
    L = target_len + binder_len
    X = rng.normal(0, 6.0, (L, 4, 3)).astype(np.float32)
    model = types.SimpleNamespace(
        _inputs={"X": X, "S": np.zeros(L, np.int32),
                 "bias": np.zeros((L, 20), np.float32)},
        _lengths=np.array([target_len, binder_len]),
        _band=None)
    if fix_pos is not None:
        model._inputs["fix_pos"] = np.asarray(fix_pos, np.int32)
    if patched:
        def set_band_bias(band, _m=model):
            _m._band = band
            return _m
        model.set_band_bias = set_band_bias
    return model


def _charge_axis(mbias, weight=4.0, mask="non_interface"):
    return mbias.BiasAxis("charge", weight, mask=mask, mode="band",
                          target=(-6.0, 0.0), property_kwargs={"ph": 7.4})


def test_a_charge_band_is_a_running_band_and_a_pi_band_is_not(mbias):
    assert mbias.is_running_band(_charge_axis(mbias))
    pi = mbias.BiasAxis("charge", 4.0, mode="repel_band", aggregate="pi",
                        target=(6.4, 8.4))
    assert not mbias.is_running_band(pi)
    assert not mbias.is_running_band(mbias.BiasAxis("hydrophobicity", 4.0))


def test_the_default_charge_axis_routes_to_the_running_band(mbias):
    def get(k, d):
        return 3.0 if k == "mpnn_bias_weight_charge" else d
    live = [a for a in mbias.axes_from_settings(get) if a.weight]
    assert len(live) == 1 and mbias.is_running_band(live[0])


def test_the_static_matrix_refuses_a_running_band(mbias):
    """It cannot hold one: its aggregate is not known until decoding runs."""
    model = _fake_model(mbias)
    weights = mbias.backbone_weights(model)
    with pytest.raises(ValueError, match="apply_band_bias"):
        mbias.build_bias_matrix([_charge_axis(mbias)], weights)


def test_a_running_band_is_skipped_by_the_static_installer(mbias):
    """Skipped, not written: ``bias`` must be the same object afterwards."""
    model = _fake_model(mbias)
    before = model._inputs["bias"]
    assert mbias.apply_composition_bias(model, [_charge_axis(mbias)]) is None
    assert model._inputs["bias"] is before


def test_the_band_is_measured_over_the_binder_and_pushed_where_the_mask_is_on(
        bb, mbias):
    model = _fake_model(mbias, target_len=12, binder_len=10)
    arrays = bb.build_band_arrays(
        mbias.band_specs_from_axes(model, [_charge_axis(mbias)]))
    np.testing.assert_array_equal(arrays["member"][0],
                                  np.array([0] * 12 + [1] * 10, np.float32))
    assert np.abs(arrays["mask"][0][:12]).max() == 0.0
    assert np.abs(arrays["mask"][0][12:]).max() > 0.0
    assert arrays["low"][0] == pytest.approx(-6.0)
    assert arrays["high"][0] == pytest.approx(0.0)
    np.testing.assert_allclose(arrays["value"][0], arrays["direction"][0])


def test_fixed_positions_take_no_band_push(bb, mbias):
    """Their residue is not being chosen, so a push there is wasted logits."""
    fix = [0, 1, 12, 15]
    model = _fake_model(mbias, target_len=12, binder_len=10, fix_pos=fix)
    arrays = bb.build_band_arrays(
        mbias.band_specs_from_axes(model, [_charge_axis(mbias, mask="all")]))
    np.testing.assert_array_equal(arrays["mask"][0][fix], np.zeros(len(fix), np.float32))
    assert arrays["mask"][0].sum() == pytest.approx(8.0)
    # a fixed binder residue still counts toward the charge being held
    assert arrays["member"][0].sum() == pytest.approx(10.0)


def test_zero_weight_installs_nothing(mbias):
    model = _fake_model(mbias)
    axes = mbias.axes_from_settings(lambda k, d: d)
    assert mbias.band_specs_from_axes(model, axes) == []
    assert mbias.apply_band_bias(model, axes) is None
    assert model._band is None


def test_a_running_band_on_a_stock_model_is_an_error(mbias):
    """Silently falling back to the static matrix is the defect this replaced."""
    model = _fake_model(mbias, patched=False)
    with pytest.raises(TypeError, match="patched sampler"):
        mbias.apply_band_bias(model, [_charge_axis(mbias)])


def test_the_installed_value_vector_is_the_aggregate_it_bands(mbias):
    """``net_charge`` and the vector the running sum uses have to be the same
    function, or the band would be held on a quantity nobody measured."""
    counts = np.zeros(20, np.float32)
    for aa, n in (("K", 4), ("D", 7), ("H", 3), ("A", 6)):
        counts[mbias.RESTYPES.index(aa)] = n
    vector = mbias.aggregate_vector("charge", ph=7.4)
    assert float(counts @ vector) == pytest.approx(mbias.net_charge(counts, ph=7.4))
    with pytest.raises(KeyError):
        mbias.aggregate_vector("pi")
