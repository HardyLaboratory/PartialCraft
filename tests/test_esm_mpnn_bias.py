"""Tests for ESM-2 naturalness as a ProteinMPNN bias axis.

The axis is a per-position ``[L, 20]`` profile rather than a residue-space
direction, so two things need pinning that the other axes did not need.

First, **the profile must be the verified port's own numbers**. There is
already a JAX ESM-2 that matches the PyTorch reference to 2.5e-5 across four
model sizes; the bias must not become a second scoring implementation. The
identity ``soft_pll(masked_full) == (q * position_logprobs(masked_full)).sum(-1).mean()``
is exact and is what ties the two together.

Second, **the sampler-level parity** that every other bias hook already has:
at weight 0 the sampled sequences must be bit-for-bit the stock ones.
"""

import numpy as np
import pytest
from conftest import TEST_MODEL, WEIGHTS_DIR, load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def emb():
    return load_module("esm_mpnn_bias")


@pytest.fixture(scope="module")
def mbias():
    return load_module("mpnn_bias")


@pytest.fixture(scope="module")
def esm_loss_mod():
    return load_module("esm_loss")


@pytest.fixture(scope="module")
def small_params(esm_loss_mod):
    import os

    weights = load_module("esm2_weights")
    if not os.path.exists(os.path.join(WEIGHTS_DIR, f"{TEST_MODEL}.npz")):
        pytest.skip(f"no converted weights for {TEST_MODEL} in {WEIGHTS_DIR}")
    from _esm_under_test.esm2_jax import ESM2_CONFIGS

    return (weights.load_esm2_params(TEST_MODEL, weights_dir=WEIGHTS_DIR,
                                     dtype="float32"),
            ESM2_CONFIGS[TEST_MODEL]["attention_heads"])


SEQ = "SLEELRERLLKLAEEAKRLAEELKRRGD"


# ---------------------------------------------------------------------------
# The profile is the verified implementation's own numbers
# ---------------------------------------------------------------------------


def test_the_profile_reproduces_the_verified_pll_exactly(esm_loss_mod, emb, small_params):
    """``soft_pll`` in masked-marginal mode is the mean over positions of the
    profile contracted against the sequence. If this drifts, the bias and the
    hallucination loss are scoring different things."""
    params, heads = small_params
    q = jnp.asarray(emb.onehot(SEQ))

    profile = esm_loss_mod.position_logprobs(params, q, heads, mode="masked_full")
    direct = float(esm_loss_mod.soft_pll(params, q, heads, mode="masked_full"))
    via_profile = float((q * profile).sum(-1).mean())
    assert via_profile == pytest.approx(direct, abs=1e-5)


def test_the_unmasked_profile_reproduces_the_unmasked_pll(esm_loss_mod, emb, small_params):
    params, heads = small_params
    q = jnp.asarray(emb.onehot(SEQ))
    profile = esm_loss_mod.position_logprobs(params, q, heads, mode="unmasked")
    assert float((q * profile).sum(-1).mean()) == pytest.approx(
        float(esm_loss_mod.soft_pll(params, q, heads, mode="unmasked")), abs=1e-5)


def test_the_profile_rows_are_log_probabilities(esm_loss_mod, emb, small_params):
    """Each row is a slice of a full-vocabulary log-softmax, so it must be
    negative everywhere and sum to less than 1 in probability."""
    params, heads = small_params
    profile = np.asarray(esm_loss_mod.position_logprobs(
        params, jnp.asarray(emb.onehot(SEQ)), heads, mode="masked_full"))
    assert profile.shape == (len(SEQ), 20)
    assert (profile < 0).all()
    assert (np.exp(profile).sum(-1) <= 1.0 + 1e-4).all()


def test_masked_subset_is_rejected_as_a_profile_mode(esm_loss_mod, emb, small_params):
    params, heads = small_params
    with pytest.raises(ValueError, match="masked_subset"):
        esm_loss_mod.position_logprobs(params, jnp.asarray(emb.onehot(SEQ)), heads,
                                       mode="masked_subset")


def test_masked_and_unmasked_profiles_differ(esm_loss_mod, emb, small_params):
    """The unmasked pass lets the model read each answer off its own input. If
    the two agreed, the masking argument would not be reaching the model."""
    params, heads = small_params
    q = jnp.asarray(emb.onehot(SEQ))
    a = np.asarray(esm_loss_mod.position_logprobs(params, q, heads, mode="masked_full"))
    b = np.asarray(esm_loss_mod.position_logprobs(params, q, heads, mode="unmasked"))
    assert np.abs(a - b).max() > 0.1


# ---------------------------------------------------------------------------
# Centring and the floor
# ---------------------------------------------------------------------------


def test_centring_leaves_each_row_mean_zero_before_the_floor(emb):
    x = np.random.default_rng(0).normal(-5, 3, (12, 20)).astype(np.float32)
    centred = emb.centre(x, floor=-1e9)
    np.testing.assert_allclose(centred.mean(-1), 0.0, atol=1e-5)


def test_the_floor_clips_only_the_bottom(emb):
    x = np.array([[-30.0] + [-1.0] * 19], np.float32)
    centred = emb.centre(x, floor=-8.0)
    assert centred.min() == pytest.approx(-8.0)
    assert centred.max() > 0


def test_the_floor_keeps_the_axis_below_the_omit_aa_bias(emb):
    """``omit_AAs`` is -1e6 and a fixed position is +1e7. A composition axis
    that reached those magnitudes would stop being a nudge."""
    x = np.random.default_rng(1).normal(-6, 6, (30, 20)).astype(np.float32)
    assert np.abs(emb.centre(x)).max() <= max(
        8.0, float(np.abs(x - x.mean(-1, keepdims=True)).max())
    )
    assert emb.centre(x).min() >= -8.0


def test_the_onehot_is_in_colabdesign_order(emb):
    from _esm_under_test.hydrophobicity import RESTYPES

    oh = emb.onehot("AC")
    assert oh[0, RESTYPES.index("A")] == 1.0
    assert oh[1, RESTYPES.index("C")] == 1.0
    assert oh.sum() == 2.0
    with pytest.raises(ValueError):
        emb.onehot("AX")


# ---------------------------------------------------------------------------
# The axis, inside the shared bias machinery
# ---------------------------------------------------------------------------


def _weights(L, exposure=None, interface=None):
    return {"exposure": np.ones(L, np.float32) if exposure is None else exposure,
            "interface": np.zeros(L, np.float32) if interface is None else interface}


def test_a_zero_weight_profile_axis_gives_an_exactly_zero_matrix(mbias, emb):
    axis = mbias.BiasAxis(mode="profile", weight=0.0, mask="all", label="esm")
    bias = mbias.build_bias_matrix([axis], _weights(15))
    assert bias.shape == (15, 20)
    assert not bias.any()


def test_a_profile_axis_adds_the_profile_scaled_by_its_weight(mbias):
    rng = np.random.default_rng(2)
    profile = rng.normal(0, 1, (15, 20)).astype(np.float32)
    axis = mbias.BiasAxis(mode="profile", weight=2.0, mask="all",
                          profile=profile, label="esm")
    np.testing.assert_allclose(mbias.build_bias_matrix([axis], _weights(15)),
                               2.0 * profile, atol=1e-6)


def test_the_profile_axis_sign_is_positive(mbias):
    """The penalise axes subtract, because they name what is unwanted. A
    profile names what is *wanted*, so a residue ESM-2 likes must get a
    positive bias or the axis would steer away from naturalness."""
    profile = np.zeros((5, 20), np.float32)
    profile[:, 3] = 4.0
    bias = mbias.build_bias_matrix(
        [mbias.BiasAxis(mode="profile", weight=1.0, mask="all", profile=profile,
                        label="esm")], _weights(5))
    assert bias[:, 3].min() > 0


def test_the_mask_restricts_where_the_profile_lands(mbias):
    rng = np.random.default_rng(3)
    profile = rng.normal(0, 1, (10, 20)).astype(np.float32)
    interface = np.zeros(10, np.float32)
    interface[:4] = 1.0
    bias = mbias.build_bias_matrix(
        [mbias.BiasAxis(mode="profile", weight=1.0, mask="non_interface",
                        profile=profile, label="esm")],
        _weights(10, interface=interface))
    assert not bias[:4].any()
    assert bias[4:].any()


def test_a_profile_axis_composes_with_the_other_axes(mbias):
    """Axes add. A profile axis must not clobber the charge or hydrophobicity
    contribution registered beside it."""
    rng = np.random.default_rng(4)
    profile = rng.normal(0, 1, (12, 20)).astype(np.float32)
    hydro = mbias.BiasAxis(property="hydrophobicity", weight=3.0, mask="all")
    esm = mbias.BiasAxis(mode="profile", weight=1.0, mask="all", profile=profile,
                         label="esm")
    both = mbias.build_bias_matrix([hydro, esm], _weights(12))
    np.testing.assert_allclose(
        both,
        mbias.build_bias_matrix([hydro], _weights(12))
        + mbias.build_bias_matrix([esm], _weights(12)), atol=1e-6)


def test_a_profile_axis_with_a_weight_but_no_matrix_is_rejected(mbias):
    with pytest.raises(ValueError, match="profile"):
        mbias.BiasAxis(mode="profile", weight=1.0, mask="all")


def test_a_profile_of_the_wrong_width_is_rejected(mbias):
    with pytest.raises(ValueError, match=r"\[L, 20\]"):
        mbias.BiasAxis(mode="profile", weight=1.0, mask="all",
                       profile=np.zeros((5, 21), np.float32))


def test_a_profile_of_the_wrong_length_is_rejected_at_build_time(mbias):
    axis = mbias.BiasAxis(mode="profile", weight=1.0, mask="all",
                          profile=np.zeros((5, 20), np.float32), label="esm")
    with pytest.raises(ValueError, match="expected"):
        mbias.build_bias_matrix([axis], _weights(9))


def test_the_axis_is_labelled_in_the_run_log(mbias):
    axis = mbias.BiasAxis(mode="profile", weight=1.5, mask="all",
                          profile=np.zeros((4, 20), np.float32), label="esm")
    assert "esm(w=1.5,all)" in mbias.describe([axis], {})


def test_the_settings_default_leaves_the_axis_off(emb):
    axis = emb.esm_axis_from_settings(lambda k, d: d, SEQ)
    assert axis.weight == 0.0
    assert axis.profile is None


def test_no_sequence_gives_an_inert_axis(emb):
    axis = emb.esm_axis_from_settings(
        {"mpnn_bias_weight_esm": 2.0}.get, None)
    assert axis.weight == 0.0


def test_an_unknown_profile_mode_is_rejected(emb):
    with pytest.raises(ValueError, match="mpnn_bias_esm_mode"):
        emb.esm_profile(SEQ, mode="masked_subset")


# ---------------------------------------------------------------------------
# Against the real ProteinMPNN sampler
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def complex_pdb(tmp_path_factory):
    import os

    from conftest import REPO_ROOT

    src = os.path.join(REPO_ROOT, "example", "PDL1.pdb")
    if not os.path.exists(src):
        pytest.skip(f"missing fixture {src}")
    out = tmp_path_factory.mktemp("esmbias") / "two_chain.pdb"
    with open(src) as fh, open(out, "w") as wh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                resi = int(line[22:26])
                line = line[:21] + ("A" if resi < 60 else "B") + line[22:]
            wh.write(line)
    return str(out)


def _mk(seed):
    pytest.importorskip("colabdesign")
    from colabdesign.mpnn import mk_mpnn_model

    return mk_mpnn_model(seed=seed)


def _prep(model, pdb):
    model.prep_inputs(pdb_filename=pdb, chain="A,B", fix_pos="A", rm_aa="C")
    return model


def _sample(model, seed):
    model.set_seed(seed)
    return model.sample(temperature=0.1, num=1, batch=8)


def test_a_zero_weight_esm_axis_reproduces_stock_sampling_bit_for_bit(
        complex_pdb, mbias, emb):
    """The control-arm guarantee, through the real entry point."""
    reference = _sample(_prep(_mk(7), complex_pdb), 7)
    treated = _prep(_mk(7), complex_pdb)
    axis = emb.esm_axis_from_settings(lambda k, d: d, mbias.binder_sequence(treated))
    assert mbias.apply_composition_bias(treated, [axis]) is None
    assert np.array_equal(_sample(treated, 7)["S"], reference["S"])
    assert np.array_equal(_sample(treated, 7)["logits"], reference["logits"])


def test_the_binder_sequence_round_trips_through_the_prepped_model(
        complex_pdb, mbias, emb):
    """The profile is conditioned on this sequence, so reading it out of the
    wrong alphabet would score a different protein."""
    model = _prep(_mk(8), complex_pdb)
    binder_len = int(np.asarray(model._lengths)[-1])
    seq = mbias.binder_sequence(model, binder_len)
    assert len(seq) == binder_len
    assert seq == model._inputs.get("_binder_seq", seq)
    np.testing.assert_array_equal(
        emb.onehot(seq).argmax(-1),
        np.asarray(model._inputs["S"], np.int32)[-binder_len:])


def test_a_large_esm_bias_moves_sampling_toward_the_preferred_residue(
        complex_pdb, mbias):
    """A synthetic profile stands in for ESM-2 so this runs without weights:
    the mechanism under test is the bias reaching the sampler, not what ESM-2
    prefers."""
    control = _prep(_mk(9), complex_pdb)
    binder_len = int(np.asarray(control._lengths)[-1])

    treated = _prep(_mk(9), complex_pdb)
    from _esm_under_test.hydrophobicity import RESTYPES

    profile = np.zeros((binder_len, 20), np.float32)
    profile[:, RESTYPES.index("E")] = 1.0
    axis = mbias.BiasAxis(mode="profile", weight=6.0, mask="all",
                          profile=profile, label="esm")
    assert mbias.apply_composition_bias(treated, [axis], binder_len=binder_len) is not None

    def fraction(out):
        seqs = [s.split("/")[-1] for s in out["seq"]]
        return np.mean([[aa == "E" for aa in s] for s in seqs])

    assert fraction(_sample(treated, 9)) > fraction(_sample(control, 9)) + 0.05


def test_the_esm_bias_does_not_overwrite_omit_aas_or_fixed_positions(
        complex_pdb, mbias):
    control = _prep(_mk(10), complex_pdb)
    binder_len = int(np.asarray(control._lengths)[-1])
    before = np.array(control._inputs["bias"], np.float32)

    treated = _prep(_mk(10), complex_pdb)
    rng = np.random.default_rng(11)
    profile = rng.normal(0, 2, (binder_len, 20)).astype(np.float32)
    delta = mbias.apply_composition_bias(
        treated, [mbias.BiasAxis(mode="profile", weight=1.0, mask="all",
                                 profile=profile, label="esm")],
        binder_len=binder_len)

    after = np.asarray(treated._inputs["bias"], np.float32)
    np.testing.assert_allclose(after, before + delta, atol=1e-4)
    # the omit_AAs column stays far below anything the axis can add
    from _esm_under_test.hydrophobicity import RESTYPES

    cys = RESTYPES.index("C")
    assert after[-binder_len:, cys].max() < -1e5
    fix_pos = treated._inputs.get("fix_pos")
    if fix_pos is not None:
        assert not delta[np.asarray(fix_pos, np.int32)].any()
