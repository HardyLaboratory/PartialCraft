"""Tests for the context-aware (motif) decoding bias.

The claim the hook makes is narrow and checkable: for every completed motif,
**exactly one** member is penalised, and which one depends only on the decoding
order, never on whether the motif is caught. The order-agnosticism tests below
construct both orders for each two-member motif and assert both are caught,
because the alternative design — pinning the decoding order — would have bought
the same coverage at the cost of ProteinMPNN's sample diversity.

The zero-weight test is the one that matters most: it is what makes the control
arm of a paired experiment a control.
"""

import numpy as np
import pytest
from conftest import load_mpnn_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def mb():
    return load_mpnn_module("motif_bias")


# ---------------------------------------------------------------------------
# Helpers: a partially decoded sequence in ProteinMPNN's alphabet
# ---------------------------------------------------------------------------


def _carry(mb, length, placed):
    """``[L, 21]`` scan carry with ``placed`` = {position: residue} decoded."""
    S = np.zeros((length, len(mb.MPNN_ALPHABET)), np.float32)
    for pos, aa in placed.items():
        S[pos, mb.MPNN_ALPHABET.index(aa)] = 1.0
    return jnp.asarray(S)


def _bias(mb, S, t, arrays, chain_idx=None):
    """Kernel call on a single-chain ``chain_idx`` unless the test supplies one."""
    if chain_idx is None:
        chain_idx = jnp.zeros(S.shape[0], jnp.int32)
    return mb.motif_logit_bias(S, t, arrays, jnp.asarray(chain_idx))


def _col(mb, bias, aa):
    return float(np.asarray(bias)[0, mb.MPNN_ALPHABET.index(aa)])


def _arrays(mb, names_to_weights):
    return mb.build_motif_arrays(mb.resolve_motifs(names_to_weights))


# ---------------------------------------------------------------------------
# The residue sets, where a silent error would be invisible downstream
# ---------------------------------------------------------------------------


def test_residue_indicator_selects_exactly_the_named_residues(mb):
    v = mb.residue_indicator("GST")
    got = {a for a, f in zip(mb.MPNN_ALPHABET, v, strict=False) if f > 0}
    assert got == set("GST")


def test_residue_indicator_negation_excludes_the_unknown_column(mb):
    v = mb.residue_indicator("!P")
    got = {a for a, f in zip(mb.MPNN_ALPHABET, v, strict=False) if f > 0}
    assert got == set(mb.STANDARD_AA) - {"P"}
    assert v[mb.MPNN_ALPHABET.index("X")] == 0.0


def test_builtin_motifs_cover_the_documented_liabilities(mb):
    assert set(mb.motif_names()) == {"deamidation", "isomerisation", "glycosylation"}
    deam = mb.LIABILITY_MOTIFS["deamidation"]
    assert deam.members[0].residues == "N" and deam.members[1].residues == "GST"
    iso = mb.LIABILITY_MOTIFS["isomerisation"]
    assert iso.members[0].residues == "D" and iso.members[1].residues == "GP"
    gly = mb.LIABILITY_MOTIFS["glycosylation"]
    assert [m.offset for m in gly.members] == [0, 1, 2]
    assert gly.members[1].residues == "!P"
    # the guard is never the penalised member, and an undecoded guard does not
    # block the motif from firing
    assert gly.members[1].penalise is False
    assert gly.members[1].optimistic is True


def test_a_motif_needs_two_members_and_one_penalisable(mb):
    single = mb.Motif("x", (mb.MotifMember(0, "N"),), weight=1.0)
    with pytest.raises(ValueError):
        mb.build_motif_arrays([single])
    guarded = mb.Motif("x", (mb.MotifMember(0, "N", penalise=False),
                             mb.MotifMember(1, "G", penalise=False)), weight=1.0)
    with pytest.raises(ValueError):
        mb.build_motif_arrays([guarded])


# ---------------------------------------------------------------------------
# Zero weight -- the control arm
# ---------------------------------------------------------------------------


def test_zero_weight_produces_no_arrays_at_all(mb):
    assert _arrays(mb, {"deamidation": 0.0, "isomerisation": 0.0,
                        "glycosylation": 0.0}) is None
    assert mb.build_motif_arrays([]) is None


def test_a_zero_weight_motif_contributes_exactly_zero(mb):
    """Even if a caller forces the arrays through, weight 0 must add nothing.

    The sampler is expected to skip the hook entirely at weight 0; this pins the
    kernel so the two routes cannot disagree.
    """
    motif = mb.LIABILITY_MOTIFS["deamidation"].with_weight(1.0)
    arrays = mb.build_motif_arrays([motif])
    arrays = dict(arrays, weight=np.zeros_like(arrays["weight"]))
    S = _carry(mb, 12, {4: "N"})
    bias = _bias(mb, S, jnp.asarray([5]), arrays)
    assert np.array_equal(np.asarray(bias), np.zeros_like(np.asarray(bias)))


def test_nothing_fires_on_an_empty_carry(mb):
    arrays = _arrays(mb, {"deamidation": 3.0, "isomerisation": 3.0,
                          "glycosylation": 3.0})
    S = _carry(mb, 20, {})
    for t in (0, 7, 19):
        bias = np.asarray(_bias(mb, S, jnp.asarray([t]), arrays))
        assert np.abs(bias).max() == 0.0


# ---------------------------------------------------------------------------
# Order-agnosticism -- the reason the decoding order is not pinned
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("motif,first,second,first_aa,second_set", [
    ("deamidation", 0, 1, "N", "GST"),
    ("isomerisation", 0, 1, "D", "GP"),
])
def test_the_member_decoded_second_is_penalised_either_way(
        mb, motif, first, second, first_aa, second_set):
    """Both orders must be caught.

    If the leading member lands first, the trailing one is penalised; if the
    trailing member lands first, the leading one is. Random decoding order is a
    real source of ProteinMPNN sample diversity, so coverage has to come from
    the rule and not from constraining the order.
    """
    w = 4.0
    arrays = _arrays(mb, {motif: w})
    L, i = 16, 6

    # leading member decoded first -> penalise the trailing member at i+1
    S = _carry(mb, L, {i: first_aa})
    bias = _bias(mb, S, jnp.asarray([i + 1]), arrays)
    for aa in second_set:
        assert _col(mb, bias, aa) == pytest.approx(-w)
    for aa in set(mb.STANDARD_AA) - set(second_set):
        assert _col(mb, bias, aa) == 0.0

    # trailing member decoded first -> penalise the leading member at i
    for trailing_aa in second_set:
        S = _carry(mb, L, {i + 1: trailing_aa})
        bias = _bias(mb, S, jnp.asarray([i]), arrays)
        assert _col(mb, bias, first_aa) == pytest.approx(-w)
        for aa in set(mb.STANDARD_AA) - {first_aa}:
            assert _col(mb, bias, aa) == 0.0


def test_a_non_member_partner_does_not_fire(mb):
    arrays = _arrays(mb, {"deamidation": 4.0})
    # A at i is not asparagine, so G at i+1 is not a deamidation site
    S = _carry(mb, 16, {6: "A"})
    bias = np.asarray(_bias(mb, S, jnp.asarray([7]), arrays))
    assert np.abs(bias).max() == 0.0


def test_the_penalty_does_not_wrap_around_the_ends(mb):
    """Position L-1 has no i+1, so a G at position 0 must not be reachable."""
    arrays = _arrays(mb, {"deamidation": 4.0})
    L = 16
    S = _carry(mb, L, {0: "G"})
    bias = np.asarray(_bias(mb, S, jnp.asarray([L - 1]), arrays))
    assert np.abs(bias).max() == 0.0
    # the in-range partner does fire, so the assertion above is not vacuous
    S2 = _carry(mb, L, {1: "G"})
    bias = _bias(mb, S2, jnp.asarray([0]), arrays)
    assert _col(mb, bias, "N") == pytest.approx(-4.0)


# ---------------------------------------------------------------------------
# Chain boundaries: a motif is a property of one polypeptide
# ---------------------------------------------------------------------------


def _two_chain_idx(target_len, binder_len):
    return jnp.concatenate([jnp.zeros(target_len, jnp.int32),
                            jnp.ones(binder_len, jnp.int32)])


def test_a_motif_does_not_form_across_the_chain_junction(mb):
    """``S`` is the target and the binder concatenated, so an offset from the
    target's last residue lands on the binder's first. ``N`` at the end of the
    target and ``G`` at the start of the binder is not a deamidation site: the
    two are not peptide-bonded and no amide there can cyclise."""
    arrays = _arrays(mb, {"deamidation": 4.0})
    target_len, binder_len = 8, 8
    chains = _two_chain_idx(target_len, binder_len)
    junction = target_len                      # first binder position

    # N sits at the target's last residue; placing G at the binder's first must
    # not fire, in either decoding order
    S = _carry(mb, target_len + binder_len, {junction - 1: "N"})
    across = np.asarray(_bias(mb, S, jnp.asarray([junction]), arrays, chains))
    assert np.abs(across).max() == 0.0

    S = _carry(mb, target_len + binder_len, {junction: "G"})
    across = np.asarray(_bias(mb, S, jnp.asarray([junction - 1]), arrays, chains))
    assert np.abs(across).max() == 0.0

    # the same pair one position along, inside the binder, does fire — so the
    # assertions above are about the junction and not about the weights
    S = _carry(mb, target_len + binder_len, {junction: "N"})
    within = _bias(mb, S, jnp.asarray([junction + 1]), arrays, chains)
    assert _col(mb, within, "G") == pytest.approx(-4.0)


def test_a_three_member_sequon_does_not_straddle_the_junction(mb):
    """The sequon spans three positions, so it can cross a junction while one
    member still sits in the anchor's chain."""
    arrays = _arrays(mb, {"glycosylation": 5.0})
    target_len, binder_len = 8, 8
    chains = _two_chain_idx(target_len, binder_len)
    junction = target_len

    # N at the target's last residue, S two along in the binder
    S = _carry(mb, target_len + binder_len, {junction - 1: "N"})
    across = np.asarray(_bias(mb, S, jnp.asarray([junction + 1]), arrays, chains))
    assert np.abs(across).max() == 0.0

    S = _carry(mb, target_len + binder_len, {junction: "N"})
    within = _bias(mb, S, jnp.asarray([junction + 2]), arrays, chains)
    assert _col(mb, within, "S") == pytest.approx(-5.0)


def test_an_optimistic_guard_in_another_chain_does_not_rescue_the_motif(mb):
    """The sequon's ``X`` counts as satisfied while undecoded. That must not let
    a motif anchored in one chain reach into the next one, which is the way an
    optimistic member could reintroduce the boundary crossing."""
    arrays = _arrays(mb, {"glycosylation": 5.0})
    target_len, binder_len = 8, 8
    chains = _two_chain_idx(target_len, binder_len)
    junction = target_len

    # N at the last two positions of the target, guard and S/T over the junction
    S = _carry(mb, target_len + binder_len, {junction - 2: "N"})
    across = np.asarray(_bias(mb, S, jnp.asarray([junction]), arrays, chains))
    assert np.abs(across).max() == 0.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_coverage_is_per_chain_over_a_full_decoding_order(mb, seed):
    """The counting guarantee — one penalty per completed motif — must hold
    against the per-chain motif count, not the count over the concatenation."""
    target, binder = "MNGKDPNASTNQ", "SDGWNTQKDGRNSTA"
    seq = target + binder
    L = len(seq)
    chains = _two_chain_idx(len(target), len(binder))
    motifs = mb.resolve_motifs({"deamidation": 1.0, "isomerisation": 1.0,
                                "glycosylation": 1.0})
    arrays = mb.build_motif_arrays(motifs)
    per_chain = (sum(mb.count_motifs(target, motifs).values())
                 + sum(mb.count_motifs(binder, motifs).values()))
    concatenated = sum(mb.count_motifs(seq, motifs).values())
    assert concatenated > per_chain, "fixture has no motif across the junction"

    rng = np.random.default_rng(seed)
    S = np.zeros((L, len(mb.MPNN_ALPHABET)), np.float32)
    fired = 0.0
    for t in rng.permutation(L):
        bias = np.asarray(_bias(mb, jnp.asarray(S), jnp.asarray([t]), arrays, chains))
        aa = mb.MPNN_ALPHABET.index(seq[t])
        fired += -bias[0, aa]
        S[t, aa] = 1.0
    assert fired == pytest.approx(per_chain)


def test_each_motif_penalises_only_its_own_members(mb):
    """A G already placed makes both N (deamidation) and D (isomerisation)
    liabilities at the position before it, each at its own weight."""
    arrays = _arrays(mb, {"deamidation": 2.0, "isomerisation": 3.0})
    L = 16
    S = _carry(mb, L, {7: "G"})
    bias = _bias(mb, S, jnp.asarray([6]), arrays)
    assert _col(mb, bias, "N") == pytest.approx(-2.0)
    assert _col(mb, bias, "D") == pytest.approx(-3.0)


# ---------------------------------------------------------------------------
# The three-member sequon, where the guard changes the rule
# ---------------------------------------------------------------------------


def test_sequon_fires_before_the_middle_position_is_decoded(mb):
    """N and S/T are enough. Waiting for X would leave the motif uncaught
    whenever X happens to decode last."""
    arrays = _arrays(mb, {"glycosylation": 5.0})
    L = 16
    S = _carry(mb, L, {6: "N"})
    bias = _bias(mb, S, jnp.asarray([8]), arrays)
    assert _col(mb, bias, "S") == pytest.approx(-5.0)
    assert _col(mb, bias, "T") == pytest.approx(-5.0)
    assert _col(mb, bias, "A") == 0.0

    S = _carry(mb, L, {8: "T"})
    bias = _bias(mb, S, jnp.asarray([6]), arrays)
    assert _col(mb, bias, "N") == pytest.approx(-5.0)


def test_a_proline_guard_cancels_the_sequon(mb):
    arrays = _arrays(mb, {"glycosylation": 5.0})
    L = 16
    blocked = _carry(mb, L, {6: "N", 7: "P"})
    bias = np.asarray(_bias(mb, blocked, jnp.asarray([8]), arrays))
    assert np.abs(bias).max() == 0.0

    allowed = _carry(mb, L, {6: "N", 7: "A"})
    bias = _bias(mb, allowed, jnp.asarray([8]), arrays)
    assert _col(mb, bias, "S") == pytest.approx(-5.0)


def test_the_guard_position_is_never_penalised(mb):
    """Penalising 19 of 20 residues at X is the same as forcing proline there,
    which is a structural change, not a liability fix."""
    arrays = _arrays(mb, {"glycosylation": 5.0})
    S = _carry(mb, 16, {6: "N", 8: "S"})
    bias = np.asarray(_bias(mb, S, jnp.asarray([7]), arrays))
    assert np.abs(bias).max() == 0.0


# ---------------------------------------------------------------------------
# Coverage: over a full decoding order, every completed motif is penalised once
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_every_completed_motif_is_penalised_exactly_once_in_any_order(mb, seed):
    """Replays a random decoding order over a fixed sequence and counts how
    often the bias fired. It must equal the number of motif occurrences, for
    every order."""
    seq = "MNGKDPNASTNQSDGWNTQKDGRNSTA"
    L = len(seq)
    motifs = mb.resolve_motifs({"deamidation": 1.0, "isomerisation": 1.0,
                                "glycosylation": 1.0})
    arrays = mb.build_motif_arrays(motifs)
    expected = sum(mb.count_motifs(seq, motifs).values())

    rng = np.random.default_rng(seed)
    order = rng.permutation(L)
    S = np.zeros((L, len(mb.MPNN_ALPHABET)), np.float32)
    fired = 0.0
    for t in order:
        bias = np.asarray(_bias(mb, jnp.asarray(S), jnp.asarray([t]), arrays))
        aa = mb.MPNN_ALPHABET.index(seq[t])
        fired += -bias[0, aa]
        S[t, aa] = 1.0
    assert fired == pytest.approx(expected), \
        f"order {seed}: fired {fired} times, {expected} motifs present"


def test_count_motifs_agrees_with_a_direct_scan(mb):
    seq = "ANGSTDGDPNPSNAS"
    counts = mb.count_motifs(seq, mb.resolve_motifs({"deamidation": 1.0,
                                                     "isomerisation": 1.0,
                                                     "glycosylation": 1.0}))
    direct_deam = sum(seq[i] == "N" and seq[i + 1] in "GST" for i in range(len(seq) - 1))
    direct_iso = sum(seq[i] == "D" and seq[i + 1] in "GP" for i in range(len(seq) - 1))
    direct_gly = sum(seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST"
                     for i in range(len(seq) - 2))
    assert counts["deamidation"] == direct_deam
    assert counts["isomerisation"] == direct_iso
    assert counts["glycosylation"] == direct_gly


# ---------------------------------------------------------------------------
# Shape and compilation, which the sampler depends on
# ---------------------------------------------------------------------------


def test_kernel_output_matches_the_decoder_logit_shape(mb):
    arrays = _arrays(mb, {"deamidation": 1.0})
    S = _carry(mb, 20, {5: "N"})
    assert _bias(mb, S, jnp.asarray([6]), arrays).shape == (1, 21)
    assert _bias(mb, S, jnp.asarray([6, 12]), arrays).shape == (2, 21)


def test_kernel_is_jittable(mb):
    arrays = _arrays(mb, {"deamidation": 2.0, "glycosylation": 2.0})
    f = jax.jit(lambda S, t: _bias(mb, S, t, arrays))
    S = _carry(mb, 24, {9: "N"})
    assert _col(mb, f(S, jnp.asarray([10])), "G") == pytest.approx(-2.0)


def test_alphabet_matches_colabdesign():
    """The kernel runs after ColabDesign has converted its inputs, so its
    alphabet must be ProteinMPNN's, not AlphaFold's. Skipped outside the
    container."""
    pytest.importorskip("colabdesign")
    from colabdesign.mpnn import model as cd_model

    mb_mod = load_mpnn_module("motif_bias")
    with open(cd_model.__file__) as handle:
        src = handle.read()
    assert f"mpnn_alphabet = '{mb_mod.MPNN_ALPHABET}'" in src
    assert f"af_alphabet =   '{mb_mod.AF_ALPHABET}'" in src
