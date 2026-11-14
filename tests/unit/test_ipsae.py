"""Unit tests for the ipSAE interface score.

The reference below is a deliberately literal transcription of the algorithm in
Dunbrack, bioRxiv 2025.02.10.637595 (https://github.com/DunbrackLab/IPSAE):
per-residue mean over cross-chain partners passing the PAE cutoff, then the
maximum over residues, then the maximum over the two chain directions. It is
written with explicit loops so it can be checked by eye against the paper.
"""

import numpy as np
import pytest

# `src.design` imports PyRosetta through its package __init__. PyRosetta is licensed and
# not on PyPI, so this suite runs in the container and skips on a plain interpreter.
pytest.importorskip("pyrosetta")

from src.design.loss_functions import calc_d0, compute_ipsae


def reference_ipsae(pae, chains, target_len, binder_len, pae_cutoff=10.0, d0_mode="res"):
    n = len(chains)

    def directional(src, dst):
        best = 0.0
        for i in range(n):
            if chains[i] != src:
                continue
            partners = [j for j in range(n)
                        if chains[j] == dst and pae[i, j] < pae_cutoff]
            if not partners:
                continue
            if d0_mode == "res":
                d0 = float(calc_d0(len(partners)))
            else:
                d0 = float(calc_d0(target_len + binder_len))
            score = np.mean([1.0 / (1.0 + (pae[i, j] / d0) ** 2) for j in partners])
            best = max(best, score)
        return best

    return max(directional(0, 1), directional(1, 0))


def make_case(seed, target_len=12, binder_len=7, scale=20.0):
    rng = np.random.default_rng(seed)
    n = target_len + binder_len
    pae = rng.uniform(0.2, scale, size=(n, n))
    np.fill_diagonal(pae, 0.0)
    chains = np.array([0] * target_len + [1] * binder_len)
    return pae, chains, target_len, binder_len


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("d0_mode", ["res", "chn"])
def test_matches_reference(seed, d0_mode):
    pae, chains, tl, bl = make_case(seed)
    got = float(compute_ipsae(pae, chains, tl, bl, d0_mode=d0_mode))
    want = reference_ipsae(pae, chains, tl, bl, d0_mode=d0_mode)
    assert got == pytest.approx(want, abs=1e-6)


def superseded_implementation(pae, chains, target_len, binder_len, pae_cutoff=10.0):
    """The mean-pooled score this module computed before the definition was fixed.

    Transcribed from the pre-correction code so the compatibility path has an
    independent reference. Not ipSAE: it means over every confident cross-chain
    pair with one constant d0, which is LIS/pDockQ2-style aggregation.
    """
    d0 = float(calc_d0(target_len + binder_len))
    n = len(chains)
    total, count = 0.0, 0
    for i in range(n):
        for j in range(n):
            if chains[i] != chains[j] and pae[i, j] < pae_cutoff:
                total += 1.0 / (1.0 + (pae[i, j] / d0) ** 2)
                count += 1
    return total / count if count else 0.0


@pytest.mark.parametrize("seed", range(8))
def test_mean_aggregation_reproduces_superseded_implementation(seed):
    """aggregate="mean", d0_mode="chn" must reproduce the pre-correction score.

    This is what the loss-benchmark experiment optimised and recorded, so the
    path has to stay bit-comparable for those runs to be re-analysable.
    """
    pae, chains, tl, bl = make_case(seed)
    got = float(compute_ipsae(pae, chains, tl, bl, d0_mode="chn", aggregate="mean"))
    want = superseded_implementation(pae, chains, tl, bl)
    assert got == pytest.approx(want, abs=1e-6)


def test_mean_and_max_differ():
    """Guard against the two aggregations being silently wired to the same path."""
    pae, chains, tl, bl = make_case(1)
    mean = float(compute_ipsae(pae, chains, tl, bl, d0_mode="chn", aggregate="mean"))
    mx = float(compute_ipsae(pae, chains, tl, bl, d0_mode="chn", aggregate="max"))
    assert mx > mean


@pytest.mark.parametrize("aggregate", ["max", "mean"])
def test_zero_when_no_confident_cross_chain_pairs(aggregate):
    """No cross-chain PAE below the cutoff -> score 0, not a divide-by-zero."""
    pae, chains, tl, bl = make_case(0)
    pae[:tl, tl:] = 50.0
    pae[tl:, :tl] = 50.0
    got = float(compute_ipsae(pae, chains, tl, bl, aggregate=aggregate))
    assert got == pytest.approx(0.0, abs=1e-8)


def test_cutoff_is_applied_per_row():
    """One residue with a single excellent partner sets the score.

    A global mean over valid pairs would dilute this to near zero; the paper's
    max-over-residues keeps it. This is the behaviour the old implementation got
    wrong.
    """
    tl, bl = 10, 6
    n = tl + bl
    pae = np.full((n, n), 40.0)
    np.fill_diagonal(pae, 0.0)
    pae[0, tl] = 0.5
    pae[tl, 0] = 0.5
    chains = np.array([0] * tl + [1] * bl)

    got = float(compute_ipsae(pae, chains, tl, bl))
    d0 = float(calc_d0(1))
    assert got == pytest.approx(1.0 / (1.0 + (0.5 / d0) ** 2), abs=1e-6)
    assert got > 0.5


def test_score_is_bounded():
    for seed in range(5):
        pae, chains, tl, bl = make_case(seed)
        got = float(compute_ipsae(pae, chains, tl, bl))
        assert 0.0 <= got <= 1.0
