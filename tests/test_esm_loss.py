"""Tests for the ESM-2 naturalness loss itself.

``test_esm2_jax.py`` establishes that the ported forward pass reproduces
fair-esm. This module tests the layer built on top: the amino-acid mapping,
the three pseudo-log-likelihood estimators, and the gradient the design loop
actually consumes.

The load-bearing test here is :func:`test_masked_full_matches_pytorch_pll`,
which computes the exact masked-marginal PLL with the PyTorch model -- masking
one position at a time, ``L`` forward passes -- and asserts our ``masked_full``
mode reproduces it. That pins the estimator against an independent
implementation, not just against our own forward pass.
"""

import numpy as np
import pytest
from conftest import TEST_MODEL, TEST_SEQUENCES

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def _one_hot_aa(seq, restypes):
    """``[L, 20]`` one-hot over ColabDesign's amino-acid order."""
    idx = {a: i for i, a in enumerate(restypes)}
    out = np.zeros((len(seq), len(restypes)), dtype=np.float32)
    for i, aa in enumerate(seq):
        out[i, idx[aa]] = 1.0
    return out


# ---------------------------------------------------------------------------
# Amino-acid mapping
# ---------------------------------------------------------------------------


def test_aa_map_is_a_permutation_into_the_esm_vocab(esm_loss, esm2_jax):
    mat = esm_loss.aa20_to_esm_matrix()
    assert mat.shape == (20, esm2_jax.VOCAB_SIZE)
    # exactly one ESM column per amino acid, and no column reused
    assert (mat.sum(axis=1) == 1).all()
    assert mat.sum() == 20
    cols = mat.argmax(axis=1)
    assert len(set(cols.tolist())) == 20


def test_aa_map_sends_each_letter_to_its_own_token(esm_loss, esm2_jax):
    """The mapping must be by *letter*, not by position in either alphabet."""
    mat = esm_loss.aa20_to_esm_matrix()
    for i, aa in enumerate(esm_loss.RESTYPES):
        assert esm2_jax.ESM2_TOKS[mat[i].argmax()] == aa


def test_restypes_matches_colabdesign_when_available(esm_loss):
    """Guard the fallback constant against drift from AF2's canonical order."""
    rc = pytest.importorskip(
        "colabdesign.af.alphafold.common.residue_constants",
        reason="colabdesign not installed; fallback order cannot be cross-checked",
    )
    assert list(rc.restypes) == list(esm_loss.RESTYPES)


def test_aa_map_agrees_with_fair_esm_alphabet(esm_loss, torch_reference):
    _, _, alphabet, _ = torch_reference
    mat = esm_loss.aa20_to_esm_matrix()
    for i, aa in enumerate(esm_loss.RESTYPES):
        assert mat[i].argmax() == alphabet.get_idx(aa)


# ---------------------------------------------------------------------------
# PLL estimators
# ---------------------------------------------------------------------------


def _num_heads(esm2_jax):
    return esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]


def test_unmasked_pll_matches_pytorch(esm_loss, esm2_jax, params, torch_reference):
    """``unmasked`` mode equals the hand-computed per-residue log-prob."""
    torch, model, alphabet, batch_converter = torch_reference
    seq = TEST_SEQUENCES["designed_binder"]
    _, _, tokens = batch_converter([("x", seq)])
    with torch.no_grad():
        logits = model(tokens)["logits"]
        logp = torch.log_softmax(logits.double(), dim=-1).numpy()[0]

    expected = np.mean([logp[i + 1, alphabet.get_idx(aa)] for i, aa in enumerate(seq)])

    soft = jnp.asarray(_one_hot_aa(seq, esm_loss.RESTYPES))
    got = float(esm_loss.soft_pll(params, soft, _num_heads(esm2_jax), mode="unmasked"))
    assert got == pytest.approx(expected, abs=2e-4)


def test_masked_full_matches_pytorch_pll(esm_loss, esm2_jax, params, torch_reference):
    """Exact masked-marginal PLL, cross-checked against an independent
    PyTorch computation that masks one position at a time.

    This is the strongest numerical statement in the suite: it validates the
    estimator end to end -- masking semantics, the ``<cls>``/``<eos>`` offset,
    the amino-acid column mapping, and the averaging -- against a reference
    implementation written independently of ours.
    """
    torch, model, alphabet, batch_converter = torch_reference
    # Keep it short: this is L forward passes on both sides.
    seq = TEST_SEQUENCES["short"]
    _, _, tokens = batch_converter([("x", seq)])

    per_pos = []
    for i, aa in enumerate(seq):
        masked = tokens.clone()
        masked[0, i + 1] = alphabet.mask_idx
        with torch.no_grad():
            logits = model(masked)["logits"]
            logp = torch.log_softmax(logits.double(), dim=-1).numpy()[0]
        per_pos.append(logp[i + 1, alphabet.get_idx(aa)])
    expected = float(np.mean(per_pos))

    soft = jnp.asarray(_one_hot_aa(seq, esm_loss.RESTYPES))
    got = float(esm_loss.soft_pll(params, soft, _num_heads(esm2_jax), mode="masked_full"))
    assert got == pytest.approx(expected, abs=2e-4)


def test_masked_subset_is_unbiased_for_masked_full(esm_loss, esm2_jax, params):
    """Averaging ``masked_subset`` over many keys converges on ``masked_full``.

    The default estimator is stochastic; this is what justifies calling it an
    estimate of the masked-marginal PLL rather than a different quantity.
    Tolerance is loose because the Monte-Carlo error over 48 draws is real.
    """
    seq = TEST_SEQUENCES["short"]
    soft = jnp.asarray(_one_hot_aa(seq, esm_loss.RESTYPES))
    nh = _num_heads(esm2_jax)

    exact = float(esm_loss.soft_pll(params, soft, nh, mode="masked_full"))

    draws = [
        float(esm_loss.soft_pll(params, soft, nh, mode="masked_subset",
                                mask_fraction=0.15, key=jax.random.PRNGKey(s)))
        for s in range(48)
    ]
    mean = float(np.mean(draws))
    sem = float(np.std(draws, ddof=1) / np.sqrt(len(draws)))
    assert abs(mean - exact) < max(4 * sem, 0.15), (
        f"masked_subset mean {mean:.4f} vs masked_full {exact:.4f} (sem {sem:.4f})"
    )


def test_masked_subset_is_deterministic_given_a_key(esm_loss, esm2_jax, params):
    seq = TEST_SEQUENCES["short"]
    soft = jnp.asarray(_one_hot_aa(seq, esm_loss.RESTYPES))
    nh = _num_heads(esm2_jax)
    kw = {"mode": "masked_subset", "mask_fraction": 0.2, "key": jax.random.PRNGKey(7)}
    a = float(esm_loss.soft_pll(params, soft, nh, **kw))
    b = float(esm_loss.soft_pll(params, soft, nh, **kw))
    assert a == b


def test_pll_modes_are_all_negative_and_ordered(esm_loss, esm2_jax, params):
    """Log-probabilities are negative, and masking makes the task harder.

    Unmasked PLL sees the residue it is scoring, so it must be at least as
    high as the masked-marginal estimate. If that ordering ever inverts,
    something is wrong with the masking path.
    """
    seq = TEST_SEQUENCES["designed_binder"]
    soft = jnp.asarray(_one_hot_aa(seq, esm_loss.RESTYPES))
    nh = _num_heads(esm2_jax)
    unmasked = float(esm_loss.soft_pll(params, soft, nh, mode="unmasked"))
    masked = float(esm_loss.soft_pll(params, soft, nh, mode="masked_full"))
    assert unmasked < 0 and masked < 0
    assert unmasked > masked


def test_unknown_mode_raises(esm_loss, esm2_jax, params):
    soft = jnp.asarray(_one_hot_aa("MKTAYIAK", esm_loss.RESTYPES))
    with pytest.raises(ValueError, match="esm_pll_mode"):
        esm_loss.soft_pll(params, soft, _num_heads(esm2_jax), mode="nonsense")


def test_masked_subset_requires_a_key(esm_loss, esm2_jax, params):
    soft = jnp.asarray(_one_hot_aa("MKTAYIAK", esm_loss.RESTYPES))
    with pytest.raises(ValueError, match="PRNG key"):
        esm_loss.soft_pll(params, soft, _num_heads(esm2_jax),
                          mode="masked_subset", key=None)


# ---------------------------------------------------------------------------
# Does the signal mean anything?
# ---------------------------------------------------------------------------


def test_natural_sequence_scores_above_scrambled(esm_loss, esm2_jax, params):
    """A real protein must be more "natural" than its own shuffle.

    Same amino-acid composition, same length -- only the order changes. If this
    fails, the term is not measuring naturalness and no amount of weight tuning
    would help.
    """
    seq = TEST_SEQUENCES["ubiquitin_linker"]
    nh = _num_heads(esm2_jax)
    natural = float(esm_loss.soft_pll(
        params, jnp.asarray(_one_hot_aa(seq, esm_loss.RESTYPES)), nh, mode="unmasked"))

    rng = np.random.default_rng(0)
    scrambled = []
    for _ in range(5):
        shuffled = "".join(rng.permutation(list(seq)))
        scrambled.append(float(esm_loss.soft_pll(
            params, jnp.asarray(_one_hot_aa(shuffled, esm_loss.RESTYPES)), nh,
            mode="unmasked")))
    assert natural > max(scrambled), (
        f"natural {natural:.3f} not above scrambled {max(scrambled):.3f}"
    )


# ---------------------------------------------------------------------------
# Gradients -- what the design loop actually uses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["unmasked", "masked_subset"])
def test_gradient_flows_to_sequence_logits(esm_loss, esm2_jax, params, mode):
    """``-PLL`` is differentiable w.r.t. ColabDesign's sequence logits."""
    L = 16
    nh = _num_heads(esm2_jax)
    key = jax.random.PRNGKey(3)
    logits = jax.random.normal(key, (L, 20))

    @jax.jit
    def loss(x):
        soft = jax.nn.softmax(x)
        pll = esm_loss.soft_pll(params, soft, nh, mode=mode, mask_fraction=0.25,
                                key=jax.random.PRNGKey(11), remat=True)
        return -pll

    value, grad = jax.value_and_grad(loss)(logits)
    grad = np.asarray(grad)
    assert np.isfinite(float(value))
    assert grad.shape == (L, 20)
    assert np.isfinite(grad).all()
    assert np.abs(grad).max() > 0


def test_gradient_descent_increases_naturalness(esm_loss, esm2_jax, params):
    """The gradient points somewhere useful: a few steps must raise PLL.

    This is the end-to-end claim the loss makes -- that following its gradient
    produces a more ESM-plausible sequence. Cheap to check, and it would catch
    a sign error that every static test above would miss.
    """
    L = 14
    nh = _num_heads(esm2_jax)
    x = np.asarray(jax.random.normal(jax.random.PRNGKey(5), (L, 20))) * 0.5
    x = jnp.asarray(x)

    def loss(v):
        return -esm_loss.soft_pll(params, jax.nn.softmax(v), nh, mode="unmasked")

    grad_fn = jax.jit(jax.value_and_grad(loss))
    start, _ = grad_fn(x)
    for _ in range(12):
        _value, g = grad_fn(x)
        x = x - 1.0 * g
    end, _ = grad_fn(x)
    assert float(end) < float(start), (
        f"loss did not decrease: {float(start):.4f} -> {float(end):.4f}"
    )


def test_loss_and_metric_have_opposite_sign_conventions(esm_loss):
    """``esm`` is minimised (negative PLL); ``esm_pll`` is logged as-is."""
    assert esm_loss.LOSS_KEY == "esm"
    assert esm_loss.METRIC_KEY == "esm_pll"
    assert esm_loss.PLL_MODES == ("masked_subset", "unmasked", "masked_full")
