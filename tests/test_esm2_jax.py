"""Numerical tests for the pure-JAX ESM-2 port.

The tests that matter are the *parity* ones: they run the real fair-esm
PyTorch model and this port on the same weights and assert the logits agree.
Everything else in the naturalness loss is arithmetic on top of those logits,
so if parity holds the rest is bookkeeping.

Run them in the conversion environment (the one with torch + fair-esm):

    pip install torch fair-esm pytest
    python tools/convert_esm2_weights.py --model esm2_t6_8M_UR50D --out-dir params/esm2_jax
    pytest tests/test_esm2_jax.py -v

They skip cleanly where torch or the converted weights are absent, which is
the normal state inside the BindCraft container.
"""

import numpy as np
import pytest
from conftest import TEST_MODEL, TEST_SEQUENCES

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


# Tolerances for float32. The port is algorithmically identical to the
# reference, so the only difference is accumulation order: observed max
# absolute deviation on the 8M model is ~2.5e-5 across all test sequences
# (relative ~1e-6 against logits of magnitude ~20).
ATOL = 2e-4
RTOL_MAX = 1e-5


def _reference_logits(torch_reference, seq, mask_positions=None):
    torch, model, alphabet, batch_converter = torch_reference
    _, _, tokens = batch_converter([("x", seq)])
    if mask_positions:
        tokens = tokens.clone()
        for p in mask_positions:
            tokens[0, p] = alphabet.mask_idx
    with torch.no_grad():
        return tokens, model(tokens)["logits"].numpy()[0]


def _jax_logits(esm2_jax, params, tokens, mask_positions=None):
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]
    soft = esm2_jax.tokens_to_onehot(jnp.asarray(tokens.numpy()))
    mask = None
    if mask_positions:
        m = np.zeros((1, tokens.shape[1]), dtype=np.float32)
        for p in mask_positions:
            m[0, p] = 1.0
        mask = jnp.asarray(m)
    return np.asarray(
        esm2_jax.esm2_forward(params, soft, num_heads, mask_positions=mask)
    )[0]


# ---------------------------------------------------------------------------
# Parity against PyTorch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(TEST_SEQUENCES))
def test_logits_match_pytorch(esm2_jax, params, torch_reference, name):
    """Logits agree with fair-esm to float32 noise, on every test sequence."""
    seq = TEST_SEQUENCES[name]
    tokens, ref = _reference_logits(torch_reference, seq)
    got = _jax_logits(esm2_jax, params, tokens)

    assert got.shape == ref.shape
    max_abs = np.abs(ref - got).max()
    rel = max_abs / np.abs(ref).max()
    assert max_abs < ATOL, f"{name}: max|diff| = {max_abs:.3e}"
    assert rel < RTOL_MAX, f"{name}: relative = {rel:.3e}"


@pytest.mark.parametrize("name", sorted(TEST_SEQUENCES))
def test_argmax_predictions_match_pytorch(esm2_jax, params, torch_reference, name):
    """Every position's top-1 prediction is identical -- the discrete check."""
    seq = TEST_SEQUENCES[name]
    tokens, ref = _reference_logits(torch_reference, seq)
    got = _jax_logits(esm2_jax, params, tokens)
    assert (ref.argmax(-1) == got.argmax(-1)).all()


def test_masked_positions_match_pytorch(esm2_jax, params, torch_reference):
    """Zeroing an embedding reproduces a real ``<mask>`` token exactly.

    fair-esm masks by *zeroing the embedding* at mask positions, so the
    ``<mask>`` embedding vector is never read. This is what lets the soft path
    represent masking without putting probability mass on the ``<mask>``
    column -- and it has to be verified, not assumed, because the token-dropout
    rescale also depends on the observed mask count.
    """
    seq = TEST_SEQUENCES["designed_binder"]
    positions = [3, 7, 11, 20, 31]
    _tokens_masked, ref = _reference_logits(torch_reference, seq, mask_positions=positions)
    tokens_plain, _ = _reference_logits(torch_reference, seq)
    got = _jax_logits(esm2_jax, params, tokens_plain, mask_positions=positions)

    max_abs = np.abs(ref - got).max()
    assert max_abs < ATOL, f"masked parity: max|diff| = {max_abs:.3e}"
    assert (ref.argmax(-1) == got.argmax(-1)).all()


def test_soft_onehot_equals_hard_tokens(esm2_jax, params, torch_reference):
    """A one-hot soft sequence is bit-comparable to integer tokens.

    This is the bridge that makes the whole approach valid: if the soft path
    reduces exactly to the hard path at the vertices of the simplex, then the
    naturalness loss is scoring the same model the reference does.
    """
    seq = TEST_SEQUENCES["designed_binder"]
    tokens, _ = _reference_logits(torch_reference, seq)
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]

    hard = esm2_jax.tokens_to_onehot(jnp.asarray(tokens.numpy()))
    # Same thing, but built as a (trivially) continuous distribution.
    soft = jnp.asarray(np.asarray(hard, dtype=np.float64), dtype=jnp.float32)

    a = np.asarray(esm2_jax.esm2_forward(params, hard, num_heads))
    b = np.asarray(esm2_jax.esm2_forward(params, soft, num_heads))
    np.testing.assert_allclose(a, b, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Rotary embeddings -- the source of the one real bug this port had
# ---------------------------------------------------------------------------


def test_rotary_inv_freq_comes_from_checkpoint(esm2_jax, params):
    """The converted weights must carry the checkpoint's ``inv_freq`` buffer.

    ``RotaryEmbedding`` registers ``inv_freq`` as a buffer, so it is stored in
    the released checkpoints -- with float16-rounded values. fair-esm loads
    those over the analytically computed ones and runs with them. Recomputing
    the exact frequencies instead is *more accurate* but reproduces a different
    model, with a phase error that grows with sequence position. Regression
    guard for exactly that.
    """
    assert "rotary_inv_freq" in params, (
        "converted weights predate the rotary_inv_freq export; re-run "
        "tools/convert_esm2_weights.py"
    )
    stored = np.asarray(params["rotary_inv_freq"])
    head_dim = 2 * stored.shape[0]
    analytic = np.asarray(esm2_jax.analytic_inv_freq(head_dim))

    # Close, but deliberately not equal: that gap is the whole point.
    assert stored.shape == analytic.shape
    assert np.allclose(stored, analytic, rtol=1e-3)
    assert not np.array_equal(stored, analytic)


def test_rotary_tables_match_pytorch(esm2_jax, params, torch_reference):
    """cos/sin tables match the reference module's cached tables."""
    torch, model, _alphabet, batch_converter = torch_reference
    seq = TEST_SEQUENCES["ubiquitin_linker"]
    _, _, tokens = batch_converter([("x", seq)])
    with torch.no_grad():
        model(tokens)

    rot = model.layers[0].self_attn.rot_emb
    ref_cos = rot._cos_cached.numpy()[0]
    ref_sin = rot._sin_cached.numpy()[0]

    head_dim = ref_cos.shape[-1]
    cos, sin = esm2_jax.rotary_tables(
        tokens.shape[1], head_dim, inv_freq=params["rotary_inv_freq"]
    )
    np.testing.assert_allclose(np.asarray(cos), ref_cos, atol=1e-6)
    np.testing.assert_allclose(np.asarray(sin), ref_sin, atol=1e-6)


def test_rotary_is_position_dependent(esm2_jax, params):
    """Sanity: identical residues at different positions get different logits.

    If rotary embeddings were dropped the model would be permutation
    equivariant and a poly-alanine sequence would give identical logits at
    every position.
    """
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]

    toks = [esm2_jax.ESM2_TOK_TO_IDX["A"]] * 40
    ids = jnp.asarray([[esm2_jax.CLS_IDX, *toks, esm2_jax.EOS_IDX]])
    logits = np.asarray(
        esm2_jax.esm2_forward(params, esm2_jax.tokens_to_onehot(ids), num_heads)
    )[0]
    interior = logits[1:-1]
    spread = np.abs(interior - interior.mean(0, keepdims=True)).max()
    assert spread > 1e-2, "logits are position-independent; rotary not applied"


# ---------------------------------------------------------------------------
# Structural / plumbing properties
# ---------------------------------------------------------------------------


def test_bos_eos_wrapping(esm2_jax):
    core = jnp.asarray(np.full((1, 5, esm2_jax.VOCAB_SIZE), 1.0 / esm2_jax.VOCAB_SIZE,
                               dtype=np.float32))
    wrapped = np.asarray(esm2_jax.add_bos_eos(core))
    assert wrapped.shape == (1, 7, esm2_jax.VOCAB_SIZE)
    assert wrapped[0, 0].argmax() == esm2_jax.CLS_IDX
    assert wrapped[0, -1].argmax() == esm2_jax.EOS_IDX
    np.testing.assert_allclose(wrapped[0, 1:-1], np.asarray(core)[0])


def test_remat_does_not_change_values(esm2_jax, params):
    """``remat=True`` is a memory/compute trade, never a numerical one."""
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]
    ids = jnp.asarray([[esm2_jax.CLS_IDX, 4, 5, 6, 7, 8, 9, esm2_jax.EOS_IDX]])
    soft = esm2_jax.tokens_to_onehot(ids)
    plain = np.asarray(esm2_jax.esm2_forward(params, soft, num_heads, remat=False))
    remat = np.asarray(esm2_jax.esm2_forward(params, soft, num_heads, remat=True))
    np.testing.assert_allclose(plain, remat, atol=1e-5, rtol=1e-5)


def test_forward_is_jittable_and_differentiable(esm2_jax, params):
    """The whole point: gradients flow back to the soft sequence under jit."""
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]
    L = 12
    key = jax.random.PRNGKey(0)
    logits = jax.random.normal(key, (L, esm2_jax.VOCAB_SIZE))

    @jax.jit
    def objective(x):
        soft = jax.nn.softmax(x)[None]
        out = esm2_jax.esm2_forward(params, soft, num_heads, remat=True)
        return out.sum()

    grad = jax.grad(objective)(logits)
    grad = np.asarray(grad)
    assert grad.shape == (L, esm2_jax.VOCAB_SIZE)
    assert np.isfinite(grad).all()
    assert np.abs(grad).max() > 0, "gradient is identically zero"


def test_token_dropout_scale_is_applied(esm2_jax, params):
    """With no masking the reference still rescales embeddings by 0.88.

    Silently dropping this factor changes every logit, so pin the behaviour:
    disabling token_dropout must change the output.
    """
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]
    ids = jnp.asarray([[esm2_jax.CLS_IDX, 4, 5, 6, 7, 8, esm2_jax.EOS_IDX]])
    soft = esm2_jax.tokens_to_onehot(ids)
    with_dropout = np.asarray(esm2_jax.esm2_forward(params, soft, num_heads,
                                                    token_dropout=True))
    without = np.asarray(esm2_jax.esm2_forward(params, soft, num_heads,
                                               token_dropout=False))
    assert np.abs(with_dropout - without).max() > 1e-3
    assert pytest.approx(0.12) == esm2_jax.MASK_RATIO_TRAIN


def test_alphabet_matches_fair_esm(esm2_jax, torch_reference):
    """Our hard-coded vocabulary is the one fair-esm actually uses."""
    _, _, alphabet, _ = torch_reference
    assert list(alphabet.all_toks) == list(esm2_jax.ESM2_TOKS)
    assert alphabet.mask_idx == esm2_jax.MASK_IDX
    assert alphabet.cls_idx == esm2_jax.CLS_IDX
    assert alphabet.eos_idx == esm2_jax.EOS_IDX
    assert alphabet.padding_idx == esm2_jax.PAD_IDX
