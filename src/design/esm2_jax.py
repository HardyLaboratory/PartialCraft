"""Pure-JAX ESM-2 forward pass.

Ported 1:1 from ``fair-esm`` 2.0.0 (facebookresearch/esm, MIT licensed):

===============================  ==========================================
fair-esm source                  this module
===============================  ==========================================
``esm/model/esm2.py::ESM2``      :func:`esm2_forward`
``esm/modules.py``               :func:`transformer_layer`, :func:`lm_head`,
                                 :func:`layer_norm`, :func:`gelu`
``esm/multihead_attention.py``   :func:`self_attention`
``esm/rotary_embedding.py``      :func:`rotary_tables`, :func:`apply_rotary`
===============================  ==========================================

Why a port at all
-----------------
ColabDesign's hallucination loss is a JAX graph: every ``add_*_loss`` callback
must be differentiable from AF2 ``inputs``/``outputs``. There is no JAX ESM-2
in-tree (only an unused ColabDesign MSA-transformer under
``src/custom_design/.../esm_msa/``), so a *differentiable* naturalness term
needs ESM-2 itself expressed in JAX. That is what this file is.

Design choices
--------------
* **No torch, no flax, no haiku.** Parameters are a plain nested dict of
  ``jnp`` arrays -- an ordinary JAX pytree. The container ships jax 0.6.2 and
  numpy 1.26.4 and nothing else is required. Weights are converted offline
  once by ``tools/convert_esm2_weights.py`` (which *does* need torch) into an
  ``.npz`` + ``.json`` pair; nothing at design time touches PyTorch.
* **Soft sequences are first class.** :func:`esm2_forward` takes a *continuous*
  ``[B, T, V]`` distribution over the ESM-2 vocabulary rather than integer
  tokens, so the whole forward pass is differentiable w.r.t. ColabDesign's
  sequence logits. Integer tokens are just the one-hot special case; see
  :func:`tokens_to_onehot`.
* **Layers are stacked and run under ``lax.scan``.** ESM-2 blocks are
  shape-identical, so scanning keeps the emitted HLO O(1) in depth instead of
  unrolling 33 blocks into a graph that already contains AF2-multimer. This
  matters a lot for compile time and peak compile memory. Optional
  ``remat=True`` rematerialises each block to trade compute for activation
  memory.

Numerical fidelity
------------------
Every op is matched to the torch original, including the parts that are easy
to get subtly wrong:

* ``embed_scale`` is 1 for ESM-2 (not ``sqrt(d)``).
* ESM-2 uses **no** learned positional embedding and **no**
  ``emb_layer_norm_before``; position enters only via rotary embeddings
  applied to q and k inside every attention block.
* ``token_dropout`` rescales the embeddings by ``0.88 / (1 - observed_mask_rate)``
  *at inference too* -- with zero masked tokens that is still a flat 0.88
  factor. Dropping it silently changes every logit.
* LayerNorm uses the biased variance (torch ``LayerNorm``, ``eps=1e-5``).
* GELU is the exact ``erf`` form, not the tanh approximation.

``tests/test_esm2_jax.py`` asserts agreement with the PyTorch reference to
tight tolerances on real weights.
"""

from typing import Any

import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------

#: Architecture hyper-parameters for the ESM-2 checkpoints, keyed by the
#: upstream ``fair-esm`` name. ``ffn_embed_dim`` is always ``4 * embed_dim``.
ESM2_CONFIGS: dict[str, dict[str, int]] = {
    "esm2_t6_8M_UR50D": {"num_layers": 6, "embed_dim": 320, "attention_heads": 20},
    "esm2_t12_35M_UR50D": {"num_layers": 12, "embed_dim": 480, "attention_heads": 20},
    "esm2_t30_150M_UR50D": {"num_layers": 30, "embed_dim": 640, "attention_heads": 20},
    "esm2_t33_650M_UR50D": {"num_layers": 33, "embed_dim": 1280, "attention_heads": 20},
    "esm2_t36_3B_UR50D": {"num_layers": 36, "embed_dim": 2560, "attention_heads": 40},
}

#: Approximate float32 parameter footprint, for sizing decisions and for the
#: warning emitted when a large checkpoint is loaded next to AF2-multimer.
ESM2_PARAM_BYTES_F32: dict[str, int] = {
    "esm2_t6_8M_UR50D": 31_000_000,
    "esm2_t12_35M_UR50D": 136_000_000,
    "esm2_t30_150M_UR50D": 596_000_000,
    "esm2_t33_650M_UR50D": 2_610_000_000,
    "esm2_t36_3B_UR50D": 11_400_000_000,
}

#: The ESM-1b/ESM-2 vocabulary, in index order. Reproduced here so the loss can
#: be built without importing ``esm``; the converter writes the alphabet it
#: actually saw into the sidecar JSON and the loader cross-checks it against
#: this list, so drift in upstream fair-esm fails loudly instead of silently
#: mis-mapping amino acids.
ESM2_TOKS = [
    "<cls>", "<pad>", "<eos>", "<unk>",
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
    "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
    "O", ".", "-", "<null_1>", "<mask>",
]

ESM2_TOK_TO_IDX = {t: i for i, t in enumerate(ESM2_TOKS)}

CLS_IDX = ESM2_TOK_TO_IDX["<cls>"]
PAD_IDX = ESM2_TOK_TO_IDX["<pad>"]
EOS_IDX = ESM2_TOK_TO_IDX["<eos>"]
MASK_IDX = ESM2_TOK_TO_IDX["<mask>"]
VOCAB_SIZE = len(ESM2_TOKS)

#: fair-esm ``ESM2.forward``: ``mask_ratio_train = 0.15 * 0.8``.
MASK_RATIO_TRAIN = 0.15 * 0.8

_LN_EPS = 1e-5  # torch.nn.LayerNorm default


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def layer_norm(x: jnp.ndarray, p: dict[str, jnp.ndarray], eps: float = _LN_EPS) -> jnp.ndarray:
    """torch ``nn.LayerNorm`` over the last axis (biased variance, eps outside the sqrt).

    Statistics are always taken in float32 even when the parameters are stored
    in reduced precision, which is what keeps a bf16 run from drifting.
    """
    x32 = x.astype(jnp.float32)
    mean = x32.mean(-1, keepdims=True)
    var = x32.var(-1, keepdims=True)
    normed = (x32 - mean) * jax.lax.rsqrt(var + eps)
    out = normed * p["scale"].astype(jnp.float32) + p["bias"].astype(jnp.float32)
    return out.astype(x.dtype)


def dense(x: jnp.ndarray, p: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Affine layer. ``kernel`` is stored ``[in, out]`` (torch stores ``[out, in]``;
    the converter transposes once so the hot path is a plain matmul)."""
    return x @ p["kernel"] + p["bias"]


def gelu(x: jnp.ndarray) -> jnp.ndarray:
    """Exact erf GELU, matching ``esm.modules.gelu``.

    ``jax.nn.gelu(approximate=True)`` is the *tanh* variant and disagrees with
    the reference at the 1e-3 level -- enough to move logits. Always pass
    ``approximate=False`` here.
    """
    return jax.nn.gelu(x, approximate=False)


# ---------------------------------------------------------------------------
# Rotary position embeddings
# ---------------------------------------------------------------------------


def analytic_inv_freq(head_dim: int) -> jnp.ndarray:
    """``1 / 10000 ** (arange(0, d, 2) / d)`` -- the *definition* of the rotary frequencies."""
    return 1.0 / (10000.0 ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))


def rotary_tables(seq_len: int, head_dim: int, dtype=jnp.float32, inv_freq=None):
    """cos/sin tables of shape ``[T, head_dim]``.

    Mirrors ``esm.rotary_embedding.RotaryEmbedding._update_cos_sin_tables``:
    ``freqs = outer(arange(T), inv_freq)``, then ``emb = cat([freqs, freqs], -1)``.
    Built in float32 regardless of the compute dtype -- the frequencies span
    several orders of magnitude and computing them in bf16 visibly degrades
    long sequences.

    ``inv_freq`` **should come from the checkpoint**, not from
    :func:`analytic_inv_freq`. ``RotaryEmbedding`` registers ``inv_freq`` as a
    buffer, so it is serialised into the released ESM-2 checkpoints -- and the
    stored values are float16-rounded (``0.31616211`` where the exact value is
    ``0.31622776``). fair-esm loads the rounded buffer over the computed one
    and runs with it. Using the exact values instead is *more* accurate but
    reproduces a different model: the phase error grows with position, and by
    the top of a 6-layer trunk it moves logits by ~1e-2. The converter exports
    the buffer as ``params["rotary_inv_freq"]``; the analytic form is only a
    fallback for conversions predating that.
    """
    if inv_freq is None:
        inv_freq = analytic_inv_freq(head_dim)
    inv_freq = jnp.asarray(inv_freq, dtype=jnp.float32)
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.einsum("i,j->ij", t, inv_freq)          # [T, head_dim/2]
    emb = jnp.concatenate([freqs, freqs], axis=-1)      # [T, head_dim]
    return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def _rotate_half(x: jnp.ndarray) -> jnp.ndarray:
    """``esm.rotary_embedding.rotate_half``: ``cat([-x2, x1], -1)`` on halves."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([-x2, x1], axis=-1)


def apply_rotary(x: jnp.ndarray, cos: jnp.ndarray, sin: jnp.ndarray) -> jnp.ndarray:
    """Apply rotary embeddings to ``[B, H, T, head_dim]`` given ``[T, head_dim]`` tables."""
    return x * cos + _rotate_half(x) * sin


# ---------------------------------------------------------------------------
# Attention / transformer block
# ---------------------------------------------------------------------------


def self_attention(
    x: jnp.ndarray,
    p: dict[str, Any],
    num_heads: int,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
    padding_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Rotary multi-head self-attention (``esm.multihead_attention.MultiheadAttention``).

    Args:
        x: ``[B, T, D]``.
        p: block params with ``q_proj``/``k_proj``/``v_proj``/``out_proj``.
        num_heads: attention heads; ``head_dim = D // num_heads``.
        cos, sin: rotary tables ``[T, head_dim]``.
        padding_mask: optional ``[B, T]`` bool, True where the token is padding.

    Head layout note: torch does ``view(T, B * H, head_dim)`` on a ``[T, B, D]``
    tensor, i.e. head ``h`` owns channels ``[h * head_dim, (h + 1) * head_dim)``.
    The reshape below splits the trailing axis in exactly that order.
    """
    B, T, D = x.shape
    head_dim = D // num_heads
    scaling = head_dim ** -0.5

    # fair-esm scales q *before* rotary. Rotary is a rotation so the two commute,
    # but the order is kept identical to the reference to remove any doubt.
    q = dense(x, p["q_proj"]) * scaling
    k = dense(x, p["k_proj"])
    v = dense(x, p["v_proj"])

    def split(t):
        return t.reshape(B, T, num_heads, head_dim).transpose(0, 2, 1, 3)  # [B, H, T, Dh]

    q, k, v = split(q), split(k), split(v)
    q = apply_rotary(q, cos, sin)
    k = apply_rotary(k, cos, sin)

    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k)
    if padding_mask is not None:
        # Mask keys, matching the reference's masked_fill of -inf before softmax.
        logits = jnp.where(padding_mask[:, None, None, :], jnp.finfo(logits.dtype).min, logits)

    weights = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(x.dtype)
    out = jnp.einsum("bhqk,bhkd->bhqd", weights, v)
    out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
    return dense(out, p["out_proj"])


def transformer_layer(
    x: jnp.ndarray,
    p: dict[str, Any],
    num_heads: int,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
    padding_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Pre-LayerNorm ESM-2 block (``esm.modules.TransformerLayer``, esm1b LN)."""
    residual = x
    x = layer_norm(x, p["self_attn_layer_norm"])
    x = self_attention(x, p, num_heads, cos, sin, padding_mask)
    x = residual + x

    residual = x
    x = layer_norm(x, p["final_layer_norm"])
    x = gelu(dense(x, p["fc1"]))
    x = dense(x, p["fc2"])
    return residual + x


def lm_head(x: jnp.ndarray, p: dict[str, Any], embed_tokens: jnp.ndarray) -> jnp.ndarray:
    """``esm.modules.RobertaLMHead`` -- output weights are tied to the input embedding."""
    x = dense(x, p["dense"])
    x = gelu(x)
    x = layer_norm(x, p["layer_norm"])
    return x @ embed_tokens.T + p["bias"]


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def tokens_to_onehot(tokens: jnp.ndarray, dtype=jnp.float32) -> jnp.ndarray:
    """Integer tokens ``[B, T]`` -> one-hot ``[B, T, V]``.

    Feeding this to :func:`esm2_forward` is exactly equivalent to feeding
    integer tokens to the torch model, because the embedding lookup is a
    matmul against a one-hot row.
    """
    return jax.nn.one_hot(tokens, VOCAB_SIZE, dtype=dtype)


def add_bos_eos(soft_core: jnp.ndarray) -> jnp.ndarray:
    """Wrap a ``[B, L, V]`` residue block in ``<cls>`` / ``<eos>`` -> ``[B, L + 2, V]``.

    ESM-2 was trained with both sentinels present; omitting them shifts every
    rotary position by one and measurably changes the logits, so the loss must
    always add them and then score only the interior.
    """
    B = soft_core.shape[0]
    dtype = soft_core.dtype
    cls = jnp.broadcast_to(jax.nn.one_hot(CLS_IDX, VOCAB_SIZE, dtype=dtype), (B, 1, VOCAB_SIZE))
    eos = jnp.broadcast_to(jax.nn.one_hot(EOS_IDX, VOCAB_SIZE, dtype=dtype), (B, 1, VOCAB_SIZE))
    return jnp.concatenate([cls, soft_core, eos], axis=1)


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------


def esm2_forward(
    params: dict[str, Any],
    soft_tokens: jnp.ndarray,
    num_heads: int,
    mask_positions: jnp.ndarray | None = None,
    padding_mask: jnp.ndarray | None = None,
    token_dropout: bool = True,
    remat: bool = False,
) -> jnp.ndarray:
    """Run ESM-2 and return masked-LM logits.

    Args:
        params: pytree from :func:`~src.design.esm2_weights.load_esm2_params`.
            ``params["layers"]`` is *stacked*: every leaf carries a leading
            ``num_layers`` axis.
        soft_tokens: ``[B, T, V]`` non-negative rows summing to 1 -- a soft
            one-hot over the ESM-2 vocabulary. Differentiable.
        num_heads: attention heads for this checkpoint.
        mask_positions: optional ``[B, T]`` in ``{0, 1}`` (float or bool)
            marking positions to treat as ``<mask>``.
        padding_mask: optional ``[B, T]`` bool, True at padding.
        token_dropout: replicate fair-esm's inference-time embedding rescale.
            Leave True to match the reference.
        remat: rematerialise each block (less activation memory, ~1 extra
            forward of compute in the backward pass).

    Returns:
        ``[B, T, V]`` logits.

    Masking semantics: fair-esm zeroes the embedding wherever the token equals
    ``<mask>``, so the ``<mask>`` embedding vector is never actually read. We
    therefore represent a masked position by zeroing its embedding rather than
    by putting probability mass on the ``<mask>`` column -- the two are
    numerically identical, and this way the soft path stays exactly equivalent
    to the hard path.
    """
    embed_tokens = params["embed_tokens"]
    dtype = embed_tokens.dtype
    soft_tokens = soft_tokens.astype(dtype)

    # embed_scale == 1 for ESM-2, so this is just the (soft) embedding lookup.
    x = soft_tokens @ embed_tokens

    if mask_positions is not None:
        mask_f = mask_positions.astype(dtype)
        x = x * (1.0 - mask_f[..., None])
    else:
        mask_f = None

    if token_dropout:
        # esm/model/esm2.py: x = x * (1 - 0.12) / (1 - observed_mask_rate)
        if padding_mask is None:
            src_lengths = jnp.full((x.shape[0],), x.shape[1], dtype=jnp.float32)
        else:
            src_lengths = (~padding_mask).sum(-1).astype(jnp.float32)
        if mask_f is None:
            observed = jnp.zeros((x.shape[0],), dtype=jnp.float32)
        else:
            observed = mask_f.astype(jnp.float32).sum(-1) / src_lengths
        scale = (1.0 - MASK_RATIO_TRAIN) / (1.0 - observed)
        x = x * scale[:, None, None].astype(dtype)

    if padding_mask is not None:
        x = x * (~padding_mask)[..., None].astype(dtype)

    head_dim = x.shape[-1] // num_heads
    cos, sin = rotary_tables(x.shape[1], head_dim, dtype=dtype,
                             inv_freq=params.get("rotary_inv_freq"))

    block = transformer_layer
    if remat:
        block = jax.checkpoint(block, static_argnums=(2,))

    def body(carry, layer_params):
        return block(carry, layer_params, num_heads, cos, sin, padding_mask), None

    x, _ = jax.lax.scan(body, x, params["layers"])

    x = layer_norm(x, params["emb_layer_norm_after"])
    return lm_head(x, params["lm_head"], embed_tokens)


def esm2_log_probs(*args, **kwargs) -> jnp.ndarray:
    """:func:`esm2_forward` followed by a float32 ``log_softmax`` over the vocabulary."""
    return jax.nn.log_softmax(esm2_forward(*args, **kwargs).astype(jnp.float32), axis=-1)
