"""Differentiable ESM-2 naturalness loss for ColabDesign binder hallucination.

This is direction **B.3** from the thermostability/ESM-2 integration plan: feed
the (soft) designed binder sequence into ESM-2 and add ``-PLL`` -- the negative
pseudo-log-likelihood, a "naturalness" score -- as a JAX callback loss, so the
hallucination optimiser is pushed toward sequences that a protein language
model finds plausible.

What makes this the expensive option
------------------------------------
ColabDesign's loss graph is JAX and there was no JAX ESM-2 in-tree, so this
required porting ESM-2 itself (``src/design/esm2_jax.py``). At design time the
model is resident alongside AF2-multimer and costs an extra forward **and
backward** pass per optimisation step. Read the cost/risk notes in
``docs/esm2_naturalness_loss.md`` before turning the weight up.

Scientific caveat, stated plainly
---------------------------------
Naturalness measures the binder *monomer*, not the interface, so this term
cannot by itself raise binding affinity; at high weight it actively trades
binding for naturalness, because de novo binders are legitimately less
"natural" than evolved proteins. The term is **off by default**
(``use_esm_loss: false``, ``weights_esm: 0.0``) and the honest way to use it is
a weight sweep with the interface objective fixed, judged on a held-out binding
battery -- never on PLL itself, which is the quantity being optimised.

Metric-only on-ramp
-------------------
:func:`add_esm_metric` registers PLL at weight 0 (the ``add_actifptm_metric``
pattern), so a trajectory logs its naturalness without the term steering
anything. That is the recommended first step.

Pseudo-log-likelihood variants
------------------------------
``esm_pll_mode`` selects the estimator; all are per-residue means (nats), so
the magnitude is length-independent and comparable across designs:

``masked_subset`` (default)
    Mask a random Bernoulli(``esm_mask_fraction``) subset of binder positions,
    one forward pass, score only the masked positions. A stochastic but
    unbiased-in-expectation estimate of the true masked-marginal PLL at the
    cost of a *single* forward pass. This is the right default: it is the
    proper naturalness objective and it is affordable.
``unmasked``
    One forward pass with nothing masked, scoring every position. Cheapest and
    deterministic, but the model can partly read the answer off its own input,
    so the signal is weaker (the "wt-marginals without masking" proxy).
``masked_full``
    Exact masked-marginal PLL: ``L`` forward passes, one per masked position.
    Deterministic and correct, but ``L`` times the cost -- intended for
    metric-only scoring and for validating the cheaper estimators, not for the
    inner design loop.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

try:
    from colabdesign.af.alphafold.common import residue_constants

    RESTYPES = list(residue_constants.restypes)
except ImportError:  # pragma: no cover - exercised only outside the container
    # AF2's canonical 20-letter order. ColabDesign is always present at design
    # time; this fallback exists so the loss maths can be unit-tested in a
    # plain jax environment. tests/test_esm_loss.py asserts the two agree
    # whenever colabdesign *is* importable, so the constant cannot drift.
    RESTYPES = list("ARNDCQEGHILKMFPSTWYV")

from .esm2_jax import (
    ESM2_CONFIGS,
    VOCAB_SIZE,
    add_bos_eos,
    esm2_forward,
)
from .esm2_weights import load_esm2_params

#: Valid values for ``advanced_settings.esm_pll_mode``.
PLL_MODES = ("masked_subset", "unmasked", "masked_full")

#: Valid values for ``advanced_settings.esm_seq_source``.
SEQ_SOURCES = ("soft", "pseudo", "hard")

#: Loss key (minimised) and metric key (logged, higher = more natural).
LOSS_KEY = "esm"
METRIC_KEY = "esm_pll"


def aa20_to_esm_matrix() -> np.ndarray:
    """``[20, V]`` one-hot map from ColabDesign's amino-acid order to the ESM-2 vocabulary.

    ColabDesign works in ``residue_constants.restypes`` order
    (``ARNDCQEGHILKMFPSTWYV``, ``alphabet_size = 20``); ESM-2 uses its own
    33-token vocabulary in a completely different order. Getting this mapping
    wrong silently scores the wrong residues, so it is built from the two
    canonical tables rather than hard-coded.
    """
    from .esm2_jax import ESM2_TOK_TO_IDX

    mat = np.zeros((len(RESTYPES), VOCAB_SIZE), dtype=np.float32)
    for i, aa in enumerate(RESTYPES):
        if aa not in ESM2_TOK_TO_IDX:
            raise ValueError(f"amino acid {aa!r} missing from the ESM-2 vocabulary")
        mat[i, ESM2_TOK_TO_IDX[aa]] = 1.0
    return mat


def _binder_soft(seq: dict[str, jnp.ndarray], binder_len: int, source: str) -> jnp.ndarray:
    """Extract the binder block as a ``[L, 20]`` distribution over amino acids.

    For the binder protocol ``seq[*]`` spans the whole complex
    (``[num, target_len + binder_len, 20]``) with the target as a fixed one-hot
    prefix, so the binder is the trailing ``binder_len`` positions of the first
    row.

    ``source`` defaults to ``"soft"`` deliberately. ``seq["pseudo"]`` is what
    AF2 consumes, but during the initial logits stage (``opt["soft"] == 0``) it
    is ``seq["input"]`` -- raw, possibly negative logits that do **not** lie on
    the probability simplex. Feeding those into an embedding matmul is
    meaningless. ``seq["soft"]`` is a softmax and is therefore always a valid
    distribution while still carrying gradient in every stage.
    """
    if source not in SEQ_SOURCES:
        raise ValueError(f"esm_seq_source must be one of {SEQ_SOURCES}, got {source!r}")
    x = seq[source]
    if x.ndim == 3:
        x = x[0]
    return x[-binder_len:]


def soft_pll(
    params: dict[str, Any],
    soft_aa: jnp.ndarray,
    num_heads: int,
    mode: str = "masked_subset",
    mask_fraction: float = 0.15,
    key: jnp.ndarray | None = None,
    aa_map: jnp.ndarray | None = None,
    remat: bool = False,
) -> jnp.ndarray:
    """Per-residue pseudo-log-likelihood (nats) of a soft sequence under ESM-2.

    Args:
        params: ESM-2 pytree from :func:`~src.design.esm2_weights.load_esm2_params`.
        soft_aa: ``[L, 20]`` distribution over ColabDesign's amino-acid order.
        num_heads: attention heads for this checkpoint.
        mode: one of :data:`PLL_MODES`.
        mask_fraction: Bernoulli rate for ``masked_subset``.
        key: PRNG key, required for ``masked_subset``.
        aa_map: ``[20, V]`` mapping matrix; built on demand if omitted.
        remat: rematerialise transformer blocks to save activation memory.

    Returns:
        Scalar mean log-probability per scored residue. Higher = more natural.

    The scored quantity at position ``i`` is ``sum_a q[i, a] * log p(a | context)``
    -- the expectation of the log-probability under the design's own soft
    distribution. Gradient therefore flows both through ``q`` directly and
    through the transformer's view of the surrounding residues. ESM-2's weights
    are constants here: ColabDesign only differentiates w.r.t. the design
    parameters, so nothing updates the language model.
    """
    if aa_map is None:
        aa_map = jnp.asarray(aa20_to_esm_matrix())

    L = soft_aa.shape[0]
    # [L, 20] -> [L, V] -> add <cls>/<eos> -> [1, L + 2, V]
    core = soft_aa @ aa_map
    tokens = add_bos_eos(core[None])
    # Column indices of the 20 amino acids, so log-probs can be gathered from
    # the full-vocabulary log-softmax.
    aa_cols = jnp.argmax(aa_map, axis=-1)                      # [20]

    def scored_logprobs(mask_core: jnp.ndarray | None) -> jnp.ndarray:
        """-> ``[L]`` of ``sum_a q[i, a] log p(a)`` at each residue position."""
        if mask_core is None:
            mask_full = None
        else:
            # <cls> and <eos> are never masked.
            mask_full = jnp.concatenate(
                [jnp.zeros((1,)), mask_core, jnp.zeros((1,))]
            )[None]
        logits = esm2_forward(
            params, tokens, num_heads,
            mask_positions=mask_full, remat=remat,
        )
        logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)[0, 1:L + 1]
        return (soft_aa.astype(jnp.float32) * logp[:, aa_cols]).sum(-1)   # [L]

    if mode == "unmasked":
        return scored_logprobs(None).mean()

    if mode == "masked_subset":
        if key is None:
            raise ValueError("esm_pll_mode='masked_subset' requires a PRNG key")
        mask = (jax.random.uniform(key, (L,)) < mask_fraction).astype(jnp.float32)
        per_pos = scored_logprobs(mask)
        # Guard the empty-mask draw (possible at small L or small fraction):
        # fall back to the unmasked mean rather than dividing by zero.
        n = mask.sum()
        return jnp.where(n > 0, (per_pos * mask).sum() / jnp.maximum(n, 1.0), per_pos.mean())

    if mode == "masked_full":
        # Exact masked-marginal PLL: one forward pass per position, evaluated
        # with lax.map so peak memory stays at a single pass.
        eye = jnp.eye(L, dtype=jnp.float32)

        def one(mask_row):
            return (scored_logprobs(mask_row) * mask_row).sum()

        return jax.lax.map(one, eye).mean()

    raise ValueError(f"esm_pll_mode must be one of {PLL_MODES}, got {mode!r}")


def position_logprobs(
    params: dict[str, Any],
    soft_aa: jnp.ndarray,
    num_heads: int,
    mode: str = "masked_full",
    aa_map: jnp.ndarray | None = None,
    remat: bool = False,
) -> jnp.ndarray:
    """``[L, 20]`` log-probability of each amino acid at each position.

    The same quantity :func:`soft_pll` averages, before it is contracted
    against the design's own distribution. In ``masked_full`` mode entry
    ``[i, a]`` is ``log p(a at i | sequence with position i masked)`` -- the
    masked-marginal estimate, which is the procedure
    ``stability-esm-retrospective-gate/harness/esm_pll.py`` uses. The identity

        soft_pll(mode="masked_full")
            == (soft_aa * position_logprobs(mode="masked_full")).sum(-1).mean()

    is exact, and ``tests/test_esm_mpnn_bias.py`` asserts it. That is what ties
    the ProteinMPNN bias to the verified port rather than to a second
    implementation of ESM-2 scoring.

    ``unmasked`` is one forward pass with nothing masked; the model can read
    each answer off its own input, so the profile is sharper than it should be
    but costs one pass instead of ``L``. ``masked_subset`` scores a random
    subset of positions and leaves the rest unmasked, which is a fine loss
    estimator and not a complete profile, so it is rejected here.
    """
    if aa_map is None:
        aa_map = jnp.asarray(aa20_to_esm_matrix())

    L = soft_aa.shape[0]
    tokens = add_bos_eos((soft_aa @ aa_map)[None])
    aa_cols = jnp.argmax(aa_map, axis=-1)

    def logprobs(mask_core: jnp.ndarray | None) -> jnp.ndarray:
        if mask_core is None:
            mask_full = None
        else:
            mask_full = jnp.concatenate(
                [jnp.zeros((1,)), mask_core, jnp.zeros((1,))])[None]
        logits = esm2_forward(params, tokens, num_heads,
                              mask_positions=mask_full, remat=remat)
        logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)[0, 1:L + 1]
        return logp[:, aa_cols]                                      # [L, 20]

    if mode == "unmasked":
        return logprobs(None)

    if mode == "masked_full":
        eye = jnp.eye(L, dtype=jnp.float32)

        def one(mask_row):
            return (logprobs(mask_row) * mask_row[:, None]).sum(0)   # [20]

        return jax.lax.map(one, eye)

    raise ValueError(
        f"position_logprobs supports 'masked_full' and 'unmasked'; got {mode!r}. "
        "'masked_subset' scores only a random subset of positions and cannot "
        "produce a complete profile.")


def _resolve(af_model, model_name, weights_dir, dtype):
    """Load weights and return ``(params, num_heads)``, with a clear error if absent."""
    if model_name not in ESM2_CONFIGS:
        raise ValueError(
            f"unknown esm_model '{model_name}'; known: {sorted(ESM2_CONFIGS)}"
        )
    params = load_esm2_params(model_name, weights_dir=weights_dir, dtype=dtype)
    return params, ESM2_CONFIGS[model_name]["attention_heads"]


def _stage_params(af_model, tag: str, params: dict[str, Any]) -> dict[str, Any]:
    """Stage an ESM-2 parameter tree so it reaches the loss as a traced argument.

    All staged models live under the single ``_inputs["esm_params"]`` entry,
    keyed by ``tag``, and exactly one ``pre`` callback moves that entry out of
    ``inputs`` before AF2 runs. Sharing one entry matters: the loss and its
    companion weight-0 metric normally use the same checkpoint, so they also
    share one copy of the weights on the device instead of two.

    Returns the registry dict whose ``"traced"`` key the loss callbacks read.
    """
    if not hasattr(af_model, "_inputs"):
        raise RuntimeError(
            "add_esm_loss/add_esm_metric must be called after af_model.prep_inputs(), "
            "which is what creates af_model._inputs."
        )

    registry = getattr(af_model, "_esm_registry", None)
    if registry is None:
        registry = {"traced": None}
        af_model._esm_registry = registry
        af_model._inputs["esm_params"] = {}

        def _stash_esm_params(inputs):
            # Runs before runner.apply, i.e. before AF2 sees `inputs`. Safe to
            # mutate: jax.jit reconstructs the input pytree on every call, so
            # this touches only the current trace, never af_model._inputs.
            staged = inputs.pop("esm_params", None)
            if staged is not None:
                registry["traced"] = staged

        af_model._callbacks["model"]["pre"].append(_stash_esm_params)

    af_model._inputs["esm_params"][tag] = params
    return registry


def _register(
    af_model,
    weight: float,
    key_name: str,
    sign: float,
    model_name: str,
    weights_dir: str | None,
    dtype: str,
    mode: str,
    mask_fraction: float,
    seq_source: str,
    remat: bool,
):
    """Shared registration for the loss and the weight-0 metric.

    ``sign`` is ``-1`` for the loss (minimise ``-PLL``) and ``+1`` for the
    metric (log PLL as-is, higher = more natural).

    How the weights reach the JAX graph
    -----------------------------------
    The parameter tree is stashed in ``af_model._inputs`` so it arrives as a
    *traced argument* of the jitted model function. The alternative -- closing
    over the arrays -- would bake multiple gigabytes into the HLO as literal
    constants, which blows up compile time and memory. A ``pre`` callback then
    pops the entry back out before AF2 runs, so AlphaFold never sees a key it
    does not recognise. Popping is safe because ``jax.jit`` reconstructs the
    input pytree on every call, so the mutation is local to one trace and
    ``af_model._inputs`` itself is untouched.
    """
    params, num_heads = _resolve(af_model, model_name, weights_dir, dtype)
    binder_len = getattr(af_model, "_binder_len", None) or af_model._len
    aa_map = jnp.asarray(aa20_to_esm_matrix())

    # One staged copy per distinct checkpoint; the loss and its companion
    # metric normally share it.
    tag = f"{model_name}|{dtype}|{weights_dir or ''}"
    registry = _stage_params(af_model, tag, params)

    def _esm_fn(seq, key):
        staged = registry["traced"]
        if staged is None or tag not in staged:
            raise RuntimeError(
                "ESM-2 parameters were not staged for this trace. The 'pre' "
                "callback registered by add_esm_loss/add_esm_metric must run "
                "before the loss callback; did something clear "
                "af_model._callbacks['model']['pre'] or af_model._inputs?"
            )
        p = staged[tag]
        soft_aa = _binder_soft(seq, binder_len, seq_source)
        pll = soft_pll(
            p, soft_aa, num_heads,
            mode=mode, mask_fraction=mask_fraction, key=key,
            aa_map=aa_map, remat=remat,
        )
        return {key_name: sign * pll}

    af_model._callbacks["model"]["loss"].append(_esm_fn)
    af_model.opt["weights"][key_name] = weight


def add_esm_loss(
    af_model,
    weight: float = 0.0,
    model_name: str = "esm2_t33_650M_UR50D",
    weights_dir: str | None = None,
    dtype: str = "float32",
    mode: str = "masked_subset",
    mask_fraction: float = 0.15,
    seq_source: str = "soft",
    remat: bool = True,
    add_metric: bool = True,
):
    """Add the differentiable ESM-2 naturalness loss (``-PLL``) to a design model.

    Registers loss key ``"esm"`` weighted by ``weight``. With ``add_metric``
    the raw PLL is *also* logged under ``"esm_pll"`` at weight 0, so a run
    records naturalness on the same axis it is optimising -- which is what
    makes a weight sweep interpretable.

    Args mirror ``advanced_settings.esm_*``; see
    ``docs/esm2_naturalness_loss.md``. ``remat`` defaults to True because the
    model shares a GPU with AF2-multimer and activation memory, not parameter
    memory, is what usually runs out.
    """
    _register(af_model, weight, LOSS_KEY, -1.0, model_name, weights_dir, dtype,
              mode, mask_fraction, seq_source, remat)
    if add_metric:
        add_esm_metric(af_model, model_name=model_name, weights_dir=weights_dir,
                       dtype=dtype, mode=mode, mask_fraction=mask_fraction,
                       seq_source=seq_source, remat=remat)


def add_esm_metric(
    af_model,
    model_name: str = "esm2_t33_650M_UR50D",
    weights_dir: str | None = None,
    dtype: str = "float32",
    mode: str = "masked_subset",
    mask_fraction: float = 0.15,
    seq_source: str = "soft",
    remat: bool = True,
):
    """Track ESM-2 PLL as a weight-0 metric (does not contribute to the loss).

    The ``add_actifptm_metric`` pattern, and the recommended on-ramp: it
    answers "does naturalness track held-out quality on my target?" for the
    price of one extra forward pass and no risk of steering the optimiser.
    """
    _register(af_model, 0.0, METRIC_KEY, 1.0, model_name, weights_dir, dtype,
              mode, mask_fraction, seq_source, remat)
