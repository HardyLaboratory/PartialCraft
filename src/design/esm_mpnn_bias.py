"""ESM-2 naturalness as a per-position ProteinMPNN bias.

Why this is awkward, and what was chosen
----------------------------------------
ESM-2 scores a **whole sequence**. ProteinMPNN's bias input is a **per-position
``[L, 20]`` matrix** added to the decoder logits. Turning the first into the
second needs one of two things, and they cost very differently.

**A context-aware form**, reading the partially decoded sequence out of the
decode-loop carry, the way ``motif_bias.py`` does. It is the right object: at
every decode step it would ask ESM-2 what belongs at this position given what
ProteinMPNN has placed so far. It is also unaffordable. ProteinMPNN decodes one
position per step in a random order, so the bias would need one ESM-2-650M
forward pass per position per sampled sequence, inside a ``hk.scan``, on the
same device as the sampler. BindCraft draws ``num_seqs`` sequences per
trajectory: at L = 80 and 20 sequences that is 1600 forward passes of a 650M
transformer per trajectory, against 1 for the whole MPNN sample. It would also
have to be rematerialised inside the scan, which the sampler is not built for.

**A precomputed per-position preference**, which is what this module
implements. Before sampling, ESM-2 is run once over the **trajectory's own
sequence** -- the sequence AlphaFold2 hallucinated on the backbone MPNN is
about to redesign -- in masked-marginal mode: position ``i`` is masked, the
model predicts it from the rest, and the resulting ``log p(a | context)``
becomes column ``a`` of row ``i``. That is ``L`` forward passes once per
trajectory, not per sampled sequence, and it is the same estimator the
retrospective PLL harness uses.

The profile comes from :func:`esm_loss.position_logprobs`, which is the
verified JAX port's own scoring path factored out; the loss and the bias
therefore cannot disagree about what ESM-2 said.

What the precomputed form does not capture
------------------------------------------
Stated plainly, because §5.5's null is a likely outcome and it should be
readable:

* **The conditioning context is wrong by construction.** The profile is
  conditioned on the hallucinated sequence. ProteinMPNN changes a median 63.4%
  of residues, so by the end of decoding most of the context the profile
  assumed is gone. The bias is a *marginal* preference held fixed while the
  sequence moves out from under it.
* **No epistasis.** A masked-marginal profile is 20 independent numbers per
  position. It cannot express "R here only if D is there", which is most of
  what a language model knows about a fold.
* **No motifs, and no length- or terminus-dependent effects** beyond what the
  single conditioning pass happened to see.
* **It is not iterated.** Recomputing the profile on the sampled sequence and
  resampling would close some of the gap; it is not done here, and no claim is
  made about what it would buy.

Consequently a positive result means the bias raised PLL, and a null means the
*marginal, fixed-context* form of ESM-2 preference did not move it. Neither
licenses a statement about naturalness terms in general.
"""

import os

import numpy as np

from .mpnn_bias import BiasAxis

#: Floor on the centred log-probability, in logit units. ESM-2 assigns some
#: residues log-probabilities near -20; scaled by a weight of a few, that would
#: outvote every other axis and start to compete with ``omit_AAs`` at -1e6.
#: Clipping keeps the axis a nudge.
LOGP_FLOOR = -8.0

#: Modes :func:`esm_loss.position_logprobs` accepts for a complete profile.
PROFILE_MODES = ("masked_full", "unmasked")

_PROFILE_CACHE: dict[str, object] = {}


def _restypes():
    from .hydrophobicity import RESTYPES
    return RESTYPES


def onehot(seq: str) -> np.ndarray:
    """``[L, 20]`` one-hot in ColabDesign's amino-acid order."""
    idx = {a: i for i, a in enumerate(_restypes())}
    out = np.zeros((len(seq), 20), dtype=np.float32)
    for i, aa in enumerate(seq):
        if aa not in idx:
            raise ValueError(f"{aa!r} at position {i} is not one of the 20 amino acids")
        out[i, idx[aa]] = 1.0
    return out


def centre(logp: np.ndarray, floor: float = LOGP_FLOOR) -> np.ndarray:
    """Per-position mean-centred, floored log-probabilities. ``[L, 20]``.

    Centring is cosmetic to the sampler -- a per-position constant cancels in
    the softmax -- and not cosmetic to a reader of the matrix or to the
    ``describe`` line, so it is done before the floor rather than after.
    """
    x = np.asarray(logp, dtype=np.float32)
    return np.maximum(x - x.mean(axis=-1, keepdims=True), floor)


def esm_profile(
    sequence: str,
    model_name: str = "esm2_t33_650M_UR50D",
    weights_dir: str | None = None,
    dtype: str = "float32",
    mode: str = "masked_full",
    floor: float = LOGP_FLOOR,
    remat: bool = True,
) -> np.ndarray:
    """``[L, 20]`` centred ESM-2 log-probability profile for one sequence.

    ``L`` forward passes in ``masked_full`` mode, one in ``unmasked``. Called
    once per trajectory, before ProteinMPNN samples.
    """
    if mode not in PROFILE_MODES:
        raise ValueError(f"mpnn_bias_esm_mode must be one of {PROFILE_MODES}, got {mode!r}")

    import jax.numpy as jnp

    from .esm2_jax import ESM2_CONFIGS
    from .esm2_weights import load_esm2_params
    from .esm_loss import position_logprobs

    if model_name not in ESM2_CONFIGS:
        raise ValueError(f"unknown esm model {model_name!r}; known: {sorted(ESM2_CONFIGS)}")

    tag = f"{model_name}|{dtype}|{weights_dir or ''}"
    params = _PROFILE_CACHE.get(tag)
    if params is None:
        params = load_esm2_params(model_name, weights_dir=weights_dir, dtype=dtype)
        _PROFILE_CACHE[tag] = params

    logp = position_logprobs(
        params, jnp.asarray(onehot(sequence)),
        ESM2_CONFIGS[model_name]["attention_heads"],
        mode=mode, remat=remat)
    return centre(np.asarray(logp), floor)


def esm_axis_from_settings(get, sequence: str | None) -> BiasAxis:
    """The ESM-2 profile axis, inert at weight 0.

    ``sequence`` is the binder sequence the backbone arrives with -- the
    trajectory sequence. Passing ``None`` returns an axis at weight 0, so a
    caller that has no sequence yet still gets a well-formed axis list.

    Default mask is ``all``. The other axes default to a non-interface mask
    because their properties are wanted at the interface and unwanted
    elsewhere; naturalness has no such asymmetry, the endpoint is PLL over the
    whole binder, and masking a third of the positions would cap the effect for
    no stated reason. ``mpnn_bias_mask_esm`` changes it.
    """
    weight = float(get("mpnn_bias_weight_esm", 0.0))
    mask = str(get("mpnn_bias_mask_esm", "all"))
    if not weight or sequence is None:
        return BiasAxis(mode="profile", weight=0.0, mask=mask, label="esm")

    profile = esm_profile(
        sequence,
        model_name=str(get("mpnn_bias_esm_model", "esm2_t33_650M_UR50D")),
        weights_dir=get("mpnn_bias_esm_weights_dir", None)
                    or os.environ.get("BINDCRAFT_ESM2_DIR"),
        dtype=str(get("mpnn_bias_esm_dtype", "float32")),
        mode=str(get("mpnn_bias_esm_mode", "masked_full")),
        floor=float(get("mpnn_bias_esm_floor", LOGP_FLOOR)),
    )
    return BiasAxis(mode="profile", weight=weight, mask=mask,
                    profile=profile, label="esm")
