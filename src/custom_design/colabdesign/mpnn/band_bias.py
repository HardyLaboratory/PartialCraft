"""Running-aggregate band bias for ProteinMPNN — the binder's net charge.

Not vendored code. Like ``motif_bias.py`` this is a kernel the patched decode
loop in ``sample.py`` calls, and it lives beside that file because the two share
an array layout.

Why the band cannot be a static matrix
--------------------------------------
ProteinMPNN is an inverse-folding model: it predicts a sequence from backbone
coordinates and does not carry the incoming sequence forward. A band on a
whole-sequence property therefore cannot be read off the sequence the backbone
arrives with. Measured on the design pool, the incoming binder sits at -2.5 e
and ProteinMPNN decodes to -6.0 e, so a band read off the incoming sequence is
calibrated against the wrong starting point and any weight large enough to move
the design overshoots.

The quantity has to be read off the sequence being decoded, which the sampler
carries through its scan as ``x["S"]`` — a ``[L, 21]`` one-hot that is all zeros
at positions not yet visited. That is the same carry ``motif_bias.py`` reads.

The partial sequence
--------------------
Net charge is a whole-sequence property, but decoding is positional and in a
random order, so at step ``k`` only part of the sequence exists. The running sum
covers the decoded positions only, and this compares it against the band scaled
by the same fraction of the chain: with ``f`` the fraction of banded positions
already decoded, the target ``(low, high)`` is tested as ``(low * f, high * f)``.

What that choice implies:

* at ``f = 1`` the test is exactly the whole-sequence band, so the quantity the
  band names is the quantity that ends up constrained;
* the undecoded remainder is assumed to contribute its pro-rata share of the
  band. Nothing about any particular sequence enters, which is the property the
  incoming-sequence reading lacked;
* the push is zero at the first step and grows as a deviation accumulates, so a
  chain tracking a band edge is never pushed on and a chain running away from
  the band is pushed harder the further it goes;
* the correction is therefore weighted toward positions decoded late. Which
  positions those are is redrawn at random for every sampled sequence, so it is
  not a positional bias across a batch.

The alternative — extrapolating the partial sum to full length as ``sum / f``
and testing that against the unscaled band — gives the same sign but multiplies
one or two early residues up to a full-chain deviation, putting the largest push
on the first few steps.

Only an aggregate that is a **linear** function of composition can be tracked
this way, because only then is there a partial sum to track. Net charge is; the
isoelectric point is not, being a root of the titration curve.

Alphabet
--------
Every array here is indexed in **ProteinMPNN's** alphabet
(``ACDEFGHIKLMNPQRSTVWYX``), because the kernel runs inside the sampler after
ColabDesign's ``_aa_convert`` has translated its inputs. :func:`af_to_mpnn`
converts a ``[20]`` vector written in ColabDesign's order.
"""

from typing import Dict, Optional, Sequence

import numpy as np

try:  # pragma: no cover - jax is present wherever the sampler runs
    import jax.numpy as jnp
except ImportError:  # pragma: no cover
    jnp = np

from .motif_bias import AF_ALPHABET, MPNN_ALPHABET


def af_to_mpnn(vector, alphabet: str = MPNN_ALPHABET) -> np.ndarray:
    """A ``[20]`` vector in ColabDesign's residue order as ``[21]`` in ``alphabet``.

    The unknown column ``X`` is 0. This is the same permutation ColabDesign's
    ``_aa_convert`` applies to ``S`` and ``bias``.
    """
    padded = np.concatenate(
        [np.asarray(vector, dtype=np.float32).reshape(20), np.zeros(1, np.float32)])
    return padded[[AF_ALPHABET.index(a) for a in alphabet]]


def build_band_arrays(
    bands: Sequence[Dict], alphabet: str = MPNN_ALPHABET
) -> Optional[Dict[str, np.ndarray]]:
    """Pack a set of running bands into the arrays :func:`band_logit_bias` reads.

    Each entry of ``bands`` is a dict describing one band:

    ``member``      ``[L]`` 1 at the positions the aggregate is summed over
    ``mask``        ``[L]`` where the push is applied, already 0 at fixed positions
    ``value``       ``[20]`` per-residue contribution to the aggregate, ColabDesign order
    ``direction``   ``[20]`` residue-space direction the push moves along, ColabDesign order
    ``low``, ``high``   the band on the aggregate over the whole of ``member``
    ``scale``       aggregate units at which the push saturates
    ``weight``      strength in logit units

    ``B`` bands are stacked on a leading axis:

    ``member``    ``[B, L]`` float32
    ``mask``      ``[B, L]`` float32
    ``value``     ``[B, A]`` float32
    ``direction`` ``[B, A]`` float32
    ``low`` ``high`` ``scale`` ``weight``   ``[B]`` float32

    Every value is an array, so the dict passes through ``jax.jit`` as a pytree.

    Returns ``None`` when no band carries a non-zero weight, so the caller can
    leave the sampler on its stock code path.
    """
    bands = [b for b in bands if float(b["weight"])]
    if not bands:
        return None

    lengths = {int(np.asarray(b["member"]).shape[0]) for b in bands}
    if len(lengths) != 1:
        raise ValueError(f"bands disagree about the chain length: {sorted(lengths)}")
    for band in bands:
        if float(band["scale"]) <= 0.0:
            raise ValueError(f"band scale must be positive, got {band['scale']}")
        if float(band["low"]) > float(band["high"]):
            raise ValueError(
                f"band has an inverted target ({band['low']}, {band['high']})")
        if not np.asarray(band["member"]).any():
            raise ValueError("a band has no positions to measure over")

    def stack(key, cast=np.float32):
        return np.stack([np.asarray(b[key], dtype=cast) for b in bands])

    return {
        "member": stack("member"),
        "mask": stack("mask"),
        "value": np.stack([af_to_mpnn(b["value"], alphabet) for b in bands]),
        "direction": np.stack([af_to_mpnn(b["direction"], alphabet) for b in bands]),
        "low": np.array([b["low"] for b in bands], np.float32),
        "high": np.array([b["high"] for b in bands], np.float32),
        "scale": np.array([b["scale"] for b in bands], np.float32),
        "weight": np.array([b["weight"] for b in bands], np.float32),
    }


def running_aggregate(S, band):
    """``([B], [B])`` the partial aggregate and the decoded fraction, per band.

    Exposed so a test can assert that the sum the bias acts on is the sum over
    what has been decoded, not over what arrived.
    """
    member = jnp.asarray(band["member"])
    value = jnp.asarray(band["value"])
    decoded = S.sum(-1)                                        # [L], 0 or 1
    total = jnp.einsum("la,bl,ba->b", S, member, value)        # [B]
    fraction = (member * decoded[None, :]).sum(-1) / member.sum(-1)
    return total, fraction


def band_logit_bias(S, t, band):
    """Additive logit bias for the positions decoded at this step. ``[C, A]``.

    Args:
        S: ``[L, A]`` partially decoded one-hot carry. Rows for positions not
            yet decoded are all zero, so the running sum is over the decoded
            prefix and the count of those rows is the decoded fraction.
        t: ``[C]`` positions being decoded at this step (``C > 1`` only for
            tied/homooligomer decoding).
        band: arrays from :func:`build_band_arrays`.

    The value at ``(c, a)`` is minus the summed push of every band, taken along
    that band's residue-space direction and scaled by its mask at ``t[c]``. A
    positive push lowers the aggregate.
    """
    mask = jnp.asarray(band["mask"])
    direction = jnp.asarray(band["direction"])
    low = jnp.asarray(band["low"])
    high = jnp.asarray(band["high"])
    scale = jnp.asarray(band["scale"])
    weight = jnp.asarray(band["weight"])

    t = jnp.atleast_1d(jnp.asarray(t))
    total, fraction = running_aggregate(S, band)

    gap = total - jnp.clip(total, low * fraction, high * fraction)
    push = jnp.tanh(gap / scale)                               # [B], odd in gap
    return -jnp.einsum("b,bc,ba->ca", weight * push, mask[:, t], direction)
