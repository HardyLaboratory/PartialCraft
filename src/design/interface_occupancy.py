"""Interface interstitial-occupancy penalty for binder hallucination.

The term specified in §5.9 of ``planning/nudge_experiment_plans.md``. It is a
soft count of residue centres packed around each interface residue, penalised
one-sidedly where that count falls below a reference, and averaged over the
interface.

What it computes
----------------
Four steps, all from AlphaFold2's output backbone coordinates, so the term adds
no prediction call:

1. A virtual CB per residue of **both** chains from N, CA and C, using
   :func:`hydrophobicity.virtual_cb`.
2. Interface membership from :func:`hydrophobicity.interface_weight`. For
   binder residue *i*, ``w_i = 1 - prod_j (1 - sigmoid((8 - d_ij) / T))`` over
   target residues *j*: the soft probability that *i* contacts the target. The
   mirrored call over the target chain gives ``w_j``, so both sides of the
   interface are weighted.
3. Local occupancy ``n_k = sum_{l != k} sigmoid((d0 - d_kl) / tau)`` over every
   virtual CB in the complex, both chains, at ``d0`` = 8 A. A residue beside an
   interstitial void has fewer neighbours than one in a filled pocket.
4. A one-sided deficit ``softplus(n* - n_k)`` against the reference occupancy
   :data:`REFERENCE_OCCUPANCY`, and the interface-weighted mean of it,
   ``sum_k w_k * softplus(n* - n_k) / sum_k w_k``.

Every step is a sigmoid or a softplus of pairwise distances between predicted
coordinates, so the term is differentiable end to end.

Step 3 is deliberately not :func:`hydrophobicity.sidechain_neighbour_burial`.
That function is Rosetta's sidechain-neighbour count, which weights each
neighbour by the angle between the CA->CB ray and the direction to it, because
it reproduces a ``LayerSelector`` decision about one residue's own side chain.
§5.9 specifies an isotropic count of residue centres, which is what an
interstitial void between two chains is about: a neighbour filling space beside
a residue counts whichever way that residue's side chain happens to point. The
virtual CB, the interface weights and the 8 A cutoff are the shared ones.

Why the mean, and why one-sided
-------------------------------
The **mean** rather than the sum is what stops the term rewarding a larger
interface: adding interface residues adds to the numerator and the denominator
alike, so an interface that grows without filling its voids does not score
better. ``tests/test_interface_occupancy.py`` checks that directly.

The deficit is **one-sided**: ``softplus`` decays toward zero above ``n*`` and
grows linearly below it, so a residue is pushed only until it reaches the
reference and over-packing earns no further credit. The term therefore does not
push toward clashes.

Interface membership is taken under ``stop_gradient``, for the same reason
:func:`burial_losses.cavity_penalty` does it for core membership: the descent
direction is to raise the occupancy of interface residues, not to re-weight the
interface toward residues that already score well. This does not change the
value of the term, only which gradient it produces.

What it is named for
--------------------
The occupancy statistic it computes. It is not a packstat, and no claim made
from it is a packstat claim. Its measured agreement with BindCraft's
``PackStat`` column is in ``docs/interface_occupancy.md``; that column is
``InterfaceAnalyzerMover.get_interface_packstat()`` on the FastRelax-ed complex,
from ``score_interface`` in ``src/scoring/rosetta_scorer.py``, and it is a
different statistic from ``core.scoring.packstat.compute_packing_score`` on the
binder monomer, which the cavity penalty in :mod:`burial_losses` was measured
against. The two agree at Spearman +0.20 on 624 structures.
"""


import jax
import jax.numpy as jnp

from .hydrophobicity import (
    INTERFACE_CUTOFF,
    INTERFACE_TEMP,
    interface_weight,
    split_backbone,
    virtual_cb,
)

#: Radius, angstrom, of the soft CB-CB neighbour shell the occupancy counts.
#: Equal to :data:`hydrophobicity.INTERFACE_CUTOFF`, the cutoff the same file's
#: contact definition already uses.
OCCUPANCY_RADIUS = 8.0

#: Softness of that shell, angstrom.
OCCUPANCY_TEMP = 1.0

#: Occupancy a residue on the interface is expected to reach. Fixed at the
#: median ``n_k`` over the 28,799 interface residues of the 624-design phase-A
#: pool of ``packstat-predictability``, at the default radius and temperatures,
#: computed by ``tools/validate_interface_occupancy.py --dump-reference``.
#: "Interface residue" there is ``w_k >= 0.5``; the interface-weighted median
#: over the same pool is 11.61, so hard or soft membership moves the constant by
#: 0.005. Pool interquartile range 9.37 to 13.43.
REFERENCE_OCCUPANCY = 11.62

#: Softness of the one-sided deficit, in occupancy units. At 1.0 the deficit is
#: exactly ``softplus(n* - n_k)``.
DEFICIT_TEMP = 1.0

#: Added to a squared distance before the square root. The CB-CB distance
#: matrix has exact zeros on its diagonal, where ``d(sqrt)/dx`` is infinite and
#: the resulting NaN survives multiplication by a zero loss weight. Taking the
#: root of ``d2 + EPS`` makes the diagonal derivative 0 instead.
EPS = 1e-8


def soft_occupancy(
    cb: jnp.ndarray,
    radius: float = OCCUPANCY_RADIUS,
    temp: float = OCCUPANCY_TEMP,
) -> jnp.ndarray:
    """Soft neighbour count around each virtual CB. ``[L]``.

    ``n_k = sum_{l != k} sigmoid((radius - d_kl) / temp)`` over every CB given,
    which for this term is both chains of the complex.

    Args:
        cb: ``[L, 3]`` virtual CB coordinates.

    The distance is ``sqrt(d2 + EPS)`` rather than :func:`jnp.linalg.norm`.
    The two differ by under 1e-4 A at any real separation, and they differ
    completely on the diagonal, where the norm's gradient is NaN.
    """
    diff = cb[:, None, :] - cb[None, :, :]
    d = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + EPS)
    p = jax.nn.sigmoid((radius - d) / temp)
    return (p * (1.0 - jnp.eye(cb.shape[0], dtype=p.dtype))).sum(-1)


def complex_interface_weight(
    cb_binder: jnp.ndarray,
    cb_target: jnp.ndarray,
    cutoff: float = INTERFACE_CUTOFF,
    temp: float = INTERFACE_TEMP,
) -> jnp.ndarray:
    """Interface membership of every residue in the complex. ``[L_t + L_b]``.

    :func:`hydrophobicity.interface_weight` called once per chain, target block
    first, matching the order of :func:`concat_cb`.
    """
    return jnp.concatenate([
        interface_weight(cb_target, cb_binder, cutoff=cutoff, temp=temp),
        interface_weight(cb_binder, cb_target, cutoff=cutoff, temp=temp),
    ])


def concat_cb(cb_binder: jnp.ndarray, cb_target: jnp.ndarray) -> jnp.ndarray:
    """``[L_t + L_b, 3]`` virtual CBs of the complex, target block first."""
    return jnp.concatenate([cb_target, cb_binder])


def interface_occupancy_deficit(
    n: jnp.ndarray,
    ca: jnp.ndarray,
    c: jnp.ndarray,
    n_t: jnp.ndarray,
    ca_t: jnp.ndarray,
    c_t: jnp.ndarray,
    reference: float = REFERENCE_OCCUPANCY,
    radius: float = OCCUPANCY_RADIUS,
    occupancy_temp: float = OCCUPANCY_TEMP,
    deficit_temp: float = DEFICIT_TEMP,
    interface_cutoff: float = INTERFACE_CUTOFF,
    interface_temp: float = INTERFACE_TEMP,
    stop_interface_gradient: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The penalty, the mean interface occupancy, and the soft interface size.

    Args:
        n, ca, c: ``[L_b, 3]`` binder backbone.
        n_t, ca_t, c_t: ``[L_t, 3]`` target backbone.
        reference: ``n*``, the occupancy an interface residue is expected to
            reach. The deficit grows linearly below it and decays toward zero
            above it.
        stop_interface_gradient: hold the interface weights fixed in the
            backward pass. The value of the penalty is the same either way.

    Returns:
        ``(penalty, occupancy, size)``. ``penalty`` is the interface-weighted
        mean of ``softplus(n* - n_k)``; ``occupancy`` the interface-weighted
        mean of ``n_k`` itself, which §5.9's C2 check reads from the trajectory
        log; ``size`` the sum of the interface weights, so a run can tell an
        interface that filled its voids from one that changed size.
    """
    cb_b = virtual_cb(n, ca, c)
    cb_t = virtual_cb(n_t, ca_t, c_t)

    w = complex_interface_weight(cb_b, cb_t, interface_cutoff, interface_temp)
    if stop_interface_gradient:
        w = jax.lax.stop_gradient(w)

    occ = soft_occupancy(concat_cb(cb_b, cb_t), radius, occupancy_temp)
    deficit = deficit_temp * jax.nn.softplus((reference - occ) / deficit_temp)

    denom = w.sum() + 1e-8
    return (w * deficit).sum() / denom, (w * occ).sum() / denom, w.sum()


def add_interface_occupancy_loss(
    af_model,
    weight: float = 0.0,
    reference: float = REFERENCE_OCCUPANCY,
    radius: float = OCCUPANCY_RADIUS,
    occupancy_temp: float = OCCUPANCY_TEMP,
    deficit_temp: float = DEFICIT_TEMP,
    interface_cutoff: float = INTERFACE_CUTOFF,
    interface_temp: float = INTERFACE_TEMP,
    add_metric: bool = True,
):
    """Register the interface interstitial-occupancy penalty on a design model.

    Loss key ``interface_occupancy_deficit`` (minimised). Two metrics are
    logged at weight 0:

    ``interface_occupancy``  the interface-weighted mean soft neighbour count,
                             the term's own target, which §5.9's C2 check reads
    ``interface_size``       the sum of the interface weights, so a fall in the
                             penalty that came from a change of interface size
                             is visible rather than inferred

    Raises:
        ValueError: if the model has no target chain. The term is an interface
            quantity and is undefined on a monomer; falling back to zero would
            make the arm a non-treatment.
    """
    binder_len = getattr(af_model, "_binder_len", None) or af_model._len
    target_len = getattr(af_model, "_target_len", 0)
    if target_len <= 0:
        raise ValueError(
            "the interface occupancy term needs a target chain; the model was "
            "prepped with target_len=0, and on a monomer the interface weights "
            "are all zero and the loss identically zero.")

    def _parts(outputs):
        xyz = outputs["structure_module"]["final_atom_positions"]
        bb = split_backbone(xyz, binder_len, target_len)
        return interface_occupancy_deficit(
            bb["n"], bb["ca"], bb["c"], bb["n_t"], bb["ca_t"], bb["c_t"],
            reference=reference, radius=radius, occupancy_temp=occupancy_temp,
            deficit_temp=deficit_temp, interface_cutoff=interface_cutoff,
            interface_temp=interface_temp)

    def loss_fn(inputs, outputs):
        return {"interface_occupancy_deficit": _parts(outputs)[0]}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["interface_occupancy_deficit"] = weight

    if add_metric:
        def metric_fn(inputs, outputs):
            _penalty, occupancy, size = _parts(outputs)
            return {"interface_occupancy": occupancy, "interface_size": size}

        af_model._callbacks["model"]["loss"].append(metric_fn)
        for key in ("interface_occupancy", "interface_size"):
            af_model.opt["weights"][key] = 0


def add_interface_occupancy_metric(af_model, **kwargs):
    """Track the occupancy deficit at weight 0 without steering the design."""
    kwargs.pop("weight", None)
    kwargs.pop("add_metric", None)
    add_interface_occupancy_loss(af_model, weight=0.0, add_metric=True, **kwargs)
    af_model.opt["weights"]["interface_occupancy_deficit"] = 0


def interface_occupancy_from_backbone(
    binder_n,
    binder_ca,
    binder_c,
    target_n,
    target_ca,
    target_c,
    **kwargs,
) -> tuple[float, float, float]:
    """The three quantities from numpy backbone arrays, for the harness.

    ``tools/validate_interface_occupancy.py`` calls this rather than
    reimplementing the term, so the measured agreement is an agreement of the
    loss the trajectory runs.
    """
    penalty, occupancy, size = interface_occupancy_deficit(
        jnp.asarray(binder_n), jnp.asarray(binder_ca), jnp.asarray(binder_c),
        jnp.asarray(target_n), jnp.asarray(target_ca), jnp.asarray(target_c),
        **kwargs)
    return float(penalty), float(occupancy), float(size)
