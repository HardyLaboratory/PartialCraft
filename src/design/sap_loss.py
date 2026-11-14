"""Differentiable spatial aggregation propensity (SAP) for binder hallucination.

Chennamsetty et al. (2009) define SAP at residue ``i`` as the sum, over every
residue whose side chain comes within 5 A of residue ``i``'s side chain, of

    relative side-chain SASA  x  (hydrophobicity - hydrophobicity of glycine)

on the Black & Mould (1991) scale. The design endpoint is ``sap_max``, the
largest per-residue value, because aggregation is driven by a **patch** rather
than by a whole-chain fraction.

What this module computes, and where it differs from the reference
------------------------------------------------------------------
The reference implementation is
``experiments/nudge-screen/harness/metrics_lib.py`` (vendored at
``tools/nudge_metrics_lib.py``): Shrake-Rupley per-atom SASA on the isolated
binder chain, side-chain heavy atoms, a hard 5 A minimum-distance
neighbourhood. None of that is available inside the hallucination loss: the
sequence is a distribution, so there are no side-chain atoms to measure, and a
hard neighbourhood has no gradient. Three substitutions are made, and they are
what makes this a **surrogate for** rather than **an implementation of** the
reference statistic:

* **Relative side-chain SASA becomes a graded exposure**, the same sigmoid of
  the Rosetta sidechain-neighbour count that :func:`hydrophobicity.exposure_weight`
  already provides. It is called with a higher midpoint and a wider scale than
  the surface/core test, so it varies smoothly across the whole burial range
  instead of saturating; those two numbers are the only fitted constants here.
* **The neighbourhood becomes a soft CB-CB shell.** Side-chain atoms are
  replaced by the idealised CB (:func:`hydrophobicity.virtual_cb`), so the
  radius is larger than the reference's 5 A side-chain-atom criterion.
* **The per-residue maximum becomes a soft maximum**, a softmax-weighted mean,
  so the gradient reaches every residue in the worst patch rather than one.

The hydrophobicity scale itself is *not* substituted: it is the same Black &
Mould table, centred on glycine, shared from
:func:`hydrophobicity.black_mould_vector`.

Measured agreement
------------------
100 real design complexes, ``tools/validate_nudge_terms.py``, against the
pre-registered reference: Spearman **+0.74** on the per-residue SAP vector
(median within-design), **+0.69** on ``sap_total``, **+0.40** on ``sap_max``.
§5.6's C3 check asks for 0.95 on ``sap_max``; the term does not reach it, and
the gap is reported rather than papered over. The reason it is worst on the
maximum is that ``sap_max`` depends on relative side-chain SASA of a *single*
residue, which is exactly the quantity a backbone-only exposure proxy
estimates least well; the summed and per-residue forms average that error out.
Note also that the reference's own ``sap_max`` agrees with PyRosetta's SAP
maximum at only +0.28 on the same designs, so "SAP max" is not one statistic.

Scale
-----
The loss is the soft maximum divided by :data:`TRAJECTORY_SD`, so it is
expressed in standard deviations of its own across-trajectory variation and one
weight means the same thing here as it does for the off-epitope and
buried-unpaired-polars terms.

Interface masking
-----------------
``exclude_interface`` (default True) drops interface residues from the
quantity being minimised, using the shared soft cross-chain contact weight.
This is the correction the surface-hydrophobicity pilot turned on: an unmasked
hydrophobicity term stripped 12.8 points of interface hydrophobicity, and SAP
would do the same, because the binding face is legitimately hydrophobic and
legitimately exposed in the monomer.

The consequence is stated plainly rather than hidden: the delivered-design
endpoint is ``sap_max`` over the **whole** binder, so if the worst patch sits
on the binding face the masked term cannot move it. Both quantities are logged
at weight 0 every step -- ``sap_max`` over all residues and ``sap_max_ni``
over non-interface residues -- so an arm can see which one moved.
"""


import jax
import jax.numpy as jnp

from .hydrophobicity import (
    INTERFACE_CUTOFF,
    binder_soft_seq,
    black_mould_vector,
    exposure_weight,
    interface_weight,
    sidechain_neighbour_burial,
    split_backbone,
    virtual_cb,
)

#: Soft CB-CB neighbourhood radius, angstrom, and its softness. Larger than
#: the reference's 5 A side-chain-atom criterion because CB stands in for the
#: whole side chain. Chosen by the grid search in
#: ``tools/validate_nudge_terms.py``.
SAP_RADIUS = 6.0
SAP_TEMP = 1.5

#: Burial count at which the graded exposure is 0.5, and its width. These map
#: the Rosetta sidechain-neighbour count onto the [0, 1] range that relative
#: SASA occupies in the reference, and are the only fitted constants in the
#: term.
EXPOSURE_MIDPOINT = 3.5
EXPOSURE_SCALE = 0.75

#: Temperature of the soft maximum over per-residue SAP. Lower is closer to a
#: hard max and a sparser gradient.
SOFTMAX_TEMP = 0.15

#: Across-trajectory standard deviation of ``sap`` at the final hallucination
#: iteration, the constant the loss is divided by. Measured on the 12
#: instrumented PD-L1 trajectories of the ``nudge-sap-loss`` pilot; the
#: measurement is reproduced by ``tools/measure_term_scale.py``.
#:
#: This is *not* the pool standard deviation of the reference metric
#: ``sap_max``, which is 0.125 on the 624-design nudge-screen pool.
TRAJECTORY_SD = 0.2935


def graded_exposure(burial: jnp.ndarray,
                    midpoint: float = EXPOSURE_MIDPOINT,
                    scale: float = EXPOSURE_SCALE) -> jnp.ndarray:
    """Relative-side-chain-SASA stand-in from a burial count. ``[L]`` in [0, 1].

    :func:`hydrophobicity.exposure_weight` with SAP's midpoint and width. The
    surface/core test uses the same function at ``surface_cutoff`` 2.0 and a
    narrow temperature, which saturates: for SAP the whole range matters, not
    just whether a residue crosses the surface line.
    """
    return exposure_weight(burial, surface_cutoff=midpoint, temperature=scale)


def per_residue_sap(
    soft_seq: jnp.ndarray,
    n: jnp.ndarray,
    ca: jnp.ndarray,
    c: jnp.ndarray,
    radius: float = SAP_RADIUS,
    neighbour_temp: float = SAP_TEMP,
    exposure_midpoint: float = EXPOSURE_MIDPOINT,
    exposure_scale: float = EXPOSURE_SCALE,
    hydrophobicity: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Per-residue SAP over the binder chain. ``[L]``.

    Args:
        soft_seq: ``[L, 20]`` distribution in ColabDesign's amino-acid order.
        n, ca, c: ``[L, 3]`` backbone of the **binder chain alone**. The
            reference computes SASA on the isolated binder, so the target must
            not be included or every interface residue would read as buried.
        hydrophobicity: ``[20]`` glycine-centred Black & Mould scale; built on
            demand.

    Negative values are meaningful: a solvent-exposed polar residue lowers the
    SAP of its neighbourhood, exactly as in the reference.
    """
    if hydrophobicity is None:
        hydrophobicity = jnp.asarray(black_mould_vector())

    burial = sidechain_neighbour_burial(n, ca, c)
    exposure = graded_exposure(burial, exposure_midpoint, exposure_scale)
    h = soft_seq @ hydrophobicity                                    # [L]
    contrib = exposure * h                                           # [L]

    cb = virtual_cb(n, ca, c)
    # the epsilon is load-bearing, not cosmetic: the diagonal of this matrix is
    # an exact zero, where the gradient of ``linalg.norm`` is NaN, and the
    # ``1 - eye`` factor below would then multiply NaN by 0
    delta = cb[:, None, :] - cb[None, :, :]
    d = jnp.sqrt(jnp.square(delta).sum(-1) + 1e-6)
    w = jax.nn.sigmoid((radius - d) / neighbour_temp)
    # the reference includes residue i in its own neighbourhood, with weight 1
    L = ca.shape[0]
    w = w * (1.0 - jnp.eye(L)) + jnp.eye(L)
    return w @ contrib


def soft_max(x: jnp.ndarray, temperature: float = SOFTMAX_TEMP,
             mask: jnp.ndarray | None = None) -> jnp.ndarray:
    """Softmax-weighted mean of ``x`` over the positions ``mask`` keeps.

    Approaches ``max(x)`` over those positions as T -> 0, and is bounded above
    by it at any temperature: the result is a convex combination of the values
    the weights are supported on.

    ``mask`` in [0, 1] weights the softmax multiplicatively. It used to subtract
    ``1e6 * (1 - mask)`` from ``x`` instead, which is only an exclusion when the
    mask is an indicator. The masks passed here are not: ``interface_weight``
    is continuous, so ``1e6 * iface`` varied by orders of magnitude across
    residues while per-residue SAP is O(1), and the softmax ranked residues by
    distance from the target rather than by SAP. With a binder 15 A off the
    target -- no residue in contact at the 8 A cutoff, ``iface.max() = 2.5e-3``
    -- a worst patch of 3.0 was reported, and gradiented, as the 0.2 of the
    residue furthest away. ``sap_iface`` had the mirror of it: masking by
    ``iface``, which never reaches 1.0, returned the SAP of the most buried
    interface residue rather than the largest.

    A ``logsumexp`` would be the other candidate and is the wrong one here: it
    exceeds ``max(x)`` by ``T log L``, which at the temperature a useful
    gradient needs is several times larger than the spread of per-residue SAP,
    so the logged value would track binder length rather than the worst patch.
    """
    if mask is None:
        return (jax.nn.softmax(x / temperature) * x).sum()

    # Thresholded at the half-way point, then excluded exactly, rather than
    # subtracted as a multiple of the mask. The masks passed here come from
    # ``interface_weight``, a sigmoid in the CB-CB distance, so 0.5 is precisely
    # its cutoff: "kept" means the same thing here as ``interface_cutoff`` means
    # everywhere else, instead of a weight that happens to be large.
    #
    # Subtracting ``1e6 * (1 - mask)`` ranked residues by the mask instead. Per
    # residue SAP is O(1) and that penalty spans six orders of magnitude over a
    # continuous mask, so the softmax followed the mask and ignored x: a binder
    # 15 A off the target, with nothing in contact at the 8 A cutoff and a worst
    # patch of 3.0, reported and gradiented the 0.2 of the residue furthest away.
    kept = mask > 0.5
    z = jnp.where(kept, x / temperature, -jnp.inf)
    # softmax over all -inf is NaN, and a NaN survives multiplication by a zero
    # loss weight and poisons the whole gradient. Nothing kept scores 0 instead.
    any_kept = kept.any()
    z = jnp.where(any_kept, z, jnp.zeros_like(z))
    return jnp.where(any_kept, (jax.nn.softmax(z) * x).sum(), 0.0)


def add_sap_loss(
    af_model,
    weight: float = 0.0,
    radius: float = SAP_RADIUS,
    neighbour_temp: float = SAP_TEMP,
    exposure_midpoint: float = EXPOSURE_MIDPOINT,
    exposure_scale: float = EXPOSURE_SCALE,
    softmax_temp: float = SOFTMAX_TEMP,
    exclude_interface: bool = True,
    interface_cutoff: float = INTERFACE_CUTOFF,
    interface_temperature: float = 0.5,
    seq_source: str = "soft",
    add_metric: bool = True,
    trajectory_sd: float = TRAJECTORY_SD,
):
    """Register the SAP term on a ColabDesign design model.

    Loss key ``sap`` (minimised), the soft maximum of per-residue SAP over the
    residues the mask leaves in, divided by ``trajectory_sd`` so the logged
    value is in standard deviations. Four metrics are logged at weight 0, all
    on the natural scale:

    ``sap_max``     soft maximum over every binder residue -- the quantity the
                    delivered-design endpoint is measured on
    ``sap_max_ni``  soft maximum over non-interface residues only
    ``sap_total``   sum of the positive per-residue values
    ``sap_iface``   soft maximum over interface residues only, so a run can see
                    whether the term is displacing the patch onto the binding
                    face rather than removing it
    """
    binder_len = getattr(af_model, "_binder_len", None) or af_model._len
    target_len = getattr(af_model, "_target_len", 0)
    hyd = jnp.asarray(black_mould_vector())
    if trajectory_sd <= 0:
        raise ValueError(f"trajectory_sd must be positive, got {trajectory_sd}")

    def _parts(outputs, seq):
        xyz = outputs["structure_module"]["final_atom_positions"]
        bb = split_backbone(xyz, binder_len, target_len)
        s = binder_soft_seq(seq, binder_len, seq_source)
        sap = per_residue_sap(s, bb["n"], bb["ca"], bb["c"], radius,
                              neighbour_temp, exposure_midpoint,
                              exposure_scale, hyd)
        if target_len > 0:
            # stop_gradient for the reason burial_losses, interface_occupancy and
            # epitope_loss all give: the loss has to move the property, not the set
            # it is measured over. Without it the cheapest descent direction is to
            # slide the worst patch towards the target until it counts as interface
            # and stops being scored, which lowers the number without lowering the
            # aggregation propensity it stands for.
            iface = jax.lax.stop_gradient(interface_weight(
                virtual_cb(bb["n"], bb["ca"], bb["c"]),
                virtual_cb(bb["n_t"], bb["ca_t"], bb["c_t"]),
                cutoff=interface_cutoff))
        else:
            iface = jnp.zeros_like(sap)
        return sap, iface

    def loss_fn(inputs, outputs, seq):
        sap, iface = _parts(outputs, seq)
        mask = (1.0 - iface) if exclude_interface else None
        return {"sap": soft_max(sap, softmax_temp, mask) / trajectory_sd}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["sap"] = weight

    if add_metric:
        def metric_fn(inputs, outputs, seq):
            sap, iface = _parts(outputs, seq)
            return {"sap_max": soft_max(sap, softmax_temp),
                    "sap_max_ni": soft_max(sap, softmax_temp, 1.0 - iface),
                    "sap_total": jax.nn.relu(sap).sum(),
                    "sap_iface": soft_max(sap, softmax_temp, iface)}

        af_model._callbacks["model"]["loss"].append(metric_fn)
        for k in ("sap_max", "sap_max_ni", "sap_total", "sap_iface"):
            af_model.opt["weights"][k] = 0


def add_sap_metric(af_model, **kwargs):
    """Track SAP at weight 0 without steering the design."""
    kwargs.pop("weight", None)
    kwargs.pop("add_metric", None)
    add_sap_loss(af_model, weight=0.0, add_metric=True, **kwargs)
    af_model.opt["weights"].pop("sap", None)
    callbacks = af_model._callbacks["model"]["loss"]
    # search backwards: the callback just registered is the last match, and
    # other terms register callbacks with the same name
    for i in range(len(callbacks) - 1, -1, -1):
        if getattr(callbacks[i], "__name__", "") == "loss_fn":
            callbacks.pop(i)
            break
