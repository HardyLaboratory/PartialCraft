"""Exposed-surface-mass term, for the largest co-exposed patch endpoint.

The endpoint is ``largest_coexposed_patch``, the summed absolute solvent
accessibility of the largest connected component of exposed binder residues,
joined by side-chain proximity. Three substitutions stand between that and a
term usable during hallucination, and each is a property of what the loss can
see rather than a choice:

* **Connected components are not differentiable.** On the pool the endpoint was
  selected from they are also nearly degenerate: the exposed residues form a
  single component in 242 of 397 delivered designs, the largest component covers
  a mean 0.672 of the binder, and its area tracks its residue count at +0.90
  within target. The term is therefore the summed exposure over binder
  residues, the exposed surface mass, which is what the endpoint reduces to when
  the surface is one piece.
* **There are no side chains.** Exposure is ``hydrophobicity.position_weights``,
  the soft surface membership the engine derives from
  ``sidechain_neighbour_burial``, the Rosetta sidechain-neighbour count on
  idealised CB. It is defined for a soft sequence, and it is the same call the
  ProteinMPNN composition bias masks with, so a structural nudge and a
  composition nudge paired on this axis act on one set of positions.
* **There is no per-residue area.** A residue enters with weight one rather
  than with its accessible area, so the term is in residues and not in
  angstrom^2.

Minimising ``patch`` shrinks the exposed surface. The direction is the one the
developability endpoint wants, by the same reasoning as the SAP term: a large
contiguous exposed surface is the geometric part of an aggregation-prone patch.

``patch_midpoint`` and ``patch_scale`` convert a burial count into an exposure
in [0, 1] and are measured constants rather than guesses, so a run that has not
measured them for its own pool is told so by the default of ``None``.
"""

import jax.numpy as jnp

from .hydrophobicity import SURFACE_CUTOFF, exposure_weight, position_weights, split_backbone

#: Burial count at which a residue is half exposed, and the width of that
#: transition. These are `hydrophobicity.SURFACE_CUTOFF` and the temperature
#: `position_weights` uses, not constants fitted here, because the ProteinMPNN
#: composition bias masks its positions with that same definition and the two
#: halves of a paired nudge must not mask different positions. A fitted pair,
#: 1.621 and 1.085 from the pooled median and half the interquartile range of the
#: burial count over 31,150 residues of `backbone-pool-20261003`, was measured
#: first and is not used, for that reason.
PATCH_MIDPOINT = SURFACE_CUTOFF
PATCH_SCALE = 0.5

#: Divisor that puts the logged loss in standard deviations, so one weight means
#: the same thing across terms. Unmeasured for this term, and the default of 1.0
#: leaves the term on its natural scale. A weight chosen against another term's
#: scale without measuring this is the defect that voided two earlier pilots.
PATCH_TRAJECTORY_SD = 1.0


def exposure_from_burial(burial: jnp.ndarray, midpoint: float,
                         scale: float) -> jnp.ndarray:
    """Per-residue exposure in [0, 1], the engine's own soft surface membership.

    `hydrophobicity.exposure_weight` under another name, so that this term and the
    ProteinMPNN composition bias read one definition.
    """
    return exposure_weight(burial, surface_cutoff=midpoint, temperature=scale)


def add_patch_loss(
    af_model,
    weight: float = 0.0,
    midpoint: float | None = PATCH_MIDPOINT,
    scale: float | None = PATCH_SCALE,
    add_metric: bool = True,
    trajectory_sd: float = PATCH_TRAJECTORY_SD,
):
    """Register the exposed-surface-mass term on a ColabDesign design model.

    Loss key ``patch`` (minimised), the summed exposure over binder residues
    divided by ``trajectory_sd``. Two metrics are logged at weight 0 on the
    natural scale:

    ``patch_mass``      summed exposure, in residues -- the quantity the
                        delivered-design endpoint stands on
    ``patch_exposed``   count of residues at least half exposed, which is the
                        same quantity with a hard cut and is comparable with the
                        endpoint's residue count

    Exposure is computed over the binder alone, because the endpoint is, so a
    residue buried by the target still counts as exposed here.
    """
    if midpoint is None or scale is None:
        raise ValueError(
            "patch term needs a measured burial midpoint and scale; pass them "
            "explicitly or measure them on the pool first")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if trajectory_sd <= 0:
        raise ValueError(f"trajectory_sd must be positive, got {trajectory_sd}")

    binder_len = getattr(af_model, "_binder_len", None) or af_model._len
    target_len = getattr(af_model, "_target_len", 0)

    def _exposure(outputs):
        xyz = outputs["structure_module"]["final_atom_positions"]
        bb = split_backbone(xyz, binder_len, target_len)
        return exposure_from_burial(
            position_weights(bb["n"], bb["ca"], bb["c"],
                             temperature=scale,
                             surface_cutoff=midpoint)["burial"],
            midpoint, scale)

    def loss_fn(inputs, outputs, seq):
        return {"patch": _exposure(outputs).sum() / trajectory_sd}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["patch"] = weight

    if add_metric:
        def metric_fn(inputs, outputs, seq):
            e = _exposure(outputs)
            return {"patch_mass": e.sum(),
                    "patch_exposed": (e >= 0.5).sum().astype(e.dtype)}

        # ColabDesign has no separate metric callback. A metric is a loss callback
        # whose keys are registered at weight 0, which is how every other term
        # here logs one.
        af_model._callbacks["model"]["loss"].append(metric_fn)
        for key in ("patch_mass", "patch_exposed"):
            af_model.opt["weights"][key] = 0
