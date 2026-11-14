"""Off-epitope contact fraction for binder hallucination.

BindCraft's ``i_con`` loss rewards contact with the hotspot set. It does not
penalise contact *elsewhere*: a binder that wraps around the target scores the
same as one that sits on the intended epitope, provided both touch the
hotspots. This term supplies the missing half.

    off_epitope = 1 - (binder-target contact falling on the epitope)
                      / (all binder-target contact)

The **epitope** is the hotspot set plus every target residue whose CA lies
within :data:`EPITOPE_SHELL` of a hotspot CA. ``strict_off_epitope`` uses the
hotspot residues alone.

Cost
----
None beyond the loss graph. The distogram is already computed for ``i_con``,
so this reads ``get_contact_map`` and needs no extra AlphaFold2 call.

Where it differs from the reference
-----------------------------------
The pre-registered endpoint (``off_epitope_fraction`` in
``experiments/nudge-screen/harness/metrics_lib.py``, vendored at
``tools/nudge_metrics_lib.py``) counts **heavy-atom pairs within 5 A** on the
delivered full-atom structure. This term sums **AlphaFold2 distogram contact
probability at 8 A** over residue pairs. Those are different statistics on
different units -- a residue-pair probability mass, not an atom-pair count --
and §5.7's C3 check measures how well they track each other rather than
assuming they agree.

Scale
-----
The loss is the fraction divided by :data:`TRAJECTORY_SD`, so it is expressed
in standard deviations of its own across-trajectory variation and one weight
means the same thing here as it does for the SAP and buried-unpaired-polars
terms. See :data:`TRAJECTORY_SD` for where the number comes from and
``docs/nudge_loss_terms.md`` for the measurement it protects against.

What is *not* allowed to differ is the epitope definition. The hotspot set and
the shell radius are the same numbers on both sides:
:func:`epitope_shell_mask` is the one implementation, it is written in plain
numpy/JAX so the validation harness calls the same function, and
:data:`EPITOPE_SHELL` is asserted equal to the reference's constant in
``tests/test_epitope_loss.py``.
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from colabdesign.af.loss import get_contact_map

from .hydrophobicity import ATOM_ORDER

#: CA-CA radius, angstrom, of the shell of target residues counted as epitope.
#: Equal to ``EPITOPE_SHELL`` in the reference metrics library.
EPITOPE_SHELL = 8.0

#: Distance, angstrom, at which the distogram contact map is read.
CONTACT_DISTANCE = 8.0

#: Across-trajectory standard deviation of ``off_epitope`` at the final
#: hallucination iteration, the constant the loss is divided by. Measured on the
#: 12 instrumented PD-L1 trajectories of the ``nudge-epitope-loss`` pilot; the
#: measurement is reproduced by ``tools/measure_term_scale.py``.
#:
#: This is *not* the pool standard deviation of the reference metric
#: ``off_epitope_fraction``, which is 0.128 on the 624-design nudge-screen pool.
#: The two are different quantities: one is the spread of the differentiable
#: term across hallucination trajectories, the other the spread of a heavy-atom
#: count across delivered designs.
TRAJECTORY_SD = 0.0552


def epitope_shell_mask(target_ca, hotspot_idx, shell: float = EPITOPE_SHELL):
    """``[L_t]`` in {0, 1}: target residues on the epitope.

    Args:
        target_ca: ``[L_t, 3]`` CA coordinates of the target chain.
        hotspot_idx: indices into ``target_ca`` of the hotspot residues.
        shell: CA-CA radius around a hotspot.

    A hotspot is always on the epitope, since its distance to itself is 0.
    Works on numpy or JAX arrays; the validation harness calls it with numpy so
    the loss and the metric cannot drift apart.
    """
    xp = jnp if isinstance(target_ca, jnp.ndarray) else np
    hs = xp.asarray(target_ca)[xp.asarray(hotspot_idx)]
    d = xp.linalg.norm(xp.asarray(target_ca)[:, None, :] - hs[None, :, :], axis=-1)
    return (d.min(axis=1) <= shell).astype(xp.float32)


def off_epitope_fraction(cmap: jnp.ndarray, binder_len: int, target_len: int,
                         epitope: jnp.ndarray) -> jnp.ndarray:
    """Scalar in [0, 1] from a full-complex contact map and an epitope mask.

    Args:
        cmap: ``[L, L]`` contact probability, target block first.
        epitope: ``[L_t]`` in [0, 1].
    """
    cross = cmap[-binder_len:, :target_len]                      # [L_b, L_t]
    total = cross.sum()
    on = (cross * epitope[None, :]).sum()
    return 1.0 - on / (total + 1e-8)


def add_off_epitope_loss(
    af_model,
    weight: float = 0.0,
    shell: float = EPITOPE_SHELL,
    contact_distance: float = CONTACT_DISTANCE,
    trajectory_sd: float = TRAJECTORY_SD,
    hotspot: Sequence[int] | None = None,
    add_metric: bool = True,
):
    """Register the off-epitope term on a ColabDesign design model.

    Loss key ``off_epitope`` (minimised), the fraction divided by
    ``trajectory_sd``, so the logged value is in standard deviations. Three
    further metrics are logged at weight 0:

    ``off_epitope_raw``     the fraction itself, on its natural 0-1 scale
    ``strict_off_epitope``  the hotspot residues alone, with no shell
    ``soft_contacts``       the denominator, total binder-target contact
                            probability. Driving the fraction down by removing
                            all contact would otherwise read as success.

    Args:
        trajectory_sd: the constant the loss is divided by. See
            :data:`TRAJECTORY_SD`.
        hotspot: indices of the hotspot residues **into the target chain**,
            0-based. Defaults to ``af_model.opt["hotspot"]``, which
            ColabDesign's ``prep_inputs(hotspot=...)`` fills from the target
            PDB numbering and which indexes the complex -- the target block is
            the prefix, so the two coincide.

    Raises:
        ValueError: if no hotspot set is available. The term is undefined
            without one, and silently falling back to "the whole target is the
            epitope" would make the loss identically zero and the arm a
            non-treatment.
    """
    binder_len = af_model._binder_len
    target_len = af_model._target_len

    if hotspot is None:
        hotspot = af_model.opt.get("hotspot")
    if hotspot is None or len(np.atleast_1d(np.asarray(hotspot))) == 0:
        raise ValueError(
            "the off-epitope term needs a hotspot set; pass hotspot=, or "
            "prep the model with prep_inputs(hotspot=...). Without one the "
            "epitope is undefined and the loss would be identically zero.")
    hotspot_idx = np.asarray(np.atleast_1d(hotspot), dtype=np.int32)
    if hotspot_idx.max() >= target_len:
        raise ValueError(
            f"hotspot index {int(hotspot_idx.max())} is outside the target "
            f"chain of length {target_len}")
    hotspot_idx = jnp.asarray(hotspot_idx)
    i_ca = ATOM_ORDER["CA"]
    if trajectory_sd <= 0:
        raise ValueError(f"trajectory_sd must be positive, got {trajectory_sd}")

    def _epitope(outputs):
        """``[L_t]`` epitope mask, from the predicted target CA coordinates.

        The target is held rigid during binder hallucination, so this is the
        template geometry. ``stop_gradient`` keeps it a set: the loss must move
        contacts onto the epitope, never move the epitope onto the contacts.
        """
        ca_t = outputs["structure_module"]["final_atom_positions"][:target_len, i_ca]
        return jax.lax.stop_gradient(epitope_shell_mask(ca_t, hotspot_idx, shell))

    def _strict(_outputs):
        return jnp.zeros(target_len, jnp.float32).at[hotspot_idx].set(1.0)

    def loss_fn(inputs, outputs):
        cmap = get_contact_map(outputs, dist=contact_distance)
        return {"off_epitope": off_epitope_fraction(
            cmap, binder_len, target_len, _epitope(outputs)) / trajectory_sd}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["off_epitope"] = weight

    if add_metric:
        def metric_fn(inputs, outputs):
            cmap = get_contact_map(outputs, dist=contact_distance)
            cross = cmap[-binder_len:, :target_len]
            return {"off_epitope_raw": off_epitope_fraction(
                        cmap, binder_len, target_len, _epitope(outputs)),
                    "strict_off_epitope": off_epitope_fraction(
                        cmap, binder_len, target_len, _strict(outputs)),
                    "soft_contacts": cross.sum()}

        af_model._callbacks["model"]["loss"].append(metric_fn)
        for k in ("off_epitope_raw", "strict_off_epitope", "soft_contacts"):
            af_model.opt["weights"][k] = 0


def add_off_epitope_metric(af_model, **kwargs):
    """Track the off-epitope fraction at weight 0 without steering the design."""
    kwargs.pop("weight", None)
    kwargs.pop("add_metric", None)
    add_off_epitope_loss(af_model, weight=0.0, add_metric=True, **kwargs)
    af_model.opt["weights"]["off_epitope"] = 0
