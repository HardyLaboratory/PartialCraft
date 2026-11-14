"""Two binder-monomer core terms: buried unpaired polars, and a cavity penalty.

Both act on the binder chain alone and both are built from the same soft
sidechain-neighbour density that :mod:`hydrophobicity` already provides, so
neither introduces a second definition of burial.

Buried unpaired polar atoms
---------------------------
The reference endpoint (``buried_unsat_polars`` in
``experiments/nudge-screen/harness/metrics_lib.py``, vendored at
``tools/nudge_metrics_lib.py``) counts heavy N/O atoms of the isolated binder
whose per-atom SASA is at most 5% of their isolated sphere and which have no
N/O/S atom of another residue within 3.5 A.

This term counts the same event over a **coarser atom set** and a **softer
geometry**, so it is a surrogate and the name says so.

* Backbone N and O are exact -- AlphaFold2 places them and they do not depend
  on which residue the optimiser eventually picks.
* A residue's side-chain polar atoms are collapsed into a single pseudo-atom
  on the CA->CB ray at :data:`SIDECHAIN_POLAR_OFFSET`, weighted by the expected
  number of side-chain N/O atoms from
  :func:`hydrophobicity.sidechain_polar_vector`. It is both a candidate and a
  partner, which is what keeps a sequence gradient in the term.
* Burial is the sidechain-neighbour count, not per-atom SASA.
* Proline's backbone N carries no hydrogen and cannot donate, so it is
  down-weighted as a candidate by the soft probability of proline.

Measured agreement, 100 real design complexes
(``tools/validate_nudge_terms.py``): Spearman +0.36 against the pre-registered
numpy reference and +0.48 against PyRosetta's ``BuriedUnsatHbonds`` on the
relaxed monomer. §5.8 pre-registers a rename below 0.8, so the term is named
for the geometric count and no claim is made about either reference. For scale:
the pre-registered reference itself agrees with PyRosetta at only +0.28 on the
same 100 designs.

The loss is the count divided by binder length and then by
:data:`BURIED_UNSAT_TRAJECTORY_SD`. Length division makes one weight mean the
same thing across the 60-100 length band; division by the standard deviation
makes one weight mean the same thing across terms.

Cavity penalty
--------------
This term is the mean shortfall of core residues below a target
sidechain-neighbour density, the "soft neighbour density" surrogate §5.9 names.
It has never been a packing-score objective.

Two different packing scores are in play and they are not interchangeable:

* ``core.scoring.packstat.compute_packing_score(pose, oversample)`` on the
  unrelaxed binder monomer, which ``tools/nudge_term_reference.py`` records;
* BindCraft's ``PackStat`` column, which is
  ``InterfaceAnalyzerMover.get_interface_packstat()`` — the *interface* packstat
  of the FastRelax-ed complex, from ``score_interface`` in
  ``src/scoring/rosetta_scorer.py``.

The two agree at Spearman +0.20 on 624 structures. See
``docs/nudge_loss_terms.md``.

**Measured agreement with ``compute_packing_score`` on the binder monomer is
+0.01** (100 real design complexes, and |rho| stays under 0.03 across every core
cutoff and target density tried). Nor does any other backbone summary predict
it: mean burial -0.02, max burial +0.00, sd of burial -0.03, core fraction
-0.03, radius of gyration -0.11, binder length -0.12. It is a side-chain packing
statistic and the backbone appears to carry no information about it on this
pool. Agreement with BindCraft's ``PackStat`` column was never measured, and at
+0.20 between the two references the number above does not stand in for it.

Two details make it a *void* penalty rather than a *compaction* penalty:

* the shortfall is one-sided, so a residue already at the target density
  contributes nothing and there is no pressure to keep collapsing the fold
  against ``rg``;
* core membership is taken under ``stop_gradient``. It is derived from the
  same density, so without that the cheapest descent direction would be to
  stop counting the offending residues as core rather than to fill the void.
"""

import jax
import jax.numpy as jnp

from .hydrophobicity import (
    CORE_CUTOFF,
    binder_soft_seq,
    exposure_weight,
    proline_vector,
    sidechain_neighbour_burial,
    sidechain_polar_vector,
    split_backbone,
    virtual_cb,
)

# --- buried unpaired polars -------------------------------------------------

#: Polar-polar partner distance, angstrom. The reference's ``HBOND_DIST``.
HBOND_DIST = 3.5
HBOND_TEMP = 0.4

#: Sidechain-neighbour count above which an atom counts as buried, and width.
ATOM_BURIAL_CUTOFF = 4.0
ATOM_BURIAL_TEMP = 1.0

#: Distance, angstrom, of the side-chain polar pseudo-atom from CA along the
#: CA->CB ray. Roughly where a serine OG or an asparagine OD1 sits.
SIDECHAIN_POLAR_OFFSET = 2.6

#: Partner count above which a polar atom counts as satisfied, and width.
SATISFIED_CUTOFF = 0.5
SATISFIED_TEMP = 0.25

#: Across-trajectory standard deviation of ``buried_unsat`` at the final
#: hallucination iteration, the constant the loss is divided by. Measured on the
#: 12 instrumented PD-L1 trajectories of the ``nudge-buried-polars-loss`` pilot,
#: on the length-divided quantity the loss returns; the measurement is
#: reproduced by ``tools/measure_term_scale.py``.
#:
#: This is *not* the pool standard deviation of the reference metric
#: ``buried_unsat_polars``, which is 1.64 atoms on the 624-design nudge-screen
#: pool. The two are different quantities: one is the spread of the
#: differentiable per-residue term across hallucination trajectories, the other
#: the spread of an atom count across delivered designs.
BURIED_UNSAT_TRAJECTORY_SD = 0.00484


def sidechain_polar_site(n, ca, c, offset: float = SIDECHAIN_POLAR_OFFSET):
    """``[L, 3]`` pseudo-atom standing in for a residue's side-chain polars."""
    cb = virtual_cb(n, ca, c)
    u = cb - ca
    u = u / (jnp.linalg.norm(u, axis=-1, keepdims=True) + 1e-8)
    return ca + offset * u


def buried_unpaired_polars(
    soft_seq: jnp.ndarray,
    n: jnp.ndarray,
    ca: jnp.ndarray,
    c: jnp.ndarray,
    o: jnp.ndarray,
    hbond_dist: float = HBOND_DIST,
    hbond_temp: float = HBOND_TEMP,
    burial_cutoff: float = ATOM_BURIAL_CUTOFF,
    burial_temp: float = ATOM_BURIAL_TEMP,
    satisfied_cutoff: float = SATISFIED_CUTOFF,
    satisfied_temp: float = SATISFIED_TEMP,
    sidechain_offset: float = SIDECHAIN_POLAR_OFFSET,
    include_sidechain_partners: bool = True,
    include_sidechain_candidates: bool = True,
) -> jnp.ndarray:
    """Soft count of buried unpaired polar atoms on the binder. Scalar, >= 0.

    Args:
        soft_seq: ``[L, 20]`` distribution in ColabDesign's amino-acid order.
        n, ca, c, o: ``[L, 3]`` backbone of the **binder chain alone**.
        include_sidechain_candidates: count the side-chain pseudo-atom as a
            candidate as well as a partner, weighted by the expected number of
            side-chain N/O atoms. Default True: with it off the term sees only
            backbone N and O, which in a helical binder are nearly all
            satisfied by the i -> i+4 hydrogen bond, and the count collapses to
            about a twentieth of the reference's.
        include_sidechain_partners: let the same pseudo-atom satisfy a nearby
            buried polar atom.

    An atom scores 1 when it is buried and has no partner; both tests are
    sigmoids, so the value is continuous and reduces to the integer count as
    the temperatures go to 0.
    """
    L = ca.shape[0]
    index = jnp.arange(L)
    sc = sidechain_polar_site(n, ca, c, sidechain_offset)
    n_sc = soft_seq @ jnp.asarray(sidechain_polar_vector())          # [L]
    # backbone N of a proline has no hydrogen and cannot donate
    p_pro = soft_seq @ jnp.asarray(proline_vector())                 # [L]

    cand_xyz = jnp.concatenate([n, o], axis=0)
    cand_w = jnp.concatenate([1.0 - p_pro, jnp.ones(L)])
    cand_res = jnp.concatenate([index, index])
    if include_sidechain_candidates:
        cand_xyz = jnp.concatenate([cand_xyz, sc], axis=0)
        cand_w = jnp.concatenate([cand_w, n_sc])
        cand_res = jnp.concatenate([cand_res, index])

    # burial from the shared sidechain-neighbour density, taken at the parent
    # residue: the atoms of a residue share its environment
    burial = sidechain_neighbour_burial(n, ca, c)                    # [L]
    buried_res = 1.0 - exposure_weight(burial, burial_cutoff, burial_temp)
    buried = jnp.tile(buried_res, cand_xyz.shape[0] // L)

    part_xyz = jnp.concatenate([n, o], axis=0)
    part_w = jnp.ones(2 * L)
    part_res = jnp.concatenate([index, index])
    if include_sidechain_partners:
        part_xyz = jnp.concatenate([part_xyz, sc], axis=0)
        part_w = jnp.concatenate([part_w, n_sc])
        part_res = jnp.concatenate([part_res, index])

    # the epsilon is load-bearing: every candidate is also a partner, so this
    # matrix has exact zeros where the gradient of ``linalg.norm`` is NaN, and
    # the different-residue mask below would then multiply NaN by 0. A NaN
    # gradient survives multiplication by a zero loss weight, which is what
    # would break the zero-weight parity of a control arm.
    delta = cand_xyz[:, None, :] - part_xyz[None, :, :]
    d = jnp.sqrt(jnp.square(delta).sum(-1) + 1e-6)
    near = jax.nn.sigmoid((hbond_dist - d) / hbond_temp)
    other = (cand_res[:, None] != part_res[None, :]).astype(jnp.float32)
    partners = (near * other * part_w[None, :]).sum(-1)

    unsatisfied = jax.nn.sigmoid((satisfied_cutoff - partners) / satisfied_temp)
    return (cand_w * buried * unsatisfied).sum()


def add_buried_unsat_loss(
    af_model,
    weight: float = 0.0,
    hbond_dist: float = HBOND_DIST,
    hbond_temp: float = HBOND_TEMP,
    burial_cutoff: float = ATOM_BURIAL_CUTOFF,
    burial_temp: float = ATOM_BURIAL_TEMP,
    satisfied_cutoff: float = SATISFIED_CUTOFF,
    satisfied_temp: float = SATISFIED_TEMP,
    include_sidechain_partners: bool = True,
    include_sidechain_candidates: bool = True,
    seq_source: str = "soft",
    add_metric: bool = True,
    normalise: bool = True,
    trajectory_sd: float = BURIED_UNSAT_TRAJECTORY_SD,
):
    """Register the buried-unpaired-polars term on a design model.

    Loss key ``buried_unsat`` (minimised). Two divisions apply to it and they
    do different jobs:

    * with ``normalise``, by binder length, so one weight means the same thing
      across the 60-100 length band §5.8 randomises over;
    * by ``trajectory_sd``, so one weight means the same thing across terms.

    Both are constants, so neither changes the descent direction and both are
    inert at weight 0. The raw count is logged either way.

    Metrics at weight 0: ``bup_count`` the soft count, ``bup_per_res`` the
    same divided by binder length.

    Args:
        trajectory_sd: the constant the loss is divided by. See
            :data:`BURIED_UNSAT_TRAJECTORY_SD`.
    """
    binder_len = getattr(af_model, "_binder_len", None) or af_model._len
    target_len = getattr(af_model, "_target_len", 0)

    def _count(outputs, seq):
        xyz = outputs["structure_module"]["final_atom_positions"]
        bb = split_backbone(xyz, binder_len, target_len)
        s = binder_soft_seq(seq, binder_len, seq_source)
        return buried_unpaired_polars(
            s, bb["n"], bb["ca"], bb["c"], bb["o"], hbond_dist, hbond_temp,
            burial_cutoff, burial_temp, satisfied_cutoff, satisfied_temp,
            include_sidechain_partners=include_sidechain_partners,
            include_sidechain_candidates=include_sidechain_candidates)

    if trajectory_sd <= 0:
        raise ValueError(f"trajectory_sd must be positive, got {trajectory_sd}")
    scale = (float(binder_len) if normalise else 1.0) * trajectory_sd

    def loss_fn(inputs, outputs, seq):
        return {"buried_unsat": _count(outputs, seq) / scale}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["buried_unsat"] = weight

    if add_metric:
        def metric_fn(inputs, outputs, seq):
            v = _count(outputs, seq)
            return {"bup_count": v, "bup_per_res": v / binder_len}

        af_model._callbacks["model"]["loss"].append(metric_fn)
        for k in ("bup_count", "bup_per_res"):
            af_model.opt["weights"][k] = 0


def add_buried_unsat_metric(af_model, **kwargs):
    """Track buried unpaired polars at weight 0 without steering the design."""
    kwargs.pop("weight", None)
    kwargs.pop("add_metric", None)
    add_buried_unsat_loss(af_model, weight=0.0, add_metric=True, **kwargs)
    af_model.opt["weights"]["buried_unsat"] = 0


# --- cavity penalty ---------------------------------------------------------

#: Sidechain-neighbour density a core residue is expected to reach. Set from
#: the density distribution of core residues in real designs; see
#: ``tools/validate_nudge_terms.py``.
TARGET_DENSITY = 7.0

#: Softness of the one-sided shortfall, in density units.
SHORTFALL_TEMP = 1.0

#: Softness of the core-membership sigmoid around :data:`CORE_CUTOFF`.
CORE_TEMP = 0.75


def cavity_penalty(
    n: jnp.ndarray,
    ca: jnp.ndarray,
    c: jnp.ndarray,
    target_density: float = TARGET_DENSITY,
    core_cutoff: float = CORE_CUTOFF,
    core_temp: float = CORE_TEMP,
    shortfall_temp: float = SHORTFALL_TEMP,
):
    """Mean density shortfall of core residues, and the mean core density.

    Returns ``(penalty, density)``: the quantity to minimise, and the mean
    sidechain-neighbour density over core residues, which §5.9's C2 check
    reads from the trajectory log.
    """
    rho = sidechain_neighbour_burial(n, ca, c)
    core = jax.lax.stop_gradient(
        jax.nn.sigmoid((rho - core_cutoff) / core_temp))
    shortfall = shortfall_temp * jax.nn.softplus(
        (target_density - rho) / shortfall_temp)
    denom = core.sum() + 1e-8
    return (core * shortfall).sum() / denom, (core * rho).sum() / denom


def add_core_packing_loss(
    af_model,
    weight: float = 0.0,
    target_density: float = TARGET_DENSITY,
    core_cutoff: float = CORE_CUTOFF,
    core_temp: float = CORE_TEMP,
    shortfall_temp: float = SHORTFALL_TEMP,
    add_metric: bool = True,
):
    """Register the cavity penalty on a design model.

    Loss key ``cavity`` (minimised). Metrics at weight 0: ``core_density``
    the mean sidechain-neighbour density over core residues, ``n_core`` the
    soft core count.
    """
    binder_len = getattr(af_model, "_binder_len", None) or af_model._len
    target_len = getattr(af_model, "_target_len", 0)

    def _parts(outputs):
        xyz = outputs["structure_module"]["final_atom_positions"]
        bb = split_backbone(xyz, binder_len, target_len)
        return cavity_penalty(bb["n"], bb["ca"], bb["c"], target_density,
                              core_cutoff, core_temp, shortfall_temp)

    def loss_fn(inputs, outputs):
        return {"cavity": _parts(outputs)[0]}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["cavity"] = weight

    if add_metric:
        def metric_fn(inputs, outputs):
            xyz = outputs["structure_module"]["final_atom_positions"]
            bb = split_backbone(xyz, binder_len, target_len)
            rho = sidechain_neighbour_burial(bb["n"], bb["ca"], bb["c"])
            core = jax.nn.sigmoid((rho - core_cutoff) / core_temp)
            return {"core_density": (core * rho).sum() / (core.sum() + 1e-8),
                    "n_core": core.sum()}

        af_model._callbacks["model"]["loss"].append(metric_fn)
        for k in ("core_density", "n_core"):
            af_model.opt["weights"][k] = 0


def add_core_packing_metric(af_model, **kwargs):
    """Track the cavity penalty at weight 0 without steering the design."""
    kwargs.pop("weight", None)
    kwargs.pop("add_metric", None)
    add_core_packing_loss(af_model, weight=0.0, add_metric=True, **kwargs)
    af_model.opt["weights"]["cavity"] = 0
