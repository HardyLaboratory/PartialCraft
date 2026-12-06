"""Custom loss functions for ColabDesign binder hallucination"""

import jax
import jax.numpy as jnp
import numpy as np
from colabdesign.af.alphafold.common import confidence, residue_constants
from colabdesign.af.loss import (
    _get_con_loss,
    get_contact_map,
    get_dgram_bins,
    get_pae,
    get_ptm,
    mask_loss,
)


def calc_d0(L, min_value=1.0):
    """
    Calculate d0 for TM-score normalization
    From Yang and Skolnick, PROTEINS 57:702-710 (2004)

    Args:
        L: Length (number of residues)
        min_value: Minimum d0 value (default 1.0 for proteins)

    Returns:
        d0 value
    """
    L = jnp.maximum(27.0, L)
    d0 = 1.24 * jnp.power(L - 15.0, 1.0/3.0) - 1.8
    return jnp.maximum(min_value, d0)


def ptm_func(pae, d0):
    """
    PTM function for converting PAE to PTM-like score

    Args:
        pae: Predicted aligned error matrix
        d0: Normalization factor

    Returns:
        PTM-like scores
    """
    return 1.0 / (1.0 + jnp.square(pae / d0))


def compute_ipsae(pae_matrix, chain_indices, target_len, binder_len,
                  pae_cutoff=10.0, d0_mode="res", aggregate="max"):
    """
    Compute the interface predicted Structure Alignment Error (ipSAE) score.

    With the defaults this follows Dunbrack
    (https://www.biorxiv.org/content/10.1101/2025.02.10.637595v1) and the
    reference implementation at https://github.com/DunbrackLab/IPSAE:

      1. For each residue i, take its cross-chain partners j with PAE(i,j) below
         the cutoff. The cutoff is applied per row, so the i->j and j->i partner
         sets differ.
      2. Convert those PAEs to pTM-like values with d0 from `d0_mode`, and average
         over the partners of i to give a per-residue score.
      3. The directional score is the MAXIMUM over residues i; the reported score
         is the larger of the two directions.

    `d0_mode` selects the d0 normalisation: "res" (default, the paper's headline
    variant) derives d0 per residue from that residue's number of valid partners,
    so a residue with a larger confident interface is scored more leniently;
    "chn" uses the summed chain lengths, giving one constant d0. The paper
    computes d0chn "for comparison purposes" and reports ipSAE itself with d0res.

    `aggregate` selects step 3:

    - "max" (default) is the published definition.
    - "mean" instead takes one global mean over every confident cross-chain pair,
      pooled across both directions. This is NOT ipSAE and is not evaluated
      anywhere in the ipSAE paper, which neither defines a mean-pooled variant nor
      compares mean against max. It is provided for two reasons. It is the
      aggregation used by two other published interface scores — LIS averages
      (12 - PAE)/12 over cross-chain pairs with PAE < 12, and pDockQ2 averages its
      pTM term over interface pairs — so mean-pooling is an established shape,
      just not one anyone has validated in combination with ipSAE's cutoff and TM
      kernel. And `aggregate="mean", d0_mode="chn"` reproduces exactly what this
      module computed before the definition was corrected, which is what the
      loss-benchmark experiment optimised and recorded.

      Prefer "max" for anything new. Reach for "mean" to reproduce or re-analyse
      those earlier runs, or to test the mean-pooled variant deliberately.

    Mean-pooling also gives a denser gradient: it spreads over every confident
    pair rather than the single best residue's partners, so it is the more usable
    of the two as a differentiable objective. See `add_ipsae_loss`.

    Residues with no valid partners score 0, so a complex with no confident
    cross-chain pairs scores 0 under either aggregation.

    Args:
        pae_matrix: PAE matrix (N x N), Angstroms
        chain_indices: Array indicating which chain each residue belongs to (0=target, 1=binder)
        target_len: Number of target residues
        binder_len: Number of binder residues
        pae_cutoff: PAE cutoff for selecting valid partners (default 10.0)
        d0_mode: "res" (per-residue d0) or "chn" (chain-length d0)
        aggregate: "max" (published ipSAE) or "mean" (global mean over pairs)

    Returns:
        interface score (higher is better, 0-1 range)
    """
    target_mask = chain_indices == 0
    binder_mask = chain_indices == 1
    pae_valid_mask = pae_matrix < pae_cutoff

    def directional(src_mask, dst_mask):
        # Valid (i, j) pairs: i in src chain, j in dst chain, PAE below cutoff.
        pair_mask = jnp.outer(src_mask, dst_mask) & pae_valid_mask
        n0res = jnp.sum(pair_mask, axis=1)

        d0 = calc_d0(n0res)[:, None] if d0_mode == "res" else calc_d0(target_len + binder_len)

        ptm_matrix = ptm_func(pae_matrix, d0)
        row_total = jnp.sum(jnp.where(pair_mask, ptm_matrix, 0.0), axis=1)
        return row_total, n0res

    forward = directional(target_mask, binder_mask)
    reverse = directional(binder_mask, target_mask)

    if aggregate == "mean":
        # One mean over every confident pair in both directions.
        total = jnp.sum(forward[0]) + jnp.sum(reverse[0])
        count = jnp.sum(forward[1]) + jnp.sum(reverse[1])
        return jnp.where(count > 0, total / jnp.maximum(count, 1), 0.0)

    def best_residue(row_total, n0res):
        # Rows with no valid partners contribute 0 rather than dividing by zero.
        return jnp.max(jnp.where(n0res > 0, row_total / jnp.maximum(n0res, 1), 0.0))

    return jnp.maximum(best_residue(*forward), best_residue(*reverse))


def add_rg_loss(af_model, weight=0.1):
    """Add radius of gyration loss (fixed: RG over binder, no state mutation; matches functions/)"""
    def loss_fn(inputs, outputs):
        xyz = outputs["structure_module"]
        ca = xyz["final_atom_positions"][:, residue_constants.atom_order["CA"]]
        ca = ca[-af_model._binder_len:]
        rg = jnp.sqrt(jnp.square(ca - ca.mean(0)).sum(-1).mean() + 1e-8)
        rg_th = 2.38 * ca.shape[0] ** 0.365
        rg = jax.nn.elu(rg - rg_th)
        return {"rg": rg}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["rg"] = weight


def get_actifptm(inputs, outputs):
    """
    Compute actifptm: interface pTM restricted to residues in confident contacts (>= 0.6).

    Inspired by get_actifptm_contacts from colabfold.alphafold.extra_ptm.
    Residues are included if they participate in at least one cross-chain contact
    with probability >= 0.6 at 8 Angstrom. Returns 0 if no confident contacts exist.
    """
    asym_id = inputs["asym_id"]

    # Contact map at 8 Angstrom (probability that C_alpha pair is within 8 A)
    cmap = get_contact_map(outputs, dist=8.0)

    # Interface mask: only cross-chain pairs
    is_interface = asym_id[:, None] != asym_id[None, :]

    # Confident interface contacts (>= 0.6 probability)
    contact_mask = (cmap >= 0.6) * is_interface

    # Residues that participate in at least one confident interface contact
    residue_in_contact = (
        jnp.any(contact_mask, axis=0) | jnp.any(contact_mask, axis=1)
    ).astype(float)

    # Interface pTM using contact residues as weights
    pae = {
        "residue_weights": residue_in_contact,
        "asym_id": asym_id,
        **outputs["predicted_aligned_error"],
    }
    actifptm_val = confidence.predicted_tm_score(**pae, use_jnp=True)

    # Return 0 if no confident contacts exist
    return jnp.where(jnp.any(contact_mask), actifptm_val, 0.0)


def add_actifptm_metric(af_model):
    """
    Track actifptm as a metric with weight=0 (does not contribute to loss).

    actifptm is the interface pTM score restricted to residue pairs with confident
    cross-chain contacts (contact probability >= 0.6 at 8 Angstrom). Compared to
    i_ptm, actifptm focuses only on the actual predicted interface contacts rather
    than all inter-chain residue pairs.
    """
    def actifptm_fn(inputs, outputs):
        return {"actifptm": get_actifptm(inputs, outputs)}

    af_model._callbacks["model"]["loss"].append(actifptm_fn)
    af_model.opt["weights"]["actifptm"] = 0


def add_i_ptm_loss(af_model, weight=0.1):
    """Add interface pTM loss"""
    def loss_iptm(inputs, outputs):
        p = 1 - get_ptm(inputs, outputs, interface=True)
        i_ptm = mask_loss(p)
        return {"i_ptm": i_ptm}

    af_model._callbacks["model"]["loss"].append(loss_iptm)
    af_model.opt["weights"]["i_ptm"] = weight


def add_ipsae_loss(af_model, weight=0.1, d0_mode="res", aggregate="max"):
    """Add interface predicted SAE (ipSAE) loss.

    Drives the ipSAE interface confidence score (Dunbrack et al.,
    https://www.biorxiv.org/content/10.1101/2025.02.10.637595v1) by minimising
    (1 - ipSAE), exactly mirroring `add_i_ptm_loss` which minimises (1 - i_ptm).
    This is the ipSAE arm of the modular loss-substitution benchmark.

    `d0_mode` and `aggregate` are passed to `compute_ipsae`; see it for what they
    select. The defaults give the published score.

    NOTE ON GRADIENT SPARSITY. Published ipSAE is a maximum over residues of a
    mean over each residue's confident partners, so the gradient reaches only the
    single best-scoring residue's partner set. On a 193+80 complex that is ~25 of
    the ~31k cross-chain PAE entries (0.08%), against ~3% for i-pTM-style
    objectives that average over every pair. As a differentiable design objective
    this optimises one residue's interface at a time, which is a much weaker
    learning signal than i-pTM's. That is a property of the published score, not a
    defect in this implementation, but it is the first thing to suspect if
    ipSAE-driven trajectories underperform.

    `aggregate="mean"` is the denser-gradient alternative and is the better
    starting point if the objective is to steer a design rather than to report the
    published number. It is not ipSAE and has not been validated as an objective
    by anyone; treat a run using it as testing a mean-pooled interface score, not
    as testing ipSAE.

    PAE: `get_pae(outputs)` builds the NxN Angstrom matrix from
    outputs["predicted_aligned_error"] {logits, breaks}. Chain indices:
    inputs["asym_id"] is [0]*target_len + [1]*binder_len (target=0, binder=1),
    exactly what `compute_ipsae` expects. target_len/binder_len are captured at
    registration time as plain Python ints (set by _prep_binder), keeping the
    closure JIT-safe with no shape branching on traced values.
    """
    target_len = af_model._target_len
    binder_len = af_model._binder_len

    def loss_ipsae(inputs, outputs):
        pae_matrix = get_pae(outputs)          # [N, N] float, Angstroms
        chain_indices = inputs["asym_id"]      # 0=target, 1=binder
        ipsae = compute_ipsae(pae_matrix, chain_indices, target_len, binder_len,
                              d0_mode=d0_mode, aggregate=aggregate)
        return {"ipsae": 1.0 - ipsae}          # minimise -> maximise ipsae

    af_model._callbacks["model"]["loss"].append(loss_ipsae)
    af_model.opt["weights"]["ipsae"] = weight


def add_actifptm_loss(af_model, weight=0.1):
    """Add actifpTM loss.

    Drives actifpTM (interface pTM restricted to residues in confident cross-chain
    contacts; see `get_actifptm`) by minimising (1 - actifpTM), mirroring
    `add_i_ptm_loss`. This is the actifpTM arm of the modular loss-substitution
    benchmark. (When actifpTM is the active objective, do NOT also register
    `add_actifptm_metric` -- both write the "actifptm" key.)
    """
    def loss_actifptm(inputs, outputs):
        return {"actifptm": 1.0 - get_actifptm(inputs, outputs)}  # minimise -> maximise

    af_model._callbacks["model"]["loss"].append(loss_actifptm)
    af_model.opt["weights"]["actifptm"] = weight


def add_interface_metrics(af_model):
    """Log all three interface confidence SCORES (higher=better) as weight-0
    monitoring metrics, every trajectory, regardless of which is the active loss.

    Keys are suffixed `_score` so they never collide with the loss-term keys
    (i_ptm / ipsae / actifptm) and always carry the raw 0-1 score. This lets the
    selection-metric arm re-rank a single design pool by i-pTM vs ipSAE vs
    actifpTM directly from trajectory_stats.csv, without persisting AF2 PAE
    matrices. target_len/binder_len are captured at registration (plain ints).
    """
    target_len = af_model._target_len
    binder_len = af_model._binder_len

    # stop_gradient on all three. These are monitors: their weight is a fixed 0, and
    # nothing is meant to be steered by them. But `opt` is a traced jit input, so the
    # `v * 0.0` that applies the weight cannot be constant-folded, and XLA compiled the
    # backward pass for each of them on every step -- including two full residue-by-
    # residue matrices for ipsae_score and a residue-by-residue softmax for
    # actifptm_score. The values are unchanged; only the gradient work goes away.
    def iptm_score(inputs, outputs):
        return {"iptm_score": jax.lax.stop_gradient(
            get_ptm(inputs, outputs, interface=True))}

    def ipsae_score(inputs, outputs):
        return {"ipsae_score": jax.lax.stop_gradient(
            compute_ipsae(get_pae(outputs), inputs["asym_id"], target_len, binder_len))}

    def actifptm_score(inputs, outputs):
        return {"actifptm_score": jax.lax.stop_gradient(get_actifptm(inputs, outputs))}

    for fn, key in [(iptm_score, "iptm_score"), (ipsae_score, "ipsae_score"),
                    (actifptm_score, "actifptm_score")]:
        af_model._callbacks["model"]["loss"].append(fn)
        af_model.opt["weights"][key] = 0


def add_helix_loss(af_model, weight=0):
    """Add helicity loss"""
    def binder_helicity(inputs, outputs):
        if "offset" in inputs:
            offset = inputs["offset"]
        else:
            idx = inputs["residue_index"].flatten()
            offset = idx[:, None] - idx[None, :]

        dgram = outputs["distogram"]["logits"]
        dgram_bins = get_dgram_bins(outputs)

        # Get the actual length from inputs to ensure shape consistency
        actual_len = inputs["residue_index"].flatten().shape[0]
        # Ensure mask_2d matches the actual input shape
        mask_2d = np.outer(
            np.append(
                np.zeros(min(af_model._target_len, actual_len)),
                np.ones(max(0, actual_len - af_model._target_len)),
            ),
            np.append(
                np.zeros(min(af_model._target_len, actual_len)),
                np.ones(max(0, actual_len - af_model._target_len)),
            ),
        )

        x = _get_con_loss(dgram, dgram_bins, cutoff=6.0, binary=True)
        if offset is None:
            if mask_2d is None:
                helix_loss = jnp.diagonal(x, 3).mean()
            else:
                helix_loss = jnp.diagonal(x * mask_2d, 3).sum() / (
                    jnp.diagonal(mask_2d, 3).sum() + 1e-8
                )
        else:
            mask = offset == 3
            if mask_2d is not None:
                mask = jnp.where(mask_2d, mask, 0)
            helix_loss = jnp.where(mask, x, 0.0).sum() / (mask.sum() + 1e-8)

        return {"helix": helix_loss}

    af_model._callbacks["model"]["loss"].append(binder_helicity)
    af_model.opt["weights"]["helix"] = weight


def add_termini_distance_loss(af_model, weight=0.1, threshold_distance=7.0):
    """Add N- and C-terminus distance loss"""
    def loss_fn(inputs, outputs):
        xyz = outputs["structure_module"]
        ca = xyz["final_atom_positions"][:, residue_constants.atom_order["CA"]]
        ca = ca[-af_model._binder_len:]

        n_terminus = ca[0]
        c_terminus = ca[-1]
        termini_distance = jnp.linalg.norm(n_terminus - c_terminus)
        deviation = jax.nn.elu(termini_distance - threshold_distance)
        termini_distance_loss = jax.nn.relu(deviation)

        return {"NC": termini_distance_loss}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["NC"] = weight


def add_clash_repulsion_loss(af_model, weight=0.0, d0=3.5, eps=1e-4):
    """Add a soft inter-chain steric-repulsion penalty (partial hallucination only).

    The stock binder loss is purely attractive at the interface (i_con pulls the
    binder onto the target) and treats clashes as a post-hoc pass/fail filter, so
    the optimiser gets no gradient telling it to leave the target's volume. This
    term adds one: a soft van-der-Waals wall on every cross-chain heavy-atom pair
    that is closer than ``d0``.

    Form, over heavy-atom pairs (i,j) whose residues are on different chains:

        penalty(i,j) = relu(d0 - dist_ij) ** 2

        loss = sum_ij penalty(i,j) / n_binder_residues

    - Pairs beyond ``d0`` contribute exactly zero (relu), so ``d0`` doubles as the
      near-contact cutoff -- no separate distance cutoff is needed in this dense
      formulation. ``d0 ~ 3.5`` A is a heavy-atom van-der-Waals contact distance.
    - ``dist = sqrt(d2 + eps)`` with a small ``eps`` keeps the gradient finite as
      ``d2 -> 0`` (two atoms exactly superposed), so it never returns NaN/inf.
    - Dividing by the binder residue count makes the weight roughly size-independent
      (mean squared penetration depth per binder residue).

    Heavy atoms come from AF2's atom37 representation (which contains no hydrogens);
    ``final_atom_mask`` (= atom37_atom_exists, a constant 0/1 mask derived from the
    residue types, so gradient-safe) selects the atoms that actually exist. The
    gradient flows only through ``final_atom_positions``.

    Only the binder x target block is formed, as ``add_anti_hotspot_penalty`` does. An
    earlier version flattened the whole complex and built the full atom-by-atom matrix,
    then masked it to cross-chain pairs with ``asym_id`` -- discarding everything it had
    just computed. On an 801-residue target that is a 29,637 x 29,637 matrix, about
    3.5 GB per intermediate before the backward pass, so the term could not run on a
    realistic target at all. Each cross-chain pair now appears exactly once, which is why
    there is no longer a 0.5 correcting a symmetric double-count.

    Registered ONLY on the partial-hallucination path (see
    ``TrajectoryGenerator.generate_partial_hallucination_trajectory``); de novo and
    redesign never register it, so its weight is effectively 0 there and stock
    BindCraft is unchanged. At weight 0 the raw value is recorded without perturbing
    the optimisation: it reaches the ``clash_rep`` column of trajectory_stats.csv, and
    the design loop's log line, which drops any key whose weight is falsy, lists it as
    an exception.

    Args:
        af_model: ColabDesign model to attach the loss callback to.
        weight: Loss weight (opt["weights"]["clash_rep"]). 0 records the value only.
        d0: Heavy-atom contact threshold in Angstroms below which pairs are penalised.
        eps: Softening constant (A^2) that keeps the sqrt gradient finite at dist->0.
    """
    target_len = int(af_model._target_len)

    def loss_fn(inputs, outputs):
        xyz = outputs["structure_module"]
        atoms = xyz["final_atom_positions"]            # (N, 37, 3)
        amask = xyz["final_atom_mask"]                 # (N, 37) 0/1, constant

        binder = atoms[target_len:].reshape(-1, 3)
        binder_mask = amask[target_len:].reshape(-1)
        target = atoms[:target_len].reshape(-1, 3)
        target_mask = amask[:target_len].reshape(-1)

        # squared distances via Gram matrix (avoids the (Nb,Nt,3) tensor)
        d2 = (jnp.sum(binder * binder, axis=-1)[:, None]
              + jnp.sum(target * target, axis=-1)[None, :]
              - 2.0 * (binder @ target.T))
        dist = jnp.sqrt(jnp.maximum(d2, 0.0) + eps)

        # soft-core repulsion: only pairs closer than d0 contribute
        pair = (binder_mask[:, None] > 0) * (target_mask[None, :] > 0)
        penalty = jnp.square(jax.nn.relu(d0 - dist)) * pair.astype(dist.dtype)

        # normalise per binder residue
        norm = jnp.maximum(af_model._binder_len, 1)
        return {"clash_rep": penalty.sum() / norm}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["clash_rep"] = weight



def add_anti_hotspot_centroid_loss(af_model, avoid_positions, weight=0.0, eps=1e-4):
    """Steer the binder toward the target surface that is not an anti-hotspot.

    A contact-based anti-hotspot term cannot relocate a binder, because contact
    terms are built from ``relu(cutoff - d)``, which is exactly zero beyond the
    cutoff. A residue the binder is not already near contributes no gradient, so
    the only motion such a term can produce is a slide of a few Angstroms along
    the surface it is already on. Measured: the on-patch share of the interface
    did not fall at any weight that left designs intact.

    This term has no cutoff. Over the binder centroid ``b`` and the centroids of
    the anti-hotspot residues ``f`` and of the remaining target residues ``a``:

        loss = |b - a| / (|b - a| + |b - f| + eps)

    It is a ratio of distances, so:

    - it is bounded in [0, 1] and cannot dominate the loss by sending the binder
      to infinity;
    - its gradient is non-zero everywhere, so it points somewhere from any
      starting pose, which is the property the contact form lacks;
    - a binder that leaves the target entirely has both distances large and
      approaches 0.5, worse than sitting on the allowed side, so detaching is not
      a way to win.

    Centroids are taken over C-alpha atoms of the predicted structure. The target
    is predicted too, but its coordinates barely move, so ``a`` and ``f`` are
    effectively fixed reference points that the binder is scored against.

    Whether AlphaFold2 can act on this gradient is the open question. It gives the
    optimiser a coherent direction, which the contact form did not; it does not
    change the fact that the only free parameters are the binder's amino acids.

    Args:
        af_model: ColabDesign model to attach the loss callback to.
        avoid_positions: Absolute residue indices of the anti-hotspot residues.
        weight: Loss weight (opt["weights"]["anti_hs_cen"]). 0 = monitor only.
        eps: Guard against a zero denominator.
    """
    target_len = int(af_model._target_len)
    avoid = np.zeros(target_len, dtype=bool)
    avoid[np.asarray(avoid_positions, dtype=int)] = True
    avoid_idx = jnp.asarray(np.flatnonzero(avoid))
    allow_idx = jnp.asarray(np.flatnonzero(~avoid))
    ca = residue_constants.atom_order["CA"]

    def loss_fn(inputs, outputs):
        xyz = outputs["structure_module"]["final_atom_positions"][:, ca]
        binder = xyz[target_len:].mean(0)
        forbidden = xyz[avoid_idx].mean(0)
        allowed = xyz[allow_idx].mean(0)
        d_allowed = jnp.sqrt(jnp.square(binder - allowed).sum() + eps)
        d_forbidden = jnp.sqrt(jnp.square(binder - forbidden).sum() + eps)
        return {"anti_hs_cen": d_allowed / (d_allowed + d_forbidden + eps)}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["anti_hs_cen"] = weight


def add_anti_hotspot_penalty(af_model, avoid_positions, weight=0.0, cutoff=8.0,
                             eps=1e-4):
    """Penalise the share of the binder's contact mass landing on named residues.

    Independent of any attraction term, and meant to be combined with one. Over
    binder heavy atoms ``a`` and target heavy atoms ``b``:

        mass(a,b) = relu(cutoff - dist_ab) ** 2
        inside    = mass on target residues NOT named
        outside   = mass on the named residues
        loss      = 1 - inside / (inside + outside + eps)

    Being a ratio is what makes it honest. An absolute penalty falls when the
    interface shrinks, and a distogram probability falls when AlphaFold2 becomes
    less confident; measured, both happen and neither moves the binder. Scaling
    every contact down leaves a ratio unchanged, and reading coordinates keeps
    confidence out of it, so the value falls only when contact mass moves from the
    named residues to the rest of the target. The ``1 -`` polarity means a binder
    that detaches scores 1, the worst available, rather than winning by not
    binding.

    ON ITS OWN THIS DOES NOT STEER. Measured on PD-L1 at weights 0, 0.5 and 2.0 the
    value did not fall, 0.530, 0.555, 0.510, because the only way down is to
    relocate the binder and no sequence change does that: a different binding mode
    is a different basin, and local descent deforms an interface rather than
    translating it.

    It is provided for the case where an attraction term has already supplied a
    destination. Hotspots at an 8 Angstrom contact cutoff move 14 of 14 and 22 of
    24 designs onto a named site, and the residual failure is that the binder takes
    BOTH sites: on PD-L1 10 of 13 designs reached the named patch while the
    forbidden face stayed at 0.379. Choosing between two overlapping poses that
    both already exist is a local decision, which is the regime a penalty can act
    in, unlike a jump between basins.

    Args:
        af_model: ColabDesign model to attach the loss callback to.
        avoid_positions: Absolute residue indices of the residues to avoid.
        weight: Loss weight (opt["weights"]["anti_hs_pen"]). 0 = monitor only.
        cutoff: Distance in Angstroms over which contact mass is counted.
        eps: Guard against a zero denominator.
    """
    target_len = int(af_model._target_len)
    avoid = np.zeros(target_len, dtype=np.float32)
    avoid[np.asarray(avoid_positions, dtype=int)] = 1.0
    avoid_residue = jnp.asarray(avoid)

    def loss_fn(inputs, outputs):
        xyz = outputs["structure_module"]
        atoms = xyz["final_atom_positions"]
        amask = xyz["final_atom_mask"]

        binder = atoms[target_len:].reshape(-1, 3)
        binder_mask = amask[target_len:].reshape(-1)
        target = atoms[:target_len].reshape(-1, 3)
        target_mask = amask[:target_len].reshape(-1)

        d2 = (jnp.sum(binder * binder, axis=-1)[:, None]
              + jnp.sum(target * target, axis=-1)[None, :]
              - 2.0 * (binder @ target.T))
        dist = jnp.sqrt(jnp.maximum(d2, 0.0) + eps)
        pair = (binder_mask[:, None] > 0) * (target_mask[None, :] > 0)
        contact = jnp.square(jax.nn.relu(cutoff - dist)) * pair.astype(dist.dtype)

        per_atom = contact.sum(0)
        avoid_atom = jnp.repeat(avoid_residue, amask.shape[-1])
        outside = (per_atom * avoid_atom).sum()
        inside = (per_atom * (1.0 - avoid_atom)).sum()
        return {"anti_hs_pen": 1.0 - inside / (inside + outside + eps)}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["anti_hs_pen"] = weight
def _static_frame_mapper(af_model):
    """Build a function mapping input-frame coordinates into the prediction's frame.

    Any term that compares a predicted atom against a coordinate taken from the input PDB is
    comparing across two frames. ``outputs["structure_module"]["final_atom_positions"]`` is
    AlphaFold2's own frame -- ``_loss_binder`` realigns ``aux["atom_positions"]`` afterwards, but
    the raw output a loss callback sees is not aligned -- while the retained coordinates of the
    cropped-away target are in the input PDB's frame. Distances are invariant only within one
    frame, so mixing them gives a large constant offset that no optimisation can reduce.

    The kept target is the common reference: it is present in both structures and is held in place
    by the template. This returns a closure that Kabsch-superimposes the input's kept-target CAs
    onto the predicted ones and applies that transform to any static coordinates. The transform is
    treated as a constant, so the gradient reaches the predicted binder rather than the alignment.
    """
    batch = af_model._inputs["batch"]
    tL = af_model._target_len
    rows = np.where(batch["all_atom_mask"][:tL, 1] > 0)[0].astype(np.int32)
    ref = batch["all_atom_positions"][rows, 1].astype(np.float32)

    def to_prediction_frame(outputs, xyz):
        if len(rows) < 3 or xyz.shape[0] == 0:
            return jnp.asarray(xyz)
        P = jnp.asarray(ref)                                          # input frame
        # The superposition is a constant: the gradient belongs to the restraint, not to the
        # alignment. Stopping it here rather than on R and t also keeps the SVD out of the
        # gradient graph entirely -- jax has no JVP for full-matrix SVD.
        Q = jax.lax.stop_gradient(
            outputs["structure_module"]["final_atom_positions"][jnp.asarray(rows), 1])
        Pc, Qc = P.mean(0), Q.mean(0)
        H = (P - Pc).T @ (Q - Qc)
        U, _, Vt = jnp.linalg.svd(H)
        d = jnp.sign(jnp.linalg.det(Vt.T @ U.T))
        R = Vt.T @ jnp.diag(jnp.array([1.0, 1.0, d], dtype=P.dtype)) @ U.T
        t = Qc - R @ Pc
        return jnp.asarray(xyz) @ R.T + t

    return to_prediction_frame


def add_target_exclusion_loss(af_model, weight=0.0, d0=3.5, eps=1e-4):
    """Keep the binder out of the volume of target residues the model was not given.

    ``crop_target_context`` removes distal target residues from the AlphaFold2 input so a
    design step is cheaper, and returns their heavy-atom coordinates on the model as
    ``_excluded_target_xyz``. Without this term the binder is free to occupy that volume,
    and the run only finds out at the prediction stage, when the full target is merged back
    and the interface it was designed against turns out not to exist.

    Form, over pairs of a binder heavy atom (i) and an excluded target heavy atom (j):

        penalty(i,j) = relu(d0 - dist_ij) ** 2

        loss = sum_ij penalty(i,j) / n_binder_residues

    - The excluded coordinates are constants, so the gradient reaches only the predicted
      binder atoms and the excluded residues cost one distance matrix of
      (n_binder_atoms x n_excluded_atoms) rather than a place in the Evoformer.
    - No 0.5 factor, unlike ``add_clash_repulsion_loss``: this matrix is binder-by-excluded
      rather than symmetric, so each pair appears once.
    - Pairs beyond ``d0`` contribute exactly zero, so ``d0`` is also the cutoff. 3.5 A is a
      heavy-atom van der Waals contact distance, matching ``clash_repulsion_d0``.
    - With no excluded residues the term is a constant zero, so registering it on an uncropped
      run changes nothing.

    At weight 0 the term is computed and recorded without steering the design. The value
    reaches the ``tgt_excl`` column of trajectory_stats.csv, and the design loop's log
    line, which drops any key whose weight is falsy, lists it as an exception.

    Args:
        af_model: ColabDesign model to attach the loss callback to.
        weight: Loss weight (opt["weights"]["tgt_excl"]). 0 records the value only.
        d0: Heavy-atom contact threshold in Angstroms below which pairs are penalised.
        eps: Softening constant (A^2) that keeps the sqrt gradient finite at dist->0.
    """
    static = np.asarray(getattr(af_model, "_excluded_target_xyz", np.zeros((0, 3))),
                        dtype=np.float32)
    n_static = int(static.shape[0])
    to_frame = _static_frame_mapper(af_model)

    def loss_fn(inputs, outputs):
        if n_static == 0:
            return {"tgt_excl": jnp.asarray(0.0)}

        xyz = outputs["structure_module"]
        bL = af_model._binder_len
        pos = xyz["final_atom_positions"][-bL:]        # (bL, 37, 3)
        amask = xyz["final_atom_mask"][-bL:]           # (bL, 37) 0/1, constant

        X = pos.reshape(bL * 37, 3)
        m = amask.reshape(bL * 37)
        # the retained coordinates are in the input frame; bring them into the prediction's
        Y = to_frame(outputs, static).astype(X.dtype)

        # Gram-matrix distances, as in add_clash_repulsion_loss
        d2 = jnp.sum(X * X, -1)[:, None] + jnp.sum(Y * Y, -1)[None, :] - 2.0 * (X @ Y.T)
        dist = jnp.sqrt(jnp.maximum(d2, 0.0) + eps)

        penalty = jnp.square(jax.nn.relu(d0 - dist)) * (m[:, None] > 0)
        norm = jnp.maximum(bL, 1)
        return {"tgt_excl": penalty.sum() / norm}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["tgt_excl"] = weight


def add_target_anchor_loss(af_model, weight=0.0, tol=1.0, d_max=30.0, eps=1e-6):
    """Hold the binder in the frame of the target residues the crop removed.

    Cropping a target does not damage the interface -- measured on 1N8Z, going from 249 kept
    target residues to 120 left interface confidence and buried area unchanged. What it damages is
    where the binder sits: an independent predictor, given the whole complex, put the binder 0.44 A
    further from the design's own pose, consistently across every window. The reason is that a
    binder's orientation is pinned by its distance relationships to the whole target, and cropping
    deletes the distal ones. A small rotation against a 120-residue fragment is a large
    displacement measured against the 801-residue complex.

    ``add_target_exclusion_loss`` cannot fix this. It is one-sided, ``relu(d0 - dist) ** 2``, so it
    is silent unless the binder is inside the removed volume -- and it measured exactly zero on
    every step of that run. It says "do not be inside"; it never says "be at the right distance
    from".

    This term is the two-sided counterpart. Over pairs of a FIXED binder residue's CA (i) and a
    removed target residue's CA (j):

        anchor = sum_ij m_ij * relu(|dist_ij - d_ref_ij| - tol) ** 2 / sum_ij m_ij

    - ``d_ref_ij`` is the distance in the input complex, computed once in ``_prep_partial_binder``.
      Distances are frame-invariant, which is what lets a restraint to absent residues work at all:
      the prediction is in AlphaFold2's frame and the reference is in the input's, and neither has
      to be aligned to the other.
    - ``m_ij`` keeps pairs whose reference distance is within ``d_max``. Beyond that a pair adds
      little orientational information and a great many noisy terms.
    - ``tol`` is a flat bottom, so the restraint permits small legitimate adjustment and only
      resists real drift.
    - **Only the fixed binder residues are restrained.** The rebuilt window is not, so this
      constrains placement without constraining design.
    - The removed coordinates are constants: the gradient reaches only the predicted binder atoms,
      and the cost is one (n_fixed x n_removed) distance matrix -- 194 x 681 on 1N8Z -- with no
      place in the Evoformer.

    At weight 0 the value is recorded without steering, reaching the ``tgt_anch`` column of
    trajectory_stats.csv and the design loop's log line.

    Args:
        af_model: ColabDesign model to attach the loss callback to.
        weight: Loss weight (opt["weights"]["tgt_anch"]). 0 records the value only.
        tol: Flat-bottom tolerance in Angstroms before a deviation is penalised.
        d_max: Reference distances beyond this are not restrained.
        eps: Softening constant that keeps the sqrt gradient finite at coincident points.
    """
    anchor = getattr(af_model, "_anchor", None)
    if anchor is None:
        rows = np.zeros((0,), dtype=np.int32)
        d_ref = np.zeros((0, 0), dtype=np.float32)
        xyz = np.zeros((0, 3), dtype=np.float32)
    else:
        rows, d_ref, xyz = anchor["rows"], anchor["d_ref"], anchor["xyz"]
    keep = (d_ref <= d_max).astype(np.float32) if d_ref.size else d_ref
    n_pairs = float(keep.sum()) if keep.size else 0.0
    to_frame = _static_frame_mapper(af_model)

    def loss_fn(inputs, outputs):
        if n_pairs == 0.0:
            return {"tgt_anch": jnp.asarray(0.0)}
        pos = outputs["structure_module"]["final_atom_positions"]
        X = pos[jnp.asarray(rows), 1]                      # CA of the fixed binder residues
        Y = to_frame(outputs, xyz).astype(X.dtype)         # removed CA, in the prediction's frame
        d2 = (jnp.sum(X * X, -1)[:, None] + jnp.sum(Y * Y, -1)[None, :]
              - 2.0 * (X @ Y.T))
        dist = jnp.sqrt(jnp.maximum(d2, 0.0) + eps)
        dev = jnp.abs(dist - jnp.asarray(d_ref, dtype=X.dtype))
        pen = jnp.square(jax.nn.relu(dev - tol)) * jnp.asarray(keep, dtype=X.dtype)
        return {"tgt_anch": pen.sum() / n_pairs}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["tgt_anch"] = weight
