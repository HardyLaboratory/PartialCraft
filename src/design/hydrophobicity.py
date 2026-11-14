"""Differentiable surface-hydrophobicity term for ColabDesign binder hallucination.

Targets the quantity BindCraft actually gates on. From
``src/scoring/rosetta_scorer.py``:

    surface_hydrophobicity = (# surface residues that are apolar or F/W/Y)
                             / (# surface residues)

where "surface" comes from PyRosetta's ``LayerSelector`` applied to the **binder
chain alone**. The important detail is that ``LayerSelector`` defaults to
**sidechain-neighbour counting, not SASA** — and a neighbour count is a smooth
function of coordinates, so a faithful differentiable surrogate exists. A
SASA-based metric would have needed a much cruder approximation.

Rosetta's sidechain-neighbour algorithm, reproduced here:

    for residue i, with unit vector u_i along CA_i -> CB_i:
        burial_i = sum over j != i of  dist_factor(i,j) * angle_factor(i,j)

        dist_factor  = 1 / (1 + exp( DIST_EXPONENT * (|CA_i - CB_j| - DIST_MIDPOINT) ))
        angle_factor = ((cos t + 0.5) / 1.5)^2   if cos t > -0.5 else 0
                       where cos t = u_i . unit(CB_j - CA_i)

    surface  <=>  burial < SURFACE_CUTOFF          (Rosetta default 2.0)

Two things are softened so the term is differentiable and useful as a gradient
signal:

* the surface membership test becomes a sigmoid rather than a step;
* the apolar/polar classification becomes a dot product against the soft
  sequence, so it is differentiable w.r.t. ColabDesign's sequence logits.

Both reduce to the hard Rosetta definition in the limit of zero temperature and
a one-hot sequence, which ``tests/test_hydrophobicity.py`` checks.

Glycine has no CB. Rosetta uses a virtual CB built from the backbone; the same
construction is used here for *every* residue, so the term does not depend on
AF2 having placed real side chains and stays valid for a soft sequence where the
residue identity is not yet decided.
"""


import jax
import jax.numpy as jnp
import numpy as np

try:
    from colabdesign.af.alphafold.common import residue_constants

    RESTYPES = list(residue_constants.restypes)
    ATOM_ORDER = dict(residue_constants.atom_order)
except ImportError:  # pragma: no cover - exercised only outside the container
    RESTYPES = list("ARNDCQEGHILKMFPSTWYV")
    ATOM_ORDER = {"N": 0, "CA": 1, "C": 2, "CB": 3, "O": 4}

# --- Rosetta LayerSelector sidechain-neighbour defaults ---------------------
DIST_MIDPOINT = 9.0
DIST_EXPONENT = 1.0
ANGLE_SHIFT = 0.5
ANGLE_EXPONENT = 2.0
SURFACE_CUTOFF = 2.0   # burial below this => surface
CORE_CUTOFF = 5.2      # Rosetta LayerSelector: burial above this => core

#: Rosetta ``is_apolar()`` plus the explicit F/W/Y additions in rosetta_scorer.
#: A, C, F, G, I, L, M, P, V, W, Y are counted as apolar/hydrophobic;
#: D, E, H, K, N, Q, R, S, T are not.
APOLAR = set("ACFGILMPVWY")

#: Black & Mould (1991) normalised hydrophobicity, the scale Chennamsetty et al.
#: use for SAP. Byte-identical to ``BLACK_MOULD`` in the pre-registered
#: reference ``experiments/nudge-screen/harness/metrics_lib.py``;
#: ``tests/test_sap_loss.py`` asserts the two agree.
BLACK_MOULD = {
    "A": 0.616, "R": 0.000, "N": 0.236, "D": 0.028, "C": 0.680, "Q": 0.251,
    "E": 0.043, "G": 0.501, "H": 0.165, "I": 0.943, "L": 0.943, "K": 0.283,
    "M": 0.738, "F": 1.000, "P": 0.711, "S": 0.359, "T": 0.450, "W": 0.878,
    "Y": 0.880, "V": 0.825,
}

#: Number of nitrogen and oxygen atoms in each SIDE CHAIN, backbone excluded.
#: Used by the buried-unsatisfied-polars term to weight the side-chain
#: pseudo-atom. Counted from ``residue_constants`` chemistry:
#: N (ND2, OD1), Q (NE2, OE1), D (OD1, OD2), E (OE1, OE2), K (NZ),
#: R (NE, NH1, NH2), H (ND1, NE2), S (OG), T (OG1), Y (OH), W (NE1).
SIDECHAIN_POLAR_ATOMS = {
    "A": 0, "R": 3, "N": 2, "D": 2, "C": 0, "Q": 2, "E": 2, "G": 0, "H": 2,
    "I": 0, "L": 0, "K": 1, "M": 0, "F": 0, "P": 0, "S": 1, "T": 1, "W": 1,
    "Y": 1, "V": 0,
}


def apolar_vector() -> np.ndarray:
    """``[20]`` indicator over ColabDesign's amino-acid order."""
    return np.array([1.0 if aa in APOLAR else 0.0 for aa in RESTYPES], dtype=np.float32)


def black_mould_vector(centre: bool = True) -> np.ndarray:
    """``[20]`` Black & Mould hydrophobicity over ColabDesign's order.

    ``centre`` subtracts the glycine value, as Chennamsetty et al. do, so a
    neutral residue contributes nothing to SAP and a polar one contributes a
    negative amount.
    """
    offset = BLACK_MOULD["G"] if centre else 0.0
    return np.array([BLACK_MOULD[aa] - offset for aa in RESTYPES], dtype=np.float32)


def sidechain_polar_vector() -> np.ndarray:
    """``[20]`` count of side-chain N/O atoms over ColabDesign's order."""
    return np.array([float(SIDECHAIN_POLAR_ATOMS[aa]) for aa in RESTYPES],
                    dtype=np.float32)


def proline_vector() -> np.ndarray:
    """``[20]`` indicator of proline, whose backbone N carries no hydrogen."""
    return np.array([1.0 if aa == "P" else 0.0 for aa in RESTYPES], dtype=np.float32)


def split_backbone(
    xyz: jnp.ndarray, binder_len: int, target_len: int = 0
) -> dict[str, jnp.ndarray]:
    """Backbone atoms of the binder and target from AF2's ``[L, 37, 3]`` output.

    The single place the atom-order indices are resolved, so a term cannot pick
    up the wrong column. Keys ``n``, ``ca``, ``c``, ``o`` for the binder and
    ``n_t``, ``ca_t``, ``c_t`` for the target (absent when ``target_len`` is 0).
    """
    i_n, i_ca, i_c, i_o = (ATOM_ORDER["N"], ATOM_ORDER["CA"],
                           ATOM_ORDER["C"], ATOM_ORDER["O"])
    out = {"n": xyz[-binder_len:, i_n], "ca": xyz[-binder_len:, i_ca],
           "c": xyz[-binder_len:, i_c], "o": xyz[-binder_len:, i_o]}
    if target_len > 0:
        out.update({"n_t": xyz[:target_len, i_n], "ca_t": xyz[:target_len, i_ca],
                    "c_t": xyz[:target_len, i_c]})
    return out


def binder_soft_seq(seq: dict[str, jnp.ndarray], binder_len: int,
                    source: str = "soft") -> jnp.ndarray:
    """``[L_b, 20]`` binder block of a ColabDesign ``seq`` dict."""
    s = seq[source]
    if s.ndim == 3:
        s = s[0]
    return s[-binder_len:]


def virtual_cb(n: jnp.ndarray, ca: jnp.ndarray, c: jnp.ndarray) -> jnp.ndarray:
    """Idealised CB from backbone N, CA, C — the standard construction.

    Used for every residue rather than only glycine, so the term is independent
    of predicted side-chain placement and well defined for a soft sequence.
    """
    b = ca - n
    cc = c - ca
    a = jnp.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def sidechain_neighbour_burial(
    n: jnp.ndarray, ca: jnp.ndarray, c: jnp.ndarray, mask: jnp.ndarray | None = None
) -> jnp.ndarray:
    """Rosetta sidechain-neighbour burial count per residue. ``[L]``.

    Args:
        n, ca, c: ``[L, 3]`` backbone coordinates.
        mask: optional ``[L]`` in {0,1}; masked residues neither count nor are counted.
    """
    cb = virtual_cb(n, ca, c)
    L = ca.shape[0]

    u = cb - ca
    u = u / (jnp.linalg.norm(u, axis=-1, keepdims=True) + 1e-8)      # [L, 3]

    # vector from CA_i to CB_j, for every pair
    v = cb[None, :, :] - ca[:, None, :]                              # [L, L, 3]
    d = jnp.linalg.norm(v, axis=-1)                                  # [L, L]
    v_hat = v / (d[..., None] + 1e-8)

    dist_factor = jax.nn.sigmoid(-DIST_EXPONENT * (d - DIST_MIDPOINT))

    cos_t = jnp.einsum("id,ijd->ij", u, v_hat)
    angle_factor = jnp.where(
        cos_t > -ANGLE_SHIFT,
        ((cos_t + ANGLE_SHIFT) / (1.0 + ANGLE_SHIFT)) ** ANGLE_EXPONENT,
        0.0,
    )

    w = dist_factor * angle_factor
    w = w * (1.0 - jnp.eye(L))                                       # exclude self
    if mask is not None:
        w = w * mask[None, :] * mask[:, None]
    return w.sum(-1)


#: Soft cross-chain contact cutoff (Angstrom, CB-CB) for interface detection.
INTERFACE_CUTOFF = 8.0
INTERFACE_TEMP = 1.0


def interface_weight(
    cb_binder: jnp.ndarray,
    cb_target: jnp.ndarray,
    cutoff: float = INTERFACE_CUTOFF,
    temp: float = INTERFACE_TEMP,
) -> jnp.ndarray:
    """Soft probability that each binder residue contacts the target. ``[L_b]``.

    ``1 - prod_j (1 - p_ij)`` over target residues j, i.e. "contacts at least
    one target residue". Smooth in the coordinates, so it can be used to mask a
    differentiable term without introducing a hard boundary.
    """
    d = jnp.linalg.norm(cb_binder[:, None, :] - cb_target[None, :, :], axis=-1)
    p = jax.nn.sigmoid((cutoff - d) / temp)
    return 1.0 - jnp.prod(1.0 - p, axis=1)


def exposure_weight(
    burial: jnp.ndarray,
    surface_cutoff: float = SURFACE_CUTOFF,
    temperature: float = 0.5,
) -> jnp.ndarray:
    """Soft surface membership from a burial count. ``[L]`` in [0, 1].

    1 when the residue is well below the cutoff, 0 when well above it. At
    ``temperature`` 0 this is Rosetta's hard ``burial < surface_cutoff`` test.
    """
    return jax.nn.sigmoid((surface_cutoff - burial) / temperature)


def position_weights(
    n: jnp.ndarray,
    ca: jnp.ndarray,
    c: jnp.ndarray,
    n_t: jnp.ndarray | None = None,
    ca_t: jnp.ndarray | None = None,
    c_t: jnp.ndarray | None = None,
    temperature: float = 0.5,
    surface_cutoff: float = SURFACE_CUTOFF,
    interface_cutoff: float = INTERFACE_CUTOFF,
) -> dict[str, jnp.ndarray]:
    """Burial, exposure and interface membership per binder residue.

    The single place these three are derived from a backbone. The
    hallucination-side loss term and the ProteinMPNN bias matrix
    (``src/design/mpnn_bias.py``) both call it, so the masking they apply cannot
    drift apart — masking being correct is what the masked-hydrophobicity pilot
    turned on.

    Args:
        n, ca, c: ``[L_b, 3]`` backbone coordinates of the **binder chain
            alone**. Rosetta splits the pose by chain before selecting layers,
            so including the target would count every interface residue as
            buried.
        n_t, ca_t, c_t: ``[L_t, 3]`` target backbone, or ``None`` for a
            monomer. Only used to locate the interface.

    Returns:
        ``burial`` sidechain-neighbour count, ``exposure`` soft surface
        membership, ``interface`` soft cross-chain contact probability (all
        zeros when no target is given).
    """
    burial = sidechain_neighbour_burial(n, ca, c)
    exposure = exposure_weight(burial, surface_cutoff, temperature)
    if ca_t is None:
        interface = jnp.zeros_like(burial)
    else:
        interface = interface_weight(virtual_cb(n, ca, c),
                                     virtual_cb(n_t, ca_t, c_t),
                                     cutoff=interface_cutoff)
    return {"burial": burial, "exposure": exposure, "interface": interface}


def surface_hydrophobicity(
    soft_seq: jnp.ndarray,
    n: jnp.ndarray,
    ca: jnp.ndarray,
    c: jnp.ndarray,
    temperature: float = 0.5,
    surface_cutoff: float = SURFACE_CUTOFF,
    apolar: jnp.ndarray | None = None,
    iface_w: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Soft analogue of BindCraft's ``surface_hydrophobicity``. Scalar in [0, 1].

    Args:
        soft_seq: ``[L, 20]`` distribution over ColabDesign's amino-acid order.
        n, ca, c: ``[L, 3]`` backbone coordinates of the **binder chain only**.
            Rosetta splits the pose by chain before selecting layers, so the
            target must not be included or every interface residue would be
            counted as buried.
        temperature: softness of the surface membership sigmoid. Lower is closer
            to Rosetta's hard cutoff; 0 recovers it exactly.
        surface_cutoff: burial below which a residue counts as surface.
        apolar: ``[20]`` indicator; built on demand if omitted.

        iface_w: optional ``[L]`` soft interface membership from
            :func:`interface_weight`. When given, residues in contact with the
            target are down-weighted, so the term scores only the
            NON-INTERFACE surface.

            This matters biophysically. Hydrophobicity is good exactly where it
            is buried on binding and bad everywhere else: the hydrophobic effect
            is the dominant driver of interface affinity, while exposed
            hydrophobic patches away from the interface drive aggregation and
            poor solubility. BindCraft's own Surface_Hydrophobicity does NOT
            make this distinction — it is computed on the binder chain split out
            alone, so the interface face is exposed and its residues count as
            "surface". Minimising it therefore strips the interface too;
            measured at weight 1.0, Interface_Hydrophobicity fell 12.4 points
            (CI excluding zero). Passing ``iface_w`` fixes that.

    Returns:
        Exposure-weighted apolar fraction. Higher = more hydrophobic surface =
        worse, so this is used directly as a loss (minimise).
    """
    if apolar is None:
        apolar = jnp.asarray(apolar_vector())

    burial = sidechain_neighbour_burial(n, ca, c)
    # soft membership: 1 when burial << cutoff, 0 when burial >> cutoff
    is_surface = exposure_weight(burial, surface_cutoff, temperature)
    if iface_w is not None:
        is_surface = is_surface * (1.0 - iface_w)

    hydrophobic = soft_seq @ apolar                                  # [L]
    denom = is_surface.sum() + 1e-8
    return (is_surface * hydrophobic).sum() / denom


def add_surface_hydrophobicity_loss(
    af_model,
    weight: float = 0.0,
    temperature: float = 0.5,
    surface_cutoff: float = SURFACE_CUTOFF,
    seq_source: str = "soft",
    exclude_interface: bool = True,
    interface_cutoff: float = INTERFACE_CUTOFF,
    add_metric: bool = True,
):
    """Register the surface-hydrophobicity term on a ColabDesign design model.

    Loss key ``surface_hydrophobicity`` (minimised). Three metrics are always
    logged at weight 0 so the interface/non-interface split is visible in
    ``trajectory_stats.csv``:

    ``surf_hydroph``      the quantity being optimised (masked if
                          ``exclude_interface``)
    ``surf_hydroph_all``  the unmasked analogue of BindCraft's own metric
    ``iface_hydroph``     hydrophobicity of the interface residues only

    ``exclude_interface`` (default True) is the important switch. BindCraft's
    ``Surface_Hydrophobicity`` is computed on the binder chain alone, so the
    interface face counts as surface and minimising it strips the very
    hydrophobics that drive binding — measured at weight 1.0, interface
    hydrophobicity fell 12.4 points with a CI excluding zero. Masking the
    interface targets aggregation-prone patches away from the binding site
    while leaving the interface alone, which is what a developability nudge
    should do.
    """
    binder_len = getattr(af_model, "_binder_len", None) or af_model._len
    target_len = getattr(af_model, "_target_len", 0)
    apolar = jnp.asarray(apolar_vector())

    def _parts(outputs, seq):
        xyz = outputs["structure_module"]["final_atom_positions"]
        bb = split_backbone(xyz, binder_len, target_len)
        n, ca, c = bb["n"], bb["ca"], bb["c"]
        s = binder_soft_seq(seq, binder_len, seq_source)

        iface = None
        if target_len > 0:
            iface = position_weights(
                n, ca, c,
                bb["n_t"], bb["ca_t"], bb["c_t"],
                temperature=temperature,
                surface_cutoff=surface_cutoff,
                interface_cutoff=interface_cutoff,
            )["interface"]
        return s, n, ca, c, iface

    def _value(outputs, seq, mask_iface):
        s, n, ca, c, iface = _parts(outputs, seq)
        return surface_hydrophobicity(
            s, n, ca, c, temperature=temperature, surface_cutoff=surface_cutoff,
            apolar=apolar, iface_w=(iface if mask_iface else None))

    def _iface_hydroph(outputs, seq):
        """Hydrophobic fraction over interface residues only — the quantity the
        naive term was inadvertently destroying."""
        s, _n, _ca, _c, iface = _parts(outputs, seq)
        if iface is None:
            return jnp.asarray(0.0)
        hyd = s @ apolar
        return (iface * hyd).sum() / (iface.sum() + 1e-8)

    def loss_fn(inputs, outputs, seq):
        return {"surface_hydrophobicity": _value(outputs, seq, exclude_interface)}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["surface_hydrophobicity"] = weight

    if add_metric:
        def metric_fn(inputs, outputs, seq):
            return {"surf_hydroph": _value(outputs, seq, exclude_interface),
                    "surf_hydroph_all": _value(outputs, seq, False),
                    "iface_hydroph": _iface_hydroph(outputs, seq)}

        af_model._callbacks["model"]["loss"].append(metric_fn)
        for k in ("surf_hydroph", "surf_hydroph_all", "iface_hydroph"):
            af_model.opt["weights"][k] = 0


def add_surface_hydrophobicity_metric(af_model, **kwargs):
    """Track the hydrophobicity split at weight 0 without steering the design."""
    kwargs.pop("weight", None)
    kwargs.pop("add_metric", None)
    add_surface_hydrophobicity_loss(af_model, weight=0.0, add_metric=True, **kwargs)
    # drop the (zero-weighted) loss key so only the metrics remain
    af_model.opt["weights"].pop("surface_hydrophobicity", None)
    callbacks = af_model._callbacks["model"]["loss"]
    # Search backwards: the callback just registered is the last match, and
    # seven modules under src/design register a callback with this same inner
    # name. A forward search popped the FIRST one, which on both design paths is
    # add_rg_loss -- registered before this function runs. So turning this
    # weight-0 metric on silently deleted the radius-of-gyration penalty while
    # leaving weights_rg in opt["weights"] pointing at a key no callback
    # produced. use_rg_loss is true in 30 of the 34 shipped advanced configs, so
    # this metric was not the control arm it is documented as. Same fix as
    # sap_loss.add_sap_metric, which already searched backwards for this reason.
    for i in range(len(callbacks) - 1, -1, -1):
        if getattr(callbacks[i], "__name__", "") == "loss_fn":
            callbacks.pop(i)
            break
