"""Composition bias for ProteinMPNN sequence design.

BindCraft hallucinates a backbone and a sequence, then ProteinMPNN rewrites the
sequence — changing a median 63.4% of residues. A property that follows from
*residue identity* therefore does not survive to the delivered design if it is
steered in the hallucination loss: measured backbone-to-MPNN correlations are
+0.31 for SAP and off-epitope geometry, but -0.07 for surface hydrophobicity,
-0.16 for net charge and +0.18 for liability motifs.

**Hallucination is the hook for shape; ProteinMPNN is the hook for
composition.** This module is the composition side.

Three hooks
-----------
**Per-position bias** — ColabDesign's sampler already adds a ``[L, 20]`` matrix
to the decoder logits at every step (``I["bias"][t]`` in
``colabdesign/mpnn/sample.py``). The same input already carries ``omit_AAs``
(``bias[..., aa] -= 1e6``) and the fixed-position pins
(``bias[p] = 1e7 * eye(21)[S][p, :20]``), so a composition term is added to it
rather than replacing it. Built by :func:`build_bias_matrix` and installed by
:func:`apply_composition_bias`. A single-residue property needs nothing more.

**Running-aggregate band** — a whole-sequence quantity held inside a band. A
static matrix has to read that quantity off some sequence, and the only one
available when the matrix is built is the sequence the backbone arrived with.
ProteinMPNN performs inverse folding: it predicts a sequence from backbone
coordinates and does not carry the incoming sequence forward, so a band read
that way is calibrated against the wrong starting point. The band is instead
evaluated inside the decode loop, on the sequence being decoded. Installed by
:func:`apply_band_bias`; kernel in
``src/custom_design/colabdesign/mpnn/band_bias.py``.

**Context-aware bias** — a static matrix cannot express a motif either. Kernel
in ``src/custom_design/colabdesign/mpnn/motif_bias.py``.

The last two run inside the patched sampler, which :func:`make_mpnn_model`
selects whenever either is in use.

Adding a composition axis
-------------------------
An axis is a per-residue property vector, a masking rule and a weight — all
data. :data:`PROPERTY_VECTORS` holds the vectors, :data:`MASK_RULES` the rules,
and :class:`BiasAxis` binds them together. A new axis is a new entry in
:data:`PROPERTY_VECTORS` plus a spec, not new code.

Masking
-------
The masks come from :func:`hydrophobicity.position_weights`, the same soft
burial and soft cross-chain contact used by the hallucination-side term, so the
two definitions cannot drift apart. In the pilot, whether the interface was
excluded was the difference between a developability nudge and a term that
stripped 12.8 points of interface hydrophobicity.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .hydrophobicity import RESTYPES, apolar_vector, position_weights

# --- composition axes -------------------------------------------------------

#: Residues carrying a formal charge at neutral pH, before the histidine term.
_FORMAL_CHARGE = {"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0}

#: Side chains oxidised in storage.
_OXIDISABLE = set("MW")


def charge_vector(ph: float = 7.4, his_pka: float = 6.0) -> np.ndarray:
    """``[20]`` net charge per residue at ``ph``.

    Lysine, arginine, aspartate and glutamate are treated as fully ionised.
    Histidine is fractional, from Henderson-Hasselbalch — 0.04 at pH 7.4, 0.5 at
    its pKa — which is what makes a formulation-pH band meaningful rather than a
    step.
    """
    his = 1.0 / (1.0 + 10.0 ** (ph - his_pka))
    return np.array([_FORMAL_CHARGE.get(aa, his if aa == "H" else 0.0)
                     for aa in RESTYPES], dtype=np.float32)


def oxidation_vector() -> np.ndarray:
    """``[20]`` indicator of methionine and tryptophan."""
    return np.array([1.0 if aa in _OXIDISABLE else 0.0 for aa in RESTYPES],
                    dtype=np.float32)


#: Property vectors over ColabDesign's residue order. A new composition axis is
#: an entry here.
PROPERTY_VECTORS = {
    "hydrophobicity": apolar_vector,
    "charge": charge_vector,
    "oxidation": oxidation_vector,
}


def property_vector(name: str, **kwargs) -> np.ndarray:
    if name not in PROPERTY_VECTORS:
        raise KeyError(f"unknown property {name!r}; known: {sorted(PROPERTY_VECTORS)}")
    return np.asarray(PROPERTY_VECTORS[name](**kwargs), dtype=np.float32)


# --- aggregates: the quantity a band is measured on --------------------------
#
# A band axis needs two different things, and they are not always the same
# vector: the *quantity* being held inside or pushed out of a band, and the
# *direction* in residue space that moves it. For net charge the two coincide.
# For the isoelectric point they do not — pI is a root of the titration curve,
# not a linear function of composition — so the two are specified separately.

#: Bjellqvist pKa set, matching Biopython's ``IsoelectricPoint`` defaults, so the
#: value can be cross-checked against an independent implementation. Biopython
#: additionally applies a position-specific correction for the actual N- and
#: C-terminal residues; this works from composition alone, which is all a static
#: bias matrix has, so the two agree to a few hundredths of a pH unit rather
#: than exactly.
_PKA_POSITIVE = {"Nterm": 7.5, "K": 10.0, "R": 12.0, "H": 5.98}
_PKA_NEGATIVE = {"Cterm": 3.55, "D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}


def titration_charge(counts: np.ndarray, ph: float) -> float:
    """Net charge of a composition at ``ph``, including the two termini."""
    by_aa = dict(zip(RESTYPES, np.asarray(counts, dtype=np.float64), strict=False))
    total = 0.0
    for aa, pka in _PKA_POSITIVE.items():
        n = 1.0 if aa == "Nterm" else by_aa.get(aa, 0.0)
        total += n / (1.0 + 10.0 ** (ph - pka))
    for aa, pka in _PKA_NEGATIVE.items():
        n = 1.0 if aa == "Cterm" else by_aa.get(aa, 0.0)
        total -= n / (1.0 + 10.0 ** (pka - ph))
    return total


def isoelectric_point(counts: np.ndarray, **_) -> float:
    """pH at which the composition carries no net charge. Bisection, 0 to 14."""
    low, high = 0.0, 14.0
    for _iteration in range(60):
        mid = 0.5 * (low + high)
        if titration_charge(counts, mid) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def net_charge(counts: np.ndarray, ph: float = 7.4, **_) -> float:
    """Net charge of a composition, on the same vector the bias pushes along."""
    return float(np.asarray(counts, dtype=np.float32) @ charge_vector(ph=ph))


#: Aggregates a band can be measured on. Another one is an entry here.
AGGREGATES = {
    "charge": net_charge,
    "pi": isoelectric_point,
}

#: The subset of :data:`AGGREGATES` that is a *linear* function of composition,
#: mapped to the ``[20]`` vector whose dot product with the residue counts is
#: the aggregate. Only these can be tracked on a partially decoded sequence,
#: because only these have a partial sum: the isoelectric point is a root of the
#: titration curve, not a sum over residues. A band on one of these runs inside
#: the decode loop (:func:`apply_band_bias`); a band on any other aggregate is
#: measured on the sequence the backbone arrived with, which ProteinMPNN does
#: not carry forward.
RUNNING_AGGREGATE_VECTORS = {
    "charge": charge_vector,
}


def aggregate_value(name: str, counts: np.ndarray, **kwargs) -> float:
    if name not in AGGREGATES:
        raise KeyError(f"unknown aggregate {name!r}; known: {sorted(AGGREGATES)}")
    return float(AGGREGATES[name](counts, **kwargs))


def aggregate_vector(name: str, **kwargs) -> np.ndarray:
    """``[20]`` per-residue contribution to a linear aggregate."""
    if name not in RUNNING_AGGREGATE_VECTORS:
        raise KeyError(f"aggregate {name!r} is not linear in composition; "
                       f"known linear aggregates: {sorted(RUNNING_AGGREGATE_VECTORS)}")
    return np.asarray(RUNNING_AGGREGATE_VECTORS[name](**kwargs), dtype=np.float32)


#: Masking rules over the weights returned by
#: :func:`hydrophobicity.position_weights`. Each maps to a ``[L_b]`` weight.
MASK_RULES = {
    "exposed_non_interface": lambda w: w["exposure"] * (1.0 - w["interface"]),
    "non_interface": lambda w: 1.0 - w["interface"],
    "exposed": lambda w: w["exposure"],
    "buried": lambda w: 1.0 - w["exposure"],
    "interface": lambda w: w["interface"],
    "all": lambda w: np.ones_like(w["exposure"]),
}


def mask_vector(name: str, weights: dict[str, np.ndarray]) -> np.ndarray:
    if name not in MASK_RULES:
        raise KeyError(f"unknown mask rule {name!r}; known: {sorted(MASK_RULES)}")
    return np.asarray(MASK_RULES[name](weights), dtype=np.float32)


@dataclass
class BiasAxis:
    """One composition axis of the per-position bias.

    Args:
        property: key into :data:`PROPERTY_VECTORS`. The direction in residue
            space the bias pushes along.
        weight: strength in logit units. 0 disables the axis entirely.
        mask: key into :data:`MASK_RULES`.
        mode: ``"penalise"`` subtracts ``weight * mask[i] * property[a]``, so a
            high-property residue is discouraged wherever the mask is on.
            ``"band"`` measures ``aggregate`` over the binder and pushes only if
            it sits outside ``target``, in the direction that closes the gap.
            When ``aggregate`` is linear in composition (see
            :data:`RUNNING_AGGREGATE_VECTORS`) it is measured on the sequence
            being decoded and the axis is installed by :func:`apply_band_bias`
            rather than written into the static matrix.
            ``"repel_band"`` is the inverse: it pushes only if the aggregate
            sits *inside* ``target``, out through the ``prefer`` edge. It is
            measured on the sequence the backbone arrived with, because its one
            use — the isoelectric point — is not linear in composition.
            ``"profile"`` adds ``weight * mask[i] * profile[i, a]``: a
            per-position preference supplied by the caller rather than a single
            residue-space direction, and the only mode whose sign is positive,
            because a profile states what is *wanted*. ``property`` is unused
            in this mode.
        profile: ``[L_b, 20]`` per-position preference, ``"profile"`` mode
            only. Centre it yourself: a per-position constant is invisible to
            the sampler's softmax but not to a reader of the matrix.
        aggregate: key into :data:`AGGREGATES`, for the band modes. Defaults to
            ``property``. Kept separate because the quantity being banded is not
            always a linear function of composition — the isoelectric point is a
            root of the titration curve, while the bias that moves it is still
            the charge vector.
        target: ``(low, high)`` band on the aggregate, band modes only.
        scale: aggregate units at which the push saturates.
        prefer: which edge ``"repel_band"`` escapes through — ``"low"``,
            ``"high"`` or ``"nearest"``.
        property_kwargs: passed to the property-vector factory and to the
            aggregate, e.g. ``ph``.
    """

    property: str | None = None
    weight: float = 0.0
    mask: str = "exposed_non_interface"
    mode: str = "penalise"
    profile: np.ndarray | None = None
    label: str | None = None
    aggregate: str | None = None
    target: tuple[float, float] | None = None
    scale: float = 5.0
    prefer: str = "low"
    property_kwargs: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in ("penalise", "band", "repel_band", "profile"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.mode == "profile":
            if self.weight and self.profile is None:
                raise ValueError("a profile-mode axis needs a profile matrix")
            if self.profile is not None and np.asarray(self.profile).shape[-1] != 20:
                raise ValueError(
                    f"profile must be [L, 20]; got {np.asarray(self.profile).shape}")
            mask_vector(self.mask, {"exposure": np.zeros(1, np.float32),
                                    "interface": np.zeros(1, np.float32)})
            return
        if self.property is None:
            raise ValueError(f"a {self.mode} axis needs a property")
        if self.mode != "penalise":
            if self.target is None:
                raise ValueError(f"axis {self.property!r} in {self.mode} mode needs a target")
            if self.target[0] > self.target[1]:
                raise ValueError(f"axis {self.property!r} has an inverted target {self.target!r}")
            if self.prefer not in ("low", "high", "nearest"):
                raise ValueError(f"unknown prefer {self.prefer!r}")
            aggregate_value(self.aggregate or self.property, np.zeros(20, np.float32),
                            **self.property_kwargs)
        property_vector(self.property, **self.property_kwargs)
        mask_vector(self.mask, {"exposure": np.zeros(1, np.float32),
                                "interface": np.zeros(1, np.float32)})


def is_running_band(axis: BiasAxis) -> bool:
    """True if ``axis`` is a band on an aggregate tracked during decoding.

    Such an axis is installed by :func:`apply_band_bias` and is not part of the
    static matrix.
    """
    return (axis.mode == "band"
            and (axis.aggregate or axis.property) in RUNNING_AGGREGATE_VECTORS)


def build_bias_matrix(
    axes: Sequence[BiasAxis],
    weights: dict[str, np.ndarray],
    reference_onehot: np.ndarray | None = None,
) -> np.ndarray:
    """``[L_b, 20]`` additive logit bias over the binder positions.

    Args:
        axes: composition axes. Axes at weight 0 contribute nothing, so an
            all-zero configuration returns an exactly zero matrix and the
            sampler is unchanged.
        weights: ``exposure`` and ``interface``, from
            :func:`hydrophobicity.position_weights`.
        reference_onehot: ``[L_b, 20]`` one-hot of the sequence the backbone
            arrives with. ``repel_band`` axes measure their aggregate on it,
            because the isoelectric point has no partial sum to track during
            decoding. Required if any axis uses ``repel_band``.

    Raises ``ValueError`` for an axis :func:`is_running_band` accepts: its
    aggregate is measured on the sequence being decoded, so it has no entry in a
    matrix fixed before decoding starts.

    Sign convention: the matrix is added to the logits, so a negative entry
    discourages that residue at that position. A positive ``push`` lowers the
    aggregate, a negative one raises it.
    """
    L = int(np.asarray(weights["exposure"]).shape[0])
    bias = np.zeros((L, 20), dtype=np.float32)

    for axis in axes:
        if not axis.weight:
            continue
        if is_running_band(axis):
            raise ValueError(
                f"a {axis.aggregate or axis.property!r} band is measured on the "
                "sequence being decoded; install it with apply_band_bias")
        mask = mask_vector(axis.mask, weights)

        if axis.mode == "profile":
            prof = np.asarray(axis.profile, dtype=np.float32)
            if prof.shape != (L, 20):
                raise ValueError(
                    f"profile axis has shape {prof.shape}, expected {(L, 20)}")
            bias += axis.weight * mask[:, None] * prof
            continue

        prop = property_vector(axis.property, **axis.property_kwargs)

        if axis.mode == "penalise":
            push = 1.0
        else:
            if reference_onehot is None:
                raise ValueError("band-mode axis needs reference_onehot")
            counts = np.asarray(reference_onehot, np.float32).sum(0)
            value = aggregate_value(axis.aggregate or axis.property, counts,
                                    **axis.property_kwargs)
            low, high = axis.target

            if axis.mode == "band":
                gap = value - min(max(value, low), high)
            elif not (low < value < high):
                gap = 0.0                       # already outside, nothing to do
            elif axis.prefer == "low" or (axis.prefer == "nearest"
                                          and value - low <= high - value):
                gap = value - low               # walk down and out
            else:
                gap = value - high              # walk up and out

            if gap == 0.0:
                continue
            push = float(np.tanh(abs(gap) / axis.scale) * np.sign(gap))

        bias += -axis.weight * push * mask[:, None] * prop[None, :]

    return bias


# --- axis specs from advanced settings ---------------------------------------

def axes_from_settings(get) -> list[BiasAxis]:
    """Build the axis list from advanced settings, via a ``get(key, default)``.

    Every axis defaults to weight 0, so the returned list is inert unless a
    weight is set.
    """
    ph = float(get("mpnn_bias_charge_ph", 7.4))
    return [
        # Net charge first: it has the most headroom of any measured axis
        # (best-of-20 gain 3.84 elementary charges, 1.55 SD; 59% of the variance
        # free within a fixed backbone and weight set) and BindCraft has no
        # filter, loss term or control on it anywhere.
        BiasAxis(
            property="charge",
            weight=float(get("mpnn_bias_weight_charge", 0.0)),
            mask=str(get("mpnn_bias_mask_charge", "non_interface")),
            mode="band",
            target=(float(get("mpnn_bias_charge_target_low", -6.0)),
                    float(get("mpnn_bias_charge_target_high", 0.0))),
            scale=float(get("mpnn_bias_charge_scale", 5.0)),
            property_kwargs={"ph": ph},
        ),
        # Isoelectric point, pushed away from the formulation pH rather than
        # toward a target. Measured on the titration curve, moved along the
        # charge vector.
        BiasAxis(
            property="charge",
            weight=float(get("mpnn_bias_weight_pi", 0.0)),
            mask=str(get("mpnn_bias_mask_pi", "non_interface")),
            mode="repel_band",
            aggregate="pi",
            target=(float(get("mpnn_bias_pi_avoid_low", 6.4)),
                    float(get("mpnn_bias_pi_avoid_high", 8.4))),
            scale=float(get("mpnn_bias_pi_scale", 1.0)),
            prefer=str(get("mpnn_bias_pi_prefer", "low")),
        ),
        # Oxidation-prone surface M/W: mean 1.72 per delivered design, only 18%
        # of designs at zero. A single-residue property, so a static bias is the
        # whole of what it needs.
        BiasAxis(
            property="oxidation",
            weight=float(get("mpnn_bias_weight_oxidation", 0.0)),
            mask=str(get("mpnn_bias_mask_oxidation", "exposed")),
            mode="penalise",
        ),
        BiasAxis(
            property="hydrophobicity",
            weight=float(get("mpnn_bias_weight_hydrophobicity", 0.0)),
            mask=str(get("mpnn_bias_mask_hydrophobicity", "exposed_non_interface")),
            mode="penalise",
        ),
    ]


def motif_weights_from_settings(get) -> dict[str, float]:
    """Per-motif weights for the context-aware hook, all 0 by default."""
    return {
        "deamidation": float(get("mpnn_motif_weight_deamidation", 0.0)),
        "isomerisation": float(get("mpnn_motif_weight_isomerisation", 0.0)),
        "glycosylation": float(get("mpnn_motif_weight_glycosylation", 0.0)),
    }


def settings_getter(advanced_settings):
    """A uniform ``get(key, default)`` over a settings dict or dataclass."""
    if hasattr(advanced_settings, "get"):
        return lambda k, d: advanced_settings.get(k, d)
    return lambda k, d: getattr(advanced_settings, k, d)


# --- installation on a prepped MPNN model ------------------------------------

def backbone_weights(
    mpnn_model,
    binder_len: int | None = None,
    temperature: float = 0.25,
    surface_cutoff: float = 2.0,
    interface_cutoff: float = 8.0,
) -> dict[str, np.ndarray]:
    """Exposure and interface weights for the binder rows of a prepped model.

    ``mpnn_model._inputs["X"]`` is ``[L, 4, 3]`` in N, CA, C, O order, which is
    all the geometry the masks need.
    """
    X = np.asarray(mpnn_model._inputs["X"], dtype=np.float32)
    if binder_len is None:
        binder_len = int(np.asarray(mpnn_model._lengths)[-1])
    n, ca, c = X[:, 0], X[:, 1], X[:, 2]
    target_len = X.shape[0] - binder_len
    if target_len > 0:
        w = position_weights(n[-binder_len:], ca[-binder_len:], c[-binder_len:],
                             n[:target_len], ca[:target_len], c[:target_len],
                             temperature=temperature,
                             surface_cutoff=surface_cutoff,
                             interface_cutoff=interface_cutoff)
    else:
        w = position_weights(n, ca, c,
                             temperature=temperature,
                             surface_cutoff=surface_cutoff,
                             interface_cutoff=interface_cutoff)
    return {k: np.asarray(v, dtype=np.float32) for k, v in w.items()}


def binder_sequence(mpnn_model, binder_len: int | None = None) -> str:
    """The binder sequence a prepped model arrives with.

    ``_inputs["S"]`` is in ColabDesign's amino-acid order at this point --
    ``_aa_convert`` in ``colabdesign/mpnn/model.py`` translates to ProteinMPNN's
    order only when the sampler runs -- so :data:`RESTYPES` indexes it directly.
    """
    if binder_len is None:
        binder_len = int(np.asarray(mpnn_model._lengths)[-1])
    S = np.asarray(mpnn_model._inputs["S"], dtype=np.int32)[-binder_len:]
    return "".join(RESTYPES[i] for i in np.clip(S, 0, 19))


def apply_composition_bias(
    mpnn_model,
    axes: Sequence[BiasAxis],
    binder_len: int | None = None,
    temperature: float = 0.25,
    surface_cutoff: float = 2.0,
    interface_cutoff: float = 8.0,
) -> np.ndarray | None:
    """Add the composition bias to a prepped model's ``bias`` input.

    Must be called after ``prep_inputs``. The matrix is **added**, so the
    ``omit_AAs`` rows (-1e6) and the fixed-position pins (+1e7) already in
    ``bias`` keep their effect; a composition term of a few logit units cannot
    outvote either. Positions listed in ``fix_pos`` get exactly zero, because
    their residue is not being chosen.

    Axes :func:`is_running_band` accepts are skipped here and installed by
    :func:`apply_band_bias` instead.

    Returns the ``[L, 20]`` delta that was added, or ``None`` when the bias
    works out identically zero — in which case ``bias`` is not touched at all
    and sampling is the stock computation. That covers both "every axis is at
    weight 0" and "an axis is configured but currently inert", which a
    ``repel_band`` axis is whenever the design already sits where it should.
    """
    static_axes = [axis for axis in axes if not is_running_band(axis)]
    if not any(axis.weight for axis in static_axes):
        return None

    L = int(np.asarray(mpnn_model._inputs["X"]).shape[0])
    if binder_len is None:
        binder_len = int(np.asarray(mpnn_model._lengths)[-1])

    weights = backbone_weights(mpnn_model, binder_len, temperature,
                               surface_cutoff, interface_cutoff)
    S = np.asarray(mpnn_model._inputs["S"], dtype=np.int32)[-binder_len:]
    reference = np.eye(21, dtype=np.float32)[np.clip(S, 0, 20)][:, :20]

    delta = np.zeros((L, 20), dtype=np.float32)
    delta[-binder_len:] = build_bias_matrix(static_axes, weights, reference)

    fix_pos = mpnn_model._inputs.get("fix_pos")
    if fix_pos is not None:
        delta[np.asarray(fix_pos, dtype=np.int32)] = 0.0

    if not delta.any():
        return None

    mpnn_model._inputs["bias"] = np.asarray(
        mpnn_model._inputs["bias"], dtype=np.float32) + delta
    return delta


def band_specs_from_axes(
    mpnn_model,
    axes: Sequence[BiasAxis],
    binder_len: int | None = None,
    temperature: float = 0.25,
    surface_cutoff: float = 2.0,
    interface_cutoff: float = 8.0,
) -> list[dict]:
    """One ``band_bias.build_band_arrays`` description per running band in ``axes``.

    Must be called after ``prep_inputs``. Each band is measured over every
    binder position — a fixed residue still contributes to the charge being held
    — and pushed only where its mask is on, with ``fix_pos`` positions excluded
    because their residue is not being chosen.
    """
    bands = [axis for axis in axes if axis.weight and is_running_band(axis)]
    if not bands:
        return []

    L = int(np.asarray(mpnn_model._inputs["X"]).shape[0])
    if binder_len is None:
        binder_len = int(np.asarray(mpnn_model._lengths)[-1])
    weights = backbone_weights(mpnn_model, binder_len, temperature,
                               surface_cutoff, interface_cutoff)
    fix_pos = mpnn_model._inputs.get("fix_pos")

    specs = []
    for axis in bands:
        member = np.zeros(L, np.float32)
        member[-binder_len:] = 1.0
        mask = np.zeros(L, np.float32)
        mask[-binder_len:] = mask_vector(axis.mask, weights)
        if fix_pos is not None:
            mask[np.asarray(fix_pos, dtype=np.int32)] = 0.0
        specs.append({
            "member": member,
            "mask": mask,
            "value": aggregate_vector(axis.aggregate or axis.property,
                                      **axis.property_kwargs),
            "direction": property_vector(axis.property, **axis.property_kwargs),
            "low": axis.target[0],
            "high": axis.target[1],
            "scale": axis.scale,
            "weight": axis.weight,
        })
    return specs


def apply_band_bias(mpnn_model, axes: Sequence[BiasAxis], **kwargs):
    """Install the running-aggregate bands of ``axes`` on a prepped model.

    Must be called after ``prep_inputs``, and on a model built by
    :func:`make_mpnn_model` with the same axes, because the band is read inside
    the decode loop and only the patched sampler has that hook.
    ``band_bias.band_logit_bias`` states how the partially decoded sequence is
    handled.

    Returns the installed arrays, or ``None`` when no axis is a running band at
    a non-zero weight — in which case nothing is installed and sampling takes
    the stock code path.
    """
    if not any(axis.weight and is_running_band(axis) for axis in axes):
        return None
    if not hasattr(mpnn_model, "set_band_bias"):
        raise TypeError(
            "a running band needs the patched sampler; build the model with "
            "make_mpnn_model(axes=axes, ...)")

    from ..custom_design.colabdesign.mpnn.band_bias import build_band_arrays
    arrays = build_band_arrays(band_specs_from_axes(mpnn_model, axes, **kwargs))
    if arrays is None:
        return None
    mpnn_model.set_band_bias(arrays)
    return arrays


def make_mpnn_model(motif_arrays=None, axes: Sequence[BiasAxis] = (), **kwargs):
    """Build a ProteinMPNN model, patched only if an in-sampler bias is in use.

    The patched sampler is needed for a motif bias and for any axis
    :func:`is_running_band` accepts. Without either this is
    ``colabdesign.mpnn.mk_mpnn_model``, unchanged.
    """
    needs_band = any(axis.weight and is_running_band(axis) for axis in axes)
    if motif_arrays is None and not needs_band:
        from colabdesign.mpnn import mk_mpnn_model
        return mk_mpnn_model(**kwargs)

    from ..custom_design.colabdesign.mpnn import mk_biased_mpnn_model
    model = mk_biased_mpnn_model(**kwargs)
    if motif_arrays is not None:
        model.set_motif_bias(motif_arrays)
    return model


def build_motif_arrays_from_settings(get):
    """Motif arrays for :func:`make_mpnn_model`, or ``None`` if all weights are 0."""
    weights = motif_weights_from_settings(get)
    if not any(weights.values()):
        return None
    from ..custom_design.colabdesign.mpnn.motif_bias import build_motif_arrays, resolve_motifs
    return build_motif_arrays(resolve_motifs(weights))


def describe(axes: Iterable[BiasAxis], motif_weights: dict[str, float]) -> str:
    """One-line summary of what is switched on, for the run log."""
    parts = [f"{a.label or a.aggregate or a.property}(w={a.weight:g},{a.mask})"
             for a in axes if a.weight]
    parts += [f"motif:{k}(w={v:g})" for k, v in motif_weights.items() if v]
    return ", ".join(parts) if parts else "none"
