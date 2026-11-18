"""Adapter from advanced settings to the nudgeMPNN terms.

``nudgempnn_terms`` names any of ``hyd``, ``ox``, ``chg``, ``mot`` and ``esm``
and is empty by default. ``docs/nudgempnn.md`` says what each one does.
"""

import os

TERMS_KEY = "nudgempnn_terms"
WEIGHT_KEY = "nudgempnn_weight_{term}"
MOTIF_WEIGHT_KEY = "nudgempnn_motif_weight_{name}"


def settings_getter(advanced_settings):
    """A uniform ``get(key, default)`` over a settings dict or dataclass."""
    if hasattr(advanced_settings, "get"):
        return lambda k, d: advanced_settings.get(k, d)
    return lambda k, d: getattr(advanced_settings, k, d)


def terms_from_settings(get) -> list:
    """The terms named in ``nudgempnn_terms``. An unknown one raises, rather
    than silently switching nothing on."""
    from nudgempnn import TERMS

    raw = get(TERMS_KEY, "") or ""
    terms = [t.strip() for t in str(raw).replace(" ", ",").split(",") if t.strip()]
    unknown = [t for t in terms if t not in TERMS]
    if unknown:
        raise ValueError(
            f"{TERMS_KEY} names unknown term(s) {unknown}; "
            f"known: {sorted(TERMS)}")
    seen = []
    for t in terms:                       # order-preserving, duplicates dropped
        if t not in seen:
            seen.append(t)
    return seen


def weights_from_settings(get, terms=None) -> dict:
    """Per-term weights: the measured value unless a setting overrides it.
    ``esm`` has none, so it appears only once given one."""
    from nudgempnn import MEASURED_WEIGHTS

    terms = terms if terms is not None else terms_from_settings(get)
    weights = {}
    for term in terms:
        override = get(WEIGHT_KEY.format(term=term), None)
        if override is not None:
            weights[term] = float(override)
        elif term in MEASURED_WEIGHTS:
            weights[term] = float(MEASURED_WEIGHTS[term])
    return weights


def geometry_from_settings(get) -> dict:
    """The three masking-geometry knobs, as :mod:`nudgempnn.geometry` names them."""
    from nudgempnn.geometry import INTERFACE_CUTOFF, MASK_TEMPERATURE, SURFACE_CUTOFF

    return {
        "temperature": float(get("nudgempnn_temperature", MASK_TEMPERATURE)),
        "surface_cutoff": float(get("nudgempnn_surface_cutoff", SURFACE_CUTOFF)),
        "interface_cutoff": float(get("nudgempnn_interface_cutoff",
                                      INTERFACE_CUTOFF)),
    }


def esm_kwargs_from_settings(get) -> dict:
    """Everything :func:`nudgempnn.esm.esm_axis` takes beyond the weight."""
    from nudgempnn.esm import DEFAULT_MODEL, LOGP_FLOOR

    return {
        "model_name": str(get("nudgempnn_esm_model", DEFAULT_MODEL)),
        "weights_dir": (get("nudgempnn_esm_weights_dir", None)
                        or os.environ.get("NUDGEMPNN_ESM2_DIR")),
        "dtype": str(get("nudgempnn_esm_dtype", "float32")),
        "mode": str(get("nudgempnn_esm_mode", "masked_full")),
        "mask": str(get("nudgempnn_esm_mask", "all")),
        "floor": float(get("nudgempnn_esm_floor", LOGP_FLOOR)),
    }


def axes_from_settings(get, mpnn_model=None, binder_len=None) -> list:
    """The configured bias axes, empty when no term is named.

    ``mpnn_model`` is read only for ``esm``; without one ``esm`` is left out,
    which is what the pre-``prep_inputs`` call that picks the sampler wants.
    """
    from nudgempnn import axes_for_terms

    terms = terms_from_settings(get)
    if mpnn_model is None:
        terms = [t for t in terms if t != "esm"]
    if not terms:
        return []

    weights = weights_from_settings(get, terms)
    kwargs = {}
    if "esm" in terms:
        kwargs["esm_kwargs"] = esm_kwargs_from_settings(get)
        if weights.get("esm"):
            from nudgempnn.sampler import design_sequence

            kwargs["esm_sequence"] = design_sequence(mpnn_model, binder_len)

    return axes_for_terms([t for t in terms if t != "mot"],
                          weights=weights, **kwargs)


def motif_weights_from_settings(get) -> dict:
    """Per-class motif weights, or ``{}`` when ``mot`` is not switched on."""
    from nudgempnn import measured_motif_weights

    if "mot" not in terms_from_settings(get):
        return {}

    weights = weights_from_settings(get, ["mot"])
    base = measured_motif_weights(weights.get("mot"))
    return {name: float(get(MOTIF_WEIGHT_KEY.format(name=name), default))
            for name, default in base.items()}


def build_motif_arrays_from_settings(get):
    """Decode-loop motif arrays, or ``None`` when every class is at weight 0."""
    from nudgempnn import build_motif_arrays, resolve_motifs

    weights = motif_weights_from_settings(get)
    if not any(weights.values()):
        return None
    return build_motif_arrays(resolve_motifs(weights))


# --- the package's install path, re-exported so callers import one module ----

def make_mpnn_model(motif_arrays=None, axes=(), **kwargs):
    """ProteinMPNN, patched only when a term needs the decode loop."""
    from nudgempnn.sampler import make_mpnn_model as _make

    return _make(axes=axes, motif_arrays=motif_arrays, **kwargs)


def apply_composition_bias(mpnn_model, axes, **kwargs):
    """Add the static bias to a prepped model's ``bias`` input. Returns the
    ``[L, 20]`` delta, or ``None`` when it is identically zero."""
    from nudgempnn.sampler import apply_composition_bias as _apply

    return _apply(mpnn_model, axes, **kwargs)


def apply_band_bias(mpnn_model, axes, **kwargs):
    """Install the running-aggregate bands of ``axes`` on a prepped model."""
    from nudgempnn.sampler import apply_band_bias as _apply

    return _apply(mpnn_model, axes, **kwargs)


def describe(axes=(), motif_weights=None) -> str:
    """One-line summary of what is switched on, for the run log."""
    from nudgempnn import describe as _describe

    return _describe(axes, motif_weights)


def install(mpnn_model, get, binder_len=None, quiet=False):
    """Install every configured term on a prepped model -> (axes, delta, bands).
    ``mot`` is set when the model is built, not here, but is logged."""
    terms = terms_from_settings(get)
    if not terms:
        return [], None, []

    axes = axes_from_settings(get, mpnn_model, binder_len)
    kwargs = dict(geometry_from_settings(get))
    if binder_len is not None:
        # the package calls it the designed chain; this repository, the binder
        kwargs["design_len"] = binder_len
    delta = apply_composition_bias(mpnn_model, axes, **kwargs) if axes else None
    bands = apply_band_bias(mpnn_model, axes, **kwargs) if axes else []
    if not quiet:
        print("nudgeMPNN bias: "
              + describe(axes, motif_weights_from_settings(get)))
    return axes, delta, bands


__all__ = [
    "MOTIF_WEIGHT_KEY", "TERMS_KEY", "WEIGHT_KEY", "apply_band_bias",
    "apply_composition_bias", "axes_from_settings",
    "build_motif_arrays_from_settings", "describe", "esm_kwargs_from_settings",
    "geometry_from_settings", "install", "make_mpnn_model",
    "motif_weights_from_settings", "settings_getter", "terms_from_settings",
    "weights_from_settings",
]
