"""The settings adapter: advanced settings in, nudgeMPNN's terms out.

Loaded standalone through ``conftest``, since ``src/design/__init__.py``
reaches PyRosetta.
"""

import numpy as np
import pytest
from conftest import load_module

pytest.importorskip("nudgempnn")


@pytest.fixture(name="nb", scope="module")
def _nb():
    return load_module("nudgempnn_bias")


def _get(**settings):
    return lambda k, d: settings.get(k, d)


# --- off is off -------------------------------------------------------------

def test_nothing_named_is_nothing_built(nb):
    get = _get()
    assert nb.terms_from_settings(get) == []
    assert nb.axes_from_settings(get) == []
    assert nb.build_motif_arrays_from_settings(get) is None
    assert nb.motif_weights_from_settings(get) == {}


def test_an_empty_term_string_is_off(nb):
    assert nb.terms_from_settings(_get(nudgempnn_terms="")) == []
    assert nb.terms_from_settings(_get(nudgempnn_terms="   ")) == []


def test_the_adapter_reads_a_settings_dataclass_too(nb):
    from src.config.settings import AdvancedSettings

    settings = AdvancedSettings()
    settings.nudgempnn_terms = "hyd"
    get = nb.settings_getter(settings)
    assert nb.terms_from_settings(get) == ["hyd"]

    get = nb.settings_getter({"nudgempnn_terms": "hyd"})
    assert nb.terms_from_settings(get) == ["hyd"]


# --- the term list ----------------------------------------------------------

def test_a_misspelled_term_is_refused_not_ignored(nb):
    with pytest.raises(ValueError, match="unknown term"):
        nb.terms_from_settings(_get(nudgempnn_terms="hdy"))


def test_the_refusal_names_the_known_terms(nb):
    with pytest.raises(ValueError, match="hyd"):
        nb.terms_from_settings(_get(nudgempnn_terms="hydrophobicity"))


def test_terms_may_be_separated_by_commas_or_spaces(nb):
    assert nb.terms_from_settings(_get(nudgempnn_terms="hyd, ox")) == ["hyd", "ox"]
    assert nb.terms_from_settings(_get(nudgempnn_terms="hyd ox")) == ["hyd", "ox"]


def test_a_repeated_term_is_not_applied_twice(nb):
    assert nb.terms_from_settings(_get(nudgempnn_terms="hyd,hyd")) == ["hyd"]


# --- weights ----------------------------------------------------------------

def test_a_term_takes_the_weight_it_was_validated_at(nb):
    from nudgempnn import MEASURED_WEIGHTS

    weights = nb.weights_from_settings(_get(nudgempnn_terms="hyd,ox,chg,mot"))
    assert weights == {k: MEASURED_WEIGHTS[k] for k in ("hyd", "ox", "chg", "mot")}


def test_a_weight_override_is_honoured(nb):
    weights = nb.weights_from_settings(
        _get(nudgempnn_terms="hyd", nudgempnn_weight_hyd=1.5))
    assert weights == {"hyd": 1.5}


def test_an_override_of_zero_is_honoured_not_treated_as_unset(nb):
    weights = nb.weights_from_settings(
        _get(nudgempnn_terms="hyd", nudgempnn_weight_hyd=0.0))
    assert weights == {"hyd": 0.0}


def test_the_axes_carry_the_measured_weights(nb):
    axes = nb.axes_from_settings(_get(nudgempnn_terms="hyd,ox"))
    assert [a.name for a in axes] == ["hyd", "ox"]
    assert [a.weight for a in axes] == [3.0, 3.0]


def test_mot_is_not_an_axis(nb):
    assert nb.axes_from_settings(_get(nudgempnn_terms="mot")) == []


# --- the motif kernel -------------------------------------------------------

def test_mot_builds_the_decode_loop_arrays(nb):
    arrays = nb.build_motif_arrays_from_settings(_get(nudgempnn_terms="mot"))
    assert arrays is not None


def test_mot_weights_default_to_the_measured_weight_for_every_class(nb):
    weights = nb.motif_weights_from_settings(_get(nudgempnn_terms="mot"))
    assert set(weights) == {"deamidation", "isomerisation", "glycosylation"}
    assert set(weights.values()) == {2.0}


def test_a_single_motif_class_can_be_silenced(nb):
    weights = nb.motif_weights_from_settings(
        _get(nudgempnn_terms="mot", nudgempnn_motif_weight_glycosylation=0.0))
    assert weights["glycosylation"] == 0.0
    assert weights["deamidation"] == 2.0


def test_silencing_every_class_builds_no_arrays(nb):
    get = _get(nudgempnn_terms="mot",
               nudgempnn_motif_weight_deamidation=0.0,
               nudgempnn_motif_weight_isomerisation=0.0,
               nudgempnn_motif_weight_glycosylation=0.0)
    assert nb.build_motif_arrays_from_settings(get) is None


def test_no_motif_arrays_when_mot_is_not_named(nb):
    get = _get(nudgempnn_terms="hyd", nudgempnn_motif_weight_deamidation=5.0)
    assert nb.build_motif_arrays_from_settings(get) is None, (
        "a motif weight must not switch the kernel on by itself; the term list does")


# --- esm --------------------------------------------------------------------

def test_esm_without_a_weight_is_refused(nb):
    with pytest.raises(ValueError, match="no measured weight"):
        nb.axes_from_settings(_get(nudgempnn_terms="esm"), mpnn_model=object())


def test_esm_is_left_out_before_prep_inputs(nb):
    axes = nb.axes_from_settings(
        _get(nudgempnn_terms="hyd,esm", nudgempnn_weight_esm=1.0))
    assert [a.name for a in axes] == ["hyd"]


def test_a_weighted_esm_says_how_to_get_the_checkpoint(nb):
    """A missing conversion has to say what to run, not fail inside jax."""
    get = _get(nudgempnn_terms="esm", nudgempnn_weight_esm=1.0,
               nudgempnn_esm_weights_dir="/nonexistent-conversion")
    with pytest.raises(FileNotFoundError, match=r"nudgempnn\.esm\.convert"):
        nb.axes_from_settings(get, mpnn_model=_SequencelessModel())


def test_esm_at_weight_zero_runs_no_model(nb):
    axes = nb.axes_from_settings(
        _get(nudgempnn_terms="esm", nudgempnn_weight_esm=0.0),
        mpnn_model=_SequencelessModel())
    assert [a.weight for a in axes] == [0.0]


def test_the_esm_settings_reach_the_package(nb):
    kwargs = nb.esm_kwargs_from_settings(
        _get(nudgempnn_esm_model="esm2_t12_35M_UR50D",
             nudgempnn_esm_mode="unmasked",
             nudgempnn_esm_mask="exposed",
             nudgempnn_esm_floor=-4.0,
             nudgempnn_esm_weights_dir="/somewhere"))
    assert kwargs["model_name"] == "esm2_t12_35M_UR50D"
    assert kwargs["mode"] == "unmasked"
    assert kwargs["mask"] == "exposed"
    assert kwargs["floor"] == -4.0
    assert kwargs["weights_dir"] == "/somewhere"


class _SequencelessModel:
    """Enough of a prepped model for ``design_sequence`` to work; all alanine."""

    def __init__(self, length=8):
        self._lengths = [0, length]
        self._inputs = {"S": np.zeros(length, dtype=np.int32)}


# --- geometry ---------------------------------------------------------------

def test_the_geometry_defaults_are_the_packages_own(nb):
    from nudgempnn.geometry import INTERFACE_CUTOFF, MASK_TEMPERATURE, SURFACE_CUTOFF

    geometry = nb.geometry_from_settings(_get())
    assert geometry == {"temperature": MASK_TEMPERATURE,
                        "surface_cutoff": SURFACE_CUTOFF,
                        "interface_cutoff": INTERFACE_CUTOFF}


def test_the_geometry_can_be_overridden(nb):
    geometry = nb.geometry_from_settings(
        _get(nudgempnn_temperature=0.5, nudgempnn_surface_cutoff=3.0,
             nudgempnn_interface_cutoff=10.0))
    assert geometry == {"temperature": 0.5, "surface_cutoff": 3.0,
                        "interface_cutoff": 10.0}


# --- the log line -----------------------------------------------------------

def test_describe_names_every_term_that_is_on(nb):
    get = _get(nudgempnn_terms="hyd,mot")
    line = nb.describe(nb.axes_from_settings(get),
                       nb.motif_weights_from_settings(get))
    assert "hyd" in line
    assert "motif:deamidation" in line


def test_install_writes_nothing_when_no_term_is_named(nb):
    axes, delta, bands = nb.install(object(), _get())
    assert axes == [] and delta is None and bands == []
