"""Three ways the pipeline used to report a good result it had not measured.

Each of these produced a run that completed normally, wrote plausible numbers and
was wrong: a misspelled switch left a term off, a failed measurement averaged as a
perfect score, and a soft mask turned the SAP term into a measure of distance from
the target. None of them raised, and none showed up in the outputs.
"""

import numpy as np
import pytest
from conftest import load_module

from src.config.settings import AdvancedSettings
from src.utils.dataframe_manager import DataFrameManager

jnp = pytest.importorskip("jax.numpy")

# src/design/__init__.py imports the PyRosetta-backed designer, so the module is
# loaded through the synthetic package conftest provides, as the other SAP tests do.
_sap = load_module("sap_loss")
soft_max, SOFTMAX_TEMP = _sap.soft_max, _sap.SOFTMAX_TEMP


# ------------------------------------------- a misspelled key left the term off

def test_an_unknown_advanced_setting_is_rejected():
    with pytest.raises(ValueError, match="does not define"):
        AdvancedSettings.from_dict({"use_sap_los": True, "weights_sap": 1.5})


def test_the_rejection_suggests_the_key_that_was_meant():
    with pytest.raises(ValueError, match="use_sap_loss"):
        AdvancedSettings.from_dict({"use_sap_los": True})


def test_every_unknown_key_is_named_not_just_the_first():
    with pytest.raises(ValueError) as excinfo:
        AdvancedSettings.from_dict({"bogus_one": 1, "bogus_two": 2})
    message = str(excinfo.value)
    assert "bogus_one" in message and "bogus_two" in message


def test_a_valid_settings_dict_still_loads():
    settings = AdvancedSettings.from_dict({"weights_sap": 1.5, "use_sap_loss": True})
    assert settings.weights_sap == 1.5 and settings.use_sap_loss is True


def test_an_empty_settings_dict_still_loads():
    """A settings file carries only the keys it changes."""
    assert AdvancedSettings.from_dict({}).use_sap_loss is False


# ------------------------------- a failed measurement averaged as a perfect score

def test_a_failed_measurement_is_left_out_of_the_average():
    """None used to become 0.0, i.e. a perfect RMSD."""
    averages = DataFrameManager.calculate_averages(
        {1: {"Binder_RMSD": None}, 2: {"Binder_RMSD": 9.8}})
    assert averages["Binder_RMSD"] == 9.8


def test_a_model_missing_the_key_does_not_halve_the_average():
    """The divisor used to be every model, not the contributing ones."""
    averages = DataFrameManager.calculate_averages(
        {1: {"Binder_RMSD": 5.0}, 2: {}})
    assert averages["Binder_RMSD"] == 5.0


def test_a_statistic_no_model_reported_is_none_not_zero():
    averages = DataFrameManager.calculate_averages(
        {1: {"Binder_RMSD": None}, 2: {"Binder_RMSD": None}})
    assert averages["Binder_RMSD"] is None


def test_the_biased_average_would_have_passed_a_filter_the_truth_fails():
    """default_filters.json gates Average_Binder_RMSD at 3.5, lower passing."""
    threshold = 3.5
    averaged = DataFrameManager.calculate_averages(
        {1: {"Binder_RMSD": 5.0}, 2: {}})["Binder_RMSD"]
    biased = (5.0 + 0) / 2          # what the old code returned
    assert biased <= threshold, "the old average passed the filter"
    assert averaged > threshold, (
        "a design whose only measured RMSD is 5.0 A must fail a 3.5 A filter")


def test_an_ordinary_average_is_unchanged():
    averages = DataFrameManager.calculate_averages(
        {1: {"Binder_RMSD": 4.0}, 2: {"Binder_RMSD": 6.0}})
    assert averages["Binder_RMSD"] == 5.0


def test_interface_aas_average_over_contributing_models():
    averages = DataFrameManager.calculate_averages(
        {1: {"InterfaceAAs": {"A": 2, "L": 4}}, 2: {"InterfaceAAs": {"A": 4, "L": 8}}},
        handle_aa=True)
    assert averages["InterfaceAAs"] == {"A": 3.0, "L": 6.0}


# ------------------------------------- a soft mask made SAP measure the wrong thing

def _decaying_interface(length, peak=2.5e-3, centre=5, scale=8.0):
    """Continuous interface weight: small everywhere, nothing actually in contact."""
    return jnp.array([peak * np.exp(-abs(i - centre) / scale) for i in range(length)])


def test_the_masked_soft_max_finds_the_worst_unmasked_value():
    """It used to return the value at argmin(mask), whatever its size."""
    sap = np.full(60, 0.2)
    sap[30] = 3.0
    iface = _decaying_interface(60)
    got = float(soft_max(jnp.array(sap), SOFTMAX_TEMP, 1.0 - iface))
    assert got == pytest.approx(3.0, abs=1e-3)


def test_masking_by_a_mask_that_never_reaches_one_still_finds_the_maximum():
    """sap_iface's mask is interface_weight itself, which tops out below 1.

    The mask is thresholded at 0.5 -- the sigmoid's midpoint, i.e. the cutoff
    distance -- so the residues at 0.30 and 0.10 are not interface residues and
    their SAP is not what this reports, however large. Of the three that are, the
    largest is 1.0. Under the old form the answer was the SAP of argmax(iface).
    """
    sap = np.full(60, 0.2)
    sap[40], sap[42], sap[44] = 1.0, 3.0, 5.0
    iface = np.zeros(60)
    iface[40:45] = [0.96, 0.80, 0.55, 0.30, 0.10]
    got = float(soft_max(jnp.array(sap), 0.02, jnp.array(iface)))
    assert got == pytest.approx(3.0, abs=1e-3), "the largest among the kept three"


def test_a_masked_out_residue_cannot_be_the_maximum():
    sap = np.array([0.2, 9.0, 0.5])
    mask = jnp.array([1.0, 0.0, 1.0])
    got = float(soft_max(jnp.array(sap), 0.02, mask))
    assert got == pytest.approx(0.5, abs=1e-3)


def test_the_unmasked_form_is_unchanged():
    """The recorded agreement was measured on this path; it must not move."""
    sap = np.full(60, 0.2)
    sap[30] = 3.0
    assert float(soft_max(jnp.array(sap), SOFTMAX_TEMP)) == pytest.approx(3.0, abs=1e-3)


def test_the_result_is_bounded_by_the_true_maximum():
    rng = np.random.default_rng(0)
    for _ in range(10):
        x = rng.uniform(0, 5, size=40)
        mask = jnp.array(rng.uniform(0, 1, size=40))
        assert float(soft_max(jnp.array(x), SOFTMAX_TEMP, mask)) <= x.max() + 1e-5


def test_an_empty_mask_gives_zero_rather_than_nan():
    """A NaN would survive multiplication by a zero loss weight."""
    got = float(soft_max(jnp.array(np.full(20, 0.3)), SOFTMAX_TEMP, jnp.zeros(20)))
    assert got == 0.0 and not np.isnan(got)


def test_the_gradient_is_finite_through_a_soft_mask():
    import jax

    sap = jnp.array(np.linspace(0.1, 2.0, 30))
    mask = jnp.array(np.linspace(0.0, 1.0, 30))
    grad = jax.grad(lambda x: soft_max(x, SOFTMAX_TEMP, mask))(sap)
    assert bool(jnp.isfinite(grad).all())
