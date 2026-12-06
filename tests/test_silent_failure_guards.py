"""Two ways the pipeline used to report a good result it had not measured.

Each produced a run that completed normally, wrote plausible numbers and was
wrong: a misspelled switch left a term off, and a failed measurement averaged as
a perfect score. Neither raised, and neither showed up in the outputs.

A third, a soft mask that turned the SAP term into a measure of distance from
the target, went with the structural loss terms.
"""

import pytest

from src.config.settings import AdvancedSettings, TargetSettings
from src.utils.dataframe_manager import DataFrameManager

#: The three keys every TargetSettings needs, so a test can vary only the fourth.
MINIMAL_TARGET = {"design_path": "/tmp/t", "starting_pdb": "t.pdb", "chains": "A",
                  "lengths": [65, 150]}

# ------------------------------------------- a misspelled key left the term off

def test_an_unknown_advanced_setting_is_rejected():
    with pytest.raises(ValueError, match="does not define"):
        AdvancedSettings.from_dict({"nudgempnn_term": "hyd", "nudgempnn_weight_hyd": 1.5})


def test_the_rejection_suggests_the_key_that_was_meant():
    with pytest.raises(ValueError, match="nudgempnn_terms"):
        AdvancedSettings.from_dict({"nudgempnn_term": "hyd"})


def test_a_retired_key_says_what_replaced_it_rather_than_guessing():
    """A key that was real once would load cleanly and steer nothing, so a
    near-miss suggestion would mislead."""
    with pytest.raises(ValueError, match="nudgempnn_terms"):
        AdvancedSettings.from_dict({"use_sap_loss": True})


def test_every_unknown_key_is_named_not_just_the_first():
    with pytest.raises(ValueError) as excinfo:
        AdvancedSettings.from_dict({"bogus_one": 1, "bogus_two": 2})
    message = str(excinfo.value)
    assert "bogus_one" in message and "bogus_two" in message


def test_a_valid_settings_dict_still_loads():
    settings = AdvancedSettings.from_dict({"nudgempnn_terms": "hyd,mot",
                                           "nudgempnn_weight_hyd": 1.5})
    assert settings.nudgempnn_terms == "hyd,mot"
    assert settings.nudgempnn_weight_hyd == 1.5


def test_an_empty_settings_dict_still_loads():
    """A settings file carries only the keys it changes."""
    assert AdvancedSettings.from_dict({}).nudgempnn_terms == ""


# ------------------------------------- a target key that was accepted and read by nothing

@pytest.mark.parametrize("key, value", [("loops", [1, 2, 1]), ("order", [0, 1, 2])])
def test_a_retired_target_key_is_refused_and_names_its_replacement(key, value):
    """Both reached TrajectorySettings and were never read again, so a file setting
    them described a topology the run did not build."""
    with pytest.raises(ValueError, match=r"length_adjustments|positions"):
        TargetSettings.from_dict({**MINIMAL_TARGET, key: value})


def test_an_unknown_target_key_is_rejected():
    with pytest.raises(ValueError, match="does not define"):
        TargetSettings.from_dict({**MINIMAL_TARGET, "postions": "1-9"})


def test_the_target_rejection_suggests_the_key_that_was_meant():
    with pytest.raises(ValueError, match="positions"):
        TargetSettings.from_dict({**MINIMAL_TARGET, "postions": "1-9"})


def test_a_valid_target_settings_dict_still_loads():
    settings = TargetSettings.from_dict(
        {**MINIMAL_TARGET, "design_mode": "partial", "binder_chain": "A",
         "positions": "1-9,11-20", "length_adjustments": [2]})
    assert settings.positions == "1-9,11-20"
    assert settings.length_adjustments == [2]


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
