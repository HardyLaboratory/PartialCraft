"""Every shipped advanced-settings file has to mean what it says.

``AdvancedSettings.from_dict`` rejects a key it does not define, so a *misspelt* key
cannot reach a run silently. A key that was once real and has since stopped being read
is the same failure with none of the protection: it is spelled correctly, it loads
cleanly, and the run proceeds with the value ignored.

That is not hypothetical. ``partial_weights`` was how a partial run's ``i_con`` was set,
because ``_prep_partial_binder`` installed its own weights and the ``weights_*`` keys
never reached the partial path. #57 fixed that at the source and ``partial_weights``
stopped being read; the three ``*_ifaceMax_v3.json`` configs went on asking for
``i_con: 0.5`` and silently ran at ``weights_con_inter: 0.15`` instead -- a 3.3x weaker
interface-contact weight than the config was designed and documented with, in the file
the commit that added it names as the one to start from.

These tests close that gap from both ends: a retired key cannot sit in a shipped config,
and every shipped config has to survive the loader that a run puts it through.
"""

import glob
import json
import os

import pytest
from conftest import REPO_ROOT

from src.config.settings import RETIRED_SETTINGS, AdvancedSettings

ADVANCED_DIR = os.path.join(REPO_ROOT, "settings_advanced")


def _configs():
    return sorted(glob.glob(os.path.join(ADVANCED_DIR, "**", "*.json"), recursive=True))


def _ids(paths):
    return [os.path.relpath(p, ADVANCED_DIR) for p in paths]


CONFIGS = _configs()


def test_there_are_configs_to_check():
    assert CONFIGS, f"no advanced-settings files found under {ADVANCED_DIR}"


@pytest.mark.parametrize("path", CONFIGS, ids=_ids(CONFIGS))
def test_a_shipped_config_loads(path):
    """The loader a run uses, on the files a run is pointed at."""
    with open(path) as handle:
        data = json.load(handle)
    AdvancedSettings.from_dict(data)


@pytest.mark.parametrize("path", CONFIGS, ids=_ids(CONFIGS))
def test_a_shipped_config_names_no_retired_key(path):
    """A retired key in a shipped config is a request the run will not honour."""
    with open(path) as handle:
        data = json.load(handle)
    retired = sorted(set(data) & set(RETIRED_SETTINGS))
    assert retired == [], (
        f"{os.path.relpath(path, REPO_ROOT)} sets {retired}, which nothing reads. "
        f"Express the intent with a live key: "
        + "; ".join(f"{key} -- {RETIRED_SETTINGS[key]}" for key in retired)
    )


#: The interface-first partial configs, and the i_con each is meant to run. v3 drives
#: i-pTM and v2 drives actifpTM; the pair is a two-arm comparison, so the weights have
#: to stay as the arms were specified.
IFACE_MAX_I_CON = {
    "partial_4stage_ifaceMax_v3.json": 0.5,
    "partial_greedy_ifaceMax_v3.json": 0.5,
    "partial_mcmc_ifaceMax_v3.json": 0.5,
    "partial_4stage_ifaceMax_v2.json": 0.15,
    "partial_greedy_ifaceMax_v2.json": 0.15,
    "partial_mcmc_ifaceMax_v2.json": 0.15,
}


@pytest.mark.parametrize("name,expected", sorted(IFACE_MAX_I_CON.items()))
def test_the_iface_max_configs_request_their_i_con_through_the_live_key(name, expected):
    path = os.path.join(ADVANCED_DIR, "partial", name)
    with open(path) as handle:
        data = json.load(handle)
    settings = AdvancedSettings.from_dict(data)
    assert settings.weights_con_inter == expected, (
        f"{name} runs i_con at {settings.weights_con_inter}, not {expected}. "
        "weights_con_inter is the only key that reaches the partial path's i_con."
    )


def test_the_two_arms_still_differ_in_i_con():
    """v2 and v3 were specified as different interface-contact weights.

    While ``partial_weights`` was being ignored they ran at the same ``i_con`` and
    differed only in ``loss_objective``, which is not the comparison either file
    describes.
    """
    def con_inter(name):
        with open(os.path.join(ADVANCED_DIR, "partial", name)) as handle:
            return AdvancedSettings.from_dict(json.load(handle)).weights_con_inter

    for stem in ("partial_4stage_ifaceMax", "partial_greedy_ifaceMax",
                 "partial_mcmc_ifaceMax"):
        assert con_inter(f"{stem}_v2.json") != con_inter(f"{stem}_v3.json"), (
            f"{stem} v2 and v3 now run the same i_con"
        )
