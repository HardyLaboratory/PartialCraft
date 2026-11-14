"""Zero weight changes nothing, bit for bit, for the four hallucination terms.

The battery itself lives in :mod:`tests.zero_weight_parity`; this file
registers the terms it runs on. Each term in :data:`TERMS` is parametrised over
every check in ``zero_weight_parity.CHECKS``, so a new term added here is
covered by the whole battery and a new check added there covers every term.

The ProteinMPNN side of the same guarantee lives in
``tests/test_mpnn_sampler_parity.py`` and ``tests/test_esm_mpnn_bias.py``,
where it is asserted against the real sampler.
"""

import pytest
import zero_weight_parity as zwp
from conftest import load_module
from zero_weight_parity import CHECKS, Term

HOTSPOT = [2, 3, 4, 17]


def _terms():
    sap = load_module("sap_loss")
    epi = load_module("epitope_loss")
    bur = load_module("burial_losses")
    occ = load_module("interface_occupancy")
    return [
        Term("sap",
             lambda m, w: sap.add_sap_loss(m, weight=w),
             ("sap", "sap_max", "sap_max_ni", "sap_total", "sap_iface")),
        Term("off_epitope",
             lambda m, w: epi.add_off_epitope_loss(m, weight=w, hotspot=HOTSPOT),
             ("off_epitope", "strict_off_epitope", "soft_contacts")),
        Term("buried_unsat",
             lambda m, w: bur.add_buried_unsat_loss(m, weight=w),
             ("buried_unsat", "bup_count", "bup_per_res")),
        Term("cavity",
             lambda m, w: bur.add_core_packing_loss(m, weight=w),
             ("cavity", "core_density", "n_core")),
        Term("interface_occupancy",
             lambda m, w: occ.add_interface_occupancy_loss(m, weight=w),
             ("interface_occupancy_deficit", "interface_occupancy",
              "interface_size")),
    ]


TERMS = sorted(_terms(), key=lambda t: t.name)


@pytest.mark.parametrize("check", sorted(CHECKS))
@pytest.mark.parametrize("term", TERMS, ids=str)
def test_zero_weight_parity(term, check):
    CHECKS[check](term)


def test_all_terms_together_stay_inert_to_within_one_ulp():
    zwp.check_co_registration_parity(TERMS)


def test_no_two_terms_register_the_same_key():
    seen = {}
    for term in TERMS:
        for key in term.keys:
            assert key not in seen, (
                f"{key!r} is registered by {seen[key]} and {term}")
            seen[key] = term.name


def test_the_default_settings_switch_every_term_off():
    """The stock advanced settings must register nothing at all, so a run that
    has never heard of these terms is untouched."""
    from src.config.settings import AdvancedSettings

    defaults = AdvancedSettings.__dataclass_fields__
    for term in ("sap", "off_epitope", "buried_unsat", "core_packing",
                 "interface_occupancy"):
        assert defaults[f"use_{term}_loss"].default is False
        assert defaults[f"use_{term}_metric"].default is False
        assert defaults[f"weights_{term}"].default == 0.0
    assert defaults["mpnn_bias_weight_esm"].default == 0.0
