"""No weight without a callback that produces it.

This held the ``add_*_metric`` search-direction contract. Every term that did
that dance was a structural developability term and they are all gone, so only
the invariant the old bug violated is kept.
"""

import pytest

pytest.importorskip("jax")
# load_module("loss_functions") reaches the complete ColabDesign library at import time.
pytest.importorskip("colabdesign")

from conftest import FakeAFModel, fake_complex, load_module

RG_WEIGHT = 0.3


@pytest.fixture(name="loss_functions")
def _loss_functions():
    return load_module("loss_functions")


def test_every_weighted_key_is_still_produced(loss_functions):
    model = FakeAFModel()
    loss_functions.add_rg_loss(model, RG_WEIGHT)
    loss_functions.add_helix_loss(model, -0.3)
    loss_functions.add_termini_distance_loss(model, 0.1)

    outputs, seq, _ = fake_complex()
    _, losses = model._model(outputs, seq)

    weighted = {k for k, v in model.opt["weights"].items() if v}
    assert {"rg", "helix", "NC"} <= weighted
    missing = weighted - set(losses)
    assert not missing, f"weighted but produced by no callback: {sorted(missing)}"


def test_a_weight_zero_metric_does_not_remove_another_terms_callback(loss_functions):
    """The shape of the old bug, against the registrations that remain."""
    model = FakeAFModel()
    loss_functions.add_rg_loss(model, RG_WEIGHT)
    # the function OBJECT, not its name: the callbacks share names
    rg_callback = model._callbacks["model"]["loss"][0]

    loss_functions.add_actifptm_metric(model)
    loss_functions.add_interface_metrics(model)

    assert rg_callback in model._callbacks["model"]["loss"]
    assert model.opt["weights"]["rg"] == RG_WEIGHT
