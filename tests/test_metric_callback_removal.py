"""A weight-0 metric must drop its own loss callback, not someone else's.

``add_*_metric`` registers the full loss term at weight 0, pops the loss key and
then removes the loss callback it just added, leaving only the metrics. Seven
modules under ``src/design`` give their inner callback the same name,
``loss_fn``, so the one to remove is the **last** match, not the first.

``add_surface_hydrophobicity_metric`` searched forwards. ``add_rg_loss`` is
registered before it on both design paths, and its inner callback is also called
``loss_fn``, so enabling the metric deleted the radius-of-gyration penalty while
leaving ``weights_rg`` in ``opt["weights"]`` pointing at a key no callback
produced. ``use_rg_loss`` is true in 30 of the 34 shipped advanced configs, so
the metric documented as the weight-0 control arm differed from a real run by
having no rg loss.

``add_sap_metric`` already searched backwards, with a comment saying why. These
tests hold both to the same contract.
"""

import pytest

pytest.importorskip("jax")

from conftest import FakeAFModel, fake_complex, load_module

RG_WEIGHT = 0.3


@pytest.fixture(name="loss_functions")
def _loss_functions():
    return load_module("loss_functions")


@pytest.fixture(name="hydrophobicity")
def _hydrophobicity():
    return load_module("hydrophobicity")


@pytest.fixture(name="sap_loss")
def _sap_loss():
    return load_module("sap_loss")


def test_the_rg_loss_survives_the_surface_hydrophobicity_metric(
    loss_functions, hydrophobicity
):
    model = FakeAFModel()
    loss_functions.add_rg_loss(model, RG_WEIGHT)
    # Compare the function OBJECT, not its name. Every one of these callbacks is
    # named `loss_fn`, so a name comparison passes even when the wrong one was
    # removed -- which is exactly how this went unnoticed.
    rg_callback = model._callbacks["model"]["loss"][0]

    hydrophobicity.add_surface_hydrophobicity_metric(model)

    assert rg_callback in model._callbacks["model"]["loss"], (
        "add_rg_loss's callback was removed; the search must run backwards"
    )
    assert model.opt["weights"]["rg"] == RG_WEIGHT


def test_every_weighted_key_is_still_produced(loss_functions, hydrophobicity):
    """The invariant the forward search broke: no weight without a callback."""
    model = FakeAFModel()
    loss_functions.add_rg_loss(model, RG_WEIGHT)
    hydrophobicity.add_surface_hydrophobicity_metric(model)

    outputs, seq, _ = fake_complex()
    _, losses = model._model(outputs, seq)

    weighted = {k for k, v in model.opt["weights"].items() if v}
    assert "rg" in weighted
    missing = weighted - set(losses)
    assert not missing, f"weighted but produced by no callback: {sorted(missing)}"


def test_the_metric_still_removes_its_own_loss(hydrophobicity):
    """Behaviour that must not change: the loss key goes, the metrics stay."""
    model = FakeAFModel()
    hydrophobicity.add_surface_hydrophobicity_metric(model)

    assert "surface_hydrophobicity" not in model.opt["weights"]

    outputs, seq, _ = fake_complex()
    _, losses = model._model(outputs, seq)
    assert "surface_hydrophobicity" not in losses
    for metric in ("surf_hydroph", "surf_hydroph_all", "iface_hydroph"):
        assert metric in losses


def test_the_sap_metric_keeps_the_same_contract(loss_functions, sap_loss):
    """add_sap_metric already searched backwards; pin it so it stays that way."""
    model = FakeAFModel()
    loss_functions.add_rg_loss(model, RG_WEIGHT)
    rg_callback = model._callbacks["model"]["loss"][0]

    sap_loss.add_sap_metric(model)

    assert rg_callback in model._callbacks["model"]["loss"]
    assert model.opt["weights"]["rg"] == RG_WEIGHT
    assert "sap" not in model.opt["weights"]
