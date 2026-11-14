"""Integration tests for how the ESM-2 term attaches to a ColabDesign model.

These exercise the wiring rather than the maths: parameter staging, the
``pre``-callback hand-off, the loss/metric keys, and the behaviour under
``jax.jit`` and ``restart()``.

Rather than standing up AF2-multimer (a GPU, ~1 GB of parameters and a long
compile), the tests drive a stub that reproduces the parts of
``colabdesign.af.model._get_model`` this feature actually touches, copied
faithfully from that source:

* ``inputs["seq"] = aux["seq"]`` before the callbacks run;
* ``pre`` callbacks invoked with signature-filtered kwargs, *before* the AF2
  runner;
* ``loss`` callbacks invoked afterwards, their dicts merged into
  ``aux["losses"]``;
* the total loss being ``sum(v * weights[k])``;
* the whole thing wrapped in ``jax.jit``, so ``inputs`` is a freshly
  unflattened pytree on every call.

The last point is what makes popping ``esm_params`` out of ``inputs`` safe, so
it is worth pinning explicitly.
"""

from inspect import signature

import numpy as np
import pytest
from conftest import TEST_MODEL, WEIGHTS_DIR

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


class FakeAFModel:
    """Minimal stand-in for a ColabDesign ``mk_afdesign_model`` binder model."""

    def __init__(self, target_len=7, binder_len=11):
        self._target_len = target_len
        self._binder_len = binder_len
        self._len = binder_len
        self._inputs = {"residue_index": np.arange(target_len + binder_len)}
        self._callbacks = {"model": {"pre": [], "loss": [], "post": []}}
        self.opt = {"weights": {}}
        self._opt = {"weights": {}}
        #: whatever the AF2 runner was handed, for inspection by tests
        self.runner_saw = None

    # -- the bit copied from colabdesign.af.model._get_model ----------------
    def _model(self, inputs, seq):
        inputs = dict(inputs)
        inputs["seq"] = seq

        for fn in self._callbacks["model"]["pre"]:
            args = {"inputs": inputs, "opt": self.opt, "seq": seq,
                    "key": jax.random.PRNGKey(0)}
            fn(**{k: args[k] for k in signature(fn).parameters})

        # Stand-in for runner.apply(model_params, key, inputs).
        self.runner_saw = set(inputs.keys())
        outputs = {}

        losses = {}
        for fn in self._callbacks["model"]["loss"]:
            args = {"inputs": inputs, "outputs": outputs, "opt": self.opt,
                    "seq": seq, "key": jax.random.PRNGKey(1)}
            losses.update(fn(**{k: args[k] for k in signature(fn).parameters}))

        w = self.opt["weights"]
        total = sum(v * w[k] if k in w else v for k, v in losses.items())
        return total, losses

    def restart(self):
        """colabdesign's ``restart(reset_opt=True)`` weight handling.

        ``copy_missing`` folds any newly registered weight keys into the
        defaults *before* the defaults are copied back, which is why custom
        ``add_*_loss`` weights survive a restart. Reproduced so the ESM weight
        is verified to survive too.
        """
        for k, v in self.opt["weights"].items():
            self._opt["weights"].setdefault(k, v)
        self.opt = {"weights": dict(self._opt["weights"])}


def _seq_dict(model, key=0):
    """A ColabDesign-shaped ``seq`` dict: ``[1, target + binder, 20]``."""
    L = model._target_len + model._binder_len
    logits = jax.random.normal(jax.random.PRNGKey(key), (1, L, 20))
    soft = jax.nn.softmax(logits)
    hard = jax.nn.one_hot(soft.argmax(-1), 20)
    return {"input": logits, "logits": logits, "pssm": soft,
            "soft": soft, "hard": hard, "pseudo": soft}


@pytest.fixture
def model_and_kwargs(weights_available):
    if not weights_available:
        pytest.skip(f"no converted weights for {TEST_MODEL} in {WEIGHTS_DIR}")
    return FakeAFModel(), {
        "model_name": TEST_MODEL, "weights_dir": WEIGHTS_DIR, "dtype": "float32",
        "mode": "unmasked", "seq_source": "soft", "remat": False,
    }


# ---------------------------------------------------------------------------


def test_metric_registers_at_weight_zero(esm_loss, model_and_kwargs):
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_metric(model, **kwargs)

    assert model.opt["weights"] == {esm_loss.METRIC_KEY: 0.0}
    total, losses = model._model(model._inputs, _seq_dict(model))
    assert esm_loss.METRIC_KEY in losses
    assert np.isfinite(float(losses[esm_loss.METRIC_KEY]))
    # weight 0 => contributes nothing to the total
    assert float(total) == pytest.approx(0.0, abs=1e-6)


def test_metric_reports_positive_convention(esm_loss, model_and_kwargs):
    """``esm_pll`` is the log-likelihood itself: negative, higher is better."""
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_metric(model, **kwargs)
    _, losses = model._model(model._inputs, _seq_dict(model))
    assert float(losses[esm_loss.METRIC_KEY]) < 0


def test_loss_registers_and_is_negative_pll(esm_loss, model_and_kwargs):
    """``esm`` is ``-PLL``, so it is positive and minimising it raises PLL."""
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_loss(model, weight=0.05, **kwargs)

    assert model.opt["weights"][esm_loss.LOSS_KEY] == 0.05
    assert model.opt["weights"][esm_loss.METRIC_KEY] == 0.0

    _, losses = model._model(model._inputs, _seq_dict(model))
    assert float(losses[esm_loss.LOSS_KEY]) > 0
    assert float(losses[esm_loss.LOSS_KEY]) == pytest.approx(
        -float(losses[esm_loss.METRIC_KEY]), abs=1e-5
    )


def test_af2_never_sees_the_esm_parameters(esm_loss, model_and_kwargs):
    """The ``pre`` callback must remove ``esm_params`` before the AF2 runner.

    AlphaFold receives the whole ``inputs`` dict. Leaving multi-gigabyte
    parameter trees in it would at best waste a data dependency and at worst
    trip code that maps over the batch.
    """
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_loss(model, weight=0.01, **kwargs)

    assert "esm_params" in model._inputs, "params should be staged for the trace"
    model._model(model._inputs, _seq_dict(model))
    assert "esm_params" not in model.runner_saw
    # ...and staging survives for the next call.
    assert "esm_params" in model._inputs


def test_loss_and_metric_share_one_staged_copy(esm_loss, model_and_kwargs):
    """Registering both must not stage the weights twice, nor double-pop.

    Two ``pre`` callbacks each popping the same key would raise on the second;
    two staged copies would double the device memory. One entry, one callback.
    """
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_loss(model, weight=0.02, add_metric=True, **kwargs)

    assert len(model._callbacks["model"]["pre"]) == 1
    assert len(model._callbacks["model"]["loss"]) == 2
    assert len(model._inputs["esm_params"]) == 1

    _, losses = model._model(model._inputs, _seq_dict(model))
    assert {esm_loss.LOSS_KEY, esm_loss.METRIC_KEY} <= set(losses)


def test_works_under_jit_and_is_differentiable(esm_loss, model_and_kwargs):
    """Under ``jit``, ``inputs`` is re-unflattened per call, so the pop is local."""
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_loss(model, weight=0.1, add_metric=False, **kwargs)

    seq = _seq_dict(model)

    @jax.jit
    def run(inputs, logits):
        s = dict(seq)
        s["soft"] = jax.nn.softmax(logits)
        total, _losses = model._model(inputs, s)
        return total

    logits = jax.random.normal(jax.random.PRNGKey(4),
                               (1, model._target_len + model._binder_len, 20))
    first = float(run(model._inputs, logits))
    second = float(run(model._inputs, logits))
    assert first == pytest.approx(second)

    grad = np.asarray(jax.grad(lambda x: run(model._inputs, x))(logits))
    assert np.isfinite(grad).all()
    # Only the binder block is scored, so the target prefix must get no gradient.
    target_grad = np.abs(grad[0, :model._target_len]).max()
    binder_grad = np.abs(grad[0, model._target_len:]).max()
    assert target_grad == 0.0, "target positions should not receive gradient"
    assert binder_grad > 0.0, "binder positions should receive gradient"


def test_weight_survives_restart(esm_loss, model_and_kwargs):
    """``restart()`` resets opt to defaults; custom weights must persist."""
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_loss(model, weight=0.07, **kwargs)
    model.restart()
    assert model.opt["weights"][esm_loss.LOSS_KEY] == 0.07
    assert model.opt["weights"][esm_loss.METRIC_KEY] == 0.0


def test_only_binder_positions_are_scored(esm_loss, model_and_kwargs):
    """Changing the fixed target block must not change the naturalness term."""
    model, kwargs = model_and_kwargs
    esm_loss.add_esm_metric(model, **kwargs)

    seq_a = _seq_dict(model, key=0)
    seq_b = dict(seq_a)
    # Replace only the target prefix with a different distribution.
    other = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(99),
                                             seq_a["soft"].shape))
    seq_b["soft"] = jnp.concatenate(
        [other[:, :model._target_len], seq_a["soft"][:, model._target_len:]], axis=1
    )

    _, la = model._model(model._inputs, seq_a)
    _, lb = model._model(model._inputs, seq_b)
    assert float(la[esm_loss.METRIC_KEY]) == pytest.approx(
        float(lb[esm_loss.METRIC_KEY]), abs=1e-6
    )


def test_requires_prep_inputs_first(esm_loss, model_and_kwargs):
    """A clear error beats an AttributeError deep in the loss."""
    model, kwargs = model_and_kwargs
    del model._inputs
    with pytest.raises(RuntimeError, match="prep_inputs"):
        esm_loss.add_esm_metric(model, **kwargs)


def test_rejects_unknown_model_name(esm_loss, model_and_kwargs):
    model, kwargs = model_and_kwargs
    kwargs["model_name"] = "esm2_not_a_real_model"
    with pytest.raises(ValueError, match="unknown esm_model"):
        esm_loss.add_esm_metric(model, **kwargs)


def test_rejects_unknown_seq_source(esm_loss, model_and_kwargs):
    model, kwargs = model_and_kwargs
    kwargs["seq_source"] = "not_a_source"
    esm_loss.add_esm_metric(model, **kwargs)
    with pytest.raises(ValueError, match="esm_seq_source"):
        model._model(model._inputs, _seq_dict(model))
