"""Regression tests for surviving ColabDesign's ``clear_mem()``.

The bug these pin down was found by running the loss through the ProteinDJ
pipeline, not by any unit test:

    RuntimeError: Array has been deleted with shape=float32[640]

``colabdesign.shared.utils.clear_mem`` walks ``backend.live_buffers()`` and
calls ``.delete()`` on **every** live buffer on the device -- not just the ones
ColabDesign allocated. BindCraft calls it before each trajectory, before each
prediction, and around MPNN. So a process-lifetime cache of *device* arrays
hands back deleted buffers the moment a second trajectory starts, and the whole
run dies partway through.

A single-trajectory smoke test cannot catch this: the first trajectory always
works. These tests simulate ``clear_mem`` directly so the failure mode is
reproducible in a second.
"""

import numpy as np
import pytest
from conftest import TEST_MODEL, WEIGHTS_DIR

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def _clear_mem():
    """Reproduce colabdesign.shared.utils.clear_mem exactly."""
    import gc

    backend = jax.lib.xla_bridge.get_backend()
    if hasattr(backend, "live_buffers"):
        for buf in backend.live_buffers():
            buf.delete()
    gc.collect()


@pytest.fixture
def loader(esm2_weights, weights_available):
    if not weights_available:
        pytest.skip(f"no converted weights for {TEST_MODEL} in {WEIGHTS_DIR}")
    esm2_weights.clear_cache()
    yield esm2_weights
    esm2_weights.clear_cache()


def _load(mod):
    return mod.load_esm2_params(TEST_MODEL, weights_dir=WEIGHTS_DIR, dtype="float32")


def test_params_survive_clear_mem(loader, esm2_jax):
    """The exact failure from the pipeline run: reload after clear_mem and use it.

    Without the liveness check this raises
    ``RuntimeError: Array has been deleted``.
    """
    params = _load(loader)
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]
    ids = jnp.asarray([[esm2_jax.CLS_IDX, 4, 5, 6, 7, esm2_jax.EOS_IDX]])
    before = np.asarray(
        esm2_jax.esm2_forward(params, esm2_jax.tokens_to_onehot(ids), num_heads))

    _clear_mem()

    params2 = _load(loader)
    ids2 = jnp.asarray([[esm2_jax.CLS_IDX, 4, 5, 6, 7, esm2_jax.EOS_IDX]])
    after = np.asarray(
        esm2_jax.esm2_forward(params2, esm2_jax.tokens_to_onehot(ids2), num_heads))

    np.testing.assert_allclose(before, after, atol=1e-5, rtol=1e-5)


def test_repeated_clear_mem_cycles(loader, esm2_jax):
    """Several trajectories' worth of clear_mem, as a real run would do."""
    num_heads = esm2_jax.ESM2_CONFIGS[TEST_MODEL]["attention_heads"]
    reference = None
    for cycle in range(4):
        params = _load(loader)
        # Rebuild the input inside the loop: clear_mem() deletes *every* live
        # buffer, so a token array hoisted out of the loop would be deleted too.
        ids = jnp.asarray([[esm2_jax.CLS_IDX, 4, 5, 6, 7, esm2_jax.EOS_IDX]])
        out = np.asarray(
            esm2_jax.esm2_forward(params, esm2_jax.tokens_to_onehot(ids), num_heads))
        assert np.isfinite(out).all(), f"cycle {cycle} produced non-finite logits"
        if reference is None:
            reference = out
        else:
            np.testing.assert_allclose(out, reference, atol=1e-5, rtol=1e-5)
        _clear_mem()


def test_stale_device_cache_is_detected(loader):
    """The cache must notice deleted buffers rather than hand them back."""
    params = _load(loader)
    assert loader._tree_is_live(params)
    _clear_mem()
    assert not loader._tree_is_live(params), "clear_mem should have deleted these"
    # ...and the next load must return live arrays, not the stale tree.
    fresh = _load(loader)
    assert loader._tree_is_live(fresh)
    assert fresh is not params


def test_reload_after_clear_mem_does_not_reread_disk(loader, monkeypatch):
    """Recovery is a host-to-device transfer, not a multi-gigabyte disk read.

    The 650M checkpoint is 2.6 GB; re-reading it before every trajectory would
    be a serious throughput regression, so the host copy must be reused.
    """
    _load(loader)
    _clear_mem()

    calls = {"n": 0}
    real_load = np.load

    def counting_load(*args, **kwargs):
        calls["n"] += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", counting_load)
    _load(loader)
    assert calls["n"] == 0, "reload re-read the npz instead of using the host cache"


def test_clear_cache_can_keep_host_copy(loader):
    """``clear_cache(host=False)`` frees device memory but keeps the disk read."""
    _load(loader)
    loader.clear_cache(host=False)
    assert loader._HOST_CACHE, "host cache should have been retained"
    assert not loader._DEVICE_CACHE, "device cache should have been dropped"

    calls = {"n": 0}
    real_load = np.load

    def counting_load(*args, **kwargs):
        calls["n"] += 1
        return real_load(*args, **kwargs)

    try:
        np.load = counting_load
        params = _load(loader)
    finally:
        np.load = real_load
    assert calls["n"] == 0
    assert loader._tree_is_live(params)
