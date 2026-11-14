"""Load converted ESM-2 weights into the JAX pytree consumed by ``esm2_jax``.

The design-time path deliberately has **no torch dependency**: weights are
produced once by ``tools/convert_esm2_weights.py`` and read back here from a
flat ``.npz`` plus a ``.json`` sidecar.

Resolution order for the weights directory:

1. explicit ``weights_dir`` argument (``advanced_settings.esm_weights_dir``)
2. ``$BINDCRAFT_ESM2_DIR``
3. ``<repo>/params/esm2_jax``

Caching is two-level, and the reason matters:

* ``_HOST_CACHE`` holds the numpy arrays read off disk.
* ``_DEVICE_CACHE`` holds the committed JAX arrays.

ColabDesign's ``clear_mem()`` walks ``backend.live_buffers()`` and calls
``.delete()`` on **every** live buffer, not just its own -- and BindCraft calls
it before each trajectory, before each prediction, and around MPNN. That
invalidates any device array we are holding, so a device-only cache hands back
deleted buffers on the second trajectory and JAX raises
``RuntimeError: Array has been deleted``. The device cache is therefore
liveness-checked on every access and silently rebuilt from the host copy, which
``clear_mem`` cannot touch. Rebuilding costs one host-to-device transfer rather
than a multi-gigabyte re-read from disk.
"""

import json
import os
import threading
from typing import Any

import numpy as np

from .esm2_jax import ESM2_CONFIGS, ESM2_PARAM_BYTES_F32, ESM2_TOKS

#: numpy arrays straight off disk. Immune to clear_mem(); keyed by (path, dtype).
_HOST_CACHE: dict[Any, dict[str, Any]] = {}
#: committed JAX arrays. May be invalidated by clear_mem() at any time, so every
#: read is liveness-checked -- see _tree_is_live.
_DEVICE_CACHE: dict[Any, dict[str, Any]] = {}
_CACHE_LOCK = threading.RLock()

_ENV_VAR = "BINDCRAFT_ESM2_DIR"


def _tree_is_live(tree: dict[str, Any]) -> bool:
    """True if no leaf of ``tree`` is a deleted JAX buffer.

    ColabDesign's ``clear_mem()`` deletes every live buffer on the backend,
    including arrays it did not create. Touching one afterwards raises
    ``RuntimeError: Array has been deleted``, so the device cache has to be
    checked rather than trusted.
    """
    import jax

    for leaf in jax.tree_util.tree_leaves(tree):
        is_deleted = getattr(leaf, "is_deleted", None)
        if callable(is_deleted):
            try:
                if is_deleted():
                    return False
            except RuntimeError:
                return False
    return True


def default_weights_dir() -> str:
    """``<repo>/params/esm2_jax`` -- the in-tree default location."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo_root, "params", "esm2_jax")


def resolve_weights_dir(weights_dir: str | None = None) -> str:
    if weights_dir:
        return os.path.expanduser(weights_dir)
    if os.environ.get(_ENV_VAR):
        return os.path.expanduser(os.environ[_ENV_VAR])
    return default_weights_dir()


def weights_paths(model_name: str, weights_dir: str | None = None):
    """Return ``(npz_path, json_path)`` for a model, without checking existence."""
    d = resolve_weights_dir(weights_dir)
    return os.path.join(d, f"{model_name}.npz"), os.path.join(d, f"{model_name}.json")


def _missing_weights_message(model_name: str, npz_path: str) -> str:
    size_gb = ESM2_PARAM_BYTES_F32.get(model_name, 0) / 1e9
    return (
        f"ESM-2 weights for '{model_name}' not found at:\n"
        f"    {npz_path}\n\n"
        "They are produced once, outside the container, by:\n"
        f"    pip install torch fair-esm\n"
        f"    python tools/convert_esm2_weights.py --model {model_name} \\\n"
        f"        --out-dir {os.path.dirname(npz_path)}\n\n"
        f"(expect roughly {size_gb:.2f} GB of float32 weights)\n"
        f"Alternatively point {_ENV_VAR} or advanced_settings.esm_weights_dir at an "
        "existing conversion."
    )


def _unflatten(flat: dict[str, np.ndarray], dtype) -> dict[str, Any]:
    """Flat ``a.b.c`` keys -> nested dict, casting leaves to ``dtype``."""
    tree: dict[str, Any] = {}
    for key, value in flat.items():
        node = tree
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = np.asarray(value, dtype=dtype)
    return tree


def load_metadata(model_name: str, weights_dir: str | None = None) -> dict[str, Any]:
    _, json_path = weights_paths(model_name, weights_dir)
    if not os.path.exists(json_path):
        raise FileNotFoundError(_missing_weights_message(model_name, json_path))
    with open(json_path) as fh:
        return json.load(fh)


def load_esm2_params(
    model_name: str = "esm2_t33_650M_UR50D",
    weights_dir: str | None = None,
    dtype: str = "float32",
    to_device: bool = True,
) -> dict[str, Any]:
    """Load a converted checkpoint as a JAX pytree.

    Args:
        model_name: e.g. ``esm2_t33_650M_UR50D``.
        weights_dir: overrides ``$BINDCRAFT_ESM2_DIR`` and the in-tree default.
        dtype: ``"float32"`` (reference-exact) or ``"bfloat16"`` (roughly half
            the memory; logits drift at the 1e-2 level, which is immaterial for
            a weighted naturalness term but *not* suitable for the parity test).
        to_device: commit the arrays to the JAX default device. Set False to
            keep numpy arrays (used by tests that only need the values).

    Returns:
        ``{"embed_tokens", "layers", "emb_layer_norm_after", "lm_head"}`` with
        every per-layer leaf stacked along a leading ``num_layers`` axis.
    """
    if model_name not in ESM2_CONFIGS:
        raise ValueError(
            f"unknown ESM-2 model '{model_name}'; known: {sorted(ESM2_CONFIGS)}"
        )

    npz_path, json_path = weights_paths(model_name, weights_dir)
    cache_key = (os.path.abspath(npz_path), dtype)

    with _CACHE_LOCK:
        if to_device and cache_key in _DEVICE_CACHE:
            cached = _DEVICE_CACHE[cache_key]
            if _tree_is_live(cached):
                return cached
            # clear_mem() deleted these buffers; drop and re-commit from host.
            del _DEVICE_CACHE[cache_key]
        if cache_key in _HOST_CACHE:
            host = _HOST_CACHE[cache_key]
            if not to_device:
                return host
            return _commit(cache_key, host, dtype)

    if not os.path.exists(npz_path):
        raise FileNotFoundError(_missing_weights_message(model_name, npz_path))

    meta = {}
    if os.path.exists(json_path):
        with open(json_path) as fh:
            meta = json.load(fh)
        alphabet = meta.get("alphabet")
        if alphabet is not None and list(alphabet) != list(ESM2_TOKS):
            raise ValueError(
                f"{json_path}: alphabet does not match esm2_jax.ESM2_TOKS. The "
                "amino-acid column mapping used by the loss would be wrong. "
                "Re-run tools/convert_esm2_weights.py with a matching fair-esm."
            )

    np_dtype = {"float32": np.float32, "bfloat16": np.float32}[dtype]
    with np.load(npz_path) as archive:
        flat = {k: archive[k] for k in archive.files}

    tree = _unflatten(flat, np_dtype)

    cfg = ESM2_CONFIGS[model_name]
    got_layers = tree["layers"]["fc1"]["kernel"].shape[0]
    if got_layers != cfg["num_layers"]:
        raise ValueError(
            f"{npz_path}: stacked layer axis is {got_layers}, expected "
            f"{cfg['num_layers']} for {model_name}. Stale or mismatched conversion."
        )
    got_dim = tree["embed_tokens"].shape[1]
    if got_dim != cfg["embed_dim"]:
        raise ValueError(
            f"{npz_path}: embed_dim is {got_dim}, expected {cfg['embed_dim']} "
            f"for {model_name}. Stale or mismatched conversion."
        )

    with _CACHE_LOCK:
        _HOST_CACHE[cache_key] = tree
        if not to_device:
            return tree
        return _commit(cache_key, tree, dtype)


def _commit(cache_key, host_tree: dict[str, Any], dtype: str) -> dict[str, Any]:
    """Copy the host tree onto the JAX default device and cache the result.

    Caller must hold ``_CACHE_LOCK``.
    """
    import jax
    import jax.numpy as jnp

    target = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    device_tree = jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, dtype=target), host_tree)
    _DEVICE_CACHE[cache_key] = device_tree
    return device_tree


def clear_cache(host: bool = True) -> None:
    """Drop cached parameter trees.

    Args:
        host: also drop the numpy copies. Leave False to release device memory
            while keeping the host arrays, so the next load is a transfer
            rather than a multi-gigabyte re-read from disk.
    """
    with _CACHE_LOCK:
        _DEVICE_CACHE.clear()
        if host:
            _HOST_CACHE.clear()
