"""Runtime compatibility helpers for modern JAX, Apple Silicon Metal, and TPU."""

from __future__ import annotations

import contextlib
import functools
import gc
import importlib.util
import inspect
import os
import platform
import sys
from collections.abc import Callable
from typing import Any

_CLEANUP_HOOKS: list[Callable[[], None]] = []


def configure_apple_silicon_metal_env() -> None:
    """Select the JAX Metal backend on Apple Silicon when ``metaljax`` is installed."""
    if sys.platform != "darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
        return
    if "jax" in sys.modules:
        return
    for mod in ("metaljax", "jax_plugins.metal"):
        if mod in sys.modules:
            if sys.modules[mod] is not None:
                os.environ.setdefault("JAX_PLATFORMS", "metal,cpu")
                return
            continue
        with contextlib.suppress(ImportError, ValueError, ModuleNotFoundError):
            if importlib.util.find_spec(mod) is not None:
                os.environ.setdefault("JAX_PLATFORMS", "metal,cpu")
                return


def ensure_jax_clip_compat() -> None:
    """Restore ``a_min``/``a_max`` kwargs on ``jnp.clip`` for JAX >= 0.7."""
    import jax.numpy as jnp

    orig_clip = jnp.clip
    if getattr(orig_clip, "_pc_clip_compat", False):
        return
    try:
        if "a_min" in inspect.signature(orig_clip).parameters:
            return
    except (TypeError, ValueError):
        return

    @functools.wraps(orig_clip)
    def _compat_clip(a: Any, *args: Any, **kwargs: Any) -> Any:
        if "a_min" in kwargs:
            kwargs.setdefault("min", kwargs.pop("a_min"))
        if "a_max" in kwargs:
            kwargs.setdefault("max", kwargs.pop("a_max"))
        return orig_clip(a, *args, **kwargs)

    _compat_clip._pc_clip_compat = True  # type: ignore[attr-defined]
    jnp.clip = _compat_clip  # type: ignore[assignment]


def register_memory_cleanup_hook(hook: Callable[[], None]) -> None:
    """Register an optional backend cleanup callback run by :func:`release_jax_memory`."""
    if hook not in _CLEANUP_HOOKS:
        _CLEANUP_HOOKS.append(hook)


def release_jax_memory() -> None:
    """Collect dropped model references without calling legacy ``xla_bridge.live_buffers``."""
    gc.collect()
    for hook in tuple(_CLEANUP_HOOKS):
        with contextlib.suppress(Exception):
            hook()
