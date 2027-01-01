"""Optional, fail-open acceleration bridge for ``ariax-formers`` (>= 1.1.1).

Pure standard library at import time: importing this module never imports
``jax``, ``colabdesign``, ``ariax_formers``, or ``src.custom_design``.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.util
import os
import platform
import re
import shutil
import sys
from typing import Any

from .jax_compat import configure_apple_silicon_metal_env, register_memory_cleanup_hook

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})
_MIN_VERSION = (1, 1, 1)

_CUSTOM_MODEL_MOD = "src.custom_design.colabdesign.af.model"
_CUSTOM_MODEL_CLS = "mk_custom_af_model"
_CUSTOM_MODEL_SYMBOL = f"{_CUSTOM_MODEL_MOD}.{_CUSTOM_MODEL_CLS}._get_model"
_WRAP_SENTINEL = "_pc_afm_slab_wrapped"
_WRAP_ORIG_ATTR = "_pc_afm_orig_get_model"

_STATE: dict[str, Any] = {
    "active": False,
    "backend": None,
    "version": None,
    "custom_af_model": "unloaded",
    "reason": "inactive",
}
_SAVED_CUSTOM_GET_MODEL: tuple[Any, bool, Any] | None = None


def is_disabled(cli_disabled: bool = False) -> bool:
    """Return True if ``ariax-formers`` is disabled via CLI flag or environment."""
    if cli_disabled:
        return True
    return any(
        os.environ.get(var, "").strip().lower() in _TRUTHY
        for var in ("AFM_DISABLE", "ARIAX_FORMERS_DISABLE")
    )


def _is_ariax_installed() -> bool:
    if "ariax_formers" in sys.modules:
        return sys.modules["ariax_formers"] is not None
    with contextlib.suppress(ImportError, ValueError, ModuleNotFoundError):
        return importlib.util.find_spec("ariax_formers") is not None
    return False


def _parse_version(version: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", version)[:3]]
    return tuple(nums) if nums else (0, 0, 0)


def _has_nvidia_gpu() -> bool:
    return sys.platform.startswith("linux") and (
        os.path.exists("/dev/nvidiactl") or shutil.which("nvidia-smi") is not None
    )


def _set_cuda_defaults() -> None:
    if os.environ.get("AFM_EXTERNAL_TAPE", "1").strip().lower() not in _FALSY:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
    os.environ.setdefault("AFM_CMDBUF", "0")


def _unwrap_custom_af_model() -> None:
    global _SAVED_CUSTOM_GET_MODEL
    saved, _SAVED_CUSTOM_GET_MODEL = _SAVED_CUSTOM_GET_MODEL, None
    if saved is not None:
        cls, had_own, raw_orig = saved
        with contextlib.suppress(Exception):
            if had_own:
                cls._get_model = raw_orig
            elif "_get_model" in cls.__dict__:
                delattr(cls, "_get_model")
        return
    mod = sys.modules.get(_CUSTOM_MODEL_MOD)
    cls = getattr(mod, _CUSTOM_MODEL_CLS, None) if mod is not None else None
    cur = cls.__dict__.get("_get_model") if cls is not None else None
    if cur is not None and getattr(cur, _WRAP_SENTINEL, False):
        orig = getattr(cur, _WRAP_ORIG_ATTR, None)
        if orig is not None:
            with contextlib.suppress(Exception):
                cls._get_model = orig


def _unpatch_active_plugins() -> None:
    """Deactivate any already-loaded ``ariax-formers`` hooks via ``sys.modules`` only."""
    _unwrap_custom_af_model()
    afm = sys.modules.get("ariax_formers")
    deactivate = getattr(afm, "deactivate", None) if afm is not None else None
    if callable(deactivate):
        with contextlib.suppress(Exception):
            deactivate()
    else:
        plugins = sys.modules.get("ariax_formers.plugins")
        unpatch = getattr(plugins, "unpatch_all", None) if plugins is not None else None
        if callable(unpatch):
            with contextlib.suppress(Exception):
                unpatch()
    _STATE.update(
        active=False, backend=None, version=None, custom_af_model="unloaded", reason="disabled"
    )


def prepare_pre_jax(*, disabled: bool = False) -> None:
    """Configure accelerator environment strictly before JAX is imported."""
    configure_apple_silicon_metal_env()
    if is_disabled(disabled):
        os.environ["AFM_DISABLE"] = "1"
        _unpatch_active_plugins()
        return
    if not _is_ariax_installed():
        return
    is_apple_silicon = (
        sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}
    )
    if is_apple_silicon and "jax" not in sys.modules:
        # Work around ariax-formers 1.1.1 Metal template-stack shape mismatch on multimer
        # so the native Metal Evoformer trunk stays active (non-overriding).
        os.environ.setdefault("TC2_METAL_NATIVE_TMPL_STACK", "0")
        with contextlib.suppress(Exception):
            configure_fn = getattr(
                importlib.import_module("ariax_formers.metal"), "configure_before_jax", None
            )
            if callable(configure_fn):
                configure_fn()
    elif _has_nvidia_gpu():
        _set_cuda_defaults()


def _detect_jax_backend() -> str:
    import jax

    default_dev = getattr(getattr(jax, "config", None), "jax_default_device", None)
    raw = str(getattr(default_dev, "platform", "") or jax.default_backend()).strip().lower()
    if raw not in {"gpu", "cuda"}:
        return raw
    with contextlib.suppress(Exception):
        cuda_env = importlib.import_module("ariax_formers.core.cuda_env")
        if not cuda_env.is_cuda_backend():
            return "non_cuda_gpu"
    return "cuda"


def _wrap_custom_af_model(patched_symbols: tuple[str, ...]) -> str:
    global _SAVED_CUSTOM_GET_MODEL
    if _CUSTOM_MODEL_SYMBOL in patched_symbols:
        return "upstream_wrapped"
    try:
        mod = sys.modules.get(_CUSTOM_MODEL_MOD) or importlib.import_module(_CUSTOM_MODEL_MOD)
    except Exception:
        return "unloaded"
    cls = getattr(mod, _CUSTOM_MODEL_CLS, None)
    if cls is None:
        return "unloaded"
    had_own = "_get_model" in cls.__dict__
    raw_orig = cls.__dict__.get("_get_model")
    orig_get_model = raw_orig if had_own else getattr(cls, "_get_model", None)
    if not callable(orig_get_model):
        return "unloaded"
    if getattr(orig_get_model, _WRAP_SENTINEL, False):
        return "already_wrapped"

    af2_wrap = None
    with contextlib.suppress(Exception):
        from ariax_formers.plugins import _af2_common

        candidate = getattr(_af2_common, "_wrap_colabdesign_get_model", None)
        if callable(candidate):
            af2_wrap = candidate
    if af2_wrap is None:
        return "unsupported"

    inner_wrapped = af2_wrap(orig_get_model, plugin_name="colabdesign", strict=False)

    @functools.wraps(orig_get_model)
    def _wrapped_get_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not _STATE["active"] or is_disabled():
            return orig_get_model(self, *args, **kwargs)
        return inner_wrapped(self, *args, **kwargs)

    setattr(_wrapped_get_model, _WRAP_SENTINEL, True)
    setattr(_wrapped_get_model, _WRAP_ORIG_ATTR, orig_get_model)
    _SAVED_CUSTOM_GET_MODEL = (cls, had_own, raw_orig)
    cls._get_model = _wrapped_get_model
    return "wrapped"


def activate_ariax_formers(*, disabled: bool = False) -> dict[str, Any]:
    """Activate ``ariax-formers`` on ColabDesign and PartialCraft's ``mk_custom_af_model``."""
    if is_disabled(disabled):
        _unpatch_active_plugins()
        return {"active": False, "reason": "disabled"}
    if _STATE["active"]:
        return dict(_STATE)
    if not _is_ariax_installed():
        return {"active": False, "reason": "not_installed"}

    try:
        afm = importlib.import_module("ariax_formers")
        version = str(getattr(afm, "__version__", "unknown"))
        if _parse_version(version) < _MIN_VERSION:
            print(
                f"WARNING: ariax-formers {version} < 1.1.1; skipping acceleration.", flush=True
            )
            return {"active": False, "reason": f"unsupported_version:{version}", "version": version}

        backend = _detect_jax_backend()
        if backend not in {"cuda", "metal", "tpu"}:
            return {"active": False, "reason": f"unsupported_backend:{backend}"}
        if backend == "cuda":
            _set_cuda_defaults()

        patch_res = afm.patch_colabdesign(strict=False)
        if not getattr(patch_res, "active", False):
            return {
                "active": False,
                "reason": str(getattr(patch_res, "reason", "plugin_inactive")),
                "backend": backend,
                "version": version,
            }

        patched_symbols = tuple(getattr(patch_res, "patched_symbols", ()) or ())
        custom_status = _wrap_custom_af_model(patched_symbols)
        _STATE.update(
            active=True,
            backend=backend,
            version=version,
            custom_af_model=custom_status,
            reason="active",
        )
        if backend == "metal":
            with contextlib.suppress(Exception):
                clear_fn = getattr(
                    importlib.import_module("ariax_formers.metal"), "maybe_clear_metal_cache", None
                )
                if callable(clear_fn):
                    register_memory_cleanup_hook(clear_fn)
        print(
            f"[ariax-formers] active (v{version}, backend={backend}, "
            f"custom_af_model={custom_status})",
            flush=True,
        )
        return dict(_STATE)
    except Exception as exc:
        _unpatch_active_plugins()
        reason = f"error:{type(exc).__name__}"
        _STATE["reason"] = reason
        print(f"WARNING: ariax-formers activation skipped ({type(exc).__name__}: {exc})")
        return {"active": False, "reason": reason}


def cache_namespace_subdir(*, disabled: bool = False) -> str | None:
    """Return a cache subdirectory when ``ariax-formers`` is active, else ``None``."""
    if is_disabled(disabled) or not _STATE["active"]:
        return None
    ver = re.sub(r"[^A-Za-z0-9._-]+", "_", str(_STATE["version"] or "unknown")).strip("_")
    tag = str(_STATE["backend"] or "accel")
    with contextlib.suppress(Exception):
        af2 = importlib.import_module("ariax_formers.af2")
        sha = str((af2.runtime_fingerprint() or {}).get("sha256") or "")
        if sha:
            tag = sha[:12]
    return f"afm-{ver or 'unknown'}-{tag}"


__all__ = [
    "_unpatch_active_plugins",
    "activate_ariax_formers",
    "cache_namespace_subdir",
    "is_disabled",
    "prepare_pre_jax",
]
