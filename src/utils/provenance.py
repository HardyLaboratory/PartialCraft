"""Record which code is actually executing.

This engine is a partial fork: `src/custom_design/colabdesign` overrides some of the
installed `colabdesign` package and inherits the rest. Which half provides a given
function is not visible from the source, and a bind-mount can be active while the
function that matters still comes from site-packages. A result produced without knowing
which is which cannot be trusted, so every run states it.

Printed once at startup. `resolve_engine_provenance` returns the same information for a
caller that wants to assert on it.
"""

import inspect
import os
import subprocess

# The functions whose source decides what a design run actually does. Anything that
# shapes the sequence, the loss or the inputs belongs here.
TRACKED = [
    "design_semigreedy",
    "design_pssm_semigreedy",
    "design_3stage",
    "design_logits",
    "set_seq",
    "_mutate",
    "_get_seq",
    "restart",
    "_prep_binder",
    "_prep_partial_binder",
    "_loss_binder",
]

VENDORED_MARKER = os.path.join("src", "custom_design", "colabdesign")


def _git_head(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        head = out.stdout.strip() or "unknown"
        status = subprocess.run(["git", "-C", path, "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10)
        if status.returncode != 0:
            # Empty stdout from a failed call is not a clean tree. Saying so is this
            # module's whole purpose: a result produced without knowing which is which
            # cannot be trusted, so an unknown state must not read as clean. Reachable
            # through index.lock contention or a dubious-ownership refusal, both routine
            # on a shared filesystem.
            return f"{head} (dirty state unknown)"
        return head + (" (dirty)" if status.stdout.strip() else "")
    except Exception:
        return "unknown"


def resolve_engine_provenance(model_cls):
    """Where each tracked function comes from, for the class actually being used."""
    rows = []
    for name in TRACKED:
        fn = getattr(model_cls, name, None)
        if fn is None:
            rows.append({"name": name, "origin": "absent", "path": "", "line": None, "owner": ""})
            continue
        try:
            path = inspect.getsourcefile(fn) or ""
            line = inspect.getsourcelines(fn)[1]
        except Exception:
            path, line = "<unavailable>", None
        owner = next((c.__name__ for c in model_cls.__mro__ if name in c.__dict__), "?")
        origin = "vendored" if VENDORED_MARKER in path else "site-packages"
        rows.append({"name": name, "origin": origin, "path": path, "line": line, "owner": owner})
    return rows


def print_engine_provenance(model_cls, engine_root="/opt/BindCraft"):
    """State which code this run is executing. Called once, at startup."""
    rows = resolve_engine_provenance(model_cls)
    print("=" * 78)
    print(f"[provenance] engine root : {engine_root}")
    print(f"[provenance] engine HEAD : {_git_head(engine_root)}")
    print(f"[provenance] model class : {model_cls.__module__}.{model_cls.__name__}")
    print(f"[provenance] MRO         : {' -> '.join(c.__name__ for c in model_cls.__mro__)}")
    for r in rows:
        loc = f"{r['path']}:{r['line']}" if r["line"] else r["path"]
        print(f"[provenance]   {r['name']:24s} {r['origin']:13s} {r['owner']:16s} {loc}")
    n_vendored = sum(1 for r in rows if r["origin"] == "vendored")
    n_stock = sum(1 for r in rows if r["origin"] == "site-packages")
    print(f"[provenance] {n_vendored} vendored, {n_stock} from the installed package")
    print("=" * 78, flush=True)
    return rows
