#!/usr/bin/env python
"""Dependency-free check that the ESM-2 naturalness loss works in the BindCraft container.

The container ships jax + colabdesign but **no pytest and no torch**, so the
pytest suites cannot run there. This script covers the same ground with the
standard library only, and adds the one thing the pytest suites cannot do:
a *cross-environment* numerical comparison.

Two modes:

``--emit-golden PATH``
    Run in the conversion environment (torch + fair-esm). Computes reference
    logits and PLL values with the PyTorch model, verifies the JAX port against
    them, and writes both to ``PATH``.

``--check-golden PATH``
    Run inside the container. Recomputes with the container's own jax and
    asserts it reproduces the stored PyTorch reference. This is what proves the
    port behaves identically on the jax version that actually runs designs --
    without needing torch anywhere near the container.

Example::

    # conversion environment
    python tests/container_smoke.py --emit-golden /scratch/esm_golden.npz

    # container
    apptainer exec -B /scratch:/scratch bindcraft.sif \\
        /opt/conda/envs/BindCraft/bin/python tests/container_smoke.py \\
        --check-golden /scratch/esm_golden.npz
"""

import argparse
import importlib.util
import os
import sys
import types

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN_DIR = os.path.join(REPO_ROOT, "src", "design")
_PKG = "_esm_smoke"

SEQUENCES = {
    "short": "MKTAYIAKQRQISFVKSHFSRQ",
    "designed_binder": "SLEELRERLLKLAEEAKRLAEELKRRGDPEAIRLLEEAVRLLEEAARLLGG",
}

FAILURES = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}{(' -- ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)
    return ok


def load(name):
    """Import ``src/design/<name>.py`` without executing ``src/__init__.py``."""
    if _PKG not in sys.modules:
        pkg = types.ModuleType(_PKG)
        pkg.__path__ = [DESIGN_DIR]
        sys.modules[_PKG] = pkg
    full = f"{_PKG}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, os.path.join(DESIGN_DIR, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def one_hot_aa(seq, restypes):
    idx = {a: i for i, a in enumerate(restypes)}
    out = np.zeros((len(seq), len(restypes)), dtype=np.float32)
    for i, aa in enumerate(seq):
        out[i, idx[aa]] = 1.0
    return out


def compute_jax(model_name, weights_dir):
    """-> (logits per sequence, PLL per sequence, module handles)."""
    import jax.numpy as jnp

    ej = load("esm2_jax")
    ew = load("esm2_weights")
    el = load("esm_loss")

    params = ew.load_esm2_params(model_name, weights_dir=weights_dir, dtype="float32")
    nh = ej.ESM2_CONFIGS[model_name]["attention_heads"]

    logits, plls = {}, {}
    for name, seq in SEQUENCES.items():
        toks = ([ej.CLS_IDX]
                + [ej.ESM2_TOK_TO_IDX[a] for a in seq]
                + [ej.EOS_IDX])
        soft = ej.tokens_to_onehot(jnp.asarray([toks]))
        logits[name] = np.asarray(ej.esm2_forward(params, soft, nh))[0]

        aa = jnp.asarray(one_hot_aa(seq, el.RESTYPES))
        plls[name] = float(el.soft_pll(params, aa, nh, mode="unmasked"))
    return logits, plls, (ej, ew, el, params, nh)


def emit_golden(path, model_name, weights_dir):
    import esm
    import torch

    print(f"Computing PyTorch reference for {model_name}...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model.eval()
    bc = alphabet.get_batch_converter()

    ref_logits, ref_plls = {}, {}
    for name, seq in SEQUENCES.items():
        _, _, tokens = bc([("x", seq)])
        with torch.no_grad():
            out = model(tokens)["logits"]
            ref_logits[name] = out.numpy()[0]
            logp = torch.log_softmax(out.double(), dim=-1).numpy()[0]
        ref_plls[name] = float(np.mean(
            [logp[i + 1, alphabet.get_idx(a)] for i, a in enumerate(seq)]
        ))

    print("Verifying the JAX port against it...")
    jax_logits, jax_plls, _ = compute_jax(model_name, weights_dir)
    for name in SEQUENCES:
        d = np.abs(ref_logits[name] - jax_logits[name]).max()
        check(f"logits parity [{name}]", d < 2e-4, f"max|diff| = {d:.3e}")
        dp = abs(ref_plls[name] - jax_plls[name])
        check(f"PLL parity [{name}]", dp < 2e-4, f"|diff| = {dp:.3e}")

    payload = {"model": np.array(model_name)}
    for name in SEQUENCES:
        payload[f"logits__{name}"] = ref_logits[name]
        payload[f"pll__{name}"] = np.array(ref_plls[name])
    np.savez(path, **payload)
    print(f"Wrote golden reference -> {path}")


def check_golden(path, model_name, weights_dir):
    golden = np.load(path, allow_pickle=False)
    stored_model = str(golden["model"])
    if stored_model != model_name:
        print(f"NOTE: golden file was built for {stored_model}; using that.")
        model_name = stored_model

    import jax

    print(f"jax {jax.__version__} on {jax.default_backend()}")
    jax_logits, jax_plls, (_ej, _ew, el, params, nh) = compute_jax(model_name, weights_dir)

    print("\nNumerical agreement with the stored PyTorch reference:")
    for name in SEQUENCES:
        d = np.abs(golden[f"logits__{name}"] - jax_logits[name]).max()
        check(f"logits [{name}]", d < 2e-4, f"max|diff| = {d:.3e}")
        am = (golden[f"logits__{name}"].argmax(-1) == jax_logits[name].argmax(-1)).all()
        check(f"argmax [{name}]", bool(am))
        dp = abs(float(golden[f"pll__{name}"]) - jax_plls[name])
        check(f"PLL [{name}]", dp < 2e-4, f"|diff| = {dp:.3e}")

    print("\nContainer-specific checks:")
    try:
        from colabdesign.af.alphafold.common import residue_constants as rc
        check("colabdesign restypes match esm_loss.RESTYPES",
              list(rc.restypes) == list(el.RESTYPES))
    except ImportError:
        check("colabdesign importable", False, "not installed")

    mat = el.aa20_to_esm_matrix()
    check("aa map is 20 distinct ESM columns",
          mat.shape[0] == 20 and len(set(mat.argmax(1).tolist())) == 20)

    import jax.numpy as jnp
    seq = SEQUENCES["designed_binder"]
    aa = jnp.asarray(one_hot_aa(seq, el.RESTYPES))
    modes = {}
    for mode in ("unmasked", "masked_subset"):
        modes[mode] = float(el.soft_pll(
            params, aa, nh, mode=mode, mask_fraction=0.15,
            key=jax.random.PRNGKey(0)))
        check(f"PLL mode '{mode}' finite and negative",
              np.isfinite(modes[mode]) and modes[mode] < 0,
              f"{modes[mode]:.4f}")

    def loss(x):
        return -el.soft_pll(params, jax.nn.softmax(x), nh, mode="unmasked", remat=True)

    g = np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(np.zeros((12, 20), np.float32))))
    check("gradient under jit is finite and non-zero",
          bool(np.isfinite(g).all() and np.abs(g).max() > 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--emit-golden", metavar="PATH")
    g.add_argument("--check-golden", metavar="PATH")
    ap.add_argument("--model", default=os.environ.get("BINDCRAFT_ESM2_TEST_MODEL",
                                                      "esm2_t6_8M_UR50D"))
    ap.add_argument("--weights-dir", default=os.environ.get("BINDCRAFT_ESM2_DIR"))
    args = ap.parse_args()

    print(f"ESM-2 naturalness loss smoke check ({args.model})")
    print(f"repo: {REPO_ROOT}")
    if args.emit_golden:
        emit_golden(args.emit_golden, args.model, args.weights_dir)
    else:
        check_golden(args.check_golden, args.model, args.weights_dir)

    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
