#!/usr/bin/env python3
"""Convert a fair-esm ESM-2 checkpoint into the pure-JAX layout used by
``src/design/esm2_jax.py``.

Run this **once, outside the BindCraft container**, in an environment that has
``torch`` and ``fair-esm``. The design-time code never imports either: it only
reads the ``.npz`` + ``.json`` pair written here.

    pip install torch fair-esm
    python tools/convert_esm2_weights.py --model esm2_t33_650M_UR50D --out-dir /path/to/esm2_jax

Output, per model:

    <out-dir>/<model>.npz    flat ``name -> array`` archive
    <out-dir>/<model>.json   architecture + alphabet + provenance sidecar

Layout notes
------------
* Linear kernels are transposed on the way out (torch ``[out, in]`` ->
  ``[in, out]``) so the JAX hot path is a plain ``x @ kernel``.
* Per-layer tensors are **stacked** along a new leading axis of size
  ``num_layers``, because the JAX forward pass runs the blocks under
  ``lax.scan``. Stacking here means the loader does no reshaping at all.
* ``contact_head`` and the ``rot_emb.inv_freq`` buffers are deliberately
  dropped: contacts are not used by the naturalness loss, and the rotary
  frequencies are recomputed analytically (they are a pure function of
  ``head_dim``).
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

# Keys we intentionally do not carry over.
_SKIP_PREFIXES = ("contact_head.",)
_SKIP_SUFFIXES = ("rot_emb.inv_freq",)


def _t(x):
    """torch tensor -> float32 numpy."""
    return np.asarray(x.detach().cpu().float().numpy())


def _load_esm2_jax():
    """Import ``src/design/esm2_jax.py`` without executing ``src/__init__.py``."""
    import importlib.util

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo_root, "src", "design", "esm2_jax.py")
    spec = importlib.util.spec_from_file_location("_esm2_jax_standalone", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert(model_name: str, out_dir: str, torch_hub_dir: str | None = None) -> str:
    try:
        import esm
        import torch  # noqa: F401  # imported for its side effect on esm's loader
    except ImportError as exc:  # pragma: no cover - operator-facing message
        raise SystemExit(
            "convert_esm2_weights.py needs torch + fair-esm:\n"
            "    pip install torch fair-esm\n"
            f"(import failed: {exc})"
        ) from exc

    if torch_hub_dir:
        os.environ["TORCH_HOME"] = torch_hub_dir

    # Load esm2_jax directly from its file rather than as `src.design.esm2_jax`:
    # importing through the package would execute src/__init__.py, which drags
    # in pandas/pyrosetta and friends that this offline tool has no need for.
    esm2_jax = _load_esm2_jax()
    ESM2_CONFIGS, ESM2_TOKS = esm2_jax.ESM2_CONFIGS, esm2_jax.ESM2_TOKS

    if model_name not in ESM2_CONFIGS:
        raise SystemExit(
            f"unknown model '{model_name}'; known: {sorted(ESM2_CONFIGS)}"
        )

    print(f"[convert] loading {model_name} via fair-esm (downloads on first use)...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model.eval()

    # Fail loudly if upstream ever reorders the vocabulary: every amino-acid
    # column index in the loss depends on this list.
    if list(alphabet.all_toks) != list(ESM2_TOKS):
        raise SystemExit(
            "fair-esm alphabet does not match esm2_jax.ESM2_TOKS.\n"
            f"  fair-esm: {list(alphabet.all_toks)}\n"
            f"  expected: {list(ESM2_TOKS)}\n"
            "Update ESM2_TOKS (and re-check the loss mapping) before proceeding."
        )

    cfg = ESM2_CONFIGS[model_name]
    num_layers = cfg["num_layers"]
    sd = model.state_dict()

    out = {}
    out["embed_tokens"] = _t(sd["embed_tokens.weight"])            # [V, D]

    # ---- per-layer, stacked along a new leading axis -----------------------
    def stack(fmt, transpose=False):
        mats = []
        for i in range(num_layers):
            arr = _t(sd[fmt.format(i=i)])
            mats.append(arr.T if transpose else arr)
        return np.stack(mats, axis=0)

    layer_spec = {
        "self_attn_layer_norm.scale": ("layers.{i}.self_attn_layer_norm.weight", False),
        "self_attn_layer_norm.bias": ("layers.{i}.self_attn_layer_norm.bias", False),
        "q_proj.kernel": ("layers.{i}.self_attn.q_proj.weight", True),
        "q_proj.bias": ("layers.{i}.self_attn.q_proj.bias", False),
        "k_proj.kernel": ("layers.{i}.self_attn.k_proj.weight", True),
        "k_proj.bias": ("layers.{i}.self_attn.k_proj.bias", False),
        "v_proj.kernel": ("layers.{i}.self_attn.v_proj.weight", True),
        "v_proj.bias": ("layers.{i}.self_attn.v_proj.bias", False),
        "out_proj.kernel": ("layers.{i}.self_attn.out_proj.weight", True),
        "out_proj.bias": ("layers.{i}.self_attn.out_proj.bias", False),
        "final_layer_norm.scale": ("layers.{i}.final_layer_norm.weight", False),
        "final_layer_norm.bias": ("layers.{i}.final_layer_norm.bias", False),
        "fc1.kernel": ("layers.{i}.fc1.weight", True),
        "fc1.bias": ("layers.{i}.fc1.bias", False),
        "fc2.kernel": ("layers.{i}.fc2.weight", True),
        "fc2.bias": ("layers.{i}.fc2.bias", False),
    }
    for out_key, (fmt, transpose) in layer_spec.items():
        out[f"layers.{out_key}"] = stack(fmt, transpose)

    # ---- rotary inverse frequencies ---------------------------------------
    # These are a *registered buffer*, so they travel in the checkpoint and are
    # loaded over the analytically-computed value. In the released ESM-2
    # checkpoints the stored values are float16-rounded (e.g. 0.31616211 where
    # 1/10000**(2/16) = 0.31622776), and fair-esm runs with the rounded ones.
    # Recomputing them analytically therefore does NOT reproduce the reference
    # model: the discrepancy grows with sequence position and shifts every
    # logit. Export what the checkpoint actually contains.
    inv_freq_keys = [k for k in sd if k.endswith("rot_emb.inv_freq")]
    if inv_freq_keys:
        inv_freqs = [_t(sd[k]) for k in sorted(inv_freq_keys)]
        for other in inv_freqs[1:]:
            if not np.array_equal(other, inv_freqs[0]):
                raise SystemExit(
                    "per-layer rot_emb.inv_freq buffers differ; esm2_jax assumes "
                    "one shared rotary table across layers."
                )
        out["rotary_inv_freq"] = inv_freqs[0]
        print(f"[convert] exported rotary inv_freq from checkpoint "
              f"({len(inv_freq_keys)} identical per-layer buffers)")

    # ---- trunk tail + LM head ---------------------------------------------
    out["emb_layer_norm_after.scale"] = _t(sd["emb_layer_norm_after.weight"])
    out["emb_layer_norm_after.bias"] = _t(sd["emb_layer_norm_after.bias"])
    out["lm_head.dense.kernel"] = _t(sd["lm_head.dense.weight"]).T
    out["lm_head.dense.bias"] = _t(sd["lm_head.dense.bias"])
    out["lm_head.layer_norm.scale"] = _t(sd["lm_head.layer_norm.weight"])
    out["lm_head.layer_norm.bias"] = _t(sd["lm_head.layer_norm.bias"])
    out["lm_head.bias"] = _t(sd["lm_head.bias"])

    # RobertaLMHead ties its output projection to the input embedding, so the
    # checkpoint carries `lm_head.weight` as a duplicate of `embed_tokens.weight`.
    # The JAX side reuses `embed_tokens` directly; assert the tying rather than
    # quietly dropping a tensor that might not be a duplicate.
    if ("lm_head.weight" in sd
            and not np.array_equal(_t(sd["lm_head.weight"]), out["embed_tokens"])):
        raise SystemExit(
            "lm_head.weight is not tied to embed_tokens.weight in this "
            "checkpoint; esm2_jax.lm_head assumes tying and would be wrong."
        )

    # Sanity: every checkpoint tensor is either consumed or explicitly skipped.
    consumed = {"embed_tokens.weight", "lm_head.weight", "emb_layer_norm_after.weight",
                "emb_layer_norm_after.bias", "lm_head.dense.weight",
                "lm_head.dense.bias", "lm_head.layer_norm.weight",
                "lm_head.layer_norm.bias", "lm_head.bias"}
    for fmt, _ in layer_spec.values():
        consumed.update(fmt.format(i=i) for i in range(num_layers))
    unconsumed = [
        k for k in sd
        if k not in consumed
        and not k.startswith(_SKIP_PREFIXES)
        and not k.endswith(_SKIP_SUFFIXES)
    ]
    if unconsumed:
        raise SystemExit(
            "checkpoint contains tensors this converter does not handle:\n  "
            + "\n  ".join(sorted(unconsumed))
        )

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"{model_name}.npz")
    json_path = os.path.join(out_dir, f"{model_name}.json")

    np.savez(npz_path, **out)

    digest = hashlib.sha256()
    with open(npz_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)

    meta = {
        "model": model_name,
        "num_layers": num_layers,
        "embed_dim": cfg["embed_dim"],
        "attention_heads": cfg["attention_heads"],
        "vocab_size": int(out["embed_tokens"].shape[0]),
        "alphabet": list(alphabet.all_toks),
        "prepend_bos": bool(alphabet.prepend_bos),
        "append_eos": bool(alphabet.append_eos),
        "layer_norm_eps": 1e-5,
        "token_dropout": True,
        "converter": "tools/convert_esm2_weights.py",
        "source": "fair-esm (facebookresearch/esm), MIT",
        "npz_sha256": digest.hexdigest(),
    }
    with open(json_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    total = sum(int(np.prod(v.shape)) for v in out.values())
    print(f"[convert] wrote {npz_path}")
    print(f"[convert] wrote {json_path}")
    print(f"[convert] {total / 1e6:.1f}M parameters, {os.path.getsize(npz_path) / 1e9:.2f} GB f32")
    return npz_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="esm2_t33_650M_UR50D",
                    help="fair-esm checkpoint name (default: %(default)s)")
    ap.add_argument("--out-dir", required=True,
                    help="directory to write <model>.npz and <model>.json into")
    ap.add_argument("--torch-hub-dir", default=None,
                    help="override TORCH_HOME for the checkpoint download cache")
    args = ap.parse_args(argv)

    # Allow running from the repo root without installing the package.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    convert(args.model, args.out_dir, args.torch_hub_dir)


if __name__ == "__main__":
    main()
