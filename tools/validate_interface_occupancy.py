#!/usr/bin/env python3
"""Measure the interface occupancy term against the statistic BindCraft records.

The endpoint of §5.9 is BindCraft's ``PackStat`` column, which is
``InterfaceAnalyzerMover.get_interface_packstat()`` on the FastRelax-ed complex
(``score_interface`` in ``src/scoring/rosetta_scorer.py``). It is **not**
``core.scoring.packstat.compute_packing_score`` on the binder monomer, which
``tools/validate_nudge_terms.py`` measures the cavity penalty against; the two
agree at Spearman +0.20 on 624 structures. This tool measures against the first.

Input
-----
``per_design_interface.csv`` from the ``packstat-predictability`` experiment,
which carries, per design:

* ``path``          the two-chain PDB, chain A the binder;
* ``bc_packstat``   BindCraft's tabulated ``PackStat``, one call on its own
                    AlphaFold2 structure;
* ``ifps_rel_r0..5``  six independent ``get_interface_packstat()`` calls on the
                    FastRelax-ed complex, whose mean has ICC 0.954 against
                    0.776 for a single call;
* ``sc_rel``        Rosetta ``ShapeComplementarity`` from the same
                    ``InterfaceAnalyzerMover`` call, for §5.9's C3 contingency.

Output
------
``interface_occupancy_agreement.json`` and ``.csv`` in ``--out-dir``.
Correlations are reported as the agreement of **minus the penalty** with each
endpoint, since the penalty is a deficit and a well-packed interface scores low
on it; the raw signed Spearman is written alongside, so the direction is never
inferred.

Run
---
    python tools/validate_interface_occupancy.py \
        --designs $SCRATCH/packstat-predictability/per_design_interface.csv \
        --out-dir $SCRATCH/interface_occupancy_validation

``--dump-reference`` prints the pool's occupancy distribution and the median
over interface residues, which is where
``src/design/interface_occupancy.REFERENCE_OCCUPANCY`` comes from.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))


def _load_term_module():
    """Import ``src/design/interface_occupancy.py`` without ``src/__init__``.

    Same synthetic-package trick as ``tests/conftest.py`` and
    ``tools/validate_nudge_terms.py``: ``src/__init__.py`` pulls in pandas and
    pyrosetta, which this term does not need.
    """
    import importlib.util
    import types

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
    directory = os.path.join(root, "src", "design")
    pkg_name = "_nudge_terms"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [directory]
        sys.modules[pkg_name] = pkg

    out = {}
    for name in ("hydrophobicity", "interface_occupancy"):
        full = f"{pkg_name}.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                full, os.path.join(directory, f"{name}.py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
        out[name] = sys.modules[full]
    return out


BACKBONE = ("N", "CA", "C")


def read_backbone(pdb_path, binder_chain="A"):
    """``(binder, target)`` dicts of ``[L, 3]`` N/CA/C arrays, or ``None``.

    Residues missing any of N, CA or C are dropped from both chains, since a
    virtual CB cannot be built for them.
    """
    chains = {}
    with open(pdb_path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom not in BACKBONE:
                continue
            if line[16] not in (" ", "A"):          # altloc
                continue
            chain = line[21]
            key = (line[22:27],)                    # resSeq + icode
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            chains.setdefault(chain, {}).setdefault(key, {})[atom] = xyz

    def stack(chain):
        rows = [r for r in chains.get(chain, {}).values()
                if all(a in r for a in BACKBONE)]
        if not rows:
            return None
        return {a.lower(): np.array([r[a] for r in rows], np.float32)
                for a in BACKBONE}

    binder = stack(binder_chain)
    target_chains = [c for c in sorted(chains) if c != binder_chain]
    if binder is None or not target_chains:
        return None, None
    parts = [stack(c) for c in target_chains]
    parts = [p for p in parts if p is not None]
    if not parts:
        return None, None
    target = {a: np.concatenate([p[a] for p in parts]) for a in ("n", "ca", "c")}
    return binder, target


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra = _rank(a[ok])
    rb = _rank(b[ok])
    return float(np.corrcoef(ra, rb)[0, 1])


def _rank(x):
    """Average ranks, so ties do not shift the correlation."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return sums[inv] / counts[inv]


def partial_spearman(a, b, controls):
    """Spearman of ``a`` and ``b`` with the rank effect of each control removed.

    Says whether an agreement is an interface-size or a binder-length effect.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    controls = [np.asarray(z, float) for z in controls]
    ok = np.isfinite(a) & np.isfinite(b)
    for z in controls:
        ok &= np.isfinite(z)
    if ok.sum() < 10:
        return float("nan")
    design = np.column_stack([_rank(z[ok]) for z in controls] + [np.ones(int(ok.sum()))])

    def residual(v):
        r = _rank(v[ok])
        return r - design @ np.linalg.lstsq(design, r, rcond=None)[0]

    return float(np.corrcoef(residual(a), residual(b))[0, 1])


def boot_ci(a, b, n=2000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 10:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = [spearman(a[i], b[i])
            for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def per_residue_occupancy(mod, binder, target, **kwargs):
    """``(occupancy, interface_weight)`` over the whole complex, as numpy."""
    import jax.numpy as jnp

    io = mod["interface_occupancy"]
    hyd = mod["hydrophobicity"]
    cb_b = hyd.virtual_cb(jnp.asarray(binder["n"]), jnp.asarray(binder["ca"]),
                          jnp.asarray(binder["c"]))
    cb_t = hyd.virtual_cb(jnp.asarray(target["n"]), jnp.asarray(target["ca"]),
                          jnp.asarray(target["c"]))
    occ = io.soft_occupancy(io.concat_cb(cb_b, cb_t),
                            kwargs.get("radius", io.OCCUPANCY_RADIUS),
                            kwargs.get("occupancy_temp", io.OCCUPANCY_TEMP))
    w = io.complex_interface_weight(cb_b, cb_t)
    return np.asarray(occ), np.asarray(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True,
                    help="per_design_interface.csv from packstat-predictability")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--binder-chain", default="A")
    ap.add_argument("--reference", type=float, default=None,
                    help="override n*; default is the module constant")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump-reference", action="store_true",
                    help="report the pool occupancy distribution and exit")
    args = ap.parse_args()

    mod = _load_term_module()
    io = mod["interface_occupancy"]
    reference = args.reference if args.reference is not None else io.REFERENCE_OCCUPANCY

    with open(args.designs) as handle:
        rows = [r for r in csv.DictReader(handle) if not r.get("error")]
    if args.limit:
        rows = rows[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)

    if args.dump_reference:
        hard, soft_w, soft_v = [], [], []
        for i, row in enumerate(rows):
            binder, target = read_backbone(row["path"], args.binder_chain)
            if binder is None:
                continue
            occ, w = per_residue_occupancy(mod, binder, target)
            hard.append(occ[w >= 0.5])
            soft_w.append(w)
            soft_v.append(occ)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
        hard = np.concatenate(hard)
        soft_w = np.concatenate(soft_w)
        soft_v = np.concatenate(soft_v)
        order = np.argsort(soft_v)
        cw = np.cumsum(soft_w[order]) / soft_w.sum()
        weighted_median = float(soft_v[order][np.searchsorted(cw, 0.5)])
        out = {
            "n_designs": len(rows),
            "n_interface_residues_w_ge_0p5": int(hard.size),
            "median_occupancy_interface_residues": float(np.median(hard)),
            "mean_occupancy_interface_residues": float(hard.mean()),
            "sd_occupancy_interface_residues": float(hard.std(ddof=1)),
            "q25_occupancy_interface_residues": float(np.percentile(hard, 25)),
            "q75_occupancy_interface_residues": float(np.percentile(hard, 75)),
            "interface_weighted_median_occupancy": weighted_median,
        }
        print(json.dumps(out, indent=2))
        with open(os.path.join(args.out_dir, "reference_occupancy.json"), "w") as fh:
            json.dump(out, fh, indent=2)
        return

    rel_cols = sorted(c for c in rows[0] if c.startswith("ifps_rel_r"))
    out_rows = []
    for i, row in enumerate(rows):
        binder, target = read_backbone(row["path"], args.binder_chain)
        if binder is None:
            continue
        penalty, occupancy, size = io.interface_occupancy_from_backbone(
            binder["n"], binder["ca"], binder["c"],
            target["n"], target["ca"], target["c"], reference=reference)
        calls = [float(row[c]) for c in rel_cols if row.get(c)]
        out_rows.append({
            "design_pdb": row.get("design_pdb", ""),
            "target": row.get("target", ""),
            "condition": row.get("condition", ""),
            "binder_len": row.get("binder_len", ""),
            "penalty": penalty,
            "occupancy": occupancy,
            "interface_size": size,
            "bc_packstat": float(row["bc_packstat"]) if row.get("bc_packstat") else np.nan,
            "ifps_rel_mean": float(np.mean(calls)) if calls else np.nan,
            "ifps_rel_single": calls[0] if calls else np.nan,
            "sc_rel": float(row["sc_rel"]) if row.get("sc_rel") else np.nan,
            # The best backbone-only predictor measured, carried through as the
            # benchmark the term is read against: the same interface packstat
            # on a poly-alanine complex.
            "ifps_polyA": float(row["ifps_polyA"]) if row.get("ifps_polyA") else np.nan,
        })
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    with open(os.path.join(args.out_dir, "interface_occupancy_agreement.csv"),
              "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    def col(k):
        return np.array([r[k] for r in out_rows], float)
    targets = np.array([r["target"] for r in out_rows])
    size = col("interface_size")
    length = np.array([float(r["binder_len"] or "nan") for r in out_rows])

    terms = (("penalty", -col("penalty")),
             ("occupancy", col("occupancy")),
             ("interface_size", size),
             ("polyalanine_benchmark", col("ifps_polyA")))
    endpoints = ("bc_packstat", "ifps_rel_mean", "ifps_rel_single", "sc_rel")

    agreement = {}
    for term_name, term in terms:
        for endpoint in endpoints:
            y = col(endpoint)
            lo, hi = boot_ci(term, y)
            entry = {
                "spearman": spearman(term, y), "ci95": [lo, hi],
                "n": int((np.isfinite(term) & np.isfinite(y)).sum()),
                # Omitted for interface_size itself, which is one of the
                # controls and would be regressed against itself.
                "partial_given_interface_size_and_length":
                    None if term_name == "interface_size"
                    else partial_spearman(term, y, [size, length]),
                "by_target": {},
            }
            for t in sorted(set(targets)):
                mask = targets == t
                tlo, thi = boot_ci(term[mask], y[mask])
                entry["by_target"][t] = {
                    "spearman": spearman(term[mask], y[mask]),
                    "ci95": [tlo, thi], "n": int(mask.sum()),
                }
            agreement[f"{term_name}__{endpoint}"] = entry

    summary = {
        "n": len(out_rows),
        "reference_occupancy": reference,
        "radius": io.OCCUPANCY_RADIUS,
        "occupancy_temp": io.OCCUPANCY_TEMP,
        "deficit_temp": io.DEFICIT_TEMP,
        "note": ("agreement is reported for MINUS the penalty, which is a "
                 "deficit: a well-packed interface scores low on it. "
                 "bc_packstat is one call on BindCraft's AlphaFold2 structure; "
                 "the term here is computed on the Boltz-2 re-prediction, so "
                 "that comparison crosses a structure-prediction step. "
                 "ifps_rel_mean is the 6-call mean on the FastRelax-ed complex "
                 "of the same structure the term reads. Every entry carries a "
                 "per-target breakdown, because most of the pooled correlation "
                 "of every predictor here is between the two targets, and the "
                 "poly-alanine benchmark to read the term against."),
        "endpoint_reliability": {
            "icc_single_call": 0.776, "icc_six_call_mean": 0.954,
            "ceiling_against_single_call": 0.881,
            "ceiling_against_six_call_mean": 0.977,
        },
        "agreement": agreement,
    }
    path = os.path.join(args.out_dir, "interface_occupancy_agreement.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
