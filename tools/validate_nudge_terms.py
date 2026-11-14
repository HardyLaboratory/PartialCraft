#!/usr/bin/env python3
"""Measure each differentiable nudge term against its reference statistic.

Reads the artefacts written by ``tools/nudge_term_reference.py`` -- backbone
coordinates, sequence one-hots and both the pre-registered numpy reference and
PyRosetta -- evaluates the four loss terms on the same structures, and writes

* ``agreement.json``  one entry per term: n, Spearman, Pearson, mean absolute
  difference, the reference it was measured against, and ``recorded_spearman``,
  which the guard tests in ``tests/`` compare future runs to;
* ``agreement.csv``   the per-design values behind those numbers.

The terms are evaluated exactly as the loss graph evaluates them, on the same
backbone atoms, with one substitution that has to be spelled out: the
off-epitope term reads AlphaFold2's distogram, which these deposited structures
do not carry. On a structure whose coordinates are known, the distogram contact
probability at 8 A *is* the indicator ``d_CB < 8 A``, so that indicator is used
here. It measures the term's statistic, not the term's behaviour under an
uncertain prediction.

Calibration
-----------
``--calibrate`` grid-searches the SAP neighbourhood radius and exposure
sigmoid, and the cavity term's target density, on a random half of the designs
and reports the agreement on the other half. Constants chosen this way are
reported with both halves so the fit is visible.

Run
---
    python tools/validate_nudge_terms.py --reference-dir $SCRATCH/nudge_validation
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

import jax
import jax.numpy as jnp


def _load_design_modules():
    """Import the loss modules without executing ``src/__init__``.

    ``src/__init__.py`` pulls in pandas and pyrosetta, which these terms do not
    need. Same synthetic-package trick as ``tests/conftest.py``.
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
    for name in ("hydrophobicity", "sap_loss", "burial_losses", "epitope_loss"):
        full = f"{pkg_name}.{name}"
        if full in sys.modules:
            out[name] = sys.modules[full]
            continue
        spec = importlib.util.spec_from_file_location(
            full, os.path.join(directory, f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
        out[name] = module
    return out


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def load_designs(reference_dir):
    """``(rows, arrays)`` -- CSV rows and a per-design dict of arrays."""
    csv_path = os.path.join(reference_dir, "nudge_term_reference.csv")
    npz_path = os.path.join(reference_dir, "nudge_term_reference.npz")
    with open(csv_path) as handle:
        rows = list(csv.DictReader(handle))
    z = np.load(npz_path, allow_pickle=True)

    designs = []
    for row in rows:
        if row.get("error"):
            continue
        did = row["design_id"]
        arrays = {}
        ok = True
        for field in ("binder_n", "binder_ca", "binder_c", "binder_o",
                      "target_n", "target_ca", "target_c",
                      "binder_seq_onehot", "ml_sap_per_res", "hotspot_idx"):
            key = f"{did}::{field}"
            if key not in z.files:
                ok = False
                break
            arrays[field] = np.asarray(z[key])
        if not ok:
            continue
        # a residue with a missing backbone atom cannot be scored; these
        # structures are complete, so this is a guard rather than a filter
        if any(not np.isfinite(arrays[k]).all()
               for k in ("binder_n", "binder_ca", "binder_c", "binder_o",
                         "target_n", "target_ca", "target_c")):
            continue
        designs.append((row, arrays))
    return designs


# --- the four terms, evaluated on real coordinates --------------------------


def sap_values(mods, arrays, radius=None, midpoint=None, scale=None, temp=None):
    sapmod = mods["sap_loss"]
    kwargs = {}
    if radius is not None:
        kwargs["radius"] = radius
    if midpoint is not None:
        kwargs["exposure_midpoint"] = midpoint
    if scale is not None:
        kwargs["exposure_scale"] = scale
    per_res = sapmod.per_residue_sap(
        jnp.asarray(arrays["binder_seq_onehot"]),
        jnp.asarray(arrays["binder_n"]), jnp.asarray(arrays["binder_ca"]),
        jnp.asarray(arrays["binder_c"]), **kwargs)
    softmax_temp = sapmod.SOFTMAX_TEMP if temp is None else temp
    return {"sap_max": float(sapmod.soft_max(per_res, softmax_temp)),
            "sap_hardmax": float(per_res.max()),
            "sap_total": float(jax.nn.relu(per_res).sum()),
            "per_res": np.asarray(per_res)}


def buried_unsat_value(mods, arrays):
    bur = mods["burial_losses"]
    return float(bur.buried_unpaired_polars(
        jnp.asarray(arrays["binder_seq_onehot"]),
        jnp.asarray(arrays["binder_n"]), jnp.asarray(arrays["binder_ca"]),
        jnp.asarray(arrays["binder_c"]), jnp.asarray(arrays["binder_o"])))


def cavity_values(mods, arrays, target_density=None):
    bur = mods["burial_losses"]
    kwargs = {} if target_density is None else {"target_density": target_density}
    penalty, density = bur.cavity_penalty(
        jnp.asarray(arrays["binder_n"]), jnp.asarray(arrays["binder_ca"]),
        jnp.asarray(arrays["binder_c"]), **kwargs)
    return {"cavity": float(penalty), "core_density": float(density)}


def off_epitope_value(mods, arrays, contact_distance=8.0, shell=8.0):
    """The loss's statistic, with the distogram replaced by the true geometry.

    ``get_contact_map(outputs, 8.0)`` is the distogram's probability that a CB
    pair is within 8 A. On a structure with known coordinates that probability
    is the indicator itself, so the indicator is what is scored here.
    """
    epi, hyd = mods["epitope_loss"], mods["hydrophobicity"]
    cb_b = np.asarray(hyd.virtual_cb(jnp.asarray(arrays["binder_n"]),
                                     jnp.asarray(arrays["binder_ca"]),
                                     jnp.asarray(arrays["binder_c"])))
    cb_t = np.asarray(hyd.virtual_cb(jnp.asarray(arrays["target_n"]),
                                     jnp.asarray(arrays["target_ca"]),
                                     jnp.asarray(arrays["target_c"])))
    d = np.linalg.norm(cb_b[:, None, :] - cb_t[None, :, :], axis=-1)
    contact = (d < contact_distance).astype(np.float64)
    total = contact.sum()
    if total == 0:
        return {"off_epitope": float("nan"), "strict_off_epitope": float("nan"),
                "n_soft_contacts": 0.0}

    hotspots = np.asarray(arrays["hotspot_idx"], dtype=np.int32)
    epitope = np.asarray(epi.epitope_shell_mask(
        np.asarray(arrays["target_ca"]), hotspots, shell))
    strict = np.zeros(len(cb_t), np.float32)
    strict[hotspots] = 1.0
    return {"off_epitope": float(1.0 - (contact * epitope[None, :]).sum() / total),
            "strict_off_epitope": float(1.0 - (contact * strict[None, :]).sum() / total),
            "n_soft_contacts": float(total)}


# --- calibration ------------------------------------------------------------


def calibrate_sap(mods, designs, train, ml_sap_max):
    best = None
    for radius in (7.0, 8.0, 9.0, 10.0, 11.0, 12.0):
        for midpoint in (2.5, 3.5, 4.5, 5.5):
            for scale in (1.0, 1.5, 2.5):
                got = np.array([sap_values(mods, a, radius, midpoint, scale)["sap_max"]
                                for _, a in [designs[i] for i in train]])
                rho = spearman(got, ml_sap_max[train])
                if best is None or rho > best[0]:
                    best = (rho, radius, midpoint, scale)
    return best


def calibrate_cavity(mods, designs, train, packstat):
    best = None
    for target in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
        got = np.array([cavity_values(mods, a, target)["cavity"]
                        for _, a in [designs[i] for i in train]])
        rho = spearman(got, packstat[train])
        if best is None or abs(rho) > abs(best[0]):
            best = (rho, target)
    return best


# --- main -------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-dir", required=True,
                    help="directory holding the design complexes to validate against")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--calibrate", action="store_true",
                    help="grid-search SAP and cavity constants on a random half")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = args.out_dir or args.reference_dir
    os.makedirs(out_dir, exist_ok=True)

    mods = _load_design_modules()
    designs = load_designs(args.reference_dir)
    n = len(designs)
    print(f"{n} designs loaded from {args.reference_dir}")

    ml_sap_max = np.array([float(r["ml_sap_max"]) for r, _ in designs])
    ml_sap_total = np.array([float(r["ml_sap_total"]) for r, _ in designs])
    ml_buns = np.array([float(r["ml_buried_unsat_polars"]) for r, _ in designs])
    ros_buns = np.array([float(r["rosetta_buried_unsat"]) for r, _ in designs])
    ros_sap = np.array([float(r["rosetta_sap"]) for r, _ in designs])
    ros_sap_max = np.array([float(r["rosetta_sap_max"]) for r, _ in designs])
    packstat = np.array([float(r["rosetta_packstat"]) for r, _ in designs])
    ml_off = np.array([float(r["ml_off_epitope_fraction"]) for r, _ in designs])
    ml_strict = np.array([float(r["ml_strict_off_epitope_fraction"]) for r, _ in designs])

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    train, test = order[: n // 2], order[n // 2:]

    calibration = {}
    sap_kwargs = {}
    cavity_target = None
    if args.calibrate:
        rho, radius, midpoint, scale = calibrate_sap(mods, designs, train, ml_sap_max)
        calibration["sap"] = {"train_spearman": rho, "radius": radius,
                              "exposure_midpoint": midpoint, "exposure_scale": scale}
        sap_kwargs = {"radius": radius, "midpoint": midpoint, "scale": scale}
        print(f"SAP calibration on {len(train)} designs: rho={rho:+.3f} "
              f"radius={radius} midpoint={midpoint} scale={scale}")

        rho, target = calibrate_cavity(mods, designs, train, packstat)
        calibration["cavity"] = {"train_spearman": rho, "target_density": target}
        cavity_target = target
        print(f"cavity calibration on {len(train)} designs: rho={rho:+.3f} "
              f"target_density={target}")

    rows = []
    per_res_rho = []
    for (row, arrays) in designs:
        sap = sap_values(mods, arrays, **sap_kwargs)
        cav = cavity_values(mods, arrays, cavity_target)
        off = off_epitope_value(mods, arrays)
        per_res_rho.append(spearman(sap["per_res"], arrays["ml_sap_per_res"]))
        rows.append({
            "design_id": row["design_id"],
            "binder_len": row["binder_len"],
            "jax_sap_max": sap["sap_max"],
            "jax_sap_hardmax": sap["sap_hardmax"],
            "jax_sap_total": sap["sap_total"],
            "jax_sap_per_res_spearman": per_res_rho[-1],
            "jax_buried_unsat": buried_unsat_value(mods, arrays),
            "jax_cavity": cav["cavity"],
            "jax_core_density": cav["core_density"],
            "jax_off_epitope": off["off_epitope"],
            "jax_strict_off_epitope": off["strict_off_epitope"],
            "ml_sap_max": row["ml_sap_max"],
            "ml_sap_total": row["ml_sap_total"],
            "ml_buried_unsat_polars": row["ml_buried_unsat_polars"],
            "ml_off_epitope_fraction": row["ml_off_epitope_fraction"],
            "ml_strict_off_epitope_fraction": row["ml_strict_off_epitope_fraction"],
            "rosetta_sap": row["rosetta_sap"],
            "rosetta_sap_max": row["rosetta_sap_max"],
            "rosetta_buried_unsat": row["rosetta_buried_unsat"],
            "rosetta_packstat": row["rosetta_packstat"],
        })

    csv_path = os.path.join(out_dir, "agreement.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def col(name):
        return np.array([float(r[name]) for r in rows])

    def entry(term, got, ref, reference, note, subset=None):
        idx = np.arange(len(got)) if subset is None else subset
        rho = spearman(got[idx], ref[idx])
        return {"term": term, "reference": reference, "n": len(idx),
                "spearman": rho, "recorded_spearman": rho,
                "pearson": pearson(got[idx], ref[idx]),
                "mean_abs_difference": float(np.nanmean(np.abs(got[idx] - ref[idx]))),
                "note": note}

    holdout = test if args.calibrate else None
    report = {
        "sap_max": entry(
            "sap", col("jax_sap_max"), ml_sap_max,
            "nudge_metrics_lib.sap -> sap_max (pre-registered)",
            "soft maximum of the differentiable per-residue SAP against the "
            "reference hard maximum" + (" (held-out half)" if args.calibrate else ""),
            holdout),
        "sap_total": entry(
            "sap", col("jax_sap_total"), ml_sap_total,
            "nudge_metrics_lib.sap -> sap_total (pre-registered)",
            "sum of positive per-residue SAP", holdout),
        "sap_max_vs_pyrosetta": entry(
            "sap", col("jax_sap_max"), ros_sap_max,
            "PyRosetta calculate_per_res_sap -> max",
            "PyRosetta's SAP is a different statistic on a different scale; "
            "recorded for completeness, not the pre-registered reference",
            holdout),
        "sap_total_vs_pyrosetta": entry(
            "sap", col("jax_sap_total"), ros_sap,
            "PyRosetta calculate_sap", "as above", holdout),
        "buried_unsat_polars": entry(
            "buried_unsat", col("jax_buried_unsat"), ml_buns,
            "nudge_metrics_lib.buried_unsat_polars (pre-registered)",
            "differentiable count over BACKBONE polar candidates against the "
            "reference count over all heavy N/O"),
        "buried_unsat_vs_pyrosetta": entry(
            "buried_unsat", col("jax_buried_unsat"), ros_buns,
            "PyRosetta BuriedUnsatHbondFilter on the relaxed monomer",
            "different statistic: hydrogens and hbond energies, not geometry"),
        "core_packing": entry(
            "cavity", col("jax_cavity"), packstat,
            "PyRosetta compute_packing_score on the binder monomer",
            "negative agreement is the expected sign: a cavity penalty falls as "
            "PackStat rises" + (" (held-out half)" if args.calibrate else ""),
            holdout),
        "core_density_vs_packstat": entry(
            "cavity", col("jax_core_density"), packstat,
            "PyRosetta compute_packing_score on the binder monomer",
            "the C2 manipulation quantity, mean soft neighbour density over "
            "core residues", holdout),
        "off_epitope_fraction": entry(
            "off_epitope", col("jax_off_epitope"), ml_off,
            "nudge_metrics_lib.off_epitope_fraction (pre-registered)",
            "CB-CB contact indicator at 8 A against the reference's heavy-atom "
            "count at 5 A, same hotspot set and same 8 A CA shell"),
        "strict_off_epitope_fraction": entry(
            "off_epitope", col("jax_strict_off_epitope"), ml_strict,
            "nudge_metrics_lib.off_epitope_fraction -> strict",
            "hotspot residues only, no shell"),
    }
    report["sap_per_residue"] = {
        "term": "sap",
        "reference": "nudge_metrics_lib.sap, per residue",
        "n": len(per_res_rho),
        "spearman": float(np.nanmedian(per_res_rho)),
        "recorded_spearman": float(np.nanmedian(per_res_rho)),
        "pearson": float("nan"),
        "mean_abs_difference": float("nan"),
        "note": "median over designs of the within-design Spearman between the "
                "differentiable and reference per-residue SAP vectors",
    }
    if calibration:
        report["_calibration"] = calibration
    report["_source"] = {"reference_dir": args.reference_dir, "n_designs": n,
                         "seed": args.seed}

    json_path = os.path.join(out_dir, "agreement.json")
    with open(json_path, "w") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)

    print(f"\nwrote {csv_path}\nwrote {json_path}\n")
    width = max(len(k) for k in report if not k.startswith("_"))
    for key, value in sorted(report.items()):
        if key.startswith("_"):
            continue
        print(f"{key:<{width}}  n={value['n']:<4d} "
              f"spearman={value['spearman']:+.3f}  pearson={value['pearson']:+.3f}  "
              f"| {value['reference']}")


if __name__ == "__main__":
    main()
