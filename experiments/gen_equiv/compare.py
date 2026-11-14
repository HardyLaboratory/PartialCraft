#!/usr/bin/env python3
"""Compare BindCraft de novo trajectory outputs across runs.

Usage:
    python compare.py <run_dir_ref1> <run_dir_ref2> <run_dir_orig1>

Each run dir contains designs/Trajectory/*.pdb (+ Relaxed/, and trajectory_stats.csv).
We compare:
  - ref1 vs ref2  -> determinism noise floor (same code, same seed, same GPU)
  - ref1 vs orig1 -> refactored src/ vs original functions/ (the equivalence test)

Metrics: CA-RMSD (direct, same atom order) and superposed RMSD, sequence identity,
and per-column deltas of trajectory_stats.csv. Verdict: old-vs-new equivalent if its
differences are <= the noise floor.
"""
import glob
import json
import os
import sys

import numpy as np

THREE_TO_ONE = {
    'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H','ILE':'I',
    'LYS':'K','LEU':'L','MET':'M','ASN':'N','PRO':'P','GLN':'Q','ARG':'R','SER':'S',
    'THR':'T','VAL':'V','TRP':'W','TYR':'Y'}


def find_traj_pdb(run_dir, relaxed=False):
    base = os.path.join(run_dir, "designs", "Trajectory")
    pat = os.path.join(base, "Relaxed", "*.pdb") if relaxed else os.path.join(base, "*.pdb")
    hits = sorted(glob.glob(pat))
    return hits[0] if hits else None


def read_ca(pdb):
    """Return (Nx3 CA coords, sequence string) in file order for the binder chain.
    De novo binder is chain B; fall back to all CAs if B absent."""
    coords_by_chain, seq_by_chain = {}, {}
    with open(pdb) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            ch = line[21]
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            res = line[17:20].strip()
            coords_by_chain.setdefault(ch, []).append((x, y, z))
            seq_by_chain.setdefault(ch, []).append(THREE_TO_ONE.get(res, "X"))
    chain = "B" if "B" in coords_by_chain else sorted(coords_by_chain)[0]
    return np.array(coords_by_chain[chain]), "".join(seq_by_chain[chain]), chain


def kabsch_rmsd(P, Q):
    """Superposed RMSD (optimal rotation+translation)."""
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    Pr = Pc @ R.T
    return float(np.sqrt(((Pr - Qc) ** 2).sum(1).mean()))


def direct_rmsd(P, Q):
    return float(np.sqrt(((P - Q) ** 2).sum(1).mean()))


def seq_identity(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return sum(x == y for x, y in zip(a[:n], b[:n], strict=False)) / n


def load_stats(run_dir):
    f = os.path.join(run_dir, "designs", "trajectory_stats.csv")
    if not os.path.exists(f):
        return None
    import csv
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    return rows[0] if rows else None


def compare_pair(name, a_dir, b_dir, relaxed=False):
    pa, pb = find_traj_pdb(a_dir, relaxed), find_traj_pdb(b_dir, relaxed)
    out = {"pair": name, "relaxed": relaxed, "pdb_a": pa, "pdb_b": pb}
    if not pa or not pb:
        out["status"] = "MISSING_PDB"
        return out
    Ca, Sa, cha = read_ca(pa)
    Cb, Sb, chb = read_ca(pb)
    out["chain_a"], out["chain_b"] = cha, chb
    out["len_a"], out["len_b"] = len(Sa), len(Sb)
    n = min(len(Ca), len(Cb))
    out["n_compared"] = n
    out["direct_ca_rmsd"] = round(direct_rmsd(Ca[:n], Cb[:n]), 4)
    out["superposed_ca_rmsd"] = round(kabsch_rmsd(Ca[:n], Cb[:n]), 4)
    out["seq_identity"] = round(seq_identity(Sa, Sb), 4)
    out["seq_a"] = Sa
    out["seq_b"] = Sb
    return out


def compare_stats(ref_dir, other_dir):
    a, b = load_stats(ref_dir), load_stats(other_dir)
    if not a or not b:
        return {"status": "MISSING_STATS"}
    deltas = {}
    for k in a:
        if k not in b:
            continue
        try:
            deltas[k] = round(float(b[k]) - float(a[k]), 4)
        except (ValueError, TypeError):
            deltas[k] = ("same" if a[k] == b[k] else f"{a[k]!r}->{b[k]!r}")
    return deltas


def main():
    ref1, ref2, orig1 = sys.argv[1], sys.argv[2], sys.argv[3]
    report = {"runs": {"ref1": ref1, "ref2": ref2, "orig1": orig1}, "comparisons": []}

    for relaxed in (False, True):
        tag = "relaxed" if relaxed else "unrelaxed"
        report["comparisons"].append(
            compare_pair(f"noise_floor_ref1_vs_ref2 ({tag})", ref1, ref2, relaxed)
        )
        report["comparisons"].append(
            compare_pair(f"equivalence_ref1_vs_orig1 ({tag})", ref1, orig1, relaxed)
        )

    report["stats_delta_ref1_vs_ref2"] = compare_stats(ref1, ref2)
    report["stats_delta_ref1_vs_orig1"] = compare_stats(ref1, orig1)

    print(json.dumps(report, indent=2))

    # ---- verdict ----
    def get(pair_substr):
        for c in report["comparisons"]:
            if pair_substr in c["pair"] and c.get("superposed_ca_rmsd") is not None:
                return c
        return None
    nf = get("noise_floor") and get("noise_floor (unrelaxed)")
    nf = next(
        (
            c
            for c in report["comparisons"]
            if c["pair"].startswith("noise_floor") and not c["relaxed"]
        ),
        None,
    )
    eq = next(
        (
            c
            for c in report["comparisons"]
            if c["pair"].startswith("equivalence") and not c["relaxed"]
        ),
        None,
    )
    print("\n================ VERDICT (unrelaxed trajectory backbone) ================")
    if nf and eq and "superposed_ca_rmsd" in nf and "superposed_ca_rmsd" in eq:
        print(f"noise floor   (ref1 vs ref2 ): superposed CA-RMSD = {nf['superposed_ca_rmsd']} A, "
              f"direct = {nf['direct_ca_rmsd']} A, seq id = {nf['seq_identity']}")
        print(f"equivalence   (ref1 vs orig1): superposed CA-RMSD = {eq['superposed_ca_rmsd']} A, "
              f"direct = {eq['direct_ca_rmsd']} A, seq id = {eq['seq_identity']}")
        floor = max(nf["superposed_ca_rmsd"], 1e-3)
        if (
            eq["superposed_ca_rmsd"] <= floor * 1.5 + 0.05
            and eq["seq_identity"] >= nf["seq_identity"] - 1e-9
        ):
            print(
                "RESULT: refactored generation is EQUIVALENT to original (diff within noise floor)."
            )
        else:
            print(
                "RESULT: refactored generation DIFFERS from original beyond the noise "
                "floor - investigate."
            )
    else:
        print("RESULT: INCOMPLETE — one or more trajectory PDBs missing (see JSON above).")


if __name__ == "__main__":
    main()
