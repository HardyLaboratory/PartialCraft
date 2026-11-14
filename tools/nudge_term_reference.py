#!/usr/bin/env python3
"""Reference statistics for the four differentiable nudge loss terms.

For a deterministic sample of design complexes this writes one CSV row per
design holding two independent estimates of the same quantity:

* the pre-registered numpy reference (``tools/nudge_metrics_lib.py``, a vendored
  copy of the nudge-screen harness), prefixed ``ml_``;
* PyRosetta, prefixed ``rosetta_``.

Alongside the CSV it writes a single ``.npz`` with the backbone coordinates,
sequence one-hot, per-residue reference SAP and hotspot indices the
differentiable side consumes.

Input structures are two-chain complexes; chain A is the binder, chain B the
target.

PyRosetta APIs used
-------------------
SAP
    ``core.pack.guidance_scoreterms.sap.calculate_sap(pose, score_sel,
    sap_calculate_sel, sasa_sel) -> float`` and
    ``calculate_per_res_sap(pose, score_sel, sap_calculate_sel, sasa_sel)
    -> utility.vector1_double``, all three selectors a ``TrueResidueSelector``.
    Both are the 4-argument overload; the 5-argument overload taking a
    ``SapParameterOptions`` was not used. Run on the hydrogen-added but
    unrelaxed binder monomer, matching the coordinates the numpy reference
    sees.
BuriedUnsatHbonds
    ``core.simple_metrics.metrics.BuriedUnsatHbondsSimpleMetric`` does not
    exist in this PyRosetta build (2025.45+release.d79cb06). The filter is used
    instead, via
    ``protocols.rosetta_scripts.XmlObjects.static_get_filter('<BuriedUnsatHbonds
    report_all_heavy_atom_unsats="true" scorefxn="scorefxn"
    ignore_surface_res="false" use_ddG_style="false" dalphaball_sasa="1"
    probe_radius="1.1" burial_cutoff_apo="0.2" confidence="0" />')`` and
    ``filter.report_sm(pose)``. This is BindCraft's own XML with
    ``use_ddG_style`` turned off, because the pose here is a monomer and not an
    interface. ``dalphaball_sasa="1"`` needs ``DAlphaBall.gcc``; its path is
    passed to ``pyrosetta.init`` as ``-holes:dalphaball``.
PackStat
    ``core.scoring.packstat.compute_packing_score(pose, oversample)``, the
    ``(Pose, int)`` overload.

Relax protocol
--------------
``protocols.relax.FastRelax(ref2015, repeats)`` with
``constrain_relax_to_start_coords(True)`` and ``ramp_down_constraints(False)``,
default ``--relax-repeats 5``. Measured cost is about 27 s for a 100-residue
binder and 9 s at ``--relax-repeats 1``, so the default protocol costs roughly
45 CPU-minutes for 100 designs and about 15 min wall on 4 workers. This is the
standard FastRelax protocol, not a shortened one.

``rosetta_buried_unsat`` is measured on the relaxed monomer, as the plan
requires. ``rosetta_buried_unsat_norelax`` is the same filter on the unrelaxed
monomer and is recorded only so the effect of relaxation is visible.
"""

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nudge_metrics_lib as ml

# ColabDesign / AlphaFold restype order.
RESTYPES = "ARNDCQEGHILKMFPSTWYV"
RESTYPE_IDX = {a: i for i, a in enumerate(RESTYPES)}

N_HOTSPOTS = 5
CONTACT_DIST = ml.CONTACT_DIST  # 5.0 A, heavy atom to heavy atom

#: Glob for the design complexes to score. There is no default location: set
#: NUDGE_REFERENCE_GLOB, or pass the glob on the command line.
DEFAULT_GLOB = os.environ.get("NUDGE_REFERENCE_GLOB", "")

BUNS_XML = ('<BuriedUnsatHbonds report_all_heavy_atom_unsats="true" '
            'scorefxn="scorefxn" ignore_surface_res="false" '
            'use_ddG_style="false" dalphaball_sasa="1" probe_radius="1.1" '
            'burial_cutoff_apo="0.2" confidence="0" />')

COLUMNS = [
    "design_id", "pdb", "path", "binder_len", "binder_seq",
    "target_id", "target_len",
    "ml_sap_max", "ml_sap_total", "ml_buried_unsat_polars",
    "n_contacts", "hotspot_idx",
    "ml_off_epitope_fraction", "ml_strict_off_epitope_fraction",
    "rosetta_sap", "rosetta_sap_max",
    "rosetta_buried_unsat", "rosetta_buried_unsat_norelax",
    "rosetta_packstat", "rosetta_packstat_complex",
    "rosetta_relax_rmsd", "rosetta_score_start", "rosetta_score_relaxed",
    "error",
]

# Per-worker PyRosetta state, set by _init_worker.
_PR = None
_SFXN = None
_BUNS = None
_TRUE_SEL = None
_FASTRELAX = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def design_ids(paths):
    """Unique id per path. Basenames collide across phaseA and phaseB, so the
    id is the path below the common prefix with separators replaced."""
    paths = list(paths)
    if len(paths) == 1:
        return {paths[0]: os.path.splitext(os.path.basename(paths[0]))[0]}
    prefix = os.path.commonpath(paths)
    out = {}
    for p in paths:
        rel = os.path.relpath(p, prefix)
        rel = os.path.splitext(rel)[0]
        out[p] = rel.replace(os.sep, "__")
    return out


def backbone_array(residues, names):
    """[L, len(names), 3] backbone coordinates; NaN where an atom is absent."""
    out = np.full((len(residues), len(names), 3), np.nan, dtype=np.float32)
    for i, r in enumerate(residues):
        for k, nm in enumerate(names):
            try:
                j = r["names"].index(nm)
            except ValueError:
                continue
            out[i, k] = r["xyz"][j]
    return out


def onehot(seq):
    out = np.zeros((len(seq), len(RESTYPES)), dtype=np.float32)
    for i, aa in enumerate(seq):
        j = RESTYPE_IDX.get(aa)
        if j is not None:
            out[i, j] = 1.0
    return out


def contact_counts(binder_res, target_res):
    """Heavy-atom contacts (<= CONTACT_DIST) per target residue."""
    bx = np.concatenate([r["xyz"] for r in binder_res], axis=0)
    tx = np.concatenate([r["xyz"] for r in target_res], axis=0)
    owner = np.concatenate([[i] * len(r["elems"])
                            for i, r in enumerate(target_res)]).astype(int)
    pair = np.linalg.norm(bx[:, None, :] - tx[None, :, :], axis=-1) <= CONTACT_DIST
    counts = np.zeros(len(target_res), dtype=int)
    np.add.at(counts, owner, pair.sum(axis=0))
    return counts


def split_chains(path, binder_chain):
    """(binder residues, target residues, structure) from one complex PDB."""
    st = ml.read_pdb(path)
    if binder_chain not in st.chains:
        raise ValueError(f"chain {binder_chain} absent, chains={list(st.chains)}")
    binder = st.chains[binder_chain]
    others = [c for c in st.chains if c != binder_chain]
    if not others:
        raise ValueError("no target chain")
    tc = max(others, key=lambda c: len(st.chains[c]))
    return binder, st.chains[tc], st


# ---------------------------------------------------------------------------
# stage 1: target grouping and hotspot definition
# ---------------------------------------------------------------------------

def target_sequence(args):
    path, binder_chain = args
    try:
        _, target, _ = split_chains(path, binder_chain)
        return path, "".join(r["aa"] for r in target)
    except Exception:
        return path, None


def define_hotspots(first_path, binder_chain):
    """0-based indices into the target chain of the N_HOTSPOTS target residues
    with the most heavy-atom contacts to the binder, in this one design."""
    binder, target, _ = split_chains(first_path, binder_chain)
    counts = contact_counts(binder, target)
    # Stable sort so ties resolve to the lower residue index.
    order = np.argsort(-counts, kind="stable")
    return sorted(int(i) for i in order[:N_HOTSPOTS])


# ---------------------------------------------------------------------------
# stage 2: per-design metrics
# ---------------------------------------------------------------------------

def _init_worker(skip_rosetta, dalphaball, relax_repeats, seed):
    global _PR, _SFXN, _BUNS, _TRUE_SEL, _FASTRELAX
    if skip_rosetta:
        return
    import pyrosetta as pr
    flags = ("-ignore_unrecognized_res -ignore_zero_occupancy -mute all "
             f"-holes:dalphaball {dalphaball} "
             f"-constant_seed -jran {seed}")
    pr.init(flags)
    from pyrosetta.rosetta.core.select.residue_selector import TrueResidueSelector
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects
    _PR = pr
    _SFXN = pr.create_score_function("ref2015")
    _TRUE_SEL = TrueResidueSelector()
    _BUNS = XmlObjects.static_get_filter(BUNS_XML)
    fr = FastRelax(_SFXN, relax_repeats)
    fr.constrain_relax_to_start_coords(True)
    fr.ramp_down_constraints(False)
    fr.min_type("lbfgs_armijo_nonmonotone")
    _FASTRELAX = fr


def rosetta_metrics(path, binder_chain, packstat_oversample):
    """PyRosetta reference values for one complex."""
    pr = _PR
    from pyrosetta.rosetta.core.pack.guidance_scoreterms import sap as sapmod
    from pyrosetta.rosetta.core.scoring import CA_rmsd, packstat

    pose = pr.pose_from_pdb(path)
    info = pose.pdb_info()
    idx = None
    for ci in range(1, pose.num_chains() + 1):
        if info.chain(pose.chain_begin(ci)) == binder_chain:
            idx = ci
            break
    if idx is None:
        raise ValueError(f"chain {binder_chain} not in pose")
    binder = pose.split_by_chain(idx)

    out = {}
    # Scoring builds and idealises hydrogens on the full-atom pose.
    out["rosetta_score_start"] = float(_SFXN(binder))
    out["rosetta_sap"] = float(
        sapmod.calculate_sap(binder, _TRUE_SEL, _TRUE_SEL, _TRUE_SEL))
    per_res = np.asarray(list(
        sapmod.calculate_per_res_sap(binder, _TRUE_SEL, _TRUE_SEL, _TRUE_SEL)),
        dtype=float)
    out["rosetta_sap_max"] = float(per_res.max()) if per_res.size else np.nan
    out["rosetta_packstat"] = float(
        packstat.compute_packing_score(binder, packstat_oversample))
    out["rosetta_packstat_complex"] = float(
        packstat.compute_packing_score(pose, packstat_oversample))
    out["rosetta_buried_unsat_norelax"] = float(_BUNS.report_sm(binder))

    relaxed = pr.Pose()
    relaxed.assign(binder)
    _FASTRELAX.apply(relaxed)
    out["rosetta_score_relaxed"] = float(_SFXN(relaxed))
    out["rosetta_relax_rmsd"] = float(CA_rmsd(binder, relaxed))
    out["rosetta_buried_unsat"] = float(_BUNS.report_sm(relaxed))
    return out


def process(job):
    """One design. Returns (row dict, npz arrays dict)."""
    (path, did, binder_chain, target_id, hotspot_idx,
     skip_rosetta, packstat_oversample) = job
    row = dict.fromkeys(COLUMNS, "")
    row.update(design_id=did, pdb=os.path.basename(path), path=path,
               target_id=target_id,
               hotspot_idx=";".join(str(i) for i in hotspot_idx))
    arrays = {}
    errors = []
    try:
        binder, target, st = split_chains(path, binder_chain)
        bseq = "".join(r["aa"] for r in binder)
        row["binder_len"] = len(binder)
        row["binder_seq"] = bseq
        row["target_len"] = len(target)

        # Cross-check against the pre-registered chain assignment, which picks
        # the binder by sequence rather than by chain letter.
        if st.binder_chain(bseq) != binder_chain:
            errors.append("binder_chain_mismatch")

        sasa, radii, owner = ml.atom_sasa(binder)
        rel = ml.residue_rel_sasa(binder, sasa, owner)
        s = ml.sap(binder, rel)
        row["ml_sap_max"] = float(s.max())
        row["ml_sap_total"] = float(s[s > 0].sum())
        row["ml_buried_unsat_polars"] = int(
            ml.buried_unsat_polars(binder, sasa, radii, owner))

        oe = ml.off_epitope_fraction(binder, target, list(hotspot_idx))
        row["n_contacts"] = int(oe["n_contacts"])
        row["ml_off_epitope_fraction"] = float(oe["off_epitope_fraction"])
        row["ml_strict_off_epitope_fraction"] = float(
            oe["strict_off_epitope_fraction"])

        bb = backbone_array(binder, ["N", "CA", "C", "O"])
        tb = backbone_array(target, ["N", "CA", "C"])
        if np.isnan(bb).any() or np.isnan(tb).any():
            errors.append("missing_backbone_atoms")
        arrays = {
            "binder_n": bb[:, 0], "binder_ca": bb[:, 1],
            "binder_c": bb[:, 2], "binder_o": bb[:, 3],
            "target_n": tb[:, 0], "target_ca": tb[:, 1], "target_c": tb[:, 2],
            "binder_seq_onehot": onehot(bseq),
            "ml_sap_per_res": s.astype(np.float32),
            "hotspot_idx": np.asarray(hotspot_idx, dtype=np.int32),
        }
    except Exception as exc:
        errors.append(f"metrics_lib:{type(exc).__name__}:{exc}")

    if not skip_rosetta:
        try:
            row.update(rosetta_metrics(path, binder_chain, packstat_oversample))
        except Exception as exc:
            errors.append(f"pyrosetta:{type(exc).__name__}:{exc}")

    row["error"] = ";".join(errors)
    return row, arrays


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100,
                    help="sample size (0 = every design)")
    ap.add_argument("--seed", type=int, default=0,
                    help="sampling seed, also PyRosetta's constant seed")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--pdb-glob", default=DEFAULT_GLOB, required=not DEFAULT_GLOB,
                    help="glob matching the design complexes to score; defaults to "
                         "$NUDGE_REFERENCE_GLOB when that is set")
    ap.add_argument("--binder-chain", default="A")
    ap.add_argument("--skip-rosetta", action="store_true",
                    help="metrics_lib columns only, no PyRosetta needed")
    ap.add_argument("--relax-repeats", type=int, default=5,
                    help="FastRelax repeats on the binder monomer")
    ap.add_argument("--packstat-oversample", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--dalphaball", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "functions", "DAlphaBall.gcc"))
    ap.add_argument("--prefix", default="nudge_term_reference")
    args = ap.parse_args(argv)

    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    candidates = sorted(glob.glob(args.pdb_glob))
    if not candidates:
        ap.error(f"no PDBs matched {args.pdb_glob}")
    print(f"[1/4] {len(candidates)} candidate PDBs", flush=True)

    if not args.skip_rosetta and not os.path.exists(args.dalphaball):
        ap.error(f"DAlphaBall.gcc not found at {args.dalphaball}")

    ctx = __import__("multiprocessing").get_context("spawn")
    pool_kw = {"max_workers": args.workers, "mp_context": ctx,
                   "initializer": _init_worker,
                   "initargs": (args.skip_rosetta, args.dalphaball,
                             args.relax_repeats, args.seed)}

    # Target grouping over the FULL candidate list, so the hotspot set for a
    # target does not depend on --n.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        tseqs = dict(ex.map(target_sequence,
                            [(p, args.binder_chain) for p in candidates],
                            chunksize=16))
    seq_to_target, target_first = {}, {}
    for p in candidates:
        s = tseqs.get(p)
        if s is None:
            continue
        if s not in seq_to_target:
            seq_to_target[s] = f"T{len(seq_to_target) + 1}"
            target_first[seq_to_target[s]] = p
    print(f"[2/4] {len(seq_to_target)} distinct targets", flush=True)

    hotspots = {}
    for tid, first in target_first.items():
        hotspots[tid] = define_hotspots(first, args.binder_chain)
        print(f"       {tid} hotspots {hotspots[tid]} from {first}", flush=True)

    usable = [p for p in candidates if tseqs.get(p) is not None]
    if args.n and args.n < len(usable):
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(usable), size=args.n, replace=False)
        selected = sorted(usable[i] for i in pick)
    else:
        selected = usable
    ids = design_ids(selected)
    print(f"[3/4] {len(selected)} designs sampled (seed {args.seed})",
          flush=True)

    jobs = [(p, ids[p], args.binder_chain, seq_to_target[tseqs[p]],
             hotspots[seq_to_target[tseqs[p]]], args.skip_rosetta,
             args.packstat_oversample) for p in selected]

    rows, npz = [], {}
    done = 0
    with ProcessPoolExecutor(**pool_kw) as ex:
        for row, arrays in ex.map(process, jobs, chunksize=1):
            rows.append(row)
            for k, v in arrays.items():
                npz[f"{row['design_id']}::{k}"] = v
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"       {done}/{len(jobs)} "
                      f"({time.time() - t_start:.0f}s)", flush=True)

    rows.sort(key=lambda r: r["design_id"])
    csv_path = os.path.join(args.out, f"{args.prefix}.csv")
    npz_path = os.path.join(args.out, f"{args.prefix}.npz")

    import csv as _csv
    with open(csv_path, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    npz["_design_id"] = np.asarray([r["design_id"] for r in rows])
    npz["_pdb"] = np.asarray([r["pdb"] for r in rows])
    npz["_path"] = np.asarray([r["path"] for r in rows])
    npz["_restypes"] = np.asarray(RESTYPES)
    npz["_readme"] = np.asarray(NPZ_README)
    np.savez_compressed(npz_path, **npz)

    n_err = sum(1 for r in rows if r["error"])
    print(f"[4/4] wrote {csv_path} ({len(rows)} rows, {n_err} with errors)")
    print(f"       wrote {npz_path}")
    print(f"       total {time.time() - t_start:.0f}s")
    return 0


NPZ_README = """Reference arrays for the differentiable nudge loss terms.

Keys are '<design_id>::<field>'. design_id is unique; the plain PDB basename is
not, because phaseA and phaseB reuse the same file names. '_design_id', '_pdb'
and '_path' give the design order and the basename/path for each id.

Per design, with Lb = binder length and Lt = target length:
  binder_n, binder_ca, binder_c, binder_o  float32 [Lb, 3]
      Backbone N, CA, C, O of the binder (chain A), in PDB residue order.
      NaN where the atom is absent from the file.
  target_n, target_ca, target_c            float32 [Lt, 3]
      Backbone N, CA, C of the target chain, in PDB residue order.
  binder_seq_onehot                        float32 [Lb, 20]
      Binder sequence, restype order ARNDCQEGHILKMFPSTWYV ('_restypes').
  ml_sap_per_res                           float32 [Lb]
      Per-residue SAP from the pre-registered reference, nudge_metrics_lib.sap,
      computed on the binder chain in isolation. Its max is ml_sap_max and the
      sum of its positive entries is ml_sap_total in the CSV.
  hotspot_idx                              int32 [<=5]
      0-based indices into the target chain as ordered in the PDB. Synthetic:
      the target residues with the most binder heavy-atom contacts (<=5 A) in
      the first design of that target, reused for every design of that target.

Coordinates are the deposited (unrelaxed) complex coordinates, heavy atoms
only, matching what the numpy reference metrics see.
"""


if __name__ == "__main__":
    sys.exit(main())
