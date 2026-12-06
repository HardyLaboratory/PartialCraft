"""Motif fidelity: how far a designed structure's motif sits from its reference.

Partial hallucination and binder redesign hold a set of binder positions at the
coordinates of an input structure. Nothing else in the pipeline compares those
positions against that input afterwards, so a run cannot report whether the motif was
held. This module supplies that measurement.

Two numbers are reported, and they answer different questions:

- ``motif_rmsd`` is measured after superposing the target chain alone, without
  superposing the motif itself. It answers "is the motif in the right place, in the
  right orientation, relative to the target". This is the number the motif-scaffolding
  literature reports.
- ``motif_shape_rmsd`` is measured after superposing the motif onto its reference. It
  answers "is the motif the right shape", ignoring where it ended up. A design with a
  low shape RMSD and a high placement RMSD has kept the fragment and moved it.

Both use backbone N, CA and C atoms.
"""

import argparse
import contextlib
import csv
import os
import sys
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from Bio.PDB import PDBParser, Superimposer

BACKBONE = ("N", "CA", "C")


def _residues(chain) -> list:
    """Standard residues of a chain, in order."""
    return [r for r in chain if r.id[0] == " "]


def _backbone_coords(residues: Sequence) -> np.ndarray:
    return np.array([r[a].coord for r in residues for a in BACKBONE])


def _has_backbone(residue) -> bool:
    return all(a in residue for a in BACKBONE)


def _kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """RMSD after optimal superposition of mobile onto target."""
    m = mobile - mobile.mean(axis=0)
    t = target - target.mean(axis=0)
    v, _, w = np.linalg.svd(m.T @ t)
    d = np.sign(np.linalg.det(v @ w))
    rotation = v @ np.diag([1.0, 1.0, d]) @ w
    return float(np.sqrt(((m @ rotation - t) ** 2).sum() / len(m)))


def motif_backbone_rmsd(
    design_pdb: str,
    reference_pdb: str,
    motif_residues: Sequence[int],
    design_binder_chain: str = "B",
    design_target_chain: str = "A",
    reference_binder_chain: str = "B",
    reference_target_chain: str = "A",
    design_motif_start: int | None = None,
) -> dict[str, object]:
    """Compare a design's motif against the reference it was built from.

    Args:
        design_pdb: Structure to measure.
        reference_pdb: Structure the motif was taken from.
        motif_residues: Residue numbers of the motif on the reference binder chain.
        design_binder_chain / design_target_chain: Chain ids in the design.
        reference_binder_chain / reference_target_chain: Chain ids in the reference.
        design_motif_start: PDB residue number where the motif starts in the design.
            When omitted, every window of the right length is tried and the closest is
            reported, which is what an analysis of designs from another method needs.

    Returns:
        target_align_rmsd — how well the two target copies superpose. A large value
            means the comparison frame is wrong and the motif numbers are meaningless.
        motif_rmsd — placement RMSD in the target frame.
        motif_shape_rmsd — RMSD after superposing the motif onto its reference.
        motif_start — the design residue number the reported window starts at.
        n_atoms — backbone atoms compared.

    Raises:
        ValueError: if the motif is not a consecutive run of residues, a chain is
            missing, the motif is incomplete in the reference, or the design binder is
            shorter than the motif.
    """
    # The design side below takes one contiguous window, binder[offset:offset + window].
    # A gapped motif would therefore match scattered reference residues against
    # consecutive design residues and report a distance that means nothing -- a design
    # identical to its reference scored about 7.6 A. parse_motif_spec accepts and
    # documents gapped specs, so the refusal has to live here.
    numbers = list(motif_residues)
    if not numbers:
        raise ValueError("motif_residues is empty")
    breaks = [a for a, b in pairwise(numbers) if b != a + 1]
    if breaks:
        raise ValueError(
            f"motif_residues must be one consecutive run, got {numbers}: this comparison "
            f"uses a single contiguous window of the design. Break(s) after residue(s) "
            f"{', '.join(str(n) for n in breaks)}. Measure each segment separately."
        )

    parser = PDBParser(QUIET=True)
    design = parser.get_structure("design", design_pdb)[0]
    reference = parser.get_structure("reference", reference_pdb)[0]

    for model, chain_id, label in (
        (design, design_binder_chain, "design binder"),
        (design, design_target_chain, "design target"),
        (reference, reference_binder_chain, "reference binder"),
        (reference, reference_target_chain, "reference target"),
    ):
        if chain_id not in model:
            raise ValueError(f"{label} chain {chain_id!r} not found in {model.get_parent().id}")

    ref_motif = []
    for number in motif_residues:
        if number not in reference[reference_binder_chain]:
            raise ValueError(
                f"motif residue {number} not present on reference chain {reference_binder_chain}"
            )
        residue = reference[reference_binder_chain][number]
        if not _has_backbone(residue):
            raise ValueError(f"motif residue {number} is missing a backbone atom")
        ref_motif.append(residue)
    ref_coords = _backbone_coords(ref_motif)

    # Superpose the target copies by position in chain rather than by residue number.
    # The same protein is routinely numbered differently between design sets, and
    # matching on numbers silently pairs unrelated residues.
    ref_target = [r for r in _residues(reference[reference_target_chain]) if "CA" in r]
    des_target = [r for r in _residues(design[design_target_chain]) if "CA" in r]
    paired = min(len(ref_target), len(des_target))
    if paired < 10:
        raise ValueError(f"only {paired} target residues available to superpose on")

    superimposer = Superimposer()
    superimposer.set_atoms(
        [r["CA"] for r in ref_target[:paired]],
        [r["CA"] for r in des_target[:paired]],
    )
    superimposer.apply(list(design.get_atoms()))
    target_align_rmsd = float(superimposer.rms)

    binder = [r for r in _residues(design[design_binder_chain]) if _has_backbone(r)]
    window = len(ref_motif)
    if len(binder) < window:
        raise ValueError(f"design binder has {len(binder)} usable residues, motif needs {window}")

    if design_motif_start is not None:
        numbers = [r.id[1] for r in binder]
        if design_motif_start not in numbers:
            raise ValueError(
                f"design_motif_start {design_motif_start} not on chain {design_binder_chain}"
            )
        offset = numbers.index(design_motif_start)
        if offset + window > len(binder):
            raise ValueError("motif window runs past the end of the design binder")
        candidates = [offset]
    else:
        candidates = range(len(binder) - window + 1)

    best = None
    for offset in candidates:
        coords = _backbone_coords(binder[offset:offset + window])
        placement = float(np.sqrt(((coords - ref_coords) ** 2).sum() / len(coords)))
        if best is None or placement < best[0]:
            best = (placement, offset, coords)

    placement_rmsd, offset, coords = best
    return {
        "target_align_rmsd": round(target_align_rmsd, 3),
        "motif_rmsd": round(placement_rmsd, 3),
        "motif_shape_rmsd": round(_kabsch_rmsd(coords, ref_coords), 3),
        "motif_start": binder[offset].id[1],
        "n_atoms": len(coords),
    }


def parse_motif_spec(spec: str) -> list[int]:
    """Expand "19-27" or "19,23,26" or "19-21,26" into residue numbers."""
    numbers: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            start, end = part.split("-", 1)
            numbers.extend(range(int(start), int(end) + 1))
        else:
            numbers.append(int(part))
    return numbers


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure motif fidelity of designed structures.")
    ap.add_argument("--reference", required=True, help="PDB the motif was taken from")
    ap.add_argument(
        "--motif", required=True, help='motif residues on the reference binder chain, e.g. "19-27"'
    )
    ap.add_argument("designs", nargs="+", help="design PDB files")
    ap.add_argument("--design-binder-chain", default="B")
    ap.add_argument("--design-target-chain", default="A")
    ap.add_argument("--reference-binder-chain", default="B")
    ap.add_argument("--reference-target-chain", default="A")
    ap.add_argument("--design-motif-start", type=int, default=None,
                    help="skip the window search and measure at this design residue number")
    ap.add_argument("--out", default=None, help="write CSV here instead of stdout")
    args = ap.parse_args(argv)

    motif = parse_motif_spec(args.motif)
    rows = []
    for path in args.designs:
        row = {"design": os.path.basename(path)}
        try:
            row.update(motif_backbone_rmsd(
                path, args.reference, motif,
                design_binder_chain=args.design_binder_chain,
                design_target_chain=args.design_target_chain,
                reference_binder_chain=args.reference_binder_chain,
                reference_target_chain=args.reference_target_chain,
                design_motif_start=args.design_motif_start,
            ))
            row["error"] = ""
        except (ValueError, KeyError) as exc:
            row["error"] = str(exc)
        rows.append(row)

    fields = ["design", "target_align_rmsd", "motif_rmsd", "motif_shape_rmsd",
              "motif_start", "n_atoms", "error"]
    with contextlib.ExitStack() as stack:
        out = (stack.enter_context(open(args.out, "w", newline=""))
               if args.out else sys.stdout)
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})

    measured = [r["motif_rmsd"] for r in rows if not r["error"]]
    if measured:
        print(f"# {len(measured)}/{len(rows)} measured; median motif_rmsd "
              f"{float(np.median(measured)):.3f} A", file=sys.stderr)
    return 0 if measured else 1


if __name__ == "__main__":
    raise SystemExit(main())
