#!/usr/bin/env python3
"""Vendored copy of the pre-registered nudge-screen developability metrics.

This is a byte-for-byte copy of ``experiments/nudge-screen/harness/metrics_lib.py``
from the ``partialbindcraft-experiments`` repository at commit
``326052a5f201ddf4a233d6d849403249b0434810`` (branch
``experiment/nudge-screen-g1-amendment``). It is the pre-registered reference
implementation that the differentiable loss terms are validated against, so it
is vendored unchanged rather than reimplemented.

Everything below this docstring is the copied file verbatim, including its own
shebang line (now an ordinary comment) and its own module docstring (now an
unused string expression). No code was modified.
"""

#!/usr/bin/env python3
"""Developability metrics for the nudge candidates.

Every definition here is fixed by ``harness/analysis_spec.json``. Nothing in
this file may be changed to make a metric look better; if a definition is wrong
it is wrong for every metric and the whole analysis is rerun.

Dependency-light on purpose: numpy only. Solvent accessibility is a local
Shrake-Rupley implementation rather than a library call, so the exact numbers
are reproducible from this file alone.

Structure conventions
---------------------
BindCraft writes complexes as target chain + binder chain, but the chain letters
are not consistent across pools (the loss-benchmark Boltz re-predictions carry
the binder as chain A, the pilot's BindCraft complexes as chain B). The binder
chain is therefore identified by matching the design's own sequence, never by
assuming a letter.
"""

import os
import re

import numpy as np

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "C", "PYL": "K",
}

# Chothia van der Waals radii, in angstrom.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}
PROBE = 1.4

# Tien et al. (2013) theoretical maximum ASA, Gly-X-Gly reference, angstrom^2.
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "E": 223.0,
    "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0,
    "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0,
    "Y": 263.0, "V": 174.0,
}

# Black & Mould (1991) normalised hydrophobicity, as used by Chennamsetty et al.
# for SAP. Centred on glycine so a neutral residue contributes zero.
BLACK_MOULD = {
    "A": 0.616, "R": 0.000, "N": 0.236, "D": 0.028, "C": 0.680, "Q": 0.251,
    "E": 0.043, "G": 0.501, "H": 0.165, "I": 0.943, "L": 0.943, "K": 0.283,
    "M": 0.738, "F": 1.000, "P": 0.711, "S": 0.359, "T": 0.450, "W": 0.878,
    "Y": 0.880, "V": 0.825,
}
BM_CENTRE = BLACK_MOULD["G"]

BACKBONE = {"N", "CA", "C", "O", "OXT"}

# Side-chain pKa for the Henderson-Hasselbalch charge model.
PKA_POS = {"K": 10.5, "R": 12.5, "H": 6.0}
PKA_NEG = {"D": 3.9, "E": 4.3, "C": 8.3, "Y": 10.1}
PKA_NTERM = 8.0
PKA_CTERM = 3.1

SAP_RADIUS = 5.0          # angstrom, side-chain atom to side-chain atom
BURIED_ATOM_FRACTION = 0.05
HBOND_DIST = 3.5          # angstrom, polar-polar partner distance
OXIDATION_EXPOSURE = 0.25  # relative residue SASA above which M/W counts exposed
CONTACT_DIST = 5.0        # angstrom, heavy-atom binder-target contact
EPITOPE_SHELL = 8.0       # angstrom, CA-CA shell around a hotspot residue


# ---------------------------------------------------------------------------
# PDB parsing
# ---------------------------------------------------------------------------

class Structure:
    """Heavy atoms of one PDB file, grouped by chain and residue."""

    __slots__ = ("chains",)

    def __init__(self, chains):
        self.chains = chains  # {chain: [residue, ...]}, residue = dict

    def sequence(self, chain):
        return "".join(r["aa"] for r in self.chains[chain])

    def binder_chain(self, seq):
        """The chain whose sequence is the design's own binder sequence."""
        seq = seq.strip().upper()
        exact = [c for c in self.chains if self.sequence(c) == seq]
        if exact:
            return exact[0]
        # AF2/Boltz occasionally differ by a terminal residue; fall back to the
        # chain of matching length with the highest identity, and require 90%.
        best, best_id = None, 0.0
        for c in self.chains:
            s = self.sequence(c)
            if abs(len(s) - len(seq)) > 2:
                continue
            n = min(len(s), len(seq))
            ident = sum(a == b for a, b in zip(s[:n], seq[:n])) / max(n, 1)
            if ident > best_id:
                best, best_id = c, ident
        return best if best_id >= 0.90 else None


def read_pdb(path):
    chains = {}
    seen = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                if line.startswith("ENDMDL"):
                    break
                continue
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            resname = line[17:20].strip().upper()
            aa = THREE_TO_ONE.get(resname)
            if aa is None:
                continue
            ch = line[21]
            key = (ch, line[22:27])          # resseq + icode
            if key not in seen:
                res = {"aa": aa, "resseq": int(line[22:26]), "chain": ch,
                       "names": [], "elems": [], "xyz": []}
                seen[key] = res
                chains.setdefault(ch, []).append(res)
            res = seen[key]
            name = line[12:16].strip()
            elem = (line[76:78].strip() or name[0]).upper()
            if elem == "H" or elem == "D":
                continue
            res["names"].append(name)
            res["elems"].append(elem)
            res["xyz"].append((float(line[30:38]), float(line[38:46]),
                               float(line[46:54])))
    for ch in chains:
        for r in chains[ch]:
            r["xyz"] = np.asarray(r["xyz"], dtype=float)
    return Structure(chains)


# ---------------------------------------------------------------------------
# solvent accessibility (Shrake-Rupley)
# ---------------------------------------------------------------------------

def _sphere_points(n=960):
    """Golden-spiral points on the unit sphere. Deterministic."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


_SPHERE = _sphere_points()


def atom_sasa(residues, n_points=960):
    """Per-atom SASA over the given residues, treated as one isolated body.

    Returns (sasa, radii, owner) with one entry per heavy atom, in the order the
    residues and their atoms appear.
    """
    xyz = np.concatenate([r["xyz"] for r in residues], axis=0)
    radii = np.concatenate([[VDW.get(e, 1.70) for e in r["elems"]]
                            for r in residues]).astype(float)
    owner = np.concatenate([[i] * len(r["elems"])
                            for i, r in enumerate(residues)]).astype(int)
    rp = radii + PROBE
    pts = _SPHERE[:n_points]
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    cutoff = rp[:, None] + rp[None, :]
    neighbours = (d < cutoff) & ~np.eye(len(xyz), dtype=bool)
    sasa = np.empty(len(xyz))
    for i in range(len(xyz)):
        nb = np.flatnonzero(neighbours[i])
        test = xyz[i] + rp[i] * pts
        if len(nb):
            dd = np.linalg.norm(test[:, None, :] - xyz[nb][None, :, :], axis=-1)
            accessible = ~(dd < rp[nb][None, :]).any(axis=1)
        else:
            accessible = np.ones(len(test), dtype=bool)
        sasa[i] = 4.0 * np.pi * rp[i] ** 2 * accessible.mean()
    return sasa, radii, owner


def residue_rel_sasa(residues, atom_sasa_values, owner):
    """Relative SASA per residue against the Gly-X-Gly maximum."""
    n = len(residues)
    tot = np.zeros(n)
    np.add.at(tot, owner, atom_sasa_values)
    ref = np.array([MAX_ASA.get(r["aa"], 200.0) for r in residues])
    return tot / ref


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def _sidechain_xyz(res):
    idx = [i for i, nm in enumerate(res["names"]) if nm not in BACKBONE]
    if not idx:  # glycine, or a truncated side chain
        idx = [i for i, nm in enumerate(res["names"]) if nm == "CA"]
    return res["xyz"][idx] if idx else res["xyz"]


def sap(residues, rel_sasa):
    """Spatial aggregation propensity, Chennamsetty et al., residue level.

    SAP_i = sum over residues j whose side chain comes within SAP_RADIUS of
    residue i's side chain (i included) of relSASA_j * (h_j - h_Gly).
    """
    sc = [_sidechain_xyz(r) for r in residues]
    h = np.array([BLACK_MOULD.get(r["aa"], BM_CENTRE) - BM_CENTRE
                  for r in residues])
    contrib = rel_sasa * h
    n = len(residues)
    centres = np.array([s.mean(axis=0) for s in sc])
    span = np.array([np.linalg.norm(s - c, axis=1).max() if len(s) else 0.0
                     for s, c in zip(sc, centres)])
    cd = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    maybe = cd <= (span[:, None] + span[None, :] + SAP_RADIUS)
    out = np.zeros(n)
    for i in range(n):
        js = np.flatnonzero(maybe[i])
        near = [j for j in js
                if j == i or
                (np.linalg.norm(sc[i][:, None, :] - sc[j][None, :, :], axis=-1)
                 .min() <= SAP_RADIUS)]
        out[i] = contrib[list(near)].sum()
    return out


def net_charge(seq, ph=7.4):
    q = 1.0 / (1.0 + 10.0 ** (ph - PKA_NTERM))
    q -= 1.0 / (1.0 + 10.0 ** (PKA_CTERM - ph))
    for aa in seq:
        if aa in PKA_POS:
            q += 1.0 / (1.0 + 10.0 ** (ph - PKA_POS[aa]))
        elif aa in PKA_NEG:
            q -= 1.0 / (1.0 + 10.0 ** (PKA_NEG[aa] - ph))
    return q


def isoelectric_point(seq, lo=2.0, hi=13.0, tol=1e-4):
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        q = net_charge(seq, mid)
        if abs(q) < tol:
            return mid
        if q > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def liabilities(seq, rel_sasa=None):
    """Sequence-liability motif counts. Oxidation needs burial, so rel_sasa is
    required for the exposed-M/W class; without it that class is None."""
    deam = len(re.findall("(?=N[GST])", seq))
    isom = len(re.findall("(?=D[GP])", seq))
    glyc = len(re.findall("(?=N[^P][ST])", seq))
    if rel_sasa is None:
        oxid = None
    else:
        oxid = int(sum(1 for aa, rs in zip(seq, rel_sasa)
                       if aa in "MW" and rs > OXIDATION_EXPOSURE))
    total = None if oxid is None else deam + isom + glyc + oxid
    return {"n_deamidation": deam, "n_isomerisation": isom,
            "n_glycosylation": glyc, "n_oxidation_exposed": oxid,
            "liability_total": total}


def buried_unsat_polars(residues, sasa, radii, owner):
    """Buried polar N/O atoms on the monomer with no polar partner nearby.

    Buried: atom SASA <= BURIED_ATOM_FRACTION of its isolated-atom sphere.
    Unsatisfied: no N/O/S atom of a *different* residue within HBOND_DIST.
    """
    xyz = np.concatenate([r["xyz"] for r in residues], axis=0)
    elems = np.concatenate([r["elems"] for r in residues])
    isolated = 4.0 * np.pi * (radii + PROBE) ** 2
    buried = sasa <= BURIED_ATOM_FRACTION * isolated
    polar = np.isin(elems, ["N", "O"])
    partner = np.isin(elems, ["N", "O", "S"])
    cand = np.flatnonzero(buried & polar)
    if len(cand) == 0:
        return 0
    pidx = np.flatnonzero(partner)
    d = np.linalg.norm(xyz[cand][:, None, :] - xyz[pidx][None, :, :], axis=-1)
    diff_res = owner[cand][:, None] != owner[pidx][None, :]
    has = ((d <= HBOND_DIST) & diff_res).any(axis=1)
    return int((~has).sum())


def _hotspot_indices(target_res, hotspot_resseqs, ref_res=None):
    """Map hotspot residue numbers onto positions of the complex target chain.

    Hotspots are specified in the ORIGINAL target PDB's numbering. Predicted
    complexes may renumber, so the original chain (ref_res) is matched onto the
    complex chain by ordinal position when the numbering does not resolve.
    """
    by_num = {r["resseq"]: i for i, r in enumerate(target_res)}
    if ref_res is not None:
        ref_seq = "".join(r["aa"] for r in ref_res)
        tgt_seq = "".join(r["aa"] for r in target_res)
        off = tgt_seq.find(ref_seq)
        if off < 0 and len(ref_seq) == len(tgt_seq):
            off = 0
        if off >= 0:
            ref_by_num = {r["resseq"]: i for i, r in enumerate(ref_res)}
            return [off + ref_by_num[h] for h in hotspot_resseqs
                    if h in ref_by_num]
    return [by_num[h] for h in hotspot_resseqs if h in by_num]


def off_epitope_fraction(binder_res, target_res, hotspot_idx):
    """Fraction of binder-target heavy-atom contacts away from the epitope."""
    bx = np.concatenate([r["xyz"] for r in binder_res], axis=0)
    tx = np.concatenate([r["xyz"] for r in target_res], axis=0)
    towner = np.concatenate([[i] * len(r["elems"])
                             for i, r in enumerate(target_res)]).astype(int)
    d = np.linalg.norm(bx[:, None, :] - tx[None, :, :], axis=-1)
    pair = d <= CONTACT_DIST
    total = int(pair.sum())
    if total == 0 or not hotspot_idx:
        return {"off_epitope_fraction": np.nan,
                "strict_off_epitope_fraction": np.nan, "n_contacts": total}

    def ca(i):
        r = target_res[i]
        j = [k for k, nm in enumerate(r["names"]) if nm == "CA"]
        return r["xyz"][j[0]] if j else r["xyz"].mean(axis=0)

    hs_ca = np.array([ca(i) for i in hotspot_idx])
    all_ca = np.array([ca(i) for i in range(len(target_res))])
    shell = (np.linalg.norm(all_ca[:, None, :] - hs_ca[None, :, :], axis=-1)
             .min(axis=1) <= EPITOPE_SHELL)
    strict = np.zeros(len(target_res), dtype=bool)
    strict[hotspot_idx] = True
    on_shell = int(pair[:, shell[towner]].sum())
    on_strict = int(pair[:, strict[towner]].sum())
    return {"off_epitope_fraction": 1.0 - on_shell / total,
            "strict_off_epitope_fraction": 1.0 - on_strict / total,
            "n_contacts": total}


# ---------------------------------------------------------------------------
# one-stop per-design computation
# ---------------------------------------------------------------------------

def structural_metrics(pdb_path, seq, hotspot_resseqs=None, ref_target=None):
    """All structure-derived metrics for one design complex (or binder-only)."""
    out = {"sap_max": np.nan, "sap_total": np.nan,
           "buried_unsat_polars": np.nan,
           "n_oxidation_exposed": np.nan,
           "off_epitope_fraction": np.nan,
           "strict_off_epitope_fraction": np.nan,
           "n_contacts": np.nan, "binder_chain": None}
    if not os.path.exists(pdb_path):
        return out
    st = read_pdb(pdb_path)
    bc = st.binder_chain(seq)
    if bc is None:
        return out
    out["binder_chain"] = bc
    binder = st.chains[bc]

    sasa, radii, owner = atom_sasa(binder)
    rel = residue_rel_sasa(binder, sasa, owner)
    s = sap(binder, rel)
    out["sap_max"] = float(s.max())
    out["sap_total"] = float(s[s > 0].sum())
    out["buried_unsat_polars"] = buried_unsat_polars(binder, sasa, radii, owner)
    bseq = st.sequence(bc)
    out["n_oxidation_exposed"] = int(sum(
        1 for aa, rs in zip(bseq, rel) if aa in "MW" and rs > OXIDATION_EXPOSURE))

    others = [c for c in st.chains if c != bc]
    if others and hotspot_resseqs:
        target = max((st.chains[c] for c in others), key=len)
        idx = _hotspot_indices(target, hotspot_resseqs, ref_target)
        out.update(off_epitope_fraction(binder, target, idx))
    return out


def sequence_metrics(seq):
    q = net_charge(seq)
    lab = liabilities(seq)
    return {"net_charge": q, "abs_net_charge": abs(q),
            "pI": isoelectric_point(seq),
            "n_deamidation": lab["n_deamidation"],
            "n_isomerisation": lab["n_isomerisation"],
            "n_glycosylation": lab["n_glycosylation"]}
