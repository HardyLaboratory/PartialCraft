# Partial-hallucination invariant: fixed positions must not be redesigned

**Invariant under test:** in `design_mode: partial` with `fix_seq: True`, the residues listed as
*fixed positions* must keep their **input amino-acid identity** (and backbone) — only the
variable/hallucinated regions may change.

**Verdict: HOLDS.** For the standard partial config the fixed positions are preserved exactly
(100% sequence identity, sub-Å backbone), while the variable region is redesigned.

## How the code is supposed to enforce it

`src/custom_design/colabdesign/af/prep.py::_prep_partial_binder` (used via the custom
`mk_partial_binder_af_model` factory) parses the fixed-position spec, and when `fix_seq=True`:
- sets `self.opt["fix_pos"] = binder_fixed_indices` (binder-relative indices of fixed residues),
- stores the wild-type aatypes `self._wt_aatype` / `self._wt_aatype_sub` from the input PDB.

colabdesign's design loop then holds those positions at their wild-type identity. The fixed segments
are also template-constrained (`use_templates`, `dgram_cce` weight), so their backbone is anchored.

## Method

Run partial mode (`bindcraft_refactored.py`) on `lib/examplebinder.pdb` (binder chain A, 88 res;
target chain B), pinned seed, MPNN off, `max_trajectories=1`, then compare the output binder against
the input with `check_fixed_positions.py`:
- **sequence** identity at fixed vs variable positions, and
- **backbone** CA-RMSD (input vs output) at fixed vs variable regions.

Output convention: BindCraft writes the binder as chain **B** (target as A); the check auto-detects
the binder by residue count. With no length adjustments, residue numbering is preserved (1-88).

## Results

### Case 0 — fixed `27-88`, `fix_seq=True`, seed 42 (default partial config)
- **Fixed region (62 res): 100.0% sequence identity (62/62)** — not redesigned ✓
- Fixed region backbone CA-RMSD (input vs output): **0.544 Å** — preserved ✓
- Variable region 1-26: 69.2% sequence identity (redesigned, as expected); backbone 0.371 Å
  (`use_wt_for_logit_init=True` starts from WT, so the fold stays close while sequence is explored)
- Trajectory accepted, binder pLDDT 0.94.
- **PASS.**

### Case A — non-contiguous fixed `1-20,60-88`, `fix_seq=True`, seed 7
- **Fixed positions (49 res, two segments): 100.0% sequence identity (49/49)** — not redesigned ✓
- Fixed-region backbone CA-RMSD: **0.513 Å** — preserved ✓
- Variable region (39 res): 59% identity (redesigned, as expected)
- **PASS** — invariant holds for non-contiguous fixed sets and a different seed.

### Case B — fixed `27-88`, `fix_seq=False`, seed 42 (control)
- Fixed-region sequence identity: **14.5% (9/62)** — i.e. the positions WERE redesigned.
- This is **expected and correct**, not a bug: with `fix_seq=False` only the *structure* of those
  positions is template-constrained, the *sequence* is designable. It confirms `fix_seq=True` is the
  mechanism that enforces the sequence invariant. The production partial default is `fix_seq=True`
  (`bc_binder_fix_seq=true`), so the invariant applies by default.

## Summary

| Case | fixed positions | fix_seq | seed | fixed-region seq identity | backbone RMSD | invariant |
|---|---|---|---|---|---|---|
| 0 | 27-88 | True | 42 | 100% (62/62) | 0.544 Å | HOLDS |
| A | 1-20,60-88 | True | 7 | 100% (49/49) | 0.513 Å | HOLDS |
| B (control) | 27-88 | **False** | 42 | 14.5% (9/62) | — | designable by design |

**Conclusion: the invariant holds.** With `fix_seq=True` (the production default), fixed positions are
never redesigned — verified across contiguous and non-contiguous fixed sets and multiple seeds, in both
sequence (100% identity) and backbone (sub-Å). With `fix_seq=False`, fixed positions are deliberately
sequence-designable (structure-only constraint), confirming `fix_seq` is the gate.

## Files
- `check_fixed_positions.py` — invariant checker (sequence identity at fixed vs variable; exit 1 on violation).
- `run_partial_invariant.sbatch`, `run_partial_cases.sbatch` — the partial runs (A30, pinned seed).
- Raw outputs under the proteindj `test_output/` tree.

## Notes
- All partial runs pinned to **A30** GPUs. (Cross-GPU-model runs are not bit-reproducible — the
  hallucination optimization is chaotic — but the invariant is a per-residue identity check,
  unaffected by that.)
- The standard partial advanced settings (`partial_design_4stage.json`) set
  `rm_binder_seq_design=True` explicitly, so the de-novo `rm_binder=None` bug (see the gen_equiv PR)
  does not affect this path.
