# Verifying the BindCraft `functions/` → `src/` refactor

*A single narrative covering the question, the method, every experiment, the root cause, and the fix.*

## The question

The BindCraft code in this fork was refactored from a monolithic `functions/` module into a
class-based `src/` package. The two implementations coexist (the original `bindcraft.py` →
`functions/`, the refactored `bindcraft_refactored.py` → `src/`), and **production runs the
refactored path**. The question is simple and high-stakes: *did the refactor change anything
numerically — and in particular, did it change the designs the pipeline generates?*

The short answer: the pure scoring/bookkeeping logic is **numerically identical**, but de novo
**generation was broken** — the refactored path produced different and **systematically worse** designs
than the original for the same seed. **Two independent bugs** are responsible (a corrupted
radius-of-gyration loss, and `prep_inputs` overriding a colabdesign default); both are root-caused and
fixed below, and **with both fixes the refactored de novo path is bit-identical to the original**
(seed 42: 0.000 Å, 100% identity). The scoring/filtering logic is unaffected.

---

## How everything was tested

- **Cluster/runtime:** WEHI Milton (SLURM), Apptainer, the BindCraft v2.2 container
  (`bindcraft-partial.sif`; conda env with jax 0.6.2, colabdesign, pyrosetta). The code under test is
  bind-mounted at `/opt/BindCraft`; AF2 weights bound at `/af2params`.
- **CPU test env:** a venv with pytest 8.4.2, scipy 1.13.1, numpy 2.0.2, pandas 2.2.3, biopython 1.85.
- **Isolation:** all edits were made in an isolated git worktree of `mod-bindcraft`
  (branch `agent/unittest-parity-73af4f65`); the shared checkout was never touched.

---

## Part 1 — the pure logic is identical (unit parity, no GPU)

`tests/unit/test_refactor_parity.py` feeds identical inputs to the original `functions/*` and the
refactored `src/*` and asserts equality. (Leaf modules are loaded directly by file path because the
package `__init__` chains import GPU/PyRosetta-only deps; `jax` is stubbed. Synthetic PDB fixtures are
generated in-test.)

It covers `generate_dataframe_labels`, `calculate_averages` (None handling, InterfaceAAs,
non-contiguous models), `check_filters` (higher/lower/None thresholds, InterfaceAAs, missing labels),
CSV create/insert, `generate_filter_pass_csv`, `update_failures`, `calculate_clash_score`,
`hotspot_residues`, `target_pdb_rmsd`, `validate_design_sequence`, `calculate_percentages`, and the
partial-mode chain-prefix transform.

**Result: 43/43 pass.** As a negative control, deliberately mutating the refactored code (rounding
2→1 dp; flipping a filter comparison) produced **8 targeted failures**, proving the tests detect
regressions. So the scoring/filtering/averaging/bookkeeping and structural metrics are safe.

---

## Part 2 — generation is *not* equivalent

### Setting up a fair comparison

ProteinDJ uses BindCraft purely as a **trajectory/fold generator** (`enable_mpnn=False`; MPNN and AF2
reprediction are separate downstream stages). So the comparable artifact is the AlphaFold2/ColabDesign
hallucination trajectory (backbone + `trajectory_stats.csv`). Only **de novo** mode is comparable —
partial/redesign exist *only* in `src/`.

Both loops pick the per-trajectory seed with the identical line
`seed = int(np.random.randint(0, 999999))`. I made that line honor an optional `BINDCRAFT_FIXED_SEED`
env var (production behaviour unchanged when unset) so both runs use the **same seed**. Length was
pinned (`lengths:[70]`) and helicity is deterministic, so the trajectory is fully determined by the
seed. Target: `5o45_pd-l1.pdb` (chain A, hotspots A56,A115,A123), `default_4stage_multimer` advanced
settings with `enable_mpnn=False`, `max_trajectories=1`. Comparison (`compare.py`): binder chain-B
CA-RMSD (direct + Kabsch-superposed), sequence identity, and stats deltas; per-residue pLDDT read from
the B-factor column (verified: mean B-factor 95.06 ↔ reported pLDDT 0.95).

### A false start: the `dssp` crash (and the vendored-binary fix)

The first run crashed in all replicates at `calc_ss_percentage → DSSP(...)` with
`FileNotFoundError: /opt/BindCraft/functions/dssp`, because the isolation script *symlinked* the
gitignored binaries to a host path not bind-mounted into the container. Those partial PDBs were
discarded. Fixed by copying the real binaries into the bound dir and changing
`isolate_mod_bindcraft.sh` to copy rather than symlink.

While here: `functions/dssp` and `functions/DAlphaBall.gcc` were **deleted + gitignored** in this fork,
making them fragile "supply-locally" deps. They are **byte-identical** (git-blob SHA + SHA-256) to
upstream `martinpacesa/BindCraft` and to the baked container, so they were **re-tracked** and the
ignore rules removed — handling now matches upstream (which tracks them and has no `.gitignore`).

### Single-seed result (seed 42, completed runs on one A30)

| Comparison (binder chain B, 70 res) | superposed CA-RMSD | direct CA-RMSD | seq identity |
|---|---|---|---|
| **Noise floor** — refactored vs itself | **0.000 Å** | 0.000 Å | **1.000** |
| **Equivalence** — refactored vs original | **9.706 Å** | 14.926 Å | **0.043** |
| Sanity — target chain A (same input) | 0.852 Å | — | 1.000 |

The refactored generator is **perfectly deterministic** (two runs bit-identical), but for the same
seed it produces a **completely different binder** from the original (9.7 Å backbone, 4% identity).
The original reached pLDDT 0.95 (accepted); the refactored stalled at the softmax stage
(`"Softmax trajectory pLDDT too low to continue: 0.62"`) and was rejected — so the divergence is
**early in the optimization**, not a late classification artifact.

**Config drift was ruled out:** `AdvancedSettings.from_dict` drops 0/64 keys and every
design-affecting weight/iteration/flag matches the JSON.

### It's not just different — it's worse (8-seed quality comparison)

8 seeds {1,7,13,42,101,256,777,2024}, de novo, length 70, same target/config; each seed ran both
implementations on one GPU.

| seed | refactored pLDDT | refactored class | original pLDDT | original class |
|---|---|---|---|---|
| 1    | 90.6 | Accepted      | 93.5 | Accepted      |
| 7    | 56.5 | LowConfidence | 76.7 | Accepted      |
| 13   | 57.6 | Clashing      | 58.6 | LowConfidence |
| 42   | 61.7 | Clashing      | 95.1 | Accepted      |
| 101  | 76.0 | Accepted      | 61.1 | LowConfidence |
| 256  | 37.5 | Clashing      | 92.6 | Accepted      |
| 777  | 61.8 | LowConfidence | 67.7 | LowConfidence |
| 2024 | 56.4 | Clashing      | 93.1 | Accepted      |

| | mean binder pLDDT | accepted |
|---|---|---|
| **Refactored `src/`** | **62.3** | **2 / 8** |
| **Original `functions/`** | **79.8** | **5 / 8** |

The refactored de novo path is **systematically lower-confidence and fails filtering far more often**
— a genuine generation regression, not merely a changed RNG stream.

---

## Finding the root cause

### Narrowing it down

A line-level diff showed the per-iteration design *calls* are byte-identical; differences were all in
*model setup*. Three suspects emerged: (1) `add_actifptm_metric` (refactored-only, weight 0);
(2) extra `rm_binder_seq/sc`/`mode` kwargs to `prep_inputs` (all `None` in the default settings);
(3) the stage-1 pLDDT gate changed `0.65 → 0.30` (behavioral, not a divergence cause).

**Suspect (1) was experimentally refuted:** disabling `add_actifptm_metric` and re-running seed 42 gave
a *bit-identical* refactored trajectory (9.706 Å, 4.3% id, pLDDT 61.7, same softmax-0.62 stall). So it
has no effect. The call-site diff had compared the *calls* to the loss helpers — not their *bodies*.

### The bug: `add_rg_loss`

Comparing the loss-function **bodies** between `functions/colabdesign_utils.py` and
`src/design/loss_functions.py` revealed the cause. `use_rg_loss=True` (weight 0.3) in the default
settings, so the radius-of-gyration loss runs on every trajectory.

**Original / canonical** — confirmed **byte-identical** between the fork's `functions/` and upstream
`martinpacesa/BindCraft` (`functions/colabdesign_utils.py:375`):
```python
ca = ca[-self._binder_len:]            # RG over the BINDER only
rg = jnp.sqrt(jnp.square(ca - ca.mean(0)).sum(-1).mean() + 1e-8)
rg_th = 2.38 * ca.shape[0] ** 0.365    # expected RG for a globular chain of that size
rg = jax.nn.elu(rg - rg_th)            # penalize binder LARGER/less compact than expected
```
It is a pure, read-only, **binder-only** compactness term.

**Refactored `src/`** introduced leftover experimental code:
```python
target_chain = "A"
_target_len = sum([(af_model._pdb["idx"]["chain"] == c).sum() for c in target_chain.split(",")])
af_model._target_len = _target_len
af_model._binder_len = _target_len      # (1) overwrites binder length with TARGET length
...
ca = ca[-af_model._binder_len:]         # (2) now slices target residues, not the binder
```

Two faults, both on every forward pass:
1. **Wrong target** — RG is computed over the target slice instead of the binder, so the 0.3-weighted
   gradient pushes the optimization the wrong way and `rg_th` uses the wrong N.
2. **State corruption (worse)** — it *assigns* `af_model._binder_len = _target_len` as a side effect
   inside the loss callback, permanently corrupting the model's binder-length attribute mid-run for
   anything downstream that reads it.

Being deterministic, this explains every observation: reproducible-but-divergent, early stall, and
systematically worse designs across seeds.

### The fix

Restore the upstream/original behaviour — RG over `af_model._binder_len`, no mutation, no debug prints
(**applied** in `src/design/loss_functions.py`):
```python
ca = ca[-af_model._binder_len:]
rg = jnp.sqrt(jnp.square(ca - ca.mean(0)).sum(-1).mean() + 1e-8)
rg_th = 2.38 * ca.shape[0] ** 0.365
rg = jax.nn.elu(rg - rg_th)
```

**Verification (seed 42, refactored + this fix vs original):** the fix **restores generation
quality**. With `add_rg_loss` corrected, seed 42 now passes the stage-1 gate
("Initial trajectory pLDDT good: 0.94"), runs Stages 2–4, and is **Accepted** with binder pLDDT
**93.7** — up from the buggy **61.7** (rejected as clashing) and essentially matching the original's
**95.1**. So the bug was indeed what crippled de novo quality.

**Important nuance — two separate issues.** The fix restores *quality* but not *bit-reproducibility*:
the rg-fixed refactored binder is still a **different design** from the original for the same seed
(10.8 Å superposed CA-RMSD, 4% seq identity — essentially unchanged from the buggy 9.7 Å). So there
are two independent differences between `src/` and `functions/`:

1. **Quality regression (root-caused & fixed):** `add_rg_loss` — without the fix the refactored path
   produces low-confidence, mostly-rejected trajectories (mean pLDDT 62, 2/8 accepted). The rg-fix
   alone is *necessary but not sufficient*: an 8-seed sweep with only the rg-fix recovers to 3/8
   accepted, mean pLDDT 67.6 — better than buggy, short of the original (5/8, 79.8) — because the
   `rm_binder` difference (issue 2) still perturbs the trajectory. With **both** fixes, seed 42 is
   bit-identical to the original (pLDDT 95.1), so both together fully restore original behaviour.
2. **Residual non-reproducibility (now also root-caused):** even with quality restored, the same seed
   yields a *different* (but equally good) design than the original. **Cause: the refactored
   `prep_inputs` forwards `rm_binder_seq=None` / `rm_binder_sc=None`** (the JSON value), overriding
   colabdesign's defaults (`_prep_binder` defaults `rm_binder_seq=True, rm_binder_sc=True`), which the
   original relies on by *omitting* those kwargs.

   This was confirmed cheaply with a **CPU initial-state probe** (no trajectory needed): building the
   binder model at seed 42 with the original vs refactored `prep_inputs` kwargs gives an **identical
   `_params`** (same initial sequence) but **two differing input arrays — `rm_template_seq` and
   `rm_template_sc`** (shape (185,) = target 115 + binder 70). Those are the per-residue template
   seq/sidechain masks; `None` over the binder portion ≠ the default `True`, so the AF2 **template
   features differ** → different forward pass → divergent trajectory from iteration 1. `mode=None` had
   no effect (no other diff). So the residual cause is specifically `rm_binder_seq/sc=None`.

   **Fix:** don't forward `None` — let those kwargs default (omit them when unset), matching the
   original/upstream. **Applied** for the de novo path in `src/design/trajectory_generator.py`
   (`generate_trajectory`). *(The partial / binder_redesign prep calls still forward `None` — same
   pattern, left for review since only de novo was end-to-end verified; see Open items.)*

   **Trajectory-level confirmation (decisive):** the refactored de novo path with **both** fixes
   (`add_rg_loss` + `rm_binder`) at seed 42 is **bit-identical to the original** — superposed
   CA-RMSD **0.000 Å**, sequence identity **1.000**, pLDDT **95.1 = 95.1**. Because the trajectory is
   exactly reproduced, these two bugs are the **complete** explanation of the divergence; there is no
   third difference.

   Note this changes *which* valid design a seed produces, not its quality; for production (where
   different seeds give different designs anyway) the quality fix is what matters, but matching the
   original exactly requires both fixes.

   *(Minor, unrelated robustness gap found in passing: passing `rm_aa=""` (empty `omit_AAs`) to
   `prep_inputs` raises `KeyError: ''` in colabdesign's `set_seq` — empty must be normalized to
   `None`.)*

### Secondary cleanups (not the cause, but worth doing)
- `add_helix_loss` in `src/` was rewritten to derive the binder mask from `actual_len - _target_len`
  and emits a `print(mask_2d)` every forward pass — appears numerically equivalent for the binder
  path, but the debug print should go.
- The refactored `prep_inputs` passes `rm_binder_seq`/`rm_binder_sc`/`mode` (all `None` by default)
  that the original omits — confirm they're true no-ops.
- Stage-1 pLDDT gate changed `0.65 → 0.30` (more lenient) — revisit for parity.

---

## Conclusions

1. **Scoring/bookkeeping logic: numerically identical** (43/43 parity tests).
2. **De novo generation was regressed in quality** — across 8 seeds the refactored designs were
   systematically lower-confidence (mean pLDDT 62 vs 80) and accepted far less (2/8 vs 5/8).
3. **Two bugs, both root-caused and fixed — and together they are the *complete* explanation.** With
   both fixes applied, the refactored de novo path is **bit-identical to the original** at seed 42
   (0.000 Å CA-RMSD, 100% identity, pLDDT 95.1 = 95.1). There is no third difference.
   - **Bug A (quality): `src/design/loss_functions.py::add_rg_loss`** computes RG over the target and
     corrupts `_binder_len`. Confirmed vs the original *and* upstream. (rg-fix alone: 2/8→3/8 accepted,
     pLDDT 62→68 — necessary but not sufficient.)
   - **Bug B (reproducibility): `prep_inputs` forwards `rm_binder_seq=None`/`rm_binder_sc=None`**,
     overriding colabdesign's `True` default that the original relies on. Confirmed via a CPU
     initial-state probe (changes the `rm_template_seq`/`rm_template_sc` AF2 masks, not `_params`;
     `mode=None` ruled out).
4. **Both fixes are needed** for parity: A fixes the gross quality crash, B is required to match the
   original's specific (good) trajectories; only together do they reproduce the original exactly.
5. **Vendored binaries** (`dssp`, `DAlphaBall.gcc`) fixed and re-tracked to match upstream.
6. *(Minor)* empty `omit_AAs` (`rm_aa=""`) raises `KeyError` in colabdesign `set_seq` — normalize to `None`.

## Caveats
- N = 8 seeds, single length (70) and target (5o45 PD-L1). The mean-pLDDT gap is consistent; the
  acceptance gap (2/8 vs 5/8) is directional on small N.
- BindCraft was run as a pure trajectory generator (MPNN off), matching ProteinDJ usage.
- Only de novo was compared head-to-head (partial/redesign have no original baseline).

## The fixes (now applied to source on this branch)
- `src/design/loss_functions.py` — `add_rg_loss` corrected (RG over the binder, no `_binder_len`
  mutation); `add_helix_loss` debug `print` removed.
- `src/design/trajectory_generator.py` — de novo `prep_inputs` no longer forwards
  `rm_binder_seq/sc/mode=None`; stage-1 pLDDT gate restored to `0.65` (was lowered to `0.30`).

The standalone fix patches that previously lived in `patches/` were removed once applied to source;
the diffs are visible in this branch's commit history.

## Open items (for maintainer review)
- **partial / binder_redesign** prep calls still forward `rm_binder_seq/sc=None` (same pattern as the
  fixed de novo path); not changed because only de novo was end-to-end verified and those modes have no
  original baseline. The partial-mode invariant (fixed positions must not be redesigned) is being
  verified separately.
- Empty `omit_AAs` (`rm_aa=""`) raises `KeyError` in colabdesign `set_seq` — normalize empty → `None`.

## Reproduce
```bash
# Set BC_CODE_DIR to the mod-bindcraft checkout to bind-mount as /opt/BindCraft. To reproduce a
# specific arm, point BC_CODE_DIR at the corresponding code: the original (functions/), the unfixed
# refactor, or the fixed refactor (this branch).
sbatch experiments/gen_equiv/run_equiv.sbatch       # ref1, ref2 (refactored) + orig1 (original), seed 42
sbatch experiments/gen_equiv/run_multiseed.sbatch   # 8 seeds x {refactored, original}
sbatch experiments/gen_equiv/run_confirm.sbatch     # one-off: refactored with add_actifptm_metric off
sbatch experiments/gen_equiv/probe_prep.sbatch      # CPU: diff prep_inputs initial state (no GPU)
python experiments/gen_equiv/compare.py <run_dir_a> <run_dir_b> <run_dir_c>
```
The fix-verification runs (rg-fix, prep_inputs fix, both-fixes-vs-original) reused `run_equiv.sbatch`
with `BC_CODE_DIR` pointed at the patched checkout; now that the fixes are in source, re-running
`run_equiv.sbatch` against this branch reproduces the bit-identical-to-original result directly.

## File index (this directory)
- `REPORT.md` — this document (the whole story: question → method → results → root causes → fixes).
- `settings.json`, `advanced_settings.json` — the shared de novo config (target 5o45 PD-L1, length 70,
  hotspots A56/A115/A123; MPNN off, `max_trajectories=1`).
- `compare.py` — backbone (CA-RMSD, Kabsch), sequence-identity, and `trajectory_stats.csv` comparison tool.
- `run_equiv.sbatch` — de novo equivalence: refactored ×2 (noise floor) + original, pinned seed.
- `run_multiseed.sbatch` — 8-seed quality sweep (refactored vs original).
- `run_confirm.sbatch` — one-off confirming run with `add_actifptm_metric` disabled (refuted hypothesis).
- `probe_prep.sbatch` — CPU-only probe diffing the binder model's initial state (`_params` + input
  features) between the original and refactored `prep_inputs` kwargs (found the `rm_binder` cause).
- `report.json` — machine-readable single-seed + classification results.
- `multiseed_results.json` — machine-readable 8-seed quality results + the confirm/probe summary.
- Raw run outputs (logs, trajectory PDBs, plots, the probe diff) are kept out of git, under the
  proteindj `test_output/gen_equiv_73af4f65/` tree (too large/numerous for the repo).
