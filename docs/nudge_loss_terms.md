# Nudge loss terms: SAP, off-epitope, buried unpaired polars, cavity, ESM-2 bias

Five developability terms, each off by default. Four are JAX-differentiable
losses appended to ColabDesign's callback list during hallucination (H3); one is
a per-position matrix added to ProteinMPNN's decoder logits (H2).

A sixth term, the interface interstitial-occupancy penalty of §5.9, is
documented separately in `docs/interface_occupancy.md`. Its agreement is
measured by its own tool against a different reference statistic on a different
pool, so it is kept out of the table below rather than given a row whose
provenance does not match the others'.

Every term reuses the burial and interface machinery in
`src/design/hydrophobicity.py` -- `sidechain_neighbour_burial`,
`exposure_weight`, `interface_weight`, `position_weights`, `virtual_cb`,
`split_backbone` -- so there is one definition of burial and one of the
interface in the engine.

## What each term computes, what it was validated against, and how well

Agreement is measured by `tools/validate_nudge_terms.py` on 100 real design
complexes drawn from the `hydrophobicity-proxy` pool (74 phase A, 26 phase B;
two targets; binder length 60-100). References come from
`tools/nudge_term_reference.py`: the pre-registered numpy statistics in
`tools/nudge_metrics_lib.py` (a vendored copy of
`experiments/nudge-screen/harness/metrics_lib.py` at commit `326052a5`) and
PyRosetta. The artefacts are `agreement.csv` and `agreement.json` under the reference
directory the run names, which the suites read through `$NUDGE_VALIDATION_JSON`.

| term | loss key | reference | Spearman | zero-weight bit-identity |
|---|---|---|---|---|
| SAP | `sap` | `metrics_lib.sap` per residue | **+0.74** | pass |
| | | -> `sap_total` | **+0.69** | |
| | | -> `sap_max` | **+0.40** | |
| Off-epitope | `off_epitope` | `metrics_lib.off_epitope_fraction` | **+0.85** | pass |
| | | -> `strict` | **+0.81** | |
| Buried unpaired polars | `buried_unsat` | `metrics_lib.buried_unsat_polars` | **+0.36** | pass |
| | | PyRosetta `BuriedUnsatHbonds`, relaxed | **+0.48** | |
| Cavity penalty | `cavity` | `compute_packing_score`, binder monomer | **+0.01** | pass |
| ESM-2 bias | (H2) | `esm_loss.soft_pll`, masked-marginal | **exact, 0.0** | pass |

Two of these do not reach the bar their experiment pre-registered, and the
sections below say so rather than renaming the number.

## Term scale: what a weight means

`planning/nudge_experiment_plans.md` §4 sets the pilot weights on a term
"normalised to zero mean and unit standard deviation", which is what makes
`weights_sap: 0.3` and `weights_off_epitope: 0.3` comparable instructions. Each
of the three steering terms therefore divides its output by a constant equal to
its own **across-trajectory standard deviation** before the weight is applied.

| term | settings key | default | reference metric's pool sd, for contrast |
|---|---|---:|---:|
| SAP | `sap_trajectory_sd` | `0.2935` | 0.125 (`sap_max`) |
| Off-epitope | `off_epitope_trajectory_sd` | `0.0552` | 0.128 (`off_epitope_fraction`) |
| Buried unpaired polars | `buried_unsat_trajectory_sd` | `0.00484` | 1.64 atoms (`buried_unsat_polars`) |

The two columns are different quantities and are not interchangeable. The
constant is the spread of the differentiable term across hallucination
trajectories, measured at the final iteration of the 12 instrumented PD-L1
trajectories of each term's pilot arm; the pool standard deviation is the spread
of a heavy-atom statistic across 624 delivered designs.
`tools/measure_term_scale.py` reproduces the measurement from a run's loss logs,
and a term whose constant is current reports a standard deviation of 1.

Two consequences worth stating:

- The division is inside the term, not in the harness or the settings layer, so
  an engine invoked directly is normalised too. Putting it in the harness is how
  the terms came to run unnormalised in the first place.
- `buried_unsat` is divided by binder length *and* by its standard deviation.
  The first makes one weight mean the same thing across the 60-100 length band;
  the second makes one weight mean the same thing across terms. The constant is
  measured on the length-divided quantity, so the two compose.

Normalisation is a first-order equaliser, not an exact one: gradient magnitude
is not proportional to a term's value spread. On the pilot's own gradient probe,
rescaling by these constants brings SAP and off-epitope to within a factor of
1.4 of each other at w = 0.3, where they were a factor of 7 apart, and leaves
`buried_unsat` the largest of the three.

### SAP -- `src/design/sap_loss.py`

`SAP_i = sum_j w_ij * e_j * (h_j - h_Gly)` over binder residues, with `h` the
Black & Mould scale (the same table as the reference, asserted equal in
`tests/test_sap_loss.py`), `e` a graded exposure and `w` a soft CB-CB shell.
The loss is a softmax-weighted maximum over the residues the interface mask
leaves in.

Three substitutions make it a surrogate:

- relative side-chain SASA becomes `exposure_weight(burial, 3.5, 0.75)`, a
  graded function of the shared sidechain-neighbour count;
- the 5 A side-chain-atom neighbourhood becomes a 6 A soft CB-CB shell;
- the maximum becomes a softmax-weighted mean at temperature 0.15. A
  `logsumexp` was rejected: it exceeds `max(x)` by `T log L`, so the logged
  value would track binder length.

The neighbourhood radius and the two exposure constants were chosen by the grid
search in `tools/validate_nudge_terms.py` (90 settings, ranked on the reference
`sap_max`); everything else is fixed by the reference definition.

**§5.6's C3 check asks for Spearman >= 0.95 on `sap_max`. The term reaches
+0.40.** It reaches +0.69 on `sap_total` and +0.74 on the per-residue vector.
The maximum is the hardest case because it rests on one residue's relative
side-chain SASA, which is what a backbone-only exposure proxy estimates worst.
For scale, the reference's own `sap_max` agrees with PyRosetta's SAP maximum at
+0.28 on these designs, and the reference's `sap_max` and `sap_total` agree with
each other at only +0.49 -- "SAP max" is not one statistic.

Interface masking is on by default. It removes interface residues from the
maximum but not from their neighbours' neighbourhoods, because SAP is a monomer
patch statistic and the reference sums over the whole binder chain. The
delivered-design endpoint is `sap_max` over the whole binder, so a patch on the
binding face is outside the masked term's reach; `sap_max`, `sap_max_ni`,
`sap_iface` and `sap_total` are all logged at weight 0 so an arm can see which
moved.

### Off-epitope contact fraction -- `src/design/epitope_loss.py`

`1 - (binder-target contact on the epitope) / (all binder-target contact)`,
summed over AlphaFold2's distogram contact probability at 8 A. The epitope is
the hotspot set plus every target residue whose CA is within 8 A of a hotspot
CA. No extra AlphaFold2 call: the distogram is already computed for `i_con`.

The epitope definition is shared code. `epitope_shell_mask()` works on numpy or
JAX arrays and `tools/validate_nudge_terms.py` calls the same function, so the
loss and the metric cannot disagree about which residues count;
`tests/test_epitope_loss.py` asserts `EPITOPE_SHELL == 8.0`, the reference's
value, and checks the mask against a direct numpy computation.

The epitope mask is computed from the predicted target CA coordinates under
`stop_gradient`. Without that, the cheapest descent direction is to slide the
target so the shell swallows the stray contacts rather than to move the
contacts.

Registration raises if no hotspot set is available. A silent fallback to "the
whole target is the epitope" would make the loss identically zero and turn a
treatment arm into a control arm.

**§5.7's C3 check asks for Spearman >= 0.95. The term reaches +0.85** (+0.81 on
the strict variant, hotspots only). The two statistics are deliberately
different -- residue-pair contact probability at 8 A CB against heavy-atom pair
count at 5 A. Raising the contact distance to 9 A measures +0.90 on the same
100 designs; the default is left at 8 A because that is AlphaFold2's standard
contact definition and BindCraft's own `i_con` distance, and the gain is within
what a 100-design tuning pass can produce by chance.

### Buried unpaired polar atoms -- `src/design/burial_losses.py`

A soft count of polar atoms that are buried and have no polar partner of
another residue within 3.5 A. Candidates are backbone N (down-weighted by the
probability of proline, whose ring nitrogen cannot donate), backbone O, and one
side-chain pseudo-atom per residue on the CA->CB ray at 2.6 A carrying the
expected number of side-chain N/O atoms. The same pseudo-atom is also a
partner, which is what keeps a sequence gradient in the term. Burial is the
sidechain-neighbour count, not per-atom SASA.

Backbone-only was tried first and rejected on measurement: backbone N and O in
a helical binder are nearly all satisfied by the i -> i+4 hydrogen bond, so the
count came out at 0.10 per design against the reference's 1.80, and agreement
was +0.27. With side-chain candidates the mean is 1.91 and agreement is +0.36.
`buried_unsat_include_sidechain_candidates` recovers the backbone-only variant.

**§5.8 pre-registers a rename if Spearman against the reference falls below
0.8. It is +0.36, so the rename applies:** the arm is *buried unpaired polar
atoms (soft geometric)* and no claim should be made about PyRosetta's
`BuriedUnsatHbonds` or about the reference count. Agreement with PyRosetta on
the relaxed monomer is +0.48, which is higher than the pre-registered
reference's own +0.28 against the same PyRosetta numbers on the same designs.

### Cavity penalty -- `src/design/burial_losses.py`

The mean shortfall of core residues below a target sidechain-neighbour density.
The shortfall is one-sided, so a residue already at the target contributes
nothing and the term does not keep pulling the fold tighter against `rg`. Core
membership is taken under `stop_gradient`: it comes from the same density, so
otherwise the cheapest descent direction is to stop counting the offending
residue as core.

#### Two different packing scores

`compute_packing_score` and BindCraft's `PackStat` column are **not the same
quantity**, and an earlier version of this document presented them as one. The
validation below was run against the first and reported as if it were about the
second.

| | what it is | on what pose |
|---|---|---|
| `compute_packing_score` | `core.scoring.packstat.compute_packing_score(pose, oversample)`, whole-pose packing | the hydrogen-added, unrelaxed **binder monomer** (`tools/nudge_term_reference.py`) |
| BindCraft `PackStat` | `InterfaceAnalyzerMover.get_interface_packstat()`, packing of the **interface** only | the FastRelax-ed **complex** (`src/scoring/rosetta_scorer.py`, `score_interface`) |

They differ in the region scored (whole binder against the interface), in the
pose (monomer against complex) and in the coordinates (unrelaxed against
relaxed). On 624 structures the two agree at Spearman **+0.20**, so a result
about one is not a result about the other.

**This term does not track `compute_packing_score` on the binder monomer.
Measured Spearman +0.01**, and |rho| stays under 0.03 across every core cutoff
(3.0-6.5) and target density (5-12) tried. Nor does any other backbone summary
predict it on this pool: mean burial -0.02, max burial +0.00, sd of burial
-0.03, core fraction -0.03, radius of gyration -0.11, binder length -0.12. It
is a side-chain packing statistic and the backbone appears to carry no
information about it.

**Nothing here was measured against BindCraft's `PackStat` column.** At +0.20
between the two references, the +0.01 above does not transfer to it in either
direction — it is neither evidence that the term moves `PackStat` nor evidence
that it does not.

The term is well-formed, differentiable and does what its name says -- it
raises the neighbour density of under-packed core residues, which
`tests/test_burial_losses.py` checks by descent. It is a cavity penalty, and
no claim is made about either packing score.

### ESM-2 naturalness as a ProteinMPNN bias -- `src/design/esm_mpnn_bias.py`

ESM-2 scores a whole sequence; ProteinMPNN's bias input is a per-position
`[L, 20]` matrix. Two forms could bridge that.

A **context-aware** form, reading the partially decoded sequence out of the
decode-loop carry the way `motif_bias.py` does, is the right object and is
unaffordable: ProteinMPNN decodes one position per step in a random order, so
it would need one ESM-2-650M forward pass per position per sampled sequence,
inside a `hk.scan`. At L = 80 and `num_seqs` = 20 that is 1600 forward passes of
a 650M transformer per trajectory, against one for the whole MPNN sample.

The **precomputed** form is what ships. Before sampling, ESM-2 runs once over
the trajectory's own sequence in masked-marginal mode -- position `i` masked,
predicted from the rest -- and `log p(a | context)` becomes row `i` of the
matrix. That is `L` forward passes once per trajectory, not per sampled
sequence, and it is the same estimator
`stability-esm-retrospective-gate/harness/esm_pll.py` uses. Measured cost, CPU,
L = 51: 1.9 s at 8M, 36.8 s at 650M.

The profile comes from `esm_loss.position_logprobs`, which is the verified
port's own scoring path factored out. The identity

    soft_pll(masked_full) == (q * position_logprobs(masked_full)).sum(-1).mean()

holds to **0.0 absolute** on both `esm2_t6_8M_UR50D` and
`esm2_t33_650M_UR50D`, so the bias and the hallucination loss cannot disagree
about what ESM-2 said.

**What the precomputed form does not capture**, stated plainly because §5.5's
null is a likely outcome:

- **The conditioning context is wrong by construction.** The profile is
  conditioned on the hallucinated sequence, and ProteinMPNN changes a median
  63.4% of residues, so by the end of decoding most of that context is gone.
  The bias is a marginal preference held fixed while the sequence moves.
- **No epistasis.** A masked-marginal profile is 20 independent numbers per
  position and cannot express "R here only if D is there".
- **No motifs**, and no length- or terminus-dependent effect beyond what the
  single conditioning pass saw.
- **It is not iterated.** Recomputing on the sampled sequence and resampling
  would close some of the gap; that is not done here.

A positive result therefore means the bias raised PLL. A null means the
marginal, fixed-context form of ESM-2 preference did not move it. Neither
licenses a statement about naturalness terms in general.

Log-probabilities are mean-centred per position (invisible to the sampler's
softmax, visible to a reader) and floored at -8 logit units. ESM-2 assigns some
residues around -20; unclipped and scaled by a weight, that would start to
compete with the `omit_AAs` bias of -1e6 rather than nudge.

## Settings keys

All default to off. Nothing is registered and no weights are loaded unless a
`use_*` flag or the ESM bias weight is set.

### SAP

| key | default | meaning |
|---|---|---|
| `use_sap_loss` | `false` | add `sap` as a weighted loss |
| `use_sap_metric` | `false` | log the SAP metrics at weight 0 only |
| `weights_sap` | `0.0` | loss weight; must be >= 0 |
| `sap_radius` | `6.0` | soft CB-CB neighbourhood radius, A |
| `sap_neighbour_temperature` | `1.5` | softness of that shell |
| `sap_exposure_midpoint` | `3.5` | burial count at which graded exposure is 0.5 |
| `sap_exposure_scale` | `0.75` | width of the exposure sigmoid |
| `sap_softmax_temperature` | `0.15` | temperature of the soft maximum |
| `sap_exclude_interface` | `true` | drop interface residues from the maximum |
| `sap_interface_cutoff` | `8.0` | CB-CB cutoff for the interface mask, A |
| `sap_trajectory_sd` | `0.2935` | constant the loss is divided by; must be > 0 |

Loss key `sap`; weight-0 metrics `sap_max`, `sap_max_ni`, `sap_total`,
`sap_iface`.

### Off-epitope

| key | default | meaning |
|---|---|---|
| `use_off_epitope_loss` | `false` | add `off_epitope` as a weighted loss |
| `use_off_epitope_metric` | `false` | log at weight 0 only |
| `weights_off_epitope` | `0.0` | loss weight; must be >= 0 |
| `off_epitope_shell` | `8.0` | CA-CA epitope shell around a hotspot, A |
| `off_epitope_contact_distance` | `8.0` | distance at which the contact map is read, A |
| `off_epitope_trajectory_sd` | `0.0552` | constant the loss is divided by; must be > 0 |

Loss key `off_epitope`; weight-0 metrics `off_epitope_raw`,
`strict_off_epitope`, `soft_contacts`. Needs `target_hotspot_residues`.

### Buried unpaired polars

| key | default | meaning |
|---|---|---|
| `use_buried_unsat_loss` | `false` | add `buried_unsat` as a weighted loss |
| `use_buried_unsat_metric` | `false` | log at weight 0 only |
| `weights_buried_unsat` | `0.0` | loss weight; must be >= 0 |
| `buried_unsat_hbond_distance` | `3.5` | polar-polar partner distance, A |
| `buried_unsat_hbond_temperature` | `0.4` | softness of the partner test |
| `buried_unsat_burial_cutoff` | `4.0` | sidechain-neighbour count above which an atom is buried |
| `buried_unsat_burial_temperature` | `1.0` | softness of the burial test |
| `buried_unsat_include_sidechain_partners` | `true` | side-chain pseudo-atom may satisfy |
| `buried_unsat_include_sidechain_candidates` | `true` | side-chain pseudo-atom may be counted |
| `buried_unsat_normalise` | `true` | divide the loss by binder length |
| `buried_unsat_trajectory_sd` | `0.00484` | constant the loss is divided by, after the length division; must be > 0 |

Loss key `buried_unsat`; weight-0 metrics `bup_count`, `bup_per_res`.

### Cavity penalty

| key | default | meaning |
|---|---|---|
| `use_core_packing_loss` | `false` | add `cavity` as a weighted loss |
| `use_core_packing_metric` | `false` | log at weight 0 only |
| `weights_core_packing` | `0.0` | loss weight; must be >= 0 |
| `core_packing_target_density` | `7.0` | sidechain-neighbour density a core residue should reach |
| `core_packing_core_cutoff` | `5.2` | burial above which a residue is core (Rosetta default) |
| `core_packing_core_temperature` | `0.75` | softness of core membership |
| `core_packing_shortfall_temperature` | `1.0` | softness of the one-sided shortfall |

Loss key `cavity`; weight-0 metrics `core_density`, `n_core`.

### ESM-2 ProteinMPNN bias

| key | default | meaning |
|---|---|---|
| `mpnn_bias_weight_esm` | `0.0` | axis weight in logit units |
| `mpnn_bias_mask_esm` | `"all"` | masking rule; see `mpnn_bias.MASK_RULES` |
| `mpnn_bias_esm_model` | `"esm2_t33_650M_UR50D"` | checkpoint |
| `mpnn_bias_esm_weights_dir` | `null` | converted weights; falls back to `$BINDCRAFT_ESM2_DIR` |
| `mpnn_bias_esm_dtype` | `"float32"` | `float32` or `bfloat16` |
| `mpnn_bias_esm_mode` | `"masked_full"` | `masked_full` (L passes) or `unmasked` (1 pass) |
| `mpnn_bias_esm_floor` | `-8.0` | floor on the centred log-probability |

The default mask is `all` rather than `non_interface`: the endpoint is PLL over
the whole binder and naturalness has no interface/non-interface asymmetry.

## Tests

- `tests/test_nudge_zero_weight_parity.py` -- the control-arm guarantee. Per
  term, at weight 0: the total loss is bit-identical, every pre-existing loss
  key keeps its exact value, and the gradient with respect to the sequence, the
  coordinates and the distogram is bit-identical. The distogram is
  differentiated because the off-epitope term reads the contact map and nothing
  else, so without it that term's parity check passes vacuously. All four registered together leave the
  total and the structure gradient bit-identical and the sequence gradient
  within about one float32 ULP (1e-7 relative), which is `jax.jit` re-fusing the
  graph rather than the terms; registering them in a different order gives the
  same answer to the bit.
- `tests/test_sap_loss.py`, `tests/test_epitope_loss.py`,
  `tests/test_burial_losses.py` -- the scale tables against the reference,
  direct recomputation of the SAP formula, geometric invariances, gradients
  reaching sequence and coordinates, descent moving the target metric, and the
  masking behaviour.
- `tests/test_nudge_term_scale.py` -- the term-scale guarantee. Each term's
  module constant is the `AdvancedSettings` default, the loss and its gradient
  are the raw term divided by that constant, the pilot's recorded per-trajectory
  values divided by it have unit spread, and the recorded gradient probe
  rescaled by it puts every term above the pre-registered 5% floor at w = 0.3.
  The recorded data is in `tests/data/`.
- `tests/test_esm_mpnn_bias.py` -- the exact PLL identity, the profile axis
  inside the shared bias machinery, and bit-for-bit sampler parity at weight 0
  through the real ProteinMPNN sampler.

The zero-weight gradient test found a real defect during development: an exact
zero on the diagonal of a pairwise distance matrix gives `linalg.norm` a NaN
gradient, and a NaN survives multiplication by a zero loss weight. Both SAP and
the buried-polars term carry an epsilon for that reason.

## Reproducing the validation

    # references: numpy + PyRosetta, 100 designs, ~5 min on 16 CPUs
    python tools/nudge_term_reference.py --n 100 \
        --pdb-glob '/path/to/designs/*.pdb' \
        --out "$NUDGE_DIR"

    # agreement of the differentiable terms against those references
    python tools/validate_nudge_terms.py --reference-dir "$NUDGE_DIR"

    # with a train/test split over the SAP and cavity constants
    python tools/validate_nudge_terms.py --reference-dir "$NUDGE_DIR" --calibrate

    # the across-trajectory standard deviations the terms divide by
    python tools/measure_term_scale.py --logdir <stage>/runs \
        --term sap --term off_epitope --term buried_unsat

Both run on CPU inside the BindCraft container.
