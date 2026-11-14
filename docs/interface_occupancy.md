# Interface interstitial-occupancy penalty

A sixth developability term, off by default, appended to ColabDesign's loss
callback list during hallucination (H3). It is specified by §5.9 of
`planning/nudge_experiment_plans.md` in the `partialbindcraft-experiments`
repository and implemented in `src/design/interface_occupancy.py`.

Like the other terms it reuses the burial and interface machinery in
`src/design/hydrophobicity.py` — `virtual_cb`, `interface_weight`,
`split_backbone` — so the engine keeps one definition of the interface.

## What it computes

Four steps, all from AlphaFold2's output backbone coordinates. It adds no
prediction call.

1. A **virtual CB** per residue of both chains from N, CA and C.
2. **Interface membership** `w_k`. For binder residue *i*,
   `w_i = 1 - prod_j (1 - sigmoid((8 - d_ij) / T))` over target residues *j*,
   the soft probability that *i* contacts the target. The mirrored call over the
   target chain gives `w_j`, so both sides of the interface are weighted.
3. **Local occupancy** `n_k = sum_{l != k} sigmoid((d0 - d_kl) / tau)` over every
   virtual CB in the complex, both chains, at `d0` = 8 A. A residue beside an
   interstitial void has fewer neighbours than one in a filled pocket.
4. A **one-sided deficit** `softplus(n* - n_k)`, aggregated as the
   interface-weighted mean, `sum_k w_k * softplus(n* - n_k) / sum_k w_k`.

Every step is a sigmoid or a softplus of pairwise distances, so the term is
differentiable end to end.

Step 3 is deliberately not `hydrophobicity.sidechain_neighbour_burial`. That
function weights each neighbour by the angle between the CA->CB ray and the
direction to it, because it reproduces a Rosetta `LayerSelector` decision about
one residue's own side chain. §5.9 specifies an isotropic count of residue
centres, which is what an interstitial void between two chains is about: a
neighbour filling space beside a residue counts whichever way that residue's
side chain points. The virtual CB, the interface weights and the 8 A cutoff are
the shared ones.

Two properties are structural rather than incidental:

- The **mean** rather than the sum means a larger interface does not lower the
  penalty. Two non-interacting copies of one complex have twice the interface at
  the same packing and score identically;
  `tests/test_interface_occupancy.py::test_doubling_the_interface_leaves_the_penalty_unchanged`
  asserts that, and asserts that the same quantity summed would double.
- The deficit is **one-sided**: `softplus` decays toward zero above `n*` and
  grows linearly below it, so a residue is pushed only until it reaches the
  reference and over-packing earns no further credit. The term does not push
  toward clashes.

Interface membership is taken under `stop_gradient`, as core membership is in
`burial_losses.cavity_penalty`. The descent direction is then to raise the
occupancy of interface residues rather than to re-weight the interface toward
residues that already score well. The value of the term is unchanged either way.

`n*` is fixed at **11.62**, the median `n_k` over the 28,799 interface residues
(`w_k >= 0.5`) of the 624-design phase-A pool of `packstat-predictability`, at
the default radius and temperatures. The interface-weighted median of the same
pool is 11.61. Pool interquartile range 9.37 to 13.43.

## What it was validated against, and how well

**Against BindCraft's `PackStat` column** — that is,
`InterfaceAnalyzerMover.get_interface_packstat()` on the FastRelax-ed complex,
read by `score_interface` in `src/scoring/rosetta_scorer.py`. It is **not**
`core.scoring.packstat.compute_packing_score` on the binder monomer, which is
what `tools/validate_nudge_terms.py` measures the cavity penalty against; the
two statistics agree at Spearman +0.20 on these same 624 structures.

`tools/validate_interface_occupancy.py` evaluates the term on the 624 phase-A
design complexes of `packstat-predictability` and correlates it with the
statistics that experiment recorded, carrying through its poly-alanine
predictor as a benchmark. Agreement is reported for **minus the penalty**, since
the penalty is a deficit and a well-packed interface scores low on it. Every
entry in the JSON also carries a per-target breakdown and a partial correlation
given interface size and binder length. Artefacts are written to the `--out-dir` the
run names.

| term | endpoint | Spearman | 95% CI |
|---|---|---:|---|
| occupancy penalty | BindCraft `PackStat`, single call | **+0.204** | [0.132, 0.273] |
| occupancy penalty | interface packstat, 6-call mean | **+0.282** | [0.211, 0.350] |
| occupancy penalty | interface packstat, single call | +0.273 | [0.203, 0.341] |
| occupancy penalty | Rosetta `ShapeComplementarity` | +0.101 | [0.021, 0.175] |
| `interface_occupancy` metric | BindCraft `PackStat`, single call | +0.249 | [0.178, 0.320] |
| `interface_occupancy` metric | interface packstat, 6-call mean | +0.318 | [0.245, 0.384] |

Four things a reader needs alongside those numbers.

**The endpoint is noisy, and the two columns are not the same measurement.**
Six repeated `get_interface_packstat()` calls on one unchanged relaxed complex
give ICC 0.776 for a single call and 0.954 for the mean, capping any correlation
against a single call at 0.881 and against the 6-call mean at 0.977. Separately,
`bc_packstat` was computed on BindCraft's AlphaFold2 structures while the term
here is computed on the Boltz-2 re-prediction, so that row crosses a
structure-prediction step; the two packstat readings themselves agree at only
+0.237 across it. The `ifps_rel` rows do not cross it.

**§5.9's C3 renaming contingency does not fire.** The term agrees with interface
packstat (+0.282) more strongly than with Rosetta `ShapeComplementarity`
(+0.101), so it is acting on the quantity it is named for and shape
complementarity stays in the damage battery.

**It is not an interface-size effect.** Partialling out the soft interface size
and binder length *raises* the agreement, to +0.249 against `bc_packstat` and
+0.309 against the 6-call mean. The soft interface size on its own predicts
neither endpoint (+0.036 and +0.056, both CIs spanning zero).

**Most of the pooled correlation is between the two targets.** Within target,
against the 6-call mean, the term reaches +0.150 [0.037, 0.257] on IL-7Ra and
+0.159 [0.057, 0.263] on PD-L1. Against `bc_packstat` it reaches +0.025
[−0.083, 0.137] and +0.131 [0.025, 0.236]. The same collapse happens to the
benchmark: the poly-alanine interface packstat, the best backbone-only predictor
measured and the measurement §5.9's hook rests on, goes from +0.330 pooled
against `bc_packstat` to +0.039 and +0.083 within target, and from +0.420 to
+0.157 and +0.138 against the 6-call mean.

Read like with like, the term reaches the poly-alanine benchmark within target
(+0.150 / +0.159 against +0.157 / +0.138) and sits below it pooled (+0.282
against +0.420). What that says about the experiment is that the reachable share
of this endpoint is small and known to be small, which §5.9 already
pre-registers under C5, and that the term is not the binding constraint on it.

**The term is named for the occupancy statistic it computes, not for the
endpoint it targets.** No claim made from it is a packstat claim, and nothing
here bears on binder-core packing, which is a different statistic agreeing with
this endpoint at +0.20.

## Settings keys

All in `AdvancedSettings` (`src/config/settings.py`), all off by default.

| key | default | meaning |
|---|---|---|
| `use_interface_occupancy_loss` | `false` | add `interface_occupancy_deficit` as a weighted loss |
| `use_interface_occupancy_metric` | `false` | log at weight 0 only |
| `weights_interface_occupancy` | `0.0` | loss weight; must be >= 0 |
| `interface_occupancy_reference` | `11.62` | `n*`, the occupancy an interface residue should reach |
| `interface_occupancy_radius` | `8.0` | soft CB-CB neighbour shell the occupancy counts, angstrom |
| `interface_occupancy_temperature` | `1.0` | softness of that shell |
| `interface_occupancy_deficit_temperature` | `1.0` | softness of the one-sided deficit; 1.0 is exactly `softplus` |
| `interface_occupancy_interface_cutoff` | `8.0` | cross-chain contact cutoff defining interface membership |
| `interface_occupancy_interface_temperature` | `1.0` | softness of that cutoff |

Loss key `interface_occupancy_deficit`; weight-0 metrics `interface_occupancy`
(the interface-weighted mean of `n_k`, which §5.9's C2 check reads from the
trajectory log) and `interface_size` (the sum of the interface weights, so a
fall in the penalty that came from a change of interface size is visible rather
than inferred).

The term raises `ValueError` if the model has no target chain. On a monomer
every interface weight is zero and the loss identically zero, which would make
an arm a non-treatment without anything failing.

## Zero weight changes nothing

`tests/test_nudge_zero_weight_parity.py` covers this term alongside the other
four: at weight 0 the total loss and the gradient with respect to both the
sequence and the structure are bit-identical to a model that never registered
it. Every experiment on these terms reads a shared control arm, so this is what
makes that arm a control arm.

One hazard is specific to this term and has its own test. Its distance matrix is
CB against CB over the same residue set, so the diagonal is exactly zero, where
`d(sqrt)/dx` is infinite. A `jnp.linalg.norm` written the obvious way produces a
NaN gradient there, and NaN survives multiplication by a zero weight. The term
takes `sqrt(d2 + 1e-8)` instead.
`test_linalg_norm_would_produce_a_nan_gradient_on_this_matrix` demonstrates the
hazard on the same coordinates and
`test_zero_weight_leaves_the_loss_and_gradient_bit_identical` asserts nothing
leaks through.
