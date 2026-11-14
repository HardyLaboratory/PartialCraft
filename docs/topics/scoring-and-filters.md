# Scoring and filters

Every design that survives to the end is scored twice: by AlphaFold2, which produces
confidence numbers, and by PyRosetta, which relaxes the complex and measures the
interface. The filters file turns those numbers into an accept or reject.

## What AlphaFold2 reports

`pLDDT`
: Per-residue confidence, 0 to 1. `i_pLDDT` is the interface's.

`pTM` and `i_pTM`
: Predicted TM-score for the whole complex and for the interface. i-pTM is a good binary
  predictor of binding and a poor predictor of affinity. The BindCraft authors say so
  explicitly, and it is the reason to screen more designs rather than to rank harder.

`pAE` and `i_pAE`
: Predicted alignment error, in angstroms. Lower is better. The published acceptance
  criterion for a binder is interface pAE below 10.

`Binder_pLDDT`, `Binder_pTM`, `Binder_pAE`, `Binder_RMSD`
: The same, from predicting the binder alone, plus how far that prediction moved from the
  trajectory. A binder that only folds in the presence of the target shows up here.

Each is recorded per AlphaFold2 model, `1_` to `5_`, and as `Average_`.

## What PyRosetta reports

`dG`
: Interface energy in Rosetta energy units.

`dSASA` and `Interface_SASA_%`
: Buried surface area, absolute and as a fraction.

`ShapeComplementarity`
: How well the two surfaces fit, 0 to 1.

`PackStat`
: Packing quality of the binder.

`n_InterfaceHbonds`, `n_InterfaceUnsatHbonds` and their percentages
: Hydrogen bonds made, and buried polar atoms left without a partner.

`Surface_Hydrophobicity` and `Interface_Hydrophobicity`
: Fraction of the surface, and of the interface, that is hydrophobic.

`Unrelaxed_Clashes`, `Relaxed_Clashes`
: Steric clashes before and after relaxation.

> [!WARNING]
> **`dG` is not repeatable.** Measured across repeated scoring of the same design, its
> intraclass correlation is 0.033. A difference of a few Rosetta energy units between two
> designs is inside the instrument's noise. Shape complementarity is bit-identical on a
> fixed pose, but 0.398 once FastRelax runs. Check any margin you are about to act on
> against the resolution of the thing that measured it.

## The filters file

Each entry names a column, a threshold and a direction:

```json
"Average_i_pAE":   { "threshold": 10.0, "higher": false },
"Average_pLDDT":   { "threshold": 0.8,  "higher": true },
"MPNN_score":      { "threshold": null, "higher": false }
```

`"threshold": null` disables that filter. A design is accepted when every enabled filter
passes. A key naming no column of the design table is rejected when the run starts, rather
than silently never firing.

`settings_filters/` ships five sets:

| File | Use |
|---|---|
| `default_filters.json` | BindCraft's own thresholds. |
| `relaxed_filters.json` | Looser, for a hard target. |
| `peptide_filters.json`, `peptide_relaxed_filters.json` | For short binders. |
| `no_filters.json` | Everything disabled. Every design is accepted. |

`no_filters.json` is the right choice when you want to score a batch and decide later, and
the wrong choice when you want a shortlist.

## Reading a rejection

`FilterEngine` records which filters a design failed and prints the tally at the end of a
run. A campaign where every design fails the same filter is telling you something about
the target or the settings, not about the designs. When an arm of an experiment produces
no accepted designs, name the metric that bound before concluding anything about the
method.

[Output columns](../ref/output-columns.md) lists every column a filter can name.
