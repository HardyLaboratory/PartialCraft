# Filters

The JSON passed with `--filters`. Every entry names a column of
`mpnn_design_stats.csv`, a threshold, and which direction passes:

```json
"Average_i_pAE": { "threshold": 10.0, "higher": false }
```

`threshold`
: The value to compare against, or `null` to disable this filter.

`higher`
: `true` when a larger value passes, `false` when a smaller one does.

A design is accepted when every enabled filter passes. `FilterEngine` records which
filters each rejected design failed and prints the tally at the end of the run, into
`failure_csv.csv`.

## The shipped sets

| File | Use |
|---|---|
| `default_filters.json` | BindCraft's own thresholds, 218 entries. |
| `relaxed_filters.json` | Looser, for a hard target. |
| `peptide_filters.json` | For short binders. |
| `peptide_relaxed_filters.json` | Both. |
| `no_filters.json` | Every threshold `null`. Every design is accepted. |

`no_filters.json` is right when you want to score a batch and decide later, and wrong when
you want a shortlist.

## Which metrics are worth gating on

The published acceptance criterion for a binder is **interface pAE below 10**. It is not a
high overall pLDDT, which passes designs that are confidently folded and not bound.

Two of the PyRosetta metrics do not support a tight threshold:

- `dG` has an intraclass correlation of 0.033 across repeated scoring of the same design.
  A threshold set within a few Rosetta energy units of the population is separating noise.
- `ShapeComplementarity` is bit-identical on a fixed pose, but 0.398 once FastRelax runs.

Check any threshold you are about to set against the resolution of the thing that measures
it.

## Per-model and averaged columns

Most metrics appear six times: `Average_X`, and `1_X` to `5_X`, one per AlphaFold2 model.
Filtering on `Average_X` is the usual choice. Filtering on each of the five is stricter and
is what `default_filters.json` does for pLDDT.

## Naming a column that does not exist

A filter key that matches no column of the design table is rejected before the design loop
starts, naming every key it could not match. Check a new key against
[output columns](output-columns.md). The `InterfaceAAs` filters are the exception: they are
keyed by amino acid rather than by column, and are recognised by name.
