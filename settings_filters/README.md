# Filter sets

`default_filters.json` and the `relaxed` / `peptide` / `no_filters` variants are
the stock BindCraft sets, unchanged.

The four below were fitted on the **Overath et al. 2025 wet-lab meta-analysis**:
3,669 designed binders with a measured binding outcome, 394 of which bound, over
15 target sites (base rate 10.7%). Each is a conjunction of three thresholds on
metrics PartialCraft already computes, so none needs Boltz-2 or PyRosetta.

| file | use when | precision | recall |
|---|---|---|---|
| `sensitivity_first_filters.json` | triage: keep as many real binders as possible | 21.9% | 60.2% |
| `precision_first_filters.json` | shortlist: only a few designs can be tested | 40.0% | 7.6% |
| `hydrophobic_interface_filters.json` | the predicted interface makes mostly hydrophobic target contacts | 22.9% | 42.6% |
| `polar_interface_filters.json` | mostly polar or charged target contacts | 27.5% | 25.9% |

Figures are **leave-one-target-out**: thresholds re-fitted on 14 targets and
scored on the 15th. Quote these, not the in-sample numbers.

## What these are not

**None is established as better than the published acceptance filters.** The
sensitivity-first set matches the Boltz-2 gate (23.5% / 60.9%) without needing
Boltz-2 inference, and the precision-first set matches BindCraft 1 (39.3% /
5.6%) without needing a PyRosetta relax — those are cost and reproducibility
arguments, not quality ones. The differences are inside the bootstrap intervals.

The two interface sets are worth reading for *what they select* rather than
adopting as a routing scheme: routing designs to one or the other by their
binding-region chemistry was tested and **lost** at a matched acceptance budget.

Sensitivity here means sensitivity to **binding only**. The source set records no
expression, aggregation, solubility or stability outcome, so nothing here says
the designs these keep are developable.

A fifth filter from the same work combines Boltz-2 and AlphaFold2 metrics and
reaches 62.2% precision, but is **deliberately not in this directory**: two of
its three terms are Boltz-2 outputs, which PartialCraft does not compute.
`check_filters` skips any label it has no value for, so dropping it here would
silently degrade it to a single near-permissive term.

Derivation, held-out protocol and caveats:
`partialbindcraft-experiments/experiments/overath-filter-sensitivity`.
