# The design loop

One trajectory takes a target structure and produces either nothing or one or more
accepted designs. `BinderDesigner.run()` repeats it until `number_of_final_designs` are
accepted.

## 1. Sample the trajectory's parameters

Before anything runs, the loop draws:

- a binder length from `lengths`;
- a random seed;
- a helicity value, if `weights_helicity` is in play;
- for partial hallucination, the terminal extensions and length adjustments for this
  trajectory, when either is given as a range.

These land in the `Length`, `Seed` and `Helicity` columns of `trajectory_stats.csv`, so a
trajectory can be reproduced from its row.

## 2. Hallucination

AlphaFold2-multimer predicts the complex, a loss is computed over that prediction, and the
gradient updates the binder sequence. The default algorithm is `4stage`:

| Stage | What the sequence is |
|---|---|
| logits | unconstrained real values |
| softmax | a probability distribution per position |
| one-hot | a single amino acid per position |
| pssm_semigreedy | discrete mutations that lower the loss |

`design_algorithm` selects among `2stage`, `3stage`, `4stage`, `greedy` and `mcmc`. The
first three differ in how many of the stages above they run; `greedy` and `mcmc` use random
mutations instead of gradients, which costs less memory and more time.

The loss is a weighted sum. `weights_plddt`, `weights_pae_inter`, `weights_con_inter`,
`weights_iptm` and the rest are in [advanced settings](../ref/advanced-settings.md), and
the optional terms are in [loss terms](loss-terms.md).

**Early termination.** A trajectory whose loss shows it is not going anywhere is stopped
and the reason recorded. This is normal and is what makes a campaign affordable. It also
means trajectory counts are not comparable against a method that has no abort step.

## 3. Trajectory filters

The completed backbone is relaxed with PyRosetta and scored. A trajectory that clashes
goes to `Trajectory/Clashing/`, one that fails on AlphaFold2 confidence goes to
`Trajectory/LowConfidence/`, and the row is written to `trajectory_stats.csv` either way.

## 4. ProteinMPNN

If `enable_mpnn` is set, ProteinMPNN reads the backbone and writes sequences for it. The
target chain is always held fixed. The interface is held fixed if `mpnn_fix_interface` is
set, and a motif is held fixed whenever partial hallucination or redesign supplied one.
See [ProteinMPNN](mpnn.md).

Sequences are deduplicated against every sequence the run has already produced, so a
repeated design does not consume a prediction.

## 5. Validation and scoring

Each surviving sequence is predicted by AlphaFold2 twice: in complex with the target, and
as the binder alone. The complex is relaxed and scored with PyRosetta. Both sets of
numbers, per AlphaFold2 model and averaged, go to `mpnn_design_stats.csv`.

## 6. Acceptance

`FilterEngine` compares every column against the filters file. A design that passes every
threshold is written to `Accepted/` and appears in `final_design_stats.csv` with a rank. A
design that fails has its failing filters recorded, and the tally is printed at the end of
the run.

## Resuming

A run pointed at an existing `design_path` reads the CSVs and continues from them rather
than starting over. Trajectory names carry the length and seed, so a resumed run does not
repeat a trajectory it already has.
