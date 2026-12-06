# The design loop

One trajectory takes a target structure and produces either nothing or one or more
accepted designs. `BinderDesigner.run()` repeats it until `number_of_final_designs` are
accepted.

![The design loop. Six stages run in order: sampling, hallucination, trajectory filters, ProteinMPNN, validation and scoring, acceptance. Blue marks the two stages that write the binder, green the three that score or filter it. Three exits lead to discarded output, and the loop repeats until enough designs are accepted.](../img/design-loop.svg)

## 1. Sample the trajectory's parameters

Before anything runs, the loop draws:

- a binder length from `lengths`, in de novo design. The other two modes rebuild an
  existing chain, so the loop works their length out instead, from `binder_chain` in the
  starting PDB and from the region layout below;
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

**Early termination.** The loop stops a trajectory whose loss shows it is not going
anywhere, and records why. This is normal, and it is what makes a campaign affordable. It
also means trajectory counts do not compare against a method with no abort step.

## 3. Trajectory filters

PyRosetta relaxes the finished backbone and scores it. A trajectory that clashes goes to
`Trajectory/Clashing/`, one that fails on AlphaFold2 confidence goes to
`Trajectory/LowConfidence/`, and either way the loop writes a row to
`trajectory_stats.csv`.

## 4. ProteinMPNN

With `enable_mpnn` set, ProteinMPNN reads the backbone and writes sequences for it. It
never redesigns the target chain. It leaves the interface alone when `mpnn_fix_interface`
is set, and it leaves a motif alone whenever partial hallucination or redesign supplied
one. See [ProteinMPNN](mpnn.md).

The loop then drops any sequence the run has already produced, so a repeat does not
consume a prediction.

## 5. Validation and scoring

AlphaFold2 predicts each surviving sequence twice: in complex with the target, and as the
binder alone. PyRosetta relaxes and scores the complex. Both sets of numbers, per
AlphaFold2 model and averaged, go to `mpnn_design_stats.csv`.

## 6. Acceptance

`FilterEngine` compares every column against the filters file. A design that clears every
threshold lands in `Accepted/` and appears in `final_design_stats.csv` with a rank. For one
that fails, the run records which filters it failed and prints the tally at the end.

## Resuming

A run pointed at an existing `design_path` reads the CSVs and continues from them rather
than starting over. Trajectory names carry the length and seed, so a resumed run does not
repeat a trajectory it already has.
