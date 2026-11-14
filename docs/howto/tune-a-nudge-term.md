# Tune a nudge term

Every optional loss term has a weight, and picking it is an experiment rather than a
lookup. This is the procedure the terms in this repository were measured with.

## 1. Record the term at weight 0

```json
{
    "use_sap_metric": true,
    "weights_sap": 0.0
}
```

Run a batch. The value lands in `trajectory_stats.csv` and nothing is steered. This is the
control, and without it a later comparison has no baseline. It is also the only way to see
the term's natural scale, which tells you the order of magnitude the weight has to be.

## 2. Sweep the weight with everything else fixed

Change the weight and nothing else. Use the same seeds and the same number of trajectories
per arm, so the arms differ in one thing.

Three or four weights spanning an order of magnitude each is more informative than a fine
grid over a range you guessed.

## 3. Judge at matched binding quality

Compare arms at matched binding quality, never on pooled means. A term that improves its
own quantity by degrading the interface has not helped, and a pooled mean cannot separate
the two.

The endpoint is better binders. It is not more designs passing a filter per GPU-hour, and
it is not the quantity the term optimises. A term evaluated on its own objective always
looks good.

## 4. Expect the interface to need excluding

Two terms ship with `..._exclude_interface` set to `true`, and the default was measured.
With the interface included, minimising surface hydrophobicity strips the hydrophobic
residues that drive binding: interface hydrophobicity fell 12.4 points at weight 1.0, with
a confidence interval excluding zero. The binding face is legitimately hydrophobic. What
you want to move is the aggregation-prone surface away from it.

## 5. Know where the term can act

A hallucination term acts on the backbone and on the sequence hallucination writes.
ProteinMPNN then rewrites roughly two thirds of that sequence, keeping the backbone. A
term whose effect is composition rather than shape does not reach the delivered design
through hallucination alone; bias ProteinMPNN instead. See
[ProteinMPNN](../topics/mpnn.md).

## 6. Record the failures

A weight that costs more than it buys is a result. State what the configuration cost, by
name and by margin, rather than reporting only the arm that worked.
