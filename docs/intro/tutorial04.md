# Tutorial part 4: Steer a design's composition

BindCraft's hallucination loss says one thing: bind the target. This part adds something
else said at the same time — and says it at the stage where it actually lands.

The worked example is `hyd`, which discourages apolar residues on the exposed surface away
from the interface. Aggregation-prone surface is a real reason a design fails downstream,
and the property is close to orthogonal to binding quality, which is what makes it cheap
to move along.

## Step 0: why this is not a loss term

This fork used to steer surface hydrophobicity during hallucination, and that has been
removed. ProteinMPNN reads the hallucinated backbone and writes a **new** sequence on it,
replacing a median 63.4% of the residues: the measured correlation from the trajectory's
surface hydrophobicity to ProteinMPNN's is **-0.07**. A term about *which amino acid
appears* does not survive the stage that chooses the amino acids.

So composition is steered at ProteinMPNN, as a bias added to its output logits. The terms
come from [nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN); ProteinMPNN itself is
unmodified and nothing is retrained. [nudgeMPNN](../nudgempnn.md) is the feature note.

## Step 1: run the control first

The control arm is an ordinary run with nothing set. That is worth saying precisely: with
no term named, no axis is built, nothing is written to the model's inputs, and sampling is
ProteinMPNN's own computation **bit for bit**. `tests/test_mpnn_sampler_parity.py` holds it
to that — the sampled sequences, the logits and the decoding order all match the stock
sampler.

So run a batch of `settings_advanced/default_4stage_multimer.json` as in part 2, with a
fixed `run_seed`, and keep it. Without it a later comparison has no control.

## Step 2: turn the term on

Copy `settings_advanced/default_4stage_multimer_nudgempnn.json`, which carries every key at
its default with the terms off, and name the term:

```json
{
    "nudgempnn_terms": "hyd"
}
```

That is the whole change. The weight is the one `hyd` was validated at — 3.0 logit units,
measured on a shared control decode of 624 backbones — so you do not pick one;
`nudgempnn_weight_hyd` is there if you want to.

Run the same number of trajectories with the **same** `run_seed`, so the two batches are
paired rather than two independent samples of a noisy process.

Each run prints what is switched on:

```
nudgeMPNN bias: hyd(w=3,exposed_non_interface)
```

If that line is absent, no term was on. Check for it before comparing anything.

## Step 3: judge it at matched binding quality

Compare the two batches at matched binding quality, never on pooled means. A term that
lowers surface hydrophobicity by degrading the interface has not helped, and a pooled mean
cannot tell the two apart.

Read `Surface_Hydrophobicity` and `Interface_Hydrophobicity` from `final_design_stats.csv`
— both are PyRosetta's, measured on the relaxed delivered design, which is the only place a
composition change can honestly be read.

Watch the second one. `hyd` is masked to the exposed **non-interface** surface, and that
masking is the point of it: hydrophobicity is wanted exactly where it gets buried on
binding and unwanted everywhere else. The old hallucination term measured the binder chain
split out alone, so the interface face counted as "surface", and minimising it stripped the
residues that drive binding — interface hydrophobicity fell 12.4 points at weight 1.0, with
a confidence interval excluding zero. If `Interface_Hydrophobicity` moves, something is
wrong with the mask, not with the design.

## The same shape applies to every term

| Term | What it does | Needs |
|---|---|---|
| `hyd` | discourages apolar residues on the exposed non-interface surface | nothing |
| `ox` | discourages exposed methionine and tryptophan | nothing |
| `chg` | holds net charge in a band | the patched sampler, selected automatically |
| `mot` | discourages deamidation, isomerisation and glycosylation motifs | the patched sampler, selected automatically |
| `esm` | encourages what ESM-2 expects at each position | a converted ESM-2 checkpoint, and a weight you choose |

`nudgempnn_terms` takes a list, so `"hyd,mot"` runs both — and that pair is the best
measured combination: 1.987 against 2.035 for all four at a third of the weight, a tie
inside the 0.048 tie band. Four terms buy nothing measurable over those two.

[nudgeMPNN](../nudgempnn.md) covers every term and its settings;
[loss terms](../topics/loss-terms.md) is what remains in the hallucination loss, which is
now about shape, pose and contact.
