# Overview

PartialCraft designs protein binders. It is a fork of
[BindCraft](https://github.com/martinpacesa/BindCraft) (Pacesa et al.,
[Nature 646, 483-492](https://doi.org/10.1038/s41586-025-09429-6)) which adds new functionality, such as improved speed, utilisation of NudgeMPNN, partial design, and new loss functions.

![What a run reads and what it writes. Three JSON settings files go in, one per flag. bindcraft.py repeats the design loop over them. Four directories come out under design_path: Accepted, Rejected, Trajectory and MPNN, each with the CSV that describes it.](../img/run-io.svg)

## What a run does

A run repeats one trajectory until enough designs pass the filters:

1. **Hallucination.** AlphaFold2-multimer is run in reverse. The binder sequence is a free
   parameter and the gradient of a loss over the predicted structure updates it, so the
   backbone folds into something that docks against the target.
2. **Sequence design.** ProteinMPNN reads that backbone and writes a sequence for it,
   several times over.
3. **Validation.** AlphaFold2 predicts each designed sequence, both in complex with the
   target and alone.
4. **Scoring.** PyRosetta relaxes the complex and measures the interface: buried surface,
   shape complementarity, hydrogen bonds, interface energy.
5. **Filtering.** A design that passes every threshold in the filters file is accepted and
   written to `Accepted/`. The run stops at `number_of_final_designs`.

[The design loop](../topics/design-loop.md) covers each stage in more detail.

## When to use it

Use it when:

- You have a target structure and want binders against a named patch of it.
- You have an existing binder and want to keep part of it: a motif, a loop, a domain. See
  [design modes](../topics/design-modes.md).
- You want to state a property beyond binding: keep a surface patch polar, avoid an
  epitope, avoid a named set of target residues. See [loss terms](../topics/loss-terms.md).

Don't use it when:

- You have no structure for the target. Every stage here reads coordinates.
- You need designs today. A useful campaign is a few hundred to a few thousand
  trajectories, each a few minutes of GPU time.
- You want a scoring tool. The scoring here exists to filter this pipeline's own output,
  and its thresholds are BindCraft's.

## What you need

- An NVIDIA GPU. 32 GB is comfortable; a large target and a long binder can exceed a
  smaller card.
- AlphaFold2 weights, about 5.3 GB.
- PyRosetta, which is licensed. Academic use is free; commercial use is not. The scoring
  stage does not run without it.

[Installation](install.md) covers all three.

## The three settings files

Every run reads three JSON files, and every one of them has a shipped default:

| File | Flag | What it holds |
|---|---|---|
| Target | `--settings` | The target PDB, which chains, which hotspots, binder lengths, where to write. [Reference](../ref/target-settings.md). |
| Filters | `--filters` | One threshold per metric, and which direction passes. [Reference](../ref/filters.md). |
| Advanced | `--advanced` | The design algorithm, iteration counts, loss weights, and every optional term. [Reference](../ref/advanced-settings.md). |

Splitting them this way means a campaign changes one file at a time: a new target changes
the target file alone, and a loss-term sweep changes the advanced file alone.

## Where to go next

- [Installation](install.md), then [tutorial part 1](tutorial01.md), which runs the
  shipped PD-L1 example.
- [Differences from BindCraft](../topics/differences.md) if you already run BindCraft and
  want to know what changed.
