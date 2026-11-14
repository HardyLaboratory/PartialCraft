# Seeding a de novo trajectory from an existing sequence

## Overview

`seed_sequences_fasta` starts each de novo binder trajectory from a binder sequence another
method has already produced, instead of from a random sequence. One sequence is taken per
trajectory in file order, repeating once the file is exhausted, and a seeded trajectory takes its
binder length from its seed rather than from the sampled `design_length`.

The seed reaches AlphaFold2 only as a sequence. No structure is templated and nothing is
supervised toward the seed, so the trajectory is free to move away from it. This is the
difference from partial and redesign modes, where the input coordinates are both the template
input and the distogram target, and the trajectory reproduces its input.

Empty by default. With no file named, nothing in this path runs.

## When to use

Use it when a faster generator, such as RFdiffusion with ProteinMPNN, has already produced
binders against the same target and you want BindCraft to refine them rather than start over.

The reason to seed is to then run a shorter schedule. Seeding alone changes only where a
full-length trajectory starts, and costs the same. The saving comes from cutting
`soft_iterations` and `temporary_iterations`, which is a separate setting.

## Configuration

```json
{
    "seed_sequences_fasta": "/path/to/seeds.fasta",
    "soft_iterations": 15,
    "temporary_iterations": 25,
    "hard_iterations": 5,
    "greedy_iterations": 15
}
```

`settings_advanced/default_4stage_multimer_seeded.json` carries this schedule with an empty
`seed_sequences_fasta` to fill in. It is the operating point measured below, 60 iterations
against the stock 140.

The FASTA is plain: one header line per sequence, wrapped or unwrapped, header text after the
first whitespace ignored.

```
>design_0
DEAERLERYRRLLDEAFDATAEVLAIALEAVRAGRALSAEERERIRELSARSDALEEEARRIHEE
```

## What it records and checks

Each seeded trajectory prints `Seeded trajectory from <seed id> (<n> residues)`, and
`seed_assignments.csv` in the design directory records which seed started which design.

Two failures in `set_seq` would otherwise make a seeded trajectory silently identical to an
unseeded one, so both are checked rather than assumed:

- The installed sequence is decoded from the model parameters and compared against the seed. A
  mismatch raises, reporting how many positions matched.
- `set_seq` rebuilds the amino-acid bias and writes it back, so the current bias is passed
  through and checked to be unchanged. Without this the `omit_AAs` setting is replaced with
  zeros, re-admitting cysteine under the stock settings.

## Measured behaviour

On BCL-2 with a 60-70 residue band, seeding from RFdiffusion designs and cutting the schedule
from 140 to 60 iterations produced 45.8 independently-good designs per GPU-hour against stock
BindCraft's 20.0. The 2.29x gain tracks the 2.33x cut in iterations, and was achieved while the
ProteinMPNN re-scoring stage stayed at full cost.

Seeds survive into the delivered designs, which held a median 0.567 sequence identity to the seed
pool against 0.230 for designs that never saw a seed.

The same measurement found that RFdiffusion with ProteinMPNN alone delivered more good designs
per GPU-hour than the seeded run, on an acceptance bar that 68% to 92% of designs passed. Seeding
is a speedup for BindCraft; it is not evidence that running BindCraft beats running the generator.
