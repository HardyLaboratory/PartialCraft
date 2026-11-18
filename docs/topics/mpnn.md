# ProteinMPNN

Hallucination produces a backbone and a sequence on it. ProteinMPNN then reads the
backbone and writes a new sequence for it, keeping roughly a third of what hallucination
wrote. It runs unless `enable_mpnn` is false, and it runs on CPU at a cost that is not far
off the GPU one.

This matters for how the loss terms behave: **hallucination is the hook for shape, and
ProteinMPNN is the hook for composition.** A hallucination term whose effect is which
amino acids appear, rather than where the backbone goes, does not survive into the
delivered design.

## Fixed positions

`MPNNOptimizer._fixed_positions()` builds the string of positions ProteinMPNN may not
change:

- The target chain, always.
- The interface, when `mpnn_fix_interface` is set. It defaults to `true`.
- Motif positions, whenever partial hallucination or redesign supplied them.

The motif case is the one to know about. A scaffolded motif sits wherever the trajectory
put it, so before this existed it was withheld only where its residues happened to fall at
the interface, and ProteinMPNN rewrote the rest. `src/scoring/motif_fidelity.py` measures
how much of a motif survived.

## Which weights

`mpnn_weights` selects `soluble` or the standard set; `model_path` selects the checkpoint,
`v_48_020` by default.

## Sampling settings

`num_seqs`, `sampling_temp`, `max_mpnn_sequences` and the rest are in
[advanced settings](../ref/advanced-settings.md). Sequences are deduplicated against every
sequence the run has already produced, so a repeat does not consume a prediction.

## Composition bias

This is where a composition constraint has to act, and it is where every
developability term in this project now lives. They come from
[nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN), an external package;
`src/design/nudgempnn_bias.py` is the adapter and
[nudgeMPNN](../nudgempnn.md) is the feature note.

`nudgempnn_terms` is a comma-separated list, empty by default:

| term | what it does |
| --- | --- |
| `hyd` | discourages apolar residues on the exposed surface, away from the interface |
| `ox` | discourages exposed methionine and tryptophan |
| `chg` | holds net charge in a band, measured while the sequence is decoded |
| `mot` | discourages `NG`/`NS`/`NT`, `DG`/`DP` and `N`-X-`S`/`T` sequons |
| `esm` | encourages what ESM-2 expects at each position |

The first four carry the weight each was validated at, on a shared control decode
of 624 backbones; `nudgempnn_weight_<term>` overrides one. The best measured pair
is `hyd,mot`. `esm` has no measured weight and must be given one.

`chg` and `mot` are read inside the decode loop, so they cannot be a matrix fixed
in advance and the sampler has to be the patched one; that choice is automatic.
With neither of them on, the sampler is stock ProteinMPNN and a run with no terms
reaches its computation bit for bit, which is what makes an unbiased arm a
control.
