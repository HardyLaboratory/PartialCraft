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

Two biases can be applied to ProteinMPNN's own logits, which is where a composition
constraint has to act:

`mpnn_bias_charge_*`
: Pushes net charge at a stated pH toward a band between `mpnn_bias_charge_target_low` and
  `..._high`.

`mpnn_bias_esm_*`
: Biases toward residues ESM-2 finds likely at that position.

Both are off by default. [ProteinMPNN composition bias](../mpnn_composition_bias.md)
covers the derivation and what was measured.
