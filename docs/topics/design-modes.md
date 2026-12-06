# Design modes

`design_mode` in the target settings selects one of three.

## `binder`: de novo

The default, and stock BindCraft. The binder starts as a random sequence of a length drawn
from `lengths`, and everything about it is designed. Nothing is held fixed.

Requires: `starting_pdb`, `chains`, `lengths`.

## `partial`: partial hallucination

The binder starts from an existing chain in `starting_pdb`. The residue ranges named in
`positions` are held at their input coordinates and everything else is rebuilt.

Requires: `binder_chain`, and in practice `positions`, `loops` and `order`, each of which
falls back to a default when omitted.

| Key | Meaning |
|---|---|
| `binder_chain` | The chain in `starting_pdb` that is the existing binder. |
| `positions` | Comma-separated residue ranges held fixed, in the input PDB's numbering. |
| `loops` | Residues connecting each consecutive pair of fixed segments. One fewer entry than there are segments. |
| `order` | The order the segments are connected in. `[0, 1, 2, ...]` is sequential. |
| `region_lengths` | How long each variable region should be, N to C. One entry per region: `positions` leaves one between each pair of fixed segments plus one at each end. Entries may be ranges; `null` keeps a region as it is. |
| `length_adjustments` | Superseded by `region_lengths`. Per variable region, how many residues to add or remove. Entries may be ranges. |
| `terminal_extensions` | Superseded by `region_lengths`. `[N_terminal, C_terminal]` residues replacing the flank outside the first and last fixed segment. Entries may be ranges. |
| `mask_rebuilt_region` | Drop the input coordinates over the rebuilt positions, so the design is not templated on what was there. |
| `target_crop_pos`, `target_crop_radius` | Remove distal target residues from the model. |

**The motif is the sequence.** A segment named in `positions` keeps its exact input
sequence. Backbone RMSD to the input is descriptive; it is not what "the motif was
retained" means.

`mask_rebuilt_region` is worth understanding before use: one array feeds both AlphaFold2's
template input and the distogram target, so with `terminal_extensions: [0, 0]` the mask
covers the rebuilt window and there is nothing left to rebuild.

Three loss terms exist only on this path: `use_clash_repulsion_loss`,
`use_target_exclusion_loss` and `use_target_anchor_loss`. See
[loss terms](loss-terms.md).

## `binder_redesign`: full redesign

The whole of an existing binder is redesigned against the target, with its fold as the
starting point rather than its sequence.

Requires: `binder_chain`, `positions`.

A `design_mode` outside `binder`, `partial` and `binder_redesign` raises when the target
settings are loaded, rather than falling through to de novo design.

## Choosing between them

| You have | Mode |
|---|---|
| A target, and nothing else | `binder` |
| A binder whose interface you want to keep, rebuilding the rest | `partial` |
| A peptide you want grown into a folded binder | `partial` with `region_lengths` |
| A binder whose fold you want kept and sequence replaced | `binder_redesign` |
