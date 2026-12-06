# Tutorial part 3: Keep part of an existing binder

De novo design starts from a random sequence. Partial hallucination starts from a binder
you already have and rebuilds only the parts you name, holding the rest at their input
coordinates. Use it to graft a known motif onto a new scaffold, to rebuild loops around a
fixed core, or to extend a peptide into a folded binder.

This part assumes a PDB holding both the target and an existing binder.

## The settings

```json
{
    "design_path": "partial_design_results",
    "binder_name": "graft",
    "starting_pdb": "./inputs/complex.pdb",
    "chains": "B",
    "target_hotspot_residues": "56,78,92",
    "number_of_final_designs": 100,

    "design_mode": "partial",
    "binder_chain": "A",
    "positions": "1-9,11-20,24-40,46-48,57-81,91-175,186-203"
}
```

`chains` is the target. `binder_chain` is the existing binder in the same file. One key
does the rest of the work:

`positions`
: The residue ranges of the binder held fixed, comma-separated. Everything outside them is
  rebuilt. **These are the segments that survive into the design**, so a motif you intend
  to keep must be listed here exactly.

Everything `positions` leaves out is a loop: in the example, the six gaps between the
seven fixed segments. Say nothing more and each is rebuilt at the length the input gave
it.

## Loop lengths, and growing the binder

Omit any of the three and a default is used, so name them explicitly for anything you
intend to reproduce.

## Growing the binder

`positions` cannot add residues that the input does not have. `region_lengths` does:

`region_lengths`
: How long each variable region should be, N to C, one entry per region. `positions`
  leaves one region between each consecutive pair of fixed segments and one at each
  end, so the seven segments above leave eight regions. A `"10-20"` string draws a new
  value per trajectory, and `null` keeps a region at its input length.

These are lengths, not deltas, so nothing has to be worked out against the input. A
region the input does not have is one of length 0, which is what grows a peptide into
a folded binder: name the whole peptide in `positions` and give both flanks a length.

Two older keys say the same things in deltas and cannot be combined with
`region_lengths`: `length_adjustments` adjusts each region by so many residues, and
`terminal_extensions` replaces the flank outside the first and last segment. See
[terminal extensions](../terminal_extensions.md).

The binder the trajectory builds is therefore a different length from the chain it started
from. The pipeline works that length out before the trajectory starts, names the
trajectory with it, and carries it forward to the validation model. There is no length to
set: `lengths` belongs to de novo design and this mode ignores it.

## Cropping the target

A large target costs GPU memory and time even when the interface is a small patch of it.
Two keys remove the distal part of the target from the model:

`target_crop_pos`
: The target residues to keep, e.g. `"A25-109"`.

`target_crop_radius`
: Or: keep every target residue within this many angstroms of the binder.

Cropping changes the problem the optimiser sees, so two advanced settings put back what
the crop deleted, both off by default:

- `use_target_exclusion_loss` keeps the binder out of the volume the removed residues
  occupy. Without it the binder may occupy that volume and the interface only turns out
  not to exist when the full target is merged back.
- `use_target_anchor_loss` restrains distances from the fixed binder residues to the
  removed target residues to their values in the input complex, which is what holds the
  binder's pose in the full-target frame.

## Traps

Four setups complete successfully and produce nothing usable:

- A merge that fuses the target and binder into one chain. Check the chain IDs in the
  input.
- A binder present without its partner, so there is no interface to design against.
- A scorer that cannot predict the native complex. Predict the input complex first and
  confirm the score is sane before trusting a score on a design.
- Residue numbers treated as positional indices. `positions` is in the numbering of the
  input PDB.

[Run partial hallucination](../howto/partial-hallucination.md) is the checklist form of
this.

## Next

[Part 4](tutorial04.md) adds a loss term that states a property beyond binding.
