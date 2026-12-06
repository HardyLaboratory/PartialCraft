# Target settings

The JSON passed with `--settings`. Fields are the attributes of `TargetSettings` in
`src/config/settings.py`.

## Always required

`design_path`
: Directory the run writes to. Created if absent. A run pointed at an existing one
  resumes.

`starting_pdb`
: The target structure, and for the two non-de-novo modes the existing binder as well.

`chains`
: Which chains of `starting_pdb` are the target. Everything else is ignored.

## Usually set

`binder_name` (default `""`)
: Prefix on every design's name. A trajectory is named
  `{binder_name}_l{length}_s{seed}`.

`target_hotspot_residues` (default `""`)
: Which target residues to bind. `"1,2-10"`, chain-prefixed `"A1-10,B1-20"`, a bare chain
  letter `"A"` for a whole chain, or `null` to let AlphaFold2 choose. Set it explicitly:
  an omitted key is not the same as `null` in every caller.

`lengths` (default `[]`)
: `[min, max]`. A binder length is drawn from this range per trajectory. De novo design
  only, where it is required. The other two modes rebuild an existing chain, so their
  length comes from `binder_chain` in the starting PDB and from `length_adjustments` and
  `terminal_extensions`; set this key there and the run says it is ignoring it.

`number_of_final_designs` (default `100`)
: The run stops when this many designs have passed every filter.

## Design mode

`design_mode` (default `"binder"`)
: `"binder"` for de novo, `"partial"` for partial hallucination, `"binder_redesign"` for
  full redesign. Any other value raises when the settings are loaded. See
  [design modes](../topics/design-modes.md).

## Partial hallucination and redesign

`binder_chain` (default `""`)
: The chain in `starting_pdb` that is the existing binder.

`positions` (default `null`)
: Comma-separated residue ranges of the binder held fixed, in the input PDB's numbering.
  These segments keep their exact input sequence.

`target_fixed_positions` (default `null`)
: Target positions held fixed.

`length_adjustments` (default `null`)
: How the loops are sized. One entry per variable region, giving residues to add or
  remove: `[0, 0, 3, 0]` lengthens the third region by three. Entries may be range
  strings such as `"5-10"` or `"-2-3"`, drawn per trajectory.

  The variable regions are the stretches `positions` leaves out: each gap between
  consecutive fixed segments, plus the flank beyond the first or last segment when that
  side's `terminal_extensions` entry is `0`. Pass the wrong number of entries and the
  error lists the regions it found, so start from that list.

`terminal_extensions` (default `null`)
: `[N_terminal, C_terminal]` residues added beyond the first and last fixed segment.
  Entries may be range strings. See [terminal extensions](../terminal_extensions.md).

`mask_rebuilt_region` (default `false`)
: Drop the input coordinates over the designable binder positions, so the rebuild is not
  templated on what was there. One array feeds both AlphaFold2's template input and the
  distogram target, so with `terminal_extensions: [0, 0]` the mask covers the whole
  rebuilt window.

## Target cropping

`target_crop_pos` (default `null`)
: Target residues to keep in the model, e.g. `"A25-109"`.

`target_crop_radius` (default `null`)
: Or: keep target residues within this many angstroms of the binder.

Cropping removes residues from the AlphaFold2 input, not from the file. Pair it with
`use_target_exclusion_loss` and `use_target_anchor_loss`; see
[loss terms](../topics/loss-terms.md).

## Anti-hotspots

`anti_hotspot_residues`
: Target residues the binder should not bind, in the same syntax as
  `target_hotspot_residues`. On its own it only records occupancy; the strategy and the
  weight are advanced settings. See [steer a binder off a patch](../howto/anti-hotspots.md).

## Example

```json
{
    "design_path": "/scratch/me/mytarget/",
    "binder_name": "mytarget",
    "starting_pdb": "./inputs/mytarget.pdb",
    "chains": "A",
    "target_hotspot_residues": "56,78,92",
    "lengths": [65, 150],
    "number_of_final_designs": 100
}
```
