# Partial hallucination settings guide

What a target settings JSON needs for `"design_mode": "partial"`. The full key list is in
[docs/ref/target-settings.md](../docs/ref/target-settings.md).

## The two keys to set

### `binder_chain` (string, required)

The chain ID of the existing binder in `starting_pdb`.

- Example: `"A"`

### `positions` (string, required)

The binder residue ranges held fixed, comma-separated, in the numbering of the input PDB.
Everything outside them is rebuilt, and each fixed segment keeps its exact input sequence.

- Format: `"start1-end1,start2-end2,start3-end3,..."`
- Example: `"1-9,11-20,24-40,46-48,57-81,91-175,186-203"`

A trajectory with no fixed positions is refused. There is no default to fall back on, and
the ranges are residue numbers, not positional indices.

## Loop lengths

The loops are whatever `positions` leaves out, so nothing lists them separately.
`length_adjustments` is what sets how long they come out.

### `length_adjustments` (list, optional)

One entry per variable region: the residues to add or remove there.

- Format: `[delta1, delta2, ...]`
- Example: `[0, 0, 3, 0]` lengthens the third region by three; `-2` would shorten one
- A range string draws a fresh value every trajectory: `["5-10", 0, 0, 0]`
- Omit the key and every loop is rebuilt at the length the input gave it

The variable regions are each gap between consecutive fixed segments, plus the flank
beyond the first or last segment when that side's `terminal_extensions` entry is `0`. Give
the wrong number of entries and the run stops and lists the regions it found, so start
from that list rather than counting by hand.

## Example 1: hold the motif, rebuild the rest

```json
{
    "design_path": "./outputs/my_partial_design/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_complex.pdb",
    "chains": "B",
    "target_hotspot_residues": "56,78,92",
    "number_of_final_designs": 100,
    "design_mode": "partial",
    "binder_chain": "A",
    "positions": "1-9,11-20,24-40,46-48,57-81,91-175,186-203"
}
```

Seven segments stay. The six gaps between them are rebuilt, each at its input length.

## Example 2: lengthen one loop

The same binder, assuming `positions` reaches both ends of the chain so the internal gaps
are the only variable regions. Three segments leave two gaps, so `length_adjustments`
takes two entries.

```json
{
    "design_path": "./outputs/my_partial_design/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_complex.pdb",
    "chains": "B",
    "target_hotspot_residues": "",
    "number_of_final_designs": 100,
    "design_mode": "partial",
    "binder_chain": "A",
    "positions": "1-40,46-81,91-203",
    "length_adjustments": [5, "2-6"]
}
```

The first gap grows by five. The second grows by two to six residues, redrawn per
trajectory, which is how you sample loop lengths rather than fixing one.

## Growing past the ends

`length_adjustments` only resizes regions the input already has. To add residues before the
first fixed segment or after the last, use `terminal_extensions`; see
[terminal_extensions.md](../docs/terminal_extensions.md). Note that an extension replaces
the flank outside the outermost segment rather than adding to it, so the run refuses a
combination that would discard residues.

This mode needs no `lengths`. The binder's length follows from the input chain and the
settings above, and the pipeline works it out before the trajectory starts, names the
trajectory with it, and carries it forward to validation.

## Checking a configuration

Run it and read the first trajectory's output. See
[docs/ref/cli.md](../docs/ref/cli.md) for the arguments.

```bash
python bindcraft_refactored.py --settings settings_target/your_config.json
```

Two lines confirm what was picked up:

- `Using positions from settings: positions='...'`
- `Using length adjustments: [...]`

The second appears only when the key is set. If you expected it and it is absent, the key
did not reach the run.

## Removed keys

`loops` and `order` used to be accepted here. Nothing ever read them, so a file that set
them described a topology the run did not build. Both are now refused with a message
naming what to use instead.
