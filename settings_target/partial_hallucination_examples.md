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
`region_lengths` is what sets how long they come out.

### `region_lengths` (list, optional)

One entry per variable region, N to C: the length that region should have in the binder
that gets built.

- Format: `[length1, length2, ...]`
- Example: `[0, 5, 14, 0]` holds both flanks closed and rebuilds two gaps at 5 and 14
- A range string draws a fresh value every trajectory: `["10-20", 0, 0, 0]`
- `null` leaves a region at the length the input gave it
- Omit the key and every region keeps its input length

These are lengths, not deltas, so nothing has to be worked out against the input. The
variable regions are each gap between consecutive fixed segments, plus one flank at each
end, so N fixed segments always leave N+1 regions. Give the wrong number of entries and
the run stops and lists the regions it found, so start from that list rather than counting
by hand.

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

The same binder with three fixed segments, which leave four variable regions: a flank at
each end and the two gaps between the segments. `positions` reaches both ends of the
chain, so both flanks are held at 0.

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
    "region_lengths": [0, 10, "11-15", 0]
}
```

The first gap is rebuilt at ten residues, up from the five the input gave it. The second
is drawn between eleven and fifteen per trajectory, which is how you sample loop lengths
rather than fixing one.

## Growing past the ends

A flank the input chain does not have is a region of length 0, so the same key grows a new
terminus: name the whole chain in `positions` and give each flank a length. That is how a
peptide becomes a folded binder.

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
- `Using region lengths: [...]`

The second appears only when the key is set. If you expected it and it is absent, the key
did not reach the run.

## Removed keys

`loops` and `order` used to be accepted here. Nothing ever read them, so a file that set
them described a topology the run did not build.

`length_adjustments` and `terminal_extensions` sized the same regions in deltas rather
than lengths. `region_lengths` says everything they said and resizes a flank that holds
residues, which an extension refused to do rather than discard it.

All four are refused with a message naming what to use instead.
