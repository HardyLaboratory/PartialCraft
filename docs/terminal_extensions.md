# Terminal Extensions Feature

!!! note "Superseded by `region_lengths`"

    `region_lengths` states the length of every variable region, so it covers what this
    page describes and the lengths of the regions between segments too, without deltas
    and without the counting rule below. A terminal extension is just a region whose
    input length is 0. `terminal_extensions` still works, but it cannot be combined
    with `region_lengths`. See [target settings](ref/target-settings.md) and
    [run partial hallucination](howto/partial-hallucination.md).

## Overview

The `terminal_extensions` feature allows you to add new residues to the N-terminus and C-terminus of your binder during partial design, even when those residues don't exist in the starting PDB structure.

## When to Use

Use `terminal_extensions` when you want to:
- **Grow your binder** by adding new residues at the N-terminus and/or C-terminus
- **Design a larger backbone** around a core sequence
- **Add flexible linkers** at the termini

This is different from `length_adjustments`, which only modifies the length of **existing** variable regions.

## Configuration

### Basic Usage

Add the `terminal_extensions` parameter to your config JSON:

```json
{
    "design_mode": "partial",
    "binder_chain": "B",
    "positions": "B10-30,B50-70",
    "terminal_extensions": [5, 8]
}
```

This will:
- Add **5 new residues** at the N-terminus (before position B10)
- Add **8 new residues** at the C-terminus (after position B70)

### Using Ranges for Variability

You can specify ranges to randomize the extension length for each design:

```json
{
    "terminal_extensions": ["5-10", "8-12"]
}
```

This will:
- Add **5-10 residues** (randomly chosen) at the N-terminus
- Add **8-12 residues** (randomly chosen) at the C-terminus

### Syntax Options

Each terminal extension value can be:
- **Integer**: Fixed number of residues (e.g., `5`)
- **String range**: Random value from range (e.g., `"5-10"`)
- **Negative ranges**: Can use negative numbers (e.g., `"-2-5"` means -2 to 5)

### Format

```json
"terminal_extensions": [N-terminal, C-terminal]
```

- Must be a list with exactly 2 values
- Both values must be non-negative (0 or positive)
- Use `0` if you don't want to extend one terminus

## Combining with length_adjustments

You can use both `terminal_extensions` and `length_adjustments` together:

```json
{
    "positions": "B10-30,B50-70",
    "length_adjustments": ["0-3"],
    "terminal_extensions": ["5-10", "8-12"]
}
```

In this case:
- `terminal_extensions` controls the N and C termini
- `length_adjustments` controls the **internal gap** between B30 and B50
- One `length_adjustments` value per region it still has to size: every internal gap,
  plus either end flank that holds residues and whose `terminal_extensions` entry is
  `0`. In the example above both extensions are non-zero, so only the internal gap is
  left and one value is right. Move the motif off a terminus, or set that side's
  extension to `0`, and that flank needs a value too. `region_lengths` drops this rule
  by asking for every region, always.

## Complete Example

### Without Terminal Extensions (Original)
```json
{
    "design_path": "./outputs/my_design/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_binder.pdb",
    "chains": "A",
    "number_of_final_designs": 100,
    "lengths": [60, 80],
    "design_mode": "partial",
    "binder_chain": "B",
    "positions": "B10-30,B50-70"
}
```

This designs a binder with:
- Fixed positions: B10-30 and B50-70
- Variable gap: B31-49
- Total length: ~70 residues

### With Terminal Extensions (New)
```json
{
    "design_path": "./outputs/my_design_extended/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_binder.pdb",
    "chains": "A",
    "number_of_final_designs": 100,
    "lengths": [80, 100],
    "design_mode": "partial",
    "binder_chain": "B",
    "positions": "B10-30,B50-70",
    "terminal_extensions": ["5-10", "8-12"]
}
```

This designs a binder with:
- N-terminal extension: 5-10 new residues
- Fixed positions: B10-30 and B50-70 (from original PDB)
- Variable gap: B31-49
- C-terminal extension: 8-12 new residues
- Total length: ~88-102 residues

## Implementation Notes

### Sequence Numbering

When terminal extensions are added:
- The **original PDB residue numbers are preserved** for fixed positions
- New residues are added **outside** the original structure
- Internal positions are shifted accordingly in the new design

### What Gets Designed

- **Terminal extension residues**: Fully designed (no template constraints)
- **Fixed positions** (specified in `positions`): Keep their structure from the PDB
- **Internal gaps**: Designed with optional length adjustments

### Output

The designed structures will have:
- New residues at the termini (not present in input PDB)
- Preserved core structure from your specified fixed positions
- Variable-length internal loops (if using `length_adjustments`)

## See Also

- `length_adjustments`: For adjusting lengths of existing variable regions
- `positions`: For specifying which residues to keep fixed
- `partial_hallucination_examples.md`: General partial design documentation
