# Partial Hallucination Settings Guide

This guide explains how to configure settings for partial hallucination in BindCraft.

## Required Fields for Partial Hallucination

When using `"design_mode": "partial"`, you need to specify these additional fields:

### `binder_chain` (string, required)
The chain ID of the binder protein that will be modified.
- Example: `"A"` or `"B"`

### `positions` (string, optional)
Defines which residue ranges to keep fixed during design. Ranges are specified as comma-separated values.
- Format: `"start1-end1,start2-end2,start3-end3,..."`
- Example: `"1-9,11-20,24-40,46-48,57-81,91-175,186-203"`
- If not provided, a random selection from predefined position arrays will be used

### `loops` (list of integers, optional)
Specifies the loop lengths between the conserved position segments. The number of elements should be one less than the number of position ranges.
- Format: `[length1, length2, length3, ...]`
- Example: `[1, 2, 1, 1, 2, 1]` (6 loops for 7 position ranges)
- If not provided, loops will be calculated as `[1, 1, 1, ...]` with random additions of 0 or 1

### `order` (list of integers, optional)
Defines the order in which position segments are connected. Usually sequential but can be reordered.
- Format: `[index1, index2, index3, ...]`
- Example: `[0, 1, 2, 3, 4, 5, 6]` (sequential order)
- Alternative: `[0, 2, 1, 3, 4, 5, 6]` (reordered)
- If not provided, sequential order will be used: `[0, 1, 2, ..., n-1]`

## Example Configuration 1: Fully Specified

```json
{
    "design_path": "./outputs/my_partial_design/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_complex.pdb",
    "chains": "B",
    "target_hotspot_residues": "56,78,92",
    "lengths": [180, 200],
    "number_of_final_designs": 100,
    "design_mode": "partial",
    "binder_chain": "A",
    "positions": "1-9,11-20,24-40,46-48,57-81,91-175,186-203",
    "loops": [1, 2, 1, 1, 2, 1],
    "order": [0, 1, 2, 3, 4, 5, 6]
}
```

## Example Configuration 2: Using Defaults

If you omit `positions`, `loops`, and/or `order`, the algorithm will use default values:

```json
{
    "design_path": "./outputs/my_partial_design/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_complex.pdb",
    "chains": "B",
    "target_hotspot_residues": "",
    "lengths": [180, 200],
    "number_of_final_designs": 100,
    "design_mode": "partial",
    "binder_chain": "A"
}
```

In this case:
- `positions` will be randomly selected from predefined arrays
- `loops` will be calculated as `[1±(0 or 1), 1±(0 or 1), ...]`
- `order` will be sequential: `[0, 1, 2, 3, ...]`

## Example Configuration 3: Custom Positions Only

You can specify positions but let the algorithm calculate loops and order:

```json
{
    "design_path": "./outputs/my_partial_design/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_complex.pdb",
    "chains": "B",
    "target_hotspot_residues": "",
    "lengths": [180, 200],
    "number_of_final_designs": 100,
    "design_mode": "partial",
    "binder_chain": "A",
    "positions": "1-40,46-81,91-203"
}
```

This will:
- Use the specified positions: 3 segments
- Calculate loops: `[1 or 2, 1 or 2]` (2 loops between 3 segments)
- Use sequential order: `[0, 1, 2]`

## Example Configuration 4: Reordered Segments

You can reorder how segments are connected:

```json
{
    "design_path": "./outputs/my_partial_design/",
    "binder_name": "my_binder",
    "starting_pdb": "./inputs/my_complex.pdb",
    "chains": "B",
    "target_hotspot_residues": "",
    "lengths": [180, 200],
    "number_of_final_designs": 100,
    "design_mode": "partial",
    "binder_chain": "A",
    "positions": "1-20,24-48,57-203",
    "loops": [5, 3],
    "order": [0, 2, 1]
}
```

This connects: segment 0 → segment 2 → segment 1

## Important Notes

1. **Position ranges**: Must match the actual residue numbers in your PDB structure
2. **Loop counts**: The number of loops must equal `(number of position ranges - 1)`
3. **Order indices**: Must be a permutation of `[0, 1, 2, ..., n-1]` where `n` is the number of position ranges
4. **Compatibility**: The `loops` and `order` lists must have compatible lengths with the `positions` string

## Testing Your Configuration

To test your configuration, run BindCraft with your settings file:

```bash
python main.py --settings settings_target/your_config.json --advanced settings_advanced/your_advanced.json --filters settings_filters/your_filters.json
```

Monitor the output for messages like:
- `Using positions from settings: positions='...'`
- `Using loops from settings: loops=[...]`
- `Using order from settings: order=[...]`

Or if using defaults:
- `Using random positions: positions='...'`
- `Using calculated loops: loops=[...]`
- `Using calculated order: order=[...]`
