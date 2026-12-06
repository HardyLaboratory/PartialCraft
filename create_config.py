#!/usr/bin/env python3
"""
CLI tool to generate BindCraft configuration files from PDB structures.

This tool automatically extracts residue ranges from PDB files and generates
JSON configuration files for partial hallucination runs.
"""

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path


def parse_pdb_residues(pdb_path: str) -> dict[str, tuple[int, int]]:
    """
    Parse a PDB file to extract the first and last residue numbers for each chain.

    Args:
        pdb_path: Path to the PDB file

    Returns:
        Dictionary mapping chain IDs to (first_residue, last_residue) tuples
    """
    chain_residues = {}

    with open(pdb_path) as f:
        for line in f:
            if line.startswith('ATOM'):
                chain = line[21].strip()
                try:
                    residue_num = int(line[22:26].strip())

                    if chain not in chain_residues:
                        chain_residues[chain] = [residue_num, residue_num]
                    else:
                        chain_residues[chain][0] = min(chain_residues[chain][0], residue_num)
                        chain_residues[chain][1] = max(chain_residues[chain][1], residue_num)
                except (ValueError, IndexError):
                    continue

    return {chain: tuple(res) for chain, res in chain_residues.items()}


def parse_position_spec(spec: str, chain_length: int) -> list[tuple[int, int]]:
    """
    Parse a position specification string like "1-36,71-76" into ranges.

    Args:
        spec: Position specification (e.g., "1-36,71-76" or "all")
        chain_length: Total length of the chain

    Returns:
        List of (start, end) tuples
    """
    if spec.lower() == 'all':
        return [(1, chain_length)]

    ranges = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-')
            ranges.append((int(start), int(end)))
        else:
            num = int(part)
            ranges.append((num, num))

    return ranges


def format_positions(chain: str, ranges: list[tuple[int, int]]) -> str:
    """
    Format position ranges as a chain-prefixed string.

    Args:
        chain: Chain identifier
        ranges: List of (start, end) tuples

    Returns:
        Formatted string like "B1-36,B71-76"
    """
    return ','.join(f"{chain}{start}-{end}" for start, end in ranges)


def calculate_length_adjustments(ranges: list[tuple[int, int]], extensions: list[str]) -> list[str]:
    """
    Calculate length adjustments for loop regions.

    Args:
        ranges: List of (start, end) position tuples
        extensions: List of extension specifications like "1-4" for each gap

    Returns:
        List of extension strings
    """
    if not extensions:
        return []

    # Number of gaps between ranges
    num_gaps = len(ranges) - 1

    if len(extensions) > num_gaps:
        print(
            f"Warning: {len(extensions)} extensions provided but only {num_gaps} gaps "
            "exist. Truncating."
        )
        extensions = extensions[:num_gaps]

    return extensions


def main():
    parser = argparse.ArgumentParser(
        description='Generate BindCraft configuration files from PDB structures',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage - will prompt for details
  python create_config.py inputs/mdm2/p53.pdb

  # Full specification
  python create_config.py inputs/mdm2/p53.pdb \\
    --binder-name p53_redesign \\
    --target-chain A \\
    --binder-chain B \\
    --target-fixed 11-94 \\
    --positions 1-28,54-76 \\
    --lengths 75 76 \\
    --design-mode partial

  # With loop extensions
  python create_config.py inputs/mdxnano/interface.pdb \\
    --positions 7-26,37-54,61-101,110-119 \\
    --loop-extensions "1-4" "1-4" "5-12"
        """
    )

    parser.add_argument('pdb_file', help='Path to input PDB file')
    parser.add_argument(
        "--binder-name", help="Name for the binder (default: PDB filename without extension)"
    )
    parser.add_argument('--target-chain', default='A', help='Target chain ID (default: A)')
    parser.add_argument('--binder-chain', default='B', help='Binder chain ID (default: B)')
    parser.add_argument(
        "--target-fixed", help='Target chain fixed positions (e.g., "11-76" or "all")'
    )
    parser.add_argument(
        "--positions", help='Binder positions to redesign (e.g., "1-36,71-76" or "all")'
    )
    parser.add_argument('--lengths', nargs='+', type=int,
                        help='De novo design length range (e.g., 75 76). Omitted by '
                             'default: the other design modes take the binder length '
                             'from the PDB and ignore this key.')
    parser.add_argument('--design-mode', default='partial', choices=['partial', 'fixed', 'free'],
                        help='Design mode (default: partial)')
    parser.add_argument(
        "--loop-extensions",
        nargs="+",
        help='Length adjustments for loop regions (e.g., "1-4" "1-4" "5-12")',
    )
    parser.add_argument(
        "--num-designs", type=int, default=100, help="Number of final designs (default: 100)"
    )
    parser.add_argument('--output-dir', help='Output directory (auto-generated if not specified)')
    parser.add_argument(
        "--output-file", help="Output JSON file path (auto-generated if not specified)"
    )
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='Interactive mode: prompt for missing parameters')

    args = parser.parse_args()

    # Validate PDB file exists
    if not os.path.exists(args.pdb_file):
        print(f"Error: PDB file not found: {args.pdb_file}")
        sys.exit(1)

    # Parse PDB to get chain residue ranges
    print(f"Parsing PDB file: {args.pdb_file}")
    chain_ranges = parse_pdb_residues(args.pdb_file)

    if not chain_ranges:
        print("Error: No ATOM records found in PDB file")
        sys.exit(1)

    print("\nChain residue ranges:")
    for chain, (first, last) in sorted(chain_ranges.items()):
        print(f"  Chain {chain}: {first}-{last} (length: {last - first + 1})")

    # Validate chains exist
    if args.target_chain not in chain_ranges:
        print(f"Error: Target chain '{args.target_chain}' not found in PDB")
        sys.exit(1)

    if args.binder_chain not in chain_ranges:
        print(f"Error: Binder chain '{args.binder_chain}' not found in PDB")
        sys.exit(1)

    # Get chain lengths
    target_first, target_last = chain_ranges[args.target_chain]
    binder_first, binder_last = chain_ranges[args.binder_chain]
    binder_length = binder_last - binder_first + 1

    # Set defaults and handle interactive mode
    binder_name = args.binder_name or Path(args.pdb_file).stem

    # Handle target fixed positions
    if args.target_fixed:
        if args.target_fixed.lower() == 'all':
            target_fixed = f"{args.target_chain}{target_first}-{target_last}"
        else:
            target_ranges = parse_position_spec(args.target_fixed, target_last - target_first + 1)
            target_fixed = format_positions(args.target_chain, target_ranges)
    elif args.interactive:
        print(f"\nTarget chain {args.target_chain} spans residues {target_first}-{target_last}")
        response = input("Target fixed positions [all or range like 11-76]: ").strip()
        if response.lower() == 'all' or not response:
            target_fixed = f"{args.target_chain}{target_first}-{target_last}"
        else:
            target_ranges = parse_position_spec(response, target_last - target_first + 1)
            target_fixed = format_positions(args.target_chain, target_ranges)
    else:
        target_fixed = f"{args.target_chain}{target_first}-{target_last}"

    # Handle binder positions
    if args.positions:
        if args.positions.lower() == 'all':
            positions = f"{args.binder_chain}{binder_first}-{binder_last}"
            position_ranges = [(binder_first, binder_last)]
        else:
            position_ranges = parse_position_spec(args.positions, binder_length)
            positions = format_positions(args.binder_chain, position_ranges)
    elif args.interactive:
        print(f"\nBinder chain {args.binder_chain} spans residues {binder_first}-{binder_last}")
        response = input("Binder positions to redesign [all or ranges like 1-36,71-76]: ").strip()
        if response.lower() == 'all' or not response:
            positions = f"{args.binder_chain}{binder_first}-{binder_last}"
            position_ranges = [(binder_first, binder_last)]
        else:
            position_ranges = parse_position_spec(response, binder_length)
            positions = format_positions(args.binder_chain, position_ranges)
    else:
        positions = f"{args.binder_chain}{binder_first}-{binder_last}"
        position_ranges = [(binder_first, binder_last)]

    # Only de novo design reads `lengths`, and this generator does not write de novo
    # configs: a partially hallucinated or redesigned binder takes its length from
    # `binder_chain` in the PDB. The default used to be [binder_length - 1,
    # binder_length], which named about half of all trajectories one residue short of the
    # binder they actually held. Written now only when asked for explicitly.
    lengths = args.lengths

    # Convert PDB path to relative path from project root
    pdb_path = Path(args.pdb_file)
    if pdb_path.is_absolute():
        # Leave an absolute path alone when it is not under the working directory.
        with contextlib.suppress(ValueError):
            pdb_path = pdb_path.relative_to(Path.cwd())
    starting_pdb = f"./{pdb_path}"

    # Generate output paths
    if args.output_dir:
        design_path = args.output_dir
    else:
        parent_dir = Path(args.pdb_file).parent.name
        design_path = f"./outputs/{parent_dir}/{binder_name}/{args.design_mode}/"

    output_file = args.output_file or str(Path(args.pdb_file).parent / f"{binder_name}.json")

    # Build configuration
    config = {
        "design_path": design_path,
        "binder_name": binder_name,
        "starting_pdb": starting_pdb,
        "chains": args.target_chain,
        "number_of_final_designs": args.num_designs,
        "design_mode": args.design_mode,
        "binder_chain": args.binder_chain,
        "target_fixed_positions": target_fixed,
        "positions": positions
    }

    if lengths:
        config["lengths"] = lengths

    # Add loop extensions if specified
    if args.loop_extensions:
        length_adjustments = calculate_length_adjustments(position_ranges, args.loop_extensions)
        if length_adjustments:
            config["length_adjustments"] = length_adjustments

    # Write configuration file
    with open(output_file, 'w') as f:
        json.dump(config, f, indent=4)

    print(f"\nConfiguration written to: {output_file}")
    print("\nGenerated configuration:")
    print(json.dumps(config, indent=2))


if __name__ == '__main__':
    main()
