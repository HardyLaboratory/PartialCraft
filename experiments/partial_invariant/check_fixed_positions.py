#!/usr/bin/env python3
"""Partial-hallucination invariant check: fixed positions must NOT be redesigned.

Given the input binder structure and the fixed-position spec used for a partial run,
verify that the output design keeps the *input* amino-acid identity at every fixed
position. The variable, hallucinated positions are expected to change.

Usage:
    python check_fixed_positions.py <input_pdb> <binder_chain> <fixed_pos_spec> \
        <output_pdb> [out_binder_chain]

  <fixed_pos_spec>   comma-separated residue ranges in input binder numbering, e.g.
                     "27-88" or "1-10,40-60".
  [out_binder_chain] optional; if omitted, the output binder chain is auto-detected as
                     the chain whose residue count matches the input binder.

Exit code 0 if the invariant holds (100% identity at fixed positions), 1 otherwise.
"""
import sys

THREE_TO_ONE = {
    'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H','ILE':'I','LYS':'K','LEU':'L',
    'MET':'M','ASN':'N','PRO':'P','GLN':'Q','ARG':'R','SER':'S','THR':'T','VAL':'V','TRP':'W','TYR':'Y'}


def read_chain_seqs(pdb):
    """Return {chain: {resnum: aa1}} from CA records."""
    out = {}
    with open(pdb) as handle:
        lines = handle.readlines()
    for line in lines:
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            ch = line[21]
            resnum = int(line[22:26])
            out.setdefault(ch, {})[resnum] = THREE_TO_ONE.get(line[17:20].strip(), "X")
    return out


def parse_spec(spec):
    pos = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            pos.update(range(int(a), int(b) + 1))
        else:
            pos.add(int(part))
    return sorted(pos)


def main():
    input_pdb, binder_chain, spec, output_pdb = sys.argv[1:5]
    out_chain = sys.argv[5] if len(sys.argv) > 5 else None

    inp = read_chain_seqs(input_pdb)
    out = read_chain_seqs(output_pdb)
    if binder_chain not in inp:
        print(f"ERROR: binder chain {binder_chain} not in input {list(inp)}")
        sys.exit(2)
    in_binder = inp[binder_chain]
    in_len = len(in_binder)

    # auto-detect output binder chain by matching residue count
    if out_chain is None:
        cands = [c for c, d in out.items() if len(d) == in_len]
        if not cands:
            # fall back to the chain whose residue-number set best overlaps the input binder
            cands = sorted(out, key=lambda c: -len(set(out[c]) & set(in_binder)))
        out_chain = cands[0]
    out_binder = out[out_chain]
    print(
        f"input binder chain {binder_chain} ({in_len} res); "
        f"output binder chain {out_chain} ({len(out_binder)} res)"
    )

    fixed = parse_spec(spec)
    fixed = [r for r in fixed if r in in_binder]            # only positions present in input
    variable = [r for r in sorted(in_binder) if r not in set(fixed)]

    # --- invariant: fixed positions unchanged ---
    mism = [
        (r, in_binder[r], out_binder.get(r)) for r in fixed if out_binder.get(r) != in_binder[r]
    ]
    n_fixed = len(fixed)
    fixed_ident = (n_fixed - len(mism)) / n_fixed if n_fixed else float("nan")

    # --- context: how much the variable region changed (expected to differ) ---
    var_changed = [r for r in variable if out_binder.get(r) != in_binder.get(r)]
    var_ident = (len(variable) - len(var_changed)) / len(variable) if variable else float("nan")

    in_fixed_seq  = "".join(in_binder[r] for r in fixed)
    out_fixed_seq = "".join(out_binder.get(r, "-") for r in fixed)

    print(f"\nfixed positions ({n_fixed}): {spec}")
    print(f"  input  fixed seq: {in_fixed_seq}")
    print(f"  output fixed seq: {out_fixed_seq}")
    print(f"  FIXED-region identity:    {fixed_ident*100:.1f}%  ({n_fixed-len(mism)}/{n_fixed})")
    print(
        f"  variable-region identity: {var_ident * 100:.1f}%  "
        f"({len(variable) - len(var_changed)}/{len(variable)})  (expected < 100%)"
    )

    if mism:
        print(f"\n  INVARIANT VIOLATED — {len(mism)} fixed position(s) were redesigned:")
        for r, a, b in mism[:30]:
            print(f"    residue {r}: input {a} -> output {b}")
    print()

    if n_fixed and not mism:
        print("RESULT: PASS — all fixed positions retained their input identity (invariant holds).")
        sys.exit(0)
    else:
        print("RESULT: FAIL — fixed positions were redesigned (invariant violated).")
        sys.exit(1)


if __name__ == "__main__":
    main()
