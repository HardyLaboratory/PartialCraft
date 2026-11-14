#!/usr/bin/env python3
"""Measure the across-trajectory standard deviation each nudge term is divided by.

The three steering terms in ``src/design`` -- ``sap``, ``off_epitope`` and
``buried_unsat`` -- each divide their output by a constant so that one weight
means the same thing across them. This script is where those constants come
from, so a future run can reproduce or revise them instead of trusting a
number in a docstring.

The quantity
------------
The **across-trajectory standard deviation**: the term's value at the final
hallucination iteration, one value per trajectory, standard deviation over
trajectories. It is read from ColabDesign's per-iteration loss log, which the
nudge harness writes as ``<task>/losslog/<design>.loss.json``.

It is not the pool standard deviation of the term's reference metric. The
reference metrics are heavy-atom counts on delivered full-atom structures; the
terms are soft statistics on a hallucinated backbone with a sequence
distribution. Substituting one for the other puts the weights back on the wrong
scale.

A trajectory whose term is already normalised reports a standard deviation near
1, which is how a run confirms the constant in the settings is still the right
one.

Run
---
    python tools/measure_term_scale.py \\
        --logdir $SCRATCH/pilot/runs \\
        --term off_epitope --term buried_unsat
"""

import argparse
import glob
import json
import os
import statistics


def final_values(logdir, term):
    """One value per trajectory: ``term`` at the trajectory's last iteration."""
    values = []
    pattern = os.path.join(logdir, "**", "*.loss.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path) as handle:
            data = json.load(handle)
        series = [row[term] for row in data.get("iterations", [])
                  if row.get(term) is not None]
        if series:
            values.append((data.get("design", os.path.basename(path)), series[-1]))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", required=True,
                        help="directory searched recursively for *.loss.json")
    parser.add_argument("--term", action="append", required=True,
                        help="loss key; repeatable")
    parser.add_argument("--out", default=None, help="write the table as CSV")
    args = parser.parse_args()

    rows = []
    for term in args.term:
        values = final_values(args.logdir, term)
        if len(values) < 2:
            print(f"{term}: {len(values)} trajectories, need at least 2")
            continue
        xs = [v for _name, v in values]
        rows.append({
            "term": term,
            "n_trajectories": len(xs),
            "mean": statistics.mean(xs),
            "across_trajectory_sd": statistics.stdev(xs),
        })

    header = "term,n_trajectories,mean,across_trajectory_sd"
    lines = [header] + [
        f"{r['term']},{r['n_trajectories']},{r['mean']:.6g},"
        f"{r['across_trajectory_sd']:.6g}" for r in rows]
    print("\n".join(lines))
    if args.out:
        with open(args.out, "w") as handle:
            handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
