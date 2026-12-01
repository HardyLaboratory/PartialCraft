# Tutorial part 2: Read what the run produced

The run from [part 1](tutorial01.md) wrote everything under `design_path`. This part is
about finding the designs worth ordering and about why the rest were rejected.

## The directories

```
design_path/
├── Accepted/          designs that passed every filter
│   ├── Ranked/        the same designs, renamed by rank
│   ├── Animation/     the trajectory as an HTML animation
│   ├── Plots/         loss curves
│   └── Pickle/        the AF2 prediction objects
├── Trajectory/        every completed trajectory, before ProteinMPNN
│   ├── Relaxed/       after PyRosetta relaxation
│   ├── Clashing/      trajectories rejected for clashes
│   ├── LowConfidence/ trajectories rejected on AF2 confidence
│   ├── Plots/  Animation/  Pickle/
├── MPNN/              every designed sequence that was predicted
│   ├── Binder/        the binder alone
│   ├── Sequences/     FASTA
│   └── Relaxed/
└── Rejected/          designs that failed a filter
```

A structure written to `Accepted/` is also in `MPNN/` and in `Trajectory/`. The same
design exists under several paths, so counting files is not counting designs. Count rows
in the CSVs instead.

## The three CSVs

`trajectory_stats.csv`
: One row per completed trajectory, before any sequence design. This is where the
  monitoring-only loss terms are recorded, and it is the only place a term registered at
  weight 0 keeps its value.

`mpnn_design_stats.csv`
: One row per designed sequence that was predicted and scored. Most columns appear six
  times: `Average_X` and `1_X` to `5_X`, one per AlphaFold2 model.

`final_design_stats.csv`
: The accepted designs, with a `Rank` column. This is the shortlist.

[Output columns](../ref/output-columns.md) lists every column.

## Which designs to order

Rank is computed from the filters file and is a starting point, not an answer. Two things
are worth knowing before trusting it:

- **i-pTM predicts binding as a yes/no, not affinity.** The BindCraft authors are explicit
  about this. Ranking by i-pTM orders designs by confidence that they bind at all.
- **Rosetta interface energy is not repeatable here.** Measured across repeated scoring of
  the same design, `dG` has an intraclass correlation of 0.033. A gap of a few kcal/mol
  between two designs is inside the noise of the instrument. Shape complementarity is
  bit-identical on a fixed pose but has an ICC of 0.398 once FastRelax runs.

The published acceptance criterion for a binder is interface pAE below 10, not a high
overall pLDDT. `settings_filters/default_filters.json` encodes BindCraft's own thresholds,
which are stricter than that in places.

## Why trajectories were rejected

The run prints the failing filters per design, and `FilterEngine` keeps a running tally
that is printed at the end. Two common patterns:

- Everything fails on `Average_i_pAE`. The binder is not docking. Check that
  `target_hotspot_residues` names a real patch, and that the target is trimmed to it.
- Everything fails on clashes. The trajectory is being scored against a target volume it
  is sitting inside. For partial hallucination, `use_clash_repulsion_loss` gives the
  optimiser a gradient out of that volume rather than only rejecting it afterwards.

## Next

[Part 3](tutorial03.md) starts a design from an existing binder rather than from nothing.
