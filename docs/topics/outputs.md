# What a run writes

Everything goes under `design_path`, which is created if it does not exist.

## Directories

| Path | Contents |
|---|---|
| `Accepted/` | Designs that passed every filter. |
| `Accepted/Ranked/` | The same designs, renamed by rank. |
| `Accepted/Animation/`, `Accepted/Plots/`, `Accepted/Pickle/` | Trajectory animation, loss curves, and the AlphaFold2 prediction objects. |
| `Trajectory/` | Every completed trajectory, before ProteinMPNN. |
| `Trajectory/Relaxed/` | After PyRosetta relaxation. |
| `Trajectory/Clashing/` | Trajectories rejected for clashes. |
| `Trajectory/LowConfidence/` | Trajectories rejected on AlphaFold2 confidence. |
| `MPNN/` | Every designed sequence that was predicted. |
| `MPNN/Binder/` | The binder predicted alone. |
| `MPNN/Sequences/` | FASTA. |
| `Rejected/` | Designs that failed a filter. |

> [!NOTE]
> One design exists under several of these paths. Counting PDB files is not counting
> designs; count rows in the CSVs.

## The CSVs

`trajectory_stats.csv`
: One row per completed trajectory. This is where the monitoring-only loss terms are
  recorded, and it is the only place a term registered at weight 0 keeps its value: the
  design loop's own log line drops any key whose weight is falsy.

`mpnn_design_stats.csv`
: One row per designed sequence that was predicted and scored. Most columns appear six
  times, `Average_` plus `1_` to `5_`.

`final_design_stats.csv`
: The accepted designs, with a `Rank` column first.

`failure_csv.csv`
: The tally of which filters rejected how many designs.

Each row carries the three settings files it was produced under, in the `TargetSettings`,
`Filters` and `AdvancedSettings` columns, so a row is self-describing.

## Reproducing a row

A trajectory's name is `{binder_name}_l{length}_s{seed}`, and `Length` and `Seed` are
columns. Re-running with the same three settings files and that seed reproduces it.

## Resuming

A run pointed at an existing `design_path` skips any trajectory whose name already exists
and continues from the CSVs. This is what makes a preempted job safe to restart.
