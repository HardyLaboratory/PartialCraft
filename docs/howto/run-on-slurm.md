# Run on a SLURM cluster

`bindcraft.slurm` and `refactored_bindcraft.slurm` are the shipped submission scripts, one
per entry point. Both parse `--settings`, `--filters` and `--advanced` and pass them
through.

Both resolve conda through `conda info --base`. `refactored_bindcraft.slurm` activates
`$BINDCRAFT_ENV`, defaulting to the `BindCraft` environment the installer builds, so
point that at your environment if it lives elsewhere. Partition, QOS and any GPU
constraint are cluster-specific: override them on the `sbatch` command line or edit the
directives in the script.

```bash
sbatch ./refactored_bindcraft.slurm \
    --settings ./settings_target/mytarget.json \
    --filters ./settings_filters/default_filters.json \
    --advanced ./settings_advanced/default_4stage_multimer.json
```

## Ask for the right GPU

The pipeline needs a current-generation card. On a heterogeneous cluster, constrain the
architecture rather than asking for any GPU:

```bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=Ampere
```

A bare `--gres=gpu:1` can land on a card old enough that trajectories run at a fraction of
the expected rate.

## Size the walltime from a measured trajectory

Run ten trajectories first and take the per-trajectory time from the `TrajectoryTime`
column. A campaign's walltime is that number times the trajectories you intend, plus the
one-off compilation at the start of a run.

`enable_compilation_cache` and `compilation_cache_dir` persist JAX's compiled kernels
across runs, which removes most of that one-off cost from every run after the first.

## Preemption

A run pointed at an existing `design_path` skips trajectories it already has, so a
preempted job is safe to requeue as-is. Nothing needs to be cleaned up first.

If your cluster offers a preemptible queue with more capacity than the default one, the
combination works well here: keep tasks short, requeue on the preemption exit codes, and
let the resume logic do the rest.

## Check that a running job is producing designs

A job holding a GPU is not the same as a job making designs. Count rows in
`trajectory_stats.csv` under the real output path, not files matched by a shallow glob,
and check that the count is moving.
