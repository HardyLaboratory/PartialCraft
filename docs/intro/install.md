# Installation

## What the installer does

`install_bindcraft.sh` builds a conda environment named `BindCraft` and puts three things
in it:

- Python 3.10 with JAX, PyRosetta, BioPython, pdbfixer and the rest of the runtime.
- ColabDesign, installed from `github.com/sokrypton/ColabDesign` with `--no-deps`, pinned
  to the commit `src/custom_design/colabdesign` was forked from. The pin is a git
  reference rather than a release because PyPI carries a single ColabDesign release,
  1.1.1, which predates that fork base by two and a half years.
- The AlphaFold2 parameters, downloaded into `params/` in the checkout, about 5.3 GB.

It also marks `functions/dssp` and `functions/DAlphaBall.gcc` executable. Those two are
binaries the scoring stage runs.

## Install

```bash
git clone https://github.com/ben-silke/mod-bindcraft [install_folder]
cd [install_folder]
bash install_bindcraft.sh --cuda '12.4' --pkg_manager 'conda'
```

`--cuda` is the CUDA version your driver supports. Left blank, conda picks one, and it
picks wrong often enough to be worth passing. `--pkg_manager` takes `conda` or `mamba`;
mamba resolves this environment considerably faster.

> [!NOTE]
> The installer pulls PyRosetta from `conda.graylab.jhu.edu`. PyRosetta is free for
> academic use under a licence you agree to at download, and is not free for commercial
> use. Without it the pipeline runs its GPU stages and then fails at scoring.

## Check the install

```bash
conda activate BindCraft
python -c "import jax; print(jax.devices())"
```

A GPU device in that list means JAX found the card. A CPU-only list means the CUDA build
did not match the driver, and every trajectory would run on CPU, which is not viable.

## Run the example

```bash
python -u ./bindcraft_refactored.py \
    --settings ./settings_target/PDL1.json \
    --filters ./settings_filters/default_filters.json \
    --advanced ./settings_advanced/default_4stage_multimer.json
```

`settings_target/PDL1.json` has Colab paths in `design_path` and `starting_pdb`. Edit both
to point at a directory you can write to and at `example/PDL1.pdb` in the checkout.
[Tutorial part 1](tutorial01.md) does this step by step.

## Running in a container

The pipeline also runs from the `bindcraft-partial.sif` Apptainer image used by
[ProteinDJ](https://github.com/PapenfussLab/proteindj), which carries the same environment
including PyRosetta. The checkout is bind-mounted over `/opt/BindCraft`, so the code that
runs is the code in your working tree:

```bash
apptainer exec --nv \
    --bind /path/to/mod-bindcraft:/opt/BindCraft \
    bindcraft-partial.sif \
    /opt/conda/envs/BindCraft/bin/python /opt/BindCraft/bindcraft_refactored.py --settings ...
```

Every run prints a provenance block naming the engine root, its git HEAD, whether the tree
is dirty, and which file provides each function that shapes a design. Read it to confirm
the mount took effect.

## The test suite

```bash
python -m pytest tests/
```

Three suites need PyRosetta and skip themselves without it, so a plain interpreter runs a
subset. Continuous integration runs exactly the same command on a hosted runner; see
`.github/workflows/tests.yml`.
