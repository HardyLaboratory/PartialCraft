# Command line

Two entry points, taking the same three arguments.

## `bindcraft_refactored.py`

The entry point everything in this fork is on.

```
python bindcraft_refactored.py --settings <path> [--filters <path>] [--advanced <path>]
```

`--settings`, `-s`
: Path to the target settings JSON. Required. [Reference](target-settings.md).

`--filters`, `-f`
: Path to the filters JSON. Defaults to `./settings_filters/default_filters.json`.
  [Reference](filters.md).

`--advanced`, `-a`
: Path to the advanced settings JSON. Defaults to
  `./settings_advanced/default_4stage_multimer.json`. [Reference](advanced-settings.md).

`--no-pyrosetta`
: Runs without PyRosetta: OpenMM relaxation and Biopython/FreeSASA interface scoring.
  Overrides `use_pyrosetta` in the advanced settings. Eight interface columns become
  placeholder constants, so runs from the two modes are not poolable.
  [Reference](advanced-settings.md).

`--version`
: Prints the version and exits.

Run it with `python -u` so the per-trajectory output is not buffered.

## `bindcraft.py`

BindCraft's original script, driven by `functions/` rather than `src/`. It takes the same
three arguments, and `--no-pyrosetta`. None of the design modes, loss terms or monitoring
columns this fork adds are available on it.

## SLURM

`bindcraft.slurm` and `refactored_bindcraft.slurm` parse the same three long options and
pass them through. See [run on a SLURM cluster](../howto/run-on-slurm.md).

## What a run prints first

Three lines come from the module header first: the Python interpreter in use, the
`XLA_FLAGS` value moved to `TF_XLA_FLAGS`, and the resulting `TF_XLA_FLAGS`. Then the
version banner, then a provenance block naming:

- the engine root, its git HEAD, and whether the working tree is dirty;
- the AlphaFold2 model class and its method resolution order;
- for each of the twelve functions that shape a design, whether it comes from this
  repository's partial copy of ColabDesign or from the installed package, with file and
  line.

`src/custom_design/colabdesign` holds only the files this repository patches and inherits
the rest through the model class's MRO, so this block is the only place the split is
visible. Reading it is how you confirm that a bind-mounted checkout took effect.
