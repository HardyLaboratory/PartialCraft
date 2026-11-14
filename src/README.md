# BindCraft Refactored — `src/`

A class-based reimplementation of the BindCraft binder-design pipeline. The
original monolithic script is decomposed into focused, dependency-injected
components grouped by responsibility (config, design, analysis, scoring, utils),
which makes the pipeline easier to test, extend, and reuse.

## Layout

```
src/
├── __init__.py            # Package exports
├── config/                # Configuration & path management
│   ├── settings.py        # Settings dataclasses + SettingsManager
│   └── paths.py           # DesignPaths
├── design/                # Design & optimization
│   ├── binder_designer.py     # BinderDesigner (top-level orchestrator)
│   ├── trajectory_generator.py# TrajectoryGenerator (AF2 hallucination)
│   ├── mpnn_optimizer.py      # MPNNOptimizer (sequence design)
│   ├── prediction.py          # PredictionEngine (AF2 prediction)
│   └── loss_functions.py      # Custom ColabDesign loss/metric functions
├── analysis/              # Structure & sequence analysis
│   ├── structure_analyzer.py  # StructureAnalyzer
│   └── sequence_analyzer.py   # SequenceAnalyzer
├── scoring/               # Scoring & filtering
│   ├── rosetta_scorer.py      # RosettaScorer
│   └── filters.py             # FilterEngine
├── utils/                 # Shared utilities
│   ├── dataframe_manager.py   # DataFrameManager
│   ├── file_manager.py        # FileManager
│   └── validators.py          # SystemValidator
├── ipsae.py               # Stand-alone ipSAE interface scoring
└── custom_design/         # Vendored ColabDesign / AlphaFold (third-party)
```

> `custom_design/` is a vendored copy of ColabDesign (with a customized AF2
> model factory for partial/redesign modes) and is **not** part of this
> package's public API — see upstream ColabDesign for its documentation.

## Public API

### `config`

| Class | Purpose |
|-------|---------|
| `SettingsManager` | Loads and holds all settings; entry point via `from_json_files(settings, filters, advanced)`. |
| `TargetSettings` | Target protein / design parameters (paths, chains, lengths, design mode). |
| `AdvancedSettings` | Advanced design-algorithm and runtime settings. |
| `FilterSettings` | Filter thresholds for design acceptance (`get_filter(key)`). |
| `TrajectorySettings` | Per-trajectory parameters for a single design run. |
| `PartialDesignSettings` | Marks which regions of an existing binder to redesign (partial mode). |
| `DesignPaths` | Manages the output directory structure (`accepted`, `trajectory`, `mpnn`, `rejected`, …). |

### `design`

| Class / function | Purpose |
|------------------|---------|
| `BinderDesigner` | Top-level orchestrator; `run()` drives the full design loop. |
| `TrajectoryGenerator` | Generates binder trajectories via AF2 hallucination. Modes: `generate_trajectory` (de novo), `generate_partial_hallucination_trajectory` (partial), `generate_binder_redesign_trajectory` (full redesign). |
| `MPNNOptimizer` | Designs/filters binder sequences with ProteinMPNN. |
| `PredictionEngine` | Runs AF2 predictions for binder complexes and monomers. |
| `loss_functions` (module) | Custom ColabDesign losses/metrics: `add_rg_loss`, `add_i_ptm_loss`, `add_helix_loss`, `add_termini_distance_loss`, `add_actifptm_metric`, plus helpers (`get_actifptm`, `compute_ipsae`, `calc_d0`, `ptm_func`). |

### `analysis`

| Class | Purpose |
|-------|---------|
| `StructureAnalyzer` | Structure metrics: clash score, hotspot contacts, secondary-structure %, target RMSD. |
| `SequenceAnalyzer` | Sequence validation and composition checks. |

### `scoring`

| Class | Purpose |
|-------|---------|
| `RosettaScorer` | PyRosetta interface scoring, relaxation, alignment, RMSD. |
| `FilterEngine` | Applies filter thresholds, tracks failures, ranks designs. |

### `utils`

| Class | Purpose |
|-------|---------|
| `DataFrameManager` | Builds and updates the tracking/statistics CSVs. |
| `FileManager` | File operations: FASTA I/O, PDB cleanup, zipping, copying accepted designs. |
| `SystemValidator` | Validates system state (JAX GPU, trajectory/acceptance counts, helicity). |

## Design principles

- **Separation of concerns** — each subpackage owns one stage of the pipeline.
- **Dependency injection** — components take their settings/paths via the
  constructor, e.g. `TrajectoryGenerator(advanced_settings, design_paths)`,
  which keeps them unit-testable in isolation.
- **Type hints + docstrings** — every public class and method is annotated and
  documented for IDE support and self-documentation.

## Usage

The package is driven by `bindcraft_refactored.py` at the repo root, which wires
the components together for the ProteinDJ `bindcraft_partial` /
`bindcraft_redesign` modes. The essential flow:

```python
from src.config import SettingsManager, DesignPaths
from src.design import BinderDesigner

# 1. Load the three JSON config files
settings = SettingsManager.from_json_files(
    settings_path='settings.json',
    filters_path='filters.json',
    advanced_path='advanced.json',
)

# 2. Resolve runtime paths (DSSP, DAlphaBall, AF2 params) and create output dirs
settings.validate_and_configure_paths(bindcraft_folder='/opt/BindCraft')
paths = DesignPaths(settings.target.design_path)

# 3. Run the pipeline for the configured design mode
file_paths = {
    'settings': 'settings.json',
    'filters': 'filters.json',
    'advanced': 'advanced.json',
}
designer = BinderDesigner(
    settings, paths, file_paths,
    binding_mode=settings.target.design_mode,  # 'binder' | 'partial' | 'binder_redesign'
)
designer.run()
```
