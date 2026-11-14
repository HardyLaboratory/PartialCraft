# Architecture

Two implementations of the pipeline live in this repository, and both work.

| Entry point | Implementation | What it has |
|---|---|---|
| `bindcraft.py` | `functions/` | BindCraft's original monolithic script, unchanged. |
| `bindcraft_refactored.py` | `src/` | Everything this fork adds. |

They write the same design and final tables. `tests/unit/test_refactor_parity.py` asserts
that, and lists exactly which extra trajectory columns `src/` writes, so the two cannot
drift apart unnoticed.

## `src/`

```
src/
├── config/
│   ├── settings.py         SettingsManager, TargetSettings, AdvancedSettings,
│   │                       FilterSettings, TrajectorySettings, PartialDesignSettings
│   └── paths.py            DesignPaths
├── design/
│   ├── binder_designer.py      BinderDesigner, the design loop
│   ├── trajectory_generator.py TrajectoryGenerator, AF2 hallucination
│   ├── mpnn_optimizer.py       MPNNOptimizer
│   ├── prediction.py           PredictionEngine
│   ├── loss_functions.py       the loss and metric callbacks
│   ├── sap_loss.py  epitope_loss.py  burial_losses.py
│   ├── hydrophobicity.py  interface_occupancy.py
│   └── esm_loss.py  esm2_jax.py
├── analysis/
│   ├── structure_analyzer.py   StructureAnalyzer
│   └── sequence_analyzer.py    SequenceAnalyzer
├── scoring/
│   ├── rosetta_scorer.py       RosettaScorer
│   ├── filters.py              FilterEngine
│   └── motif_fidelity.py
├── utils/
│   ├── dataframe_manager.py    DataFrameManager
│   ├── file_manager.py         FileManager
│   ├── validators.py           SystemValidator
│   └── provenance.py
├── ipsae.py                    stand-alone ipSAE scoring
└── custom_design/colabdesign/  the partial copy of ColabDesign
```

Components take their settings and paths through the constructor, which is what makes them
testable without a GPU. Every loss term in `tests/` is tested against a fake model object.

## `src/custom_design/colabdesign` is a partial copy

It holds **only the files this repository patches**. Everything else comes from the
ColabDesign package the environment installed, reached through the method resolution order
of `mk_custom_af_model`. Of the twelve functions that shape a design, eleven are in this
copy and `set_seq` is not.

Nothing in the tree on disk shows that split, which is why every run prints a provenance
block naming, per function, which file provides it.
`tests/unit/test_provenance.py` asserts the current split: if `set_seq` ever becomes
vendored, or a design function moves the other way, that test fails rather than a result
quietly changing meaning.

> [!WARNING]
> The partial copy must not be put on `sys.path` under the bare name `colabdesign`. It
> then shadows the complete library, and an `importorskip("colabdesign")` guard cannot
> skip a suite because the partial copy answers to the name. The engine addresses it as
> `src.custom_design.colabdesign`, and `requirements-ci.txt` installs the complete library
> under the bare name.

## Continuous integration

`.github/workflows/lint.yml`
: `ruff check` at a pinned version, over `E`, `W`, `F`, `I`, `UP`, `B`, `C4`, `SIM`, `RET`
  and `RUF`. Files this repository does not own the style of keep a narrower set through
  `per-file-ignores` in `pyproject.toml`: `functions/` and `bindcraft.py`, `src/ipsae.py`,
  and `tools/nudge_metrics_lib.py`, each with the reason beside it.

`.github/workflows/tests.yml`
: `pytest tests/ -rs` on a hosted runner, with nothing excluded. The three suites that
  reach PyRosetta skip themselves with `pytest.importorskip`, so a rename cannot drop a
  suite from the run.

`.github/workflows/docs.yml`
: Builds this site with `mkdocs build --strict`, and regenerates
  [advanced settings](advanced-settings.md) from the dataclass and fails on a difference.
