# mod-bindcraft documentation

## First steps

- [Overview](intro/overview.md)
- [Installation](intro/install.md)
- Tutorial: [Part 1: Design a binder against PD-L1](intro/tutorial01.md) |
  [Part 2: Read what the run produced](intro/tutorial02.md) |
  [Part 3: Keep part of an existing binder](intro/tutorial03.md) |
  [Part 4: Steer a design with a loss term](intro/tutorial04.md)

## Topic guides

- [The design loop](topics/design-loop.md): what one trajectory does, from
  hallucination to an accepted design
- [Design modes](topics/design-modes.md): de novo, partial hallucination, binder redesign
- [Loss terms](topics/loss-terms.md): what steers a trajectory, and what only measures it
- [ProteinMPNN](topics/mpnn.md): sequence design, fixed positions, and the composition bias
- [Scoring and filters](topics/scoring-and-filters.md): PyRosetta metrics and acceptance
- [What a run writes](topics/outputs.md): the directories and the three CSVs
- [Differences from BindCraft](topics/differences.md): what this fork changed

## Feature notes

Each of these documents one feature in the depth its measurement needed.

- [Terminal extensions](terminal_extensions.md)
- [Seed sequences](seed_sequences.md)
- [Nudge loss terms](nudge_loss_terms.md): SAP, off-epitope, buried unpaired polars, cavity
- [ESM-2 naturalness loss](esm2_naturalness_loss.md)
- [Interface occupancy](interface_occupancy.md)
- [ProteinMPNN composition bias](mpnn_composition_bias.md)

## How-to guides

- [Set up a new target](howto/new-target.md)
- [Run on a SLURM cluster](howto/run-on-slurm.md)
- [Run partial hallucination](howto/partial-hallucination.md)
- [Steer a binder off a patch](howto/anti-hotspots.md)
- [Tune a nudge term](howto/tune-a-nudge-term.md)
- [Add a loss term](howto/add-a-loss-term.md)

## Reference

- [Command line](ref/cli.md)
- [Target settings](ref/target-settings.md)
- [Advanced settings](ref/advanced-settings.md)
- [Filters](ref/filters.md)
- [Output columns](ref/output-columns.md)
- [Architecture](ref/architecture.md)
- [Glossary](glossary.md)

## The project

- [Release notes](../CHANGELOG.md)
- [Contributing](../CONTRIBUTING.md)
