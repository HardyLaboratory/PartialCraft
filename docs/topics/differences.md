# Differences from BindCraft

mod-bindcraft is a fork of [BindCraft](https://github.com/martinpacesa/BindCraft). A run
that uses the shipped `settings_advanced/default_4stage_multimer.json` and a de novo
target file does what BindCraft does. Everything below is added, and off unless named.

## A second entry point

`bindcraft.py` is BindCraft's original monolithic script, driven by `functions/`. It is
unchanged and still works.

`bindcraft_refactored.py` is the entry point everything new is on, driven by `src/`, which
decomposes the pipeline into `config`, `design`, `analysis`, `scoring` and `utils`. See
[architecture](../ref/architecture.md).

Both write the same design and final tables. The refactored path writes extra trajectory
columns, and a test asserts exactly which ones, so the two cannot drift apart unnoticed.

## Design modes that start from an existing binder

Stock BindCraft designs de novo. This fork adds `partial` and `binder_redesign`, with
`positions`, `loops`, `order`, `length_adjustments`, `terminal_extensions` and
`mask_rebuilt_region`. See [design modes](design-modes.md).

## Target cropping

`target_crop_pos` and `target_crop_radius` remove distal target residues from the
AlphaFold2 input, with `use_target_exclusion_loss` and `use_target_anchor_loss` to put
back what the crop deleted.

## A selectable interface objective

`loss_objective` drives i-pTM, ipSAE or actifpTM. All three are recorded regardless of
which one is driven. `src/ipsae.py` is a stand-alone implementation of the ipSAE score.

## Loss terms beyond binding

Surface hydrophobicity, spatial aggregation propensity, off-epitope contact, buried
unpaired polars, core packing, interface occupancy, ESM-2 naturalness, steric repulsion,
and anti-hotspots. Each has a metric-only twin that records the value at weight 0. See
[loss terms](loss-terms.md).

## ProteinMPNN changes

- A motif supplied by partial hallucination or redesign is withheld from ProteinMPNN.
  Before this it was withheld only where its residues happened to fall at the interface.
- `src/scoring/motif_fidelity.py` measures how much of a motif survived.
- Developability terms are biases on ProteinMPNN's logits rather than hallucination
  losses, and they live in the [nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN)
  package. See [nudgeMPNN](../nudgempnn.md).

## Seeding a trajectory

`seed_sequences_fasta` warm-starts de novo trajectories from existing sequences, one per
trajectory, round-robin. See [seed sequences](../seed_sequences.md).

## Reporting

- Every run prints a provenance block naming the engine root, its git HEAD, whether the
  tree is dirty, and per function whether it is this repository's or the installed
  ColabDesign package's. `src/custom_design/colabdesign` is a *partial* copy: it holds
  only the files this repository patches and inherits the rest through the model class's
  MRO, so which code is running is not visible from the tree on disk.
- The trajectory table gains `iptm_score`, `ipsae_score`, `actifptm_score`, the
  anti-hotspot columns, the steric monitors and `pLDDT_tier`. `esm_pll` and the
  hydrophobicity columns were here too; they went with the structural loss terms.
- The binder length carried downstream is the one that was built, not the one sampled
  before the trajectory ran. Partial hallucination grows the binder, and building the
  validation model at the sampled length raised `Incompatible shapes` after the
  optimisation had already succeeded.

## Continuous integration

`ruff` and the unit suites run on every pull request, and the documentation site is built.
Three suites import PyRosetta, which is licensed and not on PyPI, and skip themselves.
