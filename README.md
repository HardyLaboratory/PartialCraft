# PartialCraft

A protein binder design tool, built from [BindCraft](https://github.com/martinpacesa/BindCraft) (Pacesa et al.) and ColabDesign.
We built PartialCraft as we were avid users of BindCraft, and impressed by the empirical success of the tool. If you use PartialCraft, please cite BindCraft too.
PartialCraft is refactor of BindCraft which is intended to enable use of the same AF2 backpropagation -> MPNN -> Rosetta *de novo* design while introducing a class based architecture and some speed improvements and utilisation of NudgeMPNN (https://github.com/HardyLaboratory/NudgeMPNN).

However, PartialCraft also enables the hallucination based motif-scaffolding, redesign of an interface, or hallucination of a whole binder chain.

BindCraft starts every binder from a random sequence. PartialCraft can start from a binder you already have: hold part of it fixed and rebuild the rest, or redesign the whole of it against the same target. It adds the loss terms those modes need, and a loss term here is a function you register rather than an edit to the design loop.

<img src="partial_pipeline.png" height="600">


The pipeline itself is BindCraft's: AlphaFold2 hallucination designs a backbone against a target, ProteinMPNN writes a sequence for it, AlphaFold2 predicts the result, and PyRosetta scores the interface. **Read the [BindCraft wiki](https://github.com/martinpacesa/BindCraft/wiki/De-novo-binder-design-with-BindCraft)
for how that works and how to choose a target.** We also use [nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN) to bias the sequence towards the biochemical properties you ask for.

Everything this fork adds is off by default. With the shipped advanced settings and a de novo target file, a run does what BindCraft does, and reuses its compiled AlphaFold2 graphs instead of rebuilding them for every trajectory.

📖 **[Full documentation](https://ben-silke.github.io/mod-bindcraft/)**

## Table of Contents

- [PartialCraft](#partialcraft)
  - [Table of Contents](#table-of-contents)
  - [Installation ](#installation-)
  - [Running a design ](#running-a-design-)
  - [What this fork adds ](#what-this-fork-adds-)
    - [Design modes ](#design-modes-)
    - [Loss terms ](#loss-terms-)
    - [ProteinMPNN ](#proteinmpnn-)
    - [Reporting ](#reporting-)
  - [Settings ](#settings-)
  - [Filtering designs ](#filtering-designs-)
  - [What a run writes ](#what-a-run-writes-)
  - [Appendices ](#appendices-)
    - [Known limitations ](#known-limitations-)
    - [Relationship to upstream BindCraft ](#relationship-to-upstream-bindcraft-)
    - [Contributing ](#contributing-)
    - [Citations ](#citations-)
    - [Licence ](#licence-)

## Installation <a name="install"></a>

You can also install it through [ProteinDJ](https://github.com/HardyLaboratory/proteindj).

PartialCraft needs an NVIDIA GPU, and PyRosetta, which is free for academic use and
licensed for commercial use. 32 GB of GPU memory is comfortable; a large target and a long
binder can exceed a smaller card.

```bash
git clone https://github.com/ben-silke/mod-bindcraft [install_folder]
cd [install_folder]
bash install_bindcraft.sh --cuda '12.4' --pkg_manager 'conda'
```

The installer is BindCraft's, with one change: ColabDesign is pinned to the commit
`src/custom_design/colabdesign` was forked from, rather than taken from its default branch.
That partial copy patches individual files and inherits the rest through the model class's
method resolution order, so both halves have to come from one upstream state. It builds a
conda environment named `BindCraft`, installs PyRosetta from `conda.graylab.jhu.edu`, and downloads the
AlphaFold2 parameters into `params/` (about 5.3 GB).

Pass the CUDA version your driver supports. `--pkg_manager mamba` also resolves the environment
much faster than conda.

Check the install found the GPU:

```bash
conda activate BindCraft
python -c "import jax; print(jax.devices())"
```

A CPU-only device list means the CUDA build does not match the driver, and every trajectory
would run on CPU, which is not viable. The
[installation guide](docs/intro/install.md) covers running from the ProteinDJ Apptainer
image instead.

## Running a design <a name="run"></a>

There are two entry points. `bindcraft.py` is BindCraft's original script, unchanged.
**Everything this fork adds is on `bindcraft_refactored.py`**, which reads the same three
JSON files:

```bash
conda activate BindCraft
python -u ./bindcraft_refactored.py \
    --settings ./settings_target/PDL1.json \
    --filters  ./settings_filters/default_filters.json \
    --advanced ./settings_advanced/default_4stage_multimer.json
```

| Flag | File | Holds |
| --- | --- | --- |
| `--settings` | target | the target PDB, which chains, which hotspots, binder lengths, where to write |
| `--filters` | filters | one threshold per metric, and which direction passes |
| `--advanced` | advanced | the design algorithm, iteration counts, loss weights, and every optional term |

All three have shipped defaults, and a settings file only needs the keys it changes.
`create_config.py` writes a starting pair of target and advanced files from a PDB,
reading the first and last residue of each chain so the `positions` of a partial run do
not have to be counted by hand:

```bash
python ./create_config.py --help
```
[Tutorial part 1](docs/intro/tutorial01.md) walks through the PD-L1 example that ships with
the repository; `refactored_bindcraft.slurm` submits the same thing to SLURM.

## What this fork adds <a name="adds"></a>

### Design modes <a name="modes"></a>

`design_mode` in the target settings selects one of three. Upstream BindCraft has only the
first.

| Mode | What it does |
| --- | --- |
| `binder` | De novo. The binder starts from a random sequence and nothing is held fixed. |
| `partial` | Partial hallucination. Named segments of an existing binder are held at their input coordinates and sequence, and the rest is rebuilt. |
| `binder_redesign` | The whole of an existing binder is redesigned against the target, keeping its fold. |

Partial hallucination adds `binder_chain` and `positions`, plus four keys that change the
size of what is built:

- `length_adjustments` sets the loop lengths, one entry per region between fixed segments.
- `terminal_extensions` adds residues beyond the first and last fixed segment, so a peptide
  can be grown into a folded binder.
- `mask_rebuilt_region` drops the input coordinates over designable positions, so a rebuild
  is not templated on what was there.
- `target_crop_pos` and `target_crop_radius` remove distal target residues from the
  AlphaFold2 input, which is what makes a large target affordable.

See [design modes](docs/topics/design-modes.md) and
[run partial hallucination](docs/howto/partial-hallucination.md).

### Loss terms <a name="loss"></a>

BindCraft's hallucination loss says one thing: bind the target. These say something else at
the same time. Each has a `use_X_loss` switch, a `use_X_metric` twin that records the value
without steering, and a `weights_X`. All default to off.

| Term | What it measures |
| --- | --- |
| `use_clash_repulsion_loss` | Binder against the target volume, on the partial-hallucination path only. |
| `use_target_exclusion_loss`, `use_target_anchor_loss` | What a target crop deleted: the volume of the removed residues, and the distances to them. |

**The developability terms are gone from this loss.** Surface hydrophobicity, SAP,
off-epitope contact, buried unpaired polars, the cavity penalty, the interstitial-occupancy
deficit and the ESM-2 naturalness loss were all steered during hallucination, and
ProteinMPNN then rewrote a median 63.4% of the residues underneath them: a property that
follows from *which residue is where* did not survive to the delivered design. Measured
backbone-to-ProteinMPNN correlations were +0.31 for aggregation-prone patches but **-0.07
for surface hydrophobicity** and +0.18 for liability motifs.

Developability is steered at the ProteinMPNN stage now, by
[nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN) — see
[ProteinMPNN](#mpnn) below. Every setting those terms used is registered as retired, so a
configuration file that still carries one is refused with what to set instead rather than
running as if it had been honoured.

Two further things are selectable rather than additive:

- `anti_hotspot_residues` names target residues a binder should **not** bind, the
  counterpart to `target_hotspot_residues`. Naming them is enough; see
  [steer a binder off a patch](docs/howto/anti-hotspots.md).
- `loss_objective` chooses which interface confidence score is driven: `iptm` (BindCraft's),
  `ipsae`, or `actifptm`. All three are recorded whichever one is driven.

[Loss terms](docs/topics/loss-terms.md) says what each one can and cannot do.

### ProteinMPNN <a name="mpnn"></a>

Hallucination shapes the backbone; ProteinMPNN then rewrites roughly two thirds of the
sequence on it. Two changes follow from that:

- A motif supplied by partial hallucination or redesign is withheld from ProteinMPNN.
  Before this it was withheld only where its residues happened to fall at the interface.
  `src/scoring/motif_fidelity.py` measures how much of a motif survived.
- Developability is steered here, not in the hallucination loss, because this is where a
  composition constraint has to act. `nudgempnn_terms` names any of five terms — surface
  hydrophobicity off the interface, exposed M/W, a net-charge band, liability motifs, and
  an ESM-2 preference — from the
  [nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN) package. ProteinMPNN itself is
  unmodified and nothing is retrained. See [nudgeMPNN](docs/nudgempnn.md).

### Reporting <a name="reporting"></a>

Every run prints a provenance block before any design work: the engine root, its git HEAD,
whether the tree is dirty, and, for each of the twelve functions that shape a design,
whether it came from this repository or from the installed ColabDesign. You cannot read that
split off the tree on disk. `src/custom_design/colabdesign` holds only the files this
repository patches and inherits the rest through the model class's method resolution order,
so the block is the one place a run states which code it ran.

`trajectory_stats.csv` gains columns for all three interface objectives, the anti-hotspot
occupancy, the steric terms and which pLDDT tier the trajectory cleared. Each is recorded at
any weight, so a monitor-only run keeps the value. The ESM-2 and hydrophobicity columns went
with the developability terms above.

## Settings <a name="settings"></a>

`AdvancedSettings` declares 123 keys; `settings_advanced/default_4stage_multimer.json` sets
the 64 that reproduce stock BindCraft, and the rest take their defaults. Every one is listed
with its type, default and purpose in the
[advanced settings reference](docs/ref/advanced-settings.md), which is generated from the
dataclass and checked against it in CI. The target settings are in the
[target settings reference](docs/ref/target-settings.md).

## Filtering designs <a name="filters"></a>

`settings_filters/` ships nine sets, from `default_filters.json` (BindCraft's own
thresholds) to `no_filters.json` (everything accepted); four of them
(`precision_first`, `sensitivity_first`, `hydrophobic_interface`, `polar_interface`) were
fitted on wet-lab binding outcomes. A filter key that names no column of
the design table now fails the run at startup instead of silently never firing.

Two of the PyRosetta metrics do not support a tight threshold: `dG` has an intraclass
correlation of 0.033 across repeated scoring of the same design, and
`ShapeComplementarity` 0.398 once FastRelax runs. See
[scoring and filters](docs/topics/scoring-and-filters.md).

## What a run writes <a name="outputs"></a>

Everything goes under `design_path`: `Accepted/`, `Trajectory/`, `MPNN/` and `Rejected/`,
plus `trajectory_stats.csv`, `mpnn_design_stats.csv` and `final_design_stats.csv`. One
design exists under several of those paths, so counting files is not counting designs.
Every column is listed in [output columns](docs/ref/output-columns.md).

A run pointed at an existing `design_path` skips trajectories it already has and continues,
which is what makes a preempted job safe to requeue.

## Appendices <a name="append"></a>

### Known limitations <a name="limitations"></a>

- Settings do not transfer between targets. Iteration counts, weights and thresholds need
  retuning, and where you pick the site usually matters more than any of them.
- AlphaFold2 designs hydrophobic interfaces better than hydrophilic ones.
- Trajectories sometimes come out deformed. That is normal for AlphaFold2 multimer design,
  and the run detects and discards them.
- i-pTM ranks designs by confidence that they bind at all, not by affinity. Screen more
  designs rather than ranking harder. Four of the shipped filter sets were fitted on 3,669
  designed binders with a measured binding outcome; `settings_filters/README.md` gives their
  precision, their recall and what each one is for.
- We measured the added loss terms on only a few targets. Each has a page in
  [the documentation](https://ben-silke.github.io/mod-bindcraft/), and the preprint carries
  the analysis.

### Relationship to upstream BindCraft <a name="upstream"></a>

This is a fork, not a rewrite. `bindcraft.py` and `functions/` are BindCraft's original
implementation, kept unchanged so a run on that entry point reproduces upstream, and
`tests/unit/test_refactor_parity.py` compares the two implementations function by function
and fails on a shared function that has neither a parity test nor a recorded reason for not
having one.

Changes that would belong upstream are not being carried there: this fork exists to try
things BindCraft does not do. For the pipeline, the target-selection advice and the
troubleshooting, use
[upstream's wiki](https://github.com/martinpacesa/BindCraft/wiki/De-novo-binder-design-with-BindCraft).

### Contributing <a name="contributing"></a>

Pull requests target `develop`. `ruff`, the unit suites and the documentation build run on
every one. See [CONTRIBUTING.md](CONTRIBUTING.md).

### Citations <a name="citations"></a>

If you use this software, cite BindCraft. If you use the partial design methods this fork
adds, cite those as well; `CITATION.cff` carries both references.

BindCraft - Pacesa, M., Nickel, L., Schellhaas, C. et al. One-shot design of functional
protein binders with BindCraft. Nature 646, 483-492 (2025).
https://doi.org/10.1038/s41586-025-09429-6

AlphaFold2 - Jumper, J., Evans, R., Pritzel, A. et al. Highly accurate protein structure
prediction with AlphaFold. Nature 596, 583-589 (2021).
https://doi.org/10.1038/s41586-021-03819-2

ColabDesign - Ovchinnikov, S. et al. ColabDesign.
https://github.com/sokrypton/ColabDesign

ESM-2 - Lin, Z., Akin, H., Rao, R. et al. Evolutionary-scale prediction of atomic-level
protein structure with a language model. Science 379, 1123-1130 (2023).
https://doi.org/10.1126/science.ade2574

ipSAE - Dunbrack, R. ipSAE: scoring pairwise protein-protein interactions in AlphaFold
models. bioRxiv 2025.02.10.637595 (2025).
https://doi.org/10.1101/2025.02.10.637595

ProteinMPNN - Dauparas, J., Anishchenko, I., Bennett, N. et al. Robust deep learning-based
protein sequence design using ProteinMPNN. Science 378, 49-56 (2022).
https://doi.org/10.1126/science.add2187

PyRosetta - Chaudhury, S., Lyskov, S., Gray, J.J. PyRosetta: a script-based interface for
implementing molecular modeling algorithms using Rosetta. Bioinformatics 26, 689-691 (2010).
https://doi.org/10.1093/bioinformatics/btq007

Spatial aggregation propensity - Chennamsetty, N., Voynov, V., Kayser, V. et al. Design of
therapeutic proteins with enhanced stability. PNAS 106, 11937-11942 (2009).
https://doi.org/10.1073/pnas.0904191106

`src/custom_design/colabdesign/NOTICE` records what each vendored subdirectory is and under
what terms.

### Licence <a name="licence"></a>

MIT, inherited from BindCraft, with a copyright line for this fork's authors alongside the
upstream one. See [LICENSE](https://github.com/ben-silke/mod-bindcraft/blob/develop/LICENSE). PyRosetta and the AlphaFold2 parameters carry their
own terms.
