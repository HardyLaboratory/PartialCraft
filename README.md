# PartialCraft

[Link to preprint](https://www.biorxiv.org/content/10.64898/2026.12.07.771309v1)

A protein binder design tool, built from [BindCraft](https://github.com/martinpacesa/BindCraft) (Pacesa et al.) and [ColabDesign](https://github.com/sokrypton/ColabDesign).
We built PartialCraft as we were avid users of BindCraft, and impressed by the empirical success of the tool. If you use PartialCraft, cite BindCraft too.
PartialCraft is refactor of BindCraft which is intended to enable use of the same AF2 backpropagation -> MPNN -> Rosetta *de novo* design while introducing a class based architecture and some speed improvements and utilisation of NudgeMPNN (https://github.com/HardyLaboratory/NudgeMPNN).

However, PartialCraft also enables the hallucination based motif-scaffolding, redesign of an interface, or hallucination of a whole binder chain.

<p align="center"><img src="img/partial_pipeline.png" height="600"></p>

The pipeline itself is BindCraft's: AlphaFold2 hallucination designs a backbone against a target, ProteinMPNN writes a sequence for it, AlphaFold2 predicts the result, and an interface scorer evaluates it. **Read the [BindCraft wiki](https://github.com/martinpacesa/BindCraft/wiki/De-novo-binder-design-with-BindCraft)
for how that works and how to choose a target.** We also use [nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN) to bias the sequence towards the biochemical properties you ask for.

📖 **[Full documentation](https://HardyLaboratory.github.io/PartialCraft/)**

## Table of Contents

- [PartialCraft](#partialcraft)
  - [Table of Contents](#table-of-contents)
  - [Installation ](#installation-)
  - [Running a design ](#running-a-design-)
  - [What this fork adds ](#what-this-fork-adds-)
    - [Design modes ](#design-modes-)
    - [Loss terms ](#loss-terms-)
    - [ProteinMPNN ](#proteinmpnn-)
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

PartialCraft runs on NVIDIA CUDA GPUs, Apple Silicon Macs (via Metal/`metaljax` with `--no-pyrosetta`), and Google Cloud TPUs. It defaults to PyRosetta for interface scoring (free for academic use, licensed for commercial use), but can also use a free alternative based on [FreeBindCraft](https://github.com/cytokineking/FreeBindCraft) with the `--no-pyrosetta` flag. 32 GB of GPU/unified memory is comfortable; a large target and a long binder can exceed a smaller card.

```bash
git clone https://github.com/HardyLaboratory/PartialCraft [install_folder]
cd [install_folder]
bash install_bindcraft.sh --cuda '12.4' --pkg_manager 'conda'
```

Pass the CUDA version your driver supports. You can also use mamba/micromamba by passing 
`--pkg_manager mamba` or `--pkg_manager micromamba` (resolves the environment much faster than conda).

Check the install found the GPU:

```bash
conda activate BindCraft
python -c "import jax; print(jax.devices())"
```

A CPU-only device list means the CUDA build does not match the driver, and every trajectory
would run on CPU, which is not viable. The
[installation guide](docs/intro/install.md) covers running from the ProteinDJ Apptainer
image instead.

### Optional acceleration (`ariax-formers`)

If [`ariax-formers`](https://github.com/cytokineking/ariax-formers) (`>=1.1.1`) is installed in the active environment, `bindcraft_refactored.py` automatically accelerates AlphaFold2 design and validation across NVIDIA CUDA, Apple Silicon Metal, and Google Cloud TPU:

```bash
pip install "ariax-formers>=1.1.1"
```

Pass `--no-ariax-formers` (or set `AFM_DISABLE=1`) to run stock ColabDesign without acceleration. `ariax-formers` is strictly optional and separately licensed (`LicenseRef-AriaxBio-SAL-1.2`: free for academic, non-commercial, and internal R&D use).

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

`refactored_bindcraft.slurm` submits a run to SLURM. There are four tutorials:

1. [Design a binder against PD-L1](docs/intro/tutorial01.md) walks through the example that
   ships with the repository.
2. [Interpreting results](docs/intro/tutorial02.md) covers finding the designs worth
   ordering and why the rest were rejected.
3. [Keep part of an existing binder](docs/intro/tutorial03.md) covers partial hallucination.
4. [Steer a design with a loss term](docs/intro/tutorial04.md) adds composition terms such as
   `hyd` to the design.

## What this fork adds <a name="adds"></a>

### Design modes <a name="modes"></a>

`design_mode` in the target settings selects one of three. Upstream BindCraft has only the
first.

| Mode | What it does |
| --- | --- |
| `binder` | De novo. The binder starts from a random sequence and nothing is held fixed. |
| `partial` | Partial hallucination. Named segments of an existing binder are held at their input coordinates and sequence, and the rest is rebuilt. |
| `binder_redesign` | The whole of an existing binder is redesigned against the target, keeping its fold. |

Partial hallucination adds `binder_chain` and `positions`, plus the keys
that change the size of what is built:

- `region_lengths` sets how long each rebuilt region is. `positions` says which segments
  to keep; this says how much to build between and around them.
- `mask_rebuilt_region` drops the input coordinates over designable positions, so a rebuild
  is not templated on what was there.
- `target_crop_pos` and `target_crop_radius` remove distal target residues from the
  AlphaFold2 input, which is what makes a large target affordable.

To keep the first helix of a 64-residue binder and grow new tails at both ends:

```json
"positions": "1-20",
"region_lengths": ["10-20", "30-50"]
```

That keeps residues 1-20, builds 10-20 new residues before them and 30-50 after, and gives
a binder of 60-90. A range draws its value per trajectory.

One entry per region, and `positions` decides how many there are: one between each pair of
kept segments, plus one at each end. So two kept segments means three regions. These are
lengths, not changes, which is why nothing above refers to the 44 residues that followed
helix 1 in the input. A region the input chain does not have starts at length 0, so this is
also how a peptide grows into a folded binder: keep the whole peptide and give both ends a
length.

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

Developability is steered at the ProteinMPNN stage, by
[nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN) — see
[ProteinMPNN](#mpnn) below.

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
  [the documentation](https://HardyLaboratory.github.io/PartialCraft/), and the preprint carries
  the analysis.

### Relationship to upstream BindCraft <a name="upstream"></a>

We built PartialCraft from BindCraft. We kept the same *de novo* design capacity, but rewrote the code to make it easier to read, maintain and edit (to add new functionality).
We kept `bindcraft.py` and `functions/`, which are BindCraft's original
implementation. `tests/unit/test_refactor_parity.py` compares the old and new implementations function by function and fails on a shared function that has neither a parity test nor a recorded reason for not
having one.

For the pipeline, the target-selection advice and the
troubleshooting, use
[upstream's wiki](https://github.com/martinpacesa/BindCraft/wiki/De-novo-binder-design-with-BindCraft).

### Contributing <a name="contributing"></a>

Pull requests target `main`. `ruff`, the unit suites and the documentation build run on
every one. See [CONTRIBUTING.md](CONTRIBUTING.md).

### Citations <a name="citations"></a>

If you use this software, cite PartialCraft and BindCraft. If you use the partial design methods this fork
adds, cite those as well; `CITATION.cff` carries both references.

PartialCraft - Partial and modular design of protein binders with PartialCraft
Benjamin Silke, Dylan Silke, Isabelle Lucet, John Silke, Simon Williams, Joshua M Hardy
bioRxiv 2026.12.07.771309; doi: https://doi.org/10.64898/2026.12.07.771309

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
upstream one. See [LICENSE](https://github.com/HardyLaboratory/PartialCraft/blob/main/LICENSE).
PyRosetta and the AlphaFold2 parameters carry their own terms.
