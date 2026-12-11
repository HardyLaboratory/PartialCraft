# Release notes

This project has not cut a numbered release. The list below is what has landed on
`develop` since the fork diverged from BindCraft, grouped by area. Each entry names the
pull request it arrived in.

## Design modes

- Partial hallucination: named segments of an existing binder are held at their input
  coordinates and the rest is rebuilt, with `positions`, `loops` and `order`.
- `region_lengths` sets how long each variable region is, N to C, one entry per region.
  `positions` leaves one region between each pair of fixed segments and one at each
  end, and a region the input chain lacks has length 0, so one key both grows a peptide
  into a folded binder and resizes a loop. It supersedes `length_adjustments` and
  `terminal_extensions`, which said the same things as deltas against the input: those
  still work, and setting either alongside `region_lengths` is refused. A region
  shrunk past zero used to invert, returning a shorter binder with the motif
  misplaced, and is now refused on both spellings.
- Ranges of `positions` that touch in the input, such as `"21-30,31-40"`, are separate
  segments with a gap of length 0 between them, so `region_lengths` can insert residues
  there. Before, they were read as one segment and an insert at that point was impossible.
  A config that lists touching ranges *and* sets `region_lengths` now needs one more entry
  for each such gap; the error names the regions it expects. Overlapping ranges are still
  one segment.
- `mask_rebuilt_region` drops the input coordinates over designable positions, so a
  rebuild is not templated on what was there.
- Target cropping through `target_crop_pos` and `target_crop_radius`, with
  `use_target_exclusion_loss` and `use_target_anchor_loss` restoring what the crop
  deleted.
- The binder length carried downstream is the one that was built, not the one sampled
  before the trajectory ran (#38). Building the validation model at the sampled length
  raised `Incompatible shapes` after the optimisation had already succeeded, in 24 of 145
  task logs of one campaign.
- `lengths` is only a de novo setting now. Partial hallucination and binder
  redesign rebuild an existing chain, so the design loop works their length out before the
  trajectory starts, from `binder_chain` in the starting PDB and from the region layout.
  The sampled number had reached two places and was wrong in both. It named the
  trajectory, and `create_config.py` defaulted it to one residue short of the binder about
  half the time, so a file called `_l180_` could hold a 203-residue binder. It also scaled
  the greedy mutation count, which therefore varied between trajectories of identical
  shape. Setting the key in either mode is reported and ignored rather than required, and
  a trajectory whose built length disagrees with its name is refused instead of saved.

## Loss terms

- The interface objective is selectable: `loss_objective` drives i-pTM, ipSAE or
  actifpTM, and all three are recorded whichever one is driven.
- The structural developability terms -- surface hydrophobicity, spatial aggregation
  propensity, off-epitope contact, buried unpaired polar atoms, core packing, interface
  occupancy and the ESM-2 naturalness loss -- were added to this loss and have since been
  **removed** from it. ProteinMPNN rewrites a median 63.4% of the residues, so a property
  that follows from residue identity did not reach the delivered design. They are biases
  on ProteinMPNN's logits now, in the nudgeMPNN package; see `docs/nudgempnn.md`. Every
  setting they used is registered in `RETIRED_SETTINGS`, so an old configuration file is
  refused rather than silently honoured.
- Steric repulsion between binder and target on the partial-hallucination path.
- Anti-hotspots: target residues a binder should not bind, as an attraction term that
  relocates the binder and a repulsion term that does not do so on its own (#46).
- The distogram cross-entropy pair mask is normalised by a per-residue count rather than
  over the raw pair matrix. Before that fix it reached 99% of the loss and silenced
  docking.

## ProteinMPNN

- A motif supplied by partial hallucination or redesign is withheld from ProteinMPNN
  (#36). It was previously withheld only where its residues fell at the interface.
- `src/scoring/motif_fidelity.py` measures how much of a motif survived.
- Charge and ESM-2 biases on ProteinMPNN's logits.

## Tuning a partial run

- The advanced settings' loss configuration reaches partial hallucination (#57).
  `_prep_partial_binder` installed its own weights after the settings were read, so every
  `weights_*` value in a partial config was ignored and `i_con` stayed at roughly 85% of
  the loss. `_register_loss_terms` is now the single writer, and runs after prep and
  restart on all three design modes.
- The pLDDT gates between design stages are settings rather than constants:
  `plddt_gate_logits`, `plddt_gate_softmax`, `plddt_gate_onehot` and `plddt_gate_final`,
  at the values BindCraft has always applied.
- `plddt_gate_fallback_margin` offers a trajectory the gate rejects a second bar that much
  lower. The gates are calibrated for de novo design and discard a fragment cut out of a
  larger fold for a deficit that is an artifact of folding it without its template
  context; on the I-receptor island runs they discarded 95% of all trajectories, 3,503 of
  which had completed every design stage. The margin defaults to 0, so the fallback never
  fires unless a settings file asks for it, and a trajectory it rescues is recorded as
  `relaxed` in the new `pLDDT_tier` column.
- `partial_weights` is gone, along with `weights_helix` and `mutations_per_step`. Each was
  a key a settings file could set and nothing read. `partial_weights` was how a partial
  run's `i_con` was set before #57; afterwards the three `*_ifaceMax_v3.json` configs went
  on asking for `i_con: 0.5` and ran at `weights_con_inter: 0.15`. Those configs now
  request 0.5 through the live key, and a settings file naming any of the three retired
  keys is rejected with the replacement named.
- `stage_weight_multipliers` is refused by an algorithm that does not apply it. The
  schedule names the stages of the 4-stage algorithm and was read by nothing on `greedy`,
  `mcmc`, `2stage`, `3stage` and `pssm_semigreedy`.

## Reporting and tooling

- Every run prints a provenance block naming the engine root, its git HEAD, whether the
  tree is dirty, and per function whether it comes from this repository's partial copy of
  ColabDesign or from the installed package.
- Monitoring columns in `trajectory_stats.csv` for all three interface objectives, the
  anti-hotspot occupancy and the steric terms. The ESM-2 and hydrophobicity columns went
  with the terms that produced them.
- `src/ipsae.py`, a stand-alone implementation of the ipSAE score.
- Trajectory checkpoints, and a JAX compilation cache that persists across runs.
- Continuous integration: `ruff` and the unit suites on every pull request.
- Seeding a de novo trajectory from an existing sequence, round-robin from a FASTA.

## Fixes worth knowing about

- PyRosetta releases after 2025.45 require `DockingPartners`; passing a string made
  scoring fail silently, and a run exited 0 with no designs.
- Trajectories rejected by the quality gate are counted towards `max_trajectories`.
  Counting only the survivors let a run whose trajectories were all rejected spin
  forever, holding a GPU and producing nothing.
- Partial hallucination with no fixed positions is rejected rather than run.
- A run of trajectories that all raise during metrics, scoring or MPNN ends the run. One
  broad handler caught every such failure, printed the traceback and carried on, and with
  `max_trajectories` unset and `enable_rejection_check` off -- the defaults -- neither
  termination check could be satisfied, so a systematic fault held a GPU indefinitely and
  still exited 0.
- `remove_unrelaxed_trajectory` applies to a trajectory that exits `_process_trajectory`
  early. The cleanup sat after an early `return`, so a trajectory with no interface
  residues left its unrelaxed PDB behind.
- The trajectory-stage filter check is gone. It claimed to reject a trajectory against
  the design filters "before running expensive MPNN" and could never reject anything:
  `check_filters` looks each filter key up among the labels it is handed, those were the
  trajectory labels, and `validate_filter_labels` has already required every filter key
  to name a design column. The two sets are disjoint, so every lookup missed. Upstream
  `bindcraft.py` has no such gate. Repairing the lookups instead would have applied
  thresholds calibrated on a relaxed, re-predicted MPNN sequence to a hallucinated
  backbone: replayed against three real trajectories it rejected all three, including one
  that `plddt_gate_fallback_margin` had just rescued.
- `run_seed: 0` seeds a run. Both sites read the seed as
  `advanced.run_seed or os.environ.get(...)`, and 0 is falsy, so an explicit zero
  produced an unseeded run.
- The `XLA_FLAGS` to `TF_XLA_FLAGS` shim in `bindcraft_refactored.py` is gone. It began
  as a literal `GADI = True`, became an env-var switch, and all along it deleted the
  `--xla_gpu_enable_triton_gemm=false` that importing ColabDesign had just set.
  `TF_XLA_FLAGS` is TensorFlow's JIT variable, while XLA and JAX read `XLA_FLAGS`, so
  moving the value across did not relocate the flag, it disabled it. Triton GEMM stayed
  on, and its autotuner rejected its own candidates and printed ten `buffer_comparator`
  lines per rejection for the length of a run. Upstream `bindcraft.py` carries no such
  shim and never had the noise.
- Two stray prints. A leftover `list(structure.get_chains())=` debug line fired once per
  trajectory, and the `Running binder design for target` banner came out blank because
  `os.path.basename` was handed a path ending in a separator. It names the target now.
