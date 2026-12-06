"""Main BindCraft orchestrator - coordinates the complete pipeline"""

import copy
import csv
import fcntl
import gc
import os
import shutil
import time
from typing import Any

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

from src.config.settings import DESIGN_MODES, TrajectorySettings
from src.custom_design.colabdesign.af.prep import binder_fixed_pos_spec, resolve_binder_len

from ..analysis import SequenceAnalyzer, StructureAnalyzer
from ..scoring import FilterEngine, make_scorer
from ..utils import DataFrameManager, FileManager, SystemValidator, phase_timer
from ..utils.dataframe_manager import _exclusive
from .mpnn_optimizer import MPNNOptimizer
from .prediction import PredictionEngine
from .seed_pool import SeedPool
from .trajectory_generator import TrajectoryGenerator


class BinderDesigner:
    """Main orchestrator for the BindCraft binder design pipeline"""

    #: Consecutive trajectories that may fail during metrics, scoring or MPNN before the
    #: run is abandoned. High enough that a campaign is not ended by a run of awkward
    #: structures -- a filter-failing trajectory does not count, only one that raised --
    #: and low enough that a systematic fault does not consume an allocation.
    MAX_CONSECUTIVE_PROCESSING_FAILURES = 20

    #: The chain letters a trajectory PDB uses, which are not the input's. Both binder
    #: prep paths set ``_lengths = [target_len, binder_len]`` and ColabDesign labels the
    #: written complex from that list, so a trajectory always has exactly two chains:
    #: the whole target as 'A', however many chains it was read from, and the binder as
    #: 'B'. Anything addressing a trajectory file wants these letters; anything
    #: addressing the input PDB wants the `chains` setting. Passing the input's letters
    #: to a trajectory is how a target chain named 'B' came to collide with the binder's
    #: own label and stop ProteinMPNN, and how any other letter would have asked it for
    #: a chain the file does not contain.
    TRAJECTORY_TARGET_CHAIN = "A"
    TRAJECTORY_BINDER_CHAIN = "B"

    def __init__(self, settings_manager, design_paths, file_paths, binding_mode='binder'):
        """
        Initialize BindCraft designer

        Args:
            settings_manager: SettingsManager object
            design_paths: DesignPaths object
            binding_mode: One of 'binder' (de novo), 'partial' (partial
                hallucination) or 'binder_redesign'. Defaults to 'binder'.
        """
        self.settings = settings_manager
        self.paths = design_paths
        self.file_paths = file_paths
        self.binding_mode = binding_mode

        print(f"Binding mode set to: {self.binding_mode}")

        # Initialize components
        self.trajectory_gen = TrajectoryGenerator(
            self.settings.advanced,
            self.paths
        )
        self.mpnn_opt = MPNNOptimizer(
            self.settings.advanced,
            self.paths,
            # Its chain and fix_pos strings are applied to a trajectory PDB, never to
            # the input, so they have to be the trajectory's letters.
            self.TRAJECTORY_TARGET_CHAIN
        )
        self.predictor = PredictionEngine(
            self.settings.advanced,
            self.paths
        )
        self.scorer = make_scorer(self.settings.advanced)
        self.filter_engine = None  # Initialize after CSV creation

        # CSV paths
        self.trajectory_csv = os.path.join(self.settings.target.design_path, 'trajectory_stats.csv')
        self.mpnn_csv = os.path.join(self.settings.target.design_path, 'mpnn_design_stats.csv')
        self.final_csv = os.path.join(self.settings.target.design_path, 'final_design_stats.csv')
        self.failure_csv = os.path.join(self.settings.target.design_path, 'failure_csv.csv')
        self.starting_csv = os.path.join(self.settings.target.design_path, 'starting.csv')

        # Get AF2 model configuration
        self.design_models, self.prediction_models, self.multimer_validation = \
            self.settings.get_af2_models()

        # Labels for dataframes
        self.trajectory_labels, self.design_labels, self.final_labels = \
            DataFrameManager.generate_dataframe_labels()

        # Warm-start pool. Empty seed_sequences_fasta leaves the stock random start.
        self.seed_pool = None
        if getattr(self.settings.advanced, 'seed_sequences_fasta', ''):
            self.seed_pool = SeedPool(
                self.settings.advanced.seed_sequences_fasta,
                slice_index=getattr(self.settings.advanced, 'seed_pool_slice_index', 0),
                slice_count=getattr(self.settings.advanced, 'seed_pool_slice_count', 1))
            self.seed_assignments_csv = os.path.join(
                self.settings.target.design_path, 'seed_assignments.csv')
            print(f"Warm start: {self.seed_pool.describe()}")

        # Draws the seed and binder length of each trajectory when run_seed is set,
        # and nothing else, so two runs given the same value stay in step.
        self._trajectory_rng = None

        # Counters
        self.trajectory_n = 1
        # How many of this slice's seeds earlier attempts of this task already used. Set
        # in _initialize_pipeline; see _resume_seed_rotation.
        self._seed_rotation_offset = 0
        self.accepted_designs = 0
        self.script_start_time = None
        # Trajectories that raised during metrics/scoring/MPNN since the last one that
        # did not. See the handler in _process_trajectory.
        self._processing_failures = 0
        # The seed and helicity of the trajectory being processed. Recorded here rather
        # than re-derived further down: the seed used to be parsed back out of the design
        # name, which breaks on any binder_name containing '_s', and helicity was written
        # to the MPNN table as a hardcoded 0.0. See _prepare_mpnn_data.
        self._current_seed = None
        self._current_helicity = None
        # Open file handle holding this job's claim on the running trajectory.
        self._trajectory_claim = None

    def _seed_run_rng(self) -> None:
        """Make a run's sequence of trajectory seeds and lengths reproducible.

        Each trajectory draws its seed and its binder length from numpy's global
        generator, which is unseeded, so two runs of the same settings design
        different binders. That is what a design campaign wants and what an A/B
        comparison cannot have: arms that differ in their seeds differ in how hard
        each trajectory is, and the difference swamps whatever the arms were meant
        to be testing.

        The `run_seed` setting builds a generator used for nothing but these draws,
        so every arm given the same value draws the same trajectories in the same
        order while still varying from one trajectory to the next. Null, and
        nothing changes. BINDCRAFT_RUN_SEED does the same for a run launched
        directly; the setting wins, because an exported variable does not survive
        SLURM, Nextflow and apptainer, which is how an earlier A/B ended up with
        unmatched arms.

        The generator is private on purpose. Seeding numpy's global generator
        instead matches only the first trajectory: the rest of the engine draws
        from that generator too, at a rate that depends on how each trajectory
        goes, so two arms fall out of step as soon as they diverge. A cache A/B
        seeded that way drew batch_0_l88_s403353 in both arms and different
        trajectories thereafter.

        This is not BINDCRAFT_FIXED_SEED, which pins every trajectory of a run to
        one seed and makes them all identical.
        """
        run_seed = self._resolve_run_seed()
        if run_seed is None:
            return
        self._trajectory_rng = np.random.RandomState(run_seed % (2 ** 32))
        print(f"Run seed: {run_seed} (trajectory seeds and lengths are reproducible)")

    def _resolve_run_seed(self) -> int | None:
        """The run seed as an integer, or None when the run is not seeded.

        The setting wins over ``BINDCRAFT_RUN_SEED``, because an exported variable does
        not survive SLURM, Nextflow and apptainer, which is how an earlier A/B ended up
        with unmatched arms.

        Resolved here rather than at each use site so that ``0`` means the seed zero.
        Both sites read ``advanced.run_seed or os.environ.get(...)``, and 0 is falsy, so
        ``"run_seed": 0`` fell through to the environment and then to no seeding at all
        -- an explicit request for a reproducible run that produced an unseeded one,
        with the usual confirmation line absent and nothing else to show it.
        """
        seed = self.settings.advanced.run_seed
        if seed is None:
            seed = os.environ.get("BINDCRAFT_RUN_SEED")
        if seed is None or seed == "":
            return None
        return int(seed)

    def _rosetta_seed_flags(self) -> str:
        """``-run:constant_seed -run:jran N`` when the run is seeded, else nothing.

        An unseeded campaign keeps Rosetta's clock seeding, which is what wanting
        different designs from the same settings means. A run given ``run_seed`` or
        ``BINDCRAFT_RUN_SEED`` is asking for the opposite, and scoring is the last
        unpinned generator in it.

        ``jran`` takes a positive 31-bit integer, so the run seed is folded into that
        range rather than passed through.
        """
        run_seed = self._resolve_run_seed()
        if run_seed is None:
            return ""
        jran = run_seed % (2 ** 31 - 1) or 1
        print(f"Rosetta seeded with -run:jran {jran} (scoring is reproducible)")
        return f' -run:constant_seed -run:jran {jran}'

    def _initialize_free_engine(self) -> None:
        """Prepare the PyRosetta-free scoring engine.

        openmm_relax reads the two environment variables to split ColabDesign's
        concatenated chain A back into its biological chains, so OpenMM does not
        invent peptide bonds across them.
        """
        print("Running in PyRosetta-free mode (OpenMM relax, Biopython/FreeSASA scoring).")
        print(
            "Binder_Energy_Score, dG, PackStat, dG/dSASA, n_InterfaceHbonds, "
            "n_InterfaceUnsatHbonds and the two Hbond percentage columns are "
            "placeholder constants in this mode, not measurements."
        )

        starting_pdb = self.settings.target.starting_pdb
        if starting_pdb:
            os.environ["BINDCRAFT_STARTING_PDB"] = os.path.abspath(
                os.path.expanduser(starting_pdb)
            )
        os.environ["BINDCRAFT_TARGET_CHAINS"] = str(self.settings.target.chains or "A")

        functions_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "functions",
        )
        for binary in ("dssp", "sc", "FASPR"):
            path = os.path.join(functions_dir, binary)
            if not os.path.isfile(path):
                # A missing sc binary does not raise: ShapeComplementarity silently
                # becomes the constant 0.70, which passes the default >=0.6 filter.
                print(f"Warning: {path} not found; free mode will fall back for it.")
                continue
            if not os.access(path, os.X_OK):
                try:
                    os.chmod(path, os.stat(path).st_mode | 0o755)
                except OSError as exc:
                    print(f"Warning: could not make {binary} executable: {exc}")

    def run(self) -> None:
        """Run the complete BindCraft pipeline"""
        self._seed_run_rng()
        with phase_timer.phase("engine_init"):
            self._initialize_pipeline()
        self._run_design_loop()
        self._finalize_pipeline()

    def _initialize_pipeline(self) -> None:
        """Initialize pipeline: create CSVs, initialize PyRosetta"""

        # First, and before pr.init below hands Rosetta their paths. The helpers are
        # exec'd rather than linked, and a failed exec is not an error Rosetta reports:
        # it discards every trajectory after designing and relaxing it, and the run ends
        # with no designs and status 0. Which helpers get checked depends on the engine;
        # see check_helper_binaries.
        SystemValidator.check_helper_binaries(self.settings.advanced)

        # Pick up the seed rotation where an earlier attempt of this task left off.
        self._seed_rotation_offset = self._resume_seed_rotation()
        if self._seed_rotation_offset:
            print(f"Warm start: resuming the seed rotation after "
                  f"{self._seed_rotation_offset} seed(s) already used by this slice")

        print(f"Running binder design for target {self.settings.target.binder_name}")
        print(f"Design settings used: {self.settings.advanced.design_algorithm}")

        # Create dataframes
        DataFrameManager.create_dataframe(self.trajectory_csv, self.trajectory_labels)
        DataFrameManager.create_dataframe(self.mpnn_csv, self.design_labels)
        DataFrameManager.create_dataframe(self.final_csv, self.final_labels)
        DataFrameManager.generate_filter_pass_csv(self.failure_csv, self.file_paths['filters'])

        # Initialize filter engine
        self.filter_engine = FilterEngine(self.settings.filters, self.failure_csv)
        self.filter_engine.validate_filter_labels(
            self.design_labels, self.settings.advanced.use_pyrosetta
        )

        if self.settings.advanced.use_pyrosetta:
            # Initialize PyRosetta
            #
            # Seeded when the run is. FastRelax and InterfaceAnalyzerMover's packstat are
            # both stochastic, and Rosetta draws from its own global generator, which it
            # otherwise seeds from the clock. That does not only add noise to the reported
            # dG / sc / packstat / BUNS columns: the relaxed structure feeds
            # score_interface, whose interface residues become ProteinMPNN's fix_pos when
            # mpnn_fix_interface is set, so an unseeded Rosetta changes which residues
            # MPNN is allowed to redesign. tools/nudge_term_reference.py already pins it
            # this way for the reference measurements.
            #
            # Imported here rather than at module scope so the free engine can run in an
            # image without PyRosetta.
            import pyrosetta as pr
            pr.init(
                f'-ignore_unrecognized_res -ignore_zero_occupancy -mute all '
                f'-holes:dalphaball {self.settings.advanced.dalphaball_path} '
                f'-corrections::beta_nov16 true -relax:default_repeats 1'
                f'{self._rosetta_seed_flags()}'
            )
        else:
            self._initialize_free_engine()

        self.script_start_time = time.time()

        self._check_model()
        self._check_trajectory_names_can_vary()

        if self.settings.advanced.save_starting_stats:
            self._save_starting_stats()

    def _check_trajectory_names_can_vary(self) -> None:
        """Refuse a configuration in which the design loop could never stop.

        A trajectory is named ``{binder_name}_l{length}_s{seed}``, and the loop returns
        immediately when that name already exists on disk. ``BINDCRAFT_FIXED_SEED`` pins
        the seed for the whole run, so the binder length is the only thing left to tell two
        trajectories apart -- and a run has finitely many possible lengths. Once one
        trajectory exists per length, every iteration draws a name it already has and
        returns at once.

        That only matters when nothing can end the run. ``check_n_trajectories`` counts PDB
        files, which stop growing, and the accepted count stops growing too, so with no
        trajectory limit the loop spins at 100% of a core, holding the GPU, until walltime
        -- and still exits 0.

        The number of possible lengths changes only how long the spin takes to set in, so
        this asks for a trajectory limit rather than counting lengths. An earlier version
        counted them and returned when more than one was possible, which left the spin
        reachable with any range of lengths.

        A pinned seed with a limit is a different thing and a supported one:
        ``experiments/gen_equiv`` compares two engines on a single trajectory with
        ``lengths: [70]``, ``BINDCRAFT_FIXED_SEED`` and ``max_trajectories: 1``. The limit
        ends that run after the one trajectory, so it is left alone.

        ``enable_rejection_check`` does not count as a limit. It stops the run only while
        the acceptance rate stays below ``acceptance_rate``, and the designs from the one
        trajectory that did run can hold it above that forever.
        """
        if not os.environ.get("BINDCRAFT_FIXED_SEED"):
            return

        if not SystemValidator.trajectory_limit_is_unset(
            self.settings.advanced.max_trajectories
        ):
            return

        raise ValueError(
            "BINDCRAFT_FIXED_SEED pins every trajectory of this run to one seed, and "
            "max_trajectories sets no limit. The seed is half of a trajectory's name, so "
            "only the binder length is left to tell two apart and a run has finitely many "
            "lengths. Once one trajectory exists per length, every iteration draws a name "
            "it already has and returns at once: the design loop spins on a held GPU until "
            "walltime, designing nothing, and still exits 0. Set max_trajectories, or "
            "unset BINDCRAFT_FIXED_SEED and set `run_seed` instead, which makes a run "
            "reproducible without making its trajectories identical."
        )

    def _run_design_loop(self) -> None:
        """Main design loop"""
        while True:
            # Check termination conditions
            if self._check_termination_conditions():
                break

            # There was a "print only when the state changes" block here, meant to keep a
            # spinning loop silent so a quiet log was unambiguous. The state it compared
            # included `trajectory_n`, which is incremented at the bottom of every
            # iteration, so it always differed and the line always printed -- a spinning
            # loop produced millions of lines and looked busy, the exact opposite of the
            # stated intent. `_run_trajectory_iteration` already announces a trajectory
            # when one actually starts, which is the signal worth having.

            # Run one trajectory iteration. The claim is released on every exit path,
            # including an exception, so a failed trajectory can be retried.
            try:
                self._run_trajectory_iteration()
            finally:
                self._release_trajectory_claim()

            # Increment counter and cleanup
            self.trajectory_n += 1
            gc.collect()

    def _check_termination_conditions(self) -> bool:
        """Check if we should stop the design loop"""
        # Check if we have enough designs
        final_designs_reached = SystemValidator.check_accepted_designs(
            self.paths,
            self.mpnn_csv,
            self.final_labels,
            self.final_csv,
            self.settings.advanced,
            self.settings.target,
            self.design_labels
        )

        if final_designs_reached:
            print("Target number of designs reached!")
            return True

        # Check if max trajectories reached
        max_trajectories_reached = SystemValidator.check_n_trajectories(
            self.paths,
            self.settings.advanced.max_trajectories
        )

        if max_trajectories_reached:
            return True

        # Check acceptance rate if monitoring enabled
        return bool(
            self.trajectory_n >= self.settings.advanced.start_monitoring
            and self.settings.advanced.enable_rejection_check
            and not SystemValidator.check_acceptance_rate(
                self.trajectory_n,
                self.accepted_designs,
                self.settings.advanced.start_monitoring,
                self.settings.advanced.acceptance_rate,
            )
        )

    def _derived_binder_length(self, length_adjustments, terminal_extensions,
                               region_lengths=None):
        """The binder length this trajectory will build, for the design name.

        Partial hallucination and binder redesign do not design to a requested length: they
        rebuild an existing chain, so the length follows from the input PDB, the fixed
        `positions`, and any `region_lengths`, `length_adjustments` or
        `terminal_extensions` drawn for this trajectory. The name needs it before any
        AlphaFold2 parameters are loaded, because the resume check and the concurrent-job
        claim both key on the name -- so this repeats the prep computation, and the
        generator refuses a trajectory whose built length disagrees.

        Every setting prep resizes the binder by has to arrive here. `region_lengths` did
        not, so a config that set it alone was named for the input chain and refused on the
        length prep built from it.

        `lengths` used to supply this number. It described the input chain at best, and the
        name it produced disagreed with the binder actually built.
        """
        target = self.settings.target
        return resolve_binder_len(
            target.starting_pdb,
            target_chain=target.chains,
            binder_chain=target.binder_chain,
            binder_fixed_pos=binder_fixed_pos_spec(target.positions, target.binder_chain),
            length_adjustments=length_adjustments,
            terminal_extensions=terminal_extensions,
            region_lengths=region_lengths,
        )

    def _run_trajectory_iteration(self) -> None:
        """Run one complete trajectory iteration"""
        # Generate design parameters
        rng = self._trajectory_rng if self._trajectory_rng is not None else np.random
        seed = int(
            os.environ.get("BINDCRAFT_FIXED_SEED")
            or rng.randint(0, high=999999, size=1, dtype=int)[0]
        )
        # Only de novo design draws a binder length. The other two modes build whatever the
        # input chain and the region layout give them, so there is nothing to draw and
        # `lengths` is not read.
        length = None
        if self.binding_mode == 'binder':
            samples = np.arange(
                min(self.settings.target.lengths),
                max(self.settings.target.lengths) + 1
            )
            length = int(rng.choice(samples))
        helicity_value = SystemValidator.load_helicity(self.settings.advanced, rng)

        # A seeded trajectory takes its length from the seed rather than from the sampled
        # design_length, because the starting sequence has to fit the binder it initialises.
        # Only de novo design installs a warm start -- the other two modes start from the
        # input chain -- so only there does a seed sequence decide anything. The pool is
        # built from `seed_sequences_fasta` whatever the mode, and letting it rename a
        # trajectory it cannot seed would put a length in the name that nothing built.
        seed_sequence = seed_sequence_id = None
        if self.seed_pool is not None and self.binding_mode == 'binder':
            seed_sequence_id, seed_sequence = self.seed_pool.for_trajectory(
                self.trajectory_n + self._seed_rotation_offset)
            length = len(seed_sequence)

        # Drawn before the design name, because the name carries the binder's length and
        # these settings are what make the built binder a different size from the input
        # chain. Resolved here rather than in TrajectorySettings.__post_init__, which has no
        # access to the run generator and would draw them from numpy's global one -- leaving
        # the binder's shape outside everything run_seed makes reproducible. Drawn once and
        # carried: a range drawn a second time gives the generator a different shape from
        # the one the name was built from, and it refuses a length that disagrees.
        region_lengths = length_adjustments = terminal_extensions = None
        if self.binding_mode == 'partial':
            length_adjustments = TrajectorySettings.resolve_adjustments(
                getattr(self.settings.target, 'length_adjustments', None), rng)
            terminal_extensions = TrajectorySettings.resolve_adjustments(
                getattr(self.settings.target, 'terminal_extensions', None), rng)
            region_lengths = TrajectorySettings.resolve_adjustments(
                getattr(self.settings.target, 'region_lengths', None), rng)

        if length is None:
            length = self._derived_binder_length(length_adjustments, terminal_extensions,
                                                 region_lengths)

        # Generate design name
        design_name = f"{self.settings.target.binder_name}_l{length}_s{seed}"
        self._current_seed = seed
        self._current_helicity = helicity_value

        # Check if trajectory already exists
        if FileManager.check_trajectory_exists(design_name, self.paths):
            return

        # Then claim it, so a second job does not redo the same work concurrently.
        if not self._claim_trajectory(design_name):
            return

        print(f"Starting trajectory: {design_name}")

        # Generate trajectory
        trajectory_start_time = time.time()
        trajectory_settings_dict = {
                'design_name': design_name,
                'starting_pdb': self.settings.target.starting_pdb,
                'chain': self.settings.target.chains,
                'target_hotspot_residues': self.settings.target.target_hotspot_residues,
                'anti_hotspot_residues': getattr(self.settings.target, 'anti_hotspot_residues', ''),
                'length': length,
                'seed': seed,
                'helicity_value': helicity_value,
                'design_models': self.design_models,
                'failure_csv': self.failure_csv
        }
        if self.binding_mode == 'partial':
            trajectory_settings_dict.update({
                'positions': self.settings.target.positions,
                'binder_chain': self.settings.target.binder_chain,
                'target_fixed_positions': self.settings.target.target_fixed_positions,
                'region_lengths': region_lengths,
                'length_adjustments': length_adjustments,
                'terminal_extensions': terminal_extensions,
                'mask_rebuilt_region': getattr(self.settings.target, 'mask_rebuilt_region', False),
                # This dict is an explicit key list, not a copy of the target settings: a field
                # added to TargetSettings and read off trajectory_settings is None here unless it
                # is named, and the run then proceeds with the feature silently off.
                'target_crop_pos': getattr(self.settings.target, 'target_crop_pos', None),
                'target_crop_radius': getattr(self.settings.target, 'target_crop_radius', None),
            })
        elif self.binding_mode == 'binder_redesign':
            trajectory_settings_dict.update({
                'binder_chain': self.settings.target.binder_chain,
                'positions': self.settings.target.positions,
            })

        trajectory_settings = TrajectorySettings(**trajectory_settings_dict)
        print(f"Binding Mode - {self.binding_mode}")
        if self.binding_mode == 'partial':
            trajectory = self.trajectory_gen.generate_partial_hallucination_trajectory(
                trajectory_settings=trajectory_settings,
                # partial_settings=partial_settings,
                design_name=design_name,
                starting_pdb=self.settings.target.starting_pdb,
                chain=self.settings.target.chains,
                target_hotspot_residues=self.settings.target.target_hotspot_residues,
                length=length,
                seed=seed,
                helicity_value=helicity_value,
                design_models=self.design_models,
                failure_csv=self.failure_csv,
            )

        elif self.binding_mode == 'binder_redesign':
            trajectory = self.trajectory_gen.generate_binder_redesign_trajectory(
                trajectory_settings=trajectory_settings,
                design_name=design_name,
                starting_pdb=self.settings.target.starting_pdb,
                chain=self.settings.target.chains,
                target_hotspot_residues=self.settings.target.target_hotspot_residues,
                length=length,
                seed=seed,
                helicity_value=helicity_value,
                design_models=self.design_models,
                failure_csv=self.failure_csv,
                binder_chain=self.settings.target.binder_chain
            )

        elif self.binding_mode == 'binder':
            trajectory = self.trajectory_gen.generate_trajectory(
                trajectory_settings=trajectory_settings,
                design_name=design_name,
                starting_pdb=self.settings.target.starting_pdb,
                chain=self.settings.target.chains,
                target_hotspot_residues=self.settings.target.target_hotspot_residues,
                length=length,
                seed=seed,
                helicity_value=helicity_value,
                design_models=self.design_models,
                failure_csv=self.failure_csv,
                seed_sequence=seed_sequence,
                seed_sequence_id=seed_sequence_id
            )
            if seed_sequence is not None:
                self._record_seed_assignment(design_name, seed_sequence_id, seed_sequence)

        else:
            raise ValueError(
                f"binding_mode must be one of {DESIGN_MODES}, got {self.binding_mode!r}"
            )

        trajectory_time = time.time() - trajectory_start_time
        phase_timer.record("trajectory", trajectory_time, self.trajectory_n, design_name)
        trajectory_time_text = self._format_time(trajectory_time)
        print(f"Trajectory took: {trajectory_time_text}\n")

        # Check if trajectory terminated early
        if trajectory.aux["log"]["terminate"] != "":
            return

        length = self._designed_binder_length(trajectory, length)

        # Process trajectory
        self._process_trajectory(
            design_name, trajectory, length, seed, helicity_value, trajectory_time_text
        )

    def _claim_trajectory(self, design_name: str) -> bool:
        """Take an exclusive claim on ``design_name``, or report that another job has it.

        ``check_trajectory_exists`` only reads, and nothing is written to claim the name
        until the trajectory finishes roughly thirty minutes later, so two jobs sharing a
        ``design_path`` both saw "absent" and both ran it: the same PDB written twice and
        two rows carrying the same ``Design``.

        The claim is an ``flock`` rather than the presence of a marker file, because the
        kernel releases an ``flock`` when the holder dies. A walltime kill is the usual
        way these jobs end, and a marker left behind by one would have blocked that
        trajectory for good -- breaking the requeue the marker was meant to protect.
        A filesystem without ``flock`` degrades to the old behaviour, with a warning.
        """
        path = os.path.join(self.paths["Trajectory"], f".claim-{design_name}")
        try:
            handle = open(path, "w")  # noqa: SIM115 - released in _release_trajectory_claim
        except OSError as exc:
            print(f"WARNING: cannot create a claim for {design_name} "
                  f"({type(exc).__name__}: {exc}); proceeding unclaimed")
            return True
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            print(f"Trajectory {design_name} is already running in another job; skipping")
            return False
        except OSError as exc:
            # No flock on this filesystem. Nothing is serialised, which is what happened
            # before this method existed, so carry on rather than refuse to design.
            print(f"WARNING: flock unavailable for {design_name} ({exc}); "
                  "trajectories are NOT serialised between jobs")
            handle.close()
            return True
        self._trajectory_claim = handle
        return True

    def _release_trajectory_claim(self) -> None:
        """Drop the claim taken by :meth:`_claim_trajectory`, if any."""
        handle, self._trajectory_claim = self._trajectory_claim, None
        if handle is not None:
            handle.close()

    def _resume_seed_rotation(self) -> int:
        """How many of this slice's seeds earlier attempts of this task already used.

        Seeds are dealt round-robin on ``trajectory_n``, which restarts at 1 in every
        process. So a preempted task, requeued, replayed the seeds it had already run and
        never reached the end of its pool: with 100 seeds and 30 trajectories per
        attempt, two requeues meant seeds 1-30 ran three times and 61-100 never ran.
        ``SeedPool`` reasons about parallel slices but not about requeue, and requeue is
        the documented way to run this pipeline.

        Counted from ``seed_assignments.csv``, which already records one row per seeded
        trajectory, so no new state is needed. Only rows naming a seed of *this* slice
        count, so parallel tasks on disjoint slices do not displace each other.
        """
        if self.seed_pool is None or not os.path.exists(self.seed_assignments_csv):
            return 0

        mine = set(self.seed_pool.ids)
        used = 0
        with (
            _exclusive(self.seed_assignments_csv),
            open(self.seed_assignments_csv, newline='') as f,
        ):
            for row in csv.DictReader(f):
                if row.get("seed_id") in mine:
                    used += 1
        return used

    def _record_seed_assignment(self, design_name, seed_id, sequence) -> None:
        """Append which seed started this trajectory.

        Written as its own file rather than as a column on trajectory_stats.csv, because
        the downstream pipeline parses that table and the design name format by position.
        """
        # Serialised, and the header decided from the inode under the lock -- the same
        # shape as phase_timer.record. An existence probe outside the open let two jobs
        # both write a header, and the buffered write flushed after any lock was gone, so
        # on NFS one row could overwrite another.
        with (
            _exclusive(self.seed_assignments_csv),
            open(self.seed_assignments_csv, 'a') as f,
        ):
            if os.fstat(f.fileno()).st_size == 0:
                f.write("trajectory_n,design_name,seed_id,seed_len,seed_sequence\n")
            f.write(
                f"{self.trajectory_n},{design_name},{seed_id},"
                f"{len(sequence)},{sequence}\n"
            )
            f.flush()

    def _process_trajectory(
        self,
        design_name: str,
        trajectory: Any,
        length: int,
        seed: int,
        helicity_value: float,
        trajectory_time_text: str
    ) -> None:
        """Process a successful trajectory"""
        trajectory_pdb = os.path.join(self.paths["Trajectory"], f"{design_name}.pdb")
        trajectory_relaxed = os.path.join(self.paths["Trajectory/Relaxed"], f"{design_name}.pdb")

        print(f'{trajectory_pdb=}')
        print(f'{trajectory_relaxed=}')

        # Relax trajectory
        with phase_timer.phase("relax_trajectory", self.trajectory_n, design_name):
            self.scorer.relax_structure(trajectory_pdb, trajectory_relaxed)

        binder_chain = self.TRAJECTORY_BINDER_CHAIN

        # Calculate metrics
        failed = False
        try:
            # Relaxation belongs inside this block, not above it. An OpenMM subprocess
            # that exits nonzero, or one trajectory PDB PyRosetta will not parse, used to
            # raise past _process_trajectory, _run_design_loop and run() alike:
            # _finalize_pipeline never ran, nothing was ranked, and one awkward structure
            # ended a task with hours of allocation left. The handler below already
            # tolerates a single trajectory's failure while still refusing a run of them.
            with phase_timer.phase("relax_trajectory", self.trajectory_n, design_name):
                self.scorer.relax_structure(trajectory_pdb, trajectory_relaxed)

            trajectory_metrics = self._calculate_trajectory_metrics(
                trajectory, trajectory_pdb, trajectory_relaxed, binder_chain, length
            )

            # Save trajectory statistics. The return value is the row in column order;
            # nothing reads it any more, so it is not bound. See below.
            self._save_trajectory_statistics(
                design_name, trajectory_metrics, length, seed,
                helicity_value, trajectory_time_text
            )

            # Check if we should proceed with MPNN. This is the only gate between a
            # scored trajectory and ProteinMPNN, and it is the one upstream applies
            # too -- bindcraft.py does exactly this and then goes straight to MPNN.
            #
            # A second gate used to sit here, checking the trajectory against the
            # design filters "before running expensive MPNN". It never rejected
            # anything and could not: check_filters looks each filter key up in a dict
            # built from the labels it is handed, which here were the TRAJECTORY
            # labels, while validate_filter_labels has already required every filter
            # key to name a DESIGN column. The two sets are disjoint -- `Average_pLDDT`
            # and `MPNN_score` against bare `pLDDT` and `dG` -- so every lookup missed
            # and every trajectory passed. On the shipped default_filters.json: 218
            # filters, 54 with a real threshold, 0 of 218 naming a trajectory column.
            #
            # It was removed rather than repaired. Making the lookups match would apply
            # thresholds calibrated on the relaxed AF2 re-prediction of an MPNN
            # sequence to a hallucinated backbone carrying its hallucinated sequence,
            # which are different quantities. Replayed against the three trajectories
            # of the 2026-10-30 smoke run, it rejected 3 of 3: all on pLDDT < 0.8,
            # though plddt_gate_final deliberately passes 0.70, and all on
            # Surface_Hydrophobicity > 0.35 at 0.46-0.49, a property ProteinMPNN is
            # about to rewrite a median 63.4% of the residues to fix. It would also
            # have discarded the trajectory that plddt_gate_fallback_margin had just
            # rescued at 0.73, which is the case that feature exists to keep.
            #
            # A pre-MPNN gate is still a reasonable idea; reusing the design
            # thresholds for it is not. It would need its own cutoffs, calibrated by
            # joining banked trajectory_stats.csv against which trajectories went on
            # to yield accepted designs.
            if not trajectory_metrics['interface_residues']:
                print(f"No interface residues found for {design_name}, skipping MPNN optimization")
                return

            # Run MPNN optimization
            if self.settings.advanced.enable_mpnn:
                self._run_mpnn_optimization(
                    design_name, trajectory_pdb, trajectory_relaxed,
                    trajectory_metrics, length, binder_chain,
                    self._motif_positions(trajectory, binder_chain),
                    seed=seed
                )
            else:
                # Try to accept trajectory directly if it passes full design filters
                trajectory_accepted = self._evaluate_trajectory_as_design(
                    design_name, trajectory_pdb, trajectory_relaxed,
                    trajectory_metrics, length, binder_chain, seed=seed
                )

                if trajectory_accepted:
                    print(f"Trajectory {design_name} accepted")
                    self.accepted_designs += 1

        except Exception as e:
            failed = True
            import traceback
            print(f"Error calculating trajectory metrics for {design_name}: {e}")
            traceback.print_exc()
            self._processing_failures += 1
            # One trajectory may fail on its own oddities -- a PDB Rosetta will not
            # score, a degenerate interface -- and a batch should survive that, which is
            # why this is caught at all. A run of them in a row is not that: it is one
            # fault hit repeatedly, and swallowing it meant the design loop kept drawing
            # trajectories that could never be scored. With max_trajectories unset and
            # enable_rejection_check off, which are the defaults, neither termination
            # check can ever be satisfied, so the run held a GPU and printed tracebacks
            # indefinitely and still exited 0. check_n_trajectories guards the
            # equivalent case for rejected trajectories; this is the same failure
            # reached through an exception instead of a gate.
            if self._processing_failures >= self.MAX_CONSECUTIVE_PROCESSING_FAILURES:
                raise RuntimeError(
                    f"{self._processing_failures} trajectories in a row failed during "
                    f"metrics, scoring or MPNN; the last was {design_name}. This is a "
                    f"fault in the run rather than in a trajectory -- see the "
                    f"tracebacks above -- and continuing would spend the rest of the "
                    f"allocation producing nothing."
                ) from e
        finally:
            # A `finally`, because the block above returns early when the trajectory has
            # no interface residues, and a return inside `try` skips whatever follows
            # the handler. The cleanup below therefore ran only for a trajectory that
            # reached MPNN, leaving that one's unrelaxed PDB on disk although
            # remove_unrelaxed_trajectory had asked for it to go. One exit rather than
            # the two there used to be, so this leaked rarely -- not for most
            # trajectories, which an earlier version of this comment claimed.
            #
            # An early return is a normal outcome rather than a fault, so it clears the
            # consecutive-failure counter exactly as a complete pass does. `failed`
            # distinguishes the two, which neither `else` nor sys.exc_info() can do
            # here: `else` does not run on an early return, and the counter has to be
            # cleared on one.
            if not failed:
                self._processing_failures = 0
            if (self.settings.advanced.remove_unrelaxed_trajectory
                    and os.path.exists(trajectory_pdb)):
                os.remove(trajectory_pdb)

    def _calculate_trajectory_metrics(
        self,
        trajectory: Any,
        trajectory_pdb: str,
        trajectory_relaxed: str,
        binder_chain: str,
        length: int
    ) -> dict[str, Any]:
        """Calculate all metrics for a trajectory"""
        # Get AF2 metrics
        trajectory_metrics = copy.deepcopy(trajectory._tmp["best"]["aux"]["log"])
        trajectory_metrics = {
            k: round(v, 2) if isinstance(v, float) else v
            for k, v in trajectory_metrics.items()
        }

        # Calculate clashes
        num_clashes_trajectory = StructureAnalyzer.calculate_clash_score(trajectory_pdb)
        num_clashes_relaxed = StructureAnalyzer.calculate_clash_score(trajectory_relaxed)

        # Secondary structure
        (trajectory_alpha, trajectory_beta, trajectory_loops,
         trajectory_alpha_interface, trajectory_beta_interface, trajectory_loops_interface,
         trajectory_i_plddt, trajectory_ss_plddt) = StructureAnalyzer.calc_ss_percentage(
            trajectory_pdb, self.settings.advanced, binder_chain
        )

        # Interface scores
        (trajectory_interface_scores, trajectory_interface_AA,
         trajectory_interface_residues) = self.scorer.score_interface(
            trajectory_relaxed, binder_chain
        )

        # Anti-hotspot occupancy of the relaxed trajectory, from heavy-atom
        # distances rather than the distogram the loss term acts on. The spec is
        # written against the input PDB, whose numbering the trajectory does not
        # carry, so the input is passed as the reference.
        (anti_hotspot_nres, anti_hotspot_fraction) = StructureAnalyzer.anti_hotspot_occupancy(
            trajectory_relaxed,
            getattr(self.settings.target, 'anti_hotspot_residues', ''),
            target_chains=self.settings.target.chains,
            binder_chain=binder_chain,
            reference_pdb=self.settings.target.starting_pdb
        )

        # Sequence
        trajectory_sequence = trajectory.get_seq(get_best=True)[0]

        # Analyze sequence
        traj_seq_notes = SequenceAnalyzer.validate_design_sequence(
            trajectory_sequence,
            num_clashes_relaxed,
            self.settings.advanced
        )

        # Target RMSD
        print(f'{self.settings.target.starting_pdb=}')
        print(f'{self.settings.target.chains=}')
        trajectory_target_rmsd = StructureAnalyzer.target_pdb_rmsd(
            trajectory_pdb,
            self.settings.target.starting_pdb,
            self.settings.target.chains
        )

        return {
            'af2_metrics': trajectory_metrics,
            'num_clashes_trajectory': num_clashes_trajectory,
            'num_clashes_relaxed': num_clashes_relaxed,
            'alpha': trajectory_alpha,
            'beta': trajectory_beta,
            'loops': trajectory_loops,
            'alpha_interface': trajectory_alpha_interface,
            'beta_interface': trajectory_beta_interface,
            'loops_interface': trajectory_loops_interface,
            'i_plddt': trajectory_i_plddt,
            'ss_plddt': trajectory_ss_plddt,
            'interface_scores': trajectory_interface_scores,
            'interface_AA': trajectory_interface_AA,
            'interface_residues': trajectory_interface_residues,
            'sequence': trajectory_sequence,
            'seq_notes': traj_seq_notes,
            'target_rmsd': trajectory_target_rmsd,
            'anti_hotspot_nres': anti_hotspot_nres,
            'anti_hotspot_fraction': anti_hotspot_fraction,
            # Read off the live log rather than af2_metrics, which is a deepcopy of
            # _tmp["best"]["aux"]["log"] -- the snapshot of the best iteration, taken
            # before the gates ran, so it never carries this key.
            'plddt_tier': trajectory.aux["log"].get("plddt_tier", "standard"),
        }

    def _save_trajectory_statistics(
        self,
        design_name: str,
        metrics: dict[str, Any],
        length: int,
        seed: int,
        helicity_value: float,
        trajectory_time_text: str
    ) -> list[Any]:
        """Save trajectory statistics to CSV and return trajectory data"""
        settings_file = os.path.basename(self.settings.target.design_path)
        filters_file = "filters"  # Would need to track this
        advanced_file = self.settings.advanced.design_algorithm

        af2 = metrics['af2_metrics']
        iface = metrics['interface_scores']

        # Keyed by column name, not by position: DataFrameManager.insert_row
        # orders these against the CSV header and raises if the two disagree.
        # Adding a column is therefore one edit in the label list plus one
        # entry here, and getting it wrong fails loudly instead of silently
        # shifting every value after the insertion point.
        trajectory_row = {
            'Design': design_name,
            'Protocol': self.settings.advanced.design_algorithm,
            'Length': length,
            'Seed': seed,
            'Helicity': helicity_value,
            'Target_Hotspot': self.settings.target.target_hotspot_residues,
            'Sequence': metrics['sequence'],
            'InterfaceResidues': metrics['interface_residues'],
            'pLDDT': af2['plddt'],
            'pTM': af2['ptm'],
            'i_pTM': af2['i_ptm'],
            'pAE': af2['pae'],
            'i_pAE': af2['i_pae'],
            'i_pLDDT': metrics['i_plddt'],
            'ss_pLDDT': metrics['ss_plddt'],
            'Unrelaxed_Clashes': metrics['num_clashes_trajectory'],
            'Relaxed_Clashes': metrics['num_clashes_relaxed'],
            'Binder_Energy_Score': iface['binder_score'],
            'Surface_Hydrophobicity': iface['surface_hydrophobicity'],
            'ShapeComplementarity': iface['interface_sc'],
            'PackStat': iface['interface_packstat'],
            'dG': iface['interface_dG'],
            'dSASA': iface['interface_dSASA'],
            'dG/dSASA': iface['interface_dG_SASA_ratio'],
            'Interface_SASA_%': iface['interface_fraction'],
            'Interface_Hydrophobicity': iface['interface_hydrophobicity'],
            'n_InterfaceResidues': iface['interface_nres'],
            'n_InterfaceHbonds': iface['interface_interface_hbonds'],
            'InterfaceHbondsPercentage': iface['interface_hbond_percentage'],
            'n_InterfaceUnsatHbonds': iface['interface_delta_unsat_hbonds'],
            'InterfaceUnsatHbondsPercentage': iface['interface_delta_unsat_hbonds_percentage'],
            'Interface_Helix%': metrics['alpha_interface'],
            'Interface_BetaSheet%': metrics['beta_interface'],
            'Interface_Loop%': metrics['loops_interface'],
            'Binder_Helix%': metrics['alpha'],
            'Binder_BetaSheet%': metrics['beta'],
            'Binder_Loop%': metrics['loops'],
            'InterfaceAAs': metrics['interface_AA'],
            'Target_RMSD': metrics['target_rmsd'],
            'TrajectoryTime': trajectory_time_text,
            'Notes': metrics['seq_notes'],
            'TargetSettings': settings_file,
            'Filters': filters_file,
            'AdvancedSettings': advanced_file,
            'iptm_score': af2.get('iptm_score'),
            'ipsae_score': af2.get('ipsae_score'),
            'actifptm_score': af2.get('actifptm_score'),
            'Target_AntiHotspot': getattr(self.settings.target, 'anti_hotspot_residues', ''),
            'n_AntiHotspotInterfaceResidues': metrics['anti_hotspot_nres'],
            'AntiHotspotInterfaceFraction': metrics['anti_hotspot_fraction'],
            'clash_rep': af2.get('clash_rep'),
            'tgt_excl': af2.get('tgt_excl'),
            'tgt_anch': af2.get('tgt_anch'),
            'pLDDT_tier': metrics['plddt_tier'],
        }

        DataFrameManager.insert_row(self.trajectory_csv, trajectory_row)
        # Callers expect the row in column order.
        labels = DataFrameManager.generate_dataframe_labels()[0]
        return [trajectory_row[c] for c in labels]

    def _evaluate_trajectory_as_design(
        self,
        design_name: str,
        trajectory_pdb: str,
        trajectory_relaxed: str,
        trajectory_metrics: dict[str, Any],
        length: int,
        binder_chain: str,
        seed: int | None = None
    ) -> bool:
        """
        Evaluate trajectory as a final design by predicting and scoring it.
        If it passes all filters, accept it directly without MPNN.

        Returns:
            bool: True if trajectory was accepted, False otherwise
        """
        print(f"Evaluating trajectory {design_name} as potential final design...")
        eval_time = time.time()

        trajectory_sequence = trajectory_metrics['sequence']
        trajectory_design_name = f"{design_name}_traj"

        # Compile prediction models
        with phase_timer.phase("compile_validation_models", self.trajectory_n, design_name):
            self.predictor.compile_models(
                self.settings.target.starting_pdb,
                self.settings.target.chains,
                trajectory_pdb,
                length,
                self.prediction_models,
                self.multimer_validation,
                seed=seed
            )

        # Predict complex with trajectory sequence
        # predict_binder_complex returns a 3-tuple (stats, pass, filter_failures); the
        # failure counts are already written to the failure CSV inside that call, so the
        # third element is discarded here (unpacking into 2 raised "too many values to
        # unpack (expected 2)" whenever a trajectory reached this no-MPNN acceptance path).
        complex_statistics, pass_af2_filters, _filter_failures = (
            self.predictor.predict_binder_complex(
                trajectory_sequence,
                trajectory_design_name,
                self.settings.target.starting_pdb,
                self.settings.target.chains,
                length,
                trajectory_pdb,
                self.prediction_models,
                self.settings.filters,
                self.failure_csv,
            )
        )

        if not pass_af2_filters:
            print(f"Trajectory {design_name} did not pass AF2 filters in full prediction")
            return False

        # Calculate detailed statistics for each model
        for model_num in self.prediction_models:
            design_pdb = os.path.join(
                self.paths["MPNN"],
                f"{trajectory_design_name}_model{model_num+1}.pdb"
            )
            design_relaxed = os.path.join(
                self.paths["MPNN/Relaxed"],
                f"{trajectory_design_name}_model{model_num+1}.pdb"
            )

            if os.path.exists(design_pdb):
                # Calculate additional metrics
                additional_stats = self._calculate_mpnn_model_stats(
                    design_pdb,
                    design_relaxed,
                    trajectory_pdb,
                    binder_chain
                )

                complex_statistics[model_num + 1].update(additional_stats)

                # Remove unrelaxed if requested
                if self.settings.advanced.remove_unrelaxed_complex:
                    os.remove(design_pdb)

        # Calculate averages
        complex_averages = DataFrameManager.calculate_averages(
            complex_statistics, handle_aa=True
        )

        # Predict binder alone
        binder_statistics = self.predictor.predict_binder_alone(
            trajectory_sequence,
            trajectory_design_name,
            length,
            trajectory_pdb,
            binder_chain,
            self.prediction_models
        )

        # Add binder RMSDs
        for model_num in self.prediction_models:
            binder_pdb = os.path.join(
                self.paths["MPNN/Binder"],
                f"{trajectory_design_name}_model{model_num+1}.pdb"
            )

            if os.path.exists(binder_pdb):
                # 'Binder_RMSD' is present already only when predict_binder_alone
                # recorded a failed alignment. Measuring without superposition would then
                # give the distance between two arbitrarily placed copies.
                if 'Binder_RMSD' not in binder_statistics[model_num + 1]:
                    # Ported from upstream BindCraft 9ad863b: a failed RMSD calculation
                    # should warn and fall back to None rather than crash the batch.
                    rmsd_binder = None
                    try:
                        rmsd_binder = self.scorer.calculate_unaligned_rmsd(
                            trajectory_pdb, binder_pdb, binder_chain, "A"
                        )
                    except Exception as e:
                        print("Warning: unaligned RMSD calculation failed for "
                              f"{binder_pdb}: {e}")
                    binder_statistics[model_num + 1]['Binder_RMSD'] = rmsd_binder

                if self.settings.advanced.remove_binder_monomer:
                    os.remove(binder_pdb)

        binder_averages = DataFrameManager.calculate_averages(binder_statistics)

        # Validate sequence
        seq_notes = SequenceAnalyzer.validate_design_sequence(
            trajectory_sequence,
            complex_averages.get('Relaxed_Clashes', None),
            self.settings.advanced
        )

        eval_end_time = time.time() - eval_time
        phase_timer.record("evaluate_trajectory", eval_end_time,
                           self.trajectory_n, design_name,
                           detail="validation model build, AF2 re-prediction and scoring")
        elapsed_text = self._format_time(eval_end_time)

        # Prepare data for CSV (format as MPNN design with score=0, seqid=100)
        design_data = self._prepare_mpnn_data(
            trajectory_design_name,
            {
                "seq": trajectory_sequence,
                "score": 0.0,
                "seqid": 100.0,
            },  # Trajectory has 100% identity to itself
            complex_statistics,
            complex_averages,
            binder_statistics,
            binder_averages,
            elapsed_text,
            seq_notes,
            length,
        )

        # Insert into MPNN CSV for record keeping
        DataFrameManager.insert_data(self.mpnn_csv, design_data)

        # Check filters using design_labels
        filter_result = self.filter_engine.check_filters(design_data, self.design_labels)

        if filter_result is True:
            print(f"Trajectory {design_name} passed all design filters!")
            self._accept_design(trajectory_design_name, design_data, design_name)
            return True
        print(f"Trajectory {design_name} did not pass design filters")
        print(f"Failed filters: {filter_result}")
        self.filter_engine.update_failure_statistics(filter_result)
        self._reject_design(trajectory_design_name)
        return False

    @staticmethod
    def _designed_binder_length(trajectory, sampled_length: int) -> int:
        """The binder length that was actually built, not the one sampled beforehand.

        Partial hallucination grows the binder from the input chain by terminal extensions
        drawn per trajectory, so the sampled value describes the input and not the design.
        The validation model is built from whatever is returned here, and building it at
        the input length hands it the designed sequence and raises "Incompatible shapes"
        after the optimisation has already succeeded.
        """
        designed = getattr(trajectory, "_binder_len", None)
        if designed is None:
            return int(sampled_length)
        designed = int(designed)
        if designed != int(sampled_length):
            print(f"[length] designed binder is {designed} residues, not the "
                  f"{int(sampled_length)} sampled from the input; using the designed "
                  f"length downstream", flush=True)
        return designed

    def _motif_positions(self, trajectory, binder_chain: str) -> str:
        """Binder positions held fixed by the trajectory, in trajectory-PDB numbering.

        Partial hallucination and binder redesign hold a set of binder positions at the
        input structure's coordinates. ProteinMPNN is otherwise free to rewrite them,
        which would discard the motif the design was built around.

        ``_prep_partial_binder`` records those positions as indices within the binder,
        remapped when terminal extensions or length adjustments change the numbering.
        ``save_pdb`` renumbers each chain from 1, so the PDB residue number is the index
        plus one.

        Returns a comma-separated, chain-prefixed string, empty for de novo design.
        """
        if self.binding_mode not in ('partial', 'binder_redesign'):
            return ""

        mapping = getattr(trajectory, "_region_mapping", None)
        if mapping is not None and len(mapping.get("fixed_positions_new", [])) > 0:
            indices = mapping["fixed_positions_new"]
        else:
            indices = trajectory.opt.get("fix_pos", [])

        if indices is None or len(indices) == 0:
            return ""
        return ",".join(f"{binder_chain}{int(i) + 1}" for i in sorted(int(x) for x in indices))

    def _run_mpnn_optimization(
        self,
        design_name: str,
        trajectory_pdb: str,
        trajectory_relaxed: str,
        trajectory_metrics: dict[str, Any],
        length: int,
        binder_chain: str,
        motif_positions: str = "",
        seed: int | None = None
    ) -> None:
        """Run MPNN sequence optimization and prediction"""
        mpnn_n = 1
        accepted_mpnn = 0
        design_start_time = time.time()

        # Generate MPNN sequences
        _phase_t = time.time()
        mpnn_trajectories = self.mpnn_opt.generate_sequences(
            trajectory_pdb,
            binder_chain,
            trajectory_metrics['interface_residues'],
            length,
            motif_positions,
            seed=seed
        )

        phase_timer.record("mpnn_generate_sequences", time.time() - _phase_t,
                           self.trajectory_n, design_name)
        # Under the file's own lock. Every job in a batch appends to this CSV through a
        # buffered handle, so an unlocked read can land mid-row and raise ParserError --
        # which the handler in _process_trajectory turns into a discarded trajectory and a
        # consecutive-failure tick, after the GPU work is already paid for.
        # SystemValidator.rank_designs takes the same lock to read the same file.
        with _exclusive(self.mpnn_csv):
            existing_mpnn_sequences = set(
                pd.read_csv(self.mpnn_csv, usecols=['Sequence'])['Sequence'].values
            )

        # Filter sequences
        mpnn_sequences = self.mpnn_opt.filter_sequences(
            mpnn_trajectories,
            length,
            existing_mpnn_sequences
        )

        del existing_mpnn_sequences

        if not mpnn_sequences:
            print('Duplicate MPNN designs sampled, skipping trajectory optimisation\n')
            return

        # Optimize beta if needed. A local handed to compile_models, not a write back
        # onto the shared AdvancedSettings: that object outlives the trajectory, so
        # assigning to it left every later trajectory validating at the raised recycle
        # count whether or not its own structure was beta-sheeted.
        num_recycles = self.settings.advanced.num_recycles_validation
        if self.settings.advanced.optimise_beta and float(trajectory_metrics['beta']) > 15:
            num_recycles = self.settings.advanced.optimise_beta_recycles_valid

        # Compile prediction models
        with phase_timer.phase("compile_validation_models", self.trajectory_n, design_name):
            self.predictor.compile_models(
                self.settings.target.starting_pdb,
                self.settings.target.chains,
                trajectory_pdb,
                length,
                self.prediction_models,
                self.multimer_validation,
                seed=seed,
                num_recycles=num_recycles
            )

        # Process each MPNN sequence
        for mpnn_sequence in mpnn_sequences:
            mpnn_design_name = f"{design_name}_mpnn{mpnn_n}"

            # Save FASTA if requested
            self.mpnn_opt.save_sequence_fasta(mpnn_design_name, mpnn_sequence['seq'])

            # Predict and score
            accepted = self._process_mpnn_design(
                mpnn_sequence,
                mpnn_design_name,
                design_name,
                length,
                trajectory_pdb,
                binder_chain,
                mpnn_n
            )

            if accepted:
                accepted_mpnn += 1
                self.accepted_designs += 1

            mpnn_n += 1

            if accepted_mpnn >= self.settings.advanced.max_mpnn_sequences:
                break

        # Report results
        if accepted_mpnn >= 1:
            print(f"Found {accepted_mpnn} MPNN designs passing filters\n")
        else:
            print("No accepted MPNN designs found for this trajectory.\n")

        design_time = time.time() - design_start_time
        print(f"Design and validation took: {self._format_time(design_time)}")

    def _process_mpnn_design(
        self,
        mpnn_sequence: dict[str, Any],
        mpnn_design_name: str,
        design_name: str,
        length: int,
        trajectory_pdb: str,
        binder_chain: str,
        mpnn_n: int
    ) -> bool:
        """Process one MPNN design - predict, score, filter"""
        mpnn_time = time.time()

        # Predict complex
        _phase_t = time.time()
        mpnn_complex_statistics, pass_af2_filters, filter_failures = (
            self.predictor.predict_binder_complex(
                mpnn_sequence["seq"],
                mpnn_design_name,
                self.settings.target.starting_pdb,
                self.settings.target.chains,
                length,
                trajectory_pdb,
                self.prediction_models,
                self.settings.filters,
                self.failure_csv,
            )
        )

        phase_timer.record("mpnn_predict_complex", time.time() - _phase_t,
                           self.trajectory_n, design_name, detail=mpnn_design_name)
        if not pass_af2_filters:
            failure_reasons = ", ".join([f"{k} (failed {v}x)" for k, v in filter_failures.items()])
            print(f"Base AF2 filters not passed for {mpnn_design_name}: {failure_reasons}")
            print("  Skipping interface scoring")
            return False

        _phase_t = time.time()
        # Calculate detailed statistics for each model
        for model_num in self.prediction_models:
            mpnn_design_pdb = os.path.join(
                self.paths["MPNN"],
                f"{mpnn_design_name}_model{model_num+1}.pdb"
            )
            mpnn_design_relaxed = os.path.join(
                self.paths["MPNN/Relaxed"],
                f"{mpnn_design_name}_model{model_num+1}.pdb"
            )

            if os.path.exists(mpnn_design_pdb):
                # Calculate additional metrics
                additional_stats = self._calculate_mpnn_model_stats(
                    mpnn_design_pdb,
                    mpnn_design_relaxed,
                    trajectory_pdb,
                    binder_chain
                )

                mpnn_complex_statistics[model_num + 1].update(additional_stats)

                # Remove unrelaxed if requested
                if self.settings.advanced.remove_unrelaxed_complex:
                    os.remove(mpnn_design_pdb)

        phase_timer.record("mpnn_score_complex", time.time() - _phase_t,
                           self.trajectory_n, design_name, detail=mpnn_design_name)
        # Calculate averages
        mpnn_complex_averages = DataFrameManager.calculate_averages(
            mpnn_complex_statistics, handle_aa=True
        )

        _phase_t = time.time()
        # Predict binder alone
        binder_statistics = self.predictor.predict_binder_alone(
            mpnn_sequence['seq'],
            mpnn_design_name,
            length,
            trajectory_pdb,
            binder_chain,
            self.prediction_models
        )

        phase_timer.record("mpnn_predict_binder_alone", time.time() - _phase_t,
                           self.trajectory_n, design_name, detail=mpnn_design_name)
        # Add binder RMSDs
        for model_num in self.prediction_models:
            mpnn_binder_pdb = os.path.join(
                self.paths["MPNN/Binder"],
                f"{mpnn_design_name}_model{model_num+1}.pdb"
            )

            if os.path.exists(mpnn_binder_pdb):
                # 'Binder_RMSD' is present already only when predict_binder_alone
                # recorded a failed alignment. Measuring without superposition would then
                # give the distance between two arbitrarily placed copies.
                if 'Binder_RMSD' not in binder_statistics[model_num + 1]:
                    # Ported from upstream BindCraft 9ad863b: a failed RMSD calculation
                    # should warn and fall back to None rather than crash the batch.
                    rmsd_binder = None
                    try:
                        rmsd_binder = self.scorer.calculate_unaligned_rmsd(
                            trajectory_pdb, mpnn_binder_pdb, binder_chain, "A"
                        )
                    except Exception as e:
                        print("Warning: unaligned RMSD calculation failed for "
                              f"{mpnn_binder_pdb}: {e}")
                    binder_statistics[model_num + 1]['Binder_RMSD'] = rmsd_binder

                if self.settings.advanced.remove_binder_monomer:
                    os.remove(mpnn_binder_pdb)

        binder_averages = DataFrameManager.calculate_averages(binder_statistics)

        # Validate sequence
        seq_notes = SequenceAnalyzer.validate_design_sequence(
            mpnn_sequence['seq'],
            mpnn_complex_averages.get('Relaxed_Clashes', None),
            self.settings.advanced
        )

        mpnn_end_time = time.time() - mpnn_time
        elapsed_mpnn_text = self._format_time(mpnn_end_time)

        # Prepare data for CSV
        mpnn_data = self._prepare_mpnn_data(
            mpnn_design_name,
            mpnn_sequence,
            mpnn_complex_statistics,
            mpnn_complex_averages,
            binder_statistics,
            binder_averages,
            elapsed_mpnn_text,
            seq_notes,
            length
        )

        # Insert into CSV
        DataFrameManager.insert_data(self.mpnn_csv, mpnn_data)

        # Check filters
        filter_result = self.filter_engine.check_filters(mpnn_data, self.design_labels)

        if filter_result is True:
            print(f"{mpnn_design_name} passed all filters")
            self._accept_design(mpnn_design_name, mpnn_data, design_name)
            return True
        print(f"Unmet filter conditions for {mpnn_design_name}")
        self.filter_engine.update_failure_statistics(filter_result)
        self._reject_design(mpnn_design_name)
        return False

    def _calculate_mpnn_model_stats(
        self,
        mpnn_design_pdb: str,
        mpnn_design_relaxed: str,
        trajectory_pdb: str,
        binder_chain: str
    ) -> dict[str, Any]:
        """Calculate detailed statistics for one MPNN model"""
        # Clashes
        num_clashes_mpnn = StructureAnalyzer.calculate_clash_score(mpnn_design_pdb)
        num_clashes_mpnn_relaxed = StructureAnalyzer.calculate_clash_score(mpnn_design_relaxed)

        # Interface scores
        (mpnn_interface_scores, mpnn_interface_AA,
         _mpnn_interface_residues) = self.scorer.score_interface(mpnn_design_relaxed, binder_chain)

        # Secondary structure
        (mpnn_alpha, mpnn_beta, mpnn_loops,
         mpnn_alpha_interface, mpnn_beta_interface, mpnn_loops_interface,
         mpnn_i_plddt, mpnn_ss_plddt) = StructureAnalyzer.calc_ss_percentage(
            mpnn_design_pdb, self.settings.advanced, binder_chain
        )

        # RMSDs
        rmsd_site = self.scorer.calculate_unaligned_rmsd(
            trajectory_pdb, mpnn_design_pdb, binder_chain, binder_chain
        )
        target_rmsd = StructureAnalyzer.target_pdb_rmsd(
            mpnn_design_pdb,
            self.settings.target.starting_pdb,
            self.settings.target.chains
        )

        return {
            "i_pLDDT": mpnn_i_plddt,
            "ss_pLDDT": mpnn_ss_plddt,
            "Unrelaxed_Clashes": num_clashes_mpnn,
            "Relaxed_Clashes": num_clashes_mpnn_relaxed,
            "Binder_Energy_Score": mpnn_interface_scores["binder_score"],
            "Surface_Hydrophobicity": mpnn_interface_scores["surface_hydrophobicity"],
            "ShapeComplementarity": mpnn_interface_scores["interface_sc"],
            "PackStat": mpnn_interface_scores["interface_packstat"],
            "dG": mpnn_interface_scores["interface_dG"],
            "dSASA": mpnn_interface_scores["interface_dSASA"],
            "dG/dSASA": mpnn_interface_scores["interface_dG_SASA_ratio"],
            "Interface_SASA_%": mpnn_interface_scores["interface_fraction"],
            "Interface_Hydrophobicity": mpnn_interface_scores["interface_hydrophobicity"],
            "n_InterfaceResidues": mpnn_interface_scores["interface_nres"],
            "n_InterfaceHbonds": mpnn_interface_scores["interface_interface_hbonds"],
            "InterfaceHbondsPercentage": mpnn_interface_scores["interface_hbond_percentage"],
            "n_InterfaceUnsatHbonds": mpnn_interface_scores["interface_delta_unsat_hbonds"],
            "InterfaceUnsatHbondsPercentage": mpnn_interface_scores[
                "interface_delta_unsat_hbonds_percentage"
            ],
            "InterfaceAAs": mpnn_interface_AA,
            "Interface_Helix%": mpnn_alpha_interface,
            "Interface_BetaSheet%": mpnn_beta_interface,
            "Interface_Loop%": mpnn_loops_interface,
            "Binder_Helix%": mpnn_alpha,
            "Binder_BetaSheet%": mpnn_beta,
            "Binder_Loop%": mpnn_loops,
            "Hotspot_RMSD": rmsd_site,
            "Target_RMSD": target_rmsd,
        }

    def _prepare_mpnn_data(
        self,
        mpnn_design_name: str,
        mpnn_sequence: dict[str, Any],
        mpnn_complex_statistics: dict[int, dict[str, Any]],
        mpnn_complex_averages: dict[str, Any],
        binder_statistics: dict[int, dict[str, Any]],
        binder_averages: dict[str, Any],
        elapsed_mpnn_text: str,
        seq_notes: str,
        length: int
    ) -> list[Any]:
        """Prepare MPNN data for CSV insertion"""
        settings_file = os.path.basename(self.settings.target.design_path)
        filters_file = "filters"
        advanced_file = self.settings.advanced.design_algorithm

        # Taken from the trajectory that produced this design, not parsed back out of
        # its name. `split('_s')` split on the first '_s', which is inside the target's
        # own name for anything like 'PDL1_scan' or 'IL7Ra_site2': that either raised
        # ValueError mid-run or, for a name like 'target_s2', recorded seed 2 and made
        # the design unreproducible. Helicity was a hardcoded 0.0, so the column was a
        # constant even when random_helicity was sampling it per trajectory.
        seed = self._current_seed
        helicity = self._current_helicity

        # Positional: zipped against core_labels in
        # DataFrameManager.generate_dataframe_labels(). A label added there needs
        # the same label at the same index here, or every column after it shifts.
        statistics_labels = [
            'pLDDT', 'pTM', 'i_pTM', 'actifpTM', 'pAE', 'i_pAE', 'i_pLDDT', 'ss_pLDDT',
            'Unrelaxed_Clashes', 'Relaxed_Clashes', 'Binder_Energy_Score',
            'Surface_Hydrophobicity', 'ShapeComplementarity', 'PackStat', 'dG',
            'dSASA', 'dG/dSASA', 'Interface_SASA_%', 'Interface_Hydrophobicity',
            'n_InterfaceResidues', 'n_InterfaceHbonds', 'InterfaceHbondsPercentage',
            'n_InterfaceUnsatHbonds', 'InterfaceUnsatHbondsPercentage',
            'Interface_Helix%', 'Interface_BetaSheet%', 'Interface_Loop%',
            'Binder_Helix%', 'Binder_BetaSheet%', 'Binder_Loop%', 'InterfaceAAs',
            'Hotspot_RMSD', 'Target_RMSD'
        ]

        mpnn_data = [
            mpnn_design_name, self.settings.advanced.design_algorithm, length,
            seed, helicity, self.settings.target.target_hotspot_residues,
            mpnn_sequence['seq'], '', mpnn_sequence['score'], mpnn_sequence['seqid']
        ]

        # Add complex statistics
        for label in statistics_labels:
            mpnn_data.append(mpnn_complex_averages.get(label))
            for model in range(1, 6):
                mpnn_data.append(mpnn_complex_statistics.get(model, {}).get(label, None))

        # Add binder statistics
        for label in ['pLDDT', 'pTM', 'pAE', 'Binder_RMSD']:
            mpnn_data.append(binder_averages.get(label))
            for model in range(1, 6):
                mpnn_data.append(binder_statistics.get(model, {}).get(label, None))

        mpnn_data.extend([elapsed_mpnn_text, seq_notes, settings_file, filters_file, advanced_file])

        return mpnn_data

    def _accept_design(self, mpnn_design_name: str, mpnn_data: list[Any], design_name: str) -> None:
        """Accept a design - copy files and update CSVs"""
        # Best model by pLDDT, resolved by column NAME. These were the literal indices
        # 11..16, which silently tracked the order of the list built in
        # _prepare_mpnn_data: reordering a label there passes insert_data's length check
        # (its docstring says so) and would then have chosen the best model by a
        # different metric and delivered the wrong PDB.
        plddt_values = {}
        for model in range(1, 6):
            value = mpnn_data[self.design_labels.index(f"{model}_pLDDT")]
            if value is not None:
                plddt_values[model] = value

        if not plddt_values:
            # Reachable only if every model's statistics are missing, which the filters
            # now reject (see FilterEngine.check_filters). Raise rather than let max()
            # fail on an empty sequence: the design is already in mpnn_design_stats.csv
            # and counted as passing, so dropping it silently leaves the accepted count
            # and the Accepted/ folder disagreeing.
            raise ValueError(
                f"{mpnn_design_name} passed the filters with no pLDDT on any model"
            )

        best_model_number = max(plddt_values, key=plddt_values.get)

        best_model_pdb = os.path.join(
            self.paths["MPNN/Relaxed"],
            f"{mpnn_design_name}_model{best_model_number}.pdb"
        )

        # Files first, then the row. Another task counts Accepted/ by filename and ranks
        # what it finds, so a row that names a design whose files are not there yet is a
        # design the rerank drops silently. copy_accepted_files makes the copy, which
        # this method used to duplicate immediately beforehand.
        FileManager.copy_accepted_files(
            design_name,
            best_model_pdb,
            self.paths,
            self.settings.advanced
        )

        # Insert into final CSV
        final_data = ['', *mpnn_data]
        DataFrameManager.insert_data(self.final_csv, final_data)

    def _reject_design(self, mpnn_design_name: str) -> None:
        """Reject a design - copy to Rejected folder"""
        # Find any model to copy to rejected
        for model_num in self.prediction_models:
            pdb_file = os.path.join(
                self.paths["MPNN/Relaxed"],
                f"{mpnn_design_name}_model{model_num+1}.pdb"
            )
            if os.path.exists(pdb_file):
                shutil.copy(pdb_file, self.paths["Rejected"])
                break

    def _finalize_pipeline(self) -> None:
        """Rank whatever was accepted, then print statistics."""
        # check_accepted_designs ranks only when the accepted count reaches
        # number_of_final_designs, so a run stopped by max_trajectories or by the
        # acceptance-rate monitor -- or one that simply ran out of work -- used to end with
        # an empty Accepted/Ranked and a blank Rank column, while the closing banner still
        # told the user to read both. rank_designs is idempotent, so a run that already
        # ranked pays for one relist here.
        accepted = [
            f for f in os.listdir(self.paths["Accepted"])
            if f.endswith('.pdb') and not f.startswith('.')
        ]
        if accepted:
            SystemValidator.rank_designs(
                self.paths, self.mpnn_csv, self.final_labels, self.final_csv,
                self.settings.advanced, self.design_labels)

        elapsed_time = time.time() - self.script_start_time
        elapsed_text = self._format_time(elapsed_time)

        print(
            f"\nFinished all designs. Script execution for {self.trajectory_n} "
            f"trajectories took: {elapsed_text}"
        )

        # Print filter summary
        if self.filter_engine:
            self.filter_engine.print_filter_summary()

    def _save_starting_stats(self) -> None:
        """Score the starting input structure with AF2 and Rosetta into starting.csv."""
        from colabdesign import clear_mem, mk_afdesign_model
        from colabdesign.shared.utils import copy_dict

        if os.path.exists(self.starting_csv):
            print("starting.csv already exists, skipping starting stats calculation")
            return

        binder_chain = self.settings.target.binder_chain
        if not binder_chain:
            print(
                "No binder_chain set; skipping starting stats (no existing binder in starting PDB)"
            )
            return

        starting_pdb = self.settings.target.starting_pdb
        target_chains = self.settings.target.chains
        print(f"\nCalculating starting stats for {os.path.basename(starting_pdb)}...")

        # Extract binder sequence and length from the starting PDB
        aa_map = {
            'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
            'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
            'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
            'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
        }
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("start", starting_pdb)
        binder_sequence = ""
        for model in structure:
            for chain in model:
                if chain.id == binder_chain:
                    for res in chain.get_residues():
                        hetflag, _, _ = res.id
                        if not hetflag.strip() and res.get_resname() in aa_map:
                            binder_sequence += aa_map[res.get_resname()]
            break
        length = len(binder_sequence)

        if length == 0:
            print(
                f"Could not extract binder sequence from chain {binder_chain}; "
                "skipping starting stats"
            )
            return

        print(f"  Binder chain {binder_chain}: {length} residues")

        # Run AF2 prediction on the starting complex (one model only)
        clear_mem()
        af_model = mk_afdesign_model(
            protocol="binder",
            debug=False,
            data_dir=self.settings.advanced.af_params_dir,
            use_multimer=self.multimer_validation,
            num_recycles=self.settings.advanced.num_recycles_validation,
            use_initial_guess=True,
            use_initial_atom_pos=False,
        )
        af_model.prep_inputs(
            pdb_filename=starting_pdb,
            chain=target_chains,
            binder_chain=binder_chain,
            binder_len=length,
            use_binder_template=True,
            rm_target_seq=self.settings.advanced.rm_template_seq_predict,
            rm_target_sc=self.settings.advanced.rm_template_sc_predict,
            rm_template_ic=False,
        )
        model_num = self.prediction_models[0]
        af_model.predict(
            seq=binder_sequence,
            models=[model_num],
            num_recycles=self.settings.advanced.num_recycles_validation,
            verbose=False,
        )
        prediction_metrics = copy_dict(af_model.aux["log"])
        af2_metrics = {
            'plddt': round(prediction_metrics['plddt'], 2),
            'ptm':   round(prediction_metrics['ptm'], 2),
            'i_ptm': round(prediction_metrics['i_ptm'], 2),
            'pae':   round(prediction_metrics['pae'], 2),
            'i_pae': round(prediction_metrics['i_pae'], 2),
        }

        # Save predicted PDB for structural / Rosetta scoring
        starting_pred_pdb = os.path.join(self.settings.target.design_path, 'starting_predicted.pdb')
        starting_relaxed_pdb = os.path.join(
            self.settings.target.design_path, "starting_relaxed.pdb"
        )
        af_model.save_pdb(starting_pred_pdb)
        clear_mem()

        self.scorer.relax_structure(starting_pred_pdb, starting_relaxed_pdb)

        num_clashes = StructureAnalyzer.calculate_clash_score(starting_pred_pdb)
        num_clashes_relaxed = StructureAnalyzer.calculate_clash_score(starting_relaxed_pdb)

        (alpha, beta, loops,
         alpha_interface, beta_interface, loops_interface,
         i_plddt, ss_plddt) = StructureAnalyzer.calc_ss_percentage(
            starting_pred_pdb, self.settings.advanced, binder_chain
        )

        (interface_scores, interface_AA,
         interface_residues) = self.scorer.score_interface(starting_relaxed_pdb, binder_chain)

        target_rmsd = StructureAnalyzer.target_pdb_rmsd(
            starting_pred_pdb,
            self.settings.target.starting_pdb,
            self.settings.target.chains,
        )

        seq_notes = SequenceAnalyzer.validate_design_sequence(
            binder_sequence, num_clashes_relaxed, self.settings.advanced
        )

        design_name = f"starting_{os.path.splitext(os.path.basename(starting_pdb))[0]}"
        settings_file = os.path.basename(self.settings.target.design_path)
        advanced_file = self.settings.advanced.design_algorithm

        # Keyed by column name and written with insert_row, not a positional list through
        # insert_data. trajectory_labels has gained seven columns since that list was last
        # touched -- the anti-hotspot trio, clash_rep, tgt_excl, tgt_anch and pLDDT_tier --
        # so the row carried 47 values against a 54-column header and insert_data's length
        # check refused it: save_starting_stats raised ValueError and killed the run, after
        # paying for the AF2 prediction and the relax above. insert_row orders values
        # against the header on disk and names any column that is missing, so the next
        # column added here fails loudly at the one place that has to change.
        starting_row = {
            'Design': design_name,
            'Protocol': self.settings.advanced.design_algorithm,
            'Length': length,
            'Seed': 0,
            'Helicity': 0.0,
            'Target_Hotspot': self.settings.target.target_hotspot_residues,
            'Sequence': binder_sequence,
            'InterfaceResidues': interface_residues,
            'pLDDT': af2_metrics['plddt'],
            'pTM': af2_metrics['ptm'],
            'i_pTM': af2_metrics['i_ptm'],
            'pAE': af2_metrics['pae'],
            'i_pAE': af2_metrics['i_pae'],
            'i_pLDDT': i_plddt,
            'ss_pLDDT': ss_plddt,
            'Unrelaxed_Clashes': num_clashes,
            'Relaxed_Clashes': num_clashes_relaxed,
            'Binder_Energy_Score': interface_scores['binder_score'],
            'Surface_Hydrophobicity': interface_scores['surface_hydrophobicity'],
            'ShapeComplementarity': interface_scores['interface_sc'],
            'PackStat': interface_scores['interface_packstat'],
            'dG': interface_scores['interface_dG'],
            'dSASA': interface_scores['interface_dSASA'],
            'dG/dSASA': interface_scores['interface_dG_SASA_ratio'],
            'Interface_SASA_%': interface_scores['interface_fraction'],
            'Interface_Hydrophobicity': interface_scores['interface_hydrophobicity'],
            'n_InterfaceResidues': interface_scores['interface_nres'],
            'n_InterfaceHbonds': interface_scores['interface_interface_hbonds'],
            'InterfaceHbondsPercentage': interface_scores['interface_hbond_percentage'],
            'n_InterfaceUnsatHbonds': interface_scores['interface_delta_unsat_hbonds'],
            'InterfaceUnsatHbondsPercentage': interface_scores[
                'interface_delta_unsat_hbonds_percentage'
            ],
            'Interface_Helix%': alpha_interface,
            'Interface_BetaSheet%': beta_interface,
            'Interface_Loop%': loops_interface,
            'Binder_Helix%': alpha,
            'Binder_BetaSheet%': beta,
            'Binder_Loop%': loops,
            'InterfaceAAs': interface_AA,
            'Target_RMSD': target_rmsd,
            'TrajectoryTime': "0 hours, 0 minutes, 0 seconds",
            'Notes': seq_notes,
            'TargetSettings': settings_file,
            'Filters': "filters",
            'AdvancedSettings': advanced_file,
            # Read off the prediction log, not af2_metrics: that dict is built from five
            # named keys and never carries these three, so the columns came out empty
            # whatever the run had registered.
            'iptm_score': prediction_metrics.get('iptm_score'),
            'ipsae_score': prediction_metrics.get('ipsae_score'),
            'actifptm_score': prediction_metrics.get('actifptm_score'),
            'Target_AntiHotspot': getattr(self.settings.target, 'anti_hotspot_residues', ''),
            # The rest of the header belongs to a trajectory rather than to an input
            # structure: the occupancy is measured in the trajectory's own numbering, and
            # the three steric values come from loss terms only a trajectory registers.
            # None rather than 0, because every one of them is lower-is-better.
            'n_AntiHotspotInterfaceResidues': None,
            'AntiHotspotInterfaceFraction': None,
            'clash_rep': None,
            'tgt_excl': None,
            'tgt_anch': None,
            'pLDDT_tier': 'standard',
        }

        DataFrameManager.create_dataframe(self.starting_csv, self.trajectory_labels)
        DataFrameManager.insert_row(self.starting_csv, starting_row)

        print(f"Starting stats saved to {self.starting_csv}")
        print(f"  pLDDT={af2_metrics['plddt']}, i_pTM={af2_metrics['i_ptm']}, "
              f"dG={interface_scores['interface_dG']}")

    def _check_model(self) -> None:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("struct", self.settings.target.starting_pdb)

        for model in structure:
            print(f"Model: {model.id}")
            for chain in model:
                print(f" Chain: {chain.id!r}")
                residues = []
                for res in chain.get_residues():
                    hetflag, resseq, icode = res.id
                    if hetflag.strip():  # skip HETATM unless you want them
                        continue
                    residues.append((resseq, icode, res.get_resname()))
                if residues:
                    # The full numbering used to be printed here, which is a line of
                    # several hundred numbers per chain at the top of every run's log.
                    print(f"  {len(residues)} residues, numbered "
                          f"{residues[0][0]}-{residues[-1][0]}")
                    print("  First 10 residues:", residues[:10])

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format time in hours, minutes, seconds"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours} hours, {minutes} minutes, {secs} seconds"
