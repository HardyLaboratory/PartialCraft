"""Validation utilities for BindCraft"""

import os
import subprocess

import numpy as np

#: What the dynamic loader prints when it cannot start a binary. It writes these to
#: stderr and exits 127 whatever the program itself would have done, so they are the
#: only reliable signal that an exec failed for want of a library.
_LOADER_ERRORS = (
    "error while loading shared libraries",
    "cannot open shared object file",
)


class SystemValidator:
    """Validates system requirements and settings"""

    @staticmethod
    def check_helper_binaries(advanced_settings) -> None:
        """Refuse a run whose helper binaries cannot start.

        PyRosetta execs two prebuilt binaries out of ``functions/`` rather than linking
        them: ``DAlphaBall.gcc``, for the alpha-sphere surface areas the
        ``BuriedUnsatHbonds`` filter in ``score_interface`` needs, and ``dssp``, for
        secondary structure. Rosetta does not check whether the exec worked. It parses
        the empty output, prints ``DALPHABALL output nan at index 18446744073709551496``
        -- an unsigned underflow from reading nothing at all -- and calls
        ``utility_exit``, which reaches Python as a ``RuntimeError`` carrying no message.

        That lands in the broad handler in ``_process_trajectory``, so each trajectory is
        thrown away *after* being designed and relaxed: no row reaches
        trajectory_stats.csv, ProteinMPNN never runs, and the run exits 0 having produced
        nothing. The consecutive-failure counter ends it after 20 trajectories, which on
        a GPU queue is about an hour of an allocation spent on a fault visible in two
        seconds.

        Seen in the PartialCraft Apptainer image on 2026-12-01: ``libgfortran.so.5``
        ships inside the conda environment, the container's ``LD_LIBRARY_PATH`` does not
        include that directory, and the loader therefore cannot find a library that is
        sitting in the image. Appending
        ``/opt/conda/envs/BindCraft/lib`` to ``LD_LIBRARY_PATH`` fixes it.

        Existence is not the test and neither is the executable bit: that file was
        present, executable and unusable. The only question worth asking is whether the
        thing starts, so this runs it.

        Raises:
            ValueError: naming the binary, the setting that points at it and what the
                loader could not find.
        """
        # Which binaries get exec'd depends on the scoring engine. PyRosetta mode execs
        # DAlphaBall.gcc and dssp. Free mode never calls packstat, so DAlphaBall is
        # unused, but it execs sc and FASPR, and a missing sc is worse than a crash: the
        # substitute returns the constant 0.70, above the default ShapeComplementarity
        # threshold, so every design passes a filter nothing measured.
        checks = [("dssp", advanced_settings.dssp_path, "dssp_path")]
        if getattr(advanced_settings, "use_pyrosetta", True):
            checks.insert(0, ("DAlphaBall.gcc", advanced_settings.dalphaball_path,
                              "dalphaball_path"))
        else:
            functions_dir = os.path.dirname(advanced_settings.dssp_path or "") or \
                os.path.join(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__)))), "functions")
            for binary, env_vars in (
                ("sc", ("SC_RS_BIN", "SC_BIN")),
                ("FASPR", ("FASPR_BIN",)),
            ):
                override = next(
                    (os.environ.get(var) for var in env_vars if os.environ.get(var)),
                    None,
                )
                checks.append((binary, override or os.path.join(functions_dir, binary),
                               "the PyRosetta-free scoring binaries"))

        for name, path, setting in checks:
            if not path:
                continue

            try:
                # No arguments: both print usage and stop, which is all that needs to
                # happen. stdin is closed so neither can wait on input, and a binary
                # that times out has started, which is the only thing being tested.
                result = subprocess.run(
                    [path],
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                continue
            except OSError as exc:
                raise ValueError(
                    f"{name} cannot be run ({type(exc).__name__}: {exc}). PyRosetta "
                    f"execs it during interface scoring, so every trajectory would be "
                    f"designed, relaxed and then discarded. It is {path!r}, from the "
                    f"{setting} setting."
                ) from exc

            output = (result.stderr or "") + (result.stdout or "")
            if any(message in output for message in _LOADER_ERRORS):
                raise ValueError(
                    f"{name} is present but cannot start: {output.strip().splitlines()[0]}\n"
                    f"  binary : {path} (from the {setting} setting)\n"
                    f"PyRosetta execs it during interface scoring, and Rosetta does not "
                    f"notice a failed exec -- it reads the empty output as nan and exits, "
                    f"which discards every trajectory after it has been designed and "
                    f"relaxed, writes no rows and still returns 0.\n"
                    f"Inside a container the library is usually in the conda environment "
                    f"and missing from the loader path; adding that directory to "
                    f"LD_LIBRARY_PATH is the fix, for example "
                    f"LD_LIBRARY_PATH=/opt/conda/envs/BindCraft/lib:$LD_LIBRARY_PATH."
                )

    @staticmethod
    def check_jax_gpu() -> bool:
        """
        Check if JAX-capable GPU is available

        Returns:
            True if GPU available, False otherwise
        """
        # Imported here, not at module scope. src/utils/__init__ imports this module, so a
        # top-level import put jax in the way of every other util: DataFrameManager, the
        # ranking and the phase timer all became unimportable without it, which is why four
        # test suites could only be collected on a machine with jax installed -- and why one
        # of them passed in CI solely because an unrelated suite had left a stub module
        # named "jax" in sys.modules. Only this method needs the real thing.
        import jax

        devices = jax.devices()
        has_accel = any(
            str(getattr(device, "platform", "")).lower() in {"gpu", "cuda", "tpu", "metal"}
            for device in devices
        )

        if not has_accel:
            print("No GPU device found, terminating.")
            return False
        print("Available accelerators:")
        for i, device in enumerate(devices):
            print(f"{device.device_kind}{i + 1}: {device.platform}")
        return True

    @staticmethod
    def trajectory_limit_is_unset(max_trajectories) -> bool:
        """Whether ``max_trajectories`` means "no limit".

        ``False`` is the sentinel every shipped advanced config uses, but the dataclass
        default is None, so a settings file that simply leaves the key out used to reach
        ``len(...) >= None`` and raise TypeError on the first loop iteration -- after a
        GPU was allocated and PyRosetta had started. README.md tells users a settings
        file only needs the keys it changes, so both are accepted.

        Tested by identity, never with ``in (False, None)``: ``0 == False`` in Python, so
        an explicit ``max_trajectories: 0`` matched that tuple and read as "no limit" --
        the opposite of what anyone writing a zero means, and an unbounded run holding a
        GPU to walltime. A zero is a real limit and stops the run at once.
        """
        return max_trajectories is False or max_trajectories is None

    @staticmethod
    def check_n_trajectories(design_paths, max_trajectories) -> bool:
        """
        Check if maximum number of trajectories reached

        Args:
            design_paths: DesignPaths object
            max_trajectories: Maximum allowed trajectories

        Returns:
            True if max reached, False otherwise
        """
        # Count every trajectory ATTEMPTED, not just the ones that survived.
        # A trajectory rejected by the quality gate is written to Clashing or
        # LowConfidence and never appears in Relaxed, so counting Relaxed alone
        # means a rejected attempt does not count towards max_trajectories. If a
        # run's trajectories are all rejected, neither this check nor
        # check_accepted_designs can ever be satisfied and _run_design_loop spins
        # forever -- one core at 100%, GPU held and idle, no output. Observed on
        # 8 of 8 hosts of a fleet run on 2026-08-07, where every item ran a single
        # trajectory at a pinned seed, so a rejection could not be escaped by
        # redrawing. The harness already counts the union this way when it decides
        # whether a task is finished (harness/array.sbatch).
        n_trajectories = set()
        for sub in ("Trajectory/Relaxed", "Trajectory/Clashing",
                    "Trajectory/LowConfidence"):
            try:
                entries = os.listdir(design_paths[sub])
            except (KeyError, FileNotFoundError):
                continue
            n_trajectories.update(
                f for f in entries if f.endswith('.pdb') and not f.startswith('.')
            )

        if SystemValidator.trajectory_limit_is_unset(max_trajectories):
            return False

        if len(n_trajectories) >= max_trajectories:
            print(
                f"Target number of {len(n_trajectories)} trajectories reached, "
                "stopping execution..."
            )
            return True
        return False

    @staticmethod
    def check_accepted_designs(
        design_paths,
        mpnn_csv: str,
        final_labels: list,
        final_csv: str,
        advanced_settings,
        target_settings,
        design_labels: list
    ) -> bool:
        """Whether the run has enough accepted designs, ranking them if it has.

        The ranking itself is :meth:`rank_designs`, which ``_finalize_pipeline`` also
        calls, so a run that stops for any other reason still produces one.

        Returns:
            True if target reached, False otherwise
        """
        accepted_binders = [
            f for f in os.listdir(design_paths["Accepted"])
            if f.endswith('.pdb') and not f.startswith('.')
        ]

        if len(accepted_binders) >= target_settings.number_of_final_designs:
            print(f"Target number {len(accepted_binders)} of designs reached! Reranking...")
            SystemValidator.rank_designs(
                design_paths, mpnn_csv, final_labels, final_csv,
                advanced_settings, design_labels)
            return True

        return False

    @staticmethod
    def rank_designs(
        design_paths,
        mpnn_csv: str,
        final_labels: list,
        final_csv: str,
        advanced_settings,
        design_labels: list
    ) -> None:
        """Rank every accepted design into Accepted/Ranked and rewrite ``final_csv``.

        Split out of :meth:`check_accepted_designs` so that it is reachable on every exit
        from the design loop. It used to run only when the accepted count reached
        ``number_of_final_designs``, so a run that stopped for any other reason --
        ``max_trajectories``, the acceptance-rate monitor, or simply finishing its loop --
        left ``Accepted/Ranked`` empty and every ``Rank`` cell blank, while the closing
        banner still told the user to read both. ``_finalize_pipeline`` calls this too.

        Idempotent: it clears ``Accepted/Ranked`` and rebuilds it from one snapshot taken
        under the lock, so a second call after the target was already reached costs a
        relist and produces the same ranking.
        """
        import contextlib
        import shutil

        import pandas as pd

        from .dataframe_manager import _exclusive, _write_atomic


        # Every job in the batch reaches this on the same loop iteration once the
        # shared Accepted/ folder crosses the threshold, and _run_design_loop
        # catches nothing from here. Unserialised, three things went wrong: two
        # jobs both listed Accepted/Ranked and the second's os.remove raised
        # FileNotFoundError, failing a job that had run correctly for hours; two
        # jobs wrote the same {rank}_{name}.pdb at once; and final_df.to_csv
        # replaced the whole of final_design_stats.csv with no lock, discarding
        # every row insert_data had appended since this job's read.
        with _exclusive(final_csv):
            # Re-list under the lock so the ranking works from one snapshot.
            # Sorted because the loop below breaks on the first filename matching
            # a row, so with several {design}_model{N}.pdb for one design,
            # directory order would decide which model is delivered as
            # {rank}_{name}.pdb.
            accepted_binders = sorted(
                f for f in os.listdir(design_paths["Accepted"])
                if f.endswith('.pdb') and not f.startswith('.')
            )

            # Clear Ranked folder. Another job may have cleared it first.
            for f in os.listdir(design_paths["Accepted/Ranked"]):
                with contextlib.suppress(FileNotFoundError):
                    os.remove(os.path.join(design_paths["Accepted/Ranked"], f))

            # Load and sort designs. mergesort because pandas' default quicksort
            # is unstable and Average_i_pTM is rounded to 2 dp, so ties are
            # common and their rank order would otherwise vary between runs over
            # identical data.
            # Under mpnn_csv's OWN lock: the enclosing block holds final_csv's, which
            # excludes nothing here, and insert_data appends this file through a
            # buffered handle, so a reader can land mid-row and get either a
            # ParserError or a row with NaN-padded trailing fields.
            with _exclusive(mpnn_csv):
                design_df = pd.read_csv(mpnn_csv)
            design_df = design_df.sort_values(
                'Average_i_pTM', ascending=False, kind='mergesort')

            # Collected and built once at the end. Concatenating a one-row frame per
            # design copied the whole table each time, and pandas now warns that the
            # dtypes of such a concat against an empty frame are about to change.
            rows = []
            rank = 1
            for _, row in design_df.iterrows():
                for binder in accepted_binders:
                    binder_name, model = binder.rsplit('_model', 1)
                    if binder_name == row['Design']:
                        row_data = {
                            'Rank': rank,
                            **{label: row[label] for label in design_labels},
                        }
                        rows.append(row_data)

                        old_path = os.path.join(design_paths["Accepted"], binder)
                        new_path = os.path.join(
                            design_paths["Accepted/Ranked"],
                            f"{rank}_{binder_name}_model{model.rsplit('.', 1)[0]}.pdb"
                        )
                        shutil.copyfile(old_path, new_path)

                        rank += 1
                        break

            # Accepted/ is counted by filename to decide the run is finished, but a row
            # is only emitted for an accepted PDB whose Design appears in mpnn_csv. Lose
            # a row, or leave an accepted PDB from an earlier campaign in the folder, and
            # that design vanishes from final_design_stats.csv and Accepted/Ranked while
            # "Target number of designs reached!" still prints. Say so instead.
            known_designs = set(design_df['Design'])
            unranked = sorted(
                binder for binder in accepted_binders
                if binder.rsplit('_model', 1)[0] not in known_designs
            )
            if unranked:
                print(
                    f"WARNING: {len(unranked)} file(s) in Accepted/ have no row in "
                    f"{os.path.basename(mpnn_csv)}, so they are counted towards the "
                    f"target but are absent from the ranking and from "
                    f"{os.path.basename(final_csv)}: {', '.join(unranked)}"
                )

            final_df = pd.DataFrame(rows, columns=final_labels)

            # Renamed over the target rather than truncated in place, so a
            # walltime kill here cannot leave the file the user is told to read
            # zero bytes or half written.
            _write_atomic(final_df, final_csv)

            # Inside the lock. zip_and_empty_folder removes each file once it is in
            # the archive, and ZipFile rewrites the central directory on close, so
            # two jobs zipping at once produce an archive listing only one job's
            # files while the other job's files are already deleted -- unrecoverable.
            from .file_manager import FileManager
            if advanced_settings.zip_animations:
                FileManager.zip_and_empty_folder(
                    design_paths["Trajectory/Animation"], '.html')
            if advanced_settings.zip_plots:
                FileManager.zip_and_empty_folder(design_paths["Trajectory/Plots"], '.png')

    @staticmethod
    def load_helicity(advanced_settings, rng=None) -> float:
        """
        Load or sample helicity value

        Args:
            advanced_settings: AdvancedSettings object
            rng: Generator the random_helicity draw comes from. The run's private
                trajectory generator, when ``run_seed`` set one up, so that an A/B
                arm matched on seeds is matched on helicity too -- helicity is a live
                loss weight, and drawing it from numpy's global generator left it
                unmatched. None keeps the global generator, which is what an
                unseeded campaign wants.

        Returns:
            Helicity value
        """
        if advanced_settings.random_helicity:
            draw = np.random if rng is None else rng
            return round(draw.uniform(-3, 1), 2)
        if advanced_settings.weights_helicity != 0:
            return advanced_settings.weights_helicity
        return 0.0

    @staticmethod
    def check_acceptance_rate(
        trajectory_n: int,
        accepted_designs: int,
        start_monitoring: int,
        acceptance_rate: float
    ) -> bool:
        """
        Check if acceptance rate meets threshold

        Args:
            trajectory_n: Current trajectory number
            accepted_designs: Number of accepted designs
            start_monitoring: When to start monitoring
            acceptance_rate: Required acceptance rate

        Returns:
            True if rate acceptable, False otherwise
        """
        if trajectory_n >= start_monitoring:
            current_rate = accepted_designs / trajectory_n
            if current_rate < acceptance_rate:
                print("The ratio of successful designs is lower than defined acceptance rate!")
                print("Consider changing your design settings!")
                print("Script execution stopping...")
                return False
        return True
