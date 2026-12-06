"""DataFrame management for tracking design statistics"""

import contextlib
import csv
import fcntl
import json
import os
import tempfile
from typing import Any

import pandas as pd

#: Set once the first time a lock could not be taken, so the warning below is printed
#: once per process rather than on every CSV write.
_LOCK_WARNING_SHOWN = False


def _warn_lock_unavailable(csv_file: str, reason: str) -> None:
    """Say once that writes are proceeding unserialised.

    Losing the lock keeps the files parseable -- ``_write_atomic`` still replaces them in
    one step -- but ``update_failures`` is a read-modify-write, so concurrent increments
    are lost. Silence there means trusting counts that are quietly low.
    """
    global _LOCK_WARNING_SHOWN
    if _LOCK_WARNING_SHOWN:
        return
    _LOCK_WARNING_SHOWN = True
    print(f"WARNING: cannot lock {os.path.basename(csv_file)} ({reason}); CSV updates in "
          "this process are NOT serialised against other jobs, so filter failure counts "
          "may come out low. Files stay readable. This is printed once.", flush=True)


@contextlib.contextmanager
def _exclusive(csv_file: str):
    """Serialise a read-modify-write of ``csv_file`` against other processes.

    A batch of jobs is normally pointed at one ``design_path``, so every job in
    the batch writes these CSVs at the same time. The lock is held on a sidecar
    file rather than on the CSV itself, because :func:`_write_atomic` replaces
    the CSV inode and a lock held on the old inode would guard nothing.

    ``flock`` is released by the kernel when the holder dies, so a job killed at
    walltime -- the usual way these jobs end -- cannot strand the lock. A
    filesystem without ``flock`` support degrades to no mutual exclusion, which
    is still safe against the truncation crash thanks to the atomic replace.
    """
    try:
        lock = open(f"{csv_file}.lock", 'w')  # noqa: SIM115 - closed in the finally below
    except OSError as exc:
        _warn_lock_unavailable(csv_file, f"{type(exc).__name__}: {exc}")
        yield
        return
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as exc:
            _warn_lock_unavailable(csv_file, f"flock unsupported: {exc}")
        yield
    finally:
        lock.close()


def _replacement_mode(csv_file: str) -> int:
    """Permissions a replacement of ``csv_file`` should carry.

    ``mkstemp`` creates 0600, but these outputs are read by the rest of the
    project group, so replacing a file must not quietly make it private. Keep
    the mode the file already had, falling back to what a normal create would
    have produced.
    """
    try:
        return os.stat(csv_file).st_mode & 0o7777
    except OSError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


def _write_atomic(df: pd.DataFrame, csv_file: str) -> None:
    """Replace ``csv_file`` with ``df`` in a single step.

    ``DataFrame.to_csv`` truncates before it writes, which leaves a window where
    the file is zero bytes. A concurrent reader that lands in that window fails
    with ``EmptyDataError``. Renaming a fully written neighbour over the target
    means a reader sees either the old file or the new one, never a partial one.
    """
    directory = os.path.dirname(os.path.abspath(csv_file))
    mode = _replacement_mode(csv_file)
    handle, temporary = tempfile.mkstemp(dir=directory, prefix='.tmp-', suffix='.csv')
    try:
        with os.fdopen(handle, 'w') as file:
            df.to_csv(file, index=False)
            # Same pairing as FileManager.clean_pdb: without the fsync a node failure or
            # a hard preemption can leave the renamed file present and zero-length, and
            # _update_failures then dies on a bare read_csv.
            file.flush()
            os.fsync(file.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, csv_file)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


class DataFrameManager:
    """Manages CSV dataframes for tracking design progress and statistics"""

    @staticmethod
    def generate_dataframe_labels():
        """Generate column labels for all dataframes"""
        # Trajectory labels
        trajectory_labels = [
            'Design', 'Protocol', 'Length', 'Seed', 'Helicity', 'Target_Hotspot',
            'Sequence', 'InterfaceResidues', 'pLDDT', 'pTM', 'i_pTM', 'pAE', 'i_pAE',
            'i_pLDDT', 'ss_pLDDT', 'Unrelaxed_Clashes', 'Relaxed_Clashes',
            'Binder_Energy_Score', 'Surface_Hydrophobicity', 'ShapeComplementarity',
            'PackStat', 'dG', 'dSASA', 'dG/dSASA', 'Interface_SASA_%',
            'Interface_Hydrophobicity', 'n_InterfaceResidues', 'n_InterfaceHbonds',
            'InterfaceHbondsPercentage', 'n_InterfaceUnsatHbonds',
            'InterfaceUnsatHbondsPercentage', 'Interface_Helix%', 'Interface_BetaSheet%',
            'Interface_Loop%', 'Binder_Helix%', 'Binder_BetaSheet%', 'Binder_Loop%',
            'InterfaceAAs', 'Target_RMSD', 'TrajectoryTime', 'Notes',
            'TargetSettings', 'Filters', 'AdvancedSettings',
            # weight-0 monitoring metrics (all 3 interface objectives, raw scores)
            'iptm_score', 'ipsae_score', 'actifptm_score',
            # NOTE: this list is positional -- it is zipped against the row built
            # in BinderDesigner._save_trajectory_statistics, so a new label here
            # needs a value appended at the same index there.
            #
            # esm_pll and the *_hydroph columns were here; they came from the
            # structural loss terms and went with them.
            # Anti-hotspots: the spec, the distogram contact probability the loss
            # term drives, and the same occupancy measured on the relaxed
            # structure by heavy-atom distance. Empty unless residues are named.
            'Target_AntiHotspot',
            'n_AntiHotspotInterfaceResidues', 'AntiHotspotInterfaceFraction',
            # Steric monitoring terms. clash_rep is the binder against the target the
            # model was given; tgt_excl is the binder against the target residues
            # target_crop_pos / target_crop_radius removed from it. Both are empty
            # unless their term is registered, and both are recorded at any weight --
            # at weight 0 the design loop's own log line drops them, so this column is
            # the only place a monitor-only run keeps the value.
            'clash_rep', 'tgt_excl', 'tgt_anch',
            # Which pLDDT bar the trajectory cleared: "standard" for the gate itself,
            # "relaxed" for a trajectory that only cleared the second tier
            # plddt_gate_fallback_margin below it. Always "standard" while that margin
            # is 0, which is the default. Without this column a run with the margin set
            # reports one population where there are two, and the relaxed designs --
            # whose pLDDT deficit is asserted to be a harness artifact rather than a
            # property of the design -- cannot be held out or compared.
            'pLDDT_tier',
        ]

        # Core labels for MPNN designs.
        # Kept in lockstep with statistics_labels in
        # BinderDesigner._prepare_mpnn_data, which appends the values positionally;
        # core_labels carries four extra Binder_* entries at the end that that
        # method appends from binder_statistics instead. 'actifpTM' is produced per
        # model by PredictionEngine.predict_binder_complex (prediction.py:157) and
        # was silently dropped here until 2026-09-17.
        core_labels = [
            'pLDDT', 'pTM', 'i_pTM', 'actifpTM', 'pAE', 'i_pAE', 'i_pLDDT', 'ss_pLDDT',
            'Unrelaxed_Clashes', 'Relaxed_Clashes', 'Binder_Energy_Score',
            'Surface_Hydrophobicity', 'ShapeComplementarity', 'PackStat', 'dG',
            'dSASA', 'dG/dSASA', 'Interface_SASA_%', 'Interface_Hydrophobicity',
            'n_InterfaceResidues', 'n_InterfaceHbonds', 'InterfaceHbondsPercentage',
            'n_InterfaceUnsatHbonds', 'InterfaceUnsatHbondsPercentage',
            'Interface_Helix%', 'Interface_BetaSheet%', 'Interface_Loop%',
            'Binder_Helix%', 'Binder_BetaSheet%', 'Binder_Loop%', 'InterfaceAAs',
            'Hotspot_RMSD', 'Target_RMSD', 'Binder_pLDDT', 'Binder_pTM',
            'Binder_pAE', 'Binder_RMSD'
        ]

        design_labels = [
            'Design', 'Protocol', 'Length', 'Seed', 'Helicity', 'Target_Hotspot',
            'Sequence', 'InterfaceResidues', 'MPNN_score', 'MPNN_seq_recovery'
        ]

        # Add averaged and per-model statistics
        for label in core_labels:
            design_labels += ['Average_' + label] + [f'{i}_{label}' for i in range(1, 6)]

        design_labels += ['DesignTime', 'Notes', 'TargetSettings', 'Filters', 'AdvancedSettings']

        final_labels = ['Rank', *design_labels]

        return trajectory_labels, design_labels, final_labels

    @staticmethod
    def create_dataframe(csv_file: str, columns: list[str]) -> None:
        """Create a new CSV dataframe with specified columns.

        A file that already holds results is left alone. One that holds only a
        header -- or no header at all -- is rewritten when the columns have
        since changed, because it has nothing to lose and a stale header is
        worse than no file: :meth:`insert_row` matches against the header on
        disk, so a run reusing an output directory written by an older schema
        would have every one of its rows rejected.
        """
        with _exclusive(csv_file):
            if not os.path.exists(csv_file):
                _write_atomic(pd.DataFrame(columns=columns), csv_file)
                return

            header = DataFrameManager._read_header(csv_file)
            if header == columns:
                return
            if header is not None and DataFrameManager._has_data_rows(csv_file):
                return

            if header is not None:
                added = [c for c in columns if c not in header]
                dropped = [c for c in header if c not in columns]
                print(
                    f"{os.path.basename(csv_file)}: rewriting the header of an empty CSV to "
                    f"match the current columns (added={added}, dropped={dropped})"
                )
            _write_atomic(pd.DataFrame(columns=columns), csv_file)

    @staticmethod
    def _has_data_rows(csv_file: str) -> bool:
        """Whether the CSV holds any non-blank row past its header."""
        try:
            with open(csv_file) as fh:
                fh.readline()
                return any(line.strip() for line in fh)
        except OSError:
            return False

    @staticmethod
    def insert_data(csv_file: str, data_array: list[Any]) -> None:
        """Insert a row of data into CSV, positionally.

        Prefer :meth:`insert_row`, which matches values to columns by name.
        This variant zips the row against the header purely by position, so a
        column added in one place and not the other silently shifts every
        value after it. The length check below cannot catch a re-ordering, but
        it does catch the common case of adding a label without a value (or
        vice versa) instead of writing a quietly corrupt CSV.
        """
        with _exclusive(csv_file):
            header = DataFrameManager._read_header(csv_file)
            if header is not None and len(header) != len(data_array):
                raise ValueError(
                    f"{os.path.basename(csv_file)}: row has {len(data_array)} values but the "
                    f"header has {len(header)} columns. These are matched by position -- a new "
                    f"column needs a value appended at the same index. "
                    f"Columns: {header[:3]}...{header[-3:]}"
                )
            DataFrameManager._append_row(csv_file, data_array)

    @staticmethod
    def _append_row(csv_file: str, values: list[Any]) -> None:
        """Append one row durably, as a single atomic write.

        pandas formats the line, so the bytes are exactly what ``to_csv(mode='a')``
        produced -- but pandas opens its own buffered handle and never fsyncs, and the
        flush lands at close. Inside the caller's lock that is safe between processes on
        one node. It is not safe when the lock is not: on Lustre mounted ``localflock``,
        or NFS without a working lock manager, ``_exclusive`` succeeds node-locally and
        warns about nothing, so two tasks on different nodes appended at the same cached
        end-of-file and one row replaced the other. The design's PDB still reached
        ``Accepted/``, so it counted towards the target while being impossible to rank.

        ``O_APPEND`` moves the offset to end-of-file as part of the write, so a
        concurrent writer cannot land on the same bytes, and the fsync means a walltime
        kill cannot lose a row the caller was told had been written. Same shape as
        ``phase_timer.record``.
        """
        line = pd.DataFrame([values]).to_csv(header=False, index=False)
        fd = os.open(csv_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _read_header(csv_file: str) -> list[str] | None:
        """Column names of an existing CSV, or None if it has no header yet."""
        try:
            with open(csv_file) as fh:
                line = fh.readline().strip()
        except OSError:
            return None
        if not line:
            return None
        return next(csv.reader([line]))

    @staticmethod
    def insert_row(csv_file: str, row: dict[str, Any]) -> None:
        """Insert a row keyed by column name, ordered to match the CSV header.

        This is the safe counterpart to :meth:`insert_data`: values are looked
        up by column name, so adding a column in one place and forgetting the
        other raises here instead of shifting every subsequent field. Any
        mismatch between the row's keys and the file's columns is reported with
        the offending names.
        """
        with _exclusive(csv_file):
            header = DataFrameManager._read_header(csv_file)
            if header is None:
                raise ValueError(
                    f"{os.path.basename(csv_file)} has no header row; cannot match by name."
                )
            missing = [c for c in header if c not in row]
            unexpected = [k for k in row if k not in header]
            if missing or unexpected:
                raise ValueError(
                    f"{os.path.basename(csv_file)}: row does not match the columns. "
                    f"missing={missing} unexpected={unexpected}"
                )
            DataFrameManager._append_row(csv_file, [row[c] for c in header])

    @staticmethod
    def generate_filter_pass_csv(failure_csv: str, filter_json_path: str) -> None:
        """Generate CSV for tracking filter failures"""
        with _exclusive(failure_csv):
            DataFrameManager._generate_filter_pass_csv(failure_csv, filter_json_path)

    @staticmethod
    def _generate_filter_pass_csv(failure_csv: str, filter_json_path: str) -> None:
        """Body of :meth:`generate_filter_pass_csv`, called under the lock."""
        if os.path.exists(failure_csv) and os.path.getsize(failure_csv) > 0:
            failure_df = pd.read_csv(failure_csv)
            if not failure_df.empty:
                # Process existing failure data
                return

        with open(filter_json_path) as file:
            data = json.load(file)

        names = [
            'Trajectory_logits_pLDDT', 'Trajectory_softmax_pLDDT',
            'Trajectory_one-hot_pLDDT', 'Trajectory_final_pLDDT',
            'Trajectory_Contacts', 'Trajectory_Clashes', 'Trajectory_WrongHotspot'
        ]

        special_prefixes = ('Average_', '1_', '2_', '3_', '4_', '5_')
        tracked_filters = set()

        for key in data:
            processed_name = key

            # Strip model-specific prefixes
            for prefix in special_prefixes:
                if key.startswith(prefix):
                    processed_name = key.split('_', 1)[1]
                    break

            # Handle InterfaceAAs with amino acid suffixes
            if 'InterfaceAAs' in processed_name:
                amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
                for aa in amino_acids:
                    variant_name = f"InterfaceAAs_{aa}"
                    if variant_name not in tracked_filters:
                        names.append(variant_name)
                        tracked_filters.add(variant_name)
            elif processed_name not in tracked_filters:
                names.append(processed_name)
                tracked_filters.add(processed_name)

        # Create dataframe with zeros
        df = pd.DataFrame(columns=names)
        df.loc[0] = [0] * len(names)
        _write_atomic(df, failure_csv)

    @staticmethod
    def update_failures(failure_csv: str, failure_column_or_dict) -> None:
        """Update failure counts in CSV.

        Every job in a batch increments the same counters, so the whole
        read-modify-write is held under one lock: without it the increments race
        and the file is truncated under readers mid-write.
        """
        with _exclusive(failure_csv):
            DataFrameManager._update_failures(failure_csv, failure_column_or_dict)

    @staticmethod
    def _update_failures(failure_csv: str, failure_column_or_dict) -> None:
        """Body of :meth:`update_failures`, called under the lock."""
        failure_df = pd.read_csv(failure_csv)

        def strip_model_prefix(name: str) -> str:
            """Strip model-specific prefix if exists"""
            parts = name.split('_')
            if parts[0].isdigit():
                return '_'.join(parts[1:])
            return name

        if isinstance(failure_column_or_dict, dict):
            # Update using dictionary
            for filter_name, count in failure_column_or_dict.items():
                stripped_name = strip_model_prefix(filter_name)
                if stripped_name in failure_df.columns:
                    failure_df[stripped_name] += count
                else:
                    failure_df[stripped_name] = count
        else:
            # Update single column
            failure_column = strip_model_prefix(failure_column_or_dict)
            if failure_column in failure_df.columns:
                failure_df[failure_column] += 1
            else:
                failure_df[failure_column] = 1

        _write_atomic(failure_df, failure_csv)

    @staticmethod
    def calculate_averages(
        statistics: dict[int, dict[str, Any]], handle_aa: bool = False
    ) -> dict[str, Any]:
        """Mean of each statistic over the models that reported it.

        A model that did not report a statistic is left out of both the sum and the
        count. Two separate defects used to make a failed measurement read as a good
        one, and every filtered metric here is "lower is better":

        ``None`` was coerced to ``0``. ``calculate_unaligned_rmsd`` is allowed to
        fail and fall back to ``None`` rather than crash the batch, so a model whose
        RMSD could not be computed contributed a perfect 0.0 A. With one model
        failing and the other measuring 9.8 A, ``Average_Binder_RMSD`` came out 4.9.

        The divisor was ``len(statistics)`` -- every model -- while the numerator only
        summed the models carrying that key. ``Binder_RMSD`` is only set when the
        binder PDB exists, so one model missing it halved the other's value: 5.0 A
        became 2.5. ``default_filters.json`` gates ``Average_Binder_RMSD`` at 3.5, so
        that design was accepted, and the per-model filter could not catch it either
        because ``check_filters`` reads ``None`` as "no opinion".

        A statistic no model reported comes back ``None``, not ``0``, so it stays
        absent rather than arriving as a perfect score.
        """
        sums: dict[str, Any] = {}
        counts: dict[str, int] = {}
        aa_sums: dict[str, Any] = {}
        aa_count = 0

        for model_num in range(1, 6):
            if model_num not in statistics:
                continue

            model_stats = statistics[model_num]
            for stat, value in model_stats.items():
                if handle_aa and stat == 'InterfaceAAs':
                    if value is None:
                        continue
                    aa_count += 1
                    for aa, count in value.items():
                        aa_sums[aa] = aa_sums.get(aa, 0) + count
                    continue

                # Left out of the count as well as the sum: averaging over models
                # that did not report is what turned a failure into a good score.
                if value is None:
                    counts.setdefault(stat, 0)
                    continue

                sums[stat] = sums.get(stat, 0) + value
                counts[stat] = counts.get(stat, 0) + 1

        averages: dict[str, Any] = {
            stat: (round(sums[stat] / n, 2) if n else None)
            for stat, n in counts.items()
        }

        if handle_aa:
            averages['InterfaceAAs'] = {
                aa: round(total / aa_count, 2) for aa, total in aa_sums.items()
            } if aa_count else {}

        return averages
