"""File management utilities for BindCraft"""

import contextlib
import os
import shutil
import tempfile
import zipfile

from .dataframe_manager import _replacement_mode


class FileManager:
    """Manages file operations for BindCraft pipeline"""

    @staticmethod
    def save_fasta(design_name: str, sequence: str, output_dir: str) -> None:
        """
        Save sequence as FASTA file

        Args:
            design_name: Name of the design
            sequence: Protein sequence
            output_dir: Output directory path
        """
        fasta_path = os.path.join(output_dir, f"{design_name}.fasta")
        with open(fasta_path, "w") as fasta:
            line = f'>{design_name}\n{sequence}'
            fasta.write(line + "\n")

    @staticmethod
    def clean_pdb(pdb_file: str) -> None:
        """
        Clean unnecessary information from PDB file

        Written to a neighbour and renamed over the target rather than rewritten
        in place. Opening the real path with mode 'w' truncates it before the
        lines are written back, and a PBS walltime kill in that window -- exit
        -29, the usual way these jobs end -- left a zero-byte PDB. That was
        unrecoverable rather than merely lost: ``check_n_trajectories`` counts
        any .pdb in Relaxed/Clashing/LowConfidence, zero bytes included, so the
        empty file counted against ``max_trajectories`` for good, and
        ``relax_structure`` returned early on seeing it exist, so it was never
        regenerated. A later run would then score a truncated structure and
        write confident-looking interface numbers from it.

        Args:
            pdb_file: Path to PDB file
        """
        with open(pdb_file) as f_in:
            relevant_lines = [
                line for line in f_in
                if line.startswith(('ATOM', 'HETATM', 'MODEL', 'TER', 'END', 'LINK'))
            ]

        directory = os.path.dirname(os.path.abspath(pdb_file))
        mode = _replacement_mode(pdb_file)
        handle, temporary = tempfile.mkstemp(dir=directory, prefix='.tmp-', suffix='.pdb')
        try:
            with os.fdopen(handle, 'w') as f_out:
                f_out.writelines(relevant_lines)
                f_out.flush()
                os.fsync(f_out.fileno())
            os.chmod(temporary, mode)
            os.replace(temporary, pdb_file)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    @staticmethod
    def zip_and_empty_folder(folder_path: str, extension: str) -> None:
        """
        Zip files with specific extension and remove originals

        Args:
            folder_path: Path to folder
            extension: File extension to zip (e.g., '.html', '.png')
        """
        folder_basename = os.path.basename(folder_path)
        zip_filename = os.path.join(os.path.dirname(folder_path), folder_basename + '.zip')

        # Nothing is removed until the archive is closed. A zip's central directory is
        # written at close, so removing each file as it was added meant a walltime kill
        # mid-loop -- the normal way these jobs end -- left the originals deleted and the
        # archive without an index. The plots were gone for good.
        archived: list[str] = []

        with zipfile.ZipFile(zip_filename, 'a', zipfile.ZIP_DEFLATED) as zipf:
            for file in os.listdir(folder_path):
                if file.endswith(extension):
                    file_path = os.path.join(folder_path, file)
                    # The listing above and this write are not one step, so a file can be
                    # gone by now. Callers serialise this (validators.check_accepted_designs
                    # holds a lock across it), but an unguarded remove used to fail a job
                    # that had run correctly for hours, at the very last step.
                    try:
                        zipf.write(file_path, arcname=file)
                    except FileNotFoundError:
                        continue
                    archived.append(file_path)

        for file_path in archived:
            with contextlib.suppress(FileNotFoundError):
                os.remove(file_path)

        print(f"Files in folder '{folder_path}' have been zipped and removed.")

    @staticmethod
    def atomic_copy_into(source: str, dest_dir: str) -> str:
        """Copy ``source`` into ``dest_dir`` so readers never see a partial file.

        A plain ``shutil.copy`` truncates the destination and then fills it, so a reader
        that lists the directory meanwhile -- ``check_accepted_designs`` counts by
        filename, and ``rank_designs`` copies what it finds -- can pick up a half-written
        structure and deliver it as a design. A preempted task leaves that file behind
        permanently. Writing beside the destination and renaming makes the swap atomic;
        the temporary name is dot-prefixed, which every lister here skips.

        Returns:
            Path of the file in ``dest_dir``.
        """
        destination = os.path.join(dest_dir, os.path.basename(source))
        temporary = os.path.join(dest_dir, f".tmp-{os.getpid()}-{os.path.basename(source)}")
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, destination)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise
        return destination

    @staticmethod
    def check_trajectory_exists(design_name: str, design_paths) -> bool:
        """
        Check if trajectory already exists

        Args:
            design_name: Name of the design
            design_paths: DesignPaths object

        Returns:
            True if trajectory exists, False otherwise
        """
        trajectory_dirs = ["Trajectory", "Trajectory/Relaxed",
                          "Trajectory/LowConfidence", "Trajectory/Clashing"]
        return any(
            os.path.exists(os.path.join(design_paths[trajectory_dir], f"{design_name}.pdb"))
            for trajectory_dir in trajectory_dirs
        )

    @staticmethod
    def copy_accepted_files(
        design_name: str,
        best_model_pdb: str,
        design_paths,
        advanced_settings
    ) -> None:
        """
        Copy accepted design files to appropriate directories

        Args:
            design_name: Name of the design
            best_model_pdb: Path to best model PDB
            design_paths: DesignPaths object
            advanced_settings: AdvancedSettings object
        """
        # Copy best model to Accepted folder. This is the only copy of it: _accept_design
        # used to copy the same source to the same path just before calling here, so the
        # second write truncated a file that was already on disk and already counted.
        FileManager.atomic_copy_into(best_model_pdb, design_paths["Accepted"])

        # Copy animation if enabled
        if advanced_settings.save_design_animations:
            accepted_animation = os.path.join(
                design_paths["Accepted/Animation"], f"{design_name}.html"
            )
            trajectory_animation = os.path.join(
                design_paths["Trajectory/Animation"], f"{design_name}.html"
            )
            if not os.path.exists(accepted_animation) and os.path.exists(trajectory_animation):
                shutil.copy(trajectory_animation, accepted_animation)

        # Copy plots
        plot_files = os.listdir(design_paths["Trajectory/Plots"])
        plots_to_copy = [
            f for f in plot_files
            if f.startswith(design_name) and f.endswith('.png')
        ]
        for accepted_plot in plots_to_copy:
            source_plot = os.path.join(design_paths["Trajectory/Plots"], accepted_plot)
            target_plot = os.path.join(design_paths["Accepted/Plots"], accepted_plot)
            if not os.path.exists(target_plot):
                shutil.copy(source_plot, target_plot)
