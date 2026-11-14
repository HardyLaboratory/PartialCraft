"""File management utilities for BindCraft"""

import contextlib
import os
import shutil
import tempfile
import zipfile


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
    def _replacement_mode(path: str) -> int:
        """Permissions a replacement of ``path`` should carry.

        ``mkstemp`` creates 0600, but these outputs are read by the rest of the
        project group, so replacing a file must not quietly make it private.
        Keep the mode the file already had, falling back to what a normal create
        would have produced.
        """
        try:
            return os.stat(path).st_mode & 0o7777
        except OSError:
            umask = os.umask(0)
            os.umask(umask)
            return 0o666 & ~umask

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
        mode = FileManager._replacement_mode(pdb_file)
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

        with zipfile.ZipFile(zip_filename, 'a', zipfile.ZIP_DEFLATED) as zipf:
            for file in os.listdir(folder_path):
                if file.endswith(extension):
                    file_path = os.path.join(folder_path, file)
                    zipf.write(file_path, arcname=file)
                    os.remove(file_path)

        print(f"Files in folder '{folder_path}' have been zipped and removed.")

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
        # Copy best model to Accepted folder
        shutil.copy(best_model_pdb, design_paths["Accepted"])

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
