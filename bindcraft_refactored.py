#!/usr/bin/env python3
"""
BindCraft - Protein Binder Design Pipeline (Refactored Version)

This is the refactored entry point using the new class-based architecture.
The original bindcraft.py remains unchanged for backwards compatibility.

Usage:
    python bindcraft_refactored.py --settings <path> [--filters <path>] [--advanced <path>]

Example:
    python bindcraft_refactored.py \\
        --settings ./settings_target/my_target.json \\
        --filters ./settings_filters/default_filters.json \\
        --advanced ./settings_advanced/default_4stage_multimer.json
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Stamped before the heavy imports so the phase CSV can separate interpreter and
# library start-up from the design work that follows.
_PROCESS_START = time.time()

# Importing colabdesign sets XLA_FLAGS, which TensorFlow does not read -- it wants
# TF_XLA_FLAGS -- and which, left set, has been observed to upset XLA on the Gadi
# images. The shim below moves the value across and clears the original.
#
# It was a literal `GADI = True` with no way to turn it off, which made a site-specific
# workaround unconditional for everyone and printed three lines of diagnostics on every
# run of every machine. It stays ON by default, so no existing run changes, but it is
# now named for what it does and can be turned off with
# BINDCRAFT_XLA_FLAGS_SHIM=0, and it reports only when it actually moved something.
MOVE_XLA_FLAGS = os.environ.get("BINDCRAFT_XLA_FLAGS_SHIM", "1").lower() not in (
    "0", "false", "no", ""
)
if MOVE_XLA_FLAGS:
    # Imported for its side effect alone: importing it sets XLA_FLAGS, which the
    # lines below move to TF_XLA_FLAGS. The name itself is never used here.
    import colabdesign  # noqa: F401

    moved = os.environ.pop("XLA_FLAGS", None)
    if moved:
        os.environ.setdefault("TF_XLA_FLAGS", moved)
        print(f"Moved XLA_FLAGS to TF_XLA_FLAGS: {moved!r} "
              f"(set BINDCRAFT_XLA_FLAGS_SHIM=0 to leave it alone)")


# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# These sit below the sys.path.insert above, which has to run first for `src` to
# resolve at all, so they cannot be moved to the top of the file.
from src.config import DesignPaths, SettingsManager  # noqa: E402
from src.design import BinderDesigner  # noqa: E402
from src.utils import SystemValidator  # noqa: E402


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='BindCraft binder design pipeline (refactored version)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--settings', '-s',
        type=str,
        required=True,
        help='Path to the basic settings.json file. Required.'
    )

    parser.add_argument(
        '--filters', '-f',
        type=str,
        default='./settings_filters/default_filters.json',
        help='Path to the filters.json file used to filter design. '
             'If not provided, default will be used.'
    )

    parser.add_argument(
        '--advanced', '-a',
        type=str,
        default='./settings_advanced/default_4stage_multimer.json',
        help='Path to the advanced.json file with additional design settings. '
             'If not provided, default will be used.'
    )

    parser.add_argument(
        '--no-pyrosetta',
        action='store_true',
        help='Run without PyRosetta: OpenMM relaxation and Biopython/FreeSASA '
             'interface scoring. Overrides advanced.use_pyrosetta.'
    )

    parser.add_argument(
        '--version',
        action='version',
        version='BindCraft 2.0.0 (Refactored)'
    )

    return parser.parse_args()


def validate_files(settings_path: str, filters_path: str, advanced_path: str) -> None:
    """Validate that all input files exist"""
    for path, name in [
        (settings_path, "Settings"),
        (filters_path, "Filters"),
        (advanced_path, "Advanced"),
    ]:
        if not os.path.exists(path):
            print(f"Error: {name} file not found: {path}")
            sys.exit(1)


def configure_compilation_cache(advanced) -> None:
    """Enable JAX's persistent on-disk compilation cache if requested (default OFF).

    Parity-safe throughput optimization: the AF2 XLA executable is compiled once and then
    loaded from disk on every subsequent trajectory / re-prediction (and across processes),
    instead of recompiling (~30-40s) each time. Because it reuses a bit-identical compiled
    executable, all AF2 metrics (plddt/ptm/i_ptm/pae) are unchanged. The cache is process-
    global, so it also covers the design (hallucination) model, not just validation.

    Must be called before any JAX compilation (i.e. before the design/predict models run).
    """
    if not getattr(advanced, "enable_compilation_cache", False):
        return

    # Choose the first WRITABLE cache directory. Inside the BindCraft container the host
    # scratch (and $TMPDIR pointing at it) is bind-mounted read-only, so we probe candidates
    # and fall back to the task's working directory, which is always writable. Point
    # compilation_cache_dir at a writable shared path to persist the cache across tasks/reruns.
    explicit = getattr(advanced, "compilation_cache_dir", None)
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("XDG_CACHE_HOME"):
        candidates.append(os.path.join(os.environ["XDG_CACHE_HOME"], "bindcraft_jax_cache"))
    if os.environ.get("TMPDIR"):
        candidates.append(os.path.join(os.environ["TMPDIR"], "bindcraft_jax_cache"))
    candidates.append(os.path.join(os.getcwd(), "bindcraft_jax_cache"))

    def _writable(d):
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, ".write_probe")
            with open(probe, "w") as fh:
                fh.write("ok")
            os.remove(probe)
            return True
        except OSError:
            return False

    cache_dir = next((d for d in candidates if _writable(d)), None)
    if cache_dir is None:
        print("WARNING: no writable directory found for the JAX compilation cache "
              f"(tried: {candidates}); continuing without it.")
        return
    try:
        import jax
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        # Ensure the large AF2 graphs are always cached (they compile in tens of seconds).
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        print(f"✓ JAX persistent compilation cache enabled: {cache_dir}")
    except Exception as e:
        # Never let a caching misconfiguration break a run; just proceed uncached.
        print(f"WARNING: could not enable JAX compilation cache ({type(e).__name__}: {e}); "
              f"continuing without it.")


def main():
    """Main entry point for BindCraft refactored"""
    # Parsed first, so --help and --version answer on their own instead of behind the
    # banner and the provenance block below.
    args = parse_arguments()

    print("="*70)
    print("BindCraft - Protein Binder Design Pipeline (Refactored)")
    print("Version 2.0.0")
    print("="*70)
    print()

    # State which code this run is executing before it does anything. This engine is a
    # partial fork of colabdesign and inherits some functions from the installed package,
    # so the source that shapes a design is not obvious from the tree on disk.
    try:
        from src.custom_design.colabdesign.af.model import mk_custom_af_model
        from src.utils.provenance import print_engine_provenance
        print_engine_provenance(mk_custom_af_model)
    except Exception as exc:            # never block a run on its own bookkeeping
        print(f"[provenance] UNAVAILABLE: {type(exc).__name__}: {exc}", flush=True)

    # Validate files exist
    validate_files(args.settings, args.filters, args.advanced)

    file_paths = {
        'settings': args.settings,
        'filters': args.filters,
        'advanced': args.advanced
    }

    # Check for GPU
    print("Checking system requirements...")
    if not SystemValidator.check_jax_gpu():
        print("\nError: No JAX-compatible GPU found!")
        print("BindCraft requires a GPU with JAX support.")
        sys.exit(1)

    print()

    # Load settings
    print("Loading configuration...")
    try:
        print(f"✓ Settings file: {args.settings}")
        print(f"✓ Filters file: {args.filters}")
        print(f"✓ Advanced settings file: {args.advanced}")
        settings = SettingsManager.from_json_files(
            args.settings,
            args.filters,
            args.advanced
        )
        print("✓ Settings loaded successfully")
    except Exception as e:
        print(f"Error loading settings: {e}")
        sys.exit(1)

    # The flag wins over advanced.use_pyrosetta and over BINDCRAFT_USE_PYROSETTA.
    if args.no_pyrosetta:
        settings.advanced.use_pyrosetta = False

    # Configure paths
    bindcraft_folder = os.path.dirname(os.path.realpath(__file__))
    settings.validate_and_configure_paths(bindcraft_folder)
    print("✓ Paths configured")

    # Enable JAX persistent compilation cache if requested (parity-safe throughput win).
    # Must happen before any model is built/compiled (i.e. before designer.run()).
    configure_compilation_cache(settings.advanced)

    # Create output directories
    print(f"✓ Output directory: {settings.target.design_path}")
    paths = DesignPaths(settings.target.design_path)
    print("✓ Output directories created")

    print()
    print("="*70)
    print("Starting BindCraft Design Pipeline")
    print("="*70)
    print(f"Target: {settings.target.binder_name}")
    print(f"Starting PDB: {settings.target.starting_pdb}")
    print(f"Chains: {settings.target.chains}")
    print(f"Binder lengths: {settings.target.lengths}")
    print(f"Target designs: {settings.target.number_of_final_designs}")
    print(f"Algorithm: {settings.advanced.design_algorithm}")
    print(f"MPNN enabled: {settings.advanced.enable_mpnn}")
    print(f"Binding mode: {settings.target.design_mode}")
    print(f"Scoring engine: {'PyRosetta' if settings.advanced.use_pyrosetta else 'PyRosetta-free'}")
    print("="*70)
    print()

    # Run design
    try:
        from src.utils import phase_timer
        phase_timer.configure(settings.advanced.phase_timing_csv)
        phase_timer.record("process_startup", time.time() - _PROCESS_START,
                           detail="interpreter start to end of configuration")
        designer = BinderDesigner(
            settings, paths, file_paths, binding_mode=settings.target.design_mode
        )
        designer.run()
    except KeyboardInterrupt:
        print("\n\nDesign interrupted by user.")
        print("Partial results may be available in the output directory.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError during design: {type(e).__name__}: {e}", file=sys.stderr)
        print(f"\n\nError during design: {type(e).__name__}: {e}")
        import traceback
        print("\nFull traceback:")
        traceback.print_exc(file=sys.stdout)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

    print()
    print("="*70)
    print("BindCraft Design Complete!")
    print("="*70)
    print(f"Results saved to: {settings.target.design_path}")
    print("Check the following files for results:")
    print(f"  - Final designs: {paths.accepted}")
    print(f"  - Ranked designs: {paths['Accepted/Ranked']}")
    print(f"  - Statistics: {os.path.join(settings.target.design_path, 'final_design_stats.csv')}")
    print("="*70)


if __name__ == '__main__':
    main()
