"""Settings management for BindCraft pipeline"""

import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def realised_iterations(logits_iterations, soft_iterations, temporary_iterations,
                        hard_iterations, greedy_iterations):
    """Optimisation iterations a 4-stage trajectory actually runs.

    This is NOT the sum of the four schedule parameters, and the difference has
    bitten before. The first stage runs ``logits_iterations``; the second logits
    stage runs only the REMAINDER of ``soft_iterations`` beyond it, and is
    skipped entirely when ``soft_iterations`` is the smaller of the two. So

        realised = logits + max(0, soft - logits) + temporary + hard + greedy

    With the historical hardcoded first stage of 50, the stock 75/45/5/15
    realises 140 and the "60-iteration" schedule 15/25/5/15 realises 95, not 60:
    passing a small ``soft_iterations`` skips the second stage rather than
    shortening the first. Printed at the start of every trajectory so a run
    records what it ran instead of leaving it to be reverse-engineered.
    """
    return (logits_iterations
            + max(0, soft_iterations - logits_iterations)
            + temporary_iterations
            + hard_iterations
            + greedy_iterations)


#: The values ``design_mode`` accepts. ``BinderDesigner`` dispatches on exactly these
#: strings, so a value outside the set has to be rejected rather than defaulted: an
#: unrecognised mode used to fall through to de novo design, which completes normally and
#: produces a full set of designs with nothing held fixed.
DESIGN_MODES = ("binder", "partial", "binder_redesign")


def _reject_unknown_keys(cls, data, retired, label, tail):
    """Raise on any key ``cls`` does not declare, naming a replacement where there is one.

    Shared by the target and advanced settings. A key no version ever defined is most
    likely a misspelling, so the message offers the near matches; a key a past version
    did define is reported with what to set instead, because the file carrying it was
    written against a version where it meant something.
    """
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = [k for k in data if k not in valid_fields]
    if not unknown:
        return

    import difflib

    lines = []
    for key in sorted(unknown):
        if key in retired:
            lines.append(f"  {key!r} -- {retired[key]}")
            continue
        near = difflib.get_close_matches(key, valid_fields, n=3, cutoff=0.7)
        lines.append(f"  {key!r}" + (f" -- did you mean {', '.join(near)}?"
                                     if near else ""))
    raise ValueError(f"{label} contain keys this version does not define:\n"
                     + "\n".join(lines) + tail)


#: Target-settings keys that were once accepted and are not any more, mapped to what to do
#: instead. Both were carried from the settings file through to ``TrajectorySettings`` and
#: read by nothing, so a file that set them described a topology the run never built.
RETIRED_TARGET_SETTINGS = {
    "loops": (
        "removed: it was never read. The loops are whatever `positions` leaves out, and "
        "their lengths come from `length_adjustments` -- one entry per variable region, "
        'e.g. [0, 0, 3, 0], or a range string like "5-10" drawn per trajectory'
    ),
    "order": (
        "removed: it was never read. Segments are always connected in the order "
        "`positions` lists them; no permuted topology was ever built"
    ),
}


@dataclass
class TargetSettings:
    """Target protein and design settings"""
    design_path: str
    starting_pdb: str
    chains: str
    binder_name: str = ""
    target_hotspot_residues: str = ""
    # Target residues the binder must avoid, same "A20-30,A55" spec as
    # target_hotspot_residues. Empty disables the term entirely.
    anti_hotspot_residues: str = ""
    lengths: list = field(default_factory=list)
    number_of_final_designs: int = 100
    design_mode: str = "binder"  # Options: 'binder', 'partial', 'binder_redesign'
    # partial_settings: Optional[PartialDesignSettings] = None
    binder_chain: str = ''
    # // TODO: update positions to be binder_fixed_positions
    positions: str | None = None
    target_fixed_positions: str | None = None
    # How long each variable region of a partial design should be, N to C, one entry
    # per region: ints or "min-max" ranges drawn per trajectory, with null keeping a
    # region at its input length. `positions` leaves one region between each pair of
    # fixed segments plus one at each end, so a design keeping N segments has N+1.
    region_lengths: list | None = None
    length_adjustments: list | None = None  # Superseded by region_lengths [0,0,3,0]
    terminal_extensions: list | None = (
        None  # Superseded by region_lengths; [N-terminal, C-terminal] e.g. ["5-10", "8-12"]
    )
    mask_rebuilt_region: bool = False  # drop input coordinates over designable binder positions
    target_crop_pos: str | None = None  # target residues to keep in the model e.g. "A25-109"
    target_crop_radius: float | None = (
        None  # or: keep target residues within this many A of the binder
    )

    def __post_init__(self):
        if self.design_mode not in DESIGN_MODES:
            raise ValueError(
                f"design_mode must be one of {DESIGN_MODES}, got {self.design_mode!r}"
            )

        if self.design_mode == "binder":
            # De novo design draws each trajectory's binder length from this range
            # (binder_designer.py, `min(...)`/`max(...)`). The field defaults to an empty
            # list, and only design_path, starting_pdb and chains are required, so a short
            # settings file used to load cleanly and then die on `min() iterable argument
            # is empty` once a GPU was already held. Fail here instead, naming the key.
            if not self.lengths:
                raise ValueError(
                    "lengths must name at least one binder length, e.g. [65, 150]; "
                    "the binder length of every trajectory is drawn from this range"
                )
        elif self.lengths:
            # The other two modes rebuild an existing chain, so the binder length follows
            # from the PDB and the region layout. `lengths` stayed required here long after
            # it stopped being read: it still named the trajectory, so a file could be
            # called _l180_ while holding a 203-residue binder. Accepted and reported
            # rather than refused, because every settings file written before this sets it.
            print(f"lengths {self.lengths!r} is ignored in design_mode "
                  f"{self.design_mode!r}: the binder length comes from `binder_chain` in "
                  "the starting PDB, and in partial mode from `region_lengths`, "
                  "`length_adjustments` or `terminal_extensions` where those are set.")

        if any(int(value) <= 0 for value in self.lengths):
            raise ValueError(f"lengths must all be positive, got {self.lengths!r}")

        # 0 used to load cleanly, run the pipeline, write header-only stats and print
        # "Design Complete!" on the way to exit 0, which reads as a successful run that
        # happened to find nothing. No value is a sentinel for "unlimited": the acceptance
        # check in validators.py stops as soon as the count is reached.
        if (isinstance(self.number_of_final_designs, bool)
                or not isinstance(self.number_of_final_designs, int)
                or self.number_of_final_designs < 1):
            raise ValueError(
                "number_of_final_designs must be a positive whole number, got "
                f"{self.number_of_final_designs!r}"
            )

        # Caught here rather than in prep, which runs once a GPU is already held. The
        # two spellings count the variable regions differently, so a file setting both
        # describes two different binders and there is no safe one to prefer.
        if self.region_lengths is not None and (self.length_adjustments is not None
                                                or self.terminal_extensions is not None):
            also = [name for name in ("length_adjustments", "terminal_extensions")
                    if getattr(self, name) is not None]
            raise ValueError(
                f"region_lengths cannot be combined with {' or '.join(also)}. "
                "region_lengths states the length of every variable region, so it "
                "replaces both; drop the other key(s)"
            )
        if self.region_lengths is not None and not self.region_lengths:
            raise ValueError(
                "region_lengths must name every variable region `positions` leaves, "
                "e.g. [\"10-20\", \"30-50\"]; omit the key to leave them all unchanged"
            )

        # These seven reach a trajectory only on the partial-hallucination branch of
        # `BinderDesigner._run_trajectory_iteration`, which builds the TrajectorySettings
        # from an explicit key list. In the other two modes they loaded cleanly, reached
        # nothing, and the trajectory ran on the defaults instead: no region resize, the
        # input backbone kept as a template, the whole target modelled. The run completed
        # and wrote plausible rows, so a campaign could spend a GPU-week on a different
        # experiment from the one that was asked for. Refused rather than warned, because
        # the output of such a run is indistinguishable from the intended one.
        if self.design_mode != "partial":
            ignored = [
                name for name, value in (
                    ("target_fixed_positions", self.target_fixed_positions),
                    ("region_lengths", self.region_lengths),
                    ("length_adjustments", self.length_adjustments),
                    ("terminal_extensions", self.terminal_extensions),
                    ("mask_rebuilt_region", self.mask_rebuilt_region),
                    ("target_crop_pos", self.target_crop_pos),
                    ("target_crop_radius", self.target_crop_radius),
                )
                if value
            ]
            if ignored:
                raise ValueError(
                    f"{', '.join(ignored)} {'is' if len(ignored) == 1 else 'are'} read "
                    f"only in design_mode 'partial', and design_mode is "
                    f"{self.design_mode!r}. The trajectory would silently use the "
                    f"defaults -- no region resize, the input backbone kept as a "
                    f"template, the whole target modelled -- and still write plausible "
                    f"results. Drop the key(s), or set design_mode to 'partial'."
                )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'TargetSettings':
        """Create TargetSettings from a settings dict, rejecting unknown keys.

        ``cls(**data)`` already fails on a key the dataclass does not define, but with a
        TypeError that names one key at a time and says nothing about what to set
        instead. Checking here reports every offending key at once, with its replacement.
        """
        _reject_unknown_keys(
            cls, data, RETIRED_TARGET_SETTINGS, "target settings",
            "\nSee docs/ref/target-settings.md for the full list.")
        return cls(**data)


@dataclass
class TrajectorySettings:
    """Per-trajectory parameters for a single binder design run.

    Bundles everything ``TrajectoryGenerator`` needs to generate one binder
    trajectory (de novo, partial-hallucination, or redesign). Range-valued
    fields (``length_adjustments``, ``terminal_extensions``) are resolved to
    concrete integers in ``__post_init__``.

    Attributes:
        design_name: Unique name for this design/trajectory.
        length: Target binder length.
        chain: Target chain(s) in the starting PDB.
        seed: Random seed for reproducibility.
        helicity_value: Helicity bias applied during hallucination.
        design_models: AF2 model indices used for design.
        failure_csv: Path to the CSV tracking trajectory failures.
        starting_pdb: Path to the input/target PDB.
        target_hotspot_residues: Hotspot residues to target on the receptor.
        binder_chain: Chain identifier of the binder (partial/redesign modes).
        positions: Comma-separated binder positions to keep fixed (optional).
        target_fixed_positions: Target residues to keep fixed (optional).
        region_lengths: Absolute length of each variable region, N to C; ints,
            "min-max" ranges, or None to keep a region at its input length.
        length_adjustments: Superseded. Per-region length deltas.
        terminal_extensions: Superseded. ``[N-terminal, C-terminal]`` extensions.
    """
    design_name: str = ''
    length: int = 0
    chain: str = ''
    seed: int = 0
    helicity_value: float = 0.0
    design_models: list = field(default_factory=list)
    failure_csv: str = ''
    starting_pdb: str = ''
    target_hotspot_residues: str = ''
    anti_hotspot_residues: str = ''
    binder_chain: str = ''
    # // TODO: update positions to be binder_fixed_positions
    positions: str | None = None
    target_fixed_positions: str | None = None
    region_lengths: list | None = None
    length_adjustments: list | None = None
    terminal_extensions: list | None = (
        None  # List of [N-terminal, C-terminal] extensions as integers or ranges ["5-10", "8-12"]
    )
    mask_rebuilt_region: bool = False  # drop input coordinates over designable binder positions
    target_crop_pos: str | None = None  # target residues to keep in the model e.g. "A25-109"
    target_crop_radius: float | None = (
        None  # or: keep target residues within this many A of the binder
    )

    # partial_settings: Optional[PartialDesignSettings] = None

    def __post_init__(self):
        """Resolve any ranges in the region-length settings."""
        if self.region_lengths is not None:
            self.region_lengths = self._process_region_lengths(self.region_lengths)
        if self.length_adjustments is not None:
            self.length_adjustments = self._process_length_adjustments(self.length_adjustments)
        if self.terminal_extensions is not None:
            self.terminal_extensions = self._process_terminal_extensions(self.terminal_extensions)

    @classmethod
    def resolve_adjustments(cls, values, rng=None):
        """Resolve a list of adjustments to integers, drawing ranges from ``rng``.

        ``__post_init__`` resolves these too, but it runs inside the dataclass with
        no access to the run's private generator, so it falls back to numpy's global
        one. That left the region lengths and terminal extensions outside everything
        ``run_seed`` makes reproducible: two arms given the same run seed drew the
        same trajectory seed and the same design name, and then built binders of
        different shapes. Resolving here, against the run generator, and handing the
        dataclass plain integers is what keeps the two arms matched.
        """
        if values is None:
            return None
        # A None entry is region_lengths' "leave this region alone", and only the
        # mapping knows what length that is, so it travels unresolved.
        return [None if v is None else cls._parse_adjustment_value(v, rng)
                for v in values]

    @staticmethod
    def _parse_adjustment_value(value, rng=None):
        """
        Parse a single length adjustment value.

        Args:
            value: Can be an integer, or a string range like "5-10" or "-2-5"
            rng: Generator a range is drawn from; numpy's global one when None.

        Returns:
            Random integer from range if range given, otherwise the integer value
        """
        draw = np.random if rng is None else rng
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, str):
            # Parse string range like "5-10" or "-2-5"
            if '-' not in value:
                # Just a plain number as string
                return int(value)

            # Split carefully to handle negative numbers
            parts = value.split('-')

            # Remove empty strings from split (occur with leading/trailing dashes)
            parts = [p for p in parts if p != '']

            if len(parts) == 1:
                # Just a negative number like "-2"
                return int('-' + parts[0]) if value.startswith('-') else int(parts[0])
            if len(parts) == 2:
                # Determine if we have negative numbers
                if value.startswith('-'):
                    # Leading negative: "-2-5" means range from -2 to 5
                    min_val = -int(parts[0])
                    max_val = int(parts[1])
                elif '--' in value:
                    # Double dash: "5--2" means range from 5 to -2
                    idx = value.index('--')
                    min_val = int(value[:idx])
                    max_val = -int(value[idx+2:])
                else:
                    # Simple range: "5-10"
                    min_val = int(parts[0])
                    max_val = int(parts[1])

                # Return random value in range [min_val, max_val] inclusive
                return int(draw.randint(min_val, max_val + 1))
            raise ValueError(f"Cannot parse length adjustment string: '{value}'")
        if isinstance(value, (tuple, list)) and len(value) == 2:
            # Tuple or list range like [5, 10]
            min_val, max_val = int(value[0]), int(value[1])
            return int(draw.randint(min_val, max_val + 1))
        raise ValueError(f"Invalid length adjustment format: {value}. "
                       f"Expected int or string range like '5-10'")

    def _process_region_lengths(self, lengths):
        """
        Process region_lengths, converting any ranges to random integers.

        Args:
            lengths: Absolute length per variable region, N to C. Each entry is an
                int, a range string, or None to keep the region's input length.

        Returns:
            List of integers and Nones with all ranges resolved
        """
        processed = []
        for i, value in enumerate(lengths):
            if value is None:
                processed.append(None)
                continue
            try:
                resolved = self._parse_adjustment_value(value)
            except Exception as e:
                raise ValueError(
                    f"Error processing region_lengths[{i}] = {value}: {e}") from e
            if resolved < 0:
                raise ValueError(
                    f"region_lengths[{i}] = {value} resolved to {resolved}; a region "
                    "cannot be shorter than nothing. These are lengths, not deltas"
                )
            processed.append(resolved)

        print(f"Processed region lengths: {lengths} -> {processed}")
        return processed

    def _process_length_adjustments(self, adjustments):
        """
        Process length_adjustments list, converting any ranges to random integers.

        Args:
            adjustments: List of adjustments, where each can be an int or range string

        Returns:
            List of integers with all ranges resolved to random values
        """
        processed = []
        for i, adj in enumerate(adjustments):
            try:
                processed_val = self._parse_adjustment_value(adj)
                processed.append(processed_val)
            except Exception as e:
                raise ValueError(
                    f"Error processing length_adjustment[{i}] = {adj}: {e}") from e

        print(f"Processed length adjustments: {adjustments} -> {processed}")
        return processed

    def _process_terminal_extensions(self, extensions):
        """
        Process terminal_extensions list, converting any ranges to random integers.

        Args:
            extensions: List of [N-terminal, C-terminal] extensions, each can be int or range string

        Returns:
            List of two integers [N-term, C-term] with ranges resolved to random values
        """
        if len(extensions) != 2:
            raise ValueError(
                "terminal_extensions must have exactly 2 values "
                f"[N-terminal, C-terminal], got {len(extensions)}"
            )

        processed = []
        labels = ["N-terminal", "C-terminal"]
        for i, ext in enumerate(extensions):
            try:
                processed_val = self._parse_adjustment_value(ext)
                if processed_val < 0:
                    raise ValueError(
                        f"{labels[i]} extension must be non-negative, got {processed_val}"
                    )
                processed.append(processed_val)
            except Exception as e:
                raise ValueError(
                    f"Error processing terminal_extensions[{i}] ({labels[i]}): {e}") from e

        print(
            f"Processed terminal extensions: {extensions} -> {processed} "
            f"(N-term: {processed[0]}, C-term: {processed[1]})"
        )
        return processed


# BindCraft ships inter_contact_distance at 20.0. Named so the anti-hotspot resolution can
# recognise the untouched default and know the caller did not choose it.
DEFAULT_CONTACT_RADIUS = 20.0

# Above this, naming hotspots was measured not to move the binder, so anti-hotspot steering
# with a larger radius is warned about rather than silently accepted.
STEERING_RADIUS_CEILING = 12.0


#: Shared explanations for the three groups retired with the developability terms.
_STRUCTURAL = (
    "removed with the structural loss terms: developability is no longer "
    "steered during hallucination, because ProteinMPNN rewrites a median 63.4% "
    "of the residues. Set nudgempnn_terms instead"
)

_ESM_LOSS = (
    "removed with the structural loss terms. ESM-2 is a ProteinMPNN logit bias "
    "now: add 'esm' to nudgempnn_terms and set nudgempnn_weight_esm"
)

_NUDGEMPNN = (
    "moved to the nudgeMPNN package, which owns the measured weights. Name "
    "terms in nudgempnn_terms and override a weight with "
    "nudgempnn_weight_<term>; the masks and the band are no longer set here"
)

#: Keys that were once settings and are not any more, mapped to what to do instead.
#: ``AdvancedSettings.from_dict`` rejects every key it does not define, and a retired
#: key would otherwise be reported as a possible misspelling of whatever it happens to
#: look like. A settings file carrying one was written against a version where it meant
#: something, so the error says what replaced it rather than guessing.
RETIRED_SETTINGS = {
    "partial_weights": (
        "removed: it had no effect after #57 made _register_loss_terms the single "
        "writer of opt['weights']. Set the ordinary weights_* keys instead -- "
        "{'i_con': x} is weights_con_inter: x"
    ),
    "weights_helix": (
        "removed: it was never read. The helix term's weight is weights_helicity, "
        "which reaches it through SystemValidator.load_helicity"
    ),
    "mutations_per_step": (
        "removed: it was never read. The mcmc and greedy algorithms take their "
        "mutation count from greedy_percentage, as ceil(length * pct / 100)"
    ),

    # the sap term
    "use_sap_loss": _STRUCTURAL,
    "use_sap_metric": _STRUCTURAL,
    "weights_sap": _STRUCTURAL,
    "sap_radius": _STRUCTURAL,
    "sap_neighbour_temperature": _STRUCTURAL,
    "sap_exposure_midpoint": _STRUCTURAL,
    "sap_exposure_scale": _STRUCTURAL,
    "sap_softmax_temperature": _STRUCTURAL,
    "sap_exclude_interface": _STRUCTURAL,
    "sap_interface_cutoff": _STRUCTURAL,
    "sap_trajectory_sd": _STRUCTURAL,
    # the patch term
    "use_patch_loss": _STRUCTURAL,
    "use_patch_metric": _STRUCTURAL,
    "weights_patch": _STRUCTURAL,
    "patch_burial_midpoint": _STRUCTURAL,
    "patch_burial_scale": _STRUCTURAL,
    "patch_trajectory_sd": _STRUCTURAL,
    # the off_epitope term
    "use_off_epitope_loss": _STRUCTURAL,
    "use_off_epitope_metric": _STRUCTURAL,
    "weights_off_epitope": _STRUCTURAL,
    "off_epitope_shell": _STRUCTURAL,
    "off_epitope_contact_distance": _STRUCTURAL,
    "off_epitope_trajectory_sd": _STRUCTURAL,
    # the buried_unsat term
    "use_buried_unsat_loss": _STRUCTURAL,
    "use_buried_unsat_metric": _STRUCTURAL,
    "weights_buried_unsat": _STRUCTURAL,
    "buried_unsat_hbond_distance": _STRUCTURAL,
    "buried_unsat_hbond_temperature": _STRUCTURAL,
    "buried_unsat_burial_cutoff": _STRUCTURAL,
    "buried_unsat_burial_temperature": _STRUCTURAL,
    "buried_unsat_include_sidechain_partners": _STRUCTURAL,
    "buried_unsat_include_sidechain_candidates": _STRUCTURAL,
    "buried_unsat_normalise": _STRUCTURAL,
    "buried_unsat_trajectory_sd": _STRUCTURAL,
    # the cavity term
    "use_core_packing_loss": _STRUCTURAL,
    "use_core_packing_metric": _STRUCTURAL,
    "weights_core_packing": _STRUCTURAL,
    "core_packing_target_density": _STRUCTURAL,
    "core_packing_core_cutoff": _STRUCTURAL,
    "core_packing_core_temperature": _STRUCTURAL,
    "core_packing_shortfall_temperature": _STRUCTURAL,
    # the interface_occupancy term
    "use_interface_occupancy_loss": _STRUCTURAL,
    "use_interface_occupancy_metric": _STRUCTURAL,
    "weights_interface_occupancy": _STRUCTURAL,
    "interface_occupancy_reference": _STRUCTURAL,
    "interface_occupancy_radius": _STRUCTURAL,
    "interface_occupancy_temperature": _STRUCTURAL,
    "interface_occupancy_deficit_temperature": _STRUCTURAL,
    "interface_occupancy_interface_cutoff": _STRUCTURAL,
    "interface_occupancy_interface_temperature": _STRUCTURAL,
    # the surface_hydrophobicity term
    "use_surface_hydrophobicity_loss": _STRUCTURAL,
    "use_surface_hydrophobicity_metric": _STRUCTURAL,
    "weights_surface_hydrophobicity": _STRUCTURAL,
    "surface_hydrophobicity_temperature": _STRUCTURAL,
    "surface_hydrophobicity_cutoff": _STRUCTURAL,
    "surface_hydrophobicity_exclude_interface": _STRUCTURAL,
    "surface_hydrophobicity_interface_cutoff": _STRUCTURAL,
    # the ESM-2 naturalness loss
    "use_esm_loss": _ESM_LOSS,
    "use_esm_metric": _ESM_LOSS,
    "weights_esm": _ESM_LOSS,
    "esm_model": _ESM_LOSS,
    "esm_weights_dir": _ESM_LOSS,
    "esm_dtype": _ESM_LOSS,
    "esm_pll_mode": _ESM_LOSS,
    "esm_mask_fraction": _ESM_LOSS,
    "esm_seq_source": _ESM_LOSS,
    "esm_remat": _ESM_LOSS,
    # the in-tree ProteinMPNN composition bias
    "mpnn_bias_weight_charge": _NUDGEMPNN,
    "mpnn_bias_mask_charge": _NUDGEMPNN,
    "mpnn_bias_charge_target_low": _NUDGEMPNN,
    "mpnn_bias_charge_target_high": _NUDGEMPNN,
    "mpnn_bias_charge_scale": _NUDGEMPNN,
    "mpnn_bias_charge_ph": _NUDGEMPNN,
    "mpnn_bias_weight_pi": _NUDGEMPNN,
    "mpnn_bias_mask_pi": _NUDGEMPNN,
    "mpnn_bias_pi_avoid_low": _NUDGEMPNN,
    "mpnn_bias_pi_avoid_high": _NUDGEMPNN,
    "mpnn_bias_pi_scale": _NUDGEMPNN,
    "mpnn_bias_pi_prefer": _NUDGEMPNN,
    "mpnn_bias_weight_oxidation": _NUDGEMPNN,
    "mpnn_bias_mask_oxidation": _NUDGEMPNN,
    "mpnn_bias_weight_hydrophobicity": _NUDGEMPNN,
    "mpnn_bias_mask_hydrophobicity": _NUDGEMPNN,
    "mpnn_bias_weight_esm": _NUDGEMPNN,
    "mpnn_bias_mask_esm": _NUDGEMPNN,
    "mpnn_bias_esm_model": _NUDGEMPNN,
    "mpnn_bias_esm_weights_dir": _NUDGEMPNN,
    "mpnn_bias_esm_dtype": _NUDGEMPNN,
    "mpnn_bias_esm_mode": _NUDGEMPNN,
    "mpnn_bias_esm_floor": _NUDGEMPNN,
    "mpnn_bias_temperature": _NUDGEMPNN,
    "mpnn_bias_surface_cutoff": _NUDGEMPNN,
    "mpnn_bias_interface_cutoff": _NUDGEMPNN,
    "mpnn_motif_weight_deamidation": _NUDGEMPNN,
    "mpnn_motif_weight_isomerisation": _NUDGEMPNN,
    "mpnn_motif_weight_glycosylation": _NUDGEMPNN,
}


@dataclass
class AdvancedSettings:
    """Advanced design algorithm settings"""

    # Algorithm selection
    design_algorithm: str = "4stage"
    use_multimer_design: bool = True
    enable_mpnn: bool = True

    # Paths
    af_params_dir: str | None = None
    dssp_path: str | None = None
    dalphaball_path: str | None = None
    model_path: str = "v_48_020"
    mpnn_weights: str = "soluble"

    # Design iterations
    #
    # logits_iterations is the first ("Test Logits") stage, which prescreens a
    # trajectory before the pLDDT gate decides whether to continue. It was
    # hardcoded at 50 in both design paths, which made the realised schedule
    #
    #     logits_iterations
    #       + max(0, soft_iterations - logits_iterations)   # second logits stage
    #       + temporary_iterations + hard_iterations + greedy_iterations
    #
    # rather than the sum of the four parameters: passing soft_iterations below
    # the hardcoded 50 skipped the *second* stage instead of shortening the
    # first. A "60-iteration" schedule therefore realised 95, which cost
    # partialbindcraft-experiments/short-schedule-control a correction, and no
    # schedule below 70 was reachable by configuration at all.
    #
    # NOTE when lowering it: the pLDDT prescreen gate (plddt_gate_logits,
    # default 0.65) is applied to the best iterate of THIS stage. Shortening it
    # moves the gate earlier in the trajectory, so more trajectories are
    # rejected for not having converged yet rather than for being bad. That is a
    # real effect of the setting and not a bug, but it is a separate mechanism
    # from design quality and has to be reported separately.
    logits_iterations: int = 50
    soft_iterations: int = 200
    temporary_iterations: int = 100
    hard_iterations: int = 50
    greedy_iterations: int = 50
    greedy_percentage: float = 5.0
    fix_seq: bool = False
    use_sidechains: bool = False
    use_wt_for_logit_init: bool = False
    # FASTA of binder sequences to warm-start de novo trajectories from, one per
    # trajectory, round-robin. Empty leaves the stock random start in place.
    seed_sequences_fasta: str = ''
    # Which stretch of that FASTA this process owns. A parallel run is one process per
    # task, each counting its own trajectories from 1, so without a partition every task
    # draws the same seeds and the arm's effective pool is one task's trajectory count.
    # The launcher sets these from the array task id and the array size; 0 of 1 is a
    # single task taking the whole pool.
    seed_pool_slice_index: int = 0
    seed_pool_slice_count: int = 1

    # Recycling settings
    num_recycles_design: int = 3
    num_recycles_validation: int = 3

    # Weights
    weights_plddt: float = 0.1
    weights_pae_intra: float = 0.01
    weights_pae_inter: float = 0.5
    weights_con_intra: float = 0.0
    weights_con_inter: float = 0.5
    weights_rg: float = 0.1
    weights_iptm: float = 0.01
    # The helix term's weight. It reaches add_helix_loss through
    # SystemValidator.load_helicity, which also implements random_helicity, so this is
    # the only key that drives it -- there is no separate weights_helix.
    weights_helicity: float = 0.0
    weights_termini_loss: float = 0.0

    # Contact definitions
    intra_contact_number: int = 1
    intra_contact_distance: float = 10.0
    inter_contact_number: int = 4
    inter_contact_distance: float = 20.0

    # Loss functions
    use_rg_loss: bool = True
    use_i_ptm_loss: bool = True
    use_termini_distance_loss: bool = False

    # Inter-chain steric-repulsion loss (partial hallucination ONLY).
    # Soft van-der-Waals wall on cross-chain heavy-atom pairs closer than
    # clash_repulsion_d0 Angstroms; gives the optimiser a gradient that pushes the
    # binder out of the target's volume instead of only rejecting clashes afterward.
    # Registered only on the partial-hallucination path, so it is inert (weight 0)
    # for de novo and redesign -- stock BindCraft is unchanged. Default OFF.
    use_clash_repulsion_loss: bool = False
    weights_clash_repulsion: float = 0.0
    clash_repulsion_d0: float = 3.5

    # ---- Anti-hotspots --------------------------------------------------
    # How TargetSettings.anti_hotspot_residues is acted on. A contact-based
    # repulsion term was measured over three formulations and does not relocate a
    # binder: contact terms carry a cutoff, so they exert no force toward surface
    # the binder is not already touching, and the optimiser lowers them by
    # weakening the interface instead of moving it.
    #
    #   "auto"     the default. Steer with "hotspots" when anti_hotspot_residues names
    #              something, and record occupancy only when it does not, so naming
    #              residues is enough on its own to act on them.
    #   "off"      record occupancy only, even with residues named.
    #   "centroid" add a cutoff-free term pulling the binder centroid toward the
    #              centroid of the allowed surface and away from the forbidden
    #              one, so the gradient points somewhere from any starting pose.
    #   "hotspots" name surface residues that are NOT anti-hotspots as ordinary
    #              hotspots, turning the constraint back into i_con, which works.
    #              Redrawn per trajectory, so successive trajectories try
    #              different allowed sites.
    anti_hotspot_strategy: str = "auto"
    weights_anti_hotspot_centroid: float = 0.0
    # How many hotspots the "hotspots" strategy draws, and the radius around the
    # seed residue they are taken from. They must describe ONE site: three
    # residues drawn independently from the whole surface spanned a median 28 A
    # on PD-L1, which no 60-100 residue binder can contact at once.
    anti_hotspot_n_hotspots: int = 3
    anti_hotspot_patch_radius: float = 12.0
    # Whether every trajectory targets the SAME drawn patch. Redrawing per trajectory
    # was measured on PD-L1 at an 8 A contact cutoff and does not steer: the share of
    # the interface on the avoided residues was 0.387 against 0.409 for no steering,
    # 95% CI [-0.097, +0.063]. Naming ONE fixed patch in the same configuration does
    # steer, 14 of 14 and 22 of 24 designs onto the named site, so a different site
    # each trajectory gives an inconsistent pull that never accumulates against the
    # target's preferred face. "fixed" draws once from anti_hotspot_draw_seed.
    # Weight of an independent penalty on the share of binder contact mass landing
    # on the anti-hotspot residues. Composes with whatever attraction is in play,
    # whether user hotspots or the "hotspots" strategy. Alone it does not steer, so
    # only set it alongside an attraction term that supplies a destination.
    weights_anti_hotspot_penalty: float = 0.0
    # Distance in Angstroms over which the penalty counts contact mass. 8.0 matches
    # the inter_contact_distance at which named hotspots were measured to steer.
    anti_hotspot_distance: float = 8.0
    anti_hotspot_draw: str = "fixed"
    anti_hotspot_draw_seed: int = 0
    # Exclusion loss for the cropped-away target (partial hallucination ONLY).
    # target_crop_pos / target_crop_radius remove distal target residues from the model so a
    # design step is cheaper; this term keeps the binder out of the volume those residues
    # occupy, using their coordinates as constants. Inert when nothing was cropped.
    # Default OFF.
    use_target_exclusion_loss: bool = False
    weights_target_exclusion: float = 0.0
    target_exclusion_d0: float = 3.5

    # Anchor loss for the cropped-away target (partial hallucination ONLY). Restrains distances
    # from the FIXED binder residues to the removed target residues to their input-complex values,
    # two-sided with a flat bottom. Cropping leaves the interface intact but makes the binder's
    # pose in the full-target frame under-determined; this restores the distance relationships the
    # crop deleted, without the removed residues entering the model. Inert when nothing was
    # cropped. Default OFF.
    use_target_anchor_loss: bool = False
    weights_target_anchor: float = 0.0
    target_anchor_tol: float = 1.0
    target_anchor_dmax: float = 30.0

    # Interface objective selector for the hallucination loss. One of
    # {"iptm", "ipsae", "actifptm"}; selects which differentiable interface
    # confidence score is driven (weighted by weights_iptm). Enables the
    # loss-function benchmarking experiment (modular substitution of the
    # interface objective). Default "iptm" reproduces stock BindCraft.
    loss_objective: str = "iptm"

    # ---- nudgeMPNN: the developability bias on ProteinMPNN's logits -----
    # The terms and their measured weights belong to the external nudgeMPNN
    # package; src/design/nudgempnn_bias.py is the adapter and its docstring is
    # the reference. They bias ProteinMPNN's logits rather than the
    # hallucination loss because ProteinMPNN rewrites a median 63.4% of the
    # residues.
    #
    # Empty is off: nothing is written to the model's inputs and sampling is
    # ProteinMPNN's own computation bit for bit.
    #
    #   hyd  apolar residues on the exposed surface, off the interface  (3.0)
    #   ox   exposed methionine and tryptophan                          (3.0)
    #   chg  net charge outside -2..+2 e       (1.0, needs the sampler)
    #   mot  NG/NS/NT, DG/DP, N-X-S/T sequons  (2.0, needs the sampler)
    #   esm  what ESM-2 expects at each position   (no measured weight)
    #
    # The best measured pair is "hyd,mot". The sampler is selected automatically.
    nudgempnn_terms: str = ""

    # Logit units. None takes the measured weight; esm has none.
    nudgempnn_weight_hyd: float | None = None
    nudgempnn_weight_ox: float | None = None
    nudgempnn_weight_chg: float | None = None
    nudgempnn_weight_mot: float | None = None
    nudgempnn_weight_esm: float | None = None

    # Per-class overrides for "mot". Unset, each class takes the mot weight.
    nudgempnn_motif_weight_deamidation: float | None = None   # NG / NS / NT
    nudgempnn_motif_weight_isomerisation: float | None = None  # DG / DP
    nudgempnn_motif_weight_glycosylation: float | None = None  # N-X-S/T, X != P

    # ESM-2 profile, for "esm". Convert the weights once with
    # `python -m nudgempnn.esm.convert`, found through nudgempnn_esm_weights_dir
    # or $NUDGEMPNN_ESM2_DIR. masked_full is L forward passes and the
    # masked-marginal estimate; unmasked is one pass.
    nudgempnn_esm_model: str = "esm2_t33_650M_UR50D"
    nudgempnn_esm_weights_dir: str | None = None
    nudgempnn_esm_dtype: str = "float32"
    nudgempnn_esm_mode: str = "masked_full"
    nudgempnn_esm_mask: str = "all"
    nudgempnn_esm_floor: float = -8.0

    # Masking geometry, shared by every term; these are the measured defaults.
    nudgempnn_temperature: float = 0.25
    nudgempnn_surface_cutoff: float = 2.0
    nudgempnn_interface_cutoff: float = 8.0

    # Template settings
    rm_template_seq_design: bool = True
    rm_template_sc_design: bool = False
    rm_binder_seq_design: bool = True
    rm_binder_sc_design: bool = True
    rm_template_seq_predict: bool = True
    rm_template_sc_predict: bool = False
    predict_initial_guess: bool = True
    predict_bigbang: bool = False

    # Sampling
    sample_models: bool = True
    random_helicity: bool = False

    # Per-stage multipliers on the loss weights, as {stage: {loss_key: multiplier}}.
    # The stages of the 4-stage algorithm are "logits", "logits_extra", "soft",
    # "hard" and "greedy". A multiplier scales the weight the term was registered
    # with, so 0.0 silences a term for that stage and 1.0 leaves it alone. A stage
    # absent from the dict, and a term absent from a stage, both take 1.0. An empty
    # dict holds every weight at its configured value for the whole trajectory.
    stage_weight_multipliers: dict[str, dict[str, float]] = field(default_factory=dict)

    # Beta optimization
    optimise_beta: bool = True
    optimise_beta_recycles_design: int = 6
    optimise_beta_recycles_valid: int = 6
    optimise_beta_extra_soft: int = 100
    optimise_beta_extra_temp: int = 50

    # MPNN settings
    num_seqs: int = 200
    sampling_temp: float = 0.1
    backbone_noise: float = 0.0
    mpnn_fix_interface: bool = True

    omit_AAs: str | None = "C"
    force_reject_AA: bool = True
    mpnn_seqid_threshold: float = 0.0

    # pLDDT gates between design stages.
    #
    # A trajectory is abandoned when the binder's mean pLDDT falls at or below the gate for
    # the stage it just finished. The defaults are the values BindCraft has always applied.
    #
    # These are the right thresholds for de novo binder design, where the binder is a small
    # protein that should fold confidently on its own. They are wrong for partial
    # hallucination of a fragment cut out of a larger fold -- an LRR solenoid slice, a
    # domain lifted from a complex -- because the harness folds the fragment from sequence
    # alone, without the template context that holds it together. The pLDDT deficit that
    # follows is an artifact of the measurement, not a property of the design, and on the
    # I-receptor island runs it discarded 95% of all trajectories, 3,503 of which had
    # already completed every design stage.
    #
    # plddt_gate_fallback_margin is the second tier. A trajectory the gate rejects is
    # offered a bar that much lower, and continues if it clears it, logged as having passed
    # only the relaxed tier. Set the margin to the pLDDT deficit you believe is harness
    # artifact rather than real -- for the I-receptor island that was measured at about
    # 0.36 by templating both chains. It defaults to 0.0, so the fallback never fires and
    # behaviour is unchanged unless a settings file asks for it.
    plddt_gate_logits: float = 0.65
    plddt_gate_softmax: float = 0.65
    plddt_gate_onehot: float = 0.65
    plddt_gate_final: float = 0.70
    plddt_gate_fallback_margin: float = 0.0

    # Trajectory limits
    # `max_trajectories` takes either None or False to mean no limit.
    max_trajectories: int | None = None
    max_mpnn_sequences: int = 3
    start_monitoring: int = 50
    acceptance_rate: float = 0.1
    enable_rejection_check: bool = False

    # Output settings
    save_design_animations: bool = False
    save_design_trajectory_plots: bool = True
    save_trajectory_pickle: bool = False
    save_mpnn_fasta: bool = False
    remove_unrelaxed_trajectory: bool = True
    remove_unrelaxed_complex: bool = True
    remove_binder_monomer: bool = True
    zip_animations: bool = False
    zip_plots: bool = False

    # Debug settings
    debug_logits: bool = False

    # Starting stats
    save_starting_stats: bool = False

    # Systems / throughput optimizations (parity-safe; ON by default)
    # enable_compilation_cache: use JAX's on-disk persistent compilation cache so the
    # AF2 XLA executable is compiled once and reused across trajectories / re-predictions
    # (and across processes), instead of recompiling (~30-40s) each trajectory. Bit-exact:
    # it loads an identical compiled executable, so all metrics (plddt/ptm/i_ptm/pae) are
    # unchanged. The cache is process-global, so it also covers the design (hallucination)
    # model, not just validation. compilation_cache_dir: optional directory (None -> first
    # writable of $XDG_CACHE_HOME/$TMPDIR/cwd). Point at shared scratch to share across workers.
    # Measured on the partial path: a 3-trajectory run 24m51s -> 18m16s (~26%), with the
    # first predict 38.1s -> 7.0s once a compatible executable is on disk. It was default
    # OFF while that A/B ran; the A/B has concluded, and both of its arms set the flag
    # explicitly, so they are unaffected by this default. Set false to opt out.
    enable_compilation_cache: bool = True
    compilation_cache_dir: str | None = None
    # phase_timing_csv: absolute path to a CSV that receives one row per phase of the
    # run (process start-up, engine init, each trajectory, each relaxation, each
    # validation model build and re-prediction). Off when null. A run's wall time is
    # more than the sum of its trajectory times, and this is what lets the remainder
    # be attributed rather than left as a residual. Several workers may share one file.
    phase_timing_csv: str | None = None
    # run_seed: seeds numpy's global generator once at the start of a run, so the
    # sequence of trajectory seeds and binder lengths repeats for any run given the
    # same value. Null leaves the generator unseeded, which is what a design campaign
    # wants. Set it on both arms of an A/B, where unmatched trajectories differ in
    # difficulty by more than the thing under test. Not bc_fixed_seed, which pins
    # every trajectory of a run to one seed and makes them identical.
    run_seed: int | None = None
    # use_pyrosetta: false swaps RosettaScorer for FreeScorer, so relax runs under
    # OpenMM and interface scoring under Biopython/FreeSASA/sc-rs. Eight of the
    # fourteen interface quantities are then placeholder constants rather than
    # measurements, and the relaxed structure differs, so the two modes' CSVs are
    # not poolable. BINDCRAFT_USE_PYROSETTA=0 and --no-pyrosetta both force it off.
    use_pyrosetta: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'AdvancedSettings':
        """Create AdvancedSettings from a settings dict, rejecting unknown keys.

        An unknown key used to be dropped without a word. Every optional term in
        this fork is switched on by one, so ``nudgempnn_term: hyd`` -- singular --
        would complete normally with the bias off: a treatment arm identical to
        its control. Two pilots were voided that way before this check existed.
        """
        _reject_unknown_keys(
            cls, data, RETIRED_SETTINGS, "advanced settings",
            "\nEvery optional term is switched on by one of these keys, so a "
            "misspelling leaves the term off and the run looks configured. "
            "See docs/ref/advanced-settings.md for the full list.")

        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        filtered_data = cls.perform_advanced_settings_check(filtered_data)

        return cls(**filtered_data)

    @staticmethod
    def perform_advanced_settings_check(advanced_settings):
        """Normalize and validate advanced settings after loading.

        Sanitizes the ``omit_AAs`` field -- empty/false-y values become ``None`` and
        string values are stripped -- and refuses settings that would be read by nothing
        or consumed deep inside a jitted callback hours into a run.

        Args:
            advanced_settings: Raw advanced-settings dict to normalize in place.

        Returns:
            The normalized advanced-settings dict.
        """
        # check formatting of omit_AAs setting. Only when the key is present: a settings
        # file carries the keys it changes and nothing else, and reading it unconditionally
        # raised KeyError on any file that left omit_AAs to its default.
        if "omit_AAs" in advanced_settings:
            if advanced_settings["omit_AAs"] in [None, False, '']:
                advanced_settings["omit_AAs"] = None
            elif isinstance(advanced_settings["omit_AAs"], str):
                advanced_settings["omit_AAs"] = advanced_settings["omit_AAs"].strip()

        # BINDCRAFT_USE_PYROSETTA, when set, wins over the settings file. It is how a
        # PyRosetta-free container forces free mode without editing every settings JSON.
        env_use_pyrosetta = os.environ.get("BINDCRAFT_USE_PYROSETTA")
        if env_use_pyrosetta is not None and env_use_pyrosetta != "":
            advanced_settings["use_pyrosetta"] = (
                env_use_pyrosetta.lower() not in ("0", "false", "no")
            )

        # Validate the enums up front. These are consumed deep inside a
        # jitted callback, where a typo surfaces as a confusing trace-time
        # error hours into a run.
        _choices = {
            "anti_hotspot_strategy": ("auto", "off", "centroid", "hotspots"),
            "anti_hotspot_draw": ("fixed", "per_trajectory"),
            "design_algorithm": ("2stage", "3stage", "4stage", "greedy", "mcmc",
                                 "pssm_semigreedy"),
            "loss_objective": ("iptm", "ipsae", "actifptm"),
        }
        for key, allowed in _choices.items():
            value = advanced_settings.get(key)
            if value is not None and value not in allowed:
                raise ValueError(
                    f"{key} must be one of {allowed}, got {value!r}"
                )

        # The per-stage loss schedule names the stages of the 4-stage algorithm and is
        # applied only by it, so on any other algorithm it is read by nothing.
        # `_run_design_algorithm` refuses the combination as well, but that is reached
        # once a trajectory is already under way -- after prep_inputs, after the AF2
        # model is built and while a GPU is held. Both keys are in this dict, so the
        # mistake is catchable before any of that.
        schedule = advanced_settings.get("stage_weight_multipliers")
        algorithm = advanced_settings.get("design_algorithm", "4stage")
        if schedule and algorithm != "4stage":
            raise ValueError(
                f"stage_weight_multipliers is set, but design_algorithm is "
                f"{algorithm!r}. The schedule names the stages of the 4-stage "
                f"algorithm and is applied only by it, so on {algorithm!r} it would "
                f"silently do nothing. Set design_algorithm to '4stage', or remove "
                f"stage_weight_multipliers."
            )

        # Validated up front: a typo here only surfaces once a trajectory
        # reaches the MPNN stage, minutes of AlphaFold2 later.
        terms = advanced_settings.get("nudgempnn_terms")
        if terms:
            try:
                from nudgempnn import TERMS as _NUDGE_TERMS
            except ImportError:            # not installed: the adapter says so
                _NUDGE_TERMS = ("hyd", "ox", "chg", "mot", "esm")
            named = [t.strip() for t in str(terms).replace(" ", ",").split(",")
                     if t.strip()]
            unknown = [t for t in named if t not in _NUDGE_TERMS]
            if unknown:
                raise ValueError(
                    f"nudgempnn_terms names unknown term(s) {unknown}; known: "
                    f"{sorted(_NUDGE_TERMS)}"
                )
            if "esm" in named and not advanced_settings.get("nudgempnn_weight_esm"):
                raise ValueError(
                    "nudgempnn_terms includes 'esm', which has no measured "
                    "weight -- it was not in the screen the other four terms "
                    "were scored on. Set nudgempnn_weight_esm, or drop 'esm'."
                )

        # A weight is a positive strength on a quantity being discouraged.
        for key in ("nudgempnn_weight_hyd", "nudgempnn_weight_ox",
                    "nudgempnn_weight_chg", "nudgempnn_weight_mot",
                    "nudgempnn_weight_esm",
                    "nudgempnn_motif_weight_deamidation",
                    "nudgempnn_motif_weight_isomerisation",
                    "nudgempnn_motif_weight_glycosylation"):
            value = advanced_settings.get(key)
            if value is not None and float(value) < 0:
                raise ValueError(f"{key} must be >= 0, got {value!r}")

        _mask_rules = ("exposed_non_interface", "non_interface", "exposed",
                       "buried", "interface", "all")
        mask = advanced_settings.get("nudgempnn_esm_mask")
        if mask is not None and mask not in _mask_rules:
            raise ValueError(
                f"nudgempnn_esm_mask must be one of {_mask_rules}, got {mask!r}"
            )

        mode = advanced_settings.get("nudgempnn_esm_mode")
        if mode is not None and mode not in ("masked_full", "unmasked"):
            raise ValueError(
                "nudgempnn_esm_mode must be one of ('masked_full', "
                f"'unmasked'), got {mode!r}. 'masked_subset' scores only a "
                "random subset of positions and cannot produce a complete "
                "profile."
            )

        dtype = advanced_settings.get("nudgempnn_esm_dtype")
        if dtype is not None and dtype not in ("float32", "bfloat16"):
            raise ValueError(
                f"nudgempnn_esm_dtype must be one of ('float32', 'bfloat16'), "
                f"got {dtype!r}"
            )

        for key in ("nudgempnn_temperature", "nudgempnn_surface_cutoff",
                    "nudgempnn_interface_cutoff"):
            value = advanced_settings.get(key)
            if value is not None and float(value) <= 0:
                raise ValueError(f"{key} must be > 0, got {value!r}")

        return advanced_settings


@dataclass
class FilterSettings:
    """Filter thresholds for design acceptance"""

    filters: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'FilterSettings':
        """Create FilterSettings from dictionary"""
        return cls(filters=data)

    def get_filter(self, key: str) -> dict[str, Any] | None:
        """Get a specific filter by key"""
        return self.filters.get(key)


class SettingsManager:
    """Manages all settings for BindCraft pipeline"""
    file_paths: dict[str, str]

    def __init__(
        self,
        target_settings: TargetSettings,
        advanced_settings: AdvancedSettings,
        filter_settings: FilterSettings,
        file_paths: dict[str, str]
    ):
        """Initialize the manager from already-parsed settings objects.

        Args:
            target_settings: Target/design settings.
            advanced_settings: Advanced design and runtime settings.
            filter_settings: Filter thresholds for design acceptance.
            file_paths: Mapping of the source JSON file paths
                (keys ``settings``, ``filters``, ``advanced``).
        """
        self.target = target_settings
        self.advanced = advanced_settings
        self.filters = filter_settings
        self.file_paths = file_paths

    @classmethod
    def from_json_files(
        cls,
        settings_path: str,
        filters_path: str,
        advanced_path: str
    ) -> 'SettingsManager':
        """Load settings from JSON files"""

        with open(settings_path) as f:
            target_data = json.load(f)

        with open(filters_path) as f:
            filters_data = json.load(f)

        with open(advanced_path) as f:
            advanced_data = json.load(f)

        file_paths = {
            'settings': settings_path,
            'filters': filters_path,
            'advanced': advanced_path
        }

        return cls(
            target_settings=TargetSettings.from_dict(target_data),
            advanced_settings=AdvancedSettings.from_dict(advanced_data),
            filter_settings=FilterSettings.from_dict(filters_data),
            file_paths=file_paths
        )

    def validate_and_configure_paths(self, bindcraft_folder: str) -> None:
        """Validate and configure paths in advanced settings"""
        if bindcraft_folder == "colab":
            self.advanced.af_params_dir = '/content/bindcraft/params/'
            self.advanced.dssp_path = '/content/bindcraft/functions/dssp'
            self.advanced.dalphaball_path = '/content/bindcraft/functions/DAlphaBall.gcc'
        else:
            if not self.advanced.af_params_dir:
                self.advanced.af_params_dir = bindcraft_folder
            if not self.advanced.dssp_path:
                self.advanced.dssp_path = os.path.join(bindcraft_folder, 'functions', 'dssp')
            if not self.advanced.dalphaball_path:
                self.advanced.dalphaball_path = os.path.join(
                    bindcraft_folder, "functions", "DAlphaBall.gcc"
                )

    def get_af2_models(self):
        """Get AlphaFold2 model settings"""
        if self.advanced.use_multimer_design:
            design_models = [0, 1, 2, 3, 4]
            prediction_models = [0, 1]
            multimer_validation = False
        else:
            design_models = [0, 1]
            prediction_models = [0, 1, 2, 3, 4]
            multimer_validation = True

        return design_models, prediction_models, multimer_validation
