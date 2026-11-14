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


@dataclass
class PartialDesignSettings:
    """Settings describing which regions of an existing binder to redesign.

    Used by the partial-hallucination design mode to mark the loop/variable
    regions that should be re-hallucinated while the remaining positions are
    held fixed.

    Attributes:
        loops: Loop/variable regions to redesign.
        order: Chain/segment order describing how the regions are assembled.
        binder_chain: Chain identifier of the binder in the input PDB.
        positions: Comma-separated residue positions to keep fixed (optional).
    """
    loops: list
    order: list
    binder_chain: str
    positions: str | None = None

    # def __init__(self, loops: int, order: list, binder_chain: str,
    #              positions: Optional[str] = None):
    #     self.loops = loops
    #     self.order = order
    #     self.binder_chain = binder_chain
    #     self.positions = positions


#: The values ``design_mode`` accepts. ``BinderDesigner`` dispatches on exactly these
#: strings, so a value outside the set has to be rejected rather than defaulted: an
#: unrecognised mode used to fall through to de novo design, which completes normally and
#: produces a full set of designs with nothing held fixed.
DESIGN_MODES = ("binder", "partial", "binder_redesign")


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
    loops: list = field(default_factory=list)
    order: list = field(default_factory=list)
    binder_chain: str = ''
    # // TODO: update positions to be binder_fixed_positions
    positions: str | None = None
    target_fixed_positions: str | None = None
    length_adjustments: list | None = None  # List of length changes for variable regions [0,0,3,0]
    terminal_extensions: list | None = (
        None  # List of [N-terminal, C-terminal] extensions as integers or ranges ["5-10", "8-12"]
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

        # `lengths` is read unconditionally, in every design mode, to draw the
        # binder length (binder_designer.py, `min(...)`/`max(...)`). The field
        # defaults to an empty list, and only design_path, starting_pdb and
        # chains are required, so a short settings file used to load cleanly and
        # then die on `min() iterable argument is empty` once a GPU was already
        # held. Fail here instead, naming the key.
        if not self.lengths:
            raise ValueError(
                "lengths must name at least one binder length, e.g. [65, 150]; "
                "the binder length of every trajectory is drawn from this range"
            )
        if any(int(value) <= 0 for value in self.lengths):
            raise ValueError(f"lengths must all be positive, got {self.lengths!r}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'TargetSettings':
        """Create TargetSettings from dictionary"""
        # print(f'{data=}')
        # partial_settings = PartialDesignSettings(
        #     loops=data.pop("loops", 1),
        #     order=data.pop("order", []),
        #     binder_chain=data.pop("binder_chain", ""),
        #     positions=data.pop("positions", None)
        # )
        # data['partial_settings'] = partial_settings
        # print(f'{partial_settings=}')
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
        loops: Variable loop regions (partial mode).
        order: Segment order (partial mode).
        binder_chain: Chain identifier of the binder (partial/redesign modes).
        positions: Comma-separated binder positions to keep fixed (optional).
        target_fixed_positions: Target residues to keep fixed (optional).
        length_adjustments: Per-region length deltas; ints or "min-max" ranges.
        terminal_extensions: ``[N-terminal, C-terminal]`` extensions; ints or ranges.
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
    loops: list = field(default_factory=list)
    order: list = field(default_factory=list)
    binder_chain: str = ''
    # // TODO: update positions to be binder_fixed_positions
    positions: str | None = None
    target_fixed_positions: str | None = None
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
        """Process length_adjustments and terminal_extensions to resolve any ranges."""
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
        return [cls._parse_adjustment_value(v, rng) for v in values]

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

    # @classmethod
    # def from_dict(cls, data: Dict[str, Any]) -> 'TargetSettings':
    #     """Create TargetSettings from dictionary"""
    #     print(f'{data=}')
    #     partial_settings = PartialDesignSettings(
    #         loops=data.pop("loops", 1),
    #         order=data.pop("order", []),
    #         binder_chain=data.pop("binder_chain", ""),
    #         positions=data.pop("positions", None)
    #     )
    #     # print(f'{partial_settings=}')
    #     return cls(partial_settings=partial_settings, **data)



# BindCraft ships inter_contact_distance at 20.0. Named so the anti-hotspot resolution can
# recognise the untouched default and know the caller did not choose it.
DEFAULT_CONTACT_RADIUS = 20.0

# Above this, naming hotspots was measured not to move the binder, so anti-hotspot steering
# with a larger radius is warned about rather than silently accepted.
STEERING_RADIUS_CEILING = 12.0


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

    # ---- ESM-2 naturalness loss ------------------------------------------
    # Differentiable pseudo-log-likelihood of the designed binder sequence
    # under ESM-2, added as a hallucination loss term (see
    # docs/esm2_naturalness_loss.md and src/design/esm_loss.py).
    #
    # OFF BY DEFAULT and deliberately so. This term optimises the binder
    # *monomer*'s sequence naturalness, which says nothing about the
    # interface: it cannot raise binding affinity on its own, and at high
    # weight it trades binding for naturalness, because de novo binders are
    # legitimately less "natural" than evolved proteins. Use it as a weight
    # sweep with the interface objective fixed, and judge on a held-out
    # binding battery -- never on PLL, which is the optimised quantity.
    #
    # use_esm_metric alone (weight 0) is the recommended on-ramp: it logs
    # naturalness per trajectory without steering anything.
    use_esm_loss: bool = False
    use_esm_metric: bool = False
    weights_esm: float = 0.0

    # Checkpoint to use. Larger is a better language model but costs a
    # resident forward+backward pass next to AF2-multimer every step:
    # 8M/35M/150M/650M/3B ~ 0.03/0.14/0.6/2.6/11.4 GB of float32 weights.
    esm_model: str = "esm2_t33_650M_UR50D"
    # Directory holding the converted <model>.npz/.json produced by
    # tools/convert_esm2_weights.py. None -> $BINDCRAFT_ESM2_DIR, else
    # <repo>/params/esm2_jax.
    esm_weights_dir: str | None = None
    # "float32" (reference-exact) or "bfloat16" (about half the memory).
    esm_dtype: str = "float32"

    # PLL estimator: "masked_subset" (default; random Bernoulli mask, one
    # forward pass, scores masked positions -- the proper naturalness
    # objective at affordable cost), "unmasked" (cheapest, weaker signal),
    # or "masked_full" (exact masked-marginal, L forward passes; for
    # metric-only scoring and validating the cheaper estimators).
    esm_pll_mode: str = "masked_subset"
    esm_mask_fraction: float = 0.15
    # Which ColabDesign sequence representation to score. "soft" is the
    # default because it is a softmax and therefore always a valid
    # probability distribution; "pseudo" is what AF2 consumes but during the
    # initial logits stage it is raw unnormalised logits.
    esm_seq_source: str = "soft"
    # Rematerialise ESM-2 blocks in the backward pass: less activation
    # memory (which is what usually runs out beside AF2), ~1 extra forward
    # of compute.
    esm_remat: bool = True

    # ---- Surface-hydrophobicity nudge -----------------------------------
    # Differentiable analogue of the Surface_Hydrophobicity metric BindCraft
    # gates on (fraction of surface residues that are apolar or F/W/Y, with
    # "surface" from Rosetta's sidechain-neighbour LayerSelector). Validated
    # against PyRosetta on 624 real designs: Pearson 0.961, MAE 0.015.
    #
    # This is a NUDGE, not a gate. It is motivated by hydrophobicity being
    # ORTHOGONAL to binding quality (Spearman +0.049), which is what makes
    # movement along it cheap -- not by it predicting binding, which it does
    # not. Judge it at MATCHED binding quality, never on pooled means.
    #
    # Costs no extra model: it is arithmetic on AF2's backbone coordinates and
    # the soft sequence.
    use_surface_hydrophobicity_loss: bool = False
    use_surface_hydrophobicity_metric: bool = False
    weights_surface_hydrophobicity: float = 0.0
    # Softness of the surface-membership sigmoid. 0.25 gave the closest
    # agreement with PyRosetta; 0 recovers the hard cutoff exactly.
    surface_hydrophobicity_temperature: float = 0.25
    # Burial below which a residue counts as surface (Rosetta default 2.0).
    surface_hydrophobicity_cutoff: float = 2.0
    # Exclude interface residues from the term. Default True: BindCraft's own
    # metric is computed on the binder chain alone, so the interface face counts
    # as surface and minimising it strips the hydrophobics that drive binding
    # (measured: interface hydrophobicity -12.4 pts at weight 1.0, CI excluding
    # zero). Masking targets aggregation-prone patches away from the binding
    # site instead. Set False to reproduce the naive/unmasked behaviour.
    surface_hydrophobicity_exclude_interface: bool = True
    surface_hydrophobicity_interface_cutoff: float = 8.0

    # ---- Spatial aggregation propensity (SAP) ---------------------------
    # Chennamsetty et al. (2009) patch hydrophobicity: per residue, the sum
    # over spatial neighbours of relative side-chain exposure x glycine-centred
    # Black & Mould hydrophobicity. The loss is a soft maximum, because
    # aggregation is driven by the worst patch and not by a whole-chain mean.
    #
    # A SURROGATE for the reference statistic, not an implementation of it:
    # relative SASA is replaced by a graded function of the shared
    # sidechain-neighbour count and the 5 A side-chain-atom neighbourhood by a
    # soft CB-CB shell. See src/design/sap_loss.py and
    # docs/nudge_loss_terms.md for the measured agreement.
    use_sap_loss: bool = False
    use_sap_metric: bool = False
    weights_sap: float = 0.0

    # Exposed surface mass of the binder, src/design/patch_loss.py. The two
    # burial constants convert a sidechain-neighbour count into an exposure and
    # are measured per pool; the defaults are the pooled median and half the
    # interquartile range over the hallucinated poses of backbone-pool-20261003.
    use_patch_loss: bool = False
    use_patch_metric: bool = False
    weights_patch: float = 0.0
    patch_burial_midpoint: float = 1.621
    patch_burial_scale: float = 1.085
    patch_trajectory_sd: float = 1.0
    # Soft CB-CB neighbourhood radius and its softness, angstrom.
    sap_radius: float = 6.0
    sap_neighbour_temperature: float = 1.5
    # Burial count at which the graded exposure is 0.5, and its width.
    sap_exposure_midpoint: float = 3.5
    sap_exposure_scale: float = 0.75
    # Temperature of the soft maximum over per-residue SAP.
    sap_softmax_temperature: float = 0.15
    # Drop interface residues from the quantity minimised. Default True for the
    # same reason as the hydrophobicity term: the binding face is legitimately
    # hydrophobic and legitimately exposed. The delivered-design endpoint is
    # sap_max over the whole binder, so a patch on the binding face is out of
    # this term's reach; both quantities are logged at weight 0.
    sap_exclude_interface: bool = True
    sap_interface_cutoff: float = 8.0
    # The term is divided by this before the weight is applied, so a weight is
    # in standard deviations of the term's own across-trajectory variation and
    # means the same thing as the same weight on another term. Measured at the
    # final hallucination iteration of the 12 instrumented PD-L1 trajectories of
    # the nudge-sap-loss pilot. Not the reference metric's pool sd, which is
    # 0.125 for sap_max on the 624-design nudge-screen pool.
    sap_trajectory_sd: float = 0.2935

    # ---- Off-epitope contact fraction -----------------------------------
    # 1 - (binder-target contact on the epitope) / (all binder-target contact),
    # read off the distogram contact map, so no extra AlphaFold2 call. The
    # epitope is the hotspot set plus every target residue whose CA is within
    # off_epitope_shell of a hotspot CA. Requires a hotspot set: the term
    # raises rather than silently becoming a non-treatment.
    use_off_epitope_loss: bool = False
    use_off_epitope_metric: bool = False
    weights_off_epitope: float = 0.0
    off_epitope_shell: float = 8.0
    off_epitope_contact_distance: float = 8.0
    # As sap_trajectory_sd. Measured on the 12 instrumented PD-L1 trajectories
    # of the nudge-epitope-loss pilot. Not the reference metric's pool sd, which
    # is 0.128 for off_epitope_fraction on the 624-design nudge-screen pool.
    off_epitope_trajectory_sd: float = 0.0552

    # ---- Buried unpaired polar atoms ------------------------------------
    # A soft count of polar atoms that are buried and have no polar partner of
    # another residue within buried_unsat_hbond_distance. Candidates are
    # backbone N and O, which AlphaFold2 places exactly, plus one side-chain
    # pseudo-atom per residue on the CA->CB ray carrying the expected number of
    # side-chain N/O atoms. That pseudo-atom is also a partner, which is what
    # keeps a sequence gradient in the term.
    #
    # Measured Spearman +0.36 against the pre-registered geometric reference
    # and +0.48 against PyRosetta's BuriedUnsatHbonds on the relaxed monomer.
    # See docs/nudge_loss_terms.md.
    use_buried_unsat_loss: bool = False
    use_buried_unsat_metric: bool = False
    weights_buried_unsat: float = 0.0
    buried_unsat_hbond_distance: float = 3.5
    buried_unsat_hbond_temperature: float = 0.4
    buried_unsat_burial_cutoff: float = 4.0
    buried_unsat_burial_temperature: float = 1.0
    buried_unsat_include_sidechain_partners: bool = True
    buried_unsat_include_sidechain_candidates: bool = True
    # Divide the count by binder length, so one weight means the same thing
    # across the 60-100 length band. The raw count is logged either way.
    buried_unsat_normalise: bool = True
    # As sap_trajectory_sd, and applied after the length division above.
    # Measured on the 12 instrumented PD-L1 trajectories of the
    # nudge-buried-polars-loss pilot. Not the reference metric's pool sd, which
    # is 1.64 atoms for buried_unsat_polars on the 624-design nudge-screen pool.
    buried_unsat_trajectory_sd: float = 0.00484

    # ---- Core packing: cavity penalty -----------------------------------
    # Mean shortfall of core residues below a target sidechain-neighbour
    # density. The shortfall is one-sided so a well-packed residue contributes
    # nothing, and core membership is taken under stop_gradient so the descent
    # direction is to fill the void rather than to stop counting the residue as
    # core.
    #
    # It does not track compute_packing_score on the binder monomer: measured
    # Spearman +0.01 on 100 real designs, and no backbone summary tried reaches
    # |rho| 0.15. BindCraft's PackStat column is a different quantity — the
    # interface packstat of the relaxed complex — and was not measured. See
    # docs/nudge_loss_terms.md.
    use_core_packing_loss: bool = False
    use_core_packing_metric: bool = False
    weights_core_packing: float = 0.0
    core_packing_target_density: float = 7.0
    core_packing_core_cutoff: float = 5.2
    core_packing_core_temperature: float = 0.75
    core_packing_shortfall_temperature: float = 1.0

    # ---- Interface interstitial occupancy --------------------------------
    # The interface-weighted mean of softplus(n* - n_k), where n_k is a soft
    # count of virtual CB centres within interface_occupancy_radius of residue
    # k over both chains of the complex, and interface membership is the same
    # soft cross-chain contact probability the hydrophobicity term uses. Taking
    # the mean rather than the sum means a larger interface does not lower the
    # penalty; the one-sided deficit means over-packing earns no credit.
    #
    # It is named for the occupancy statistic it computes, not for BindCraft's
    # PackStat column. Measured agreement with that column is in
    # docs/interface_occupancy.md.
    use_interface_occupancy_loss: bool = False
    use_interface_occupancy_metric: bool = False
    weights_interface_occupancy: float = 0.0
    # n*, the occupancy an interface residue is expected to reach. The median
    # over interface residues of the 624-design phase-A pool of
    # packstat-predictability, at the default radius and temperatures.
    interface_occupancy_reference: float = 11.62
    # Soft CB-CB neighbour shell the occupancy counts, angstrom, and its width.
    interface_occupancy_radius: float = 8.0
    interface_occupancy_temperature: float = 1.0
    # Softness of the one-sided deficit, in occupancy units. At 1.0 the deficit
    # is exactly softplus(n* - n_k).
    interface_occupancy_deficit_temperature: float = 1.0
    # Cross-chain contact cutoff and width defining interface membership.
    interface_occupancy_interface_cutoff: float = 8.0
    interface_occupancy_interface_temperature: float = 1.0

    # ---- ProteinMPNN composition bias -----------------------------------
    # Composition steering applied where it survives: ProteinMPNN rewrites a
    # median 63.4% of the hallucinated residues, so a term attached to the
    # hallucination loss does not reach the delivered design for any property
    # that follows from residue identity (measured backbone->MPNN correlation:
    # surface hydrophobicity -0.07, net charge -0.16, liability motifs +0.18).
    # Shape is steered in hallucination; composition is steered here.
    #
    # All weights are in logit units and default to 0. At 0 the MPNN inputs are
    # not touched and sampling is bit-for-bit the stock computation, which is
    # what makes the control arm of a paired experiment valid.

    # Per-position [L x 20] bias, added to the omit_AAs and fixed-position
    # biases ColabDesign already puts in the same input.
    #
    # Net charge is the highest-value axis of the fifteen measured: best-of-20
    # gain 3.84 elementary charges (1.55 SD), 59% of the variance still free
    # once backbone and MPNN weight set are both fixed, and BindCraft has no
    # filter, loss term or control on it anywhere. It is pushed only when the
    # binder sits outside the band, in the direction that closes the gap.
    mpnn_bias_weight_charge: float = 0.0
    mpnn_bias_mask_charge: str = "non_interface"
    mpnn_bias_charge_target_low: float = -6.0
    mpnn_bias_charge_target_high: float = 0.0
    mpnn_bias_charge_scale: float = 5.0
    mpnn_bias_charge_ph: float = 7.4

    # Isoelectric point, measured on the Bjellqvist titration curve and pushed OUT
    # of a band around the formulation pH rather than toward a target, because
    # solubility is worst where pI meets the buffer. The escape direction is
    # "low" by default: an acidic binder is the conventional preference and it
    # also moves away from the polyreactivity that a high positive charge
    # carries.
    mpnn_bias_weight_pi: float = 0.0
    mpnn_bias_mask_pi: str = "non_interface"
    mpnn_bias_pi_avoid_low: float = 6.4
    mpnn_bias_pi_avoid_high: float = 8.4
    mpnn_bias_pi_scale: float = 1.0
    mpnn_bias_pi_prefer: str = "low"

    # Oxidation-prone surface M/W: mean 1.72 per delivered design, only 18% of
    # designs at zero, and single-residue, so a static bias covers it fully.
    mpnn_bias_weight_oxidation: float = 0.0
    mpnn_bias_mask_oxidation: str = "exposed"

    mpnn_bias_weight_hydrophobicity: float = 0.0
    mpnn_bias_mask_hydrophobicity: str = "exposed_non_interface"

    # ESM-2 naturalness, as a per-position [L x 20] log-probability profile
    # rather than a residue-space direction. The profile is computed once per
    # trajectory on the sequence the backbone arrives with, in masked-marginal
    # mode (L forward passes of the checkpoint). A context-aware form inside
    # the decode loop would need one forward pass per position per sampled
    # sequence and is not affordable; what the precomputed form does not
    # capture is set out in src/design/esm_mpnn_bias.py.
    #
    # Default mask is "all": the endpoint is PLL over the whole binder and
    # naturalness has no interface/non-interface asymmetry.
    mpnn_bias_weight_esm: float = 0.0
    mpnn_bias_mask_esm: str = "all"
    mpnn_bias_esm_model: str = "esm2_t33_650M_UR50D"
    mpnn_bias_esm_weights_dir: str | None = None
    mpnn_bias_esm_dtype: str = "float32"
    mpnn_bias_esm_mode: str = "masked_full"
    # Floor on the centred log-probability, in logit units. ESM-2 assigns some
    # residues around -20; unclipped and scaled by a weight, that would start
    # to compete with the omit_AAs bias rather than nudge.
    mpnn_bias_esm_floor: float = -8.0


    # Masking geometry, shared with the hallucination-side term.
    mpnn_bias_temperature: float = 0.25
    mpnn_bias_surface_cutoff: float = 2.0
    mpnn_bias_interface_cutoff: float = 8.0

    # Context-aware bias: a static matrix cannot express a motif, because
    # whether G at i+1 is a liability depends on what is placed at i. The
    # member decoded last is penalised, so the decoding order stays random.
    mpnn_motif_weight_deamidation: float = 0.0     # NG / NS / NT
    mpnn_motif_weight_isomerisation: float = 0.0   # DG / DP
    mpnn_motif_weight_glycosylation: float = 0.0   # N-X-S/T, X != P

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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'AdvancedSettings':
        """Create AdvancedSettings from a settings dict, rejecting unknown keys.

        An unknown key used to be dropped without a word. Every optional term in
        this fork is switched on by one, so ``use_sap_los: true`` beside
        ``weights_sap: 1.5`` produced a run that completed normally with the term
        off -- a treatment arm identical to its control, indistinguishable in the
        outputs. ``docs/nudge_loss_terms.md`` records two pilots already voided by
        silent non-treatments, and ``TargetSettings.from_dict`` has always raised on
        a typo, so the two halves of the configuration disagreed about it.
        """
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = [k for k in data if k not in valid_fields]
        if unknown:
            import difflib

            lines = []
            for key in sorted(unknown):
                if key in RETIRED_SETTINGS:
                    lines.append(f"  {key!r} -- {RETIRED_SETTINGS[key]}")
                    continue
                near = difflib.get_close_matches(key, valid_fields, n=3, cutoff=0.7)
                lines.append(f"  {key!r}" + (f" -- did you mean {', '.join(near)}?"
                                             if near else ""))
            raise ValueError(
                "advanced settings contain keys this version does not define:\n"
                + "\n".join(lines)
                + "\nEvery optional term is switched on by one of these keys, so a "
                  "misspelling leaves the term off and the run looks configured. "
                  "See docs/ref/advanced-settings.md for the full list.")

        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        filtered_data = cls.perform_advanced_settings_check(filtered_data)

        return cls(**filtered_data)

    def perform_advanced_settings_check(advanced_settings, bindcraft_folder="~/BindCraft/"):
        """Normalize advanced settings after loading.

        Currently sanitizes the ``omit_AAs`` field: empty/false-y values become
        ``None`` and string values are stripped of surrounding whitespace.

        Args:
            advanced_settings: Raw advanced-settings dict to normalize in place.
            bindcraft_folder: BindCraft install root (reserved for path checks).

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

        # Validate the ESM-2 naturalness-loss enums up front. These are only
        # consumed deep inside a jitted loss callback, where a typo surfaces as
        # a confusing trace-time error hours into a run.
        _esm_choices = {
            "esm_pll_mode": ("masked_subset", "unmasked", "masked_full"),
            "esm_seq_source": ("soft", "pseudo", "hard"),
            "esm_dtype": ("float32", "bfloat16"),
            "anti_hotspot_strategy": ("auto", "off", "centroid", "hotspots"),
            "anti_hotspot_draw": ("fixed", "per_trajectory"),
        }
        for key, allowed in _esm_choices.items():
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

        temp = advanced_settings.get("surface_hydrophobicity_temperature")
        if temp is not None and float(temp) < 0:
            raise ValueError(
                f"surface_hydrophobicity_temperature must be >= 0, got {temp!r}"
            )

        # Validate the MPNN masking rules up front, for the same reason: a typo
        # only surfaces once a trajectory reaches the MPNN stage.
        _mask_rules = ("exposed_non_interface", "non_interface", "exposed",
                       "buried", "interface", "all")
        for key in ("mpnn_bias_mask_hydrophobicity", "mpnn_bias_mask_charge",
                    "mpnn_bias_mask_oxidation", "mpnn_bias_mask_pi",
                    "mpnn_bias_mask_esm"):
            value = advanced_settings.get(key)
            if value is not None and value not in _mask_rules:
                raise ValueError(
                    f"{key} must be one of {_mask_rules}, got {value!r}"
                )

        for lo_key, hi_key in (("mpnn_bias_charge_target_low",
                                "mpnn_bias_charge_target_high"),
                               ("mpnn_bias_pi_avoid_low",
                                "mpnn_bias_pi_avoid_high")):
            low = advanced_settings.get(lo_key)
            high = advanced_settings.get(hi_key)
            if low is not None and high is not None and float(low) > float(high):
                raise ValueError(
                    f"{lo_key} ({low!r}) is above {hi_key} ({high!r})"
                )

        prefer = advanced_settings.get("mpnn_bias_pi_prefer")
        if prefer is not None and prefer not in ("low", "high", "nearest"):
            raise ValueError(
                f"mpnn_bias_pi_prefer must be one of ('low', 'high', "
                f"'nearest'), got {prefer!r}"
            )

        mode = advanced_settings.get("mpnn_bias_esm_mode")
        if mode is not None and mode not in ("masked_full", "unmasked"):
            raise ValueError(
                "mpnn_bias_esm_mode must be one of ('masked_full', 'unmasked'), "
                f"got {mode!r}. 'masked_subset' scores only a random subset of "
                "positions and cannot produce a complete profile."
            )

        dtype = advanced_settings.get("mpnn_bias_esm_dtype")
        if dtype is not None and dtype not in ("float32", "bfloat16"):
            raise ValueError(
                f"mpnn_bias_esm_dtype must be one of ('float32', 'bfloat16'), "
                f"got {dtype!r}"
            )

        # The four H3 developability terms. Each is a positive weight on a
        # quantity that is minimised, so a negative weight would steer the
        # design the wrong way without any other symptom.
        for key in ("weights_sap", "weights_off_epitope", "weights_buried_unsat",
                    "weights_core_packing", "weights_patch"):
            value = advanced_settings.get(key)
            if value is not None and float(value) < 0:
                raise ValueError(f"{key} must be >= 0, got {value!r}")

        for key in ("sap_neighbour_temperature", "sap_exposure_scale",
                    "sap_softmax_temperature", "buried_unsat_hbond_temperature",
                    "buried_unsat_burial_temperature",
                    "core_packing_core_temperature",
                    "core_packing_shortfall_temperature",
                    "sap_trajectory_sd", "off_epitope_trajectory_sd",
                    "buried_unsat_trajectory_sd", "patch_burial_scale",
                    "patch_trajectory_sd"):
            value = advanced_settings.get(key)
            if value is not None and float(value) <= 0:
                raise ValueError(f"{key} must be > 0, got {value!r}")

        frac = advanced_settings.get("esm_mask_fraction")
        if frac is not None and not (0.0 < float(frac) <= 1.0):
            raise ValueError(
                f"esm_mask_fraction must be in (0, 1], got {frac!r}"
            )

        if advanced_settings.get("use_esm_loss") and not advanced_settings.get("weights_esm"):
            print(
                "WARNING: use_esm_loss is true but weights_esm is 0 -- the ESM-2 "
                "naturalness term will be computed (and paid for) without "
                "steering the design. Set use_esm_metric instead if that is what "
                "you meant."
            )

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

        # Validate omit_AAs format
        if self.advanced.omit_AAs in [None, False, '']:
            self.advanced.omit_AAs = None
        elif isinstance(self.advanced.omit_AAs, str):
            self.advanced.omit_AAs = self.advanced.omit_AAs.strip()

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
