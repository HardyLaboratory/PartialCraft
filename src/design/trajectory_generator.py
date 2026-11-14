"""Trajectory generation using ColabDesign for binder hallucination"""

import math
import os
import pickle
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
from colabdesign import clear_mem, mk_afdesign_model
from colabdesign.af.alphafold.common import residue_constants
from colabdesign.shared.prep import prep_pos

from src.config.settings import (
    DEFAULT_CONTACT_RADIUS,
    STEERING_RADIUS_CEILING,
    TrajectorySettings,
    realised_iterations,
)
from src.custom_design.colabdesign import mk_custom_af_model as mk_partial_binder_af_model

from ..analysis import StructureAnalyzer
from ..utils import phase_timer
from ..utils.dataframe_manager import DataFrameManager
from .burial_losses import (
    BURIED_UNSAT_TRAJECTORY_SD,
    add_buried_unsat_loss,
    add_buried_unsat_metric,
    add_core_packing_loss,
    add_core_packing_metric,
)
from .epitope_loss import TRAJECTORY_SD as OFF_EPITOPE_TRAJECTORY_SD
from .epitope_loss import add_off_epitope_loss, add_off_epitope_metric
from .esm_loss import add_esm_loss, add_esm_metric
from .hydrophobicity import add_surface_hydrophobicity_loss, add_surface_hydrophobicity_metric
from .interface_occupancy import add_interface_occupancy_loss, add_interface_occupancy_metric
from .loss_functions import (
    add_actifptm_loss,
    add_anti_hotspot_centroid_loss,
    add_anti_hotspot_penalty,
    add_clash_repulsion_loss,
    add_helix_loss,
    add_i_ptm_loss,
    add_interface_metrics,
    add_ipsae_loss,
    add_rg_loss,
    add_target_anchor_loss,
    add_target_exclusion_loss,
    add_termini_distance_loss,
)
from .patch_loss import PATCH_MIDPOINT, PATCH_SCALE, PATCH_TRAJECTORY_SD, add_patch_loss
from .sap_loss import TRAJECTORY_SD as SAP_TRAJECTORY_SD
from .sap_loss import add_sap_loss, add_sap_metric


def normalise_omit_aas(omit_aas):
    """``omit_AAs`` as colabdesign's ``rm_aa`` wants it, or None.

    ``set_seq`` does ``for aa in rm_aa.split(","): bias[..., aa_order[aa]] -= 1e6``,
    and ``aa_order`` is a plain dict of the twenty one-letter codes. So the empty
    string -- which every configuration in ``settings_advanced/partial/`` ships --
    splits to ``[""]`` and raises ``KeyError: ''``, and a stray comma or space does
    the same. Only None means "exclude nothing".
    """
    if not omit_aas:
        return None
    cleaned = ",".join(aa.strip() for aa in omit_aas.split(",") if aa.strip())
    return cleaned or None


class TrajectoryGenerator:
    """Generates binder trajectories using AlphaFold-based design"""

    def __init__(self, advanced_settings, design_paths):
        """
        Initialize trajectory generator

        Args:
            advanced_settings: AdvancedSettings object
            design_paths: DesignPaths object
        """
        self.advanced_settings = advanced_settings
        self.design_paths = design_paths
        self.af_model = None

    def _register_esm_naturalness(self):
        """Register the ESM-2 naturalness term on the current ``af_model``.

        Three states, controlled by advanced settings:

        * ``use_esm_loss`` -- add ``-PLL`` as a weighted loss (key ``esm``),
          plus the raw PLL as a weight-0 metric so a weight sweep can be read
          straight off the trajectory CSV.
        * ``use_esm_metric`` -- log PLL at weight 0 only. The recommended
          on-ramp: naturalness is measured but steers nothing.
        * neither -- do nothing at all, and in particular do not load any
          weights. This is the default, so stock behaviour is untouched and
          runs without converted ESM-2 weights present are unaffected.

        Must be called after ``prep_inputs`` (it stages parameters into
        ``af_model._inputs``) and before the design algorithm runs.
        """
        s = self.advanced_settings
        use_loss = getattr(s, "use_esm_loss", False)
        use_metric = getattr(s, "use_esm_metric", False)
        if not (use_loss or use_metric):
            return

        kwargs = {
            "model_name": s.esm_model,
            "weights_dir": s.esm_weights_dir,
            "dtype": s.esm_dtype,
            "mode": s.esm_pll_mode,
            "mask_fraction": s.esm_mask_fraction,
            "seq_source": s.esm_seq_source,
            "remat": s.esm_remat,
        }
        if use_loss:
            print(f"Adding ESM-2 naturalness loss: model={s.esm_model} "
                  f"weight={s.weights_esm} mode={s.esm_pll_mode}")
            add_esm_loss(self.af_model, weight=s.weights_esm, add_metric=True, **kwargs)
        else:
            print(f"Tracking ESM-2 naturalness as a weight-0 metric: model={s.esm_model} "
                  f"mode={s.esm_pll_mode}")
            add_esm_metric(self.af_model, **kwargs)

    def _resolve_anti_hotspot_settings(self, trajectory_settings):
        """Make naming anti-hotspot residues enough on its own to act on them.

        Two settings have to agree before anti-hotspot residues do anything, and a run
        where they do not agree looks configured and steers nothing. This settles both
        from the residue list and prints what it decided.

        ``anti_hotspot_strategy`` defaults to "auto", which becomes "hotspots" when
        residues are named and "off" when they are not. "off" stays available as an
        explicit choice, for recording occupancy without steering.

        ``inter_contact_distance`` is the radius of the i_con term the "hotspots"
        strategy steers through, and BindCraft ships it at 20.0. At that radius a
        hotspot instruction does not move the binder: measured on PD-L1, 1 of 17 and 0
        of 20 designs reached their named hotspots at 20.0, against 14 of 14 and 22 of
        24 at 8.0. Left at its default it is lowered to ``anti_hotspot_distance``. A
        value the caller chose is kept, with a warning above the range steering was
        measured in.
        """
        s = self.advanced_settings
        spec = (getattr(trajectory_settings, "anti_hotspot_residues", "") or "").strip()

        if getattr(s, "anti_hotspot_strategy", "auto") == "auto":
            s.anti_hotspot_strategy = "hotspots" if spec else "off"
            if spec:
                print(
                    f"Anti-hotspot residues are named and anti_hotspot_strategy is "
                    f"'auto', so it resolves to 'hotspots': surface outside '{spec}' is "
                    f"targeted. Set it to 'off' to record occupancy without steering."
                )

        steering = (
            s.anti_hotspot_strategy != "off"
            or float(getattr(s, "weights_anti_hotspot_penalty", 0.0) or 0.0) > 0
        )
        if not (steering and spec):
            return

        radius = float(getattr(s, "inter_contact_distance", DEFAULT_CONTACT_RADIUS))
        target = float(getattr(s, "anti_hotspot_distance", 8.0))
        if radius == DEFAULT_CONTACT_RADIUS:
            s.inter_contact_distance = target
            print(
                f"Anti-hotspot steering is on, so inter_contact_distance is lowered "
                f"from {DEFAULT_CONTACT_RADIUS} to {target}. At {DEFAULT_CONTACT_RADIUS} "
                f"the contact radius carries too little positional information for a "
                f"hotspot instruction to move the binder. Set it explicitly to keep "
                f"another value."
            )
        elif radius > STEERING_RADIUS_CEILING:
            print(
                f"WARNING: anti-hotspot steering is on with inter_contact_distance "
                f"{radius}, above the {STEERING_RADIUS_CEILING} at which steering was "
                f"last measured to act. The binder may not move. {target} is the "
                f"measured setting."
            )

    def _anti_hotspot_hotspots(self, trajectory_settings, starting_pdb, chain, seed):
        """Hotspots drawn from the surface the anti-hotspots do not cover.

        Returns None unless the "hotspots" strategy is selected and anti-hotspot
        residues are named, in which case the caller passes the result to
        prep_inputs in place of the user's hotspots.

        ``anti_hotspot_draw`` decides whether every trajectory targets the same
        patch. "fixed" is the default: redrawing per trajectory was measured on
        PD-L1 at an 8 A contact cutoff and does not steer, 0.387 on the avoided
        residues against 0.409 for no steering, 95% CI [-0.097, +0.063], while one
        fixed named patch in the same configuration moved 14 of 14 and 22 of 24
        designs onto the named site. A different site each trajectory gives a pull
        that never accumulates against the target's preferred face.
        """
        s = self.advanced_settings
        strategy = getattr(s, "anti_hotspot_strategy", "off")
        if strategy != "hotspots":
            return None
        spec = (getattr(trajectory_settings, "anti_hotspot_residues", "") or "").strip()
        if not spec:
            raise ValueError(
                f"anti_hotspot_strategy is '{strategy}' but no anti_hotspot_residues "
                "reached the trajectory settings, so the strategy would silently do "
                "nothing and the run would look like an untreated control. Set "
                "anti_hotspot_residues, or set anti_hotspot_strategy to 'off'.")
        draw = getattr(s, "anti_hotspot_draw", "fixed")
        draw_seed = (int(getattr(s, "anti_hotspot_draw_seed", 0))
                     if draw == "fixed" else int(seed))
        drawn = StructureAnalyzer.hotspots_avoiding(
            starting_pdb, spec, target_chains=chain,
            n=getattr(s, "anti_hotspot_n_hotspots", 3), seed=draw_seed,
            patch_radius=getattr(s, "anti_hotspot_patch_radius", 12.0))
        if not drawn:
            raise ValueError(
                f"anti_hotspot_residues '{spec}' leaves no surface residue to "
                "target; nothing on the allowed surface could be a hotspot.")
        print(f"Anti-hotspot strategy 'hotspots': targeting {drawn} "
              f"(drawn from surface outside '{spec}', {draw} draw, seed {draw_seed})")
        return drawn

    def _register_anti_hotspot_penalty(self, trajectory_settings):
        """Register the contact-share penalty, if a weight is set.

        Independent of anti_hotspot_strategy: it composes with user hotspots or
        with the drawn ones. Alone it does not steer, so it is off by default.
        """
        s = self.advanced_settings
        weight = getattr(s, "weights_anti_hotspot_penalty", 0.0)
        if not weight:
            return
        spec = (getattr(trajectory_settings, "anti_hotspot_residues", "") or "").strip()
        if not spec:
            raise ValueError(
                "weights_anti_hotspot_penalty is set but no anti_hotspot_residues "
                "reached the trajectory settings, so the penalty would apply to "
                "nothing and the run would look like an untreated control.")
        positions = prep_pos(spec, **self.af_model._pdb["idx"])["pos"]
        target_len = int(self.af_model._target_len)
        stray = [int(p) for p in positions if p >= target_len]
        if stray:
            raise ValueError(
                f"anti_hotspot_residues '{spec}' resolves to positions {stray} "
                f"outside the target's first {target_len} residues.")
        print(f"Adding anti-hotspot contact-share penalty over {len(positions)} "
              f"residues ('{spec}'): weight={weight}")
        add_anti_hotspot_penalty(
            self.af_model, positions, weight=weight,
            cutoff=getattr(s, "anti_hotspot_distance", 8.0))

    def _register_anti_hotspot_centroid(self, trajectory_settings):
        """Register the cutoff-free centroid term, if that strategy is selected."""
        s = self.advanced_settings
        strategy = getattr(s, "anti_hotspot_strategy", "off")
        if strategy != "centroid":
            return
        spec = (getattr(trajectory_settings, "anti_hotspot_residues", "") or "").strip()
        if not spec:
            raise ValueError(
                f"anti_hotspot_strategy is '{strategy}' but no anti_hotspot_residues "
                "reached the trajectory settings, so the strategy would silently do "
                "nothing and the run would look like an untreated control. Set "
                "anti_hotspot_residues, or set anti_hotspot_strategy to 'off'.")
        positions = prep_pos(spec, **self.af_model._pdb["idx"])["pos"]
        target_len = int(self.af_model._target_len)
        stray = [int(p) for p in positions if p >= target_len]
        if stray:
            raise ValueError(
                f"anti_hotspot_residues '{spec}' resolves to positions {stray} outside "
                f"the target's first {target_len} residues.")
        weight = getattr(s, "weights_anti_hotspot_centroid", 0.0)
        print(f"Adding anti-hotspot centroid term over {len(positions)} residues "
              f"('{spec}'): weight={weight}")
        add_anti_hotspot_centroid_loss(self.af_model, positions, weight=weight)

    def _register_surface_hydrophobicity(self):
        """Register the surface-hydrophobicity term (off unless enabled).

        A developability NUDGE: it steers toward less hydrophobic surface among
        designs the interface objective already likes. It is justified by
        hydrophobicity being orthogonal to binding quality, not by it predicting
        binding -- see the hydrophobicity-filter-validity experiment. Evaluate
        it at matched binding quality, never on pooled means.
        """
        s = self.advanced_settings
        use_loss = getattr(s, "use_surface_hydrophobicity_loss", False)
        use_metric = getattr(s, "use_surface_hydrophobicity_metric", False)
        if not (use_loss or use_metric):
            return
        kwargs = {
            "temperature": s.surface_hydrophobicity_temperature,
            "surface_cutoff": s.surface_hydrophobicity_cutoff,
            "exclude_interface": getattr(s, "surface_hydrophobicity_exclude_interface", True),
            "interface_cutoff": getattr(s, "surface_hydrophobicity_interface_cutoff", 8.0),
        }
        if use_loss:
            print(
                f"Adding surface-hydrophobicity loss: "
                f"weight={s.weights_surface_hydrophobicity} "
                f"T={s.surface_hydrophobicity_temperature} "
                f"exclude_interface={getattr(s, 'surface_hydrophobicity_exclude_interface', True)}"
            )
            add_surface_hydrophobicity_loss(
                self.af_model, weight=s.weights_surface_hydrophobicity,
                add_metric=True, **kwargs)
        else:
            print("Tracking surface hydrophobicity as a weight-0 metric")
            add_surface_hydrophobicity_metric(self.af_model, **kwargs)

    def _register_developability_terms(self):
        """Register the five H3 developability terms, each off by default.

        Every term follows the same three-state pattern as the ESM-2 and
        surface-hydrophobicity terms: ``use_<term>_loss`` steers, ``use_<term>_metric``
        logs at weight 0 only, and neither leaves the loss graph untouched.

        * ``sap`` -- spatial aggregation propensity, ``src/design/sap_loss.py``
        * ``off_epitope`` -- interface contact away from the hotspot set,
          ``src/design/epitope_loss.py``
        * ``buried_unsat`` -- buried unpaired backbone polar atoms,
          ``src/design/burial_losses.py``
        * ``cavity`` -- core packing shortfall, ``src/design/burial_losses.py``
        * ``interface_occupancy`` -- interstitial occupancy deficit across the
          interface, ``src/design/interface_occupancy.py``
        * ``patch`` -- exposed surface mass of the binder,
          ``src/design/patch_loss.py``

        The first three divide themselves by ``<term>_trajectory_sd`` before the
        weight is applied, so one weight means the same thing across them. The
        division is inside the term rather than here, so an engine invoked
        without this method still gets it.

        Two terms raise rather than becoming silent non-treatments: the
        off-epitope term if the model was prepped without a hotspot set,
        because the epitope is undefined without one, and the interface
        occupancy term if there is no target chain.
        """
        s = self.advanced_settings
        def g(k, d):
            return getattr(s, k, d)

        if g("use_sap_loss", False) or g("use_sap_metric", False):
            kwargs = {
                "radius": g("sap_radius", 6.0),
                "neighbour_temp": g("sap_neighbour_temperature", 1.5),
                "exposure_midpoint": g("sap_exposure_midpoint", 3.5),
                "exposure_scale": g("sap_exposure_scale", 0.75),
                "softmax_temp": g("sap_softmax_temperature", 0.15),
                "exclude_interface": g("sap_exclude_interface", True),
                "interface_cutoff": g("sap_interface_cutoff", 8.0),
                "trajectory_sd": g("sap_trajectory_sd", SAP_TRAJECTORY_SD),
            }
            if g("use_sap_loss", False):
                print(f"Adding SAP loss: weight={g('weights_sap', 0.0)} "
                      f"exclude_interface={kwargs['exclude_interface']}")
                add_sap_loss(self.af_model, weight=g("weights_sap", 0.0),
                             add_metric=True, **kwargs)
            else:
                print("Tracking SAP as a weight-0 metric")
                add_sap_metric(self.af_model, **kwargs)

        if g("use_off_epitope_loss", False) or g("use_off_epitope_metric", False):
            kwargs = {
                "shell": g("off_epitope_shell", 8.0),
                "contact_distance": g("off_epitope_contact_distance", 8.0),
                "trajectory_sd": g("off_epitope_trajectory_sd",
                                OFF_EPITOPE_TRAJECTORY_SD),
            }
            if g("use_off_epitope_loss", False):
                print(f"Adding off-epitope loss: weight={g('weights_off_epitope', 0.0)} "
                      f"shell={kwargs['shell']}")
                add_off_epitope_loss(self.af_model,
                                     weight=g("weights_off_epitope", 0.0),
                                     add_metric=True, **kwargs)
            else:
                print("Tracking the off-epitope fraction as a weight-0 metric")
                add_off_epitope_metric(self.af_model, **kwargs)

        if g("use_buried_unsat_loss", False) or g("use_buried_unsat_metric", False):
            kwargs = {
                "hbond_dist": g("buried_unsat_hbond_distance", 3.5),
                "hbond_temp": g("buried_unsat_hbond_temperature", 0.4),
                "burial_cutoff": g("buried_unsat_burial_cutoff", 4.0),
                "burial_temp": g("buried_unsat_burial_temperature", 1.0),
                "include_sidechain_partners": g(
                    "buried_unsat_include_sidechain_partners", True),
                "include_sidechain_candidates": g(
                    "buried_unsat_include_sidechain_candidates", True),
                "normalise": g("buried_unsat_normalise", True),
                "trajectory_sd": g("buried_unsat_trajectory_sd",
                                BURIED_UNSAT_TRAJECTORY_SD),
            }
            if g("use_buried_unsat_loss", False):
                print("Adding buried-unpaired-polars loss: "
                      f"weight={g('weights_buried_unsat', 0.0)}")
                add_buried_unsat_loss(self.af_model,
                                      weight=g("weights_buried_unsat", 0.0),
                                      add_metric=True, **kwargs)
            else:
                print("Tracking buried unpaired polars as a weight-0 metric")
                add_buried_unsat_metric(self.af_model, **kwargs)

        if g("use_core_packing_loss", False) or g("use_core_packing_metric", False):
            kwargs = {
                "target_density": g("core_packing_target_density", 7.0),
                "core_cutoff": g("core_packing_core_cutoff", 5.2),
                "core_temp": g("core_packing_core_temperature", 0.75),
                "shortfall_temp": g("core_packing_shortfall_temperature", 1.0),
            }
            if g("use_core_packing_loss", False):
                print(f"Adding cavity penalty: weight={g('weights_core_packing', 0.0)} "
                      f"target_density={kwargs['target_density']}")
                add_core_packing_loss(self.af_model,
                                      weight=g("weights_core_packing", 0.0),
                                      add_metric=True, **kwargs)
            else:
                print("Tracking the cavity penalty as a weight-0 metric")
                add_core_packing_metric(self.af_model, **kwargs)

        if g("use_patch_loss", False) or g("use_patch_metric", False):
            kwargs = {
                "midpoint": g("patch_burial_midpoint", PATCH_MIDPOINT),
                "scale": g("patch_burial_scale", PATCH_SCALE),
                "trajectory_sd": g("patch_trajectory_sd", PATCH_TRAJECTORY_SD),
            }
            if g("use_patch_loss", False):
                print(f"Adding exposed-surface-mass loss: "
                      f"weight={g('weights_patch', 0.0)} "
                      f"midpoint={kwargs['midpoint']} scale={kwargs['scale']}")
                add_patch_loss(self.af_model, weight=g("weights_patch", 0.0),
                               add_metric=True, **kwargs)
            else:
                print("Tracking the exposed surface mass as a weight-0 metric")
                add_patch_loss(self.af_model, weight=0.0, add_metric=True,
                               **kwargs)

        if (g("use_interface_occupancy_loss", False)
                or g("use_interface_occupancy_metric", False)):
            kwargs = {
                "reference": g("interface_occupancy_reference", 11.62),
                "radius": g("interface_occupancy_radius", 8.0),
                "occupancy_temp": g("interface_occupancy_temperature", 1.0),
                "deficit_temp": g("interface_occupancy_deficit_temperature", 1.0),
                "interface_cutoff": g("interface_occupancy_interface_cutoff", 8.0),
                "interface_temp": g("interface_occupancy_interface_temperature", 1.0),
            }
            if g("use_interface_occupancy_loss", False):
                print("Adding interface occupancy deficit: "
                      f"weight={g('weights_interface_occupancy', 0.0)} "
                      f"reference={kwargs['reference']}")
                add_interface_occupancy_loss(
                    self.af_model,
                    weight=g("weights_interface_occupancy", 0.0),
                    add_metric=True, **kwargs)
            else:
                print("Tracking the interface occupancy deficit as a weight-0 metric")
                add_interface_occupancy_metric(self.af_model, **kwargs)

    def _check_partial_loss_terms_available(self, trajectory_settings,
                                            target_hotspot_residues):
        """Refuse, before the model build, a term the partial path cannot run.

        Every mode now registers the same terms, and two of them have a prerequisite
        the partial protocol does not always meet. Checking here costs a message;
        letting the registration raise costs a set of AlphaFold2 parameters first,
        once per trajectory.

        The off-epitope term needs ``opt["hotspot"]``, which only a named
        ``target_hotspot_residues`` sets -- the epitope is undefined without one and
        the term would be identically zero.

        ``anti_hotspot_strategy`` "hotspots" steers by drawing a surface patch and
        handing it to prep in place of the user's hotspots, which
        ``generate_trajectory`` does between resolving the strategy and prep. The
        partial path takes its hotspots from the input complex, so it cannot. This is
        also why ``_resolve_anti_hotspot_settings`` is not called on that path:
        resolving "auto" would announce that the surface outside the named residues
        was being targeted, narrow ``inter_contact_distance``, and steer nothing. The
        centroid term (needs the strategy set explicitly) and the contact penalty
        (independent of the strategy) do not go through it and still register.
        """
        s = self.advanced_settings
        if (getattr(s, "use_off_epitope_loss", False)
                or getattr(s, "use_off_epitope_metric", False)) and not (
                    target_hotspot_residues or "").strip():
            raise ValueError(
                "the off-epitope term needs target_hotspot_residues, which names the "
                "epitope it measures contact away from; without one the epitope is "
                "undefined and the term would be identically zero. Name them in the "
                "target settings, or turn off use_off_epitope_loss / "
                "use_off_epitope_metric.")

        spec = (getattr(trajectory_settings, "anti_hotspot_residues", "") or "").strip()
        if not spec:
            return
        strategy = getattr(s, "anti_hotspot_strategy", "auto")
        if strategy == "hotspots":
            raise ValueError(
                "anti_hotspot_strategy 'hotspots' is not available under "
                "design_mode 'partial': it redirects the binder by replacing the "
                "target hotspots, and the partial protocol takes its hotspots from "
                "the input complex. Set anti_hotspot_strategy to 'centroid' to "
                "relocate the binder, or 'off' with weights_anti_hotspot_penalty to "
                "penalise contact without relocating it.")
        if strategy in ("auto", "off") and not getattr(
                s, "weights_anti_hotspot_penalty", 0.0):
            resolves = ("'auto' resolves to the 'hotspots' strategy, which "
                        "design_mode 'partial' cannot run."
                        if strategy == "auto"
                        else "anti_hotspot_strategy is 'off'.")
            print(
                f"NOTE: anti_hotspot_residues '{spec}' are named but nothing will act "
                f"on them. {resolves} Set anti_hotspot_strategy to 'centroid', or set "
                "weights_anti_hotspot_penalty, to steer away from them; the occupancy "
                "is recorded either way.")

    def _register_loss_terms(self, trajectory_settings, helicity_value):
        """Apply the advanced settings' loss configuration to ``self.af_model``.

        Every design mode registers the same terms from the same settings. Holding that
        in one place is what stops a mode from quietly reading none of them: the partial
        hallucination path registered only its three steric terms until this was
        factored out, so the eleven configurations in ``settings_advanced/partial/``
        -- each of which sets ``weights_helicity``, ``weights_plddt``, ``weights_iptm``
        and the contact cutoffs -- had no effect on a partial run.

        Call this **after** ``prep_inputs``/``_prep_partial_binder`` and after any
        ``restart()``. Both install their own ``opt["weights"]``, and ``restart``
        rebuilds ``opt`` from the snapshot ``_prep_model`` took, so anything written
        before either is discarded.

        ``dgram_cce``, ``rmsd`` and ``fape`` are deliberately not touched. They hold a
        partial design's fixed segments against the interface terms, no advanced setting
        names them, and the weight dictionary written here does not carry those keys.
        """
        # Pass debug flag to model opt
        self.af_model.opt["debug_logits"] = self.advanced_settings.debug_logits

        # Update weights
        self.af_model.opt["weights"].update({
            "pae": self.advanced_settings.weights_pae_intra,
            "plddt": self.advanced_settings.weights_plddt,
            "i_pae": self.advanced_settings.weights_pae_inter,
            "con": self.advanced_settings.weights_con_intra,
            "i_con": self.advanced_settings.weights_con_inter,
        })

        # Update contact definitions
        self.af_model.opt["con"].update({
            "num": self.advanced_settings.intra_contact_number,
            "cutoff": self.advanced_settings.intra_contact_distance,
            "binary": False,
            "seqsep": 9
        })
        self.af_model.opt["i_con"].update({
            "num": self.advanced_settings.inter_contact_number,
            "cutoff": self.advanced_settings.inter_contact_distance,
            "binary": False
        })

        if self.advanced_settings.use_rg_loss:
            add_rg_loss(self.af_model, self.advanced_settings.weights_rg)

        # Interface objective selection (modular loss substitution for the
        # loss-function benchmarking experiment). advanced_settings.loss_objective
        # ("iptm" | "ipsae" | "actifptm") picks which differentiable interface
        # confidence score is driven by weights_iptm (gated on use_i_ptm_loss).
        # actifptm is also kept as a weight-0 monitoring metric, except when it is
        # itself the active objective (would duplicate the "actifptm" loss key).
        if self.advanced_settings.use_i_ptm_loss:
            _objective = getattr(self.advanced_settings, "loss_objective", "iptm")
            _weight = self.advanced_settings.weights_iptm
            if _objective == "iptm":
                add_i_ptm_loss(self.af_model, _weight)
            elif _objective == "ipsae":
                add_ipsae_loss(self.af_model, _weight)
            elif _objective == "actifptm":
                add_actifptm_loss(self.af_model, _weight)
            else:
                raise ValueError(
                    f"Unknown loss_objective '{_objective}'; expected one of: "
                    "iptm, ipsae, actifptm"
                )

        if self.advanced_settings.use_termini_distance_loss:
            add_termini_distance_loss(self.af_model, self.advanced_settings.weights_termini_loss)

        add_helix_loss(self.af_model, helicity_value)
        # Log all three interface scores (i-pTM, ipSAE, actifpTM) every trajectory
        # as weight-0 metrics -> enables the selection-metric arm from the CSV.
        add_interface_metrics(self.af_model)
        # ESM-2 sequence-naturalness term (off unless explicitly enabled).
        self._register_esm_naturalness()
        # Surface-hydrophobicity nudge (off unless explicitly enabled).
        self._register_surface_hydrophobicity()
        self._register_anti_hotspot_centroid(trajectory_settings)
        self._register_anti_hotspot_penalty(trajectory_settings)
        # SAP, off-epitope, buried unpaired polars, the cavity penalty and the
        # interface occupancy deficit (each off unless explicitly enabled).
        self._register_developability_terms()

    def generate_trajectory(
        self,
        trajectory_settings: TrajectorySettings,
        design_name: str,
        starting_pdb: str,
        chain: str,
        target_hotspot_residues: str | None,
        length: int,
        seed: int,
        helicity_value: float,
        design_models: list,
        failure_csv: str,
        seed_sequence: str | None = None,
        seed_sequence_id: str | None = None
    ):
        """
        Generate a binder trajectory using hallucination

        Args:
            design_name: Name for this design
            starting_pdb: Path to target PDB
            chain: Target chain(s)
            target_hotspot_residues: Hotspot residues to target
            length: Binder length
            seed: Random seed
            helicity_value: Helicity bias
            design_models: AF2 models to use
            failure_csv: Path to failure tracking CSV
            seed_sequence: Binder sequence to start the trajectory from. None gives the
                stock random start. Its length must equal `length`.
            seed_sequence_id: Name of that sequence, for the log.

        Returns:
            af_model: ColabDesign model with trajectory
        """
        model_pdb_path = os.path.join(self.design_paths["Trajectory"], f"{design_name}.pdb")

        # Clear GPU memory
        clear_mem()

        # Initialize model
        _build_start = time.time()
        self.af_model = mk_afdesign_model(
            protocol="binder",
            debug=False,
            data_dir=self.advanced_settings.af_params_dir,
            use_multimer=self.advanced_settings.use_multimer_design,
            num_recycles=self.advanced_settings.num_recycles_design,
            best_metric='loss'
        )
        phase_timer.record("design_model_build", time.time() - _build_start,
                           design_name=design_name)

        # Sanitize hotspots
        if target_hotspot_residues == "":
            target_hotspot_residues = None

        # The "hotspots" anti-hotspot strategy names allowed surface to bind, in
        # place of the user's hotspots. A repulsive term cannot relocate a binder;
        # an attractive one is what BindCraft steers with.
        self._resolve_anti_hotspot_settings(trajectory_settings)

        derived = self._anti_hotspot_hotspots(
            trajectory_settings, starting_pdb, chain, seed)
        if derived is not None:
            if target_hotspot_residues:
                raise ValueError(
                    "anti_hotspot_strategy 'hotspots' draws its own hotspots, but "
                    f"target_hotspot_residues is already set to "
                    f"'{target_hotspot_residues}'. Set one or the other.")
            target_hotspot_residues = derived

        # Prepare inputs
        mode = "wt" if self.advanced_settings.use_wt_for_logit_init else None

        if self.advanced_settings.debug_logits:
            print(f"\n{'='*80}")
            print("DEBUG: generate_trajectory - Logit Initialization")
            print(f"{'='*80}")
            print(f"Mode: {mode}")
            print(f"use_wt_for_logit_init: {self.advanced_settings.use_wt_for_logit_init}")
            print(f"rm_template_seq: {self.advanced_settings.rm_template_seq_design}")
            print(f"rm_template_sc: {self.advanced_settings.rm_template_sc_design}")
            print(f"rm_binder_seq: {self.advanced_settings.rm_binder_seq_design}")
            print(f"rm_binder_sc: {self.advanced_settings.rm_binder_sc_design}")
            print(f"Binder length: {length}")

        self.af_model.prep_inputs(
            pdb_filename=starting_pdb,
            chain=chain,
            binder_len=length,
            hotspot=target_hotspot_residues,
            seed=seed,
            # Identical to the raw setting for every shipped de novo configuration,
            # which all name "C"; the normaliser only turns "" and stray commas into
            # None, and those raise KeyError in set_seq as they stand.
            rm_aa=normalise_omit_aas(self.advanced_settings.omit_AAs),
            rm_target_seq=self.advanced_settings.rm_template_seq_design,
            rm_target_sc=self.advanced_settings.rm_template_sc_design,
        )  # [reprotest] dropped rm_binder_seq/rm_binder_sc/mode to match original exactly

        if self.advanced_settings.debug_logits:
            print("\nAfter prep_inputs:")
            print(f"  _params['seq'] shape: {self.af_model._params['seq'].shape}")
            print(f"  _params['seq'] mean: {np.mean(self.af_model._params['seq']):.6f}")
            print(f"  _params['seq'] std: {np.std(self.af_model._params['seq']):.6f}")
            print(
                f"  _params['seq'] min/max: "
                f"[{np.min(self.af_model._params['seq']):.6f}, "
                f"{np.max(self.af_model._params['seq']):.6f}]"
            )
            if hasattr(self.af_model, '_wt_aatype'):
                print(f"  _wt_aatype shape: {self.af_model._wt_aatype.shape}")
                print(f"  _wt_aatype (first 20): {self.af_model._wt_aatype[:20]}")
            print(f"{'='*80}\n")

        self._register_loss_terms(trajectory_settings, helicity_value)

        # Warm start, if one was supplied. This runs after the loss terms are registered and
        # immediately before the design algorithm, which is the last point at which the
        # sequence parameters are still the ones prep_inputs created.
        if seed_sequence:
            self._install_seed_sequence(seed_sequence, seed_sequence_id, length)

        # Calculate greedy tries
        greedy_tries = math.ceil(length * (self.advanced_settings.greedy_percentage / 100))

        # Run design algorithm
        self._run_design_algorithm(design_models, greedy_tries, length, model_pdb_path, failure_csv)

        # Save trajectory
        final_plddt = self._get_best_plddt(length)
        self.af_model.save_pdb(model_pdb_path)
        self.af_model.aux["log"]["terminate"] = ""

        # Validate trajectory quality
        termination_reason = self._validate_trajectory(model_pdb_path, final_plddt, failure_csv)

        if termination_reason:
            self.af_model.aux["log"]["terminate"] = termination_reason
            shutil.move(model_pdb_path, self.design_paths[f"Trajectory/{termination_reason}"])

        # Save outputs
        self.af_model.get_seqs()
        if self.advanced_settings.save_design_trajectory_plots:
            self._plot_trajectory(design_name)

        if self.advanced_settings.save_design_animations:
            plots = self.af_model.animate(dpi=150)
            with open(
                os.path.join(self.design_paths["Trajectory/Animation"], f"{design_name}.html"), "w"
            ) as f:
                f.write(plots)
            plt.close('all')

        if self.advanced_settings.save_trajectory_pickle:
            with open(
                os.path.join(self.design_paths["Trajectory/Pickle"], f"{design_name}.pickle"), "wb"
            ) as handle:
                pickle.dump(self.af_model.aux['all'], handle, protocol=pickle.HIGHEST_PROTOCOL)

        return self.af_model

    def generate_partial_hallucination_trajectory(
        self,
        trajectory_settings: TrajectorySettings,
        # partial_settings: PartialDesignSettings,
        design_name: str,
        starting_pdb: str,
        chain: str,
        target_hotspot_residues: str | None,
        length: int,
        seed: int,
        helicity_value: float,
        design_models: list,
        failure_csv: str,
        # loops: int,
        ):
        """Generate a partial-hallucination trajectory for an existing binder.

        Re-hallucinates only the variable loop/region positions of an existing
        binder scaffold (taken from ``starting_pdb``) while holding the fixed
        positions in place, using the custom ``partial_binder`` AF2 protocol.
        Variable-region length and terminal extensions are taken from
        ``trajectory_settings``.

        Args:
            trajectory_settings: Per-trajectory settings; supplies fixed
                positions, loop order, length adjustments and terminal extensions.
            design_name: Name for this design.
            starting_pdb: Path to the existing binder/target complex PDB.
            chain: Target chain(s).
            target_hotspot_residues: Hotspot residues to target ("" treated as None).
            length: Binder length.
            seed: Random seed.
            helicity_value: Helicity bias.
            design_models: AF2 models to use.
            failure_csv: Path to failure-tracking CSV.

        Returns:
            af_model: ColabDesign model with the generated trajectory.

        Raises:
            ValueError: If no fixed binder positions are given.
        """
        # The fixed positions are what the rest of the binder is rebuilt around,
        # and they size the loop and order arrays below.
        if not trajectory_settings.positions:
            raise ValueError(
                "partial hallucination requires fixed binder positions: set "
                "`positions` in the settings JSON, e.g. '1-45,50-100'"
            )

        # Before the model build, so a configuration this path cannot run costs a
        # message rather than a set of AlphaFold2 parameters, once per trajectory.
        self._check_partial_loss_terms_available(trajectory_settings,
                                                 target_hotspot_residues)

        model_pdb_path = os.path.join(self.design_paths["Trajectory"], f"{design_name}.pdb")
        # Clear GPU memory
        clear_mem()

        _build_start = time.time()
        self.af_model = mk_partial_binder_af_model(
            protocol="partial_binder",
            debug=True,
            use_templates=True,
            data_dir=self.advanced_settings.af_params_dir,
            use_multimer=self.advanced_settings.use_multimer_design,
            num_recycles=self.advanced_settings.num_recycles_design,
            best_metric='loss'
        )
        phase_timer.record("design_model_build", time.time() - _build_start,
                           design_name=design_name)

        # Sanitize hotspots
        if target_hotspot_residues == "":
            target_hotspot_residues = None

        # Get positions, order, and loops from trajectory_settings
        binder_chain = trajectory_settings.binder_chain

        positions = trajectory_settings.positions
        print(f'Using positions from settings: {positions=}')

        len(positions.split(','))
        print(f"target chain fixed at: {trajectory_settings.target_fixed_positions}")

        # Get length adjustments and terminal extensions from trajectory_settings
        length_adjustments = trajectory_settings.length_adjustments
        if length_adjustments is not None:
            print(f"Using length adjustments: {length_adjustments}")

        terminal_extensions = trajectory_settings.terminal_extensions
        if terminal_extensions is not None:
            print(f"Using terminal extensions: {terminal_extensions}")

        # Prepare inputs
        # Complex with target chain B and binder chain A: the existing binder scaffold
        # to partly redesign.
        mode = "wt" if self.advanced_settings.use_wt_for_logit_init else None

        if self.advanced_settings.debug_logits:
            print(f"\n{'='*80}")
            print("DEBUG: generate_partial_hallucination_trajectory - Logit Initialization")
            print(f"{'='*80}")
            print(f"Mode: {mode}")
            print(f"use_wt_for_logit_init: {self.advanced_settings.use_wt_for_logit_init}")
            print(f"rm_template_seq: {self.advanced_settings.rm_template_seq_design}")
            print(f"rm_template_sc: {self.advanced_settings.rm_template_sc_design}")
            print(f"rm_binder_seq: {self.advanced_settings.rm_binder_seq_design}")
            print(f"rm_binder_sc: {self.advanced_settings.rm_binder_sc_design}")
            print(f"Binder chain: {binder_chain}")
            print(f"Fixed positions: {positions}")
            print(f"Length adjustments: {length_adjustments}")
            print(f"Terminal extensions: {terminal_extensions}")

        self.af_model._prep_partial_binder(
            pdb_filename=starting_pdb,
            target_chain=chain,
            target_fixed_pos=trajectory_settings.target_fixed_positions,
            binder_chain=binder_chain,
            # Sanitised above and, until now, dropped: the partial path accepted
            # target_hotspot_residues and never reached prep with it, so naming
            # hotspots did nothing and opt["hotspot"] was never set. The off-epitope
            # term reads that key and raises without it, so turning the term on -- or
            # even its weight-0 metric -- aborted every partial trajectory. Naming
            # hotspots also focuses i_con on them, which is what naming them means.
            hotspot=target_hotspot_residues,
            # Each range is prefixed with the binder chain letter unless already prefixed.
            binder_fixed_pos=(
                ",".join(
                    (r_stripped if r_stripped[0].isalpha() else f"{binder_chain}{r_stripped}")
                    for r in positions.split(",")
                    if (r_stripped := r.strip())
                )
                if positions
                else None
            ),  # colabdesign prep_pos requires a chain prefix (e.g. 'A27-88', not '27-88')
            # Keeps the target sequence fixed, and the binder's fixed segments with it.
            fix_seq=self.advanced_settings.fix_seq,
            use_sidechains=self.advanced_settings.use_sidechains,  # optional
            # True selects AlphaFold2-multimer.
            use_multimer=self.advanced_settings.use_multimer_design,
            length_adjustments=length_adjustments,  # Pass length adjustments for variable regions
            terminal_extensions=terminal_extensions,  # Pass terminal extensions
            mask_rebuilt_region=getattr(trajectory_settings, "mask_rebuilt_region", False),
            target_crop_pos=getattr(trajectory_settings, "target_crop_pos", None),
            target_crop_radius=getattr(trajectory_settings, "target_crop_radius", None),
            rm_target_seq=self.advanced_settings.rm_template_seq_design,
            rm_target_sc=self.advanced_settings.rm_template_sc_design,
            rm_binder_seq=self.advanced_settings.rm_binder_seq_design,
            rm_binder_sc=self.advanced_settings.rm_binder_sc_design,
            mode=mode,
        )

        # restart() is the only route the seed has into this protocol:
        # _prep_partial_binder takes no seed, and restart() -> set_seed(None) would
        # reseed numpy from OS entropy and draw the JAX key from Python's unseeded
        # `random`. The seed would then reach the design name and nothing else, so two
        # runs of the same settings and the same seed would diverge.
        # rm_aa belongs on this call and not on _prep_partial_binder above, even
        # though prep would forward it: prep -> _prep_model -> restart -> set_seq.
        # set_seq rebuilds _inputs["bias"] from its own arguments every time, so this
        # restart -- which exists because it is the seed's only route into the
        # protocol -- would zero any bias prep had installed. The de novo and
        # binder-redesign paths pass rm_aa to prep_inputs and have no second restart,
        # which is why it works there and silently did nothing here. Until now the
        # partial path passed it nowhere, so omit_AAs was inert: a run that named a
        # residue did not exclude it.
        self.af_model.restart(mode=mode, seed=seed,
                              rm_aa=normalise_omit_aas(self.advanced_settings.omit_AAs))

        # The feature branch applied an inline `partial_weights` override here, because
        # _prep_partial_binder installs its own opt["weights"] and the weights_* settings
        # never reached the partial path. #57 fixed that properly: _register_loss_terms is
        # the single writer of opt["weights"] and runs after prep and restart on all three
        # modes, so a configured weight now wins without an override. The inline block is
        # dropped rather than merged -- it would be a second writer, which
        # test_the_configuration_is_applied_in_one_place forbids, and it is redundant.

        if self.advanced_settings.debug_logits:
            print("\nAfter prep_partial_binder and restart:")
            print(f"  _params['seq'] shape: {self.af_model._params['seq'].shape}")
            print(f"  _params['seq'] mean: {np.mean(self.af_model._params['seq']):.6f}")
            print(f"  _params['seq'] std: {np.std(self.af_model._params['seq']):.6f}")
            print(
                f"  _params['seq'] min/max: "
                f"[{np.min(self.af_model._params['seq']):.6f}, "
                f"{np.max(self.af_model._params['seq']):.6f}]"
            )
            if hasattr(self.af_model, '_wt_aatype'):
                print(f"  _wt_aatype shape: {self.af_model._wt_aatype.shape}")
                print(f"  _wt_aatype: {self.af_model._wt_aatype}")
            if hasattr(self.af_model, 'opt') and 'fix_pos' in self.af_model.opt:
                print(f"  Fixed positions in opt: {self.af_model.opt['fix_pos']}")
            print(f"  Binder length: {self.af_model._binder_len}")
            print(f"  Target length: {self.af_model._target_len}")
            print(f"{'='*80}\n")

        # The advanced settings' loss configuration. This runs after _prep_partial_binder
        # and after the restart above: both install their own opt["weights"], so anything
        # written before them is discarded. The weights this writes do not name dgram_cce,
        # rmsd or fape, so the partial protocol keeps the terms that hold its fixed
        # segments.
        self._register_loss_terms(trajectory_settings, helicity_value)

        # Inter-chain steric-repulsion loss -- PARTIAL HALLUCINATION ONLY.
        # The stock partial loss is purely attractive at the interface (i_con) and
        # treats clashes only as a post-hoc filter, so the optimiser has no gradient
        # pushing the binder out of the target's volume. This adds a soft van-der-Waals
        # wall on cross-chain heavy-atom pairs. De novo / redesign never register it,
        # so it stays weight-0 there and stock BindCraft is unchanged. weight=0 logs
        # the raw "clash_rep" metric without perturbing the optimisation.
        if getattr(self.advanced_settings, "use_clash_repulsion_loss", False):
            add_clash_repulsion_loss(
                self.af_model,
                weight=getattr(self.advanced_settings, "weights_clash_repulsion", 0.0),
                d0=getattr(self.advanced_settings, "clash_repulsion_d0", 3.5),
            )

        # Keeps the binder out of the volume of the target residues target_crop_pos /
        # target_crop_radius removed from the model. Registered after prep so the excluded
        # coordinates exist; a constant zero when nothing was cropped.
        if getattr(self.advanced_settings, "use_target_exclusion_loss", False):
            add_target_exclusion_loss(
                self.af_model,
                weight=getattr(self.advanced_settings, "weights_target_exclusion", 0.0),
                d0=getattr(self.advanced_settings, "target_exclusion_d0", 3.5),
            )

        # Holds the binder in the frame of the target residues the crop removed. The exclusion
        # term above only forbids entering their volume and is silent otherwise; this restrains
        # the distances to them, which is what cropping actually costs.
        if getattr(self.advanced_settings, "use_target_anchor_loss", False):
            add_target_anchor_loss(
                self.af_model,
                weight=getattr(self.advanced_settings, "weights_target_anchor", 0.0),
                tol=getattr(self.advanced_settings, "target_anchor_tol", 1.0),
                d_max=getattr(self.advanced_settings, "target_anchor_dmax", 30.0),
            )

        greedy_tries = math.ceil(length * (self.advanced_settings.greedy_percentage / 100))

        # if self.advanced_settings.design_algorithm not in ['greedy','mcmc', 'pssm_semigreedy']:
        # raise ValueError("Invalid design algorithm for partial hallucination: "
        #                  f"{self.advanced_settings.design_algorithm}")
        self._run_design_algorithm(design_models, greedy_tries, length, model_pdb_path, failure_csv)

        #  Save trajectory
        final_plddt = self._get_best_plddt(length)
        self.af_model.save_pdb(model_pdb_path)
        self.af_model.aux["log"]["terminate"] = ""

        # Validate trajectory quality
        termination_reason = self._validate_trajectory(model_pdb_path, final_plddt, failure_csv)

        if termination_reason:
            self.af_model.aux["log"]["terminate"] = termination_reason
            shutil.move(model_pdb_path, self.design_paths[f"Trajectory/{termination_reason}"])

        # Save outputs
        seqs = self.af_model.get_seqs()
        print(f'{seqs=}')
        if self.advanced_settings.save_design_trajectory_plots:
            self._plot_trajectory(design_name)

        if self.advanced_settings.save_design_animations:
            plots = self.af_model.animate(dpi=150)
            with open(
                os.path.join(self.design_paths["Trajectory/Animation"], f"{design_name}.html"), "w"
            ) as f:
                f.write(plots)
            plt.close('all')

        if self.advanced_settings.save_trajectory_pickle:
            with open(
                os.path.join(self.design_paths["Trajectory/Pickle"], f"{design_name}.pickle"), "wb"
            ) as handle:
                pickle.dump(self.af_model.aux['all'], handle, protocol=pickle.HIGHEST_PROTOCOL)

        return self.af_model


    def generate_binder_redesign_trajectory(
        self,
        trajectory_settings: TrajectorySettings,
        design_name: str,
        starting_pdb: str,
        chain: str,
        target_hotspot_residues: str | None,
        length: int,
        seed: int,
        helicity_value: float,
        design_models: list,
        failure_csv: str,
        binder_chain: str = ''
        ):
        """Generate a full-redesign trajectory for an existing binder.

        Redesigns the entire binder sequence against its target while keeping
        the backbone of the existing complex, using the custom partial-binder
        AF2 model factory (``mk_partial_binder_af_model``) with the standard
        ``binder`` protocol.

        Args:
            trajectory_settings: Per-trajectory settings.
            design_name: Name for this design.
            starting_pdb: Path to the existing binder/target complex PDB.
            chain: Target chain(s).
            target_hotspot_residues: Hotspot residues to target ("" treated as None).
            length: Binder length.
            seed: Random seed.
            helicity_value: Helicity bias.
            design_models: AF2 models to use.
            failure_csv: Path to failure-tracking CSV.
            binder_chain: Chain identifier of the binder to redesign.

        Returns:
            af_model: ColabDesign model with the generated trajectory.
        """
        model_pdb_path = os.path.join(self.design_paths["Trajectory"], f"{design_name}.pdb")
        # Clear GPU memory
        clear_mem()

        _build_start = time.time()
        self.af_model = mk_partial_binder_af_model(
            protocol="binder",
            debug=False,
            data_dir=self.advanced_settings.af_params_dir,
            use_multimer=self.advanced_settings.use_multimer_design,
            num_recycles=self.advanced_settings.num_recycles_design,
            best_metric='loss'
        )
        phase_timer.record("design_model_build", time.time() - _build_start,
                           design_name=design_name)

        omit_aas = normalise_omit_aas(self.advanced_settings.omit_AAs)

        mode = "wt" if self.advanced_settings.use_wt_for_logit_init else None

        if self.advanced_settings.debug_logits:
            print(f"\n{'='*80}")
            print("DEBUG: generate_binder_redesign_trajectory - Logit Initialization")
            print(f"{'='*80}")
            print(f"Mode: {mode}")
            print(f"use_wt_for_logit_init: {self.advanced_settings.use_wt_for_logit_init}")
            print(f"rm_template_seq: {self.advanced_settings.rm_template_seq_design}")
            print(f"rm_template_sc: {self.advanced_settings.rm_template_sc_design}")
            print(f"rm_binder_seq: {self.advanced_settings.rm_binder_seq_design}")
            print(f"rm_binder_sc: {self.advanced_settings.rm_binder_sc_design}")
            print(f"Binder chain: {binder_chain}")
            print(f"Positions to redesign: {trajectory_settings.positions}")
            print(f"fix_seq: {self.advanced_settings.fix_seq}")

        self._resolve_anti_hotspot_settings(trajectory_settings)

        self.af_model.prep_inputs(
            pdb_filename=starting_pdb,
            chain=chain,
            binder_chain=binder_chain,
            pos=','.join(
                f'{binder_chain}{r.strip()}' if not r.strip()[0].isalpha() else r.strip()
                for r in trajectory_settings.positions.split(',')
            ) if trajectory_settings.positions else None,
            seed=seed,
            fix_seq=self.advanced_settings.fix_seq,
            rm_aa=omit_aas,
            rm_target_seq=self.advanced_settings.rm_template_seq_design,
            rm_target_sc=self.advanced_settings.rm_template_sc_design,
            rm_binder_seq=self.advanced_settings.rm_binder_seq_design,
            rm_binder_sc=self.advanced_settings.rm_binder_sc_design,
            mode=mode
        )

        if self.advanced_settings.debug_logits:
            print("\nAfter prep_inputs:")
            print(f"  _params['seq'] shape: {self.af_model._params['seq'].shape}")
            print(f"  _params['seq'] mean: {np.mean(self.af_model._params['seq']):.6f}")
            print(f"  _params['seq'] std: {np.std(self.af_model._params['seq']):.6f}")
            print(
                f"  _params['seq'] min/max: "
                f"[{np.min(self.af_model._params['seq']):.6f}, "
                f"{np.max(self.af_model._params['seq']):.6f}]"
            )
            if hasattr(self.af_model, '_wt_aatype'):
                print(f"  _wt_aatype shape: {self.af_model._wt_aatype.shape}")
                print(f"  _wt_aatype: {self.af_model._wt_aatype}")
            print(f"  Binder length: {self.af_model._binder_len}")
            print(f"  Target length: {self.af_model._target_len}")
            print(f"{'='*80}\n")

        self._register_loss_terms(trajectory_settings, helicity_value)

        # Calculate greedy tries
        greedy_tries = math.ceil(length * (self.advanced_settings.greedy_percentage / 100))

        # if self.advanced_settings.design_algorithm not in ['greedy','mcmc', 'pssm_semigreedy']:
        # raise ValueError("Invalid design algorithm for partial hallucination: "
        #                  f"{self.advanced_settings.design_algorithm}")
        # Run design algorithm
        self._run_design_algorithm(design_models, greedy_tries, length, model_pdb_path, failure_csv)

        # Save trajectory
        final_plddt = self._get_best_plddt(length)
        self.af_model.save_pdb(model_pdb_path)
        self.af_model.aux["log"]["terminate"] = ""

        # Validate trajectory quality
        termination_reason = self._validate_trajectory(model_pdb_path, final_plddt, failure_csv)

        if termination_reason:
            self.af_model.aux["log"]["terminate"] = termination_reason
            shutil.move(model_pdb_path, self.design_paths[f"Trajectory/{termination_reason}"])

        # Save outputs
        seqs = self.af_model.get_seqs()
        print(f'{seqs=}')
        if self.advanced_settings.save_design_trajectory_plots:
            self._plot_trajectory(design_name)

        if self.advanced_settings.save_design_animations:
            plots = self.af_model.animate(dpi=150)
            with open(
                os.path.join(self.design_paths["Trajectory/Animation"], f"{design_name}.html"), "w"
            ) as f:
                f.write(plots)
            plt.close('all')

        if self.advanced_settings.save_trajectory_pickle:
            with open(
                os.path.join(self.design_paths["Trajectory/Pickle"], f"{design_name}.pickle"), "wb"
            ) as handle:
                pickle.dump(self.af_model.aux['all'], handle, protocol=pickle.HIGHEST_PROTOCOL)

        return self.af_model

    def _install_seed_sequence(self, sequence, seed_id, length):
        """Start the trajectory from `sequence` and verify that it took.

        set_seq does not report when it fails to do what was asked. Its wildtype mode is
        guarded by ``hasattr(self, "_wt_aatype")`` and falls back to a random start when
        that attribute is absent, and nothing otherwise compares the installed sequence
        against the one supplied. Either way a trajectory labelled as seeded would run
        from noise and produce results indistinguishable from the unseeded control, so
        this raises rather than warning.
        """
        if len(sequence) != length:
            raise ValueError(
                f"seed sequence {seed_id} is {len(sequence)} residues but the trajectory "
                f"was set up for {length}")

        # set_seq rebuilds the amino-acid bias from its `bias` argument and writes the
        # result back to _inputs["bias"]. Passing nothing replaces the omit_AAs bias that
        # prep_inputs installed with zeros, which quietly re-admits the excluded amino
        # acids and makes a seeded trajectory differ from its control in two ways rather
        # than one. colabdesign's own call sites pass the current bias for this reason.
        bias_before = np.array(self.af_model._inputs["bias"])
        self.af_model.set_seq(seq=sequence, bias=self.af_model._inputs["bias"])
        if not np.array_equal(np.asarray(self.af_model._inputs["bias"]), bias_before):
            raise RuntimeError(
                f"seeding from {seed_id} changed the amino-acid bias, so the omit_AAs "
                f"setting no longer holds")

        params = np.asarray(self.af_model._params["seq"])
        params = params[0] if params.ndim == 3 else params
        decode = {v: k for k, v in residue_constants.restype_order.items()}
        installed = "".join(decode.get(int(i), "X") for i in params.argmax(-1))
        if installed != sequence:
            matched = sum(1 for a, b in zip(installed, sequence, strict=False) if a == b)
            raise RuntimeError(
                f"seed sequence {seed_id} did not install: {matched}/{len(sequence)} "
                f"positions match. Expected {sequence} but the model starts from {installed}")

        print(f"Seeded trajectory from {seed_id} ({length} residues)", flush=True)

    def _run_design_algorithm(
        self, design_models, greedy_tries, length, model_pdb_path, failure_csv
    ):
        """Run the selected design algorithm"""

        self._plddt_tier = "standard"      # set to "relaxed" by any gate the fallback rescues
        algorithm = self.advanced_settings.design_algorithm

        # _apply_stage_weights is reached from _run_4stage_algorithm and nowhere else,
        # because the named stages are that algorithm's. On any other algorithm a
        # configured schedule was read by nothing: the run completed with every weight
        # at its registered value, and the validation inside _apply_stage_weights -- the
        # one that catches a misspelt stage or loss key -- never executed either. That is
        # a treatment arm identical to its control, which is the failure mode
        # AdvancedSettings.from_dict exists to prevent. Refuse the combination instead.
        if (getattr(self.advanced_settings, "stage_weight_multipliers", None)
                and algorithm != '4stage'):
            raise ValueError(
                f"stage_weight_multipliers is set, but design_algorithm is "
                f"{algorithm!r}. The schedule names the stages of the 4-stage "
                f"algorithm ({list(self.STAGE_NAMES)}) and is applied only by it, so "
                f"on {algorithm!r} it would silently do nothing. Set "
                f"design_algorithm to '4stage', or remove stage_weight_multipliers."
            )

        if algorithm == '2stage':
            self._run_pssm_semigreedy(design_models, greedy_tries, model_pdb_path)

        elif algorithm == '3stage':
            self.af_model.design_3stage(
                soft_iters=self.advanced_settings.soft_iterations,
                temp_iters=self.advanced_settings.temporary_iterations,
                hard_iters=self.advanced_settings.hard_iterations,
                num_models=1,
                models=design_models,
                sample_models=self.advanced_settings.sample_models,
                save_best=True
            )

        elif algorithm == 'pssm_semigreedy':
            self._run_pssm_semigreedy(design_models, greedy_tries, model_pdb_path)

        elif algorithm == 'greedy':
            self.af_model.design_semigreedy(
                self.advanced_settings.greedy_iterations,
                tries=greedy_tries,
                num_models=1,
                models=design_models,
                sample_models=self.advanced_settings.sample_models,
                save_best=True
            )

        elif algorithm == 'mcmc':
            half_life = round(self.advanced_settings.greedy_iterations / 5, 0)
            t_mcmc = 0.01
            self.af_model._design_mcmc(
                self.advanced_settings.greedy_iterations,
                half_life=half_life,
                T_init=t_mcmc,
                mutation_rate=greedy_tries,
                num_models=1,
                models=design_models,
                sample_models=self.advanced_settings.sample_models,
                save_best=True
            )

        elif algorithm == '4stage':
            self._run_4stage_algorithm(design_models, length, model_pdb_path, failure_csv)

        else:
            raise ValueError(f"Invalid design algorithm: {algorithm}")

    def _run_pssm_semigreedy(self, design_models, greedy_tries, model_pdb_path):
        """Run the pssm_semigreedy algorithm, checkpointing between its two stages.

        The two calls below are what colabdesign's design_pssm_semigreedy makes for the
        ramp_models=False case both callers use: a soft stage through design_3stage, then a
        semi-greedy stage with dropout off, which reads the seq_logits the soft stage produced.
        Running them here rather than through the wrapper is what makes the boundary between them
        available to checkpoint. With no checkpoint directory configured, the wrapper is called
        unchanged.
        """
        soft_iters = self.advanced_settings.soft_iterations
        hard_iters = self.advanced_settings.greedy_iterations
        common = {"models": design_models, "num_models": 1,
                      "sample_models": self.advanced_settings.sample_models, "save_best": True}

        from .trajectory_checkpoint import TrajectoryCheckpoint
        design_name = os.path.splitext(os.path.basename(model_pdb_path))[0]
        ckpt = TrajectoryCheckpoint(design_name)
        if not ckpt.enabled:
            self.af_model.design_pssm_semigreedy(
                soft_iters=soft_iters, hard_iters=hard_iters, tries=greedy_tries,
                ramp_models=False, **common
            )
            return

        ckpt.restore(self.af_model)

        if soft_iters > 0:
            if ckpt.done("soft"):
                print("pssm_semigreedy stage 1: soft - already done, restored from checkpoint")
            else:
                print("pssm_semigreedy stage 1: soft")
                self.af_model.design_3stage(soft_iters, 0, 0, ramp_recycles=True, **common)
                self.af_model._tmp["seq_logits"] = self.af_model.aux["seq"]["logits"]
                ckpt.save(self.af_model, "soft")
            common["seq_logits"] = self.af_model._tmp["seq_logits"]

        if hard_iters > 0:
            if ckpt.done("semigreedy"):
                print(
                    "pssm_semigreedy stage 2: semi-greedy - already done, restored from checkpoint"
                )
            else:
                print("pssm_semigreedy stage 2: semi-greedy")
                self.af_model.design_semigreedy(hard_iters, tries=greedy_tries, dropout=False,
                                                **common)
                ckpt.save(self.af_model, "semigreedy")

        ckpt.clear()

    STAGE_NAMES = ("logits", "logits_extra", "soft", "hard", "greedy")

    def _capture_registered_weights(self):
        """Record the weights every term was registered with, before any stage runs.

        ``_apply_stage_weights`` multiplies against this snapshot rather than the live
        dict, so a multiplier set for one stage does not compound into the next.
        """
        self._registered_weights = dict(self.af_model.opt["weights"])

    def _apply_stage_weights(self, stage):
        """Set the loss weights for ``stage`` from the per-stage multipliers.

        A stage with no entry restores every weight to the value it was registered
        with, so the schedule is absolute per stage and independent of stage order.
        """
        schedule = getattr(self.advanced_settings, "stage_weight_multipliers", None) or {}
        if not schedule:
            return
        unknown_stages = set(schedule) - set(self.STAGE_NAMES)
        if unknown_stages:
            raise ValueError(
                f"stage_weight_multipliers names unknown stages {sorted(unknown_stages)}; "
                f"the 4-stage algorithm has {list(self.STAGE_NAMES)}"
            )
        multipliers = schedule.get(stage, {})
        unknown_terms = set(multipliers) - set(self._registered_weights)
        if unknown_terms:
            raise ValueError(
                f"stage_weight_multipliers['{stage}'] names loss keys that no term "
                f"registered: {sorted(unknown_terms)}; registered keys are "
                f"{sorted(self._registered_weights)}"
            )
        weights = self.af_model.opt["weights"]
        for key, registered in self._registered_weights.items():
            weights[key] = registered * float(multipliers.get(key, 1.0))
        if multipliers:
            changed = {k: weights[k] for k in multipliers}
            print(f"Stage weights for '{stage}': {changed}")

    def _run_4stage_algorithm(self, design_models, length, model_pdb_path, failure_csv,
                              design_name=None):
        """Run the 4-stage design algorithm.

        Each stage is skipped when a checkpoint says it already finished, so a trajectory killed by
        preemption resumes at the stage it reached instead of restarting. Inactive unless
        PDJ_TRAJ_CHECKPOINT_DIR is set.
        """
        from .trajectory_checkpoint import TrajectoryCheckpoint
        # model_pdb_path is <Trajectory dir>/<design_name>.pdb, so the name is already here and no
        # caller signature needs to change.
        if design_name is None:
            design_name = os.path.splitext(os.path.basename(model_pdb_path))[0]
        ckpt = TrajectoryCheckpoint(design_name)
        # Snapshot the weights the settings registered BEFORE restoring, because
        # `opt` is in the checkpoint's saved state (_STATE_ATTRS) and carries
        # opt["weights"] with it. Capturing afterwards took the snapshot from the
        # checkpoint, i.e. the stage-multiplied values the last completed stage
        # left behind, and every later _apply_stage_weights multiplied against
        # those. With {"logits": {"patch": 0.0}} and a kill after stage 1, the
        # baseline came back 0.0 and the term was silently dead for the rest of
        # the trajectory; an upward multiplier stuck at its raised value instead.
        # It also matters for A/B work: run_seed makes two arms draw the same
        # seeds and so produce the same design_name, so sharing one
        # PDJ_TRAJ_CHECKPOINT_DIR let arm B restore arm A's weights.
        self._capture_registered_weights()
        ckpt.restore(self.af_model)

        if ckpt.done("logits"):
            print("Stage 1: Test Logits - already done, restored from checkpoint")
        else:
            _phase_t = time.time()
            realised = realised_iterations(
                self.advanced_settings.logits_iterations,
                self.advanced_settings.soft_iterations,
                self.advanced_settings.temporary_iterations,
                self.advanced_settings.hard_iterations,
                self.advanced_settings.greedy_iterations)
            print(f"Stage 1: Test Logits ({self.advanced_settings.logits_iterations} "
                  f"iterations; schedule realises {realised})")
            self._apply_stage_weights("logits")
            self.af_model.design_logits(
                iters=self.advanced_settings.logits_iterations,
                e_soft=0.9,
                models=design_models,
                num_models=1,
                sample_models=self.advanced_settings.sample_models,
                save_best=True
            )
            phase_timer.record("halluc_logits", time.time() - _phase_t,
                               design_name=design_name)
            ckpt.save(self.af_model, "logits")

        initial_plddt = self._get_best_plddt(length)
        # The threshold is configurable, with an optional second tier
        # plddt_gate_fallback_margin lower. The margin defaults to 0.0, so the fallback
        # never fires and this matches the 0.65 BindCraft has always applied unless a
        # settings file lowers it deliberately. _plddt_gate records the failure and
        # prints; the checkpoint cleanup below stays here because it does not.
        if not self._plddt_gate(initial_plddt, self.advanced_settings.plddt_gate_logits,
                                "Initial", failure_csv, 'Trajectory_logits_pLDDT'):
            # Rejected here, so the checkpoint is not a resume point either. Most
            # trajectories end at one of these gates, and with random seeds the
            # design name never recurs, so without this the pickle is orphaned:
            # nothing ever reads or deletes it. One file and one inode each, on a
            # /scratch that has already hit inode exhaustion once.
            ckpt.clear()
            return

        # Check beta content and optimize if needed.
        #
        # The extra iterations are locals, not increments on advanced_settings. That
        # object is built once per run and shared by this generator, the MPNN
        # optimiser and the prediction engine, so `+=` here raised the budget for
        # every *later* trajectory as well: trajectory N's iteration count depended
        # on how many of trajectories 1..N-1 happened to come out beta-sheeted, and
        # no seed reproduced a run without replaying the whole prefix. It also
        # applied twice to one trajectory on a checkpoint resume, because this block
        # sits after the `ckpt.done("logits")` branch and runs again.
        soft_iterations = self.advanced_settings.soft_iterations
        temporary_iterations = self.advanced_settings.temporary_iterations
        if self.advanced_settings.optimise_beta:
            self.af_model.save_pdb(model_pdb_path)
            _, beta, *_ = StructureAnalyzer.calc_ss_percentage(
                model_pdb_path, self.advanced_settings, 'B'
            )
            os.remove(model_pdb_path)

            if float(beta) > 15:
                soft_iterations += self.advanced_settings.optimise_beta_extra_soft
                temporary_iterations += self.advanced_settings.optimise_beta_extra_temp
                self.af_model.set_opt(num_recycles=self.advanced_settings.optimise_beta_recycles_design)
                print("Beta sheeted trajectory detected, optimising settings")

        # Continue logits optimization
        logits_iter = soft_iterations - self.advanced_settings.logits_iterations
        if logits_iter > 0:
            if ckpt.done("logits_extra"):
                print("Stage 1: Additional Logits Optimisation - already done, restored")
            else:
                _phase_t = time.time()
                print("Stage 1: Additional Logits Optimisation")
                self._apply_stage_weights("logits_extra")
                self.af_model.clear_best()
                self.af_model.design_logits(
                    iters=logits_iter,
                    e_soft=1,
                    models=design_models,
                    num_models=1,
                    sample_models=self.advanced_settings.sample_models,
                    ramp_recycles=False,
                    save_best=True
                )
                self.af_model._tmp["seq_logits"] = self.af_model.aux["seq"]["logits"]
                phase_timer.record("halluc_logits_extra", time.time() - _phase_t,
                                   design_name=design_name)
                ckpt.save(self.af_model, "logits_extra")
            logit_plddt = self._get_best_plddt(length)
            print(f"Optimised logit trajectory pLDDT: {logit_plddt}")
        else:
            logit_plddt = initial_plddt

        # Softmax stage
        if temporary_iterations > 0:
            if ckpt.done("soft"):
                print("Stage 2: Softmax Optimisation - already done, restored")
            else:
                _phase_t = time.time()
                print("Stage 2: Softmax Optimisation")
                self._apply_stage_weights("soft")
                self.af_model.clear_best()
                self.af_model.design_soft(
                    temporary_iterations,
                    e_temp=1e-2,
                    models=design_models,
                    num_models=1,
                    sample_models=self.advanced_settings.sample_models,
                    ramp_recycles=False,
                    save_best=True
                )
                phase_timer.record("halluc_soft", time.time() - _phase_t,
                                   design_name=design_name)
                ckpt.save(self.af_model, "soft")
            softmax_plddt = self._get_best_plddt(length)
        else:
            softmax_plddt = logit_plddt

        if not self._plddt_gate(softmax_plddt, self.advanced_settings.plddt_gate_softmax,
                                "Softmax", failure_csv, 'Trajectory_softmax_pLDDT'):
            ckpt.clear()
            return

        # One-hot stage
        if self.advanced_settings.hard_iterations > 0:
            if ckpt.done("hard"):
                print("Stage 3: One-hot Optimisation - already done, restored")
            else:
                self.af_model.clear_best()
                _phase_t = time.time()
                print("Stage 3: One-hot Optimisation")
                self._apply_stage_weights("hard")
                self.af_model.design_hard(
                    self.advanced_settings.hard_iterations,
                    temp=1e-2,
                    models=design_models,
                    num_models=1,
                    sample_models=self.advanced_settings.sample_models,
                    dropout=False,
                    ramp_recycles=False,
                    save_best=True
                )
                phase_timer.record("halluc_hard", time.time() - _phase_t,
                                   design_name=design_name)
                ckpt.save(self.af_model, "hard")
            onehot_plddt = self._get_best_plddt(length)

            if not self._plddt_gate(onehot_plddt, self.advanced_settings.plddt_gate_onehot,
                                    "One-hot", failure_csv, 'Trajectory_one-hot_pLDDT'):
                ckpt.clear()
                return

            # Greedy stage
            if self.advanced_settings.greedy_iterations > 0:
                if ckpt.done("pssm_semigreedy"):
                    print("Stage 4: PSSM Semigreedy Optimisation - already done, restored")
                else:
                    _phase_t = time.time()
                    print("Stage 4: PSSM Semigreedy Optimisation")
                    self._apply_stage_weights("greedy")
                    greedy_tries = math.ceil(
                        length * (self.advanced_settings.greedy_percentage / 100)
                    )
                    self.af_model.design_pssm_semigreedy(
                        soft_iters=0,
                        hard_iters=self.advanced_settings.greedy_iterations,
                        tries=greedy_tries,
                        models=design_models,
                        num_models=1,
                        sample_models=self.advanced_settings.sample_models,
                        ramp_models=False,
                        save_best=True
                    )
                    phase_timer.record("halluc_greedy", time.time() - _phase_t,
                                       design_name=design_name)
                    ckpt.save(self.af_model, "pssm_semigreedy")

        # The trajectory is finished, so its checkpoint is no longer a resume point.
        ckpt.clear()

    def _validate_trajectory(
        self, model_pdb_path: str, final_plddt: float, failure_csv: str
    ) -> str | None:
        """Validate trajectory quality and return termination reason if any"""
        from ..analysis import StructureAnalyzer

        # if self.binder_mode == 'partial':

        ca_clashes = StructureAnalyzer.calculate_clash_score(model_pdb_path, 2.5, only_ca=True)

        if ca_clashes > 0:
            DataFrameManager.update_failures(failure_csv, 'Trajectory_Clashes')
            print("Severe clashes detected, skipping analysis and MPNN optimisation\n")
            # TODO: Debug
            return "Clashing"

        # Check confidence. Same two tiers as the between-stage gates; see _plddt_gate.
        final_gate = self.advanced_settings.plddt_gate_final
        margin = getattr(self.advanced_settings, "plddt_gate_fallback_margin", 0.0) or 0.0
        if final_plddt < final_gate:
            if margin > 0 and final_plddt >= final_gate - margin:
                self._plddt_tier = "relaxed"
                print(f"Trajectory pLDDT {final_plddt} is below the gate {final_gate} but "
                      f"clears the fallback {final_gate - margin:.2f}, keeping as relaxed")
            else:
                DataFrameManager.update_failures(failure_csv, 'Trajectory_final_pLDDT')
                print("Trajectory starting confidence low, skipping analysis and MPNN "
                      "optimisation\n")
                return "LowConfidence"

        # Check contacts
        binder_contacts = StructureAnalyzer.get_hotspot_residues(model_pdb_path)
        if len(binder_contacts) < 3:
            DataFrameManager.update_failures(failure_csv, 'Trajectory_Contacts')
            print("Too few contacts at the interface, skipping analysis and MPNN optimisation\n")
            return "LowConfidence"

        tier = getattr(self, "_plddt_tier", "standard")
        # Carried on the log so it travels with the trajectory object to
        # BinderDesigner, which writes it to the pLDDT_tier column. A print alone left
        # the two populations a relaxed gate produces distinguishable only by reading
        # the run's stdout: with plddt_gate_fallback_margin set -- as all eight shipped
        # partial configs do -- trajectory_stats.csv mixed designs that cleared the
        # real gate with designs that only cleared the fallback, which is the
        # comparison the second tier exists to make.
        self.af_model.aux["log"]["plddt_tier"] = tier
        print(f"Trajectory successful, final pLDDT: {final_plddt} (pLDDT tier: {tier})")
        return None

    def _plddt_gate(self, plddt, primary, stage, failure_csv, failure_column):
        """Decide whether a trajectory may continue past a pLDDT gate.

        Two tiers. `primary` is the threshold BindCraft has always applied. A trajectory it
        rejects is offered a second bar, `plddt_gate_fallback_margin` lower, and continues
        if it clears that -- recorded as having passed only the relaxed tier, so relaxed
        designs can be told apart from the rest afterwards. The margin defaults to 0.0, so
        the fallback tier never fires and behaviour is unchanged until a settings file
        lowers it deliberately.

        Returns True if the trajectory may continue.
        """
        if plddt > primary:
            print(f"{stage} trajectory pLDDT good, continuing: {plddt}")
            return True

        margin = getattr(self.advanced_settings, "plddt_gate_fallback_margin", 0.0) or 0.0
        fallback = primary - margin
        if margin > 0 and plddt > fallback:
            self._plddt_tier = "relaxed"
            print(f"{stage} trajectory pLDDT {plddt} is below the gate {primary} but clears "
                  f"the fallback {fallback:.2f}, continuing as relaxed")
            return True

        DataFrameManager.update_failures(failure_csv, failure_column)
        print(f"{stage} trajectory pLDDT too low to continue: {plddt}")
        return False

    def _get_best_plddt(self, length: int) -> float:
        """Get pLDDT of best model"""
        binder_len = getattr(self.af_model, "_binder_len", length) or length
        return round(np.mean(self.af_model._tmp["best"]["aux"]["plddt"][-binder_len:]), 2)

    def _plot_trajectory(self, design_name: str) -> None:
        """Plot trajectory losses"""
        metrics_to_plot = [
            "loss",
            "plddt",
            "ptm",
            "i_ptm",
            "actifptm",
            "con",
            "i_con",
            "pae",
            "i_pae",
            "rg",
            "mpnn",
        ]
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']

        for index, metric in enumerate(metrics_to_plot):
            if metric in self.af_model.aux["log"]:
                plt.figure()
                loss = self.af_model.get_loss(metric)
                iterations = range(1, len(loss) + 1)
                plt.plot(iterations, loss, label=f'{metric}', color=colors[index % len(colors)])
                plt.xlabel('Iterations')
                plt.ylabel(metric)
                plt.title(design_name)
                plt.legend()
                plt.grid(True)
                plt.savefig(
                    os.path.join(
                        self.design_paths["Trajectory/Plots"], f"{design_name}_{metric}.png"
                    ),
                    dpi=150,
                )
                plt.close()
