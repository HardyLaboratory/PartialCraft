"""AlphaFold2 prediction engine for complexes and monomers"""

import os
import re

from colabdesign import mk_afdesign_model
from colabdesign.shared.utils import copy_dict

from ..scoring import make_scorer
from ..utils.jax_compat import release_jax_memory
from .loss_functions import add_actifptm_metric


class PredictionEngine:
    """Handles AF2 predictions for binder complexes and monomers"""

    def __init__(self, advanced_settings, design_paths):
        """
        Initialize prediction engine

        Args:
            advanced_settings: AdvancedSettings object
            design_paths: DesignPaths object
        """
        self.advanced_settings = advanced_settings
        self.design_paths = design_paths
        self.complex_model = None
        self.binder_model = None
        self.scorer = make_scorer(advanced_settings)
        # Recycles the compiled models were built with. compile_models sets it per
        # trajectory; optimise_beta used to raise it by writing back onto the shared
        # AdvancedSettings, which left every later trajectory validating at the
        # raised count. Holding it here keeps the override to the models it was
        # compiled for.
        self._num_recycles = advanced_settings.num_recycles_validation

    def clear_models(self) -> None:
        """Drop references to validation models and release memory."""
        self.complex_model = None
        self.binder_model = None
        release_jax_memory()

    def compile_models(
        self,
        target_pdb: str,
        target_chains: str,
        trajectory_pdb: str,
        length: int,
        prediction_models: list[int],
        multimer_validation: bool,
        seed: int | None = None,
        num_recycles: int | None = None
    ) -> None:
        """
        Compile AF2 models once for efficiency

        Args:
            target_pdb: Path to target PDB
            target_chains: Target chain IDs
            trajectory_pdb: Path to trajectory PDB
            length: Binder length
            prediction_models: Model indices to use
            multimer_validation: Whether to use multimer
            seed: The trajectory's seed. Prediction itself does not draw -- predict()
                defaults to dropout=False, sample_models=False -- but prep_inputs
                reaches restart() -> set_seed(), and set_seed(None) reseeds numpy's
                global generator from OS entropy. Compiling two models therefore
                threw the global stream away twice per trajectory, which is what
                stopped a seeded run from reproducing: the design loop's model
                sampling and the length-adjustment draws both come off it.
        """
        self._num_recycles = (
            self.advanced_settings.num_recycles_validation
            if num_recycles is None else num_recycles
        )

        self.clear_models()

        # Compile complex prediction model
        self.complex_model = mk_afdesign_model(
            protocol="binder",
            num_recycles=self._num_recycles,
            data_dir=self.advanced_settings.af_params_dir,
            use_multimer=multimer_validation,
            use_initial_guess=self.advanced_settings.predict_initial_guess,
            use_initial_atom_pos=self.advanced_settings.predict_bigbang
        )

        if self.advanced_settings.predict_initial_guess or self.advanced_settings.predict_bigbang:
            self.complex_model.prep_inputs(
                pdb_filename=trajectory_pdb,
                chain='A',
                binder_chain='B',
                binder_len=length,
                use_binder_template=True,
                rm_target_seq=self.advanced_settings.rm_template_seq_predict,
                rm_target_sc=self.advanced_settings.rm_template_sc_predict,
                rm_template_ic=True,
                seed=seed
            )
        else:
            self.complex_model.prep_inputs(
                pdb_filename=target_pdb,
                chain=target_chains,
                binder_len=length,
                rm_target_seq=self.advanced_settings.rm_template_seq_predict,
                rm_target_sc=self.advanced_settings.rm_template_sc_predict,
                seed=seed
            )

        # Track actifptm metric on complex model (interface contact-weighted pTM)
        add_actifptm_metric(self.complex_model)

        # Compile binder monomer prediction model
        self.binder_model = mk_afdesign_model(
            protocol="hallucination",
            use_templates=False,
            initial_guess=False,
            use_initial_atom_pos=False,
            num_recycles=self._num_recycles,
            data_dir=self.advanced_settings.af_params_dir,
            use_multimer=multimer_validation
        )
        self.binder_model.prep_inputs(length=length, seed=seed)

    def predict_binder_complex(
        self,
        binder_sequence: str,
        mpnn_design_name: str,
        target_pdb: str,
        target_chains: str,
        length: int,
        trajectory_pdb: str,
        prediction_models: list[int],
        filters,
        failure_csv: str
    ) -> tuple[dict[int, dict[str, float]], bool, dict[str, int]]:
        """
        Predict binder-target complex

        Args:
            binder_sequence: Binder sequence
            mpnn_design_name: Design name
            target_pdb: Target PDB
            target_chains: Target chains
            length: Binder length
            trajectory_pdb: Trajectory PDB
            prediction_models: Models to use
            filters: Filter settings
            failure_csv: Failure CSV path

        Returns:
            Tuple of (statistics_dict, pass_filters_bool, filter_failures_dict)
        """
        from ..utils.dataframe_manager import DataFrameManager

        prediction_stats = {}
        binder_sequence = re.sub("[^A-Z]", "", binder_sequence.upper())

        pass_af2_filters = True
        filter_failures = {}

        # Predict each model
        for model_num in prediction_models:
            complex_pdb = os.path.join(
                self.design_paths["MPNN"],
                f"{mpnn_design_name}_model{model_num+1}.pdb"
            )

            # A complex PDB already on disk is a leftover from a job killed between
            # the save_pdb below and the removal in _process_mpnn_design. It can never
            # stand in for this model's statistics, because those live only in this
            # call's `prediction_stats`: skipping the prediction left pass_af2_filters at
            # its initial True -- so the per-model pLDDT/pTM/i_pTM/pAE gate never ran --
            # and then raised KeyError in the caller, which the broad handler turned into
            # a silently dropped design. Redo the work, as _holds_a_structure does for a
            # half-written relax.
            if os.path.exists(complex_pdb):
                os.remove(complex_pdb)

            # Run prediction
            self.complex_model.predict(
                seq=binder_sequence,
                models=[model_num],
                num_recycles=self._num_recycles,
                verbose=False
            )
            self.complex_model.save_pdb(complex_pdb)
            prediction_metrics = copy_dict(self.complex_model.aux["log"])

            # Extract statistics
            stats = {
                'pLDDT': round(prediction_metrics['plddt'], 2),
                'pTM': round(prediction_metrics['ptm'], 2),
                'i_pTM': round(prediction_metrics['i_ptm'], 2),
                # No default: 0.0 is a legitimate actifpTM (no confident contacts),
                # so defaulting would make an unmeasured interface indistinguishable
                # from a measured bad one.
                'actifpTM': (round(prediction_metrics['actifptm'], 2)
                             if 'actifptm' in prediction_metrics else None),
                'pAE': round(prediction_metrics['pae'], 2),
                'i_pAE': round(prediction_metrics['i_pae'], 2)
            }
            prediction_stats[model_num + 1] = stats

            # Check AF2 filters
            filter_conditions = [
                (f"{model_num+1}_pLDDT", 'plddt', '>='),
                (f"{model_num+1}_pTM", 'ptm', '>='),
                (f"{model_num+1}_i_pTM", 'i_ptm', '>='),
                (f"{model_num+1}_pAE", 'pae', '<='),
                (f"{model_num+1}_i_pAE", 'i_pae', '<='),
            ]

            for filter_name, metric_key, comparison in filter_conditions:
                threshold = filters.get_filter(filter_name)
                if threshold is not None:
                    threshold_value = threshold.get("threshold")
                    value = prediction_metrics[metric_key]
                    if threshold_value is not None and (
                        (comparison == '>=' and value < threshold_value)
                        or (comparison == '<=' and value > threshold_value)
                    ):
                        pass_af2_filters = False
                        filter_failures[filter_name] = (
                            filter_failures.get(filter_name, 0) + 1)

            if not pass_af2_filters:
                break

        # Update failure CSV
        if filter_failures:
            DataFrameManager.update_failures(failure_csv, filter_failures)

        # Relax structures if filters passed
        for model_num in prediction_models:
            complex_pdb = os.path.join(
                self.design_paths["MPNN"],
                f"{mpnn_design_name}_model{model_num+1}.pdb"
            )
            if pass_af2_filters and os.path.exists(complex_pdb):
                mpnn_relaxed = os.path.join(
                    self.design_paths["MPNN/Relaxed"],
                    f"{mpnn_design_name}_model{model_num+1}.pdb"
                )
                self.scorer.relax_structure(complex_pdb, mpnn_relaxed)
            elif os.path.exists(complex_pdb):
                os.remove(complex_pdb)

        return prediction_stats, pass_af2_filters, filter_failures

    def predict_binder_alone(
        self,
        binder_sequence: str,
        mpnn_design_name: str,
        length: int,
        trajectory_pdb: str,
        binder_chain: str,
        prediction_models: list[int]
    ) -> dict[int, dict[str, float]]:
        """
        Predict binder alone (monomer)

        Args:
            binder_sequence: Binder sequence
            mpnn_design_name: Design name
            length: Binder length
            trajectory_pdb: Trajectory PDB
            binder_chain: Binder chain ID
            prediction_models: Models to use

        Returns:
            Dictionary of statistics per model
        """
        binder_stats = {}
        binder_sequence = re.sub("[^A-Z]", "", binder_sequence.upper())
        self.binder_model.set_seq(binder_sequence)

        # Predict each model
        for model_num in prediction_models:
            binder_alone_pdb = os.path.join(
                self.design_paths["MPNN/Binder"],
                f"{mpnn_design_name}_model{model_num+1}.pdb"
            )

            # A monomer PDB already on disk is a leftover: from a job killed between the
            # save_pdb below and the removal in _process_mpnn_design, or from a second job
            # designing the same name on a filesystem without flock, which
            # _claim_trajectory warns about and then continues through. It can never stand
            # in for this model's statistics, because those live only in this call's
            # `binder_stats`: skipping the prediction left no entry for the model, and the
            # caller then raised KeyError on binder_statistics[model_num + 1], which the
            # broad handler in _process_trajectory turned into a silently dropped design.
            # Redo the work, exactly as predict_binder_complex does for a leftover complex.
            if os.path.exists(binder_alone_pdb):
                os.remove(binder_alone_pdb)

            # Run prediction
            self.binder_model.predict(
                models=[model_num],
                num_recycles=self._num_recycles,
                verbose=False
            )
            self.binder_model.save_pdb(binder_alone_pdb)
            prediction_metrics = copy_dict(self.binder_model.aux["log"])

            # Align to trajectory binder
            # Ported from upstream BindCraft 7cd4ace: a failed binder alignment
            # should warn and continue rather than abort the whole design loop.
            alignment_failed = False
            try:
                self.scorer.align_structures(
                    trajectory_pdb,
                    binder_alone_pdb,
                    binder_chain,
                    "A"
                )
            except Exception as e:
                print(f"Warning: binder alignment failed for {binder_alone_pdb}: {e}")
                alignment_failed = True

            # Extract statistics
            stats = {
                'pLDDT': round(prediction_metrics['plddt'], 2),
                'pTM': round(prediction_metrics['ptm'], 2),
                'pAE': round(prediction_metrics['pae'], 2)
            }
            if alignment_failed:
                # Binder_RMSD is measured WITHOUT superposing, so this alignment is
                # what makes the number mean anything. Seed it as a missing
                # measurement so the caller does not report the distance between two
                # arbitrarily placed copies as a real RMSD -- that reads as a floppy
                # binder and sends a good design to Rejected/.
                stats['Binder_RMSD'] = None
            binder_stats[model_num + 1] = stats

        return binder_stats
