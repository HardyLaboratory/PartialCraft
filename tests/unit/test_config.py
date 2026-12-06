"""Unit tests for configuration module"""

import json

import pytest

from src.config import (
    AdvancedSettings,
    DesignPaths,
    FilterSettings,
    SettingsManager,
    TargetSettings,
)


class TestTargetSettings:
    """Tests for TargetSettings class"""

    def test_from_dict(self):
        data = {
            "design_path": "/tmp/test",
            "starting_pdb": "test.pdb",
            "chains": "A,B",
            "binder_name": "binder1",
            "target_hotspot_residues": "10,20,30",
            "lengths": [50, 60, 70],
            "number_of_final_designs": 10
        }

        settings = TargetSettings.from_dict(data)

        assert settings.design_path == "/tmp/test"
        assert settings.binder_name == "binder1"
        assert settings.lengths == [50, 60, 70]
        assert settings.number_of_final_designs == 10


class TestDesignMode:
    """An unrecognised design_mode used to fall through to de novo design.

    `BinderDesigner` dispatches on the exact strings in `DESIGN_MODES`. The value the
    comment in settings.py and the example in src/README.md gave, `binder_resdesign`, was
    not one of them, so a run configured for redesign completed as de novo design and
    reported nothing wrong.
    """

    @pytest.mark.parametrize("mode", ["binder", "partial", "binder_redesign"])
    def test_accepted(self, mode):
        settings = TargetSettings(
            design_path="/tmp/t", starting_pdb="t.pdb", chains="A", design_mode=mode,
            lengths=[60, 80])
        assert settings.design_mode == mode

    @pytest.mark.parametrize("mode", ["binder_resdesign", "redesign", "", "Binder"])
    def test_rejected(self, mode):
        with pytest.raises(ValueError, match="design_mode"):
            TargetSettings(
                design_path="/tmp/t", starting_pdb="t.pdb", chains="A", design_mode=mode,
                lengths=[60, 80])


class TestPartialOnlyKeys:
    """Seven target keys reach a trajectory only in `partial` mode.

    `BinderDesigner._run_trajectory_iteration` builds the TrajectorySettings from an
    explicit key list, and only its `partial` branch names these. Set one in either other
    mode and it loaded cleanly, reached nothing, and the trajectory ran on the defaults
    instead: no region resize, the input backbone kept as a template, the whole target
    modelled. The run finished and wrote plausible rows, so the output was
    indistinguishable from the experiment that was actually asked for.

    docs/ref/target-settings.md lists all seven under a heading naming redesign too, so
    the docs promised they worked.
    """

    PARTIAL_ONLY = [
        ("target_fixed_positions", "A20-30"),
        ("region_lengths", ["10-20", 30]),
        ("length_adjustments", [0, 3]),
        ("terminal_extensions", ["5-10", 8]),
        ("mask_rebuilt_region", True),
        ("target_crop_pos", "A25-109"),
        ("target_crop_radius", 12.0),
    ]

    def _settings(self, mode, **extra):
        return TargetSettings(
            design_path="/tmp/t", starting_pdb="t.pdb", chains="A",
            design_mode=mode, lengths=[60, 80] if mode == "binder" else [],
            binder_chain="B", **extra)

    @pytest.mark.parametrize("mode", ["binder", "binder_redesign"])
    @pytest.mark.parametrize("key,value", PARTIAL_ONLY, ids=[k for k, _ in PARTIAL_ONLY])
    def test_refused_outside_partial_mode(self, mode, key, value):
        with pytest.raises(ValueError, match=key):
            self._settings(mode, **{key: value})

    @pytest.mark.parametrize("key,value", PARTIAL_ONLY, ids=[k for k, _ in PARTIAL_ONLY])
    def test_accepted_in_partial_mode(self, key, value):
        """The guard must not refuse the mode these keys were written for."""
        settings = self._settings("partial", positions="1-20", **{key: value})
        assert getattr(settings, key) == value

    @pytest.mark.parametrize("mode", ["binder", "binder_redesign"])
    def test_an_unset_key_is_not_refused(self, mode):
        """Defaults must stay silent, or every de novo run fails at startup."""
        assert self._settings(mode).design_mode == mode

    def test_the_refusal_names_every_offending_key_at_once(self):
        with pytest.raises(ValueError) as caught:
            self._settings("binder", target_crop_pos="A25-109", mask_rebuilt_region=True)
        message = str(caught.value)
        assert "target_crop_pos" in message and "mask_rebuilt_region" in message
        assert "partial" in message


class TestLengths:
    """`lengths` is read in de novo design only, so an empty one has to fail just there.

    The field defaults to an empty list and only design_path, starting_pdb and
    chains are required, so a short settings file loaded cleanly and then died on
    `min() iterable argument is empty` in `_run_trajectory_iteration` -- after a
    GPU was allocated and PyRosetta had started, before any trajectory ran.
    README.md tells users a settings file only needs the keys it changes.

    Partial hallucination and binder redesign rebuild an existing chain, so their binder
    length comes from the PDB and the region layout. The key stayed mandatory for them
    long after it stopped being read, and the number it forced still named the
    trajectory -- a file could be called _l180_ while holding a 203-residue binder.
    """

    def _build(self, **kwargs):
        return TargetSettings(
            design_path="/tmp/t", starting_pdb="t.pdb", chains="A", **kwargs)

    def test_absent_is_rejected(self):
        with pytest.raises(ValueError, match="lengths"):
            self._build()

    def test_empty_is_rejected(self):
        with pytest.raises(ValueError, match="lengths"):
            self._build(lengths=[])

    @pytest.mark.parametrize("lengths", [[0], [-5], [0, 60], [60, -1]])
    def test_non_positive_is_rejected(self, lengths):
        with pytest.raises(ValueError, match="positive"):
            self._build(lengths=lengths)

    @pytest.mark.parametrize("lengths", [[60], [65, 150], [180, 200]])
    def test_a_real_range_is_accepted(self, lengths):
        assert self._build(lengths=lengths).lengths == lengths

    @pytest.mark.parametrize("mode", ["partial", "binder_redesign"])
    def test_absent_is_accepted_in_the_derived_length_modes(self, mode):
        assert self._build(design_mode=mode).lengths == []

    @pytest.mark.parametrize("mode", ["partial", "binder_redesign"])
    def test_a_value_is_kept_but_reported_in_the_derived_length_modes(self, mode, capsys):
        """Reported, not refused: every settings file written before this sets the key."""
        assert self._build(design_mode=mode, lengths=[180, 200]).lengths == [180, 200]
        assert "ignored" in capsys.readouterr().out


class TestNumberOfFinalDesigns:
    """0 used to read as a successful run that happened to find nothing.

    The key loaded unvalidated, so a run asking for no designs allocated a GPU, walked
    the whole pipeline, wrote header-only stats and printed "Design Complete!" on its
    way to exit 0. No value is a sentinel for "unlimited": the acceptance check in
    validators.py stops as soon as the count is reached, so 0 stops it at once.
    """

    def _build(self, **kwargs):
        return TargetSettings(
            design_path="/tmp/t", starting_pdb="t.pdb", chains="A",
            design_mode="partial", **kwargs)

    @pytest.mark.parametrize("value", [0, -1, -100])
    def test_non_positive_is_rejected(self, value):
        with pytest.raises(ValueError, match="number_of_final_designs"):
            self._build(number_of_final_designs=value)

    @pytest.mark.parametrize("value", ["many", 1.5, None, True, False])
    def test_a_non_integer_is_rejected(self, value):
        """True would otherwise pass as 1, since bool is a subclass of int."""
        with pytest.raises(ValueError, match="number_of_final_designs"):
            self._build(number_of_final_designs=value)

    @pytest.mark.parametrize("value", [1, 5, 100])
    def test_a_positive_count_is_accepted(self, value):
        assert self._build(number_of_final_designs=value).number_of_final_designs == value

    def test_the_default_is_accepted(self):
        assert self._build().number_of_final_designs == 100


class TestResizeKeysNeedPartialMode:
    """`region_lengths` and its two older spellings are read in partial mode only.

    Nothing resizes the binder's variable regions in the other modes: the design loop
    resolves these keys under `binding_mode == 'partial'` and names them in the
    trajectory settings only there, and `_prep_binder` has no resize at all. So a
    `binder_redesign` file asking for a layout built the plain input chain, named
    itself for that length, passed the length guard because both sides agreed, and
    reported nothing. Refused here instead, where it costs no GPU.
    """

    def _build(self, **kwargs):
        return TargetSettings(
            design_path="/tmp/t", starting_pdb="t.pdb", chains="A",
            binder_chain="B", **kwargs)

    RESIZE = [("region_lengths", [19, 30]),
              ("length_adjustments", [3]),
              ("terminal_extensions", [2, 2])]

    @pytest.mark.parametrize("key,value", RESIZE)
    @pytest.mark.parametrize("mode", ["binder", "binder_redesign"])
    def test_refused_outside_partial(self, mode, key, value):
        with pytest.raises(ValueError, match="cannot resize"):
            self._build(design_mode=mode,
                        lengths=[60, 80] if mode == "binder" else [],
                        **{key: value})

    @pytest.mark.parametrize("key,value", RESIZE)
    def test_still_accepted_in_partial(self, key, value):
        settings = self._build(design_mode="partial", positions="1-28", **{key: value})
        assert getattr(settings, key) == value


class TestAdvancedSettings:
    """Tests for AdvancedSettings class"""

    def test_default_values(self):
        settings = AdvancedSettings()

        assert settings.design_algorithm == "4stage"
        assert settings.use_multimer_design
        assert settings.enable_mpnn
        assert settings.soft_iterations == 200

    def test_from_dict(self):
        data = {
            "design_algorithm": "3stage",
            "soft_iterations": 300,
            "num_recycles_design": 5
        }

        settings = AdvancedSettings.from_dict(data)

        assert settings.design_algorithm == "3stage"
        assert settings.soft_iterations == 300
        assert settings.num_recycles_design == 5
        # Default values should still work
        assert settings.enable_mpnn

    def test_from_dict_rejects_invalid_keys(self):
        """An unknown key is an error, not something to drop silently.

        It used to be dropped. Every optional term in this fork is switched on by
        one key, so a misspelled switch left the term off and the run completed
        normally with a treatment arm identical to its control -- the failure mode
        docs/nudge_loss_terms.md records as having voided two pilots. TargetSettings
        has always raised on a typo; this now matches it.
        """
        with pytest.raises(ValueError, match="does not define"):
            AdvancedSettings.from_dict({
                "design_algorithm": "4stage",
                "invalid_key": "should_not_be_ignored",
            })

    def test_from_dict_names_a_near_miss(self):
        with pytest.raises(ValueError, match="nudgempnn_terms"):
            AdvancedSettings.from_dict({"nudgempnn_term": "hyd"})

    def test_from_dict_explains_a_retired_key_instead_of_guessing(self):
        """``use_sap_loss`` was real once; a near-miss suggestion would mislead."""
        with pytest.raises(ValueError, match="structural loss terms"):
            AdvancedSettings.from_dict({"use_sap_loss": True})


class TestFilterSettings:
    """Tests for FilterSettings class"""

    def test_from_dict(self):
        data = {
            "Average_pLDDT": {"threshold": 0.8, "higher": True},
            "Average_i_pTM": {"threshold": 0.5, "higher": True}
        }

        settings = FilterSettings.from_dict(data)

        assert settings.get_filter("Average_pLDDT") == {"threshold": 0.8, "higher": True}
        assert settings.get_filter("Average_i_pTM") == {"threshold": 0.5, "higher": True}

    def test_get_filter_missing(self):
        settings = FilterSettings.from_dict({})

        assert settings.get_filter("nonexistent") is None


class TestSettingsManager:
    """Tests for SettingsManager class"""

    @pytest.fixture
    def temp_json_files(self, tmp_path):
        """Create temporary JSON files for testing"""
        target_data = {
            "design_path": str(tmp_path / "output"),
            "starting_pdb": "test.pdb",
            "chains": "A",
            "binder_name": "test_binder",
            "target_hotspot_residues": "",
            "lengths": [50],
            "number_of_final_designs": 5
        }

        advanced_data = {
            "design_algorithm": "4stage",
            "soft_iterations": 100
        }

        filters_data = {
            "Average_pLDDT": {"threshold": 0.8, "higher": True}
        }

        target_file = tmp_path / "settings.json"
        advanced_file = tmp_path / "advanced.json"
        filters_file = tmp_path / "filters.json"

        target_file.write_text(json.dumps(target_data))
        advanced_file.write_text(json.dumps(advanced_data))
        filters_file.write_text(json.dumps(filters_data))

        return target_file, filters_file, advanced_file

    def test_from_json_files(self, temp_json_files):
        target_file, filters_file, advanced_file = temp_json_files

        manager = SettingsManager.from_json_files(
            str(target_file),
            str(filters_file),
            str(advanced_file)
        )

        assert manager.target.binder_name == "test_binder"
        assert manager.advanced.design_algorithm == "4stage"
        assert manager.filters.get_filter("Average_pLDDT") is not None

    def test_validate_and_configure_paths(self, tmp_path):
        manager = SettingsManager(
            target_settings=TargetSettings(
                design_path=str(tmp_path),
                starting_pdb="test.pdb",
                chains="A",
                binder_name="binder",
                target_hotspot_residues="",
                lengths=[50],
                number_of_final_designs=5
            ),
            advanced_settings=AdvancedSettings(),
            filter_settings=FilterSettings.from_dict({}),
            file_paths={"settings": "s.json", "filters": "f.json", "advanced": "a.json"}
        )

        manager.validate_and_configure_paths("/test/bindcraft")

        assert manager.advanced.dssp_path == "/test/bindcraft/functions/dssp"
        assert manager.advanced.dalphaball_path == "/test/bindcraft/functions/DAlphaBall.gcc"

    def test_get_af2_models_multimer(self):
        manager = SettingsManager(
            target_settings=TargetSettings(
                design_path="/tmp",
                starting_pdb="test.pdb",
                chains="A",
                binder_name="binder",
                target_hotspot_residues="",
                lengths=[50],
                number_of_final_designs=5
            ),
            advanced_settings=AdvancedSettings(use_multimer_design=True),
            filter_settings=FilterSettings.from_dict({}),
            file_paths={"settings": "s.json", "filters": "f.json", "advanced": "a.json"}
        )

        design, prediction, multimer_val = manager.get_af2_models()

        assert design == [0, 1, 2, 3, 4]
        assert prediction == [0, 1]
        assert not multimer_val

    def test_get_af2_models_monomer(self):
        manager = SettingsManager(
            target_settings=TargetSettings(
                design_path="/tmp",
                starting_pdb="test.pdb",
                chains="A",
                binder_name="binder",
                target_hotspot_residues="",
                lengths=[50],
                number_of_final_designs=5
            ),
            advanced_settings=AdvancedSettings(use_multimer_design=False),
            filter_settings=FilterSettings.from_dict({}),
            file_paths={"settings": "s.json", "filters": "f.json", "advanced": "a.json"}
        )

        design, prediction, multimer_val = manager.get_af2_models()

        assert design == [0, 1]
        assert prediction == [0, 1, 2, 3, 4]
        assert multimer_val


class TestDesignPaths:
    """Tests for DesignPaths class"""

    def test_create_directories(self, tmp_path):
        DesignPaths(str(tmp_path))

        # Check that directories were created
        assert (tmp_path / "Accepted").exists()
        assert (tmp_path / "Trajectory").exists()
        assert (tmp_path / "MPNN").exists()
        assert (tmp_path / "Rejected").exists()
        assert (tmp_path / "Trajectory" / "Relaxed").exists()

    def test_getitem_access(self, tmp_path):
        paths = DesignPaths(str(tmp_path))

        assert paths["Accepted"] == str(tmp_path / "Accepted")
        assert paths["Trajectory/Relaxed"] == str(tmp_path / "Trajectory" / "Relaxed")

    def test_property_access(self, tmp_path):
        """Only `accepted` remains; every other site indexes by the full key, including
        the nested ones a property cannot express."""
        paths = DesignPaths(str(tmp_path))

        assert paths.accepted == str(tmp_path / "Accepted")
