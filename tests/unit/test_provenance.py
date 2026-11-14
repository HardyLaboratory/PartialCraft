"""Unit tests for engine provenance reporting."""

import pytest

# `src.utils.provenance` reaches PyRosetta through the `src` package __init__. PyRosetta is
# licensed and not on PyPI, so this suite runs in the container and skips on a
# plain interpreter.
pytest.importorskip("pyrosetta")

from src.utils.provenance import TRACKED, resolve_engine_provenance


class _Base:
    def set_seq(self):  # stands in for an inherited, installed-package function
        pass


class _Vendored(_Base):
    def design_semigreedy(self):
        pass


class TestResolveEngineProvenance:
    def test_reports_every_tracked_function(self):
        rows = resolve_engine_provenance(_Vendored)
        assert [r["name"] for r in rows] == TRACKED

    def test_missing_function_is_reported_not_skipped(self):
        rows = {r["name"]: r for r in resolve_engine_provenance(_Vendored)}
        assert rows["design_3stage"]["origin"] == "absent"

    def test_names_the_class_a_function_came_from(self):
        rows = {r["name"]: r for r in resolve_engine_provenance(_Vendored)}
        assert rows["set_seq"]["owner"] == "_Base"
        assert rows["design_semigreedy"]["owner"] == "_Vendored"

    def test_classifies_by_path_not_by_class(self):
        """A function is vendored only if its source sits under the fork's tree."""
        rows = {r["name"]: r for r in resolve_engine_provenance(_Vendored)}
        # these test classes live in tests/, so nothing here is vendored
        assert rows["design_semigreedy"]["origin"] == "site-packages"

    def test_real_engine_is_a_mix_and_set_seq_is_not_vendored(self):
        """The seam that matters: set_seq comes from the installed package.

        A bias array is sized inside set_seq from self._len, so this is the boundary a
        length bug crosses. If this ever flips to vendored, the fork has taken it over
        and the assumption behind that bug hunt no longer holds.
        """
        model = pytest.importorskip("src.custom_design.colabdesign.af.model")
        rows = {r["name"]: r for r in resolve_engine_provenance(model.mk_custom_af_model)}
        assert rows["set_seq"]["origin"] == "site-packages"
        assert rows["design_semigreedy"]["origin"] == "vendored"
        assert rows["_loss_binder"]["origin"] == "vendored"
