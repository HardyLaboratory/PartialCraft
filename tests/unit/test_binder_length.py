"""Unit tests for the binder length carried downstream of a trajectory."""

import types

import pytest

# `src.design.binder_designer` imports PyRosetta at module scope. PyRosetta is
# licensed and not on PyPI, so this suite runs in the container and skips on a
# plain interpreter.
pytest.importorskip("pyrosetta")


class TestDesignedBinderLength:
    """The length handed downstream must be the one that was built.

    Partial hallucination grows the binder by terminal extensions drawn per trajectory,
    so the length sampled beforehand describes the input chain. Passing it on builds the
    validation model for the wrong binder, which then receives the designed sequence and
    raises "Incompatible shapes" after the optimisation has already succeeded.
    """

    @staticmethod
    def _call(trajectory, sampled):
        from src.design.binder_designer import BinderDesigner
        return BinderDesigner._designed_binder_length(trajectory, sampled)

    def test_grown_binder_overrides_the_sampled_length(self):
        assert self._call(types.SimpleNamespace(_binder_len=89), 26) == 89

    def test_unchanged_length_is_returned_as_is(self):
        assert self._call(types.SimpleNamespace(_binder_len=60), 60) == 60

    def test_falls_back_to_sampled_when_the_model_reports_none(self):
        assert self._call(types.SimpleNamespace(), 60) == 60

    def test_result_is_an_int(self):
        got = self._call(types.SimpleNamespace(_binder_len=71.0), 26)
        assert got == 71 and isinstance(got, int)
