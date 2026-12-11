"""The binder length the new design modes derive, and the guard that keeps it honest.

Partial hallucination and binder redesign do not design to a requested length. They
rebuild an existing chain, so the length follows from the input PDB, the fixed
``positions``, and any ``region_lengths`` drawn for the trajectory. ``lengths``
described none of that,
yet it named every trajectory: a file
could be called ``_l180_`` while holding a 203-residue binder, and the greedy mutation
count was scaled from the same fiction.

The design loop now derives the number before the model exists, because the trajectory
name carries it and both the resume check and the concurrent-job claim key on that name.
That means two pieces of code compute the same length -- ``resolve_binder_len`` for the
name, and prep for the binder itself -- so the generator refuses any trajectory where
they disagree. Without that refusal a drift between them would be invisible, which is
the original defect wearing a different hat.

Both methods are extracted from their source files and run against stubs, in the style of
``test_plddt_gate_tiers.py``, so this needs neither pyrosetta nor JAX.
"""

import ast
import os
import types

import numpy as np
import pytest
from conftest import REPO_ROOT

GENERATOR = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")
DESIGNER = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")
PREP = os.path.join(REPO_ROOT, "src", "custom_design", "colabdesign", "af", "prep.py")


def _extract(source, class_name, name, namespace=None):
    """Pull one function out of a file, without importing the module.

    A None ``class_name`` finds a module-level function; prep.py is only importable
    where the complete ColabDesign library is.
    """
    with open(source) as handle:
        tree = ast.parse(handle.read())
    body = tree.body
    if class_name is not None:
        body = next(node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == class_name).body
    func = next(node for node in body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = dict(namespace or {})
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"), namespace)
    return namespace[name]


@pytest.fixture
def built():
    return _extract(GENERATOR, "TrajectoryGenerator", "_built_binder_length")


def _model(binder_len):
    return types.SimpleNamespace(af_model=types.SimpleNamespace(_binder_len=binder_len))


def _designer(binding_mode="partial", **target):
    return types.SimpleNamespace(
        binding_mode=binding_mode,
        settings=types.SimpleNamespace(target=types.SimpleNamespace(**target)),
    )


class TestBuiltBinderLength:
    def test_agreement_returns_the_built_length(self, built):
        assert built(_model(203), 203, "PDL1_l203_s1") == 203

    def test_a_numpy_count_comes_back_as_a_plain_int(self, built):
        """``prep_pdb`` sums a boolean chain mask, so prep's own count is a numpy integer."""
        result = built(_model(np.int64(203)), 203, "PDL1_l203_s1")
        assert result == 203
        assert type(result) is int

    def test_disagreement_is_refused(self, built):
        with pytest.raises(ValueError) as caught:
            built(_model(203), 180, "PDL1_l180_s1")
        message = str(caught.value)
        assert "PDL1_l180_s1" in message
        assert "180" in message and "203" in message

    def test_the_refusal_names_both_sides_of_the_drift(self, built):
        """Whoever hits this needs to know which two things stopped agreeing."""
        with pytest.raises(ValueError, match="resolve_binder_len"):
            built(_model(90), 26, "pep_l26_s7")


class _Mapping:
    """Stands in for the resizing arithmetic, which test_variable_region_mapping.py pins."""

    def __init__(self, new_binder_len=69):
        self.new_binder_len = new_binder_len
        self.kwargs = None
        self.args = None

    def __call__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        return {"new_binder_len": self.new_binder_len}


def _prep_globals(mapping):
    """``resolve_binder_len``'s module globals, reduced to one two-chain input.

    Chain B is a 115-residue target and chain A a 64-residue binder with 20 residues
    fixed: the shape that named a trajectory ``_l64_`` while prep built 69 from it.
    """
    chains = np.array(["B"] * 115 + ["A"] * 64)
    return {
        "np": np,
        "prep_pdb": lambda *a, **kw: {"idx": {"chain": chains}},
        "prep_pos": lambda *a, **kw: {"pos": np.arange(115, 135), "length": np.array([20])},
        "calculate_variable_region_mapping": mapping,
    }


class TestResolveBinderLenSeesRegionLengths:
    """The name and prep have to agree about every setting that resizes the binder.

    ``region_lengths`` never reached this function, so it returned the input chain's
    length, the trajectory was named for that, and prep then built the length
    ``region_lengths`` asked for -- which the generator refuses.
    """

    @staticmethod
    def _resolve(mapping):
        return _extract(PREP, None, "resolve_binder_len", _prep_globals(mapping))

    def test_region_lengths_alone_still_resizes(self):
        mapping = _Mapping(69)
        got = self._resolve(mapping)("in.pdb", "B", "A", binder_fixed_pos="A1-20",
                                     region_lengths=[19, 30])
        assert got == 69, "64 is the input chain, not the binder prep builds"
        assert mapping.kwargs["region_lengths"] == [19, 30]

    def test_the_length_of_each_range_reaches_the_mapping(self):
        """Ranges that touch are separate segments only if the mapping hears where each ends."""
        mapping = _Mapping(69)
        self._resolve(mapping)("in.pdb", "B", "A", binder_fixed_pos="A1-20",
                               region_lengths=[19, 30])
        assert list(mapping.args[1]["length"]) == [20]

    def test_no_resize_setting_is_the_input_chain(self):
        mapping = _Mapping(69)
        assert self._resolve(mapping)("in.pdb", "B", "A", binder_fixed_pos="A1-20") == 64
        assert mapping.kwargs is None, "nothing asked for a resize"


class TestDerivedBinderLength:
    """What the design loop forwards to prep's length call."""

    @staticmethod
    def _forwarded(*args):
        calls = []

        def resolve_binder_len(*_, **kwargs):
            calls.append(kwargs)
            return 69

        fn = _extract(DESIGNER, "BinderDesigner", "_derived_binder_length", {
            "resolve_binder_len": resolve_binder_len,
            "binder_fixed_pos_spec": lambda positions, chain: positions,
        })
        fn(_designer(starting_pdb="in.pdb", chains="B", binder_chain="A",
                     positions="1-20"), *args)
        return calls[0]

    def test_region_lengths_are_forwarded(self):
        assert self._forwarded([19, 30])["region_lengths"] == [19, 30]
