"""ProteinMPNN addresses a trajectory PDB, so it needs the trajectory's chain letters.

Both binder prep paths set ``_lengths = [target_len, binder_len]`` and ColabDesign
labels the written complex from that list, so a trajectory always holds exactly two
chains: the whole target as 'A', however many chains it was read from, and the binder as
'B'. A design run on a target whose input chain is 'B' confirmed the swap -- the input
carried target B (115 residues) and binder A (64), and the trajectory came back as chain
A of 115 and chain B of 81.

``MPNNOptimizer`` was constructed with ``settings.target.chains`` instead, which
describes the input. Everything it builds from that value -- the ``chain`` string and
the ``fix_pos`` string -- is handed to ``prep_inputs`` against a trajectory file, so the
letters were being read in the wrong coordinate system:

* a target chain named 'B' collided with the binder's own trajectory label, and
  ``_design_chains`` refused the run after the GPU work was already paid for;
* any letter other than 'A' or 'B' would instead have asked ProteinMPNN for a chain
  the trajectory does not contain.

It therefore only worked when the input target chain happened to already be 'A', which
is why PDL1 ran and a target on chain 'B' did not. Checked by parsing the source and by
running the guard against stubs, because the real call sites need a GPU and PyRosetta.
"""

import ast
import os
import types

import pytest
from conftest import REPO_ROOT

DESIGNER = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")
OPTIMIZER = os.path.join(REPO_ROOT, "src", "design", "mpnn_optimizer.py")


def _tree(path):
    with open(path) as handle:
        return ast.parse(handle.read())


def _mpnn_optimizer_construction():
    """The ``MPNNOptimizer(...)`` call in binder_designer.py."""
    calls = [node for node in ast.walk(_tree(DESIGNER))
             if isinstance(node, ast.Call)
             and getattr(node.func, "id", "") == "MPNNOptimizer"]
    assert len(calls) == 1, "expected exactly one MPNNOptimizer construction"
    return calls[0]


def _extract_method(path, class_name, name, namespace=None):
    """Run one method against stubs; mpnn_optimizer.py imports colabdesign."""
    cls = next(node for node in _tree(path).body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    func = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = dict(namespace or {})
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"),
         namespace)
    return namespace[name]


class TestConstructionUsesTheTrajectoryNamespace:
    def test_the_input_chains_setting_is_not_passed(self):
        """`settings.target.chains` describes the input PDB, not a trajectory."""
        source = ast.dump(_mpnn_optimizer_construction())
        assert "chains" not in source or "TRAJECTORY_TARGET_CHAIN" in source, (
            "MPNNOptimizer builds chain and fix_pos strings for a trajectory PDB, so it "
            "must not be given the input's `chains` setting")

    def test_the_trajectory_target_chain_is_passed(self):
        args = _mpnn_optimizer_construction().args
        attrs = [getattr(a, "attr", None) for a in args]
        assert "TRAJECTORY_TARGET_CHAIN" in attrs, (
            "pass BinderDesigner.TRAJECTORY_TARGET_CHAIN, so the letter and the file it "
            "addresses are named together")

    def test_the_binder_chain_is_not_a_bare_literal(self):
        """The pairing is only legible if both letters come from the same place."""
        with open(DESIGNER) as handle:
            source = handle.read()
        assert 'binder_chain = "B"' not in source, (
            "use TRAJECTORY_BINDER_CHAIN: a bare 'B' here is what hid that this letter "
            "and `chains` are in different coordinate systems")


class TestDesignChains:
    @staticmethod
    def _design_chains(target_chains):
        fn = _extract_method(OPTIMIZER, "MPNNOptimizer", "_design_chains")
        return lambda binder: fn(types.SimpleNamespace(target_chains=target_chains),
                                 binder)

    def test_the_trajectory_pair_is_accepted(self):
        """'A' target plus 'B' binder is every trajectory, whatever the input said."""
        assert self._design_chains("A")("B") == "A,B"

    def test_a_collision_is_still_refused(self):
        """The guard stays useful; it was being fed the wrong namespace, not wrong."""
        with pytest.raises(ValueError, match="also a target chain"):
            self._design_chains("B")("B")

    def test_the_binder_is_named_last(self):
        """nudgempnn_bias.install and every ``[-length:]`` slice read it off the end."""
        assert self._design_chains("A,B")("C").endswith(",C")
