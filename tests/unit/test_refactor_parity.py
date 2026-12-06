"""Numerical-parity tests: original ``functions/`` vs refactored ``src/``.

Goal: confirm the large monolithic->class-based refactor did not change any
numbers. Each test runs the SAME input through both the original implementation
and the refactored one and asserts the outputs are identical (or, for a few
cases, equal to a hand-computed value as an extra anchor).

Why the modules are loaded by file path (see ``_load``):
both ``functions/__init__.py`` and ``src/__init__.py`` eagerly import heavy,
GPU/PyRosetta-only dependencies (jax, colabdesign, pyrosetta, matplotlib) that
cannot be installed in a CPU CI box. We therefore exec the individual leaf
modules straight from disk, bypassing the package ``__init__`` chains, and stub
``jax`` (only referenced inside an unused ``check_jax_gpu`` helper).
"""

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]  # .../PartialCraft


# --------------------------------------------------------------------------- #
# module loading (bypass heavy package __init__ chains)
# --------------------------------------------------------------------------- #
def _load(modname, relpath, package=None):
    path = ROOT / relpath
    spec = importlib.util.spec_from_file_location(modname, str(path))
    mod = importlib.util.module_from_spec(spec)
    if package:
        mod.__package__ = package
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


# ``functions.generic_utils`` does ``import jax`` at top level (used only by an
# unused GPU helper). Stub it so the import succeeds on CPU.
sys.modules.setdefault("jax", types.ModuleType("jax"))

# Stub parent packages so the one relative import in src/scoring/filters.py
# (``from ..utils.dataframe_manager import DataFrameManager``) resolves without
# executing the real src/__init__.py (which imports pyrosetta etc.).
for _pkg in ("src", "src.utils", "src.scoring"):
    _m = types.ModuleType(_pkg)
    _m.__path__ = [str(ROOT / _pkg.replace(".", "/"))]
    sys.modules[_pkg] = _m

# Original (functions/)
gu = _load("_orig_generic_utils", "functions/generic_utils.py")
bpu = _load("_orig_biopython_utils", "functions/biopython_utils.py")

# Refactored (src/)
dfm_mod = _load("src.utils.dataframe_manager", "src/utils/dataframe_manager.py",
                package="src.utils")
DataFrameManager = dfm_mod.DataFrameManager
fe_mod = _load("src.scoring.filters", "src/scoring/filters.py", package="src.scoring")
FilterEngine = fe_mod.FilterEngine
sa_mod = _load("_ref_structure_analyzer", "src/analysis/structure_analyzer.py")
StructureAnalyzer = sa_mod.StructureAnalyzer
seqa_mod = _load("_ref_sequence_analyzer", "src/analysis/sequence_analyzer.py")
SequenceAnalyzer = seqa_mod.SequenceAnalyzer
# Loaded as a member of src.utils, like dataframe_manager above: file_manager imports
# _replacement_mode from it relatively, and a relative import needs a parent package.
fm_mod = _load("src.utils.file_manager", "src/utils/file_manager.py",
               package="src.utils")
FileManager = fm_mod.FileManager
val_mod = _load("_ref_validators", "src/utils/validators.py")
SystemValidator = val_mod.SystemValidator

# Drop the parent stubs now the path-loads above are done. They exist only to resolve the
# relative imports inside those files; left in sys.modules they shadow the real packages
# for the rest of the session, and the next suite to do `from src.design.binder_designer
# import ...` fails with "cannot import name 'FilterEngine' from 'src.scoring' (unknown
# location)". Which suites that broke depended purely on collection order, so it stayed
# hidden while the affected ones were skipping for want of PyRosetta. Everything this
# file uses is already bound above.
for _pkg in ("src", "src.utils", "src.scoring"):
    sys.modules.pop(_pkg, None)


def _filter_engine(filters_dict, failure_csv="unused.csv"):
    """Build a FilterEngine with a minimal filter_settings stand-in."""
    return FilterEngine(SimpleNamespace(filters=filters_dict), failure_csv)


# --------------------------------------------------------------------------- #
# PDB fixture helpers
# --------------------------------------------------------------------------- #
_ATOM_FMT = (
    "ATOM  {serial:>5d} {name:^4s}{alt:1s}{resname:>3s} {chain:1s}{resseq:>4d}"
    "{icode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}"
    "          {element:>2s}\n"
)


def _backbone(ca, element_b=50.0):
    """Return N, CA, C, O atoms (name, coord, element, bfactor) around a CA."""
    ca = np.asarray(ca, dtype=float)
    return [
        ("N", (*ca, -1.2, 0.5, 0.0), "N", element_b),
        ("CA", ca, "C", element_b),
        ("C", (*ca, 1.2, 0.5, 0.0), "C", element_b),
        ("O", (*ca, 1.7, 1.3, 0.0), "O", element_b),
    ]


def _write_pdb(path, residues):
    """residues: list of (chain, resseq, resname, [(atomname, coord, element, bfac)])."""
    serial = 1
    lines = []
    for chain, resseq, resname, atoms in residues:
        for name, coord, element, bfac in atoms:
            lines.append(_ATOM_FMT.format(
                serial=serial, name=name, alt=" ", resname=resname, chain=chain,
                resseq=resseq, icode=" ", x=coord[0], y=coord[1], z=coord[2],
                occ=1.0, bfac=bfac, element=element,
            ))
            serial += 1
        lines.append("TER\n")
    lines.append("END\n")
    Path(path).write_text("".join(lines))
    return str(path)


@pytest.fixture
def complex_pdb(tmp_path):
    """Two-chain complex: target chain A, binder chain B sitting ~2A above it.

    Geometry is chosen so several binder residues contact the target (non-empty
    hotspot set) and some inter-chain atom pairs clash (<2.4A)."""
    residues = []
    # target chain A: 3 residues along x, all ALA
    for i, x in enumerate([0.0, 3.8, 7.6], start=1):
        residues.append(("A", i, "ALA", _backbone((x, 0.0, 0.0), element_b=40.0)))
    # binder chain B: 3 residues directly above A (z+2.0); distinct AAs
    for i, (x, resn) in enumerate(
        zip([0.0, 3.8, 7.6], ["ALA", "TRP", "GLY"], strict=False), start=1
    ):
        residues.append(("B", i, resn, _backbone((x, 0.0, 2.0), element_b=80.0)))
    return _write_pdb(tmp_path / "complex.pdb", residues)


@pytest.fixture
def single_chain_pdb(tmp_path):
    """Single chain A, 5 residues, well separated (used for RMSD)."""
    residues = []
    for i, x in enumerate([0.0, 3.8, 7.6, 11.4, 15.2], start=1):
        residues.append(("A", i, "ALA", _backbone((x, 0.0, 0.0))))
    return _write_pdb(tmp_path / "single.pdb", residues)


@pytest.fixture
def perturbed_chain_pdb(tmp_path):
    """Same as single_chain_pdb but each CA jittered (fixed seed) so that, after
    optimal superposition, RMSD is strictly > 0 (a pure translation gives 0)."""
    rng = np.random.default_rng(1234)
    residues = []
    for i, x in enumerate([0.0, 3.8, 7.6, 11.4, 15.2], start=1):
        jitter = rng.normal(0, 0.4, size=3)
        residues.append(("A", i, "ALA", _backbone(np.array([x, 0.0, 0.0]) + jitter)))
    return _write_pdb(tmp_path / "perturbed.pdb", residues)


# =========================================================================== #
# A. generic_utils  vs  DataFrameManager / FilterEngine
# =========================================================================== #
#: Trajectory columns that ``src`` records and ``functions`` does not. ``functions`` backs the
#: original ``bindcraft.py`` entry point and ``src`` backs ``bindcraft_refactored.py``; each of
#: these arrived with a feature that only the refactored path carries.
SRC_ONLY_TRAJECTORY_LABELS = [
    "iptm_score",
    "ipsae_score",
    "actifptm_score",
    "Target_AntiHotspot",
    "n_AntiHotspotInterfaceResidues",
    "AntiHotspotInterfaceFraction",
    "clash_rep",
    "tgt_excl",
    "tgt_anch",
    "pLDDT_tier",
]

#: Design and final columns that ``src`` records and ``functions`` does not. ``actifpTM`` is
#: produced per model by ``PredictionEngine.predict_binder_complex`` and was being discarded
#: instead of written to the table; the refactored path now keeps it. The original path is
#: deliberately left alone, so its CSV columns do not shift under anyone parsing them by
#: position. The divergence is intended and permanent, not drift.
SRC_ONLY_DESIGN_LABELS = [
    "Average_actifpTM",
    "1_actifpTM",
    "2_actifpTM",
    "3_actifpTM",
    "4_actifpTM",
    "5_actifpTM",
]


class TestDataframeLabels:
    def test_src_design_labels_extend_functions(self):
        """src adds the actifpTM columns, in order, and drops none.

        Not an equality check any more. ``functions`` backs the original
        ``bindcraft.py`` and ``src`` backs ``bindcraft_refactored.py``, and the
        refactored path deliberately records actifpTM where the original discards it.
        What still has to hold is that src is a strict, order-preserving superset: it
        must never drop or reorder a column the original writes, because that would be
        drift rather than an addition.
        """
        _, orig_design, orig_final = gu.generate_dataframe_labels()
        _, ref_design, ref_final = DataFrameManager.generate_dataframe_labels()

        for name, orig, ref in (("design", orig_design, ref_design),
                                ("final", orig_final, ref_final)):
            assert [c for c in ref if c not in SRC_ONLY_DESIGN_LABELS] == orig, (
                f"src/ dropped or reordered a {name} label that functions/ still writes"
            )
            assert [c for c in ref if c in SRC_ONLY_DESIGN_LABELS] == SRC_ONLY_DESIGN_LABELS, (
                f"the src-only {name} labels changed; update SRC_ONLY_DESIGN_LABELS"
            )

    def test_src_trajectory_labels_extend_functions(self):
        """src adds the monitoring columns listed above, in order, and drops none."""
        orig_traj = gu.generate_dataframe_labels()[0]
        ref_traj = DataFrameManager.generate_dataframe_labels()[0]
        assert [c for c in ref_traj if c not in SRC_ONLY_TRAJECTORY_LABELS] == orig_traj, (
            "src/ dropped or reordered a trajectory label that functions/ still writes"
        )
        assert [c for c in ref_traj if c in SRC_ONLY_TRAJECTORY_LABELS] == (
            SRC_ONLY_TRAJECTORY_LABELS
        ), "the src-only trajectory labels changed; update SRC_ONLY_TRAJECTORY_LABELS"

    def test_labels_structurally_sane(self):
        _traj, design, final = DataFrameManager.generate_dataframe_labels()
        assert final[0] == "Rank"
        assert final[1:] == design
        # every core metric expands to Average_ + 1.._5
        assert "Average_pLDDT" in design and "5_Binder_RMSD" in design


class TestCalculateAverages:
    CASES = [
        # (statistics, handle_aa)
        ({1: {"pLDDT": 0.8, "pTM": 0.7}, 2: {"pLDDT": 0.9, "pTM": 0.8},
          3: {"pLDDT": 0.85, "pTM": 0.75}}, False),
        # A case with a None is deliberately absent: see
        # test_a_missing_measurement_diverges_from_upstream_on_purpose.
        ({1: {"x": 1}}, False),
        ({2: {"x": 2}, 4: {"x": 6}}, False),  # non-contiguous model numbers
        ({1: {"pLDDT": 0.8, "InterfaceAAs": {"A": 2, "C": 1, "D": 3}},
          2: {"pLDDT": 0.9, "InterfaceAAs": {"A": 3, "C": 2, "D": 2}}}, True),
    ]

    @pytest.mark.parametrize("stats,handle_aa", CASES)
    def test_parity(self, stats, handle_aa):
        assert gu.calculate_averages(stats, handle_aa) == \
            DataFrameManager.calculate_averages(stats, handle_aa)

    def test_anchor_values(self):
        stats = {1: {"pLDDT": 0.8}, 2: {"pLDDT": 0.9}, 3: {"pLDDT": 0.85}}
        out = DataFrameManager.calculate_averages(stats)
        assert out["pLDDT"] == 0.85  # (0.8+0.9+0.85)/3 rounded to 2dp

    def test_a_missing_measurement_diverges_from_upstream_on_purpose(self):
        """The one place this function is not upstream's, and why.

        Upstream coerces ``None`` to 0 and divides by every model, so a model whose
        measurement failed contributes a perfect score and drags the average towards
        it: ``(0 + 0.8) / 2 = 0.4``. Every metric filtered on this is "lower is
        better", so that reads as a better design than the one actually measured.
        ``calculate_unaligned_rmsd`` is allowed to fail and fall back to ``None``,
        and ``check_filters`` reads ``None`` as "no opinion", so nothing downstream
        caught it either: a design whose only measured Binder_RMSD was 5.0 A was
        averaged to 2.5 and passed the 3.5 A filter.

        Here the model is left out of both the sum and the count, so the average is
        of what was measured.
        """
        stats = {1: {"pTM": None}, 2: {"pTM": 0.8}}
        assert gu.calculate_averages(stats, False)["pTM"] == 0.4   # upstream
        assert DataFrameManager.calculate_averages(stats)["pTM"] == 0.8

    def test_a_statistic_no_model_reported_is_none(self):
        out = DataFrameManager.calculate_averages({1: {"pTM": None}, 2: {"pTM": None}})
        assert out["pTM"] is None, "0.0 would be a perfect score for a metric nobody measured"


class TestCheckFilters:
    LABELS = ["Design", "Protocol", "Length", "Seed", "Helicity",
              "Target_Hotspot", "Sequence", "InterfaceResidues",
              "MPNN_score", "MPNN_seq_recovery"]

    def _row(self, mpnn_score, recovery):
        return ["d1", "p", 50, 123, 0.0, "", "ACDEF", "", mpnn_score, recovery]

    CASES = [
        # (data, filters)
        (["d1", "p", 50, 123, 0.0, "", "ACDEF", "", 0.85, 95.0],
         {"MPNN_score": {"threshold": 0.5, "higher": True},
          "MPNN_seq_recovery": {"threshold": 90.0, "higher": True}}),
        (["d1", "p", 50, 123, 0.0, "", "ACDEF", "", 0.3, 85.0],
         {"MPNN_score": {"threshold": 0.5, "higher": True},
          "MPNN_seq_recovery": {"threshold": 90.0, "higher": True}}),
        (["d1", "p", 50, 123, 0.0, "", "ACDEF", "", 0.3, 85.0],
         {"MPNN_score": {"threshold": None, "higher": True},
          "MPNN_seq_recovery": {"threshold": 90.0, "higher": True}}),
        (["d1", "p", 50, 123, 0.0, "", "ACDEF", "", 0.85, 5.0],
         {"MPNN_seq_recovery": {"threshold": 10.0, "higher": False}}),
        # A filter whose value is missing is NOT a parity case any more; see
        # test_a_missing_value_fails_here_and_is_skipped_upstream below.
    ]

    @pytest.mark.parametrize("data,filters", CASES)
    def test_parity_standard(self, data, filters):
        orig = gu.check_filters(data, self.LABELS, filters)
        ref = _filter_engine(filters).check_filters(data, self.LABELS)
        assert orig == ref

    def test_a_missing_value_fails_here_and_is_skipped_upstream(self):
        """Recorded, intentional divergence from upstream.

        Upstream skips a threshold whose value is None, so a metric that failed to
        compute for every model passes every filter it has: the design is accepted and
        delivered on a check that never ran. Since `calculate_averages` stopped coercing
        None to 0 (TestCalculateAverages above), that became the common case rather than
        a corner, so the refactored engine fails such a threshold instead.

        `validate_filter_labels` rejects a key naming no column at all before the design
        loop starts, so in a real run this is a metric that failed, not a typo.
        """
        filters = {"Nonexistent_Metric": {"threshold": 1.0, "higher": True}}
        data = ["d1", "p", 50, 123, 0.0, "", "ACDEF", "", 0.85, 95.0]

        assert gu.check_filters(data, self.LABELS, filters) is True
        assert _filter_engine(filters).check_filters(data, self.LABELS) == [
            "Nonexistent_Metric"
        ]

    def test_parity_interface_aa(self):
        labels = [*self.LABELS, "Average_InterfaceAAs"]
        data = [*self._row(0.85, 95.0), {"A": 1, "W": 5, "C": 0}]
        filters = {"Average_InterfaceAAs": {
            "A": {"threshold": 2, "higher": True},    # 1 < 2 -> fail
            "W": {"threshold": 10, "higher": False},  # 5 < 10 -> pass
            "C": {"threshold": 1, "higher": True},    # 0 < 1 -> fail
        }}
        orig = gu.check_filters(data, labels, filters)
        ref = _filter_engine(filters).check_filters(data, labels)
        assert orig == ref
        assert sorted(ref) == ["Average_InterfaceAAs_A", "Average_InterfaceAAs_C"]


class TestCsvRoundTrip:
    def test_create_and_insert_identical(self, tmp_path):
        cols = ["a", "b", "c"]
        f_orig = tmp_path / "orig.csv"
        f_ref = tmp_path / "ref.csv"

        gu.create_dataframe(str(f_orig), cols)
        DataFrameManager.create_dataframe(str(f_ref), cols)
        gu.insert_data(str(f_orig), [1, 2, 3])
        DataFrameManager.insert_data(str(f_ref), [1, 2, 3])
        gu.insert_data(str(f_orig), [4, 5, 6])
        DataFrameManager.insert_data(str(f_ref), [4, 5, 6])

        assert f_orig.read_text() == f_ref.read_text()
        df = pd.read_csv(f_orig)
        assert list(df.columns) == cols and len(df) == 2

    def test_create_does_not_overwrite(self, tmp_path):
        f = tmp_path / "x.csv"
        pd.DataFrame({"a": [1, 2]}).to_csv(f, index=False)
        DataFrameManager.create_dataframe(str(f), ["a"])
        assert len(pd.read_csv(f)) == 2


class TestFilterPassCsvAndFailures:
    FILTERS_JSON = {
        "Average_pLDDT": {"threshold": 0.8, "higher": True},
        "1_i_pTM": {"threshold": 0.5, "higher": True},
        "Average_InterfaceAAs": {"A": {"threshold": 1, "higher": True}},
        "ShapeComplementarity": {"threshold": 0.5, "higher": True},
    }

    def _filters_file(self, tmp_path):
        p = tmp_path / "filters.json"
        p.write_text(json.dumps(self.FILTERS_JSON))
        return str(p)

    def test_generate_filter_pass_csv_identical(self, tmp_path):
        fj = self._filters_file(tmp_path)
        f_orig = tmp_path / "orig_fail.csv"
        f_ref = tmp_path / "ref_fail.csv"
        gu.generate_filter_pass_csv(str(f_orig), fj)
        DataFrameManager.generate_filter_pass_csv(str(f_ref), fj)
        assert f_orig.read_text() == f_ref.read_text()

    def test_update_failures_single_and_dict_identical(self, tmp_path):
        fj = self._filters_file(tmp_path)
        f_orig = tmp_path / "orig_fail.csv"
        f_ref = tmp_path / "ref_fail.csv"
        gu.generate_filter_pass_csv(str(f_orig), fj)
        DataFrameManager.generate_filter_pass_csv(str(f_ref), fj)

        # single column (trajectory style)
        gu.update_failures(str(f_orig), "Trajectory_Clashes")
        DataFrameManager.update_failures(str(f_ref), "Trajectory_Clashes")
        # dict (prediction style) with a model prefix to be stripped
        gu.update_failures(str(f_orig), {"1_ShapeComplementarity": 2, "Average_pLDDT": 3})
        DataFrameManager.update_failures(str(f_ref), {"1_ShapeComplementarity": 2,
                                                      "Average_pLDDT": 3})
        assert pd.read_csv(f_orig).equals(pd.read_csv(f_ref))


# =========================================================================== #
# B. biopython_utils  vs  StructureAnalyzer / SequenceAnalyzer
# =========================================================================== #
class TestClashScore:
    @pytest.mark.parametrize("only_ca", [False, True])
    def test_parity(self, complex_pdb, only_ca):
        orig = bpu.calculate_clash_score(complex_pdb, only_ca=only_ca)
        ref = StructureAnalyzer.calculate_clash_score(complex_pdb, only_ca=only_ca)
        assert orig == ref

    def test_nonzero_branch_exercised(self, complex_pdb):
        # geometry guarantees at least one inter-chain sidechain clash
        assert bpu.calculate_clash_score(complex_pdb, only_ca=False) > 0

    def test_no_clash_when_far_apart(self, single_chain_pdb):
        assert bpu.calculate_clash_score(single_chain_pdb, only_ca=False) == 0
        assert StructureAnalyzer.calculate_clash_score(
            single_chain_pdb, only_ca=False) == 0


class TestHotspotResidues:
    def test_parity(self, complex_pdb):
        # original hardcodes target chain 'A'; refactor parameterizes it (default 'A')
        orig = bpu.hotspot_residues(complex_pdb, binder_chain="B")
        ref = StructureAnalyzer.get_hotspot_residues(
            complex_pdb, target_chain="A", binder_chain="B")
        assert orig == ref

    def test_anchor_mapping(self, complex_pdb):
        # all three binder residues contact the target; resnames -> 1-letter
        out = StructureAnalyzer.get_hotspot_residues(
            complex_pdb, target_chain="A", binder_chain="B")
        assert out == {1: "A", 2: "W", 3: "G"}


class TestTargetRmsd:
    def test_identity_is_zero(self, single_chain_pdb):
        orig = bpu.target_pdb_rmsd(single_chain_pdb, single_chain_pdb, "A")
        ref = StructureAnalyzer.target_pdb_rmsd(single_chain_pdb, single_chain_pdb, "A")
        assert orig == ref == 0.0

    def test_parity_nonzero(self, single_chain_pdb, perturbed_chain_pdb):
        orig = bpu.target_pdb_rmsd(single_chain_pdb, perturbed_chain_pdb, "A")
        ref = StructureAnalyzer.target_pdb_rmsd(
            single_chain_pdb, perturbed_chain_pdb, "A")
        assert orig == ref
        assert ref > 0.0  # superposition removes rigid motion; jitter remains


class TestValidateDesignSequence:
    """Original reads advanced_settings as a dict; refactor as an attribute object.
    Both compute the same extinction/MW formula, so notes must match exactly."""

    @pytest.mark.parametrize("seq,clashes,omit", [
        ("ACDEFGHIKLMNPQRSTVWY", 0, None),       # has W -> high absorption, no notes
        ("ACDEFGHIKLMNPQRSTVWY", 3, "C,W"),      # clashes + restricted AAs present
        ("AAAAAAAAAAAAAAAAAAAA", 0, None),       # no aromatic -> low absorption note
        ("ACDEFGHIKLMNPQRSTVY", 0, "M"),         # restricted AA absent
    ])
    def test_parity(self, seq, clashes, omit):
        orig = bpu.validate_design_sequence(seq, clashes, {"omit_AAs": omit})
        ref = SequenceAnalyzer.validate_design_sequence(
            seq, clashes, SimpleNamespace(omit_AAs=omit))
        assert orig == ref


class TestSsPercentageHelper:
    """The free function calculate_percentages vs the refactored static method."""
    @pytest.mark.parametrize("total,helix,sheet", [
        (10, 4, 3), (0, 0, 0), (5, 5, 0), (7, 0, 7), (9, 2, 2),
    ])
    def test_parity(self, total, helix, sheet):
        assert bpu.calculate_percentages(total, helix, sheet) == \
            StructureAnalyzer._calculate_percentages(total, helix, sheet)


# =========================================================================== #
# C. partial-hallucination chain-prefix transform (pure logic)
# =========================================================================== #
def _extract_binder_fixed_pos_spec():
    """The real ``binder_fixed_pos_spec`` from
    src/custom_design/colabdesign/af/prep.py, compiled on its own.

    prep.py imports colabdesign and JAX; this one function needs neither. A hand-copy
    used to stand in for it here, kept honest by a guard asserting its exact source
    expression -- running the real code needs neither.
    """
    tree = ast.parse((ROOT / "src/custom_design/colabdesign/af/prep.py").read_text())
    func = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "binder_fixed_pos_spec")
    namespace = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"),
         namespace)
    return namespace["binder_fixed_pos_spec"]


_prefix_binder_positions = _extract_binder_fixed_pos_spec()


class TestChainPrefixTransform:
    @pytest.mark.parametrize("positions,chain,expected", [
        ("27-88", "A", "A27-88"),
        ("27-88,100-110", "A", "A27-88,A100-110"),
        ("A27-88", "A", "A27-88"),
        (" 27-88 , 100-110 ", "A", "A27-88,A100-110"),
        ("27-88,", "A", "A27-88"),
        (None, "A", None),
        ("", "A", None),
        ("B1-28,B54-75", "B", "B1-28,B54-75"),
        ("C1-20,A5-9", "A,C", "C1-20,A5-9"),
    ])
    def test_cases(self, positions, chain, expected):
        assert _prefix_binder_positions(positions, chain) == expected

    @pytest.mark.parametrize("positions,chain", [
        ("A5-10", "B"),          # the target's chain
        ("X1-5", "A"),           # a chain the complex does not have
        ("1-45,50-100", "A,C"),  # no prefix, and no single chain to assume
        ("1-5", ""),             # binder_chain never set
    ])
    def test_a_range_naming_no_binder_chain_is_refused(self, positions, chain):
        """These used to pass straight through.

        A prefix was left alone whatever it named, so a target range resolved to the
        target's rows -- and since the naming path and prep both resolved it that way,
        the built length matched the name and the length guard saw nothing. The motif
        was then built out of target residues with nothing logged. A multi-chain
        binder_chain was interpolated whole, turning "1-45" into "A,C1-45", which
        prep_pos reads as all of chain A plus C1-45.
        """
        with pytest.raises(ValueError):
            _prefix_binder_positions(positions, chain)

    def test_the_generator_calls_the_shared_helper(self):
        """Spelling it inline again would let the two callers drift apart."""
        src = (ROOT / "src/design/trajectory_generator.py").read_text().replace("'", '"')
        assert "binder_fixed_pos=binder_fixed_pos_spec(positions, binder_chain)" in src

    def test_binder_redesign_no_longer_builds_a_position_string(self):
        """binder_redesign used to prefix and pass `positions`, and hold nothing.

        Its model is built with protocol="binder", which dispatches to _prep_binder:
        that has no `pos` parameter, so the string vanished into **kwargs, and it never
        sets opt["fix_pos"]. BinderDesigner._motif_positions then had nothing to withhold
        from ProteinMPNN, so every named position was redesigned by both stages while
        appearing to be held. The call site now refuses `positions` instead.
        """
        src = (ROOT / "src/design/trajectory_generator.py").read_text().replace("'", '"')
        assert 'for r in trajectory_settings.positions.split(",")' not in src
        assert "cannot hold `positions` fixed" in src


# =========================================================================== #
# H. generic_utils  vs  FileManager
# =========================================================================== #
class TestSaveFasta:
    def test_parity(self, tmp_path):
        """Both write the same bytes for the same design."""
        orig_dir = tmp_path / "orig"
        ref_dir = tmp_path / "ref"
        orig_dir.mkdir()
        ref_dir.mkdir()

        gu.save_fasta("d1_l60_s7", "MKTAYIAK", {"MPNN/Sequences": str(orig_dir)})
        FileManager.save_fasta("d1_l60_s7", "MKTAYIAK", str(ref_dir))

        written = (orig_dir / "d1_l60_s7.fasta").read_bytes()
        assert written == (ref_dir / "d1_l60_s7.fasta").read_bytes()
        assert written == b">d1_l60_s7\nMKTAYIAK\n"


class TestCleanPdb:
    #: One line of each kind clean_pdb keeps, and three it drops.
    LINES = [
        "ATOM      1  N   ALA A   1      0.000   0.000   0.000  1.00 50.00           N\n",
        "REMARK   this is dropped\n",
        "HETATM    2  O   HOH A   2      1.000   1.000   1.000  1.00 50.00           O\n",
        "SCORE: dropped too\n",
        "TER\n",
        "label_dropped\n",
        "END\n",
    ]

    def test_parity(self, tmp_path):
        orig = tmp_path / "orig.pdb"
        ref = tmp_path / "ref.pdb"
        for path in (orig, ref):
            path.write_text("".join(self.LINES))

        gu.clean_pdb(str(orig))
        FileManager.clean_pdb(str(ref))

        assert orig.read_text() == ref.read_text()

    def test_anchor_keeps_only_the_structural_records(self, tmp_path):
        path = tmp_path / "a.pdb"
        path.write_text("".join(self.LINES))
        FileManager.clean_pdb(str(path))
        kept = path.read_text().splitlines()
        assert [line.split()[0] for line in kept] == ["ATOM", "HETATM", "TER", "END"]


class TestZipAndEmptyFolder:
    def _folder(self, root, name):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "a.html").write_text("<p>a</p>")
        (folder / "b.html").write_text("<p>b</p>")
        (folder / "keep.png").write_bytes(b"\x89PNG")
        return folder

    def test_parity(self, tmp_path):
        """Same names archived, same files left behind."""
        import zipfile as zf

        orig = self._folder(tmp_path / "o", "Animation")
        ref = self._folder(tmp_path / "r", "Animation")

        gu.zip_and_empty_folder(str(orig), ".html")
        FileManager.zip_and_empty_folder(str(ref), ".html")

        with zf.ZipFile(orig.parent / "Animation.zip") as z:
            orig_names = sorted(z.namelist())
        with zf.ZipFile(ref.parent / "Animation.zip") as z:
            ref_names = sorted(z.namelist())

        assert orig_names == ref_names == ["a.html", "b.html"]
        assert sorted(p.name for p in orig.iterdir()) == \
            sorted(p.name for p in ref.iterdir()) == ["keep.png"]


# =========================================================================== #
# I. generic_utils  vs  SystemValidator
# =========================================================================== #
class TestLoadHelicity:
    @pytest.mark.parametrize("random_helicity,weights_helicity", [
        (False, 0),
        (False, -0.5),
        (False, 1.0),
    ])
    def test_parity(self, random_helicity, weights_helicity):
        """The two deterministic branches agree. The random branch draws from
        ``np.random.uniform`` and is not compared value for value."""
        as_dict = {"random_helicity": random_helicity,
                   "weights_helicity": weights_helicity}
        as_obj = SimpleNamespace(**as_dict)
        assert gu.load_helicity(as_dict) == SystemValidator.load_helicity(as_obj)

    def test_random_branch_stays_in_range(self):
        as_obj = SimpleNamespace(random_helicity=True, weights_helicity=0)
        for _ in range(50):
            assert -3 <= SystemValidator.load_helicity(as_obj) <= 1


# =========================================================================== #
# J. which shared functions are parity-tested, and which are deliberately not
# =========================================================================== #
#: Functions defined under both ``functions/`` and ``src/`` that this suite does not
#: compare, each with the reason. A name leaves this dict only by gaining a parity test.
NOT_COMPARED = {
    # Deliberate behaviour change, so parity would be the wrong assertion.
    "check_n_trajectories":
        "src counts the union of Relaxed, Clashing and LowConfidence; functions counts "
        "Relaxed alone, which let a run whose trajectories were all rejected never reach "
        "max_trajectories",
    # Need a GPU, a model, or a licensed dependency the hosted runner does not have.
    "add_helix_loss": "registers a jax callback on a ColabDesign model",
    "add_i_ptm_loss": "registers a jax callback on a ColabDesign model",
    "add_rg_loss": "registers a jax callback on a ColabDesign model",
    "add_termini_distance_loss": "registers a jax callback on a ColabDesign model",
    "binder_helicity": "closure inside a jax loss registration",
    "loss_fn": "closure inside a jax loss registration",
    "loss_iptm": "closure inside a jax loss registration",
    "calc_ss_percentage": "runs the DSSP binary",
    "score_interface": "PyRosetta",
    "predict_binder_alone": "runs AlphaFold2",
    "predict_binder_complex": "runs AlphaFold2",
    # Orchestration over the output tree and the CSVs rather than a computation.
    "check_accepted_designs": "moves files and rewrites three CSVs",
    "perform_advanced_settings_check": "mutates a settings dict in place",
    "strip_model_prefix": "closure inside DataFrameManager.calculate_averages",
}


def _defined_functions(path):
    """Names of every function defined in one file, nested ones included."""
    import ast
    tree = ast.parse(Path(path).read_text())
    return {n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def test_every_shared_function_is_compared_or_excused():
    """A function that exists in both implementations is either parity-tested here or
    listed in NOT_COMPARED with a reason.

    Without this, a function added to both `functions/` and `src/` can diverge silently:
    the two entry points then produce different numbers from the same input and nothing
    reports it.
    """
    original = set()
    for path in sorted((ROOT / "functions").glob("*.py")):
        original |= _defined_functions(path)

    refactored = set()
    for path in sorted((ROOT / "src").rglob("*.py")):
        if "custom_design" in str(path):
            continue
        refactored |= _defined_functions(path)

    suite = Path(__file__).read_text()
    body = suite.split("NOT_COMPARED = {")[0]

    unaccounted = sorted(
        name for name in (original & refactored)
        if name not in NOT_COMPARED and name not in body
    )
    assert unaccounted == [], (
        "these functions exist in both functions/ and src/ with no parity test: "
        + ", ".join(unaccounted)
        + ". Add one, or add the name to NOT_COMPARED with the reason."
    )


def test_not_compared_names_still_exist():
    """An excused name that no longer exists in both trees is a stale exclusion."""
    original = set()
    for path in sorted((ROOT / "functions").glob("*.py")):
        original |= _defined_functions(path)
    refactored = set()
    for path in sorted((ROOT / "src").rglob("*.py")):
        if "custom_design" in str(path):
            continue
        refactored |= _defined_functions(path)

    stale = sorted(name for name in NOT_COMPARED if name not in (original & refactored))
    assert stale == [], f"NOT_COMPARED lists names not shared by both trees: {stale}"



if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
