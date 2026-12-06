"""Unit tests for the target crop and its exclusion loss (``tgt_excl``).

``crop_target_context`` removes distal target residues from the AlphaFold2 input so a design
step is cheaper, and hands back their heavy-atom coordinates.
``add_target_exclusion_loss`` uses those coordinates as constants to keep the binder out of
the volume they occupy. See ``src/custom_design/colabdesign/af/prep.py`` and
``src/design/loss_functions.py``.

These tests are CPU-only and need no GPU or pipeline run. They verify that the crop:
  * leaves the structure untouched when neither crop argument is given;
  * drops target residues beyond the radius and keeps the ones inside it;
  * subsets every per-residue array consistently, and never drops a binder residue;
  * rejects a selection that names a binder residue, sets both arguments, or keeps nothing;

and that the loss:
  * is exactly zero with nothing excluded, and zero when the binder is well clear;
  * is non-zero when a binder atom is inside ``d0`` of an excluded atom, at the value the
    documented formula gives;
  * has a finite gradient through the binder positions, including at distance -> 0;
  * counts each binder/excluded pair once (no 0.5 symmetry factor).

The partial-craft container ships jax but not pytest, so this file runs both ways:

    JAX_PLATFORMS=cpu python tests/unit/test_target_crop_exclusion.py     # standalone
    JAX_PLATFORMS=cpu pytest tests/unit/test_target_crop_exclusion.py     # if pytest present

The engine modules are loaded directly by file path so that importing the package
(``src/__init__`` -> pyrosetta) is not required.
"""

import importlib.util
import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")

try:
    # colabdesign is a guard only: the modules _load pulls in reach the complete library
    # at import time, so a host without it fails here exactly as one without jax does.
    import colabdesign  # noqa: F401
    import jax
    import jax.numpy as jnp
except ModuleNotFoundError as exc:   # collected by pytest on a host missing either
    # Skip rather than let the ImportError out: at collection time an uncaught one
    # aborts the entire run, so every other suite reports nothing either.
    import pytest
    pytest.skip(f"{exc.name} is not installed", allow_module_level=True)
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]


def _load(relpath, name):
    path = REPO / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_lf = _load("src/design/loss_functions.py", "tgtcrop_loss_functions")
_prep = _load("src/custom_design/colabdesign/af/prep.py", "tgtcrop_prep")
add_target_exclusion_loss = _lf.add_target_exclusion_loss
crop_target_context = _prep.crop_target_context

ATOM37 = 37
CA = 1      # index of the C-alpha atom in AF2's atom37 layout
D0 = 3.5    # default heavy-atom contact threshold (Angstrom)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def _pdb(target_coords, binder_coords, target_chain="A", binder_chain="B"):
    """Build a prep_pdb-shaped dict with one heavy atom (CA) per residue."""
    coords = list(target_coords) + list(binder_coords)
    nT, nB = len(target_coords), len(binder_coords)
    N = nT + nB
    pos = np.zeros((N, ATOM37, 3), dtype=np.float32)
    mask = np.zeros((N, ATOM37), dtype=np.float32)
    for i, c in enumerate(coords):
        pos[i, CA] = c
        mask[i, CA] = 1.0
    return {
        "batch": {
            "aatype": np.arange(N, dtype=int) % 20,
            "all_atom_positions": pos,
            "all_atom_mask": mask,
        },
        "residue_index": np.arange(N, dtype=int),
        "idx": {
            "residue": np.concatenate([np.arange(1, nT + 1), np.arange(1, nB + 1)]),
            "chain": np.array([target_chain] * nT + [binder_chain] * nB),
        },
        "cb_feat": {"atoms": pos[:, CA].copy(), "mask": np.ones(N, dtype=np.float32)},
        "lengths": [nT, nB],
    }


REF_TARGET = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0)]


def _input_batch(target_xyz):
    """The input-frame target the frame mapper superimposes on."""
    pos = np.zeros((len(target_xyz), ATOM37, 3), dtype=np.float32)
    msk = np.zeros((len(target_xyz), ATOM37), dtype=np.float32)
    for i, c in enumerate(target_xyz):
        pos[i, CA] = c
        msk[i, CA] = 1.0
    return {"all_atom_positions": pos, "all_atom_mask": msk}


class _FakeAF:
    """Stand-in exposing exactly the attributes add_target_exclusion_loss touches."""

    def __init__(self, binder_len, excluded_xyz):
        self._binder_len = binder_len
        self._excluded_target_xyz = np.asarray(excluded_xyz, dtype=np.float32)
        self._inputs = {"batch": _input_batch(REF_TARGET)}
        self._target_len = len(REF_TARGET)
        self._callbacks = {"model": {"loss": []}}
        self.opt = {"weights": {}}


def _register(binder_len, excluded_xyz, weight=1.0, d0=D0):
    af = _FakeAF(binder_len, excluded_xyz)
    add_target_exclusion_loss(af, weight=weight, d0=d0)
    return af, af._callbacks["model"]["loss"][-1]


def _outputs(binder_coords, extra_rows=()):
    """Outputs: the reference target, any extra non-binder rows, then the binder."""
    coords = list(REF_TARGET) + list(extra_rows) + list(binder_coords)
    N = len(coords)
    pos = np.zeros((N, ATOM37, 3), dtype=np.float32)
    mask = np.zeros((N, ATOM37), dtype=np.float32)
    for i, c in enumerate(coords):
        pos[i, CA] = c
        mask[i, CA] = 1.0
    return {"structure_module": {"final_atom_positions": jnp.asarray(pos),
                                 "final_atom_mask": jnp.asarray(mask)}}


def _eval(loss_fn, outputs):
    return float(loss_fn({}, outputs)["tgt_excl"])


# ---------------------------------------------------------------------------
# crop_target_context
# ---------------------------------------------------------------------------
def test_no_crop_returns_structure_unchanged():
    pdb = _pdb([(0, 0, 0), (50, 0, 0)], [(1, 0, 0)])
    out, excluded, _removed_ca = crop_target_context(pdb, "A", "B")
    assert out is pdb
    assert excluded.shape == (0, 3)


def test_radius_keeps_near_and_drops_far():
    # two target residues at 1 A and 60 A from the single binder residue at the origin
    pdb = _pdb([(1, 0, 0), (60, 0, 0)], [(0, 0, 0)])
    out, excluded, _removed_ca = crop_target_context(pdb, "A", "B", crop_radius=10.0)

    assert list(out["idx"]["chain"]) == ["A", "B"]          # far target residue dropped
    assert out["batch"]["all_atom_positions"].shape[0] == 2
    assert out["residue_index"].shape[0] == 2
    assert out["cb_feat"]["atoms"].shape[0] == 2
    assert out["lengths"] == [1, 1]
    # the dropped residue contributed exactly its one CA atom
    assert excluded.shape == (1, 3)
    assert np.allclose(excluded[0], [60, 0, 0])


def test_binder_rows_are_never_dropped():
    """The radius is measured from the binder, so no binder row can fall outside it."""
    # one target residue next to the binder, one 900 A away
    pdb = _pdb([(0, 0, 0), (900, 0, 0)], [(1, 0, 0), (2, 0, 0)])
    out, excluded, _removed_ca = crop_target_context(pdb, "A", "B", crop_radius=5.0)
    assert list(out["idx"]["chain"]) == ["A", "B", "B"]
    assert out["lengths"] == [1, 2]
    assert excluded.shape[0] == 1                            # only the distal target residue


def test_explicit_selection_keeps_named_residues():
    pdb = _pdb([(0, 0, 0), (10, 0, 0), (20, 0, 0)], [(0, 0, 5)])
    out, excluded, _removed_ca = crop_target_context(pdb, "A", "B", crop_pos="A2-3")
    assert list(out["idx"]["chain"]).count("A") == 2
    assert list(out["idx"]["residue"][:2]) == [2, 3]
    assert excluded.shape == (1, 3)
    assert np.allclose(excluded[0], [0, 0, 0])               # residue A1 dropped


def test_selection_naming_a_binder_residue_is_rejected():
    pdb = _pdb([(0, 0, 0), (10, 0, 0)], [(0, 0, 5)])
    try:
        crop_target_context(pdb, "A", "B", crop_pos="B1")
    except ValueError as exc:
        assert "outside the target" in str(exc)
    else:
        raise AssertionError("expected ValueError for a binder residue in target_crop_pos")


def test_both_crop_arguments_is_rejected():
    pdb = _pdb([(0, 0, 0)], [(0, 0, 5)])
    try:
        crop_target_context(pdb, "A", "B", crop_pos="A1", crop_radius=5.0)
    except ValueError as exc:
        assert "not both" in str(exc)
    else:
        raise AssertionError("expected ValueError when both crop arguments are set")


def test_crop_keeping_no_target_is_rejected():
    pdb = _pdb([(500, 0, 0), (600, 0, 0)], [(0, 0, 0)])
    try:
        crop_target_context(pdb, "A", "B", crop_radius=1.0)
    except ValueError as exc:
        assert "kept no target residues" in str(exc)
    else:
        raise AssertionError("expected ValueError when the crop keeps no target residue")


# ---------------------------------------------------------------------------
# add_target_exclusion_loss
# ---------------------------------------------------------------------------
def test_registration_sets_weight_and_callback():
    af, _ = _register(2, [(0, 0, 0)], weight=1.5)
    assert len(af._callbacks["model"]["loss"]) == 1
    assert af.opt["weights"]["tgt_excl"] == 1.5

    af0, _ = _register(2, [(0, 0, 0)], weight=0.0)
    assert af0.opt["weights"]["tgt_excl"] == 0.0
    assert len(af0._callbacks["model"]["loss"]) == 1


def test_zero_with_nothing_excluded():
    """An uncropped run registers the term and it contributes exactly nothing."""
    _, loss_fn = _register(2, np.zeros((0, 3)))
    assert _eval(loss_fn, _outputs([(0, 0, 0), (1, 0, 0)])) == 0.0


def test_zero_when_binder_is_clear_of_the_excluded_volume():
    _, loss_fn = _register(1, [(0, 0, 0)])
    assert _eval(loss_fn, _outputs([(50, 0, 0)])) == 0.0


def test_penalty_matches_the_documented_formula():
    """One binder atom 2 A from one excluded atom: relu(d0-d)^2 / n_binder_residues."""
    d = 2.0
    _, loss_fn = _register(1, [(0, 0, 0)], d0=D0)
    got = _eval(loss_fn, _outputs([(d, 0, 0)]))
    assert abs(got - (D0 - d) ** 2) < 1e-3, got


def test_each_pair_counted_once():
    """Two excluded atoms at the same distance give exactly twice one atom's penalty."""
    d = 2.0
    _, one = _register(1, [(0, 0, 0)])
    _, two = _register(1, [(0, 0, 0), (0, 0, 0)])
    a = _eval(one, _outputs([(d, 0, 0)]))
    b = _eval(two, _outputs([(d, 0, 0)]))
    assert abs(b - 2 * a) < 1e-4, (a, b)


def test_normalised_per_binder_residue():
    """Doubling the binder length at equal penetration halves the per-residue value."""
    d = 2.0
    _, one = _register(1, [(0, 0, 0)])
    _, two = _register(2, [(0, 0, 0)])
    a = _eval(one, _outputs([(d, 0, 0)]))
    b = _eval(two, _outputs([(d, 0, 0), (60, 0, 0)]))
    assert abs(b - a / 2) < 1e-4, (a, b)


def test_ignores_rows_that_are_not_the_binder():
    """Target rows sit before the binder rows and must not contribute."""
    _, loss_fn = _register(1, [(0, 0, 0)])
    # one target row placed right on top of the excluded atom, plus a clear binder
    assert _eval(loss_fn, _outputs([(50, 0, 0)])) == 0.0
    outs = _outputs([(50, 0, 0)], extra_rows=[(70, 0, 0), (80, 0, 0), (90, 0, 0)])
    pos = np.array(outs["structure_module"]["final_atom_positions"])
    pos[len(REF_TARGET), CA] = (0.0, 0.0, 0.0)   # a non-binder row on top of the excluded atom
    outs["structure_module"]["final_atom_positions"] = jnp.asarray(pos)
    assert _eval(loss_fn, outs) == 0.0


def test_gradient_is_finite_including_at_zero_distance():
    _, loss_fn = _register(1, [(0, 0, 0)])

    def scalar(pos):
        outs = {"structure_module": {
            "final_atom_positions": pos,
            "final_atom_mask": jnp.asarray(_mask_one()),
        }}
        return loss_fn({}, outs)["tgt_excl"]

    for coord in [(2.0, 0.0, 0.0), (0.0, 0.0, 0.0)]:
        pos = np.zeros((1, ATOM37, 3), dtype=np.float32)
        pos[0, CA] = coord
        g = jax.grad(scalar)(jnp.asarray(pos))
        assert np.all(np.isfinite(np.asarray(g))), (coord, g)


# ---------------------------------------------------------------------------
# add_target_anchor_loss
# ---------------------------------------------------------------------------
add_target_anchor_loss = _lf.add_target_anchor_loss


class _FakeAnchorAF:
    """Stand-in exposing exactly what add_target_anchor_loss touches."""

    def __init__(self, anchor):
        self._anchor = anchor
        self._inputs = {"batch": _input_batch(REF_TARGET)}
        self._target_len = len(REF_TARGET)
        self._callbacks = {"model": {"loss": []}}
        self.opt = {"weights": {}}


def _anchor_setup(binder_xyz, removed_xyz, rows, weight=1.0, tol=1.0, d_max=30.0):
    """Reference distances are taken from binder_xyz, so an unmoved binder scores 0."""
    b = np.asarray(binder_xyz, dtype=np.float32)[np.asarray(rows, dtype=int)]
    y = np.asarray(removed_xyz, dtype=np.float32)
    d_ref = np.sqrt(((b[:, None, :] - y[None, :, :]) ** 2).sum(-1)).astype(np.float32)
    rows_abs = np.asarray(rows, dtype=np.int32) + len(REF_TARGET)   # _positions prepends it
    af = _FakeAnchorAF({"rows": rows_abs, "d_ref": d_ref, "xyz": y})
    add_target_anchor_loss(af, weight=weight, tol=tol, d_max=d_max)
    return af, af._callbacks["model"]["loss"][-1]


def _positions(coords):
    """atom37 positions: the reference target, then the given rows."""
    allc = list(REF_TARGET) + list(coords)
    pos = np.zeros((len(allc), ATOM37, 3), dtype=np.float32)
    for i, c in enumerate(allc):
        pos[i, CA] = c
    return {"structure_module": {"final_atom_positions": jnp.asarray(pos)}}


def _eval_anchor(fn, outputs):
    return float(fn({}, outputs)["tgt_anch"])


def test_anchor_registration_sets_weight_and_callback():
    af, _ = _anchor_setup([(0, 0, 0)], [(10, 0, 0)], [0], weight=0.25)
    assert len(af._callbacks["model"]["loss"]) == 1
    assert af.opt["weights"]["tgt_anch"] == 0.25


def test_anchor_zero_without_a_crop():
    """No crop means no anchor reference, and the term is a constant zero."""
    af = _FakeAnchorAF(None)
    add_target_anchor_loss(af, weight=1.0)
    fn = af._callbacks["model"]["loss"][-1]
    assert _eval_anchor(fn, _positions([(0, 0, 0)])) == 0.0


def test_anchor_zero_when_the_binder_has_not_moved():
    binder = [(0, 0, 0), (3, 0, 0)]
    _, fn = _anchor_setup(binder, [(20, 0, 0), (0, 20, 0)], [0, 1])
    assert _eval_anchor(fn, _positions(binder)) == 0.0


def test_anchor_penalises_displacement_beyond_the_tolerance():
    """Moving the binder 3 A with tol 1 A costs (3-1)^2 on a single pair."""
    _, fn = _anchor_setup([(0, 0, 0)], [(20, 0, 0)], [0], tol=1.0)
    got = _eval_anchor(fn, _positions([(3, 0, 0)]))
    assert abs(got - 4.0) < 1e-3, got


def test_anchor_flat_bottom_absorbs_small_movement():
    _, fn = _anchor_setup([(0, 0, 0)], [(20, 0, 0)], [0], tol=1.0)
    assert _eval_anchor(fn, _positions([(0.5, 0, 0)])) == 0.0


def test_anchor_is_two_sided():
    """Unlike the exclusion term, moving AWAY is penalised as much as moving closer."""
    _, fn = _anchor_setup([(0, 0, 0)], [(20, 0, 0)], [0], tol=0.0)
    closer = _eval_anchor(fn, _positions([(2, 0, 0)]))
    further = _eval_anchor(fn, _positions([(-2, 0, 0)]))
    assert abs(closer - further) < 1e-4, (closer, further)
    assert closer > 0


def test_anchor_restrains_only_the_rows_it_was_given():
    """The rebuilt window is not in `rows`, so moving it costs nothing."""
    binder = [(0, 0, 0), (3, 0, 0)]
    _, fn = _anchor_setup(binder, [(20, 0, 0)], [0])      # row 1 is the window
    moved = [(0, 0, 0), (9, 0, 0)]
    assert _eval_anchor(fn, _positions(moved)) == 0.0


def test_anchor_ignores_pairs_beyond_d_max():
    _, fn = _anchor_setup([(0, 0, 0)], [(50, 0, 0)], [0], d_max=30.0)
    assert _eval_anchor(fn, _positions([(5, 0, 0)])) == 0.0


def test_anchor_gradient_is_finite():
    _af, fn = _anchor_setup([(0, 0, 0)], [(20, 0, 0)], [0], tol=0.0)

    def scalar(pos):
        return fn({}, {"structure_module": {"final_atom_positions": pos}})["tgt_anch"]

    for coord in [(3.0, 0.0, 0.0), (20.0, 0.0, 0.0)]:   # the second is coincident with the anchor
        pos = np.zeros((1, ATOM37, 3), dtype=np.float32)
        pos[0, CA] = coord
        g = jax.grad(scalar)(jnp.asarray(pos))
        assert np.all(np.isfinite(np.asarray(g))), (coord, g)


# ---------------------------------------------------------------------------
# Frames
#
# Both terms compare a PREDICTED atom against a coordinate taken from the input PDB, and those
# live in different frames: final_atom_positions is AlphaFold2's own frame, while the retained
# coordinates of the cropped-away target are the input's. Every test above happens to place the
# two in the same frame, which is exactly why 38 of them passed over a frame bug that made the
# anchor term 99.99% of the loss on a real run. These rotate and translate the whole prediction
# and require the answer not to move.
# ---------------------------------------------------------------------------
def _rigid(seed=0):
    """A rotation and a translation, as a callable on (N,3)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    t = rng.normal(size=3) * 25.0
    return lambda xyz: np.asarray(xyz) @ Q.T + t


def _af_with_frame(target_xyz, binder_len, excluded=None, anchor=None):
    """A model whose _inputs carry the input-frame target, as the real prep does."""
    n_t = len(target_xyz)
    pos = np.zeros((n_t, ATOM37, 3), dtype=np.float32)
    msk = np.zeros((n_t, ATOM37), dtype=np.float32)
    for i, c in enumerate(target_xyz):
        pos[i, CA] = c
        msk[i, CA] = 1.0

    class _AF:
        pass

    af = _AF()
    af._inputs = {"batch": {"all_atom_positions": pos, "all_atom_mask": msk}}
    af._target_len = n_t
    af._binder_len = binder_len
    af._excluded_target_xyz = np.asarray(
        excluded if excluded is not None else np.zeros((0, 3)), dtype=np.float32)
    af._anchor = anchor
    af._callbacks = {"model": {"loss": []}}
    af.opt = {"weights": {}}
    return af


def _full_outputs(target_xyz, binder_xyz):
    """Predicted structure: target rows first, then binder rows."""
    coords = list(target_xyz) + list(binder_xyz)
    pos = np.zeros((len(coords), ATOM37, 3), dtype=np.float32)
    msk = np.zeros((len(coords), ATOM37), dtype=np.float32)
    for i, c in enumerate(coords):
        pos[i, CA] = c
        msk[i, CA] = 1.0
    return {"structure_module": {"final_atom_positions": jnp.asarray(pos),
                                 "final_atom_mask": jnp.asarray(msk)}}


def test_anchor_is_invariant_to_the_prediction_frame():
    """The bug: predicted atoms in AF2's frame against reference coords in the input's."""
    target = [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]
    binder = [(5, 5, 5), (6, 6, 6)]
    removed = [(30, 0, 0), (0, 30, 0)]
    b = np.asarray(binder, dtype=np.float32)
    y = np.asarray(removed, dtype=np.float32)
    d_ref = np.sqrt(((b[:, None, :] - y[None, :, :]) ** 2).sum(-1)).astype(np.float32)
    rows = np.array([len(target) + 0, len(target) + 1], dtype=np.int32)

    af = _af_with_frame(target, len(binder),
                        anchor={"rows": rows, "d_ref": d_ref, "xyz": y})
    add_target_anchor_loss(af, weight=1.0, tol=0.0, d_max=100.0)
    fn = af._callbacks["model"]["loss"][-1]

    same = float(fn({}, _full_outputs(target, binder))["tgt_anch"])
    move = _rigid(1)
    moved = float(fn({}, _full_outputs(move(target), move(binder)))["tgt_anch"])
    assert same < 1e-3, f"unmoved prediction should score ~0, got {same}"
    assert abs(moved - same) < 1e-2, f"frame-dependent: {same} vs {moved}"


def test_exclusion_is_invariant_to_the_prediction_frame():
    target = [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]
    binder = [(2, 0, 0)]                       # 2 A from the excluded atom at the origin+offset
    removed = [(2.0, 0.0, 0.0)]                # coincident with the binder in the input frame
    af = _af_with_frame(target, len(binder), excluded=removed)
    add_target_exclusion_loss(af, weight=1.0, d0=D0)
    fn = af._callbacks["model"]["loss"][-1]

    same = float(fn({}, _full_outputs(target, binder))["tgt_excl"])
    move = _rigid(2)
    moved = float(fn({}, _full_outputs(move(target), move(binder)))["tgt_excl"])
    assert same > 0.0, "a coincident atom should register as an intrusion"
    assert abs(moved - same) / max(same, 1e-6) < 1e-2, f"frame-dependent: {same} vs {moved}"


def _mask_one():
    mask = np.zeros((1, ATOM37), dtype=np.float32)
    mask[0, CA] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Recording a term whose weight is 0
# ---------------------------------------------------------------------------
def test_zero_weight_key_is_dropped_from_a_log_line_unless_excepted():
    """Why the ok list in _print_log is needed: dict_to_str filters on the weight."""
    _u = _load("src/custom_design/colabdesign/shared/utils.py", "tgtcrop_utils")
    log = {"loss": 6.8, "tgt_excl": 12.34}
    weights = {"loss": 1.0, "tgt_excl": 0.0}
    assert "tgt_excl" not in _u.dict_to_str(log, filt=weights, keys=["loss"], ok=[])
    assert "tgt_excl" in _u.dict_to_str(log, filt=weights, keys=["loss"], ok=["tgt_excl"])


def test_print_log_excepts_the_steric_terms():
    """_print_log must list them in ok, or a monitor-only run logs nothing."""
    src = (REPO / "src/custom_design/colabdesign/af/design.py").read_text()
    call = src.split("def _print_log", 1)[1].split("def ", 1)[0]
    for key in ("clash_rep", "tgt_excl"):
        assert f'"{key}"' in call, f"{key} missing from _print_log"


def test_crop_settings_reach_the_trajectory_settings():
    """The partial branch builds TrajectorySettings from an explicit key list.

    A field present on TargetSettings but absent from that list arrives as None, and the run
    designs with the crop silently off -- which is what happened on the first live run.
    """
    src = (REPO / "src/design/binder_designer.py").read_text()
    block = src.split("if self.binding_mode == 'partial':", 1)[1].split("elif", 1)[0]
    for key in ("target_crop_pos", "target_crop_radius", "mask_rebuilt_region"):
        assert f"'{key}'" in block, f"{key} is not passed into TrajectorySettings"

    gen = (REPO / "src/design/trajectory_generator.py").read_text()
    for key in ("target_crop_pos", "target_crop_radius"):
        assert f"{key}=getattr(trajectory_settings" in gen, f"{key} not forwarded to prep"


def test_trajectory_stats_carries_the_steric_columns():
    """At weight 0 the CSV column is the only place the value is kept."""
    src = (REPO / "src/utils/dataframe_manager.py").read_text()
    labels = src.split("trajectory_labels = [", 1)[1].split("]", 1)[0]
    row = (REPO / "src/design/binder_designer.py").read_text()
    for key in ("clash_rep", "tgt_excl"):
        assert f"'{key}'" in labels, f"{key} missing from trajectory_labels"
        assert f"'{key}': af2.get('{key}')" in row, f"{key} missing from trajectory_row"


# ---------------------------------------------------------------------------
# Standalone runner (so it works in the container without pytest)
# ---------------------------------------------------------------------------
def _main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:
            failures += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
