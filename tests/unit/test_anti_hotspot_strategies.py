"""Unit tests for the two anti-hotspot strategies that are not a contact term.

A contact-based repulsion term does not relocate a binder: contact terms are
built from ``relu(cutoff - d)``, exactly zero beyond the cutoff, so surface the
binder is not already near exerts no force at all. Measured over three
formulations and weights from 0.02 to 50, the share of the interface on the
named patch never fell at a weight that left designs intact.

Two things remain that are not range-limited:

* ``add_anti_hotspot_centroid_loss`` -- a ratio of centroid distances, with no
  cutoff, so its gradient points somewhere from any pose.
* ``StructureAnalyzer.hotspots_avoiding`` -- name allowed surface as ordinary
  hotspots, turning the constraint into ``i_con``, which works.

CPU-only. Runs standalone or under pytest.
"""

import importlib.util
import os
import pathlib
import tempfile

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
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_lf = _load("src/design/loss_functions.py", "ah_loss_functions")
add_anti_hotspot_centroid_loss = _lf.add_anti_hotspot_centroid_loss
StructureAnalyzer = _load("src/analysis/structure_analyzer.py",
                          "ah_structure_analyzer").StructureAnalyzer

ATOM37 = 37
CA = 1


class _FakeAF:
    def __init__(self, target_len, binder_len):
        self._target_len = target_len
        self._binder_len = binder_len
        self._callbacks = {"model": {"loss": []}}
        self.opt = {"weights": {}}


def _outputs(positions):
    return {"structure_module": {"final_atom_positions": jnp.asarray(positions)}}


def _scene(binder_x):
    """Forbidden residues near x=0, allowed near x=40, binder at binder_x.

    Target residues 0-3 are the forbidden patch, 4-7 the allowed surface.
    """
    target_len, binder_len = 8, 4
    n = target_len + binder_len
    pos = np.zeros((n, ATOM37, 3), dtype=np.float32)
    for i in range(4):
        pos[i, CA] = [0.0, i * 2.0, 0.0]
    for i in range(4, 8):
        pos[i, CA] = [40.0, (i - 4) * 2.0, 0.0]
    for j in range(binder_len):
        pos[target_len + j, CA] = [binder_x, j * 2.0, 0.0]
    return target_len, binder_len, pos


def _assert(cond, msg):
    assert cond, msg


def test_centroid_prefers_the_allowed_side():
    target_len, binder_len, near_forbidden = _scene(binder_x=0.0)
    _, _, near_allowed = _scene(binder_x=40.0)
    af = _FakeAF(target_len, binder_len)
    add_anti_hotspot_centroid_loss(af, [0, 1, 2, 3], weight=1.0)
    fn = af._callbacks["model"]["loss"][-1]
    bad = float(fn({}, _outputs(near_forbidden))["anti_hs_cen"])
    good = float(fn({}, _outputs(near_allowed))["anti_hs_cen"])
    _assert(good < bad, f"allowed side should score lower: {good} vs {bad}")
    _assert(0.0 <= good <= 1.0 and 0.0 <= bad <= 1.0, "not bounded in [0,1]")


def test_centroid_has_a_gradient_from_far_away():
    """The property the contact form lacks: a pull that reaches."""
    target_len, binder_len, pos = _scene(binder_x=-60.0)   # far from everything
    af = _FakeAF(target_len, binder_len)
    add_anti_hotspot_centroid_loss(af, [0, 1, 2, 3], weight=1.0)
    fn = af._callbacks["model"]["loss"][-1]

    def scalar(xyz):
        return fn({}, {"structure_module": {"final_atom_positions": xyz}})["anti_hs_cen"]

    xyz = jnp.asarray(pos)
    value, grad = jax.value_and_grad(scalar)(xyz)
    grad = np.asarray(grad)
    _assert(np.all(np.isfinite(grad)), "non-finite gradient")
    _assert(np.any(grad[target_len:, CA] != 0.0),
            "no gradient on the binder from 60 A away")
    _assert(float(scalar(xyz - 0.5 * jnp.asarray(grad))) < float(value),
            "a descent step did not lower the loss")


def test_centroid_does_not_reward_detaching():
    target_len, binder_len, pos = _scene(binder_x=40.0)
    af = _FakeAF(target_len, binder_len)
    add_anti_hotspot_centroid_loss(af, [0, 1, 2, 3], weight=1.0)
    fn = af._callbacks["model"]["loss"][-1]
    on_allowed = float(fn({}, _outputs(pos))["anti_hs_cen"])
    _, _, gone = _scene(binder_x=5000.0)
    detached = float(fn({}, _outputs(gone))["anti_hs_cen"])
    _assert(on_allowed < detached,
            f"leaving the target scored better than binding the allowed face: "
            f"{detached} vs {on_allowed}")


# ---------------------------------------------------------------------------
# hotspots drawn from the allowed surface
# ---------------------------------------------------------------------------
def _pdb(residues):
    lines = []
    for serial, (chain, num, x, y, z) in enumerate(residues, start=1):
        lines.append(
            f"ATOM  {serial:>5d}  CA  ALA {chain}{num:>4d}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           C")
    lines.append("END")
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as handle:
        handle.write("\n".join(lines) + "\n")
    return handle.name


#: Ten residues strung out so every one is surface-exposed.
SPREAD_PDB = _pdb([("A", i, i * 12.0, 0.0, 0.0) for i in range(1, 11)])


def test_hotspots_avoiding_never_names_an_anti_hotspot():
    for seed in range(12):
        spec = StructureAnalyzer.hotspots_avoiding(
            SPREAD_PDB, "A1-5", target_chains="A", n=3, seed=seed)
        picked = {int(p[1:]) for p in spec.split(",") if p}
        _assert(picked and not (picked & set(range(1, 6))),
                f"seed {seed} named a forbidden residue: {spec}")


def test_hotspots_avoiding_varies_with_seed():
    seen = {StructureAnalyzer.hotspots_avoiding(
        SPREAD_PDB, "A1-2", target_chains="A", n=2, seed=s) for s in range(10)}
    _assert(len(seen) > 1, "the draw ignored the seed")


def test_hotspots_avoiding_returns_empty_when_nothing_is_allowed():
    _assert(StructureAnalyzer.hotspots_avoiding(
        SPREAD_PDB, "A", target_chains="A", n=3) == "",
        "naming the whole chain should leave nothing to target")


def test_surface_residues_excludes_buried_ones():
    #: One residue at the centre of a dense shell is buried; the shell is not.
    pts = [("A", 1, 0.0, 0.0, 0.0)]
    k = 2
    for x in (-4, 4):
        for y in (-4, 4):
            for z in (-4, 4):
                pts.append(("A", k, float(x), float(y), float(z)))
                k += 1
    pdb = _pdb(pts)
    surface = StructureAnalyzer.surface_residues(pdb, "A", max_neighbours=6)
    _assert(1 not in surface, "the centre residue was called surface")
    _assert(len(surface) > 0, "everything was called buried")




# ---------------------------------------------------------------------------
# the settings hand-off, which silently broke once
# ---------------------------------------------------------------------------
def test_binder_designer_passes_anti_hotspots_to_the_trajectory():
    """A selected strategy reads anti_hotspot_residues off TrajectorySettings.

    That field is populated in BinderDesigner._run_trajectory_iteration. It was
    dropped once when the repulsion loss was removed, and both strategies then
    returned early on every trajectory: a 60-trajectory run reported a clean null
    that was three copies of the control.
    """
    source = (REPO / "src/design/binder_designer.py").read_text()
    _assert("'anti_hotspot_residues': getattr(self.settings.target," in source,
            "BinderDesigner no longer puts anti_hotspot_residues into "
            "trajectory_settings_dict, so every strategy is a silent no-op")


def test_a_selected_strategy_without_residues_raises():
    """Fail loudly rather than producing a control run wearing a treatment label."""
    generator = (REPO / "src/design/trajectory_generator.py").read_text()
    for method in ("_anti_hotspot_hotspots", "_register_anti_hotspot_centroid"):
        start = generator.index(f"def {method}(")
        body = generator[start:start + 1800]
        _assert("raise ValueError" in body and "silently do" in body,
                f"{method} still returns quietly when no residues are named")

def test_hotspots_avoiding_draws_one_contiguous_patch():
    """Three residues must describe one site a single binder can contact.

    Drawing them independently from the whole surface produced sets spanning a
    median 28 A on PD-L1, up to 38 A across a 55 A target, against a 60-100
    residue binder spanning roughly 25-40 A. That is not an epitope.
    """
    import numpy as np
    from Bio.PDB import PDBParser
    pdb = _pdb([("A", i, float(i % 6) * 4.0, float(i // 6) * 4.0, 0.0)
                for i in range(1, 31)])
    model = PDBParser(QUIET=True).get_structure("c", pdb)[0]
    for seed in range(8):
        spec = StructureAnalyzer.hotspots_avoiding(
            pdb, "A1-3", target_chains="A", n=3, seed=seed,
            patch_radius=9.0, min_distance_from_avoided=0.0)
        nums = [int(x[1:]) for x in spec.split(",") if x]
        _assert(len(nums) >= 2, f"seed {seed} drew too few residues: {spec}")
        pts = [model["A"][n]["CA"].coord for n in nums]
        widest = max(float(np.linalg.norm(a - b))
                     for i, a in enumerate(pts) for b in pts[i + 1:])
        _assert(widest <= 9.0 * 2,
                f"seed {seed} spans {widest:.0f} A, not one patch: {spec}")


def test_hotspots_avoiding_keeps_clear_of_the_avoided_face():
    """The patch must sit elsewhere, not on the rim of what is being avoided."""
    import numpy as np
    from Bio.PDB import PDBParser
    pdb = _pdb([("A", i, i * 5.0, 0.0, 0.0) for i in range(1, 21)])
    model = PDBParser(QUIET=True).get_structure("c", pdb)[0]
    avoided = [model["A"][n]["CA"].coord for n in (1, 2, 3)]
    for seed in range(6):
        spec = StructureAnalyzer.hotspots_avoiding(
            pdb, "A1-3", target_chains="A", n=2, seed=seed,
            patch_radius=8.0, min_distance_from_avoided=20.0)
        for n in (int(x[1:]) for x in spec.split(",") if x):
            gap = min(float(np.linalg.norm(a - model["A"][n]["CA"].coord))
                      for a in avoided)
            _assert(gap >= 20.0 - 8.0,
                    f"seed {seed} drew {n} only {gap:.0f} A from the avoided face")

def test_fixed_draw_gives_every_trajectory_the_same_patch():
    """The default. A different site per trajectory never accumulates a pull."""
    src = (REPO / "src/design/trajectory_generator.py").read_text()
    start = src.index("def _anti_hotspot_hotspots(")
    body = src[start:start + 2600]
    _assert('draw = getattr(s, "anti_hotspot_draw", "fixed")' in body,
            "the draw policy is not read")
    _assert('if draw == "fixed" else int(seed)' in body,
            "per_trajectory must fall back to the trajectory seed")
    settings = (REPO / "src/config/settings.py").read_text()
    _assert('anti_hotspot_draw: str = "fixed"' in settings,
            "fixed must be the default draw")
    _assert('"anti_hotspot_draw": ("fixed", "per_trajectory")' in settings,
            "the draw enum is not validated")



def _run_standalone():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    _run_standalone()
