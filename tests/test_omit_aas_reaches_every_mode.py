"""``omit_AAs`` has to reach the design on all three modes, and survive to it.

The partial-hallucination path passed it nowhere. Its ``_prep_partial_binder``
call never carried ``rm_aa``, so eleven months of partial runs that named a
residue did not exclude it -- an LRR pilot set ``omit_AAs: "C"`` and produced
cysteine at 7.4% of designable positions against a 1.26% background.

Two properties, checked structurally, because the behavioural version needs the
whole AlphaFold stack:

* every mode passes ``rm_aa``, so a fourth cannot quietly skip it;
* the partial mode passes it to ``restart`` and not only to prep. ``set_seq``
  rebuilds ``_inputs["bias"]`` from its own arguments on every call, and the
  partial path restarts after prep to install the seed, so a bias set at prep
  is zeroed before the design runs.

The normaliser itself is cheap to run, so that part is behavioural.
"""

import ast
import os

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")

#: Each mode, and the call that must carry ``rm_aa`` on it. Prep is the right
#: place on the two paths that never restart afterwards; ``restart`` is the right
#: place on the partial path, which does.
RM_AA_CARRIER = {
    "generate_trajectory": "prep_inputs",
    "generate_binder_redesign_trajectory": "prep_inputs",
    "generate_partial_hallucination_trajectory": "restart",
}


def _tree():
    with open(SOURCE) as handle:
        return ast.parse(handle.read())


def _method(name):
    cls = next(node for node in _tree().body
               if isinstance(node, ast.ClassDef) and node.name == "TrajectoryGenerator")
    found = [node for node in cls.body
             if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(found) == 1, f"expected exactly one {name}, found {len(found)}"
    return found[0]


def _calls_to_attr(node, attr):
    return [n for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr]


def _load_normaliser():
    """Import just the helper, without the BindCraft stack the module pulls in."""
    for node in _tree().body:
        if isinstance(node, ast.FunctionDef) and node.name == "normalise_omit_aas":
            namespace = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]),
                         SOURCE, "exec"), namespace)
            return namespace["normalise_omit_aas"]
    raise AssertionError("normalise_omit_aas is not defined in trajectory_generator.py")


@pytest.mark.parametrize("entry_point,carrier", sorted(RM_AA_CARRIER.items()))
def test_every_design_mode_passes_rm_aa(entry_point, carrier):
    """A mode that passes no ``rm_aa`` ignores ``omit_AAs`` and looks like it did not."""
    carrying = [call for call in _calls_to_attr(_method(entry_point), carrier)
                if any(kw.arg == "rm_aa" for kw in call.keywords)]
    assert len(carrying) == 1, (
        f"{entry_point} must pass rm_aa to exactly one {carrier}(...) call; found "
        f"{len(carrying)}. Without it omit_AAs is inert and the run looks treated.")


def test_the_partial_path_passes_rm_aa_after_its_restart():
    """Prep is not enough here: the restart that installs the seed rebuilds the bias."""
    method = _method("generate_partial_hallucination_trajectory")
    prep = _calls_to_attr(method, "_prep_partial_binder")
    assert len(prep) == 1
    restart = _calls_to_attr(method, "restart")
    assert len(restart) == 1

    assert prep[0].lineno < restart[0].lineno, (
        "the restart is expected to follow prep on this path; if that changed, the "
        "reasoning about which call owns rm_aa needs redoing")
    assert any(kw.arg == "rm_aa" for kw in restart[0].keywords), (
        "rm_aa must be on the restart call. set_seq writes _inputs['bias'] from its "
        "own arguments, so this restart zeroes anything prep installed, and omit_AAs "
        "goes silently inert.")


def test_every_rm_aa_goes_through_the_normaliser():
    """One definition, so a raw setting cannot reach set_seq and raise KeyError."""
    tree = _tree()
    definitions = [n for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == "normalise_omit_aas"]
    assert len(definitions) == 1

    raw = []
    for call in [n for n in ast.walk(tree) if isinstance(n, ast.Call)]:
        for kw in call.keywords:
            if kw.arg != "rm_aa":
                continue
            # Either normalise_omit_aas(...) directly, or a local already assigned
            # from it (the binder-redesign path reads it once and reuses it).
            direct = (isinstance(kw.value, ast.Call)
                      and isinstance(kw.value.func, ast.Name)
                      and kw.value.func.id == "normalise_omit_aas")
            if not (direct or isinstance(kw.value, ast.Name)):
                raw.append(ast.dump(kw.value))
    assert raw == [], (
        f"rm_aa is passed un-normalised at {raw}. settings_advanced/partial/ ships "
        'omit_AAs: "", which set_seq splits to [""] and raises KeyError.')


@pytest.mark.parametrize("value,expected", [
    ("", None),              # every configuration in settings_advanced/partial/
    (None, None),
    (",", None),
    (" , ", None),
    ("C", "C"),              # every shipped de novo configuration
    ("C,W", "C,W"),
    (" C , W ", "C,W"),
    ("C,,W", "C,W"),
])
def test_the_normaliser_only_ever_yields_none_or_clean_codes(value, expected):
    """Anything that would reach ``aa_order[aa]`` as a non-code becomes None."""
    assert _load_normaliser()(value) == expected
