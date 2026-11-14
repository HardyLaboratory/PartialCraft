"""Every design mode must apply the advanced settings' loss configuration.

The partial-hallucination path registered only its three steric terms: it never
updated ``opt["weights"]``, never selected the interface objective and never
reached any of the ``_register_*`` helpers. The eleven configurations in
``settings_advanced/partial/`` each set ``weights_helicity``, ``weights_plddt``,
``weights_iptm``, ``weights_rg`` and the contact cutoffs, and none of them did
anything on a partial run.

``TrajectoryGenerator`` imports the whole BindCraft stack, so the method under
test is extracted from the source file and run against a stub holding only what
it touches, the way ``test_stage_weights.py`` does. Two properties are checked
separately: that the three entry points all call it (structural, so a fourth
mode cannot quietly skip it), and that it writes what the settings say
(behavioural).
"""

import ast
import os
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")

#: The three entry points. Each prepares a different protocol and then has to
#: apply the same loss configuration.
ENTRY_POINTS = (
    "generate_trajectory",
    "generate_partial_hallucination_trajectory",
    "generate_binder_redesign_trajectory",
)

REGISTRAR = "_register_loss_terms"

#: Weights ``_prep_partial_binder`` installs that hold a partial design's fixed
#: segments. No advanced setting names them, so the registrar must leave them be.
PROTOCOL_WEIGHTS = {"dgram_cce": 1.0, "rmsd": 0.0, "fape": 0.0}


def _class_body():
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    return next(node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == "TrajectoryGenerator")


def _method(name):
    cls = _class_body()
    found = [node for node in cls.body
             if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(found) == 1, f"expected exactly one {name}, found {len(found)}"
    return found[0]


def _calls_to(node, attr):
    """Every ``self.<attr>(...)`` call inside ``node``, as AST nodes."""
    return [n for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "self"]


def _calls_to_attr(node, attr):
    """The single ``<anything>.<attr>(...)`` call inside ``node``."""
    found = [n for n in ast.walk(node)
             if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and n.func.attr == attr]
    assert len(found) == 1, f"expected one call to {attr}, found {len(found)}"
    return found[0]


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_every_design_mode_applies_the_loss_configuration(entry_point):
    """The weights, the objective and the nudge terms reach every protocol."""
    calls = _calls_to(_method(entry_point), REGISTRAR)
    assert len(calls) == 1, (
        f"{entry_point} must call self.{REGISTRAR} exactly once; found {len(calls)}. "
        "A mode that does not call it reads none of the weights_* settings, and a run "
        "configured with them looks treated and is not.")


def test_the_configuration_is_applied_in_one_place():
    """One definition, so the three modes cannot drift apart again."""
    cls = _class_body()
    definitions = [n for n in cls.body
                   if isinstance(n, ast.FunctionDef) and n.name == REGISTRAR]
    assert len(definitions) == 1

    # The weight dictionary is written only by the registrar, never inline in a mode.
    writers = set()
    for node in cls.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "update"
                    and isinstance(sub.func.value, ast.Subscript)
                    and getattr(sub.func.value.slice, "value", None) == "weights"):
                writers.add(node.name)
    assert writers == {REGISTRAR}, (
        f"opt['weights'].update is written in {sorted(writers)}; it belongs to "
        f"{REGISTRAR} alone")


def test_partial_applies_the_configuration_after_prep_and_restart():
    """Order is load-bearing on the partial path.

    ``_prep_partial_binder`` installs its own ``opt["weights"]`` and the
    ``restart()`` after it rebuilds ``opt`` from the snapshot ``_prep_model``
    took, so a configuration applied before either is silently discarded.
    """
    fn = _method("generate_partial_hallucination_trajectory")

    prep = [n for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "_prep_partial_binder"]
    restart = [n for n in ast.walk(fn)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "restart"]
    register = _calls_to(fn, REGISTRAR)
    assert prep and restart and register, "the partial path no longer has all three calls"

    assert register[0].lineno > prep[-1].lineno, (
        "the loss configuration must be applied after _prep_partial_binder installs "
        "the protocol's own weights")
    assert register[0].lineno > restart[-1].lineno, (
        "the loss configuration must be applied after restart(), which rebuilds opt "
        "from the snapshot taken during prep")


@pytest.fixture
def registrar():
    """``_register_loss_terms`` bound to a stub, with the ``add_*`` calls recorded."""
    namespace = {}
    registered = []

    for name in ("add_rg_loss", "add_i_ptm_loss", "add_ipsae_loss", "add_actifptm_loss",
                 "add_termini_distance_loss", "add_helix_loss", "add_interface_metrics"):
        namespace[name] = (lambda n: lambda *a, **k: registered.append(n))(name)

    exec(compile(ast.Module(body=[_method(REGISTRAR)], type_ignores=[]),
                 "<extracted>", "exec"), namespace)

    class Generator:
        _register_loss_terms = namespace[REGISTRAR]

        def __init__(self, settings):
            self.advanced_settings = settings
            self.af_model = types.SimpleNamespace(
                opt={"weights": dict(PROTOCOL_WEIGHTS), "con": {}, "i_con": {}})

        def _register_esm_naturalness(self):
            registered.append("esm")

        def _register_surface_hydrophobicity(self):
            registered.append("surface_hydrophobicity")

        def _register_anti_hotspot_centroid(self, _settings):
            registered.append("anti_hotspot_centroid")

        def _register_anti_hotspot_penalty(self, _settings):
            registered.append("anti_hotspot_penalty")

        def _register_developability_terms(self):
            registered.append("developability")

    Generator.registered = registered
    return Generator


def _settings(**overrides):
    from src.config.settings import AdvancedSettings
    settings = AdvancedSettings()
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


def test_the_configured_weights_reach_the_model(registrar):
    gen = registrar(_settings(
        weights_plddt=0.4, weights_pae_intra=0.4, weights_pae_inter=0.1,
        weights_con_intra=1.0, weights_con_inter=1.0))
    gen._register_loss_terms(types.SimpleNamespace(), helicity_value=-0.3)

    weights = gen.af_model.opt["weights"]
    assert weights["plddt"] == 0.4
    assert weights["pae"] == 0.4
    assert weights["i_pae"] == 0.1
    assert weights["con"] == 1.0
    assert weights["i_con"] == 1.0


def test_the_protocol_weights_that_hold_a_motif_are_left_alone(registrar):
    """dgram_cce, rmsd and fape are the partial protocol's, not the settings'."""
    gen = registrar(_settings())
    gen._register_loss_terms(types.SimpleNamespace(), helicity_value=0.0)

    for key, value in PROTOCOL_WEIGHTS.items():
        assert gen.af_model.opt["weights"][key] == value, (
            f"{key} is installed by _prep_partial_binder and no advanced setting names "
            "it; overwriting it would release a partial design's fixed segments")


def test_the_contact_definitions_reach_the_model(registrar):
    """Deliberately non-default values, so "read" is distinguishable from "defaulted"."""
    gen = registrar(_settings(
        intra_contact_number=3, intra_contact_distance=11.0,
        inter_contact_number=7, inter_contact_distance=17.5))
    gen._register_loss_terms(types.SimpleNamespace(), helicity_value=0.0)

    assert gen.af_model.opt["con"]["num"] == 3
    assert gen.af_model.opt["con"]["cutoff"] == 11.0
    assert gen.af_model.opt["i_con"]["num"] == 7
    assert gen.af_model.opt["i_con"]["cutoff"] == 17.5


def test_the_partial_protocol_weights_are_overridden_where_a_setting_names_them(
        registrar):
    """The documented behaviour change: what _prep_partial_binder set, and what wins.

    ``_prep_partial_binder`` installs plddt 0.1, con 0.0, i_con 1.0, i_pae 0.01 and
    leaves pae at the protocol default 0.0. Those were the whole of a partial run's
    objective. This pins which of them the settings now replace.
    """
    gen = registrar(_settings(
        weights_plddt=0.1, weights_pae_intra=0.4, weights_pae_inter=0.1,
        weights_con_intra=1.0, weights_con_inter=1.0))
    gen.af_model.opt["weights"].update(
        {"plddt": 0.1, "con": 0.0, "i_con": 1.0, "i_pae": 0.01, "pae": 0.0})
    gen._register_loss_terms(types.SimpleNamespace(), helicity_value=0.0)

    weights = gen.af_model.opt["weights"]
    assert weights["con"] == 1.0, "was hard 0.0 under the partial protocol"
    assert weights["pae"] == 0.4, "was hard 0.0 under the partial protocol"
    assert weights["i_pae"] == 0.1, "was 0.01 under the partial protocol"
    assert weights["plddt"] == 0.1 and weights["i_con"] == 1.0, "unchanged"
    for key, value in PROTOCOL_WEIGHTS.items():
        assert weights[key] == value, f"{key} must survive"


def test_the_nudge_terms_are_offered_every_mode(registrar):
    """The registrars run unconditionally; each decides for itself from its switch."""
    gen = registrar(_settings())
    gen._register_loss_terms(types.SimpleNamespace(), helicity_value=0.0)

    for name in ("esm", "surface_hydrophobicity", "anti_hotspot_centroid",
                 "anti_hotspot_penalty", "developability"):
        assert name in gen.registered


@pytest.fixture
def partial_guard():
    """``_check_partial_loss_terms_available`` bound to a stub."""
    namespace = {}
    exec(compile(ast.Module(body=[_method("_check_partial_loss_terms_available")],
                            type_ignores=[]), "<extracted>", "exec"), namespace)

    class Generator:
        _check = namespace["_check_partial_loss_terms_available"]

        def __init__(self, strategy="auto", penalty=0.0,
                     off_epitope_loss=False, off_epitope_metric=False):
            self.advanced_settings = types.SimpleNamespace(
                anti_hotspot_strategy=strategy,
                weights_anti_hotspot_penalty=penalty,
                use_off_epitope_loss=off_epitope_loss,
                use_off_epitope_metric=off_epitope_metric)

        def run(self, residues="", hotspots=None):
            return Generator._check(
                self, types.SimpleNamespace(anti_hotspot_residues=residues), hotspots)

    return Generator


def test_the_guard_runs_before_the_model_is_built():
    """A refusal must cost a message, not a set of AlphaFold2 parameters."""
    fn = _method("generate_partial_hallucination_trajectory")
    guard = _calls_to(fn, "_check_partial_loss_terms_available")
    build = [n for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id in ("clear_mem", "mk_partial_binder_af_model")]
    assert guard and build
    assert guard[0].lineno < min(n.lineno for n in build), (
        "the availability check must run before clear_mem / the model build, or a "
        "configuration error costs a model build once per trajectory")


@pytest.mark.parametrize("loss,metric", [(True, False), (False, True)])
def test_off_epitope_without_hotspots_is_refused(partial_guard, loss, metric):
    """The epitope is undefined without them, so the term would be identically zero."""
    with pytest.raises(ValueError, match="needs target_hotspot_residues"):
        partial_guard(off_epitope_loss=loss, off_epitope_metric=metric).run(hotspots=None)


def test_off_epitope_with_hotspots_is_allowed(partial_guard):
    partial_guard(off_epitope_loss=True).run(hotspots="A56,A58")


def test_the_partial_path_passes_hotspots_to_prep():
    """Without this opt['hotspot'] is never set and the off-epitope term raises."""
    call = _calls_to_attr(
        _method("generate_partial_hallucination_trajectory"), "_prep_partial_binder")
    kwargs = {k.arg: k.value for k in call.keywords}
    assert "hotspot" in kwargs, (
        "_prep_partial_binder must receive the target hotspots; it is the only thing "
        "that sets opt['hotspot'], which the off-epitope term reads")
    assert isinstance(kwargs["hotspot"], ast.Name)
    assert kwargs["hotspot"].id == "target_hotspot_residues"


def test_partial_refuses_the_hotspots_strategy(partial_guard):
    """It cannot draw and feed a patch, so it must not claim to."""
    with pytest.raises(ValueError, match="not available under"):
        partial_guard(strategy="hotspots").run("A56,A58")


@pytest.mark.parametrize("strategy", ["auto", "off"])
def test_partial_says_so_when_nothing_would_act(partial_guard, capsys, strategy):
    partial_guard(strategy=strategy).run("A56,A58")
    assert "nothing will act on them" in capsys.readouterr().out


@pytest.mark.parametrize("strategy,penalty", [
    ("centroid", 0.0),   # registers through _register_anti_hotspot_centroid
    ("off", 0.5),        # registers through _register_anti_hotspot_penalty
    ("auto", 0.5),       # the penalty is independent of the strategy
])
def test_a_workable_anti_hotspot_setup_is_left_alone(
        partial_guard, capsys, strategy, penalty):
    partial_guard(strategy=strategy, penalty=penalty).run("A56,A58")
    assert "nothing will act on them" not in capsys.readouterr().out


def test_no_anti_hotspot_residues_is_silent(partial_guard, capsys):
    """Naming none is the default; it must not warn and must not raise."""
    partial_guard(strategy="hotspots").run("")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("objective,expected", [
    ("iptm", "add_i_ptm_loss"),
    ("ipsae", "add_ipsae_loss"),
    ("actifptm", "add_actifptm_loss"),
])
def test_the_interface_objective_is_selectable(registrar, objective, expected):
    gen = registrar(_settings(use_i_ptm_loss=True, loss_objective=objective))
    gen._register_loss_terms(types.SimpleNamespace(), helicity_value=0.0)
    assert expected in gen.registered


def test_an_unknown_interface_objective_raises(registrar):
    gen = registrar(_settings(use_i_ptm_loss=True, loss_objective="nonsense"))
    with pytest.raises(ValueError, match="Unknown loss_objective"):
        gen._register_loss_terms(types.SimpleNamespace(), helicity_value=0.0)
