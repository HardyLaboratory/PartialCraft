"""End-to-end tests of both bias hooks against the real ProteinMPNN sampler.

The hooks are nudgeMPNN's and are tested there; what is tested here is this
repository's use of them, on a real target backbone through the real
``prep_inputs`` path. Requires ColabDesign and its ProteinMPNN weights, so these
are the tests that run inside the BindCraft container; everywhere else they
skip. They run on CPU.

The parity test is the load-bearing one. Every future experiment on these hooks
is a paired comparison against an unbiased control arm, and that comparison only
means anything if the control arm is the stock computation. So "zero weight
changes nothing" is asserted as bit-for-bit equality of the sampled sequences,
not as a statistical similarity.
"""

import os
import sys

import numpy as np
import pytest
from conftest import REPO_ROOT, load_module

pytest.importorskip("colabdesign")
pytest.importorskip("haiku")
pytest.importorskip("nudgempnn")
jnp = pytest.importorskip("jax.numpy")

from colabdesign.mpnn import mk_mpnn_model

#: Chain A of the example target, cut in two so the fixture has a real protein
#: backbone on both sides of a real contact interface.
SPLIT_AT = 60
BATCH = 8


@pytest.fixture(scope="module")
def nm():
    """The package: axes, kernels and the install path in one namespace."""
    import nudgempnn
    import nudgempnn.sampler

    class _Facade:
        def __getattr__(self, name):
            for mod in (nudgempnn.sampler, nudgempnn):
                if hasattr(mod, name):
                    return getattr(mod, name)
            raise AttributeError(name)

    return _Facade()


@pytest.fixture(scope="module")
def biased_model_cls():
    from nudgempnn.sampler import mk_biased_mpnn_model

    return mk_biased_mpnn_model


@pytest.fixture(scope="module")
def complex_pdb(tmp_path_factory):
    """A two-chain PDB: residues below ``SPLIT_AT`` stay chain A, the rest
    become chain B and stand in for the binder."""
    src = os.path.join(REPO_ROOT, "example", "PDL1.pdb")
    if not os.path.exists(src):
        pytest.skip(f"missing fixture {src}")
    out = tmp_path_factory.mktemp("mpnn") / "two_chain.pdb"
    with open(src) as fh, open(out, "w") as wh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                resi = int(line[22:26])
                chain = "A" if resi < SPLIT_AT else "B"
                line = line[:21] + chain + line[22:]
            wh.write(line)
    return str(out)


def _prep(model, complex_pdb, rm_aa="C"):
    model.prep_inputs(pdb_filename=complex_pdb, chain="A,B", fix_pos="A", rm_aa=rm_aa)
    return model


def _sample(model, seed=0, batch=BATCH):
    model.set_seed(seed)
    return model.sample(temperature=0.1, num=1, batch=batch)


def _binder_seqs(out):
    return [s.split("/")[-1] for s in out["seq"]]


# ---------------------------------------------------------------------------
# Bit-for-bit parity: what makes a control arm a control
# ---------------------------------------------------------------------------


def test_the_patched_sampler_reproduces_the_stock_one_bit_for_bit(
        complex_pdb, biased_model_cls):
    """No motif set, no composition bias: the vendored sampler must be the stock
    computation, down to the sampled one-hot and the logits."""
    stock = _sample(_prep(mk_mpnn_model(seed=0), complex_pdb), seed=0)
    patched = _sample(_prep(biased_model_cls(seed=0), complex_pdb), seed=0)

    assert np.array_equal(stock["S"], patched["S"])
    assert np.array_equal(stock["logits"], patched["logits"])
    assert np.array_equal(stock["decoding_order"], patched["decoding_order"])
    assert list(stock["seq"]) == list(patched["seq"])


def _assert_identical(got, reference):
    assert np.array_equal(got["S"], reference["S"])
    assert np.array_equal(got["logits"], reference["logits"])
    assert np.array_equal(got["decoding_order"], reference["decoding_order"])
    assert list(got["seq"]) == list(reference["seq"])
    assert np.array_equal(got["score"], reference["score"])


def test_zero_weight_composition_axes_reproduce_stock_sampling_bit_for_bit(
        complex_pdb, nm):
    """The shipped default, through this repository's adapter: nothing named,
    so the stock model is selected and neither installer writes anything."""
    reference = _sample(_prep(mk_mpnn_model(seed=1), complex_pdb), seed=1)

    # loaded standalone: src/design/__init__.py reaches PyRosetta
    adapter = load_module("nudgempnn_bias")
    axes = adapter.axes_from_settings(lambda k, d: d)
    assert axes == []
    model = nm.make_mpnn_model(axes=axes, motif_arrays=None, seed=1)
    assert type(model) is mk_mpnn_model
    biased = _prep(model, complex_pdb)
    assert nm.apply_composition_bias(biased, axes) is None
    assert nm.apply_band_bias(biased, axes) is None
    _assert_identical(_sample(biased, seed=1), reference)


def test_zero_weight_bands_on_the_patched_sampler_reproduce_stock_sampling(
        complex_pdb, nm, biased_model_cls):
    """The other half of the same guarantee: the patched sampler, with the band
    hook available and every band at weight 0."""
    reference = _sample(_prep(mk_mpnn_model(seed=12), complex_pdb), seed=12)

    model = _prep(biased_model_cls(seed=12), complex_pdb)
    axes = [nm.BiasAxis("charge", 0.0, mask="non_interface", mode="band",
                           target=(-6.0, 0.0))]
    assert nm.apply_band_bias(model, axes) is None
    assert model._band is None
    _assert_identical(_sample(model, seed=12), reference)


def test_zero_weight_motifs_reproduce_stock_sampling_bit_for_bit(
        complex_pdb, nm, biased_model_cls):
    reference = _sample(_prep(mk_mpnn_model(seed=2), complex_pdb), seed=2)
    arrays = nm.build_motif_arrays(nm.resolve_motifs(
        {"deamidation": 0.0, "isomerisation": 0.0, "glycosylation": 0.0}))
    assert arrays is None
    model = _prep(biased_model_cls(seed=2), complex_pdb).set_motif_bias(arrays)
    _assert_identical(_sample(model, seed=2), reference)


# ---------------------------------------------------------------------------
# The per-position bias moves composition where the mask is on
# ---------------------------------------------------------------------------


def _masks(nm, model, binder_len):
    return nm.backbone_weights(model, design_len=binder_len)


def test_a_hydrophobic_penalty_moves_composition_only_where_the_mask_is_on(
        complex_pdb, nm):
    """The whole point of the mask. A large penalty at exposed non-interface
    positions must change what is sampled there and leave the interface and the
    core alone."""
    control = _prep(mk_mpnn_model(seed=3), complex_pdb)
    binder_len = int(control._lengths[-1])
    weights = _masks(nm, control, binder_len)
    open_surface = (weights["interface"] < 0.05) & (weights["exposure"] > 0.5)
    interface = weights["interface"] > 0.95
    core = weights["exposure"] < 0.05
    assert open_surface.sum() >= 5 and interface.sum() >= 5 and core.sum() >= 5

    treated = _prep(mk_mpnn_model(seed=3), complex_pdb)
    nm.apply_composition_bias(
        treated, [nm.BiasAxis("hydrophobicity", 8.0, mask="exposed_non_interface")])

    apolar = set("ACFGILMPVWY")

    def fraction(out, sel):
        seqs = _binder_seqs(out)
        return np.mean([[aa in apolar for aa in np.array(list(s))[sel]] for s in seqs])

    before = _sample(control, seed=3)
    after = _sample(treated, seed=3)

    assert fraction(after, open_surface) < fraction(before, open_surface) - 0.05
    assert abs(fraction(after, interface) - fraction(before, interface)) < 0.05
    assert abs(fraction(after, core) - fraction(before, core)) < 0.05


def _net(out):
    """Mean net charge of the sampled binders, on formal charges."""
    return np.mean([sum({"K": 1, "R": 1, "D": -1, "E": -1}.get(a, 0) for a in s)
                    for s in _binder_seqs(out)])


def _install_band(nm, model, axes):
    """Install the running band, and assert it actually went in."""
    arrays = nm.apply_band_bias(model, axes)
    assert arrays is not None
    return arrays


def _banded(nm, biased_model_cls, complex_pdb, seed, target, weight=6.0,
            incoming=None):
    """A prepped model carrying one running charge band.

    ``incoming`` replaces the binder residues of ``_inputs["S"]`` — the sequence
    the backbone arrives with — so a test can vary it independently of the
    backbone.
    """
    axes = [nm.BiasAxis("charge", weight, mask="non_interface", mode="band",
                           target=target)]
    model = _prep(biased_model_cls(seed=seed), complex_pdb)
    if incoming is not None:
        binder_len = int(model._lengths[-1])
        model._inputs["S"][-binder_len:] = nm.RESTYPES.index(incoming)
    _install_band(nm, model, axes)
    return model


def test_a_charge_band_moves_the_binder_net_charge_toward_the_band(
        complex_pdb, nm, biased_model_cls):
    control = _prep(mk_mpnn_model(seed=4), complex_pdb)
    treated = _banded(nm, biased_model_cls, complex_pdb, 4, (-40.0, -25.0))
    assert _net(_sample(treated, seed=4)) < _net(_sample(control, seed=4)) - 1.0


def test_the_band_is_blind_to_the_sequence_the_backbone_arrives_with(
        complex_pdb, nm, biased_model_cls):
    """The defect, stated as a test. ProteinMPNN predicts a sequence from
    backbone coordinates and does not carry the incoming sequence forward, so
    two designs with the same backbone and wildly different incoming charge must
    sample identically under the same band — bit for bit, not on average.

    Reading the band off the incoming sequence made these two differ: at all
    lysine the aggregate reads about +55 e and at all aspartate about -55 e, on
    a band of (-6, 0)."""
    basic = _banded(nm, biased_model_cls, complex_pdb, 13, (-6.0, 0.0),
                    incoming="K")
    acidic = _banded(nm, biased_model_cls, complex_pdb, 13, (-6.0, 0.0),
                     incoming="D")
    binder_len = int(basic._lengths[-1])
    assert binder_len >= 20, "fixture binder too short for the charge spread"
    _assert_identical(_sample(basic, seed=13), _sample(acidic, seed=13))


def test_the_band_is_measured_on_what_is_decoded_not_on_what_arrived(
        complex_pdb, nm, biased_model_cls):
    """The other side of the same fix. With the incoming sequence pinned at all
    lysine, a band placed around where ProteinMPNN actually decodes has almost
    nothing to correct, while one placed well below it pulls the charge down.
    Read off the incoming sequence both bands would be violated by about +55 e
    and both would push equally hard."""
    control = _prep(mk_mpnn_model(seed=14), complex_pdb)
    decoded = _net(_sample(control, seed=14))

    on_target = _banded(nm, biased_model_cls, complex_pdb, 14,
                        (decoded - 4.0, decoded + 4.0), incoming="K")
    below = _banded(nm, biased_model_cls, complex_pdb, 14,
                    (decoded - 30.0, decoded - 20.0), incoming="K")

    assert abs(_net(_sample(on_target, seed=14)) - decoded) < 2.0
    assert _net(_sample(below, seed=14)) < decoded - 4.0


def _incoming_pi(nm, model):
    """pI of the sequence the backbone arrives with — what the band is read
    against, since a static matrix has no view of what will be sampled."""
    binder_len = int(model._lengths[-1])
    S = np.asarray(model._inputs["S"], np.int32)[-binder_len:]
    counts = np.eye(21, dtype=np.float32)[np.clip(S, 0, 20)][:, :20].sum(0)
    return nm.isoelectric_point(counts)


def _sampled_pis(nm, out):
    idx = {a: i for i, a in enumerate(nm.RESTYPES)}
    values = []
    for s in _binder_seqs(out):
        counts = np.zeros(20, np.float32)
        for aa in s:
            counts[idx[aa]] += 1
        values.append(nm.isoelectric_point(counts))
    return np.array(values)


def test_a_pi_repel_band_fires_only_when_the_incoming_pi_is_inside_it(
        complex_pdb, nm):
    """Net charge and pI are the two axes with the most headroom, and pI is the
    one the spec had to grow a separate aggregate for: it is banded on the
    titration curve but pushed along the charge vector.

    Both halves of ``repel_band`` matter. Outside the band the axis has nothing
    to do and must be exactly inert; inside it, it must move the design out.
    Bands are set relative to the fixture's own incoming pI so the test does not
    depend on what that happens to be.
    """
    control = _prep(mk_mpnn_model(seed=10), complex_pdb)
    incoming = _incoming_pi(nm, control)
    reference = _sample(control, seed=10)

    def axis(low, high):
        return nm.BiasAxis("charge", 8.0, mask="non_interface",
                              mode="repel_band", aggregate="pi",
                              target=(low, high), scale=1.0, prefer="low")

    # band well above the incoming pI: nothing to escape, nothing written
    outside = _prep(mk_mpnn_model(seed=10), complex_pdb)
    assert nm.apply_composition_bias(outside, [axis(incoming + 1.0,
                                                       incoming + 2.0)]) is None
    assert np.array_equal(_sample(outside, seed=10)["S"], reference["S"])

    # band containing the incoming pI: pushed down and out
    inside = _prep(mk_mpnn_model(seed=10), complex_pdb)
    assert nm.apply_composition_bias(inside, [axis(incoming - 3.0,
                                                      incoming + 0.5)]) is not None
    before = _sampled_pis(nm, reference)
    after = _sampled_pis(nm, _sample(inside, seed=10))
    assert after.mean() < before.mean() - 0.5


# ---------------------------------------------------------------------------
# Composition with the biases ColabDesign already writes into the same input
# ---------------------------------------------------------------------------


def test_an_omitted_residue_stays_omitted_under_an_opposing_bias(
        complex_pdb, nm, biased_model_cls):
    """The charge band is pushed hard enough that aspartate carries a positive
    bias, while ``rm_aa`` carries -1e6 on the same column. The omission has to
    win. ``rm_aa`` is in the static ``bias`` input and the band is added inside
    the decode loop, so this is also what pins the two together."""
    axes = [nm.BiasAxis("charge", 20.0, mask="all", mode="band",
                           target=(25.0, 40.0))]
    model = _prep(biased_model_cls(seed=5), complex_pdb, rm_aa="C,D")
    _install_band(nm, model, axes)
    seqs = _binder_seqs(_sample(model, seed=5))
    assert not any("D" in s for s in seqs)
    assert not any("C" in s for s in seqs)


def test_fixed_positions_are_unchanged_by_the_composition_bias(complex_pdb, nm):
    """Chain A is pinned by ``fix_pos``; a large bias must not move it."""
    model = _prep(mk_mpnn_model(seed=6), complex_pdb)
    target_len = int(model._lengths[0])
    native = "".join(_sample(model, seed=6)["seq"][0].split("/")[0])

    biased = _prep(mk_mpnn_model(seed=6), complex_pdb)
    nm.apply_composition_bias(
        biased, [nm.BiasAxis("hydrophobicity", 50.0, mask="all")])
    for seq in _sample(biased, seed=6)["seq"]:
        assert seq.split("/")[0] == native
    assert len(native) == target_len


# ---------------------------------------------------------------------------
# The context-aware hook, on real samples
# ---------------------------------------------------------------------------


def test_the_motif_bias_reduces_liability_motifs_in_sampled_sequences(
        complex_pdb, nm, biased_model_cls):
    control = _prep(biased_model_cls(seed=7), complex_pdb)
    treated = _prep(biased_model_cls(seed=7), complex_pdb).set_motif_bias(
        nm.build_motif_arrays(nm.resolve_motifs(
            {"deamidation": 6.0, "isomerisation": 6.0, "glycosylation": 6.0})))

    motifs = nm.resolve_motifs({"deamidation": 1.0, "isomerisation": 1.0,
                                "glycosylation": 1.0})

    def total(out):
        return np.mean([sum(nm.count_motifs(s, motifs).values())
                        for s in _binder_seqs(out)])

    before = total(_sample(control, seed=7))
    after = total(_sample(treated, seed=7))
    assert before > 0, "fixture produced no motifs to remove"
    assert after < before


def test_the_motif_bias_does_not_reach_across_the_chain_junction(
        complex_pdb, nm, biased_model_cls):
    """Chain A is pinned by ``fix_pos``, so the residue before the junction is
    fixed and a motif read across the junction could only be avoided by changing
    the binder's first residue. Indexing the concatenated chains flat therefore
    showed up as the binder's first two positions moving several times as often
    as the rest; they must now move no more often than the rest.
    """
    batch = 40
    control = _prep(biased_model_cls(seed=11), complex_pdb)
    treated = _prep(biased_model_cls(seed=11), complex_pdb).set_motif_bias(
        nm.build_motif_arrays(nm.resolve_motifs(
            {"deamidation": 20.0, "isomerisation": 20.0, "glycosylation": 20.0})))

    before = np.array([list(s) for s in
                       _binder_seqs(_sample(control, seed=11, batch=batch))])
    after = np.array([list(s) for s in
                      _binder_seqs(_sample(treated, seed=11, batch=batch))])
    changed = (before != after).mean(0)

    junction, elsewhere = changed[:2].mean(), changed[2:].mean()
    assert changed[2:].max() > 0.1, "the motif bias moved nothing; nothing to compare"
    assert junction <= elsewhere + 0.05, (
        f"binder positions 0-1 change at {changed[:2]}, the rest at {elsewhere:.3f}")


def test_both_hooks_can_be_used_together(complex_pdb, nm, biased_model_cls):
    model = _prep(biased_model_cls(seed=8), complex_pdb).set_motif_bias(
        nm.build_motif_arrays(nm.resolve_motifs({"deamidation": 5.0})))
    nm.apply_composition_bias(
        model, [nm.BiasAxis("hydrophobicity", 4.0, mask="exposed_non_interface")])
    seqs = _binder_seqs(_sample(model, seed=8))
    assert len(seqs) == BATCH
    assert all(len(s) == len(seqs[0]) for s in seqs)


# ---------------------------------------------------------------------------
# The wiring the pipeline actually calls
# ---------------------------------------------------------------------------


#: The imports the pipeline actually makes, and the sampler choice each term
#: forces. Runs in a subprocess because ``tests/unit/test_refactor_parity``
#: stubs ``src`` into ``sys.modules`` at collection time.
_WIRING_CHECK = """
import sys
sys.path.insert(0, {root!r})
from colabdesign.mpnn import mk_mpnn_model
from src.design import nudgempnn_bias as nb

# nothing named: no axes, no motif kernel, the stock sampler
get = lambda k, d: {{"nudgempnn_terms": ""}}.get(k, d)
assert nb.terms_from_settings(get) == []
assert nb.axes_from_settings(get) == []
assert nb.build_motif_arrays_from_settings(get) is None
assert type(nb.make_mpnn_model(None, axes=[], seed=9)) is mk_mpnn_model

# the static pair: axes at the measured weights, still the stock sampler
get = lambda k, d: {{"nudgempnn_terms": "hyd,ox"}}.get(k, d)
axes = nb.axes_from_settings(get)
assert [a.name for a in axes] == ["hyd", "ox"], axes
assert [a.weight for a in axes] == [3.0, 3.0], axes
assert type(nb.make_mpnn_model(None, axes=axes, seed=9)) is mk_mpnn_model

# a motif class: the kernel is built and the model is the patched one
get = lambda k, d: {{"nudgempnn_terms": "mot"}}.get(k, d)
arrays = nb.build_motif_arrays_from_settings(get)
assert arrays is not None
assert nb.make_mpnn_model(arrays, axes=[], seed=9)._motif is arrays

# a charge band needs the patched sampler even with no motif set
get = lambda k, d: {{"nudgempnn_terms": "chg"}}.get(k, d)
charged = nb.axes_from_settings(get)
assert [a.weight for a in charged] == [1.0], charged
assert hasattr(nb.make_mpnn_model(None, axes=charged, seed=9), "set_band_bias")

# esm has no measured weight, so asking for it without one is refused
get = lambda k, d: {{"nudgempnn_terms": "esm"}}.get(k, d)
try:
    nb.axes_from_settings(get, mpnn_model=object())
except ValueError as exc:
    assert "no measured weight" in str(exc), exc
else:
    raise AssertionError("a weightless esm term was accepted")

# a misspelled term is refused rather than silently switching nothing on
get = lambda k, d: {{"nudgempnn_terms": "hdy"}}.get(k, d)
try:
    nb.terms_from_settings(get)
except ValueError as exc:
    assert "unknown term" in str(exc), exc
else:
    raise AssertionError("a misspelled term was accepted")
"""


def test_the_pipeline_entry_points_resolve():
    import subprocess

    # The subprocess imports `src`, whose package __init__ reaches
    # src/design/binder_designer.py and PyRosetta. PyRosetta is licensed and not on
    # PyPI, so this check runs in the container and skips on a plain interpreter.
    pytest.importorskip("pyrosetta")

    proc = subprocess.run(
        [sys.executable, "-c", _WIRING_CHECK.format(root=REPO_ROOT)],
        cwd=REPO_ROOT, capture_output=True, text=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu"))
    assert proc.returncode == 0, proc.stderr[-3000:]
