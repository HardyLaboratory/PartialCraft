"""Shared fixtures for the ESM-2 tests.

``src/__init__.py`` imports pandas, pyrosetta and the rest of the BindCraft
stack, which the ESM-2 modules do not need. These tests therefore load
``src/design/esm2_jax.py`` and friends through a synthetic package so relative
imports still resolve, without executing ``src/__init__.py``.
"""

import importlib.util
import os
import sys
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN_DIR = os.path.join(REPO_ROOT, "src", "design")

#: The vendored ProteinMPNN package. Its ``motif_bias`` module is deliberately
#: free of ColabDesign imports so it can be loaded the same way.
MPNN_DIR = os.path.join(REPO_ROOT, "src", "custom_design", "colabdesign", "mpnn")

#: Where converted weights live. Override for a non-default conversion.
WEIGHTS_DIR = os.environ.get("BINDCRAFT_ESM2_DIR",
                             os.path.join(REPO_ROOT, "params", "esm2_jax"))

#: Small checkpoint used for the parity tests; 8M keeps them fast.
TEST_MODEL = os.environ.get("BINDCRAFT_ESM2_TEST_MODEL", "esm2_t6_8M_UR50D")

_PKG = "_esm_under_test"
_MPNN_PKG = "_mpnn_under_test"


def _load_package(name, directory):
    """Expose a directory of modules as an importable package, once per session."""
    if name in sys.modules:
        return sys.modules[name]
    pkg = types.ModuleType(name)
    pkg.__path__ = [directory]
    sys.modules[name] = pkg
    return pkg


def _load_from(pkg_name, directory, name):
    _load_package(pkg_name, directory)
    full = f"{pkg_name}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, os.path.join(directory, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def load_module(name):
    """Import ``src/design/<name>.py`` as ``_esm_under_test.<name>``."""
    return _load_from(_PKG, DESIGN_DIR, name)


def load_mpnn_module(name):
    """Import ``src/custom_design/colabdesign/mpnn/<name>.py`` standalone."""
    return _load_from(_MPNN_PKG, MPNN_DIR, name)


class FakeAFModel:
    """A ColabDesign binder design model, reduced to what a loss term touches.

    Copied from ``colabdesign.af.model._get_model``: ``inputs["seq"]`` is set
    from the sequence, ``pre`` callbacks run first with signature-filtered
    kwargs, ``loss`` callbacks run afterwards and their dicts are merged, and
    the total is ``sum(v * weights[k])``.

    ``outputs`` is supplied by the caller rather than by AlphaFold2, so a term
    that reads ``structure_module`` or ``distogram`` can be exercised without
    500 MB of parameters and a CPU forward pass. The zero-weight parity tests
    differentiate through this function, which is what determines the
    optimiser step and therefore the trajectory.
    """

    def __init__(self, target_len=40, binder_len=45, hotspot=None):
        import numpy as np

        self._target_len = target_len
        self._binder_len = binder_len
        self._len = binder_len
        L = target_len + binder_len
        self._inputs = {
            "residue_index": np.arange(L),
            "asym_id": np.concatenate([np.zeros(target_len), np.ones(binder_len)]),
        }
        self._callbacks = {"model": {"pre": [], "loss": [], "post": []}}
        self.opt = {"weights": {}}
        if hotspot is not None:
            self.opt["hotspot"] = np.asarray(hotspot, dtype=np.int32)

    def _model(self, outputs, seq, inputs=None):
        from inspect import signature

        import jax

        inputs = dict(self._inputs if inputs is None else inputs)
        inputs["seq"] = seq
        for fn in self._callbacks["model"]["pre"]:
            args = {"inputs": inputs, "opt": self.opt, "seq": seq,
                    "key": jax.random.PRNGKey(0)}
            fn(**{k: args[k] for k in signature(fn).parameters})

        losses = {}
        for fn in self._callbacks["model"]["loss"]:
            args = {"inputs": inputs, "outputs": outputs, "opt": self.opt,
                    "seq": seq, "key": jax.random.PRNGKey(1)}
            losses.update(fn(**{k: args[k] for k in signature(fn).parameters}))

        w = self.opt["weights"]
        total = sum(v * w[k] if k in w else v for k, v in losses.items())
        return total, losses


def fake_complex(target_len=40, binder_len=45, seed=0, gap=17.0):
    """AF2-shaped ``outputs`` and a ``seq`` dict for a two-chain complex.

    Two compact random globules placed ``gap`` apart, so the interface mask,
    the burial counts and the contact map are all non-trivial. Returns
    ``(outputs, seq, ca)`` with ``ca`` the raw CA positions of the whole
    complex, for tests that check geometry directly.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    rng = np.random.default_rng(seed)
    pt = rng.normal(0, 5.5, (target_len, 3)).astype(np.float32)
    pb = (rng.normal(0, 5.5, (binder_len, 3)).astype(np.float32)
          + np.array([gap, 0, 0], np.float32))
    ca = np.concatenate([pt, pb], 0)
    L = ca.shape[0]

    xyz = np.zeros((L, 37, 3), np.float32)
    xyz[:, 0] = ca + rng.normal(0, 0.45, ca.shape)          # N
    xyz[:, 1] = ca                                           # CA
    xyz[:, 2] = ca + rng.normal(0, 0.45, ca.shape)          # C
    xyz[:, 3] = ca + rng.normal(0, 0.45, ca.shape)          # CB
    xyz[:, 4] = ca + rng.normal(0, 0.45, ca.shape)          # O

    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    bins = np.append(0, np.linspace(2.3125, 21.6875, 63))
    logits = -((bins[None, None, :] - d[..., None]) ** 2) / 2.0
    outputs = {"structure_module": {"final_atom_positions": jnp.asarray(xyz)},
               "distogram": {"logits": jnp.asarray(logits.astype(np.float32))}}

    x = jax.random.normal(jax.random.PRNGKey(seed + 100), (1, L, 20))
    soft = jax.nn.softmax(x)
    seq = {"input": x, "logits": x, "pssm": soft, "soft": soft,
           "pseudo": soft, "hard": jax.nn.one_hot(soft.argmax(-1), 20)}
    return outputs, seq, jnp.asarray(ca)


@pytest.fixture(scope="session")
def esm2_jax():
    return load_module("esm2_jax")


@pytest.fixture(scope="session")
def esm2_weights():
    return load_module("esm2_weights")


@pytest.fixture(scope="session")
def esm_loss():
    return load_module("esm_loss")


@pytest.fixture(scope="session")
def weights_available():
    return os.path.exists(os.path.join(WEIGHTS_DIR, f"{TEST_MODEL}.npz"))


@pytest.fixture(scope="session")
def params(esm2_weights, weights_available):
    """Converted parameters for :data:`TEST_MODEL`, or skip."""
    if not weights_available:
        pytest.skip(
            f"no converted weights for {TEST_MODEL} in {WEIGHTS_DIR}; run "
            f"tools/convert_esm2_weights.py --model {TEST_MODEL} --out-dir {WEIGHTS_DIR}"
        )
    return esm2_weights.load_esm2_params(TEST_MODEL, weights_dir=WEIGHTS_DIR, dtype="float32")


@pytest.fixture(scope="session")
def torch_reference():
    """The fair-esm model + batch converter, or skip if torch/esm are absent.

    Deliberately an optional dependency: the container that runs BindCraft has
    neither, and the JAX implementation must not need them. These tests are
    what gets run in the *conversion* environment, where both exist.
    """
    torch = pytest.importorskip("torch")
    esm = pytest.importorskip("esm")
    model, alphabet = esm.pretrained.load_model_and_alphabet(TEST_MODEL)
    model.eval()
    return torch, model, alphabet, alphabet.get_batch_converter()


#: A few sequences with different lengths and compositions. The long one
#: matters: the rotary-embedding bug this suite was built to catch grew with
#: sequence position and was invisible on short inputs.
TEST_SEQUENCES = {
    "short": "MKTAYIAKQRQISFVKSHFSRQ",
    "designed_binder": "SLEELRERLLKLAEEAKRLAEELKRRGDPEAIRLLEEAVRLLEEAARLLGG",
    "ubiquitin_linker": (
        "GGGGSGGGGSGGGGSMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDG"
        "RTLSDYNIQKESTLHLVLRLRGG"
    ),
    "poly_ala": "A" * 60,
}
