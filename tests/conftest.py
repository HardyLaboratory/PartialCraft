"""Shared fixtures.

``src/__init__.py`` imports pandas, pyrosetta and the rest of the BindCraft
stack, which most modules under test do not need. These tests therefore load
individual modules out of ``src/design`` through a synthetic package, so
relative imports still resolve without executing ``src/__init__.py``.
"""

import importlib.util
import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN_DIR = os.path.join(REPO_ROOT, "src", "design")

_PKG = "_module_under_test"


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
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # A half-executed module left in sys.modules is handed to the next test as a
        # module missing most of its names, which reports a missing dependency as an
        # AttributeError on whichever function that test happened to call.
        del sys.modules[full]
        raise
    return module


def load_module(name):
    """Import ``src/design/<name>.py`` as ``_esm_under_test.<name>``."""
    return _load_from(_PKG, DESIGN_DIR, name)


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
