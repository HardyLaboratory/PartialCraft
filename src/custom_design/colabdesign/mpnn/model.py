"""ProteinMPNN model wired to the patched sampler in ``sample.py``.

ColabDesign is installed in the container, and its ProteinMPNN weights (four
6.6 MB pickles per weight set) live inside the installed package, so the whole
``colabdesign.mpnn`` package cannot be vendored into this tree. What is vendored
is the one file the patch touches — ``sample.py`` — and everything else is
imported from the installed package.

:class:`mk_biased_mpnn_model` is :class:`colabdesign.mpnn.model.mk_mpnn_model`
with the haiku module rebuilt from a ``ProteinMPNN`` subclass whose ``sample``
comes from the vendored file. The subclass sets ``__name__`` back to
``ProteinMPNN`` because haiku derives parameter scopes from the class name, and
every key in the released checkpoint is prefixed ``protein_mpnn/``.

With no motif set, the model takes the same code path as the stock one;
``tests/test_mpnn_sampler_parity.py`` checks that the sampled sequences are
identical bit for bit.
"""

import haiku as hk
from colabdesign.mpnn.model import mk_mpnn_model
from colabdesign.mpnn.modules import ProteinMPNN, RunModel

from .sample import mpnn_sample as _patched_sample


class BiasedProteinMPNN(ProteinMPNN):
    """``ProteinMPNN`` with the context-aware bias hook in its decode loop."""

    sample = _patched_sample.sample


# haiku names parameter scopes after the class; the checkpoint expects
# "protein_mpnn/...", so the subclass must not rename them.
BiasedProteinMPNN.__name__ = "ProteinMPNN"
BiasedProteinMPNN.__qualname__ = "ProteinMPNN"


class BiasedRunModel(RunModel):
    """``RunModel`` built from :class:`BiasedProteinMPNN`."""

    def __init__(self, config):
        self.config = config

        def _forward_score(inputs):
            return BiasedProteinMPNN(**self.config).score(inputs)

        self.score = hk.transform(_forward_score).apply

        def _forward_sample(inputs):
            return BiasedProteinMPNN(**self.config).sample(inputs)

        self.sample = hk.transform(_forward_sample).apply


class mk_biased_mpnn_model(mk_mpnn_model):
    """``mk_mpnn_model`` that accepts the two biases read inside the decode loop.

    Call :meth:`set_motif_bias` with the arrays from
    ``motif_bias.build_motif_arrays`` or :meth:`set_band_bias` with the arrays
    from ``band_bias.build_band_arrays``, and every later ``sample`` /
    ``sample_parallel`` applies them. Call either with ``None`` to go back to
    stock sampling on that hook.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        params = self._model.params
        self._model = BiasedRunModel(self._model.config)
        self._model.params = params
        self._setup()
        self._motif = None
        self._band = None

    def set_motif_bias(self, motif):
        """Install (or clear, with ``None``) the context-aware motif bias."""
        self._motif = motif
        return self

    def set_band_bias(self, band):
        """Install (or clear, with ``None``) the running-aggregate band bias."""
        self._band = band
        return self

    def sample_parallel(self, batch=10, temperature=0.1, rescore=False, **kwargs):
        if self._motif is not None:
            kwargs.setdefault("motif", self._motif)
        if self._band is not None:
            kwargs.setdefault("band", self._band)
        return super().sample_parallel(batch, temperature, rescore, **kwargs)
