"""Save and restore a trajectory between design stages, so a preempted run continues.

A trajectory is a sequence of optimisation stages over the same model object. Nothing is written
until it finishes, so a job killed part-way loses all of it. On a preemptible queue that is the
dominant cost.

The state captured is everything a stage mutates: the sequence parameters, the optimiser state, the
step counter, the options, the inputs, the best-so-far, and both generators a stage draws from
(the model's jax key and numpy's global state). Restoring it into a freshly
built model reproduces the next step exactly -- verified by taking one step from a live model and
one from a restored model and comparing the loss and the predicted CA coordinates, which agreed to
0.

Off unless PDJ_TRAJ_CHECKPOINT_DIR is set, so the default behaviour is unchanged.
"""
import contextlib
import os
import pickle

import jax.numpy as jnp
import numpy as np
from colabdesign.shared.utils import Key

# Everything a design stage mutates on the model.
_STATE_ATTRS = ("_params", "_state", "opt", "_k", "_inputs")

#: Bumped whenever the set of loss terms a trajectory registers changes. A blob written
#: before a change carries an ``opt["weights"]`` missing the keys the new code
#: registers, and the model sums an unweighted key at weight 1.0 -- so a term meant to
#: run at 0.05 would run at 1.0. Discarding across the boundary costs one restarted
#: trajectory; honouring it silently costs the trajectory's result.
_FORMAT = 2

# Stage names each design algorithm checkpoints at.
STAGES = {
    "4stage": ("logits", "logits_extra", "soft", "hard", "pssm_semigreedy"),
    "pssm_semigreedy": ("soft", "semigreedy"),
}


class TrajectoryCheckpoint:
    """Stage-level checkpoint for one trajectory. A no-op when no directory is configured."""

    def __init__(self, design_name, directory=None):
        self.name = design_name
        directory = directory or os.environ.get("PDJ_TRAJ_CHECKPOINT_DIR", "")
        self.path = os.path.join(directory, f"{design_name}.ckpt") if directory else None
        self.completed = []
        if self.path:
            os.makedirs(directory, exist_ok=True)

    @property
    def enabled(self):
        return self.path is not None

    def restore(self, model):
        """Load a checkpoint into the model. Returns the stages already completed."""
        if not self.enabled or not os.path.exists(self.path):
            return []
        try:
            with open(self.path, "rb") as fh:
                blob = pickle.load(fh)
            if blob.get("format") != _FORMAT:
                raise ValueError(
                    f"format {blob.get('format')!r}, this build writes {_FORMAT!r}")
            state = {a: blob[a] for a in _STATE_ATTRS}
            rng, best, seq_logits, aux = blob["rng"], blob["best"], blob["seq_logits"], blob["aux"]
            completed = list(blob["completed"])
        except Exception as e:
            # The checkpoint directory outlives the pipeline version that wrote it, so a file here
            # may have been written by code that stored a different set of attributes. Drop it and
            # run the trajectory from the start; anything else fails the batch on stale state.
            print(f"[checkpoint] discarding unreadable {self.path}: {e}")
            self.clear()
            return []
        # The loss weights are not checkpoint state. `opt` carries opt["weights"], which
        # _register_loss_terms has already written from this run's advanced settings, so
        # restoring `opt` wholesale replaced them with whatever the blob was written
        # under. Two arms of a comparison that share a checkpoint directory -- which a
        # pinned `run_seed` makes easy, because both produce the same design_name -- then
        # ran stages two onwards on the first arm's weights. _FORMAT guards a changed
        # *set* of weight keys, not changed values, so nothing noticed.
        if "opt" in state and isinstance(state["opt"], dict) and "weights" in state["opt"]:
            live_weights = getattr(model, "opt", {}).get("weights")
            if live_weights is not None:
                state["opt"] = {**state["opt"], "weights": dict(live_weights)}

        for attr, value in state.items():
            setattr(model, attr, value)
        model.key = Key(key=jnp.asarray(rng)).get
        # The jax key above is not the only generator a stage draws from: with
        # sample_models true -- which every shipped config sets -- colabdesign picks
        # the AlphaFold2 model for each step with np.random.choice, off numpy's global
        # generator. Without this a resumed trajectory designs against a different
        # sequence of models from the resume point on, and the semi-greedy stage
        # mutates different positions.
        if blob.get("np_rng") is not None:
            np.random.set_state(blob["np_rng"])
        model._tmp["best"] = best
        # Only the semi-greedy stage reads seq_logits, and only the soft stage before it sets one,
        # so None here means the checkpoint predates that stage.
        if seq_logits is not None:
            model._tmp["seq_logits"] = seq_logits
        # The semi-greedy stage takes its starting sequence from aux when the attribute is present
        # and from the raw parameters when it is not, so restoring it is what keeps a resumed stage
        # on the same sequence. None means no design step had run when the checkpoint was written.
        if aux is not None:
            model.aux = aux
        self.completed = completed
        print(f"[checkpoint] resumed {self.name} after {self.completed} at step {blob['_k']}")
        return self.completed

    def done(self, stage):
        return stage in self.completed

    def save(self, model, stage):
        """Record that `stage` finished, with the state it left behind."""
        if not self.enabled:
            return
        if stage not in self.completed:
            self.completed.append(stage)
        blob = {a: getattr(model, a) for a in _STATE_ATTRS}
        blob["rng"] = model.key.__self__.key     # model.key is the bound .get of a Key instance
        blob["best"] = model._tmp["best"]
        blob["seq_logits"] = model._tmp.get("seq_logits")
        blob["aux"] = getattr(model, "aux", None)
        blob["completed"] = self.completed
        blob["np_rng"] = np.random.get_state()
        blob["format"] = _FORMAT
        # The pid keeps the temp file private. A shared ".tmp" let two jobs on the same
        # design truncate and interleave into one file, so os.replace installed a splice
        # of two pickles -- and restore() calls clear() on any read failure, which then
        # deleted a checkpoint another job was still maintaining.
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:                 # written aside then renamed, so a checkpoint
            pickle.dump(blob, fh)                   # is never half-written when a job is killed
        os.replace(tmp, self.path)
        print(f"[checkpoint] {self.name}: saved after {stage}")

    def clear(self):
        """Drop the checkpoint once the trajectory is finished."""
        if self.enabled and os.path.exists(self.path):
            with contextlib.suppress(OSError):
                os.remove(self.path)
