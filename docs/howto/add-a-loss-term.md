# Add a loss term

A loss term is a function of AlphaFold2's outputs that returns a named scalar. This is what
it takes to add one.

## The shape of a term

```python
def add_my_loss(af_model, weight=0.0, eps=1e-4):
    """One line on what it measures, then what it cannot do."""

    def loss_fn(inputs, outputs):
        xyz = outputs["structure_module"]["final_atom_positions"]
        ...
        return {"my_loss": value}

    af_model._callbacks["model"]["loss"].append(loss_fn)
    af_model.opt["weights"]["my_loss"] = weight
```

The key in the returned dict is the name the weight is looked up under and the name the
design loop logs. Registering at weight 0 computes and records the value without steering
anything, which is what every `use_X_metric` switch does.

## Four things that are easy to get wrong

**Frames.** `outputs["structure_module"]["final_atom_positions"]` is AlphaFold2's own
frame. Coordinates taken from the input PDB are in the input's frame. Distances are
invariant only within one frame, so mixing them adds a constant offset no optimisation can
reduce. `_static_frame_mapper` in `src/design/loss_functions.py` Kabsch-superimposes the
input's kept-target CAs onto the predicted ones and treats the transform as a constant.

**Cutoffs.** A term built from `relu(cutoff - d)` is exactly zero beyond the cutoff, so it
exerts no force toward anything the binder is not already touching. Such a term can slide
an interface along a surface; it cannot move one. If your term is meant to relocate
something, it must have a gradient everywhere.

**Ratios versus absolutes.** An absolute penalty falls when the interface shrinks, and a
probability from AlphaFold2 falls when it loses confidence. Both look like success and
neither moved the binder. A ratio of contact masses is invariant to a uniform shrink, and
reading coordinates keeps confidence out of it.

**Normalisation.** Divide by a per-residue count rather than using a raw pair matrix. A
term normalised by pairs grows with the square of the region it covers, and one such term
reached 99% of the total loss and silenced docking entirely.

## Register it

Add a `use_X_loss`, a `use_X_metric` and a `weights_X` to `AdvancedSettings` in
`src/config/settings.py`, with a comment saying what the term measures and what it does
not do. The comment is the documentation: `tools/gen_advanced_settings_docs.py` reads it
into [advanced settings](../ref/advanced-settings.md), and the docs workflow fails if the
page and the dataclass disagree.

Then register it in `TrajectoryGenerator._register_loss_terms`, which every design
mode calls and which is the only writer of `opt["weights"]`.

Before you add one, check it belongs in this loss at all. A term whose effect is
*which amino acid appears* rather than where the backbone goes does not survive
ProteinMPNN, which rewrites a median 63.4% of the residues: that is why the
developability terms are biases on ProteinMPNN's logits instead, in
[nudgeMPNN](../nudgempnn.md). A term about shape, pose or contact belongs here; a
term about composition belongs there.

## Record it

Add the column to `DataFrameManager.generate_dataframe_labels` and a value at the same
index in `BinderDesigner._save_trajectory_statistics`. That list is matched to the row by
position, so a label added without a value shifts every column after it. There is a length
check that catches the common case and a test that catches drift between the two entry
points, but neither can catch a reordering.

## Test it

`tests/` runs on a hosted runner without PyRosetta, so a test that reaches PyRosetta
through the `src` package `__init__` needs `pytest.importorskip("pyrosetta")` at the top.
Write the test against a fake model object rather than a real trajectory: every term here
is tested that way, and the suites run in seconds.
