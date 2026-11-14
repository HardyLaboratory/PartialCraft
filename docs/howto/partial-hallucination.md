# Run partial hallucination

A checklist for `design_mode: partial`. The concepts are in
[design modes](../topics/design-modes.md); this is the order to do things in.

## 1. Check the input complex

The input PDB must hold the target and the existing binder as **separate chains**. Four
setups complete successfully and produce nothing usable:

- A merge that fused target and binder into one chain.
- The binder present without its partner, so there is no interface to design against.
- A scorer that cannot predict the native complex. Predict the input complex first and
  confirm the score is sane; if the pipeline cannot reproduce the thing that already
  exists, a score on a design means nothing.
- Residue numbers treated as positional indices. `positions` is in the input PDB's
  numbering.

## 2. Verify the pipeline can express the effect you want

Before writing a campaign around a configuration, run the cheap direct check that the
configuration can produce the effect at all. Turn the feature on, run a handful of
trajectories, and confirm the output differs from the untreated one in the direction you
expect. A configuration that is silently inert costs a whole campaign to discover
otherwise.

## 3. Name the motif exactly

```json
"positions": "1-9,11-20,24-40,46-48,57-81,91-175,186-203"
```

The segments named here keep their exact input sequence. That is what "the motif was
retained" means; backbone RMSD to the input is descriptive and does not establish it.

`loops` has one fewer entry than there are segments. `order` is `[0, 1, ..., n-1]` unless
you are building a permuted topology.

## 4. Decide whether the binder grows

`length_adjustments` changes the variable regions between segments.
`terminal_extensions` adds residues beyond the first and last segment. Both accept a range
string to draw a value per trajectory.

The binder the trajectory builds is then longer than the input chain, and the pipeline
carries the built length forward. The `lengths` key still describes the input.

## 5. Decide whether to crop the target

`target_crop_pos` or `target_crop_radius` removes distal target residues from the model.
If you crop, turn on the two terms that put back what the crop deleted:

```json
{
    "use_target_exclusion_loss": true,
    "weights_target_exclusion": 1.0,
    "use_target_anchor_loss": true,
    "weights_target_anchor": 1.0
}
```

Without them the binder can occupy the volume the removed residues held, and the run only
finds out when the full target is merged back at prediction.

## 6. Consider the steric term

`use_clash_repulsion_loss` gives the optimiser a gradient out of the target's volume
instead of rejecting the clash afterwards. It is registered only on this path.

## 7. Decide what pLDDT to demand

A trajectory is abandoned when the binder's mean pLDDT falls at or below the gate for the
stage it just finished. Four settings hold those gates, at the values BindCraft has
always applied:

| Setting | Default | Applied after |
|---|---|---|
| `plddt_gate_logits` | `0.65` | the first logits stage |
| `plddt_gate_softmax` | `0.65` | the softmax stage |
| `plddt_gate_onehot` | `0.65` | the one-hot stage |
| `plddt_gate_final` | `0.70` | the finished trajectory |

> [!NOTE]
> The first three are stages of the 4-stage algorithm and are applied only when
> `design_algorithm` is `4stage`. `plddt_gate_final` applies to every algorithm.

These are the right thresholds for de novo design, where the binder is a small protein
that should fold confidently on its own. They are wrong for a fragment cut out of a
larger fold -- an LRR solenoid slice, a domain lifted from a complex -- because the
harness folds the fragment from sequence alone, without the template context that holds
it together. The pLDDT deficit that follows is an artifact of the measurement rather than
a property of the design. On the I-receptor island runs it discarded 95% of all
trajectories, 3,503 of which had already completed every design stage.

`plddt_gate_fallback_margin` adds a second tier. A trajectory the gate rejects is offered
a bar that much lower and continues if it clears it:

```json
{
    "plddt_gate_fallback_margin": 0.35
}
```

Set it to the pLDDT deficit you believe is harness artifact rather than real. For the
I-receptor island that was measured at about 0.36, by templating both chains. It defaults
to `0.0`, so the fallback never fires and the gates behave exactly as BindCraft's do
unless a settings file asks otherwise. The shipped `settings_advanced/partial/` configs
set `0.35`.

A trajectory rescued this way is recorded in the `pLDDT_tier` column of
`trajectory_stats.csv` as `relaxed`, against `standard` for one that cleared the real
gate. **Split on that column before drawing a conclusion from a run with the margin
set** -- it is two populations, and the premise that the relaxed one's deficit is
artifact is the thing under test, not an established fact.

## 8. Check the motif survived

ProteinMPNN withholds motif positions, and `src/scoring/motif_fidelity.py` measures what
survived. Read it rather than assuming.
