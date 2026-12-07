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

The segments named here keep their exact input sequence when `fix_seq` is on. That is
what "the motif was retained" means; backbone RMSD to the input is descriptive and does
not establish it.

`fix_seq` is off by default. Without it AlphaFold2 holds these segments in place and
still redesigns what they are, so the shape is kept and the identity is not. Every
shipped partial config sets it, which is why this bites hand-written files rather than
the examples. Set it whenever the supplied sequence is the point. Leave it off only for
fold-conditioned design, where the backbone is what you are borrowing and the residues
are free.



## 4. Decide how long each variable region is

`region_lengths` gives the length of every variable region, N to C. `positions` fixes
how many there are: one between each consecutive pair of fixed segments, plus one at
each end. Keep three segments and you have four regions.

```json
"positions": "1-20",
"region_lengths": ["10-20", "30-50"]
```

That keeps residues 1-20 and builds 10-20 new residues before them and 30-50 after,
for a binder of 60-90. A range string draws a value per trajectory. `null` leaves a
region at its input length, and omitting the key leaves them all alone.

![A worked example. An input chain of 70 residues holds residues 12-24 and 40-58, which leaves three variable regions: one at each end and one between them. region_lengths gives each a length, here 8, null and 20-30, so the binder the trajectory builds is 75-85 residues and the held segments carry their exact sequence across.](../img/region-spec.svg)

These are lengths, not deltas, so you never work out a difference against the input.
A region the input chain does not have is simply one of length 0, which is how a
peptide grows into a folded binder: name the whole peptide in `positions` and give
both flanks a length.

The binder the trajectory builds may be longer or shorter than the input chain, and
the pipeline carries the built length forward. The `lengths` key still describes the
input.

`length_adjustments` and `terminal_extensions` do the same job in deltas, and setting
either alongside `region_lengths` is refused. See
[target settings](../ref/target-settings.md).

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

"Withheld" means ProteinMPNN is told not to change those positions. It is not told what
they ought to be. It reads the residue to keep from the trajectory PDB, the only
structure it is given, so it holds whatever the trajectory ended up with. With `fix_seq`
off that is not what you supplied, and the motif comes back changed while the
`Fixing motif residues:` line still lists every position.

`mpnn_fix_interface` does not change this. It adds the interface residues to the same
withheld set, and the motif is withheld either way, so neither setting reaches back to
the sequence you supplied. Only `fix_seq` does, by keeping the trajectory's motif equal
to it in the first place.
