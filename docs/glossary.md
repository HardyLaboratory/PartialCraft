# Glossary

**actifpTM**
: i-pTM restricted to residues that are actually in contact. One of the three values
  `loss_objective` can drive.

**anti-hotspot**
: A target residue a binder should not bind. The counterpart to a hotspot. Also known as a 'coldspot'

**de novo design**
: Designing a binder from a random starting sequence, with nothing held fixed.
  `design_mode: binder`.

**dG**
: Rosetta interface energy. Its intraclass correlation across repeated scoring of the same
  design is 0.033, so small differences between designs are not measurable.

**hallucination**
: Running AlphaFold2 in reverse: the sequence is a free parameter and the gradient of a
  loss over the predicted structure updates it.

**hotspot**
: A target residue the binder should contact. Set with `target_hotspot_residues`.

**i-pAE**
: Interface predicted alignment error, in angstroms. Lower is better. The published
  acceptance criterion for a binder is below 10.

**i-pTM**
: Interface predicted TM-score. A good binary predictor of binding and a poor predictor of
  affinity.

**ipSAE**
: An interface score from Dunbrack, bioRxiv 2025.02.10.637595. One of the three values
  `loss_objective` can drive.

**metric-only term**
: A loss term registered at weight 0. It computes and records its value without steering
  the design. Every optional term here has one, as `use_X_metric`.

**motif**
: A set of binder residues held at their input coordinates and sequence through a design.
  Named by `positions`. Motif retained means the exact sequence was retained.

**nudgeMPNN**
: The package that holds this project's developability terms. They are biases added to
  ProteinMPNN's output logits, not losses on the hallucination trajectory, because
  ProteinMPNN rewrites most of the sequence the trajectory produced. See
  [nudgeMPNN](nudgempnn.md).

**partial hallucination**
: Designing a binder that keeps named segments of an existing one and rebuilds the rest.
  `design_mode: partial`.

**pLDDT**
: AlphaFold2's per-residue confidence, 0 to 1.

**ProteinMPNN**
: The model that reads a backbone and writes a sequence for it. It rewrites roughly two
  thirds of what hallucination produced, keeping the backbone.

**PyRosetta**
: The licensed Python interface to Rosetta. It relaxes and scores every design here.

**terminal extension**
: New residues added before the first fixed segment or after the last, growing a binder
  beyond the chain it started from.

**trajectory**
: One run of hallucination, producing one backbone. A campaign is hundreds to thousands of
  them.
