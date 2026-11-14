# ProteinMPNN composition bias

Three hooks for steering the **composition** of the sequence ProteinMPNN
writes: a per-position `[L x 20]` bias matrix, a running band on a whole-sequence
aggregate, and a context-aware bias that penalises sequence-liability motifs.
The last two read the partially decoded sequence out of the decode loop.

Both are **off by default**. At weight 0 nothing is written to the model inputs
and sampling is bit-for-bit the stock computation.

## Why the hook is here and not in the hallucination loss

BindCraft hallucinates a backbone and a sequence, then ProteinMPNN rewrites the
sequence — changing a median 63.4% of residues (median `MPNN_seq_recovery`
0.366). A property that follows from *residue identity* therefore does not
reach the delivered design if it is steered in the hallucination loss. Measured
correlations from the trajectory sequence to the MPNN sequence, over the pilot's
paired pool:

| property | backbone -> MPNN |
|---|---:|
| SAP (spatial aggregation propensity) | +0.31 |
| off-epitope interface geometry | +0.31 |
| liability motifs | +0.18 |
| surface hydrophobicity | -0.07 |
| net charge | -0.16 |

**Hallucination is the hook for shape; ProteinMPNN is the hook for
composition.** The masked surface-hydrophobicity term
(`use_surface_hydrophobicity_loss`) steers the backbone the sequence is written
onto; this steers the sequence itself.

## How much room a bias actually has

Measured across 15 developability axes on 36,000 MPNN sequences. The obvious
objection — that `mpnn_weights: soluble` already pins composition, leaving a
bias nothing to work with — does not hold: **the weight-set choice explains at
most 8.7% of variance on any axis** (5.6% for surface hydrophobicity). The
backbone explains 21–72%, and **20–71% survives fixing both**. That residue is
the room these hooks operate in. Nine of the fifteen axes are free to steer;
none have no headroom.

Which is why the axis order below is what it is:

| axis | rank | note |
|---|---|---|
| net charge | **1st** | best-of-20 gain 3.84 elementary charges (1.55 SD), 59% of variance free within a fixed backbone and weight set. BindCraft has **no filter, no loss term and no control on it anywhere**. |
| pI distance from 7.4 | high | same headroom, same lever, different quantity |
| oxidation-prone surface M/W | real signal | mean 1.72 per delivered design, only 18% of designs at zero |
| surface hydrophobicity | 6th | already has a hallucination-side term |

Charge and pI are where to spend effort inside Hook A.

## Hook A — per-position bias matrix

ColabDesign's sampler already adds a `[L, 20]` matrix to the decoder logits at
every decoding step, and the same input already carries `omit_AAs`
(`bias[..., aa] -= 1e6`) and the fixed-position pins
(`bias[p] = 1e7 * eye(21)[S][p, :20]`). The composition matrix is **added** to
it, so both keep their effect: a term of a few logit units cannot bring back an
omitted residue or move a pinned one. Pinned positions receive exactly zero,
because their residue is not being chosen.

An axis is three things — a per-residue property vector, a masking rule and a
weight:

| axis | pushed along | measured on | default mask |
|---|---|---|---|
| net charge | K/R +1, D/E -1, H fractional from Henderson-Hasselbalch at `mpnn_bias_charge_ph` | the same vector | `non_interface` |
| pI | the charge vector | the Bjellqvist titration curve | `non_interface` |
| oxidation | M and W | the same vector | `exposed` |
| hydrophobicity | Rosetta `is_apolar()` plus F/W/Y, the same vector the hallucination term uses | the same vector | `exposed_non_interface` |

The *quantity being banded* and the *direction that moves it* are specified
separately, because for pI they are not the same thing: the isoelectric point is
a root of the titration curve, not a linear function of composition, while the
bias that moves it is still the charge vector. `AGGREGATES` holds the measured
quantities, `PROPERTY_VECTORS` the directions.

Masking rules: `exposed_non_interface`, `non_interface`, `exposed`, `buried`,
`interface`, `all`. The weights behind them — soft burial from Rosetta's
sidechain-neighbour count, soft cross-chain contact probability — come from
`hydrophobicity.position_weights`, the same function the hallucination-side term
calls, so the two maskings cannot drift apart. In the pilot, masking the
interface was the difference between a developability nudge and a term that
stripped 12.8 points of interface hydrophobicity.

Three modes:

- `penalise` subtracts `weight * mask[i] * property[a]`, so a high-property
  residue is discouraged wherever the mask is on. Used for oxidation and
  hydrophobicity.
- `band` measures the aggregate over the binder and pushes only if it sits
  **outside** the target band, in the direction that closes the gap, saturating
  at `weight`. Inside the band it contributes exactly zero. Used for net charge,
  which is measured on the sequence being decoded — see Hook B.
- `repel_band` is the inverse: it pushes only if the aggregate sits **inside**
  the band, out through the `prefer` edge. Used for pI, because solubility is
  worst where the isoelectric point meets the formulation pH. `prefer` defaults
  to `low` — an acidic binder is the conventional preference, and it moves away
  from the polyreactivity a high positive charge carries — and `nearest` takes
  whichever exit is closer. The isoelectric point is a root of the titration
  curve rather than a sum over residues, so it has no partial sum to track and
  is measured on the sequence the backbone arrives with.

A new composition axis is an entry in `PROPERTY_VECTORS` (and `AGGREGATES` if it
is banded on something other than itself) plus a spec — data, not new code.

## Hook B — running band on the decoded sequence

ProteinMPNN performs inverse folding: it predicts a sequence from backbone
coordinates and does not carry the incoming sequence forward. A band read off
the sequence the backbone arrives with is therefore calibrated against a
starting point the sampler never sees — the design pool arrives at -2.5 e and
ProteinMPNN decodes to -6.0 e — so any weight large enough to move the design
overshoots.

The band is instead evaluated inside the decode loop, on the same `x["S"]` carry
Hook C reads. Net charge is a sum over residues, so the decoded prefix has a
partial sum.

**Handling the undecoded remainder.** At step `k` only part of the sequence
exists. The running sum is tested against the band scaled by the same fraction
of the chain: with `f` the fraction of binder positions decoded, `(low, high)`
becomes `(low * f, high * f)`. At `f = 1` that is exactly the whole-sequence
band. The remainder is assumed to contribute its pro-rata share of the band, so
no sequence enters the calculation; the push is zero at the first step and grows
as a deviation accumulates, which puts more of the correction on positions
decoded late. Which positions those are is redrawn for every sampled sequence.
The alternative — extrapolating the partial sum as `sum / f` and testing that
against the unscaled band — gives the same sign but turns one or two early
residues into a full-chain deviation.

Fixed positions still count toward the charge being held; they just take no
push, because their residue is not being chosen.

Only a linear aggregate can be tracked this way. `RUNNING_AGGREGATE_VECTORS`
lists them; a band on anything else stays on Hook A's matrix.

## Hook C — context-aware decoding bias

A static matrix cannot express a motif. Deamidation `NG/NS/NT`, isomerisation
`DG/DP` and N-glycosylation sequons `N-X-S/T` with `X != P` are all
sequence-context-dependent: whether `G` at `i+1` is a liability depends on what
is placed at `i`, which is not decided when the matrix is built.

ProteinMPNN decodes in a random order and carries the partially decoded sequence
through the scan as `x["S"]`, a `[L, 21]` one-hot that is all zeros at positions
not yet visited. The hook reads that carry.

**The decoding order is not pinned.** ProteinMPNN is trained order-agnostically
and a random order is a real source of sample diversity. Instead, a motif needs
all of its members, so the member decoded **last** is penalised, conditional on
the others already being present: if `N` lands before `G`, `G` is penalised at
`i+1`; if `G` lands first, `N` is penalised at `i`. Exactly one member of every
completed motif is penalised, whatever the order — `tests/test_mpnn_motif_bias.py`
replays random decoding orders and counts.

A member can also be a *guard*: the `X` of a sequon is never penalised
(penalising 19 of 20 residues at a position is the same as forcing the
twentieth) and an undecoded guard counts as satisfied, so the sequon still fires
on `N` and `S/T` alone and is cancelled only once `X` is known to be proline.

**Chains.** `x["S"]` holds the target and the binder concatenated, so an offset
from an anchor near the end of one chain lands inside the next. A motif is a
property of one polypeptide, so the kernel takes the `chain_idx` the sampler
already carries and a member outside the anchor's chain counts as absent.
Without that, motif patterns formed across the target/binder junction and the
binder's first two positions moved at 11.6% and 18.0% against 1.7% and 2.5%
elsewhere.

Motifs are data too — a new entry in `LIABILITY_MOTIFS`.

**Expect little from this on short binders.** On the pilot's delivered
post-MPNN designs (n=120, mean length 66) the counts are already near the floor:

| motif class | mean per design | designs with zero |
|---|---:|---:|
| deamidation `NG`/`NS`/`NT` | 0.24 | 80% |
| isomerisation `DG`/`DP` | 0.47 | 63% |
| N-glycosylation sequon | 0.10 | 92% |

43% of delivered designs already contain zero motifs, and the mean total is
0.81. The mechanism is correct, general and cheap, and it matters for longer
binders and other target sets — but there is very little to remove here, so it
is not where to spend a weight sweep. The one liability class with real signal,
oxidation-prone surface M/W, is a single-residue property and is handled by
Hook A's static bias with no decode-time context at all.

## Settings

All default to 0 or to the values below.

| key | default | meaning |
|---|---|---|
| `mpnn_bias_weight_charge` | 0.0 | strength of the net-charge push |
| `mpnn_bias_mask_charge` | `non_interface` | |
| `mpnn_bias_charge_target_low` | -6.0 | low end of the net-charge band |
| `mpnn_bias_charge_target_high` | 0.0 | high end of the net-charge band |
| `mpnn_bias_charge_scale` | 5.0 | charge units at which the push saturates |
| `mpnn_bias_charge_ph` | 7.4 | pH used for the histidine term |
| `mpnn_bias_weight_pi` | 0.0 | strength of the push out of the avoided pI band |
| `mpnn_bias_mask_pi` | `non_interface` | |
| `mpnn_bias_pi_avoid_low` | 6.4 | low edge of the avoided band |
| `mpnn_bias_pi_avoid_high` | 8.4 | high edge of the avoided band |
| `mpnn_bias_pi_scale` | 1.0 | pH units at which the push saturates |
| `mpnn_bias_pi_prefer` | `low` | which edge to escape through: `low`, `high`, `nearest` |
| `mpnn_bias_weight_oxidation` | 0.0 | penalty on M and W |
| `mpnn_bias_mask_oxidation` | `exposed` | |
| `mpnn_bias_weight_hydrophobicity` | 0.0 | penalty in logit units on apolar residues |
| `mpnn_bias_mask_hydrophobicity` | `exposed_non_interface` | where that penalty applies |
| `mpnn_bias_temperature` | 0.25 | softness of the surface-membership sigmoid |
| `mpnn_bias_surface_cutoff` | 2.0 | burial below which a residue counts as surface |
| `mpnn_bias_interface_cutoff` | 8.0 | CB-CB distance defining a cross-chain contact |
| `mpnn_motif_weight_deamidation` | 0.0 | penalty on completing `NG`/`NS`/`NT` |
| `mpnn_motif_weight_isomerisation` | 0.0 | penalty on completing `DG`/`DP` |
| `mpnn_motif_weight_glycosylation` | 0.0 | penalty on completing `N-X-S/T`, `X != P` |

`settings_advanced/default_4stage_multimer_mpnn_bias.json` carries the whole
block at its defaults as a starting point.

Reasonable first weights: 1–3 logit units for a composition axis, 2–6 for a
motif. ProteinMPNN samples at `sampling_temp` 0.1 by default, so a bias of a few
logit units is a strong push; sweep before adopting one. Sweep charge and pI
first — they are where the headroom is.

## Implementation

| file | role |
|---|---|
| `src/design/mpnn_bias.py` | property vectors, masking rules, `build_bias_matrix`, `apply_composition_bias`, `apply_band_bias`, and the `make_mpnn_model` factory the pipeline calls |
| `src/custom_design/colabdesign/mpnn/sample.py` | vendored copy of ColabDesign's sampler with two hooks in the decode loop |
| `src/custom_design/colabdesign/mpnn/motif_bias.py` | motif spec, array packing, and the decode-time kernel |
| `src/custom_design/colabdesign/mpnn/band_bias.py` | running-band array packing and the decode-time kernel |
| `src/custom_design/colabdesign/mpnn/model.py` | `mk_biased_mpnn_model` |

ColabDesign is installed in the container and its ProteinMPNN weights (four
6.6 MB pickles per weight set) live inside the installed package, so the whole
`colabdesign.mpnn` package cannot be vendored. Only `sample.py` — the one file
the patch touches — is vendored, and everything else is imported from the
installed package. Vendoring that file rather than monkeypatching the method
keeps the patch reviewable as a diff against upstream.

`mk_biased_mpnn_model` rebuilds the haiku module from a `ProteinMPNN` subclass
whose `sample` comes from the vendored file. The subclass resets `__name__` to
`ProteinMPNN`, because haiku derives parameter scopes from the class name and
every key in the released checkpoint is prefixed `protein_mpnn/`.

The pipeline builds the stock `mk_mpnn_model` unless a motif weight or a running
band is set, so the patched code path is not even reached in a control run.

## Testing

ProteinMPNN runs on CPU; none of this needs a GPU.

```bash
# pure numpy/jax, any environment with jax + pytest
pytest tests/test_mpnn_bias.py tests/test_mpnn_motif_bias.py \
       tests/test_mpnn_running_band.py

# against the real sampler and the released weights, inside the container
pytest tests/test_mpnn_sampler_parity.py
```

`tests/test_mpnn_sampler_parity.py` asserts that the patched sampler reproduces
the stock one bit for bit — sampled one-hot, logits, decoding order, sequence
and score — with no motif and no band set, and that a zero-weight composition
configuration does not write to the model inputs at all. That is what makes the
control arm of a paired experiment on these hooks a control.

It also asserts that two designs sharing a backbone but arriving with wildly
different sequences sample identically under the same charge band, which is the
property the band lacked while it was read off the incoming sequence.
