# nudgeMPNN: the developability bias on ProteinMPNN's logits

Every developability term in this project is now an additive bias on
ProteinMPNN's output logits, and none of them live in this repository. They are
[nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN)'s;
`src/design/nudgempnn_bias.py` is the adapter from advanced settings to the
package, and its docstring is the short reference. ProteinMPNN itself is
unmodified and unretrained, and nothing here ships model weights.

## Why they are not loss terms any more

BindCraft hallucinates a backbone and a sequence on it, and ProteinMPNN then
rewrites the sequence — a median **63.4%** of the residues. A property that
follows from *which residue is where* therefore does not survive from the
hallucination stage to the delivered design. Measured correlations from the
trajectory sequence to the ProteinMPNN sequence, over the pilot's paired pool:

| property | backbone -> ProteinMPNN |
| --- | ---: |
| aggregation-prone surface patches (SAP) | +0.31 |
| off-epitope interface geometry | +0.31 |
| liability motifs | +0.18 |
| surface hydrophobicity | -0.07 |
| net charge | -0.16 |

Hallucination is the hook for shape. ProteinMPNN is the hook for composition.
Seven terms that were steered at the first hook — surface hydrophobicity, SAP,
off-epitope contact, buried unpaired polars, the cavity penalty, the
interstitial-occupancy deficit and the ESM-2 naturalness loss — have been
removed, and composition is steered at the second hook instead.

That also makes the terms reusable: the package exports a `[L, 21]` matrix that
official ProteinMPNN reads through `--bias_by_res_jsonl`, so a pipeline that is
not this one can use them without a patched sampler.

## The terms

`nudgempnn_terms` is a comma-separated list and **empty by default**. Empty is
off: no axis is built, nothing is written to the model's inputs, and sampling is
ProteinMPNN's own computation bit for bit — which is what makes an unbiased arm a
control arm rather than something merely similar to one.

| term | what it does | weight | tier |
| --- | --- | --- | --- |
| `hyd` | discourages apolar residues on the exposed surface, away from the interface | 3.0 | static matrix |
| `ox` | discourages exposed methionine and tryptophan | 3.0 | static matrix |
| `chg` | holds net charge in a band of -2 to +2 e | 1.0 | needs the sampler |
| `mot` | discourages `NG`/`NS`/`NT`, `DG`/`DP`, `N`-X-`S`/`T` sequons | 2.0 | needs the sampler |
| `esm` | encourages what ESM-2 expects at each position | **none** | needs the esm extra |

Those weights are what each term was validated at on its own, against a shared
control decode of the same 624 backbones. `nudgempnn_weight_<term>` overrides
one.

**The best measured two-term combination is `hyd,mot`**: 1.987 against 2.035 for
all four at a third of the weight, a tie inside the 0.048 tie band. Four terms
buy nothing measurable over those two, and the two that win straddle the tiers.

`hyd` is masked to the **exposed non-interface** surface, and that masking is the
point. Hydrophobicity is wanted exactly where it gets buried on binding and
unwanted everywhere else. The `Surface_Hydrophobicity` filter does not make that
distinction — it is computed on the binder chain split out alone, so the
interface face counts as "surface" — and minimising it strips the interface too:
measured at weight 1.0, interface hydrophobicity fell 12.4 points with a
confidence interval excluding zero.

## Two tiers, and why the split is forced

`chg` is a running total over the sequence being decoded, and whether `G` at
*i+1* is a liability depends on what landed at *i*. Neither quantity exists
before decoding starts, so neither can be a matrix fixed in advance: both are
read inside a patched decode loop. `hyd` and `ox` are single-residue properties
and are a matrix.

The engine picks the sampler from the terms, so there is nothing to configure.
With no term that needs the loop, the model is stock
`colabdesign.mpnn.mk_mpnn_model`. `tests/test_mpnn_sampler_parity.py` holds the
patched sampler to bit-for-bit equality with the stock one when nothing is set —
the sampled sequences, the logits and the decoding order.

## The ESM-2 term

`esm` asks ESM-2 what belongs at each position and adds that preference to the
logits. It is the one term that *encourages* rather than discourages, and the one
with **no measured weight**: it was not in the screen the other four were scored
on, so `nudgempnn_terms: esm` without `nudgempnn_weight_esm` is refused rather
than guessed.

It needs jax and a converted checkpoint, produced once:

```bash
pip install 'nudgeMPNN[esm-convert]'
python -m nudgempnn.esm.convert --model esm2_t33_650M_UR50D \
    --out-dir ~/.cache/nudgempnn/esm2
```

found through `nudgempnn_esm_weights_dir` or `$NUDGEMPNN_ESM2_DIR`. Roughly 2.6
GB of float32 weights for the 650M model.

The profile is a **masked-marginal** estimate over the sequence the backbone
arrives with: position *i* is masked, ESM-2 predicts it from the rest, and the
result becomes row *i*. That is *L* forward passes once per trajectory, not per
sampled sequence.

Read what it does not capture before reading a result off it. The conditioning
context is wrong by construction — ProteinMPNN replaces most of the context the
profile assumed — and a masked-marginal profile is 20 independent numbers per
position, so it cannot express "R here only if D is there", which is most of what
a language model knows about a fold. A positive result means the bias raised PLL;
a null means this marginal, fixed-context form of ESM-2 preference did not move
it. Neither licenses a claim about naturalness terms in general.

The ESM-2 *naturalness loss* — `use_esm_loss`, which steered the trajectory's own
sequence — is gone with the rest.

## Settings

| key | what it is |
| --- | --- |
| `nudgempnn_terms` | comma-separated list; empty is off |
| `nudgempnn_weight_hyd`, `..._ox`, `..._chg`, `..._mot` | override the measured weight |
| `nudgempnn_weight_esm` | required for `esm`; it has no measured default |
| `nudgempnn_motif_weight_deamidation`, `..._isomerisation`, `..._glycosylation` | per-class overrides for `mot` |
| `nudgempnn_esm_model`, `..._weights_dir`, `..._dtype`, `..._mode`, `..._mask`, `..._floor` | the ESM-2 profile |
| `nudgempnn_temperature`, `nudgempnn_surface_cutoff`, `nudgempnn_interface_cutoff` | masking geometry, shared by every term |

The masks and the charge band are the package's and are no longer set here: the
measured configuration lives with the measurement.

`settings_advanced/default_4stage_multimer_nudgempnn.json` is a template carrying
every key at its default, with the terms off.

## Settings that no longer exist

The keys the removed terms used — `use_sap_loss`, `weights_sap`,
`use_off_epitope_loss`, `use_buried_unsat_loss`, `use_core_packing_loss`,
`use_interface_occupancy_loss`, `use_surface_hydrophobicity_loss`,
`use_esm_loss`, the whole `mpnn_bias_*` and `mpnn_motif_weight_*` families and
their tunables — are all registered in `RETIRED_SETTINGS`. A settings file that
still carries one is **refused**, with what to set instead. That is deliberate: a
key that was real once loads cleanly and steers nothing, which is the failure
mode that voided two pilots.
