# Differentiable ESM-2 naturalness loss

Adds the pseudo-log-likelihood (PLL) of the designed binder sequence under
ESM-2 as a JAX-differentiable term in the ColabDesign hallucination loss. This
is direction **B.3** of the thermostability/ESM-2 integration plan.

The term is **off by default**. Nothing below changes stock BindCraft
behaviour unless `use_esm_loss` or `use_esm_metric` is set.

## What it does and what it cannot do

ESM-2 PLL measures how plausible the binder sequence looks to a protein
language model trained on natural proteins. It is a property of the binder
**monomer**, computed without reference to the target.

That has a consequence worth stating before any of the mechanics: **this term
cannot raise binding affinity.** It has no view of the interface. What it can
do is shape the search toward sequences that are more likely to express and
fold — a developability improvement — and at high weight it will actively
trade binding for naturalness, because de novo binders are legitimately less
"natural" than evolved proteins (idealised helices, unusual composition).

So the claim this feature can support is *"more developable binders at equal
binding"*, not *"better binders"*. The honest way to test it:

- Sweep `weights_esm` with the interface objective **fixed**.
- Judge on a held-out binding battery (Boltz-2 self-consistency + pDockQ2 +
  Rosetta interface physics) that is orthogonal to PLL.
- **Never judge on PLL itself** — that is the quantity being optimised, and
  reading success off it is the circularity that produced a false positive in
  the earlier loss-function benchmark.

The recommended first step is not the loss at all: run it as a **weight-0
metric** and check whether naturalness even tracks held-out quality on your
target before letting it steer anything.

## Quick start

### 1. Convert the weights (once, outside the container)

The container has no PyTorch, and the design path never needs it. Weights are
converted once into a plain `.npz`:

```bash
pip install torch fair-esm
python tools/convert_esm2_weights.py \
    --model esm2_t33_650M_UR50D \
    --out-dir params/esm2_jax
```

Point elsewhere with `--out-dir` and then either `esm_weights_dir` in advanced
settings or `$BINDCRAFT_ESM2_DIR`. Sizes (float32):

| model | layers | dim | params | on disk |
|---|---|---|---|---|
| `esm2_t6_8M_UR50D`   | 6  | 320  | 7.5M  | 0.03 GB |
| `esm2_t12_35M_UR50D` | 12 | 480  | 33.5M | 0.13 GB |
| `esm2_t30_150M_UR50D`| 30 | 640  | 148M  | 0.59 GB |
| `esm2_t33_650M_UR50D`| 33 | 1280 | 651M  | 2.60 GB |
| `esm2_t36_3B_UR50D`  | 36 | 2560 | 2.8B  | 11.4 GB |

### 2. Turn it on

Metric only (recommended first):

```json
{ "use_esm_metric": true, "esm_model": "esm2_t33_650M_UR50D" }
```

As a loss:

```json
{
  "use_esm_loss": true,
  "weights_esm": 0.05,
  "esm_model": "esm2_t33_650M_UR50D",
  "esm_pll_mode": "masked_subset"
}
```

`settings_advanced/default_4stage_multimer_mpnn_esm.json` is a ready-made
profile with the metric enabled and the loss weight at 0.

## Settings

| setting | default | meaning |
|---|---|---|
| `use_esm_loss` | `false` | add `-PLL` as a weighted loss (key `esm`) |
| `use_esm_metric` | `false` | log PLL at weight 0 only (key `esm_pll`) |
| `weights_esm` | `0.0` | weight on the loss term |
| `esm_model` | `esm2_t33_650M_UR50D` | checkpoint |
| `esm_weights_dir` | `null` | conversion dir; else `$BINDCRAFT_ESM2_DIR`, else `params/esm2_jax` |
| `esm_dtype` | `float32` | or `bfloat16` (~half the memory) |
| `esm_pll_mode` | `masked_subset` | PLL estimator, see below |
| `esm_mask_fraction` | `0.15` | Bernoulli mask rate for `masked_subset` |
| `esm_seq_source` | `soft` | which ColabDesign sequence to score |
| `esm_remat` | `true` | rematerialise blocks to save activation memory |

Enabling the loss also registers the weight-0 `esm_pll` metric, so a sweep can
be read straight off `trajectory_stats.csv`.

### PLL estimators

| mode | forward passes | notes |
|---|---|---|
| `masked_subset` | 1 | **default.** Masks a random Bernoulli(`esm_mask_fraction`) subset and scores those positions. Stochastic, but averages to the exact masked-marginal PLL. The proper naturalness objective at affordable cost. |
| `unmasked` | 1 | Nothing masked, every position scored. Cheapest and deterministic, but the model partly reads the answer off its own input, so the signal is weaker. |
| `masked_full` | `L` | Exact masked-marginal PLL. `L`× the cost — for metric-only scoring and for validating the cheaper estimators, not the inner loop. |

The gap is large and worth knowing: on a 51-residue designed binder with the
8M model, `unmasked` gives −0.17 nats/residue while masked scoring gives
≈ −1.05. They are different quantities; do not compare across modes.

### Why `esm_seq_source` defaults to `soft`

`seq["pseudo"]` is what AF2 consumes, but during the initial logits stage
(`opt["soft"] == 0`) it is `seq["input"]` — raw, possibly negative logits that
are **not** on the probability simplex. Feeding those into an embedding matmul
is meaningless. `seq["soft"]` is a softmax, so it is always a valid
distribution while still carrying gradient in every stage.

## Cost

Per optimisation step the term adds one ESM-2 forward **and** backward pass,
with the model resident next to AF2-multimer for the whole trajectory. That is
the honest reason the plan ranked B.3 below the cheap filter/re-rank options.
Levers if it does not fit:

- a smaller `esm_model` (150M is ~4× lighter than 650M);
- `esm_dtype: "bfloat16"`;
- `esm_remat: true` (default) — activation memory, not parameter memory, is
  usually what runs out.

## Implementation

| file | role |
|---|---|
| `src/design/esm2_jax.py` | pure-JAX ESM-2 forward pass, ported 1:1 from fair-esm |
| `src/design/esm2_weights.py` | loads the converted `.npz` into a JAX pytree (cached) |
| `src/design/esm_loss.py` | PLL estimators + `add_esm_loss` / `add_esm_metric` |
| `tools/convert_esm2_weights.py` | offline PyTorch → `.npz` converter |
| `tests/` | parity, PLL and wiring tests; `container_smoke.py` |

Two things are worth knowing if you touch this code.

**The weights ride in as a traced argument.** They are staged into
`af_model._inputs` and a `pre` callback pops them out again before AF2 runs.
Closing over the arrays instead would bake gigabytes into the HLO as literal
constants; leaving them in `inputs` would hand AlphaFold a key it does not
recognise. Popping is safe because `jax.jit` reconstructs the input pytree on
every call, so the mutation is local to one trace.

**Rotary frequencies come from the checkpoint, not from the formula.**
`RotaryEmbedding` registers `inv_freq` as a *buffer*, so it is serialised into
the released ESM-2 checkpoints — and the stored values are float16-rounded
(`0.31616211` where `1/10000**(2/16)` is `0.31622776`). fair-esm loads the
rounded buffer over the computed one and runs with it. Recomputing the exact
values is more accurate but reproduces a *different model*: the phase error
grows with sequence position and shifted logits by ~1e-2 at the top of a
6-layer trunk. `tools/convert_esm2_weights.py` exports the buffer and
`test_rotary_inv_freq_comes_from_checkpoint` guards it.

## Testing

```bash
# conversion environment (torch + fair-esm + jax)
pip install torch fair-esm pytest
python tools/convert_esm2_weights.py --model esm2_t6_8M_UR50D --out-dir params/esm2_jax
pytest tests/test_esm2_jax.py tests/test_esm_loss.py tests/test_esm_loss_integration.py -v
```

The suites skip cleanly where torch or converted weights are absent.

Measured float32 agreement with the fair-esm PyTorch model, all four converted
checkpoints, across sequences of 22–90 residues: **max |Δlogit| ≤ 2.5e-5**
(relative ~1e-6), with **100% agreement on the top-1 prediction at every
position**. The exact masked-marginal PLL (`masked_full`) matches an
independent PyTorch computation that masks one position at a time.

The container has neither pytest nor torch, so it gets a dependency-free
cross-environment check instead:

```bash
# conversion environment: record what PyTorch says
python tests/container_smoke.py --emit-golden /scratch/esm_golden.npz

# container: reproduce it with the container's own jax
apptainer exec -B /scratch:/scratch bindcraft.sif \
    /opt/conda/envs/BindCraft/bin/python \
    tests/container_smoke.py --check-golden /scratch/esm_golden.npz
```
