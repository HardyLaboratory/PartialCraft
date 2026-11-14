# Tutorial part 4: Steer a design with a loss term

BindCraft's hallucination loss says one thing: bind the target. This fork adds terms that
say something else at the same time, and this part turns one on.

The worked example is the surface-hydrophobicity nudge, which lowers the fraction of the
binder's surface that is hydrophobic. Aggregation-prone surface is a real reason a design
fails downstream, and the property is close to orthogonal to binding quality, Spearman
+0.049, which is what makes it cheap to move along.

## Step 1: measure before you steer

Every steering term has a metric-only twin. Turn that on first, at weight 0, and run a
batch. It records the quantity per trajectory and changes nothing:

```json
{
    "use_surface_hydrophobicity_metric": true,
    "weights_surface_hydrophobicity": 0.0
}
```

Merge that into a copy of `settings_advanced/default_4stage_multimer.json` and run as
before. The values land in `trajectory_stats.csv` as `surf_hydroph`, `surf_hydroph_all`
and `iface_hydroph`.

This step is not optional bookkeeping. It is how you learn what the untreated distribution
looks like, and without it a later comparison has no control.

## Step 2: turn the term on

```json
{
    "use_surface_hydrophobicity_loss": true,
    "use_surface_hydrophobicity_metric": true,
    "weights_surface_hydrophobicity": 1.0
}
```

Run the same number of trajectories with the same seeds.

## Step 3: judge it at matched binding quality

Compare the two batches at matched binding quality, never on pooled means. A term that
lowers surface hydrophobicity by degrading the interface has not helped, and a pooled mean
cannot tell the two apart.

The term ships with `surface_hydrophobicity_exclude_interface` set to `true`, and that
default was measured: with the interface included, minimising surface hydrophobicity
strips the hydrophobic residues that drive binding, and interface hydrophobicity fell 12.4
points at weight 1.0 with a confidence interval excluding zero. Setting it to `false`
reproduces the naive behaviour.

## The same shape applies to every term

| Term | Metric-only switch | Weight |
|---|---|---|
| Surface hydrophobicity | `use_surface_hydrophobicity_metric` | `weights_surface_hydrophobicity` |
| Spatial aggregation propensity | `use_sap_metric` | `weights_sap` |
| Off-epitope contact | `use_off_epitope_metric` | `weights_off_epitope` |
| Buried unpaired polars | `use_buried_unsat_metric` | `weights_buried_unsat` |
| ESM-2 naturalness | `use_esm_metric` | `weights_esm` |
| Interface occupancy | `use_interface_occupancy_metric` | `weights_interface_occupancy` |

[Loss terms](../topics/loss-terms.md) explains what each one measures and what it cannot
do. [Tune a nudge term](../howto/tune-a-nudge-term.md) is the procedure above in
checklist form.

## One thing ProteinMPNN does to all of this

A hallucination loss shapes the backbone and the sequence on it. ProteinMPNN then rewrites
roughly two thirds of that sequence, keeping the backbone. A term whose effect is
composition rather than shape therefore does not reach the delivered design through
hallucination alone. To change composition, bias ProteinMPNN itself: see
[ProteinMPNN composition bias](../mpnn_composition_bias.md).
