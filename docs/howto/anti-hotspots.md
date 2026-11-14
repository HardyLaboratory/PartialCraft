# Steer a binder off a patch

`anti_hotspot_residues` names target residues a binder should not bind. This is the
procedure that was measured to work, and the parts of it that are load-bearing.

## The short version

Name the residues in the target settings:

```json
{
    "anti_hotspot_residues": "A54-A66"
}
```

That is enough. `anti_hotspot_strategy` defaults to `auto`, which resolves to `hotspots`
when residues are named, and `inter_contact_distance` is lowered from BindCraft's shipped
20.0 to `anti_hotspot_distance` when it is still at that default. The run prints both
decisions.

Add the repulsion term on top when you want the residual improvement it gives:

```json
{
    "weights_anti_hotspot_penalty": 1.0
}
```

Set `anti_hotspot_strategy` to `off` to record occupancy without steering.

## Why the attraction term is doing the work

`anti_hotspot_strategy: hotspots` draws a contiguous patch of surface residues from
outside the named set and passes it to the existing interface-contact loss as ordinary
hotspots. That is what relocates a binder.

The repulsion term, `weights_anti_hotspot_penalty`, does not relocate a binder on its own.
A contact term is `relu(cutoff - d)`, exactly zero beyond the cutoff, so a residue the
binder is not already near contributes no gradient. Measured on PD-L1 at weights 0, 0.5
and 2.0, the value did not fall: 0.530, 0.555, 0.510. Set it alongside an attraction term
that supplies a destination, where it is worth a residual improvement, not on its own.

## Why `inter_contact_distance` has to be 8.0

BindCraft ships 20.0, which is wide enough that named hotspots exert little pull. Measured
on PD-L1, 1 of 17 and 0 of 20 designs reached their named hotspots at 20.0, against 14 of
14 and 22 of 24 at 8.0. Left at 20.0 it is lowered automatically when steering is in play.
A value you chose is kept, with a warning if it is above the range steering was measured
in.

## What was measured

On IL-7Ra, 20 designs per condition: the share of a design's interface sitting on the
target's preferred face fell from 0.641 with no steering to 0.000, with 28 of 32 designs
at zero contact on the avoided face. Interface size was preserved, 22 target residues
against 24 with no steering. The penalty's separable contribution was the residual, mean
share 0.086 to 0.006, and it cost 0.067 in Boltz-2 pTM.

Not established: any target other than IL-7Ra and 5VLI hemagglutinin, any
`inter_contact_distance` other than 8.0, more than one draw seed for the replacement
patch, and whether the relocated designs bind. No run in that work, including the
unsteered arm, reached interface pAE below 10.

## Reading the result

Three columns in `trajectory_stats.csv`:

| Column | Meaning |
|---|---|
| `Target_AntiHotspot` | The residues that were named. |
| `n_AntiHotspotInterfaceResidues` | How many of them the design contacts. |
| `AntiHotspotInterfaceFraction` | The share of the target-side interface sitting on them. |

`StructureAnalyzer.anti_hotspot_occupancy` computes the last of these on the relaxed
structure by heavy-atom distance, so it is a measurement of the finished design and not a
restatement of the loss.

## A setting that raises rather than doing nothing

Setting a weight or a strategy with no `anti_hotspot_residues` reaching the design
settings raises. An earlier revision returned early instead, and three runs recorded as
treated were in fact untreated.
