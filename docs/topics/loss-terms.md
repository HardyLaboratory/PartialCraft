# Loss terms

The hallucination loss is a weighted sum over quantities computed from AlphaFold2's
prediction. BindCraft's own terms say "bind the target". The terms this fork adds say
something else at the same time, and every one of them is off by default.

## The stock terms

These come from BindCraft and are on in the shipped advanced settings.

| Term | Weight | What it drives |
|---|---|---|
| pLDDT | `weights_plddt` | AlphaFold2's per-residue confidence |
| intra-chain pAE | `weights_pae_intra` | confidence within the binder |
| inter-chain pAE | `weights_pae_inter` | confidence across the interface |
| intra-chain contacts | `weights_con_intra` | the binder is compact |
| inter-chain contacts | `weights_con_inter` | the binder touches the target |
| radius of gyration | `weights_rg` | the binder is not extended |
| i-pTM | `weights_iptm` | interface confidence |
| helix | `weights_helicity` | secondary-structure composition |
| termini distance | `weights_termini_loss` | the two ends are close together |

`intra_contact_number`, `intra_contact_distance`, `inter_contact_number` and
`inter_contact_distance` define what a contact is. The shipped
`inter_contact_distance` is 20.0 A, which is wide enough that named hotspots exert
little pull; the anti-hotspot work below was measured at 8.0 A for that reason.

## The interface objective is selectable

`loss_objective` chooses which differentiable interface confidence score
`weights_iptm` drives:

| Value | Score |
|---|---|
| `iptm` | AlphaFold2's i-pTM. The default, and stock BindCraft. |
| `ipsae` | ipSAE (Dunbrack, bioRxiv 2025.02.10.637595). |
| `actifptm` | actifpTM, i-pTM restricted to contacting residues. |

All three are recorded in `trajectory_stats.csv` as `iptm_score`, `ipsae_score` and
`actifptm_score` regardless of which one is driven, so a run measures the other two for
free.

## Steric terms for partial hallucination

Registered only on the partial-hallucination path, so de novo and redesign are unchanged.

`use_clash_repulsion_loss`
: A soft van der Waals wall on cross-chain heavy-atom pairs closer than
  `clash_repulsion_d0` (3.5 A). It gives the optimiser a gradient out of the target's
  volume, rather than the run only rejecting the clash afterwards.

`use_target_exclusion_loss`
: Keeps the binder out of the volume of target residues that `target_crop_pos` or
  `target_crop_radius` removed from the model. Their coordinates are constants, so the
  cost is one distance matrix rather than a place in the Evoformer. Inert when nothing
  was cropped.

`use_target_anchor_loss`
: Restrains distances from the fixed binder residues to the removed target residues to
  their values in the input complex, two-sided with a flat bottom. Cropping leaves the
  interface intact but makes the binder's pose in the full-target frame
  under-determined; this is what puts the pose back.

## Developability terms

They are not here any more, and they are not losses any more.

Surface hydrophobicity, SAP, off-epitope contact, buried unpaired polars, the
cavity penalty, the interstitial-occupancy deficit and ESM-2 naturalness were all
steered during hallucination. ProteinMPNN then rewrote a median 63.4% of the
residues, so a property that follows from *which residue is where* did not reach
the delivered design: the measured backbone-to-ProteinMPNN correlations are +0.31
for aggregation-prone patches, +0.18 for liability motifs and **-0.07 for surface
hydrophobicity**.

Hallucination is the hook for shape; ProteinMPNN is the hook for composition. The
terms moved to the second hook, as biases on ProteinMPNN's logits, and out of this
repository into [nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN). Set
them with `nudgempnn_terms` -- see [nudgeMPNN](../nudgempnn.md) and
[ProteinMPNN](mpnn.md).

Every setting they used is registered in `RETIRED_SETTINGS`, so a configuration
file that still carries one is refused with what to set instead, rather than
loading cleanly and steering nothing.

## Anti-hotspots

`target_hotspot_residues` says where a binder should go. Anti-hotspots say where it may
not. Three settings, all recorded in `trajectory_stats.csv` as `Target_AntiHotspot`,
`n_AntiHotspotInterfaceResidues` and `AntiHotspotInterfaceFraction`.

`anti_hotspot_strategy`
: `auto` by default, which resolves to `hotspots` when `anti_hotspot_residues` names
  something and to `off` when it does not, printing which it chose. Naming residues is
  therefore enough on its own; `off` stays available for recording occupancy without
  steering.

`anti_hotspot_strategy: hotspots`
: Draws a contiguous patch of surface residues from outside the named set and passes them
  to the existing interface-contact loss as ordinary hotspots. This is the term that
  actually relocates a binder, and only at `inter_contact_distance` 8.0. Left at
  BindCraft's shipped 20.0, that setting is lowered to `anti_hotspot_distance` when
  steering is in play; a value you chose is kept, with a warning above the range steering
  was measured in.

`weights_anti_hotspot_penalty`
: A repulsion term: the share of binder contact mass landing on the named residues.
  **It does not relocate a binder on its own.** A contact term is `relu(cutoff - d)`,
  exactly zero beyond the cutoff, so surface the binder is not already near exerts no
  force. Use it alongside an attraction term that supplies a destination.

`anti_hotspot_strategy: centroid`
: A cutoff-free ratio of centroid distances, so its gradient points somewhere from any
  starting pose.

Setting a weight, or a strategy other than `auto`, without `anti_hotspot_residues` raises
rather than silently doing nothing. [Steer a binder off a patch](../howto/anti-hotspots.md)
is the procedure.

## Judging a term

Three rules that came out of measuring these:

- **Measure at weight 0 first.** Every term has a metric-only twin for this. Without the
  untreated distribution there is no control.
- **Compare at matched binding quality.** A term that improves its own quantity by
  degrading the interface has not helped, and a pooled mean cannot tell the two apart.
- **Never judge a term on the quantity it optimises.** Judge it on a held-out endpoint.
