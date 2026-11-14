# Output columns

Column names as they appear in the CSVs. The list is built by
`DataFrameManager.generate_dataframe_labels()`.

## `trajectory_stats.csv`

One row per completed trajectory, before ProteinMPNN.

### Identity

`Design`, `Protocol`, `Length`, `Seed`, `Helicity`, `Target_Hotspot`, `Sequence`,
`InterfaceResidues`, `TrajectoryTime`, `Notes`, `TargetSettings`, `Filters`,
`AdvancedSettings`.

The last three hold the paths of the three settings files the row was produced under, so a
row is self-describing.

### AlphaFold2

`pLDDT`, `pTM`, `i_pTM`, `pAE`, `i_pAE`, `i_pLDDT`, `ss_pLDDT`.

### PyRosetta

`Unrelaxed_Clashes`, `Relaxed_Clashes`, `Binder_Energy_Score`, `Surface_Hydrophobicity`,
`ShapeComplementarity`, `PackStat`, `dG`, `dSASA`, `dG/dSASA`, `Interface_SASA_%`,
`Interface_Hydrophobicity`, `n_InterfaceResidues`, `n_InterfaceHbonds`,
`InterfaceHbondsPercentage`, `n_InterfaceUnsatHbonds`, `InterfaceUnsatHbondsPercentage`,
`Interface_Helix%`, `Interface_BetaSheet%`, `Interface_Loop%`, `Binder_Helix%`,
`Binder_BetaSheet%`, `Binder_Loop%`, `InterfaceAAs`, `Target_RMSD`.

### Monitoring columns

Written by `bindcraft_refactored.py` and not by `bindcraft.py`. Each is empty unless its
term is registered, and each is recorded at any weight: the design loop's own log line
drops any key whose weight is falsy, so this table is the only place a monitor-only run
keeps the value.

| Column | What it holds |
|---|---|
| `iptm_score`, `ipsae_score`, `actifptm_score` | All three interface objectives, whichever one `loss_objective` drives. |
| `esm_pll` | ESM-2 mean log-likelihood per binder residue. Higher is more natural. |
| `surf_hydroph`, `surf_hydroph_all`, `iface_hydroph` | Differentiable surface hydrophobicity: excluding the interface, over the whole binder, and the interface alone. |
| `Target_AntiHotspot` | The anti-hotspot residues that were named. |
| `n_AntiHotspotInterfaceResidues` | How many of them the design contacts. |
| `AntiHotspotInterfaceFraction` | Share of the target-side interface sitting on them, measured on the relaxed structure. |
| `clash_rep` | Binder against the target the model was given. |
| `tgt_excl` | Binder against the target residues a crop removed from the model. |
| `tgt_anch` | Distance restraint to those removed residues. |
| `pLDDT_tier` | `standard`, or `relaxed` for a trajectory that only cleared the second tier `plddt_gate_fallback_margin` below the gate. Always `standard` while that margin is `0`, which is the default. |

> [!NOTE]
> `pLDDT_tier` is the one column that is never empty, because every trajectory cleared
> one tier or the other. With the margin set, a run's survivors are two populations;
> see [Run partial hallucination](../howto/partial-hallucination.md).

> [!NOTE]
> `BinderDesigner._save_trajectory_statistics` builds the row as a dict keyed by column
> name, and `DataFrameManager.insert_row` orders it against the header on disk and raises
> naming the offending columns if the two disagree. Adding a column is therefore one edit
> in this label list plus one entry in that dict, and getting it wrong fails loudly
> rather than shifting every value after the insertion point.
>
> The order still matters for `_save_trajectory_statistics`'s return value, which is read
> positionally against these labels by the filter engine, so a column is appended rather
> than inserted.

> [!WARNING]
> `insert_row` matches against the header already on disk, and `create_dataframe`
> rewrites a header only for a CSV that holds no data rows. A run pointed at an output
> directory whose `trajectory_stats.csv` was written before a column was added therefore
> has every one of its rows rejected. Start a new output directory when the columns
> change, or add the column to the existing file's header.

## `mpnn_design_stats.csv`

One row per designed sequence that was predicted and scored.

Identity: `Design`, `Protocol`, `Length`, `Seed`, `Helicity`, `Target_Hotspot`,
`Sequence`, `InterfaceResidues`, `MPNN_score`, `MPNN_seq_recovery`, then `DesignTime`,
`Notes` and the three settings columns at the end.

Every metric below appears six times, as `Average_X` and `1_X` to `5_X`, one per
AlphaFold2 model:

`pLDDT`, `pTM`, `i_pTM`, `pAE`, `i_pAE`, `i_pLDDT`, `ss_pLDDT`, `Unrelaxed_Clashes`,
`Relaxed_Clashes`, `Binder_Energy_Score`, `Surface_Hydrophobicity`,
`ShapeComplementarity`, `PackStat`, `dG`, `dSASA`, `dG/dSASA`, `Interface_SASA_%`,
`Interface_Hydrophobicity`, `n_InterfaceResidues`, `n_InterfaceHbonds`,
`InterfaceHbondsPercentage`, `n_InterfaceUnsatHbonds`, `InterfaceUnsatHbondsPercentage`,
`Interface_Helix%`, `Interface_BetaSheet%`, `Interface_Loop%`, `Binder_Helix%`,
`Binder_BetaSheet%`, `Binder_Loop%`, `InterfaceAAs`, `Hotspot_RMSD`, `Target_RMSD`,
`Binder_pLDDT`, `Binder_pTM`, `Binder_pAE`, `Binder_RMSD`.

The four `Binder_` columns come from predicting the binder without the target. A binder
that only folds in the target's presence shows up there.

## `final_design_stats.csv`

`Rank` followed by exactly the columns of `mpnn_design_stats.csv`.

## `failure_csv.csv`

One column per filter, counting how many designs each rejected.
