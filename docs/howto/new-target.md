# Set up a new target

## 1. Trim the structure

Start from the smallest PDB that still contains the site you are designing against. A
smaller target is a faster trajectory and less GPU memory, and the BindCraft authors
recommend it over every other speed measure.

Keep the chains you want targeted and delete the rest. If a large target has one relevant
domain, cut to that domain, or keep it whole and use `target_crop_pos` /
`target_crop_radius`, which removes distal residues from the model rather than from the
file.

## 2. Use the published hotspots when there are any

Do not derive hotspots by eye or by a contact calculation. If the target appears in a
published binder-design paper, take its hotspot specification from that paper.

## 3. Write the settings file

```json
{
    "design_path": "/scratch/me/mytarget/",
    "binder_name": "mytarget",
    "starting_pdb": "./inputs/mytarget.pdb",
    "chains": "A",
    "target_hotspot_residues": "56,78,92",
    "lengths": [65, 150],
    "number_of_final_designs": 100
}
```

`target_hotspot_residues` accepts `1,2-10`, chain-prefixed `A1-10,B1-20`, a bare chain
letter `A` for the whole chain, or `null` to let AlphaFold2 choose the site.

> [!WARNING]
> Omitting `target_hotspot_residues` is not the same as setting it to `null` in every
> caller. A pipeline that supplies defaults can substitute a demo target's hotspots for a
> missing key, and the run then designs against the wrong site and reports nothing wrong.
> Set the key explicitly.

## 4. Run ten trajectories before running a thousand

```bash
python -u ./bindcraft_refactored.py \
    --settings ./settings_target/mytarget.json \
    --filters ./settings_filters/no_filters.json \
    --advanced ./settings_advanced/default_4stage_multimer.json
```

With `no_filters.json` every design is accepted, so a short run tells you what the metrics
look like on this target before any threshold hides them. Read `trajectory_stats.csv` and
check that `i_pAE` and `i_pTM` are in a plausible range and that the interface is where you
asked for it.

## 5. Then run the campaign

Switch to `default_filters.json`, set `number_of_final_designs`, and let it run. A run
pointed at the same `design_path` continues rather than restarting, so the short run above
is not wasted.
