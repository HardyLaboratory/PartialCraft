# Tutorial part 1: Design a binder against PD-L1

This runs the example that ships with the repository: de novo binders against PD-L1, the
target from the BindCraft paper. It assumes [installation](install.md) is done and
`conda activate BindCraft` has been run.

## Write a target settings file

Copy the shipped one and edit the two paths in it, which point at Google Colab:

```bash
cp settings_target/PDL1.json settings_target/my_pdl1.json
```

```json
{
    "design_path": "/scratch/me/pdl1_run/",
    "binder_name": "PDL1",
    "starting_pdb": "./example/PDL1.pdb",
    "chains": "A",
    "target_hotspot_residues": "56",
    "lengths": [65, 150],
    "number_of_final_designs": 100
}
```

Each key:

`design_path`
: Where the run writes. It is created if it does not exist, and a run pointed at an
  existing output directory resumes rather than starting over.

`binder_name`
: The prefix on every design's name.

`starting_pdb`
: The target structure. Trim it to the smallest structure that still contains the site you
  are targeting: a smaller target is a faster trajectory and less GPU memory.

`chains`
: Which chains of that PDB are the target. Everything else in the file is ignored.

`target_hotspot_residues`
: Which target residues the binder should contact. `"56"` is one residue; `"1,2-10"` is a
  set; `"A1-10,B1-20"` is chain-specific; `"A"` is a whole chain. Set it to `null` to let
  AlphaFold2 pick the site.

`lengths`
: The range the binder length is drawn from, per trajectory.

`number_of_final_designs`
: The run stops once this many designs have passed every filter.

## Run it

```bash
python -u ./bindcraft_refactored.py \
    --settings ./settings_target/my_pdl1.json \
    --filters ./settings_filters/default_filters.json \
    --advanced ./settings_advanced/default_4stage_multimer.json
```

`-u` is worth having: the pipeline reports per trajectory on stdout, and without it the
output arrives in blocks.

## What you will see

For each trajectory:

```
Starting trajectory: PDL1_l97_s31415
Stage 1: Test Logits
...
Trajectory took: 2m 14s
```

Then one of two outcomes. The trajectory terminates early -- at a pLDDT gate, on clashes,
or with too few interface contacts -- and the reason is printed; or it completes,
ProteinMPNN designs sequences for it, and each is predicted and scored. The filters are
applied to those designed sequences, not to the trajectory.

> [!NOTE]
> Earlier versions of this page described a third outcome, a trajectory that completes
> and then fails "the trajectory filters". There was a check in the code that looked
> like that, but it could never reject anything, and it has been removed. Every
> threshold in a filters file applies to a designed sequence.

A trajectory that terminates early is not a failure of the run. BindCraft aborts a
trajectory whose loss shows it is not going anywhere, which is what makes a campaign
affordable. Expect a substantial fraction of trajectories to end this way.

## How long

A trajectory is a few minutes on a current GPU, so a hundred accepted designs is a
campaign of hours to days depending on the target. Targets differ by more than an order of
magnitude in how many trajectories they need per accepted design. The BindCraft authors
recommend planning for several hundred trajectories, and a few thousand for a hard target.

## Next

[Part 2](tutorial02.md) reads what the run wrote.
