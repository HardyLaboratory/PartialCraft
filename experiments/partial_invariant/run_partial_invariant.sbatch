#!/bin/bash
#SBATCH --job-name=bc_partinv
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=%x_%j.out
set -uo pipefail
SEED=42
EXP=${BC_EXP_DIR:?set BC_EXP_DIR to the experiment working directory}
ISO=${BC_CODE_DIR:?set BC_CODE_DIR to the mod-bindcraft checkout}
SIF=${BC_SIF:?set BC_SIF to the bindcraft-partial.sif image}
AF2=${BC_AF2_PARAMS:?set BC_AF2_PARAMS to the AlphaFold2 parameter directory}
d="$EXP/partial_inv"; rm -rf "$d"; mkdir -p "$d/tmp"
cp "$EXP"/settings_partial.json "$d/settings.json"
cp "$EXP"/advanced_partial.json "$d/advanced.json"
cp "$EXP"/filters.json "$EXP"/examplebinder.pdb "$d/"
timeout 2400 apptainer exec --nv --bind "$AF2":/af2params --bind "$ISO":/opt/BindCraft --bind "$EXP"   --env BINDCRAFT_FIXED_SEED="$SEED" --env XDG_CACHE_HOME="$d/tmp" --env MPLCONFIGDIR="$d/tmp"   "$SIF" bash -lc "cd '$d' && python /opt/BindCraft/bindcraft_refactored.py --settings settings.json --filters filters.json --advanced advanced.json"   > "$d/run.log" 2>&1
echo "[partial_inv] exit=$?"; find "$d/designs/Trajectory" -name '*.pdb' | sort
grep -h "fix_pos\|Fixed positions\|Design Complete\|too low\|Error" "$d/run.log" | head
