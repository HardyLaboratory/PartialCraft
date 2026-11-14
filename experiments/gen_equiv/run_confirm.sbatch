#!/bin/bash
#SBATCH --job-name=bc_confirm
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=%x_%j.out

set -uo pipefail
SEED=42
EXP=${BC_EXP_DIR:?set BC_EXP_DIR to the experiment working directory}
TST=${BC_CODE_DIR:?set BC_CODE_DIR to the mod-bindcraft checkout (add_actifptm_metric-disabled variant)}
SIF=${BC_SIF:?set BC_SIF to the bindcraft-partial.sif image}
AF2=${BC_AF2_PARAMS:?set BC_AF2_PARAMS to the AlphaFold2 parameter directory}

echo "[host] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

# variant A: refactored src/ with add_actifptm_metric DISABLED, same pinned seed
d="$EXP/refA_noactifptm"
rm -rf "$d"; mkdir -p "$d/tmp"
cp "$EXP"/settings.json "$EXP"/advanced_settings.json "$EXP"/filters.json "$EXP"/5o45_pd-l1.pdb "$d/"
timeout 1500 apptainer exec --nv \
  --bind "$AF2":/af2params \
  --bind "$TST":/opt/BindCraft \
  --bind "$EXP" \
  --env BINDCRAFT_FIXED_SEED="$SEED" \
  --env XDG_CACHE_HOME="$d/tmp" \
  --env MPLCONFIGDIR="$d/tmp" \
  "$SIF" bash -lc "cd '$d' && python /opt/BindCraft/bindcraft_refactored.py --settings settings.json --filters filters.json --advanced advanced_settings.json" \
  > "$d/run.log" 2>&1
echo "[refA_noactifptm] exit=$? ; trajectory pdbs:"
find "$d/designs/Trajectory" -name '*.pdb' | sort
echo "DONE"
