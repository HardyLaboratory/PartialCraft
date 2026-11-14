#!/bin/bash
#SBATCH --job-name=bc_multiseed
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
#SBATCH --output=%x_%A_%a.out

set -uo pipefail

SEEDS=(1 7 13 42 101 256 777 2024)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

EXP=${BC_EXP_DIR:?set BC_EXP_DIR to the experiment working directory}/multiseed
SRC=${BC_EXP_DIR:?set BC_EXP_DIR to the experiment working directory}
ISO=${BC_CODE_DIR:?set BC_CODE_DIR to the mod-bindcraft checkout to bind-mount as /opt/BindCraft}
SIF=${BC_SIF:?set BC_SIF to the bindcraft-partial.sif image}
AF2=${BC_AF2_PARAMS:?set BC_AF2_PARAMS to the AlphaFold2 parameter directory}

echo "[host] task=$SLURM_ARRAY_TASK_ID seed=$SEED node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

run_one () {
  local label="$1" entry="$2"
  local d="$EXP/s${SEED}/$label"
  rm -rf "$d"; mkdir -p "$d/tmp"
  cp "$SRC"/settings.json "$SRC"/advanced_settings.json "$SRC"/filters.json "$SRC"/5o45_pd-l1.pdb "$d/"
  timeout 1500 apptainer exec --nv \
    --bind "$AF2":/af2params \
    --bind "$ISO":/opt/BindCraft \
    --bind "$EXP" \
    --env BINDCRAFT_FIXED_SEED="$SEED" \
    --env XDG_CACHE_HOME="$d/tmp" \
    --env MPLCONFIGDIR="$d/tmp" \
    "$SIF" bash -lc "cd '$d' && python /opt/BindCraft/$entry --settings settings.json --filters filters.json --advanced advanced_settings.json" \
    > "$d/run.log" 2>&1
  echo "[seed $SEED][$label] exit=$?"
}

run_one ref  bindcraft_refactored.py
run_one orig bindcraft.py
echo "[seed $SEED] DONE"
