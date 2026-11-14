#!/bin/bash
#SBATCH --job-name=bc_genequiv
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out

set -uo pipefail

EXP=${BC_EXP_DIR:?set BC_EXP_DIR to the experiment working directory}
ISO=${BC_CODE_DIR:?set BC_CODE_DIR to the mod-bindcraft checkout to bind-mount as /opt/BindCraft}
SIF=${BC_SIF:?set BC_SIF to the bindcraft-partial.sif image}
AF2=${BC_AF2_PARAMS:?set BC_AF2_PARAMS to the AlphaFold2 parameter directory}
SEED=42

echo "[host] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

# run <label> <entrypoint>
run_one () {
  local label="$1" entry="$2"
  local d="$EXP/$label"
  rm -rf "$d"; mkdir -p "$d/tmp"
  cp "$EXP"/settings.json "$EXP"/advanced_settings.json "$EXP"/filters.json "$EXP"/5o45_pd-l1.pdb "$d/"
  echo "=================== $label ($entry) seed=$SEED ==================="
  # timeout guards against an infinite loop if the single fixed-seed trajectory is rejected
  timeout 1500 apptainer exec --nv \
    --bind "$AF2":/af2params \
    --bind "$ISO":/opt/BindCraft \
    --bind "$EXP" \
    --env BINDCRAFT_FIXED_SEED="$SEED" \
    --env XDG_CACHE_HOME="$d/tmp" \
    --env MPLCONFIGDIR="$d/tmp" \
    "$SIF" bash -lc "cd '$d' && python /opt/BindCraft/$entry --settings settings.json --filters filters.json --advanced advanced_settings.json" \
    > "$d/run.log" 2>&1
  echo "[$label] exit=$? ; trajectory pdbs:"
  find "$d/designs/Trajectory" -name '*.pdb' 2>/dev/null | sort
}

run_one ref1  bindcraft_refactored.py   # refactored (src/) run 1
run_one ref2  bindcraft_refactored.py   # refactored (src/) run 2  -> noise floor vs ref1
run_one orig1 bindcraft.py              # original (functions/)     -> compare vs ref

echo "=================== ALL RUNS DONE ==================="
