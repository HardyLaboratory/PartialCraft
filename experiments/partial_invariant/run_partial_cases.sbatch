#!/bin/bash
#SBATCH --job-name=bc_partcase
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --array=0-1
#SBATCH --output=%x_%A_%a.out
set -uo pipefail
# case params: SEED | POSITIONS | FIXSEQ | TAG
SEEDS=(7 42); POSS=("1-20,60-88" "27-88"); FIXS=(true false); TAGS=(noncontig_fixseq fixseqFalse)
i=$SLURM_ARRAY_TASK_ID
SEED=${SEEDS[$i]}; POS=${POSS[$i]}; FIXSEQ=${FIXS[$i]}; TAG=${TAGS[$i]}
EXP=${BC_EXP_DIR:?set BC_EXP_DIR to the experiment working directory}; ISO=${BC_CODE_DIR:?set BC_CODE_DIR to the mod-bindcraft checkout}
SIF=${BC_SIF:?set BC_SIF to the bindcraft-partial.sif image}
AF2=${BC_AF2_PARAMS:?set BC_AF2_PARAMS to the AlphaFold2 parameter directory}
d="$EXP/partcase_$TAG"; rm -rf "$d"; mkdir -p "$d/tmp"
python3 - "$d" "$POS" "$FIXSEQ" <<PY
import json,sys,shutil
d,pos,fixseq=sys.argv[1],sys.argv[2],sys.argv[3]=="true"
M="${BC_PROTEINDJ_DIR:?set BC_PROTEINDJ_DIR to the proteindj checkout holding lib/}"
s={"design_path":"designs","binder_name":"batch_part","starting_pdb":"examplebinder.pdb","chains":"B","binder_chain":"A","design_mode":"partial","target_hotspot_residues":"","lengths":[88],"number_of_final_designs":1,"positions":pos}
a=json.load(open(f"{M}/mod-bindcraft/settings_advanced/partial/partial_design_4stage.json"))
a["enable_mpnn"]=False;a["max_trajectories"]=1;a["af_params_dir"]="/af2params";a["omit_AAs"]="";a["fix_seq"]=fixseq
json.dump(s,open(f"{d}/settings.json","w"));json.dump(a,open(f"{d}/advanced.json","w"))
shutil.copy(f"{M}/lib/examplebinder.pdb",f"{d}/examplebinder.pdb")
shutil.copy(f"{EXP}/filters.json",f"{d}/filters.json")
PY
timeout 2400 apptainer exec --nv --bind "$AF2":/af2params --bind "$ISO":/opt/BindCraft --bind "$EXP"   --env BINDCRAFT_FIXED_SEED="$SEED" --env XDG_CACHE_HOME="$d/tmp" --env MPLCONFIGDIR="$d/tmp"   "$SIF" bash -lc "cd '$d' && python /opt/BindCraft/bindcraft_refactored.py --settings settings.json --filters filters.json --advanced advanced.json"   > "$d/run.log" 2>&1
echo "[$TAG seed=$SEED pos=$POS fix_seq=$FIXSEQ] exit=$?"; find "$d/designs/Trajectory" -name '*.pdb'
