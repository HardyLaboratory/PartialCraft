#!/bin/bash
#SBATCH --job-name=bindcraft
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem 42gb
#SBATCH --time 48:00:00
#SBATCH --output=logs/bindcraft_%A.log

# Submission script for bindcraft_refactored.py. See bindcraft.slurm for the original
# entry point. Partition, QOS and any GPU constraint are cluster-specific: override them
# on the sbatch command line, or edit the directives above for your site.
#
#   sbatch ./refactored_bindcraft.slurm \
#       --settings  ./settings_target/mytarget.json \
#       --filters   ./settings_filters/default_filters.json \
#       --advanced  ./settings_advanced/default_4stage_multimer.json

# Initialise environment and modules. BINDCRAFT_ENV names the conda environment the
# installer built; conda resolves it under its own base unless the value is a path.
CONDA_BASE=$(conda info --base) || { echo "conda is not on PATH"; exit 1; }
BINDCRAFT_ENV="${BINDCRAFT_ENV:-${CONDA_BASE}/envs/BindCraft}"
source "${CONDA_BASE}/bin/activate" "${BINDCRAFT_ENV}" || { echo "cannot activate ${BINDCRAFT_ENV}"; exit 1; }
# Prepend, never replace: a cluster puts the CUDA runtime and the libraries of
# any loaded modules on this path, and overwriting it leaves jax with no GPU.
export LD_LIBRARY_PATH=${CONDA_BASE}/lib:${LD_LIBRARY_PATH}

# Get the directory where the bindcraft script is located
SCRIPT_DIR=$(dirname "$0")

# Parsing command line options
SETTINGS=""
# Relative to the script, not to wherever sbatch was run from: the defaults used to
# resolve against the submission directory, so submitting from anywhere but the
# repository root failed the file check with a path the user had never typed.
FILTERS="${SCRIPT_DIR}/settings_filters/default_filters.json"
ADVANCED="${SCRIPT_DIR}/settings_advanced/default_4stage_multimer.json"
TEMP=$(getopt -o s:f:a: --long settings:,filters:,advanced: -n 'refactored_bindcraft.slurm' -- "$@")
eval set -- "$TEMP"

while true ; do
    case "$1" in
        -s|--settings) SETTINGS="$2" ; shift 2 ;;
        -f|--filters) FILTERS="$2" ; shift 2 ;;
        -a|--advanced) ADVANCED="$2" ; shift 2 ;;
        --) shift ; break ;;
        *) echo "Invalid Option" ; exit 1 ;;
    esac
done

# Ensure that SETTINGS is not empty
if [ -z "$SETTINGS" ]; then
    echo "Error: The -s or --settings option is required."
    exit 1
fi

echo "Running the BindCraft pipeline"
echo "Running binder design for target ${SETTINGS}"
echo "Design settings used: ${ADVANCED}"
echo "Filtering designs based on ${FILTERS}"

python -u "${SCRIPT_DIR}/bindcraft_refactored.py" --settings "${SETTINGS}" --filters "${FILTERS}" --advanced "${ADVANCED}"
