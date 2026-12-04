#!/bin/bash
################## BindCraft installation script
################## specify conda/mamba folder, and installation folder for git repositories, and whether to use mamba or $pkg_manager
# Default value for pkg_manager
pkg_manager='conda'
cuda=''

# Define the short and long options
OPTIONS=p:c:
LONGOPTIONS=pkg_manager:,cuda:

# Parse the command-line options
PARSED=$(getopt --options=$OPTIONS --longoptions=$LONGOPTIONS --name "$0" -- "$@")
eval set -- "$PARSED"

# Process the command-line options
while true; do
  case "$1" in
    -p|--pkg_manager)
      pkg_manager="$2"
      shift 2
      ;;
    -c|--cuda)
      cuda="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      echo -e "Invalid option $1" >&2
      exit 1
      ;;
  esac
done

# Example usage of the parsed variables
echo -e "Package manager: $pkg_manager"
echo -e "CUDA: $cuda"

############################################################################################################
############################################################################################################
################## initialisation
SECONDS=0

# set paths needed for installation and check for conda installation
install_dir=$(pwd)
# micromamba, and mamba installed without conda, are standalone: they activate through their own shell hook
standalone=false
if [ "$pkg_manager" = "micromamba" ] || { [ "$pkg_manager" = "mamba" ] && ! command -v conda >/dev/null 2>&1; }; then
  standalone=true
fi

if $standalone; then
  # In interactive shells these are shell functions that this script does not inherit, so locate
  # the binary and load its shell hook, which defines the function and `activate`.
  if command -v "$pkg_manager" >/dev/null 2>&1; then
    export MAMBA_EXE="$(command -v "$pkg_manager")"
  fi
  # MAMBA_EXE inherited from an interactive shell must be this package manager's own binary
  [ "$(basename "$MAMBA_EXE")" = "$pkg_manager" ] && [ -x "$MAMBA_EXE" ] || { echo -e "Error: $pkg_manager binary not found. Set MAMBA_EXE or add $pkg_manager to PATH."; exit 1; }
  CONDA_BASE="${MAMBA_ROOT_PREFIX:-$("$MAMBA_EXE" info 2>/dev/null | sed -n 's/^ *base environment : *\([^ ]*\).*/\1/p')}"
  [ -n "$CONDA_BASE" ] || { echo -e "Error: could not determine the $pkg_manager root prefix. Set MAMBA_ROOT_PREFIX."; exit 1; }
  export MAMBA_ROOT_PREFIX="$CONDA_BASE"
  eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$CONDA_BASE")" || { echo -e "Error: $pkg_manager cannot be initialised."; exit 1; }
else
  CONDA_BASE=$(conda info --base 2>/dev/null) || { echo -e "Error: conda is not installed or cannot be initialised."; exit 1; }
fi
echo -e "Conda is installed at: $CONDA_BASE"

### BindCraft install begin, create base environment
echo -e "Installing BindCraft environment\n"
$pkg_manager create --name BindCraft python=3.10 -y || { echo -e "Error: Failed to create BindCraft conda environment"; exit 1; }
$pkg_manager env list | grep -w 'BindCraft' >/dev/null 2>&1 || { echo -e "Error: Conda environment 'BindCraft' does not exist after creation."; exit 1; }

# Load newly created BindCraft environment
echo -e "Loading BindCraft environment\n"
if $standalone; then
  $pkg_manager activate BindCraft || { echo -e "Error: Failed to activate the BindCraft environment."; exit 1; }
else
  source ${CONDA_BASE}/bin/activate ${CONDA_BASE}/envs/BindCraft || { echo -e "Error: Failed to activate the BindCraft environment."; exit 1; }
fi
[ "$CONDA_DEFAULT_ENV" = "BindCraft" ] || { echo -e "Error: The BindCraft environment is not active."; exit 1; }
echo -e "BindCraft environment activated at ${CONDA_BASE}/envs/BindCraft"

# install required conda packages
echo -e "Instaling conda requirements\n"
if [ -n "$cuda" ]; then
  CONDA_OVERRIDE_CUDA="$cuda" $pkg_manager install \
    pip pandas matplotlib 'numpy<2.0.0' biopython scipy pdbfixer seaborn libgfortran5 tqdm jupyter ffmpeg fsspec py3dmol \
    chex dm-haiku 'flax<0.10.0' dm-tree joblib ml-collections immutabledict optax \
    'jax>=0.4,<=0.6.0' 'jaxlib>=0.4,<=0.6.0=*cuda*' cuda-nvcc cudnn \
    -c conda-forge -c nvidia -y \
  || { echo -e "Error: Failed to install conda packages."; exit 1; }
else
  $pkg_manager install \
    pip pandas matplotlib 'numpy<2.0.0' biopython scipy pdbfixer seaborn libgfortran5 tqdm jupyter ffmpeg fsspec py3dmol \
    chex dm-haiku 'flax<0.10.0' dm-tree joblib ml-collections immutabledict optax \
    'jax>=0.4,<=0.6.0' 'jaxlib>=0.4,<=0.6.0' \
    -c conda-forge -c nvidia -y \
  || { echo -e "Error: Failed to install conda packages."; exit 1; }
fi

# Install PyRosetta
pip install pyrosetta-installer 
python3 -c 'import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()'

# install ColabDesign
# Pinned to the commit src/custom_design/colabdesign was forked from, which is the commit the
# apptainer images install. That partial copy patches individual files of this package and
# inherits the rest through the model class's MRO, so both halves have to come from one commit.
# The pin is a git reference rather than a release because PyPI carries a single colabdesign
# release, 1.1.1, which predates the fork base by two and a half years and calls jax.tree_map,
# a name the jax this script installs no longer provides.
echo -e "Installing ColabDesign\n"
command -v git >/dev/null 2>&1 || { echo -e "Error: git is required to install ColabDesign from its pinned commit"; exit 1; }
pip3 install 'colabdesign @ git+https://github.com/sokrypton/ColabDesign.git@e31a56fe1d9b4de25c8697f3a28b75892941cc72' --no-deps || { echo -e "Error: Failed to install ColabDesign"; exit 1; }
python -c "import colabdesign" >/dev/null 2>&1 || { echo -e "Error: colabdesign module not found after installation"; exit 1; }

# install nudgeMPNN
# The developability terms: biases added to ProteinMPNN's output logits. ProteinMPNN itself is
# unmodified and nothing is retrained, so this ships no weights. The patched decode loop needs
# jax, haiku and ColabDesign, which are already installed above, so no extra is requested here.
# The optional `esm` term additionally needs a converted ESM-2 checkpoint, produced once with
# `python -m nudgempnn.esm.convert`; it is not downloaded here because it is 2.6 GB and off by
# default.
echo -e "Installing nudgeMPNN\n"
pip3 install 'nudgeMPNN @ git+https://github.com/HardyLaboratory/NudgeMPNN.git' --no-deps || { echo -e "Error: Failed to install nudgeMPNN"; exit 1; }
python -c "import nudgempnn" >/dev/null 2>&1 || { echo -e "Error: nudgempnn module not found after installation"; exit 1; }

# AlphaFold2 weights
echo -e "Downloading AlphaFold2 model weights \n"
params_dir="${install_dir}/params"
params_file="${params_dir}/alphafold_params_2022-12-06.tar"

# download AF2 weights
mkdir -p "${params_dir}" || { echo -e "Error: Failed to create weights directory"; exit 1; }
wget -O "${params_file}" "https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar" || { echo -e "Error: Failed to download AlphaFold2 weights"; exit 1; }
[ -s "${params_file}" ] || { echo -e "Error: Could not locate downloaded AlphaFold2 weights"; exit 1; }

# extract AF2 weights
tar tf "${params_file}" >/dev/null 2>&1 || { echo -e "Error: Corrupt AlphaFold2 weights download"; exit 1; }
tar -xvf "${params_file}" -C "${params_dir}" || { echo -e "Error: Failed to extract AlphaFold2weights"; exit 1; }
[ -f "${params_dir}/params_model_5_ptm.npz" ] || { echo -e "Error: Could not locate extracted AlphaFold2 weights"; exit 1; }
rm -f "${params_file}" || { echo -e "Warning: Failed to remove AlphaFold2 weights archive"; }

# chmod executables
echo -e "Changing permissions for executables\n"
chmod +x "${install_dir}/functions/dssp" || { echo -e "Error: Failed to chmod dssp"; exit 1; }
chmod +x "${install_dir}/functions/DAlphaBall.gcc" || { echo -e "Error: Failed to chmod DAlphaBall.gcc"; exit 1; }

# make sure all required packages were installed
# packages installed via conda
conda_packages=(pip pandas libgfortran5 matplotlib numpy biopython scipy pdbfixer seaborn tqdm jupyter ffmpeg fsspec py3dmol chex dm-haiku dm-tree joblib ml-collections immutabledict optax jaxlib jax cuda-nvcc cudnn)
# packages installed via pip (checked with python import)
pip_packages=(pyrosetta colabdesign nudgempnn)
missing_packages=()

# Check conda packages
for pkg in "${conda_packages[@]}"; do
    $pkg_manager list "$pkg" | grep -w "$pkg" >/dev/null 2>&1 || missing_packages+=("$pkg")
done

# Check pip packages by import
for pkg in "${pip_packages[@]}"; do
    python -c "import ${pkg//-/_}" >/dev/null 2>&1 || missing_packages+=("$pkg")
done

# If any packages are missing, output error and exit
if [ ${#missing_packages[@]} -ne 0 ]; then
    echo -e "Error: The following packages are missing from the environment:"
    for pkg in "${missing_packages[@]}"; do
        echo -e " - $pkg"
    done
    exit 1
fi

# finish
if $standalone; then $pkg_manager deactivate; else conda deactivate; fi
echo -e "BindCraft environment set up\n"

############################################################################################################
############################################################################################################
################## cleanup
echo -e "Cleaning up ${pkg_manager} temporary files to save space\n"
$pkg_manager clean -a -y
echo -e "$pkg_manager cleaned up\n"

################## finish script
t=$SECONDS 
echo -e "Successfully finished BindCraft installation!\n"
echo -e "Activate environment using command: \"$pkg_manager activate BindCraft\""
echo -e "\n"
echo -e "Installation took $(($t / 3600)) hours, $((($t / 60) % 60)) minutes and $(($t % 60)) seconds."