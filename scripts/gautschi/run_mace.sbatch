#!/bin/bash
#SBATCH --job-name=mace
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_b%a_%j.out
#SBATCH --error=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_b%a_%j.err
# MACE reconstruction of the FeCube at detector binning B = the array index, on one H100:
#   sbatch --array=1 run_mace.sbatch    -> 512^3 (the setup is built and cached first; CT support ct_mbir_b1)
#   sbatch --array=2 run_mace.sbatch    -> 256^3
# Output: $S/runs/mace_<512 / B>.  EXTRA="..." adds run_mace.py options.
set -eo pipefail
S=/scratch/gautschi/jhouri/fecube_spectral
B=$SLURM_ARRAY_TASK_ID
CT=$S/ct/ct_mbir_b$([ "$B" = 1 ] && echo 1 || echo 2)
module load conda 2>/dev/null || module load anaconda 2>/dev/null || true
source activate mbirtorch 2>/dev/null || conda activate mbirtorch
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SPECTRAL_DATA=$S/data SPECTRAL_V4=/scratch/gautschi/jhouri/fecube_v4/data/FeCube_strain_projections_v4.h5
export SPECTRAL_CACHE=$S/cache
export TRITON_CACHE_DIR=$S/triton_cache       # compiled Triton kernels on scratch, not the (nearly full) home
export GPU_CAP_GB=80
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ${CODE:-$S/code/monstr-mace}               # this repository on scratch
# this package and mbirtorch's hsnt branch (MBIRTORCH: a checkout or copy of it; the env's own mbirtorch lacks it)
export PYTHONPATH=$PWD:${MBIRTORCH:-/scratch/gautschi/jhouri/fecube_v4/pylib}
python scripts/run_mace.py --bin $B --ct $CT --out $S/runs/mace_$((512 / B)) $EXTRA
python scripts/plot_strain_slices.py $S/runs/mace_$((512 / B)) || true
echo ALL_DONE
