#!/bin/bash
#SBATCH --job-name=ct_support
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=0-02:00:00
#SBATCH --output=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_%j.out
#SBATCH --error=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_%j.err
# The cube's support by MBIR at detector binning BIN:
#   sbatch --export=ALL,BIN=1 run_ct_support.sbatch        -> $S/ct/ct_mbir_b1 (the support for the 512^3 fit)
set -eo pipefail
S=/scratch/gautschi/jhouri/fecube_spectral
module load conda 2>/dev/null || module load anaconda 2>/dev/null || true
source activate mbirtorch 2>/dev/null || conda activate mbirtorch
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MBIRTORCH_NUM_DEVICES=1
export SPECTRAL_DATA=$S/data SPECTRAL_V4=/scratch/gautschi/jhouri/fecube_v4/data/FeCube_strain_projections_v4.h5
export SPECTRAL_CACHE=$S/cache
export GPU_CAP_GB=80
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ${CODE:-$S/code/monstr-mace}               # this repository on scratch
# this package and mbirtorch's hsnt branch (MBIRTORCH: a checkout or copy of it; the env's own mbirtorch lacks it)
export PYTHONPATH=$PWD:${MBIRTORCH:-/scratch/gautschi/jhouri/fecube_v4/pylib}
python scripts/run_ct_support.py --bin $BIN --iters 20 --out $S/ct/ct_mbir_b$BIN
echo ALL_DONE
