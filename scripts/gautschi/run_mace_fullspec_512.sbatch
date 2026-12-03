#!/bin/bash
#SBATCH --job-name=mace512fs
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=28
#SBATCH --time=05:30:00
#SBATCH --output=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_%j.out
#SBATCH --error=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_%j.err
# 512^3 on the full spectrum: reduced likelihood, Ni kernel held, edge heights and smooth part refit after every outer
# step, at most 100 MACE iterations per outer step.  Needs reduce_fullspec.sbatch and cache_fullspec.sbatch at B = 1
# first.  Two GPUs' share of the node for its host memory (28 CPUs, 258 GB: the ai partition gives 14 CPUs and 129 GB
# per GPU): the kept rays' transmission (132 GB) and the reduced likelihood's per-ray numbers (48 GB) live in pinned
# host memory; the solve uses one GPU (62 GB at most).  12-03: setup 98 min (cached after), solve 96 min.
set -eo pipefail
S=/scratch/gautschi/jhouri/fecube_spectral
module load conda 2>/dev/null || module load anaconda 2>/dev/null || true
source activate mbirtorch 2>/dev/null || conda activate mbirtorch
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MBIRTORCH_NUM_DEVICES=1
export SPECTRAL_DATA=$S/data SPECTRAL_V4=/scratch/gautschi/jhouri/fecube_v4/data/FeCube_strain_projections_v4.h5
export SPECTRAL_CACHE=$S/cache TRITON_CACHE_DIR=$S/triton_cache GPU_CAP_GB=80
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ${CODE:-$S/code/monstr-mace}               # this repository on scratch
# this package and mbirtorch's hsnt branch (MBIRTORCH: a checkout or copy of it; the env's own mbirtorch lacks it)
export PYTHONPATH=$PWD:${MBIRTORCH:-/scratch/gautschi/jhouri/fecube_v4/pylib}
OUT=$S/runs/${NAME:-fullspec_512}
STOP_AT=$(( $(date +%s) + 15300 ))          # no outer step starts after 4 h 15 min: room for one more and the saving
python -u -W ignore scripts/run_mace.py --bin 1 --source fullspec --ct $S/ct/ct_mbir_b1 \
  --kernel 0 0.00118 0.00039 0.00059 0 0.0002 --cal_joint --cal_rounds 5 --cal_moments --edge_width 0.5 \
  --reduced --reduced_terms 12 128 --reduced_eps 4000 --loop_globals h c --inner 100 --stop_at $STOP_AT --out $OUT
python scripts/plot_strain_slices.py $OUT || true
echo ALL_DONE
