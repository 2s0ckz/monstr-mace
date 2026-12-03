#!/bin/bash
#SBATCH --job-name=cache_fullspec
#SBATCH --account=bouman
#SBATCH --partition=highmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_b%a_%j.out
#SBATCH --error=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_b%a_%j.err
# The full-spectrum load cache (data.load_all: spectral_b<B>_fullspec_v1.npz) built on a CPU node, B = the array index:
#   sbatch --array=1 cache_fullspec.sbatch     -> about 460 GB, 68 min (the GPU job then memory-maps it)
set -eo pipefail
S=/scratch/gautschi/jhouri/fecube_spectral
B=$SLURM_ARRAY_TASK_ID
module load conda 2>/dev/null || module load anaconda 2>/dev/null || true
source activate mbirtorch 2>/dev/null || conda activate mbirtorch
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
export SPECTRAL_DATA=$S/data SPECTRAL_V4=/scratch/gautschi/jhouri/fecube_v4/data/FeCube_strain_projections_v4.h5
export SPECTRAL_CACHE=$S/cache
cd ${CODE:-$S/code/monstr-mace}               # this repository on scratch
# this package and mbirtorch's hsnt branch (MBIRTORCH: a checkout or copy of it; the env's own mbirtorch lacks it)
export PYTHONPATH=$PWD:${MBIRTORCH:-/scratch/gautschi/jhouri/fecube_v4/pylib}
python -c "
import time
from monstr_mace import data as sd
t = time.time()
sd.load_all($B, source='fullspec', log=lambda *a: print(round(time.time() - t), 's', *a, flush=True))
print('built in', round(time.time() - t), 's', flush=True)
"
echo ALL_DONE
