#!/bin/bash
#SBATCH --job-name=fullspec
#SBATCH --account=bouman
#SBATCH --partition=cpu
#SBATCH --qos=standby
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_b%a_%j.out
#SBATCH --error=/scratch/gautschi/jhouri/fecube_spectral/logs/%x_b%a_%j.err
# Harel's full-spectrum TIFFs reduced to B x B detector bins (scripts/reduce_fullspec.py), B = the array index:
#   sbatch --array=1 reduce_fullspec.sbatch    -> $S/fullspec_b1 (233 GB, float16; about 7 min with 40 workers)
# The loader finds it as $SPECTRAL_DATA/fullspec_b<B> (a symbolic link to it).  Folders already written are skipped.
set -eo pipefail
S=/scratch/gautschi/jhouri/fecube_spectral
B=$SLURM_ARRAY_TASK_ID
module load conda 2>/dev/null || module load anaconda 2>/dev/null || true
source activate mbirtorch 2>/dev/null || conda activate mbirtorch
cd ${CODE:-$S/code/monstr-mace}               # this repository on scratch
python scripts/reduce_fullspec.py $S/fullspec_b$B 40 $B
echo ALL_DONE
