# monstr-mace

MACE reconstruction of Bragg-edge neutron strain tomography with a hard mechanics constraint, applied to the FeCube
data (VENUS, IPTS-37480).

The reconstruction finds the iron density V and the six-component strain E on a voxel grid. It maximizes the Poisson
likelihood of the raw spectral counts (Harel's Bragg-edge model from `mbirtorch.hsnt.strain`) plus a density prior and a
strain prior. The strain must satisfy equilibrium inside the sample, be traction-free on its faces (MONSTR's
constraint) and have zero mean (an unloaded body's mean stress is zero). The solver is an outer Gauss–Newton loop whose subproblems are solved by MACE with four agents: a data agent
(block-Jacobi conjugate directions), a density-prior agent, a strain-prior agent and the constraint's projection. See
[docs/algorithm.md](docs/algorithm.md).

At 512³ (a 384³ crop, 23 M rays) one run takes 49 min on one H100 after a cached one-hour setup, with a 64 GB memory
peak.

## Installing

The package needs PyTorch with CUDA, Triton, and two sibling repositories:

* `mbirtorch`, the hsnt branch (`mbirtorch.hsnt.strain`: the spectral model and `TomoFit`)
* `monstr` (the constraint's stiffness, interior and traction helpers)

With all three repositories checked out side by side, either put them on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/monstr-mace:$PWD/mbirtorch-hsnt:$PWD/monstr"
```

or install this package without dependencies into an environment that already has the other two:

```bash
cd monstr-mace
pip install -e . --no-deps --no-build-isolation
```

## Data

Three environment variables locate the data:

| variable | what |
|---|---|
| `SPECTRAL_DATA` | the raw extraction's folder (`runs/`, written by `scripts/extract_venus_raw.py` on analysis.sns.gov) |
| `SPECTRAL_V4` | the v4 release's HDF5 file (`FeCube_strain_projections_v4.h5`: which run is which view) |
| `SPECTRAL_CACHE` | where the binned data and the setup's state are cached (default `$SPECTRAL_DATA/cache`) |

## Running

1. **Extract the raw counts** (once, on analysis.sns.gov): `python3 scripts/extract_venus_raw.py --out ~/fecube_spectral`.
2. **The support** from an MBIR attenuation CT: `python scripts/run_ct_support.py --bin 2 --out ct_mbir_b2`
   (`--bin 1` for the 512³ fit).
3. **The reconstruction**: `python scripts/run_mace.py --bin 16 --ct ct_mbir_b2 --out mace_32`.
   `--bin` sets the grid (512 / bin). The first run at a binning builds and caches the setup (data, calibration,
   density); later runs start from the cache.
4. **The figure**: `python scripts/plot_strain_slices.py mace_32`.

On a workstation whose GPU drives the displays, every script caps its GPU memory at `GPU_CAP_GB` (default 3 GB). On
Gautschi, `scripts/gautschi/run_mace.sbatch` and `run_ct_support.sbatch` set it to 80 GB for an H100:

```bash
sbatch --export=ALL,BIN=1 scripts/gautschi/run_ct_support.sbatch   # the 512^3 support
sbatch --array=1 scripts/gautschi/run_mace.sbatch                   # 512^3
```

## Layout

| path | contents |
|---|---|
| `monstr_mace/data.py` | reading the raw runs: transmissions, per-ray doses, detector positions, centring |
| `monstr_mace/ct_support.py` | the attenuation CT and the support mask |
| `monstr_mace/projectors.py`, `fused_projector.py` | the parallel-beam projectors (PyTorch, and Triton for the solve) |
| `monstr_mace/objective.py` | the objective: deviance plus priors |
| `monstr_mace/problem.py` | the setup: data, calibration, density, support |
| `monstr_mace/constraint.py` | the mechanics constraint and its projection |
| `monstr_mace/mace.py` | the solver |
| `scripts/` | the command-line steps and the Gautschi job scripts |
| `tests/` | checks on small synthetic geometries (need a CUDA GPU): `python -m pytest tests` |
