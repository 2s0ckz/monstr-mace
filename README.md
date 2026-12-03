# monstr-mace

MACE reconstruction of Bragg-edge neutron strain tomography with a hard mechanics constraint, applied to the FeCube
data (VENUS, IPTS-37480).

The reconstruction finds the iron density V and the six-component strain E on a voxel grid. It maximizes the Poisson
likelihood of the raw spectral counts (Harel's Bragg-edge model from `mbirtorch.hsnt.strain`) plus a density prior and a
strain prior, subject to a hard mechanics constraint. The solver is an outer Gauss–Newton loop whose subproblems are
solved by MACE with four agents: a data agent (block-Jacobi conjugate directions), a density-prior agent, a
strain-prior agent and the constraint's projection. See [docs/algorithm.md](docs/algorithm.md).

The strain lives on a staggered grid: normal strains at the voxel centres, shears on the voxel edges. Equilibrium is
the discrete principle of virtual work at the voxel faces, with each voxel's stiffness weighted by its fraction of
material (from the CT's support and, near its surface, the CT's attenuation), so the free surface is traction-free without differencing the stress across it, and the mean stress
is zero. The strain prior penalizes the incompatibility (the source of the residual stress) over the rows that lie
inside the material.

On the full spectrum (2,861 wavelength bins) one run takes about 7 min at 64³ on a workstation GPU (RTX 3070). At 512³
(a 384³ crop, 23 M rays) the setup takes 98 min once on an H100 and is cached; the solve then takes about 1.5 h.

## Installing

The package needs PyTorch with CUDA, Triton, and the sibling repository `mbirtorch`, hsnt branch
(`mbirtorch.hsnt.strain`: the spectral model and `TomoFit`). A few changes this package needs from that branch, which
it does not have yet (a minimum edge width, held contamination thresholds, lower-memory kernel Jacobians, pickling of a
saved fit, projector geometry keys, the GPU memory cap in its budget), are applied from here when `monstr_mace` is
imported (`monstr_mace/mbirtorch_hooks.py`); each is skipped once the branch has it.

With both repositories checked out side by side, either put them on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/monstr-mace:$PWD/mbirtorch-hsnt"
```

or install this package without dependencies into an environment that already has `mbirtorch`:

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

The full-spectrum pipeline (Harel's autoreduced copy of every wavelength frame) first bins the TIFFs
(`scripts/reduce_fullspec.py OUT 40 B`, linked as `$SPECTRAL_DATA/fullspec_b<B>`), then runs, for example at 64³:

```bash
python scripts/run_mace.py --bin 8 --source fullspec --ct ct_mbir_b2 --kernel 0 0.00118 0.00039 0.00059 0 0.0002   --cal_joint --cal_rounds 5 --cal_moments --edge_width 0.5 --reduced --reduced_terms 12 128 --reduced_eps 4000   --loop_globals h c --out fullspec_64
```

The resolution kernel is held at Harel's nickel calibration (`--kernel`); the edge heights and the smooth part are
refit after every outer step (`--loop_globals h c`).

On a workstation whose GPU drives the displays, every script caps its GPU memory at `GPU_CAP_GB` (default 3 GB). On
Gautschi, `scripts/gautschi/run_mace.sbatch` and `run_ct_support.sbatch` set it to 80 GB for an H100:

```bash
sbatch --export=ALL,BIN=1 scripts/gautschi/run_ct_support.sbatch   # the 512^3 support
sbatch --array=1 scripts/gautschi/run_mace.sbatch                   # 512^3, the 278-bin window
sbatch --array=1 scripts/gautschi/reduce_fullspec.sbatch            # 512^3 on the full spectrum: bin the TIFFs,
sbatch --array=1 scripts/gautschi/cache_fullspec.sbatch             # build the load cache on a CPU node,
sbatch scripts/gautschi/run_mace_fullspec_512.sbatch                # then the run (two GPUs' share of host memory)
```

## Layout

| path | contents |
|---|---|
| `monstr_mace/data.py` | reading the raw runs: transmissions, per-ray doses, detector positions, centring |
| `monstr_mace/ct_support.py` | the attenuation CT and the support mask |
| `monstr_mace/projectors.py`, `fused_projector.py` | the parallel-beam projectors (PyTorch, and Triton for the solve) |
| `monstr_mace/objective.py` | the objective: deviance plus priors |
| `monstr_mace/problem.py` | the setup: data, calibration, density, support |
| `monstr_mace/calmoments.py` | the calibration's sums through moments of the data in each ray's iron amount |
| `monstr_mace/reduced.py` | the reduced likelihood: each ray's data as a few numbers, its misfit a polynomial in (W, ε) |
| `monstr_mace/tables/fe_alpha.npz` | iron's cross-section table (`scripts/make_fe_table.py`, from NCrystal) |
| `monstr_mace/staggered.py` | the staggered grid's difference operators (strain, divergence, incompatibility) |
| `monstr_mace/stencil.py` | those operators as single Triton kernels (constant-coefficient periodic stencils) |
| `monstr_mace/constraint.py` | the mechanics constraint (virtual work at the faces) and its projection |
| `monstr_mace/mace.py` | the solver and its agents (data, density, incompatibility prior, constraint) |
| `monstr_mace/plotting.py`, `utils.py` | central slices of a result; the GPU memory cap |
| `monstr_mace/mbirtorch_hooks.py` | the changes this package needs from mbirtorch's hsnt branch, applied at import |
| `scripts/` | the command-line steps and the Gautschi job scripts |
| `tests/` | checks on small synthetic geometries (need a CUDA GPU): `python -m pytest tests` |
