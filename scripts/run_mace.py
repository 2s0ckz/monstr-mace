"""Reconstruct the FeCube's density and strain with MACE.

The script runs the setup (monstr_mace.problem.setup: data, calibration, density; cached), takes the stiffness weights
from the CT (problem.ct_fill: each voxel's fraction inside the CT's support), then runs the solver
(monstr_mace.mace.MaceVCD) from the setup's density and zero strain.  It writes to the folder --out:
  results.json   the arguments, the setup's time and size, and the solver's log per outer step
  vol_mace.npz   the result in the branch layout (y, x, z): V (n, n, n), E (n, n, n, 6) at the voxels (the shears
                 averaged from the edges), the support mask (the voxels with material), E_staggered (6, n, n, n) and
                 the stiffness weights w

The GPU memory is capped at GPU_CAP_GB (environment variable; default 3 GB, for a workstation GPU that drives the
displays).  Set GPU_CAP_GB=80 on an H100.

  python run_mace.py --bin 16 --ct <ct folder at binning 2> --out mace_32       # 32^3, a few minutes on a workstation
  python run_mace.py --bin 1 --ct <ct folder at binning 1> --out mace_512        # 512^3, one H100
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from monstr_mace import data as sd
from monstr_mace.constraint import Constraints
from monstr_mace.mace import MaceVCD, ProjectorOps, cells
from monstr_mace.problem import ct_fill, make_objective, setup
from monstr_mace.utils import cap_gpu_memory


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=int, required=True, help="detector binning of the fit (512 / bin is the grid)")
    ap.add_argument("--cal_bin", type=int, default=16, help="detector binning of the calibration")
    ap.add_argument("--ct", required=True, help="folder of the MBIR CT whose support gives the stiffness weights "
                    "(scripts/run_ct_support.py output; its binning must divide --bin)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=None, help="the setup's cache file (default: mace_state_b<bin>_c<cal_bin>.pt in "
                    "the data cache SPECTRAL_CACHE)")
    ap.add_argument("--outer", type=int, default=60, help="outer steps, at most (AverageStop normally ends the run first)")
    ap.add_argument("--inner", type=int, default=50, help="MACE iterations per outer step, at most (the inexact-Newton "
                    "tolerance normally ends them sooner)")
    ap.add_argument("--tau_ue", type=float, default=2.0, help="stop when the average of the last two iterates moved by "
                    "less than this (microstrain RMS) in one outer step, and return that average")
    ap.add_argument("--rho", type=float, default=0.9, help="MACE's Mann step")
    ap.add_argument("--c_tau", type=float, nargs=2, default=(16.0, 3.0), help="the metrics' scales c_V, c_E")
    ap.add_argument("--sweeps", type=int, default=2, help="the data agent's updates per call")
    ap.add_argument("--dens_iters", type=int, default=2, help="the density agent's red-black sweeps per call")
    a = ap.parse_args()
    cap_gpu_memory()
    os.makedirs(a.out, exist_ok=True)
    state = a.state or os.path.join(sd.CACHE, f"mace_state_b{a.bin}_c{a.cal_bin}.pt")
    st = setup(a.bin, a.cal_bin, cache_file=state)
    n, dev = st["n"], st["V"].device
    torch.cuda.synchronize()
    print("GPU after setup:", round(torch.cuda.max_memory_allocated() / 1e9, 3), "GB peak,",
          round(torch.cuda.memory_allocated() / 1e9, 3), "GB held", flush=True)
    log = dict(args=vars(a), setup_seconds=st["setup_seconds"], n=n, nfull=st["nfull"], rays=st["proj"].V)
    res_path = os.path.join(a.out, "results.json")

    def save():
        json.dump(log, open(res_path, "w"), indent=1, default=float)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    con = Constraints(ct_fill(a.ct, a.bin, n), dev)
    mask = con.M[0].bool()                                                    # the voxels with material
    ops = ProjectorOps(st["proj"])
    t_build = time.time() - t0
    chk = dict(gpu_peak_after_ops_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3))
    print("operators", round(t_build, 1), "s", chk, flush=True)
    V0 = st["V"]
    objective = make_objective(st, V0, torch.zeros(n, n, n, 1, 6, device=dev))   # the strain starts at zero
    mv = MaceVCD(objective, con, ops, mask, inner=a.inner, rho=a.rho, c_tau=a.c_tau, sweeps=a.sweeps,
                 dens_iters=a.dens_iters, log=lambda r: print("mace", r, flush=True))

    def keep(V_, E_):                                                         # after every outer step: the log
        log["mace"] = dict(history=mv.history, build_seconds=t_build, check=chk, Lambda_E=mv.LE,
                           gpu_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3))
        save()
    V, E = mv.run(V0[..., 0], torch.zeros(6, n, n, n, device=dev), outer=a.outer, callback=keep, tau_ue=a.tau_ue)
    log["mace"] = dict(history=mv.history, build_seconds=t_build, check=chk, Lambda_E=mv.LE, result=mv.result,
                       gpu_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3))
    save()
    np.savez_compressed(os.path.join(a.out, "vol_mace.npz"), V=V.cpu().numpy(), E=cells(E).cpu().numpy(),
                        mask=mask.cpu().numpy(), E_staggered=E.cpu().numpy(), w=con.w.cpu().numpy())


if __name__ == "__main__":
    main()
