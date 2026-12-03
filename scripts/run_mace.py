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
import hashlib
import json
import os
import time

import numpy as np
import torch

from monstr_mace import data as sd
from monstr_mace.constraint import Constraints
from monstr_mace.mace import INNER_MAX, INNER_TOL, MaceVCD, ProjectorOps, cells
from monstr_mace.problem import ct_fill, hold_kernel, make_objective, refit_indices, setup
from monstr_mace.reduced import ReducedLikelihood
from monstr_mace.utils import cap_gpu_memory


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=int, required=True, help="detector binning of the fit (512 / bin is the grid)")
    ap.add_argument("--cal_bin", type=int, default=16, help="detector binning of the calibration")
    ap.add_argument("--cal_rounds", type=int, default=30, help="the calibration's rounds, at most (0: Harel's warm-up "
                    "only)")
    ap.add_argument("--ct", required=True, help="folder of the MBIR CT whose support gives the stiffness weights "
                    "(scripts/run_ct_support.py output; its binning must divide --bin)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="window", choices=sd.SOURCES, help="the data: window (raw counts, 3.85-4.30 A) "
                    "or fullspec (every frame, 1.00-6.03 A)")
    ap.add_argument("--state", default=None, help="the setup's cache file (default: mace_state_b<bin>_c<cal_bin>[r<cal_rounds>]_v3[_<source>]"
                    ".pt in the data cache SPECTRAL_CACHE; v3: Harel's mbirtorch hsnt-split2 model, the tabulated "
                    "spectrum and the Ikeda-Carpenter kernel)")
    ap.add_argument("--outer", type=int, default=60, help="outer steps, at most (AverageStop normally ends the run first)")
    ap.add_argument("--inner", type=int, default=INNER_MAX, help="MACE iterations per outer step, at most (--inner_tol "
                    "normally ends them sooner)")
    ap.add_argument("--tau_ue", type=float, default=2.0, help="stop when the average of the last two iterates moved by "
                    "less than this (microstrain RMS) in one outer step, and return that average")
    ap.add_argument("--kernel", type=float, nargs=6, default=None, metavar=("S0", "S1", "A0", "A1", "LAM_R", "T_S"),
                    help="hold the Ikeda-Carpenter resolution kernel at these values (Angstrom; Harel's kernel_values, "
                    "e.g. his Ni cylinder calibration 0 0.00118 0.00039 0.00059 0 0.0002)")
    ap.add_argument("--cal_joint_contamination", action="store_true", help="as --cal_joint, with the contamination's "
                    "per-bin shares in the same joint step")
    ap.add_argument("--cal_moments", action="store_true", help="with --cal_joint: the calibration's sums through moments "
                    "of the data in each ray's iron amount (calmoments) instead of the full model's passes")
    ap.add_argument("--cal_joint", action="store_true", help="the calibration's global and per-ray iron steps taken "
                    "jointly (problem.joint_global_step) instead of alternating")
    ap.add_argument("--cal_hold_after", type=int, default=None, help="the calibration re-estimates the contamination's "
                    "L1 thresholds in its first N rounds only, then holds them (default: every round)")
    ap.add_argument("--edge_width", type=float, default=None, help="every Bragg edge's minimum width, in fine "
                    "wavelength bins (Hybrid2.edge_width_min; set from the calibration on): makes the model smooth in "
                    "the strain (sharp edges make it kinked at every fine-bin crossing)")
    ap.add_argument("--reduced", action="store_true", help="evaluate the likelihood through the reduced model "
                    "(monstr_mace.reduced): each ray's data reduced to a few numbers")
    ap.add_argument("--reduced_terms", type=int, nargs=2, default=(12, 64), metavar=("N_W", "N_EPS"),
                    help="the reduced model's series terms in the iron amount and the strain")
    ap.add_argument("--reduced_eps", type=float, default=5000.0, help="the reduced model's strain box, +- this "
                    "(microstrain, the strain the data see, delta included)")
    ap.add_argument("--kernel_start", type=float, nargs=6, default=None, metavar=("S0", "S1", "A0", "A1", "LAM_R", "T_S"),
                    help="start the resolution kernel at these values after the warm-up and let the calibration fit it "
                    "(Angstrom; e.g. Harel's Ni cylinder calibration)")
    ap.add_argument("--keep_checkpoints", action="store_true", help="keep every outer step's iterate "
                    "(checkpoint_<step>.npz), not only the last (checkpoint.npz)")
    ap.add_argument("--stop_at", type=float, default=None, help="a wall-clock deadline (Unix time): no outer step starts "
                    "after it; the solve then returns the average of its last two iterates and writes vol_mace.npz as "
                    "usual (for a batch job's time limit: leave room for one outer step and the saving)")
    ap.add_argument("--inner_tol", type=float, default=INNER_TOL, help="the inner loop ends once the agents' spread "
                    "is below this, relative to the outer step")
    ap.add_argument("--rho", type=float, default=0.9, help="MACE's Mann step")
    ap.add_argument("--c_tau", type=float, nargs=2, default=(16.0, 3.0), help="the metrics' scales c_V, c_E")
    ap.add_argument("--sweeps", type=int, default=2, help="the data agent's updates per call")
    ap.add_argument("--dens_iters", type=int, default=2, help="the density agent's red-black sweeps per call")
    ap.add_argument("--loop_globals", nargs="+", default=None, help="with --reduced: global groups (problem.refit_indices, "
                    "e.g. h c) fitted after every outer step at the rays held, the reduced model then rebuilt "
                    "(MaceVCD's loop_globals); the contamination stays as calibrated")
    a = ap.parse_args()
    cap_gpu_memory()
    os.makedirs(a.out, exist_ok=True)
    tag = "" if a.source == "window" else f"_{a.source}"
    cal = f"c{a.cal_bin}" if a.cal_rounds == 30 else f"c{a.cal_bin}r{a.cal_rounds}"
    if a.kernel is not None:                                                  # the held kernel in the cache's name
        cal += "k" + hashlib.sha1(repr([float(v) for v in a.kernel]).encode()).hexdigest()[:6]
    elif a.kernel_start is not None:                                          # or the kernel's start
        cal += "ks" + hashlib.sha1(repr([float(v) for v in a.kernel_start]).encode()).hexdigest()[:6]
    if a.edge_width:
        cal += f"w{a.edge_width:g}"
    if a.cal_hold_after is not None:
        cal += f"h{a.cal_hold_after}"
    if a.reduced:
        cal += "R"
    if a.cal_moments:
        cal += "M"
    if a.cal_joint_contamination:
        cal += "jc"
    elif a.cal_joint:
        cal += "j"
    state = a.state or os.path.join(sd.CACHE, f"mace_state_b{a.bin}_{cal}_v3{tag}.pt")
    st = setup(a.bin, a.cal_bin, cache_file=state, cal_rounds=a.cal_rounds, source=a.source, kernel=a.kernel,
               kernel_start=a.kernel_start, edge_width=a.edge_width, cal_hold_after=a.cal_hold_after,
               cal_joint="contamination" if a.cal_joint_contamination else a.cal_joint,
               reduced=(a.reduced_terms[0], a.reduced_terms[1], 1e-6 * a.reduced_eps) if a.reduced else None,
               cal_moments=a.cal_moments)
    if a.edge_width:                                                          # (kept in the cached model too)
        st["fit"].M.edge_width_min = a.edge_width * float(st["fit"].M.hf)
    n, dev = st["n"], st["V"].device
    torch.cuda.synchronize()
    print("GPU after setup:", round(torch.cuda.max_memory_allocated() / 1e9, 3), "GB peak,",
          round(torch.cuda.memory_allocated() / 1e9, 3), "GB held", flush=True)
    log = dict(args=vars(a), setup_seconds=st["setup_seconds"], setup_phase_seconds=st.get("phase_seconds"), n=n,
               nfull=st["nfull"], rays=st["proj"].V)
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
    if a.kernel is not None:                                                  # (the setup held it already)
        hold_kernel(st["fit"], a.kernel)
    objective = make_objective(st, V0, torch.zeros(n, n, n, 1, 6, device=dev))   # the strain starts at zero
    fit = st["fit"]
    sl_a = fit.M.slices[0]["a"]
    loop_idx = refit_indices(fit.M, a.loop_globals) if a.loop_globals else []
    V, E, d = V0[..., 0], torch.zeros(6, n, n, n, device=dev), 0.0
    if a.reduced:                                                             # the reduced model at the start
        t1 = time.time()
        objective.V, objective.E = V[..., None], MaceVCD.seen(E, d)
        objective.sync()
        red = ReducedLikelihood(fit, 1.15 * float(fit.W.max()), -1e-6 * a.reduced_eps, 1e-6 * a.reduced_eps,
                                n_W=a.reduced_terms[0], n_eps=a.reduced_terms[1], free=loop_idx)
        red.reduce_data()
        out = dict(check=red.check(), full=objective.data_loss())             # the full model's deviance here
        objective.reduced = red
        out.update(reduced=objective.data_loss(), seconds=round(time.time() - t1, 1), ranks=(red.rank_a, red.rank_b))
        print("reduced likelihood at the start:", {k: v for k, v in out.items() if k != "check"}, flush=True)
        chk["reduced_start"] = out
    mv = MaceVCD(objective, con, ops, mask, inner=a.inner, rho=a.rho, c_tau=a.c_tau, sweeps=a.sweeps,
                 dens_iters=a.dens_iters, inner_tol=a.inner_tol, loop_globals=loop_idx or None,
                 log=lambda r: print("mace", r, flush=True))

    def keep(V_, E_, d_):                                                     # after every outer step: the log and the
        if objective.reduced is not None:                                     # iterate, so that a stopped run keeps it
            chk["reduced_outside_last"] = objective.reduced.outside
        log["mace"] = dict(history=mv.history, build_seconds=t_build, check=chk, Lambda_E=mv.LE,
                           gpu_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3))
        save()
        it = dict(V=V_.cpu().numpy(), E_staggered=E_.cpu().numpy(), lattice_offset=d_,
                  globals=fit.g.cpu().numpy(), outer=len(mv.history) - 1)
        tmp = os.path.join(a.out, "checkpoint.partial.npz")                 # written whole, then renamed: a job
        np.savez_compressed(tmp, **it)                                      # killed while saving keeps the last one
        os.replace(tmp, os.path.join(a.out, "checkpoint.npz"))
        if a.keep_checkpoints:
            np.savez_compressed(os.path.join(a.out, f"checkpoint_{it['outer']:03d}.npz"), **it)

    limit = None if a.stop_at is None else max(a.stop_at - time.time(), 1.0)
    V, E, d = mv.run(V, E, d, outer=a.outer, callback=keep, tau_ue=a.tau_ue, time_limit=limit)
    a_cal = float(fit.g[sl_a])
    log["mace"] = dict(history=mv.history, build_seconds=t_build, check=chk, Lambda_E=mv.LE, result=mv.result,
                       gpu_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3))
    log["lattice"] = dict(a_calibration=a_cal, offset=d, a_stress_free=a_cal * (1 + d))
    log["globals"] = [float(x) for x in fit.g]
    save()
    np.savez_compressed(os.path.join(a.out, "vol_mace.npz"), V=V.cpu().numpy(), E=cells(E).cpu().numpy(),
                        mask=mask.cpu().numpy(), E_staggered=E.cpu().numpy(), w=con.w.cpu().numpy(),
                        lattice_offset=d, a_stress_free=a_cal * (1 + d))

if __name__ == "__main__":
    main()
