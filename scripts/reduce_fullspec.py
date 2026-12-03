"""Reduce Harel's full-spectrum copy of the FeCube data (the facility's autoreduced TIFFs: count-loss corrected, chips
aligned; 512 x 512 float32 per wavelength frame, 2861 frames per view) to B x B detector bins (default 8), for
copying.

For every view folder (x/y/z_axis_projections/angle_DDD_DDD) and open-beam folder (open_beam/observation_NN), writes
OUT/<same relative path>.npz with
  binned   (2861, 512 / B, 512 / B) float32: each frame summed over B x B pixel blocks (camera frame, as stored);
           float16 at B = 1 (the loader keeps the transmission in float16: 5e-4 rounding, far below the noise)
  sum_full (512, 512) float32: the sum over all frames at full resolution (for the per-view centring)
  nan      the number of non-finite pixel values met (counted, then treated as 0)
Folders already written are skipped, so a preempted job resumes.

  python reduce_fullspec.py OUT [workers] [B]
"""
import glob
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import tifffile

SRC = "/depot/bouman/data/ORNL/hsnt/3D_strain_FeCube/raw_data"
B = 8
NFRAMES = 2861


def reduce(folder):
    rel = os.path.relpath(folder, SRC)
    out = os.path.join(OUT, rel + ".npz")
    if os.path.exists(out):
        return rel, "skip", 0.0
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(folder, "wave_idx_*.tif")))
    assert len(files) == NFRAMES, (folder, len(files))
    nb = 512 // B
    Xb = np.zeros((NFRAMES, nb, nb), np.float16 if B == 1 else np.float32)
    S = np.zeros((512, 512), np.float64)
    nan = 0
    for k, f in enumerate(files):
        im = tifffile.imread(f)
        assert im.shape == (512, 512), (f, im.shape)
        im = im.astype(np.float64)
        bad = ~np.isfinite(im)
        if bad.any():
            nan += int(bad.sum())
            im[bad] = 0.0
        Xb[k] = im.reshape(nb, B, nb, B).sum((1, 3))
        S += im
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".partial.npz"
    np.savez(tmp, binned=Xb, sum_full=S.astype(np.float32), nan=nan,
             files=np.array([os.path.basename(f) for f in files]))
    os.replace(tmp, out)
    return rel, f"ok nan={nan}", time.time() - t0


if __name__ == "__main__":
    OUT = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    B = int(sys.argv[3]) if len(sys.argv) > 3 else B
    os.makedirs(OUT, exist_ok=True)
    shutil.copy(os.path.join(SRC, "wave_angstrom.npy"), os.path.join(OUT, "wave_angstrom.npy"))
    folders = sorted(glob.glob(os.path.join(SRC, "*_axis_projections", "angle_*"))) + \
        sorted(glob.glob(os.path.join(SRC, "open_beam", "observation_*")))
    print(f"{len(folders)} folders -> {OUT}, {workers} workers, {B} x {B} bins", flush=True)
    t0 = time.time()
    with Pool(workers, initializer=globals().update, initargs=({"OUT": OUT, "B": B},)) as pool:
        for i, (rel, status, sec) in enumerate(pool.imap_unordered(reduce, folders)):
            print(f"[{i + 1}/{len(folders)}] {rel}: {status} ({sec:.0f} s; {time.time() - t0:.0f} s total)", flush=True)
    print("ALL_DONE", flush=True)
