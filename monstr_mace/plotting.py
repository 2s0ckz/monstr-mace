"""This module plots a reconstruction's central slices."""
import json
import os

import numpy as np

COMPONENTS = ["xx", "yy", "zz", "xy", "yz", "zx"]
PIXEL_MM = 0.055                           # the detector's pixel pitch at the sample (mm)


def plot_central_slices(run, lim=1500.0):
    """This function plots the density and the six strain components on the three central planes of the support.

    Args:
        run (str): A folder written by scripts/run_mace.py (results.json and vol_mace.npz).
        lim (float, optional): The colour scale's limit for the strain, in microstrain.  Defaults to 1500.

    Returns:
        str: The path of the figure, strain_central_slices.png in the run's folder.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(run, "results.json")))
    z = np.load(os.path.join(run, "vol_mace.npz"))                            # (y, x, z) -> (z, y, x), components first
    E, V, M = z["E"].transpose(3, 2, 0, 1) * 1e6, z["V"].transpose(2, 0, 1), z["mask"].transpose(2, 0, 1).astype(bool)
    n = V.shape[0]
    vox = PIXEL_MM * res["args"]["bin"]                                       # mm per voxel
    idx = np.argwhere(M)
    cz, cy, cx = (idx.min(0) + idx.max(0)) // 2
    ext = [-n / 2 * vox, n / 2 * vox, n / 2 * vox, -n / 2 * vox]
    planes = [("z = centre (x-y plane)", lambda A: A[cz], "x (mm)", "y (mm)"),
              ("y = centre (x-z plane)", lambda A: A[:, cy, :], "x (mm)", "z (mm)"),
              ("x = centre (y-z plane)", lambda A: A[:, :, cx], "y (mm)", "z (mm)")]
    fig, ax = plt.subplots(3, 7, figsize=(22, 9.6), constrained_layout=True)
    for i, (title, take, xl, yl) in enumerate(planes):
        m = take(M)
        im0 = ax[i, 0].imshow(np.where(m, take(V), np.nan), cmap="gray", extent=ext, vmin=0, vmax=1.5 * np.median(V[M]))
        ax[i, 0].set_title(f"density, {title}", fontsize=9); ax[i, 0].set_xlabel(xl); ax[i, 0].set_ylabel(yl)
        for k in range(6):
            im = ax[i, k + 1].imshow(np.where(m, take(E[k]), np.nan), cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
            ax[i, k + 1].set_title(f"ε_{COMPONENTS[k]} (µε)", fontsize=11); ax[i, k + 1].set_xlabel(xl)
    fig.colorbar(im, ax=ax[:, 1:], shrink=0.6, label="strain (µε)")
    fig.colorbar(im0, ax=ax[:, 0], shrink=0.6, label="density (fit units; scale: 1.5 x median inside)")
    h = res["mace"]["history"][-1]
    fig.suptitle(f"{os.path.basename(os.path.normpath(run))}: {n}³, {vox:.3f} mm voxels, MACE-VCD, {h['outer']} outer "
                 f"steps, {h['seconds']:,.0f} s", fontsize=12)
    out = os.path.join(run, "strain_central_slices.png")
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out
