"""This module finds the cube's support from an MBIR attenuation CT of the summed counts.

  data    the counts summed over every extracted frame (data.load_full), with the chips aligned by the facility, so
          the detector is a regular grid as mbirtorch's models need: per pixel Sf (loss-corrected counts) and df (open
          beam at the view's charge).  Each view is moved by its whole-pixel centring shift (dy, dx) at full
          resolution, then binned: the detector is then the regular grid centred on the rotation axis.
          p = -log(Sf / df), with weight Sf / phi, where phi is the dispersion measured on the air rays (variance of
          p times counts).  So the weights are inverse variances and sigma_y = 1.  Rows through the holder have
          weight 0, as in the strain fit.
  geometry one mbirtorch.ParallelBeamModel per scan, angles -theta, on the sample volume permuted and flipped into the
          scan's frame (GEOM; its forward projections equal PixelProjector's to correlation 0.99999).
  solve   MACE (mbirtorch.mace): three ForwardProxAgents and a QGGMRFDenoiserAgent, equal weights, positivity.  The
          prior's scale sigma_x and the proximal scale come from mbirtorch's automatic rule on the Z scan.
  support cube_mask of the reconstruction.
"""
import json
import os
import time

import numpy as np
import torch
from scipy import ndimage

from . import data as sd

# the sample volume (branch layout y, x, z) in each scan's mbirtorch frame: transpose by perm, then reverse the axes
# with flip -1; the sinogram (view, row, channel) of our layout reversed along rows / channels by row_flip / col_flip
GEOM = {"Z": dict(perm=(1, 0, 2), flips=(1, 1, 1), row_flip=-1, col_flip=1),
        "X": dict(perm=(2, 0, 1), flips=(1, -1, -1), row_flip=1, col_flip=-1),
        "Y": dict(perm=(1, 2, 0), flips=(1, -1, -1), row_flip=1, col_flip=-1)}


def otsu(v, bins=256):
    """Otsu's threshold: the split of the values' histogram with the largest between-class variance."""
    h, e = np.histogram(v, bins)
    c = (e[:-1] + e[1:]) / 2
    w0, m0 = np.cumsum(h), np.cumsum(h * c)
    w1 = w0[-1] - w0
    return c[np.argmax((m0[-1] * w0 / w0[-1] - m0) ** 2 / np.maximum(w0 * w1, 1))]


def cube_mask(v):
    """The cube's support from a density volume: Otsu's split; then the cube is a solid: one opening (drops one-voxel
    ledges, whose traction-free rows leave the hard constraint's projection badly conditioned) and holes filled; the
    largest connected piece."""
    m = ndimage.binary_fill_holes(ndimage.binary_opening(v > otsu(v[v > 0])))
    lab, _ = ndimage.label(m)
    return lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1


def _to_frame(x, g):
    x = x.permute(*g["perm"])
    d = [i for i, f in enumerate(g["flips"]) if f < 0]
    return x.flip(d) if d else x


def _from_frame(x, g):
    d = [i for i, f in enumerate(g["flips"]) if f < 0]
    x = x.flip(d) if d else x
    return x.permute(*np.argsort(g["perm"]))


class InFrame:
    """A MACE agent acting in a scan's frame: the sample volume is moved into it, and the output back."""

    def __init__(self, agent, g):
        self.agent, self.g = agent, g

    def __call__(self, w, iteration=0):
        return _from_frame(self.agent(_to_frame(w, self.g).contiguous(), iteration), self.g).contiguous()


def _shift(X, dy, dx):
    """Y[r + dy, c + dx] = X[r, c] (zero outside); X (512, 512)."""
    Y = np.zeros_like(X)
    n = X.shape[0]
    rs, rd = (slice(0, n - dy), slice(dy, n)) if dy >= 0 else (slice(-dy, n), slice(0, n + dy))
    cs, cd = (slice(0, n - dx), slice(dx, n)) if dx >= 0 else (slice(-dx, n), slice(0, n + dx))
    Y[rd, cd] = X[rs, cs]
    return Y


def sinogram(f, b):
    """One scan's p, counts and use (V, nb, nb), our layout, on the centred regular grid of bin b."""
    V = f["Sf"].shape[0]
    S = np.stack([_shift(f["Sf"][v], f["dy"], f["dx"][v]) for v in range(V)]).astype(np.float64)
    d = np.stack([_shift(f["df"][v], f["dy"], f["dx"][v]) for v in range(V)]).astype(np.float64)
    ok = np.stack([_shift(np.ones((sd.NPIX, sd.NPIX)), f["dy"], f["dx"][v]) for v in range(V)])
    Sb, db, okb = sd.bin_sum(S, b), sd.bin_sum(d, b), sd.bin_sum(ok, b) == b * b   # whole bins only
    nb = sd.NPIX // b
    row = np.arange(nb) - (nb - 1) / 2
    use = okb & (Sb > 0) & (db > 0) & (np.abs(row) <= sd.CUBE_HALF_PX / b + 0.5)[None, :, None]
    p = np.where(use, -np.log(np.where(use, Sb / np.where(db > 0, db, 1), 1.0)), 0.0)
    return p, Sb, use


def reconstruct(b, out, iters=20, sharpness=1.0, air_margin=12, dev="cuda", log=print):
    """This function reconstructs the attenuation CT at detector binning b and saves it with its support.

    Args:
        b (int): The detector binning (512 / b is the grid).
        out (str): The output folder: ct.json and ct_density.npz (V, mask, bin).
        iters (int, optional): MACE iterations.  Defaults to 20.
        sharpness (float, optional): mbirtorch's sharpness.  Defaults to 1.0.
        air_margin (int, optional): Air rays are those farther than the cube's half-diagonal plus this many pixels
            (binning b) from the rotation axis.  Defaults to 12.
    """
    import mbirtorch
    from mbirtorch.mace import ForwardProxAgent, QGGMRFDenoiserAgent, mace
    os.makedirs(out, exist_ok=True)
    dev = torch.device(dev)
    t0 = time.time()
    full = sd.load_full()
    nb = sd.NPIX // b
    box = np.zeros((nb, nb, nb), np.float32)                                  # the cube plus a margin, centred
    h = int(np.ceil((sd.CUBE_HALF_PX + air_margin) / b))
    box[nb // 2 - h:nb // 2 + h, nb // 2 - h:nb // 2 + h, nb // 2 - h:nb // 2 + h] = 1
    models, sinos, pa, ca = {}, {}, [], []
    for S in sd.SCANS:                                                        # data in each scan's mbirtorch frame
        p, Sb, use = sinogram(full[S], b)
        g = GEOM[S]
        fl = lambda x: np.ascontiguousarray(x[:, ::g["row_flip"], ::g["col_flip"]])
        p, Sb, use = fl(p).astype(np.float32), fl(Sb), fl(use)
        model = mbirtorch.ParallelBeamModel(p.shape, -full[S]["ang"])
        model.configure_devices(devices=[dev])
        model.set_params(no_warning=True, verbose=0, sharpness=sharpness, positivity_flag=True)
        air = use & (np.asarray(model.forward_project(box)) == 0)             # rays that miss the box
        pa.append(p[air]); ca.append(Sb[air])
        models[S], sinos[S] = model, (p, Sb, use)
    pa, ca = np.concatenate(pa), np.concatenate(ca)
    phi = float(np.mean(pa.astype(np.float64) ** 2 * ca))                     # dispersion: var(p) x counts on air
    log(f"bin {b}: air rays {len(pa)} (mean p {pa.mean():.4f}, sd {pa.std():.4f}), dispersion {phi:.2f}")
    agents, reg = [], None
    for S in sd.SCANS:
        model, (p, Sb, use) = models[S], sinos[S]
        wts = (Sb / phi * use).astype(np.float32)
        if reg is None:                                                       # sigma_x, sigma_prox: the Z scan's
            auto = model.auto_set_regularization_params(p, wts)
            reg = dict(sigma_x=auto["sigma_x"], sigma_prox=auto["sigma_prox"], sigma_y=1.0, sigma_y_auto=auto["sigma_y"])
        model.set_params(no_warning=True, sigma_y=1.0, sigma_x=reg["sigma_x"], sigma_prox=reg["sigma_prox"],
                         auto_regularize_flag=False)
        agents.append(InFrame(ForwardProxAgent(model, p, weights=wts, sigma_prox=reg["sigma_prox"],
                                               inner_iterations=3, seed=1), GEOM[S]))
    agents.append(QGGMRFDenoiserAgent((nb, nb, nb), sigma_noise=reg["sigma_prox"],
                                      pinned_params={"sigma_x": reg["sigma_x"], "positivity_flag": True},
                                      inner_iterations=8, device=dev, seed=2))
    log(f"regularization (sigma_x, sigma_prox: the Z scan's automatic values; sigma_y 1): {reg}")
    cb = lambda i, xb: log(f"  MACE {i + 1}: {time.time() - t0:.0f} s")
    x, info = mace(agents, torch.zeros(nb, nb, nb, device=dev), rho=0.5, num_iterations=iters, callback=cb)
    v = x.cpu().numpy()
    mask = cube_mask(v)
    i = np.argwhere(mask)
    res = dict(bin=b, iters=iters, sharpness=sharpness, air_margin=air_margin, dispersion=phi, regularization=reg,
               mask_voxels=int(mask.sum()), mask_bbox=[i.min(0).tolist(), i.max(0).tolist()],
               median_inside=float(np.median(v[mask])), consensus_change=[float(c) for c in info["consensus_change"]],
               seconds=round(time.time() - t0, 1))
    log({k: v_ for k, v_ in res.items() if k != "consensus_change"})
    json.dump(res, open(os.path.join(out, "ct.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "ct_density.npz"), V=v.astype(np.float32), mask=mask, bin=b)
    return v, mask
