"""This module sets up the MAP problem of the strain fit on the FeCube data.

setup() runs the three setup steps and returns the state from which the solver starts:

  Step 1  data and forward model: data.load_all (raw counts, per-ray per-bin dose), PixelProjector (per-bin
          positions).
  Step 2  calibration of what all rays share, on the coarser grid of binning cal_bin: Harel's warm-up, then rounds of
          {global step, contamination step, per-ray step} with each ray's iron amount free and its strain held at zero
          (d0, edge heights, blur, contamination).  Then every global parameter is frozen.  That grid's density
          (nonnegative least squares) locates the cube: the fit's volume is the centred cubic crop holding it, with
          CROP_MARGIN calibration voxels to spare.  Then Step 1 again at binning b on the crop (fine_fit): the dose is
          this binning's, and the dispersion is measured here.  Only the rays the fit uses are kept (off the holder
          rows, through the crop), in float16 on the GPU.  Leaving out the rays that miss the crop is exact: with the
          density zero outside the crop and the global parameters frozen, their likelihood terms are constants.
  Step 3  density: a CGLS start, nonnegative least squares (FISTA) of the per-ray iron amounts, then density-only
          Gauss-Newton steps with Harel's density prior.
The strain's support and stiffness weights come from the MBIR attenuation CT (ct_support.py): each voxel's fraction of
material, from the CT's support and, near its surface, the CT's attenuation (ct_fraction, ct_fill).

The deviance is the Poisson likelihood of the raw counts (a dose per ray and bin; FitBRay), with the dose divided by
the counts' dispersion measured on the air rays.  Rays through the sample holder (detector rows below the cube) are
left out: the model has only iron.  Rows are kept where |row| <= CUBE_HALF_PX / b + 0.5 after centring.
"""
import os
import time

import numpy as np
import torch

from mbirtorch.hsnt.strain import tomo
from mbirtorch.hsnt.strain.model import FitB
from mbirtorch.hsnt.strain.noise import measure_noise

from . import data as sd
from .ct_support import cube_mask
from .fused_projector import FusedProjector
from .objective import TomoObjective
from .projectors import PixelProjector, RaySubset, SlabProjector

D0 = 2.029184                       # angstrom, v4 metadata: the (110) spacing of the stress-free reference
A0 = D0 * np.sqrt(2.0)              # bcc lattice parameter
CROP_MARGIN = 2                     # calibration-grid voxels between the cube's box and the crop's faces
CAL_STOP_SE = 0.1                   # calibration stops when the global step moves < 0.1 standard error and the loss is flat
RAY_CHUNK = 16384                   # rays per chunk of the spectral model during the solve
EDGE_BAND = 1                       # CT voxels either side of the support's surface whose attenuation sets their fraction
EDGE_DEEP = 3                       # CT voxels inside the surface from which the interior attenuation is taken
EDGE_SIGMA = 3.0                    # CT voxels: the reach of the local interior attenuation


class FitBRay(FitB):
    """FitB with a dose per ray and bin (D (P, K)): the expected recorded counts per unit transmission."""
    D = None

    def dose(self, sl):
        d = self.D[sl]
        return d if self.ray_weight is None else d * self.ray_weight[sl, None]


class HalfRows:
    """A (P, K) per-ray array kept in float16 on the GPU and read in float32 row slices. The fit reads its data only as
    T[sl] row chunks, so this halves the largest arrays; float16's rounding (5e-4 relative) is far below the counts'
    noise."""

    def __init__(self, x, dev):
        self.x = torch.as_tensor(np.asarray(x, np.float16)).to(dev)
        self.shape, self.device, self.dtype = self.x.shape, self.x.device, torch.float32

    def __getitem__(self, i):
        return self.x[i].float()


def _keep_rows(scan, b):
    """The rays of a scan off the holder rows, (views x rows x columns,) bool."""
    return np.repeat((np.abs(scan["rows"]) <= sd.CUBE_HALF_PX / b + 0.5)[None], len(scan["ang"]), 0).ravel()


def _projector(scans, n, dev):
    return PixelProjector(n, {S: dict(ang=scans[S]["ang"], rows=scans[S]["rows"], cols=scans[S]["cols"]) for S in sd.SCANS},
                          sd.CONVENTION, dev)


# ----------------------------------------------------------------------------------------------- Step 1 and Step 2
def build(scans, b, dev):
    """Step 1 at binning b on the whole grid: projector, transmissions T, doses D, the rays off the holder, the
    wavelengths."""
    nb = scans["Z"]["T"].shape[1]
    proj = _projector(scans, nb, dev)
    lam = scans["Z"]["lam"]
    for S in "XY":
        assert np.allclose(scans[S]["lam"], lam), "scans differ in wavelength bins"
    T = torch.as_tensor(np.concatenate([scans[S]["T"].reshape(-1, len(lam)) for S in sd.SCANS]), device=dev)
    D = torch.as_tensor(np.concatenate([scans[S]["d"].reshape(-1, len(lam)) for S in sd.SCANS]), device=dev)
    keep = np.concatenate([_keep_rows(scans[S], b) for S in sd.SCANS])
    return dict(proj=proj, T=T, D=D, rm=torch.as_tensor(keep, device=dev), lam=lam, w=proj.weights(), n=nb)


def start_fit(P, chunk, dev):
    """Harel's warm-up on problem P, with the noise's dispersion measured on the air rays, and the per-ray dose."""
    d_bin = P["D"][P["rm"]].mean(0).double().cpu().numpy()                   # per-bin dose (Harel's setting; Phi)
    # the counts are not Poisson: the camera records several pixel hits per neutron (variance / mean ~ 7-9 on the air
    # rays), so the dispersion is measured on the air rays and the dose divided by it (Harel's noise='measure')
    tf, info = tomo.warmup(P["T"], P["lam"], d_bin, ["bcc"], [A0], P["proj"], device=dev, chunk=chunk, weights=P["w"],
                           ray_mask=P["rm"], noise="measure", free_lattice=False)
    fit = tf.fit
    fit.__class__ = FitBRay
    fit.D = P["D"] / float(info["noise"]["dispersion"])
    fit._data_memo = None
    return fit, info


def calibrate(fit, rounds, log=print):
    """Step 2: rounds of {global, contamination, per-ray iron amount} with the per-ray strain held at zero."""
    M = fit.M
    sl_a = M.slices[0]["a"]
    M.lb[sl_a] = A0 * (1 - 0.01); M.ub[sl_a] = A0 * (1 + 0.01)                 # d0 from the pooled spectra
    eps_keep, fit.eps = fit.eps, None
    hist = []
    for i in range(rounds):
        t1 = time.time()
        fit.global_step()
        fit.contamination_step()
        fit.pixel_step()
        hist.append(dict(round=i, loss=float(fit.loss()), a=float(fit.g[sl_a]), d0=float(fit.g[sl_a]) / np.sqrt(2),
                         step_se=float(fit.last_step_se), seconds=round(time.time() - t1, 1)))
        log(f"calibration {hist[-1]}")
        assert np.isfinite(hist[-1]["loss"]), "calibration loss is not finite: non-finite T or d in the data"
        if i > 0 and fit.last_step_se < CAL_STOP_SE and abs(hist[-2]["loss"] - hist[-1]["loss"]) < 1e-5 * hist[-1]["loss"]:
            break
    fit.eps = eps_keep
    with torch.no_grad():                                                     # every global parameter frozen
        fit.M.lb.copy_(fit.g); fit.M.ub.copy_(fit.g)
    return hist


def crop_side(mask_c, f, margin):
    """The side m of the centred cubic crop of the fine grid (f fine voxels per coarse one) that holds the coarse mask's
    bounding box plus margin coarse voxels; m keeps the fine grid's parity, so the crop's voxels are the grid's own."""
    n = mask_c.shape[0] * f
    idx = np.argwhere(mask_c)
    gap = min(int(idx.min()), int(mask_c.shape[0] - 1 - idx.max()))           # coarse voxels to the nearest grid edge
    return n - 2 * max(0, (gap - margin) * f)


def fine_fit(scans, b, m, fit_c, V_c, chunk, dev):
    """Step 1 at the fit's binning, on the centred m^3 crop of the grid, without a warm-up of its own: the model and
    the global parameters are the calibration's (frozen); the dose is this binning's, divided by the dispersion measured
    here on the air rays (the noise of binned counts depends on the binning). Only the rays the fit uses are kept on
    the GPU, in float16: off the holder rows and through the crop. The per-ray iron amounts start from the calibration
    grid's density, projected."""
    nb = scans["Z"]["T"].shape[1]
    lam = scans["Z"]["lam"]
    full = _projector(scans, m, dev)
    K = len(lam)
    rows_of = lambda S: scans[S]["T"].reshape(-1, K)                          # (rays of scan S, K), no copy
    kr = {S: _keep_rows(scans[S], b) for S in sd.SCANS}
    keep_row = np.concatenate([kr[S] for S in sd.SCANS])
    d_bin = sum(np.sum(scans[S]["d"].reshape(-1, K), 0, dtype=np.float64, where=kr[S][:, None]) for S in sd.SCANS) / keep_row.sum()
    T = np.concatenate([rows_of(S) for S in sd.SCANS])                        # float16; only for the noise measurement
    noise = measure_noise(torch.from_numpy(T), d_bin, (T.shape[0] // (nb * nb), nb, nb), ~keep_row)
    del T
    disp = float(noise["dispersion"])
    with torch.no_grad():
        hits = (full.fwd(torch.ones(m, m, m, 1, device=dev))[:, 0] > 0).cpu().numpy()
    idx = np.flatnonzero(keep_row & hits)
    proj = RaySubset(full, torch.as_tensor(idx, device=dev))
    # the kept rays' data, scan by scan; each scan's full arrays are dropped once used
    off = np.cumsum([0] + [len(kr[S]) for S in sd.SCANS])
    loc = {S: idx[(idx >= off[i]) & (idx < off[i + 1])] - off[i] for i, S in enumerate(sd.SCANS)}
    T = np.concatenate([rows_of(S)[loc[S]] for S in sd.SCANS])
    D = np.concatenate([scans[S]["d"].reshape(-1, K)[loc[S]] for S in sd.SCANS])
    for S in sd.SCANS:
        scans[S].pop("T"); scans[S].pop("d")
    M = fit_c.M
    M.d = torch.as_tensor(d_bin / disp, device=M.d.device, dtype=M.d.dtype)
    f, k = nb // V_c.shape[0], (nb - m) // 2                                   # fine voxels per coarse one; crop offset
    with torch.no_grad():
        V0 = (V_c.repeat_interleave(f, 0).repeat_interleave(f, 1).repeat_interleave(f, 2) / f)[k:k + m, k:k + m, k:k + m]
        W0 = proj.fwd(V0.contiguous())
    Th = HalfRows(T, dev)
    del T
    fit = FitBRay(M, Th, fit_c.g, W0, fit_c.f, eps=torch.zeros_like(W0), chunk=chunk, inflation=noise["inflation"])
    fit.D = HalfRows(D, dev)
    del D
    fit.D.x.div_(disp)                                                        # on the GPU: computed in float, rounded once
    info = dict(dispersion=disp, inflation=float(noise["inflation"]), rays=len(keep_row), rays_off_holder=int(keep_row.sum()),
                rays_kept=len(idx), crop=m, n=nb)
    return fit, proj, lam, info


# ----------------------------------------------------------------------------------------------- Step 3
def cgls_density(fit, proj, rm, iters, device):
    """The least-squares volume whose projections match the per-ray iron amounts (CGLS from zero)."""
    n, R = proj.n, fit.M.R
    Wr = fit.W
    x = torch.zeros(n, n, n, R, device=device)
    r_ = (Wr - proj.fwd(x)) * rm; s = proj.back(r_); p = s.clone(); gam = float((s * s).sum())
    for it in range(iters):
        q = proj.fwd(p) * rm; al = gam / max(float((q * q).sum()), 1e-30)
        x += al * p; r_ -= al * q; s = proj.back(r_); gnew = float((s * s).sum())
        p = s + (gnew / gam) * p; gam = gnew
    return x.clamp_min(0)


def nnls_density(fit, proj, rm, x, iters):
    """The nonnegative least-squares volume (FISTA with projection onto x >= 0), started from the clipped CGLS volume.
    Plain CGLS leaves a third of the voxels negative (the least-squares solution oscillates around the cube), and
    clipping them afterwards breaks the fit to the iron amounts."""
    Wr = fit.W
    A = lambda v: proj.fwd(v) * rm
    v = torch.rand_like(x)                                                    # ||A||^2 by power iteration
    for _ in range(15):
        v = proj.back(A(v)); L = float(v.norm()); v /= L
    L *= 1.05
    y, t, x_old = x.clone(), 1.0, x.clone()
    for _ in range(iters):
        x = (y - proj.back(A(y) - Wr * rm) / L).clamp_min(0)
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y = x + ((t - 1) / t_new) * (x - x_old)
        x_old, t = x, t_new
    return x


def ct_fraction(V, mask):
    """Each CT voxel's fraction of material: 1 inside the support and 0 outside it, except in a band within EDGE_BAND
    voxels of the support's surface (either side), where it is the voxel's attenuation over the local interior
    attenuation, clipped to [0, 1].  A voxel the surface cuts holds that fraction of material and attenuates in
    proportion (partial volume); the CT's blur spreads the edge over about a voxel either side but keeps the material
    across it.  The interior attenuation is the mean of V over the deep interior (at least EDGE_DEEP voxels inside)
    near each voxel (Gaussian, EDGE_SIGMA voxels), so no single material value is assumed; deeper inside, the weight
    stays 1, so the bulk's noise (about 6% at binning 2) does not reach the stiffness."""
    from scipy import ndimage
    V, mask = np.asarray(V, np.float32), np.asarray(mask, bool)
    din = ndimage.distance_transform_edt(mask).astype(np.float32)
    deep = (din >= EDGE_DEEP).astype(np.float32)
    mu = ndimage.gaussian_filter(V * deep, EDGE_SIGMA) / np.maximum(ndimage.gaussian_filter(deep, EDGE_SIGMA), 1e-12)
    band = (mask & (din <= EDGE_BAND)) | (~mask & (ndimage.distance_transform_edt(~mask) <= EDGE_BAND))
    return np.where(band, np.clip(V / np.maximum(mu, 1e-30), 0, 1), mask).astype(np.float32)


def ct_fill(path, b, m):
    """Each fit voxel's fraction of material from the MBIR CT (ct_support.py, branch layout, binning b_ct <= b): the
    mean of its CT voxels' fractions (ct_fraction), on this fit's grid (binning b) cropped to the centred m^3.  These
    are the stiffness weights; with the CT at the fit's resolution they still resolve the surface within a voxel."""
    z = np.load(os.path.join(path, "ct_density.npz"))
    M, f = ct_fraction(z["V"], z["mask"]), b // int(z["bin"])
    n = M.shape[0] // f
    M = M.reshape(n, f, n, f, n, f).mean((1, 3, 5))
    k = (n - m) // 2
    assert M[:k].sum() + M[n - k:].sum() + M[:, :k].sum() + M[:, n - k:].sum() + M[..., :k].sum() + M[..., n - k:].sum() == 0
    return M[k:n - k, k:n - k, k:n - k]


# ----------------------------------------------------------------------------------------------- the whole setup
def setup(b, cal_bin, cache_file=None, dev="cuda", chunk=2048, cal_rounds=30, pixel_steps=3, cgls=20, nnls=300,
          density_steps=5, log=print):
    """This function runs Steps 1-3 and returns the state from which the solver starts.

    Args:
        b (int): The detector binning of the fit (512 / b is the grid).
        cal_bin (int): The detector binning of the calibration (a multiple of b).
        cache_file (str, optional): If given, the state is saved there, and read from there when it exists.

    Returns:
        dict: fit (the spectral model with frozen globals and the kept rays' data), proj (the kept rays' projector),
        V (the density), w (the strain weights), n (the crop's side), nfull (the grid's side),
        info, setup_seconds.
    """
    if cache_file and os.path.exists(cache_file):
        st = torch.load(cache_file, weights_only=False)
        log(f"loaded {cache_file}")
        return fast_operators(st)
    t_all = time.time()
    load_bin = 8 if b % 8 == 0 else b
    assert b % load_bin == 0 and cal_bin % b == 0
    base = sd.load_all(load_bin, log=log)
    Pc = build({S: sd.rebin(base[S], cal_bin // load_bin) for S in sd.SCANS}, cal_bin, dev)
    fit_c, _ = start_fit(Pc, chunk, dev)
    calibrate(fit_c, cal_rounds, log)
    rmc = Pc["rm"][:, None].float()
    with torch.no_grad():                    # the calibration grid's density: where the cube is, and the fit's start
        V_c = nnls_density(fit_c, Pc["proj"], rmc, cgls_density(fit_c, Pc["proj"], rmc, cgls, dev), nnls)
    m = crop_side(cube_mask(V_c[..., 0].cpu().numpy()), cal_bin // b, CROP_MARGIN)
    del Pc
    fit, proj, lam, info = fine_fit({S: sd.rebin(base[S], b // load_bin) for S in sd.SCANS}, b, m, fit_c, V_c, chunk, dev)
    del base, fit_c, V_c
    torch.cuda.empty_cache()
    log(f"data {info}")
    eps_keep, fit.eps = fit.eps, None
    for _ in range(pixel_steps):                                              # this grid's iron amounts, globals frozen
        fit.pixel_step()
    fit.eps = eps_keep
    fit._data_memo = None
    n = m
    rm = torch.ones(proj.V, dtype=torch.bool, device=dev)                     # every ray left is used
    rmf = rm[:, None].float()
    with torch.no_grad():
        V = nnls_density(fit, proj, rmf, cgls_density(fit, proj, rmf, cgls, dev), nnls)
    # density-only steps with Harel's edge-preserving density prior: at fine grids there are more voxels than kept rays,
    # and the unregularized density is too noisy. The strain is held at zero, so a scalar strain model (C = 1) gives the
    # same step with a sixth of the strain arrays.
    tf = TomoObjective(fit, proj, V, torch.zeros(n, n, n, 1, 1, device=dev), weights=None, support=False, density_smooth=True)
    for _ in range(density_steps):
        tf.density_step()
    V = tf.V.detach().clone()
    del tf
    st = dict(fit=fit, proj=proj, V=V, w=proj.weights(), lam=lam, info=info, n=n, nfull=info["n"],
              setup_seconds=time.time() - t_all, b=b)
    if cache_file:
        torch.save(st, cache_file)
    return fast_operators(st)


def fast_operators(st):
    """This function replaces the state's operators by the same ones computed faster, for the solve.

    The kept-ray projector's inner PixelProjector becomes a SlabProjector (projectors.py: without the exactly-zero
    work; ray_entries uses its slabs), and the RaySubset a FusedProjector on it (fused_projector.py: Triton kernels on
    the kept rays, in the branch layout).  The spectral model's rays are taken in chunks of RAY_CHUNK: the setup's
    2048 is a loop of small kernels with a GPU sync each, and 16384 gives the same values to summation order.
    """
    p = st["proj"]
    if not isinstance(p.inner, SlabProjector):
        p.inner = SlabProjector(p.inner, p.idx)
    if not isinstance(p, FusedProjector):
        st["proj"] = FusedProjector(p)
    st["fit"].chunk = max(st["fit"].chunk, RAY_CHUNK)
    return st


def make_objective(st, V, E):
    """The objective at (V (n, n, n, 1), E at the cells (n, n, n, 1, 6)), with the fit's prior settings: the density
    prior, the strain ridge lam_E, and the strain prior's strength smooth_E = 1 / 3.8e-4^2 (Harel's scale for second
    derivatives of the strain per voxel squared, which the incompatibility is)."""
    o = TomoObjective(st["fit"], st["proj"], V, E, weights=st["w"], support=False, smooth_sd=tomo.STRAIN_SMOOTH2_SD,
                      smooth_order=2, strain_prior="quadratic", density_smooth=True)
    return o


def ray_entries(proj, chunk_points=2.5e5):
    """The projector's matrix entries, a few thousand rays at a time: yields (kept-ray indices, branch voxel indices,
    values) of each piece (the projector's own sample points, 8 trilinear corners each, coalesced per piece: a ray's
    samples share voxels; pieces hold disjoint rays). Every GPU operation is small and short. The pieces cover only
    the SlabProjector's rows and sample ranges (every other entry is exactly 0)."""
    inner, idx = proj.inner, proj.idx
    n, dev, nb, nt = inner.n, inner.dev, inner.nb, len(inner.t)
    row_of = torch.full((inner.V * inner.rays_per_view,), -1, dtype=torch.int32, device=dev)
    row_of[idx] = torch.arange(len(idx), device=dev, dtype=torch.int32)
    rb = max(1, int(chunk_points // (nb * nt)))                               # detector rows per piece
    scan0, off = {}, 0                                                        # the first ray of each scan
    for S in inner.order:
        scan0[S], off = off, off + inner.geo[S]["V"] * nb * nb
    pieces = [(S, v, r, min(r + rb, r1), k0, k1) for S, v, r0, r1, _, k0, k1, *_ in inner.slabs for r in range(r0, r1, rb)]
    for S, v, r0, r1, k0, k1 in pieces:
        mrays, i0 = (r1 - r0) * nb, scan0[S] + (v * nb + r0) * nb
        r_glob = row_of[i0:i0 + mrays]
        if not bool((r_glob >= 0).any()):
            continue
        g = PixelProjector._grid(inner, S, v, v + 1, r0, r1)[0].reshape(mrays, nt, 3)[:, k0:k1]   # normalized (x, y, z)
        pos = (g + 1) / 2 * (n - 1)                                            # align_corners=True voxel coordinates
        f = pos.floor()
        fr = pos - f
        f = f.int()
        keys, ws = [], []
        for cx in (0, 1):
            for cy in (0, 1):
                for cz in (0, 1):
                    ix, iy, iz = f[..., 0] + cx, f[..., 1] + cy, f[..., 2] + cz
                    wgt = ((fr[..., 0] if cx else 1 - fr[..., 0]) * (fr[..., 1] if cy else 1 - fr[..., 1])
                           * (fr[..., 2] if cz else 1 - fr[..., 2])) * inner.step
                    ok = ((ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (iz >= 0) & (iz < n) & (wgt > 0)
                          & (r_glob[:, None] >= 0))
                    loc = torch.arange(mrays, device=dev)[:, None].expand_as(ix)[ok]          # ray within the piece
                    keys.append(loc * n ** 3 + ((iy[ok] * n + ix[ok]) * n + iz[ok]).long())
                    ws.append(wgt[ok])
        uk, inv = torch.unique(torch.cat(keys), return_inverse=True)
        sv = torch.zeros(len(uk), device=dev, dtype=torch.float64).index_add_(0, inv, torch.cat(ws).double())
        yield r_glob[uk // n ** 3].long(), uk % n ** 3, sv.float()
