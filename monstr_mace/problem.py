"""This module sets up the MAP problem of the strain fit on the FeCube data.

setup() runs the three setup steps and returns the state from which the solver starts:

  Step 1  data and forward model: data.load_all (raw counts, per-ray per-bin dose), PixelProjector (per-bin
          positions).
  Step 2  calibration of what all rays share, on the coarser grid of binning cal_bin: Harel's warm-up, then rounds of
          {global step, contamination step, per-ray step} with each ray's iron amount free and its strain held at zero
          (d0, edge heights, blur, contamination); cal_rounds=0 keeps Harel's warm-up values, for a solve that fits the globals itself.  Then every global parameter is frozen.  That grid's density
          (nonnegative least squares) locates the cube: the fit's volume is the centred cubic crop holding it, with
          CROP_MARGIN calibration voxels to spare.  Then Step 1 again at binning b on the crop (fine_fit): the dose is
          this binning's, and the dispersion is measured here.  Only the rays the fit uses are kept (off the holder
          rows, through the crop), in float16 in pinned host memory; with the full spectrum, whose dose is one open
          beam per scan scaled by each view's proton charge, the dose is kept per detector pixel (PixelDose).  Leaving out the rays that miss the crop is exact: with the
          density zero outside the crop and the global parameters frozen, their likelihood terms are constants.
  Step 3  density: a CGLS start, nonnegative least squares (FISTA) of the per-ray iron amounts, then density-only
          Gauss-Newton steps with Harel's density prior.
The strain's support and stiffness weights come from the MBIR attenuation CT (ct_support.py): each voxel's fraction of
material, from the CT's support and, near its surface, the CT's attenuation (ct_fraction, ct_fill).

The deviance is the Poisson likelihood of the raw counts (a dose per ray and bin; FitBRay), with the dose divided by
the counts' dispersion measured on the air rays.  Rays through the sample holder (detector rows below the cube) are
left out: the model has only iron.  Rows are kept where |row| <= CUBE_HALF_PX / b + 0.5 after centring.
"""
import math
import os
import time

import numpy as np
import torch

from mbirtorch.hsnt.strain import tomo
from mbirtorch.hsnt.strain.model import FitB, pinned_empty
from mbirtorch.hsnt.strain.noise import measure_noise

from . import data as sd
from .ct_support import cube_mask
from .fused_projector import FusedProjector
from .objective import TomoObjective
from .projectors import PixelProjector, RaySubset, SlabProjector
from .calmoments import contamination_step_moments, joint_system_moments
from .reduced import ReducedLikelihood

D0 = 2.029184                       # angstrom, v4 metadata: the (110) spacing of the stress-free reference
A0 = D0 * np.sqrt(2.0)              # bcc lattice parameter
FE_TABLE = os.path.join(os.path.dirname(__file__), "tables", "fe_alpha.npz")   # scripts/make_fe_table.py (NCrystal)
CROP_MARGIN = 2                     # calibration-grid voxels between the cube's box and the crop's faces
CAL_STOP_SE = 0.1                   # calibration stops when the global step moves < 0.1 standard error and the loss is flat
RAY_CHUNK_ENTRIES = 16384 * 278     # ray x wavelength-bin entries per chunk of the spectral model during the solve
                                    # (16384 rays of the 278-bin window; ~1600 rays of the 2861-bin full spectrum)
EDGE_BAND = 1                       # CT voxels either side of the support's surface whose attenuation sets their fraction
EDGE_DEEP = 3                       # CT voxels inside the surface from which the interior attenuation is taken
EDGE_SIGMA = 3.0                    # CT voxels: the reach of the local interior attenuation


class FitBRay(FitB):
    """FitB with a dose per ray and bin (D (P, K)): the expected recorded counts per unit transmission."""
    D = None

    def dose(self, sl):
        d = self.D[sl]
        return d if self.ray_weight is None else d * self.ray_weight[sl, None]

    def __getstate__(self):                                                   # the setup's cache
        st = dict(self.__dict__)
        st["_pending"] = None                         # a prefetched chunk and its CUDA event: a speed-up, not state
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        if getattr(self, "t_storage", None) == "host" and torch.cuda.is_available() and not self._T.is_pinned():
            T = pinned_empty(self._T.shape, self._T.dtype)    # (a loaded tensor is pageable; pin_memory() would round
            for i in range(0, len(T), GATHER_ROWS):          # the block up to a power of two of bytes)
                T[i:i + GATHER_ROWS] = self._T[i:i + GATHER_ROWS]
            self._T = T


T_STORAGE = dict(t_storage="host", t_dtype="float16")   # the fit's transmission: pinned host memory, float16 (FitB)


class HostRows:
    """FitBRay's dose D (P, K), kept like the fit's transmission (T_STORAGE): in float16 in pinned host memory, read in
    float32 row slices on the GPU, so the largest arrays never occupy the GPU (with the full spectrum's 2861 bins above
    all). float16's rounding (5e-4 relative) is far below the counts' noise: float32 data and float64 per-ray terms
    move the 64^3 strain by 0.3 ue RMS."""

    def __init__(self, x):
        self.x = torch.as_tensor(np.asarray(x, np.float16)).pin_memory()
        self.shape, self.device, self.dtype = self.x.shape, torch.device("cuda"), torch.float32

    def __getitem__(self, i):
        if torch.is_tensor(i) and i.device.type != "cpu":                     # (rows by index, as the fit also reads)
            i = i.cpu()
        return self.x[i].to(self.device, non_blocking=True).float()

    def __setstate__(self, st):                                               # a loaded state is pinned again
        self.__dict__.update(st)
        self.x = self.x.pin_memory()


class PixelDose:
    """FitBRay's dose D (P, K) when every view of a scan sees the same open beam, scaled by the view's proton charge
    (the full-spectrum copy: d = the open beam per pC x the charge): a (pixels, K) float16 table on the device, each
    ray's row of it and its scale (float32), D[p] = table[row_p] x scale_p. At binning 1 the per-ray dose would take
    131 GB of host memory; the table takes under 3 GB."""

    def __init__(self, table, row, scale, dev):
        self.table = torch.as_tensor(table).to(dev)
        self.row = torch.as_tensor(row, dtype=torch.int64).to(dev)
        self.scale = torch.as_tensor(scale, dtype=torch.float32).to(dev)
        self.shape, self.device, self.dtype = (len(self.row), self.table.shape[1]), torch.device(dev), torch.float32

    def __getitem__(self, i):
        if torch.is_tensor(i):
            i = i.to(self.device)
        return self.table[self.row[i]].float() * self.scale[i][:, None]

    def scale_(self, c):
        """Every ray's dose times c, in place."""
        self.scale.mul_(c)


def _pixel_dose(scans, loc, dev):
    """The PixelDose of the kept rays (loc: each scan's kept ray indices in its views x rows x columns) from the
    full-spectrum scans' d (views, rows, columns, K): each scan's first view's open beam, d[0], scaled by charge_v /
    charge_0. Checks that the scan's last view is that scaling of the first (float16 rounding aside)."""
    tables, rows, scales, base = [], [], [], 0
    for S in sd.SCANS:
        d, q = scans[S]["d"], np.asarray(scans[S]["charge_pC"], np.float64)
        V, nb, _, K = d.shape
        d0 = np.asarray(d[0], np.float32).reshape(nb * nb, K)
        last = np.asarray(d[V - 1], np.float32).reshape(nb * nb, K)
        err = np.abs(last - d0 * (q[V - 1] / q[0])).max() / max(float(d0.max()), 1e-30)
        assert err < 4e-3, f"scan {S}: the dose is not one open beam scaled by the charge (max deviation {err:.2e})"
        pix, view = loc[S] % (nb * nb), loc[S] // (nb * nb)
        used, inv = np.unique(pix, return_inverse=True)                     # the detector pixels the kept rays use
        tables.append(np.asarray(d[0], np.float16).reshape(nb * nb, K)[used])
        rows.append(base + inv)
        scales.append((q[view] / q[0]).astype(np.float32))
        base += len(used)
    return PixelDose(np.concatenate(tables), np.concatenate(rows), np.concatenate(scales), dev)


GATHER_ROWS = 1 << 16               # rays copied at a time from a scan's (memory-mapped) arrays into the kept rays'


def _gather_rows(dst, at, src, rows):
    """dst[at:at + len(rows)] = src[rows], GATHER_ROWS rays at a time (no temporary of the scan's size)."""
    for j in range(0, len(rows), GATHER_ROWS):
        r = rows[j:j + GATHER_ROWS]
        dst[at + j:at + j + len(r)] = src[r]


def _keep_rows(scan, b):
    """The rays of a scan off the holder rows, (views x rows x columns,) bool."""
    return np.repeat((np.abs(scan["rows"]) <= sd.CUBE_HALF_PX / b + 0.5)[None], len(scan["ang"]), 0).ravel()


def _projector(scans, n, dev):
    return PixelProjector(n, {S: dict(ang=scans[S]["ang"], rows=scans[S]["rows"], cols=scans[S]["cols"]) for S in sd.SCANS},
                          sd.CONVENTION, dev)


# ----------------------------------------------------------------------------------------------- Step 1 and Step 2
def build(scans, b, dev):
    """Step 1 at binning b on the whole grid: projector, transmissions T (host, float16; the fit keeps them as
    T_STORAGE says) and doses D (HostRows), the rays off the holder, the wavelengths."""
    nb = scans["Z"]["T"].shape[1]
    proj = _projector(scans, nb, dev)
    lam = scans["Z"]["lam"]
    for S in "XY":
        assert np.allclose(scans[S]["lam"], lam), "scans differ in wavelength bins"
    T = torch.from_numpy(np.concatenate([scans[S]["T"].reshape(-1, len(lam)).astype(np.float16) for S in sd.SCANS]))
    D = HostRows(np.concatenate([scans[S]["d"].reshape(-1, len(lam)).astype(np.float16) for S in sd.SCANS]))
    keep = np.concatenate([_keep_rows(scans[S], b) for S in sd.SCANS])
    return dict(proj=proj, T=T, D=D, rm=torch.as_tensor(keep, device=dev), lam=lam, w=proj.weights(), n=nb)


def fe_table():
    """Alpha iron's tabulated spectrum (FE_TABLE): the edge jumps per reflection family and the non-Bragg
    cross-section, as tomo.warmup's tables take them."""
    z = np.load(FE_TABLE)
    return {k: z[k] for k in ("wl", "nonbragg", "ns", "jumps")}


def start_fit(P, chunk, dev):
    """Harel's warm-up on problem P, with the noise's dispersion measured on the air rays, and the per-ray dose.
    The spectrum is iron's tabulated one (Harel's tabulated spectra): the non-Bragg part is the table's shape times a
    free scale plus a free absorption term (no free spline), and the edge heights stay near the table's times one
    common scale (relative standard deviation tomo.HEIGHT_PRIOR_SD)."""
    d_bin = P["D"].x[P["rm"].cpu()].double().mean(0).numpy()                  # per-bin dose (Harel's setting; Phi)
    # the counts are not Poisson: the camera records several pixel hits per neutron (variance / mean ~ 7-9 on the air
    # rays), so the dispersion is measured on the air rays and the dose divided by it (Harel's noise='measure')
    tf, info = tomo.warmup(P["T"], P["lam"], d_bin, ["bcc"], [A0], P["proj"], device=dev, chunk=chunk, weights=P["w"],
                           ray_mask=P["rm"], noise="measure", free_lattice=False, tables=[fe_table()], **T_STORAGE)
    fit = tf.fit
    fit.__class__ = FitBRay
    P["D"].x.div_(float(info["noise"]["dispersion"]))                         # computed in float, rounded once
    fit.D = P["D"]
    fit._data_memo = None
    return fit, info


def hold_kernel(fit, values, hold=True):
    """The Ikeda-Carpenter resolution kernel's six numbers (s0, s1, a0, a1, lam_R, t_s; Angstrom) set to `values` and,
    with hold, held there: their bounds closed, including the solve's (M.free_bounds, once the calibration has set
    them). Harel holds his Ni cylinder calibration this way on the Fe cube (tomo.warmup's kernel_values). Without hold
    the values are only a start (each clamped into its bounds) and the kernel stays free."""
    M = fit.M
    r0 = M.res_sl[0]
    kv = torch.as_tensor(values, dtype=fit.g.dtype, device=fit.g.device)
    if not hold:
        kv = torch.minimum(torch.maximum(kv, M.lb[r0:r0 + 6].to(kv.dtype)), M.ub[r0:r0 + 6].to(kv.dtype))
    g = fit.g.clone()
    g[r0:r0 + 6] = kv
    fit.g, fit._data_memo = g, None
    if not hold:
        return
    for bnd in (M.lb, M.ub) + tuple(getattr(M, "free_bounds", ())):
        bnd[r0:r0 + 6] = kv.to(bnd.dtype)


from mbirtorch.hsnt.strain.model import CONTAM_MAX_SHARE

JOINT_CHUNK = 512                    # rays per chunk of the joint calibration step (its globals' Jacobian is n x rays x K)
INFO_FLOOR = 1e-12                   # model.INFO_FLOOR: globals with less information than this share of the largest stay put


def joint_global_step(fit, damping=1e-3, max_tries=8, contamination=False, moments=False):
    """One Gauss-Newton step of the free global parameters and every ray's iron amount W together, with no per-ray
    strain (the calibration's). Alternating a globals-only step (W held) with a per-ray step (globals held) crawls
    along the directions where the two trade: the scale above all, X = W mu being unchanged by mu -> s mu,
    W -> W / s, and the smooth part's terms that W's level mimics. Here each ray's W is eliminated exactly: with the
    rays' gradient g_W and information F_W in W, their cross information c_p with the globals and the globals' own
    (g_g, F_g, the penalties included), the globals solve
        (F_g + lam diag F_g - sum_p c_p c_p^T / (F_W,p (1 + lam))) dg = -(g_g - sum_p c_p g_W,p / (F_W,p (1 + lam)))
    and each ray takes dW_p = -(g_W,p + c_p . dg) / (F_W,p (1 + lam)). The exact scale direction is (nearly) null
    in that system, and a damped step still drifts along it (every round moving W by the same share): the smooth
    part's scale c0, which moves along it, is held, so that the scale is pinned and W is in its units (the relative
    levels stay free in the heights and the rest). Globals without information, and globals or rays at a bound with
    their gradient pointing outward, are held (as FitB._global_step). The step is accepted when the loss decreases
    (FitB.loss at the new globals and W); otherwise lam x 10 and solve again (the rays' damping stays at the first
    try's, 1 + damping; the retries damp the globals). Returns (the loss, the globals' move in standard errors in the
    joint metric, sqrt(dg^T S dg / n) with S the globals' data information with W eliminated, the rays' median
    relative W change).

    With contamination, the contamination's per-bin shares f (J, K) join the step: m = (1 - sum_j f_jk) n_pk +
    sum_j beta_pj f_jk, so dm_pk/df_jk = beta_pj - n_pk. Alternating them with the globals and W (contamination_step)
    crawls where the shares trade with the smooth part and the rays' levels. Each ray's W is eliminated as above, its
    cross information with the shares a_p (J K) included, and the globals and shares solve one dense system:
        [F_g - sum C inv C^T,      C_gf - sum C inv a^T ] [dg]     [g_g - sum C inv g_W        ]
        [C_gf^T - sum a inv C^T,   F_f - sum a inv a^T  ] [df] = - [g_f + lam1 - sum a inv g_W ]
    with F_f block-diagonal (bins), lam1 the shares' L1 thresholds (as last estimated) and inv = 1 / (F_W (1 +
    damping)). The shares are held at 0 where their gradient points below; a bin whose shares would sum above
    CONTAM_MAX_SHARE is scaled down to it (as FitB._contamination_f). dW_p then also takes -a_p . df inv_p, by one
    more pass over the rays per try.

    With moments (not with contamination), the sums g_W, F_W, c_p, g_g, F_g come from moments of the data in W
    (calmoments.joint_system_moments, exact up to the Chebyshev truncation) instead of the full model's passes; the
    solve and the acceptance on FitB.loss are the same."""
    M = fit.M
    c0 = M.slices[0]["c"][0]
    idx = [i for i in range(M.n_global) if float(M.ub[i]) > float(M.lb[i]) and i != c0]
    n, P, dev = len(idx), fit.P, fit.device
    cache, dmu, dRb = fit.global_derivatives(idx) if not moments else (fit._state(fit.g), None, None)
    mu, Rb, kap = cache
    gW = torch.zeros(P, dtype=torch.float64, device=dev)
    FW = torch.zeros(P, dtype=torch.float64, device=dev)
    C = torch.zeros(P, n, dtype=torch.float64, device=dev)
    gg = torch.zeros(n, dtype=torch.float64, device=dev)
    Fg = torch.zeros(n, n, dtype=torch.float64, device=dev)
    J, K = fit.f.shape
    nf = J * K if contamination else 0
    if nf:
        gf = torch.zeros(J, K, dtype=torch.float64, device=dev)
        Ffb = torch.zeros(J, J, K, dtype=torch.float64, device=dev)              # the shares' per-bin information
        Cgf = torch.zeros(n, J, K, dtype=torch.float64, device=dev)
        Sfull = torch.zeros(n + nf, n + nf, dtype=torch.float64, device=dev)    # the shares' block: -sum a inv a^T
        Sgf = torch.zeros(n, nf, dtype=torch.float64, device=dev)                # sum_p C_p inv_p a_p^T
        rf = torch.zeros(nf, dtype=torch.float64, device=dev)                    # sum_p a_p inv_p g_W,p
    W = fit.W[:, 0].double()
    chunks = [slice(i, min(i + JOINT_CHUNK, P)) for i in range(0, P, JOINT_CHUNK)]
    assert not (moments and contamination), "the moments carry the globals' and the rays' sums, not the shares'"
    if moments:
        gW, FW, C, gg, Fg = joint_system_moments(fit, idx)
        chunks = []
    with torch.no_grad():
        for sl in chunks:
            m, E, n_, beta, s = fit.mean(sl, cache=cache)
            Jw = -s * M.apply_band(E * mu[0], Rb) - torch.einsum('jk,pj,j->pk', fit.f, beta, kap[:, 0])   # (Pc, K)
            Jg, _ = fit.global_jacobian(sl, cache, idx, dmu, dRb)                                          # (n, Pc, K)
            mm = m.clamp_min(1e-12)
            T = fit.T_chunk(sl)
            r_, w_ = fit.residual(sl, T, mm), fit.weight(sl, mm)
            gW[sl] = (r_ * Jw).sum(1).double()
            FW[sl] = (w_ * Jw * Jw).sum(1).double()
            C[sl] = torch.einsum('pk,pk,npk->pn', w_, Jw, Jg).double()
            gg += torch.einsum('pk,npk->n', r_, Jg).double()
            Fg += torch.einsum('pk,apk,bpk->ab', w_, Jg, Jg).double()
            if nf:
                Dm = beta[:, :, None] - n_[:, None, :]                                # (Pc, J, K): dm/df
                gf += torch.einsum('pk,pjk->jk', r_, Dm).double()
                Ffb += torch.einsum('pk,pak,pbk->abk', w_, Dm, Dm).double()
                Cgf += torch.einsum('pk,npk,pjk->njk', w_, Jg, Dm).double()
                ok = (FW[sl] > 0) & ~((W[sl] <= 0) & (gW[sl] > 0))
                inv = torch.where(ok, 1 / (FW[sl] * (1 + damping)).clamp_min(1e-300), torch.zeros_like(FW[sl]))
                a = ((w_ * Jw)[:, None, :] * Dm).reshape(len(inv), nf).double()       # (Pc, J K)
                ai = a * inv[:, None]
                Sfull[n:, n:].addmm_(ai.T, a, alpha=-1.0)
                Sgf += C[sl].T @ ai
                rf += ai.T @ gW[sl]
                del Dm, a, ai
            del Jw, Jg
    gp, Hp = fit.penalty_system(idx)
    gg, Fd, Fg = gg + gp, Fg, Fg + Hp
    it = torch.as_tensor(idx, device=dev)
    g0, W0, f0 = fit.g.clone(), fit.W.clone(), fit.f.clone()
    gi, lb, ub = g0[it].double(), M.lb[it].double(), M.ub[it].double()
    rays = (FW > 0) & ~((W <= 0) & (gW > 0))                                   # a ray at W = 0 pushed below stays
    inv = torch.where(rays, 1 / (FW * (1 + damping)).clamp_min(1e-300), torch.zeros_like(FW))
    S = Fg - (C * inv[:, None]).T @ C                                          # W eliminated
    r = gg - C.T @ (gW * inv)
    lo = (gi <= lb, gi >= ub)
    if nf:
        fi = f0.double().reshape(-1)
        jj = torch.arange(J, device=dev)[:, None] * K + torch.arange(K, device=dev)[None]    # (J, K) -> flat
        for a_ in range(J):                                                     # + the shares' own (per-bin) information
            for b_ in range(J):
                Sfull[n + jj[a_], n + jj[b_]] += Ffb[a_, b_]
        Sfull[:n, :n] = S
        Sfull[:n, n:] = Cgf.reshape(n, nf) - Sgf
        Sfull[n:, :n] = Sfull[:n, n:].T
        S = Sfull
        del Sfull, Sgf
        r = torch.cat([r, gf.reshape(-1) + fit.lam1.double().reshape(-1) - rf])
        lo = (torch.cat([lo[0], fi <= 0]), torch.cat([lo[1], torch.zeros_like(fi, dtype=torch.bool)]))
    d = torch.diagonal(Fg)                                                     # each block's own information
    live = d > INFO_FLOOR * d.max()
    if nf:
        df_ = torch.stack([Ffb[j, j] for j in range(J)]).reshape(-1)
        d = torch.cat([d, df_])
        live = torch.cat([live, df_ > INFO_FLOOR * df_.max()])
    live &= ~(lo[0] & (r > 0)) & ~(lo[1] & (r < 0))
    l0 = float(fit.loss())
    lam = damping
    for _ in range(max_tries):
        x = torch.zeros(n + nf, dtype=torch.float64, device=dev)
        if bool(live.any()):
            Sl = S[live][:, live] + lam * torch.diag(d[live])
            x[live] = -torch.linalg.solve(Sl, r[live])
            del Sl
        dg, df = x[:n], x[n:]
        g_new = g0.clone()
        g_new[it] = torch.minimum(torch.maximum(gi + dg, lb), ub).to(g_new.dtype)
        dW = -(gW + C @ dg) * inv
        f_new = f0
        if nf:
            fn = (fi + df).clamp_min(0).reshape(J, K)
            tot = fn.sum(0)
            fn = torch.where(tot[None] > CONTAM_MAX_SHARE, fn * (CONTAM_MAX_SHARE / tot.clamp_min(1e-30))[None], fn)
            f_new = fn.to(f0.dtype)
            dfm = df.reshape(J, K).to(fit.f.dtype)
            with torch.no_grad():
                for sl in chunks:                                                # dW_p -= a_p . df inv_p
                    m, E, n_, beta, s = fit.mean(sl, cache=cache)
                    Jw = -s * M.apply_band(E * mu[0], Rb) - torch.einsum('jk,pj,j->pk', fit.f, beta, kap[:, 0])
                    w_ = fit.weight(sl, m.clamp_min(1e-12))
                    adf = (w_ * Jw * (beta @ dfm - n_ * dfm.sum(0))).sum(1).double()
                    dW[sl] -= adf * inv[sl]
        W_new = (W + dW).clamp_min(0).to(W0.dtype)[:, None]
        l1 = float(fit.loss(g=g_new, W=W_new, f=f_new))
        if l1 < l0:
            fit.g, fit.W, fit.f, fit._data_memo = g_new, W_new, f_new, None
            inv0 = torch.where(rays, 1 / FW.clamp_min(1e-300), torch.zeros_like(FW))
            lg = live[:n]
            S0 = (Fd - (C * inv0[:, None]).T @ C)[lg][:, lg]                    # the joint metric (undamped)
            mv = (g_new[it].double() - gi)[lg]
            se = math.sqrt(max(float(mv @ (S0 @ mv)), 0.0) / max(len(mv), 1))
            rel = (dW.abs() / W.clamp_min(1e-12))[rays & (W > 0.05 * W.max())]
            fit.last_step_se = se
            fit.last_joint = dict(predicted=-float(r @ x + 0.5 * x @ (S @ x)), realized=l0 - l1, lam=lam,
                                  shares_live=int(live[n:].sum()) if nf else 0)
            return l1, se, float(rel.median()) if len(rel) else 0.0
        lam *= 10
    fit.last_step_se = 0.0
    fit.last_joint = dict(predicted=0.0, realized=0.0, lam=lam, shares_live=0)
    return l0, 0.0, 0.0


def refit_indices(M, names):
    """The global indices of the named groups: "kernel" (the resolution kernel's six), "a" (the lattice parameter),
    "h" (the edge heights), "c" (the smooth part), "kappa" (the contamination's attenuations), or any other key of the
    material's slices."""
    sl, out = M.slices[0], []
    for nm in names:
        if nm == "kernel":
            out += list(range(M.res_sl[0], M.res_sl[0] + 6))
        elif nm == "kappa":
            out += list(range(*M.kap_sl))
        elif nm == "a":
            out.append(sl["a"])
        else:
            out += list(range(*sl[nm]))
    return out


def calibrate(fit, rounds, log=print, hold_after=None, joint=False, moments=False):
    """Step 2: rounds of {global, contamination, per-ray iron amount} with the per-ray strain held at zero. Each
    contamination step re-estimates its L1 thresholds from the fit's dispersion, so the objective moves between rounds;
    with hold_after = k they are re-estimated in the first k rounds only and then held (FitB.hold_thresholds). With
    joint, each round's global and per-ray steps are one joint step (joint_global_step), then the contamination step;
    with joint="contamination" the joint step takes the contamination's shares too (the contamination step then
    re-estimates the thresholds, as above, and polishes the shares bin by bin). With moments (and joint=True), the
    joint step's and the contamination step's sums come from moments of the data in W (calmoments) instead of the
    full model's passes."""
    M = fit.M
    sl_a = M.slices[0]["a"]
    M.lb[sl_a] = A0 * (1 - 0.01); M.ub[sl_a] = A0 * (1 + 0.01)                 # d0 from the pooled spectra
    eps_keep, fit.eps = fit.eps, None
    hist = []
    for i in range(rounds):
        t1 = time.time()
        fit.hold_thresholds = hold_after is not None and i >= hold_after
        w_rel = None
        if joint:
            _, _, w_rel = joint_global_step(fit, contamination=joint == "contamination", moments=moments)
            if moments:
                contamination_step_moments(fit)
            else:
                fit.contamination_step()
        else:
            fit.global_step()
            fit.contamination_step()
            fit.pixel_step()
        hist.append(dict(round=i, loss=float(fit.loss()), a=float(fit.g[sl_a]), d0=float(fit.g[sl_a]) / np.sqrt(2),
                         step_se=float(fit.last_step_se), seconds=round(time.time() - t1, 1)))
        if w_rel is not None:
            hist[-1]["W_change_median"] = w_rel
            hist[-1].update(getattr(fit, "last_joint", {}))
        log(f"calibration {hist[-1]}")
        assert np.isfinite(hist[-1]["loss"]), "calibration loss is not finite: non-finite T or d in the data"
        if i > 0 and fit.last_step_se < CAL_STOP_SE and abs(hist[-2]["loss"] - hist[-1]["loss"]) < 1e-5 * hist[-1]["loss"]:
            break
    fit.eps = eps_keep
    fit.hold_thresholds = False
    fit.M.free_bounds = (fit.M.lb.clone(), fit.M.ub.clone())                  # for the solve's global steps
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


class RowStack:
    """Several (rays, K) host arrays read as one (sum of rays, K) tensor without concatenating them: row slices and
    row-index gathers (what noise.measure_noise reads), as torch tensors on the host."""

    def __init__(self, arrays):
        self.parts = [torch.from_numpy(np.ascontiguousarray(a)) for a in arrays]
        self.off = np.cumsum([0] + [len(a) for a in self.parts])
        self.shape = (int(self.off[-1]), self.parts[0].shape[1])
        self.device, self.dtype = torch.device("cpu"), self.parts[0].dtype

    def __getitem__(self, i):
        if isinstance(i, slice):
            lo, hi, _ = i.indices(self.shape[0])
            out = [p[max(lo - o, 0):min(hi - o, len(p))] for p, o in zip(self.parts, self.off) if lo < o + len(p) and hi > o]
            return torch.cat(out) if len(out) > 1 else out[0]
        i = torch.as_tensor(i).cpu()
        out = torch.empty(len(i), self.shape[1], dtype=self.dtype)
        for p, o in zip(self.parts, self.off):
            sel = (i >= o) & (i < o + len(p))
            if bool(sel.any()):
                out[sel] = p[i[sel] - o]
        return out


def fine_fit(scans, b, m, fit_c, V_c, chunk, dev):
    """Step 1 at the fit's binning, on the centred m^3 crop of the grid, without a warm-up of its own: the model and
    the global parameters are the calibration's (frozen); the dose is this binning's, divided by the dispersion measured
    here on the air rays (the noise of binned counts depends on the binning). Only the rays the fit uses are kept, in
    float16 in host memory: off the holder rows and through the crop. The per-ray iron amounts start from the calibration
    grid's density, projected."""
    nb = scans["Z"]["T"].shape[1]
    lam = scans["Z"]["lam"]
    full = _projector(scans, m, dev)
    K = len(lam)
    rows_of = lambda S: scans[S]["T"].reshape(-1, K)                          # (rays of scan S, K), no copy
    kr = {S: _keep_rows(scans[S], b) for S in sd.SCANS}
    keep_row = np.concatenate([kr[S] for S in sd.SCANS])
    d_bin = sum(np.sum(scans[S]["d"].reshape(-1, K), 0, dtype=np.float64, where=kr[S][:, None]) for S in sd.SCANS) / keep_row.sum()
    rows_all = RowStack([rows_of(S) for S in sd.SCANS])                       # float16, read in place
    noise = measure_noise(rows_all, d_bin, (rows_all.shape[0] // (nb * nb), nb, nb), ~keep_row)
    del rows_all
    disp = float(noise["dispersion"])
    with torch.no_grad():
        hits = (full.fwd(torch.ones(m, m, m, 1, device=dev))[:, 0] > 0).cpu().numpy()
    idx = np.flatnonzero(keep_row & hits)
    proj = RaySubset(full, torch.as_tensor(idx, device=dev))
    # the kept rays' data, scan by scan, the transmission straight into pinned host memory (float16, the fit's storage);
    # each scan's full arrays are dropped once used
    off = np.cumsum([0] + [len(kr[S]) for S in sd.SCANS])
    loc = {S: idx[(idx >= off[i]) & (idx < off[i + 1])] - off[i] for i, S in enumerate(sd.SCANS)}
    per_pixel = all(scans[S].get("mode") == "fullspec" for S in sd.SCANS)
    Dpix = _pixel_dose(scans, loc, dev) if per_pixel else None
    T = pinned_empty((len(idx), K), torch.float16, dev)
    Tn = T.numpy()
    D = None if per_pixel else np.empty((len(idx), K), scans[sd.SCANS[0]]["d"].dtype)
    at = 0
    for S in sd.SCANS:                                                        # scan by scan, each scan's arrays dropped
        k = len(loc[S])
        _gather_rows(Tn, at, rows_of(S), loc[S])
        if D is not None:
            _gather_rows(D, at, scans[S]["d"].reshape(-1, K), loc[S])
        scans[S].pop("T"); scans[S].pop("d")
        at += k
    del Tn
    M = fit_c.M
    M.d = torch.as_tensor(d_bin / disp, device=M.d.device, dtype=M.d.dtype)
    f, k = nb // V_c.shape[0], (nb - m) // 2                                   # fine voxels per coarse one; crop offset
    with torch.no_grad():
        V0 = (V_c.repeat_interleave(f, 0).repeat_interleave(f, 1).repeat_interleave(f, 2) / f)[k:k + m, k:k + m, k:k + m]
        W0 = proj.fwd(V0.contiguous())
    fit = FitBRay(M, T, fit_c.g, W0, fit_c.f, eps=torch.zeros_like(W0), chunk=chunk,
                  inflation=noise["inflation"], **T_STORAGE)
    del T
    if per_pixel:
        fit.D = Dpix
        fit.D.scale_(1.0 / disp)
    else:
        fit.D = HostRows(D)
        del D
        fit.D.x.div_(disp)                                                    # computed in float, rounded once
    info = dict(dispersion=disp, inflation=float(noise["inflation"]), rays=len(keep_row), rays_off_holder=int(keep_row.sum()),
                rays_kept=len(idx), crop=m, n=nb)
    return fit, proj, lam, info


# ----------------------------------------------------------------------------------------------- Step 3
IRON_HALVINGS = 10                  # reduced_iron: step halvings per ray, at most


def reduced_iron(fit, red, steps):
    """The rays' iron amounts W at zero strain through the reduced likelihood (in place of FitB.pixel_step): `steps`
    Newton steps per ray on its own deviance (red.system's W entries: the exact curvature, clipped), W >= 0, each
    halved where it would raise that ray's deviance (only the rays still halving are evaluated again)."""
    W = fit.W[:, 0].double()
    eps = torch.zeros_like(W)
    with torch.no_grad():
        l0 = red.ray_losses(W, eps)
        for _ in range(steps):
            g, H = red.system(W, eps)
            step = torch.where(H[:, 0, 0] > 0, -g[:, 0] / H[:, 0, 0].clamp_min(1e-300), -g[:, 0].sign() * 0.01 * W.clamp_min(1e-6))
            idx = torch.arange(len(W), device=W.device)
            for _ in range(IRON_HALVINGS):
                Wn = (W[idx] + step[idx]).clamp_min(0)
                ln = red.ray_losses(Wn, eps[idx], idx)
                ok = ln <= l0[idx]
                W[idx[ok]], l0[idx[ok]] = Wn[ok], ln[ok]
                idx = idx[~ok]
                if not len(idx):
                    break
                step[idx] *= 0.5
    fit.W, fit._data_memo = W.to(fit.W.dtype)[:, None], None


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
          density_steps=5, source="window", kernel=None, kernel_start=None, edge_width=None, cal_hold_after=None,
          cal_joint=False, reduced=None, cal_moments=False, log=print):
    """This function runs Steps 1-3 and returns the state from which the solver starts.

    Args:
        b (int): The detector binning of the fit (512 / b is the grid).
        cal_bin (int): The detector binning of the calibration (a multiple of b).
        cache_file (str, optional): If given, the state is saved there, and read from there when it exists.
        source (str, optional): The data (data.SOURCES): "window" (raw counts, 3.85-4.30 A) or "fullspec" (every
            frame, 1.00-6.03 A).
        kernel (sequence of 6 floats, optional): The resolution kernel, held at these values from the warm-up on
            (hold_kernel), so that the calibration fits the other globals around it; None fits it.
        kernel_start (sequence of 6 floats, optional): The kernel's start for the calibration, which then fits it
            (hold_kernel with hold=False); ignored with kernel.
        cal_hold_after (int, optional): The calibration re-estimates the contamination's thresholds in its first
            cal_hold_after rounds only (calibrate's hold_after); None: every round.
        cal_joint (bool or "contamination", optional): The calibration's global and per-ray steps taken jointly
            (joint_global_step); "contamination": the contamination's shares in the same step.
        edge_width (float, optional): Every Bragg edge's minimum width (a Gaussian's standard deviation), in fine
            wavelength bins (Hybrid2.edge_width_min): without it the model is kinked in the strain, its slope jumping
            each time an edge crosses a fine-bin boundary. None leaves the edges sharp.
        cal_moments (bool, optional): The calibration's sums through moments of the data in W (calibrate's moments;
            needs cal_joint=True).
        reduced (tuple, optional): (n_W, n_eps, eps_box): the fit grid's per-ray iron amounts (reduced_iron) and
            density steps through the reduced likelihood (reduced.ReducedLikelihood, iron box 1.5 x the largest
            starting amount, strain box +- eps_box) instead of the full spectral model's passes.

    Returns:
        dict: fit (the spectral model with frozen globals and the kept rays' data), proj (the kept rays' projector),
        V (the density), w (the strain weights), n (the crop's side), nfull (the grid's side),
        info, setup_seconds, phase_seconds (each phase's wall time, logged as it ends).
    """
    if cache_file and os.path.exists(cache_file):
        st = torch.load(cache_file, weights_only=False)
        log(f"loaded {cache_file}")
        return fast_operators(st)
    t_all = time.time()
    phases, t_mark = {}, [t_all]

    def phase(name):
        """Ends a phase: its wall time (the GPU's queued work included) into phase_seconds and the log."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        phases[name] = round(t - t_mark[0], 1)
        t_mark[0] = t
        log(f"setup phase {name}: {phases[name]} s")

    load_bin = 8 if b % 8 == 0 else b
    assert b % load_bin == 0 and cal_bin % b == 0
    base = sd.load_all(load_bin, log=log, source=source)
    phase("load data")
    Pc = build({S: sd.rebin(base[S], cal_bin // load_bin) for S in sd.SCANS}, cal_bin, dev)
    phase("calibration grid: problem")
    fit_c, _ = start_fit(Pc, chunk, dev)
    if edge_width:
        fit_c.M.edge_width_min = float(edge_width) * float(fit_c.M.hf)
    if kernel is not None:
        hold_kernel(fit_c, kernel)
    elif kernel_start is not None:
        hold_kernel(fit_c, kernel_start, hold=False)
    phase("calibration grid: warm-up")
    calibrate(fit_c, cal_rounds, log, hold_after=cal_hold_after, joint=cal_joint, moments=cal_moments)
    phase("calibration grid: calibration")
    rmc = Pc["rm"][:, None].float()
    with torch.no_grad():                    # the calibration grid's density: where the cube is, and the fit's start
        V_c = nnls_density(fit_c, Pc["proj"], rmc, cgls_density(fit_c, Pc["proj"], rmc, cgls, dev), nnls)
    m = crop_side(cube_mask(V_c[..., 0].cpu().numpy()), cal_bin // b, CROP_MARGIN)
    del Pc
    phase("calibration grid: density and crop")
    fit, proj, lam, info = fine_fit({S: sd.rebin(base[S], b // load_bin) for S in sd.SCANS}, b, m, fit_c, V_c, chunk, dev)
    del base, fit_c, V_c
    torch.cuda.empty_cache()
    log(f"data {info}")
    phase("fit grid: problem")
    red = None
    if reduced:
        n_W, n_eps, eb = reduced
        red = ReducedLikelihood(fit, 1.5 * float(fit.W.max()), -eb, eb, n_W=n_W, n_eps=n_eps, log=log)
        red.reduce_data(log=log)
        reduced_iron(fit, red, pixel_steps)                                    # this grid's iron amounts, globals frozen
    else:
        eps_keep, fit.eps = fit.eps, None
        for _ in range(pixel_steps):
            fit.pixel_step()
        fit.eps = eps_keep
        fit._data_memo = None
    phase("fit grid: per-ray iron")
    n = m
    rm = torch.ones(proj.V, dtype=torch.bool, device=dev)                     # every ray left is used
    rmf = rm[:, None].float()
    with torch.no_grad():
        V = nnls_density(fit, proj, rmf, cgls_density(fit, proj, rmf, cgls, dev), nnls)
    phase("fit grid: CGLS and nonnegative density")
    # density-only steps with Harel's edge-preserving density prior: at fine grids there are more voxels than kept rays,
    # and the unregularized density is too noisy. The strain is held at zero, so a scalar strain model (C = 1) gives the
    # same step with a sixth of the strain arrays.
    tf = TomoObjective(fit, proj, V, torch.zeros(n, n, n, 1, 1, device=dev), weights=None, support=False, density_smooth=True)
    tf.reduced = red
    for _ in range(density_steps):
        tf.density_step()
    V = tf.V.detach().clone()
    del tf, red
    fit._data_memo = None
    phase("fit grid: density steps")
    st = dict(fit=fit, proj=proj, V=V, w=proj.weights(), lam=lam, info=info, n=n, nfull=info["n"],
              setup_seconds=time.time() - t_all, phase_seconds=phases, b=b)
    if cache_file:
        torch.save(st, cache_file)
        phase("save state")
        st["phase_seconds"] = phases
    return fast_operators(st)


def fast_operators(st):
    """This function replaces the state's operators by the same ones computed faster, for the solve.

    The kept-ray projector's inner PixelProjector becomes a SlabProjector (projectors.py: without the exactly-zero
    work; ray_entries uses its slabs), and the RaySubset a FusedProjector on it (fused_projector.py: Triton kernels on
    the kept rays, in the branch layout).  The spectral model's rays are taken in chunks of RAY_CHUNK_ENTRIES entries:
    with the window's 278 bins the setup's 2048 rays are a loop of small kernels with a GPU sync each, and 16384 give
    the same values to summation order; with the full spectrum the setup's chunk is already as large.
    """
    p = st["proj"]
    if not isinstance(p.inner, SlabProjector):
        p.inner = SlabProjector(p.inner, p.idx)
    if not isinstance(p, FusedProjector):
        st["proj"] = FusedProjector(p)
    st["fit"].chunk = max(st["fit"].chunk, RAY_CHUNK_ENTRIES // st["fit"].M.K)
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
