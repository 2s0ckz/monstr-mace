"""This module reads the FeCube's measured spectra for the strain fit and the summed counts for the attenuation CT.

The source is the raw extraction of scripts/extract_venus_raw.py (raw Timepix counts, 3.85-4.30 A, one file per run)
and the v4 release (which run is which view, and the transmission images used for the per-view centring).

For each detector bin p (b x b pixels, inside one chip) and wavelength bin k, the fit gets a transmission T_pk and a
dose d_pk.  The counts are not modified.  With P = (counts so far in the shutter window, this frame included) /
triggers (the facility's count-loss law) and D the open beam's loss-free counts scaled to the view's proton charge,

    d_pk = sum over the bin's pixels of D (1 - P_sample),    T_pk = S_pk / d_pk    (S: raw sample counts).

So d m is the expected recorded count, and the deviance sum d (m - T + T log(T / m)) is exactly the Poisson
likelihood of S.  The chips' alignment shifts stay in the geometry: each bin's detector position includes its chip's
shift, and no pixel is interpolated.

Where d_pk = 0 (open-beam pixels that recorded nothing), the ray carries no information and T_pk = 0.  The sample
counts of zero-dose pixels are left out before binning, so every binning agrees with rebinning binning 1.

The camera images are the v4 release's images turned 90 degrees clockwise.  Everything is returned in the v4 frame
(rotation axis vertical).  A camera pixel (i, j), moved by its chip's shift (sy, sx), sits at v4 row j + sx and v4
column 511 - (i + sy).  Detector positions are in voxel units of the n = 512 / b grid, centred, after the per-view
re-centring: rows (row_v4 + dy - 255.5) / b and columns (col_v4 + dx_view - 255.5) / b.  dy comes from the v4 strain
band, and dx_view from a sinusoid fitted to the column centroid of this data's attenuation.

The locations of the data are set by the environment variables SPECTRAL_DATA (the extraction's folder),
SPECTRAL_V4 (the v4 HDF5 file) and SPECTRAL_CACHE (where the binned data are cached).

A second source, "fullspec", has every frame (1.00-6.03 A, all of iron's edges in that range): Harel's copy of the
facility's autoreduced images (count-loss corrected, chips aligned by interpolation), summed on Gautschi over 8 x 8
pixel blocks by scripts/reduce_fullspec.py (folder fullspec_b8 in SPECTRAL_DATA; a copy over 4 x 4 blocks,
fullspec_b4, serves binnings 4 and 12; fullspec_copy picks the copy).  Its counts are not raw, so its dose is the
open beam at the view's charge (the dispersion is measured, noise='measure'), and its detector positions have no chip
shifts (the images are aligned).  Its wavelengths are the facility's frame times (every run's _Spectra.txt) converted
like the extraction's, (t + offset) / us_per_angstrom: Harel's own wave_angstrom.npy omits the 6320 us offset and
reads 0.997 A short.  Its open-beam folders observation_01..13 are the open-beam runs in run order (checked against
this extraction: totals within 0.25%, median bin 0.1%; the copy comes from a slightly different reduction).
"""
import glob
import json
import os
import struct
import zipfile

import h5py
import numpy as np
from scipy import ndimage

RESOURCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
DATA = os.environ.get("SPECTRAL_DATA", r"D:\Documents\Purdue\Bouman\MONSTR\RealData\11-2026\fecube_spectral")
V4 = os.environ.get("SPECTRAL_V4", r"D:\Documents\Purdue\Bouman\MONSTR\RealData\11-2026\FeCube_strain_projections_v4.h5")
CACHE = os.environ.get("SPECTRAL_CACHE", os.path.join(DATA, "cache"))
FULLSPEC_BINS = (8, 4, 1)                 # the full-spectrum copies' binnings (reduce_fullspec.py), coarsest first
SOURCES = ("window", "fullspec")          # the extraction's 3.85-4.30 A window of raw counts; the full spectrum
DROP_RUNS = {15517}                       # scan Z, labelled 139.876 deg: a mislabelled flat-face pose (ORNL's own note)
NPIX, CHIP = 512, 256
CUBE_HALF_PX = 160                        # the cube's half side in detector pixels (17.6 mm cube = 320 px)
SCANS = "ZXY"                             # the three scans, in the order of the rays
with open(os.path.join(RESOURCES, "facility_reduction.json")) as f:
    _FR = json.load(f)
CHIP_SHIFT = {(int(k[5]), int(k[7])): tuple(v) for k, v in _FR["chip_alignment"]["shifts_rows_cols_px"].items()}
with open(os.path.join(RESOURCES, "convention.json")) as f:
    CONVENTION = {S: (v[0], tuple(v[1]), v[2]) for S, v in json.load(f).items()}   # each scan's rotation geometry


# ----------------------------------------------------------------------------------------------- one run
def run_file(data, run):
    """This function returns the path of run `run`'s file in the extraction's folder."""
    fs = sorted(glob.glob(os.path.join(data, "runs", f"*_{run}.h5")) + glob.glob(os.path.join(data, "runs", f"*_{run}_acq*.h5")))
    if len(fs) != 1:
        raise FileNotFoundError(f"run {run}: {fs}")
    return fs[0]


def read_run(path):
    """This function reads one run.

    Returns:
        (R, keep, tof, meta): R holds the raw counts (frames, 512, 512).  keep = 1 - P is the facility's count-loss
        factor of each frame and pixel.  tof holds the frame times, and meta the run's metadata.
    """
    with h5py.File(path, "r") as h:
        R = h["counts"][()].astype(np.float64)
        c0 = h["c0"][()].astype(np.float64)
        trig = h["n_trigs"][()].astype(np.float64)
        tof = h["tof"][()]
        nex = json.loads(h.attrs["nexus"])
        motor = nex.get("DASlogs_average", {}).get("BL10:Mot:rot1.RBV")       # the rotation stage's readback (average)
        meta = dict(run=int(h.attrs["run"]), angle=float(h.attrs["angle_deg"]), charge_pC=float(nex["proton_charge"]),
                    motor_deg=float("nan") if motor is None else float(motor),
                    us_per_A=float(h.attrs["us_per_angstrom"]), offset_us=float(h.attrs["offset_us"]))
    keep = 1.0 - (c0[None] + np.cumsum(R, 0)) / trig[:, None, None]          # 1 - P, the facility's law
    return R, keep, tof, meta


def run_meta(path):
    """One run's metadata (as read_run's meta), without its counts."""
    with h5py.File(path, "r") as h:
        nex = json.loads(h.attrs["nexus"])
        motor = nex.get("DASlogs_average", {}).get("BL10:Mot:rot1.RBV")
        return dict(run=int(h.attrs["run"]), angle=float(h.attrs["angle_deg"]), charge_pC=float(nex["proton_charge"]),
                    motor_deg=float("nan") if motor is None else float(motor),
                    us_per_A=float(h.attrs["us_per_angstrom"]), offset_us=float(h.attrs["offset_us"]))


def frame_wavelengths(data=DATA):
    """Every frame's wavelength (A): the facility's frame times (a run's _Spectra.txt; all runs share them), converted
    with the extraction's offset and scale."""
    sp = sorted(glob.glob(os.path.join(data, "side_files", "**", "*_Spectra.txt"), recursive=True))
    t = np.loadtxt(sp[0], delimiter=",", skiprows=1)[:, 0]
    meta = run_meta(sorted(glob.glob(os.path.join(data, "runs", "ct_*.h5")))[0])
    return (t * 1e6 + meta["offset_us"]) / meta["us_per_A"]


def chip_shift_images(X, order=3):
    """This function applies the facility's chip alignment: each 256 x 256 chip of every frame is moved by its shift
    with a cubic spline.  It is used only for images that set the centring and for the attenuation CT."""
    out = np.empty_like(X)
    for (cy, cx), s in CHIP_SHIFT.items():
        sl = (slice(cy * CHIP, (cy + 1) * CHIP), slice(cx * CHIP, (cx + 1) * CHIP))
        for k in range(X.shape[0]):
            out[k][sl] = X[k][sl] if s == (0.0, 0.0) else ndimage.shift(X[k][sl], s, order=order, mode="nearest")
    return out


def bin_sum(X, b):
    """This function sums the last two axes of X over b x b blocks."""
    sh = X.shape[:-2] + (X.shape[-2] // b, b, X.shape[-1] // b, b)
    return X.reshape(sh).sum((-1, -3))


# ----------------------------------------------------------------------------------------------- views and centring
def centring_dx(att, ang_deg, band):
    """This function returns the whole-pixel column shift of each view and the largest fit residual.

    The shifts come from a sinusoid fitted to the column centroid of the attenuation (v4 frame, full resolution)
    inside the cube's row band.
    """
    a_b = att[:, band[0]:band[1] + 1, :]
    wts = (a_b > 0.3 * np.percentile(a_b, 99)).sum(1).astype(float)
    cent = (wts * np.arange(att.shape[-1])).sum(1) / wts.sum(1)
    th = np.radians(ang_deg)
    Afit = np.stack([np.ones_like(th), np.cos(th), np.sin(th)], 1)
    coef, *_ = np.linalg.lstsq(Afit, cent, rcond=None)
    return np.round((att.shape[-1] - 1) / 2 - Afit @ coef).astype(int), float(np.abs(cent - Afit @ coef).max())


def v4_views(v4=V4):
    """This function returns, per scan, the v4 release's views and centring.

    Each scan's entry holds the run numbers and angles (degrees, ascending), the row shift dy, the cube's row band, and
    the column shifts dx_v4 computed from the v4 transmission (reported for comparison only).
    """
    out = {}
    with h5py.File(v4, "r") as f:
        for S in SCANS:
            g = f[S]
            ang, runs = g["angles_deg"][:], g["run_numbers"][:].astype(int)
            keep = np.array([r not in DROP_RUNS for r in runs])
            T = g["transmission"][:][keep]; st = g["strain"][:][keep]
            ang, runs = ang[keep], runs[keep]
            att = -np.log(np.clip(np.nan_to_num(T, nan=1.0), 1e-3, None))
            rows = np.isfinite(st).mean((0, 2))
            band = np.where(rows > 0.5 * rows.max())[0]
            rc = 0.5 * (band.min() + band.max())
            band = (int(band.min()), int(band.max()))
            c0 = (att.shape[-1] - 1) / 2
            out[S] = dict(runs=runs, ang_deg=ang, dy=int(round(c0 - rc)), dx_v4=centring_dx(att, ang, band)[0], band=band)
    return out


def to_v4(X):
    """This function turns arrays (..., rows, cols) from the camera frame into the v4 frame (90 degrees clockwise)."""
    return np.rot90(X, -1, axes=(-2, -1))


def ob_runs(data, first_run):
    """This function returns the open-beam runs measured just before a scan.

    These are the open-beam runs after the last sample run that precedes the scan's first run.
    """
    ob = sorted(int(os.path.basename(p).split("_")[2].split(".")[0]) for p in glob.glob(os.path.join(data, "runs", "ob_OB_*.h5")))
    ct = sorted(int(os.path.basename(p).split("_")[2].split(".")[0]) for p in glob.glob(os.path.join(data, "runs", "ct_*.h5")))
    prev = max([r for r in ct if r < first_run], default=0)
    return [r for r in ob if prev < r < first_run]


def open_beam(data, obs):
    """This function returns the loss-free open-beam counts per pC, averaged over the runs obs, and the wavelengths."""
    D, lam, ref = None, None, None
    for r in obs:
        R, keep, tof, meta = read_run(run_file(data, r))
        X = R / keep / meta["charge_pC"]
        D = X if D is None else D + X
        if lam is None:
            lam, ref = (tof * 1e6 + meta["offset_us"]) / meta["us_per_A"], tof
        assert np.allclose(tof, ref, atol=1e-9), f"open beam {r}: different frame times"
    return D / len(obs), lam, ref


def detector_positions(b, dy, dx_views, chip_shifts=True):
    """This function returns the row positions (nb, nb) and column positions (V, nb, nb) of the binned pixels.

    The positions are in the v4 frame (the array layout of the data after to_v4), in voxel units, centred.  Each
    chip's alignment shift is included (chip_shifts=False: images already aligned, as the facility's).
    """
    nb = NPIX // b
    ic = np.arange(nb) * b + (b - 1) / 2                                      # bin centres, camera pixel index
    sy = np.zeros((nb, nb)); sx = np.zeros((nb, nb))
    for (cy, cx), (ddy, ddx) in (CHIP_SHIFT.items() if chip_shifts else ()):
        sl = (slice(cy * CHIP // b, (cy + 1) * CHIP // b), slice(cx * CHIP // b, (cx + 1) * CHIP // b))
        sy[sl], sx[sl] = ddy, ddx
    cam_i = ic[:, None] + sy                                                 # facility-frame position of each camera bin
    cam_j = ic[None, :] + sx + 0 * sy
    row_v4, col_v4 = to_v4(cam_j), to_v4(NPIX - 1 - cam_i)                   # positions, laid out like to_v4(data)
    c = (NPIX - 1) / 2
    rows = (row_v4 + dy - c) / b
    cols = (col_v4[None] + np.asarray(dx_views)[:, None, None] - c) / b
    return rows, cols


# ----------------------------------------------------------------------------------------------- the strain fit's data
def load_scan(S, views, b, data=DATA, log=print):
    """This function returns the inputs of scan S at binning b.

    The dict holds T and d (V, nb, nb, K) in float16, the wavelengths lam (K,), the detector positions rows and cols,
    the angles ang (radians), the runs, and the centring.
    """
    assert NPIX % b == 0 and CHIP % b == 0, "bins must not straddle chips"
    vw = views[S]
    obs = ob_runs(data, int(vw["runs"].min()))
    D, lam, ref = open_beam(data, obs)
    D_img = chip_shift_images(D.sum(0)[None])[0]                              # for the centring only
    log(f"{S}: {len(vw['runs'])} views, open beam runs {obs}, bin {b}")
    nb, K = NPIX // b, len(lam)
    T = np.zeros((len(vw["runs"]), nb, nb, K), np.float16)                   # float16: 5e-4 rounding, far below the noise
    d = np.zeros_like(T)
    att = np.zeros((len(vw["runs"]), NPIX, NPIX))
    meta_v = []
    for v, run in enumerate(vw["runs"]):
        R, keep, tof, meta = read_run(run_file(data, run))
        assert np.allclose(tof, ref, atol=1e-9), f"run {run}: different frame times"
        # the rotation stage's readback must agree with v4's angle (the folder name lacks it for some re-measured runs)
        assert abs(meta["motor_deg"] - vw["ang_deg"][v]) < 0.01, (run, meta["motor_deg"], vw["ang_deg"][v])
        Dv = D * meta["charge_pC"]                                            # loss-free open beam at this view's charge
        Sb = bin_sum(np.where(D > 0, R, 0), b)                                # raw counts, those with zero dose left out
        db = bin_sum(Dv * keep, b)                                            # expected recorded count per unit m
        S_img = chip_shift_images((R / keep).sum(0)[None])[0]                 # for the centring only
        T[v] = np.moveaxis(to_v4(np.divide(Sb, db, out=np.zeros_like(Sb), where=db > 0)), 0, -1)   # (nb, nb, K), v4 frame
        d[v] = np.moveaxis(to_v4(db), 0, -1)
        att[v] = to_v4(-np.log(np.clip(S_img / (D_img * meta["charge_pC"]), 1e-3, None)))
        meta_v.append(meta)
    dx, resid = centring_dx(att, vw["ang_deg"], vw["band"])
    diff = dx - vw["dx_v4"]
    log(f"{S}: centring from this data vs from the v4 transmission: max |dx difference| {np.abs(diff).max()} px "
        f"(views differing: {int((diff != 0).sum())}), centroid fit residual {resid:.2f} px")
    rows, cols = detector_positions(b, vw["dy"], dx)
    return dict(T=T, d=d, lam=lam, rows=rows, cols=cols, ang=np.radians(vw["ang_deg"]), runs=vw["runs"],
                charge_pC=np.array([m["charge_pC"] for m in meta_v]), ob_runs=obs, mode="exact", b=b, dx=dx,
                dx_v4=vw["dx_v4"], dy=vw["dy"], att_b=bin_sum(att, b) / b ** 2)


def fullspec_copy(b, data=DATA):
    """The full-spectrum copy to read binning b from: (its folder, its binning), the coarsest copy in `data`
    (fullspec_b<B>, B in FULLSPEC_BINS) whose binning divides b."""
    for B in FULLSPEC_BINS:
        src = os.path.join(data, f"fullspec_b{B}")
        if b % B == 0 and os.path.isdir(src):
            return src, B
    raise FileNotFoundError(f"no full-spectrum copy in {data} whose binning divides {b} (reduce_fullspec.py makes them)")


def load_scan_fullspec(S, views, b, data=DATA, log=print):
    """This function returns the inputs of scan S at binning b from the full-spectrum copy (fullspec_copy), as
    load_scan's: T = S / d and d = the open beam (per pC, averaged over the scan's open-beam runs) at the view's
    charge, every frame."""
    src, B = fullspec_copy(b, data)
    f = b // B
    vw = views[S]
    obs = ob_runs(data, int(vw["runs"].min()))
    ob_all = sorted(int(os.path.basename(p).split("_")[2].split(".")[0])
                    for p in glob.glob(os.path.join(data, "runs", "ob_OB_*.h5")))
    D = Dsum = None
    for r in obs:                                                             # observation_NN: the NN-th open-beam run
        z = np.load(os.path.join(src, "open_beam", f"observation_{ob_all.index(r) + 1:02d}.npz"))
        q = run_meta(run_file(data, r))["charge_pC"]
        X, Xs = z["binned"].astype(np.float64) / q, z["sum_full"].astype(np.float64) / q
        D, Dsum = (X, Xs) if D is None else (D + X, Dsum + Xs)
    D, Dsum = D / len(obs), Dsum / len(obs)
    lam = frame_wavelengths(data)
    folders = sorted(glob.glob(os.path.join(src, f"{S.lower()}_axis_projections", "angle_*.npz")))
    labels = np.array([float(os.path.basename(p)[6:-4].replace("_", ".")) for p in folders])
    log(f"{S}: {len(vw['runs'])} views (full spectrum, {len(lam)} frames {lam[0]:.3f}-{lam[-1]:.3f} A), open beam runs "
        f"{obs}, bin {b}")
    nb, K = NPIX // b, len(lam)
    T = np.zeros((len(vw["runs"]), nb, nb, K), np.float16)
    d = np.zeros_like(T)
    att = np.zeros((len(vw["runs"]), NPIX, NPIX))
    meta_v = []
    for v, run in enumerate(vw["runs"]):
        hit = np.where(np.abs(labels - vw["ang_deg"][v]) < 0.01)[0]
        assert len(hit) == 1, (S, run, vw["ang_deg"][v], labels[hit])
        meta = run_meta(run_file(data, run))
        assert abs(meta["motor_deg"] - vw["ang_deg"][v]) < 0.01, (run, meta["motor_deg"], vw["ang_deg"][v])
        z = np.load(folders[hit[0]])
        Sb = bin_sum(z["binned"].astype(np.float64), f)
        db = bin_sum(D * meta["charge_pC"], f)
        T[v] = np.moveaxis(to_v4(np.divide(Sb, db, out=np.zeros_like(Sb), where=db > 0)), 0, -1)
        d[v] = np.moveaxis(to_v4(db), 0, -1)
        ratio = np.divide(z["sum_full"], Dsum * meta["charge_pC"], out=np.ones((NPIX, NPIX)), where=Dsum > 0)
        att[v] = to_v4(-np.log(np.clip(ratio, 1e-3, None)))                 # (pixels without open beam: no attenuation)
        meta_v.append(meta)
    dx, resid = centring_dx(att, vw["ang_deg"], vw["band"])
    diff = dx - vw["dx_v4"]
    log(f"{S}: centring from this data vs from the v4 transmission: max |dx difference| {np.abs(diff).max()} px "
        f"(views differing: {int((diff != 0).sum())}), centroid fit residual {resid:.2f} px")
    rows, cols = detector_positions(b, vw["dy"], dx, chip_shifts=False)
    return dict(T=T, d=d, lam=lam, rows=rows, cols=cols, ang=np.radians(vw["ang_deg"]), runs=vw["runs"],
                charge_pC=np.array([m["charge_pC"] for m in meta_v]), ob_runs=obs, mode="fullspec", b=b, dx=dx,
                dx_v4=vw["dx_v4"], dy=vw["dy"], att_b=bin_sum(att, b) / b ** 2)


def load_all(b, data=DATA, cache=CACHE, log=print, source="window"):
    """This function returns the three scans (order Z, X, Y) at binning b, with T and d in float16, from `source`
    ("window": the extraction's raw counts; "fullspec": the full-spectrum copy).

    The result is cached per binning and source in the folder `cache`: one npz of named arrays (each scan's T and d)
    and a pickled dict of the rest.  A cached T and d are memory-mapped from the file, not read into memory: at
    binning 1 the three scans' arrays take 460 GB, of which the fit keeps 58% (setup reads each scan's twice: the
    calibration's rebinning, then the kept rays).
    """
    assert source in SOURCES, source
    tag = "exact_v2" if source == "window" else "fullspec_v1"
    path = None if cache is None else os.path.join(cache, f"spectral_b{b}_{tag}.npz")
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        scans = z["scans"].item()
        for S in SCANS:
            for k in ("T", "d"):
                scans[S][k] = (scans[S][k] if k in scans[S] else npz_memmap(path, f"{S}_{k}")).astype(np.float16, copy=False)
        return scans
    views = v4_views()
    load = load_scan if source == "window" else load_scan_fullspec
    scans = {S: load(S, views, b, data, log=log) for S in SCANS}
    if path:
        os.makedirs(cache, exist_ok=True)
        rest = {S: {k: v for k, v in sc.items() if k not in ("T", "d")} for S, sc in scans.items()}
        np.savez(path, scans=np.array(rest, dtype=object), **{f"{S}_{k}": scans[S][k] for S in SCANS for k in ("T", "d")})
    return scans


def npz_memmap(path, name):
    """The array `name` of an uncompressed npz (np.savez), memory-mapped read-only."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name + ".npy")
    assert info.compress_type == zipfile.ZIP_STORED, (path, name)
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        local = fh.read(30)                                                   # the zip member's local header
        n_name, n_extra = struct.unpack("<HH", local[26:30])
        fh.seek(info.header_offset + 30 + n_name + n_extra)
        version = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(fh) if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0(fh))
        offset = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, order="F" if fortran else "C", offset=offset)


def rebin(scan, f):
    """This function bins a loaded scan further by f x f.

    Counts and doses add, and positions average.
    """
    if f == 1:
        return scan
    V, nb, _, K = scan["T"].shape
    m = nb // f
    out = dict(scan)
    out["T"], out["d"] = np.empty((V, m, m, K), np.float32), np.empty((V, m, m, K), np.float32)
    for v in range(V):                                                        # one view at a time, sums in float32
        T, d = scan["T"][v].astype(np.float32), scan["d"][v].astype(np.float32)
        S, d = (T * d).reshape(m, f, m, f, K).sum((1, 3)), d.reshape(m, f, m, f, K).sum((1, 3))
        out["T"][v], out["d"][v] = S / np.maximum(d, 1e-12), d
    out["rows"] = scan["rows"].reshape(m, f, m, f).mean((1, 3)) / f
    out["cols"] = scan["cols"].reshape(V, m, f, m, f).mean((2, 4)) / f
    out["b"] = scan["b"] * f
    return out


# ----------------------------------------------------------------------------------------------- the CT's data
def load_scan_sum(S, views, data=DATA, log=print):
    """This function returns scan S summed over its frames, at full resolution, in the v4 frame (V, 512, 512).

    The dict holds Sf (loss-corrected counts, chips aligned), df (open beam at the view's charge, chips aligned),
    the centring (dy, dx) and the angles.
    """
    vw = views[S]
    obs = ob_runs(data, int(vw["runs"].min()))
    D, _, _ = open_beam(data, obs)
    D_img = chip_shift_images(D.sum(0)[None])[0]
    Sf = np.zeros((len(vw["runs"]), NPIX, NPIX), np.float32)
    df = np.zeros_like(Sf)
    for v, run in enumerate(vw["runs"]):
        R, keep, tof, meta = read_run(run_file(data, run))
        assert abs(meta["motor_deg"] - vw["ang_deg"][v]) < 0.01, (run, meta["motor_deg"], vw["ang_deg"][v])
        Sf[v] = to_v4(chip_shift_images((R / keep).sum(0)[None])[0])
        df[v] = to_v4(D_img * meta["charge_pC"])
    att = -np.log(np.clip(Sf / df, 1e-3, None))
    dx, _ = centring_dx(att, vw["ang_deg"], vw["band"])
    log(f"{S}: {len(vw['runs'])} views summed, open beam {obs}")
    return dict(Sf=Sf, df=df, dy=vw["dy"], dx=dx, ang=np.radians(vw["ang_deg"]))


def load_full(data=DATA, cache=CACHE):
    """This function returns the full-resolution sums of the three scans (read once, then cached in `cache`)."""
    path = os.path.join(cache, "ct_sum_b1.npz")
    if os.path.exists(path):
        return np.load(path, allow_pickle=True)["scans"].item()
    views = v4_views()
    full = {S: load_scan_sum(S, views, data) for S in SCANS}
    os.makedirs(cache, exist_ok=True)
    np.savez(path, scans=np.array(full, dtype=object))
    return full
