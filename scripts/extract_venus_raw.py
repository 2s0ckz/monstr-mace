#!/usr/bin/env python3
"""Extract the FeCube's raw Timepix counts around the iron (110) Bragg edge, for the integrated spectral fit.

Runs on analysis.sns.gov with only numpy and h5py (no astropy, no tifffile). Only reads the proposal folder; writes
one HDF5 file per run into OUT/runs/ (resumable: finished runs are skipped) and the autoreduced side files (no TIFFs) into OUT/side_files/.

Each run's file holds, unmodified:
  counts    (K, ny, nx) uint16  raw counts of the frames whose time of flight lies in [tof_lo, tof_hi]
  c0        (ny, nx)    int32   the counts of the same shutter window before tof_lo (for the count-loss factor)
  tof, timebin, n_trigs, n_counts_header, frame_index   (K,) per kept frame, from the FITS headers
  window_tof (W, 2)             first and last frame time of every shutter window of the run
  attrs: run, kind (ct / ob), scan, angle_deg, acq_index, folder, nexus metadata (JSON)
No correction of any kind is applied: no chip shift, no count-loss, no normalization.

  python3 extract_venus_raw.py --dry               # list the runs and the frames it would keep, write nothing
  nohup python3 extract_venus_raw.py --out ~/fecube_spectral > ~/fecube_extract.log 2>&1 &
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

ROOT = "/gpfs/neutronsfs/instruments/VENUS/IPTS-37480"
US_PER_A = 6319.514661274014        # time of flight per angstrom over the 25 m flight path [us]
OFFSET_US = 6320.006740815639       # detector_offset of the runs' summary.json [us]: frame time 0 <-> 1.0 angstrom
SHUTTER_GAP_BINS = 10                # a jump of more than this many time bins starts a new shutter window
FRAME_RE = re.compile(r"_(\d{5})\.fits$")


# ----------------------------------------------------------------------------------------------- FITS, by hand
def read_fits(path, data=True):
    """(header dict, image or None) of a single-HDU FITS image."""
    with open(path, "rb") as f:
        hdr, done = {}, False
        while not done:
            blk = f.read(2880)
            if len(blk) < 2880:
                raise IOError(f"{path}: truncated header")
            for i in range(36):
                card = blk[80 * i:80 * i + 80].decode("ascii", "replace")
                if card[:8].strip() == "END":
                    done = True
                    break
                if card[8:10] == "= ":
                    hdr[card[:8].strip()] = card[10:].split("/")[0].strip().strip("'").strip()
        if not data:
            return hdr, None
        bitpix, ny, nx = int(hdr["BITPIX"]), int(hdr["NAXIS2"]), int(hdr["NAXIS1"])
        dt = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}[bitpix]
        raw = f.read(ny * nx * abs(bitpix) // 8)
    a = np.frombuffer(raw, dtype=dt).reshape(ny, nx)
    bscale, bzero = float(hdr.get("BSCALE", 1)), float(hdr.get("BZERO", 0))
    if bscale != 1 or bzero not in (0, 32768):
        raise ValueError(f"{path}: BSCALE {bscale} BZERO {bzero} not supported")
    a = a.astype(np.int64) + int(bzero)
    return hdr, a


# ----------------------------------------------------------------------------------------------- discovery
def find_runs(root, match):
    runs = []
    # scan of each run from the autoreduced folders' names (some raw folder names omit the axis)
    scan_of = {}
    for d in glob.glob(f"{root}/shared/steel_CTs_raw_data/*/*_Run_*"):
        m = re.search(r"_Run_(\d+)_", os.path.basename(d))
        s = re.search(r"_([XYZ])_[Aa]xis", os.path.basename(os.path.dirname(d)))
        if m and s:
            scan_of[int(m.group(1))] = s.group(1)
    for kind, pat in (("ct", f"{root}/images/tpx1/raw/*/*/*_Run_*"), ("ob", f"{root}/images/tpx1/ob/*/*_Run_*")):
        for d in sorted(glob.glob(pat)):
            if not os.path.isdir(d):
                continue
            name, parent = os.path.basename(d), os.path.basename(os.path.dirname(d))
            if kind == "ct" and match not in parent + name:
                continue
            m = re.search(r"_Run_(\d+)_", name)
            if not m:
                continue
            r = dict(kind=kind, run=int(m.group(1)), dir=d, folder=name, parent=parent, scan="OB" if kind == "ob" else "U",
                     angle_deg=float("nan"), acq_index=-1)
            s = re.search(r"_([XYZ])_[Aa]xis", parent + "_" + name)
            if kind == "ct":
                if s:
                    r["scan"] = s.group(1)
                elif r["run"] in scan_of:
                    r["scan"] = scan_of[r["run"]]
            a = re.search(r"_Ang_(\d+)_(\d+)_(\d+)$", name)
            if a:
                r["angle_deg"], r["acq_index"] = float(f"{a.group(1)}.{a.group(2)}"), int(a.group(3))
            o = re.search(r"_ob_(\d+)$", name)
            if o:
                r["acq_index"] = int(o.group(1))
            runs.append(r)
    return runs


def frames_of(d):
    """The acquisitions of a run folder: {tag: [(frame, path)] sorted by frame number}. The tag is the number before
    the frame number (..._145_00000.fits -> '145'); a folder can hold several acquisitions, which are kept apart."""
    acq = {}
    for p in glob.glob(os.path.join(d, "*.fits")):
        b = os.path.basename(p)
        m = FRAME_RE.search(b)
        if m:
            tag = b[:m.start()].rsplit("_", 1)[-1]
            acq.setdefault(tag, []).append((int(m.group(1)), p))
    if not acq:
        raise ValueError("no frame files")
    return {k: sorted(v) for k, v in sorted(acq.items())}


def plan(frames, tof_lo, tof_hi):
    """Read every frame header; return the frame times, the shutter windows, and the frames to keep / sum into c0."""
    hdrs = [read_fits(p, data=False)[0] for _, p in frames]
    tof = np.array([float(h["TOF"]) for h in hdrs])
    tb = np.array([float(h["TIMEBIN"]) for h in hdrs])
    bad = np.nonzero(np.diff(tof) <= 0)[0]
    if len(bad):
        i = bad[0]
        around = ", ".join(f"#{frames[j][0]}: {tof[j] * 1e3:.4f} ms" for j in range(max(0, i - 2), min(len(tof), i + 3)))
        raise ValueError(f"frame times not increasing at {len(bad)} places among {len(tof)} frames "
                         f"(frame numbers {frames[0][0]}..{frames[-1][0]}); first: {around}")
    step = np.diff(tof) / tb[:-1]                     # 1 between consecutive frames; ~79 across a shutter gap
    starts = np.r_[0, np.nonzero(step > SHUTTER_GAP_BINS)[0] + 1]
    ends = np.r_[starts[1:] - 1, len(tof) - 1]
    keep = np.nonzero((tof >= tof_lo) & (tof <= tof_hi))[0]
    if len(keep) == 0:
        raise ValueError(f"no frame in the requested time-of-flight range; {len(tof)} frames span "
                         f"{tof.min() * 1e3:.3f}-{tof.max() * 1e3:.3f} ms, timebin {tb[0] * 1e6:.2f} us, "
                         f"windows " + ", ".join(f"{tof[s] * 1e3:.2f}-{tof[e] * 1e3:.2f}" for s, e in zip(starts, ends)))
    w = np.searchsorted(starts, keep[0], side="right") - 1
    if keep[-1] > ends[w]:
        raise ValueError(f"the range crosses a shutter gap (window {w} ends at {tof[ends[w]]:.6f} s)")
    pre = np.arange(starts[w], keep[0])
    used = np.arange(starts[w], keep[-1])               # frame pairs (i, i + 1) inside c0 and the kept range
    missing = used[np.abs(step[used] - 1) > 0.01]
    if len(missing):
        i = missing[0]
        raise ValueError(f"{len(missing)} frame-time jumps inside the shutter window's used part; first after frame "
                         f"#{frames[i][0]} ({tof[i] * 1e3:.4f} ms -> {tof[i + 1] * 1e3:.4f} ms, {step[i]:.2f} bins)")
    return hdrs, tof, tb, np.c_[tof[starts], tof[ends]], keep, pre, w


# ----------------------------------------------------------------------------------------------- nexus
def _py(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        v = v.tolist() if v.size != 1 else v.reshape(-1)[0]
        return _py(v) if not isinstance(v, list) else [_py(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def nexus_meta(root, run):
    p = f"{root}/nexus/VENUS_{run}.nxs.h5"
    if not os.path.exists(p):
        return {"missing": p}
    out = {}
    with h5py.File(p, "r") as h:
        e = h["entry"]
        for k in ("proton_charge", "duration", "start_time", "end_time", "title", "total_counts"):
            if k in e and isinstance(e[k], h5py.Dataset):
                out[k] = _py(e[k][()])
        logs = {}
        if "DASlogs" in e:
            for k, g in e["DASlogs"].items():
                if isinstance(g, h5py.Group) and "average_value" in g:
                    try:
                        logs[k] = _py(g["average_value"][()])
                    except Exception as ex:          # a log we cannot read is recorded, not fatal
                        logs[k] = f"unreadable: {ex}"
        out["DASlogs_average"] = logs
    return out


# ----------------------------------------------------------------------------------------------- one run
def extract(job):
    """One run; a failure is reported and leaves no file, so the other runs go on."""
    r = job[0]
    try:
        return _extract(job)
    except Exception as ex:
        return f"FAILED {r['kind']}_{r['scan']}_{r['run']} ({r['folder']}): {type(ex).__name__}: {ex}"


def _extract(job):
    r, a = job
    acqs = frames_of(r["dir"])
    msgs = []
    for tag, frames in acqs.items():
        # one file per acquisition; a run with a single acquisition keeps the plain name
        name = f"{r['kind']}_{r['scan']}_{r['run']}" + (f"_acq{tag}" if len(acqs) > 1 else "") + ".h5"
        msgs.append(_extract_one(r, a, frames, name, tag, len(acqs)))
    return " | ".join(msgs)


def _extract_one(r, a, frames, name, tag, n_acq):
    dst = os.path.join(a.out, "runs", name)
    if os.path.exists(dst):
        return f"skip {name} (done)"
    t0 = time.time()
    hdrs, tof, tb, windows, keep, pre, w = plan(frames, a.tof_lo, a.tof_hi)
    c0 = None
    for i in pre:
        img = read_fits(frames[i][1])[1]
        c0 = img.copy() if c0 is None else c0 + img
    ny, nx = int(hdrs[0]["NAXIS2"]), int(hdrs[0]["NAXIS1"])
    c0 = np.zeros((ny, nx), np.int64) if c0 is None else c0
    tmp = dst + ".part"
    sums = np.zeros(len(keep), np.int64)
    with h5py.File(tmp, "w") as h:
        ds = h.create_dataset("counts", (len(keep), ny, nx), dtype="u2", chunks=(1, ny, nx),
                              compression="gzip", compression_opts=1, shuffle=True)
        for j, i in enumerate(keep):
            img = read_fits(frames[i][1])[1]
            if img.min() < 0 or img.max() > 65535:
                raise ValueError(f"{frames[i][1]}: counts outside uint16")
            ds[j] = img.astype(np.uint16)
            sums[j] = int(img.sum())
        h["c0"] = c0.astype(np.int32)
        h["tof"] = tof[keep]
        h["timebin"] = tb[keep]
        h["frame_index"] = np.array([frames[i][0] for i in keep])
        h["n_trigs"] = np.array([float(hdrs[i].get("N_TRIGS", "nan")) for i in keep])
        h["n_counts_header"] = np.array([float(hdrs[i].get("N_COUNTS", "nan")) for i in keep])
        h["n_counts_sum"] = sums
        h["window_tof"] = windows
        h["c0_frames"] = len(pre)
        h["c0_n_trigs"] = np.array([float(hdrs[i].get("N_TRIGS", "nan")) for i in pre]) if len(pre) else np.zeros(0)
        for k in ("run", "kind", "scan", "angle_deg", "acq_index", "folder", "parent"):
            h.attrs[k] = r[k]
        h.attrs["acquisition_tag"], h.attrs["n_acquisitions"] = tag, n_acq
        h.attrs["shutter_window"] = int(w)
        h.attrs["tof_lo"], h.attrs["tof_hi"] = a.tof_lo, a.tof_hi
        h.attrs["us_per_angstrom"], h.attrs["offset_us"] = US_PER_A, OFFSET_US
        h.attrs["n_frame_files"] = len(frames)
        h.attrs["nexus"] = json.dumps(nexus_meta(a.root, r["run"]))
        h.attrs["source_script"] = os.path.abspath(__file__)
    # the autoreduced side files of this run (not its TIFFs), for checking the chip shift and the time axis
    for d in glob.glob(f"{a.root}/shared/steel_CTs_raw_data/*/*_Run_{r['run']}_*"):
        if os.path.isdir(d):
            od = os.path.join(a.out, "side_files", str(r["run"]))
            os.makedirs(od, exist_ok=True)
            with open(os.path.join(od, "source_folder.txt"), "w") as f:
                f.write(d + "\n")
            for f in os.listdir(d):
                if not f.endswith(".tif"):
                    shutil.copy2(os.path.join(d, f), od)
    os.replace(tmp, dst)                     # last: a run without its file is redone on the next start
    hdr_counts = np.array([float(hdrs[i].get("N_COUNTS", "nan")) for i in keep])
    bad = int(np.sum(sums != hdr_counts))
    return (f"done {name}: {len(keep)} frames kept, {len(pre)} summed into c0, window {w}, "
            f"header/sum count mismatches {bad}, {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.expanduser("~/fecube_spectral"))
    ap.add_argument("--lam", type=float, nargs=2, default=(3.85, 4.30), help="wavelength range to keep [angstrom]")
    ap.add_argument("--match", default="FeCube", help="keep only ct folders whose names contain this")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated run numbers (default: all)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    a.tof_lo = (a.lam[0] * US_PER_A - OFFSET_US) * 1e-6
    a.tof_hi = (a.lam[1] * US_PER_A - OFFSET_US) * 1e-6
    runs = find_runs(a.root, a.match)
    if a.only:
        want = {int(x) for x in a.only.split(",")}
        runs = [r for r in runs if r["run"] in want]
    print(f"wavelength {a.lam[0]}-{a.lam[1]} A -> frame time {a.tof_lo * 1e3:.3f}-{a.tof_hi * 1e3:.3f} ms")
    groups = {}
    for r in runs:
        groups.setdefault((r["kind"], r["scan"]), []).append(r)
    for (k, s), rs in sorted(groups.items()):
        print(f"  {k} {s}: {len(rs)} runs, {min(x['run'] for x in rs)}..{max(x['run'] for x in rs)}")
    if not runs:
        sys.exit("no runs found")
    if a.dry:
        r = runs[0]
        acqs = frames_of(r["dir"])
        print(f"first run's acquisitions: " + ", ".join(f"{k}: {len(v)} frames" for k, v in acqs.items()))
        frames = next(iter(acqs.values()))
        hdrs, tof, tb, windows, keep, pre, w = plan(frames, a.tof_lo, a.tof_hi)
        ny, nx = int(hdrs[0]["NAXIS2"]), int(hdrs[0]["NAXIS1"])
        print(f"first run {r['run']} ({r['folder']}): {len(frames)} frames, {ny}x{nx}, BITPIX {hdrs[0]['BITPIX']}")
        for i, (t0, t1) in enumerate(windows):
            lo, hi = [(t * 1e6 + OFFSET_US) / US_PER_A for t in (t0, t1)]
            print(f"  shutter window {i}: {t0 * 1e3:.3f}-{t1 * 1e3:.3f} ms = {lo:.3f}-{hi:.3f} A")
        print(f"  keeps {len(keep)} frames (window {w}), sums {len(pre)} earlier frames into c0")
        gb = len(keep) * ny * nx * 2 * len(runs) / 1e9
        print(f"estimate: {gb:.1f} GB uncompressed for {len(runs)} runs (gzip typically roughly halves it)")
        print("nexus keys:", list(nexus_meta(a.root, r["run"]).keys()))
        return
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    with open(os.path.join(a.out, "runs_index.json"), "w") as f:
        json.dump(runs, f, indent=1)
    t0 = time.time()
    with Pool(a.workers) as pool:
        failed = []
        for i, msg in enumerate(pool.imap_unordered(extract, [(r, a) for r in runs])):
            print(f"[{i + 1}/{len(runs)} {time.time() - t0:.0f} s] {msg}", flush=True)
            if msg.startswith("FAILED"):
                failed.append(msg)
    print(f"all done: {len(runs) - len(failed)} runs extracted or already present, {len(failed)} failed")
    for msg in failed:
        print("  " + msg)


if __name__ == "__main__":
    main()
