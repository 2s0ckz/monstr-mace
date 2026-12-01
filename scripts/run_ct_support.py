"""Reconstruct the FeCube's attenuation CT by MBIR and save its support, which the strain fit uses.

  python run_ct_support.py --bin 2 --out <folder>     # the support for fits at binning 2 and coarser
  python run_ct_support.py --bin 1 --out <folder>     # the support for the 512^3 fit (one H100)

The output folder holds ct.json and ct_density.npz (V, mask, bin).  The GPU memory is capped at GPU_CAP_GB
(environment variable; default 3 GB).
"""
import argparse

from monstr_mace.ct_support import reconstruct
from monstr_mace.utils import cap_gpu_memory


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=int, default=2, help="detector binning (512 / bin is the grid)")
    ap.add_argument("--iters", type=int, default=20, help="MACE iterations")
    ap.add_argument("--sharpness", type=float, default=1.0, help="mbirtorch's sharpness")
    ap.add_argument("--air_margin", type=int, default=12, help="air rays: farther than the cube's half-diagonal plus "
                    "this many pixels (binning --bin) from the rotation axis")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cap_gpu_memory()
    reconstruct(a.bin, a.out, iters=a.iters, sharpness=a.sharpness, air_margin=a.air_margin)


if __name__ == "__main__":
    main()
