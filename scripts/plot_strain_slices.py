"""Plot the density and the six strain components of a run_mace.py result on the three central planes.

  python plot_strain_slices.py <run folder> [--lim 1500]
"""
import argparse

from monstr_mace.plotting import plot_central_slices


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a run_mace.py output folder")
    ap.add_argument("--lim", type=float, default=1500, help="the strain colour scale's limit (microstrain)")
    a = ap.parse_args()
    print(plot_central_slices(a.run, a.lim))


if __name__ == "__main__":
    main()
