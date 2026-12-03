"""Write the tabulated spectrum of alpha iron that the setup's spectral model uses (tomo.warmup's `tables`; Harel's
tabulated spectra): from NCrystal's standard library (Fe_sg229_Iron-alpha.ncmat, 293.15 K), in barn per atom,

  wl        the wavelength grid (A)
  nonbragg  the non-Bragg cross-section on it: everything but coherent elastic scattering (absorption, incoherent
            elastic, inelastic), which the model takes as a shape times a free scale, plus a free linear absorption
  ns        each Bragg family's h^2 + k^2 + l^2
  jumps     the coherent elastic cross-section's jump at each family's edge, lambda = 2 d: read off NCrystal's own
            Bragg cross-section just short of and just past the edge (families sharing a d-spacing, such as 330 and
            411, jump together), so no structure-factor formula is restated here

  python make_fe_table.py [--out monstr_mace/tables/fe_alpha.npz]
"""
import argparse
import os

import numpy as np

CFG = "stdlib::Fe_sg229_Iron-alpha.ncmat;temp=293.15K"
WL = (0.3, 12.0, 0.001)               # the grid (A): start, end, step
EDGE_REL = 1e-7                       # the relative offset either side of an edge at which the jump is read


def main():
    import NCrystal as NC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "monstr_mace", "tables", "fe_alpha.npz"))
    a = ap.parse_args()
    wl = np.arange(*WL)
    scatter, absorb = NC.createScatter(CFG), NC.createAbsorption(CFG)
    bragg = NC.createScatter(CFG + ";comp=coh_elas")
    nonbragg = scatter.xsect(wl=wl) + absorb.xsect(wl=wl) - bragg.xsect(wl=wl)
    info = NC.createInfo(CFG)
    fam = {}
    for h in info.hklObjects():
        ns = int(sum(int(v) ** 2 for v in h.hkl_label))
        fam.setdefault(ns, h.d)
    ns = np.array(sorted(fam))
    edges = np.array([2 * fam[k] for k in ns])
    jumps = bragg.xsect(wl=edges * (1 - EDGE_REL)) - bragg.xsect(wl=edges * (1 + EDGE_REL))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, wl=wl, nonbragg=nonbragg, ns=ns, jumps=jumps, a=info.structure_info["a"], cfg=CFG,
             ncrystal=NC.__version__)
    print(f"{a.out}: {len(ns)} families, a = {info.structure_info['a']} A (NCrystal {NC.__version__})")
    for k, e, j in list(zip(ns, edges, jumps))[:8]:
        print(f"  ns {k:3d}  edge {e:.4f} A  jump {j:.4f} b")


if __name__ == "__main__":
    main()
