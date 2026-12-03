"""This module gives mbirtorch's hsnt branch (harel55/mbirtorch) the behavior monstr-mace needs that the branch does not
have yet.  Each hook changes one mbirtorch function or method from outside, when monstr_mace is imported, and is skipped
when the installed mbirtorch already does the same, so that no change is ever applied twice:

  edge width       Hybrid2.edge_width_min (wavelength): every Bragg edge carries at least this Gaussian width.  Without
                   it an edge is one fine bin wide, so the model is kinked in the strain and its slope jumps from bin to
                   bin.  Both the unstrained spectra (Hybrid2.spectra without eps) and the rays' (Hybrid2._edge_spread).
  held thresholds  FitB.hold_thresholds: FitB.contamination_step keeps the L1 thresholds and the dispersion as last
                   estimated, so that its step is a descent step on a fixed objective (the solve's, MaceVCD).
  band Jacobians   FitB's Jacobians of the resolution band in the kernel's parameters, one forward-mode derivative per
                   parameter instead of all at once: with the full spectrum's 2,861 bins the band's FFTs for all
                   parameters at once do not fit in a GPU's memory.
  pickling         model._Keys (a fit's record of what a kept result depends on) holds weak references, which cannot be
                   pickled: a saved fit keeps an empty record, which matches nothing, so a loaded fit recomputes.
  geometry         tomo._geometry_key: a projector with its own geometry_key() (monstr-mace's) describes itself.
  GPU budget       _memory_estimate.device_budget_bytes also respects this process's GPU memory fraction
                   (utils.cap_gpu_memory), as the strain model's device_free_bytes already does.
"""
import copyreg
import functools
import inspect

import torch

from mbirtorch import _memory_estimate
from mbirtorch.hsnt.strain import model, tomo

INSTALLED = []                          # the hooks installed in this process (the rest: mbirtorch already has them)


def _has(obj, text):
    """True when obj's source code mentions text (the installed mbirtorch already has that change)."""
    try:
        return text in inspect.getsource(obj)
    except (OSError, TypeError):
        return False


# -- edge width
def _unstrained_spectra(M, g, w0):
    """Hybrid2.spectra(g) (no strain): mu (R, Kf), float64, each edge an edge_step of width w0 instead of a ramp across
    one fine bin."""
    x = M.lamf / M.lam_ref
    out = []
    for r, (m, sl) in enumerate(zip(M.mats, M.slices)):
        a = g[sl["a"]]; h = g[sl["h"][0]:sl["h"][1]]; t = g[sl["t"][0]:sl["t"][1]]
        xp = g[sl["x"][0]:sl["x"][1]]
        c = g[sl["c"][0]:sl["c"][1]]; s = g[sl["s"][0]:sl["s"][1]]
        e = 2.0 * a / torch.sqrt(m["ns"])
        nbs = M.nb_shape[r] if getattr(M, "nb_shape", None) is not None and M.nb_shape[r] is not None else 1.0
        smooth = c[0] * nbs + c[1] * x + M.B.double() @ s
        off0 = e[None, :] - (M.lamf[:, None] - 0.5 * M.hf)
        step = model.edge_step(off0, M.hf, torch.full_like(off0, w0))
        shape = 1 + t[None, :] * (M.lamf[:, None] - e[None, :]) / e[None, :]                  # (Kf, n_e)
        shape = shape * M.linked_shape(M.lamf[:, None], e[None, :], h[None, :], m["mult"][None, :], xp)
        out.append(x * x * ((step * shape) @ h) + smooth)
    return torch.stack(out, 0)


def _edge_width():
    H = model.Hybrid2
    if _has(H._edge_spread, "edge_width_min"):
        return False
    spectra0, spread0 = H.spectra, H._edge_spread

    @functools.wraps(spectra0)
    def spectra(self, g, eps=None, *args, **kwargs):
        w0 = getattr(self, "edge_width_min", 0.0)
        return spectra0(self, g, eps, *args, **kwargs) if eps is not None or not w0 else _unstrained_spectra(self, g, w0)

    @functools.wraps(spread0)
    def _edge_spread(self, r, ee, af, sd):
        width, skew = spread0(self, r, ee, af, sd)
        w0 = getattr(self, "edge_width_min", 0.0)
        if not w0:
            return width, skew
        if width is None:
            return torch.full_like(ee, w0), skew
        return torch.sqrt(width * width + w0 * w0), skew              # the edges' own width in quadrature

    H.spectra, H._edge_spread = spectra, _edge_spread
    return True


# -- held thresholds
def _held_thresholds():
    F = model.FitB
    if _has(F.contamination_step, "hold_thresholds"):
        return False
    step0 = F.contamination_step

    @functools.wraps(step0)
    def contamination_step(self):
        if not getattr(self, "hold_thresholds", False):
            return step0(self)
        lam1, dispersion = self.lam1, self.dispersion
        l1_threshold = model._l1_threshold
        model._l1_threshold = lambda *args, **kwargs: lam1.T          # the step's .T gives the held thresholds back
        try:
            return step0(self)
        finally:
            model._l1_threshold = l1_threshold
            self.dispersion = dispersion

    F.contamination_step = contamination_step
    return True


# -- band Jacobians
def _jacobian_by_slot(f, x):
    """The Jacobian of f at x (1-D), shape f(x).shape + (len(x),): one forward-mode derivative per slot of x, so that
    only one slot's intermediates are held at a time."""
    cols = []
    for q in range(x.shape[0]):
        e = torch.zeros_like(x)
        e[q] = 1
        cols.append(torch.func.jvp(f, (x,), (e,))[1])
    return torch.stack(cols, -1)


def _band_jacobians():
    F = model.FitB
    if hasattr(model, "_jac_by_slot"):
        return False
    jacfwd = torch.func.jacfwd

    def band_jacfwd(func, *args, **kwargs):           # FitB names the band's function band_of; everything else as is
        if args or kwargs or getattr(func, "__name__", "") != "band_of":
            return jacfwd(func, *args, **kwargs)
        return lambda x: _jacobian_by_slot(func, x)

    def by_slot(method):
        @functools.wraps(method)
        def wrapped(*args, **kwargs):
            outer = torch.func.jacfwd
            torch.func.jacfwd = band_jacfwd
            try:
                return method(*args, **kwargs)
            finally:
                torch.func.jacfwd = outer
        return wrapped

    for name in ("global_derivatives", "global_system", "band_grad", "_band_jacobian"):
        setattr(F, name, by_slot(getattr(F, name)))
    return True


# -- pickling
def _pickling():
    K = model._Keys
    if "__reduce__" in K.__dict__:
        return False
    copyreg.pickle(K, lambda keys: (K, ([],)))
    return True


# -- geometry
def _geometry():
    key0 = tomo._geometry_key
    probe = type("Probe", (), {"geometry_key": lambda self: "own"})()
    try:
        if key0(probe) == "own":
            return False
    except Exception:
        pass

    @functools.wraps(key0)
    def _geometry_key(proj):
        return proj.geometry_key() if hasattr(proj, "geometry_key") else key0(proj)

    tomo._geometry_key = _geometry_key
    return True


# -- GPU budget
def _gpu_budget():
    budget0 = _memory_estimate.device_budget_bytes
    if _has(budget0, "per_process_memory_fraction"):
        return False

    @functools.wraps(budget0)
    def device_budget_bytes(device):
        budget = budget0(device)
        device = torch.device(device)
        fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        if budget is None or device.type != "cuda" or fraction is None:
            return budget
        index = device.index if device.index is not None else torch.cuda.current_device()
        cap = fraction(index) * torch.cuda.get_device_properties(index).total_memory - torch.cuda.memory_allocated(device)
        return int(max(0, min(budget, cap)))

    _memory_estimate.device_budget_bytes = device_budget_bytes
    return True


HOOKS = {"edge width": _edge_width, "held thresholds": _held_thresholds, "band Jacobians": _band_jacobians,
         "pickling": _pickling, "geometry": _geometry, "GPU budget": _gpu_budget}


_done = False


def install():
    """This function installs the hooks the installed mbirtorch needs, once per process; INSTALLED lists them."""
    global _done
    if not _done:
        _done = True
        INSTALLED.extend(name for name, hook in HOOKS.items() if hook())
