"""This module holds the hard mechanics constraint on the strain and its Euclidean projection.

The strain lives on the staggered grid (staggered.py).  Each cell has a stiffness weight w in [0, 1], its fraction
of material from the CT (problem.ct_fill: the CT's support, and its attenuation near the surface); an edge's weight is the mean of its four cells'.  The constraint set is
  S = {E : E = 0 where the weight is 0,  G E = div(w C E) = 0 at every face}
(isotropic stiffness C, Poisson ratio NU).  This is the discrete principle of virtual work:
<G E, u> = -<w C E, symgrad u> for every face displacement u, so G E = 0 says that the stress does no work in any
virtual displacement.  No difference of the stress is taken across the surface: a face on the surface reads w C E
against that face's displacement, which is the weak form's boundary term, sigma . n = 0.  So the faces are
traction-free without normals or rows of their own, and the mean stress of a feasible field is zero (u = x e_a gives
sum w sigma_ab = 0).  Nothing is assembled: G and G^T are differences on the grid, and the projection solves for the
dual by preconditioned conjugate gradients on the GPU.
"""
import torch

from .staggered import AX, COMP, D, D_T, _apply_symbol, _inverse, _symbol, edge_weights, offsets

NU = 0.29                                  # Poisson ratio of iron
FILL_MIN = 0.2                             # cells less filled than this hold no material (slivers barely constrained)


class Constraints:
    """The constraint set S of the stiffness weights w (n, n, n) (cells below FILL_MIN set to 0) and its projection.

    P_S(v) = M (e - G^T z), e = M v, with (G G^T) z = G e solved by conjugate gradients, preconditioned by the inverse
    of the periodic symbol of G G^T at w = 1 (exact away from the surface; regularized by 1e-2 of its mean diagonal, as
    MONSTR's) restricted to the active faces.  The stopping rule is relative to G e, floored at 1e-6 ||G|| ||e||
    (MONSTR's), so a projection of a feasible field stops at once."""

    def __init__(self, w, dev, rtol=1e-6, maxiter=2000):
        w = torch.as_tensor(w, device=dev, dtype=torch.float32)
        self.w = torch.where(w > FILL_MIN, w, torch.zeros_like(w))
        self.wl = edge_weights(self.w)
        self.M = (self.wl > 0).float()                       # (6, n, n, n): the strain unknowns in the material
        self.lam, self.mu = NU / ((1 + NU) * (1 - 2 * NU)), 1 / (2 * (1 + NU))
        self.rtol, self.maxiter, self.dev, self.n = rtol, maxiter, dev, self.w.shape[0]
        self.F = self._active()
        ones = torch.ones(6, self.n, self.n, self.n, device=dev)
        H = _symbol(lambda f: self.G(self.GT(f, ones), ones), 3, self.n, dev)
        self.gain = float(H.abs().amax()) ** 0.25                              # ~ ||G||
        self.Hinv = _inverse(H, 1e-2 * float(torch.diagonal(H, dim1=-2, dim2=-1).real.mean()))

    def _active(self):
        """(3, n, n, n): the faces whose equation touches some stiffness (elsewhere G^T is zero; the dual stays 0)."""
        F = torch.zeros((3,) + self.w.shape, dtype=torch.bool, device=self.dev)
        for a in range(3):
            for b in range(3):
                c = COMP[(a, b)]
                m, ax = self.wl[c] > 0, AX[b]
                F[a] |= m | (torch.roll(m, 1, ax) if ax in offsets(c) else torch.roll(m, -1, ax))
        return F.float()

    def _C(self, E):
        """C E (isotropic, Poisson ratio NU, unit shear modulus x 2 (1 + NU)); C is symmetric in this storage."""
        s = 2 * self.mu * E
        s[:3] += self.lam * (E[0] + E[1] + E[2])
        return s

    def G(self, E, wl=None):
        """The force at the faces (3, n, n, n): div(w C E)."""
        S = (self.wl if wl is None else wl) * self._C(E)
        f = torch.zeros((3,) + E.shape[1:], device=E.device, dtype=E.dtype)
        for a in range(3):
            for b in range(3):
                c = COMP[(a, b)]
                f[a] += D(S[c], b, offsets(c))[0]
        return f

    def GT(self, f, wl=None):
        T = torch.zeros((6,) + f.shape[1:], device=f.device, dtype=f.dtype)
        for a in range(3):
            for b in range(3):
                c = COMP[(a, b)]
                T[c] += D_T(f[a], b, offsets(c))
        return self._C((self.wl if wl is None else wl) * T)

    def prec(self, r):
        return _apply_symbol(self.Hinv, r) * self.F

    def project(self, v, z=None):
        """P_S(v) for v (6, n, n, n), warm-started from the dual z; returns (the projection, its dual, iterations)."""
        e = v * self.M
        b = self.G(e)
        A = lambda x: self.G(self.GT(x))
        z = torch.zeros_like(b) if z is None else z.clone()
        r = b - A(z) if bool(z.any()) else b.clone()
        tol2 = max(self.rtol ** 2 * float((b * b).sum()), (1e-6 * self.gain) ** 2 * float((e * e).sum()))
        s = self.prec(r); p = s.clone(); rs = float((r * s).sum()); k = 0
        while k < self.maxiter and float((r * r).sum()) > tol2:
            Ap = A(p); al = rs / float((p * Ap).sum())
            z.add_(p, alpha=al); r.sub_(Ap, alpha=al)
            s = self.prec(r); rs_new = float((r * s).sum())
            p.mul_(rs_new / rs).add_(s); rs, k = rs_new, k + 1
        return (e - self.GT(z)) * self.M, z, k
