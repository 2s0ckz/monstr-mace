"""This module holds the solver: an outer Gauss-Newton loop around MACE with a VCD data agent and the hard mechanics
constraint as its own agent.

Unknowns x = (V, E, delta): density V (N cells, >= 0), strain E on the staggered grid (staggered.py: normal
components at the cells, shears on the edges; (6, n, n, n)) and the lattice offset delta, a scalar.  The data see the
strain at the cells plus delta on the normal components, cells(E) + delta I: the stress-free lattice parameter is
a_cal (1 + delta), with a_cal the setup's calibration.  The calibration holds the strain at zero, and then the data do
not fix a_cal (it trades off with the edges' shape and the smooth part of the cross-section: two calibration schemes
from one start end 1,400 ue apart), but the mechanics do: S forces zero mean stress, so a uniform strain can only be
delta.  The MAP problem is

    min  D(V, E, delta) + h_V(V) + h_E(E)    s.t.  V >= 0,  E in S
    D    the deviance of all kept rays, a function of each ray's (W, U) = (A V, sum_c w_c A (V (cells(E) + delta I)_c))
    h_V  Harel's q-GGMRF density prior (6-neighbour pairs);  h_E = lam_E ||E||^2 + smooth_E / 2 ||inc E||^2 over the
         incompatibility rows inside the material (StrainAgent)
    S    {E = 0 off the material, div(w C E) = 0 at every face}: virtual work, traction-free faces (constraint.Constraints)

Outer loop (Gauss-Newton): at x0 the deviance is replaced by its quadratic model in the rays' (W, U), with the gradient
g_p and the curvature F_p (the reduced likelihood's exact Hessian, each 2 x 2 block clipped to be positive
semidefinite, or FitB.ray_system's Fisher information), and with V E linearized (V E ~ E0 V + V0 E - V0 E0):
Q(x) = sum_p g_p . dy_p + dy_p F_p dy_p / 2, dy = B (x - x0), B linear.  Inner loop: MACE on
Q + h_V + iota_{V>=0} + h_E + iota_S, with four agents, each agent's input xi:

    data       F_D(xi) = argmin_{V,E} Q(V, E) + mu_DV/2 ||V - xi_V||^2_{Lambda_V} + mu_DE/2 Lambda_E ||E - xi_E||^2
                                                                     (V and E; delta with no prox: the data's; VCD)
    density    F_V(xi) = argmin_V h_V(V) + iota_{V>=0} + mu_V/2 ||V - xi||^2_{Lambda_V}  (V; red-black ICD, MM)
    strain     F_E(xi) = argmin_E h_E(E) + mu_E/2 Lambda_E ||E - xi||^2                  (E; exact, preconditioned CG)
    constraint F_C(xi) = P_S(xi)                                                         (E; dual CG)

Density and strain each have their own agents, weights mu (sum 1 over each one's agents) and metric (Lambda_V diagonal
per cell; Lambda_E a scalar, so that the constraint agent's prox is the Euclidean projection).  At consensus
equilibrium F_i(xi_i) = x with the weighted mean of the inputs equal to x, x is a stationary point of the subproblem.
The outer step x0 -> x0 + alpha (x_hat - x0) takes x_hat = (density agent's V, constraint agent's E, the model's
minimizing delta at those), which is feasible, with a line search on the true objective.  With loop_globals, the
named global parameters (edge heights, smooth part) are then refit at the rays held and the reduced likelihood
rebuilt (globals_step).  At an outer fixed point (x_hat = x0) the stationarity conditions of the subproblem are those
of the MAP problem (Q's gradient at x0 is D's gradient).
"""
import math
import time

import numpy as np
import torch

from mbirtorch.qggmrf import b_tilde_by_definition
from mbirtorch.hsnt.strain.model import INFO_FLOOR
from mbirtorch.hsnt.strain.tomo import QGGMRF_P, QGGMRF_Q, QGGMRF_T

from .problem import ray_entries
from .staggered import NORM_W, _apply_symbol, _inverse, _symbol, inc, inc_rows, inc_T, to_centres, to_centres_T
from .stencil import Stencil

INNER_TOL = 3e-3           # the inner loop ends once the agents' spread is below this (relative to the outer step)
INNER_MAX = 400            # MACE iterations per outer step, at most
GLOBALS_STOP_SE = 1.0      # with loop_globals, the run also waits for the globals' step to move < 1 standard error
GLOBALS_DAMPING = 1e-3     # the globals' Levenberg damping, relative to their information's diagonal (FitB.global_step's):
                           # their information is ill-conditioned (~5e7 after scaling)
LOOP_GLOBALS_STEPS = 10    # loop_globals: Newton steps in the globals per outer step, at most
LOOP_GLOBALS_TOL_SE = 0.1  # loop_globals: they end once a step moves the globals by less than this (RMS, standard errors)


def _now():
    torch.cuda.synchronize()
    return time.time()


def dot(a, b):
    return float((a.double() * b.double()).sum())


def cells(E):
    """The staggered strain (6, n, n, n) at the cell centres, (n, n, n, 6): each shear the mean of its four edges."""
    return to_centres(E).permute(1, 2, 3, 0).contiguous()


# ---------------------------------------------------------------------------------------------------------- data agent
_TRI6 = [(i, j) for i in range(6) for j in range(i, 6)]                       # packed symmetric 6 x 6: 21 entries
IDX6 = torch.zeros(6, 6, dtype=torch.long)
for _q, (_i, _j) in enumerate(_TRI6):
    IDX6[_i, _j] = IDX6[_j, _i] = _q


class ProjectorOps:
    """The data agent's operators, matrix-free, on a FusedProjector (problem.fast_operators):
      fwd(X):  A X, X (N, 7) on every voxel -> (P, 7)
      back(Y): A^T Y, Y (P, 7) -> (N, 7)
      block_sums(chan, q): sum_p a_pj^2 chan(p) for all voxels, (n, n, n, q): the projector's entries regenerated
                   piece by piece (problem.ray_entries: its own sample points, a few thousand rays at a time) and
                   accumulated, nothing stored.
    The passes have 7 channels (W, then the six strain components, which enter only through the view weights w).
    Each scan projects only W and the strain components whose weights are not exactly 0 for all its views (4 of 7:
    a view's beam is perpendicular to its scan's rotation axis)."""

    def __init__(self, proj, chunk_points=1e6):
        inner = proj.inner
        self.proj, self.n, self.P, self.chunk_points = proj, proj.n, proj.V, chunk_points
        self.kw = dict(chans={S: torch.tensor([0] + [1 + c for c in range(6) if np.any(inner.geo[S]["w"][:, c] != 0)],
                                              device=inner.dev) for S in inner.order})

    def fwd(self, X):
        n = self.n
        return self.proj.fwd_b(X.view(n, n, n, 7), **self.kw)

    def back(self, Y):
        return self.proj.back_b(Y, **self.kw).reshape(self.n ** 3, 7)

    def block_sums(self, chan, q):
        T = torch.zeros(self.n ** 3, q, device=self.proj.inner.dev)
        for r, v, a in ray_entries(self.proj, chunk_points=self.chunk_points):
            T.index_add_(0, v, (a * a)[:, None] * chan(r))
        return T.view(self.n, self.n, self.n, q)


class DataAgentVCD:
    """The prox of the linearized deviance Q in (V at the cells, E staggered), solved by block-Jacobi preconditioned
    conjugate directions over all unknowns: a Newton direction from the block preconditioner, then an exact search in
    the plane of that direction and the previous step.  The data see the strain at the cells (to_centres).  The
    preconditioner is each cell's 4 x 4 block in (V, eps_xx, eps_yy, eps_zz), inverted with the prox and damping
    diagonals, and a diagonal for the shears on the edges (the cells' shear curvature, carried to the edges).  Kept
    per ray: s_p = g_p + F_p (y_p(x) - y0_p), the gradient of Q in (W, U) at the agent's current x.  Both ray <-> cell
    passes take 7 channels: B^T s = [Y_0 + E0_j . Y_1:7, V0_j Y_1:7] with Y = A^T [s_W, w s_U] (the strain part then
    carried to the edges by to_centres^T); B d = [Y_0, w_p . Y_1:7] with Y = A [d_V, E0 d_V + V0 d_E at the cells].
    The lattice offset delta adds d_delta b_p to U_p, with b_p = sum_c<3 w_pc (A V0)_p (one projection per
    linearization); its preconditioner is its own curvature b^T F_UU b, and it has no prox term (the data's alone)."""

    CHUNK = 1 << 18                                                           # cells per batched block operation

    def __init__(self, ops, w_ray, n, sweeps=2):
        self.ops, self.w, self.n, self.N, self.sweeps = ops, w_ray, n, n ** 3, sweeps
        self.seconds, self.mom = 0.0, None

    def Bx(self, dV, dE, dd=0.0):
        N = self.N
        dEc = to_centres(dE).reshape(6, N).T
        Y = self.ops.fwd(torch.cat([dV.reshape(N, 1), self.Ec0 * dV.reshape(N, 1) + self.V0f[:, None] * dEc], 1).contiguous())
        y = torch.stack([Y[:, 0], (self.w * Y[:, 1:]).sum(1)], 1)
        if dd:
            y[:, 1].add_(self.bd, alpha=float(dd))
        return y

    def BT(self, s):
        n = self.n
        Y = self.ops.back(torch.cat([s[:, :1], self.w * s[:, 1:]], 1))
        gV = (Y[:, 0] + (self.Ec0 * Y[:, 1:]).sum(1)).reshape(n, n, n)
        return gV, to_centres_T((self.V0f[:, None] * Y[:, 1:]).T.reshape(6, n, n, n).contiguous())

    def _Fy(self, dy):
        F = self.F3
        return torch.stack([F[:, 0] * dy[:, 0] + F[:, 1] * dy[:, 1], F[:, 1] * dy[:, 0] + F[:, 2] * dy[:, 1]], 1)

    def relinearize(self, V0, E0, d0, g, F, blocks=True):
        """The model at x0 = (V0, E0, d0): the rays' gradient g (P, 2) and curvature F (P, 2, 2)."""
        t0 = _now()
        N = self.N
        self.V0, self.E0, self.V0f, self.d0, self.Xd = V0, E0, V0.reshape(-1), float(d0), float(d0)
        self.Ec0 = to_centres(E0).reshape(6, -1).T.contiguous()
        self.Ec0[:, :3] += self.d0                                              # the strain the data see at x0
        self.XV, self.XE = V0.clone(), E0.clone()
        self.F3 = torch.stack([F[:, 0, 0], F[:, 0, 1], F[:, 1, 1]], 1).float()
        self.s = g.float()
        z = torch.zeros(N, 1, device=V0.device)
        Y = self.ops.fwd(torch.cat([z, self.V0f[:, None].expand(N, 3), z.expand(N, 3)], 1).contiguous())
        self.bd = (self.w[:, :3] * Y[:, 1:4]).sum(1)                           # d U_p / d delta
        del Y
        self.Hd = dot(self.F3[:, 2] * self.bd, self.bd)
        self.mom = None
        if blocks or not hasattr(self, "H4"):
            self._blocks()
        self.seconds += _now() - t0

    def _blocks(self):
        """Each cell's 7 x 7 data curvature H_j = sum_p B_pj^T F_p B_pj in (V, E at the cell) at x0: with
        kappa_pj = w_p . E0_j, H_VV = T0 + 2 E0 . T1 + E0^T T2 E0, H_VE = V0 (T1 + T2 E0), H_EE = V0^2 T2, where
        T = sum_p a_pj^2 c_p of the ray channels c = (F_WW, F_WU w, F_UU w w^T) (1 + 6 + 21), from the projector's
        entries.  Kept as the 4 x 4 (V, normal strains) block and the diagonal."""
        w, F3, n, N = self.w, self.F3, self.n, self.N
        i6 = torch.tensor([i for i, _ in _TRI6], device=w.device)
        j6 = torch.tensor([j for _, j in _TRI6], device=w.device)
        chan = lambda r: torch.cat([F3[r, :1], F3[r, 1:2] * w[r], F3[r, 2:3] * w[r][:, i6] * w[r][:, j6]], 1)
        T = self.ops.block_sums(chan, 28).reshape(N, 28)
        idx6 = IDX6.to(T.device)
        self.H4 = torch.empty(N, 4, 4, device=T.device)
        diag = torch.empty(N, 7, device=T.device)
        for c in range(0, N, self.CHUNK):
            sl = slice(c, c + self.CHUNK)
            t0, t1, t2 = T[sl, 0], T[sl, 1:7], T[sl, 7:][:, idx6]
            e0, v0 = self.Ec0[sl], self.V0f[sl]
            t2e = torch.einsum('mab,mb->ma', t2, e0)
            H = torch.empty(len(t0), 7, 7, device=T.device)
            H[:, 0, 0] = t0 + 2 * (e0 * t1).sum(1) + (e0 * t2e).sum(1)
            H[:, 0, 1:] = v0[:, None] * (t1 + t2e); H[:, 1:, 0] = H[:, 0, 1:]
            H[:, 1:, 1:] = (v0 * v0)[:, None, None] * t2
            self.H4[sl] = H[:, :4, :4]
            diag[sl] = torch.diagonal(H, dim1=1, dim2=2)
        del T
        self.HdV = diag[:, 0].reshape(n, n, n)
        HdE = diag[:, 1:].T.reshape(6, n, n, n).contiguous()
        self.HdE = torch.cat([HdE[:3], 0.25 * to_centres_T(HdE)[3:]], 0)       # an edge: 1/16 of its four cells' sum
        self.data_diag = (self.HdV, HdE.permute(1, 2, 3, 0))                   # (for the metric: at the cells)

    def set_prox(self, lamV, lamE, damp=0.0):
        t0 = _now()
        self.lamV, self.lamE, self.damp = lamV, float(lamE), float(damp)
        dg = torch.stack([lamV.reshape(-1) + damp * self.HdV.reshape(-1)]
                         + [lamE + damp * self.HdE[c].reshape(-1) for c in range(3)], 1)
        self.inv4 = torch.empty_like(self.H4)
        for c in range(0, self.N, self.CHUNK):
            sl = slice(c, c + self.CHUNK)
            self.inv4[sl] = torch.linalg.inv(self.H4[sl] + torch.diag_embed(dg[sl]))
        self.invS = 1.0 / (self.HdE[3:] * (1 + damp) + lamE)
        self.wV, self.wE, self.wd = lamV + damp * self.HdV, lamE + damp * self.HdE, damp * self.Hd
        self.mom = None
        self.seconds += _now() - t0

    def _precond(self, rV, rE):
        n = self.n
        z4 = -torch.einsum('nab,nb->na', self.inv4, torch.cat([rV.reshape(-1, 1), rE[:3].reshape(3, -1).T], 1))
        zE = torch.empty_like(rE)
        zE[:3] = z4[:, 1:].T.reshape(3, n, n, n)
        zE[3:] = -rE[3:] * self.invS
        return z4[:, 0].reshape(n, n, n), zE

    def _quad(self, u, q):
        """The agent's curvature form between two directions (V, E, delta, dy)."""
        return ((u[3] * self._Fy(q[3])).sum() + (self.wV * u[0] * q[0]).sum() + (self.wE * u[1] * q[1]).sum()
                + self.wd * u[2] * q[2])

    def __call__(self, vV, vE):
        """`sweeps` updates from the agent's current point, prox centre (vV, vE); returns the current point (V, E),
        the agent's own state.  For a fixed quadratic the plane search is preconditioned conjugate gradients (the line
        search alone is preconditioned steepest descent, slow on the smooth components a tomographic problem leaves to
        the last)."""
        t0 = _now()
        self.mom = None
        for _ in range(self.sweeps):
            pgV = self.lamV * (self.XV - vV) + self.damp * self.HdV * (self.XV - self.V0)
            pgE = self.lamE * (self.XE - vE) + self.damp * self.HdE * (self.XE - self.E0)
            pgd = self.wd * (self.Xd - self.d0)
            gV, gE = self.BT(self.s)
            dV, dE = self._precond(gV + pgV, gE + pgE)
            dd = -(dot(self.s[:, 1], self.bd) + pgd) / (self.Hd + self.wd)
            d = (dV, dE, dd, self.Bx(dV, dE, dd))

            def slope(u):
                return (self.s * u[3]).sum() + (pgV * u[0]).sum() + (pgE * u[1]).sum() + pgd * u[2]
            g1, h11 = slope(d), self._quad(d, d)
            a, b = (-g1 / h11.clamp_min(1e-30)).clamp(0.0, 2.0), None
            if self.mom is not None:
                p = self.mom
                g2, h12, h22 = slope(p), self._quad(d, p), self._quad(p, p)
                det = h11 * h22 - h12 * h12
                if float(det) > 1e-12 * float(h11 * h22):
                    a, b = (-g1 * h22 + g2 * h12) / det, (-g2 * h11 + g1 * h12) / det
            p = self.mom or (None,) * 4
            sV, sE, sd, sy = (a * x if b is None else a * x + b * y for x, y in zip(d, p))
            sd = float(sd)
            self.XV.add_(sV); self.XE.add_(sE); self.Xd += sd; self.s.add_(self._Fy(sy))
            self.mom = (sV, sE, sd, sy)
        self.seconds += _now() - t0
        return self.current()

    def at_x0(self):
        """Q's gradient at x0 in the rays' (W, U), (P, 2)."""
        return self.s - self._Fy(self.Bx(self.XV - self.V0, self.XE - self.E0, self.Xd - self.d0))

    def best_offset(self, V, E):
        """The lattice offset that minimizes the model Q at (V, E) (Q is quadratic in it)."""
        dyV = self.Bx(V - self.V0, E - self.E0)
        rd = dot((self.at_x0() + self._Fy(dyV))[:, 1], self.bd)
        return self.d0 - rd / self.Hd

    def current(self):
        return self.XV, self.XE


# ------------------------------------------------------------------------------------------------------- prior agents
class DensityAgent:
    """prox of Harel's q-GGMRF density prior (voxel_scale x sum over 6-neighbour pairs of rho(V_j - V_k), scale sigma)
    plus V >= 0: red-black coordinate descent on the symmetric-bound (MM) surrogate, whose weights rho'(d) / d =
    2 b_tilde are Harel's dens_lap weights. A colour's voxels share no pair, so each half-sweep is exact coordinate
    descent on the surrogate; the prox objective decreases monotonically."""

    def __init__(self, n, sigma, voxel_scale=1.0, iters=2, dev="cuda"):
        self.n, self.sigma, self.vs, self.iters = n, float(sigma), float(voxel_scale), iters
        g = torch.arange(n, device=dev)
        par = (g[:, None, None] + g[None, :, None] + g[None, None, :]) % 2
        self.colors = [par == 0, par == 1]
        self.V = None
        self.seconds = 0.0

    def weights(self, V):
        return [self.vs * 2 * b_tilde_by_definition(V.diff(dim=d), self.sigma, QGGMRF_P, QGGMRF_Q, QGGMRF_T) for d in range(3)]

    def __call__(self, v, lam):
        t0 = _now()
        V = v.clone() if self.V is None else self.V
        for _ in range(self.iters):
            for col in self.colors:
                wts = self.weights(V)
                num, den = lam * v, lam + torch.zeros_like(v)
                for d in range(3):
                    k = self.n
                    wd = wts[d]
                    num.narrow(d, 0, k - 1).add_(wd * V.narrow(d, 1, k - 1)); den.narrow(d, 0, k - 1).add_(wd)
                    num.narrow(d, 1, k - 1).add_(wd * V.narrow(d, 0, k - 1)); den.narrow(d, 1, k - 1).add_(wd)
                V = torch.where(col, (num / den).clamp_min(0), V)
        self.V = V
        self.seconds += _now() - t0
        return V                                                                # (the agent's state; not modified later)


class StrainAgent:
    """The prox of h_E = lam_E ||E||^2 + s/2 sum NORM_W (rows inc E)^2 (rows: staggered.inc_rows of the material's
    strain unknowns): (c I + s inc^T W inc) E = lam v with c = 2 lam_E + lam, solved by conjugate gradients
    preconditioned with the periodic symbol of the whole grid's operator (all rows), warm-started, to a relative
    residual RTOL."""

    RTOL, MAXITER = 1e-5, 200
    CG_CHECK = 4                                                               # (as Constraints.CG_CHECK)

    def __init__(self, con, s, lam_E):
        self.s, self.lam_E, self.dev = float(s), float(lam_E), con.dev
        n = con.n
        W = torch.tensor(NORM_W, device=self.dev)[:, None, None, None]
        self.inc, self.inc_T = Stencil.of(inc, 6, 6, self.dev), Stencil.of(inc_T, 6, 6, self.dev)   # one Triton kernel each
        self.rw = W.expand(6, n, n, n).contiguous()                           # all rows: the whole grid's symbol
        self.S = _symbol(self.smooth_hess, 6, n, self.dev)
        self.rw = inc_rows(con.M) * W                                        # the rows (0 or 1) times NORM_W
        x = torch.randn(6, n, n, n, device=self.dev)                          # the largest curvature, by power steps
        for _ in range(30):
            x = self.smooth_hess(x); x /= x.norm()
        self.top = float((x * self.smooth_hess(x)).sum())
        self.last, self._Ainv, self._c = None, None, None
        self.seconds, self.iters = 0.0, []

    def smooth_hess(self, E):
        y = self.inc(E)
        y.mul_(self.rw)
        out = self.inc_T(y)
        del y
        return out.mul_(self.s)

    def value(self, E):
        y = self.inc(E)                                                        # rows are 0 or 1: rows^2 W = rw
        return self.lam_E * float((E.double() ** 2).sum()) + 0.5 * self.s * float((y.double() ** 2 * self.rw).sum())

    def _A(self, x, c):
        return self.smooth_hess(x).add_(x, alpha=c)

    def _prec(self, r, c):
        if self._c != c:                                                       # c is fixed once the metric is
            self._Ainv, self._c, self.S = _inverse(self.S, 6, c), c, None      # in place: S becomes the inverse
        return _apply_symbol(self._Ainv, r)

    def __call__(self, v, lam):
        """The prox at v, in place in the previous call's output (the warm start; MACE uses an agent's output only
        within its own iteration)."""
        t0 = _now()
        c = 2 * self.lam_E + lam
        r = v * lam                                                            # the right-hand side, then the residual
        tol2 = self.RTOL ** 2 * float((r * r).sum())
        x = self.last if self.last is not None else self._prec(r, c)
        Ax = self._A(x, c)
        r.sub_(Ax)
        del Ax
        z = self._prec(r, c); p = z; rz = (r * z).sum(); k = 0
        while k < self.MAXITER and (k % self.CG_CHECK or float((r * r).sum()) > tol2):
            Ap = self._A(p, c); a = rz / (p * Ap).sum()                         # (scalars stay on the GPU)
            x.add_(a * p); r.sub_(a * Ap)
            del Ap
            z = self._prec(r, c); rz_new = (r * z).sum()
            p.mul_(rz_new / rz).add_(z); rz, k = rz_new, k + 1
        self.last = x
        self.iters.append(k)
        self.seconds += _now() - t0
        return x


class ConstraintAgent:
    """P_S, the Euclidean projection onto S (constraint.Constraints.project), started from the previous call's dual.
    MACE's input to this agent changes little from one iteration to the next, so the warm start leaves CG little to
    do; the stopping rule is relative to the input, so the accuracy is that of a cold start."""

    def __init__(self, con):
        self.con, self.z, self.seconds, self.iters = con, None, 0.0, []

    def __call__(self, v):
        t0 = _now()
        out, self.z, k = self.con.project(v, self.z)
        self.iters.append(k)
        self.seconds += _now() - t0
        return out


# --------------------------------------------------------------------------------------------------------- the solver
class AverageStop:
    """The stopping rule: one threshold, tau, in microstrain.

    From about its sixth outer step the iterate bounces across the solution: at 256^3 consecutive strain steps were
    nearly opposite (cosine -0.86 to -0.99), each ~20 ue, while the iterate came barely closer. The average of the last
    two iterates, x_bar_k = (x_k + x_k-1) / 2, cancels the bounce. The run stops when x_bar moved by less than tau in
    one outer step, |x_bar_k - x_bar_k-1| = |x_k - x_k-2| / 2 (strain RMS at the cells over the support and the
    six components), and
    returns x_bar. For an iteration converging at a steady rate r the remaining distance is at most that change times
    r / (1 - r); at 256^3, tau = 2 ue left x_bar ~5 ue from the converged strain (~1% of the field's 500 ue RMS).
    The hard constraint is linear and V >= 0 is convex, so x_bar is as feasible as the iterates. Two outer steps
    without progress (rejected) give a change of 0: the run stops. The iterates are kept on the host (three of them:
    ~4.8 GB of GPU memory at 512^3 otherwise)."""

    def __init__(self, mask, tau_ue=2.0):
        self.mask, self.tau, self.pts, self.change = mask.cpu(), tau_ue * 1e-6, [], None

    def __call__(self, V, E, d):
        """Called with the start and then after every outer step; True when x_bar's last change is below tau (the
        strain the data see, cells(E) + delta I)."""
        self.dev = V.device
        self.pts = (self.pts + [(V.cpu(), E.cpu(), float(d))])[-3:]
        if len(self.pts) < 3:
            return False
        dE = (cells(self.pts[2][1])[self.mask] - cells(self.pts[0][1])[self.mask]).double()
        dE[:, :3] += self.pts[2][2] - self.pts[0][2]
        self.change = 0.5 * float(dE.square().mean().sqrt())
        return self.change < self.tau

    def average(self):
        """x_bar: the mean of the last two iterates (the start alone before any step), on the iterates' device."""
        (V1, E1, d1), (V2, E2, d2) = self.pts[-2:] if len(self.pts) > 1 else self.pts * 2
        return (0.5 * (V1 + V2)).to(self.dev), (0.5 * (E1 + E2)).to(self.dev), 0.5 * (d1 + d2)


class MaceVCD:
    """Outer Gauss-Newton loop around blockwise MACE (see the module docstring).

    Args:
        objective: The objective (problem.make_objective): loss(V, E), and the rays' gradient and curvature through its
            reduced likelihood (objective.reduced) or its fit.
        con: The constraint set (constraint.Constraints).
        ops: The data agent's operators (ProjectorOps).
        mask: The cells with material (n, n, n), bool (con.M[0] > 0).
        inner (int): MACE iterations per linearization, at most (inner_tol normally ends them sooner).
        rho (float): The Mann step (0.5 is consensus ADMM).
        c_tau (tuple): (c_V, c_E), the metrics' scales (_set_metric).
        sweeps (int): The data agent's updates per call.
        dens_iters (int): The density agent's red-black sweeps per call.
        mu_V, mu_E (tuple): The block weights: mu_V = (data, density), mu_E = (data, strain, constraint).
        blocks_at (tuple): The linearizations at which the data agent's blocks are formed (kept in between).
        max_retries (int): Damped re-solves after a rejected step.
        inner_tol (float): The inner loop ends once the agents' spread (mace_step) is below this.
        loop_globals (sequence of int): With the reduced likelihood (objective.reduced), global parameters fitted after
            each outer step (globals_step): damped Newton on the exact deviance at the rays held, within their
            calibration bounds (M.free_bounds), with the spectral model's penalties; then the reduced model rebuilt.
            The contamination stays as calibrated. The run then also waits for their step to fall below
            GLOBALS_STOP_SE standard errors.
    """

    def __init__(self, objective, con, ops, mask, inner=INNER_MAX, rho=0.9, c_tau=(16.0, 3.0), sweeps=2,
                 dens_iters=2, mu_V=(0.5, 0.5), mu_E=(1 / 3, 1 / 3, 1 / 3), blocks_at=(1, 2, 4, 8, 16, 32, 64),
                 max_retries=2, inner_tol=INNER_TOL, loop_globals=None, log=print):
        self.o, self.con, self.mask, self.blocks_at, self.max_retries = objective, con, mask, blocks_at, max_retries
        self.inner_tol = inner_tol
        self.loop_globals = None if not loop_globals else list(loop_globals)
        if self.loop_globals:
            assert getattr(objective, "reduced", None) is not None, "loop_globals works on the reduced likelihood"
            lb, ub = objective.fit.M.free_bounds
            it = torch.as_tensor(self.loop_globals, device=lb.device)
            self.lg_idx, self.lg_lb, self.lg_ub = it, lb[it].double(), ub[it].double()
            objective.reduced.free = list(self.loop_globals)                   # (the reduced model's derivatives)
        n = objective.V.shape[0]
        self.n, self.N = n, n ** 3
        self.inner, self.rho, self.c_tau = inner, rho, c_tau
        dev = objective.V.device
        self.data = DataAgentVCD(ops, objective.w_ray, n, sweeps=sweeps)
        self.mu_V, self.mu_E = mu_V, mu_E
        self.dens = DensityAgent(n, float(objective.sigma_V[0]), objective.voxel_scale, iters=dens_iters, dev=dev)
        self.strain = StrainAgent(con, objective.smooth_E, objective.lam_E)
        self.cons = ConstraintAgent(con)
        self.log = log
        self.W = None
        self.LV = self.LE = None
        self.damp = 1e-3                                                        # the starting damping
        self.n_lin = 0
        self.history = []

    def globals_step(self, V, E, d):
        """loop_globals: the free globals fitted at the rays of (V, E, delta) held. Damped Newton (Levenberg-Marquardt
        on the Gauss-Newton information plus the penalties' Hessian) on the exact deviance (theta_system: two moments
        of the data, one pass) plus the spectral model's penalties; a global the data do not inform, or at a bound with
        its gradient pointing outward, held. Until a step moves them by less than LOOP_GLOBALS_TOL_SE standard errors
        (at most LOOP_GLOBALS_STEPS steps); then the reduced model rebuilt at them. Returns (the first step's size in
        standard errors, the steps taken)."""
        o, fit, red = self.o, self.o.fit, self.o.reduced
        o.V, o.E = V[..., None], self.seen(E, d)
        o.sync()
        mom = red.data_moments(fit.W[:, 0], fit.eps[:, 0])
        it, lb, ub = self.lg_idx, self.lg_lb, self.lg_ub
        n = len(it)
        g, lam, first, steps = fit.g.clone(), GLOBALS_DAMPING, None, 0
        for _ in range(LOOP_GLOBALS_STEPS):
            fit.g, fit._data_memo = g, None
            L, grad, F = red.theta_system(g, mom)
            gp, Hp = fit.penalty_system(self.loop_globals)
            r, H = grad + gp, F + Hp
            l0 = L + fit.penalties(g)
            x, dF = g[it].double(), torch.diagonal(F)
            live = (dF > INFO_FLOOR * dF.max()) & ~((x <= lb) & (r > 0)) & ~((x >= ub) & (r < 0))
            for _ in range(8):
                z = torch.zeros(n, dtype=torch.float64, device=g.device)
                z[live] = -torch.linalg.solve(H[live][:, live] + lam * torch.diag(dF[live]), r[live])
                gn = g.clone()
                gn[it] = torch.minimum(torch.maximum(x + z, lb), ub).to(g.dtype)
                if red.theta_loss(gn, mom) + fit.penalties(gn) < l0:
                    break
                lam *= 10
            else:
                break
            mv = gn[it].double() - x
            se = math.sqrt(max(float(mv @ (F @ mv)), 0.0) / n)
            g, lam, steps = gn, max(lam / 10, GLOBALS_DAMPING), steps + 1
            first = se if first is None else first
            if se < LOOP_GLOBALS_TOL_SE:
                break
        fit.g, fit._data_memo = g, None
        if steps:
            red.rebuild(g, log=self.log)
        return (first or 0.0), steps

    def prior_value(self, V, E):
        """h_V(V) + h_E(E)."""
        return float(self.o._dens_prior_value(V[..., None])) + self.strain.value(E)

    # -- the objective and its linearization
    @staticmethod
    def seen(E, d):
        """The strain the data see at the cells, (n, n, n, 1, 6): cells(E) + delta I."""
        Ec = cells(E)
        Ec[..., :3] += d
        return Ec[..., None, :]

    def loss(self, V, E, d):
        """The objective (with the spectral model's own penalties: the smoothness of the cross-section's smooth part,
        the contamination's L1) and the deviance."""
        dl = self.o.data_loss(V[..., None], self.seen(E, d))
        return dl + self.prior_value(V, E) + self.o.fit.penalties(), dl

    def linearize(self, V, E, d):
        """The rays' deviance gradient g (P, 2) and curvature F (P, 2, 2) in (W, U) at (V, E, delta): the reduced
        likelihood's (ReducedLikelihood.system), or the full model's Fisher information (FitB.ray_system)."""
        o, fit = self.o, self.o.fit
        o.V, o.E = V[..., None], self.seen(E, d)                                # (V, E) are never changed in place
        o.sync()
        if getattr(o, "reduced", None) is not None:
            g, F = o.reduced.system(fit.W[:, 0], fit.eps[:, 0])
            return g.float(), F.float()
        cache = fit._state(fit.g)
        P = fit.T.shape[0]
        g = torch.zeros(P, 2, device=V.device); F = torch.zeros(P, 2, 2, device=V.device)
        with torch.no_grad():
            for sl in fit.chunks():
                g[sl], F[sl] = fit.ray_system(sl, cache)
        return g, F

    def model_value(self, V, E, dl):
        """The subproblem's objective at (V, E, delta) (V >= 0, E in S assumed): Q + h_V + h_E, Q relative to x0."""
        d = self.data
        dy = d.Bx(V - d.V0, E - d.E0, dl - d.d0)
        q = dot(d.at_x0(), dy) + 0.5 * dot(dy, d._Fy(dy))
        return q + self.prior_value(V, E)

    def _set_metric(self):
        """The blocks' metrics. Lambda_V per voxel = c_V x the data's curvature in V (floored at a thousandth of its
        median over the support). Lambda_E (a scalar, so that the constraint agent's prox is the Euclidean projection)
        = c_E x the geometric mean of the data's median curvature in E over the support and the strain prior's largest
        curvature (the strain agent's top, by power iteration): the usual ADMM-penalty choice
        between the two terms' curvature scales, which moves with the grid as both do."""
        tvv, tee = self.data.data_diag
        m = self.mask
        med = float(tvv[m].median())
        self.LV = self.c_tau[0] * tvv.clamp_min(1e-3 * med)
        dE = float(tee[m].mean(1).median())
        self.LE = self.c_tau[1] * math.sqrt(dE * self.strain.top)
        self.log(f"metric: Lambda_V median {float(self.LV[m].median()):.3e}  Lambda_E {self.LE:.3e} "
                 f"(median data curvature in E {dE:.3e})")

    def relinearize(self, V, E, d):
        """The outer model at (V, E, delta): the data agent's quadratic, the blocks' metrics (set once, at the first
        call: the agents' offsets carry over between linearizations only in a fixed metric) and the agents' prox
        weights."""
        g, F = self.linearize(V, E, d)
        self.n_lin += 1
        self.data.relinearize(V, E, d, g, F, blocks=self.n_lin in self.blocks_at)
        del g, F
        if self.LV is None:
            self._set_metric()
        self.lam = dict(DV=self.mu_V[0] * self.LV, PV=self.mu_V[-1] * self.LV, DE=self.mu_E[0] * self.LE,
                        PE=self.mu_E[-2] * self.LE)
        if self.W is None:
            self.W = self._start_inputs(V, E)

    def _start_inputs(self, V, E):
        """Agent inputs at the point (V, E): data V and E, density V, strain E, constraint E."""
        return [V.clone(), E.clone(), V.clone(), E.clone(), E.clone()]

    V_INPUTS = (0, 2)                                                           # which inputs are V blocks

    def mace_step(self, V, E):
        """One MACE (Mann) iteration W <- (1 - rho) W + rho (2G - I)(2F - I) W, in place: with x_bar = sum_i mu_i X_i and
        w_bar = sum_i mu_i W_i per block, W_i <- W_i + 2 rho (2 x_bar - w_bar - X_i). The agents' outputs are their own
        states where they keep one (data, density), so the iteration holds the inputs W, the strain and constraint
        agents' outputs and two block-sized sums. Returns the agents' spread per block, relative to the size of the
        outer step x - (V, E)."""
        lam, r2 = self.lam, 2 * self.rho
        W = self.W
        xv, xe = self.data(W[0], W[1])
        XV = [xv, self.dens(W[2], lam["PV"])]
        XC = self.cons(W[4])
        XE = [xe, self.strain(W[3], lam["PE"]), XC]
        self.XC = XC
        WV, WE = [W[0], W[2]], [W[1], W[3], W[4]]
        xV = sum(m * x for m, x in zip(self.mu_V, XV))
        xE = sum(m * x for m, x in zip(self.mu_E, XE))
        nrm = lambda a, b: float(torch.linalg.vector_norm(a - b))
        sV = max(nrm(x, xV) for x in XV) / max(nrm(xV, V), 1e-30)
        sE = max(nrm(x, xE) for x in XE) / max(nrm(xE, E), 1e-30)
        tV = xV.mul_(2)
        for m, w_ in zip(self.mu_V, WV):
            tV.sub_(w_, alpha=m)                                                # 2 x_bar - w_bar, in x_bar's memory
        tE = xE.mul_(2)
        for m, w_ in zip(self.mu_E, WE):
            tE.sub_(w_, alpha=m)
        for W_, X_ in zip(WV, XV):
            W_.add_(tV, alpha=r2).sub_(X_, alpha=r2)
        for W_, X_ in zip(WE, XE):
            W_.add_(tE, alpha=r2).sub_(X_, alpha=r2)
        return sV, sE

    def _point(self, V, E, d, Vh, Eh, dh, a):
        """x + a (x_hat - x) with V clipped to [0, v_max]: x_hat is feasible, but a step longer than 1 can leave the
        bounds."""
        return (V + a * (Vh - V)).clamp_(0, self.o.v_max), E + a * (Eh - E), d + a * (dh - d)

    def line_search(self, V, E, d, Vh, Eh, dh, l0):
        """The line search on the true objective along x + alpha (x_hat - x) (_point): alpha 1 and 1/2, then the
        parabola's minimizer (clamped to [0.05, 2]); the best tried. Returns (alpha, loss, deviance); alpha 0 when none
        decreases."""
        tried = {a: self.loss(*self._point(V, E, d, Vh, Eh, dh, a)) for a in (1.0, 0.5)}
        l1, lh = tried[1.0][0], tried[0.5][0]
        c = 2.0 * (l1 - 2.0 * lh + l0); b = (l1 - l0) - c
        if c > 0:
            a_star = min(max(-b / (2.0 * c), 0.05), 2.0)
            if all(abs(a_star - a) > 1e-3 for a in tried):
                tried[a_star] = self.loss(*self._point(V, E, d, Vh, Eh, dh, a_star))
        alpha, (fl, dl) = min(tried.items(), key=lambda kv: kv[1][0])
        return (alpha, fl, dl) if fl < l0 else (0.0, l0, None)

    def _inner(self, V, E, tol):
        """MACE iterations until the agents' spread is below tol or the cap. Returns (iterations, sV, sE)."""
        for it in range(self.inner):
            sV, sE = self.mace_step(V, E)
            if max(sV, sE) < tol:
                return it + 1, sV, sE
        return self.inner, sV, sE

    def _backtrack(self, V, E, d, Vh, Eh, dh, l0):
        """Shorter steps along the same direction, each one objective evaluation: alpha 0.25, 0.1, 0.05."""
        for a in (0.25, 0.1, 0.05):
            fl, dl = self.loss(*self._point(V, E, d, Vh, Eh, dh, a))
            if fl < l0:
                return a, fl, dl
        return 0.0, l0, None

    def run(self, V, E, d=0.0, outer=60, time_limit=None, callback=None, tau_ue=2.0):
        """V (n, n, n), E (6, n, n, n) start (E feasible, staggered), d the lattice offset's start; tau_ue: AverageStop's
        threshold (microstrain). Returns x_bar = (V, E, delta), the mean of the last two iterates (AverageStop); the
        callback sees the iterates (V, E, delta), and self.result holds the objective at x_bar and at the last iterate.

        Each outer step: linearize, solve the subproblem by MACE (until the agents' spread is below inner_tol, at most
        `inner` iterations), line search on the true objective. If it finds no decrease:
          backtracking: alpha 0.25, 0.1, 0.05 along the same direction (one objective evaluation each);
          if the model's own predicted decrease is <= 0, the inner solve is at its precision floor: the step ends
          (no decrease; AverageStop ends the run after two such steps);
          reset: the agents' inputs W set back to the current point (the carried dual offsets dropped) and one re-solve
          at the same damping;
          then damped re-solves (damping x10), at most max_retries.
        The run stops by AverageStop (tau_ue) and, with loop_globals, once their step is below GLOBALS_STOP_SE
        standard errors (a move the data cannot tell from zero), or at `outer` outer steps or the time limit."""
        stop = AverageStop(self.mask, tau_ue)
        t_start, t_out = _now(), 0.0                                            # t_out: time spent in the callback
        f0, dv0 = self.loss(V, E, d)
        self.history.append(dict(outer=0, mace=0, seconds=round(_now() - t_start, 2), loss=f0, deviance=dv0,
                                 offset_ue=1e6 * d))
        self.log(self.history[-1])
        mace_its = 0
        stop(V, E, d)
        for k in range(outer):
            self.relinearize(V, E, d)
            l0, retries, reset_done, events = self.history[-1]["loss"], 0, False, []
            while True:
                self.data.set_prox(self.lam["DV"], self.lam["DE"], self.damp)
                its, sV, sE = self._inner(V, E, self.inner_tol)
                mace_its += its
                Vh, Eh = self.dens.V, self.XC                                   # feasible: V >= 0, E in S
                dh = self.data.best_offset(Vh, Eh)
                pred = self.model_value(V, E, d) - self.model_value(Vh, Eh, dh)  # the model's decrease
                alpha, fl, dl = self.line_search(V, E, d, Vh, Eh, dh, l0)
                if alpha == 0:
                    alpha, fl, dl = self._backtrack(V, E, d, Vh, Eh, dh, l0)
                    events.append("backtrack" if alpha > 0 else "backtrack failed")
                if alpha > 0:
                    Vn, En, dn = self._point(V, E, d, Vh, Eh, dh, alpha)
                    if alpha != 1.0 or not torch.equal(Vn, Vh):                 # keep the agents' offsets (duals)
                        for i, w in enumerate(self.W):
                            w.add_(Vn - Vh if i in self.V_INPUTS else En - Eh)
                    # the outer iterate's strain projected once more on its own (from a cold start): the constraint
                    # agent's last output is accurate only relative to its input, which carries the dual offset
                    En = self.con.project(En)[0]
                    fl, dl = self.loss(Vn, En, dn)
                    V, E, d = Vn, En, dn
                    self.damp = max(self.damp / 3, 1e-6)
                    break
                if pred <= 0:
                    events.append("non-descent")
                    break
                if not reset_done:
                    self.W = self._start_inputs(V, E)
                    reset_done = True
                    events.append("reset")
                    continue
                if retries >= self.max_retries:
                    events.append("retries exhausted")
                    break
                retries += 1
                self.damp *= 10
                events.append("damped")
            del Vh, Eh                                                          # (the agents' old outputs: free them)
            if alpha == 0:
                fl, dl = l0, self.history[-1]["deviance"]
            globals_se, lg_steps = None, None
            if self.loop_globals:
                globals_se, lg_steps = self.globals_step(V, E, d)
                fl, dl = self.loss(V, E, d)                                    # at the new globals (rebuilt model)
            realized = l0 - fl
            done = stop(V, E, d) and (globals_se is None or globals_se < GLOBALS_STOP_SE)
            rec = dict(outer=k + 1, mace=mace_its, seconds=round(_now() - t_start - t_out, 2), loss=fl, deviance=dl,
                       offset_ue=round(1e6 * d, 3), globals_se=globals_se,
                       predicted=pred, realized=realized, inner_tol=self.inner_tol, events=events, globals_steps=lg_steps,
                       xbar_change_ue=None if stop.change is None else round(1e6 * stop.change, 3),
                       alpha=alpha, damp=self.damp, spread=dict(V=sV, E=sE),
                       gpu_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                       agent_seconds=dict(data=round(self.data.seconds, 1), density=round(self.dens.seconds, 2),
                                          strain=round(self.strain.seconds, 2), constraint=round(self.cons.seconds, 1)),
                       proj_iters=float(np.mean(self.cons.iters[-max(mace_its - self.history[-1]["mace"], 1):])),
                       strain_iters=float(np.mean(self.strain.iters[-max(mace_its - self.history[-1]["mace"], 1):])))
            self.history.append(rec)
            self.log(rec)
            t1 = _now()
            if callback:
                callback(V, E, d)
            t_out += _now() - t1                                                # the caller's saving is not timed
            if done:
                self.log(f"stopped: x_bar moved {1e6 * stop.change:.2f} ue < tau {1e6 * stop.tau:g} ue"
                         + ("" if globals_se is None else f", globals' step {globals_se:.2f} < {GLOBALS_STOP_SE:g} SE"))
                break
            if time_limit and _now() - t_start - t_out > time_limit:
                break
        V, E, d = stop.average()
        fa, da = self.loss(V, E, d)
        self.result = dict(loss_xbar=fa, deviance_xbar=da, loss_last=self.history[-1]["loss"],
                           deviance_last=self.history[-1]["deviance"], offset=d)
        self.log(f"x_bar: objective {fa:.2f} (last iterate {self.history[-1]['loss']:.2f}), lattice offset "
                 f"{1e6 * d:.1f} ue")
        return V, E, d
