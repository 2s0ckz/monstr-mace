"""This module holds the solver: an outer Gauss-Newton loop around MACE with a VCD data agent and the hard mechanics
constraint as its own agent.

Unknowns x = (V, E): density V (N voxels, >= 0) and strain E (N x 6).  The MAP problem is

    min  D(V, E) + h_V(V) + h_E(E)    s.t.  V >= 0,  E in S
    D    the deviance of all kept rays, a function of each ray's (W, U) = (A V, sum_c w_c A (V E_c))
    h_V  Harel's q-GGMRF density prior (6-neighbour pairs);  h_E = lam_E ||E||^2 + smooth_E / 2 sum_d ||D2_d E||^2
    S    {E = 0 off the support, G E = 0} (equilibrium and traction-free faces; constraint.Constraints)

Outer loop (Gauss-Newton): at x0 the deviance is replaced by its quadratic model in the rays' (W, U), with the gradient
g_p and the Fisher information F_p from FitB.ray_system, and with V E linearized (V E ~ E0 V + V0 E - V0 E0):
Q(x) = sum_p g_p . dy_p + dy_p F_p dy_p / 2, dy = B (x - x0), B linear.  Inner loop: MACE on
Q + h_V + iota_{V>=0} + h_E + iota_S, with four agents:

    data       F_D(v) = argmin_x Q(x) + sum_b mu_Db/2 ||x_b - v_b||^2_{Lambda_b}           (V and E; VCD)
    density    F_V(v) = argmin_V h_V(V) + iota_{V>=0} + mu_V/2 ||V - v||^2_{Lambda_V}   (V; red-black ICD, MM)
    strain     F_E(v) = argmin_E h_E(E) + mu_E/2 Lambda_E ||E - v||^2                   (E; exact, separable eigenbasis)
    constraint F_C(v) = P_S(v)                                                          (E; dual CG)

Each block b (V or E) has its own agents, weights mu_ib (sum 1 over the block's agents) and metric Lambda_b (diagonal
per voxel for V; a scalar for E, so that the constraint agent's prox is the Euclidean projection).  At consensus
equilibrium F_i(v_i) = x with sum_i mu_ib v_ib = x_b, x is a stationary point of the subproblem.
The outer step x0 -> x0 + alpha (x_hat - x0) takes x_hat = (density agent's V, constraint agent's E), which is
feasible, with a line search on the true objective.  At an outer fixed point (x_hat = x0) the stationarity conditions
of the subproblem are those of the MAP problem (Q's gradient at x0 is D's gradient).
"""
import math
import time

import numpy as np
import torch

from mbirtorch.qggmrf import b_tilde_by_definition
from mbirtorch.hsnt.strain.tomo import QGGMRF_P, QGGMRF_Q, QGGMRF_T

from .problem import ray_entries


def _now():
    torch.cuda.synchronize()
    return time.time()


def dot(a, b):
    return float((a.double() * b.double()).sum())


# ---------------------------------------------------------------------------------------------------------- data agent
_TRI7 = [(i, j) for i in range(7) for j in range(i, 7)]                       # packed symmetric 7 x 7: 28 entries
_TRI6 = [(i, j) for i in range(6) for j in range(i, 6)]                       # packed symmetric 6 x 6: 21 entries


def _unpack_index(m, tri):
    idx = torch.zeros(m, m, dtype=torch.long)
    for q, (i, j) in enumerate(tri):
        idx[i, j] = idx[j, i] = q
    return idx


IDX7, IDX6 = _unpack_index(7, _TRI7), _unpack_index(6, _TRI6)
T7I, T7J = torch.tensor([i for i, _ in _TRI7]), torch.tensor([j for _, j in _TRI7])
DIAG7 = torch.tensor([q for q, (i, j) in enumerate(_TRI7) if i == j])        # packed positions of the diagonal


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
    """The prox of the linearized deviance Q in (V, E), solved by block-Jacobi preconditioned conjugate directions over
    all voxels: every voxel's 7 x 7 Newton direction (its column block's curvature plus the prox and damping diagonals),
    then an exact search in the plane of that direction and the previous step.  Kept per ray: s_p = g_p +
    F_p (y_p(x) - y0_p), the gradient of Q in (W, U) at the agent's current x.

    Storage per voxel: the current point (7 floats), the packed symmetric 7 x 7 block, inverted with the prox and damping
    weights (28 floats), its diagonal before inversion (7 floats, for the damping term). x0 = (V0, E0) is the solver's
    own tensors (not copied). Per ray: s (2) and the Fisher information (3); the view weights are the objective's.
    Both ray <-> voxel passes take 7 channels: B^T s = [Y_0 + E0_j . Y_1:7, V0_j Y_1:7] with Y = A^T [s_W, w s_U];
    B d = [Y_0, w_p . Y_1:7] with Y = A [d_V, E0 d_V + V0 d_E]."""

    CHUNK = 1 << 18                                                           # voxels per batched 7 x 7 operation

    def __init__(self, ops, w_ray, n, sweeps=2):
        self.ops, self.w, self.n, self.N, self.sweeps = ops, w_ray, n, n ** 3, sweeps
        self.mom = None
        self.seconds = 0.0

    def _flat(self, t):                                                       # (n, n, n[, c]) -> a view (N, c)
        return t.reshape(self.N, -1)

    def relinearize(self, V0, E0, g, F, blocks=True):
        """V0 (n, n, n), E0 (n, n, n, 6) (kept by reference), g (P, 2), F (P, 2, 2) at x0. The agent's current point
        becomes x0; set_prox then forms the inverted blocks. A float32 g is kept, not copied: it becomes the running
        ray gradient s and is updated in place. blocks=False keeps the previous linearization's blocks:
        they are only the preconditioner (each update's search is exact), so a nearby linearization's serve, and
        forming them costs about one more linearization."""
        t0 = _now()
        self.V0, self.E0 = V0, E0
        self.X = torch.cat([V0[..., None], E0], -1)                            # the current point (n, n, n, 7)
        self.mom = None                                                         # previous steps: a new quadratic
        self.F3 = torch.stack([F[:, 0, 0], F[:, 0, 1], F[:, 1, 1]], 1).float()
        self.s = g.float()
        if blocks or not hasattr(self, "H"):
            self._blocks()
        self.seconds += _now() - t0

    def _blocks(self):
        """The packed 7 x 7 blocks H_j = sum_p B_pj^T F_p B_pj in self.H (n, n, n, 28): with kappa_pj = w_p . E0_j,
        H_VV = T0 + 2 E0 . T1 + E0^T T2 E0, H_VE = V0 (T1 + T2 E0), H_EE = V0^2 T2, where T = sum_p a_pj^2 c_p of the ray
        channels c = (F_WW, F_WU w, F_UU w w^T) (1 + 6 + 21), formed for the rays of each piece."""
        w, F3 = self.w, self.F3
        i6, j6 = torch.tensor([i for i, _ in _TRI6], device=w.device), torch.tensor([j for _, j in _TRI6], device=w.device)
        chan = lambda r: torch.cat([F3[r, :1], F3[r, 1:2] * w[r], F3[r, 2:3] * w[r][:, i6] * w[r][:, j6]], 1)
        T = self.ops.block_sums(chan, 28)
        Tf, V0f, E0f = T.view(-1, 28), self.V0.reshape(-1), self.E0.reshape(-1, 6)
        dev = T.device
        idx6, t7i, t7j = IDX6.to(dev), T7I.to(dev), T7J.to(dev)
        for c in range(0, Tf.shape[0], self.CHUNK):
            sl = slice(c, c + self.CHUNK)
            t0, t1, t2 = Tf[sl, 0], Tf[sl, 1:7], Tf[sl, 7:][:, idx6]           # t2 (m, 6, 6)
            v0, e0 = V0f[sl], E0f[sl]
            t2e = torch.einsum('mab,mb->ma', t2, e0)
            H = torch.empty(len(t0), 7, 7, device=dev)
            H[:, 0, 0] = t0 + 2 * (e0 * t1).sum(1) + (e0 * t2e).sum(1)
            H[:, 0, 1:] = v0[:, None] * (t1 + t2e)
            H[:, 1:, 0] = H[:, 0, 1:]
            H[:, 1:, 1:] = (v0 * v0)[:, None, None] * t2
            Tf[sl] = H[:, t7i, t7j]
        self.H = T
        self.Hd = T[..., DIAG7.to(dev)]                                        # (n, n, n, 7)
        self.data_diag = (self.Hd[..., 0], self.Hd[..., 1:])                   # for the metric
        self.inverted = False

    def _diag(self, sl, lamV, lamE, damp):
        dg = damp * self.Hd.reshape(-1, 7)[sl]
        dg[:, 0] += lamV.reshape(-1)[sl]
        dg[:, 1:] += lamE
        return dg

    def set_prox(self, lamV, lamE, damp=0.0):
        """The prox weights (lamV (n, n, n), lamE scalar) and the Levenberg-Marquardt damping damp: the quadratic gets
        damp/2 sum_j (x_j - x0_j)^T diag(H_j) (x_j - x0_j), which vanishes at x = x0 and so does not move an outer fixed
        point. The blocks are kept inverted with these diagonals added; a new call first undoes the previous diagonals
        (inverting back), so the blocks themselves are formed only when relinearize asks for them."""
        t0 = _now()
        Hf, dev = self.H.view(-1, 28), self.H.device
        idx7, t7i, t7j = IDX7.to(dev), T7I.to(dev), T7J.to(dev)
        for c in range(0, Hf.shape[0], self.CHUNK):
            sl = slice(c, c + self.CHUNK)
            H = Hf[sl][:, idx7]
            if self.inverted:
                H = torch.linalg.inv(H) - torch.diag_embed(self._diag(sl, *self._prox))
            Hf[sl] = torch.linalg.inv(H + torch.diag_embed(self._diag(sl, lamV, lamE, damp)))[:, t7i, t7j]
        self.lamV, self.lamE, self.damp = lamV, float(lamE), float(damp)
        self._prox = (lamV, float(lamE), float(damp))
        self.inverted = True
        self.mom = None
        self.seconds += _now() - t0

    def _Fy(self, dy):
        F = self.F3
        return torch.stack([F[:, 0] * dy[:, 0] + F[:, 1] * dy[:, 1], F[:, 1] * dy[:, 0] + F[:, 2] * dy[:, 1]], 1)

    def _Bx_flat(self, dV, dE):
        """dy = B (dV, dE) (P, 2) for dV (N,), dE (N, 6)."""
        V0, E0 = self._flat(self.V0)[:, 0], self._flat(self.E0)
        Y = self.ops.fwd(torch.cat([dV[:, None], E0 * dV[:, None] + V0[:, None] * dE], 1))
        return torch.stack([Y[:, 0], (self.w * Y[:, 1:]).sum(1)], 1)

    def Bx(self, dV, dE):
        """dy = B (dV, dE) for whole volumes dV (n, n, n), dE (n, n, n, 6)."""
        return self._Bx_flat(self._flat(dV)[:, 0], self._flat(dE))

    def _BTs(self):
        """B^T s on every voxel (N, 7)."""
        V0, E0 = self._flat(self.V0)[:, 0], self._flat(self.E0)
        Y = self.ops.back(torch.cat([self.s[:, :1], self.w * self.s[:, 1:]], 1))
        return torch.cat([(Y[:, 0] + (E0 * Y[:, 1:]).sum(1))[:, None], V0[:, None] * Y[:, 1:]], 1)

    def _solve(self, r):
        """-H_j^-1 r_j for every voxel (r (N, 7)), from the packed inverses."""
        Hf = self.H.view(-1, 28)
        idx7 = IDX7.to(r.device)
        out = torch.empty_like(r)
        for c in range(0, r.shape[0], self.CHUNK):
            sl = slice(c, c + self.CHUNK)
            out[sl] = -torch.einsum('nab,nb->na', Hf[sl][:, idx7], r[sl])
        return out

    def __call__(self, vV, vE):
        """`sweeps` updates from the agent's current point, prox centre (vV, vE); returns the current point as views
        (V (n, n, n), E (n, n, n, 6)) of the agent's own state.
        Each update searches the plane of its Newton direction d and the previous step p (whose projection dy_p is
        kept), minimizing the quadratic exactly there: for a fixed quadratic this is preconditioned conjugate gradients
        (the line search alone is preconditioned steepest descent, slow on the smooth components a tomographic problem
        leaves to the last)."""
        t0 = _now()
        self.mom = None                                                         # each call: a new prox centre
        for _ in range(self.sweeps):
            x = self._flat(self.X)
            x0 = torch.cat([self._flat(self.V0), self._flat(self.E0)], 1)
            v = torch.cat([self._flat(vV), self._flat(vE)], 1)
            lV = self._flat(self.lamV)
            Dd = self.damp * self._flat(self.Hd)
            pg = torch.cat([lV * (x[:, :1] - v[:, :1]), self.lamE * (x[:, 1:] - v[:, 1:])], 1) + Dd * (x - x0)
            d = self._solve(self._BTs() + pg)                                   # (N, 7) Newton directions
            dy = self._Bx_flat(d[:, 0], d[:, 1:])
            diagw = torch.cat([lV, torch.full_like(lV, self.lamE).expand(-1, 6)], 1) + Dd

            def quad(u, du, q, dq):                                             # u^T H q from projections and diagonals
                return (du * self._Fy(dq)).sum() + (diagw * u * q).sum()
            g1 = (self.s * dy).sum() + (pg * d).sum()
            h11 = quad(d, dy, d, dy)
            a, b = (-g1 / h11.clamp_min(1e-30)).clamp(0.0, 2.0), 0.0
            if self.mom is not None:
                p, dyp = self.mom
                g2 = (self.s * dyp).sum() + (pg * p).sum()
                h12, h22 = quad(d, dy, p, dyp), quad(p, dyp, p, dyp)
                det = h11 * h22 - h12 * h12
                if float(det) > 1e-12 * float(h11 * h22):
                    a, b = (-g1 * h22 + g2 * h12) / det, (-g2 * h11 + g1 * h12) / det
            plane = self.mom is not None and torch.is_tensor(b)
            step = a * d + b * p if plane else a * d
            dstep = a * dy + b * dyp if plane else a * dy
            self.X.view(-1, 7).add_(step)
            self.s.add_(self._Fy(dstep))
            self.mom = (step, dstep)
            del x, x0, v, lV, Dd, pg, d, dy, diagw                              # before the next sweep's: not both alive
        self.seconds += _now() - t0
        return self.X[..., 0], self.X[..., 1:]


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
    """prox of h_E = lam_E ||E||^2 + smooth_E / 2 sum_d ||W_d D2_d E||^2 (D2_d: second differences along axis d; W_d
    keeps the rows whose three voxels are all in the support, objective.strain_rows): A E = lam v with
    A = (2 lam_E + lam) I + smooth_E sum_d D2_d^T W_d D2_d, the same for each strain component.

    A differs from the whole grid's operator A0 (all rows kept: K1 (+) K1 (+) K1, K1 = D2^T D2) only by the rows that
    cross the support's surface, so A0, solved exactly in K1's eigenbasis, preconditions conjugate gradients on A
    well. Each component is solved on its own (one component's CG vectors alive), started from the previous call's
    output, to a relative residual RTOL."""

    RTOL, MAXITER = 1e-5, 100

    def __init__(self, n, lam_E, smooth_E, rows, dev="cuda"):
        D2 = np.zeros((n - 2, n))
        for i in range(n - 2):
            D2[i, i:i + 3] = (1.0, -2.0, 1.0)
        ev, Q = np.linalg.eigh(D2.T @ D2)
        self.Q = torch.as_tensor(Q, device=dev, dtype=torch.float32)
        e = torch.as_tensor(ev, device=dev, dtype=torch.float32)
        self.ksum = e[:, None, None] + e[None, :, None] + e[None, None, :]
        self.lam_E, self.smooth_E, self.rows = float(lam_E), float(smooth_E), rows
        self.last = None
        self.seconds, self.iters = 0.0, []

    def _A0inv(self, r, lam):                                                  # the whole grid's operator, exactly
        Q = self.Q
        x = torch.einsum('ai,ajk->ijk', Q, r)                                  # Q^T along each axis
        x = torch.einsum('bj,ibk->ijk', Q, x)
        x = torch.einsum('ck,ijc->ijk', Q, x)
        x /= 2 * self.lam_E + self.smooth_E * self.ksum + lam
        x = torch.einsum('ia,ajk->ijk', Q, x)                                  # Q along each axis
        x = torch.einsum('jb,ibk->ijk', Q, x)
        return torch.einsum('kc,ijc->ijk', Q, x)

    def _A(self, x, lam):
        out = (2 * self.lam_E + lam) * x
        for d, w in enumerate(self.rows):
            df = x.diff(dim=d, n=2).mul_(w)
            m = df.shape[d]
            out.narrow(d, 0, m).add_(df, alpha=self.smooth_E)
            out.narrow(d, 1, m).add_(df, alpha=-2 * self.smooth_E)
            out.narrow(d, 2, m).add_(df, alpha=self.smooth_E)
        return out

    def __call__(self, v, lam):
        t0 = _now()
        out = torch.empty_like(v)
        for c in range(v.shape[-1]):
            b = lam * v[..., c]
            x = self.last[..., c].clone() if self.last is not None else self._A0inv(b, lam)
            r = b - self._A(x, lam)
            tol2 = self.RTOL ** 2 * float((b * b).sum())
            z = self._A0inv(r, lam); p = z.clone(); rz = float((r * z).sum()); k = 0
            while k < self.MAXITER and float((r * r).sum()) > tol2:
                Ap = self._A(p, lam)
                a = rz / float((p * Ap).sum())
                x.add_(p, alpha=a); r.sub_(Ap, alpha=a)
                z = self._A0inv(r, lam); rz_new = float((r * z).sum())
                p.mul_(rz_new / rz).add_(z); rz, k = rz_new, k + 1
            out[..., c] = x
            self.iters.append(k)
        self.last = out
        self.seconds += _now() - t0
        return out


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


# ------------------------------------------------------------------------------------------------------------ the solver
class AverageStop:
    """The stopping rule: one threshold, tau, in microstrain.

    From about its sixth outer step the iterate bounces across the solution: at 256^3 consecutive strain steps were
    nearly opposite (cosine -0.86 to -0.99), each ~20 ue, while the iterate came barely closer. The average of the last
    two iterates, x_bar_k = (x_k + x_k-1) / 2, cancels the bounce. The run stops when x_bar moved by less than tau in
    one outer step, |x_bar_k - x_bar_k-1| = |x_k - x_k-2| / 2 (strain RMS over the support and the six components), and
    returns x_bar. For an iteration converging at a steady rate r the remaining distance is at most that change times
    r / (1 - r); at 256^3, tau = 2 ue left x_bar ~5 ue from the converged strain (~1% of the field's 500 ue RMS).
    The hard constraint is linear and V >= 0 is convex, so x_bar is as feasible as the iterates. Two outer steps
    without progress (rejected) give a change of 0: the run stops. The iterates are kept on the host (three of them:
    ~4.8 GB of GPU memory at 512^3 otherwise)."""

    def __init__(self, mask, tau_ue=2.0):
        self.mask, self.tau, self.pts, self.change = mask.cpu(), tau_ue * 1e-6, [], None

    def __call__(self, V, E):
        """Called with the start and then after every outer step; True when x_bar's last change is below tau."""
        self.dev = V.device
        self.pts = (self.pts + [(V.cpu(), E.cpu())])[-3:]
        if len(self.pts) < 3:
            return False
        d = (self.pts[2][1][self.mask] - self.pts[0][1][self.mask]).double()
        self.change = 0.5 * float(d.square().mean().sqrt())
        return self.change < self.tau

    def average(self):
        """x_bar: the mean of the last two iterates (the start alone before any step), on the iterates' device."""
        (V1, E1), (V2, E2) = self.pts[-2:] if len(self.pts) > 1 else self.pts * 2
        return (0.5 * (V1 + V2)).to(self.dev), (0.5 * (E1 + E2)).to(self.dev)


class MaceVCD:
    """Outer Gauss-Newton loop around blockwise MACE (see the module docstring).

    Args:
        objective: The objective (problem.make_objective): loss(V, E), and the rays' gradient and Fisher information
            through its fit.
        con: The constraint set (constraint.Constraints).
        ops: The data agent's operators (ProjectorOps).
        mask: The support (n, n, n), bool.
        inner (int): MACE iterations per linearization, at most (the inexact-Newton tolerance, _inner_tol, normally
            ends them sooner).
        rho (float): The Mann step (0.5 is consensus ADMM).
        c_tau (tuple): (c_V, c_E), the metrics' scales (_set_metric).
        sweeps (int): The data agent's updates per call.
        dens_iters (int): The density agent's red-black sweeps per call.
        mu_V, mu_E (tuple): The block weights: mu_V = (data, density), mu_E = (data, strain, constraint).
        blocks_at (tuple): The linearizations at which the data agent's 7 x 7 blocks are formed (kept in between).
        max_retries (int): Damped re-solves after a rejected step.
    """

    def __init__(self, objective, con, ops, mask, inner=50, rho=0.9, c_tau=(16.0, 3.0), sweeps=2, dens_iters=2,
                 mu_V=(0.5, 0.5), mu_E=(1 / 3, 1 / 3, 1 / 3), blocks_at=(1, 2, 4, 8, 16, 32, 64), max_retries=2,
                 log=print):
        self.o, self.con, self.mask, self.blocks_at, self.max_retries = objective, con, mask, blocks_at, max_retries
        n = objective.V.shape[0]
        self.n, self.N = n, n ** 3
        self.inner, self.rho, self.c_tau = inner, rho, c_tau
        dev = objective.V.device
        self.data = DataAgentVCD(ops, objective.w_ray, n, sweeps=sweeps)
        self.mu_V, self.mu_E = mu_V, mu_E
        self.dens = DensityAgent(n, float(objective.sigma_V[0]), objective.voxel_scale, iters=dens_iters, dev=dev)
        self.strain = StrainAgent(n, objective.lam_E, objective.smooth_E, objective.strain_rows, dev)
        self.cons = ConstraintAgent(con)
        self.log = log
        self.W = None
        self.LV = self.LE = None
        self.damp = 1e-3                                                        # the starting damping
        self.n_lin = 0
        self.history = []

    # -- the objective and its linearization
    def loss(self, V, E):
        d = self.o.data_loss(V[..., None], E[..., None, :])
        return d + self.o.prior(V[..., None], E[..., None, :]), d

    def linearize(self, V, E):
        """The rays' deviance gradient g (P, 2) and Fisher information F (P, 2, 2) in (W, U) at (V, E)
        (FitB.ray_system)."""
        o, fit = self.o, self.o.fit
        o.V, o.E = V[..., None], E[..., None, :]                                # views: (V, E) are never changed in place
        o.sync()
        cache = fit._state(fit.g)
        P = fit.T.shape[0]
        g = torch.zeros(P, 2, device=V.device); F = torch.zeros(P, 2, 2, device=V.device)
        with torch.no_grad():
            for sl in fit.chunks():
                g[sl], F[sl] = fit.ray_system(sl, cache)
        return g, F

    def model_value(self, V, E):
        """The subproblem's objective at (V, E) (V >= 0, E in S assumed): Q + h_V + h_E, Q relative to x0."""
        d = self.data
        dy = d.Bx(V - d.V0, E - d.E0)
        g = d.s - d._Fy(d.Bx(d.X[..., 0] - d.V0, d.X[..., 1:] - d.E0))         # the gradient at x0
        return dot(g, dy) + 0.5 * dot(dy, d._Fy(dy)) + self.o.prior(V[..., None], E[..., None, :])

    def _set_metric(self):
        """The blocks' metrics. Lambda_V per voxel = c_V x the data's curvature in V (floored at a thousandth of its
        median over the support). Lambda_E (a scalar, so that the constraint agent's prox is the Euclidean projection)
        = c_E x the geometric mean of the data's median curvature in E over the support and the strain prior's largest
        curvature (smooth_E x 48, the top of the second-difference operator's spectrum): the usual ADMM-penalty choice
        between the two terms' curvature scales, which moves with the grid as both do."""
        tvv, tee = self.data.data_diag
        m = self.mask
        med = float(tvv[m].median())
        self.LV = self.c_tau[0] * tvv.clamp_min(1e-3 * med)
        dE = float(tee[m].mean(1).median())
        self.LE = self.c_tau[1] * math.sqrt(dE * 48 * self.o.smooth_E)
        self.log(f"metric: Lambda_V median {float(self.LV[m].median()):.3e}  Lambda_E {self.LE:.3e} "
                 f"(median data curvature in E {dE:.3e})")

    def relinearize(self, V, E):
        """The outer model at (V, E): the data agent's quadratic, the blocks' metrics (set once, at the first call: the
        agents' offsets carry over between linearizations only in a fixed metric) and the agents' prox weights."""
        g, F = self.linearize(V, E)
        self.n_lin += 1
        self.data.relinearize(V, E, g, F, blocks=self.n_lin in self.blocks_at)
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

    def _point(self, V, E, Vh, Eh, a):
        """x + a (x_hat - x) with V clipped to [0, v_max]: x_hat is feasible, but a step longer than 1 can take V below
        0."""
        return (V + a * (Vh - V)).clamp_(0, self.o.v_max), E + a * (Eh - E)

    def line_search(self, V, E, Vh, Eh, l0):
        """The line search on the true objective along x + alpha (x_hat - x) (_point): alpha 1 and 1/2, then the
        parabola's minimizer (clamped to [0.05, 2]); the best tried. Returns (alpha, loss, deviance); alpha 0 when none
        decreases."""
        tried = {a: self.loss(*self._point(V, E, Vh, Eh, a)) for a in (1.0, 0.5)}
        l1, lh = tried[1.0][0], tried[0.5][0]
        c = 2.0 * (l1 - 2.0 * lh + l0); b = (l1 - l0) - c
        if c > 0:
            a_star = min(max(-b / (2.0 * c), 0.05), 2.0)
            if all(abs(a_star - a) > 1e-3 for a in tried):
                tried[a_star] = self.loss(*self._point(V, E, Vh, Eh, a_star))
        alpha, (fl, dl) = min(tried.items(), key=lambda kv: kv[1][0])
        return (alpha, fl, dl) if fl < l0 else (0.0, l0, None)

    def _inner(self, V, E, tol):
        """MACE iterations until the agents' spread is below tol or the cap. Returns (iterations, sV, sE)."""
        for it in range(self.inner):
            sV, sE = self.mace_step(V, E)
            if max(sV, sE) < tol:
                return it + 1, sV, sE
        return self.inner, sV, sE

    def _inner_tol(self):
        """The inner loop's tolerance on the agents' spread (inexact Newton): 0.1 x min(1, (pred_prev /
        pred_first)^(1/4)), floored at 1e-3. The model's predicted decrease is ~ g^T H^-1 g / 2, so the factor is
        (|g| / |g_first|)^(1/2) in the Hessian's metric: the first steps are solved to a spread of 0.1, and the inner
        solve tightens as the steps shrink (0.01 once the predicted decrease is 1e-4 of the first)."""
        if not self._preds:
            return 0.1
        return max(0.1 * min(1.0, (max(self._preds[-1], 0.0) / self._preds[0]) ** 0.25), 1e-3)

    def _backtrack(self, V, E, Vh, Eh, l0):
        """Shorter steps along the same direction, each one objective evaluation: alpha 0.25, 0.1, 0.05."""
        for a in (0.25, 0.1, 0.05):
            fl, dl = self.loss(*self._point(V, E, Vh, Eh, a))
            if fl < l0:
                return a, fl, dl
        return 0.0, l0, None

    def run(self, V, E, outer=60, time_limit=None, callback=None, tau_ue=2.0):
        """V (n, n, n), E (n, n, n, 6) start (E feasible); tau_ue: AverageStop's threshold (microstrain).
        Returns x_bar = (V, E), the mean of the last two iterates (AverageStop); the callback sees the iterates, and
        self.result holds the objective at x_bar and at the last iterate.

        Each outer step: linearize, solve the subproblem by MACE (inner tolerance _inner_tol, cap `inner`), line search
        on the true objective. If it finds no decrease:
          backtracking: alpha 0.25, 0.1, 0.05 along the same direction (one objective evaluation each);
          if the model's own predicted decrease is <= 0, the inner solve is at its precision floor: the step ends
          (no decrease; AverageStop ends the run after two such steps);
          reset: the agents' inputs W set back to the current point (the carried dual offsets dropped) and one re-solve
          at the same damping;
          then damped re-solves (damping x10), at most max_retries.
        The run stops by AverageStop (tau_ue), or at `outer` outer steps or the time limit."""
        stop = AverageStop(self.mask, tau_ue)
        t_start, t_out = _now(), 0.0                                            # t_out: time spent in the callback
        f0, d0 = self.loss(V, E)
        self.history.append(dict(outer=0, mace=0, seconds=0.0, loss=f0, deviance=d0))
        self.log(self.history[-1])
        mace_its, self._preds = 0, []
        stop(V, E)
        for k in range(outer):
            self.relinearize(V, E)
            l0, retries, reset_done, events = self.history[-1]["loss"], 0, False, []
            while True:
                self.data.set_prox(self.lam["DV"], self.lam["DE"], self.damp)
                tol = self._inner_tol()
                its, sV, sE = self._inner(V, E, tol)
                mace_its += its
                Vh, Eh = self.dens.V, self.XC                                   # feasible: V >= 0, E in S
                pred = self.model_value(V, E) - self.model_value(Vh, Eh)       # the model's decrease
                alpha, fl, dl = self.line_search(V, E, Vh, Eh, l0)
                if alpha == 0:
                    alpha, fl, dl = self._backtrack(V, E, Vh, Eh, l0)
                    events.append("backtrack" if alpha > 0 else "backtrack failed")
                if alpha > 0:
                    Vn, En = self._point(V, E, Vh, Eh, alpha)
                    if alpha != 1.0 or not torch.equal(Vn, Vh):                 # keep the agents' offsets (duals)
                        for i, w in enumerate(self.W):
                            w.add_(Vn - Vh if i in self.V_INPUTS else En - Eh)
                    # the outer iterate's strain projected once more on its own (from a cold start): the constraint
                    # agent's last output is accurate only relative to its input, which carries the dual offset
                    En = self.con.project(En)[0]
                    fl, dl = self.loss(Vn, En)
                    V, E = Vn, En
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
            realized = l0 - fl
            if pred > 0:
                self._preds.append(pred)
            done = stop(V, E)
            rec = dict(outer=k + 1, mace=mace_its, seconds=round(_now() - t_start - t_out, 2), loss=fl, deviance=dl,
                       predicted=pred, realized=realized, inner_tol=tol, events=events,
                       xbar_change_ue=None if stop.change is None else round(1e6 * stop.change, 3),
                       alpha=alpha, damp=self.damp, spread=dict(V=sV, E=sE),
                       gpu_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                       agent_seconds=dict(data=round(self.data.seconds, 1), density=round(self.dens.seconds, 2),
                                          strain=round(self.strain.seconds, 2), constraint=round(self.cons.seconds, 1)),
                       proj_iters=float(np.mean(self.cons.iters[-max(mace_its - self.history[-1]["mace"], 1):])),
                       strain_iters=float(np.mean(self.strain.iters[-6 * max(mace_its - self.history[-1]["mace"], 1):])))
            self.history.append(rec)
            self.log(rec)
            t1 = _now()
            if callback:
                callback(V, E)
            t_out += _now() - t1                                                # the caller's saving is not timed
            if done:
                self.log(f"stopped: x_bar moved {1e6 * stop.change:.2f} ue < tau {1e6 * stop.tau:g} ue")
                break
            if time_limit and _now() - t_start - t_out > time_limit:
                break
        V, E = stop.average()
        fa, da = self.loss(V, E)
        self.result = dict(loss_xbar=fa, deviance_xbar=da, loss_last=self.history[-1]["loss"],
                           deviance_last=self.history[-1]["deviance"])
        self.log(f"x_bar: objective {fa:.2f} (last iterate {self.history[-1]['loss']:.2f})")
        return V, E
