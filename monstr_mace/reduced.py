"""This module holds the reduced likelihood: each ray's negative log-likelihood depends on the data only through a few
numbers, and, with free global parameters, their gradient and information follow from tables and sums over the rays.

Ray p's model in bin k is a function of the ray's iron amount W and mean strain eps alone, m_k(W, eps) (FitB.mean: no
texture, no strain spread), so its negative log-likelihood is

    l_p(W, eps) = sum_k D_pk m_k(W, eps) - sum_k y_pk log m_k(W, eps) + c_p,      y = D T (the counts),

with D the ray's dose per bin (FitBRay.dose) and c_p = sum_k D_pk (T log T - T) (deviance_terms' constant). log m and m
are tabulated as tensor Chebyshev series in (W, eps) over boxes that hold every ray, log m = sum_ij A_ij(k) T_i(w) T_j(e)
and the same for m with B (w, e: W and eps mapped to [-1, 1]); the coefficient spectra A_ij and B_ij (K bins each) span
few dimensions, so an SVD keeps r_a and r_b of them, A_ij = sum_r a_ijr e_r and B_ij = sum_r b_ijr f_r. One pass over
the data then reduces every ray to t_p = e y_p and u_p = f D_p, and

    l_p(W, eps) = sum_ij G_pij T_i(w) T_j(e) + c_p,   G_pij = sum_r u_pr b_ijr - t_pr a_ijr,

a polynomial whose value and first and second derivatives cost O(n_W n_eps) per ray instead of the model's
O(K x band). The truncations (series degrees, SVD ranks) are measured when the tables are built (check()).

t and u are the largest per-ray arrays (48 GB at 512^3), and the solver reads them only a few times per outer step
(the linearization, the line search, the rebuild), never in its inner iterations: on a GPU they are kept in pinned
host memory, as the fit's data are, and read a chunk at a time.

The solver works in the rays' (W, U = W eps): `system` gives the gradient and a curvature in (W, U), the exact
Hessian (chain rule through eps = U / W) with each ray's 2 x 2 block clipped to be positive semidefinite.

Free globals (`free`: e.g. the edge heights and the smooth part; the resolution kernel and the contamination held)
change m's shape in ways the bases (built from m's variation in W and eps) do not span, so the per-ray numbers cannot
follow them: a 1% move of the heights and the smooth part already puts the reduced deviance 2.3M off. With the rays
held at (W_p, eps_p), the objective in the globals is instead exact through two moments of the data, one pass over it
(data_moments):

    sum_p l_p = sum over the grid's nodes of  R^D . m(g) - R^y . log m(g)  + sum_p c_p,
    R^D = sum_p phi(W_p, eps_p) D_p,  R^y = the same with y_p,

phi the series' basis carried to the nodes, m(g) the model on the grid at globals g: theta_system gives that objective,
its gradient (dm/dg on the grid from the model's spectra and their derivatives through the band) and its Gauss-Newton
information (R^D / m in place of the dose over the model), exactly, for any g. After the globals move, rebuild() makes
the bases and the per-ray numbers at the new values (one SVD per basis, through a QR, and one data pass).
"""
import math
import time

import torch

from mbirtorch.hsnt.strain.model import pinned_empty

EPS_W_MIN = 1e-8                       # tomo.EPS_W_MIN: rays with less projected density carry no strain
CHUNK = 8192                           # rays at a time (_G: CHUNK x n_W x n_eps float64 temporaries)
HOST = torch.cuda.is_available()       # t and u in pinned host memory (see the module's docstring)


def cheb(x, n, order=0):
    """Chebyshev polynomials T_0..T_{n-1} at x (P,) in [-1, 1], (P, n), and with order 1 or 2 their derivatives too."""
    T = [torch.ones_like(x), x]
    d1 = [torch.zeros_like(x), torch.ones_like(x)]
    d2 = [torch.zeros_like(x), torch.zeros_like(x)]
    for k in range(1, n - 1):
        T.append(2 * x * T[k] - T[k - 1])
        if order:
            d1.append(2 * T[k] + 2 * x * d1[k] - d1[k - 1])
        if order > 1:
            d2.append(4 * d1[k] + 2 * x * d2[k] - d2[k - 1])
    out = [torch.stack(T[:n], 1)]
    if order:
        out.append(torch.stack(d1[:n], 1))
    if order > 1:
        out.append(torch.stack(d2[:n], 1))
    return out if order else out[0]


def psd2(H):
    """Symmetric 2 x 2 blocks H (P, 2, 2) with their negative eigenvalues set to 0, in closed form: with eigenvalues
    l- <= l+, a block with l- < 0 < l+ becomes l+ (H - l- I) / (l+ - l-) (= l+ v+ v+^T), one with l+ <= 0 becomes 0.
    (A batched eigensolver refuses hundreds of thousands of blocks at once.)"""
    a, b, c = H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]
    m, r = (a + c) / 2, torch.sqrt(((a - c) / 2) ** 2 + b * b)
    lo, hi = m - r, m + r
    out = H.clone()
    mixed = (lo < 0) & (hi > 0)
    scale = torch.where(mixed, hi / (hi - lo).clamp_min(1e-300), torch.zeros_like(hi))
    shifted = H - lo[:, None, None] * torch.eye(2, dtype=H.dtype, device=H.device)
    out = torch.where(mixed[:, None, None], scale[:, None, None] * shifted, out)
    return torch.where((hi <= 0)[:, None, None], torch.zeros_like(H), out)


def cheb_nodes(n, lo, hi, dev):
    """The n Chebyshev points of the first kind on [lo, hi] (float64) and their [-1, 1] values."""
    x = torch.cos(math.pi * (torch.arange(n, dtype=torch.float64, device=dev) + 0.5) / n)
    return lo + (x + 1) * (hi - lo) / 2, x


def cheb_fit_matrix(x, n):
    """The matrix C (n, len(x)) that maps a function's values at the Chebyshev points x (len(x) = n) to its coefficients."""
    T = cheb(x, n)                                                             # (n points, n)
    C = (2.0 / len(x)) * T.T
    C[0] *= 0.5
    return C


class ReducedLikelihood:
    """The reduced likelihood (see the module's docstring).

    Args:
        fit (FitBRay): The fit (its g, contamination f, kappa and band are used as they are; f, kappa and the band are
            held).
        W_hi (float): The iron amount's box is [0, W_hi].
        eps_lo, eps_hi (float): The mean strain's box (the strain the data see, delta included).
        n_W, n_eps (int): The series' terms in W and eps.
        rank_tol (float): The SVD keeps the coefficient spectra down to this share of the largest singular value.
        free (sequence of int): The global indices theta_system treats as free (none of the resolution kernel's, kappa's
            or the lattice parameter's: delta is the solver's own).
    """

    def __init__(self, fit, W_hi, eps_lo, eps_hi, n_W=12, n_eps=64, rank_tol=1e-10, free=(), log=print):
        t0 = time.time()
        M = fit.M
        self.fit, self.dev, self.log = fit, fit.g.device, log
        self.W_box, self.e_box, self.n_W, self.n_e = (0.0, float(W_hi)), (float(eps_lo), float(eps_hi)), n_W, n_eps
        self.Wn, xw = cheb_nodes(n_W, 0.0, W_hi, self.dev)
        self.en, xe = cheb_nodes(n_eps, eps_lo, eps_hi, self.dev)
        self.Cw, self.Ce = cheb_fit_matrix(xw, n_W), cheb_fit_matrix(xe, n_eps)
        _, Rb, kap = fit._state(fit.g)
        self.RbT = (Rb.to_dense() if Rb.layout == torch.sparse_csr else Rb).double().T.contiguous()   # (Kf, K)
        self.kap = kap.double()[:, 0]                                          # (J,): one material
        self.f = fit.f.double()                                                # (J, K)
        self.s0 = 1 - self.f.sum(0)
        self.free = list(free)
        self.rank_tol = rank_tol
        self._bases(fit.g)
        self.t = self.u = self.c = None
        self.build_seconds = time.time() - t0
        log(f"reduced likelihood: {n_W} x {n_eps} terms, ranks {self.rank_a} (log m) and {self.rank_b} (m), "
            f"{self.build_seconds:.1f} s")

    # -- the tables
    def _coef(self, X):
        """Grid values X (n_W, n_eps, ...) -> their Chebyshev coefficients (n_W, n_eps, ...)."""
        return torch.einsum('iw,we...,je->ij...', self.Cw, X, self.Ce)

    def _spectra(self, g, en=None):
        """The cross-section mu (n_eps, Kf) at the grid's strains (or en), float64."""
        en = self.en if en is None else en
        return self.fit.M.spectra(g, en[:, None].to(g.dtype))[:, 0].double()

    def _grid(self, g):
        """The model m (n_W, n_eps, K) on the grid at globals g (FitB.mean's, batched over eps), float64."""
        mu = self._spectra(g)
        E = torch.exp(-self.Wn[:, None, None] * mu[None])                       # (n_W, n_eps, Kf)
        beta = torch.exp(-self.Wn[:, None] * self.kap[None])                    # (n_W, J)
        m = self.s0 * (E @ self.RbT) + (beta @ self.f)[:, None, :]
        return m.clamp_min(1e-12)

    def _tables(self, m, A=None, B=None):
        """a and b (log m's and m's coefficients on their bases) from the grid model m; the larger share of the
        coefficients outside the bases (basis_residual)."""
        A = self._coef(torch.log(m)) if A is None else A
        B = self._coef(m) if B is None else B
        self.a, self.b = A @ self.e_basis.T, B @ self.f_basis.T                # (n_W, n_eps, r_a), (n_W, n_eps, r_b)
        self.basis_residual = max(float((A - self.a @ self.e_basis).norm() / A.norm()),
                                  float((B - self.b @ self.f_basis).norm() / B.norm()))

    def _bases(self, g):
        """The bases e, f and the tables at the globals g."""
        with torch.no_grad():
            m = self._grid(g)
            A, B = self._coef(torch.log(m)), self._coef(m)
        K = A.shape[-1]
        self.e_basis, self.rank_a = self._compress(A.reshape(-1, K), self.rank_tol)
        self.f_basis, self.rank_b = self._compress(B.reshape(-1, K), self.rank_tol)
        self._tables(m, A, B)

    def rebuild(self, g, log=print):
        """The bases, the tables and the per-ray numbers at the globals g (after the free globals moved)."""
        t0 = time.time()
        self._bases(g)
        self.reduce_data(log=lambda *_: None)
        log(f"reduced likelihood rebuilt: ranks {self.rank_a} and {self.rank_b}, {time.time() - t0:.1f} s")

    @staticmethod
    def _compress(X, tol):
        """The orthonormal basis (r, K) of X's (rows, K) leading right singular vectors, r from the singular values (to
        tol of the largest): through X^T = Q R and the SVD of the small R (on the CPU; a GPU SVD of X takes 16 s)."""
        Q, R = torch.linalg.qr(X.T)                                            # X = R^T Q^T
        U, S, Vh = torch.linalg.svd(R.T.cpu())
        r = int((S > tol * S[0]).sum())
        return (Vh[:r].to(X.device) @ Q.T).contiguous(), r

    def reduce_data(self, log=print):
        """One pass over the rays' data: t = e (D T), u = f D and c = sum D (T log T - T), float64."""
        t0 = time.time()
        fit = self.fit
        P = fit.P
        self.c = None                                                         # a rebuild's old numbers: freed first
        self._buffer("t", P, self.rank_a)
        self._buffer("u", P, self.rank_b)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.c = torch.empty(P, dtype=torch.float64, device=self.dev)
        eT, fT = self.e_basis.T, self.f_basis.T
        with torch.no_grad():
            for sl in fit.chunks():
                T = fit.T_chunk(sl).double()
                D = fit.dose(sl).double()
                D = D.expand_as(T) if D.dim() == 1 else D
                self.t[sl].copy_((D * T) @ eT)
                self.u[sl].copy_(D @ fT)
                self.c[sl] = (D * (torch.where(T > 0, T * torch.log(T.clamp_min(1e-30)), torch.zeros_like(T)) - T)).sum(1)
        log(f"reduced data: {P} rays, {time.time() - t0:.1f} s")

    def _buffer(self, name, P, r):
        """The (P, r) float64 array for t or u (name): the old one kept when it has that shape, else freed and a new one
        made (in pinned host memory with HOST, else on the device)."""
        X = getattr(self, name)
        if X is not None and tuple(X.shape) == (P, r):
            return
        setattr(self, name, None)
        del X
        setattr(self, name, pinned_empty((P, r), torch.float64, self.dev) if HOST else
                torch.empty(P, r, dtype=torch.float64, device=self.dev))

    def _rows(self, X, rows):
        """Rows of t or u (a slice, or indices on the device) on the device."""
        if X.device.type != "cpu":
            return X[rows]
        if torch.is_tensor(rows):
            rows = rows.cpu()
        return X[rows].to(self.dev, non_blocking=True)

    # -- evaluation
    def _coords(self, W, eps, order):
        """The rays' series bases in W and eps (clamped to the boxes; the count of rays outside them is kept)."""
        W, eps = W.double(), eps.double()
        (w0, w1), (e0, e1) = self.W_box, self.e_box
        out = (W > w1) | (eps < e0) | (eps > e1)
        self.outside = int(out.sum())
        xw = (2 * W.clamp(w0, w1) - (w0 + w1)) / (w1 - w0)
        xe = (2 * eps.clamp(e0, e1) - (e0 + e1)) / (e1 - e0)
        return cheb(xw, self.n_W, order), cheb(xe, self.n_e, order), 2 / (w1 - w0), 2 / (e1 - e0)

    def _G(self, sl):
        return (torch.einsum('pr,ijr->pij', self._rows(self.u, sl), self.b)
                - torch.einsum('pr,ijr->pij', self._rows(self.t, sl), self.a))

    def ray_losses(self, W, eps, idx=None):
        """Each ray's deviance (negative log-likelihood, deviance_terms' scale), float64: W, eps (P,) or (P, 1); with idx
        (long), W and eps are those rays' and the result is theirs."""
        W, eps = W.reshape(-1), eps.reshape(-1)
        out = torch.empty(len(W), dtype=torch.float64, device=self.dev)
        with torch.no_grad():
            for i in range(0, len(W), CHUNK):
                sl = slice(i, i + CHUNK)
                rows = sl if idx is None else idx[sl]
                Tw, Te, _, _ = self._coords(W[sl], eps[sl], 0)
                out[sl] = torch.einsum('pi,pij,pj->p', Tw, self._G(rows), Te) + self.c[rows]
        return out

    def loss(self, W, eps):
        """The deviance of all rays, float: W, eps (P,) or (P, 1)."""
        return float(self.ray_losses(W, eps).sum())

    def system(self, W, eps):
        """The rays' gradient (P, 2) and curvature (P, 2, 2) in (W, U), U = W eps: the exact Hessian through
        eps = U / W, each 2 x 2 block clipped to be positive semidefinite (its negative eigenvalue set to 0). Rays with
        W <= EPS_W_MIN see only W (their U entries are 0)."""
        W, eps = W.reshape(-1).double(), eps.reshape(-1).double()
        P = len(W)
        g = torch.zeros(P, 2, dtype=torch.float64, device=self.dev)
        H = torch.zeros(P, 2, 2, dtype=torch.float64, device=self.dev)
        with torch.no_grad():
            for i in range(0, P, CHUNK):
                sl = slice(i, i + CHUNK)
                (Tw, Tw1, Tw2), (Te, Te1, Te2), sw, se = self._coords(W[sl], eps[sl], 2)
                G = self._G(sl)
                GTe, GTe1 = torch.einsum('pij,pj->pi', G, Te), torch.einsum('pij,pj->pi', G, Te1)
                lW = (Tw1 * GTe).sum(1) * sw
                le = (Tw * GTe1).sum(1) * se
                lWW = (Tw2 * GTe).sum(1) * sw * sw
                lWe = (Tw1 * GTe1).sum(1) * sw * se
                lee = (Tw * torch.einsum('pij,pj->pi', G, Te2)).sum(1) * se * se
                w, e = W[sl], eps[sl]
                live = w > EPS_W_MIN
                iw = torch.where(live, 1 / w.clamp_min(EPS_W_MIN), torch.zeros_like(w))
                # eps = U / W: d eps / dW = -eps / W, d eps / dU = 1 / W; d2 eps / dW2 = 2 eps / W^2,
                # d2 eps / dW dU = -1 / W^2, d2 eps / dU2 = 0
                dW, dU = -e * iw, iw
                g[sl, 0] = lW + le * dW
                g[sl, 1] = le * dU
                H[sl, 0, 0] = lWW + 2 * lWe * dW + lee * dW * dW + le * 2 * e * iw * iw
                H[sl, 0, 1] = H[sl, 1, 0] = lWe * dU + lee * dW * dU - le * iw * iw
                H[sl, 1, 1] = lee * dU * dU
        return g, psd2(H)

    # -- free globals: the exact objective at fixed rays
    def data_moments(self, W, eps):
        """One pass over the data at the rays' (W, eps): R^D and R^y carried to the grid's nodes (n_W, n_eps, K), and
        sum_p c_p; the products in float32, accumulated in float64."""
        W, eps = W.reshape(-1), eps.reshape(-1)
        fit = self.fit
        RD = torch.zeros(self.n_W * self.n_e, fit.M.K, dtype=torch.float64, device=self.dev)
        Ry = torch.zeros_like(RD)
        with torch.no_grad():
            for sl in fit.chunks():
                Tw, Te, _, _ = self._coords(W[sl], eps[sl], 0)
                phi = (Tw[:, :, None] * Te[:, None, :]).reshape(len(Tw), -1).float()    # (Pc, n_W n_eps)
                T, D = fit.T_chunk(sl).float(), fit.dose(sl).float()
                D = D.expand_as(T) if D.dim() == 1 else D
                RD += (phi.T @ D).double()
                Ry += (phi.T @ (D * T)).double()
            node = lambda R: torch.einsum('iw,ijk,je->wek', self.Cw, R.reshape(self.n_W, self.n_e, -1), self.Ce)
            return node(RD), node(Ry), float(self.c.sum())

    def theta_loss(self, g, moments):
        """The deviance of the rays (held at the moments' (W, eps)) at the globals g, exact (data_moments)."""
        RD, Ry, c = moments
        with torch.no_grad():
            m = self._grid(g)
            return float((RD * m).sum() - (Ry * torch.log(m)).sum()) + c

    def theta_system(self, g, moments):
        """At the globals g, the rays held: the deviance, its gradient (n_free) and its Gauss-Newton information
        (n_free, n_free) in the free globals, exact (data_moments), float64."""
        RD, Ry, c = moments
        with torch.no_grad():
            m, mg = self._grid_derivatives(g)
            loss = float((RD * m).sum() - (Ry * torch.log(m)).sum()) + c
            res, wgt = RD - Ry / m, RD / m
            n = len(self.free)
            grad = torch.stack([(res * mg[k]).sum() for k in range(n)])
            F = torch.zeros(n, n, dtype=torch.float64, device=self.dev)
            for w in range(self.n_W):                                          # (a node row at a time: memory)
                B = mg[:, w].double()                                          # (n, n_eps, K)
                F += torch.einsum('qek,sek->qs', B * wgt[w][None], B)
        return loss, grad, F

    def _grid_derivatives(self, g):
        """On the grid at g: m (n_W, n_eps, K), float64, and dm/dg_free (n_free, n_W, n_eps, K), float32 (the model's
        per-ray spectra are float32: so are their derivatives)."""
        free = self.free
        gfree = g[free].detach().clone()

        def spec(gf):
            gg = g.detach().clone()
            gg[free] = gf
            return self._spectra(gg)

        mu = spec(gfree)
        dmu = torch.func.jacfwd(spec)(gfree).permute(2, 0, 1).float()          # (n_free, n_eps, Kf)
        Wn = self.Wn[:, None, None]
        E = torch.exp(-Wn * mu[None])                                           # (n_W, n_eps, Kf)
        beta = torch.exp(-self.Wn[:, None] * self.kap[None])                    # (n_W, J)
        m = (self.s0 * (E @ self.RbT) + (beta @ self.f)[:, None, :]).clamp_min(1e-12)
        WE, RbT, s0 = (Wn * E).float(), self.RbT.float(), self.s0.float()
        mg = torch.stack([-s0 * ((WE * dmu[k][None]) @ RbT) for k in range(len(free))])
        return m, mg

    # -- the truncation, measured
    def check(self, n_rays=2048, seed=0, log=print):
        """The reduced deviance against the model's on real rays: random rays through the sample, each at W x (1 +- 5%)
        and eps +- 200 ue around a point drawn in the boxes; the errors of the differences across that stencil (what
        the solver sees), against the differences themselves. Returns a dict."""
        fit = self.fit
        torch.manual_seed(seed)
        live = torch.nonzero(fit.W[:, 0] > 0.05 * self.W_box[1])[:, 0]
        idx = live[torch.randperm(len(live), device=live.device)[:n_rays]].sort().values
        T, D = fit.T_chunk(idx).double(), fit.dose(idx).double()
        y = D * T
        W0 = fit.W[idx, 0].double().clamp(0.1 * self.W_box[1], 0.9 * self.W_box[1])
        e0 = self.e_box[0] + (self.e_box[1] - self.e_box[0]) * (0.2 + 0.6 * torch.rand_like(W0))
        sten = [(a, b) for a in (-0.05, 0.0, 0.05) for b in (-200e-6, 0.0, 200e-6)]
        full, red = [], []
        t, u = y @ self.e_basis.T, D @ self.f_basis.T
        G = torch.einsum('pr,ijr->pij', u, self.b) - torch.einsum('pr,ijr->pij', t, self.a)
        for a, b in sten:
            W, e = W0 * (1 + a), e0 + b
            L, Mm = self._model_rays(W, e)
            full.append((D * Mm - y * L).sum(1))
            Tw, Te, _, _ = self._coords(W, e, 0)
            red.append(torch.einsum('pi,pij,pj->p', Tw, G, Te))
        full, red = torch.stack(full), torch.stack(red)
        c = sten.index((0.0, 0.0))
        err = (full - red) - (full - red)[c]
        size = (full - full[c]).abs()
        out = dict(rms=float(err.square().mean().sqrt()), max=float(err.abs().max()),
                   difference_median=float(size.median()), basis_residual=self.basis_residual)
        log(f"reduced likelihood check on {len(idx)} rays: stencil-difference error RMS {out['rms']:.2e}, max "
            f"{out['max']:.2e} (differences themselves: median {out['difference_median']:.3g})")
        return out

    def _model_rays(self, W, eps):
        """log m and m (float64) of rays at (W, eps) (P,), the model's own at the fit's globals (as _grid)."""
        g = self.fit.g
        out = []
        with torch.no_grad():
            for i in range(0, len(W), 256):
                w, e = W[i:i + 256], eps[i:i + 256]
                mu = self.fit.M.spectra(g, e[:, None].to(g.dtype))[:, 0].double()
                n = torch.exp(-w[:, None] * mu) @ self.RbT
                beta = torch.exp(-w[:, None] * self.kap[None])
                out.append((self.s0 * n + beta @ self.f).clamp_min(1e-12))
        m = torch.cat(out)
        return torch.log(m), m
