"""This module holds the calibration's steps evaluated through moments of the data in each ray's iron amount.

The calibration holds every ray's strain at zero (FitB with eps None), so each ray's model in bin k is a function of
its iron amount W alone, m_k(W) = s_k n_k(W) + sum_j f_jk beta_j(W), with n = band(exp(-W mu)) and beta_j = exp(-W
kappa_j). Every sum the joint step and the contamination step need is a sum over rays of a ray's data (its dose D_p or
counts y_p = D_p T_p) dotted with a spectrum that is a function of W. With that function expanded in Chebyshev
polynomials in W over [0, W_hi] (N_W terms, from its values at the Chebyshev nodes), a sum over the rays becomes

    sum_p h(W_p) . X_p = sum_w nu_w . h(W_w),    nu_w = sum_i C_iw R_i,   R_i = sum_p T_i(w_p) X_p,

with R the data's moments in W (N_W x K, one pass), C the nodes-to-coefficients matrix: the per-bin and global sums
need only the model on the N_W nodes. A per-ray sum (each ray's own gradient, information and cross information) is
the ray's data dotted with the function's N_W coefficient spectra, then evaluated at its own w_p. Both are exact up to
the Chebyshev truncation in W; nothing else changes: the joint step's solve and its acceptance on the full model's
loss (problem.joint_global_step), and the contamination step's per-bin projected Newton with its L1 thresholds
(FitB.contamination_step).
"""
import torch

from mbirtorch.hsnt.strain.model import CONTAM_MAX_SHARE, _l1_threshold, _projected_newton_rows

from .reduced import cheb, cheb_fit_matrix, cheb_nodes

N_W = 16                   # Chebyshev terms in W
W_BOX = 1.05               # the W box: [0, W_BOX x the largest ray's W]


class _Nodes:
    """The Chebyshev nodes in W over the rays' range, the nodes-to-coefficients matrix, the rays' basis values, and the
    model on the nodes (float64) for the fit's globals and contamination."""

    def __init__(self, fit, n_W=N_W):
        self.fit, self.n_W, M = fit, n_W, fit.M
        assert fit.eps is None and M.R == 1, "the moments hold for the calibration's model: no strain, one material"
        dev = fit.g.device
        self.W = fit.W[:, 0].double()
        self.W_hi = W_BOX * max(float(self.W.max()), 1e-12)
        self.Wn, xw = cheb_nodes(n_W, 0.0, self.W_hi, dev)
        self.Cw = cheb_fit_matrix(xw, n_W)                                     # (n_W coefficients, n_W nodes)
        _, Rb, _ = fit._state(fit.g)
        self.RbT = (Rb.to_dense() if Rb.layout == torch.sparse_csr else Rb).double().T.contiguous()  # (Kf, K)

    def basis(self, sl):
        """T_i(w_p) for the rays sl, (Pc, n_W)."""
        x = (2 * self.W[sl].clamp(0, self.W_hi) - self.W_hi) / self.W_hi
        return cheb(x, self.n_W)

    def model(self, g, f):
        """At globals g and shares f: m, n (n_W, K), beta (n_W, J), the attenuation's spectra E (n_W, Kf), mu (Kf),
        s (K), kappa (J), float64, differentiable in g."""
        M = self.fit.M
        mu = M.spectra(g)[0].double()
        E = torch.exp(-self.Wn[:, None] * mu[None])
        n = E @ self.RbT
        kap = g[M.kap_sl[0]:M.kap_sl[1]].double()
        beta = torch.exp(-self.Wn[:, None] * kap[None])
        s = 1 - f.sum(0)
        return s * n + beta @ f, n, beta, E, mu, s, kap

    def moments(self, *weights):
        """One pass over the data: for each weight function of (D, T) (Pc, K) -> (Pc, K), its moments carried to the
        nodes, nu (n_W, K) = C^T sum_p T(w_p) X_p, float64."""
        fit = self.fit
        R = [torch.zeros(self.n_W, fit.M.K, dtype=torch.float64, device=self.W.device) for _ in weights]
        with torch.no_grad():
            for sl in fit.chunks():
                T, D = fit.T_chunk(sl).double(), fit.dose(sl).double()
                D = D.expand_as(T) if D.dim() == 1 else D
                Tw = self.basis(sl)
                for r, wfn in zip(R, weights):
                    r += Tw.T @ wfn(D, T)
        return [self.Cw.T @ r for r in R]


def joint_system_moments(fit, idx, n_W=N_W):
    """The joint calibration step's sums (problem.joint_global_step's loop) through moments in W: the rays' gradient
    g_W (P,) and information F_W (P,) in W, their cross information C (P, n) with the globals idx, and the globals'
    gradient g_g (n) and Gauss-Newton information F_g (n, n) (the data's alone), float64."""
    nd = _Nodes(fit, n_W)
    it = torch.as_tensor(idx, device=fit.g.device)
    g, f = fit.g.detach().double(), fit.f.double()
    n = len(idx)

    def m_of(gfree):
        gg = g.clone()
        gg[it] = gfree
        return nd.model(gg, f)[0]

    with torch.no_grad():
        m, n_, beta, E, mu, s, kap = nd.model(g, f)
    Jg = torch.func.jacfwd(m_of)(g[it]).detach()                                # (n_W, K, n)
    with torch.no_grad():
        mm = m.clamp_min(1e-12)
        Jw = -s * ((mu * E) @ nd.RbT) - (beta * kap) @ f                       # dm/dW at the nodes (n_W, K)
        coef = lambda X: torch.einsum('iw,w...->i...', nd.Cw, X)
        AD = coef(torch.cat([Jw[..., None], (Jw * Jw / mm)[..., None], Jw[..., None] * Jg / mm[..., None]], -1))
        AD = AD.permute(1, 0, 2).reshape(fit.M.K, -1)                          # (K, n_W (2 + n)): D's dot products
        Ay = coef(Jw / mm).T                                                   # (K, n_W): y's
        P = fit.P
        gW = torch.zeros(P, dtype=torch.float64, device=g.device)
        FW, C = torch.zeros_like(gW), torch.zeros(P, n, dtype=torch.float64, device=g.device)
        RD = torch.zeros(nd.n_W, fit.M.K, dtype=torch.float64, device=g.device)
        Ry = torch.zeros_like(RD)
        for sl in fit.chunks():
            T, D = fit.T_chunk(sl).double(), fit.dose(sl).double()
            D = D.expand_as(T) if D.dim() == 1 else D
            y = D * T
            Tw = nd.basis(sl)                                                  # (Pc, n_W)
            RD += Tw.T @ D
            Ry += Tw.T @ y
            v = torch.einsum('pi,piq->pq', Tw, (D @ AD).reshape(len(Tw), nd.n_W, -1))
            gW[sl] = v[:, 0] - (Tw * (y @ Ay)).sum(1)
            FW[sl], C[sl] = v[:, 1], v[:, 2:]
        nuD, nuy = nd.Cw.T @ RD, nd.Cw.T @ Ry                                  # the moments at the nodes
        gg = torch.einsum('wk,wkq->q', nuD - nuy / mm, Jg)
        Fg = torch.einsum('wkq,wks->qs', Jg * (nuD / mm)[..., None], Jg)
    return gW, FW, C, gg, Fg


def contamination_step_moments(fit, n_W=N_W):
    """FitB.contamination_step through moments in W: the per-bin gradient and information of the contamination's
    shares, the L1 thresholds' reference information and the Pearson dispersion (re-estimated unless
    fit.hold_thresholds), and the per-bin projected Newton step whose trial losses are the per-bin deviances from the
    same moments (one pass over the data: D, D T, D T^2)."""
    M = fit.M
    if not M.J:
        return
    nd = _Nodes(fit, n_W)
    with torch.no_grad():
        g, f = fit.g.double(), fit.f.double()
        m, n_, beta, *_ = nd.model(g, f)
        mm = m.clamp_min(1e-12)
        Dm = beta[:, None, :] - n_[:, :, None]                                 # dm/df (n_W, K, J)
        nuD, nuy, nuT2 = nd.moments(lambda D, T: D, lambda D, T: D * T, lambda D, T: D * T * T)
        grad = torch.einsum('wk,wkj->kj', nuD - nuy / mm, Dm)
        F = torch.einsum('wk,wka,wkb->kab', nuD / mm, Dm, Dm)
        Fi0 = torch.einsum('wk,wkj->kj', nuD / n_.clamp_min(1e-12), Dm * Dm)
        pear = float((nuT2 / mm - 2 * nuy + nuD * m).sum())
        if not getattr(fit, "hold_thresholds", False):
            fit.dispersion = pear / fit.n_points
            fit.lam1 = _l1_threshold(Fi0, fit.dispersion * fit.inflation, fit.z).T.to(M.dt)
        lam1 = fit.lam1.double()
        grad = grad + lam1.T

        def per_bin_loss(fT):
            fn = fT.T.double()
            mn = ((1 - fn.sum(0)) * n_ + beta @ fn).clamp_min(1e-12)
            return (nuD * mn - nuy * torch.log(mn)).sum(0) + (lam1 * fn).sum(0)

        fit.f = _projected_newton_rows(fit.f.T.contiguous(), grad, F, per_bin_loss, cap=(0, CONTAM_MAX_SHARE)).T.contiguous()
        fit._data_memo = None
