"""This module holds the objective of the strain fit: Harel's TomoFit (mbirtorch.hsnt.strain.tomo) with fewer arrays
alive.

The objective is f(V, E) = D(V, E) + h_V(V) + h_E(E): the deviance of all kept rays plus the density and strain priors
(TomoFit.data_loss + prior).  The arithmetic is Harel's.  What changes is only what is kept alive:
  - the prior's strain terms are summed one strain component at a time (Harel's makes float64 copies of all six
    components' differences at once);
  - the projections fill one buffer in the projector's own layout instead of a concatenation and its permuted copy,
    and on a SlabProjector or FusedProjector they skip the strain channels whose view weights are all zero;
  - density_step keeps each trial's loss, not its volumes, and frees the back projections once used.
"""
import torch

from mbirtorch.hsnt.strain import tomo
from mbirtorch.hsnt.strain._dist import all_sum_float


class TomoObjective(tomo.TomoFit):
    """TomoFit with the memory-lean prior and projections, and a density-only Gauss-Newton step.

    Use it with the configuration of the strain fit: no equilibrium prior (the hard constraint replaces it), the
    Jacobi preconditioner, no momentum and no warm-started CG.
    """

    def density_step(self):
        """This method takes one damped Gauss-Newton step on the density, with the strain held at zero.

        The step is Harel's volume step (TomoFit.volume_step) restricted to the density: CG on the Gauss-Newton system
        with the Jacobi preconditioner, then his line search.  A rejected step raises the damping tenfold and is solved
        again, at most six times.  The setup uses it to regularize the density before the support is found.
        """
        assert not bool(self.E.any()), "density_step holds the strain at zero"
        fit, R = self.fit, self.R
        self.sync()
        cache = fit._state(fit.g)
        P = fit.T.shape[0]
        G = torch.zeros(P, 2 * R, device=fit.T.device, dtype=torch.float32)
        F = torch.zeros(P, 2 * R, 2 * R, device=fit.T.device, dtype=torch.float32)
        devs = []
        with torch.no_grad():
            for sl in fit.chunks():
                G[sl], F[sl] = fit.ray_system(sl, cache, deviance=devs)
        fit.remember_data_loss(all_sum_float(sum(devs), fit.T.device))
        FWW = F[:, :R, :R].contiguous()                                        # the strain is held: only the density's
        del F
        V, E = self.V, self.E
        bGW = self.proj.back(G[:, :R])
        del G
        self._wts = wts = self._dens_wts(V)
        gV = bGW + self.dens_lap(V, wts)
        del bGW
        free = self._free_density(V, gV)
        dV_ = self.proj.back(torch.diagonal(FWW, dim1=1, dim2=2)) + self.dens_diag(wts)

        def H(xV):
            y = torch.einsum('pab,pb->pa', FWW, self.proj.fwd(xV))
            return (self.proj.back(y) + self.dens_lap(xV, wts)) * free

        for _ in range(6):
            lam_ = self.damp
            prec = lambda rV: rV / (dV_ * (1 + lam_) + 1e-12)                  # Harel's Jacobi preconditioner
            xV = torch.zeros_like(V)
            rV = -gV * free
            dV = prec(rV)
            rz = float((rV * dV).sum())
            for _ in range(self.cg_iters):
                if rz <= 0:
                    break
                hV = H(dV)
                hV.addcmul_(dV_, dV, value=lam_)
                a = rz / max(float((dV * hV).sum()), 1e-30)
                xV.add_(dV, alpha=a); rV.sub_(hV, alpha=a)
                del hV
                zV = prec(rV)
                rz_new = float((rV * zV).sum())
                dV.mul_(rz_new / rz).add_(zV); rz = rz_new
                del zV
            del rV, dV
            l0 = self.loss()

            def at(alpha):
                Vn = (V + alpha * xV).clamp_(0, self.v_max)
                d1 = self.data_loss(Vn, E)
                return d1 + self.prior(Vn, E), d1
            tried = {1.0: at(1.0), 0.5: at(0.5)}
            l1, lh = tried[1.0][0], tried[0.5][0]
            c = 2.0 * (l1 - 2.0 * lh + l0); b = (l1 - l0) - c
            if c > 0:
                a_star = min(max(-b / (2.0 * c), tomo.LINE_ALPHA_RANGE[0]), tomo.LINE_ALPHA_RANGE[1])
                if all(abs(a_star - k) > 1e-3 for k in tried):
                    tried[a_star] = at(a_star)
            if min(v[0] for v in tried.values()) >= l0:
                tried[0.25] = at(0.25)
            alpha, (l_best, d1) = min(tried.items(), key=lambda kv: kv[1][0])
            if l_best < l0:
                self.V = (V + alpha * xV).clamp_(0, self.v_max)
                self.sync(); fit.remember_data_loss(d1)
                self.damp = max(self.damp / 3, 1e-6)
                return l0 - l_best
            self.damp *= 10
        return 0.0

    strain_rows = None                     # per axis, the difference rows inside the support (set_support)

    def set_support(self, mask):
        """The strain smoothness prior keeps only the difference rows whose voxels are all in the support mask
        (n, n, n), as float masks per axis.  The strain is zero off the support (the constraint), so a row that crosses
        the surface would measure the jump to that zero and pull the surface layer's strain, all of it, towards 0: on
        a phantom with known strain this suppressed the stress along the faces to a fifth of the truth and raised the
        strain error from 82 to 219 microstrain RMS."""
        m = mask.float()
        self.strain_rows = [m.narrow(d, 0, m.shape[d] - 2) * m.narrow(d, 1, m.shape[d] - 2) * m.narrow(d, 2, m.shape[d] - 2)
                            for d in range(3)]

    def _strain_prior_value(self, E):
        """Harel's value of the strain smoothness prior, one strain component at a time; the same sums in another
        order, over the difference rows inside the support (set_support)."""
        s = getattr(self, 'prior_scale', None)
        per = lambda t: (t.sum((0, 1, 2, 4)) * s.double()).sum() if s is not None else t.sum()
        quad = getattr(self, 'strain_prior', 'quadratic') == 'quadratic' or self.smooth_sd is None
        tot = 0.0
        for c in range(E.shape[-1]):
            for d in range(3):
                x = self._sdiff(E[..., c:c + 1], d).double()
                if self.strain_rows is not None:                                # (the setup's objective has no support)
                    x = x * self.strain_rows[d][..., None, None]
                tot += float(per(x ** 2)) if quad else float(per(self._qggmrf_rho(x, float(self.smooth_sd))))
        return 0.5 * self.smooth_E * tot if quad else self._smooth_vs() * tot

    def prior(self, V, E, mask=None):
        """Harel's prior value (without the equilibrium prior, which the fit does not use), the ridge one strain
        component at a time."""
        assert self.elastic is None, "the equilibrium prior is not covered"
        s = getattr(self, 'prior_scale', None)
        ridge = sum(float((E[..., c].double() ** 2 * (1.0 if s is None else s.double())).sum()) for c in range(E.shape[-1]))
        return self.lam_E * ridge + self._strain_prior_value(E) + self._dens_prior_value(V)

    # ---- projections without the copies of the stacked volumes (the projector's sampler layout is (1, Q, z, y, x); the
    # branch's volumes are (y, x, z, ...): forward fills one sampler-layout buffer instead of a concatenation and its
    # contiguous permutation)
    def _chans(self):
        """On a SlabProjector or FusedProjector, per scan the channels whose projections matter: the R density channels
        and the strain components whose view weights are not exactly 0 for all the scan's views (the strain channels
        enter only through the weights w); {} on other projectors."""
        if not hasattr(self, '_chan_kw'):
            inner, R, C = getattr(self.proj, 'inner', None), self.R, self.C
            self._chan_kw = {} if not hasattr(inner, 'slabs') else dict(chans={
                S: torch.tensor(list(range(R)) + [R + r * C + c for r in range(R) for c in range(C)
                                                  if (inner.geo[S]['w'][:, c] != 0).any()], device=inner.dev)
                for S in inner.order})
        return self._chan_kw

    def _fwd(self, V, VE):
        R, C = self.R, self.C
        if hasattr(self.proj, 'fwd_b'):                                        # FusedProjector: the branch layout itself
            X = torch.cat([V.float(), VE.reshape(*V.shape[:3], R * C).float()], -1)
            out = self.proj.fwd_b(X, **self._chans())
            del X
            return out[:, :R], (out[:, R:].reshape(-1, R, C) * self.w_ray[:, None, :]).sum(-1)
        vm = torch.empty(1, R * (1 + C), V.shape[2], V.shape[0], V.shape[1], device=V.device, dtype=torch.float32)
        vm[0, :R] = V.permute(3, 2, 0, 1)
        vm[0, R:] = VE.reshape(*V.shape[:3], R * C).permute(3, 2, 0, 1)
        out = self.proj.fwd_m(vm, **self._chans())
        del vm
        return out[:, :R], (out[:, R:].reshape(-1, R, C) * self.w_ray[:, None, :]).sum(-1)
