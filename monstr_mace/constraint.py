"""This module holds the hard mechanics constraint on the strain and its Euclidean projection.

The constraint set is S = {eps : eps = 0 outside the support M, G eps = 0}.  G has three blocks of rows:
  - MONSTR's centred-difference equilibrium R C on the eroded support M_I,
  - the traction rows T_i C at the boundary voxels (isotropic stiffness C with Poisson ratio NU; C, M_I and T_i from
    MONSTR's own helpers),
  - zero mean strain: each component's sum over M.  A body with no external load has zero mean stress (the volume
    integral of the stress equals a surface integral of the surface forces, which are zero), so with one stiffness its
    mean strain is zero.  The continuum's equilibrium and free surfaces imply this, but MONSTR's discrete equations
    do not (their solutions have means of about 100 microstrain), so it is imposed explicitly.
Nothing is assembled or factored: G and G^T are computed by shifted slices and sums, and the projection
P_S(v) = v - G^T z with (G G^T) z = G v solves for the dual z by preconditioned conjugate gradients on the GPU.
"""
import numpy as np
import torch
from monstr.reconstruction_3d import _comp_stiffness_matrix_3d, _get_interior_equilibrium_mask_3d, _get_traction_mats_3d

NU = 0.29                                  # Poisson ratio of iron


class Constraints:
    """The constraint set S of a support mask and its projection.

    (G G^T) z = G eps is solved by CG to a relative residual rtol, floored at atol_rel ||G|| ||eps||.  The
    preconditioner inverts the equilibrium block of G G^T through its Fourier symbol: on M_I that block is a
    constant-coefficient 3 x 3 convolution, whose symbol S(k) C^2 S(k)^T is regularized by fft_eps times its mean
    diagonal (the symbol vanishes at the 8 checkerboard frequencies).  The traction block is preconditioned by its
    diagonal, and so is the mean block: its rows are scaled to the norm of the other rows (~||G||), so its diagonal
    is ||G||^2.

    Everything (G, G^T, the preconditioner, the CG vectors) lives on the support's bounding box plus BOX_MARGIN voxels.
    crop and uncrop map volumes (6, ...) to and from the box.  The set is the same as on the whole grid, because
    eps = 0 off the support and G's stencils reach one voxel.

    Args:
        mask_m (numpy.ndarray): The support, (n, n, n) in MONSTR's frame (z, y, x).
        nu (float): The Poisson ratio.
        dev: The torch device.
    """
    # div_i sigma = sum over (stress component, axis) of D_axis sigma_c, axes in (z, y, x) order
    TERMS = {0: [(0, 2), (3, 1), (5, 0)], 1: [(3, 2), (1, 1), (4, 0)], 2: [(5, 2), (4, 1), (2, 0)]}
    CHECK = 10                                  # CG iterations between residual checks (each check syncs the GPU)
    STALL = 5                                   # stop when STALL checks in a row have not cut the residual by 10%
    BOX_MARGIN = 2

    def __init__(self, mask_m, nu, dev, dtype=torch.float32, rtol=1e-5, atol_rel=1e-6, maxiter=1000, fft_eps=1e-2):
        whole = np.asarray(mask_m).astype(bool)
        self.whole_shape = whole.shape
        ix = np.argwhere(whole)
        lo, hi = np.maximum(ix.min(0) - self.BOX_MARGIN, 0), np.minimum(ix.max(0) + 1 + self.BOX_MARGIN, whole.shape)
        self.box = (slice(None),) + tuple(slice(int(a), int(c)) for a, c in zip(lo, hi))
        mask = whole[self.box[1:]]
        n = mask.shape
        C = _comp_stiffness_matrix_3d(nu)
        M_I = _get_interior_equilibrium_mask_3d(mask)
        T_i, _, bpts = _get_traction_mats_3d(mask, mask & ~M_I)
        t = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=dtype)
        self.dev, self.dtype, self.rtol, self.atol_rel, self.maxiter = dev, dtype, rtol, atol_rel, maxiter
        self.M, self.MI = t(mask), t(M_I)
        b = torch.as_tensor(np.asarray(bpts), device=dev, dtype=torch.long)
        self.b = (b[:, 0], b[:, 1], b[:, 2])
        self.TC = t(np.einsum("bic,cl->bil", T_i, C))                              # traction rows acting on strain
        # isotropic C: normal block p I + q 1 1^T, shear block p I, no coupling (sigma / 2 in _half_C)
        self.p, self.q = float(C[3, 3]), float(C[0, 1])
        assert np.allclose(C, np.block([[self.p * np.eye(3) + self.q, np.zeros((3, 3))], [np.zeros((3, 3)), self.p * np.eye(3)]]))
        # a traction row is zero where the boundary normal cancels (a voxel whose opposite faces are both open, e.g. a
        # one-voxel-thick ledge on a thresholded mask): it constrains nothing, so its preconditioner entry is 0, not 1/0
        tr2 = (self.TC ** 2).sum(-1)
        self.dinv_tr = torch.where(tr2 > 0, 1.0 / tr2.clamp_min(torch.finfo(dtype).tiny), torch.zeros_like(tr2))
        # an equilibrium row meets each of its six neighbours through one stress component, 0.5 C[c, :]
        dinv_eq = 1.0 / t([sum(0.5 * (C[c] ** 2).sum() for c, _ in self.TERMS[i]) for i in range(3)])
        self.gain = max(float((1.0 / dinv_eq).max()), float(tr2.max())) ** 0.5     # ~ ||G||
        self.mean_scale = self.gain / float(self.M.sum()) ** 0.5                   # a mean row: this times 1 on M
        k = [2 * np.pi * np.fft.fftfreq(m) for m in n[:2]] + [2 * np.pi * np.fft.rfftfreq(n[2])]
        sn = [np.sin(x) for x in np.meshgrid(*k, indexing="ij")]
        S = np.zeros(sn[0].shape + (3, 6))
        for i in range(3):
            for c, ax in self.TERMS[i]:
                S[..., i, c] += sn[ax]
        A = S @ (C @ C.T) @ np.swapaxes(S, -1, -2)
        reg = fft_eps * np.trace(A, axis1=-2, axis2=-1).mean() / 3
        Ai = np.linalg.inv(A + reg * np.eye(3))                                     # real symmetric: 6 entries kept
        self.A6 = t(np.stack([Ai[..., 0, 0], Ai[..., 1, 1], Ai[..., 2, 2], Ai[..., 0, 1], Ai[..., 0, 2], Ai[..., 1, 2]])[..., None])

    def crop(self, x):                          # (c, whole grid) -> (c, the box): a view
        return x[self.box]

    def uncrop(self, x):                        # (c, the box) -> (c, whole grid), zero outside the box
        if x.shape[1:] == self.whole_shape:
            return x
        out = x.new_zeros((x.shape[0],) + self.whole_shape)
        out[self.box] = x
        return out

    def _half_C(self, x):                       # C x / 2 per voxel, x (6, ...)
        s = x * (0.5 * self.p)
        s[:3] += (0.5 * self.q) * (x[0] + x[1] + x[2])
        return s

    def G(self, eps):                           # (6, box), zero off M -> ((3, box) on M_I, (B, 3), (6,))
        s = self._half_C(eps)
        eq = torch.zeros((3,) + eps.shape[1:], device=eps.device, dtype=eps.dtype)
        for i in range(3):
            for c, ax in self.TERMS[i]:                                             # div_i += D_ax sigma_c (centred)
                m = eps.shape[1 + ax]
                eq[i].narrow(ax, 0, m - 1).add_(s[c].narrow(ax, 1, m - 1))
                eq[i].narrow(ax, 1, m - 1).sub_(s[c].narrow(ax, 0, m - 1))
        del s
        tr = torch.einsum("bil,lb->bi", self.TC, eps[(slice(None),) + self.b])
        mean = self.mean_scale * eps.sum((1, 2, 3))
        return eq.mul_(self.MI), tr, mean

    def GT(self, z):
        m3 = z[0] * self.MI
        tau = torch.zeros((6,) + m3.shape[1:], device=m3.device, dtype=m3.dtype)
        for i in range(3):
            for c, ax in self.TERMS[i]:
                m = m3.shape[1 + ax]
                tau[c].narrow(ax, 1, m - 1).add_(m3[i].narrow(ax, 0, m - 1))
                tau[c].narrow(ax, 0, m - 1).sub_(m3[i].narrow(ax, 1, m - 1))
        del m3
        out = self._half_C(tau)
        del tau
        out[(slice(None),) + self.b] += torch.einsum("bil,bi->lb", self.TC, z[1])
        out += (self.mean_scale * z[2])[:, None, None, None]
        return out.mul_(self.M)

    def prec(self, r):
        f = torch.view_as_real(torch.fft.rfftn(r[0], dim=(1, 2, 3)))                # (3, ..., 2): A6 broadcasts over re/im
        a, o = self.A6, torch.empty_like(f)
        for i, (d, j1, j2, o1, o2) in enumerate([(0, 1, 2, 3, 4), (1, 0, 2, 3, 5), (2, 0, 1, 4, 5)]):
            torch.mul(f[i], a[d], out=o[i])                                         # o_i = sum_j Ainv_ij f_j
            o[i].addcmul_(f[j1], a[o1]).addcmul_(f[j2], a[o2])
        del f
        return (torch.fft.irfftn(torch.view_as_complex(o), s=r[0].shape[1:], dim=(1, 2, 3)).mul_(self.MI),
                r[1] * self.dinv_tr, r[2] / self.gain ** 2)

    def project(self, v, z=None):
        """This method projects a strain field onto S.

        The CG updates are in place, so that one copy of each vector is alive.

        Args:
            v (torch.Tensor): The strain, (n, n, n, 6) in the branch layout (y, x, z).
            z (tuple, optional): The dual of an earlier call, used as CG's starting point.  Defaults to None (zero).

        Returns:
            (projection, z, iterations): The projection has the shape and dtype of v.  z is the dual, which a later
            call can take as its start.
        """
        eps = self.crop(v.permute(3, 2, 0, 1)).to(self.dtype) * self.M              # branch (y, x, z, 6) -> (6, z, y, x)
        r = self.G(eps)                                                             # the residual, from rhs = G eps
        dot = lambda u, w: sum((a * b).sum(dtype=torch.float64) for a, b in zip(u, w))
        # relative to G eps, with a floor relative to eps itself: an input that is already nearly feasible would
        # otherwise ask CG to go below single precision's rounding, where it wanders
        e2 = sum(float((eps[c] * eps[c]).sum(dtype=torch.float64)) for c in range(eps.shape[0]))
        tol2 = max(self.rtol ** 2 * float(dot(r, r)), (self.atol_rel * self.gain) ** 2 * e2)
        if z is None:
            z = tuple(torch.zeros_like(x) for x in r)
        else:
            for x, y in zip(r, self.G(self.GT(z))):
                x.sub_(y)
        s = self.prec(r)
        p = tuple(x.clone() for x in s)
        rs, k, hist = dot(r, s), 0, []
        del s
        while k < self.maxiter:
            if k % self.CHECK == 0:                                                 # the residual read every CHECK
                rr = float(dot(r, r))
                if rr <= tol2:
                    break
                hist.append(rr)
                if len(hist) > self.STALL and rr > 0.9 * hist[-1 - self.STALL]:     # no progress over STALL checks:
                    break                                                           # single precision's floor
            Ap = self.G(self.GT(p))
            a = (rs / dot(p, Ap)).to(self.dtype)
            for z_, x in zip(z, p):
                z_.addcmul_(x, a)                                                   # z += a p
            for x, y in zip(r, Ap):
                x.addcmul_(y, a, value=-1)                                          # r -= a Ap
            del Ap
            s = self.prec(r)
            rs_new = dot(r, s)
            b_ = (rs_new / rs).to(self.dtype)
            for x, y in zip(p, s):
                x.mul_(b_).add_(y)                                                  # p = s + b p
            del s
            rs, k = rs_new, k + 1
        out = self.uncrop(eps.sub_(self.GT(z))).permute(2, 3, 1, 0).to(v.dtype).contiguous()
        return out, z, k
