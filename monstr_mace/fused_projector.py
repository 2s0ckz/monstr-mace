"""PixelProjector's operator on the kept rays as two fused Triton kernels.

The operator is the same: a_pj = step * sum_k w(t_k n + c_p u - r_p a - q_j), t_k = -half + k step PixelProjector's
sample lattice, w the trilinear hat with zero padding (grid_sample, align_corners=True). Only the arithmetic differs:
each kernel thread takes one kept ray, computes its sample points on the fly (no grid tensor), visits only the samples
within one voxel of the volume, and reads / writes the 8 trilinear corners in the solver's own branch layout
(y, x, z, Q), whose Q channels of a voxel are adjacent (no permuted copy, no per-sample output, no full-detector or
full-volume temporaries). Forward accumulates the Q channels in registers; the back projection (the exact adjoint)
adds into the volume with atomics (summation order varies, as PixelProjector's). Per-scan channel masks skip the
channels whose values are known to be unused (chans, as SlabProjector's).

FusedProjector(raysubset) stands in for projectors.RaySubset: fwd_b / back_b in the branch layout, fwd_m / back_m
in PixelProjector's sampler layout (1, Q, z, y, x), fwd / back as RaySubset's; inner (the SlabProjector) and idx are
kept for problem.ray_entries and weights().
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _interval(lo, hi, na, ba, nvox):
    """Narrow [lo, hi] to the t with -1 < t na + ba < nvox (one axis; na = 0: all t or none)."""
    flat = tl.abs(na) < 1e-12
    safe = tl.where(flat, 1.0, na)
    e1 = (-1.0 - ba) / safe
    e2 = (nvox - ba) / safe
    inside = (ba > -1.0) & (ba < nvox)
    lo = tl.where(flat, tl.where(inside, lo, 1e30), tl.maximum(lo, tl.minimum(e1, e2)))
    hi = tl.where(flat, hi, tl.minimum(hi, tl.maximum(e1, e2)))
    return lo, hi


@triton.jit
def _ray_setup(view_of, rr, cc, NV, UV, AV, p, pm, nvox, nt, half, step):
    """Per ray of the block: the in-volume index offsets b (x, y, z), the beam n, and the sample range [k0, k1)."""
    v = tl.load(view_of + p, mask=pm, other=0)
    r = tl.load(rr + p, mask=pm, other=0.0)
    c = tl.load(cc + p, mask=pm, other=0.0)
    h = (nvox - 1) * 0.5
    n0 = tl.load(NV + v * 3 + 0, mask=pm, other=0.0)
    n1 = tl.load(NV + v * 3 + 1, mask=pm, other=0.0)
    n2 = tl.load(NV + v * 3 + 2, mask=pm, other=0.0)
    b0 = c * tl.load(UV + v * 3 + 0, mask=pm, other=0.0) - r * tl.load(AV + v * 3 + 0, mask=pm, other=0.0) + h
    b1 = c * tl.load(UV + v * 3 + 1, mask=pm, other=0.0) - r * tl.load(AV + v * 3 + 1, mask=pm, other=0.0) + h
    b2 = c * tl.load(UV + v * 3 + 2, mask=pm, other=0.0) - r * tl.load(AV + v * 3 + 2, mask=pm, other=0.0) + h
    lo = tl.full(p.shape, -1e30, tl.float32)                 # samples within one voxel of the volume on every axis
    hi = tl.full(p.shape, 1e30, tl.float32)
    lo, hi = _interval(lo, hi, n0, b0, nvox)
    lo, hi = _interval(lo, hi, n1, b1, nvox)
    lo, hi = _interval(lo, hi, n2, b2, nvox)
    k0 = tl.maximum(tl.floor((tl.maximum(lo, -1e9) + half) / step), 0.0).to(tl.int32)
    k1 = tl.minimum(tl.ceil((tl.minimum(hi, 1e9) + half) / step) + 1.0, nt * 1.0).to(tl.int32)
    k1 = tl.where(pm & (lo < hi), k1, k0)                    # an empty ray: k1 = k0
    return v, n0, n1, n2, b0, b1, b2, k0, k1


@triton.jit
def _bounds(k0, k1):
    """The block's loop range over k: the union of its rays' [k0, k1) (empty rays left out)."""
    full = k1 > k0
    return tl.min(tl.where(full, k0, 2147483647), axis=0), tl.max(tl.where(full, k1, 0), axis=0)


@triton.jit
def _fwd_kernel(vol, out, view_of, rr, cc, NV, UV, AV, scan_of_view, chmask, P, nvox, nt, half, step,
                Q: tl.constexpr, QP: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pm = p < P
    v, n0, n1, n2, b0, b1, b2, k0, k1 = _ray_setup(view_of, rr, cc, NV, UV, AV, p, pm, nvox, nt, half, step)
    ch = tl.arange(0, QP)
    cm = (tl.load(chmask + tl.load(scan_of_view + v, mask=pm, other=0)[:, None] * QP + ch[None, :]) != 0) & (ch[None, :] < Q)
    acc = tl.zeros((BLOCK, QP), tl.float32)
    ka, kb = _bounds(k0, k1)
    for k in range(ka, kb):
        t = k * step - half
        x = t * n0 + b0
        y = t * n1 + b1
        z = t * n2 + b2
        live = (k >= k0) & (k < k1)
        fx, fy, fz = tl.floor(x), tl.floor(y), tl.floor(z)
        gx, gy, gz = x - fx, y - fy, z - fz
        ix, iy, iz = fx.to(tl.int32), fy.to(tl.int32), fz.to(tl.int32)
        for d in tl.static_range(8):                        # corner (dx, dy, dz); weights g or 1 - g per axis
            dx = d // 4
            dy = (d // 2) % 2
            dz = d % 2
            jx, jy, jz = ix + dx, iy + dy, iz + dz
            w = (gx * dx + (1.0 - gx) * (1 - dx)) * (gy * dy + (1.0 - gy) * (1 - dy)) * (gz * dz + (1.0 - gz) * (1 - dz))
            ok = live & (jx >= 0) & (jx < nvox) & (jy >= 0) & (jy < nvox) & (jz >= 0) & (jz < nvox)
            off = ((jy * nvox + jx) * nvox + jz) * Q
            val = tl.load(vol + off[:, None] + ch[None, :], mask=ok[:, None] & cm, other=0.0)
            acc += w[:, None] * val
    tl.store(out + p[:, None] * Q + ch[None, :], acc * step, mask=pm[:, None] & (ch[None, :] < Q))


@triton.jit
def _back_kernel(rays, vol, view_of, rr, cc, NV, UV, AV, scan_of_view, chmask, P, nvox, nt, half, step,
                 Q: tl.constexpr, QP: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pm = p < P
    v, n0, n1, n2, b0, b1, b2, k0, k1 = _ray_setup(view_of, rr, cc, NV, UV, AV, p, pm, nvox, nt, half, step)
    ch = tl.arange(0, QP)
    cm = (tl.load(chmask + tl.load(scan_of_view + v, mask=pm, other=0)[:, None] * QP + ch[None, :]) != 0) & (ch[None, :] < Q)
    y_r = tl.load(rays + p[:, None] * Q + ch[None, :], mask=pm[:, None] & cm, other=0.0) * step
    ka, kb = _bounds(k0, k1)
    for k in range(ka, kb):
        t = k * step - half
        x = t * n0 + b0
        y = t * n1 + b1
        z = t * n2 + b2
        live = (k >= k0) & (k < k1)
        fx, fy, fz = tl.floor(x), tl.floor(y), tl.floor(z)
        gx, gy, gz = x - fx, y - fy, z - fz
        ix, iy, iz = fx.to(tl.int32), fy.to(tl.int32), fz.to(tl.int32)
        for d in tl.static_range(8):
            dx = d // 4
            dy = (d // 2) % 2
            dz = d % 2
            jx, jy, jz = ix + dx, iy + dy, iz + dz
            w = (gx * dx + (1.0 - gx) * (1 - dx)) * (gy * dy + (1.0 - gy) * (1 - dy)) * (gz * dz + (1.0 - gz) * (1 - dz))
            ok = live & (jx >= 0) & (jx < nvox) & (jy >= 0) & (jy < nvox) & (jz >= 0) & (jz < nvox) & (w != 0.0)
            off = ((jy * nvox + jx) * nvox + jz) * Q
            tl.atomic_add(vol + off[:, None] + ch[None, :], w[:, None] * y_r, mask=ok[:, None] & cm, sem="relaxed")


class FusedProjector:
    """The kept rays of a RaySubset (inner: a PixelProjector or SlabProjector) through the fused kernels; see the
    module docstring. Per kept ray it stores its view (int32) and its detector row and column coordinates
    (float32): 12 bytes, 0.28 GB at 512^3."""

    BLOCK = 64

    def geometry_key(self):
        """The RaySubset's: the same rays through the same geometry."""
        return self.rs.geometry_key()

    def __init__(self, rs):
        inner, idx = rs.inner, rs.idx
        self.rs, self.inner, self.idx, self.n, self.V, self.rays_per_view, self.P = rs, inner, idx, rs.n, rs.V, 1, rs.P
        dev, nb = inner.dev, inner.nb
        self.dev, self.step, self.half, self.nt = dev, float(inner.step), -float(inner.t[0]), len(inner.t)
        assert torch.allclose(inner.t, torch.arange(len(inner.t), device=dev) * inner.step - self.half)
        NV, UV, AV, scan_of_view, rows, cols, ray0 = [], [], [], [], [], [], []
        off, v0 = 0, 0
        for s, S in enumerate(inner.order):
            g = inner.geo[S]
            NV.append(g["n"]); UV.append(g["u"]); AV.append(g["a"][None].expand(g["V"], 3))
            scan_of_view += [s] * g["V"]
            ray0.append((off, v0, g)); off += g["V"] * nb * nb; v0 += g["V"]
        self.NV, self.UV, self.AV = (torch.cat(x).float().contiguous() for x in (NV, UV, AV))
        self.scan_of_view = torch.tensor(scan_of_view, device=dev, dtype=torch.int32)
        self.order = list(inner.order)
        gi = idx.long()
        view = torch.empty(len(gi), dtype=torch.int64, device=dev)
        r = torch.empty(len(gi), dtype=torch.float32, device=dev)
        c = torch.empty(len(gi), dtype=torch.float32, device=dev)
        for o, vs, g in ray0:                                                 # global ray -> (view, row i, col j)
            sel = (gi >= o) & (gi < o + g["V"] * nb * nb)
            loc = gi[sel] - o
            vv, ij = loc // (nb * nb), loc % (nb * nb)
            i, j = ij // nb, ij % nb
            view[sel] = vv + vs
            r[sel] = g["rows"][i, j].float()
            c[sel] = g["cols"][vv, i, j].float()
        # rays in their own order (view, row, column): a block's neighbouring lanes are neighbouring columns of one
        # row, whose samples meet neighbouring voxels (cache locality). Ordering by column and every other row instead
        # (no two lanes at one voxel in the back projection's atomics, one sample range per block) was 2.4x slower
        # forward and 1.2x slower back at 128^3 : locality matters more than atomic conflicts here.
        self.view_of, self.r, self.c = view.int().contiguous(), r.contiguous(), c.contiguous()
        self._masks = {}

    def weights(self):
        return self.inner.weights()[self.idx.cpu().numpy() // self.inner.rays_per_view]

    def with_q(self, Q):
        return self

    def _chmask(self, chans, Q):
        """(scans, QP) int8: 1 for the channels to compute ({scan: channel indices} or None: all)."""
        QP = triton.next_power_of_2(Q)
        key = (id(chans), Q)
        if key in self._masks and self._masks[key][0] is chans:              # (the dict kept: its id stays unique)
            return self._masks[key][1], QP
        m = torch.zeros(len(self.order), QP, dtype=torch.int8, device=self.dev)
        for s, S in enumerate(self.order):
            m[s, chans[S] if chans is not None else slice(0, Q)] = 1
        self._masks[key] = (chans, m)
        return m, QP

    def _args(self):
        return (self.view_of, self.r, self.c, self.NV, self.UV, self.AV, self.scan_of_view)

    def fwd_b(self, X, chans=None):
        """X (n, n, n, Q) branch layout -> (kept rays, Q)."""
        X = X.float().contiguous()
        Q = X.shape[-1]
        m, QP = self._chmask(chans, Q)
        out = torch.empty(len(self.r), Q, device=X.device, dtype=torch.float32)
        grid = (triton.cdiv(len(self.r), self.BLOCK),)
        _fwd_kernel[grid](X, out, *self._args(), m, len(self.r), self.n, self.nt, self.half, self.step,
                          Q=Q, QP=QP, BLOCK=self.BLOCK)
        return out

    def back_b(self, rays, chans=None):
        """rays (kept rays, Q) -> (n, n, n, Q) branch layout, the adjoint of fwd_b."""
        rays = rays.float().contiguous()
        Q = rays.shape[1]
        m, QP = self._chmask(chans, Q)
        out = torch.zeros(self.n, self.n, self.n, Q, device=rays.device, dtype=torch.float32)
        grid = (triton.cdiv(len(self.r), self.BLOCK),)
        _back_kernel[grid](rays, out, *self._args(), m, len(self.r), self.n, self.nt, self.half, self.step,
                           Q=Q, QP=QP, BLOCK=self.BLOCK)
        return out

    # RaySubset's interface (branch layout) and PixelProjector's sampler layout (1, Q, z, y, x)
    def fwd(self, vols, **kw):
        return self.fwd_b(vols, **kw).to(vols.dtype)

    def back(self, rays, **kw):
        return self.back_b(rays, **kw).to(rays.dtype)

    def fwd_m(self, vm, **kw):
        return self.fwd_b(vm[0].permute(2, 3, 1, 0), **kw)

    def back_m(self, rays, **kw):
        return self.back_b(rays, **kw).permute(3, 2, 0, 1)[None]
