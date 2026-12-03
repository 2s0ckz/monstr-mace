"""This module holds the parallel-beam projectors whose detector bins sit at given positions.

The projectors have the interface of TomoFit (mbirtorch.hsnt.strain.tomo).  A scan rotates about axis a (the
conventions are in resources/convention.json).  Its beam at angle t is n(t) = cos(sg t) e1 + sin(sg t) e2 with
e2 = a x e1.  The detector's column axis is u = a x n, and its rows run along -a.  A bin at (row r, column c) (voxel
units, centred, from data.py) is the ray {c u - r a + s n}.  The ray integrals use trilinear sampling every `step`
voxels (torch grid_sample), and the adjoint is exact.

TomoFit interface: fwd(vols (n, n, n, Q) in the branch layout (y, x, z)) -> rays (P, Q), with the rays ordered (scan,
view, row, column) and the scans in the order given; back(rays (P, Q)) -> (n, n, n, Q); n, V (all views),
rays_per_view, with_q.  weights() gives the (V, 6) longitudinal-ray-transform weights (xx, yy, zz, 2xy, 2yz, 2xz) of
each view's beam direction, in the branch's component order.

PixelProjector covers every detector bin.  SlabProjector is the same operator without the work that is exactly zero.
RaySubset restricts a projector to the rays the fit keeps.  fused_projector.FusedProjector is the same operator on the
kept rays as two Triton kernels; the solver uses it.
"""
import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

AX = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


class PixelProjector:
    def __init__(self, n, scans, conv, dev, half=None, step=1.0, chunk_points=1e7):
        """scans: {S: dict(ang (V,) radians, rows (nb, nb), cols (V, nb, nb))}, in ray order; conv: {S: (axis, (sign,
        e1 axis), sense[, (row flip, col flip)])}."""
        self.n, self.dev, self.step = n, dev, step
        half = (n - 1) / 2 * math.sqrt(3) + 1.0 if half is None else half    # the whole cube's diagonal
        self.t = torch.arange(-half, half + 1e-9, step, device=dev, dtype=torch.float32)
        self.order = list(scans)
        self.geo = {}
        nb = None
        for S in self.order:
            d = scans[S]
            a, e1, sg = conv[S][:3]
            fl = tuple(conv[S][3]) if len(conv[S]) > 3 else (1, 1)
            a, e1 = AX[a] * 1.0, np.sign(e1[0]) * AX[e1[1]]
            e2 = np.cross(a, e1)
            th = sg * np.asarray(d["ang"], float)
            nv = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
            uv = np.cross(a[None, :], nv)
            T = lambda v: torch.as_tensor(np.ascontiguousarray(v), device=dev, dtype=torch.float32)
            self.geo[S] = dict(n=T(nv), u=T(uv * fl[1]), a=T(a * fl[0]), V=len(th), rows=T(d["rows"]), cols=T(d["cols"]),
                               w=np.stack([nv[:, 0] ** 2, nv[:, 1] ** 2, nv[:, 2] ** 2, 2 * nv[:, 0] * nv[:, 1],
                                           2 * nv[:, 1] * nv[:, 2], 2 * nv[:, 0] * nv[:, 2]], 1))
            nb = d["rows"].shape[0] if nb is None else nb
            assert d["rows"].shape == (nb, nb) and d["cols"].shape == (len(th), nb, nb)
        self.nb = nb
        self.rays_per_view = nb * nb
        self.V = sum(g["V"] for g in self.geo.values())
        self.counts = [g["V"] * nb * nb for g in self.geo.values()]
        # chunks of at most chunk_points samples: whole views while one fits, else blocks of detector rows of one view
        # (a 512^2 view crossing a 384^3 volume has 1.7e8 samples); rays are (view, row, column)-ordered, so a chunk is a
        # contiguous run of rays
        per_view = nb * nb * len(self.t)
        self.chunks = []
        for S in self.order:
            V = self.geo[S]["V"]
            if per_view <= chunk_points:
                k = int(chunk_points // per_view)
                self.chunks += [(S, v0, min(v0 + k, V), 0, nb) for v0 in range(0, V, k)]
            else:
                rb = max(1, int(chunk_points // (nb * len(self.t))))
                self.chunks += [(S, v, v + 1, r0, min(r0 + rb, nb)) for v in range(V) for r0 in range(0, nb, rb)]

    def weights(self):
        return np.concatenate([self.geo[S]["w"] for S in self.order])

    def with_q(self, Q):
        return self                                                          # any number of stacked volumes

    def _grid(self, S, v0, v1, r0, r1):
        """The sample points of views v0:v1, detector rows r0:r1: (1, v, rows * nb, t, 3), normalized (x, y, z)."""
        g = self.geo[S]
        r, c = g["rows"][r0:r1], g["cols"][v0:v1, r0:r1]                      # (rb, nb), (v, rb, nb)
        p = self.t[None, None, None, :, None] * g["n"][v0:v1, None, None, None, :]          # (v, 1, 1, t, 3)
        p = p + c[..., None, None] * g["u"][v0:v1, None, None, None, :]                    # (v, rb, nb, t, 3)
        p -= r[None, :, :, None, None] * g["a"][None, None, None, None, :]
        p /= (self.n - 1) / 2
        return p.reshape(1, v1 - v0, (r1 - r0) * self.nb, len(self.t), 3)

    def _fwd_chunk(self, vol_m, ch):                                         # vol_m (1, Q, z, y, x) -> (Q, rays)
        out = F.grid_sample(vol_m, self._grid(*ch), mode="bilinear", padding_mode="zeros", align_corners=True)
        return out[0].sum(-1).reshape(vol_m.shape[1], -1) * self.step

    @staticmethod
    def _to_m(vols):                                                         # branch (y, x, z, Q) -> (1, Q, z, y, x)
        return vols.permute(3, 2, 0, 1)[None].contiguous()

    def _sizes(self):
        for ch in self.chunks:
            yield ch, (ch[2] - ch[1]) * (ch[4] - ch[3]) * self.nb

    def fwd(self, vols):
        return self.fwd_m(self._to_m(vols.float())).to(vols.dtype)            # (P, Q)

    def fwd_m(self, vm):
        """fwd of volumes already in the sampler's layout, vm (1, Q, z, y, x) float32 contiguous: no copy of them."""
        out = torch.empty(self.V * self.rays_per_view, vm.shape[1], device=self.dev, dtype=torch.float32)
        i = 0
        for ch, m in self._sizes():
            out[i:i + m] = self._fwd_chunk(vm, ch).T
            i += m
        return out

    def back(self, rays):
        return self.back_m(rays)[0].permute(2, 3, 1, 0).contiguous().to(rays.dtype)   # (Q, z, y, x) -> (y, x, z, Q)

    def back_m(self, rays):
        """The exact adjoint of fwd, in the sampler's layout (1, Q, z, y, x): each chunk's grid-sampler backward (with
        respect to the volume only) added into one volume; the backward kernel reads only the sample points and the rays
        (the volume argument gives the shape)."""
        Q, n = rays.shape[1], self.n
        out = torch.zeros(1, Q, n, n, n, device=self.dev, dtype=torch.float32)
        i = 0
        for ch, m in self._sizes():
            grid = self._grid(*ch)
            y = (rays[i:i + m].float().T * self.step).reshape(Q, grid.shape[1], grid.shape[2])
            i += m
            go = y[None, :, :, :, None].expand(1, Q, grid.shape[1], grid.shape[2], grid.shape[3])  # d(sum over t)
            gin, _ = torch.ops.aten.grid_sampler_3d_backward(go, out, grid, 0, 0, True, [True, False])
            out += gin
        return out


AXDIM = {0: 4, 1: 3, 2: 2}           # sample coordinate (x, y, z) -> volume dimension in the sampler layout (1, Q, z, y, x)


def _geometry_hash(*arrays):
    """A digest of arrays' values (tensors or numpy)."""
    h = hashlib.sha1()
    for x in arrays:
        x = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def _pixel_geometry_key(self):
    """The geometry's key (TomoFit tells by it whether the geometry changed): a digest of every scan's beam, detector
    axes and detector positions, and the sample points."""
    if getattr(self, "_gkey", None) is None:
        self._gkey = ("monstr-mace pixel", self.n, _geometry_hash(
            self.t, *[self.geo[S][k] for S in self.order for k in ("n", "u", "a", "rows", "cols")]))
    return self._gkey


PixelProjector.geometry_key = _pixel_geometry_key


class SlabProjector(PixelProjector):
    """PixelProjector's operator (same sample points t_k, trilinear rule, zero padding: every matrix entry the same up
    to float32 rounding of the sample coordinates) without the work that is exactly zero:

      rows:  a chunk is one view's block of detector rows holding at least one kept ray (`keep`, RaySubset.idx); the
             other rays' outputs are discarded by RaySubset and their inputs are zero.
      t:     a chunk samples only the t_k whose point lies within one voxel of the volume for some pixel of the chunk
             (every other sample has all 8 corners outside the volume: zero).
      slab:  a chunk works on the slab of planes along its scan's rotation axis that its rows cross (the beam n and the
             column axis u are perpendicular to the rotation axis a, so a detector row's samples all sit at axis
             coordinate -r a). PixelProjector's backward zero-fills and adds a whole Q n^3 volume per chunk (~17 TB of
             memory traffic per back projection at 512^3, 2,736 chunks); here a slab (~8% of the volume there).
      chans: fwd_m / back_m optionally take, per scan, the channels to compute; the others come out 0 in fwd_m and are
             taken as 0 in back_m (the data agent's strain channels whose view weights are exactly 0 for every view of
             a scan: the 3 components along the scan's rotation axis).

    Built from a PixelProjector (its geometry and chunk sizes); fwd, back, weights as PixelProjector's. The slabs are
    also the pieces of problem.ray_entries."""

    def __init__(self, base, keep=None, margin=1e-3):
        self.__dict__.update(base.__dict__)
        n, nb, nt = self.n, self.nb, len(self.t)
        half = -float(self.t[0])
        h = (n - 1) / 2 + 1 + margin                                          # |coordinate| < h: some corner inside
        rb = max(c[4] - c[3] for c in base.chunks)                            # rows per chunk: PixelProjector's
        kept = np.zeros(self.V * nb * nb, bool)
        kept[np.asarray(keep.cpu()) if keep is not None else slice(None)] = True
        self.slabs = []                                                       # (S, v, r0, r1, ray0, k0, k1, axis, lo, s)
        ray0 = 0
        for S in self.order:
            g = self.geo[S]
            a = g["a"].cpu().numpy()
            k_ax = int(np.argmax(np.abs(a)))
            assert np.count_nonzero(a) == 1, "the slab needs an axis-aligned rotation axis"
            ip = [i for i in range(3) if i != k_ax]                           # the two in-plane coordinates
            rows = g["rows"].cpu().numpy()
            for v in range(g["V"]):
                nv, uv, cols = g["n"][v].cpu().numpy(), g["u"][v].cpu().numpy(), g["cols"][v].cpu().numpy()
                off = ray0 + v * nb * nb
                live = kept[off:off + nb * nb].reshape(nb, nb).any(1)
                r = 0
                while r < nb:
                    if not live[r]:
                        r += 1
                        continue
                    r1 = r
                    while r1 < nb and live[r1] and r1 - r < rb:
                        r1 += 1
                    c = cols[r:r1].ravel()
                    lo_t, hi_t = np.full(c.shape, -np.inf), np.full(c.shape, np.inf)
                    for i in ip:                                              # |t n_i + c u_i| < h on both axes
                        if abs(nv[i]) < 1e-12:
                            out = np.abs(c * uv[i]) >= h
                            lo_t[out], hi_t[out] = np.inf, -np.inf
                            continue
                        e1, e2 = (-h - c * uv[i]) / nv[i], (h - c * uv[i]) / nv[i]
                        lo_t, hi_t = np.maximum(lo_t, np.minimum(e1, e2)), np.minimum(hi_t, np.maximum(e1, e2))
                    hit = lo_t < hi_t
                    if hit.any():
                        k0 = max(0, int(math.floor((lo_t[hit].min() + half) / self.step)) - 1)
                        k1 = min(nt, int(math.ceil((hi_t[hit].max() + half) / self.step)) + 2)
                        ix = -rows[r:r1].ravel() * a[k_ax] + (n - 1) / 2       # axis coordinate (voxel units)
                        lo, hi = max(0, int(math.floor(ix.min()))), min(n - 1, int(math.floor(ix.max())) + 1)
                        if hi >= lo:                                          # else: rows entirely outside the volume
                            if hi == lo:
                                lo, hi = (lo - 1, hi) if lo > 0 else (lo, hi + 1)
                            self.slabs.append((S, v, r, r1, off + r * nb, k0, k1, k_ax, lo, hi - lo + 1))
                    r = r1
            ray0 += g["V"] * nb * nb

    def _slab_grid(self, ch):
        """Sample points of slab chunk ch: (1, 1, rows * nb, k1 - k0, 3); the in-plane coordinates normalized over the
        volume as PixelProjector's, the rotation axis's over the slab [lo, lo + s)."""
        S, v, r0, r1, _, k0, k1, k_ax, lo, s = ch
        g, n = self.geo[S], self.n
        r, c = g["rows"][r0:r1], g["cols"][v, r0:r1]
        p = self.t[k0:k1][None, None, :, None] * g["n"][v][None, None, None, :]
        p = p + c[..., None, None] * g["u"][v][None, None, None, :]
        p = p - r[:, :, None, None] * g["a"][None, None, None, :]
        p = p / ((n - 1) / 2)
        p[..., k_ax] = ((p[..., k_ax] + 1) * ((n - 1) / 2) - lo) / ((s - 1) / 2) - 1
        return p.reshape(1, 1, (r1 - r0) * self.nb, k1 - k0, 3)

    def fwd_m(self, vm, chans=None):
        """vm (1, Q, z, y, x) float32 -> rays (V * rays_per_view, Q); chans {scan: channel indices} or None (all);
        rays of skipped rows, and channels not computed, are 0."""
        out = torch.zeros(self.V * self.rays_per_view, vm.shape[1], device=vm.device, dtype=torch.float32)
        for ch in self.slabs:
            S, v, r0, r1, i0, k0, k1, k_ax, lo, s = ch
            sl = vm.narrow(AXDIM[k_ax], lo, s)
            if chans is not None:
                sl = sl.index_select(1, chans[S])
            y = F.grid_sample(sl, self._slab_grid(ch), mode="bilinear", padding_mode="zeros", align_corners=True)
            y = y[0, :, 0].sum(-1).T * self.step                              # (rays, channels)
            m = (r1 - r0) * self.nb
            if chans is None:
                out[i0:i0 + m] = y
            else:
                out[i0:i0 + m].index_copy_(1, chans[S], y)
        return out

    def back_m(self, rays, chans=None):
        """The adjoint of fwd_m, (1, Q, z, y, x): each chunk's grid-sampler backward on its slab (the volume argument
        only gives the shape: a stride-0 placeholder), added into that slab."""
        Q, n = rays.shape[1], self.n
        out = torch.zeros(1, Q, n, n, n, device=rays.device, dtype=torch.float32)
        for ch in self.slabs:
            S, v, r0, r1, i0, k0, k1, k_ax, lo, s = ch
            m = (r1 - r0) * self.nb
            y = rays[i0:i0 + m].float().T * self.step                         # (Q, rays)
            if chans is not None:
                y = y.index_select(0, chans[S])
            q = y.shape[0]
            sl = out.narrow(AXDIM[k_ax], lo, s)
            shape = list(sl.shape)
            shape[1] = q
            go = y[None, :, None, :, None].expand(1, q, 1, m, k1 - k0)
            gin, _ = torch.ops.aten.grid_sampler_3d_backward(go, sl.new_zeros(()).expand(shape), self._slab_grid(ch),
                                                             0, 0, True, [True, False])
            if chans is None:
                sl += gin
            else:
                sl.index_add_(1, chans[S], gin)
        return out


class RaySubset:
    """A projector restricted to the rays idx, with the interface TomoFit uses. Each kept ray is presented as its own
    view (rays_per_view 1) carrying its view's strain weights, so TomoFit's per-ray weights come out right."""

    def __init__(self, inner, idx):
        self.inner, self.idx = inner, idx
        self.n, self.V, self.rays_per_view = inner.n, len(idx), 1
        self.P = inner.V * inner.rays_per_view

    def weights(self):
        return self.inner.weights()[self.idx.cpu().numpy() // self.inner.rays_per_view]

    def geometry_key(self):
        """The inner projector's geometry and the kept rays."""
        if getattr(self, "_gkey", None) is None:
            self._gkey = ("subset", self.inner.geometry_key(), _geometry_hash(self.idx))
        return self._gkey

    def with_q(self, Q):
        return self

    def fwd(self, vols):
        return self.inner.fwd(vols)[self.idx]

    def back(self, rays):
        full = torch.zeros(self.P, rays.shape[1], device=rays.device, dtype=rays.dtype)
        return self.inner.back(full.index_copy_(0, self.idx, rays))

    def fwd_m(self, vm, **kw):                                                # kw: the inner projector's options
        return self.inner.fwd_m(vm, **kw)[self.idx]

    def back_m(self, rays, **kw):
        full = torch.zeros(self.P, rays.shape[1], device=rays.device, dtype=torch.float32)
        return self.inner.back_m(full.index_copy_(0, self.idx, rays.float()), **kw)
