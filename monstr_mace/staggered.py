"""This module holds the staggered grid (MAC / Virieux) on which the strain lives, and its difference operators.

Arrays are (n, n, n) in the branch layout (array axes y, x, z), periodic (the support sits well inside the crop, so the
wrap never touches it).  Each field sits half a voxel off the cell centres along a set of array axes; index i of a
field offset along an axis holds the value at i + 1/2 there.
  normal strains eps_xx, eps_yy, eps_zz   at the cell centres
  shears eps_xy, eps_yz, eps_zx            on the cell edges (eps_xy on the z-edges, ...; tensor shears)
  displacement and force component a       on the faces normal to a
A difference along an axis moves a field between offset 0 and 1/2 there: forward (x[i+1] - x[i]) from 0 to 1/2,
backward (x[i] - x[i-1]) from 1/2 to 0.  These commute, so the discrete complex is exact: inc(symgrad(u)) = 0 for every
displacement u, to rounding.  The constraint (constraint.py) is div(w C E) = 0 at the faces; the strain prior
(mace.StrainAgent) is the incompatibility inc E = curl curl^T E over the rows inside the material (inc_rows).
"""
import itertools

import numpy as np
import torch

PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]     # tensor indices (x = 0, y = 1, z = 2): xx yy zz xy yz zx
COMP = {p: c for c, p in enumerate(PAIRS)} | {(b, a): c for c, (a, b) in enumerate(PAIRS)}
AX = (1, 0, 2)                                               # the array axis of x, y, z
NORM_W = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)                      # |inc E|^2 of a symmetric tensor: shears count twice


def offsets(c):
    """The array axes along which strain component c sits half a voxel off the centres."""
    a, b = PAIRS[c]
    return frozenset() if a == b else frozenset((AX[a], AX[b]))


def _moved(off, k):
    """The offsets of d/dx_k of a field with offsets off."""
    return off ^ {AX[k]}


def D(x, k, off):
    """d/dx_k of a field with offsets off (array axes); returns (the derivative, its offsets)."""
    ax = AX[k]
    if ax in off:                                            # 1/2 -> 0: backward difference
        return x - torch.roll(x, 1, ax), _moved(off, k)
    return torch.roll(x, -1, ax) - x, _moved(off, k)         # 0 -> 1/2: forward difference


def D_T(y, k, off_in):
    """The transpose of D(., k, off_in), applied to y (which has D's output offsets)."""
    ax = AX[k]
    if ax in off_in:
        return y - torch.roll(y, -1, ax)
    return torch.roll(y, 1, ax) - y


def _absD(x, k, off):
    """D with its coefficients' absolute values: where D(., k, off) reads x."""
    ax = AX[k]
    return x + torch.roll(x, 1, ax) if ax in off else torch.roll(x, -1, ax) + x


def _levi(i, j, k):
    return int(np.sign(np.linalg.det(np.eye(3)[[i, j, k]]))) if len({i, j, k}) == 3 else 0


def _inc_terms():
    """(out component, in component, k, l, coefficient): (inc E)_ij = sum e_ikm e_jln d_k d_l E_mn."""
    acc = {}
    for c, (i, j) in enumerate(PAIRS):
        for k, l, m, n in itertools.product(range(3), repeat=4):
            v = _levi(i, k, m) * _levi(j, l, n)
            if v:
                key = (c, COMP[(m, n)], k, l)
                acc[key] = acc.get(key, 0) + v
    return [(c, ci, k, l, float(v)) for (c, ci, k, l), v in acc.items() if v]


INC_TERMS = _inc_terms()


def inc(E):
    """The incompatibility of the strain E (6, n, n, n), staggered like the strain."""
    out = torch.zeros_like(E)
    for c, ci, k, l, v in INC_TERMS:
        y, o = D(E[ci], l, offsets(ci))
        out[c] += v * D(y, k, o)[0]
    return out


def inc_T(Z):
    """The transpose of inc."""
    out = torch.zeros_like(Z)
    for c, ci, k, l, v in INC_TERMS:
        out[ci] += v * D_T(D_T(Z[c], k, _moved(offsets(ci), l)), l, offsets(ci))
    return out


def inc_rows(M):
    """The incompatibility rows (6, n, n, n) whose stencil touches only active strain unknowns (M (6, n, n, n), 1 where
    the strain is in the material): the rows that take no difference across the surface."""
    reach = torch.zeros_like(M)                              # each row's footprint on the inactive unknowns
    for c, ci, k, l, v in INC_TERMS:
        reach[c] += _absD(_absD(1 - M[ci], l, offsets(ci)), k, _moved(offsets(ci), l))
    return (reach == 0).float()


def div(S):
    """The divergence of a stress S (6, n, n, n), at the faces (3, n, n, n): f_a = sum_b d_b S_ab."""
    f = torch.zeros((3,) + S.shape[1:], device=S.device, dtype=S.dtype)
    for a in range(3):
        for b in range(3):
            c = COMP[(a, b)]
            f[a] += D(S[c], b, offsets(c))[0]
    return f


def div_T(f):
    """The transpose of div."""
    T = torch.zeros((6,) + f.shape[1:], device=f.device, dtype=f.dtype)
    for a in range(3):
        for b in range(3):
            c = COMP[(a, b)]
            T[c] += D_T(f[a], b, offsets(c))
    return T


def symgrad(u):
    """The strain (6, n, n, n) of a face displacement u (3, n, n, n)."""
    E = torch.zeros((6,) + u.shape[1:], device=u.device, dtype=u.dtype)
    for c, (a, b) in enumerate(PAIRS):
        if a == b:
            E[c] = D(u[a], a, frozenset({AX[a]}))[0]
        else:
            E[c] = 0.5 * (D(u[a], b, frozenset({AX[a]}))[0] + D(u[b], a, frozenset({AX[b]}))[0])
    return E


def _edge_mean(x, a, b, s):
    """The mean of x over the four cells (s = -1) or edges (s = +1) around each edge (cell) in the plane of axes a, b."""
    return 0.25 * (x + torch.roll(x, s, a) + torch.roll(x, s, b) + torch.roll(torch.roll(x, s, a), s, b))


def edge_weights(w):
    """The stiffness weight at each strain component's location (6, n, n, n): the cell's for the normal components,
    the mean of the four cells around the edge for the shears."""
    return torch.stack([w if not offsets(c) else _edge_mean(w, *sorted(offsets(c)), -1) for c in range(6)])


def to_centres(E):
    """The strain at the cell centres (6, n, n, n): each shear the mean of its four edges."""
    out = E.clone()
    for c in range(3, 6):
        out[c] = _edge_mean(E[c], *sorted(offsets(c)), 1)
    return out


def to_centres_T(G):
    """The transpose of to_centres."""
    out = G.clone()
    for c in range(3, 6):
        out[c] = _edge_mean(G[c], *sorted(offsets(c)), -1)
    return out


def _tri(m):
    """The upper triangle of an m x m matrix, (a, b) with a <= b: a Hermitian matrix is stored as these entries."""
    return [(a, b) for a in range(m) for b in range(a, m)]


def _symbol(apply, m, n, dev):
    """The periodic symbol of a symmetric translation-invariant operator on m fields, from impulses: per frequency a
    Hermitian m x m matrix, stored as its upper triangle (len(_tri(m)), n, n, n // 2 + 1)."""
    tri = _tri(m)
    S = torch.zeros(len(tri), n, n, n // 2 + 1, dtype=torch.complex64, device=dev)
    for b in range(m):
        e = torch.zeros(m, n, n, n, device=dev)
        e[b, 0, 0, 0] = 1.0
        r = apply(e)
        for q, (i, j) in enumerate(tri):
            if j == b:
                S[q] = torch.fft.rfftn(r[i])
    return S


def _inverse(S, m, shift):
    """(S + shift I)^-1 per frequency, in place in S's packed storage: slab by slab, unpacked in double precision."""
    tri = _tri(m)
    eye = torch.eye(m, device=S.device, dtype=torch.complex128)
    for k in range(S.shape[1]):
        full = torch.empty(S.shape[2:] + (m, m), device=S.device, dtype=torch.complex128)
        for q, (i, j) in enumerate(tri):
            full[..., i, j] = S[q, k]
            full[..., j, i] = S[q, k].conj()
        inv = torch.linalg.inv(full + shift * eye)
        for q, (i, j) in enumerate(tri):
            S[q, k] = inv[..., i, j].to(torch.complex64)
    return S


def _apply_symbol(P, r):
    """The packed Hermitian symbol P applied to the fields r (m, n, n, n) through the FFT, one matrix entry at a time
    (no full m x m array per frequency)."""
    m = r.shape[0]
    R = torch.fft.rfftn(r, dim=(1, 2, 3))                     # all fields in one batched transform
    X = torch.zeros_like(R)
    for q, (i, j) in enumerate(_tri(m)):
        X[i].addcmul_(P[q], R[j])
        if i != j:
            X[j].addcmul_(P[q].conj(), R[i])
    del R
    return torch.fft.irfftn(X, s=r.shape[1:], dim=(1, 2, 3))
