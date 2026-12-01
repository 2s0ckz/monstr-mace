"""This module runs a constant-coefficient periodic stencil as one Triton kernel.

The staggered grid's difference operators (staggered.inc, inc_T, div, div_T) are loops of shifts and differences:
some 100 elementwise passes over the arrays, each a kernel launch with its own temporaries.  Each is a fixed linear
map from m_in fields to m_out fields that is translation invariant with reach one voxel, so

    y[c](x) = sum over terms (c, ci, d, a) of  a * x[ci](x + d)      (d in {-1, 0, 1}^3, periodic wrap)

Stencil.of(op, m_in, m_out) reads the terms off the PyTorch operator itself (its response to a unit impulse in each
input field on a 5^3 grid), so the operator stays the definition and the kernel can't drift from it.  One kernel
launch computes all the output fields: each program takes a block of voxels of one output field and sums its terms,
reading the inputs once per term (L2-cached neighbours).  Off the GPU the operator itself runs.
"""
import itertools

import torch
import triton
import triton.language as tl

BLOCK = 512


@triton.jit
def _stencil_kernel(x_ptr, y_ptr, start_ptr, ci_ptr, d0_ptr, d1_ptr, d2_ptr, coef_ptr, n0, n1, n2,
                    BLOCK: tl.constexpr):
    c = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    N = n0 * n1 * n2
    m = offs < N
    i0 = offs // (n1 * n2)
    rem = offs % (n1 * n2)
    i1 = rem // n2
    i2 = rem % n2
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    t0 = tl.load(start_ptr + c)
    t1 = tl.load(start_ptr + c + 1)
    for t in range(t0, t1):
        ci = tl.load(ci_ptr + t)
        j0 = (i0 + tl.load(d0_ptr + t) + n0) % n0
        j1 = (i1 + tl.load(d1_ptr + t) + n1) % n1
        j2 = (i2 + tl.load(d2_ptr + t) + n2) % n2
        acc += tl.load(coef_ptr + t) * tl.load(x_ptr + ci * N + (j0 * n1 + j1) * n2 + j2, mask=m, other=0.0)
    tl.store(y_ptr + c * N + offs, acc, mask=m)


class Stencil:
    """op: a linear, translation-invariant map (m_in, n0, n1, n2) -> (m_out, n0, n1, n2) of reach one voxel."""

    _cache = {}

    def __init__(self, op, m_in, m_out, dev):
        self.op, self.m_in, self.m_out = op, m_in, m_out
        n = 5
        terms = []
        for ci in range(m_in):
            e = torch.zeros(m_in, n, n, n, dtype=torch.float64)
            e[ci, 0, 0, 0] = 1.0
            r = op(e)                                        # y(p) for x = the impulse at 0: the term with d = -p
            for c in range(m_out):
                for p in itertools.product(range(n), repeat=3):
                    a = float(r[c][p])
                    if a != 0.0:
                        d = [-(q if q <= n // 2 else q - n) for q in p]
                        assert max(abs(v) for v in d) <= 1, "the stencil reaches beyond one voxel"
                        terms.append((c, ci, *d, a))
        terms.sort()
        self.n_terms = len(terms)
        start = [0] * (m_out + 1)
        for t in terms:
            start[t[0] + 1] += 1
        for c in range(m_out):
            start[c + 1] += start[c]
        col = lambda k, dt: torch.tensor([t[k] for t in terms], dtype=dt, device=dev)
        self.start = torch.tensor(start, dtype=torch.int32, device=dev)
        self.ci, self.d0, self.d1, self.d2 = (col(k, torch.int32) for k in (1, 2, 3, 4))
        self.coef = col(5, torch.float32)

    @classmethod
    def of(cls, op, m_in, m_out, dev):
        key = (op, m_in, m_out, str(dev))
        if key not in cls._cache:
            cls._cache[key] = cls(op, m_in, m_out, dev)
        return cls._cache[key]

    def __call__(self, x):
        if not x.is_cuda or x.dtype != torch.float32:
            return self.op(x)
        x = x.contiguous()
        n0, n1, n2 = x.shape[1:]
        y = torch.empty((self.m_out, n0, n1, n2), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(n0 * n1 * n2, BLOCK), self.m_out)
        _stencil_kernel[grid](x, y, self.start, self.ci, self.d0, self.d1, self.d2, self.coef, n0, n1, n2, BLOCK=BLOCK)
        return y
