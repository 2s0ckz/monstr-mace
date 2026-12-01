"""The staggered grid and the constraint: the operators are adjoint pairs and form an exact complex, G is the discrete
principle of virtual work, the projection is feasible, idempotent and orthogonal with zero mean stress and an exact
warm start, and the incompatibility's inside rows characterize compatibility exactly (the discrete Saint-Venant
theorem), and the Triton stencils compute the same operators."""
import numpy as np
import torch

from monstr_mace.constraint import Constraints
from monstr_mace.staggered import NORM_W, inc, inc_rows, inc_T, symgrad, to_centres, to_centres_T

DEV = "cuda"


def box(n, lo, hi):
    """Stiffness weights: 1 on a box (sides hi - lo, hi - lo - 1, hi - lo), 0 elsewhere."""
    w = torch.zeros(n, n, n, device=DEV)
    w[lo:hi, lo:hi - 1, lo + 1:hi] = 1.0
    return w


def dense(op, shape):
    """The matrix of a linear map on fields of the given shape (float64, columns from unit vectors)."""
    N = int(np.prod(shape))
    eye = torch.eye(N, dtype=torch.float64, device=DEV)
    return torch.stack([op(eye[j].reshape(shape)).reshape(-1) for j in range(N)], 1)


def _ip(a, b):
    return float((a.double() * b.double()).sum())


def test_adjoints_exact_complex_and_virtual_work():
    n = 10
    torch.manual_seed(0)
    con = Constraints(box(n, 2, 8) * (0.5 + 0.5 * torch.rand(n, n, n, device=DEV)), DEV)
    E, Z = torch.randn(6, n, n, n, device=DEV), torch.randn(6, n, n, n, device=DEV)
    f, u = torch.randn(3, n, n, n, device=DEV), torch.randn(3, n, n, n, device=DEV)
    for a, b, ta, tb in [(inc(E), Z, E, inc_T(Z)), (to_centres(E), Z, E, to_centres_T(Z)), (con.G(E), f, E, con.GT(f))]:
        assert abs(_ip(a, b) - _ip(ta, tb)) < 1e-4 * float(a.norm() * b.norm())
    assert float(inc(symgrad(u)).abs().max()) < 1e-4 * float(u.abs().max())      # inc symgrad = 0 (float32 rounding)
    # virtual work: <G E, u> = -sum_c NORM_W_c <w C E, symgrad u>_c (a shear is two tensor entries)
    S = con.wl * con._C(E)
    W = torch.tensor(NORM_W, device=DEV)[:, None, None, None]
    assert abs(_ip(con.G(E), u) + _ip(W * S, symgrad(u))) < 1e-4 * abs(_ip(con.G(E), u))


def test_projection():
    n = 16
    torch.manual_seed(1)
    con = Constraints(box(n, 3, 13), DEV)
    v, q0 = (1e-3 * torch.randn(6, n, n, n, device=DEV) for _ in range(2))
    p, z, k = con.project(v)
    assert 0 < k < con.maxiter
    assert float(p[con.M == 0].abs().max()) == 0.0
    assert float(con.G(p).norm()) < 1e-5 * con.gain * float(p.norm())
    S = (con.wl * con._C(p)).double()                                          # zero mean stress, with no rows of its own
    assert float(S.sum((1, 2, 3)).abs().max()) < 1e-4 * float(S.abs().sum((1, 2, 3)).max())
    pp, _, _ = con.project(p)
    assert float((pp - p).norm() / p.norm()) < 1e-4
    q, _, _ = con.project(q0)                                                  # v - P v is orthogonal to S
    assert abs(_ip(v - p, q)) < 1e-4 * float(v.norm() * q.norm())
    again, _, k_again = con.project(v, z)                                      # from its own dual: nothing to do
    assert k_again <= 1 and float((again - p).norm() / p.norm()) < 1e-4


def test_inside_rows_are_exactly_compatibility():
    """On a simply connected support the strains that the inside rows' incompatibility annihilates are exactly those of
    a displacement (dim kernel = rank of symgrad there), and no strain in equilibrium escapes the prior."""
    n = 8
    con = Constraints(box(n, 2, 7), DEV)
    act = con.M.reshape(-1) > 0
    Inc = dense(lambda e: inc(e), (6, n, n, n))
    rows = (inc_rows(con.M).reshape(-1) > 0) & (Inc.abs().sum(1) > 0)
    assert float(Inc[rows][:, ~act].abs().max()) == 0                          # no row reads a strain off the material
    rank = lambda A: int(torch.linalg.matrix_rank(A, atol=1e-9))
    compatible = rank(dense(lambda u: symgrad(u), (3, n, n, n))[act])
    assert int(act.sum()) - rank(Inc[rows][:, act]) == compatible
    G = dense(lambda e: con.G(e.float() * con.M).double(), (6, n, n, n))[:, act]
    assert rank(torch.cat([Inc[rows][:, act], G])) == int(act.sum())


def test_stencil_kernels_equal_the_operators():
    """The Triton stencils (stencil.Stencil) compute the staggered operators they were read from, on a cubic and a
    non-cubic grid."""
    from monstr_mace.staggered import div, div_T
    from monstr_mace.stencil import Stencil
    torch.manual_seed(3)
    for op, m_in, m_out in ((inc, 6, 6), (inc_T, 6, 6), (div, 6, 3), (div_T, 3, 6)):
        st = Stencil.of(op, m_in, m_out, DEV)
        for shape in ((12, 12, 12), (7, 9, 11)):
            x = torch.randn(m_in, *shape, device=DEV)
            ref = op(x)
            assert float((st(x) - ref).abs().max()) < 1e-5 * float(ref.abs().max())
