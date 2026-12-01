"""The projection onto the constraint set is feasible, idempotent and orthogonal, and a warm start gives the same
result."""
import numpy as np
import torch

from monstr_mace.constraint import NU, Constraints

N = 16


def _setup():
    mask = np.zeros((N, N, N), bool)
    mask[3:13, 4:12, 3:12] = True                                             # a box, MONSTR frame (z, y, x)
    con = Constraints(mask, NU, "cuda")
    torch.manual_seed(0)
    v, w = (torch.randn(N, N, N, 6, device="cuda") * 1e-3 for _ in range(2))
    return con, torch.as_tensor(mask.transpose(1, 2, 0), device="cuda"), v, w


def _residual(con, E):                                                       # ||G E|| / (||G|| ||E||)
    eq, tr = con.G(con.crop(E.permute(3, 2, 0, 1)) * con.M)
    return float(torch.sqrt((eq ** 2).sum() + (tr ** 2).sum()) / (con.gain * E.norm()))


def test_feasible_and_zero_off_support():
    con, mask_b, v, _ = _setup()
    p, _, k = con.project(v)
    assert 0 < k < con.maxiter
    assert float(p[~mask_b].abs().max()) == 0.0
    assert _residual(con, p) < 1e-5


def test_idempotent_and_orthogonal():
    con, _, v, w = _setup()
    p, _, _ = con.project(v)
    pp, _, _ = con.project(p)
    assert float((pp - p).norm() / p.norm()) < 1e-4
    q, _, _ = con.project(w)                                                   # v - P v is orthogonal to S
    assert abs(float(((v - p).double() * q.double()).sum())) < 1e-4 * float(v.norm() * q.norm())


def test_warm_start():
    con, _, v, w = _setup()
    _, z, _ = con.project(w)
    cold, _, k_cold = con.project(v)
    warm, _, k_warm = con.project(v, tuple(x.clone() for x in z))
    assert float((warm - cold).norm() / cold.norm()) < 1e-4
    _, z_v, _ = con.project(v)
    again, _, k_again = con.project(v, z_v)                                    # from its own dual: nothing to do
    assert k_again <= 1 and float((again - cold).norm() / cold.norm()) < 1e-4
