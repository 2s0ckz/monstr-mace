"""The projectors compute one operator: PixelProjector, SlabProjector and FusedProjector agree, each back projection is
the adjoint of its forward projection, and problem.ray_entries lists that operator's matrix entries."""
import torch

from monstr_mace.problem import ray_entries

from conftest import N

REL = 1e-5                                 # float32 agreement between implementations of one operator


def rel(a, b):
    return float((a - b).norm() / b.norm())


def test_slab_and_fused_equal_pixel(projectors):
    pix, idx, slab, fused = projectors
    torch.manual_seed(0)
    X = torch.rand(N, N, N, 3, device="cuda")
    ref = pix.fwd(X)[idx]
    assert rel(slab.fwd(X), ref) < REL
    assert rel(fused.fwd_b(X), ref) < REL
    Y = torch.rand(len(idx), 3, device="cuda")
    full = torch.zeros(pix.V * pix.rays_per_view, 3, device="cuda").index_copy_(0, idx, Y)
    ref = pix.back(full)
    assert rel(slab.back(Y), ref) < REL
    assert rel(fused.back_b(Y), ref) < REL


def test_adjoint(projectors):
    pix, idx, slab, fused = projectors
    torch.manual_seed(1)
    X = torch.rand(N, N, N, 2, device="cuda", dtype=torch.float32)
    Y = torch.rand(len(idx), 2, device="cuda", dtype=torch.float32)
    for p in (slab, fused):
        lhs = float((p.fwd(X).double() * Y.double()).sum())
        rhs = float((X.double() * p.back(Y).double()).sum())
        assert abs(lhs - rhs) < REL * abs(lhs)


def test_ray_entries_are_the_operator(projectors):
    pix, idx, slab, fused = projectors
    torch.manual_seed(2)
    x = torch.rand(N, N, N, 1, device="cuda")
    y = torch.zeros(len(idx), device="cuda", dtype=torch.float64)
    for r, v, a in ray_entries(fused):
        y.index_add_(0, r, a.double() * x.reshape(-1)[v].double())
    assert rel(y.float(), fused.fwd_b(x)[:, 0]) < REL
