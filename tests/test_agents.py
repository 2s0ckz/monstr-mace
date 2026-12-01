"""The MACE agents solve their proximal problems: the data agent reaches the exact minimizer of its quadratic and the
strain agent's preconditioned CG the exact prox (both checked against dense solves on small problems), and the
density agent's output is nonnegative and tends to its input as the proximal weight grows."""
import torch

from monstr_mace.constraint import Constraints
from monstr_mace.mace import DataAgentVCD, DensityAgent, ProjectorOps, StrainAgent
from monstr_mace.problem import ray_entries
from monstr_mace.staggered import inc, inc_T, to_centres

from conftest import make_projectors
from test_constraint import box, dense

N_DATA = 6                                 # the data agent's test volume (7 N^3 unknowns, solved densely)


def _dense_B(fused, w, V0, E0):
    """The data's linear map: x = (V_j, E_j at the cell) per voxel (7 N^3, voxel-major) -> (W_p, U_p) (2 P, ray-major),
    linearized at V0 (n, n, n), E0 at the cells (n, n, n, 6)."""
    n, P = fused.n, fused.V
    A = torch.zeros(P, n ** 3, dtype=torch.float64, device="cuda")
    for r, v, a in ray_entries(fused):
        A.index_put_((r, v), a.double(), accumulate=True)
    V0f, E0f, w = V0.reshape(-1).double(), E0.reshape(-1, 6).double(), w.double()
    B = torch.zeros(2 * P, 7 * n ** 3, dtype=torch.float64, device="cuda")
    B[0::2, 0::7] = A                                                          # W = A V
    B[1::2, 0::7] = A * (w @ E0f.T)                                            # U: sum_c w_pc A_pj E0_jc V_j
    for c in range(6):
        B[1::2, 1 + c::7] = A * w[:, c:c + 1] * V0f[None, :]                   # U: w_pc A_pj V0_j E_jc
    return B


def test_data_agent_reaches_its_minimizer():
    """The agent's point against a dense solve of its quadratic; the data see the strain at the cells, so its B is
    _dense_B (I (+) to_centres)."""
    n = N_DATA
    _, _, _, fused = make_projectors(n, views=6)
    P, N = fused.V, n ** 3
    torch.manual_seed(0)
    w = torch.as_tensor(fused.weights(), device="cuda", dtype=torch.float32)
    V0 = 0.5 + torch.rand(n, n, n, device="cuda")
    E0 = 1e-3 * torch.randn(6, n, n, n, device="cuda")
    g = torch.randn(P, 2, device="cuda")
    L = torch.randn(P, 2, 2, device="cuda")
    F = L @ L.transpose(1, 2) + 0.1 * torch.eye(2, device="cuda")
    lamV, lamE, damp = 0.5 + torch.rand(n, n, n, device="cuda"), 2.0, 0.1
    vV, vE = V0 + 0.1 * torch.randn_like(V0), E0 + 1e-3 * torch.randn_like(E0)
    agent = DataAgentVCD(ProjectorOps(fused), w, n, sweeps=600)
    agent.relinearize(V0, E0, g.clone(), F)                                     # (the agent keeps g and updates it)
    Hd = torch.cat([agent.HdV.reshape(-1), agent.HdE.reshape(-1)]).double()
    agent.set_prox(lamV, lamE, damp)
    xV, xE = agent(vV, vE)
    x = torch.cat([xV.reshape(-1), xE.reshape(-1)]).double()
    # x = (V (N), E staggered (6 N)) -> per voxel (V_j, E_j at the cell)
    Tc = dense(lambda e: to_centres(e), (6, n, n, n))
    M = torch.zeros(7 * N, 7 * N, dtype=torch.float64, device="cuda")
    M[0::7, :N] = torch.eye(N, dtype=torch.float64, device="cuda")
    for c in range(6):
        M[1 + c::7, N:] = Tc[c * N:(c + 1) * N]
    B = _dense_B(fused, w, V0, to_centres(E0).permute(1, 2, 3, 0)) @ M
    Fb = torch.block_diag(*F.double())
    lam = torch.cat([lamV.reshape(-1), torch.full((6 * N,), lamE, device="cuda")]).double()
    x0 = torch.cat([V0.reshape(-1), E0.reshape(-1)]).double()
    v = torch.cat([vV.reshape(-1), vE.reshape(-1)]).double()
    H = B.T @ Fb @ B + torch.diag(lam + damp * Hd)
    x_star = x0 + torch.linalg.solve(H, -(B.T @ g.double().reshape(-1)) - lam * (x0 - v))
    assert float((x - x_star).norm() / (x_star - x0).norm()) < 1e-3
    # the agent's running ray gradient s = g + F B (x - x0)
    s = g.double().reshape(-1) + Fb @ (B @ (x - x0))
    assert float((agent.s.double().reshape(-1) - s).norm() / s.norm()) < 1e-3


def test_strain_agent_is_exact():
    """The prox against a dense solve, with the incompatibility's rows inside a box."""
    n, s, lam_E, lam = 8, 0.7, 0.3, 2.0
    torch.manual_seed(1)
    agent = StrainAgent(Constraints(box(n, 1, 7), "cuda"), s, lam_E)
    agent.RTOL = 1e-7
    v = torch.randn(6, n, n, n, device="cuda")
    out = agent(v, lam)
    K = dense(lambda e: inc_T(inc(e) * agent.rows.double() * agent.W.double()), (6, n, n, n))
    A = (2 * lam_E + lam) * torch.eye(6 * n ** 3, dtype=torch.float64, device="cuda") + s * K
    ref = torch.linalg.solve(A, lam * v.double().reshape(-1)).reshape(6, n, n, n)
    assert float((out.double() - ref).abs().max()) < 1e-4 * float(ref.abs().max())


def test_density_agent():
    n = 8
    torch.manual_seed(2)
    v = torch.rand(n, n, n, device="cuda") - 0.2
    out = DensityAgent(n, sigma=0.2, iters=2, dev="cuda")(v, torch.full_like(v, 1.0))
    assert float(out.min()) >= 0.0
    far = DensityAgent(n, sigma=0.2, iters=2, dev="cuda")(v, torch.full_like(v, 1e8))   # the prior is negligible
    assert float((far - v.clamp_min(0)).abs().max()) < 1e-4
