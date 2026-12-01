"""The MACE agents solve their proximal problems: the data agent reaches the exact minimizer of its quadratic (checked
against a dense solve on a small problem), the strain agent's eigenbasis solve equals a dense solve, and the density
agent's output is nonnegative and tends to its input as the proximal weight grows."""
import numpy as np
import torch

from monstr_mace.mace import DataAgentVCD, DensityAgent, ProjectorOps, StrainAgent
from monstr_mace.problem import ray_entries

from conftest import make_projectors

N_DATA = 6                                 # the data agent's test volume (7 N^3 unknowns, solved densely)


def _dense_B(fused, w, V0, E0):
    """The data agent's linear map B: x = (V_j, E_j) per voxel (7 N^3, voxel-major) -> (W_p, U_p) (2 P, ray-major)."""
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
    _, _, _, fused = make_projectors(N_DATA, views=6)
    n, P = N_DATA, fused.V
    torch.manual_seed(0)
    w = torch.as_tensor(fused.weights(), device="cuda", dtype=torch.float32)
    V0 = 0.5 + torch.rand(n, n, n, device="cuda")
    E0 = 1e-3 * torch.randn(n, n, n, 6, device="cuda")
    g = torch.randn(P, 2, device="cuda")
    L = torch.randn(P, 2, 2, device="cuda")
    F = L @ L.transpose(1, 2) + 0.1 * torch.eye(2, device="cuda")
    lamV, lamE, damp = 0.5 + torch.rand(n, n, n, device="cuda"), 2.0, 0.1
    vV, vE = V0 + 0.1 * torch.randn_like(V0), E0 + 1e-3 * torch.randn_like(E0)
    agent = DataAgentVCD(ProjectorOps(fused), w, n, sweeps=400)
    agent.relinearize(V0, E0, g.clone(), F)                                     # (the agent keeps g and updates it)
    Hd = agent.Hd.reshape(-1).double()
    agent.set_prox(lamV, lamE, damp)
    xV, xE = agent(vV, vE)
    x = torch.cat([xV[..., None], xE], -1).reshape(-1).double()
    # the exact minimizer of g.B(x - x0) + (x - x0)^T B^T F B (x - x0) / 2 + prox + damping
    B = _dense_B(fused, w, V0, E0)
    Fb = torch.block_diag(*F.double())
    lam = torch.cat([lamV[..., None], torch.full_like(E0, lamE)], -1).reshape(-1).double()
    x0 = torch.cat([V0[..., None], E0], -1).reshape(-1).double()
    v = torch.cat([vV[..., None], vE], -1).reshape(-1).double()
    H = B.T @ Fb @ B + torch.diag(lam + damp * Hd)
    x_star = x0 + torch.linalg.solve(H, -(B.T @ g.double().reshape(-1)) - lam * (x0 - v))
    assert float((x - x_star).norm() / (x_star - x0).norm()) < 1e-3
    # the agent's running ray gradient s = g + F B (x - x0)
    s = g.double().reshape(-1) + Fb @ (B @ (x - x0))
    assert float((agent.s.double().reshape(-1) - s).norm() / s.norm()) < 1e-3


def test_strain_agent_is_exact():
    """The prox against a dense solve, with the prior's rows restricted to an irregular support."""
    n, lam_E, smooth_E, lam = 8, 0.3, 0.7, 2.0
    torch.manual_seed(1)
    v = torch.randn(n, n, n, 6, device="cuda")
    mask = torch.zeros(n, n, n, dtype=torch.bool, device="cuda")
    mask[1:7, 1:6, 2:8] = True
    mask[1, 1, 2] = mask[6, 5, 7] = False
    rows = [(mask.narrow(d, 0, n - 2) & mask.narrow(d, 1, n - 2) & mask.narrow(d, 2, n - 2)).float() for d in range(3)]
    out = StrainAgent(n, lam_E, smooth_E, rows, "cuda")(v, lam)
    D2 = np.zeros((n - 2, n))
    for i in range(n - 2):
        D2[i, i:i + 3] = (1.0, -2.0, 1.0)
    I = np.eye(n)
    Ds = [np.kron(np.kron(D2, I), I), np.kron(np.kron(I, D2), I), np.kron(np.kron(I, I), D2)]
    K = sum(D.T @ (rows[d].cpu().numpy().reshape(-1, 1) * D) for d, D in enumerate(Ds))
    A = (2 * lam_E + lam) * np.eye(n ** 3) + smooth_E * K
    ref = np.linalg.solve(A, lam * v.cpu().double().numpy().reshape(n ** 3, 6)).reshape(n, n, n, 6)
    assert np.abs(out.cpu().numpy() - ref).max() < 1e-4 * np.abs(ref).max()


def test_density_agent():
    n = 8
    torch.manual_seed(2)
    v = torch.rand(n, n, n, device="cuda") - 0.2
    out = DensityAgent(n, sigma=0.2, iters=2, dev="cuda")(v, torch.full_like(v, 1.0))
    assert float(out.min()) >= 0.0
    far = DensityAgent(n, sigma=0.2, iters=2, dev="cuda")(v, torch.full_like(v, 1e8))   # the prior is negligible
    assert float((far - v.clamp_min(0)).abs().max()) < 1e-4
