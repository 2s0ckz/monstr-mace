# The algorithm

## The problem

| symbol | meaning |
|---|---|
| j = 1..N | voxels of the fit's crop (branch layout y, x, z) |
| p = 1..P | kept detector rays (all views of the three scans Z, X, Y; holder rows and rays that miss the crop left out) |
| V_j ≥ 0 | iron density (per voxel length) |
| E_j ∈ R⁶ | strain (xx, yy, zz, xy, yz, zx; tensor shears) |
| a_pj | the projector's weight of voxel j on ray p (trilinear samples every voxel length) |
| w_p ∈ R⁶ | the longitudinal ray-transform weights of ray p's beam direction n: (n_x², n_y², n_z², 2n_xn_y, 2n_yn_z, 2n_xn_z) |
| W_p = Σ_j a_pj V_j | the iron on ray p |
| U_p = Σ_j a_pj V_j (w_p · E_j) | the projected strain times iron (bilinear in V and E) |
| D(V, E) = Σ_p d_p(W_p, U_p) | the deviance: the Poisson likelihood of the raw counts under Harel's Bragg-edge model, its global parameters frozen after the calibration |
| h_V(V) | Harel's q-GGMRF density prior over 6-neighbour pairs (p = 2, q = 1.2, T = 1, σ = 0.2 × the median density) |
| h_E(E) | λ_E ‖E‖² + (s_E/2) Σ_axes ‖D₂E‖², D₂ second differences whose three voxels are all in the support (E is zero off it, so a difference across the surface would pull the surface layer's strain to zero); λ_E = 0.5/0.01², s_E = 1/(3.8×10⁻⁴)² |
| S | {E : E = 0 off the support, G E = 0}: MONSTR's centred-difference equilibrium on the eroded support and traction-free boundary voxels (isotropic, ν = 0.29), and zero mean strain (each component's sum over the support): with no external load the mean stress is zero, which the continuum's equilibrium implies but MONSTR's discrete equations do not |

**minimize f(V, E) = D(V, E) + h_V(V) + h_E(E) subject to V ≥ 0 and E ∈ S.**

## The setup (`problem.setup`)

1. Load the transmissions and per-ray, per-bin doses (`data.load_all`).
2. Calibrate the shared spectral parameters (lattice parameter, edge heights, blur, contamination) on the coarse grid
   of binning `cal_bin`, with each ray's iron free and its strain held at zero; then freeze them.
3. Crop the fine grid to the cube, keep the rays the fit uses (float16 on the GPU), and fit the density: CGLS,
   nonnegative least squares, then density-only Gauss–Newton steps with the density prior.
4. Take the support from the MBIR attenuation CT (`ct_support.py`).

## The solver (`mace.MaceVCD.run`)

**Outer loop (Gauss–Newton).** At the current point x_c = (V_c, E_c) each ray's deviance is replaced by its quadratic
model in (W_p, U_p): the gradient g_p and the 2×2 Fisher information ℐ_p. The bilinear term is linearized,
V E ≈ E_c V + V_c E − V_c E_c, so dy_p = (W_p, U_p)(x) − (W_p, U_p)(x_c) is linear in x, dy = B(x − x_c). The subproblem is

  Q(x) + h_V(V) + h_E(E) subject to V ≥ 0, E ∈ S,  Q(x) = Σ_p [g_p · dy_p + ½ dy_pᵀ ℐ_p dy_p] + (γ/2) Σ_j (x_j − x_c,j)ᵀ diag(H_j) (x_j − x_c,j),

with Levenberg–Marquardt damping γ (10⁻³ at the start, ÷3 after an accepted step, ×10 on a damped re-solve).

**Inner loop (MACE).** Four agents, each the proximal map of one term in its block's metric:

| agent | block | solves |
|---|---|---|
| data | V and E | the prox of Q: block-Jacobi preconditioned conjugate directions with the 7×7 per-voxel blocks H_j = Σ_p B_pjᵀ ℐ_p B_pj (inverted with the prox and damping diagonals), 2 updates per call |
| density | V | the prox of h_V + (V ≥ 0): red-black coordinate descent on the q-GGMRF's majorizer, clipped at 0, 2 sweeps per call |
| strain | E | the prox of h_E by conjugate gradients, preconditioned by the whole grid's second-difference operator solved exactly in its eigenbasis, warm-started |
| constraint | E | the Euclidean projection P_S(v) = v − Gᵀz*, (GGᵀ)z* = Gv by CG with an FFT preconditioner on the support's bounding box, warm-started from the previous call's dual |

Weights μ_V = (½, ½) (data, density) and μ_E = (⅓, ⅓, ⅓) (data, strain, constraint). Metrics: Λ_V = 16 × the data's
curvature per voxel; Λ_E = 3 × the geometric mean of the data's median curvature in E and the strain prior's largest
curvature (a scalar, so that the constraint's prox is the Euclidean projection). The update is the Mann iteration with
ρ = 0.9:

  W_i ← W_i + 2ρ (2⟨X⟩ − ⟨W⟩ − X_i),  ⟨·⟩ the μ-weighted mean per block.

The inner loop stops when the agents' spread, relative to the outer step, is below
η_k = max(10⁻³, 0.1 · min(1, (Δ_{k−1}/Δ_1)^¼)) (Δ: the model's predicted decrease; inexact Newton), or after 50
iterations.

**Line search.** x̂ = (the density agent's V, the constraint agent's E) is feasible. The objective f is evaluated along
x + α(x̂ − x) at α = 1 and ½, then at the parabola's minimizer (clamped to [0.05, 2]); the best is taken. V is clipped at
0, E is projected onto S once more from a cold start, and the agents' inputs W are shifted by the step. If no α
decreases f: backtracking (α = 0.25, 0.1, 0.05), then one re-solve from inputs reset to the current point, then at most
two damped re-solves.

**Stop.** From about the sixth outer step the iterates bounce across the solution. The average of the last two,
x̄_k = (x_k + x_{k−1})/2, cancels the bounce. The run stops when ‖x̄_k − x̄_{k−1}‖ < τ = 2 µε (strain RMS over the
support) and returns x̄.

## At 512³

One H100: 11 outer steps, 388 MACE iterations, 2,931 s (the setup, cached, takes 3,380 s once). The data agent takes
64% of the time and the constraint agent 27%. The GPU memory peaks at 63.7 GB, of which 25.6 GB are the float16
measured spectra and doses (23.0 M rays × 278 bins × 2).
