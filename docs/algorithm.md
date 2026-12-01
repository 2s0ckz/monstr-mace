# The algorithm

## The problem

| symbol | meaning |
|---|---|
| j = 1..N | voxels (cells) of the fit's crop (branch layout y, x, z) |
| p = 1..P | kept detector rays (all views of the three scans Z, X, Y; holder rows and rays that miss the crop left out) |
| V_j ≥ 0 | iron density (per voxel length) |
| E | strain (xx, yy, zz, xy, yz, zx; tensor shears) on the staggered grid (below); E_j its value at cell j, the shears averaged from the cell's four edges |
| a_pj | the projector's weight of voxel j on ray p (trilinear samples every voxel length) |
| w_p ∈ R⁶ | the longitudinal ray-transform weights of ray p's beam direction n: (n_x², n_y², n_z², 2n_xn_y, 2n_yn_z, 2n_xn_z) |
| W_p = Σ_j a_pj V_j | the iron on ray p |
| U_p = Σ_j a_pj V_j (w_p · E_j) | the projected strain times iron (bilinear in V and E) |
| D(V, E) = Σ_p d_p(W_p, U_p) | the deviance: the Poisson likelihood of the raw counts under Harel's Bragg-edge model, its global parameters frozen after the calibration |
| h_V(V) | Harel's q-GGMRF density prior over 6-neighbour pairs (p = 2, q = 1.2, T = 1, σ = 0.2 × the median density) |
| h_E(E) | λ_E ‖E‖² + (s_E/2) ‖inc E‖² over the incompatibility rows inside the material (below); λ_E = 0.5/0.01², s_E = 1/(3.8×10⁻⁴)² |
| S | {E : E = 0 off the material, div(w C E) = 0 at every face}: equilibrium of an isotropic body (ν = 0.29) with traction-free faces (below) |

**minimize f(V, E) = D(V, E) + h_V(V) + h_E(E) subject to V ≥ 0 and E ∈ S.**

**The grid** (`staggered.py`). Normal strains sit at the cell centres, shears on the cell edges (ε_xy on the edges along
z, …), displacements and forces on the cell faces (MAC / Virieux). A difference along an axis moves a field between the
centres and the half positions, forward one way and backward the other; these commute, so inc(sym∇u) = 0 exactly for
every displacement u.

**The constraint** (`constraint.py`). Each cell has a stiffness weight w ∈ [0, 1], its fraction of material
(`problem.ct_fill`): at the CT's resolution, 1 inside the CT's support and 0 outside, except within one CT voxel of
the support's surface, where it is the CT's attenuation over the local interior attenuation (partial volume), clipped to
[0, 1]; then averaged over each fit cell's CT voxels. So the surface is placed within a voxel even when the CT has the
fit's resolution. Cells below 0.2 hold no material (thinner slivers are barely constrained and slow the projection).
An edge's weight is the mean of its four cells'. G E =
div(w C E) at every face. This is the discrete principle of virtual work, ⟨G E, u⟩ = −⟨w C E, sym∇u⟩ for every face
displacement u: the stress does no work in any virtual displacement. No difference of the stress is taken across the
surface: a surface face's row is the weak form's boundary term, σ·n = 0, so the faces are traction-free without normals
or rows of their own, and the mean stress of a feasible field is zero (u = x e_a).

**The strain prior.** inc E = ∇×E×∇ (shears counted twice, as in the tensor's norm), over the rows whose stencil touches
only strain unknowns in the material. The incompatibility is the source of residual stress (Kröner: the
incompatibility of the elastic strain is that of the eigenstrain, the curl of the dislocation density): with no load
and free faces, a strain in equilibrium is zero exactly when its incompatibility is. The prior asks for the smallest,
smoothest source that explains the data and leaves the elastic response to it, steep near free surfaces, unpenalized.
Compatibility needs no condition at a free surface (Saint-Venant), so no row spans material and vacuum. On a simply
connected support the inside rows' kernel is exactly the compatible strains, and with the constraint no feasible
strain escapes the prior (`tests/test_constraint.py`).

## The setup (`problem.setup`)

1. Load the transmissions and per-ray, per-bin doses (`data.load_all`).
2. Calibrate the shared spectral parameters (lattice parameter, edge heights, blur, contamination) on the coarse grid
   of binning `cal_bin`, with each ray's iron free and its strain held at zero; then freeze them.
3. Crop the fine grid to the cube, keep the rays the fit uses (float16 on the GPU), and fit the density: CGLS,
   nonnegative least squares, then density-only Gauss–Newton steps with the density prior.

The stiffness weights come from the MBIR attenuation CT (`ct_support.py`, `problem.ct_fill`).

## The solver (`mace.MaceVCD.run`)

**Outer loop (Gauss–Newton).** At the current point x_c = (V_c, E_c) each ray's deviance is replaced by its quadratic
model in (W_p, U_p): the gradient g_p and the 2×2 Fisher information ℐ_p. The bilinear term is linearized,
V E ≈ E_c V + V_c E − V_c E_c, so dy_p = (W_p, U_p)(x) − (W_p, U_p)(x_c) is linear in x, dy = B(x − x_c). The subproblem is

  Q(x) + h_V(V) + h_E(E) subject to V ≥ 0, E ∈ S,  Q(x) = Σ_p [g_p · dy_p + ½ dy_pᵀ ℐ_p dy_p] + (γ/2) (x − x_c)ᵀ diag(H) (x − x_c),

with H the data's curvature and Levenberg–Marquardt damping γ (10⁻³ at the start, ÷3 after an accepted step, ×10 on a
damped re-solve).

**Inner loop (MACE).** Four agents, each the proximal map of one term in its block's metric:

| agent | block | solves |
|---|---|---|
| data | V and E | the prox of Q: block-Jacobi preconditioned conjugate directions, each cell's 4×4 block of Σ_p B_pjᵀ ℐ_p B_pj in (V, normal strains) and a diagonal for the shears on the edges (inverted with the prox and damping diagonals), 2 updates per call |
| density | V | the prox of h_V + (V ≥ 0): red-black coordinate descent on the q-GGMRF's majorizer, clipped at 0, 2 sweeps per call |
| strain | E | the prox of h_E by conjugate gradients, preconditioned by the whole grid's operator solved exactly through its periodic symbol, warm-started |
| constraint | E | the Euclidean projection P_S(v) = v − Gᵀz*, (GGᵀ)z* = Gv by CG, preconditioned by the periodic symbol of GGᵀ at w = 1 on the faces with any stiffness, warm-started from the previous call's dual |

Weights μ_V = (½, ½) (data, density) and μ_E = (⅓, ⅓, ⅓) (data, strain, constraint). Metrics: Λ_V = 16 × the data's
curvature per cell; Λ_E = 3 × the geometric mean of the data's median curvature in E and the strain prior's largest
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
x̄_k = (x_k + x_{k−1})/2, cancels the bounce. The run stops when ‖x̄_k − x̄_{k−1}‖ < τ = 2 µε (strain RMS at the cells
over the material) and returns x̄.

## Cost

The constraint's div, div^T and the prior's inc, inc^T run as single Triton kernels (`stencil.py`): each is a fixed
periodic stencil of reach one voxel whose coefficients are read off the PyTorch operator, which stays the definition
(the tests check they agree). The FFT preconditioners batch all fields in one transform.

At 64³ (a 48³ crop) one run takes about 2.5 min on an RTX 3070. At 512³ (a 384³ crop, 23.0 M rays) the setup, cached,
takes 3,380 s once on an H100; the float16 measured spectra and doses take 25.6 GB (23.0 M rays × 278 bins × 2), and the
strain prior's preconditioner about 8 GB (a 6×6 complex matrix per frequency). The solver has not been run at 512³ yet.
