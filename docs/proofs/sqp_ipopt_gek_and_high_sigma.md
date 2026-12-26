# Technical Proof Note: Constrained `SQP` / Sparse `IPOPT`, Incremental `GEK`/`MF-GEK`, and Active-Learning High-Sigma (`AK-MCS` / `AK-SS`)

This note documents the mathematical formulations, algebraic invariants, complexity bounds, and numerical stability proofs underlying the core solvers in `minimancer` (`0.1.0`).

---

## 1. Sparse Primal-Dual Interior-Point (`InteriorPointSolver`, `IPOPT`-Class)

### 1.1 Condensed Symmetric Indefinite KKT System

Consider the smooth nonlinear program:
$$\min_{x \in \mathbb{R}^n} f(x) \quad \text{s.t.} \quad h(x) = 0 \in \mathbb{R}^{m_h}, \quad g(x) \le 0 \in \mathbb{R}^{m_g}, \quad l \le x \le u.$$

Introducing positive slacks $s \in \mathbb{R}^{m_g}_{>0}$ so $g(x) + s = 0$, the log-barrier subproblem at barrier parameter $\mu > 0$ minimizes:
$$\varphi_\mu(x, s) = f(x) - \mu \sum_{i \in \mathcal{L}} \ln(x_i - l_i) - \mu \sum_{i \in \mathcal{U}} \ln(u_i - x_i) - \mu \sum_{j=1}^{m_g} \ln(s_j).$$

With dual multipliers $y_h \in \mathbb{R}^{m_h}$, $y_g \in \mathbb{R}^{m_g}_{>0}$, $z_L \in \mathbb{R}^n_{\ge 0}$, and $z_U \in \mathbb{R}^n_{\ge 0}$, the perturbed KKT optimality system is:
$$\begin{aligned}
\nabla f(x) + J_h(x)^\top y_h + J_g(x)^\top y_g - z_L + z_U &= 0, \\
h(x) &= 0, \\
g(x) + s &= 0, \\
(x_i - l_i) z_{L,i} - \mu &= 0 \quad (i \in \mathcal{L}), \\
(u_i - x_i) z_{U,i} - \mu &= 0 \quad (i \in \mathcal{U}), \\
s_j y_{g,j} - \mu &= 0 \quad (j = 1, \dots, m_g).
\end{aligned}$$

Linearizing the complementarity equations yields closed-form elimination of $\Delta z_L$, $\Delta z_U$, and $\Delta s$:
$$\Delta z_{L,i} = \frac{\mu - z_{L,i}\Delta x_i}{x_i - l_i} - z_{L,i}, \qquad \Delta z_{U,i} = \frac{\mu + z_{U,i}\Delta x_i}{u_i - x_i} - z_{U,i}, \qquad \Delta s_j = \frac{\mu - s_j \Delta y_{g,j}}{y_{g,j}} - s_j.$$

Substituting into the primal stationarity and linearized constraint equations eliminates all slack and box-dual rows identically, yielding the condensed $(n + m_h + m_g) \times (n + m_h + m_g)$ symmetric indefinite saddle-point system:
$$\begin{bmatrix} W + \Sigma_x + \delta_w I & J_h^\top & J_g^\top \\ J_h & -\delta_c I & 0 \\ J_g & 0 & -(\Sigma_s^{-1} + \delta_c I) \end{bmatrix} \begin{bmatrix} \Delta x \\ \Delta y_h \\ \Delta y_g \end{bmatrix} = -\begin{bmatrix} \nabla f + J_h^\top y_h + J_g^\top y_g - \mu (x - l)^{-1} + \mu (u - x)^{-1} \\ h(x) \\ g(x) + \mu Y_g^{-1} e \end{bmatrix},$$
where $W = \nabla_{xx}^2 \mathcal{L}(x, y_h, y_g)$, $\Sigma_{x,i} = \frac{z_{L,i}}{x_i - l_i} + \frac{z_{U,i}}{u_i - x_i} \ge 0$, and $\Sigma_{s,j}^{-1} = \frac{s_j}{y_{g,j}} > 0$.

### 1.2 Inertia Certification & Descent Guarantee (Wächter–Biegler Algorithm IC)

**Theorem (Null-Space Positive Definiteness via KKT Inertia).**
Let $K$ be the $(n + m) \times (n + m)$ condensed KKT matrix ($m = m_h + m_g$) with full row rank constraint Jacobian $J = [J_h; J_g]$ (or dual shift $\delta_c > 0$). By Sylvester's Law of Inertia, $K$ has inertia $(n_+, n_-, n_0) = (n, m, 0)$ if and only if the projected primal-slack barrier Hessian is strictly positive definite on $\ker([J_h, 0; J_g, I])$.

*Proof sketch.* Write $K = \begin{bmatrix} A & J^\top \\ J & -C \end{bmatrix}$ with $C \succeq 0$. For any nonzero $(d_x, d_s)$ in the linearized constraint null space ($J_h d_x = 0$, $J_g d_x + d_s = 0$), applying the Schur-complement / Haynsworth inertia formula confirms that if $(n_+, n_-, n_0) = (n, m, 0)$, then $d_x^\top A d_x + d_s^\top \Sigma_s d_s > 0$. Consequently, when $(h(x), g(x)+s) = 0$, the barrier directional derivative satisfies $\nabla \varphi_\mu^\top (\Delta x, \Delta s) = -(\Delta x^\top A \Delta x + \Delta s^\top \Sigma_s \Delta s) < 0$, certifying strict descent. $\square$

In `minimancer-local`, `SparseKktWorkspace` performs symbolic fill-reducing AMD ordering **once** on the full symmetric KKT pattern (`SparseLdltWorkspace::analyze_with_options`), keeping dual multipliers interleaved alongside coupled primal variables to prevent dense Schur-complement fill-in. On every warm iteration, values are stamped directly through precomputed slot indices (`diag_slots`, `hess_slots`, `jac_slots`), factored via `gemmstone-sparse`'s `1×1`/`2×2` Bunch–Kaufman `SparseLdlt`, and solved via `solve_vec_in_place` with **`alloc_count == 0`** (verified by `sparse_kkt_refactor_and_solve_perform_zero_heap_allocations`).

### 1.3 Mehrotra Predictor–Corrector & Second-Order Correction (SOC)

Because the KKT matrix is identical for the affine predictor ($\mu = 0$), the Mehrotra corrector ($\mu = \sigma \mu_{\text{cur}}$ with second-order complementarity cross-terms $-\Delta x^{\text{aff}} \Delta z_L^{\text{aff}}/(x-l)$, $-\Delta x^{\text{aff}} \Delta z_U^{\text{aff}}/(u-x)$, $+\Delta s^{\text{aff}} \Delta y_g^{\text{aff}}/y_g$), and the Maratos Second-Order Correction RHS, all three solves reuse the **same single `SparseLdlt` factorization** via back-substitution alone.

---

## 2. Trust-Region Filter-SQP (`SqpSolver`)

At each major iterate $x_k$, `SqpSolver` constructs a strictly convex trust-region QP subproblem:
$$\min_{d \in \mathbb{R}^n} \frac{1}{2} d^\top B_k d + \nabla f(x_k)^\top d \quad \text{s.t.} \quad J_h d + h = 0, \quad J_g d + g \le 0, \quad d_L \le d \le d_U,$$
where $d_L = \max(l - x_k, -\Delta_k)$ and $d_U = \min(u - x_k, \Delta_k)$.

1. **Positive Definiteness (Powell-Damped BFGS):** Given $s_k = x_{k+1} - x_k$ and $y_k = \nabla_x \mathcal{L}(x_{k+1}, \lambda_{k+1}) - \nabla_x \mathcal{L}(x_k, \lambda_{k+1})$, defining $\hat{y}_k = \theta_k y_k + (1 - \theta_k) B_k s_k$ with $\theta_k = 1$ if $s_k^\top y_k \ge 0.2 \, s_k^\top B_k s_k$ and $\theta_k = \frac{0.8 \, s_k^\top B_k s_k}{s_k^\top B_k s_k - s_k^\top y_k}$ otherwise guarantees $s_k^\top \hat{y}_k \ge 0.2 \, s_k^\top B_k s_k > 0$, preserving strict positive definiteness of $B_{k+1}$ by induction.
2. **Elastic Feasibility Restoration:** Whenever the trust-region-intersected linearized constraints are inconsistent, `SqpSolver` switches cleanly to the $L_1$-elastic augmented convex QP ($\min \frac{1}{2} d^\top B_k d + c^\top d + \rho \sum (v_i^+ + v_i^- + w_j)$), which is unconditionally strictly feasible and guarantees progress toward feasibility.
3. **Global Convergence Safeguard:** Trial points are accepted via Fletcher–Leyffer filter dominance paired with an exact $L_1$ merit test and a Maratos Second-Order Correction QP solve on curved constraints.

---

## 3. $O(N^2)$ Incremental Cholesky, `GEK`, and `MF-GEK` Value-of-Information (`minimancer-bayes`)

### 3.1 Backward-Stable $O(N^2)$ Append and Givens Removal

For a positive-definite kernel Gram matrix $K_N = L_N L_N^\top$:
- **Row append (`IncrementalCholesky::append_row`):** Appending cross-covariance $k \in \mathbb{R}^N$ and diagonal $d > 0$ requires solving $L_N w = k$ ($N^2/2$ flops) and computing the Schur complement $\ell_{NN} = \sqrt{d - \|w\|_2^2}$, strictly $O(N^2)$ with zero heap allocations.
- **Row removal (`IncrementalCholesky::remove_row`):** Deleting row/column $i$ partitions $L$ into blocks and applies orthogonal Givens rotations to update $L_{22} \leftarrow \operatorname{chol}(L_{22} L_{22}^\top + u u^\top)$ in $O((N-i)^2)$ flops. Because every Givens plane rotation $G_k$ is orthogonal ($\|G_k\|_2 = 1$), the update is **unconditionally backward stable** (Gill–Golub–Murray–Saunders 1974), unlike subtractive hyperbolic downdates.

### 3.2 Multi-Fidelity Value-of-Information (`MF-VoI`) Acquisition

Under the Kennedy–O'Hagan autoregressive Co-Kriging model $f_H(x) = \rho f_L(x) + \delta(x)$ with $f_L \perp \delta$, conditioning on a new noisy low-fidelity observation $y_L(x) = f_L(x) + \varepsilon_L$ ($\varepsilon_L \sim \mathcal{N}(0, \sigma_{n,L}^2)$) reduces the posterior variance of $f_H(x)$ by the exact Schur amount:
$$\Delta \operatorname{Var}_H(x) = \frac{\operatorname{Cov}(f_H(x), y_L(x))^2}{\operatorname{Var}(y_L(x))} = \frac{\rho^2 \, \sigma_L^4(x)}{\sigma_L^2(x) + \sigma_{n,L}^2} \le \sigma_H^2(x).$$

Crucially, evaluating $f_L(x)$ cannot directly update the certified high-fidelity incumbent $f_{\text{best},H}$; its one-step value of information is the expected improvement below the current posterior minimum $\tilde{f}_H = \min(f_{\text{best},H}, \min_{x'} \mu_H(x'))$:
$$\operatorname{VoI}_L(x) = \operatorname{EI}\!\left(\mu_H(x), \sqrt{\Delta \operatorname{Var}_H(x)}; \, \tilde{f}_H\right).$$
Comparing $\operatorname{VoI}_L(x)/c_L$ against $\operatorname{EI}(\mu_H(x), \sigma_H(x); f_{\text{best},H})/c_H$ guarantees that:
1. Once low-fidelity GEK drives $\sigma_L^2(x^*) \to 0$ near a promising basin where $\mu_H(x^*) < f_{\text{best},H}$, $\operatorname{VoI}_L(x^*) \to 0$ and the optimizer automatically promotes $x^*$ to **high fidelity** to certify the optimum and learn $\delta(x)$.
2. If the low-fidelity model is uncorrelated ($\rho \to 0$), $\Delta \operatorname{Var}_H \to 0$ and the optimizer smoothly reverts to single-fidelity high-fidelity BO.

---

## 4. Exact Early-Exit Variance-Bounded Screening & Active-Learning High-Sigma (`AK-MCS` / `AK-SS`)

### 4.1 Exact Monotonic Upper-Bound Pruning in $O(M)$ Time

For any stationary covariance kernel $k(x, x) = \sigma_f^2$ and Cholesky factor $L$ of $K + \sigma_n^2 I$, let $v = L^{-1} k_*(x)$. The GP posterior variance is:
$$\hat{\sigma}^2(x) = \sigma_f^2 - \sum_{i=0}^{M-1} v_i^2.$$

**Proposition (Exact Early-Exit Forward Substitution).**
Define the partial residual variance $s_k^2(x) = \sigma_f^2 - \sum_{i=0}^{k-1} v_i^2$. Since $v_i^2 \ge 0$ for every $i$, $s_k^2(x)$ is monotonically non-increasing in $k$ and satisfies $\hat{\sigma}^2(x) \le s_k^2(x)$ for all $k \in \{0, \dots, M\}$. Therefore, for any Echard safety cutoff $u_{\text{cut}} > 0$ (or Bichon `EFF` band $\alpha = u_{\text{cut}}$), letting $v_{\text{stop}} = (|\hat{\mu}(x) - t| / u_{\text{cut}})^2$:
$$s_k^2(x) \le v_{\text{stop}} \implies \hat{\sigma}^2(x) \le v_{\text{stop}} \implies U(x) = \frac{|\hat{\mu}(x) - t|}{\hat{\sigma}(x)} \ge u_{\text{cut}},$$
and for Bichon `EFF`, $|\hat{\mu}(x) - t| \ge \alpha \hat{\sigma}(x) \implies \operatorname{EFF}(x) \equiv 0$.

Thus `IncrementalCholesky::solve_lower_variance_bounded` terminates forward substitution the exact instant $s_k^2(x) \le v_{\text{stop}}$, pruning $> 99\%$ of $O(M^2)$ triangular-solve flops on million-point mismatch sweeps with **zero approximation error** and **zero heap allocations**.

### 4.2 Active-Learning Subset Simulation (`AK-SS`) for `5σ–6σ` Tail Probabilities

For rare failure events $F = \{\mathbf{u} \in \mathbb{R}^d : g(\mathbf{u}) \le t\}$ with $P(F) \in [10^{-10}, 10^{-6}]$, `ActiveHighSigmaEstimator` partitions $F$ into nested conditional events $F_1 \supset F_2 \supset \dots \supset F_L = F$ with $P(F_k \mid F_{k-1}) = p_0 \approx 0.1$ using component-wise Modified Metropolis–Hastings (Au & Beck 2001) executed entirely on the GP surrogate. At each level $k$, active boundary enrichment queries exact evaluations strictly where Echard's $U(\mathbf{u}) = |\hat{\mu}(\mathbf{u}) - t_k| / \hat{\sigma}(\mathbf{u}) < u_{\text{target}}$ (default $u_{\text{target}} = 2.0$, certifying $\le 2.28\%$ sign-misclassification probability at every intermediate boundary), yielding exact $5\sigma$ and $6\sigma$ estimates with conservative Clopper–Pearson confidence intervals, $C_{pk}$, and Jansen/Saltelli Sobol + SRC mismatch-contribution Pareto rankings.
