# Technical Proof Note: Certified Branch-and-Bound, Continuous-Box Minimax, Bayesian NUTS Back-Fitting, Large-$N$ Nyström PCG, and Distributed CAS Ask/Tell

> Technical companion to `minimancer` (`0.1.0`, Phase-2 Sprints `MN05b`–`MN07`).  
> All five workspace crates (`minimancer-core`, `minimancer-local`, `minimancer-global`, `minimancer-bayes`, `minimancer`) enforce `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, `#![no_std] + alloc` on every algorithmic core, `wasm32-unknown-unknown` parity, and counting-allocator verified `alloc_count == 0` warm loops.

---

## 1. Phase-2 Hot-Path & Convergence Audit Results (`MN05b`)

Measured on Apple Silicon (`aarch64-apple-darwin`, `--release`), before vs. after `MN05b` (`28ff443`):

| Workload | Before (`e603c84`) | After (`28ff443`) | Improvement |
| --- | ---: | ---: | ---: |
| `BOBYQA` 6-D box Rosenbrock | `3.490 ms`, `306` evals | `1.135 ms`, `252` evals | **3.07× faster**, `−17.6%` evals |
| `LmSolver` 10-D unconstrained valley | `442` evals, `20` iters | `269` evals, `18` iters | **`−39.1%` evals** (geodesic accel + adaptive FD) |
| `LmSolver` 10-D box narrow valley | `1.523 ms`, `10,614` evals (stalled `‖g‖ = 9.06e-2`) | `0.037 ms`, `199` evals (`‖g‖ = 1.63e-7`) | **41.2× faster**, **53.3× fewer evals** |
| `LmSolver` Helical Valley | `87` evals, `11` iters | `55` evals, `8` iters | **`−36.8%` evals** |
| `GaussNewtonSolver` 6-D narrow valley | `0.316 ms` | `0.144 ms` | **2.19× faster** (SVD damped trust region) |
| `L-BFGS-B` 20-D box Rosenbrock (analytic) | `0.189 ms`, `42` evals | `0.113 ms`, `41` evals | **1.67× faster** (direct primal Woodbury + Schur $m \times m$) |
| `L-BFGS-B` 8-D box Rosenbrock (FD) | `0.124 ms`, `697` evals | `0.067 ms`, `505` evals | **1.85× faster**, `−27.5%` evals |
| `IncrementalGp::fit_mle` ($N=60, d=6$) | `25.828 ms` | `1.829 ms` | **14.1× faster** (direct analytical LML, zero discarded Cholesky) |
| `IncrementalGek::fit_mle` ($N=24, d=6$) | `598.923 ms` | `14.797 ms` | **40.5× faster** (single-block assembly + direct analytical LML) |
| `maximize_acquisition` ($N=60, d=6$) | `2.324 ms` | `1.212 ms` | **1.92× faster** (`alloc_count == 0` `AcquisitionWorkspace`) |
| 3D `MOBO` `ask(4)` ($N=20, d=4$) | `117.791 ms` | `42.734 ms` | **2.76× faster** (cached $O(P \log P)$ 3D Pareto boxes) |
| High-Sigma `1M`-point GP screen | `708.353 ms` | `330.880 ms` | **2.14× faster** (8-query blocked `k_star_8` reuse) |
| High-Sigma `5σ` `AK-SS` (`scorecard`) | `13,296.265 ms` | `2,727.622 ms` | **4.87× faster** (MMA mean retention + dynamic `cutoff_u` + rank-1 Sobol) |

All source modules across the workspace are strictly `<= 1,500` lines (`ipopt.rs` split into `ipopt/{mod,kkt,helpers}.rs`, `high_sigma.rs` split into `high_sigma/{mod,screening,subset,pareto}.rs`, `surrogate.rs` split into `surrogate/{mod,gek,mle,mle_tests}.rs`, `bobyqa.rs` into `bobyqa/{mod,model}.rs`, `lbfgsb.rs` into `lbfgsb/{mod,subspace}.rs`).

---

## 2. Certified Global Branch-and-Bound Soundness (`minimancer-global::certified`)

Given a compact box $\mathbf{B}_0 = \prod_{j=1}^D [a_j, b_j] \subset \mathbb{R}^D$ and a continuous objective $f : \mathbf{B}_0 \to \mathbb{R}$ evaluated via outward-rounded multivariate Taylor Models (`broomstick-interval 0.5.0`):

$$\forall \mathbf{x} \in \mathbf{B}, \quad f(\mathbf{x}) \in [\underline{f}(\mathbf{B}),\, \overline{f}(\mathbf{B})] = \operatorname{enclosure}\!\left(\mathrm{TM}_f(\mathbf{B})\right).$$

**Theorem 2.1 (Zero-Missed-Optima Invariant & Early-Stop Completeness).**  
Let $f^* = \min_{\mathbf{x} \in \mathbf{B}_0} f(\mathbf{x})$ and let $\mathcal{X}^* = \{\mathbf{x} \in \mathbf{B}_0 : f(\mathbf{x}) = f^*\}$. At every iteration of `CertifiedGlobalMinimizer` (serial or parallel wave-expanded):

1. **Certified Incumbent Upper Bound:** Every update to `best_upper` ($\bar{f}$) evaluates $f$ at a feasible singleton point box $[\hat{\mathbf{x}}, \hat{\mathbf{x}}] \subseteq \mathbf{B}_0$ via outward-rounded Taylor Model arithmetic and takes the upper endpoint of that enclosure. Hence $\bar{f} \ge f(\hat{\mathbf{x}}) \ge f^*$ always holds.
2. **Soundness of Pruning Rules:**
   - *Cutoff:* If $\underline{f}(\mathbf{B}) > \bar{f}$, then $\forall \mathbf{x} \in \mathbf{B},\; f(\mathbf{x}) \ge \underline{f}(\mathbf{B}) > \bar{f} \ge f^*$, so $\mathbf{B} \cap \mathcal{X}^* = \emptyset$.
   - *First-Order Monotonicity Face-Pruning:* If $\underline{g}_j(\mathbf{B}) > 0$ (strictly positive on $\mathbf{B}$), then $f$ is strictly increasing in $x_j$ on $\mathbf{B}$. If $\underline{B}_j > a_j$, every $\mathbf{x} \in \mathbf{B}$ can strictly decrease $f$ by moving $x_j$ toward $a_j$, so $\mathbf{B} \cap \mathcal{X}^* = \emptyset$. If $\underline{B}_j = a_j$, any minimizer in $\mathbf{B}$ must lie on the lower face $x_j = a_j$, so collapsing $B_j \leftarrow [a_j, a_j]$ preserves $\mathbf{B} \cap \mathcal{X}^*$. Symmetric logic holds for $\overline{g}_j(\mathbf{B}) < 0$.
   - *Second-Order Convexity Rejection:* On every coordinate $j$ strictly interior to $\mathbf{B}_0$ ($a_j < \underline{B}_j$ and $\overline{B}_j < b_j$), any $\mathbf{x}^* \in \mathbf{B} \cap \mathcal{X}^*$ satisfies $\nabla^2 f(\mathbf{x}^*) \succeq 0$ on the interior submatrix, implying $H_{jj}(\mathbf{x}^*) \ge 0$ and $H_{ii}(\mathbf{x}^*) H_{jj}(\mathbf{x}^*) - H_{ij}(\mathbf{x}^*)^2 \ge 0$ for all strictly interior pairs $(i, j)$. Whenever the outward-rounded upper bound of a 1×1 diagonal or 2×2 principal minor is strictly negative (`< 0.0`), $\mathbf{B} \cap \mathcal{X}^* = \emptyset$.
   - *N-D Krawczyk Stationary Contraction:* When all $D$ axes of $\mathbf{B}$ lie strictly interior to $\mathbf{B}_0$, every $\mathbf{x}^* \in \mathbf{B} \cap \mathcal{X}^*$ satisfies $\nabla f(\mathbf{x}^*) = 0$. By the mean-value form with any $Y \in \mathbb{R}^{D \times D}$ and midpoint $\mathbf{m} \in \mathbf{B}$, every zero $\mathbf{x}^* \in \mathbf{B}$ of $\nabla f$ lies inside the outward-rounded Krawczyk operator:
     $$K(\mathbf{B}) = \mathbf{m} - Y \nabla f(\mathbf{m}) + \left(I - Y \nabla^2 f(\mathbf{B})\right)(\mathbf{B} - \mathbf{m}).$$
     Replacing $\mathbf{B} \leftarrow \mathbf{B} \cap K(\mathbf{B})$ (and discarding if empty) therefore never eliminates any stationary point in $\mathbf{B}$.
3. **Early-Stop Queue Draining (`CancelToken` / `EvalBudget`):** Upon termination—whether by `ValueTolerance`, `StepTolerance`, `BudgetExhausted`, or cooperative `Cancelled`—every remaining box in both the active `BinaryHeap` and `finished` with $\underline{f}(\mathbf{B}) \le \bar{f}$ is retained in `optimizer_boxes`, and $\underline{f^*} = \min(\bar{f},\, \min_{\mathbf{B} \in \text{retained}} \underline{f}(\mathbf{B}))$. By induction over bisection, $\mathcal{X}^* \subseteq \bigcup \text{optimizer\_boxes}$ and $f^* \in [\underline{f^*}, \bar{f}]$ unconditionally. $\square$

---

## 3. Continuous-Box Robust Minimax & Interior Worst-Case Corners (`minimancer-global::minimax`)

`RobustMinimaxSolver` solves the continuous semi-infinite minimax problem:

$$\min_{\mathbf{x} \in \mathcal{X}} \max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}, \boldsymbol{\theta}), \qquad \Theta = \prod_{j=1}^{d_\theta} [\underline{\theta}_j, \overline{\theta}_j].$$

Classical corner-grid signoff only evaluates the $2^{d_\theta}$ vertices $\mathcal{V}(\Theta) = \prod_j \{\underline{\theta}_j, \overline{\theta}_j\}$, yielding a strict lower bound $v_{\text{vert}}(\mathbf{x}) = \max_{\boldsymbol{\theta} \in \mathcal{V}(\Theta)} f(\mathbf{x}, \boldsymbol{\theta}) \le \max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}, \boldsymbol{\theta})$ that misses non-monotone interior resonances and coupled interaction peaks by an arbitrary `interior_gap` $> 0$.

1. **Adversarial Exchange Duality:** Maintaining a finite active corner bank $\mathcal{C}_k \subset \Theta$, the outer master minimizes the log-sum-exp smooth upper envelope $\Phi_\beta(\mathbf{x}) = \beta^{-1} \ln \sum_{\boldsymbol{\theta} \in \mathcal{C}_k} \exp(\beta f(\mathbf{x}, \boldsymbol{\theta}))$ (satisfying $\max_{\mathcal{C}_k} f \le \Phi_\beta \le \max_{\mathcal{C}_k} f + \beta^{-1} \ln |\mathcal{C}_k|$) followed by derivative-free `BOBYQA` polish on the exact piecewise maximum. Let $L_k = \max_{\boldsymbol{\theta} \in \mathcal{C}_k} f(\mathbf{x}_k, \boldsymbol{\theta})$ and $U_k = \max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}_k, \boldsymbol{\theta})$. Then the adversarial exchange gap $\Delta_{\text{adv}} = U_k - L_k \ge 0$ certifies closeness to continuous minimax optimality, and when `solve_with_certified_inner` attaches `CertifiedGlobalMinimizer::maximize`, $U_k$ is enclosed by a mathematically sound interval $[\underline{U}_k, \overline{U}_k]$.

---

## 4. Bayesian Posterior Back-Fitting (`minimancer-global::backfit`)

`BayesianBackfitter` targets $\pi(\boldsymbol{\theta} \mid \mathbf{y}) \propto \exp(\ell(\boldsymbol{\theta}))$ with optional physical box bounds $\theta_j \in [a_j, b_j]$.

**Bijective Unconstrained Reparameterization & Exact Log-Jacobian:**  
To eliminate Hamiltonian wall reflections for bounded physical parameters (e.g., $C_{\text{sub}} > 0$ or $\Delta V_{th} \in [a, b]$), each coordinate is mapped smoothly from $z_j \in \mathbb{R}$ to $\theta_j = T_j(z_j)$:

- **Two-sided $[a, b]$ ($L = b - a > 0$):** $\theta = a + L \sigma(z)$, $\log |T'(z)| = \ln L + \ln \sigma(z) + \ln(1 - \sigma(z))$, $\frac{d}{dz}\log |T'(z)| = 1 - 2\sigma(z)$.
- **Lower-bounded $[a, \infty)$:** $\theta = a + e^z$, $\log |T'(z)| = z$, $\frac{d}{dz}\log |T'(z)| = 1$.
- **Upper-bounded $(-\infty, b]$:** $\theta = b - e^z$, $\log |T'(z)| = z$, $\frac{d}{dz}\log |T'(z)| = 1$.

The transformed target $\log \tilde{\pi}(\mathbf{z}) = \log \pi(T(\mathbf{z})) + \sum_j \log |T_j'(z_j)|$ preserves the exact posterior probability measure under $T_* \tilde{\pi} = \pi$ by change of variables. `L-BFGS-B` locates the MAP mode $\hat{\mathbf{z}}_{\text{MAP}}$; independent seeded chains launch with overdispersed Gaussian jitter around $\hat{\mathbf{z}}_{\text{MAP}}$ using `broomstick-stats 0.5.0`'s `#![no_std]` `NUTS` / `HMC` with windowed diagonal/dense mass-matrix adaptation; convergence is certified via Gelman–Rubin–Vehtari `split_rhat < 1.01`, Geyer bulk `ESS`, and zero post-warmup divergences.

---

## 5. Large-$N$ Randomized Nyström PCG GP (`minimancer-bayes::nystrom`)

For $N$ training points ($N \in 5{,}000..10{,}000+$), solving $(K + \sigma_n^2 I)\boldsymbol{\alpha} = \mathbf{y} - \bar{y}$ via dense Cholesky costs $O(N^3)$ flops and $O(N^2)$ RAM. `NystromGp` constructs a rank-$r$ orthonormal Nyström approximation $\hat{K} = U \Lambda U^\top$ ($U \in \mathbb{R}^{N \times r}$, $U^\top U = I_r$, $\Lambda = \operatorname{diag}(\hat{\lambda}_1, \dots, \hat{\lambda}_r)$) via:

1. **Incremental Rank-Doubling Sketch Retention:** Draws $\Delta\Omega \in \mathbb{R}^{N \times \Delta m}$, evaluates $\Delta Y = K \Delta\Omega$ matrix-free (symmetric blocked serial or `cauldrun` parallel), appends to retained $(\Omega, Y)$, and stops doubling once $\hat{\lambda}_r \le \text{rank\_tol} \cdot \sigma_n^2$—wasting zero prior matrix-vector products.
2. **Preconditioned Conditioning Bound (Frangella–Tropp–Udell 2023):** Applying the $O(N r)$ shifted Woodbury preconditioner
   $$P^{-1} \mathbf{v} = U \operatorname{diag}\!\left(\frac{1}{\hat{\lambda}_j + \sigma_n^2} - \frac{1}{\hat{\lambda}_r + \sigma_n^2}\right) (U^\top \mathbf{v}) + \frac{1}{\hat{\lambda}_r + \sigma_n^2} \mathbf{v}$$
   yields a preconditioned operator with condition number bounded by $\kappa(P^{-1/2}(K + \sigma_n^2 I)P^{-1/2}) \le 1 + \lambda_{r+1}(K)/\sigma_n^2$, enabling matrix-free PCG convergence in $O(\sqrt{1 + \lambda_{r+1}/\sigma_n^2})$ iterations with `alloc_count == 0` verified by counting-allocator tests.
3. **Fused `apply_trans` Single-Pass Prediction:** Storing $U$ row-major ($N \times r$) allows `predict_with_workspace` to compute both $\hat{y}(x_*) = \bar{y} + \sum_{i=1}^N k(x_*, x_i) \alpha_i$ and $\mathbf{p} = U^\top \mathbf{k}_* = \sum_{i=1}^N k(x_*, x_i) \mathbf{u}_i$ in one streaming pass over the $N$ sites with zero $O(N)$ temporary vector allocation, followed by $O(r)$ Nyström variance evaluation $\sigma^2(x_*) = \max(0,\, k(x_*, x_*) - \sum_{j=1}^r p_j^2 / (\hat{\lambda}_j + \sigma_n^2))$.

---

## 6. Distributed `cauldrun-cluster` Ask/Tell & CAS Idempotence (`minimancer::distributed`)

`DistributedAskTellDriver` wraps any `AskTellSolver` over `cauldrun-cluster 0.3.0`'s `ClusterClient` or TLS 1.3 mTLS `PullCoordinator`:

1. **Deterministic SHA-256 CAS Memoization:** Each candidate maps deterministically to `action_key = SHA256("minimancer-eval-v1:" || problem_digest || fidelity || ieee754_le_bits(point))` (canonicalizing `-0.0` to `+0.0`). Before dispatching to remote peers, `CasMemoCache::get_verified` verifies both the index mapping and the stored blob's SHA-256 digest in `BlobStoreBackend` (`BlobStore` / `LocalCas`), guaranteeing corrupt or evicted entries can never return stale data.
2. **Zero-Lost-Evaluation Worker-Drop Resilience:** Uncached batch candidates execute as a single multi-chunk `ClusterJob` under `JobLimits { chunk_timeout, max_retries }` and `StragglerPolicy::adaptive()`. Abrupt worker crashes are retried transparently on surviving peers by `cauldrun-cluster`, while graceful peer shutdowns (`worker.shutdown()`) distinguished from local `StopSignal` cancellations trigger automatic wave re-dispatch on surviving peers. Coupled with periodic `DistributedCheckpointBundle` (`solver_checkpoint` + `cas_memo_json`) snapshots, interrupted runs resume with zero lost evaluations and instant CAS replay hits.
