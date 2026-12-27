# minimancer

Pure-Rust nonlinear, constrained SQP / interior-point, gradient-enhanced Bayesian, certified global branch-and-bound, continuous-box robust minimax, Bayesian `NUTS`/`HMC` back-fitting, evolutionary, active-learning high-sigma, and distributed `cauldrun-cluster` optimization.

## Architecture

All five crates enforce `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, `#![no_std] + alloc` algorithmic cores, `wasm32-unknown-unknown` compilation, and zero warm-loop heap allocations (`alloc_count == 0` counting-allocator verification):

- `minimancer-core` — Domain-agnostic problem traits (`Objective`, `LeastSquaresResidual`, `ConstrainedProblem`, `SparseConstrainedProblem`, `MultiObjective`, `MultiFidelityObjective`), mixed `DesignSpace` (`Continuous`, `LogScale`, `Grid`, `Integer`, `Categorical`, `DiscreteSet` with IEC `E6`–`E96` series and EDA `fingers`/`multiplicity`/`finfet_nfin`/`unit_cap_count` helpers + rounding-aware trust-region geometry), deterministic `CounterRng`, `AskTellSolver` batch protocol, `StopSignal` / `CauldrunControl` cancellation, and `serde` checkpoint/resume.
- `minimancer-local` — Levenberg–Marquardt (with Transtrum–Machta–Sethna geodesic acceleration and active-bound decoupling), SVD-regularized damped Gauss–Newton, box-constrained `L-BFGS-B` (Byrd–Lu–Nocedal–Zhu direct primal Woodbury subspace + $m \times m$ Schur Cholesky), adaptive Nelder–Mead, `BOBYQA` ($O((n_{pt}+n)^2)$ Powell rank-2 inverse-KKT + `ALTMOV` + active-set `TRSBOX` + rounding-aware `solve_in_space` mixed-integer/discrete-grid polish), filter-line-search `SQP`, sparse primal-dual interior-point (`IPOPT`-class over `gemmstone-sparse 0.5` supernodal KKT `LDLᵀ`), and derivative verification.
- `minimancer-global` — `DE/best/1/bin`, `SHADE` / `L-SHADE`, active `CMA-ES` with `IPOP` restarts, constrained `NSGA-II` with exact 2D/3D hypervolume and `R2` indicators, `GlobalLocalPipeline`, **Certified Global Branch-and-Bound** (`CertifiedGlobalMinimizer` via `MultiTaylorModel` + monotonicity/Hessian/Krawczyk pruning + parallel `cauldrun` waves), **Continuous-Box Robust Minimax** (`RobustMinimaxSolver` discovering hidden interior worst-case corners + `Cpk` design centering), and **Bayesian Posterior Back-Fitting** (`BayesianBackfitter` composing `L-BFGS-B` MAP warm-start + `#![no_std]` `NUTS`/`HMC` + split-$\hat{R}$ / ESS / credible intervals).
- `minimancer-bayes` — Direct analytical-LML `IncrementalGp` & single-block Gradient-Enhanced Kriging (`IncrementalGek`) over 4-way unrolled $O(N^2)$ `IncrementalCholesky`, Multi-Fidelity `MF-GEK`, zero-allocation `AcquisitionWorkspace` (`LogEI`/`UCB`/`CEI`/`qEI`), cached $O(P \log P)$ 2D/3D Pareto-box `MOBO` (`EHVI`/`qNEHVI` with rounding-aware discrete neighbor exploration), rounding-aware mixed continuous/discrete `TuRBO`, Solido-class active-learning high-sigma (`AK-MCS` / `AK-SS`, 8-query blocked million-point screening, rank-1 Saltelli Sobol Pareto), and **Large-$N$ Randomized Nyström PCG GP** (`NystromGp`, bridged directly onto published `gemmstone-lowrank 0.5`'s `NystromPcg` + `KernelLinOp` + `cauldrun` `Executor`, scaling cleanly past $N = 10{,}000$).
- `minimancer` — Unified ergonomic facade, `cauldrun` parallel drivers, `serde` resume helpers, and optional `cauldrun-cluster` distributed Ask/Tell driver (`feature = "cluster"`) with SHA-256 CAS memoization, straggler speculation, and crash-safe worker-drop recovery.

## Feature Matrix

- `default` — `std`, `local`, `global`, `bayes`, `parallel`, `sparse`
- `alloc` / `std` — `#![no_std] + alloc` core (supports `wasm32-unknown-unknown`) vs. full `std`
- `local`, `global`, `bayes` — modular solver families
- `sparse` — sparse symmetric KKT `LDLᵀ` backend for `InteriorPointSolver`
- `parallel` — deterministic `cauldrun-scheduler` multi-threading
- `serde` — full checkpoint / resume serialization
- `cluster` — distributed `cauldrun-cluster` Ask/Tell driver with SHA-256 CAS memoization
- `full` — all features enabled

## Apple Silicon Reference Scorecard (`0.2.0`)

Generated with `cargo run --release --example scorecard`:

```json
{
  "crate": "minimancer",
  "version": "0.2.0",
  "cpu_arch": "aarch64",
  "os": "macos",
  "workloads": {
    "lbfgsb_rosenbrock_20d": { "wall_ms": 0.099, "value": 2.460e-14, "iters": 131 },
    "shade_sphere_10d": { "wall_ms": 11.472, "value": 6.643e-8, "evals": 4000 },
    "sparse_ipopt_5000v": { "wall_ms": 13.433, "kkt": 5.936e-11, "iters": 13 },
    "ak_ss_5sigma_multimodal": { "wall_ms": 2274.385, "pf": 4.343e-7, "sigma": 4.919, "exact_evals": 180 },
    "certified_six_hump_camel": { "wall_ms": 1.816, "enclosure_width": 1.679e-8, "boxes": 75 },
    "robust_minimax_interior_3d": { "wall_ms": 2.507, "worst_value": 0.797, "interior_gap": 0.422, "cpk": 2.96 },
    "nuts_backfit_4x500_3d": { "wall_ms": 31.742, "max_split_rhat": 1.0037, "min_ess": 1557, "divergences": 0 },
    "nystrom_gp_10000x4": { "wall_ms": 42.470, "rank": 96 },
    "nystrom_pcg_gemmstone_500x4": { "wall_ms": 86.456, "rank": 128, "pcg_iters": 52, "rel_res": 5.812e-8 },
    "bobyqa_eda_mixed_e96_5d": { "wall_ms": 0.288, "value": 2.910e-13, "evals": 87 }
  }
}
```

## License

Licensed under `AGPL-3.0-or-later`.
