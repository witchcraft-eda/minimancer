# minimancer

Pure-Rust nonlinear, constrained SQP / interior-point, gradient-enhanced Bayesian, evolutionary, and active-learning high-sigma optimization.

## Architecture

All five crates enforce `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and `#![no_std] + alloc` compatibility (including `wasm32-unknown-unknown`):

- `minimancer-core` — Domain-agnostic problem traits (`Objective`, `LeastSquaresResidual`, `ConstrainedProblem`, `MultiObjective`, `MultiFidelityObjective`), mixed `DesignSpace` (`Continuous`, `LogScale`, `Grid`, `Integer`, `Categorical`), deterministic `CounterRng`, `AskTellSolver` batch protocol, cancellation, and `serde` checkpoint/resume.
- `minimancer-local` — Levenberg–Marquardt, SVD-regularized damped Gauss–Newton, box-constrained `L-BFGS-B`, adaptive Nelder–Mead, `BOBYQA`-style quadratic trust-region interpolation, filter-line-search `SQP`, sparse primal-dual interior-point (`IPOPT`-class), and derivative verification.
- `minimancer-global` — `DE/best/1/bin`, `SHADE` / `L-SHADE`, active `CMA-ES` with `IPOP` restarts, constrained `NSGA-II` with exact 2D/3D hypervolume and `R2` indicators, and hybrid global-to-local pipelines.
- `minimancer-bayes` — Incremental $O(N^2)$ Cholesky GP & Gradient-Enhanced Kriging (`GEK`), Multi-Fidelity `MF-GEK`, `LogEI`/`UCB`/`CEI`/`qEI`/`qNEHVI`, mixed continuous/discrete `TuRBO` trust-region BO, and Solido-class active-learning high-sigma (`AK-MCS` / `AK-SS`) rare-event estimation.
- `minimancer` — Unified ergonomic facade, parallel `cauldrun` drivers, and `serde` resume helpers.

## License

Licensed under `AGPL-3.0-or-later`.
