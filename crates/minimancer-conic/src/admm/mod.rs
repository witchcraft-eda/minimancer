//! OSQP-style sparse ADMM quadratic programming engine (`AdmmQpSolver` /
//! `AdmmQpWorkspace`) with modified Ruiz equilibration, single cached sparse
//! KKT `LDLᵀ` factorization, adaptive $\rho$ scheduling, primal/dual warm-starts,
//! exact primal and dual infeasibility certificates, and zero-allocation active-set
//! KKT polish.
//!
//! Solves general convex sparse quadratic programs:
//!
//! $$\min_{x \in \mathbb{R}^n} \frac{1}{2} x^\top P x + q^\top x \qquad
//!   \text{s.t.} \qquad l \le A x \le u$$
//!
//! supporting equalities ($l_i = u_i$), two-sided inequalities, one-sided bounds
//! ($l_i = -\infty$ or $u_i = +\infty$), unconstrained rows, and linear programs
//! ($P = 0$).

mod polish;

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result, StopSignal};

use crate::csc::CscMatrix;
use crate::kkt::QuasiDefiniteKktSolver;
use crate::ruiz::RuizScaling;

const RHO_MIN: f64 = 1e-6;
const RHO_MAX: f64 = 1e6;
const RHO_EQ_OVER_INEQ: f64 = 1e3;
const EQ_BOUND_TOL: f64 = 1e-10;
const MAX_RHO_UPDATES: usize = 32;

/// Termination status reported by [`AdmmQpSolver`] and [`AdmmQpWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AdmmQpStatus {
    /// Converged to target primal and dual tolerances.
    Solved,
    /// Terminated at `max_iterations` with loosely acceptable residuals (`<= 100 * tol`).
    SolvedInaccurate,
    /// Problem is provably primal infeasible (Farkas certificate available).
    PrimalInfeasible,
    /// Problem is provably dual infeasible / unbounded below (ray certificate available).
    DualInfeasible,
    /// Reached `max_iterations` without satisfying target tolerances.
    MaxIterations,
    /// Stopped early via [`StopSignal`].
    Cancelled,
}

/// Configuration options for [`AdmmQpSolver`] and [`AdmmQpWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdmmQpOptions {
    /// Absolute primal/dual feasibility tolerance (default `1e-8`).
    pub eps_abs: f64,
    /// Relative primal/dual feasibility tolerance (default `1e-8`).
    pub eps_rel: f64,
    /// Primal infeasibility certificate tolerance (default `1e-6`).
    pub eps_prim_inf: f64,
    /// Dual infeasibility certificate tolerance (default `1e-6`).
    pub eps_dual_inf: f64,
    /// Maximum ADMM iterations per solve (default `4000`).
    pub max_iterations: usize,
    /// Initial ADMM step-size penalty $\rho > 0$ (default `0.1`).
    pub rho: f64,
    /// Primal proximal regularization $\sigma > 0$ (default `1e-6`).
    pub sigma: f64,
    /// Over-relaxation parameter $\alpha \in (1.0, 1.8]$ (default `1.6`).
    pub alpha: f64,
    /// Enable adaptive $\rho$ updates based on residual ratio (default `true`).
    pub adaptive_rho: bool,
    /// Minimum iterations between adaptive $\rho$ checks (default `25`).
    pub adaptive_rho_interval: usize,
    /// Minimum ratio factor required to trigger a $\rho$ refactorization (default `5.0`).
    pub adaptive_rho_tolerance: f64,
    /// Iteration cadence for evaluating unscaled termination & infeasibility criteria (default `25`).
    pub check_termination: usize,
    /// Number of modified Ruiz equilibration sweeps during setup (`0` disables scaling; default `10`).
    pub scaling_iters: usize,
    /// Enable zero-allocation KKT active-set polish after ADMM convergence (default `true`).
    pub polish: bool,
    /// Iterative refinement steps during KKT polish (default `6`).
    pub polish_refine_iters: usize,
    /// Static regularization used in the active KKT polish system (default `1e-5`).
    pub polish_delta: f64,
    /// Retain primal/dual iterates across successive `solve` calls (default `true`).
    pub warm_start: bool,
}

impl Default for AdmmQpOptions {
    fn default() -> Self {
        Self {
            eps_abs: 1e-8,
            eps_rel: 1e-8,
            eps_prim_inf: 1e-6,
            eps_dual_inf: 1e-6,
            max_iterations: 4000,
            rho: 0.1,
            sigma: 1e-6,
            alpha: 1.6,
            adaptive_rho: true,
            adaptive_rho_interval: 25,
            adaptive_rho_tolerance: 5.0,
            check_termination: 25,
            scaling_iters: 10,
            polish: true,
            polish_refine_iters: 6,
            polish_delta: 1e-5,
            warm_start: true,
        }
    }
}

/// Sparse convex quadratic program specification:
///
/// $$\min_{x \in \mathbb{R}^n} \frac{1}{2} x^\top P x + q^\top x \qquad
///   \text{s.t.} \qquad l \le A x \le u.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdmmQpProblem {
    /// Upper-triangular (`row <= col`) positive semidefinite Hessian $P \in \mathbb{R}^{n \times n}$.
    pub p: CscMatrix,
    /// Linear objective vector $q \in \mathbb{R}^n$.
    pub q: Vec<f64>,
    /// Linear constraint matrix $A \in \mathbb{R}^{m \times n}$.
    pub a: CscMatrix,
    /// Lower constraint bounds $l \in (\mathbb{R} \cup \{-\infty\})^m$.
    pub lower: Vec<f64>,
    /// Upper constraint bounds $u \in (\mathbb{R} \cup \{+\infty\})^m$.
    pub upper: Vec<f64>,
}

impl AdmmQpProblem {
    /// Construct and validate an [`AdmmQpProblem`].
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-upper-triangular `p`, non-finite `q`,
    /// NaN bounds, or inverted bounds `lower[i] > upper[i]`.
    pub fn new(
        p: CscMatrix,
        q: Vec<f64>,
        a: CscMatrix,
        lower: Vec<f64>,
        upper: Vec<f64>,
    ) -> Result<Self> {
        let n = q.len();
        let m = a.nrows();

        if n == 0 {
            return Err(Error::InvalidParameter("QP dimension n must be >= 1"));
        }

        if p.nrows() != n || p.ncols() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: p.nrows(),
            });
        }

        p.validate_upper_triangular()?;

        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: a.ncols(),
            });
        }

        if lower.len() != m {
            return Err(Error::DimensionMismatch {
                expected: m,
                actual: lower.len(),
            });
        }

        if upper.len() != m {
            return Err(Error::DimensionMismatch {
                expected: m,
                actual: upper.len(),
            });
        }

        for &qi in &q {
            if !qi.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        for (index, (&lo, &hi)) in lower.iter().zip(upper.iter()).enumerate() {
            if lo.is_nan() || hi.is_nan() {
                return Err(Error::InvalidVariable {
                    index,
                    reason: "constraint bound cannot be NaN",
                });
            }

            if lo > hi {
                return Err(Error::InvalidVariable {
                    index,
                    reason: "constraint lower bound exceeds upper bound",
                });
            }
        }

        Ok(Self {
            p,
            q,
            a,
            lower,
            upper,
        })
    }
}

/// Complete solution, residual report, and optional infeasibility certificate
/// returned by [`AdmmQpSolver`] and [`AdmmQpWorkspace::solve`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdmmQpResult {
    /// Optimal primal variable $x^* \in \mathbb{R}^n$.
    pub x: Vec<f64>,
    /// Optimal dual multiplier $y^* \in \mathbb{R}^m$ satisfying $P x + q + A^\top y = 0$
    /// ($y_i \ge 0$ when upper bound active, $y_i \le 0$ when lower bound active).
    pub y: Vec<f64>,
    /// Optimal constraint values $z^* \approx A x^* \in [l, u]$.
    pub z: Vec<f64>,
    /// Optimal objective value $\frac{1}{2} (x^*)^\top P x^* + q^\top x^*$.
    pub objective_value: f64,
    /// Unscaled primal residual $\|A x - z\|_\infty$.
    pub primal_residual: f64,
    /// Unscaled dual residual $\|P x + q + A^\top y\|_\infty$.
    pub dual_residual: f64,
    /// Total ADMM iterations executed.
    pub iterations: usize,
    /// Number of adaptive $\rho$ refactorizations executed.
    pub rho_updates: usize,
    /// Whether active-set KKT polish succeeded and improved the solution.
    pub polished: bool,
    /// Termination status.
    pub status: AdmmQpStatus,
    /// Normalized Farkas certificate $v$ when `status == PrimalInfeasible`
    /// ($u^\top v_+ + l^\top v_- = -1$, $\|A^\top v\|_\infty \le \varepsilon_{\text{pinf}}$).
    pub primal_infeasibility_certificate: Option<Vec<f64>>,
    /// Normalized recession ray $d$ when `status == DualInfeasible`
    /// ($q^\top d = -1$, $\|P d\|_\infty \le \varepsilon_{\text{dinf}}$, $A d$ recession-feasible).
    pub dual_infeasibility_certificate: Option<Vec<f64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstraintKind {
    Equality,
    Inequality,
    Unconstrained,
}

impl ConstraintKind {
    #[inline]
    fn classify(lo: f64, hi: f64) -> Self {
        if !lo.is_finite() && !hi.is_finite() {
            Self::Unconstrained
        } else if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= EQ_BOUND_TOL {
            Self::Equality
        } else {
            Self::Inequality
        }
    }
}

/// Reusable, pattern-locked sparse ADMM QP workspace with **zero heap
/// allocations** across warm-started solves, linear/bound updates, and
/// pattern-preserving matrix value updates.
pub struct AdmmQpWorkspace {
    pub(super) n: usize,
    pub(super) m: usize,
    pub(super) options: AdmmQpOptions,
    pub(super) scaling: RuizScaling,
    pub(super) p_scaled: CscMatrix,
    pub(super) q_scaled: Vec<f64>,
    pub(super) a_scaled: CscMatrix,
    pub(super) l_scaled: Vec<f64>,
    pub(super) u_scaled: Vec<f64>,
    constraint_kind: Vec<ConstraintKind>,
    /// Current scalar base penalty `rho`.
    rho_base: f64,
    /// Per-row scaled penalty `rho_vec[i]` and inverse `rho_inv[i]`.
    rho_vec: Vec<f64>,
    rho_inv: Vec<f64>,
    /// Pre-analyzed sparse quasi-definite KKT solver.
    pub(super) kkt: QuasiDefiniteKktSolver,
    pub(super) p_kkt_slots: Vec<usize>,
    pub(super) a_kkt_slots: Vec<usize>,
    pub(super) kkt_diag_slots: Vec<usize>,
    pub(super) kkt_is_admm_factor: bool,
    /// Scaled ADMM primal/slack/dual iterates.
    pub(super) x_bar: Vec<f64>,
    pub(super) z_bar: Vec<f64>,
    pub(super) y_bar: Vec<f64>,
    /// Previous iterates for infeasibility difference checks (`dx`, `dy`).
    x_bar_prev: Vec<f64>,
    y_bar_prev: Vec<f64>,
    /// Unscaled solution buffers returned by borrow accessors (zero alloc).
    x_out: Vec<f64>,
    y_out: Vec<f64>,
    z_out: Vec<f64>,
    /// Pre-allocated ADMM and residual scratch vectors.
    pub(super) kkt_rhs: Vec<f64>,
    pub(super) ax_bar: Vec<f64>,
    pub(super) px_bar: Vec<f64>,
    pub(super) aty_bar: Vec<f64>,
    delta_x_bar: Vec<f64>,
    delta_y_bar: Vec<f64>,
    /// Pre-allocated infeasibility certificate buffer.
    cert_primal: Vec<f64>,
    cert_dual: Vec<f64>,
    has_primal_cert: bool,
    has_dual_cert: bool,
    /// Pre-allocated polish scratch buffers (zero alloc during polish!).
    pub(super) polish_active: Vec<i8>,
    pub(super) polish_rhs_b: Vec<f64>,
    pub(super) polish_sol: Vec<f64>,
    pub(super) polish_ir_res: Vec<f64>,
    /// Last solve diagnostics.
    pub(super) primal_residual: f64,
    pub(super) dual_residual: f64,
    objective_value: f64,
    iterations: usize,
    rho_updates: usize,
    polished: bool,
    status: AdmmQpStatus,
}

impl AdmmQpWorkspace {
    /// Analyze the sparse KKT sparsity pattern, run modified Ruiz equilibration,
    /// factor the initial quasi-definite KKT matrix, and pre-allocate all ADMM
    /// and polish buffers once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] for invalid options or
    /// [`Error::LinearAlgebra`] if sparse KKT analysis or factorization fails.
    pub fn new(problem: &AdmmQpProblem, options: AdmmQpOptions) -> Result<Self> {
        validate_options(&options)?;

        let n = problem.q.len();
        let m = problem.a.nrows();
        let kkt_dim = n + m;

        // Clone scaled working copies once during setup and equilibrate.
        let mut p_scaled = problem.p.clone();
        let mut q_scaled = problem.q.clone();
        let mut a_scaled = problem.a.clone();
        let mut l_scaled = problem.lower.clone();
        let mut u_scaled = problem.upper.clone();

        let mut scaling = RuizScaling::identity(n, m);
        scaling.equilibrate_qp(
            &mut p_scaled,
            &mut q_scaled,
            &mut a_scaled,
            &mut l_scaled,
            &mut u_scaled,
            options.scaling_iters,
        );

        let mut constraint_kind = Vec::with_capacity(m);

        for i in 0..m {
            constraint_kind.push(ConstraintKind::classify(l_scaled[i], u_scaled[i]));
        }

        // Build lower-triangular KKT column sparsity lists:
        // Upper-triangle P entry (r <= c) -> lower-triangle KKT entry (row = c, col = r).
        // A entry (i, j) -> lower-triangle KKT entry (row = n + i, col = j).
        let mut col_rows: Vec<Vec<usize>> = (0..kkt_dim).map(|c| vec![c]).collect();

        for c in 0..n {
            for &r in &p_scaled.row_idx()[p_scaled.col_ptr()[c]..p_scaled.col_ptr()[c + 1]] {
                col_rows[r].push(c);
            }
        }

        for (j, col) in col_rows.iter_mut().enumerate().take(n) {
            for &i in &a_scaled.row_idx()[a_scaled.col_ptr()[j]..a_scaled.col_ptr()[j + 1]] {
                col.push(n + i);
            }
        }

        for rows in &mut col_rows {
            rows.sort_unstable();
            rows.dedup();
        }

        let mut pos_diag_mask = vec![false; kkt_dim];

        for flag in pos_diag_mask.iter_mut().take(n) {
            *flag = true;
        }

        let kkt = QuasiDefiniteKktSolver::analyze(kkt_dim, &col_rows, &pos_diag_mask)?;
        let kkt_diag_slots = kkt.diag_slots().to_vec();

        // Pre-compute flat KKT slots for P and A for O(nnz) zero-alloc stamping.
        let mut p_kkt_slots = Vec::with_capacity(p_scaled.nnz());

        for c in 0..n {
            for &r in &p_scaled.row_idx()[p_scaled.col_ptr()[c]..p_scaled.col_ptr()[c + 1]] {
                let slot = kkt
                    .find_slot(c, r)
                    .ok_or(Error::LinearAlgebra("missing P slot in ADMM KKT"))?;
                p_kkt_slots.push(slot);
            }
        }

        let mut a_kkt_slots = Vec::with_capacity(a_scaled.nnz());

        for j in 0..n {
            for &i in &a_scaled.row_idx()[a_scaled.col_ptr()[j]..a_scaled.col_ptr()[j + 1]] {
                let slot = kkt
                    .find_slot(n + i, j)
                    .ok_or(Error::LinearAlgebra("missing A slot in ADMM KKT"))?;
                a_kkt_slots.push(slot);
            }
        }

        let rho_base = options.rho.clamp(RHO_MIN, RHO_MAX);
        let mut ws = Self {
            n,
            m,
            options,
            scaling,
            p_scaled,
            q_scaled,
            a_scaled,
            l_scaled,
            u_scaled,
            constraint_kind,
            rho_base,
            rho_vec: vec![rho_base; m],
            rho_inv: vec![1.0 / rho_base; m],
            kkt,
            p_kkt_slots,
            a_kkt_slots,
            kkt_diag_slots,
            kkt_is_admm_factor: false,
            x_bar: vec![0.0; n],
            z_bar: vec![0.0; m],
            y_bar: vec![0.0; m],
            x_bar_prev: vec![0.0; n],
            y_bar_prev: vec![0.0; m],
            x_out: vec![0.0; n],
            y_out: vec![0.0; m],
            z_out: vec![0.0; m],
            kkt_rhs: vec![0.0; kkt_dim],
            ax_bar: vec![0.0; m],
            px_bar: vec![0.0; n],
            aty_bar: vec![0.0; n],
            delta_x_bar: vec![0.0; n],
            delta_y_bar: vec![0.0; m],
            cert_primal: vec![0.0; m],
            cert_dual: vec![0.0; n],
            has_primal_cert: false,
            has_dual_cert: false,
            polish_active: vec![0; m],
            polish_rhs_b: vec![0.0; m],
            polish_sol: vec![0.0; kkt_dim],
            polish_ir_res: vec![0.0; kkt_dim],
            primal_residual: f64::INFINITY,
            dual_residual: f64::INFINITY,
            objective_value: 0.0,
            iterations: 0,
            rho_updates: 0,
            polished: false,
            status: AdmmQpStatus::MaxIterations,
        };

        ws.refresh_rho_vec();
        ws.stamp_and_factor_admm_kkt()?;

        Ok(ws)
    }

    /// Update the linear objective vector `q` in place with **zero heap
    /// allocations** and **zero KKT refactorization**.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-finite entries.
    pub fn update_q(&mut self, q: &[f64]) -> Result<()> {
        if q.len() != self.n {
            return Err(Error::DimensionMismatch {
                expected: self.n,
                actual: q.len(),
            });
        }

        let c_scale = self.scaling.c;

        for (j, &qj) in q.iter().enumerate() {
            if !qj.is_finite() {
                return Err(Error::NonFinite);
            }

            self.q_scaled[j] = c_scale * self.scaling.d[j] * qj;
        }

        Ok(())
    }

    /// Update constraint bounds `(lower, upper)` in place with **zero heap
    /// allocations**.
    ///
    /// Only triggers a KKT refactorization on the next solve if a constraint's
    /// classification changes (e.g., inequality becoming an equality or vice versa).
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, NaN values, or `lower[i] > upper[i]`.
    pub fn update_bounds(&mut self, lower: &[f64], upper: &[f64]) -> Result<()> {
        if lower.len() != self.m {
            return Err(Error::DimensionMismatch {
                expected: self.m,
                actual: lower.len(),
            });
        }

        if upper.len() != self.m {
            return Err(Error::DimensionMismatch {
                expected: self.m,
                actual: upper.len(),
            });
        }

        let mut kind_changed = false;

        for i in 0..self.m {
            let lo = lower[i];
            let hi = upper[i];

            if lo.is_nan() || hi.is_nan() {
                return Err(Error::InvalidVariable {
                    index: i,
                    reason: "constraint bound cannot be NaN",
                });
            }

            if lo > hi {
                return Err(Error::InvalidVariable {
                    index: i,
                    reason: "constraint lower bound exceeds upper bound",
                });
            }

            let ei = self.scaling.e[i];
            let lo_s = if lo.is_finite() { lo * ei } else { lo };
            let hi_s = if hi.is_finite() { hi * ei } else { hi };
            self.l_scaled[i] = lo_s;
            self.u_scaled[i] = hi_s;

            let next_kind = ConstraintKind::classify(lo_s, hi_s);

            if next_kind != self.constraint_kind[i] {
                self.constraint_kind[i] = next_kind;
                kind_changed = true;
            }
        }

        if kind_changed {
            self.refresh_rho_vec();
            self.kkt_is_admm_factor = false;
        }

        Ok(())
    }

    /// Update the nonzero values of `P` (upper triangle) and/or `A` in place
    /// keeping the identical sparsity pattern, with **zero heap allocations**
    /// and **zero symbolic re-analysis**.
    ///
    /// # Errors
    ///
    /// Rejects slice length mismatches, non-finite values, or KKT refactorization failure.
    pub fn update_values(
        &mut self,
        p_values: Option<&[f64]>,
        a_values: Option<&[f64]>,
    ) -> Result<()> {
        if let Some(pv) = p_values {
            if pv.len() != self.p_scaled.nnz() {
                return Err(Error::DimensionMismatch {
                    expected: self.p_scaled.nnz(),
                    actual: pv.len(),
                });
            }

            for &v in pv {
                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }
            }

            self.scaling.apply_p_values(pv, &mut self.p_scaled);
        }

        if let Some(av) = a_values {
            if av.len() != self.a_scaled.nnz() {
                return Err(Error::DimensionMismatch {
                    expected: self.a_scaled.nnz(),
                    actual: av.len(),
                });
            }

            for &v in av {
                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }
            }

            self.scaling.apply_a_values(av, &mut self.a_scaled);
        }

        self.stamp_and_factor_admm_kkt()?;
        Ok(())
    }

    /// Supply an explicit primal `x` and/or dual `y` warm-start in unscaled
    /// coordinates with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-finite values.
    pub fn warm_start(&mut self, x: Option<&[f64]>, y: Option<&[f64]>) -> Result<()> {
        if let Some(xv) = x {
            if xv.len() != self.n {
                return Err(Error::DimensionMismatch {
                    expected: self.n,
                    actual: xv.len(),
                });
            }

            for (j, &xj) in xv.iter().enumerate() {
                if !xj.is_finite() {
                    return Err(Error::NonFinite);
                }

                self.x_bar[j] = self.scaling.d_inv[j] * xj;
            }

            // Initialize slack z_bar = clamp(A_bar x_bar, l_bar, u_bar).
            self.a_scaled.mul_vec(&self.x_bar, &mut self.z_bar);

            for i in 0..self.m {
                self.z_bar[i] = self.z_bar[i].clamp(self.l_scaled[i], self.u_scaled[i]);
            }
        }

        if let Some(yv) = y {
            if yv.len() != self.m {
                return Err(Error::DimensionMismatch {
                    expected: self.m,
                    actual: yv.len(),
                });
            }

            let c_scale = self.scaling.c;

            for (i, &yi) in yv.iter().enumerate() {
                if !yi.is_finite() {
                    return Err(Error::NonFinite);
                }

                self.y_bar[i] = if self.constraint_kind[i] == ConstraintKind::Unconstrained {
                    0.0
                } else {
                    c_scale * self.scaling.e_inv[i] * yi
                };
            }
        }

        Ok(())
    }

    /// Reset internal primal/dual iterates to zero without allocating.
    pub fn cold_start(&mut self) {
        self.x_bar.fill(0.0);
        self.z_bar.fill(0.0);
        self.y_bar.fill(0.0);
    }

    /// Update solver options in place (preserving cached factorization unless
    /// `sigma` changed).
    ///
    /// # Errors
    ///
    /// Rejects invalid option parameters.
    pub fn set_options(&mut self, options: AdmmQpOptions) -> Result<()> {
        validate_options(&options)?;
        let sigma_changed = (options.sigma - self.options.sigma).abs() > 0.0;
        self.options = options;

        if sigma_changed {
            self.kkt_is_admm_factor = false;
        }

        Ok(())
    }

    /// Solve the QP completely in place with **zero heap allocations**.
    ///
    /// Inspect the resulting primal/dual solution via [`Self::x`], [`Self::y`],
    /// [`Self::z`], [`Self::primal_residual`], [`Self::dual_residual`], and
    /// [`Self::objective_value`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] if KKT factorization or triangular solve fails.
    #[allow(clippy::too_many_lines)]
    pub fn solve_in_place<S: StopSignal + ?Sized>(&mut self, stop: &S) -> Result<AdmmQpStatus> {
        let n = self.n;
        let m = self.m;

        if !self.options.warm_start {
            self.cold_start();
        }

        self.has_primal_cert = false;
        self.has_dual_cert = false;
        self.polished = false;
        self.iterations = 0;
        self.rho_updates = 0;

        if !self.kkt_is_admm_factor {
            self.stamp_and_factor_admm_kkt()?;
        }

        // Fast path for unconstrained QP (m == 0): direct solve + polish.
        if m == 0 {
            return self.solve_unconstrained();
        }

        let sigma = self.options.sigma;
        let alpha = self.options.alpha;
        let one_minus_alpha = 1.0 - alpha;
        let check_every = self.options.check_termination.max(1);
        let rho_interval = self.options.adaptive_rho_interval.max(check_every);

        let mut last_rho_iter = 0_usize;
        let mut status = AdmmQpStatus::MaxIterations;

        for iter in 1..=self.options.max_iterations {
            if iter % 32 == 1 {
                stop.wait_if_paused();

                if stop.is_cancelled() {
                    status = AdmmQpStatus::Cancelled;
                    self.iterations = iter - 1;
                    break;
                }
            }

            let check_now = iter % check_every == 0 || iter == self.options.max_iterations;

            if check_now {
                self.x_bar_prev.copy_from_slice(&self.x_bar);
                self.y_bar_prev.copy_from_slice(&self.y_bar);
            }

            // 1. Assemble KKT RHS: [sigma * x - q; z - rho_inv * y].
            for j in 0..n {
                self.kkt_rhs[j] = sigma * self.x_bar[j] - self.q_scaled[j];
            }

            for i in 0..m {
                self.kkt_rhs[n + i] = self.z_bar[i] - self.rho_inv[i] * self.y_bar[i];
            }

            // 2. Single cached sparse triangular solve (0 heap allocs!).
            self.kkt.solve_in_place(&mut self.kkt_rhs)?;

            // 3. Over-relaxed primal update, slack projection, and dual ascent.
            // Uses exact identity z_tilde = A x_tilde = z + rho_inv * (nu - y).
            for j in 0..n {
                self.x_bar[j] = alpha * self.kkt_rhs[j] + one_minus_alpha * self.x_bar[j];
            }

            for i in 0..m {
                let nu_i = self.kkt_rhs[n + i];
                let z_tilde = self.z_bar[i] + self.rho_inv[i] * (nu_i - self.y_bar[i]);
                let z_hat = alpha * z_tilde + one_minus_alpha * self.z_bar[i];

                if self.constraint_kind[i] == ConstraintKind::Unconstrained {
                    self.z_bar[i] = z_hat;
                    self.y_bar[i] = 0.0;
                } else {
                    let y_old = self.y_bar[i];
                    let z_next =
                        (z_hat + self.rho_inv[i] * y_old).clamp(self.l_scaled[i], self.u_scaled[i]);
                    self.z_bar[i] = z_next;
                    self.y_bar[i] = y_old + self.rho_vec[i] * (z_hat - z_next);
                }
            }

            if !check_now {
                continue;
            }

            self.iterations = iter;

            // 4. Evaluate unscaled primal/dual residuals and tolerances.
            let (prim_res, prim_scale, dual_res, dual_scale) = self.compute_unscaled_residuals();
            self.primal_residual = prim_res;
            self.dual_residual = dual_res;

            let eps_prim = self.options.eps_abs + self.options.eps_rel * prim_scale;
            let eps_dual = self.options.eps_abs + self.options.eps_rel * dual_scale;

            if prim_res <= eps_prim && dual_res <= eps_dual {
                status = AdmmQpStatus::Solved;
                break;
            }

            // 5. Check exact primal & dual infeasibility certificates.
            if self.check_primal_infeasible() {
                status = AdmmQpStatus::PrimalInfeasible;
                break;
            }

            if self.check_dual_infeasible() {
                status = AdmmQpStatus::DualInfeasible;
                break;
            }

            // 6. Adaptive rho update (Stellato et al. OSQP Section 5.2).
            if self.options.adaptive_rho
                && iter < self.options.max_iterations
                && iter - last_rho_iter >= rho_interval
                && self.rho_updates < MAX_RHO_UPDATES
            {
                let norm_p = prim_res / prim_scale.max(1e-10);
                let norm_d = dual_res / dual_scale.max(1e-10);

                if norm_p > 1e-14 && norm_d > 1e-14 {
                    let ratio = (norm_p / norm_d).sqrt();
                    let rho_candidate = (self.rho_base * ratio).clamp(RHO_MIN, RHO_MAX);
                    let tol_factor = self.options.adaptive_rho_tolerance.max(1.5);

                    if rho_candidate > self.rho_base * tol_factor
                        || rho_candidate < self.rho_base / tol_factor
                    {
                        self.rho_base = rho_candidate;
                        self.refresh_rho_vec();
                        self.stamp_and_factor_admm_kkt()?;
                        self.rho_updates += 1;
                        last_rho_iter = iter;
                    }
                }
            }
        }

        // Check inaccurate acceptance if max iterations reached.
        if status == AdmmQpStatus::MaxIterations {
            let (prim_res, prim_scale, dual_res, dual_scale) = self.compute_unscaled_residuals();
            self.primal_residual = prim_res;
            self.dual_residual = dual_res;

            let eps_prim_inacc = 100.0 * (self.options.eps_abs + self.options.eps_rel * prim_scale);
            let eps_dual_inacc = 100.0 * (self.options.eps_abs + self.options.eps_rel * dual_scale);

            if prim_res <= eps_prim_inacc && dual_res <= eps_dual_inacc {
                status = AdmmQpStatus::SolvedInaccurate;
            }
        }

        // 7. Optional zero-allocation KKT active-set polish.
        if self.options.polish
            && matches!(
                status,
                AdmmQpStatus::Solved | AdmmQpStatus::SolvedInaccurate | AdmmQpStatus::MaxIterations
            )
            && self.primal_residual.max(self.dual_residual) > 1e-12
            && self.try_polish(self.primal_residual, self.dual_residual)
        {
            self.polished = true;
            let (p_r, p_s, d_r, d_s) = self.compute_unscaled_residuals();
            self.primal_residual = p_r;
            self.dual_residual = d_r;

            if p_r <= self.options.eps_abs + self.options.eps_rel * p_s
                && d_r <= self.options.eps_abs + self.options.eps_rel * d_s
            {
                status = AdmmQpStatus::Solved;
            } else if p_r <= 100.0 * (self.options.eps_abs + self.options.eps_rel * p_s)
                && d_r <= 100.0 * (self.options.eps_abs + self.options.eps_rel * d_s)
            {
                status = AdmmQpStatus::SolvedInaccurate;
            }
        }

        // 8. Unscale final primal/dual solution and compute objective value.
        self.unscale_solution();
        self.status = status;

        Ok(status)
    }

    /// Solve the QP and return an owned [`AdmmQpResult`].
    ///
    /// # Errors
    ///
    /// Propagates linear algebra errors from [`Self::solve_in_place`].
    pub fn solve<S: StopSignal + ?Sized>(&mut self, stop: &S) -> Result<AdmmQpResult> {
        let status = self.solve_in_place(stop)?;

        let primal_infeasibility_certificate = if self.has_primal_cert {
            Some(self.cert_primal.clone())
        } else {
            None
        };
        let dual_infeasibility_certificate = if self.has_dual_cert {
            Some(self.cert_dual.clone())
        } else {
            None
        };

        Ok(AdmmQpResult {
            x: self.x_out.clone(),
            y: self.y_out.clone(),
            z: self.z_out.clone(),
            objective_value: self.objective_value,
            primal_residual: self.primal_residual,
            dual_residual: self.dual_residual,
            iterations: self.iterations,
            rho_updates: self.rho_updates,
            polished: self.polished,
            status,
            primal_infeasibility_certificate,
            dual_infeasibility_certificate,
        })
    }

    /// Optimal primal solution slice (unscaled, zero copy).
    #[inline]
    #[must_use]
    pub fn x(&self) -> &[f64] {
        &self.x_out
    }

    /// Optimal dual multiplier slice (unscaled, zero copy).
    #[inline]
    #[must_use]
    pub fn y(&self) -> &[f64] {
        &self.y_out
    }

    /// Optimal constraint value slice $z \approx A x$ (unscaled, zero copy).
    #[inline]
    #[must_use]
    pub fn z(&self) -> &[f64] {
        &self.z_out
    }

    /// Objective value $\frac{1}{2} x^\top P x + q^\top x$ at the last solution.
    #[inline]
    #[must_use]
    pub const fn objective_value(&self) -> f64 {
        self.objective_value
    }

    /// Unscaled primal residual $\|A x - z\|_\infty$.
    #[inline]
    #[must_use]
    pub const fn primal_residual(&self) -> f64 {
        self.primal_residual
    }

    /// Unscaled dual residual $\|P x + q + A^\top y\|_\infty$.
    #[inline]
    #[must_use]
    pub const fn dual_residual(&self) -> f64 {
        self.dual_residual
    }

    /// Number of ADMM iterations executed in the last solve.
    #[inline]
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Number of adaptive $\rho$ refactorizations in the last solve.
    #[inline]
    #[must_use]
    pub const fn rho_updates(&self) -> usize {
        self.rho_updates
    }

    /// Whether KKT polish succeeded in the last solve.
    #[inline]
    #[must_use]
    pub const fn polished(&self) -> bool {
        self.polished
    }

    /// Last termination status.
    #[inline]
    #[must_use]
    pub const fn status(&self) -> AdmmQpStatus {
        self.status
    }

    /// Borrowed Farkas primal infeasibility certificate when available.
    #[inline]
    #[must_use]
    pub fn primal_infeasibility_certificate(&self) -> Option<&[f64]> {
        if self.has_primal_cert {
            Some(&self.cert_primal)
        } else {
            None
        }
    }

    /// Borrowed recession-ray dual infeasibility certificate when available.
    #[inline]
    #[must_use]
    pub fn dual_infeasibility_certificate(&self) -> Option<&[f64]> {
        if self.has_dual_cert {
            Some(&self.cert_dual)
        } else {
            None
        }
    }

    fn refresh_rho_vec(&mut self) {
        let rho_eq = (self.rho_base * RHO_EQ_OVER_INEQ).clamp(RHO_MIN, RHO_MAX);

        for i in 0..self.m {
            let r = match self.constraint_kind[i] {
                ConstraintKind::Equality => rho_eq,
                ConstraintKind::Inequality => self.rho_base,
                ConstraintKind::Unconstrained => RHO_MIN,
            };
            self.rho_vec[i] = r;
            self.rho_inv[i] = 1.0 / r;
        }
    }

    fn stamp_and_factor_admm_kkt(&mut self) -> Result<()> {
        self.kkt.clear_values();
        let vals = self.kkt.values_mut();
        let sigma = self.options.sigma;

        for (k, &slot) in self.p_kkt_slots.iter().enumerate() {
            vals[slot] += self.p_scaled.values()[k];
        }

        for i in 0..self.n {
            vals[self.kkt_diag_slots[i]] += sigma;
        }

        for (k, &slot) in self.a_kkt_slots.iter().enumerate() {
            vals[slot] += self.a_scaled.values()[k];
        }

        for i in 0..self.m {
            vals[self.kkt_diag_slots[self.n + i]] = -self.rho_inv[i];
        }

        self.kkt.factor(false)?;
        self.kkt_is_admm_factor = true;
        Ok(())
    }

    fn solve_unconstrained(&mut self) -> Result<AdmmQpStatus> {
        let n = self.n;
        let sigma = self.options.sigma;

        // Solve (P + sigma I) x_bar = -q_bar iteratively (proximal point) to eliminate sigma,
        // or detect unboundedness if q has a component in ker(P).
        for iter in 1..=self.options.max_iterations.min(200) {
            self.x_bar_prev.copy_from_slice(&self.x_bar);

            for j in 0..n {
                self.kkt_rhs[j] = sigma * self.x_bar[j] - self.q_scaled[j];
            }

            self.kkt.solve_in_place(&mut self.kkt_rhs)?;
            self.x_bar.copy_from_slice(&self.kkt_rhs[..n]);
            self.iterations = iter;

            self.p_scaled
                .sym_upper_mul_vec(&self.x_bar, &mut self.px_bar);
            let mut dual_res = 0.0_f64;
            let mut dual_scale = 0.0_f64;

            for j in 0..n {
                let scale = self.scaling.c_inv * self.scaling.d_inv[j];
                let pxj = self.px_bar[j] * scale;
                let qj = self.q_scaled[j] * scale;
                dual_res = dual_res.max((pxj + qj).abs());
                dual_scale = dual_scale.max(pxj.abs()).max(qj.abs());
            }

            self.primal_residual = 0.0;
            self.dual_residual = dual_res;

            if dual_res <= self.options.eps_abs + self.options.eps_rel * dual_scale {
                self.unscale_solution();
                self.status = AdmmQpStatus::Solved;
                return Ok(AdmmQpStatus::Solved);
            }

            if self.check_dual_infeasible() {
                self.unscale_solution();
                self.status = AdmmQpStatus::DualInfeasible;
                return Ok(AdmmQpStatus::DualInfeasible);
            }
        }

        self.unscale_solution();
        self.status = AdmmQpStatus::MaxIterations;
        Ok(AdmmQpStatus::MaxIterations)
    }

    fn compute_unscaled_residuals(&mut self) -> (f64, f64, f64, f64) {
        let n = self.n;
        let m = self.m;

        self.a_scaled.mul_vec(&self.x_bar, &mut self.ax_bar);
        self.p_scaled
            .sym_upper_mul_vec(&self.x_bar, &mut self.px_bar);
        self.a_scaled
            .mul_transpose_vec(&self.y_bar, &mut self.aty_bar);

        let mut prim_res = 0.0_f64;
        let mut prim_scale = 0.0_f64;

        for i in 0..m {
            let e_inv = self.scaling.e_inv[i];
            let axi = self.ax_bar[i] * e_inv;
            let zi = self.z_bar[i] * e_inv;
            prim_res = prim_res.max((axi - zi).abs());
            prim_scale = prim_scale.max(axi.abs()).max(zi.abs());
        }

        let mut dual_res = 0.0_f64;
        let mut dual_scale = 0.0_f64;
        let c_inv = self.scaling.c_inv;

        for j in 0..n {
            let scale = c_inv * self.scaling.d_inv[j];
            let pxj = self.px_bar[j] * scale;
            let qj = self.q_scaled[j] * scale;
            let atyj = self.aty_bar[j] * scale;
            dual_res = dual_res.max((pxj + qj + atyj).abs());
            dual_scale = dual_scale.max(pxj.abs()).max(qj.abs()).max(atyj.abs());
        }

        (prim_res, prim_scale, dual_res, dual_scale)
    }

    /// OSQP Proposition 3.1 exact Farkas primal infeasibility check using
    /// unscaled `delta_y = c^-1 E (y_bar - y_bar_prev)`.
    fn check_primal_infeasible(&mut self) -> bool {
        let n = self.n;
        let m = self.m;
        let mut dy_unscaled_inf = 0.0_f64;
        let c_inv = self.scaling.c_inv;

        for i in 0..m {
            let d = self.y_bar[i] - self.y_bar_prev[i];
            self.delta_y_bar[i] = d;
            let d_unscaled = (c_inv * self.scaling.e[i] * d).abs();
            dy_unscaled_inf = dy_unscaled_inf.max(d_unscaled);
        }

        if dy_unscaled_inf <= 1e-14 || !dy_unscaled_inf.is_finite() {
            return false;
        }

        // Compute support function s_val = u^T (dy)_+ + l^T (dy)_- = c^-1 (u_bar^T (dy_bar)_+ + l_bar^T (dy_bar)_-).
        let mut support_bar = 0.0_f64;
        let zero_guard = 1e-12 * dy_unscaled_inf;

        for i in 0..m {
            let d_bar = self.delta_y_bar[i];
            let d_unscaled = c_inv * self.scaling.e[i] * d_bar;

            if d_unscaled > zero_guard {
                if !self.u_scaled[i].is_finite() {
                    return false;
                }

                support_bar += self.u_scaled[i] * d_bar;
            } else if d_unscaled < -zero_guard {
                if !self.l_scaled[i].is_finite() {
                    return false;
                }

                support_bar += self.l_scaled[i] * d_bar;
            }
        }

        let support = c_inv * support_bar;

        if support >= -1e-12 * dy_unscaled_inf {
            return false;
        }

        // Check ||A^T dy||_inf <= eps_prim_inf * (-support).
        self.a_scaled
            .mul_transpose_vec(&self.delta_y_bar, &mut self.aty_bar);
        let mut at_dy_inf = 0.0_f64;

        for j in 0..n {
            let v = (c_inv * self.scaling.d_inv[j] * self.aty_bar[j]).abs();
            at_dy_inf = at_dy_inf.max(v);
        }

        if at_dy_inf <= self.options.eps_prim_inf * (-support) {
            let inv_neg_s = 1.0 / (-support);

            for i in 0..m {
                self.cert_primal[i] = c_inv * self.scaling.e[i] * self.delta_y_bar[i] * inv_neg_s;
            }

            self.has_primal_cert = true;
            return true;
        }

        false
    }

    /// OSQP Proposition 3.2 exact recession-ray dual infeasibility check using
    /// unscaled `delta_x = D (x_bar - x_bar_prev)`.
    fn check_dual_infeasible(&mut self) -> bool {
        let n = self.n;
        let m = self.m;
        let mut dx_unscaled_inf = 0.0_f64;

        for j in 0..n {
            let d = self.x_bar[j] - self.x_bar_prev[j];
            self.delta_x_bar[j] = d;
            dx_unscaled_inf = dx_unscaled_inf.max((self.scaling.d[j] * d).abs());
        }

        if dx_unscaled_inf <= 1e-14 || !dx_unscaled_inf.is_finite() {
            return false;
        }

        let mut q_dot_bar = 0.0_f64;

        for j in 0..n {
            q_dot_bar += self.q_scaled[j] * self.delta_x_bar[j];
        }

        let q_dot = self.scaling.c_inv * q_dot_bar;

        if q_dot >= -1e-12 * dx_unscaled_inf {
            return false;
        }

        let tol_scale = self.options.eps_dual_inf * (-q_dot);

        // Check ||P dx||_inf <= eps_dual_inf * (-q^T dx).
        self.p_scaled
            .sym_upper_mul_vec(&self.delta_x_bar, &mut self.px_bar);
        let c_inv = self.scaling.c_inv;

        for j in 0..n {
            let v = (c_inv * self.scaling.d_inv[j] * self.px_bar[j]).abs();

            if v > tol_scale {
                return false;
            }
        }

        // Check A dx is recession-feasible w.r.t. [l, u].
        if m > 0 {
            self.a_scaled.mul_vec(&self.delta_x_bar, &mut self.ax_bar);

            for i in 0..m {
                let ad_i = self.scaling.e_inv[i] * self.ax_bar[i];

                if self.u_scaled[i].is_finite() && ad_i > tol_scale {
                    return false;
                }

                if self.l_scaled[i].is_finite() && ad_i < -tol_scale {
                    return false;
                }
            }
        }

        let inv_neg_q = 1.0 / (-q_dot);

        for j in 0..n {
            self.cert_dual[j] = self.scaling.d[j] * self.delta_x_bar[j] * inv_neg_q;
        }

        self.has_dual_cert = true;
        true
    }

    fn unscale_solution(&mut self) {
        let n = self.n;
        let m = self.m;
        let c_inv = self.scaling.c_inv;

        for j in 0..n {
            self.x_out[j] = self.scaling.d[j] * self.x_bar[j];
        }

        for i in 0..m {
            self.z_out[i] = self.scaling.e_inv[i] * self.z_bar[i];
            self.y_out[i] = c_inv * self.scaling.e[i] * self.y_bar[i];
        }

        let quad_bar = self.p_scaled.sym_upper_quad_form(&self.x_bar);
        let lin_bar: f64 = self
            .q_scaled
            .iter()
            .zip(self.x_bar.iter())
            .map(|(&qj, &xj)| qj * xj)
            .sum();
        self.objective_value = c_inv * (0.5 * quad_bar + lin_bar);
    }
}

/// Stateless ergonomic facade for one-shot sparse ADMM QP solves.
///
/// For repeated parametric / MPC / SQP subproblems sharing a sparsity pattern,
/// prefer constructing [`AdmmQpWorkspace`] once and calling
/// [`AdmmQpWorkspace::update_q`], [`AdmmQpWorkspace::update_bounds`],
/// [`AdmmQpWorkspace::update_values`], and [`AdmmQpWorkspace::solve_in_place`].
#[derive(Clone, Copy, Debug)]
pub struct AdmmQpSolver {
    options: AdmmQpOptions,
}

impl AdmmQpSolver {
    /// Construct a new [`AdmmQpSolver`] with the specified options.
    #[inline]
    #[must_use]
    pub const fn new(options: AdmmQpOptions) -> Self {
        Self { options }
    }

    /// Borrow configured [`AdmmQpOptions`].
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &AdmmQpOptions {
        &self.options
    }

    /// Solve a sparse convex [`AdmmQpProblem`] to optimality or infeasibility certification.
    ///
    /// # Errors
    ///
    /// Rejects invalid options or sparse KKT factorization failures.
    pub fn solve<S: StopSignal + ?Sized>(
        &self,
        problem: &AdmmQpProblem,
        stop: &S,
    ) -> Result<AdmmQpResult> {
        let mut ws = AdmmQpWorkspace::new(problem, self.options)?;
        ws.solve(stop)
    }
}

fn validate_options(options: &AdmmQpOptions) -> Result<()> {
    if !options.eps_abs.is_finite() || options.eps_abs < 0.0 {
        return Err(Error::InvalidParameter("eps_abs must be finite and >= 0"));
    }

    if !options.eps_rel.is_finite() || options.eps_rel < 0.0 {
        return Err(Error::InvalidParameter("eps_rel must be finite and >= 0"));
    }

    if !options.rho.is_finite() || options.rho <= 0.0 {
        return Err(Error::InvalidParameter("rho must be finite and > 0"));
    }

    if !options.sigma.is_finite() || options.sigma <= 0.0 {
        return Err(Error::InvalidParameter("sigma must be finite and > 0"));
    }

    if !options.alpha.is_finite() || options.alpha <= 0.0 || options.alpha >= 2.0 {
        return Err(Error::InvalidParameter("alpha must lie in (0, 2)"));
    }

    if options.max_iterations == 0 {
        return Err(Error::InvalidParameter("max_iterations must be >= 1"));
    }

    Ok(())
}
