//! Clarabel-class Homogeneous Self-Dual (HSD) sparse conic interior-point
//! solver (`ConicIpSolver` / `ConicIpWorkspace`).
//!
//! Solves general sparse quadratic-conic programs:
//!
//! $$\min_{x \in \mathbb{R}^n,\; s \in \mathbb{R}^m}
//!   \frac{1}{2} x^\top P x + q^\top x \qquad
//!   \text{s.t.} \qquad A x + s = b, \quad s \in \mathcal{K}$$
//!
//! where $\mathcal{K} = \mathcal{K}_1 \times \dots \times \mathcal{K}_p$ is any
//! Cartesian product of [`ConeSpec::Zero`], [`ConeSpec::Nonnegative`],
//! [`ConeSpec::SecondOrder`], [`ConeSpec::PsdTriangle`] (with optional automatic
//! chordal clique decomposition for sparse SDPs), and [`ConeSpec::Exponential`].

mod hsd;

use alloc::vec::Vec;

use minimancer_core::{Error, Result, StopSignal};

use crate::cones::ConeSpec;
use crate::cones::chordal::DEFAULT_CHORDAL_MIN_DIM;
use crate::csc::CscMatrix;

pub use hsd::ConicIpWorkspace;

/// Termination status reported by [`ConicIpSolver`] and [`ConicIpWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConicIpStatus {
    /// Converged to target primal, dual, and duality-gap tolerances.
    Solved,
    /// Terminated with relaxed tolerances (`<= 100 * tol`) after max iterations or step stall.
    SolvedInaccurate,
    /// Problem is provably primal infeasible (Farkas dual certificate available in `z`).
    PrimalInfeasible,
    /// Problem is provably dual infeasible / primal unbounded (recession ray available in `x, s`).
    DualInfeasible,
    /// Reached `max_iterations` without converging.
    MaxIterations,
    /// Numerical breakdown or step-length collapse.
    NumericalError,
    /// Stopped early via [`StopSignal`].
    Cancelled,
}

/// Configuration options for [`ConicIpSolver`] and [`ConicIpWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConicIpOptions {
    /// Maximum interior-point iterations (default `200`).
    pub max_iterations: usize,
    /// Target absolute duality gap tolerance (default `5e-9`).
    pub tol_gap_abs: f64,
    /// Target relative duality gap tolerance (default `2e-9`).
    pub tol_gap_rel: f64,
    /// Target primal/dual feasibility tolerance (default `3e-9`).
    pub tol_feas: f64,
    /// Target infeasibility certificate tolerance (default `1e-8`).
    pub tol_infeas: f64,
    /// Number of cone-invariant Ruiz equilibration sweeps (`0` disables scaling; default `10`).
    pub scaling_iters: usize,
    /// Static KKT diagonal regularization floor (default `1e-9`).
    pub static_reg_constant: f64,
    /// Maximum iterative refinement steps per KKT linear solve (default `10`).
    pub iterative_refinement_steps: usize,
    /// Fraction-to-the-boundary step damping $\gamma \in (0, 1)$ (default `0.99`).
    pub max_step_fraction: f64,
    /// Enable automatic chordal clique decomposition on sparse `PsdTriangle` cones (default `true`).
    pub chordal_decomposition: bool,
    /// Minimum PSD matrix side dimension $r$ before attempting chordal decomposition (default `6`).
    pub chordal_min_dim: usize,
}

impl Default for ConicIpOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            tol_gap_abs: 5e-9,
            tol_gap_rel: 2e-9,
            tol_feas: 3e-9,
            tol_infeas: 1e-8,
            scaling_iters: 10,
            static_reg_constant: 1e-9,
            iterative_refinement_steps: 10,
            max_step_fraction: 0.99,
            chordal_decomposition: true,
            chordal_min_dim: DEFAULT_CHORDAL_MIN_DIM,
        }
    }
}

/// Sparse quadratic-conic program specification:
///
/// $$\min_{x \in \mathbb{R}^n,\; s \in \mathbb{R}^m}
///   \frac{1}{2} x^\top P x + q^\top x \qquad
///   \text{s.t.} \qquad A x + s = b, \quad s \in \mathcal{K}.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConicIpProblem {
    /// Upper-triangular (`row <= col`) positive semidefinite Hessian $P \in \mathbb{R}^{n \times n}$.
    pub p: CscMatrix,
    /// Linear objective vector $q \in \mathbb{R}^n$.
    pub q: Vec<f64>,
    /// Linear constraint matrix $A \in \mathbb{R}^{m \times n}$.
    pub a: CscMatrix,
    /// Constraint right-hand side $b \in \mathbb{R}^m$.
    pub b: Vec<f64>,
    /// Ordered list of cones whose dimensions sum to `m`.
    pub cones: Vec<ConeSpec>,
}

impl ConicIpProblem {
    /// Construct and validate a [`ConicIpProblem`].
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-upper-triangular `p`, invalid cone
    /// specs, cone dimension sum mismatches, or non-finite vectors.
    pub fn new(
        p: CscMatrix,
        q: Vec<f64>,
        a: CscMatrix,
        b: Vec<f64>,
        cones: Vec<ConeSpec>,
    ) -> Result<Self> {
        let n = q.len();
        let m = b.len();

        if n == 0 {
            return Err(Error::InvalidParameter("conic dimension n must be >= 1"));
        }

        if p.nrows() != n || p.ncols() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: p.nrows(),
            });
        }

        p.validate_upper_triangular()?;

        if a.nrows() != m {
            return Err(Error::DimensionMismatch {
                expected: m,
                actual: a.nrows(),
            });
        }

        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: a.ncols(),
            });
        }

        for &qi in &q {
            if !qi.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        for &bi in &b {
            if !bi.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        let mut cone_dim_sum = 0_usize;

        for &cone in &cones {
            cone.validate()?;
            cone_dim_sum += cone.dim();
        }

        if cone_dim_sum != m {
            return Err(Error::DimensionMismatch {
                expected: m,
                actual: cone_dim_sum,
            });
        }

        Ok(Self { p, q, a, b, cones })
    }
}

/// Summary of a single zero-allocation interior-point iteration executed by
/// [`ConicIpWorkspace::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConicIpStepSummary {
    /// 1-based iteration counter.
    pub iteration: usize,
    /// Unscaled primal residual $\|A x + s - b\|_\infty$.
    pub primal_residual: f64,
    /// Unscaled dual residual $\|P x + A^\top z + q\|_\infty$.
    pub dual_residual: f64,
    /// Absolute duality gap $|p_{\text{obj}} - d_{\text{obj}}|$.
    pub gap_abs: f64,
    /// Complementarity measure $\mu = (s^\top z + \tau \kappa) / (\nu + 1)$.
    pub mu: f64,
    /// Combined step length $\alpha \in (0, 1]$.
    pub step_length: f64,
    /// Homogeneous primal scale $\tau$.
    pub tau: f64,
    /// Homogeneous dual scale $\kappa$.
    pub kappa: f64,
    /// Current status (either `MaxIterations` while still running, or terminal status).
    pub status: ConicIpStatus,
}

/// Complete primal-dual solution, KKT residuals, and certificate report returned
/// by [`ConicIpSolver`] and [`ConicIpWorkspace::solve`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConicIpResult {
    /// Optimal primal decision vector $x^* \in \mathbb{R}^n$ (or recession ray $x$ if `DualInfeasible`).
    pub x: Vec<f64>,
    /// Optimal primal slack vector $s^* \in \mathcal{K}$ (or recession slack $s$ if `DualInfeasible`).
    pub s: Vec<f64>,
    /// Optimal dual multiplier $z^* \in \mathcal{K}^*$ (or Farkas certificate $z$ if `PrimalInfeasible`).
    pub z: Vec<f64>,
    /// Primal objective $\frac{1}{2} x^\top P x + q^\top x$.
    pub primal_objective: f64,
    /// Dual objective $-\frac{1}{2} x^\top P x - b^\top z$.
    pub dual_objective: f64,
    /// Unscaled primal feasibility residual $\|A x + s - b\|_\infty$.
    pub primal_residual: f64,
    /// Unscaled dual feasibility residual $\|P x + A^\top z + q\|_\infty$.
    pub dual_residual: f64,
    /// Absolute duality gap $|p_{\text{obj}} - d_{\text{obj}}|$.
    pub gap_abs: f64,
    /// Relative duality gap $|p_{\text{obj}} - d_{\text{obj}}| / \max(1, |p_{\text{obj}}|, |d_{\text{obj}}|)$.
    pub gap_rel: f64,
    /// Total interior-point iterations completed.
    pub iterations: usize,
    /// Number of sparse PSD cones automatically decomposed via chordal cliques (`0` if none).
    pub chordal_decomposed_cones: usize,
    /// Total chordal cliques generated across decomposed PSD cones (`0` if none).
    pub chordal_total_cliques: usize,
    /// Termination status.
    pub status: ConicIpStatus,
}

/// Stateless ergonomic facade for one-shot sparse conic interior-point solves.
///
/// For zero-allocation inner-iteration stepping or repeated parametric solves
/// with updated `q`/`b`, construct [`ConicIpWorkspace`] directly.
#[derive(Clone, Copy, Debug)]
pub struct ConicIpSolver {
    options: ConicIpOptions,
}

impl ConicIpSolver {
    /// Construct a new [`ConicIpSolver`] with the specified options.
    #[inline]
    #[must_use]
    pub const fn new(options: ConicIpOptions) -> Self {
        Self { options }
    }

    /// Borrow configured [`ConicIpOptions`].
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &ConicIpOptions {
        &self.options
    }

    /// Solve a sparse quadratic-conic program [`ConicIpProblem`].
    ///
    /// # Errors
    ///
    /// Rejects invalid options or sparse KKT analysis/factorization failures.
    pub fn solve<S: StopSignal + ?Sized>(
        &self,
        problem: &ConicIpProblem,
        stop: &S,
    ) -> Result<ConicIpResult> {
        let mut ws = ConicIpWorkspace::new(problem, self.options)?;
        ws.solve(stop)
    }
}

pub(super) fn validate_options(options: &ConicIpOptions) -> Result<()> {
    if options.max_iterations == 0 {
        return Err(Error::InvalidParameter("max_iterations must be >= 1"));
    }

    if !options.tol_gap_abs.is_finite() || options.tol_gap_abs < 0.0 {
        return Err(Error::InvalidParameter(
            "tol_gap_abs must be finite and >= 0",
        ));
    }

    if !options.tol_gap_rel.is_finite() || options.tol_gap_rel < 0.0 {
        return Err(Error::InvalidParameter(
            "tol_gap_rel must be finite and >= 0",
        ));
    }

    if !options.tol_feas.is_finite() || options.tol_feas < 0.0 {
        return Err(Error::InvalidParameter("tol_feas must be finite and >= 0"));
    }

    if !options.tol_infeas.is_finite() || options.tol_infeas <= 0.0 {
        return Err(Error::InvalidParameter("tol_infeas must be finite and > 0"));
    }

    if !options.static_reg_constant.is_finite() || options.static_reg_constant <= 0.0 {
        return Err(Error::InvalidParameter(
            "static_reg_constant must be finite and > 0",
        ));
    }

    if !options.max_step_fraction.is_finite()
        || options.max_step_fraction <= 0.0
        || options.max_step_fraction >= 1.0
    {
        return Err(Error::InvalidParameter(
            "max_step_fraction must lie strictly in (0, 1)",
        ));
    }

    Ok(())
}
