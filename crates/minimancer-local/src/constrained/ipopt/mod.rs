//! `IPOPT`-class Sparse & Dense Primal-Dual Interior-Point NLP Solver.
//!
//! Solves smooth general constrained nonlinear programs:
//!
//! $$\min_{x \in \mathbb{R}^n} f(x) \quad \text{s.t.} \quad
//!   h(x) = 0, \quad g(x) \le 0, \quad l \le x \le u$$
//!
//! Features:
//! - Zero-allocation sparse KKT `LDLᵀ` refactorization via `gemmstone-sparse`
//!   ([`SparseKktWorkspace`] / [`InteriorPointWorkspace`]).
//! - Compact Byrd–Nocedal–Schnabel L-BFGS and indefinite L-SR1 bordered sparse
//!   KKT augmentation ($B_k = \sigma_k I - W_k M_k^{-1} W_k^\top$) preserving
//!   $O(n \cdot m)$ memory and zero warm-loop heap allocations.
//! - Full Wächter–Biegler Feasibility Restoration Phase via condensed elastic
//!   slacks $(p, n \ge 0)$ with local infeasibility certification.
//! - Mehrotra affine predictor–corrector, Second-Order Correction (SOC), and
//!   Algorithm IC inertia correction.

mod compact_qn;
mod helpers;
mod kkt;
mod restoration;

use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    AdjointEvalStats, AdjointToConstrainedProblem, Bounds, ConstrainedProblem, Error,
    MultiOutputAdjointProblem, Result, SparseConstrainedProblem, SparseEntry, StopSignal,
    TerminationReason,
};

pub use kkt::SparseKktWorkspace;

use self::compact_qn::{CompactQnKind, CompactQuasiNewton};
use self::helpers::{
    IpoptBoundsView, IpoptFilter, IpoptStateView, IpoptStepMut, IpoptStepView,
    assemble_barrier_rhs, barrier_directional_deriv, barrier_objective,
    compute_complementarity_pair, compute_ipopt_residuals, compute_jt_y, constraint_violation_l1,
    eval_fd_lagrangian_hessian, max_dual_step, max_primal_step, recover_primal_dual_steps,
};
use self::kkt::{KktEngine, KktSystemData, factor_with_inertia_correction};
use self::restoration::{
    RestorationConfig, RestorationOutcome, RestorationState, RestorationWorkspace,
    run_feasibility_restoration,
};
use super::{
    ConstrainedResult, DenseKktView, compute_dense_kkt, eval_eq_jac, eval_ineq_jac, eval_obj_grad,
    eval_obj_grad_fd_only, validate_x0,
};

const DEFAULT_LIMITED_MEMORY: usize = 8;

/// Lagrangian Hessian strategy for [`InteriorPointSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HessianApproximation {
    /// Use exact analytical Lagrangian Hessian when available, otherwise
    /// compact L-BFGS bordered KKT ($O(n \cdot m)$ memory).
    Auto,
    /// Force compact L-BFGS bordered KKT approximation (default memory `8`,
    /// $O(n \cdot m)$ memory, zero dense $O(n^2)$ allocation).
    Bfgs,
    /// Approximate the Lagrangian Hessian via central finite differences of $\nabla_x \mathcal{L}$
    /// (accurate for small dense problems without analytical Hessians).
    FiniteDifference,
    /// Compact Byrd–Nocedal–Schnabel L-BFGS embedded as $2m$ bordered rows/cols
    /// inside [`SparseKktWorkspace`] (`O(n * m)` memory).
    LimitedMemoryBfgs {
        /// Number of recent curvature pairs `m` retained (clamped to `>= 1`).
        memory: usize,
    },
    /// Compact indefinite L-SR1 embedded as $m$ bordered rows/cols inside
    /// [`SparseKktWorkspace`] (`O(n * m)` memory, captures negative curvature).
    LimitedMemorySr1 {
        /// Number of recent curvature pairs `m` retained (clamped to `>= 1`).
        memory: usize,
    },
}

/// Configuration options for [`InteriorPointSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InteriorPointOptions {
    /// Target KKT optimality tolerance $\max(\text{primal}, \text{dual}, \text{comp}) \le \text{kkt\_tol}$ (default `1e-9`).
    pub kkt_tol: f64,
    /// Maximum interior-point iterations (default `300`).
    pub max_iterations: usize,
    /// Initial log-barrier parameter $\mu_0 > 0$ (default `0.1`).
    pub initial_mu: f64,
    /// Minimum barrier parameter floor (default `1e-12`).
    pub min_mu: f64,
    /// Monotone barrier reduction factor $\kappa_\mu \in (0, 1)$ (default `0.2`).
    pub mu_linear_decrease_factor: f64,
    /// Superlinear barrier reduction exponent $\theta_\mu \in (1, 2)$ (default `1.5`).
    pub mu_superlinear_decrease_power: f64,
    /// Fraction-to-the-boundary floor $\tau_{\min} \in (0.9, 1)$ (default `0.995`).
    pub tau_min: f64,
    /// Enable Mehrotra affine-probing predictor–corrector acceleration on sparse/exact-Hessian steps (default `true`).
    pub use_mehrotra: bool,
    /// Enable Second-Order Correction (SOC) against the Maratos effect (default `true`).
    pub use_soc: bool,
    /// Hessian approximation policy (default `Auto`).
    pub hessian_approximation: HessianApproximation,
}

impl Default for InteriorPointOptions {
    fn default() -> Self {
        Self {
            kkt_tol: 1e-9,
            max_iterations: 300,
            initial_mu: 0.1,
            min_mu: 1e-12,
            mu_linear_decrease_factor: 0.2,
            mu_superlinear_decrease_power: 1.5,
            tau_min: 0.995,
            use_mehrotra: true,
            use_soc: true,
            hessian_approximation: HessianApproximation::Auto,
        }
    }
}

/// Summary of a zero-allocation [`InteriorPointSolver::solve_sparse_in_place`] run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IpoptStepSummary {
    /// Final objective value $f(x^*)$.
    pub value: f64,
    /// Unscaled primal infeasibility.
    pub primal_feasibility: f64,
    /// Unscaled dual stationarity residual.
    pub dual_feasibility: f64,
    /// Unscaled complementarity residual.
    pub complementarity: f64,
    /// Overall KKT optimality residual $\max(\text{primal}, \text{dual}, \text{comp})$.
    pub kkt_residual: f64,
    /// Total objective/constraint evaluations performed.
    pub evaluations: usize,
    /// Total gradient/Jacobian evaluations performed.
    pub gradient_evaluations: usize,
    /// Total major interior-point iterations completed.
    pub iterations: usize,
    /// Number of Wächter–Biegler feasibility restoration phases triggered.
    pub restoration_count: usize,
    /// Reason the solver terminated.
    pub termination: TerminationReason,
}

/// Resolved internal Hessian execution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedHessianMode {
    Exact,
    CompactQn(CompactQnKind, usize),
}

fn resolve_sparse_hessian_mode(approx: HessianApproximation) -> ResolvedHessianMode {
    match approx {
        HessianApproximation::Auto | HessianApproximation::FiniteDifference => {
            ResolvedHessianMode::Exact
        }
        HessianApproximation::Bfgs => {
            ResolvedHessianMode::CompactQn(CompactQnKind::Lbfgs, DEFAULT_LIMITED_MEMORY)
        }
        HessianApproximation::LimitedMemoryBfgs { memory } => {
            ResolvedHessianMode::CompactQn(CompactQnKind::Lbfgs, memory.max(1))
        }
        HessianApproximation::LimitedMemorySr1 { memory } => {
            ResolvedHessianMode::CompactQn(CompactQnKind::Lsr1, memory.max(1))
        }
    }
}

fn resolve_dense_hessian_mode(
    approx: HessianApproximation,
    has_exact: bool,
) -> (ResolvedHessianMode, bool) {
    match approx {
        HessianApproximation::Auto => {
            if has_exact {
                (ResolvedHessianMode::Exact, false)
            } else {
                (
                    ResolvedHessianMode::CompactQn(CompactQnKind::Lbfgs, DEFAULT_LIMITED_MEMORY),
                    false,
                )
            }
        }
        HessianApproximation::Bfgs => (
            ResolvedHessianMode::CompactQn(CompactQnKind::Lbfgs, DEFAULT_LIMITED_MEMORY),
            false,
        ),
        HessianApproximation::FiniteDifference => (ResolvedHessianMode::Exact, true),
        HessianApproximation::LimitedMemoryBfgs { memory } => (
            ResolvedHessianMode::CompactQn(CompactQnKind::Lbfgs, memory.max(1)),
            false,
        ),
        HessianApproximation::LimitedMemorySr1 { memory } => (
            ResolvedHessianMode::CompactQn(CompactQnKind::Lsr1, memory.max(1)),
            false,
        ),
    }
}

/// Reusable pre-analyzed IPOPT workspace guaranteeing **zero warm-loop heap
/// allocations** (`alloc_count == 0`) across exact-Hessian, compact L-BFGS,
/// compact L-SR1, and Wächter–Biegler feasibility-restoration iterations.
pub struct InteriorPointWorkspace {
    n: usize,
    m_h: usize,
    m_g: usize,
    hess_nnz: usize,
    jac_nnz: usize,
    hess_mode: ResolvedHessianMode,
    engine: KktEngine,
    // Bounds metadata.
    has_l: Vec<bool>,
    has_u: Vec<bool>,
    is_fixed: Vec<bool>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    // Primal-dual iterate state.
    x: Vec<f64>,
    s: Vec<f64>,
    y_h: Vec<f64>,
    y_g: Vec<f64>,
    z_l: Vec<f64>,
    z_u: Vec<f64>,
    // Function/derivative and KKT buffers.
    grad: Vec<f64>,
    h: Vec<f64>,
    g: Vec<f64>,
    jac_vals: Vec<f64>,
    hess_vals: Vec<f64>,
    primal_diag: Vec<f64>,
    dual_diag: Vec<f64>,
    rhs: Vec<f64>,
    rhs_work: Vec<f64>,
    jt_y: Vec<f64>,
    // Line-search trial buffers.
    x_trial: Vec<f64>,
    s_trial: Vec<f64>,
    h_trial: Vec<f64>,
    g_trial: Vec<f64>,
    grad_trial: Vec<f64>,
    // Step buffers (monotone, Mehrotra corrector, SOC).
    dx: Vec<f64>,
    dy_h: Vec<f64>,
    dy_g: Vec<f64>,
    ds: Vec<f64>,
    dz_l: Vec<f64>,
    dz_u: Vec<f64>,
    dx_c: Vec<f64>,
    dy_h_c: Vec<f64>,
    dy_g_c: Vec<f64>,
    ds_c: Vec<f64>,
    dz_l_c: Vec<f64>,
    dz_u_c: Vec<f64>,
    rhs_soc: Vec<f64>,
    dx_soc: Vec<f64>,
    ds_soc: Vec<f64>,
    // Compact QN state + zero-alloc secant scratch (replaces O(n^2) bfgs_b!).
    compact_qn: Option<CompactQuasiNewton>,
    prev_x: Vec<f64>,
    prev_grad: Vec<f64>,
    prev_jac_vals: Vec<f64>,
    s_step: Vec<f64>,
    y_lag: Vec<f64>,
    jt_y_old: Vec<f64>,
    jt_y_new: Vec<f64>,
    // Main filter and feasibility restoration scratch.
    filter: IpoptFilter,
    restoration: RestorationWorkspace,
}

impl InteriorPointWorkspace {
    /// Analyze a [`SparseConstrainedProblem`] sparsity pattern once and
    /// pre-allocate all primal-dual, KKT, compact QN, and restoration buffers
    /// for **zero-allocation** warm solves via [`InteriorPointSolver::solve_sparse_in_place`].
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions or KKT symbolic analysis failures.
    pub fn for_sparse<P: SparseConstrainedProblem + ?Sized>(
        problem: &P,
        hessian_approximation: HessianApproximation,
    ) -> Result<Self> {
        let mode = resolve_sparse_hessian_mode(hessian_approximation);
        let hess_pat = match mode {
            ResolvedHessianMode::Exact => problem.hessian_lower_pattern(),
            ResolvedHessianMode::CompactQn(_, _) => &[],
        };

        Self::new_internal(
            problem.dim(),
            problem.num_equalities(),
            problem.num_inequalities(),
            hess_pat,
            problem.jacobian_pattern(),
            mode,
        )
    }

    fn new_internal(
        n: usize,
        m_h: usize,
        m_g: usize,
        hess_pat: &[SparseEntry],
        jac_pat: &[SparseEntry],
        hess_mode: ResolvedHessianMode,
    ) -> Result<Self> {
        if n == 0 {
            return Err(Error::InvalidParameter("problem dimension must be >= 1"));
        }

        let m = m_h + m_g;
        let kkt_dim = n + m;
        let compact_qn = match hess_mode {
            ResolvedHessianMode::Exact => None,
            ResolvedHessianMode::CompactQn(kind, memory) => {
                Some(CompactQuasiNewton::new(n, memory, kind))
            }
        };
        let max_border = compact_qn
            .as_ref()
            .map_or(0, CompactQuasiNewton::max_border);
        let engine = KktEngine::new(n, m_h, m_g, max_border, hess_pat, jac_pat)?;

        let qn_n = if compact_qn.is_some() { n } else { 0 };
        let qn_j = if compact_qn.is_some() {
            jac_pat.len()
        } else {
            0
        };

        Ok(Self {
            n,
            m_h,
            m_g,
            hess_nnz: hess_pat.len(),
            jac_nnz: jac_pat.len(),
            hess_mode,
            engine,
            has_l: vec![false; n],
            has_u: vec![false; n],
            is_fixed: vec![false; n],
            lower: vec![f64::NEG_INFINITY; n],
            upper: vec![f64::INFINITY; n],
            x: vec![0.0_f64; n],
            s: vec![0.0_f64; m_g],
            y_h: vec![0.0_f64; m_h],
            y_g: vec![0.0_f64; m_g],
            z_l: vec![0.0_f64; n],
            z_u: vec![0.0_f64; n],
            grad: vec![0.0_f64; n],
            h: vec![0.0_f64; m_h],
            g: vec![0.0_f64; m_g],
            jac_vals: vec![0.0_f64; jac_pat.len()],
            hess_vals: vec![0.0_f64; hess_pat.len()],
            primal_diag: vec![0.0_f64; n],
            dual_diag: vec![0.0_f64; m],
            rhs: vec![0.0_f64; kkt_dim],
            rhs_work: vec![0.0_f64; kkt_dim],
            jt_y: vec![0.0_f64; n],
            x_trial: vec![0.0_f64; n],
            s_trial: vec![0.0_f64; m_g],
            h_trial: vec![0.0_f64; m_h],
            g_trial: vec![0.0_f64; m_g],
            grad_trial: vec![0.0_f64; n],
            dx: vec![0.0_f64; n],
            dy_h: vec![0.0_f64; m_h],
            dy_g: vec![0.0_f64; m_g],
            ds: vec![0.0_f64; m_g],
            dz_l: vec![0.0_f64; n],
            dz_u: vec![0.0_f64; n],
            dx_c: vec![0.0_f64; n],
            dy_h_c: vec![0.0_f64; m_h],
            dy_g_c: vec![0.0_f64; m_g],
            ds_c: vec![0.0_f64; m_g],
            dz_l_c: vec![0.0_f64; n],
            dz_u_c: vec![0.0_f64; n],
            rhs_soc: vec![0.0_f64; kkt_dim],
            dx_soc: vec![0.0_f64; n],
            ds_soc: vec![0.0_f64; m_g],
            compact_qn,
            prev_x: vec![0.0_f64; qn_n],
            prev_grad: vec![0.0_f64; qn_n],
            prev_jac_vals: vec![0.0_f64; qn_j],
            s_step: vec![0.0_f64; qn_n],
            y_lag: vec![0.0_f64; qn_n],
            jt_y_old: vec![0.0_f64; qn_n],
            jt_y_new: vec![0.0_f64; qn_n],
            filter: IpoptFilter::new(1.0),
            restoration: RestorationWorkspace::new(n, m_h, m_g),
        })
    }

    /// Borrow the current primal solution vector $x$.
    #[inline]
    #[must_use]
    pub fn current_x(&self) -> &[f64] {
        &self.x
    }

    /// Borrow the current equality Lagrange multipliers $\lambda_h$.
    #[inline]
    #[must_use]
    pub fn current_lambda_h(&self) -> &[f64] {
        &self.y_h
    }

    /// Borrow the current inequality Lagrange multipliers $\lambda_g$.
    #[inline]
    #[must_use]
    pub fn current_lambda_g(&self) -> &[f64] {
        &self.y_g
    }

    /// Borrow the current lower box-bound multipliers $z_L$.
    #[inline]
    #[must_use]
    pub fn current_z_lower(&self) -> &[f64] {
        &self.z_l
    }

    /// Borrow the current upper box-bound multipliers $z_U$.
    #[inline]
    #[must_use]
    pub fn current_z_upper(&self) -> &[f64] {
        &self.z_u
    }
}

/// `IPOPT`-class sparse & dense primal-dual interior-point nonlinear optimizer.
#[derive(Clone, Copy, Debug)]
pub struct InteriorPointSolver {
    options: InteriorPointOptions,
    enable_restoration: bool,
    max_restoration_iterations: usize,
}

impl InteriorPointSolver {
    /// Create a new [`InteriorPointSolver`] with the given [`InteriorPointOptions`].
    #[inline]
    #[must_use]
    pub const fn new(options: InteriorPointOptions) -> Self {
        Self {
            options,
            enable_restoration: true,
            max_restoration_iterations: 120,
        }
    }

    /// Enable or disable the Wächter–Biegler feasibility restoration phase
    /// (enabled by default).
    #[inline]
    #[must_use]
    pub const fn with_restoration(mut self, enable: bool) -> Self {
        self.enable_restoration = enable;
        self
    }

    /// Set the maximum iterations per feasibility restoration phase (default `120`).
    #[inline]
    #[must_use]
    pub const fn with_restoration_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_restoration_iterations = max_iterations;
        self
    }

    /// Solve a large-scale [`SparseConstrainedProblem`] with exact sparse
    /// Jacobian and either exact sparse Lagrangian Hessian (`Auto`) or compact
    /// $O(n \cdot m)$ L-BFGS / L-SR1 bordered sparse KKT augmentation.
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, or numerical failures.
    pub fn solve_sparse<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: SparseConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        validate_x0(problem.dim(), x0)?;

        let mut ws =
            InteriorPointWorkspace::for_sparse(problem, self.options.hessian_approximation)?;
        let summary = self.solve_sparse_in_place(problem, x0, stop, &mut ws)?;

        Ok(ConstrainedResult {
            x: ws.x.clone(),
            value: summary.value,
            lambda_g: ws.y_g.clone(),
            lambda_h: ws.y_h.clone(),
            z_lower: ws.z_l.clone(),
            z_upper: ws.z_u.clone(),
            primal_feasibility: summary.primal_feasibility,
            dual_feasibility: summary.dual_feasibility,
            complementarity: summary.complementarity,
            kkt_residual: summary.kkt_residual,
            evaluations: summary.evaluations,
            gradient_evaluations: summary.gradient_evaluations,
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    /// Solve a large-scale [`SparseConstrainedProblem`] reusing a pre-analyzed
    /// [`InteriorPointWorkspace`] with **zero warm-loop heap allocations**
    /// (`alloc_count == 0`).
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, workspace mismatches, or numerical failures.
    pub fn solve_sparse_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
        ws: &mut InteriorPointWorkspace,
    ) -> Result<IpoptStepSummary>
    where
        P: SparseConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        validate_x0(n, x0)?;

        let jac_pat = problem.jacobian_pattern();
        let hess_pat: &[SparseEntry] = match ws.hess_mode {
            ResolvedHessianMode::Exact => problem.hessian_lower_pattern(),
            ResolvedHessianMode::CompactQn(_, _) => &[],
        };

        if ws.n != n
            || ws.m_h != m_h
            || ws.m_g != m_g
            || ws.jac_nnz != jac_pat.len()
            || ws.hess_nnz != hess_pat.len()
        {
            return Err(Error::InvalidParameter(
                "InteriorPointWorkspace does not match sparse problem dimensions or pattern",
            ));
        }

        let bounds = problem.bounds();

        self.run_interior_point_core(
            bounds,
            x0,
            stop,
            ws,
            hess_pat,
            jac_pat,
            |x, grad, h, g| {
                let f = problem.eval_objective_and_grad(x, grad)?;
                problem.eval_constraints(x, h, g)?;
                Ok(f)
            },
            |x, jv| problem.eval_jacobian_values(x, jv),
            |x, obj_f, lh, lg, hv| {
                if !hv.is_empty() {
                    problem.eval_hessian_values(x, obj_f, lh, lg, hv)?;
                }

                Ok(())
            },
        )
    }

    /// Solve a [`MultiOutputAdjointProblem`] directly as a constrained nonlinear
    /// program (`outputs[0]` = objective, next `num_equalities` = $h(x) = 0$,
    /// remaining `num_inequalities` = $g(x) \le 0$) using exact adjoint
    /// gradients and constraint Jacobians with zero finite-difference fallback,
    /// returning exact [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects mismatched output counts, invalid starting points, or numerical
    /// failures.
    pub fn solve_adjoint<P, S>(
        &self,
        problem: &P,
        num_equalities: usize,
        num_inequalities: usize,
        x0: &[f64],
        stop: &S,
    ) -> Result<(ConstrainedResult, AdjointEvalStats)>
    where
        P: MultiOutputAdjointProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let adapter = AdjointToConstrainedProblem::new(problem, num_equalities, num_inequalities)?;
        let result = self.solve(&adapter, x0, stop)?;

        Ok((result, adapter.stats()))
    }

    /// Solve a dense [`ConstrainedProblem`] (automatically using analytical
    /// derivatives and exact Lagrangian Hessian when supplied, or central FD
    /// and compact L-BFGS / L-SR1 bordered KKT otherwise — zero $O(n^2)$ BFGS!).
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, or numerical failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: ConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        validate_x0(n, x0)?;

        let m = m_h + m_g;
        let bounds = problem.bounds();
        let (hess_mode, use_fd_hess) = resolve_dense_hessian_mode(
            self.options.hessian_approximation,
            problem.has_lagrangian_hessian(),
        );

        // Only allocate dense lower-triangular Hessian pattern when exact or FD Hessian is requested!
        // Compact L-BFGS / L-SR1 uses empty Hessian pattern + diagonal + 2m border (O(n * m) memory!).
        let mut hess_pat = Vec::new();

        if matches!(hess_mode, ResolvedHessianMode::Exact) {
            hess_pat.reserve(n * (n + 1) / 2);

            for r in 0..n {
                for c in 0..=r {
                    hess_pat.push(SparseEntry::new(r, c));
                }
            }
        }

        let mut jac_pat = Vec::with_capacity(m * n);

        for r in 0..m {
            for c in 0..n {
                jac_pat.push(SparseEntry::new(r, c));
            }
        }

        let mut ws =
            InteriorPointWorkspace::new_internal(n, m_h, m_g, &hess_pat, &jac_pat, hess_mode)?;

        let eval_counter = Cell::new(0_usize);
        let grad_counter = Cell::new(0_usize);
        let mut full_hess = if matches!(hess_mode, ResolvedHessianMode::Exact) {
            vec![0.0_f64; n * n]
        } else {
            Vec::new()
        };
        let mut jh_buf = vec![0.0_f64; m_h * n];
        let mut jg_buf = vec![0.0_f64; m_g * n];
        let analytic_derivs = problem.has_analytic_derivatives();

        let summary = self.run_interior_point_core(
            bounds,
            x0,
            stop,
            &mut ws,
            &hess_pat,
            &jac_pat,
            |x, grad, h, g| {
                let mut ec = eval_counter.get();
                let mut gc = grad_counter.get();

                let val = if analytic_derivs {
                    ec += 1;
                    gc += 1;
                    problem.eval_all_values_and_obj_grad(x, grad, h, g)?
                } else {
                    let f0 = problem.eval_all_values(x, h, g)?;
                    ec += 1;
                    eval_obj_grad_fd_only(problem, x, grad, &mut ec, &mut gc)?;
                    f0
                };

                eval_counter.set(ec);
                grad_counter.set(gc);
                Ok(val)
            },
            |x, jv| {
                if analytic_derivs {
                    if m_h > 0 || m_g > 0 {
                        problem.eval_constraint_jacobians(x, &mut jh_buf, &mut jg_buf)?;
                    }
                } else {
                    let mut ec = eval_counter.get();
                    eval_eq_jac(problem, x, &mut jh_buf, &mut ec)?;
                    eval_ineq_jac(problem, x, &mut jg_buf, &mut ec)?;
                    eval_counter.set(ec);
                }

                for i in 0..m_h {
                    let dst = &mut jv[i * n..(i + 1) * n];
                    dst.copy_from_slice(&jh_buf[i * n..(i + 1) * n]);
                }

                for i in 0..m_g {
                    let dst = &mut jv[(m_h + i) * n..(m_h + i + 1) * n];
                    dst.copy_from_slice(&jg_buf[i * n..(i + 1) * n]);
                }

                Ok(())
            },
            |x, obj_f, lh, lg, hv| {
                if hv.is_empty() {
                    return Ok(());
                }

                if use_fd_hess {
                    let mut ec = eval_counter.get();
                    eval_fd_lagrangian_hessian(problem, x, obj_f, lh, lg, &mut full_hess, &mut ec)?;
                    eval_counter.set(ec);
                } else {
                    problem.eval_lagrangian_hessian(x, obj_f, lg, lh, &mut full_hess)?;
                }

                let mut k = 0_usize;

                for r in 0..n {
                    for c in 0..=r {
                        hv[k] = full_hess[r * n + c];
                        k += 1;
                    }
                }

                Ok(())
            },
        )?;

        // Recompute exact dense unscaled KKT residuals for the returned summary.
        let mut g_final = vec![0.0_f64; m_g];
        let mut h_final = vec![0.0_f64; m_h];
        let mut grad_final = vec![0.0_f64; n];
        let mut ec = eval_counter.get();
        let mut gc = grad_counter.get();

        if analytic_derivs {
            ec += 1;
            gc += 1;
            let _ = problem.eval_all_values_and_obj_grad(
                &ws.x,
                &mut grad_final,
                &mut h_final,
                &mut g_final,
            );

            if m_h > 0 || m_g > 0 {
                let _ = problem.eval_constraint_jacobians(&ws.x, &mut jh_buf, &mut jg_buf);
            }
        } else {
            let _ = eval_obj_grad(problem, &ws.x, &mut grad_final, &mut ec, &mut gc);

            if m_h > 0 {
                let _ = problem.eval_equalities(&ws.x, &mut h_final);
                let _ = eval_eq_jac(problem, &ws.x, &mut jh_buf, &mut ec);
            }

            if m_g > 0 {
                let _ = problem.eval_inequalities(&ws.x, &mut g_final);
                let _ = eval_ineq_jac(problem, &ws.x, &mut jg_buf, &mut ec);
            }
        }

        let (p_feas, d_feas, comp) = compute_dense_kkt(DenseKktView {
            x: &ws.x,
            grad: &grad_final,
            h: &h_final,
            g: &g_final,
            jh: &jh_buf,
            jg: &jg_buf,
            lambda_h: &ws.y_h,
            lambda_g: &ws.y_g,
            z_l: &ws.z_l,
            z_u: &ws.z_u,
            bounds,
        });

        Ok(ConstrainedResult {
            x: ws.x,
            value: summary.value,
            lambda_g: ws.y_g,
            lambda_h: ws.y_h,
            z_lower: ws.z_l,
            z_upper: ws.z_u,
            primal_feasibility: p_feas,
            dual_feasibility: d_feas,
            complementarity: comp,
            kkt_residual: p_feas.max(d_feas).max(comp),
            evaluations: summary.evaluations.max(ec),
            gradient_evaluations: summary.gradient_evaluations.max(gc),
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_interior_point_core<S, FO, FJ, FH>(
        &self,
        bounds: Option<&Bounds>,
        x0: &[f64],
        stop: &S,
        ws: &mut InteriorPointWorkspace,
        hess_pat: &[SparseEntry],
        jac_pat: &[SparseEntry],
        mut eval_obj_grad_and_cons: FO,
        mut eval_jac: FJ,
        mut eval_hess: FH,
    ) -> Result<IpoptStepSummary>
    where
        S: StopSignal + ?Sized,
        FO: FnMut(&[f64], &mut [f64], &mut [f64], &mut [f64]) -> Result<f64>,
        FJ: FnMut(&[f64], &mut [f64]) -> Result<()>,
        FH: FnMut(&[f64], f64, &[f64], &[f64], &mut [f64]) -> Result<()>,
    {
        let n = ws.n;
        let m_h = ws.m_h;
        let m_g = ws.m_g;
        let m = m_h + m_g;
        let kkt_tol = self.options.kkt_tol.max(1e-14);
        let exact_hessian = matches!(ws.hess_mode, ResolvedHessianMode::Exact);

        // Reset bounds metadata in place (0 allocations!).
        ws.has_l.fill(false);
        ws.has_u.fill(false);
        ws.is_fixed.fill(false);
        ws.lower.fill(f64::NEG_INFINITY);
        ws.upper.fill(f64::INFINITY);

        if let Some(b) = bounds {
            let lo = b.lower();
            let hi = b.upper();

            for i in 0..n {
                ws.lower[i] = lo[i];
                ws.upper[i] = hi[i];

                if lo[i].is_finite() && hi[i].is_finite() && (hi[i] - lo[i]).abs() <= 1e-14 {
                    ws.is_fixed[i] = true;
                } else {
                    ws.has_l[i] = lo[i].is_finite();
                    ws.has_u[i] = hi[i].is_finite();
                }
            }
        }

        // 1. Push initial x strictly inside finite box bounds (IPOPT Section 3.6).
        ws.x.copy_from_slice(x0);

        for i in 0..n {
            if ws.is_fixed[i] {
                ws.x[i] = ws.lower[i];
            } else if ws.has_l[i] && ws.has_u[i] {
                let width = ws.upper[i] - ws.lower[i];
                let margin = (0.01 * width)
                    .min(0.01 * ws.lower[i].abs().max(1.0))
                    .min(0.01 * ws.upper[i].abs().max(1.0))
                    .max(1e-8 * width);
                ws.x[i] = ws.x[i].clamp(ws.lower[i] + margin, ws.upper[i] - margin);
            } else if ws.has_l[i] {
                let margin = (0.01 * ws.lower[i].abs().max(1.0)).max(1e-4);

                if ws.x[i] < ws.lower[i] + margin {
                    ws.x[i] = ws.lower[i] + margin;
                }
            } else if ws.has_u[i] {
                let margin = (0.01 * ws.upper[i].abs().max(1.0)).max(1e-4);

                if ws.x[i] > ws.upper[i] - margin {
                    ws.x[i] = ws.upper[i] - margin;
                }
            }
        }

        if let Some(qn) = &mut ws.compact_qn {
            qn.reset();
        }

        let mut have_prev_qn = false;

        let mut f_val = eval_obj_grad_and_cons(&ws.x, &mut ws.grad, &mut ws.h, &mut ws.g)?;
        eval_jac(&ws.x, &mut ws.jac_vals)?;
        let mut evaluations = 1_usize;
        let mut grad_evaluations = 1_usize;

        // Initialize slacks s > 0 and dual multipliers in place.
        for j in 0..m_g {
            ws.s[j] = if ws.g[j] < -1e-2 {
                -ws.g[j]
            } else {
                1.0_f64.max(0.1 * ws.g[j].abs())
            };
        }

        ws.y_h.fill(0.0);
        ws.y_g.fill(1.0);
        ws.z_l.fill(0.0);
        ws.z_u.fill(0.0);

        for i in 0..n {
            if ws.has_l[i] {
                ws.z_l[i] = 1.0;
            }

            if ws.has_u[i] {
                ws.z_u[i] = 1.0;
            }
        }

        let has_ineq_or_bounds =
            m_g > 0 || ws.has_l.iter().any(|&b| b) || ws.has_u.iter().any(|&b| b);
        let mut mu = if has_ineq_or_bounds {
            self.options.initial_mu.max(1e-6)
        } else {
            0.0
        };

        // Least-squares initialization for equality multipliers y_h when m_h > 0.
        if m_h > 0 {
            init_equality_multipliers(ws, hess_pat, jac_pat);
        }

        let theta_0 = constraint_violation_l1(&ws.h, &ws.g, &ws.s);
        ws.filter.reset(theta_0);
        let mut last_delta_w = 0.0_f64;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut iterations = 0_usize;
        let mut restoration_count = 0_usize;

        for iter in 0..self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            iterations = iter;

            let bounds_view = IpoptBoundsView {
                lower: &ws.lower,
                upper: &ws.upper,
                has_l: &ws.has_l,
                has_u: &ws.has_u,
                is_fixed: &ws.is_fixed,
            };

            compute_jt_y(jac_pat, &ws.jac_vals, m_h, &ws.y_h, &ws.y_g, &mut ws.jt_y);

            let state_view = IpoptStateView {
                x: &ws.x,
                s: &ws.s,
                grad: &ws.grad,
                jt_y: &ws.jt_y,
                h: &ws.h,
                g: &ws.g,
                y_g: &ws.y_g,
                z_l: &ws.z_l,
                z_u: &ws.z_u,
            };

            let (p_feas, d_feas, comp_0, e_mu) =
                compute_ipopt_residuals(state_view, bounds_view, mu);
            let kkt_0 = p_feas.max(d_feas).max(comp_0);

            if kkt_0 <= kkt_tol {
                termination = TerminationReason::Converged;
                break;
            }

            // Update barrier parameter mu whenever barrier subproblem is sufficiently solved!
            if has_ineq_or_bounds {
                let mut mu_updated = false;

                while mu > self.options.min_mu && e_mu <= 10.0 * mu {
                    let next_mu = (self.options.mu_linear_decrease_factor * mu)
                        .min(mu.powf(self.options.mu_superlinear_decrease_power))
                        .max(kkt_tol * 0.05)
                        .max(self.options.min_mu);

                    if (next_mu - mu).abs() <= 1e-18 {
                        break;
                    }

                    mu = next_mu;
                    mu_updated = true;

                    let (_, _, _, new_emu) = compute_ipopt_residuals(state_view, bounds_view, mu);

                    if new_emu > 10.0 * mu {
                        break;
                    }
                }

                if mu_updated {
                    ws.filter.clear();
                }
            }

            // Evaluate exact sparse Hessian when in Exact mode; CompactQn uses bordered view!
            if exact_hessian {
                eval_hess(&ws.x, 1.0, &ws.y_h, &ws.y_g, &mut ws.hess_vals)?;
            }

            // Assemble barrier diagonal terms Sigma_x and Sigma_s^{-1}.
            for i in 0..n {
                if ws.is_fixed[i] {
                    ws.primal_diag[i] = 1e30;
                    continue;
                }

                let mut diag = 0.0_f64;

                if ws.has_l[i] {
                    diag += ws.z_l[i] / (ws.x[i] - ws.lower[i]).max(1e-16);
                }

                if ws.has_u[i] {
                    diag += ws.z_u[i] / (ws.upper[i] - ws.x[i]).max(1e-16);
                }

                ws.primal_diag[i] = diag.min(1e20);
            }

            for slot in ws.dual_diag.iter_mut().take(m_h) {
                *slot = 0.0;
            }

            for j in 0..m_g {
                ws.dual_diag[m_h + j] = (ws.s[j] / ws.y_g[j].max(1e-16)).clamp(1e-16, 1e20);
            }

            // Factor KKT (exact sparse OR compact L-BFGS/L-SR1 bordered!) with Algorithm IC inertia correction!
            let border_view = ws.compact_qn.as_ref().map(CompactQuasiNewton::border_view);
            let factor_res = factor_with_inertia_correction(
                &mut ws.engine,
                (n, m),
                mu,
                last_delta_w,
                KktSystemData {
                    hess_pat,
                    hess_vals: &ws.hess_vals,
                    jac_pat,
                    jac_vals: &ws.jac_vals,
                    primal_diag: &ws.primal_diag,
                    dual_diag: &ws.dual_diag,
                    border: border_view,
                },
            );

            let Ok((delta_w_used, _delta_c_used)) = factor_res else {
                // KKT factorization failed: attempt feasibility restoration if constraints exist!
                if self.enable_restoration && m > 0 {
                    let theta_cur = constraint_violation_l1(&ws.h, &ws.g, &ws.s);
                    let phi_cur = barrier_objective(f_val, &ws.x, &ws.s, bounds_view, mu);
                    ws.filter.add(theta_cur, phi_cur);
                    restoration_count += 1;

                    let outcome = self.invoke_restoration(
                        ws,
                        hess_pat,
                        jac_pat,
                        mu,
                        kkt_tol,
                        exact_hessian,
                        stop,
                        &mut f_val,
                        &mut evaluations,
                        &mut grad_evaluations,
                        &mut eval_obj_grad_and_cons,
                        &mut eval_jac,
                        &mut eval_hess,
                    )?;

                    match outcome {
                        RestorationOutcome::Restored => {
                            have_prev_qn = false;
                            if let Some(qn) = &mut ws.compact_qn {
                                qn.reset();
                            }
                            if m_h > 0 {
                                init_equality_multipliers(ws, hess_pat, jac_pat);
                            }
                            continue;
                        }
                        RestorationOutcome::LocallyInfeasible => {
                            termination = TerminationReason::Infeasible;
                            break;
                        }
                        RestorationOutcome::Cancelled => {
                            termination = TerminationReason::Cancelled;
                            break;
                        }
                        RestorationOutcome::Failed => {
                            termination = TerminationReason::NumericalFailure;
                            break;
                        }
                    }
                }

                termination = TerminationReason::NumericalFailure;
                break;
            };

            if delta_w_used > 0.0 {
                last_delta_w = delta_w_used;
            }

            // Assemble condensed primal-dual barrier RHS.
            assemble_barrier_rhs(state_view, bounds_view, mu, &mut ws.rhs);

            // Optional Mehrotra predictor-corrector acceleration when exact Hessian
            // is available and barrier constraints exist!
            let mut used_mehrotra = false;

            if self.options.use_mehrotra && has_ineq_or_bounds && exact_hessian && p_feas < 1e-1 {
                assemble_barrier_rhs(state_view, bounds_view, 0.0, &mut ws.rhs_work);

                if ws.engine.solve_in_place(&mut ws.rhs_work).is_ok() {
                    recover_primal_dual_steps(
                        &ws.rhs_work,
                        state_view,
                        bounds_view,
                        0.0,
                        IpoptStepMut {
                            dx: &mut ws.dx,
                            dy_h: &mut ws.dy_h,
                            dy_g: &mut ws.dy_g,
                            ds: &mut ws.ds,
                            dz_l: &mut ws.dz_l,
                            dz_u: &mut ws.dz_u,
                        },
                    );

                    let step_view = IpoptStepView {
                        dx: &ws.dx,
                        ds: &ws.ds,
                        dy_g: &ws.dy_g,
                        dz_l: &ws.dz_l,
                        dz_u: &ws.dz_u,
                    };
                    let ap_aff = max_primal_step(&ws.x, &ws.dx, &ws.s, &ws.ds, bounds_view, 1.0);
                    let ad_aff = max_dual_step(state_view, step_view, bounds_view, 1.0);
                    let (mu_cur, mu_aff) = compute_complementarity_pair(
                        state_view,
                        step_view,
                        bounds_view,
                        ap_aff,
                        ad_aff,
                    );

                    if mu_cur > 1e-16 && mu_aff.is_finite() {
                        let sigma = (mu_aff / mu_cur).clamp(0.0, 1.0).powi(3).clamp(1e-4, 0.5);
                        let mu_meh = (sigma * mu_cur).min(mu).max(kkt_tol * 0.05);

                        assemble_barrier_rhs(state_view, bounds_view, mu_meh, &mut ws.rhs_work);

                        for i in 0..n {
                            if ws.is_fixed[i] {
                                ws.rhs_work[i] = 0.0;
                                continue;
                            }

                            if ws.has_l[i] {
                                ws.rhs_work[i] -=
                                    (ws.dx[i] * ws.dz_l[i]) / (ws.x[i] - ws.lower[i]).max(1e-16);
                            }

                            if ws.has_u[i] {
                                ws.rhs_work[i] -=
                                    (ws.dx[i] * ws.dz_u[i]) / (ws.upper[i] - ws.x[i]).max(1e-16);
                            }
                        }

                        for j in 0..m_g {
                            ws.rhs_work[n + m_h + j] +=
                                (ws.ds[j] * ws.dy_g[j]) / ws.y_g[j].max(1e-16);
                        }

                        if ws.engine.solve_in_place(&mut ws.rhs_work).is_ok() {
                            ws.dz_l_c.fill(0.0);
                            ws.dz_u_c.fill(0.0);

                            for i in 0..n {
                                ws.dx_c[i] = if ws.is_fixed[i] { 0.0 } else { ws.rhs_work[i] };

                                if ws.has_l[i] {
                                    let xl = (ws.x[i] - ws.lower[i]).max(1e-16);
                                    ws.dz_l_c[i] =
                                        (mu_meh - ws.dx[i] * ws.dz_l[i] - ws.z_l[i] * ws.dx_c[i])
                                            / xl
                                            - ws.z_l[i];
                                }

                                if ws.has_u[i] {
                                    let ux = (ws.upper[i] - ws.x[i]).max(1e-16);
                                    ws.dz_u_c[i] =
                                        (mu_meh + ws.dx[i] * ws.dz_u[i] + ws.z_u[i] * ws.dx_c[i])
                                            / ux
                                            - ws.z_u[i];
                                }
                            }

                            ws.dy_h_c.copy_from_slice(&ws.rhs_work[n..(n + m_h)]);

                            for j in 0..m_g {
                                ws.dy_g_c[j] = ws.rhs_work[n + m_h + j];
                                let yg = ws.y_g[j].max(1e-16);
                                ws.ds_c[j] =
                                    (mu_meh - ws.ds[j] * ws.dy_g[j] - ws.s[j] * ws.dy_g_c[j]) / yg
                                        - ws.s[j];
                            }

                            if ws.dx_c.iter().all(|v| v.is_finite())
                                && ws.ds_c.iter().all(|v| v.is_finite())
                            {
                                ws.dx.copy_from_slice(&ws.dx_c);
                                ws.dy_h.copy_from_slice(&ws.dy_h_c);
                                ws.dy_g.copy_from_slice(&ws.dy_g_c);
                                ws.ds.copy_from_slice(&ws.ds_c);
                                ws.dz_l.copy_from_slice(&ws.dz_l_c);
                                ws.dz_u.copy_from_slice(&ws.dz_u_c);
                                used_mehrotra = true;
                            }
                        }
                    }
                }
            }

            if !used_mehrotra {
                ws.rhs_work.copy_from_slice(&ws.rhs);
                ws.engine.solve_in_place(&mut ws.rhs_work)?;
                recover_primal_dual_steps(
                    &ws.rhs_work,
                    state_view,
                    bounds_view,
                    mu,
                    IpoptStepMut {
                        dx: &mut ws.dx,
                        dy_h: &mut ws.dy_h,
                        dy_g: &mut ws.dy_g,
                        ds: &mut ws.ds,
                        dz_l: &mut ws.dz_l,
                        dz_u: &mut ws.dz_u,
                    },
                );
            }

            let tau = self.options.tau_min.max(1.0 - mu);
            let mut alpha_p_max = max_primal_step(&ws.x, &ws.dx, &ws.s, &ws.ds, bounds_view, tau);
            let mut alpha_d = max_dual_step(
                state_view,
                IpoptStepView {
                    dx: &ws.dx,
                    ds: &ws.ds,
                    dy_g: &ws.dy_g,
                    dz_l: &ws.dz_l,
                    dz_u: &ws.dz_u,
                },
                bounds_view,
                tau,
            );

            if used_mehrotra && alpha_p_max < 0.1 {
                ws.rhs_work.copy_from_slice(&ws.rhs);
                ws.engine.solve_in_place(&mut ws.rhs_work)?;
                recover_primal_dual_steps(
                    &ws.rhs_work,
                    state_view,
                    bounds_view,
                    mu,
                    IpoptStepMut {
                        dx: &mut ws.dx,
                        dy_h: &mut ws.dy_h,
                        dy_g: &mut ws.dy_g,
                        ds: &mut ws.ds,
                        dz_l: &mut ws.dz_l,
                        dz_u: &mut ws.dz_u,
                    },
                );
                alpha_p_max = max_primal_step(&ws.x, &ws.dx, &ws.s, &ws.ds, bounds_view, tau);
                alpha_d = max_dual_step(
                    state_view,
                    IpoptStepView {
                        dx: &ws.dx,
                        ds: &ws.ds,
                        dy_g: &ws.dy_g,
                        dz_l: &ws.dz_l,
                        dz_u: &ws.dz_u,
                    },
                    bounds_view,
                    tau,
                );
            }

            let theta_cur = constraint_violation_l1(&ws.h, &ws.g, &ws.s);
            let phi_cur = barrier_objective(f_val, &ws.x, &ws.s, bounds_view, mu);
            let d_phi =
                barrier_directional_deriv(&ws.grad, &ws.dx, &ws.x, &ws.s, &ws.ds, bounds_view, mu);

            // Minimum acceptable step size alpha_min (triggers restoration if collapsed while infeasible!).
            let alpha_min = 1e-8_f64;
            let mut alpha_p = alpha_p_max;
            let mut accepted = false;
            let mut f_new = f_val;
            let mut tried_soc = false;

            if alpha_p >= alpha_min {
                for _ls in 0..24 {
                    if alpha_p < alpha_min {
                        break;
                    }

                    for i in 0..n {
                        ws.x_trial[i] = if ws.is_fixed[i] {
                            ws.lower[i]
                        } else {
                            ws.x[i] + alpha_p * ws.dx[i]
                        };
                    }

                    for j in 0..m_g {
                        ws.s_trial[j] = ws.s[j] + alpha_p * ws.ds[j];
                    }

                    let interior = ws.s_trial.iter().all(|&sv| sv > 0.0 && sv.is_finite())
                        && (0..n).all(|i| {
                            (!ws.has_l[i] || ws.x_trial[i] > ws.lower[i])
                                && (!ws.has_u[i] || ws.x_trial[i] < ws.upper[i])
                        });

                    if !interior {
                        alpha_p *= 0.5;
                        continue;
                    }

                    let eval_ok = match eval_obj_grad_and_cons(
                        &ws.x_trial,
                        &mut ws.grad_trial,
                        &mut ws.h_trial,
                        &mut ws.g_trial,
                    ) {
                        Ok(fv)
                            if fv.is_finite()
                                && ws.grad_trial.iter().all(|v| v.is_finite())
                                && ws.h_trial.iter().all(|v| v.is_finite())
                                && ws.g_trial.iter().all(|v| v.is_finite()) =>
                        {
                            evaluations += 1;
                            grad_evaluations += 1;
                            f_new = fv;
                            true
                        }
                        _ => false,
                    };

                    if !eval_ok {
                        alpha_p *= 0.5;
                        continue;
                    }

                    let theta_new = constraint_violation_l1(&ws.h_trial, &ws.g_trial, &ws.s_trial);
                    let phi_new =
                        barrier_objective(f_new, &ws.x_trial, &ws.s_trial, bounds_view, mu);

                    let switching = theta_cur <= ws.filter.theta_min
                        && d_phi < 0.0
                        && alpha_p * (-d_phi).powf(2.3) > 1e-4 * theta_cur.powf(1.1);

                    let step_ok = if !ws.filter.is_acceptable(theta_new, phi_new) {
                        false
                    } else if switching {
                        phi_new <= phi_cur + 1e-4 * alpha_p * d_phi
                    } else {
                        theta_new <= (1.0 - 1e-5) * theta_cur
                            || phi_new <= phi_cur - 1e-5 * theta_cur
                    };

                    if step_ok {
                        if !switching {
                            ws.filter.add(theta_cur, phi_cur);
                        }

                        accepted = true;
                        break;
                    }

                    // Second-Order Correction (SOC) on first rejected full step if infeasibility grew!
                    if self.options.use_soc
                        && !tried_soc
                        && m > 0
                        && (alpha_p - alpha_p_max).abs() <= 1e-12
                        && theta_new > theta_cur
                    {
                        tried_soc = true;
                        ws.rhs_soc.copy_from_slice(&ws.rhs);

                        for i in 0..m_h {
                            ws.rhs_soc[n + i] = -(alpha_p * ws.h[i] + ws.h_trial[i]);
                        }

                        for j in 0..m_g {
                            let c_soc =
                                alpha_p * (ws.g[j] + ws.s[j]) + (ws.g_trial[j] + ws.s_trial[j]);
                            ws.rhs_soc[n + m_h + j] =
                                -(c_soc - ws.s[j] + mu / ws.y_g[j].max(1e-16));
                        }

                        if ws.engine.solve_in_place(&mut ws.rhs_soc).is_ok() {
                            for i in 0..n {
                                ws.dx_soc[i] = if ws.is_fixed[i] { 0.0 } else { ws.rhs_soc[i] };
                            }

                            for j in 0..m_g {
                                let yg = ws.y_g[j].max(1e-16);
                                let dyg_s = ws.rhs_soc[n + m_h + j];
                                ws.ds_soc[j] = (mu - ws.s[j] * dyg_s) / yg - ws.s[j];
                            }

                            let a_soc = max_primal_step(
                                &ws.x,
                                &ws.dx_soc,
                                &ws.s,
                                &ws.ds_soc,
                                bounds_view,
                                tau,
                            );

                            if a_soc > 0.25 {
                                for i in 0..n {
                                    ws.x_trial[i] = if ws.is_fixed[i] {
                                        ws.lower[i]
                                    } else {
                                        ws.x[i] + a_soc * ws.dx_soc[i]
                                    };
                                }

                                for j in 0..m_g {
                                    ws.s_trial[j] = ws.s[j] + a_soc * ws.ds_soc[j];
                                }

                                if let Ok(fv) = eval_obj_grad_and_cons(
                                    &ws.x_trial,
                                    &mut ws.grad_trial,
                                    &mut ws.h_trial,
                                    &mut ws.g_trial,
                                ) && fv.is_finite()
                                    && ws.grad_trial.iter().all(|v| v.is_finite())
                                    && ws.h_trial.iter().all(|v| v.is_finite())
                                    && ws.g_trial.iter().all(|v| v.is_finite())
                                {
                                    evaluations += 1;
                                    grad_evaluations += 1;
                                    let t_soc = constraint_violation_l1(
                                        &ws.h_trial,
                                        &ws.g_trial,
                                        &ws.s_trial,
                                    );
                                    let p_soc = barrier_objective(
                                        fv,
                                        &ws.x_trial,
                                        &ws.s_trial,
                                        bounds_view,
                                        mu,
                                    );

                                    if ws.filter.is_acceptable(t_soc, p_soc)
                                        && (t_soc <= (1.0 - 1e-5) * theta_cur
                                            || p_soc <= phi_cur - 1e-5 * theta_cur)
                                    {
                                        f_new = fv;
                                        accepted = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    alpha_p *= 0.5;
                }
            }

            if !accepted {
                // Trigger full Wächter–Biegler Feasibility Restoration when filter line search
                // collapses (`alpha < alpha_min` or rejected) while constraints are violated!
                if self.enable_restoration && m > 0 && theta_cur > kkt_tol {
                    ws.filter.add(theta_cur, phi_cur);
                    restoration_count += 1;

                    let outcome = self.invoke_restoration(
                        ws,
                        hess_pat,
                        jac_pat,
                        mu,
                        kkt_tol,
                        exact_hessian,
                        stop,
                        &mut f_val,
                        &mut evaluations,
                        &mut grad_evaluations,
                        &mut eval_obj_grad_and_cons,
                        &mut eval_jac,
                        &mut eval_hess,
                    )?;

                    match outcome {
                        RestorationOutcome::Restored => {
                            have_prev_qn = false;

                            if let Some(qn) = &mut ws.compact_qn {
                                qn.reset();
                            }

                            // Refresh multipliers cleanly at the restored point.
                            for j in 0..m_g {
                                ws.y_g[j] = (mu / ws.s[j].max(1e-12)).clamp(1e-4, 1e4);
                            }

                            for i in 0..n {
                                if ws.has_l[i] {
                                    ws.z_l[i] =
                                        (mu / (ws.x[i] - ws.lower[i]).max(1e-12)).clamp(1e-4, 1e4);
                                }

                                if ws.has_u[i] {
                                    ws.z_u[i] =
                                        (mu / (ws.upper[i] - ws.x[i]).max(1e-12)).clamp(1e-4, 1e4);
                                }
                            }

                            if m_h > 0 {
                                init_equality_multipliers(ws, hess_pat, jac_pat);
                            }

                            continue;
                        }
                        RestorationOutcome::LocallyInfeasible => {
                            termination = TerminationReason::Infeasible;
                            break;
                        }
                        RestorationOutcome::Cancelled => {
                            termination = TerminationReason::Cancelled;
                            break;
                        }
                        RestorationOutcome::Failed => {
                            // Fall through to safeguarded fallback check below.
                        }
                    }
                }

                ws.filter.clear();
                let step_norm = ws
                    .dx
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                    .max(ws.ds.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())));

                if step_norm <= 1e-13 {
                    termination = if theta_cur > (10.0 * kkt_tol).max(1e-6) {
                        TerminationReason::Infeasible
                    } else {
                        TerminationReason::StepTolerance
                    };
                    break;
                }

                let a_fb = (alpha_p_max * 0.25).min(0.25);

                if a_fb <= 1e-14 {
                    termination = TerminationReason::Stalled;
                    break;
                }

                for i in 0..n {
                    ws.x_trial[i] = if ws.is_fixed[i] {
                        ws.lower[i]
                    } else {
                        ws.x[i] + a_fb * ws.dx[i]
                    };
                }

                for j in 0..m_g {
                    ws.s_trial[j] = ws.s[j] + a_fb * ws.ds[j];
                }

                if let Ok(fv) = eval_obj_grad_and_cons(
                    &ws.x_trial,
                    &mut ws.grad_trial,
                    &mut ws.h_trial,
                    &mut ws.g_trial,
                ) && fv.is_finite()
                    && ws.grad_trial.iter().all(|v| v.is_finite())
                    && ws.h_trial.iter().all(|v| v.is_finite())
                    && ws.g_trial.iter().all(|v| v.is_finite())
                {
                    f_new = fv;
                    evaluations += 1;
                    grad_evaluations += 1;
                } else {
                    termination = TerminationReason::Stalled;
                    break;
                }
            }

            // Save previous state in pre-allocated scratch for zero-alloc compact QN update!
            if ws.compact_qn.is_some() {
                ws.prev_x.copy_from_slice(&ws.x);
                ws.prev_grad.copy_from_slice(&ws.grad);
                ws.prev_jac_vals.copy_from_slice(&ws.jac_vals);
                have_prev_qn = true;
            }

            // Commit primal, slack, and dual updates.
            ws.x.copy_from_slice(&ws.x_trial);
            ws.s.copy_from_slice(&ws.s_trial);
            f_val = f_new;
            ws.grad.copy_from_slice(&ws.grad_trial);
            ws.h.copy_from_slice(&ws.h_trial);
            ws.g.copy_from_slice(&ws.g_trial);

            for i in 0..m_h {
                ws.y_h[i] += alpha_d * ws.dy_h[i];
            }

            for j in 0..m_g {
                ws.y_g[j] = (ws.y_g[j] + alpha_d * ws.dy_g[j]).max(1e-16);

                if mu > 0.0 {
                    let ratio = mu / ws.s[j].max(1e-16);
                    ws.y_g[j] = ws.y_g[j].clamp(ratio * 1e-10, ratio * 1e10);
                }
            }

            for i in 0..n {
                if ws.has_l[i] {
                    ws.z_l[i] = (ws.z_l[i] + alpha_d * ws.dz_l[i]).max(1e-16);

                    if mu > 0.0 {
                        let ratio = mu / (ws.x[i] - ws.lower[i]).max(1e-16);
                        ws.z_l[i] = ws.z_l[i].clamp(ratio * 1e-10, ratio * 1e10);
                    }
                }

                if ws.has_u[i] {
                    ws.z_u[i] = (ws.z_u[i] + alpha_d * ws.dz_u[i]).max(1e-16);

                    if mu > 0.0 {
                        let ratio = mu / (ws.upper[i] - ws.x[i]).max(1e-16);
                        ws.z_u[i] = ws.z_u[i].clamp(ratio * 1e-10, ratio * 1e10);
                    }
                }
            }

            eval_jac(&ws.x, &mut ws.jac_vals)?;

            // Zero-allocation compact L-BFGS / L-SR1 update in O(m * n) flops!
            if have_prev_qn && let Some(qn) = &mut ws.compact_qn {
                compute_jt_y(
                    jac_pat,
                    &ws.prev_jac_vals,
                    m_h,
                    &ws.y_h,
                    &ws.y_g,
                    &mut ws.jt_y_old,
                );
                compute_jt_y(
                    jac_pat,
                    &ws.jac_vals,
                    m_h,
                    &ws.y_h,
                    &ws.y_g,
                    &mut ws.jt_y_new,
                );

                for i in 0..n {
                    ws.s_step[i] = ws.x[i] - ws.prev_x[i];
                    ws.y_lag[i] =
                        (ws.grad[i] + ws.jt_y_new[i]) - (ws.prev_grad[i] + ws.jt_y_old[i]);
                }

                qn.update(&ws.s_step, &ws.y_lag);
            }
        }

        // Compute final unscaled KKT summary.
        compute_jt_y(jac_pat, &ws.jac_vals, m_h, &ws.y_h, &ws.y_g, &mut ws.jt_y);
        let (p_feas, d_feas, comp_0, _) = compute_ipopt_residuals(
            IpoptStateView {
                x: &ws.x,
                s: &ws.s,
                grad: &ws.grad,
                jt_y: &ws.jt_y,
                h: &ws.h,
                g: &ws.g,
                y_g: &ws.y_g,
                z_l: &ws.z_l,
                z_u: &ws.z_u,
            },
            IpoptBoundsView {
                lower: &ws.lower,
                upper: &ws.upper,
                has_l: &ws.has_l,
                has_u: &ws.has_u,
                is_fixed: &ws.is_fixed,
            },
            0.0,
        );

        Ok(IpoptStepSummary {
            value: f_val,
            primal_feasibility: p_feas,
            dual_feasibility: d_feas,
            complementarity: comp_0,
            kkt_residual: p_feas.max(d_feas).max(comp_0),
            evaluations,
            gradient_evaluations: grad_evaluations,
            iterations,
            restoration_count,
            termination,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_restoration<S, FO, FJ, FH>(
        &self,
        ws: &mut InteriorPointWorkspace,
        hess_pat: &[SparseEntry],
        jac_pat: &[SparseEntry],
        mu: f64,
        kkt_tol: f64,
        exact_hessian: bool,
        stop: &S,
        f_val: &mut f64,
        evaluations: &mut usize,
        grad_evaluations: &mut usize,
        eval_obj_grad_and_cons: &mut FO,
        eval_jac: &mut FJ,
        eval_hess: &mut FH,
    ) -> Result<RestorationOutcome>
    where
        S: StopSignal + ?Sized,
        FO: FnMut(&[f64], &mut [f64], &mut [f64], &mut [f64]) -> Result<f64>,
        FJ: FnMut(&[f64], &mut [f64]) -> Result<()>,
        FH: FnMut(&[f64], f64, &[f64], &[f64], &mut [f64]) -> Result<()>,
    {
        let bounds_view = IpoptBoundsView {
            lower: &ws.lower,
            upper: &ws.upper,
            has_l: &ws.has_l,
            has_u: &ws.has_u,
            is_fixed: &ws.is_fixed,
        };
        let mut rstate = RestorationState {
            x: &mut ws.x,
            s: &mut ws.s,
            f_val,
            grad: &mut ws.grad,
            h: &mut ws.h,
            g: &mut ws.g,
            jac_vals: &mut ws.jac_vals,
            hess_vals: &mut ws.hess_vals,
            primal_diag: &mut ws.primal_diag,
            dual_diag: &mut ws.dual_diag,
            rhs: &mut ws.rhs,
            x_trial: &mut ws.x_trial,
            s_trial: &mut ws.s_trial,
            grad_trial: &mut ws.grad_trial,
            h_trial: &mut ws.h_trial,
            g_trial: &mut ws.g_trial,
            evaluations,
            grad_evaluations,
        };

        run_feasibility_restoration(
            bounds_view,
            hess_pat,
            jac_pat,
            &ws.filter,
            &mut ws.engine,
            RestorationConfig {
                main_mu: mu,
                kkt_tol,
                max_iterations: self.max_restoration_iterations,
                tau_min: self.options.tau_min,
                exact_hessian,
            },
            stop,
            &mut rstate,
            &mut ws.restoration,
            eval_obj_grad_and_cons,
            eval_jac,
            eval_hess,
        )
    }
}

/// Zero-allocation least-squares equality multiplier initialization.
fn init_equality_multipliers(
    ws: &mut InteriorPointWorkspace,
    hess_pat: &[SparseEntry],
    jac_pat: &[SparseEntry],
) {
    let n = ws.n;
    let m_h = ws.m_h;
    let m = m_h + ws.m_g;

    ws.hess_vals.fill(0.0);
    ws.primal_diag.fill(1.0);
    ws.dual_diag.fill(0.0);

    let sys = KktSystemData {
        hess_pat,
        hess_vals: &ws.hess_vals,
        jac_pat,
        jac_vals: &ws.jac_vals,
        primal_diag: &ws.primal_diag,
        dual_diag: &ws.dual_diag,
        border: None,
    };

    let ok = ws
        .engine
        .stamp_and_factor(sys, 0.0, 0.0)
        .is_ok_and(|(_, _, nz)| nz == 0)
        || ws.engine.stamp_and_factor(sys, 0.0, 1e-8).is_ok();

    if ok {
        for i in 0..n {
            ws.rhs[i] = -(ws.grad[i] - ws.z_l[i] + ws.z_u[i]);
        }

        for i in 0..m {
            ws.rhs[n + i] = 0.0;
        }

        if ws.engine.solve_in_place(&mut ws.rhs).is_ok() {
            let y_inf = ws.rhs[n..(n + m_h)]
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            if y_inf.is_finite() && y_inf <= 1e3 {
                ws.y_h.copy_from_slice(&ws.rhs[n..(n + m_h)]);
            }
        }
    }
}
