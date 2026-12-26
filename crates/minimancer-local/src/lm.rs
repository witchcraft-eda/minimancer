//! Levenberg–Marquardt nonlinear least-squares solver with Nielsen damping,
//! Transtrum–Machta–Sethna geodesic acceleration, active-bound normal-equation
//! decoupling, adaptive Marquardt scaling, adaptive forward-to-central FD, and
//! zero warm-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MatrixView, MemBuffer, MemStack, Side};
use gemmstone_dense::{Cholesky, CholeskyWorkspace, Col, Mat};
use gemmstone_matrix::OpView;
use minimancer_core::{
    Bounds, Error, LeastSquaresResidual, OptimizationResult, Result, StopSignal, TerminationReason,
};

use crate::deriv::{central_diff_jacobian_into, forward_diff_jacobian_into};

/// Configuration for [`LmSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LmOptions {
    /// Maximum number of Levenberg–Marquardt iterations (default `500`).
    pub max_iterations: usize,
    /// Maximum number of residual evaluations (`0` = unlimited, default `0`).
    pub max_evaluations: usize,
    /// Projected gradient infinity-norm tolerance $\|J^\top r\|_\infty \le \text{grad\_tol}$ (default `1e-10`).
    pub grad_tol: f64,
    /// Relative step tolerance $\|p\|_2 \le \text{step\_tol} (\|x\|_2 + \text{step\_tol})$ (default `1e-12`).
    pub step_tol: f64,
    /// Relative objective reduction tolerance (default `1e-13`).
    pub ftol: f64,
    /// Residual sum-of-squares target $\frac{1}{2} \|r\|_2^2 \le \text{cost\_tol}$ (default `1e-26`).
    pub cost_tol: f64,
    /// Initial damping scale $\tau$ applied to the scaled normal diagonal (default `1e-3`).
    pub initial_tau: f64,
    /// Minimum damping parameter $\lambda_{\min}$ (default `1e-15`).
    pub min_lambda: f64,
    /// Maximum damping parameter $\lambda_{\max}$ before declaring stall (default `1e16`).
    pub max_lambda: f64,
    /// Whether to apply adaptive MINPACK column scaling $D_j = \max(D_j, \|J_{:,j}\|_2)$ (default `true`).
    pub adaptive_scaling: bool,
    /// Enable Transtrum–Machta–Sethna geodesic acceleration reusing the factored Cholesky (default `true`).
    pub use_geodesic_acceleration: bool,
    /// Maximum acceleration-to-velocity norm ratio $\alpha_{\max} = \|a\| / \|v\|$ (default `0.75`).
    pub geodesic_alpha_max: f64,
    /// Start finite-difference Jacobians in fast forward FD and switch automatically to
    /// central FD near convergence or on step rejection (default `true`).
    pub adaptive_fd: bool,
    /// Optional explicit finite-difference step when analytical Jacobian is unavailable.
    pub fd_step: Option<f64>,
}

impl Default for LmOptions {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            max_evaluations: 0,
            grad_tol: 1e-10,
            step_tol: 1e-12,
            ftol: 1e-13,
            cost_tol: 1e-26,
            initial_tau: 1e-3,
            min_lambda: 1e-15,
            max_lambda: 1e16,
            adaptive_scaling: true,
            use_geodesic_acceleration: true,
            geodesic_alpha_max: 0.75,
            adaptive_fd: true,
            fd_step: None,
        }
    }
}

/// Reusable workspace guaranteeing **zero heap allocations** inside warm
/// [`LmSolver`] iterations.
pub struct LmWorkspace {
    dim: usize,
    num_residuals: usize,
    x: Vec<f64>,
    x_trial: Vec<f64>,
    r: Vec<f64>,
    r_trial: Vec<f64>,
    r_fd_lo: Vec<f64>,
    r_geo: Vec<f64>,
    jac: Vec<f64>,
    diag_scale: Vec<f64>,
    scale_sq: Vec<f64>,
    binding: Vec<bool>,
    jtj: Mat<f64>,
    normal: Mat<f64>,
    grad: Vec<f64>,
    rhs: Col<f64>,
    vel: Vec<f64>,
    acc: Col<f64>,
    chol_ws: CholeskyWorkspace<f64>,
    scratch: MemBuffer,
}

impl LmWorkspace {
    /// Pre-allocate all solver buffers and warm up internal Cholesky storage for
    /// an `(n, m)` least-squares problem.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or `num_residuals == 0`.
    pub fn new(dim: usize, num_residuals: usize) -> Result<Self> {
        if dim == 0 || num_residuals == 0 {
            return Err(Error::InvalidParameter(
                "LmWorkspace requires dim >= 1 and num_residuals >= 1",
            ));
        }

        let jac = vec![0.0_f64; num_residuals * dim];
        let mut req = Cholesky::<f64>::factor_scratch_req(dim, Executor::Seq).or(
            Cholesky::<f64>::solve_scratch_req_for(dim, 1, Executor::Seq),
        );

        if dim >= 24 {
            // Reserve GEMM scratch for J^T * J using `OpView::try_mul_into`.
            if let Ok(jt_view) = MatrixView::from_col_major(&jac, dim, num_residuals) {
                req = req.or(OpView::from(jt_view).mul_scratch_req(dim, Executor::Seq));
            }
        }

        let mut scratch = MemBuffer::new(req);
        let mut chol_ws = CholeskyWorkspace::<f64>::new();

        // Warm up CholeskyWorkspace internal factor buffer once so warm solver steps perform 0 allocations.
        let mut normal = Mat::<f64>::zeros(dim, dim);

        for i in 0..dim {
            normal[(i, i)] = 1.0;
        }

        let _ = chol_ws
            .factor(
                normal.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .map_err(|_| Error::LinearAlgebra("failed to initialize Cholesky workspace"))?;

        Ok(Self {
            dim,
            num_residuals,
            x: vec![0.0_f64; dim],
            x_trial: vec![0.0_f64; dim],
            r: vec![0.0_f64; num_residuals],
            r_trial: vec![0.0_f64; num_residuals],
            r_fd_lo: vec![0.0_f64; num_residuals],
            r_geo: vec![0.0_f64; num_residuals],
            jac,
            diag_scale: vec![1.0_f64; dim],
            scale_sq: vec![1.0_f64; dim],
            binding: vec![false; dim],
            jtj: Mat::<f64>::zeros(dim, dim),
            normal,
            grad: vec![0.0_f64; dim],
            rhs: Col::<f64>::zeros(dim),
            vel: vec![0.0_f64; dim],
            acc: Col::<f64>::zeros(dim),
            chol_ws,
            scratch,
        })
    }

    /// Borrow the current solution iterate stored inside this workspace.
    #[inline]
    #[must_use]
    pub fn current_x(&self) -> &[f64] {
        &self.x
    }

    /// Borrow the current residual vector stored inside this workspace.
    #[inline]
    #[must_use]
    pub fn current_residuals(&self) -> &[f64] {
        &self.r
    }
}

/// Summary of a zero-allocation workspace solve without allocating a result `Vec<f64>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LmStepSummary {
    /// Final cost $\frac{1}{2} \|r(x)\|_2^2$.
    pub cost: f64,
    /// Projected gradient infinity norm $\|g_{\text{proj}}\|_\infty$.
    pub grad_norm: f64,
    /// Total residual evaluations performed.
    pub evaluations: usize,
    /// Total Jacobian evaluations performed.
    pub jacobian_evaluations: usize,
    /// Iterations completed.
    pub iterations: usize,
    /// Termination status.
    pub termination: TerminationReason,
}

/// Levenberg–Marquardt nonlinear least-squares solver with Nielsen damping,
/// geodesic acceleration, and active-bound decoupling.
#[derive(Clone, Copy, Debug, Default)]
pub struct LmSolver {
    options: LmOptions,
}

impl LmSolver {
    /// Construct a new Levenberg–Marquardt solver with explicit [`LmOptions`].
    #[must_use]
    pub const fn new(options: LmOptions) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &LmOptions {
        &self.options
    }

    /// Solve `problem` starting from `x0` (allocating an internal [`LmWorkspace`]).
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, invalid options, or callback failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<OptimizationResult>
    where
        P: LeastSquaresResidual + ?Sized,
        S: StopSignal + ?Sized,
    {
        let mut ws = LmWorkspace::new(problem.dim(), problem.num_residuals())?;
        let summary = self.solve_in_place(problem, x0, problem.bounds(), stop, &mut ws)?;

        Ok(OptimizationResult {
            x: ws.x.clone(),
            value: summary.cost,
            grad_norm: summary.grad_norm,
            constraint_violation: 0.0,
            evaluations: summary.evaluations,
            gradient_evaluations: summary.jacobian_evaluations,
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    /// Solve `problem` into a pre-allocated [`LmWorkspace`] with **zero heap allocations**
    /// during the entire solve loop.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches between `problem`, `x0`, and `ws`, or callback failures.
    pub fn solve_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        bounds: Option<&Bounds>,
        stop: &S,
        ws: &mut LmWorkspace,
    ) -> Result<LmStepSummary>
    where
        P: LeastSquaresResidual + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m = problem.num_residuals();

        if x0.len() != n || ws.dim != n || ws.num_residuals != m {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }

        ws.x.copy_from_slice(x0);

        if let Some(b) = bounds {
            b.project_into(&mut ws.x);
        }

        ws.diag_scale.fill(0.0);

        let mut evaluations = 0usize;
        let mut jacobian_evaluations = 0usize;
        let mut use_central_fd = !self.options.adaptive_fd || problem.has_jacobian();

        problem.eval_residuals(&ws.x, &mut ws.r)?;
        evaluations += 1;

        let mut cost = half_norm_sq(&ws.r);

        if !cost.is_finite() {
            return Err(Error::NonFinite);
        }

        // Initial Jacobian and normal equations.
        let fd_evals = eval_jacobian_into(
            problem,
            &ws.x,
            &ws.r,
            bounds,
            self.options.fd_step,
            use_central_fd,
            &mut ws.x_trial,
            &mut ws.r_trial,
            &mut ws.r_fd_lo,
            &mut ws.jac,
        )?;
        evaluations += fd_evals;
        jacobian_evaluations += 1;

        assemble_normal_equations(
            m,
            n,
            &ws.jac,
            &ws.r,
            &mut ws.jtj,
            &mut ws.grad,
            &mut ws.diag_scale,
            self.options.adaptive_scaling,
            &mut ws.scratch,
        );

        let mut grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);
        let init_grad_norm = grad_norm.max(1.0);
        let mut max_diag = 0.0_f64;

        for i in 0..n {
            let d = ws.jtj[(i, i)];

            if d > max_diag {
                max_diag = d;
            }
        }

        let mut lambda = if self.options.adaptive_scaling {
            self.options.initial_tau.clamp(self.options.min_lambda, 1.0)
        } else {
            (self.options.initial_tau * max_diag.max(1.0))
                .clamp(self.options.min_lambda, self.options.max_lambda)
        };
        let mut nu = 2.0_f64;

        if cost <= self.options.cost_tol {
            return Ok(LmStepSummary {
                cost,
                grad_norm,
                evaluations,
                jacobian_evaluations,
                iterations: 0,
                termination: TerminationReason::Converged,
            });
        }

        if grad_norm <= self.options.grad_tol {
            if !use_central_fd && !problem.has_jacobian() {
                use_central_fd = true;
                evaluations += eval_jacobian_into(
                    problem,
                    &ws.x,
                    &ws.r,
                    bounds,
                    self.options.fd_step,
                    true,
                    &mut ws.x_trial,
                    &mut ws.r_trial,
                    &mut ws.r_fd_lo,
                    &mut ws.jac,
                )?;
                jacobian_evaluations += 1;

                assemble_normal_equations(
                    m,
                    n,
                    &ws.jac,
                    &ws.r,
                    &mut ws.jtj,
                    &mut ws.grad,
                    &mut ws.diag_scale,
                    self.options.adaptive_scaling,
                    &mut ws.scratch,
                );
                grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);
            }

            if grad_norm <= self.options.grad_tol {
                return Ok(LmStepSummary {
                    cost,
                    grad_norm,
                    evaluations,
                    jacobian_evaluations,
                    iterations: 0,
                    termination: TerminationReason::GradientTolerance,
                });
            }
        }

        let mut iterations = 0usize;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut upgraded_fd_this_point = false;

        while iterations < self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            if self.options.max_evaluations > 0 && evaluations >= self.options.max_evaluations {
                termination = TerminationReason::BudgetExhausted;
                break;
            }

            // Identify binding box variables to decouple cleanly before Cholesky.
            identify_binding_bounds(&ws.x, &ws.grad, bounds, &mut ws.binding);

            for j in 0..n {
                ws.scale_sq[j] = if self.options.adaptive_scaling {
                    let s = ws.diag_scale[j].max(1e-8);
                    s * s
                } else {
                    1.0
                };
            }

            // Inner trust-region damping loop (Nielsen smooth update + geodesic acceleration).
            let mut accepted = false;
            let mut step_converged = false;
            let mut value_converged = false;
            let mut last_step_norm = 0.0_f64;
            let mut last_x_norm = 1.0_f64;

            while lambda <= self.options.max_lambda {
                // Assemble damped lower triangle with exact active-bound decoupling:
                // binding variables get row/col zeroed, diag = 1, rhs = 0 so the free
                // subspace step is uncontaminated by active-bound curvature!
                for j in 0..n {
                    if ws.binding[j] {
                        for i in (j + 1)..n {
                            ws.normal[(i, j)] = 0.0;
                        }

                        ws.normal[(j, j)] = 1.0;
                        ws.rhs[j] = 0.0;
                    } else {
                        for i in (j + 1)..n {
                            ws.normal[(i, j)] = if ws.binding[i] { 0.0 } else { ws.jtj[(i, j)] };
                        }

                        ws.normal[(j, j)] = ws.jtj[(j, j)]
                            + lambda * ws.scale_sq[j]
                            + 1e-15 * (1.0 + ws.jtj[(j, j)].abs());
                        ws.rhs[j] = -ws.grad[j];
                    }
                }

                let factor_res = ws.chol_ws.factor(
                    ws.normal.view(),
                    Side::Lower,
                    (Executor::Seq, MemStack::new(&mut ws.scratch)),
                );

                let Ok(factor) = factor_res else {
                    lambda *= nu;
                    nu = (nu * 2.0).min(1e6);
                    continue;
                };

                if factor
                    .solve_vec_in_place(
                        ws.rhs.view_mut(),
                        Executor::Seq,
                        MemStack::new(&mut ws.scratch),
                    )
                    .is_err()
                {
                    lambda *= nu;
                    nu = (nu * 2.0).min(1e6);
                    continue;
                }

                // Velocity step v = ws.rhs.
                let mut v_norm_sq = 0.0_f64;

                for i in 0..n {
                    let vi = if ws.binding[i] { 0.0 } else { ws.rhs[i] };
                    ws.vel[i] = vi;
                    ws.rhs[i] = vi;
                    v_norm_sq += vi * vi;
                }

                // Optional Transtrum–Machta–Sethna geodesic acceleration reusing `factor` in O(n^2)!
                let mut used_geodesic = false;

                if self.options.use_geodesic_acceleration
                    && self.options.geodesic_alpha_max > 0.0
                    && v_norm_sq > 1e-28
                    && (self.options.max_evaluations == 0
                        || evaluations + 2 <= self.options.max_evaluations)
                {
                    let h_geo = geodesic_step_size(&ws.x, &ws.vel, bounds);

                    if h_geo >= 1e-4 {
                        for i in 0..n {
                            ws.x_trial[i] = ws.x[i] + h_geo * ws.vel[i];
                        }

                        if problem.eval_residuals(&ws.x_trial, &mut ws.r_geo).is_ok() {
                            evaluations += 1;

                            if ws.r_geo.iter().all(|v| v.is_finite()) {
                                let inv_h = 1.0 / h_geo;
                                let inv_h2_2 = 2.0 * inv_h;

                                for j in 0..n {
                                    ws.acc[j] = 0.0;
                                }

                                // Compute directional second derivative r'' = (2/h) * ((r(x+hv) - r(x))/h - J*v)
                                // and accumulate rhs_acc = -J^T r'' directly without extra vectors!
                                for k in 0..m {
                                    let row = &ws.jac[k * n..(k + 1) * n];
                                    let mut jv = 0.0_f64;

                                    for j in 0..n {
                                        jv += row[j] * ws.vel[j];
                                    }

                                    let r_dd_k = inv_h2_2 * ((ws.r_geo[k] - ws.r[k]) * inv_h - jv);

                                    for j in 0..n {
                                        if !ws.binding[j] {
                                            ws.acc[j] -= row[j] * r_dd_k;
                                        }
                                    }
                                }

                                if factor
                                    .solve_vec_in_place(
                                        ws.acc.view_mut(),
                                        Executor::Seq,
                                        MemStack::new(&mut ws.scratch),
                                    )
                                    .is_ok()
                                {
                                    let mut a_norm_sq = 0.0_f64;
                                    let mut a_finite = true;

                                    for i in 0..n {
                                        let ai = if ws.binding[i] { 0.0 } else { ws.acc[i] };

                                        if !ai.is_finite() {
                                            a_finite = false;
                                            break;
                                        }

                                        a_norm_sq += ai * ai;
                                    }

                                    let alpha_max = self.options.geodesic_alpha_max;

                                    if a_finite && a_norm_sq <= (alpha_max * alpha_max) * v_norm_sq
                                    {
                                        // Check that p = v + 0.5 * a remains a descent direction.
                                        let mut g_dot_p = 0.0_f64;

                                        for i in 0..n {
                                            let pi = ws.vel[i] + 0.5 * ws.acc[i];
                                            g_dot_p += ws.grad[i] * pi;
                                        }

                                        if g_dot_p < 0.0 {
                                            for i in 0..n {
                                                ws.rhs[i] = ws.vel[i] + 0.5 * ws.acc[i];
                                            }

                                            used_geodesic = true;
                                        }
                                    }
                                }
                            }
                        } else {
                            evaluations += 1;
                        }
                    }
                }

                // Compute projected trial point x_trial = P_{[l, u]}(x + p).
                let mut step_norm_sq = 0.0_f64;
                let mut x_norm_sq = 0.0_f64;
                let mut any_clamped = false;

                for i in 0..n {
                    let raw = ws.x[i] + ws.rhs[i];
                    let clamped = match bounds {
                        Some(b) => {
                            let c = raw.clamp(b.lower()[i], b.upper()[i]);

                            if c != raw {
                                any_clamped = true;
                            }

                            c
                        }
                        None => raw,
                    };
                    ws.x_trial[i] = clamped;
                    let actual_p = clamped - ws.x[i];
                    ws.rhs[i] = actual_p;
                    step_norm_sq += actual_p * actual_p;
                    x_norm_sq += ws.x[i] * ws.x[i];
                }

                let step_norm = step_norm_sq.sqrt();
                let x_norm = x_norm_sq.sqrt();
                last_step_norm = step_norm;
                last_x_norm = x_norm;

                if step_norm <= self.options.step_tol * (x_norm + self.options.step_tol) {
                    step_converged = true;
                    break;
                }

                // Predicted reduction: exact O(n) identity when unclamped & pure LM velocity step!
                let pred_red = if !any_clamped && !used_geodesic {
                    let mut pr = 0.0_f64;

                    for i in 0..n {
                        if !ws.binding[i] {
                            let pi = ws.rhs[i];
                            pr += 0.5 * pi * (lambda * ws.scale_sq[i] * pi - ws.grad[i]);
                        }
                    }

                    pr
                } else {
                    let mut pr = 0.0_f64;

                    for i in 0..n {
                        let pi = ws.rhs[i];

                        if pi == 0.0 {
                            continue;
                        }

                        let mut jtj_p_i = 0.0_f64;

                        for j in 0..n {
                            let pj = ws.rhs[j];

                            if pj == 0.0 {
                                continue;
                            }

                            let aij = if i >= j {
                                ws.jtj[(i, j)]
                            } else {
                                ws.jtj[(j, i)]
                            };
                            jtj_p_i += aij * pj;
                        }

                        pr += -ws.grad[i] * pi - 0.5 * pi * jtj_p_i;
                    }

                    pr
                };

                if problem
                    .eval_residuals(&ws.x_trial, &mut ws.r_trial)
                    .is_err()
                {
                    evaluations += 1;
                    lambda *= nu;
                    nu = (nu * 2.0).min(1e6);
                    continue;
                }

                evaluations += 1;

                let trial_cost = half_norm_sq(&ws.r_trial);

                if !trial_cost.is_finite() {
                    lambda *= nu;
                    nu = (nu * 2.0).min(1e6);
                    continue;
                }

                let act_red = cost - trial_cost;
                let rho = if pred_red > 0.0 {
                    act_red / pred_red
                } else if act_red > 0.0 {
                    1.0
                } else {
                    -1.0
                };

                if act_red > 0.0 && rho > 0.0 {
                    ws.x.copy_from_slice(&ws.x_trial);
                    ws.r.copy_from_slice(&ws.r_trial);

                    let prev_cost = cost;
                    cost = trial_cost;

                    let factor_l = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor_l).max(self.options.min_lambda);
                    nu = 2.0;
                    accepted = true;
                    upgraded_fd_this_point = false;

                    if act_red <= self.options.ftol * prev_cost.max(1.0)
                        && pred_red <= self.options.ftol * prev_cost.max(1.0)
                        && rho <= 2.0
                    {
                        value_converged = true;
                    }

                    break;
                }

                lambda *= nu;
                nu = (nu * 2.0).min(1e6);

                if self.options.max_evaluations > 0 && evaluations >= self.options.max_evaluations {
                    break;
                }
            }

            if !accepted && !use_central_fd && !problem.has_jacobian() && !upgraded_fd_this_point {
                // Upgrade from forward FD to central FD before giving up!
                use_central_fd = true;
                upgraded_fd_this_point = true;
                lambda = self.options.initial_tau.clamp(self.options.min_lambda, 1.0);
                nu = 2.0;

                evaluations += eval_jacobian_into(
                    problem,
                    &ws.x,
                    &ws.r,
                    bounds,
                    self.options.fd_step,
                    true,
                    &mut ws.x_trial,
                    &mut ws.r_trial,
                    &mut ws.r_fd_lo,
                    &mut ws.jac,
                )?;
                jacobian_evaluations += 1;

                assemble_normal_equations(
                    m,
                    n,
                    &ws.jac,
                    &ws.r,
                    &mut ws.jtj,
                    &mut ws.grad,
                    &mut ws.diag_scale,
                    self.options.adaptive_scaling,
                    &mut ws.scratch,
                );
                grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);
                continue;
            }

            iterations += 1;

            if step_converged {
                if !use_central_fd && !problem.has_jacobian() && !upgraded_fd_this_point {
                    use_central_fd = true;
                    upgraded_fd_this_point = true;
                    lambda = self.options.initial_tau.clamp(self.options.min_lambda, 1.0);
                    nu = 2.0;

                    evaluations += eval_jacobian_into(
                        problem,
                        &ws.x,
                        &ws.r,
                        bounds,
                        self.options.fd_step,
                        true,
                        &mut ws.x_trial,
                        &mut ws.r_trial,
                        &mut ws.r_fd_lo,
                        &mut ws.jac,
                    )?;
                    jacobian_evaluations += 1;

                    assemble_normal_equations(
                        m,
                        n,
                        &ws.jac,
                        &ws.r,
                        &mut ws.jtj,
                        &mut ws.grad,
                        &mut ws.diag_scale,
                        self.options.adaptive_scaling,
                        &mut ws.scratch,
                    );
                    grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);
                    continue;
                }

                termination = TerminationReason::StepTolerance;
                break;
            }

            if !accepted {
                termination = if self.options.max_evaluations > 0
                    && evaluations >= self.options.max_evaluations
                {
                    TerminationReason::BudgetExhausted
                } else {
                    TerminationReason::Stalled
                };
                break;
            }

            if cost <= self.options.cost_tol {
                termination = TerminationReason::Converged;
                break;
            }

            // Automatically promote forward FD to central FD once approaching solution.
            if !use_central_fd
                && !problem.has_jacobian()
                && (grad_norm <= 1e-3 * init_grad_norm
                    || grad_norm <= 1e-2
                    || last_step_norm <= 1e-4 * (last_x_norm + 1.0)
                    || lambda > 10.0)
            {
                use_central_fd = true;
            }

            let fd_evals = eval_jacobian_into(
                problem,
                &ws.x,
                &ws.r,
                bounds,
                self.options.fd_step,
                use_central_fd,
                &mut ws.x_trial,
                &mut ws.r_trial,
                &mut ws.r_fd_lo,
                &mut ws.jac,
            )?;
            evaluations += fd_evals;
            jacobian_evaluations += 1;

            assemble_normal_equations(
                m,
                n,
                &ws.jac,
                &ws.r,
                &mut ws.jtj,
                &mut ws.grad,
                &mut ws.diag_scale,
                self.options.adaptive_scaling,
                &mut ws.scratch,
            );

            grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);

            if grad_norm <= self.options.grad_tol {
                if !use_central_fd && !problem.has_jacobian() {
                    use_central_fd = true;
                    evaluations += eval_jacobian_into(
                        problem,
                        &ws.x,
                        &ws.r,
                        bounds,
                        self.options.fd_step,
                        true,
                        &mut ws.x_trial,
                        &mut ws.r_trial,
                        &mut ws.r_fd_lo,
                        &mut ws.jac,
                    )?;
                    jacobian_evaluations += 1;

                    assemble_normal_equations(
                        m,
                        n,
                        &ws.jac,
                        &ws.r,
                        &mut ws.jtj,
                        &mut ws.grad,
                        &mut ws.diag_scale,
                        self.options.adaptive_scaling,
                        &mut ws.scratch,
                    );
                    grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);
                }

                if grad_norm <= self.options.grad_tol {
                    termination = TerminationReason::GradientTolerance;
                    break;
                }
            }

            if value_converged && grad_norm <= self.options.grad_tol.sqrt() && use_central_fd {
                termination = TerminationReason::ValueTolerance;
                break;
            }
        }

        Ok(LmStepSummary {
            cost,
            grad_norm,
            evaluations,
            jacobian_evaluations,
            iterations,
            termination,
        })
    }
}

#[inline]
fn identify_binding_bounds(x: &[f64], grad: &[f64], bounds: Option<&Bounds>, binding: &mut [bool]) {
    let Some(b) = bounds else {
        binding.fill(false);
        return;
    };

    let lo = b.lower();
    let hi = b.upper();

    for i in 0..x.len() {
        let at_lo =
            lo[i].is_finite() && x[i] <= lo[i] + 1e-14 * (1.0 + lo[i].abs()) && grad[i] > 0.0;
        let at_hi =
            hi[i].is_finite() && x[i] >= hi[i] - 1e-14 * (1.0 + hi[i].abs()) && grad[i] < 0.0;
        binding[i] = at_lo || at_hi;
    }
}

#[inline]
fn geodesic_step_size(x: &[f64], vel: &[f64], bounds: Option<&Bounds>) -> f64 {
    let mut h = 0.1_f64;

    if let Some(b) = bounds {
        let lo = b.lower();
        let hi = b.upper();

        for i in 0..x.len() {
            let vi = vel[i];

            if vi > 0.0 && hi[i].is_finite() {
                h = h.min(((hi[i] - x[i]) / vi).max(0.0));
            } else if vi < 0.0 && lo[i].is_finite() {
                h = h.min(((lo[i] - x[i]) / vi).max(0.0));
            }
        }
    }

    h
}

#[allow(clippy::too_many_arguments)]
fn eval_jacobian_into<P: LeastSquaresResidual + ?Sized>(
    problem: &P,
    x: &[f64],
    r: &[f64],
    bounds: Option<&Bounds>,
    fd_step: Option<f64>,
    use_central: bool,
    work_x: &mut [f64],
    r_hi: &mut [f64],
    r_lo: &mut [f64],
    jac: &mut [f64],
) -> Result<usize> {
    if problem.has_jacobian() {
        problem.eval_jacobian(x, jac)?;
        Ok(0)
    } else if use_central {
        central_diff_jacobian_into(problem, x, r, bounds, fd_step, work_x, r_hi, r_lo, jac)
    } else {
        forward_diff_jacobian_into(problem, x, r, bounds, fd_step, work_x, r_hi, jac)
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_normal_equations(
    m: usize,
    n: usize,
    jac: &[f64],
    r: &[f64],
    jtj: &mut Mat<f64>,
    grad: &mut [f64],
    diag_scale: &mut [f64],
    adaptive_scaling: bool,
    scratch: &mut MemBuffer,
) {
    grad.fill(0.0);

    if n >= 24
        && let Ok(jt_view) = MatrixView::from_col_major(jac, n, m)
    {
        // Use gemmstone's SIMD/blocked GEMM for J^T * J (zero allocations via `scratch`).
        let op_jt = OpView::from(jt_view);
        let op_j = op_jt.transpose();

        if op_jt
            .try_mul_into(
                op_j,
                jtj.view_mut(),
                Executor::Seq,
                MemStack::new(scratch).into(),
            )
            .is_ok()
        {
            for k in 0..m {
                let rk = r[k];
                let row = &jac[k * n..(k + 1) * n];

                for c in 0..n {
                    grad[c] += row[c] * rk;
                }
            }

            update_diag_scale(n, jtj, diag_scale, adaptive_scaling);
            return;
        }
    }

    for c in 0..n {
        for r_idx in c..n {
            jtj[(r_idx, c)] = 0.0;
        }
    }

    for k in 0..m {
        let rk = r[k];
        let row = &jac[k * n..(k + 1) * n];

        for c in 0..n {
            let jkc = row[c];
            grad[c] += jkc * rk;

            if jkc != 0.0 {
                for r_idx in c..n {
                    jtj[(r_idx, c)] += row[r_idx] * jkc;
                }
            }
        }
    }

    update_diag_scale(n, jtj, diag_scale, adaptive_scaling);
}

#[inline]
fn update_diag_scale(n: usize, jtj: &Mat<f64>, diag_scale: &mut [f64], adaptive_scaling: bool) {
    for j in 0..n {
        let col_norm = jtj[(j, j)].max(0.0).sqrt();

        if adaptive_scaling {
            if col_norm > diag_scale[j] {
                diag_scale[j] = col_norm;
            }

            if diag_scale[j] <= 1e-12 {
                diag_scale[j] = 1.0;
            }
        } else {
            diag_scale[j] = 1.0;
        }
    }
}

#[inline]
pub(crate) fn half_norm_sq(r: &[f64]) -> f64 {
    let mut acc = 0.0_f64;

    for &v in r {
        acc += v * v;
    }

    0.5 * acc
}

#[inline]
pub(crate) fn projected_grad_inf_norm(x: &[f64], grad: &[f64], bounds: Option<&Bounds>) -> f64 {
    let mut norm = 0.0_f64;

    for i in 0..x.len() {
        let gi = grad[i];
        let pg = match bounds {
            Some(b) => {
                let lo = b.lower()[i];
                let hi = b.upper()[i];
                let stepped = (x[i] - gi).clamp(lo, hi);
                x[i] - stepped
            }
            None => gi,
        };
        let a = pg.abs();

        if a > norm {
            norm = a;
        }
    }

    norm
}
