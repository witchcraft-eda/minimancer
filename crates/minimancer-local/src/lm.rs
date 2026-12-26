//! Levenberg–Marquardt nonlinear least-squares solver with Nielsen damping,
//! adaptive Marquardt diagonal scaling, box-bound projection, and zero
//! warm-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemBuffer, MemStack, Side};
use gemmstone_dense::{Cholesky, CholeskyWorkspace, Col, Mat};
use minimancer_core::{
    Bounds, Error, LeastSquaresResidual, OptimizationResult, Result, StopSignal, TerminationReason,
};

use crate::deriv::central_diff_jacobian_into;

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
    jac: Vec<f64>,
    diag_scale: Vec<f64>,
    jtj: Mat<f64>,
    normal: Mat<f64>,
    grad: Vec<f64>,
    rhs: Col<f64>,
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

        let req = Cholesky::<f64>::factor_scratch_req(dim, Executor::Seq).or(
            Cholesky::<f64>::solve_scratch_req_for(dim, 1, Executor::Seq),
        );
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
            jac: vec![0.0_f64; num_residuals * dim],
            diag_scale: vec![1.0_f64; dim],
            jtj: Mat::<f64>::zeros(dim, dim),
            normal,
            grad: vec![0.0_f64; dim],
            rhs: Col::<f64>::zeros(dim),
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

/// Levenberg–Marquardt nonlinear least-squares solver with Nielsen damping and
/// optional box bounds.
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
        );

        let mut grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);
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
            return Ok(LmStepSummary {
                cost,
                grad_norm,
                evaluations,
                jacobian_evaluations,
                iterations: 0,
                termination: TerminationReason::GradientTolerance,
            });
        }

        let mut iterations = 0usize;
        let mut termination = TerminationReason::BudgetExhausted;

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

            // Inner trust-region damping loop (Nielsen smooth update).
            let mut accepted = false;
            let mut step_converged = false;
            let mut value_converged = false;

            while lambda <= self.options.max_lambda {
                // Assemble damped lower triangle: normal = J^T J + lambda * D^2.
                for j in 0..n {
                    for i in j..n {
                        ws.normal[(i, j)] = ws.jtj[(i, j)];
                    }

                    let scale_sq = if self.options.adaptive_scaling {
                        let s = ws.diag_scale[j].max(1e-8);
                        s * s
                    } else {
                        1.0
                    };
                    ws.normal[(j, j)] += lambda * scale_sq + 1e-15 * (1.0 + ws.jtj[(j, j)].abs());
                }

                for i in 0..n {
                    ws.rhs[i] = -ws.grad[i];
                }

                let factor_res = ws.chol_ws.factor(
                    ws.normal.view(),
                    Side::Lower,
                    (Executor::Seq, MemStack::new(&mut ws.scratch)),
                );

                let solve_ok = if let Ok(factor) = factor_res {
                    factor
                        .solve_vec_in_place(
                            ws.rhs.view_mut(),
                            Executor::Seq,
                            MemStack::new(&mut ws.scratch),
                        )
                        .is_ok()
                } else {
                    false
                };

                if !solve_ok {
                    lambda *= nu;
                    nu = (nu * 2.0).min(1e6);
                    continue;
                }

                // Compute projected trial point x_trial = P_{[l, u]}(x + p).
                let mut step_norm_sq = 0.0_f64;
                let mut x_norm_sq = 0.0_f64;

                for i in 0..n {
                    let raw = ws.x[i] + ws.rhs[i];
                    let clamped = match bounds {
                        Some(b) => raw.clamp(b.lower()[i], b.upper()[i]),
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

                if step_norm <= self.options.step_tol * (x_norm + self.options.step_tol) {
                    step_converged = true;
                    break;
                }

                // Predicted reduction: -g^T p - 0.5 * p^T (J^T J) p.
                let mut pred_red = 0.0_f64;

                for i in 0..n {
                    let pi = ws.rhs[i];
                    let mut jtj_p_i = 0.0_f64;

                    for j in 0..n {
                        let aij = if i >= j {
                            ws.jtj[(i, j)]
                        } else {
                            ws.jtj[(j, i)]
                        };
                        jtj_p_i += aij * ws.rhs[j];
                    }

                    pred_red += -ws.grad[i] * pi - 0.5 * pi * jtj_p_i;
                }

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

                    let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(self.options.min_lambda);
                    nu = 2.0;
                    accepted = true;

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

            iterations += 1;

            if step_converged {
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

            let fd_evals = eval_jacobian_into(
                problem,
                &ws.x,
                &ws.r,
                bounds,
                self.options.fd_step,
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
            );

            grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);

            if grad_norm <= self.options.grad_tol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            if value_converged && grad_norm <= self.options.grad_tol.sqrt() {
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

#[allow(clippy::too_many_arguments)]
fn eval_jacobian_into<P: LeastSquaresResidual + ?Sized>(
    problem: &P,
    x: &[f64],
    r: &[f64],
    bounds: Option<&Bounds>,
    fd_step: Option<f64>,
    work_x: &mut [f64],
    r_hi: &mut [f64],
    r_lo: &mut [f64],
    jac: &mut [f64],
) -> Result<usize> {
    if problem.has_jacobian() {
        problem.eval_jacobian(x, jac)?;
        Ok(0)
    } else {
        central_diff_jacobian_into(problem, x, r, bounds, fd_step, work_x, r_hi, r_lo, jac)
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
) {
    grad.fill(0.0);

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
