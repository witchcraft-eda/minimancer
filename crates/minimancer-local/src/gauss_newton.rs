//! SVD-regularized damped Gauss–Newton solver with truncated Moore–Penrose
//! pseudoinverse steps, $O(k \cdot n)$ damped SVD trust-region stepping
//! $p(\lambda) = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda} (-u_i^\top r) v_i$,
//! and reusable zero-allocation workspaces.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MatrixView, MemBuffer, MemStack};
use gemmstone_dense::{Col, Mat, Svd, SvdJob, SvdWorkspace};
use minimancer_core::{
    AdjointEvalStats, AdjointToLeastSquares, Bounds, Error, LeastSquaresResidual,
    MultiOutputAdjointProblem, OptimizationResult, Result, StopSignal, TerminationReason,
};

use crate::deriv::{FdJacConfig, FdJacScratch, central_diff_jacobian_into};
use crate::lm::{half_norm_sq, projected_grad_inf_norm};

/// Metadata returned alongside an SVD-regularized minimum-norm step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvdStepInfo {
    /// Numerical rank retained above the singular-value truncation threshold.
    pub rank: usize,
    /// Estimated 2-norm reciprocal condition number $\sigma_{\min} / \sigma_{\max}$.
    pub rcond_2: f64,
    /// Infinity norm of the unclamped minimum-norm step prior to trust-region scaling.
    pub unclamped_inf_norm: f64,
    /// Whether trust-region clamping scaled the step.
    pub clamped: bool,
}

/// Reusable workspace for zero-allocation SVD-regularized steps and Gauss–Newton solves.
pub struct GaussNewtonWorkspace {
    dim: usize,
    num_residuals: usize,
    x: Vec<f64>,
    x_trial: Vec<f64>,
    r: Vec<f64>,
    r_trial: Vec<f64>,
    r_fd_lo: Vec<f64>,
    jac_row_major: Vec<f64>,
    jac_mat: Mat<f64>,
    rhs_col: Col<f64>,
    step_col: Col<f64>,
    ut_neg_r: Vec<f64>,
    grad: Vec<f64>,
    svd_ws: SvdWorkspace<f64>,
    scratch: MemBuffer,
}

impl GaussNewtonWorkspace {
    /// Pre-allocate all buffers required for `(dim, num_residuals)` SVD solves.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or `num_residuals == 0`.
    pub fn new(dim: usize, num_residuals: usize) -> Result<Self> {
        if dim == 0 || num_residuals == 0 {
            return Err(Error::InvalidParameter(
                "GaussNewtonWorkspace requires dim >= 1 and num_residuals >= 1",
            ));
        }

        let k = num_residuals.min(dim);
        let req =
            Svd::<f64>::compute_scratch_req(num_residuals, dim, SvdJob::Thin, Executor::Seq).or(
                Svd::<f64>::solve_scratch_req(num_residuals, dim, 1, Executor::Seq),
            );
        let mut scratch = MemBuffer::new(req);
        let mut svd_ws = SvdWorkspace::<f64>::new();
        let mut jac_mat = Mat::<f64>::zeros(num_residuals, dim);

        for i in 0..k {
            jac_mat[(i, i)] = 1.0;
        }

        // Warm up internal SVD buffers once during workspace construction.
        let _ = svd_ws
            .compute(
                jac_mat.view(),
                SvdJob::Thin,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .map_err(|_| Error::LinearAlgebra("failed to initialize SVD workspace"))?;

        Ok(Self {
            dim,
            num_residuals,
            x: vec![0.0_f64; dim],
            x_trial: vec![0.0_f64; dim],
            r: vec![0.0_f64; num_residuals],
            r_trial: vec![0.0_f64; num_residuals],
            r_fd_lo: vec![0.0_f64; num_residuals],
            jac_row_major: vec![0.0_f64; num_residuals * dim],
            jac_mat,
            rhs_col: Col::<f64>::zeros(num_residuals),
            step_col: Col::<f64>::zeros(dim),
            ut_neg_r: vec![0.0_f64; k],
            grad: vec![0.0_f64; dim],
            svd_ws,
            scratch,
        })
    }

    /// Borrow the latest computed step vector.
    #[inline]
    #[must_use]
    pub fn current_step(&self) -> &[f64] {
        self.step_col.as_slice()
    }
}

/// Solve a linearized sensitivity subproblem $J \, \Delta x \approx \text{rhs}$
/// using a truncated Moore–Penrose pseudoinverse with relative singular-value
/// truncation `rtol` and infinity-norm trust-region clamping
/// $\|\Delta x\|_\infty \le \text{trust\_radius}$.
///
/// Collinear or nearly null singular modes below `rtol * sigma_max` are zeroed
/// cleanly so rank-deficient sensitivity Jacobians never blow up.
///
/// # Errors
///
/// Rejects empty dimensions, mismatched `rhs` length, invalid `trust_radius`, or
/// SVD failure.
pub fn compute_svd_regularized_step(
    jacobian: MatrixView<'_, f64>,
    rhs: &[f64],
    rtol: f64,
    trust_radius: f64,
) -> Result<Option<(Vec<f64>, SvdStepInfo)>> {
    let (m, n) = jacobian.shape();

    if m == 0 || n == 0 {
        return Err(Error::InvalidParameter("jacobian must be non-empty"));
    }

    if rhs.len() != m {
        return Err(Error::DimensionMismatch {
            expected: m,
            actual: rhs.len(),
        });
    }

    if !trust_radius.is_finite() || trust_radius <= 0.0 || !rtol.is_finite() || rtol < 0.0 {
        return Err(Error::InvalidParameter(
            "trust_radius must be finite positive and rtol non-negative",
        ));
    }

    let mut ws = GaussNewtonWorkspace::new(n, m)?;
    let mut step = vec![0.0_f64; n];

    let info = compute_svd_regularized_step_with_workspace(
        jacobian,
        rhs,
        rtol,
        trust_radius,
        &mut ws,
        &mut step,
    )?;

    Ok(info.map(|meta| (step, meta)))
}

/// Slice-based version of [`compute_svd_regularized_step`] taking a row-major
/// `m × n` Jacobian slice (`len == m * n`) without exposing matrix backend types
/// across crate boundaries.
///
/// # Errors
///
/// Rejects empty dimensions, mismatched slice lengths, invalid `trust_radius`, or
/// SVD failure.
pub fn compute_svd_regularized_step_slice(
    m: usize,
    n: usize,
    jacobian_row_major: &[f64],
    rhs: &[f64],
    rtol: f64,
    trust_radius: f64,
) -> Result<Option<(Vec<f64>, SvdStepInfo)>> {
    if m == 0 || n == 0 {
        return Err(Error::InvalidParameter("jacobian must be non-empty"));
    }

    if jacobian_row_major.len() != m * n {
        return Err(Error::DimensionMismatch {
            expected: m * n,
            actual: jacobian_row_major.len(),
        });
    }

    let jac = Mat::<f64>::from_fn(m, n, |r, c| jacobian_row_major[r * n + c]);
    compute_svd_regularized_step(jac.view(), rhs, rtol, trust_radius)
}

/// Zero-allocation variant of [`compute_svd_regularized_step`] reusing `ws` and
/// writing the clamped minimum-norm step into `step_out`.
///
/// Returns `Ok(None)` if the truncated numerical rank is `0` or the step is
/// numerically zero (`<= 1e-15`).
///
/// # Errors
///
/// Rejects mismatched shapes, non-finite inputs, or SVD factorization errors.
pub fn compute_svd_regularized_step_with_workspace(
    jacobian: MatrixView<'_, f64>,
    rhs: &[f64],
    rtol: f64,
    trust_radius: f64,
    ws: &mut GaussNewtonWorkspace,
    step_out: &mut [f64],
) -> Result<Option<SvdStepInfo>> {
    let (m, n) = jacobian.shape();

    if m != ws.num_residuals || n != ws.dim || rhs.len() != m || step_out.len() != n {
        return Err(Error::DimensionMismatch {
            expected: n,
            actual: step_out.len(),
        });
    }

    if !trust_radius.is_finite() || trust_radius <= 0.0 || !rtol.is_finite() || rtol < 0.0 {
        return Err(Error::InvalidParameter(
            "trust_radius must be finite positive and rtol non-negative",
        ));
    }

    let svd = ws
        .svd_ws
        .compute(
            jacobian,
            SvdJob::Thin,
            (Executor::Seq, MemStack::new(&mut ws.scratch)),
        )
        .map_err(|_| Error::LinearAlgebra("SVD factorization failed"))?;

    let eff_rtol = rtol.max(svd.default_rtol());
    let rank = svd.numerical_rank(eff_rtol);

    if rank == 0 {
        step_out.fill(0.0);
        return Ok(None);
    }

    for i in 0..m {
        ws.rhs_col[i] = rhs[i];
    }

    svd.solve_vec_min_norm_into(
        ws.rhs_col.view(),
        ws.step_col.view_mut(),
        Some(eff_rtol),
        Executor::Seq,
        MemStack::new(&mut ws.scratch),
    )
    .map_err(|_| Error::LinearAlgebra("SVD minimum-norm solve failed"))?;

    let mut max_abs = 0.0_f64;

    for j in 0..n {
        let v = ws.step_col[j];

        if !v.is_finite() {
            return Ok(None);
        }

        let a = v.abs();

        if a > max_abs {
            max_abs = a;
        }

        step_out[j] = v;
    }

    if max_abs <= 1e-15 {
        return Ok(None);
    }

    let clamped = max_abs > trust_radius;

    if clamped {
        let scale = trust_radius / max_abs;

        for slot in step_out.iter_mut() {
            *slot *= scale;
        }
    }

    Ok(Some(SvdStepInfo {
        rank,
        rcond_2: svd.rcond_2(),
        unclamped_inf_norm: max_abs,
        clamped,
    }))
}

/// Configuration for [`GaussNewtonSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussNewtonOptions {
    /// Maximum number of Gauss–Newton iterations (default `200`).
    pub max_iterations: usize,
    /// Relative singular-value truncation threshold `rtol` (default `1e-12`).
    pub svd_rtol: f64,
    /// Initial infinity-norm trust radius (default `1.0`).
    pub initial_trust_radius: f64,
    /// Maximum infinity-norm trust radius (default `1e6`).
    pub max_trust_radius: f64,
    /// Projected gradient infinity-norm tolerance (default `1e-10`).
    pub grad_tol: f64,
    /// Step infinity-norm tolerance (default `1e-12`).
    pub step_tol: f64,
    /// Target residual cost $\frac{1}{2}\|r\|_2^2$ (default `1e-26`).
    pub cost_tol: f64,
    /// Optional explicit finite-difference step when analytical Jacobian is unavailable.
    pub fd_step: Option<f64>,
}

impl Default for GaussNewtonOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            svd_rtol: 1e-12,
            initial_trust_radius: 1.0,
            max_trust_radius: 1e6,
            grad_tol: 1e-10,
            step_tol: 1e-12,
            cost_tol: 1e-26,
            fd_step: None,
        }
    }
}

/// SVD-regularized damped Gauss–Newton nonlinear least-squares solver with
/// $O(k \cdot n)$ damped SVD trust-region stepping and box-bound projection.
#[derive(Clone, Copy, Debug, Default)]
pub struct GaussNewtonSolver {
    options: GaussNewtonOptions,
}

impl GaussNewtonSolver {
    /// Construct a new SVD-regularized Gauss–Newton solver.
    #[must_use]
    pub const fn new(options: GaussNewtonOptions) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &GaussNewtonOptions {
        &self.options
    }

    /// Solve `problem` starting from `x0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions or evaluation failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<OptimizationResult>
    where
        P: LeastSquaresResidual + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m = problem.num_residuals();
        let mut ws = GaussNewtonWorkspace::new(n, m)?;

        self.solve_with_workspace(problem, x0, problem.bounds(), stop, &mut ws)
    }

    /// Solve a [`MultiOutputAdjointProblem`] directly using its $M \times P$
    /// adjoint Jacobian (zero finite-difference fallback) and return exact
    /// [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions or evaluation failures.
    pub fn solve_adjoint<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
    ) -> Result<(OptimizationResult, AdjointEvalStats)>
    where
        P: MultiOutputAdjointProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let adapter = AdjointToLeastSquares::new(problem);
        let result = self.solve(&adapter, x0, stop)?;

        Ok((result, adapter.stats()))
    }

    /// Solve a [`MultiOutputAdjointProblem`] reusing a pre-allocated
    /// [`GaussNewtonWorkspace`] with zero inner-loop heap allocations and zero
    /// finite-difference fallback, returning exact [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or evaluation failures.
    pub fn solve_adjoint_with_workspace<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        bounds: Option<&Bounds>,
        stop: &S,
        ws: &mut GaussNewtonWorkspace,
    ) -> Result<(OptimizationResult, AdjointEvalStats)>
    where
        P: MultiOutputAdjointProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let adapter = AdjointToLeastSquares::new(problem);
        let eff_bounds = bounds.or_else(|| problem.bounds());
        let result = self.solve_with_workspace(&adapter, x0, eff_bounds, stop, ws)?;

        Ok((result, adapter.stats()))
    }

    /// Solve `problem` reusing `ws` for all SVD and residual scratch storage with
    /// zero inner-loop heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or evaluation failures.
    pub fn solve_with_workspace<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        bounds: Option<&Bounds>,
        stop: &S,
        ws: &mut GaussNewtonWorkspace,
    ) -> Result<OptimizationResult>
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

        let mut evaluations = 0usize;
        let mut jacobian_evaluations = 0usize;

        problem.eval_residuals(&ws.x, &mut ws.r)?;
        evaluations += 1;

        let mut cost = half_norm_sq(&ws.r);
        let mut trust_radius = self.options.initial_trust_radius;
        let mut lambda = 0.0_f64;
        let mut grad_norm = f64::INFINITY;
        let mut iterations = 0usize;
        let mut termination = TerminationReason::BudgetExhausted;

        while iterations < self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            if cost <= self.options.cost_tol {
                termination = TerminationReason::Converged;
                break;
            }

            if problem.has_jacobian() {
                problem.eval_jacobian(&ws.x, &mut ws.jac_row_major)?;
            } else {
                evaluations += central_diff_jacobian_into(
                    problem,
                    &ws.x,
                    &ws.r,
                    FdJacConfig {
                        bounds,
                        explicit_step: self.options.fd_step,
                    },
                    FdJacScratch {
                        work_x: &mut ws.x_trial,
                        r_hi: &mut ws.r_trial,
                        r_lo: &mut ws.r_fd_lo,
                    },
                    &mut ws.jac_row_major,
                )?;
            }

            jacobian_evaluations += 1;

            // Populate column-major Mat for SVD and compute gradient g = J^T r.
            ws.grad.fill(0.0);

            for i in 0..m {
                for j in 0..n {
                    let v = ws.jac_row_major[i * n + j];
                    ws.jac_mat[(i, j)] = v;
                    ws.grad[j] += v * ws.r[i];
                }
            }

            grad_norm = projected_grad_inf_norm(&ws.x, &ws.grad, bounds);

            if grad_norm <= self.options.grad_tol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            // Compute thin SVD ONCE per iteration, then evaluate damped Tikhonov steps
            // p(lambda) = sum_{i < rank} (sigma_i / (sigma_i^2 + lambda)) * (-u_i^T r) * v_i
            // in O(rank * n) flops with ZERO extra factorizations!
            let svd = ws
                .svd_ws
                .compute(
                    ws.jac_mat.view(),
                    SvdJob::Thin,
                    (Executor::Seq, MemStack::new(&mut ws.scratch)),
                )
                .map_err(|_| Error::LinearAlgebra("SVD factorization failed"))?;

            let eff_rtol = self.options.svd_rtol.max(svd.default_rtol());
            let rank = svd.numerical_rank(eff_rtol);

            if rank == 0 {
                termination = TerminationReason::Stalled;
                break;
            }

            let sigmas = svd.singular_values();
            let sigma_max = sigmas[0];
            let sigma_min_sq = sigmas[rank - 1] * sigmas[rank - 1];
            let u_view = svd.u();
            let v_view = svd.v();

            // Precompute ut_neg_r[i] = -u_i^T r for i in 0..rank (O(m * rank) once!).
            for i in 0..rank {
                let mut dot = 0.0_f64;

                for r_idx in 0..m {
                    dot += u_view[(r_idx, i)] * ws.r[r_idx];
                }

                ws.ut_neg_r[i] = -dot;
            }

            let mut accepted = false;
            let mut actual_step_inf = 0.0_f64;
            let mut trial_lambda = lambda;
            let mut attempts = 0usize;

            while attempts < 24 {
                attempts += 1;

                // Evaluate damped SVD step p(trial_lambda) in O(rank * n).
                for j in 0..n {
                    let mut acc = 0.0_f64;

                    for i in 0..rank {
                        let si = sigmas[i];
                        let weight = (si / (si * si + trial_lambda)) * ws.ut_neg_r[i];
                        acc += v_view[(j, i)] * weight;
                    }

                    ws.step_col[j] = acc;
                }

                let mut max_abs = 0.0_f64;

                for j in 0..n {
                    let v = ws.step_col[j];

                    if !v.is_finite() {
                        max_abs = f64::NAN;
                        break;
                    }

                    max_abs = max_abs.max(v.abs());
                }

                if !max_abs.is_finite() {
                    trial_lambda = if trial_lambda == 0.0 {
                        (1e-6 * sigma_max * sigma_max).max(1e-12)
                    } else {
                        trial_lambda * 10.0
                    };
                    continue;
                }

                let (scale, hit_clamp) = if max_abs > trust_radius && max_abs > 0.0 {
                    (trust_radius / max_abs, true)
                } else {
                    (1.0, false)
                };

                actual_step_inf = 0.0;

                for j in 0..n {
                    let raw = ws.x[j] + scale * ws.step_col[j];
                    let clamped = match bounds {
                        Some(b) => raw.clamp(b.lower()[j], b.upper()[j]),
                        None => raw,
                    };
                    ws.x_trial[j] = clamped;
                    actual_step_inf = actual_step_inf.max((clamped - ws.x[j]).abs());
                }

                if actual_step_inf <= self.options.step_tol {
                    break;
                }

                if problem.eval_residuals(&ws.x_trial, &mut ws.r_trial).is_ok() {
                    evaluations += 1;
                    let trial_cost = half_norm_sq(&ws.r_trial);

                    if trial_cost.is_finite() && trial_cost < cost {
                        let act_red = cost - trial_cost;
                        // Predicted reduction for damped SVD step (exact when unclamped).
                        let mut pred_red = 0.0_f64;

                        for i in 0..rank {
                            let si = sigmas[i];
                            let s2 = si * si;
                            let coeff = scale * s2 / (s2 + trial_lambda);
                            let u_i = ws.ut_neg_r[i];
                            pred_red += (coeff - 0.5 * coeff * coeff) * u_i * u_i;
                        }

                        ws.x.copy_from_slice(&ws.x_trial);
                        ws.r.copy_from_slice(&ws.r_trial);
                        cost = trial_cost;
                        accepted = true;

                        let rho = if pred_red > 1e-30 {
                            act_red / pred_red
                        } else {
                            1.0
                        };

                        if rho > 0.75 {
                            lambda = if rho > 0.9 || trial_lambda <= 1e-6 * sigma_max * sigma_max {
                                0.0
                            } else {
                                trial_lambda * 0.1
                            };

                            if hit_clamp {
                                trust_radius =
                                    (trust_radius * 2.0).min(self.options.max_trust_radius);
                            }
                        } else if rho > 0.25 {
                            lambda = trial_lambda * 0.5;
                        } else {
                            lambda = trial_lambda;
                        }

                        break;
                    }
                } else {
                    evaluations += 1;
                }

                // Increase Tikhonov damping smoothly to rotate step toward steepest descent!
                trial_lambda = if trial_lambda == 0.0 {
                    (1e-4 * sigma_min_sq)
                        .max(1e-8 * sigma_max * sigma_max)
                        .max(1e-12)
                } else {
                    trial_lambda * 4.0
                };

                if trial_lambda > 1e16 * (sigma_max * sigma_max).max(1.0) {
                    break;
                }
            }

            iterations += 1;

            if !accepted {
                if actual_step_inf <= self.options.step_tol {
                    termination = TerminationReason::StepTolerance;
                } else {
                    termination = TerminationReason::Stalled;
                }

                break;
            }
        }

        Ok(OptimizationResult {
            x: ws.x.clone(),
            value: cost,
            grad_norm,
            constraint_violation: 0.0,
            evaluations,
            gradient_evaluations: jacobian_evaluations,
            iterations,
            termination,
        })
    }
}
