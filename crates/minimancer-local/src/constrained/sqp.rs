//! Trust-Region Filter-Line-Search Sequential Quadratic Programming (`SqpSolver`)
//! with exact equality-manifold Lagrangian Hessian convexification, Powell-damped
//! BFGS fallback, Second-Order Correction (SOC), and elastic-relaxed convex QP
//! subproblems.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`, designed for
//! small- to medium-scale (`n <= 500`) tightly constrained nonlinear programs.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemBuffer, MemStack, Side, StackReq};
use gemmstone_dense::PivotedLdltWorkspace;
use gemmstone_matrix::{Col, Mat};
use minimancer_core::{
    AdjointEvalStats, AdjointToConstrainedProblem, ConstrainedProblem, Error,
    MultiOutputAdjointProblem, Result, SparseConstrainedProblem, StopSignal, TerminationReason,
};

pub use super::sqp_admm::SqpQpBackend;
use super::sqp_admm::{AUTO_ADMM_DIM_THRESHOLD, AdmmDenseQpCache, solve_sparse_sqp};
use super::{
    ConstrainedResult, DenseKktView, compute_dense_kkt, eval_eq_jac, eval_ineq_jac, eval_obj_grad,
    eval_obj_grad_fd_only, powell_bfgs_update_with_scratch, small_qp, small_sqp, validate_x0,
};

/// Configuration options for [`SqpSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SqpOptions {
    /// Target KKT optimality tolerance $\max(\text{primal}, \text{dual}, \text{comp}) \le \text{kkt\_tol}$ (default `1e-9`).
    pub kkt_tol: f64,
    /// Maximum major SQP iterations (default `250`).
    pub max_iterations: usize,
    /// Initial trust-region infinity-norm radius $\Delta_0 > 0$ (default `10.0`).
    pub initial_trust_radius: f64,
    /// Maximum trust-region radius $\Delta_{\max}$ (default `1e4`).
    pub max_trust_radius: f64,
    /// Minimum trust-region radius before stagnation exit (default `1e-12`).
    pub min_trust_radius: f64,
    /// Initial $L_1$ exact merit penalty weight $\rho_0 > 0$ (default `10.0`).
    pub initial_penalty: f64,
    /// Enable Second-Order Correction (SOC) against the Maratos effect (default `true`).
    pub use_soc: bool,
    /// Use exact analytical Lagrangian Hessian (convexified on the equality manifold when needed) when available (default `true`).
    pub use_exact_hessian: bool,
}

impl Default for SqpOptions {
    fn default() -> Self {
        Self {
            kkt_tol: 1e-9,
            max_iterations: 250,
            initial_trust_radius: 10.0,
            max_trust_radius: 1e4,
            min_trust_radius: 1e-12,
            initial_penalty: 10.0,
            use_soc: true,
            use_exact_hessian: true,
        }
    }
}

/// Filter entry `(theta, f)` for Fletcher–Leyffer filter acceptance.
#[derive(Clone, Copy, Debug)]
struct SqpFilterEntry {
    theta: f64,
    f: f64,
}

#[derive(Clone, Debug)]
struct SqpFilter {
    entries: Vec<SqpFilterEntry>,
    theta_max: f64,
}

impl SqpFilter {
    fn new(theta_0: f64) -> Self {
        Self {
            entries: Vec::new(),
            theta_max: (1e4 * theta_0.max(1.0)).max(1e4),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn is_acceptable(&self, theta: f64, f: f64) -> bool {
        const GAMMA: f64 = 1e-5;

        if !theta.is_finite() || !f.is_finite() || theta > self.theta_max {
            return false;
        }

        for e in &self.entries {
            if theta > (1.0 - GAMMA) * e.theta && f > e.f - GAMMA * e.theta {
                return false;
            }
        }

        true
    }

    fn add(&mut self, theta: f64, f: f64) {
        const GAMMA: f64 = 1e-5;
        let t_cut = (1.0 - GAMMA) * theta;
        let f_cut = f - GAMMA * theta;

        self.entries.retain(|e| !(e.theta >= t_cut && e.f >= f_cut));
        self.entries.push(SqpFilterEntry { theta, f });
    }
}

/// Trust-Region Filter-Line-Search Sequential Quadratic Programming solver.
#[derive(Clone, Copy, Debug)]
pub struct SqpSolver {
    options: SqpOptions,
    qp_backend: SqpQpBackend,
}

impl SqpSolver {
    /// Create a new [`SqpSolver`] with the specified [`SqpOptions`] and
    /// [`SqpQpBackend::Auto`].
    #[inline]
    #[must_use]
    pub const fn new(options: SqpOptions) -> Self {
        Self {
            options,
            qp_backend: SqpQpBackend::Auto,
        }
    }

    /// Select the QP subproblem solver backend ([`SqpQpBackend::Auto`],
    /// [`SqpQpBackend::DenseIp`], or [`SqpQpBackend::Admm`]).
    #[inline]
    #[must_use]
    pub const fn with_qp_backend(mut self, backend: SqpQpBackend) -> Self {
        self.qp_backend = backend;
        self
    }

    /// Return the configured [`SqpQpBackend`].
    #[inline]
    #[must_use]
    pub const fn qp_backend(&self) -> SqpQpBackend {
        self.qp_backend
    }

    /// Solve a large-scale [`SparseConstrainedProblem`] in $O(\text{nnz})$ memory
    /// using a single cached, warm-started sparse [`minimancer_conic::AdmmQpWorkspace`]
    /// (zero dense $n \times n$ matrices and zero symbolic re-analysis across SQP iterations).
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, non-finite inputs, or unrecoverable sparse
    /// KKT/QP linear algebra failures.
    pub fn solve_sparse<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: SparseConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        solve_sparse_sqp(&self.options, problem, x0, stop)
    }

    /// Solve a [`MultiOutputAdjointProblem`] directly as a constrained nonlinear
    /// program (`outputs[0]` = objective, next `num_equalities` = $h(x) = 0$,
    /// remaining `num_inequalities` = $g(x) \le 0$) using exact adjoint
    /// gradients and Jacobians (zero finite-difference fallback), returning
    /// exact [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects mismatched output counts, invalid starting points, or
    /// unrecoverable linear algebra failures.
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

    /// Solve a general nonlinear [`ConstrainedProblem`] starting from `x0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, non-finite inputs, or unrecoverable linear algebra failures.
    #[allow(clippy::too_many_lines)]
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: ConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        validate_x0(n, x0)?;

        if self.qp_backend == SqpQpBackend::Auto
            && n <= small_qp::SMALL_N
            && m_h + m_g <= small_qp::SMALL_M
        {
            return small_sqp::solve_small(&self.options, problem, x0, stop);
        }

        let use_admm = match self.qp_backend {
            SqpQpBackend::Admm => true,
            SqpQpBackend::DenseIp => false,
            SqpQpBackend::Auto => {
                n > AUTO_ADMM_DIM_THRESHOLD || m_h + m_g > AUTO_ADMM_DIM_THRESHOLD
            }
        };

        let bounds = problem.bounds();
        let kkt_tol = self.options.kkt_tol.max(1e-14);
        let analytic_derivs = problem.has_analytic_derivatives();

        // Project x0 into box bounds if provided.
        let mut x = x0.to_vec();

        if let Some(b) = bounds {
            b.project_into(&mut x);
        }

        let mut eval_count = 0_usize;
        let mut grad_count = 0_usize;

        let mut grad = vec![0.0_f64; n];
        let mut h = vec![0.0_f64; m_h];
        let mut g = vec![0.0_f64; m_g];
        let mut jh = vec![0.0_f64; m_h * n];
        let mut jg = vec![0.0_f64; m_g * n];

        let mut f_val = if analytic_derivs {
            eval_count += 1;
            grad_count += 1;
            let f0 = problem.eval_all_values_and_obj_grad(&x, &mut grad, &mut h, &mut g)?;

            if m_h > 0 || m_g > 0 {
                problem.eval_constraint_jacobians(&x, &mut jh, &mut jg)?;
            }

            f0
        } else {
            let f0 = eval_obj_grad(problem, &x, &mut grad, &mut eval_count, &mut grad_count)?;

            if m_h > 0 {
                problem.eval_equalities(&x, &mut h)?;
                eval_eq_jac(problem, &x, &mut jh, &mut eval_count)?;
            }

            if m_g > 0 {
                problem.eval_inequalities(&x, &mut g)?;
                eval_ineq_jac(problem, &x, &mut jg, &mut eval_count)?;
            }

            f0
        };

        let mut lambda_h = vec![0.0_f64; m_h];
        let mut lambda_g = vec![0.0_f64; m_g];
        let mut z_l = vec![0.0_f64; n];
        let mut z_u = vec![0.0_f64; n];

        // Dense SPD BFGS Hessian initialized to identity.
        let mut b_mat = vec![0.0_f64; n * n];

        for i in 0..n {
            b_mat[i * n + i] = 1.0;
        }

        // Pre-allocate all per-iteration workspaces once.
        let mut exact_h_buf = vec![0.0_f64; n * n];
        let mut hess_conv = HessianConvexifier::new(n, m_h);
        let mut qp_ws = if use_admm {
            None
        } else {
            Some(ConvexQpWorkspace::new(n, m_h, m_g))
        };
        let mut admm_ws = if use_admm {
            Some(AdmmDenseQpCache::new(n, m_h, m_g, kkt_tol))
        } else {
            None
        };

        let mut d_lower = vec![0.0_f64; n];
        let mut d_upper = vec![0.0_f64; n];
        let mut d_step = vec![0.0_f64; n];
        let mut qp_lh = vec![0.0_f64; m_h];
        let mut qp_lg = vec![0.0_f64; m_g];
        let mut qp_zl = vec![0.0_f64; n];
        let mut qp_zu = vec![0.0_f64; n];

        let mut x_trial = vec![0.0_f64; n];
        let mut h_trial = vec![0.0_f64; m_h];
        let mut g_trial = vec![0.0_f64; m_g];
        let mut h_soc = vec![0.0_f64; m_h];
        let mut g_soc = vec![0.0_f64; m_g];
        let mut grad_new = vec![0.0_f64; n];
        let mut jh_new = vec![0.0_f64; m_h * n];
        let mut jg_new = vec![0.0_f64; m_g * n];

        let mut s_step = vec![0.0_f64; n];
        let mut y_lag = vec![0.0_f64; n];
        let mut bfgs_bs = vec![0.0_f64; n];
        let mut bfgs_r = vec![0.0_f64; n];

        let mut trust_radius = self.options.initial_trust_radius.max(1e-3);
        let mut penalty = self.options.initial_penalty.max(1.0);
        let theta_0 = sqp_violation_l1(&h, &g);
        let mut filter = SqpFilter::new(theta_0);

        let mut termination = TerminationReason::BudgetExhausted;
        let mut iterations = 0_usize;

        for iter in 0..self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            iterations = iter;

            let (p_feas, d_feas, comp) = compute_dense_kkt(DenseKktView {
                x: &x,
                grad: &grad,
                h: &h,
                g: &g,
                jh: &jh,
                jg: &jg,
                lambda_h: &lambda_h,
                lambda_g: &lambda_g,
                z_l: &z_l,
                z_u: &z_u,
                bounds,
            });
            let kkt = p_feas.max(d_feas).max(comp);

            if kkt <= kkt_tol {
                termination = TerminationReason::Converged;
                break;
            }

            // Select QP Hessian and linear term:
            // 1. If exact Lagrangian Hessian is already SPD, use it directly.
            // 2. If indefinite on R^n but SPD on ker(J_h), apply exact equality-manifold
            //    augmented-Lagrangian convexification (H + gamma J_h^T W J_h, c + gamma J_h^T W h),
            //    which leaves the QP minimizer and multipliers invariant on J_h d + h = 0.
            // 3. Otherwise fall back to Powell-damped BFGS b_mat (strictly SPD, superlinear).
            let mut aug_gamma = 0.0_f64;
            let hess_mode = if self.options.use_exact_hessian
                && problem.has_lagrangian_hessian()
                && iter > 0
                && problem
                    .eval_lagrangian_hessian(&x, 1.0, &lambda_g, &lambda_h, &mut exact_h_buf)
                    .is_ok()
            {
                hess_conv.prepare(&mut exact_h_buf, &grad, &jh, &h)
            } else {
                HessianMode::FallbackBfgs
            };

            let (qp_hess, qp_c): (&[f64], &[f64]) = match hess_mode {
                HessianMode::ExactDirect => (&exact_h_buf, &grad),
                HessianMode::ExactAugmented { gamma } => {
                    aug_gamma = gamma;
                    (&hess_conv.h_aug, &hess_conv.c_aug)
                }
                HessianMode::FallbackBfgs => (&b_mat, &grad),
            };

            // Compute trust-region-intersected step bounds d_l <= d <= d_u.
            d_lower.fill(-trust_radius);
            d_upper.fill(trust_radius);

            if let Some(b) = bounds {
                let lo = b.lower();
                let hi = b.upper();

                for i in 0..n {
                    if lo[i].is_finite() {
                        d_lower[i] = d_lower[i].max(lo[i] - x[i]);
                    }

                    if hi[i].is_finite() {
                        d_upper[i] = d_upper[i].min(hi[i] - x[i]);
                    }

                    if d_lower[i] > d_upper[i] {
                        let mid = 0.5 * (d_lower[i] + d_upper[i]);
                        d_lower[i] = mid;
                        d_upper[i] = mid;
                    }
                }
            }

            // Solve trust-region convex QP subproblem (with elastic feasibility fallback).
            let mut used_elastic = false;
            let primary_ok = if let Some(admm) = admm_ws.as_mut() {
                matches!(
                    admm.solve_primary(qp_hess, qp_c, &jh, &h, &jg, &g, &d_lower, &d_upper, false),
                    Ok(true)
                )
            } else if let Some(dense_qp) = qp_ws.as_mut() {
                matches!(
                    dense_qp.solve_convex_qp(qp_hess, qp_c, &jh, &h, &jg, &g, &d_lower, &d_upper),
                    Ok(true)
                )
            } else {
                false
            };

            if primary_ok {
                if let Some(admm) = admm_ws.as_ref() {
                    d_step.copy_from_slice(&admm.d);
                    qp_lh.copy_from_slice(&admm.y_h);
                    qp_lg.copy_from_slice(&admm.y_g);
                } else if let Some(dense_qp) = qp_ws.as_ref() {
                    d_step.copy_from_slice(&dense_qp.d);
                    qp_lh.copy_from_slice(&dense_qp.y_h);
                    qp_lg.copy_from_slice(&dense_qp.y_g);
                }

                if aug_gamma > 0.0 {
                    hess_conv.unshift_lambda_h(&jh, &h, &d_step, aug_gamma, &mut qp_lh);
                }
            } else {
                used_elastic = true;
                aug_gamma = 0.0;

                if let Some(admm) = admm_ws.as_mut() {
                    admm.solve_elastic(
                        &b_mat,
                        &grad,
                        &jh,
                        &h,
                        &jg,
                        &g,
                        &d_lower,
                        &d_upper,
                        penalty.max(100.0),
                    )?;
                    d_step.copy_from_slice(&admm.d);
                    qp_lh.copy_from_slice(&admm.y_h);
                    qp_lg.copy_from_slice(&admm.y_g);
                } else {
                    let elastic = solve_elastic_qp(
                        ElasticQpData {
                            b_mat: &b_mat,
                            c_vec: &grad,
                            jh: &jh,
                            h: &h,
                            jg: &jg,
                            g: &g,
                            d_lower: &d_lower,
                            d_upper: &d_upper,
                        },
                        penalty.max(100.0),
                    )?;

                    d_step.copy_from_slice(&elastic.d);
                    qp_lh.copy_from_slice(&elastic.lambda_h);
                    qp_lg.copy_from_slice(&elastic.lambda_g);

                    if let Some(dense_qp) = qp_ws.as_mut() {
                        dense_qp.z_l.copy_from_slice(&elastic.z_l);
                        dense_qp.z_u.copy_from_slice(&elastic.z_u);
                    }
                }
            }

            let d_inf = d_step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            // Update multiplier estimates from QP solution (only for non-TR-clamped bounds).
            qp_zl.fill(0.0);
            qp_zu.fill(0.0);

            if let Some(b) = bounds {
                let lo = b.lower();
                let hi = b.upper();
                let (raw_zl, raw_zu): (&[f64], &[f64]) = if let Some(admm) = admm_ws.as_ref() {
                    (&admm.z_l, &admm.z_u)
                } else if let Some(dense_qp) = qp_ws.as_ref() {
                    (&dense_qp.z_l, &dense_qp.z_u)
                } else {
                    (&[], &[])
                };

                for i in 0..n {
                    if lo[i].is_finite() && (d_lower[i] - (lo[i] - x[i])).abs() < 1e-10 {
                        qp_zl[i] = raw_zl[i];
                    }

                    if hi[i].is_finite() && (d_upper[i] - (hi[i] - x[i])).abs() < 1e-10 {
                        qp_zu[i] = raw_zu[i];
                    }
                }
            }

            // Check KKT immediately with fresh QP multipliers.
            let (p2, d2, c2) = compute_dense_kkt(DenseKktView {
                x: &x,
                grad: &grad,
                h: &h,
                g: &g,
                jh: &jh,
                jg: &jg,
                lambda_h: &qp_lh,
                lambda_g: &qp_lg,
                z_l: &qp_zl,
                z_u: &qp_zu,
                bounds,
            });

            if p2.max(d2).max(c2) <= kkt_tol {
                lambda_h.copy_from_slice(&qp_lh);
                lambda_g.copy_from_slice(&qp_lg);
                z_l.copy_from_slice(&qp_zl);
                z_u.copy_from_slice(&qp_zu);
                termination = TerminationReason::Converged;
                break;
            }

            if d_inf <= 1e-14 {
                lambda_h.copy_from_slice(&qp_lh);
                lambda_g.copy_from_slice(&qp_lg);
                z_l.copy_from_slice(&qp_zl);
                z_u.copy_from_slice(&qp_zu);
                termination = TerminationReason::StepTolerance;
                break;
            }

            // Update L1 merit penalty weight rho >= ||lambda||_inf + 1.
            let lam_max = qp_lh
                .iter()
                .chain(qp_lg.iter())
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            if penalty < lam_max + 1.0 {
                penalty = (1.5 * lam_max + 1.0).min(1e8);
            }

            let theta_cur = sqp_violation_l1(&h, &g);
            let merit_cur = f_val + penalty * theta_cur;
            let grad_d: f64 = grad
                .iter()
                .zip(d_step.iter())
                .map(|(&gi, &di)| gi * di)
                .sum();

            let theta_lin = if used_elastic {
                linearized_violation_l1(&jh, &h, &jg, &g, &d_step)
            } else {
                0.0
            };
            let d_merit = grad_d + penalty * (theta_lin - theta_cur);

            // Filter + L1 merit backtracking line search (+ Second-Order Correction).
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut f_new = f_val;
            let mut have_grad_new = false;
            let mut tried_soc = false;

            for ls in 0..20 {
                for i in 0..n {
                    x_trial[i] = x[i] + alpha * d_step[i];
                }

                if let Some(b) = bounds {
                    b.project_into(&mut x_trial);
                }

                // On the full unit step with analytic derivatives, fuse f + grad + constraints
                // into a single callback so accepted full steps reuse one forward solve.
                let use_fused_grad = ls == 0 && analytic_derivs;
                let obj_res = if use_fused_grad {
                    eval_count += 1;
                    grad_count += 1;
                    problem.eval_all_values_and_obj_grad(
                        &x_trial,
                        &mut grad_new,
                        &mut h_trial,
                        &mut g_trial,
                    )
                } else {
                    eval_count += 1;
                    problem.eval_all_values(&x_trial, &mut h_trial, &mut g_trial)
                };

                let eval_ok = match obj_res {
                    Ok(fv) if fv.is_finite() => {
                        let grad_ok = !use_fused_grad || grad_new.iter().all(|v| v.is_finite());

                        if grad_ok
                            && h_trial.iter().all(|v| v.is_finite())
                            && g_trial.iter().all(|v| v.is_finite())
                        {
                            f_new = fv;
                            have_grad_new = use_fused_grad;
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                };

                if !eval_ok {
                    have_grad_new = false;
                    alpha *= 0.5;
                    continue;
                }

                let theta_new = sqp_violation_l1(&h_trial, &g_trial);
                let merit_new = f_new + penalty * theta_new;

                let merit_ok = merit_new <= merit_cur + 1e-4 * alpha * d_merit.min(-1e-14 * d_inf);
                let filter_ok = filter.is_acceptable(theta_new, f_new)
                    && (theta_new <= (1.0 - 1e-5) * theta_cur
                        || (theta_cur <= 1e-6
                            && grad_d < 0.0
                            && f_new <= f_val + 1e-4 * alpha * grad_d)
                        || f_new <= f_val - 1e-5 * theta_cur);

                if merit_ok || filter_ok {
                    if !merit_ok {
                        filter.add(theta_cur, f_val);
                    }

                    accepted = true;
                    break;
                }

                // Second-Order Correction (SOC) against the Maratos effect when alpha == 1 fails.
                if self.options.use_soc
                    && !tried_soc
                    && ls == 0
                    && (m_h > 0 || m_g > 0)
                    && theta_new > theta_cur
                {
                    tried_soc = true;

                    for i in 0..m_h {
                        let mut jd = 0.0;

                        for j in 0..n {
                            jd += jh[i * n + j] * d_step[j];
                        }

                        h_soc[i] = h_trial[i] - jd;
                    }

                    for i in 0..m_g {
                        let mut jd = 0.0;

                        for j in 0..n {
                            jd += jg[i * n + j] * d_step[j];
                        }

                        g_soc[i] = g_trial[i] - jd;
                    }

                    let (soc_hess, soc_c): (&[f64], &[f64]) = if aug_gamma > 0.0 {
                        hess_conv.build_soc_c(&grad, &jh, &h_soc, aug_gamma);
                        (&hess_conv.h_aug, &hess_conv.c_soc)
                    } else if matches!(hess_mode, HessianMode::ExactDirect) {
                        (&exact_h_buf, &grad)
                    } else {
                        (&b_mat, &grad)
                    };

                    let soc_ok = if let Some(admm) = admm_ws.as_mut() {
                        matches!(
                            admm.solve_primary(
                                soc_hess, soc_c, &jh, &h_soc, &jg, &g_soc, &d_lower, &d_upper, true
                            ),
                            Ok(true)
                        )
                    } else if let Some(dense_qp) = qp_ws.as_mut() {
                        matches!(
                            dense_qp.solve_convex_qp(
                                soc_hess, soc_c, &jh, &h_soc, &jg, &g_soc, &d_lower, &d_upper
                            ),
                            Ok(true)
                        )
                    } else {
                        false
                    };

                    if soc_ok {
                        let d_soc: &[f64] = if let Some(admm) = admm_ws.as_ref() {
                            &admm.d
                        } else if let Some(dense_qp) = qp_ws.as_ref() {
                            &dense_qp.d
                        } else {
                            &d_step
                        };

                        for i in 0..n {
                            x_trial[i] = x[i] + d_soc[i];
                        }

                        if let Some(b) = bounds {
                            b.project_into(&mut x_trial);
                        }

                        if let Ok(fv) =
                            problem.eval_all_values(&x_trial, &mut h_trial, &mut g_trial)
                            && fv.is_finite()
                            && h_trial.iter().all(|v| v.is_finite())
                            && g_trial.iter().all(|v| v.is_finite())
                        {
                            eval_count += 1;
                            let t_soc = sqp_violation_l1(&h_trial, &g_trial);
                            let m_soc = fv + penalty * t_soc;

                            if m_soc <= merit_cur + 1e-4 * d_merit.min(0.0)
                                || (filter.is_acceptable(t_soc, fv)
                                    && (t_soc <= (1.0 - 1e-5) * theta_cur
                                        || fv <= f_val - 1e-5 * theta_cur))
                            {
                                f_new = fv;
                                have_grad_new = false;
                                accepted = true;
                                break;
                            }
                        }
                    }
                }

                have_grad_new = false;
                alpha *= 0.5;
            }

            if !accepted {
                // Shrink trust region and retry; clear filter once if trust region gets tight.
                trust_radius *= 0.25;
                filter.clear();

                if trust_radius < self.options.min_trust_radius {
                    termination = TerminationReason::Stalled;
                    break;
                }

                continue;
            }

            // Expand trust region when full step accepted smoothly, else gently adapt.
            if (alpha - 1.0).abs() < 1e-12 && d_inf >= 0.8 * trust_radius {
                trust_radius = (trust_radius * 2.0).min(self.options.max_trust_radius);
            } else if alpha < 0.25 {
                trust_radius = (trust_radius * 0.5).max(self.options.min_trust_radius);
            }

            // Evaluate derivatives at the accepted point x_trial without duplicating f(x_trial).
            if have_grad_new {
                f_val = f_new;
            } else if analytic_derivs {
                f_val = eval_obj_grad(
                    problem,
                    &x_trial,
                    &mut grad_new,
                    &mut eval_count,
                    &mut grad_count,
                )?;
            } else {
                f_val = f_new;
                eval_obj_grad_fd_only(
                    problem,
                    &x_trial,
                    &mut grad_new,
                    &mut eval_count,
                    &mut grad_count,
                )?;
            }

            if analytic_derivs {
                if m_h > 0 || m_g > 0 {
                    problem.eval_constraint_jacobians(&x_trial, &mut jh_new, &mut jg_new)?;
                }
            } else {
                if m_h > 0 {
                    eval_eq_jac(problem, &x_trial, &mut jh_new, &mut eval_count)?;
                }

                if m_g > 0 {
                    eval_ineq_jac(problem, &x_trial, &mut jg_new, &mut eval_count)?;
                }
            }

            // Smooth multiplier update.
            for i in 0..m_h {
                lambda_h[i] += alpha * (qp_lh[i] - lambda_h[i]);
            }

            for i in 0..m_g {
                lambda_g[i] = (lambda_g[i] + alpha * (qp_lg[i] - lambda_g[i])).max(0.0);
            }

            for i in 0..n {
                z_l[i] = (z_l[i] + alpha * (qp_zl[i] - z_l[i])).max(0.0);
                z_u[i] = (z_u[i] + alpha * (qp_zu[i] - z_u[i])).max(0.0);
            }

            // Powell-damped BFGS Lagrangian Hessian update.
            for j in 0..n {
                s_step[j] = x_trial[j] - x[j];
                let mut dl_old = grad[j];
                let mut dl_new = grad_new[j];

                for i in 0..m_h {
                    dl_old += jh[i * n + j] * lambda_h[i];
                    dl_new += jh_new[i * n + j] * lambda_h[i];
                }

                for i in 0..m_g {
                    dl_old += jg[i * n + j] * lambda_g[i];
                    dl_new += jg_new[i * n + j] * lambda_g[i];
                }

                y_lag[j] = dl_new - dl_old;
            }

            powell_bfgs_update_with_scratch(
                &mut b_mat,
                n,
                &s_step,
                &y_lag,
                &mut bfgs_bs,
                &mut bfgs_r,
            );

            // Commit iterate.
            x.copy_from_slice(&x_trial);
            grad.copy_from_slice(&grad_new);

            if m_h > 0 {
                h.copy_from_slice(&h_trial);
                jh.copy_from_slice(&jh_new);
            }

            if m_g > 0 {
                g.copy_from_slice(&g_trial);
                jg.copy_from_slice(&jg_new);
            }
        }

        let (p_feas, d_feas, comp) = compute_dense_kkt(DenseKktView {
            x: &x,
            grad: &grad,
            h: &h,
            g: &g,
            jh: &jh,
            jg: &jg,
            lambda_h: &lambda_h,
            lambda_g: &lambda_g,
            z_l: &z_l,
            z_u: &z_u,
            bounds,
        });

        Ok(ConstrainedResult {
            x,
            value: f_val,
            lambda_g,
            lambda_h,
            z_lower: z_l,
            z_upper: z_u,
            primal_feasibility: p_feas,
            dual_feasibility: d_feas,
            complementarity: comp,
            kkt_residual: p_feas.max(d_feas).max(comp),
            evaluations: eval_count,
            gradient_evaluations: grad_count,
            iterations,
            termination,
        })
    }
}

pub(super) fn sqp_violation_l1(h: &[f64], g: &[f64]) -> f64 {
    let mut v = 0.0_f64;

    for &hv in h {
        v += hv.abs();
    }

    for &gv in g {
        v += gv.max(0.0);
    }

    v
}

pub(super) fn linearized_violation_l1(
    jh: &[f64],
    h: &[f64],
    jg: &[f64],
    g: &[f64],
    d: &[f64],
) -> f64 {
    let n = d.len();
    let mut v = 0.0_f64;

    for (i, &hi) in h.iter().enumerate() {
        let mut acc = hi;

        for j in 0..n {
            acc += jh[i * n + j] * d[j];
        }

        v += acc.abs();
    }

    for (i, &gi) in g.iter().enumerate() {
        let mut acc = gi;

        for j in 0..n {
            acc += jg[i * n + j] * d[j];
        }

        v += acc.max(0.0);
    }

    v
}

#[derive(Clone, Copy, Debug)]
enum HessianMode {
    ExactDirect,
    ExactAugmented { gamma: f64 },
    FallbackBfgs,
}

/// Reusable zero-allocation exact-Hessian SPD verifier and equality-manifold
/// augmented-Lagrangian convexifier.
struct HessianConvexifier {
    n: usize,
    mat: Mat<f64>,
    ldlt: PivotedLdltWorkspace,
    scratch: MemBuffer,
    eq_inv_n2: Vec<f64>,
    h_aug: Vec<f64>,
    c_aug: Vec<f64>,
    c_soc: Vec<f64>,
}

impl HessianConvexifier {
    fn new(n: usize, m_h: usize) -> Self {
        Self {
            n,
            mat: Mat::zeros(n, n),
            ldlt: PivotedLdltWorkspace::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
            eq_inv_n2: vec![0.0_f64; m_h],
            h_aug: vec![0.0_f64; n * n],
            c_aug: vec![0.0_f64; n],
            c_soc: vec![0.0_f64; n],
        }
    }

    fn is_strictly_spd(&mut self, sym_flat: &[f64]) -> bool {
        let n = self.n;

        for r in 0..n {
            for c in 0..=r {
                self.mat[(r, c)] = sym_flat[r * n + c];
            }
        }

        if let Ok(fac) = self.ldlt.factor(
            self.mat.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut self.scratch)),
        ) {
            let inrt = fac.inertia();
            inrt.positive == n && inrt.negative == 0
        } else {
            false
        }
    }

    fn prepare(&mut self, h_exact: &mut [f64], grad: &[f64], jh: &[f64], h: &[f64]) -> HessianMode {
        const GAMMA_MULTS: [f64; 8] = [0.5, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0, 8192.0];

        let n = self.n;
        let m_h = h.len();
        let mut h_scale = 1.0_f64;

        for r in 0..n {
            for c in 0..=r {
                let v = 0.5 * (h_exact[r * n + c] + h_exact[c * n + r]);

                if !v.is_finite() {
                    return HessianMode::FallbackBfgs;
                }

                h_exact[r * n + c] = v;
                h_exact[c * n + r] = v;
                h_scale = h_scale.max(v.abs());
            }
        }

        if self.is_strictly_spd(h_exact) {
            return HessianMode::ExactDirect;
        }

        if m_h == 0 {
            return HessianMode::FallbackBfgs;
        }

        let mut any_eq = false;

        for i in 0..m_h {
            let mut n2 = 0.0_f64;

            for j in 0..n {
                let v = jh[i * n + j];
                n2 += v * v;
            }

            if n2 > 1e-24 && n2.is_finite() {
                self.eq_inv_n2[i] = 1.0 / n2;
                any_eq = true;
            } else {
                self.eq_inv_n2[i] = 0.0;
            }
        }

        if !any_eq {
            return HessianMode::FallbackBfgs;
        }

        for &mult in &GAMMA_MULTS {
            let gamma = mult * h_scale;

            for r in 0..n {
                for c in 0..=r {
                    let mut aug = h_exact[r * n + c];

                    for i in 0..m_h {
                        let w = self.eq_inv_n2[i];

                        if w > 0.0 {
                            aug += gamma * w * jh[i * n + r] * jh[i * n + c];
                        }
                    }

                    self.h_aug[r * n + c] = aug;
                    self.h_aug[c * n + r] = aug;
                    self.mat[(r, c)] = aug;
                }
            }

            if let Ok(fac) = self.ldlt.factor(
                self.mat.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut self.scratch)),
            ) {
                let inrt = fac.inertia();

                if inrt.positive == n && inrt.negative == 0 {
                    Self::build_aug_c(&mut self.c_aug, grad, jh, h, &self.eq_inv_n2, gamma);
                    return HessianMode::ExactAugmented { gamma };
                }
            }
        }

        HessianMode::FallbackBfgs
    }

    fn build_aug_c(
        out: &mut [f64],
        grad: &[f64],
        jh: &[f64],
        h: &[f64],
        eq_inv_n2: &[f64],
        gamma: f64,
    ) {
        let n = grad.len();
        out.copy_from_slice(grad);

        for (i, (&hi, &w)) in h.iter().zip(eq_inv_n2.iter()).enumerate() {
            if w > 0.0 {
                let scale = gamma * w * hi;

                for j in 0..n {
                    out[j] += scale * jh[i * n + j];
                }
            }
        }
    }

    fn build_soc_c(&mut self, grad: &[f64], jh: &[f64], h_soc: &[f64], gamma: f64) {
        Self::build_aug_c(&mut self.c_soc, grad, jh, h_soc, &self.eq_inv_n2, gamma);
    }

    fn unshift_lambda_h(&self, jh: &[f64], h: &[f64], d: &[f64], gamma: f64, lambda_h: &mut [f64]) {
        let n = d.len();

        for (i, (&hi, &w)) in h.iter().zip(self.eq_inv_n2.iter()).enumerate() {
            if w > 0.0 {
                let mut res = hi;

                for j in 0..n {
                    res += jh[i * n + j] * d[j];
                }

                lambda_h[i] += gamma * w * res;
            }
        }
    }
}

/// Solution of an elastic fallback QP subproblem.
pub(super) struct QpSolution {
    pub(super) d: Vec<f64>,
    pub(super) lambda_h: Vec<f64>,
    pub(super) lambda_g: Vec<f64>,
    pub(super) z_l: Vec<f64>,
    pub(super) z_u: Vec<f64>,
}

/// Reusable zero-allocation workspace for solving strictly convex dense QPs via
/// Mehrotra primal-dual interior-point using `gemmstone_dense::PivotedLdltWorkspace`.
pub(super) struct ConvexQpWorkspace {
    kkt: Mat<f64>,
    rhs: Col<f64>,
    ldlt: PivotedLdltWorkspace,
    scratch: MemBuffer,
    has_l: Vec<bool>,
    has_u: Vec<bool>,
    is_fixed: Vec<bool>,
    pub(super) d: Vec<f64>,
    s: Vec<f64>,
    pub(super) y_h: Vec<f64>,
    pub(super) y_g: Vec<f64>,
    pub(super) z_l: Vec<f64>,
    pub(super) z_u: Vec<f64>,
    bd: Vec<f64>,
    res_h: Vec<f64>,
    res_g: Vec<f64>,
    jt_y: Vec<f64>,
    dd: Vec<f64>,
    dy_h: Vec<f64>,
    dy_g: Vec<f64>,
    ds: Vec<f64>,
    dz_l: Vec<f64>,
    dz_u: Vec<f64>,
    dd_c: Vec<f64>,
    dz_l_c: Vec<f64>,
    dz_u_c: Vec<f64>,
    dy_g_c: Vec<f64>,
    ds_c: Vec<f64>,
}

impl ConvexQpWorkspace {
    pub(super) fn new(n: usize, m_h: usize, m_g: usize) -> Self {
        let dim = n + m_h + m_g;

        Self {
            kkt: Mat::zeros(dim, dim),
            rhs: Col::zeros(dim),
            ldlt: PivotedLdltWorkspace::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
            has_l: vec![false; n],
            has_u: vec![false; n],
            is_fixed: vec![false; n],
            d: vec![0.0_f64; n],
            s: vec![0.0_f64; m_g],
            y_h: vec![0.0_f64; m_h],
            y_g: vec![0.0_f64; m_g],
            z_l: vec![0.0_f64; n],
            z_u: vec![0.0_f64; n],
            bd: vec![0.0_f64; n],
            res_h: vec![0.0_f64; m_h],
            res_g: vec![0.0_f64; m_g],
            jt_y: vec![0.0_f64; n],
            dd: vec![0.0_f64; n],
            dy_h: vec![0.0_f64; m_h],
            dy_g: vec![0.0_f64; m_g],
            ds: vec![0.0_f64; m_g],
            dz_l: vec![0.0_f64; n],
            dz_u: vec![0.0_f64; n],
            dd_c: vec![0.0_f64; n],
            dz_l_c: vec![0.0_f64; n],
            dz_u_c: vec![0.0_f64; n],
            dy_g_c: vec![0.0_f64; m_g],
            ds_c: vec![0.0_f64; m_g],
        }
    }

    /// Solve $\min \frac{1}{2} d^\top B d + c^\top d$ s.t. $J_h d + h = 0$,
    /// $J_g d + g \le 0$, $d_L \le d \le d_U$ via Mehrotra predictor–corrector.
    ///
    /// Returns `Ok(true)` if feasible; primal and dual solutions reside in
    /// `self.d`, `self.y_h`, `self.y_g`, `self.z_l`, `self.z_u`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn solve_convex_qp(
        &mut self,
        b_mat: &[f64],
        c_vec: &[f64],
        jh: &[f64],
        h: &[f64],
        jg: &[f64],
        g: &[f64],
        d_lower: &[f64],
        d_upper: &[f64],
    ) -> Result<bool> {
        let n = c_vec.len();
        let m_h = h.len();
        let m_g = g.len();
        let m = m_h + m_g;
        let kkt_dim = n + m;

        if self.kkt.nrows() != kkt_dim {
            self.kkt = Mat::zeros(kkt_dim, kkt_dim);
            self.rhs = Col::zeros(kkt_dim);
        }

        for i in 0..n {
            if d_lower[i].is_finite()
                && d_upper[i].is_finite()
                && (d_upper[i] - d_lower[i]).abs() <= 1e-14
            {
                self.is_fixed[i] = true;
                self.has_l[i] = false;
                self.has_u[i] = false;
            } else {
                self.is_fixed[i] = false;
                self.has_l[i] = d_lower[i].is_finite();
                self.has_u[i] = d_upper[i].is_finite();
            }
        }

        // Start strictly interior to [d_lower, d_upper].
        for i in 0..n {
            if self.is_fixed[i] {
                self.d[i] = d_lower[i];
            } else if self.has_l[i] && self.has_u[i] {
                self.d[i] = 0.5 * (d_lower[i] + d_upper[i]);
            } else if self.has_l[i] {
                self.d[i] = d_lower[i] + 1.0;
            } else if self.has_u[i] {
                self.d[i] = d_upper[i] - 1.0;
            } else {
                self.d[i] = 0.0;
            }

            self.z_l[i] = if self.has_l[i] { 1.0 } else { 0.0 };
            self.z_u[i] = if self.has_u[i] { 1.0 } else { 0.0 };
        }

        self.s.fill(1.0);
        self.y_h.fill(0.0);
        self.y_g.fill(1.0);

        let p_scale = h
            .iter()
            .chain(g.iter())
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let d_scale = c_vec.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let p_tol = 1e-11 * (1.0 + p_scale);
        let d_tol = 1e-11 * (1.0 + d_scale);

        let mut feasible = false;

        for _iter in 0..50 {
            // Compute residuals.
            for i in 0..n {
                let mut acc = 0.0;

                for j in 0..n {
                    acc += b_mat[i * n + j] * self.d[j];
                }

                self.bd[i] = acc;
            }

            let mut p_res = 0.0_f64;

            for i in 0..m_h {
                let mut v = h[i];

                for j in 0..n {
                    v += jh[i * n + j] * self.d[j];
                }

                self.res_h[i] = v;
                p_res = p_res.max(v.abs());
            }

            for i in 0..m_g {
                let mut v = g[i];

                for j in 0..n {
                    v += jg[i * n + j] * self.d[j];
                }

                self.res_g[i] = v;
                p_res = p_res.max((v + self.s[i]).abs());
            }

            self.jt_y.fill(0.0);

            for i in 0..m_h {
                let yi = self.y_h[i];

                for j in 0..n {
                    self.jt_y[j] += jh[i * n + j] * yi;
                }
            }

            for i in 0..m_g {
                let yi = self.y_g[i];

                for j in 0..n {
                    self.jt_y[j] += jg[i * n + j] * yi;
                }
            }

            let mut d_res = 0.0_f64;

            for i in 0..n {
                if !self.is_fixed[i] {
                    let r =
                        (self.bd[i] + c_vec[i] + self.jt_y[i] - self.z_l[i] + self.z_u[i]).abs();
                    d_res = d_res.max(r);
                }
            }

            let mut mu_sum = 0.0_f64;
            let mut n_comp = 0_usize;

            for j in 0..m_g {
                mu_sum += self.s[j] * self.y_g[j];
                n_comp += 1;
            }

            for i in 0..n {
                if self.has_l[i] {
                    mu_sum += (self.d[i] - d_lower[i]) * self.z_l[i];
                    n_comp += 1;
                }

                if self.has_u[i] {
                    mu_sum += (d_upper[i] - self.d[i]) * self.z_u[i];
                    n_comp += 1;
                }
            }

            let mu_cur = if n_comp > 0 {
                mu_sum / (n_comp as f64)
            } else {
                0.0
            };

            if p_res <= p_tol && d_res <= d_tol && mu_cur <= 1e-11 {
                feasible = true;
                break;
            }

            // Assemble lower triangle of condensed KKT matrix (`Side::Lower` only reads r >= c).
            for r in 0..n {
                for c in 0..=r {
                    self.kkt[(r, c)] = b_mat[r * n + c];
                }

                if self.is_fixed[r] {
                    self.kkt[(r, r)] += 1e30;
                } else {
                    let mut diag = 1e-12;

                    if self.has_l[r] {
                        diag += self.z_l[r] / (self.d[r] - d_lower[r]).max(1e-16);
                    }

                    if self.has_u[r] {
                        diag += self.z_u[r] / (d_upper[r] - self.d[r]).max(1e-16);
                    }

                    self.kkt[(r, r)] += diag.min(1e20);
                }
            }

            for i in 0..m_h {
                let row = n + i;

                for j in 0..n {
                    self.kkt[(row, j)] = jh[i * n + j];
                }

                for c in n..row {
                    self.kkt[(row, c)] = 0.0;
                }

                self.kkt[(row, row)] = -1e-12;
            }

            for i in 0..m_g {
                let row = n + m_h + i;

                for j in 0..n {
                    self.kkt[(row, j)] = jg[i * n + j];
                }

                for c in n..row {
                    self.kkt[(row, c)] = 0.0;
                }

                self.kkt[(row, row)] =
                    -(self.s[i] / self.y_g[i].max(1e-16)).clamp(1e-16, 1e20) - 1e-12;
            }

            let Ok(factor) = self.ldlt.factor(
                self.kkt.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut self.scratch)),
            ) else {
                return Ok(false);
            };

            // 1. Affine predictor step (mu = 0).
            for i in 0..n {
                self.rhs[i] = if self.is_fixed[i] {
                    0.0
                } else {
                    -(self.bd[i] + c_vec[i] + self.jt_y[i])
                };
            }

            for i in 0..m_h {
                self.rhs[n + i] = -self.res_h[i];
            }

            for i in 0..m_g {
                self.rhs[n + m_h + i] = -self.res_g[i];
            }

            if factor
                .solve_in_place(self.rhs.view_mut().into_matrix())
                .is_err()
            {
                break;
            }

            for i in 0..n {
                self.dd[i] = if self.is_fixed[i] { 0.0 } else { self.rhs[i] };
                self.dz_l[i] = if self.has_l[i] {
                    -self.z_l[i] - self.z_l[i] * self.dd[i] / (self.d[i] - d_lower[i]).max(1e-16)
                } else {
                    0.0
                };
                self.dz_u[i] = if self.has_u[i] {
                    -self.z_u[i] + self.z_u[i] * self.dd[i] / (d_upper[i] - self.d[i]).max(1e-16)
                } else {
                    0.0
                };
            }

            for i in 0..m_h {
                self.dy_h[i] = self.rhs[n + i];
            }

            for i in 0..m_g {
                self.dy_g[i] = self.rhs[n + m_h + i];
                self.ds[i] = -self.s[i] - self.s[i] * self.dy_g[i] / self.y_g[i].max(1e-16);
            }

            if n_comp == 0 {
                // Equality-only QP converges in a single Newton step.
                for i in 0..n {
                    self.d[i] += self.dd[i];
                }

                for i in 0..m_h {
                    self.y_h[i] += self.dy_h[i];
                }

                feasible = true;
                break;
            }

            // Compute affine step lengths and Mehrotra centering parameter sigma.
            let mut ap_aff = 1.0_f64;
            let mut ad_aff = 1.0_f64;

            for i in 0..n {
                if self.has_l[i] && self.dd[i] < 0.0 {
                    ap_aff = ap_aff.min(-(self.d[i] - d_lower[i]) / self.dd[i]);
                }

                if self.has_u[i] && self.dd[i] > 0.0 {
                    ap_aff = ap_aff.min((d_upper[i] - self.d[i]) / self.dd[i]);
                }

                if self.has_l[i] && self.dz_l[i] < 0.0 {
                    ad_aff = ad_aff.min(-self.z_l[i] / self.dz_l[i]);
                }

                if self.has_u[i] && self.dz_u[i] < 0.0 {
                    ad_aff = ad_aff.min(-self.z_u[i] / self.dz_u[i]);
                }
            }

            for j in 0..m_g {
                if self.ds[j] < 0.0 {
                    ap_aff = ap_aff.min(-self.s[j] / self.ds[j]);
                }

                if self.dy_g[j] < 0.0 {
                    ad_aff = ad_aff.min(-self.y_g[j] / self.dy_g[j]);
                }
            }

            let mut mu_aff = 0.0_f64;

            for j in 0..m_g {
                mu_aff += (self.s[j] + ap_aff * self.ds[j]).max(0.0)
                    * (self.y_g[j] + ad_aff * self.dy_g[j]).max(0.0);
            }

            for i in 0..n {
                if self.has_l[i] {
                    mu_aff += (self.d[i] - d_lower[i] + ap_aff * self.dd[i]).max(0.0)
                        * (self.z_l[i] + ad_aff * self.dz_l[i]).max(0.0);
                }

                if self.has_u[i] {
                    mu_aff += (d_upper[i] - self.d[i] - ap_aff * self.dd[i]).max(0.0)
                        * (self.z_u[i] + ad_aff * self.dz_u[i]).max(0.0);
                }
            }

            mu_aff /= n_comp as f64;
            let sigma = if mu_cur > 1e-18 {
                (mu_aff / mu_cur).clamp(0.0, 1.0).powi(3).clamp(1e-4, 0.5)
            } else {
                0.1
            };
            let mu_target = sigma * mu_cur;

            // 2. Corrector step reusing the same factored `PivotedLdlt`.
            for i in 0..n {
                if self.is_fixed[i] {
                    self.rhs[i] = 0.0;
                    continue;
                }

                let mut r = -(self.bd[i] + c_vec[i] + self.jt_y[i]);

                if self.has_l[i] {
                    r += (mu_target - self.dd[i] * self.dz_l[i])
                        / (self.d[i] - d_lower[i]).max(1e-16);
                }

                if self.has_u[i] {
                    r -= (mu_target + self.dd[i] * self.dz_u[i])
                        / (d_upper[i] - self.d[i]).max(1e-16);
                }

                self.rhs[i] = r;
            }

            for i in 0..m_h {
                self.rhs[n + i] = -self.res_h[i];
            }

            for j in 0..m_g {
                self.rhs[n + m_h + j] = -(self.res_g[j]
                    + (mu_target - self.ds[j] * self.dy_g[j]) / self.y_g[j].max(1e-16));
            }

            if factor
                .solve_in_place(self.rhs.view_mut().into_matrix())
                .is_err()
            {
                break;
            }

            for i in 0..n {
                self.dd_c[i] = if self.is_fixed[i] { 0.0 } else { self.rhs[i] };

                self.dz_l_c[i] = if self.has_l[i] {
                    (mu_target - self.dd[i] * self.dz_l[i] - self.z_l[i] * self.dd_c[i])
                        / (self.d[i] - d_lower[i]).max(1e-16)
                        - self.z_l[i]
                } else {
                    0.0
                };

                self.dz_u_c[i] = if self.has_u[i] {
                    (mu_target + self.dd[i] * self.dz_u[i] + self.z_u[i] * self.dd_c[i])
                        / (d_upper[i] - self.d[i]).max(1e-16)
                        - self.z_u[i]
                } else {
                    0.0
                };
            }

            for j in 0..m_g {
                self.dy_g_c[j] = self.rhs[n + m_h + j];
                self.ds_c[j] = (mu_target - self.ds[j] * self.dy_g[j] - self.s[j] * self.dy_g_c[j])
                    / self.y_g[j].max(1e-16)
                    - self.s[j];
            }

            let tau = 0.995_f64;
            let mut ap = 1.0_f64;
            let mut ad = 1.0_f64;

            for i in 0..n {
                if self.has_l[i] && self.dd_c[i] < 0.0 {
                    ap = ap.min(-tau * (self.d[i] - d_lower[i]) / self.dd_c[i]);
                }

                if self.has_u[i] && self.dd_c[i] > 0.0 {
                    ap = ap.min(tau * (d_upper[i] - self.d[i]) / self.dd_c[i]);
                }

                if self.has_l[i] && self.dz_l_c[i] < 0.0 {
                    ad = ad.min(-tau * self.z_l[i] / self.dz_l_c[i]);
                }

                if self.has_u[i] && self.dz_u_c[i] < 0.0 {
                    ad = ad.min(-tau * self.z_u[i] / self.dz_u_c[i]);
                }
            }

            for j in 0..m_g {
                if self.ds_c[j] < 0.0 {
                    ap = ap.min(-tau * self.s[j] / self.ds_c[j]);
                }

                if self.dy_g_c[j] < 0.0 {
                    ad = ad.min(-tau * self.y_g[j] / self.dy_g_c[j]);
                }
            }

            ap = ap.clamp(0.0, 1.0);
            ad = ad.clamp(0.0, 1.0);

            for i in 0..n {
                if !self.is_fixed[i] {
                    self.d[i] += ap * self.dd_c[i];
                }

                if self.has_l[i] {
                    self.z_l[i] = (self.z_l[i] + ad * self.dz_l_c[i]).max(1e-16);
                }

                if self.has_u[i] {
                    self.z_u[i] = (self.z_u[i] + ad * self.dz_u_c[i]).max(1e-16);
                }
            }

            for i in 0..m_h {
                self.y_h[i] += ad * self.rhs[n + i];
            }

            for j in 0..m_g {
                self.s[j] = (self.s[j] + ap * self.ds_c[j]).max(1e-16);
                self.y_g[j] = (self.y_g[j] + ad * self.dy_g_c[j]).max(1e-16);
            }
        }

        // Verify final linearized constraint feasibility.
        if !feasible {
            let mut p_check = 0.0_f64;

            for i in 0..m_h {
                let mut v = h[i];

                for j in 0..n {
                    v += jh[i * n + j] * self.d[j];
                }

                p_check = p_check.max(v.abs());
            }

            for i in 0..m_g {
                let mut v = g[i];

                for j in 0..n {
                    v += jg[i * n + j] * self.d[j];
                }

                p_check = p_check.max(v.max(0.0));
            }

            feasible = p_check <= 1e-7 && self.d.iter().all(|v| v.is_finite());
        }

        Ok(feasible)
    }
}

/// Borrowed data for an elastic $L_1$-relaxed SQP subproblem.
#[derive(Clone, Copy)]
pub(super) struct ElasticQpData<'a> {
    pub(super) b_mat: &'a [f64],
    pub(super) c_vec: &'a [f64],
    pub(super) jh: &'a [f64],
    pub(super) h: &'a [f64],
    pub(super) jg: &'a [f64],
    pub(super) g: &'a [f64],
    pub(super) d_lower: &'a [f64],
    pub(super) d_upper: &'a [f64],
}

/// Elastic $L_1$-relaxed feasibility QP fallback when linearized constraints
/// are temporarily inconsistent inside the current trust region:
///
/// $$\min_{d, v^+, v^-, w} \frac{1}{2} d^\top B d + c^\top d + \rho \sum (v_i^+ + v_i^-) + \rho \sum w_j$$
/// subject to $J_h d - v^+ + v^- + h = 0$, $J_g d - w + g \le 0$, $v^+, v^-, w \ge 0$, $d_L \le d \le d_U$.
pub(super) fn solve_elastic_qp(data: ElasticQpData<'_>, rho: f64) -> Result<QpSolution> {
    let ElasticQpData {
        b_mat,
        c_vec,
        jh,
        h,
        jg,
        g,
        d_lower,
        d_upper,
    } = data;

    let n = c_vec.len();
    let m_h = h.len();
    let m_g = g.len();
    let n_aug = n + 2 * m_h + m_g;

    let mut b_aug = vec![0.0_f64; n_aug * n_aug];

    for r in 0..n {
        for c in 0..n {
            b_aug[r * n_aug + c] = b_mat[r * n + c];
        }
    }

    // Tiny quadratic regularization on elastic slacks keeps the augmented QP strictly convex.
    for i in n..n_aug {
        b_aug[i * n_aug + i] = 1e-6;
    }

    let mut c_aug = vec![rho; n_aug];
    c_aug[..n].copy_from_slice(c_vec);

    let mut jh_aug = vec![0.0_f64; m_h * n_aug];

    for i in 0..m_h {
        jh_aug[i * n_aug..(i * n_aug + n)].copy_from_slice(&jh[i * n..(i + 1) * n]);
        jh_aug[i * n_aug + n + 2 * i] = -1.0;
        jh_aug[i * n_aug + n + 2 * i + 1] = 1.0;
    }

    let mut jg_aug = vec![0.0_f64; m_g * n_aug];

    for i in 0..m_g {
        jg_aug[i * n_aug..(i * n_aug + n)].copy_from_slice(&jg[i * n..(i + 1) * n]);
        jg_aug[i * n_aug + n + 2 * m_h + i] = -1.0;
    }

    let mut dl_aug = vec![0.0_f64; n_aug];
    let mut du_aug = vec![f64::INFINITY; n_aug];
    dl_aug[..n].copy_from_slice(d_lower);
    du_aug[..n].copy_from_slice(d_upper);

    let mut ws = ConvexQpWorkspace::new(n_aug, m_h, m_g);
    let _ = ws.solve_convex_qp(&b_aug, &c_aug, &jh_aug, h, &jg_aug, g, &dl_aug, &du_aug)?;

    if !ws.d[..n].iter().all(|v| v.is_finite()) {
        return Err(Error::LinearAlgebra("elastic SQP subproblem failed"));
    }

    Ok(QpSolution {
        d: ws.d[..n].to_vec(),
        lambda_h: ws.y_h,
        lambda_g: ws.y_g,
        z_l: ws.z_l[..n].to_vec(),
        z_u: ws.z_u[..n].to_vec(),
    })
}
