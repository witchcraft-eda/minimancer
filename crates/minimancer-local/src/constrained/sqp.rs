//! Trust-Region Filter-Line-Search Sequential Quadratic Programming (`SqpSolver`)
//! with Powell-damped BFGS Lagrangian Hessian updates and elastic-relaxed convex
//! QP subproblems.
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
use minimancer_core::{ConstrainedProblem, Error, Result, StopSignal, TerminationReason};

use super::{
    ConstrainedResult, compute_dense_kkt, eval_eq_jac, eval_ineq_jac, eval_obj_grad,
    powell_bfgs_update, validate_x0,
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
    /// Use exact analytical Lagrangian Hessian (regularized to SPD) when available (default `true`).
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
}

impl SqpSolver {
    /// Create a new [`SqpSolver`] with the specified [`SqpOptions`].
    #[inline]
    #[must_use]
    pub const fn new(options: SqpOptions) -> Self {
        Self { options }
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

        let bounds = problem.bounds();
        let kkt_tol = self.options.kkt_tol.max(1e-14);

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

        let mut f_val = eval_obj_grad(problem, &x, &mut grad, &mut eval_count, &mut grad_count)?;

        if m_h > 0 {
            problem.eval_equalities(&x, &mut h)?;
            eval_eq_jac(problem, &x, &mut jh, &mut eval_count)?;
        }

        if m_g > 0 {
            problem.eval_inequalities(&x, &mut g)?;
            eval_ineq_jac(problem, &x, &mut jg, &mut eval_count)?;
        }

        let mut lambda_h = vec![0.0_f64; m_h];
        let mut lambda_g = vec![0.0_f64; m_g];
        let mut z_l = vec![0.0_f64; n];
        let mut z_u = vec![0.0_f64; n];

        // Dense SPD BFGS Hessian initialized to identity.
        let mut b_mat = vec![0.0_f64; n * n];

        for i in 0..n {
            b_mat[i * n + i] = 1.0;
        }

        let mut exact_h_buf = vec![0.0_f64; n * n];
        let mut qp_ws = ConvexQpWorkspace::new(n, m_h, m_g);

        let mut trust_radius = self.options.initial_trust_radius.max(1e-3);
        let mut penalty = self.options.initial_penalty.max(1.0);
        let theta_0 = sqp_violation_l1(&h, &g);
        let mut filter = SqpFilter::new(theta_0);

        let mut termination = TerminationReason::BudgetExhausted;
        let mut iterations = 0_usize;

        let mut x_trial = vec![0.0_f64; n];
        let mut h_trial = vec![0.0_f64; m_h];
        let mut g_trial = vec![0.0_f64; m_g];
        let mut grad_new = vec![0.0_f64; n];
        let mut jh_new = vec![0.0_f64; m_h * n];
        let mut jg_new = vec![0.0_f64; m_g * n];

        for iter in 0..self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            iterations = iter;

            let (p_feas, d_feas, comp) = compute_dense_kkt(
                &x, &grad, &h, &g, &jh, &jg, &lambda_h, &lambda_g, &z_l, &z_u, bounds,
            );
            let kkt = p_feas.max(d_feas).max(comp);

            if kkt <= kkt_tol {
                termination = TerminationReason::Converged;
                break;
            }

            // Build active QP Hessian (exact regularized Lagrangian Hessian or Powell BFGS).
            let qp_hess: &[f64] = if self.options.use_exact_hessian
                && problem.has_lagrangian_hessian()
                && iter > 0
                && problem
                    .eval_lagrangian_hessian(&x, 1.0, &lambda_g, &lambda_h, &mut exact_h_buf)
                    .is_ok()
            {
                regularize_symmetric_spd(&mut exact_h_buf, n);
                &exact_h_buf
            } else {
                &b_mat
            };

            // Compute trust-region-intersected step bounds d_l <= d <= d_u.
            let mut d_lower = vec![-trust_radius; n];
            let mut d_upper = vec![trust_radius; n];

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

            // Solve trust-region convex QP subproblem (with elastic feasibility fallback!).
            let qp_sol =
                match qp_ws.solve_convex_qp(qp_hess, &grad, &jh, &h, &jg, &g, &d_lower, &d_upper) {
                    Ok(sol) if sol.feasible => sol,
                    _ => solve_elastic_qp(
                        qp_hess,
                        &grad,
                        &jh,
                        &h,
                        &jg,
                        &g,
                        &d_lower,
                        &d_upper,
                        penalty.max(100.0),
                    )?,
                };

            let d = &qp_sol.d;
            let d_inf = d.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            // Update multiplier estimates from QP solution (only for non-TR-clamped bounds!).
            let mut qp_zl = vec![0.0_f64; n];
            let mut qp_zu = vec![0.0_f64; n];

            if let Some(b) = bounds {
                let lo = b.lower();
                let hi = b.upper();

                for i in 0..n {
                    if lo[i].is_finite() && (d_lower[i] - (lo[i] - x[i])).abs() < 1e-10 {
                        qp_zl[i] = qp_sol.z_l[i];
                    }

                    if hi[i].is_finite() && (d_upper[i] - (hi[i] - x[i])).abs() < 1e-10 {
                        qp_zu[i] = qp_sol.z_u[i];
                    }
                }
            }

            // Check KKT immediately with fresh QP multipliers!
            let (p2, d2, c2) = compute_dense_kkt(
                &x,
                &grad,
                &h,
                &g,
                &jh,
                &jg,
                &qp_sol.lambda_h,
                &qp_sol.lambda_g,
                &qp_zl,
                &qp_zu,
                bounds,
            );

            if p2.max(d2).max(c2) <= kkt_tol {
                lambda_h.copy_from_slice(&qp_sol.lambda_h);
                lambda_g.copy_from_slice(&qp_sol.lambda_g);
                z_l.copy_from_slice(&qp_zl);
                z_u.copy_from_slice(&qp_zu);
                termination = TerminationReason::Converged;
                break;
            }

            if d_inf <= 1e-14 {
                lambda_h.copy_from_slice(&qp_sol.lambda_h);
                lambda_g.copy_from_slice(&qp_sol.lambda_g);
                z_l.copy_from_slice(&qp_zl);
                z_u.copy_from_slice(&qp_zu);
                termination = TerminationReason::StepTolerance;
                break;
            }

            // Update L1 merit penalty weight rho >= ||lambda||_inf + 1.
            let lam_max = qp_sol
                .lambda_h
                .iter()
                .chain(qp_sol.lambda_g.iter())
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            if penalty < lam_max + 1.0 {
                penalty = (1.5 * lam_max + 1.0).min(1e8);
            }

            let theta_cur = sqp_violation_l1(&h, &g);
            let merit_cur = f_val + penalty * theta_cur;
            let grad_d: f64 = grad.iter().zip(d.iter()).map(|(&gi, &di)| gi * di).sum();
            let d_merit = grad_d - penalty * theta_cur;

            // Filter + L1 merit backtracking line search (+ Second-Order Correction!).
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut f_new = f_val;
            let mut tried_soc = false;

            for _ls in 0..20 {
                for i in 0..n {
                    x_trial[i] = x[i] + alpha * d[i];
                }

                if let Some(b) = bounds {
                    b.project_into(&mut x_trial);
                }

                let eval_ok = match problem.eval_objective(&x_trial) {
                    Ok(fv) if fv.is_finite() => {
                        eval_count += 1;
                        let eq_ok =
                            m_h == 0 || problem.eval_equalities(&x_trial, &mut h_trial).is_ok();
                        let ineq_ok =
                            m_g == 0 || problem.eval_inequalities(&x_trial, &mut g_trial).is_ok();

                        if eq_ok
                            && ineq_ok
                            && h_trial.iter().all(|v| v.is_finite())
                            && g_trial.iter().all(|v| v.is_finite())
                        {
                            f_new = fv;
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                };

                if !eval_ok {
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

                // Second-Order Correction (SOC) against the Maratos effect when alpha == 1 fails!
                if self.options.use_soc
                    && !tried_soc
                    && (alpha - 1.0).abs() < 1e-12
                    && (m_h > 0 || m_g > 0)
                    && theta_new > theta_cur
                {
                    tried_soc = true;

                    // Solve corrected QP with h_soc = h_trial - J_h d, g_soc = g_trial - J_g d.
                    let mut h_soc = vec![0.0_f64; m_h];
                    let mut g_soc = vec![0.0_f64; m_g];

                    for i in 0..m_h {
                        let mut jd = 0.0;

                        for j in 0..n {
                            jd += jh[i * n + j] * d[j];
                        }

                        h_soc[i] = h_trial[i] - jd;
                    }

                    for i in 0..m_g {
                        let mut jd = 0.0;

                        for j in 0..n {
                            jd += jg[i * n + j] * d[j];
                        }

                        g_soc[i] = g_trial[i] - jd;
                    }

                    if let Ok(soc_sol) = qp_ws.solve_convex_qp(
                        qp_hess, &grad, &jh, &h_soc, &jg, &g_soc, &d_lower, &d_upper,
                    ) && soc_sol.feasible
                    {
                        for i in 0..n {
                            x_trial[i] = x[i] + soc_sol.d[i];
                        }

                        if let Some(b) = bounds {
                            b.project_into(&mut x_trial);
                        }

                        if let Ok(fv) = problem.eval_objective(&x_trial)
                            && fv.is_finite()
                            && (m_h == 0 || problem.eval_equalities(&x_trial, &mut h_trial).is_ok())
                            && (m_g == 0
                                || problem.eval_inequalities(&x_trial, &mut g_trial).is_ok())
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
                                accepted = true;
                                break;
                            }
                        }
                    }
                }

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

            // Evaluate derivatives at the accepted point x_trial.
            f_val = eval_obj_grad(
                problem,
                &x_trial,
                &mut grad_new,
                &mut eval_count,
                &mut grad_count,
            )?;

            if m_h > 0 {
                eval_eq_jac(problem, &x_trial, &mut jh_new, &mut eval_count)?;
            }

            if m_g > 0 {
                eval_ineq_jac(problem, &x_trial, &mut jg_new, &mut eval_count)?;
            }

            // Smooth multiplier update.
            for i in 0..m_h {
                lambda_h[i] += alpha * (qp_sol.lambda_h[i] - lambda_h[i]);
            }

            for i in 0..m_g {
                lambda_g[i] = (lambda_g[i] + alpha * (qp_sol.lambda_g[i] - lambda_g[i])).max(0.0);
            }

            for i in 0..n {
                z_l[i] = (z_l[i] + alpha * (qp_zl[i] - z_l[i])).max(0.0);
                z_u[i] = (z_u[i] + alpha * (qp_zu[i] - z_u[i])).max(0.0);
            }

            // Powell-damped BFGS Lagrangian Hessian update.
            let mut s_step = vec![0.0_f64; n];
            let mut y_lag = vec![0.0_f64; n];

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

            powell_bfgs_update(&mut b_mat, n, &s_step, &y_lag);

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

            let _ = f_new;
        }

        let (p_feas, d_feas, comp) = compute_dense_kkt(
            &x, &grad, &h, &g, &jh, &jg, &lambda_h, &lambda_g, &z_l, &z_u, bounds,
        );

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

fn sqp_violation_l1(h: &[f64], g: &[f64]) -> f64 {
    let mut v = 0.0_f64;

    for &hv in h {
        v += hv.abs();
    }

    for &gv in g {
        v += gv.max(0.0);
    }

    v
}

/// Shift the diagonal of a dense symmetric matrix until it is strictly SPD
/// (verified via Bunch–Kaufman inertia `positive == n`).
fn regularize_symmetric_spd(mat_flat: &mut [f64], n: usize) {
    let mut kkt = Mat::<f64>::zeros(n, n);
    let mut ldlt = PivotedLdltWorkspace::new();
    let mut scratch = MemBuffer::new(StackReq::EMPTY);

    let mut shift = 0.0_f64;

    for _ in 0..16 {
        for r in 0..n {
            for c in 0..n {
                kkt[(r, c)] = 0.5 * (mat_flat[r * n + c] + mat_flat[c * n + r]);
            }

            kkt[(r, r)] += shift;
        }

        if let Ok(fac) = ldlt.factor(
            kkt.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut scratch)),
        ) {
            let inrt = fac.inertia();

            if inrt.positive == n && inrt.negative == 0 {
                if shift > 0.0 {
                    for i in 0..n {
                        mat_flat[i * n + i] += shift;
                    }
                }

                return;
            }
        }

        shift = if shift == 0.0 { 1e-4 } else { shift * 10.0 };
    }

    // Fallback to well-conditioned identity if severely indefinite.
    mat_flat.fill(0.0);

    for i in 0..n {
        mat_flat[i * n + i] = 1.0;
    }
}

/// Solution of a strictly convex quadratic program subproblem.
struct QpSolution {
    d: Vec<f64>,
    lambda_h: Vec<f64>,
    lambda_g: Vec<f64>,
    z_l: Vec<f64>,
    z_u: Vec<f64>,
    feasible: bool,
}

/// Reusable workspace for solving strictly convex dense QPs via Mehrotra
/// primal-dual interior-point using `gemmstone_dense::PivotedLdltWorkspace`.
struct ConvexQpWorkspace {
    kkt: Mat<f64>,
    rhs: Col<f64>,
    ldlt: PivotedLdltWorkspace,
    scratch: MemBuffer,
}

impl ConvexQpWorkspace {
    fn new(n: usize, m_h: usize, m_g: usize) -> Self {
        let dim = n + m_h + m_g;

        Self {
            kkt: Mat::zeros(dim, dim),
            rhs: Col::zeros(dim),
            ldlt: PivotedLdltWorkspace::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }

    /// Solve $\min \frac{1}{2} d^\top B d + c^\top d$ s.t. $J_h d + h = 0$,
    /// $J_g d + g \le 0$, $d_L \le d \le d_U$ via Mehrotra predictor–corrector.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn solve_convex_qp(
        &mut self,
        b_mat: &[f64],
        c_vec: &[f64],
        jh: &[f64],
        h: &[f64],
        jg: &[f64],
        g: &[f64],
        d_lower: &[f64],
        d_upper: &[f64],
    ) -> Result<QpSolution> {
        let n = c_vec.len();
        let m_h = h.len();
        let m_g = g.len();
        let m = m_h + m_g;
        let kkt_dim = n + m;

        if self.kkt.nrows() != kkt_dim {
            self.kkt = Mat::zeros(kkt_dim, kkt_dim);
            self.rhs = Col::zeros(kkt_dim);
        }

        let mut has_l = vec![false; n];
        let mut has_u = vec![false; n];
        let mut is_fixed = vec![false; n];

        for i in 0..n {
            if d_lower[i].is_finite()
                && d_upper[i].is_finite()
                && (d_upper[i] - d_lower[i]).abs() <= 1e-14
            {
                is_fixed[i] = true;
            } else {
                has_l[i] = d_lower[i].is_finite();
                has_u[i] = d_upper[i].is_finite();
            }
        }

        // Start strictly interior to [d_lower, d_upper].
        let mut d = vec![0.0_f64; n];

        for i in 0..n {
            if is_fixed[i] {
                d[i] = d_lower[i];
            } else if has_l[i] && has_u[i] {
                d[i] = 0.5 * (d_lower[i] + d_upper[i]);
            } else if has_l[i] {
                d[i] = d_lower[i] + 1.0;
            } else if has_u[i] {
                d[i] = d_upper[i] - 1.0;
            }
        }

        let mut s = vec![1.0_f64; m_g];
        let mut y_h = vec![0.0_f64; m_h];
        let mut y_g = vec![1.0_f64; m_g];
        let mut z_l = vec![0.0_f64; n];
        let mut z_u = vec![0.0_f64; n];

        for i in 0..n {
            if has_l[i] {
                z_l[i] = 1.0;
            }

            if has_u[i] {
                z_u[i] = 1.0;
            }
        }

        let mut bd = vec![0.0_f64; n];
        let mut res_h = vec![0.0_f64; m_h];
        let mut res_g = vec![0.0_f64; m_g];
        let mut jt_y = vec![0.0_f64; n];

        let mut dd = vec![0.0_f64; n];
        let mut dy_h = vec![0.0_f64; m_h];
        let mut dy_g = vec![0.0_f64; m_g];
        let mut ds = vec![0.0_f64; m_g];
        let mut dz_l = vec![0.0_f64; n];
        let mut dz_u = vec![0.0_f64; n];

        let mut feasible = false;

        for _iter in 0..50 {
            // Compute residuals.
            for i in 0..n {
                let mut acc = 0.0;

                for j in 0..n {
                    acc += b_mat[i * n + j] * d[j];
                }

                bd[i] = acc;
            }

            let mut p_res = 0.0_f64;

            for i in 0..m_h {
                let mut v = h[i];

                for j in 0..n {
                    v += jh[i * n + j] * d[j];
                }

                res_h[i] = v;
                p_res = p_res.max(v.abs());
            }

            for i in 0..m_g {
                let mut v = g[i];

                for j in 0..n {
                    v += jg[i * n + j] * d[j];
                }

                res_g[i] = v;
                p_res = p_res.max((v + s[i]).abs());
            }

            jt_y.fill(0.0);

            for i in 0..m_h {
                for j in 0..n {
                    jt_y[j] += jh[i * n + j] * y_h[i];
                }
            }

            for i in 0..m_g {
                for j in 0..n {
                    jt_y[j] += jg[i * n + j] * y_g[i];
                }
            }

            let mut d_res = 0.0_f64;

            for i in 0..n {
                if !is_fixed[i] {
                    d_res = d_res.max((bd[i] + c_vec[i] + jt_y[i] - z_l[i] + z_u[i]).abs());
                }
            }

            let mut mu_sum = 0.0_f64;
            let mut n_comp = 0_usize;

            for j in 0..m_g {
                mu_sum += s[j] * y_g[j];
                n_comp += 1;
            }

            for i in 0..n {
                if has_l[i] {
                    mu_sum += (d[i] - d_lower[i]) * z_l[i];
                    n_comp += 1;
                }

                if has_u[i] {
                    mu_sum += (d_upper[i] - d[i]) * z_u[i];
                    n_comp += 1;
                }
            }

            let mu_cur = if n_comp > 0 {
                mu_sum / (n_comp as f64)
            } else {
                0.0
            };

            if p_res <= 1e-11 && d_res <= 1e-11 && mu_cur <= 1e-11 {
                feasible = true;
                break;
            }

            // Assemble condensed KKT matrix.
            for r in 0..kkt_dim {
                for c in 0..kkt_dim {
                    self.kkt[(r, c)] = 0.0;
                }
            }

            for r in 0..n {
                for c in 0..n {
                    self.kkt[(r, c)] = b_mat[r * n + c];
                }

                if is_fixed[r] {
                    self.kkt[(r, r)] += 1e30;
                } else {
                    let mut diag = 1e-12;

                    if has_l[r] {
                        diag += z_l[r] / (d[r] - d_lower[r]).max(1e-16);
                    }

                    if has_u[r] {
                        diag += z_u[r] / (d_upper[r] - d[r]).max(1e-16);
                    }

                    self.kkt[(r, r)] += diag.min(1e20);
                }
            }

            for i in 0..m_h {
                for j in 0..n {
                    let v = jh[i * n + j];
                    self.kkt[(n + i, j)] = v;
                    self.kkt[(j, n + i)] = v;
                }

                self.kkt[(n + i, n + i)] = -1e-12;
            }

            for i in 0..m_g {
                for j in 0..n {
                    let v = jg[i * n + j];
                    self.kkt[(n + m_h + i, j)] = v;
                    self.kkt[(j, n + m_h + i)] = v;
                }

                self.kkt[(n + m_h + i, n + m_h + i)] =
                    -(s[i] / y_g[i].max(1e-16)).clamp(1e-16, 1e20) - 1e-12;
            }

            let Ok(factor) = self.ldlt.factor(
                self.kkt.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut self.scratch)),
            ) else {
                return Ok(QpSolution {
                    d,
                    lambda_h: y_h,
                    lambda_g: y_g,
                    z_l,
                    z_u,
                    feasible: false,
                });
            };

            // 1. Affine predictor step (mu = 0).
            for i in 0..n {
                self.rhs[i] = if is_fixed[i] {
                    0.0
                } else {
                    -(bd[i] + c_vec[i] + jt_y[i])
                };
            }

            for i in 0..m_h {
                self.rhs[n + i] = -res_h[i];
            }

            for i in 0..m_g {
                self.rhs[n + m_h + i] = -res_g[i];
            }

            if factor
                .solve_in_place(self.rhs.view_mut().into_matrix())
                .is_err()
            {
                break;
            }

            for i in 0..n {
                dd[i] = if is_fixed[i] { 0.0 } else { self.rhs[i] };
                dz_l[i] = if has_l[i] {
                    -z_l[i] - z_l[i] * dd[i] / (d[i] - d_lower[i]).max(1e-16)
                } else {
                    0.0
                };
                dz_u[i] = if has_u[i] {
                    -z_u[i] + z_u[i] * dd[i] / (d_upper[i] - d[i]).max(1e-16)
                } else {
                    0.0
                };
            }

            for i in 0..m_h {
                dy_h[i] = self.rhs[n + i];
            }

            for i in 0..m_g {
                dy_g[i] = self.rhs[n + m_h + i];
                ds[i] = -s[i] - s[i] * dy_g[i] / y_g[i].max(1e-16);
            }

            if n_comp == 0 {
                // Equality-only QP converges in a single Newton step!
                for i in 0..n {
                    d[i] += dd[i];
                }

                for i in 0..m_h {
                    y_h[i] += dy_h[i];
                }

                feasible = true;
                break;
            }

            // Compute affine step lengths and Mehrotra centering parameter sigma.
            let mut ap_aff = 1.0_f64;
            let mut ad_aff = 1.0_f64;

            for i in 0..n {
                if has_l[i] && dd[i] < 0.0 {
                    ap_aff = ap_aff.min(-(d[i] - d_lower[i]) / dd[i]);
                }

                if has_u[i] && dd[i] > 0.0 {
                    ap_aff = ap_aff.min((d_upper[i] - d[i]) / dd[i]);
                }

                if has_l[i] && dz_l[i] < 0.0 {
                    ad_aff = ad_aff.min(-z_l[i] / dz_l[i]);
                }

                if has_u[i] && dz_u[i] < 0.0 {
                    ad_aff = ad_aff.min(-z_u[i] / dz_u[i]);
                }
            }

            for j in 0..m_g {
                if ds[j] < 0.0 {
                    ap_aff = ap_aff.min(-s[j] / ds[j]);
                }

                if dy_g[j] < 0.0 {
                    ad_aff = ad_aff.min(-y_g[j] / dy_g[j]);
                }
            }

            let mut mu_aff = 0.0_f64;

            for j in 0..m_g {
                mu_aff += (s[j] + ap_aff * ds[j]).max(0.0) * (y_g[j] + ad_aff * dy_g[j]).max(0.0);
            }

            for i in 0..n {
                if has_l[i] {
                    mu_aff += (d[i] - d_lower[i] + ap_aff * dd[i]).max(0.0)
                        * (z_l[i] + ad_aff * dz_l[i]).max(0.0);
                }

                if has_u[i] {
                    mu_aff += (d_upper[i] - d[i] - ap_aff * dd[i]).max(0.0)
                        * (z_u[i] + ad_aff * dz_u[i]).max(0.0);
                }
            }

            mu_aff /= n_comp as f64;
            let sigma = if mu_cur > 1e-18 {
                (mu_aff / mu_cur).clamp(0.0, 1.0).powi(3).clamp(1e-4, 0.5)
            } else {
                0.1
            };
            let mu_target = sigma * mu_cur;

            // 2. Corrector step reusing the SAME factored `PivotedLdlt`!
            for i in 0..n {
                if is_fixed[i] {
                    self.rhs[i] = 0.0;
                    continue;
                }

                let mut r = -(bd[i] + c_vec[i] + jt_y[i]);

                if has_l[i] {
                    r += (mu_target - dd[i] * dz_l[i]) / (d[i] - d_lower[i]).max(1e-16);
                }

                if has_u[i] {
                    r -= (mu_target + dd[i] * dz_u[i]) / (d_upper[i] - d[i]).max(1e-16);
                }

                self.rhs[i] = r;
            }

            for i in 0..m_h {
                self.rhs[n + i] = -res_h[i];
            }

            for j in 0..m_g {
                self.rhs[n + m_h + j] =
                    -(res_g[j] + (mu_target - ds[j] * dy_g[j]) / y_g[j].max(1e-16));
            }

            if factor
                .solve_in_place(self.rhs.view_mut().into_matrix())
                .is_err()
            {
                break;
            }

            let mut dd_c = vec![0.0_f64; n];
            let mut dz_l_c = vec![0.0_f64; n];
            let mut dz_u_c = vec![0.0_f64; n];
            let mut dy_g_c = vec![0.0_f64; m_g];
            let mut ds_c = vec![0.0_f64; m_g];

            for i in 0..n {
                dd_c[i] = if is_fixed[i] { 0.0 } else { self.rhs[i] };

                if has_l[i] {
                    dz_l_c[i] = (mu_target - dd[i] * dz_l[i] - z_l[i] * dd_c[i])
                        / (d[i] - d_lower[i]).max(1e-16)
                        - z_l[i];
                }

                if has_u[i] {
                    dz_u_c[i] = (mu_target + dd[i] * dz_u[i] + z_u[i] * dd_c[i])
                        / (d_upper[i] - d[i]).max(1e-16)
                        - z_u[i];
                }
            }

            for j in 0..m_g {
                dy_g_c[j] = self.rhs[n + m_h + j];
                ds_c[j] =
                    (mu_target - ds[j] * dy_g[j] - s[j] * dy_g_c[j]) / y_g[j].max(1e-16) - s[j];
            }

            let tau = 0.995_f64;
            let mut ap = 1.0_f64;
            let mut ad = 1.0_f64;

            for i in 0..n {
                if has_l[i] && dd_c[i] < 0.0 {
                    ap = ap.min(-tau * (d[i] - d_lower[i]) / dd_c[i]);
                }

                if has_u[i] && dd_c[i] > 0.0 {
                    ap = ap.min(tau * (d_upper[i] - d[i]) / dd_c[i]);
                }

                if has_l[i] && dz_l_c[i] < 0.0 {
                    ad = ad.min(-tau * z_l[i] / dz_l_c[i]);
                }

                if has_u[i] && dz_u_c[i] < 0.0 {
                    ad = ad.min(-tau * z_u[i] / dz_u_c[i]);
                }
            }

            for j in 0..m_g {
                if ds_c[j] < 0.0 {
                    ap = ap.min(-tau * s[j] / ds_c[j]);
                }

                if dy_g_c[j] < 0.0 {
                    ad = ad.min(-tau * y_g[j] / dy_g_c[j]);
                }
            }

            ap = ap.clamp(0.0, 1.0);
            ad = ad.clamp(0.0, 1.0);

            for i in 0..n {
                if !is_fixed[i] {
                    d[i] += ap * dd_c[i];
                }

                if has_l[i] {
                    z_l[i] = (z_l[i] + ad * dz_l_c[i]).max(1e-16);
                }

                if has_u[i] {
                    z_u[i] = (z_u[i] + ad * dz_u_c[i]).max(1e-16);
                }
            }

            for i in 0..m_h {
                y_h[i] += ad * self.rhs[n + i];
            }

            for j in 0..m_g {
                s[j] = (s[j] + ap * ds_c[j]).max(1e-16);
                y_g[j] = (y_g[j] + ad * dy_g_c[j]).max(1e-16);
            }
        }

        // Verify final linearized constraint feasibility.
        if !feasible {
            let mut p_check = 0.0_f64;

            for i in 0..m_h {
                let mut v = h[i];

                for j in 0..n {
                    v += jh[i * n + j] * d[j];
                }

                p_check = p_check.max(v.abs());
            }

            for i in 0..m_g {
                let mut v = g[i];

                for j in 0..n {
                    v += jg[i * n + j] * d[j];
                }

                p_check = p_check.max(v.max(0.0));
            }

            feasible = p_check <= 1e-7 && d.iter().all(|v| v.is_finite());
        }

        Ok(QpSolution {
            d,
            lambda_h: y_h,
            lambda_g: y_g,
            z_l,
            z_u,
            feasible,
        })
    }
}

/// Elastic $L_1$-relaxed feasibility QP fallback when linearized constraints
/// are temporarily inconsistent inside the current trust region:
///
/// $$\min_{d, v^+, v^-, w} \frac{1}{2} d^\top B d + c^\top d + \rho \sum (v_i^+ + v_i^-) + \rho \sum w_j$$
/// subject to $J_h d - v^+ + v^- + h = 0$, $J_g d - w + g \le 0$, $v^+, v^-, w \ge 0$, $d_L \le d \le d_U$.
#[allow(clippy::too_many_arguments)]
fn solve_elastic_qp(
    b_mat: &[f64],
    c_vec: &[f64],
    jh: &[f64],
    h: &[f64],
    jg: &[f64],
    g: &[f64],
    d_lower: &[f64],
    d_upper: &[f64],
    rho: f64,
) -> Result<QpSolution> {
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
    let sol = ws.solve_convex_qp(&b_aug, &c_aug, &jh_aug, h, &jg_aug, g, &dl_aug, &du_aug)?;

    if !sol.d[..n].iter().all(|v| v.is_finite()) {
        return Err(Error::LinearAlgebra("elastic SQP subproblem failed"));
    }

    Ok(QpSolution {
        d: sol.d[..n].to_vec(),
        lambda_h: sol.lambda_h,
        lambda_g: sol.lambda_g,
        z_l: sol.z_l[..n].to_vec(),
        z_u: sol.z_u[..n].to_vec(),
        feasible: true,
    })
}
