//! Fixed-stack small-`N` (`n <= 16`, `m_h + m_g <= 32`) Sequential Quadratic
//! Programming fast path for [`super::SqpSolver`].
//!
//! Keeps the entire SQP iteration loop and active-set QP solver on fixed stack
//! arrays (`0` per-iteration heap allocations when analytic derivatives are
//! available and the active-set QP succeeds), falling back seamlessly to the
//! general `gemmstone` interior-point QP / elastic relaxation on degeneracy or
//! linearized infeasibility.

use minimancer_core::{ConstrainedProblem, Result, StopSignal, TerminationReason};

use super::small_qp::{
    SMALL_M, SMALL_N, SmallHessianConvexifier, SmallHessianMode, SmallQpOutcome, SmallQpProblem,
    SmallQpWorkspace,
};
use super::sqp::{
    ConvexQpWorkspace, ElasticQpData, SqpOptions, linearized_violation_l1, solve_elastic_qp,
    sqp_violation_l1,
};
use super::{
    ConstrainedResult, DenseKktView, compute_dense_kkt, eval_eq_jac, eval_ineq_jac, eval_obj_grad,
    eval_obj_grad_fd_only, powell_bfgs_update_with_scratch,
};

#[derive(Clone, Copy)]
struct SmallFilterEntry {
    theta: f64,
    f: f64,
}

struct SmallFilter {
    entries: [SmallFilterEntry; 64],
    len: usize,
    theta_max: f64,
}

impl SmallFilter {
    fn new(theta_0: f64) -> Self {
        Self {
            entries: [SmallFilterEntry { theta: 0.0, f: 0.0 }; 64],
            len: 0,
            theta_max: (1e4 * theta_0.max(1.0)).max(1e4),
        }
    }

    fn clear(&mut self) {
        self.len = 0;
    }

    fn is_acceptable(&self, theta: f64, f: f64) -> bool {
        const GAMMA: f64 = 1e-5;

        if !theta.is_finite() || !f.is_finite() || theta > self.theta_max {
            return false;
        }

        for e in &self.entries[..self.len] {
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

        let mut dst = 0_usize;

        for src in 0..self.len {
            let e = self.entries[src];

            if !(e.theta >= t_cut && e.f >= f_cut) {
                self.entries[dst] = e;
                dst += 1;
            }
        }

        self.len = dst;

        if self.len < self.entries.len() {
            self.entries[self.len] = SmallFilterEntry { theta, f };
            self.len += 1;
        }
    }
}

/// Fixed-stack small-`N` (`n <= 16`, `m_h + m_g <= 32`) SQP solver fast path.
///
/// Performs **zero heap allocations** during all SQP and active-set QP iterations
/// when analytic derivatives are available and the primary active-set QP succeeds,
/// allocating only the final [`ConstrainedResult`] output vectors on exit.
#[allow(clippy::too_many_lines)]
pub(super) fn solve_small<P, S>(
    options: &SqpOptions,
    problem: &P,
    x0: &[f64],
    stop: &S,
) -> Result<ConstrainedResult>
where
    P: ConstrainedProblem + ?Sized,
    S: StopSignal + ?Sized,
{
    let n = problem.dim();
    let m_h = problem.num_equalities();
    let m_g = problem.num_inequalities();
    let bounds = problem.bounds();
    let kkt_tol = options.kkt_tol.max(1e-14);
    let analytic_derivs = problem.has_analytic_derivatives();

    let mut x = [0.0_f64; SMALL_N];
    x[..n].copy_from_slice(&x0[..n]);

    if let Some(b) = bounds {
        b.project_into(&mut x[..n]);
    }

    let mut eval_count = 0_usize;
    let mut grad_count = 0_usize;

    let mut grad = [0.0_f64; SMALL_N];
    let mut h = [0.0_f64; SMALL_M];
    let mut g = [0.0_f64; SMALL_M];
    let mut jac = [0.0_f64; SMALL_M * SMALL_N];
    let jh_len = m_h * n;
    let jg_len = m_g * n;

    let mut f_val = if analytic_derivs {
        eval_count += 1;
        grad_count += 1;
        let f0 = problem.eval_all_values_and_obj_grad(
            &x[..n],
            &mut grad[..n],
            &mut h[..m_h],
            &mut g[..m_g],
        )?;

        if m_h > 0 || m_g > 0 {
            let (jh_slice, jg_rest) = jac.split_at_mut(jh_len);
            problem.eval_constraint_jacobians(&x[..n], jh_slice, &mut jg_rest[..jg_len])?;
        }

        f0
    } else {
        let f0 = eval_obj_grad(
            problem,
            &x[..n],
            &mut grad[..n],
            &mut eval_count,
            &mut grad_count,
        )?;

        if m_h > 0 {
            problem.eval_equalities(&x[..n], &mut h[..m_h])?;
            eval_eq_jac(problem, &x[..n], &mut jac[..jh_len], &mut eval_count)?;
        }

        if m_g > 0 {
            problem.eval_inequalities(&x[..n], &mut g[..m_g])?;
            eval_ineq_jac(
                problem,
                &x[..n],
                &mut jac[jh_len..jh_len + jg_len],
                &mut eval_count,
            )?;
        }

        f0
    };

    let mut lambda_h = [0.0_f64; SMALL_M];
    let mut lambda_g = [0.0_f64; SMALL_M];
    let mut z_l = [0.0_f64; SMALL_N];
    let mut z_u = [0.0_f64; SMALL_N];

    // Dense SPD BFGS Hessian initialized to identity.
    let mut b_mat = [0.0_f64; SMALL_N * SMALL_N];

    for i in 0..n {
        b_mat[i * n + i] = 1.0;
    }

    let mut exact_h_buf = [0.0_f64; SMALL_N * SMALL_N];
    let mut hess_conv = SmallHessianConvexifier::new();
    let mut qp_ws = SmallQpWorkspace::new();
    let mut fallback_qp: Option<ConvexQpWorkspace> = None;

    let mut d_lower = [0.0_f64; SMALL_N];
    let mut d_upper = [0.0_f64; SMALL_N];
    let mut d_step = [0.0_f64; SMALL_N];
    let mut qp_lh = [0.0_f64; SMALL_M];
    let mut qp_lg = [0.0_f64; SMALL_M];
    let mut qp_zl = [0.0_f64; SMALL_N];
    let mut qp_zu = [0.0_f64; SMALL_N];

    let mut x_trial = [0.0_f64; SMALL_N];
    let mut h_trial = [0.0_f64; SMALL_M];
    let mut g_trial = [0.0_f64; SMALL_M];
    let mut h_soc = [0.0_f64; SMALL_M];
    let mut g_soc = [0.0_f64; SMALL_M];
    let mut grad_new = [0.0_f64; SMALL_N];
    let mut jac_new = [0.0_f64; SMALL_M * SMALL_N];

    let mut s_step = [0.0_f64; SMALL_N];
    let mut y_lag = [0.0_f64; SMALL_N];
    let mut bfgs_bs = [0.0_f64; SMALL_N];
    let mut bfgs_r = [0.0_f64; SMALL_N];

    let mut trust_radius = options.initial_trust_radius.max(1e-3);
    let mut penalty = options.initial_penalty.max(1.0);
    let theta_0 = sqp_violation_l1(&h[..m_h], &g[..m_g]);
    let mut filter = SmallFilter::new(theta_0);

    let mut termination = TerminationReason::BudgetExhausted;
    let mut iterations = 0_usize;

    for iter in 0..options.max_iterations {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            termination = TerminationReason::Cancelled;
            break;
        }

        iterations = iter;

        let jh = &jac[..jh_len];
        let jg = &jac[jh_len..jh_len + jg_len];

        let (p_feas, d_feas, comp) = compute_dense_kkt(DenseKktView {
            x: &x[..n],
            grad: &grad[..n],
            h: &h[..m_h],
            g: &g[..m_g],
            jh,
            jg,
            lambda_h: &lambda_h[..m_h],
            lambda_g: &lambda_g[..m_g],
            z_l: &z_l[..n],
            z_u: &z_u[..n],
            bounds,
        });
        let kkt = p_feas.max(d_feas).max(comp);

        if kkt <= kkt_tol {
            termination = TerminationReason::Converged;
            break;
        }

        let mut aug_gamma = 0.0_f64;
        let hess_mode = if options.use_exact_hessian
            && problem.has_lagrangian_hessian()
            && iter > 0
            && problem
                .eval_lagrangian_hessian(
                    &x[..n],
                    1.0,
                    &lambda_g[..m_g],
                    &lambda_h[..m_h],
                    &mut exact_h_buf[..n * n],
                )
                .is_ok()
        {
            hess_conv.prepare(n, m_h, &mut exact_h_buf[..n * n], &grad[..n], jh, &h[..m_h])
        } else {
            SmallHessianMode::FallbackBfgs
        };

        let (qp_hess, qp_chol, qp_c): (&[f64], Option<&[f64]>, &[f64]) = match hess_mode {
            SmallHessianMode::ExactDirect => (
                &exact_h_buf[..n * n],
                Some(&hess_conv.chol_l[..n * n]),
                &grad[..n],
            ),
            SmallHessianMode::ExactAugmented { gamma } => {
                aug_gamma = gamma;
                (
                    &hess_conv.h_aug[..n * n],
                    Some(&hess_conv.chol_l[..n * n]),
                    &hess_conv.c_aug[..n],
                )
            }
            SmallHessianMode::FallbackBfgs => (&b_mat[..n * n], None, &grad[..n]),
        };

        // Compute trust-region-intersected step bounds d_l <= d <= d_u.
        d_lower[..n].fill(-trust_radius);
        d_upper[..n].fill(trust_radius);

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

        // Solve primary trust-region convex QP via stack active-set (fallback to IPM if needed).
        let qp_prob = SmallQpProblem {
            n,
            m_h,
            m_g,
            b_mat: qp_hess,
            chol_l: qp_chol,
            c_vec: qp_c,
            jh,
            h: &h[..m_h],
            jg,
            g: &g[..m_g],
            d_lower: &d_lower[..n],
            d_upper: &d_upper[..n],
        };

        let mut used_elastic = false;
        let mut primary_ok = false;

        match qp_ws.solve(qp_prob, true) {
            SmallQpOutcome::Optimal => {
                d_step[..n].copy_from_slice(&qp_ws.d[..n]);
                qp_lh[..m_h].copy_from_slice(&qp_ws.y_h[..m_h]);
                qp_lg[..m_g].copy_from_slice(&qp_ws.y_g[..m_g]);
                primary_ok = true;
            }
            SmallQpOutcome::Fallback => {
                let fb = fallback_qp.get_or_insert_with(|| ConvexQpWorkspace::new(n, m_h, m_g));

                if matches!(
                    fb.solve_convex_qp(
                        qp_hess,
                        qp_c,
                        jh,
                        &h[..m_h],
                        jg,
                        &g[..m_g],
                        &d_lower[..n],
                        &d_upper[..n],
                    ),
                    Ok(true)
                ) {
                    d_step[..n].copy_from_slice(&fb.d[..n]);
                    qp_lh[..m_h].copy_from_slice(&fb.y_h[..m_h]);
                    qp_lg[..m_g].copy_from_slice(&fb.y_g[..m_g]);
                    qp_ws.z_l[..n].copy_from_slice(&fb.z_l[..n]);
                    qp_ws.z_u[..n].copy_from_slice(&fb.z_u[..n]);
                    qp_ws.clear_warm_start();
                    primary_ok = true;
                }
            }
            SmallQpOutcome::Infeasible => {}
        }

        if primary_ok {
            if aug_gamma > 0.0 {
                hess_conv.unshift_lambda_h(
                    jh,
                    &h[..m_h],
                    &d_step[..n],
                    aug_gamma,
                    &mut qp_lh[..m_h],
                );
            }
        } else {
            used_elastic = true;
            aug_gamma = 0.0;
            qp_ws.clear_warm_start();
            let elastic = solve_elastic_qp(
                ElasticQpData {
                    b_mat: &b_mat[..n * n],
                    c_vec: &grad[..n],
                    jh,
                    h: &h[..m_h],
                    jg,
                    g: &g[..m_g],
                    d_lower: &d_lower[..n],
                    d_upper: &d_upper[..n],
                },
                penalty.max(100.0),
            )?;

            d_step[..n].copy_from_slice(&elastic.d[..n]);
            qp_lh[..m_h].copy_from_slice(&elastic.lambda_h[..m_h]);
            qp_lg[..m_g].copy_from_slice(&elastic.lambda_g[..m_g]);
            qp_ws.z_l[..n].copy_from_slice(&elastic.z_l[..n]);
            qp_ws.z_u[..n].copy_from_slice(&elastic.z_u[..n]);
        }

        let d_inf = d_step[..n].iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        qp_zl[..n].fill(0.0);
        qp_zu[..n].fill(0.0);

        if let Some(b) = bounds {
            let lo = b.lower();
            let hi = b.upper();

            for i in 0..n {
                if lo[i].is_finite() && (d_lower[i] - (lo[i] - x[i])).abs() < 1e-10 {
                    qp_zl[i] = qp_ws.z_l[i];
                }

                if hi[i].is_finite() && (d_upper[i] - (hi[i] - x[i])).abs() < 1e-10 {
                    qp_zu[i] = qp_ws.z_u[i];
                }
            }
        }

        let (p2, d2, c2) = compute_dense_kkt(DenseKktView {
            x: &x[..n],
            grad: &grad[..n],
            h: &h[..m_h],
            g: &g[..m_g],
            jh,
            jg,
            lambda_h: &qp_lh[..m_h],
            lambda_g: &qp_lg[..m_g],
            z_l: &qp_zl[..n],
            z_u: &qp_zu[..n],
            bounds,
        });

        if p2.max(d2).max(c2) <= kkt_tol {
            lambda_h[..m_h].copy_from_slice(&qp_lh[..m_h]);
            lambda_g[..m_g].copy_from_slice(&qp_lg[..m_g]);
            z_l[..n].copy_from_slice(&qp_zl[..n]);
            z_u[..n].copy_from_slice(&qp_zu[..n]);
            termination = TerminationReason::Converged;
            break;
        }

        if d_inf <= 1e-14 {
            lambda_h[..m_h].copy_from_slice(&qp_lh[..m_h]);
            lambda_g[..m_g].copy_from_slice(&qp_lg[..m_g]);
            z_l[..n].copy_from_slice(&qp_zl[..n]);
            z_u[..n].copy_from_slice(&qp_zu[..n]);
            termination = TerminationReason::StepTolerance;
            break;
        }

        let lam_max = qp_lh[..m_h]
            .iter()
            .chain(qp_lg[..m_g].iter())
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if penalty < lam_max + 1.0 {
            penalty = (1.5 * lam_max + 1.0).min(1e8);
        }

        let theta_cur = sqp_violation_l1(&h[..m_h], &g[..m_g]);
        let merit_cur = f_val + penalty * theta_cur;
        let grad_d: f64 = grad[..n]
            .iter()
            .zip(d_step[..n].iter())
            .map(|(&gi, &di)| gi * di)
            .sum();

        let theta_lin = if used_elastic {
            linearized_violation_l1(jh, &h[..m_h], jg, &g[..m_g], &d_step[..n])
        } else {
            0.0
        };
        let d_merit = grad_d + penalty * (theta_lin - theta_cur);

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
                b.project_into(&mut x_trial[..n]);
            }

            let use_fused_grad = ls == 0 && analytic_derivs;
            let obj_res = if use_fused_grad {
                eval_count += 1;
                grad_count += 1;
                problem.eval_all_values_and_obj_grad(
                    &x_trial[..n],
                    &mut grad_new[..n],
                    &mut h_trial[..m_h],
                    &mut g_trial[..m_g],
                )
            } else {
                eval_count += 1;
                problem.eval_all_values(&x_trial[..n], &mut h_trial[..m_h], &mut g_trial[..m_g])
            };

            let eval_ok = match obj_res {
                Ok(fv) if fv.is_finite() => {
                    let grad_ok = !use_fused_grad || grad_new[..n].iter().all(|v| v.is_finite());

                    if grad_ok
                        && h_trial[..m_h].iter().all(|v| v.is_finite())
                        && g_trial[..m_g].iter().all(|v| v.is_finite())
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

            let theta_new = sqp_violation_l1(&h_trial[..m_h], &g_trial[..m_g]);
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
            if options.use_soc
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

                let (soc_hess, soc_chol, soc_c): (&[f64], Option<&[f64]>, &[f64]) =
                    if aug_gamma > 0.0 {
                        hess_conv.build_soc_c(&grad[..n], jh, &h_soc[..m_h], aug_gamma);
                        (
                            &hess_conv.h_aug[..n * n],
                            Some(&hess_conv.chol_l[..n * n]),
                            &hess_conv.c_soc[..n],
                        )
                    } else if matches!(hess_mode, SmallHessianMode::ExactDirect) {
                        (
                            &exact_h_buf[..n * n],
                            Some(&hess_conv.chol_l[..n * n]),
                            &grad[..n],
                        )
                    } else {
                        (&b_mat[..n * n], None, &grad[..n])
                    };

                let soc_prob = SmallQpProblem {
                    n,
                    m_h,
                    m_g,
                    b_mat: soc_hess,
                    chol_l: soc_chol,
                    c_vec: soc_c,
                    jh,
                    h: &h_soc[..m_h],
                    jg,
                    g: &g_soc[..m_g],
                    d_lower: &d_lower[..n],
                    d_upper: &d_upper[..n],
                };

                let soc_solved = match qp_ws.solve(soc_prob, false) {
                    SmallQpOutcome::Optimal => {
                        for i in 0..n {
                            x_trial[i] = x[i] + qp_ws.d[i];
                        }
                        true
                    }
                    SmallQpOutcome::Fallback => {
                        let fb =
                            fallback_qp.get_or_insert_with(|| ConvexQpWorkspace::new(n, m_h, m_g));

                        if matches!(
                            fb.solve_convex_qp(
                                soc_hess,
                                soc_c,
                                jh,
                                &h_soc[..m_h],
                                jg,
                                &g_soc[..m_g],
                                &d_lower[..n],
                                &d_upper[..n],
                            ),
                            Ok(true)
                        ) {
                            for i in 0..n {
                                x_trial[i] = x[i] + fb.d[i];
                            }
                            true
                        } else {
                            false
                        }
                    }
                    SmallQpOutcome::Infeasible => false,
                };

                if soc_solved {
                    if let Some(b) = bounds {
                        b.project_into(&mut x_trial[..n]);
                    }

                    if let Ok(fv) = problem.eval_all_values(
                        &x_trial[..n],
                        &mut h_trial[..m_h],
                        &mut g_trial[..m_g],
                    ) && fv.is_finite()
                        && h_trial[..m_h].iter().all(|v| v.is_finite())
                        && g_trial[..m_g].iter().all(|v| v.is_finite())
                    {
                        eval_count += 1;
                        let t_soc = sqp_violation_l1(&h_trial[..m_h], &g_trial[..m_g]);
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
            trust_radius *= 0.25;
            filter.clear();
            qp_ws.clear_warm_start();

            if trust_radius < options.min_trust_radius {
                termination = TerminationReason::Stalled;
                break;
            }

            continue;
        }

        if (alpha - 1.0).abs() < 1e-12 && d_inf >= 0.8 * trust_radius {
            trust_radius = (trust_radius * 2.0).min(options.max_trust_radius);
        } else if alpha < 0.25 {
            trust_radius = (trust_radius * 0.5).max(options.min_trust_radius);
        }

        if have_grad_new {
            f_val = f_new;
        } else if analytic_derivs {
            f_val = eval_obj_grad(
                problem,
                &x_trial[..n],
                &mut grad_new[..n],
                &mut eval_count,
                &mut grad_count,
            )?;
        } else {
            f_val = f_new;
            eval_obj_grad_fd_only(
                problem,
                &x_trial[..n],
                &mut grad_new[..n],
                &mut eval_count,
                &mut grad_count,
            )?;
        }

        if analytic_derivs {
            if m_h > 0 || m_g > 0 {
                let (jh_slice, jg_rest) = jac_new.split_at_mut(jh_len);
                problem.eval_constraint_jacobians(
                    &x_trial[..n],
                    jh_slice,
                    &mut jg_rest[..jg_len],
                )?;
            }
        } else {
            if m_h > 0 {
                eval_eq_jac(
                    problem,
                    &x_trial[..n],
                    &mut jac_new[..jh_len],
                    &mut eval_count,
                )?;
            }

            if m_g > 0 {
                eval_ineq_jac(
                    problem,
                    &x_trial[..n],
                    &mut jac_new[jh_len..jh_len + jg_len],
                    &mut eval_count,
                )?;
            }
        }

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

        let jh_new = &jac_new[..jh_len];
        let jg_new = &jac_new[jh_len..jh_len + jg_len];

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
            &mut b_mat[..n * n],
            n,
            &s_step[..n],
            &y_lag[..n],
            &mut bfgs_bs[..n],
            &mut bfgs_r[..n],
        );

        x[..n].copy_from_slice(&x_trial[..n]);
        grad[..n].copy_from_slice(&grad_new[..n]);

        if m_h > 0 {
            h[..m_h].copy_from_slice(&h_trial[..m_h]);
            jac[..jh_len].copy_from_slice(&jac_new[..jh_len]);
        }

        if m_g > 0 {
            g[..m_g].copy_from_slice(&g_trial[..m_g]);
            jac[jh_len..jh_len + jg_len].copy_from_slice(&jac_new[jh_len..jh_len + jg_len]);
        }
    }

    let jh = &jac[..jh_len];
    let jg = &jac[jh_len..jh_len + jg_len];
    let (p_feas, d_feas, comp) = compute_dense_kkt(DenseKktView {
        x: &x[..n],
        grad: &grad[..n],
        h: &h[..m_h],
        g: &g[..m_g],
        jh,
        jg,
        lambda_h: &lambda_h[..m_h],
        lambda_g: &lambda_g[..m_g],
        z_l: &z_l[..n],
        z_u: &z_u[..n],
        bounds,
    });

    Ok(ConstrainedResult {
        x: x[..n].to_vec(),
        value: f_val,
        lambda_g: lambda_g[..m_g].to_vec(),
        lambda_h: lambda_h[..m_h].to_vec(),
        z_lower: z_l[..n].to_vec(),
        z_upper: z_u[..n].to_vec(),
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
