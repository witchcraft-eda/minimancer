//! Limited-Memory Symmetric Rank-1 Trust-Region solver (`LimitedMemorySr1TrustRegion`).
//!
//! Uses the Byrd–Nocedal–Schnabel compact L-SR1 representation
//! $$B_k = \gamma_k I + \Psi_k M_k^{-1} \Psi_k^\top, \qquad \Psi_k = Y_k - \gamma_k S_k$$
//! paired with the exact Brust–Erway–Marcia (2017) trust-region subproblem solve:
//! 1. Thin reorthogonalized QR factorization $\Psi_k = Q R$ ($Q \in \mathbb{R}^{n \times r}$).
//! 2. Exact $r \times r$ symmetric eigendecomposition $R M_k^{-1} R^\top = U \hat{\Lambda} U^\top$.
//! 3. Exact Moré–Sorensen secular equation solve (including hard-case negative-curvature
//!    eigenvector steps) to machine precision in $O(m^2 n + m^3)$ flops and $O(m \cdot n)$
//!    memory with **zero warm-loop heap allocations**.
//!
//! Unlike L-BFGS, L-SR1 builds genuinely indefinite curvature approximations that
//! accurately capture negative eigenvalues and escape nonconvex saddle points.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    Error, Objective, OptimizationResult, Result, StopSignal, TerminationReason,
};

use crate::deriv::central_diff_grad_with_f0_into;
use crate::newton_cg::jacobi_symmetric_eigen_small;

/// Configuration options for [`LimitedMemorySr1TrustRegion`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LimitedMemorySr1Options {
    /// Number of L-SR1 curvature pairs retained (`m`, default `8`).
    pub memory: usize,
    /// Maximum outer trust-region iterations (default `1000`).
    pub max_iterations: usize,
    /// Gradient infinity-norm stopping tolerance (default `1e-8`).
    pub grad_tol: f64,
    /// Initial trust-region radius $\Delta_0 > 0$ (default `1.0`).
    pub initial_trust_radius: f64,
    /// Maximum trust-region radius $\Delta_{\max}$ (default `1e4`).
    pub max_trust_radius: f64,
    /// Minimum trust-region radius before stagnation exit (default `1e-12`).
    pub min_trust_radius: f64,
    /// Step acceptance threshold $\eta \in (0, 0.25)$ (default `1e-3`).
    pub eta: f64,
    /// SR1 denominator safeguard $r_{\text{sr1}} \in (0, 1)$ in
    /// $|s^\top (y - B s)| \ge r_{\text{sr1}} \|s\|_2 \|y - B s\|_2$ (default `1e-8`).
    pub sr1_safeguard: f64,
    /// Optional explicit finite-difference step when analytical gradient is absent.
    pub fd_step: Option<f64>,
}

impl Default for LimitedMemorySr1Options {
    fn default() -> Self {
        Self {
            memory: 8,
            max_iterations: 1000,
            grad_tol: 1e-8,
            initial_trust_radius: 1.0,
            max_trust_radius: 1e4,
            min_trust_radius: 1e-12,
            eta: 1e-3,
            sr1_safeguard: 1e-8,
            fd_step: None,
        }
    }
}

/// Summary of a zero-allocation [`LimitedMemorySr1TrustRegion::solve_in_place`] run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimitedMemorySr1StepSummary {
    /// Final objective value $f(x^*)$.
    pub value: f64,
    /// Final gradient infinity norm $\|\nabla f(x^*)\|_\infty$.
    pub grad_norm: f64,
    /// Total objective evaluations.
    pub evaluations: usize,
    /// Total gradient evaluations.
    pub gradient_evaluations: usize,
    /// Outer trust-region iterations completed.
    pub iterations: usize,
    /// Number of steps where the L-SR1 model had negative curvature ($\lambda_{\min} < 0$).
    pub negative_curvature_steps: usize,
    /// Termination status.
    pub termination: TerminationReason,
}

/// Reusable $O(m \cdot n)$ workspace guaranteeing **zero heap allocations** inside
/// warm [`LimitedMemorySr1TrustRegion`] iterations.
pub struct LimitedMemorySr1Workspace {
    dim: usize,
    memory: usize,
    x: Vec<f64>,
    x_trial: Vec<f64>,
    g: Vec<f64>,
    g_trial: Vec<f64>,
    p: Vec<f64>,
    s_cur: Vec<f64>,
    y_cur: Vec<f64>,
    bs_cur: Vec<f64>,
    g_perp: Vec<f64>,
    fd_work: Vec<f64>,
    // Packed O(m * n) history and orthonormal thin-QR basis Q of Psi = Y - gamma S.
    s_hist: Vec<f64>,
    y_hist: Vec<f64>,
    q_mat: Vec<f64>,
    // Small O(m^2) matrices.
    ss_mat: Vec<f64>,
    sy_mat: Vec<f64>,
    m_mat: Vec<f64>,
    m_u: Vec<f64>,
    m_eigvals: Vec<f64>,
    m_inv: Vec<f64>,
    r_mat: Vec<f64>,
    rm_tmp: Vec<f64>,
    a_mat: Vec<f64>,
    u_mat: Vec<f64>,
    eigvals: Vec<f64>,
    qt_g: Vec<f64>,
    g_par: Vec<f64>,
    coeff_par: Vec<f64>,
    coeff_q: Vec<f64>,
    psi_t_s: Vec<f64>,
    m_inv_psi_s: Vec<f64>,
}

impl LimitedMemorySr1Workspace {
    /// Pre-allocate all $O(m \cdot n)$ buffers for `dim` variables and `memory` pairs.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or `memory == 0`.
    pub fn new(dim: usize, memory: usize) -> Result<Self> {
        if dim == 0 || memory == 0 {
            return Err(Error::InvalidParameter(
                "LimitedMemorySr1Workspace requires dim >= 1 and memory >= 1",
            ));
        }

        let m2 = memory * memory;

        Ok(Self {
            dim,
            memory,
            x: vec![0.0_f64; dim],
            x_trial: vec![0.0_f64; dim],
            g: vec![0.0_f64; dim],
            g_trial: vec![0.0_f64; dim],
            p: vec![0.0_f64; dim],
            s_cur: vec![0.0_f64; dim],
            y_cur: vec![0.0_f64; dim],
            bs_cur: vec![0.0_f64; dim],
            g_perp: vec![0.0_f64; dim],
            fd_work: vec![0.0_f64; dim],
            s_hist: vec![0.0_f64; memory * dim],
            y_hist: vec![0.0_f64; memory * dim],
            q_mat: vec![0.0_f64; memory * dim],
            ss_mat: vec![0.0_f64; m2],
            sy_mat: vec![0.0_f64; m2],
            m_mat: vec![0.0_f64; m2],
            m_u: vec![0.0_f64; m2],
            m_eigvals: vec![0.0_f64; memory],
            m_inv: vec![0.0_f64; m2],
            r_mat: vec![0.0_f64; m2],
            rm_tmp: vec![0.0_f64; m2],
            a_mat: vec![0.0_f64; m2],
            u_mat: vec![0.0_f64; m2],
            eigvals: vec![0.0_f64; memory],
            qt_g: vec![0.0_f64; memory],
            g_par: vec![0.0_f64; memory],
            coeff_par: vec![0.0_f64; memory],
            coeff_q: vec![0.0_f64; memory],
            psi_t_s: vec![0.0_f64; memory],
            m_inv_psi_s: vec![0.0_f64; memory],
        })
    }

    /// Borrow the current iterate stored in this workspace.
    #[inline]
    #[must_use]
    pub fn current_x(&self) -> &[f64] {
        &self.x
    }

    /// Borrow the current gradient stored in this workspace.
    #[inline]
    #[must_use]
    pub fn current_grad(&self) -> &[f64] {
        &self.g
    }
}

/// Compact Limited-Memory SR1 Trust-Region solver (`L-SR1-TR`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LimitedMemorySr1TrustRegion {
    options: LimitedMemorySr1Options,
}

impl LimitedMemorySr1TrustRegion {
    /// Construct a new [`LimitedMemorySr1TrustRegion`] solver.
    #[inline]
    #[must_use]
    pub const fn new(options: LimitedMemorySr1Options) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &LimitedMemorySr1Options {
        &self.options
    }

    /// Minimize `problem` starting from `x0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, non-finite inputs, or
    /// callback failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<OptimizationResult>
    where
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let mut ws = LimitedMemorySr1Workspace::new(problem.dim(), self.options.memory.max(1))?;
        let summary = self.solve_in_place(problem, x0, stop, &mut ws)?;

        Ok(OptimizationResult {
            x: ws.x.clone(),
            value: summary.value,
            grad_norm: summary.grad_norm,
            constraint_violation: 0.0,
            evaluations: summary.evaluations,
            gradient_evaluations: summary.gradient_evaluations,
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    /// Minimize `problem` reusing `ws` with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, non-finite inputs, or
    /// callback failures.
    #[allow(clippy::too_many_lines)]
    pub fn solve_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
        ws: &mut LimitedMemorySr1Workspace,
    ) -> Result<LimitedMemorySr1StepSummary>
    where
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();

        if x0.len() != n || ws.dim != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }

        if !x0.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        if !(0.0 < self.options.eta && self.options.eta < 0.25)
            || !(self.options.initial_trust_radius > 0.0
                && self.options.initial_trust_radius.is_finite())
            || !self.options.max_trust_radius.is_finite()
            || self.options.max_trust_radius < self.options.initial_trust_radius
        {
            return Err(Error::InvalidParameter(
                "invalid LimitedMemorySr1TrustRegion parameters",
            ));
        }

        ws.x.copy_from_slice(x0);

        let mut evaluations = 0_usize;
        let mut gradient_evaluations = 0_usize;
        let mut negative_curvature_steps = 0_usize;

        let mut fx = eval_value_grad(
            problem,
            &ws.x,
            self.options.fd_step,
            &mut ws.fd_work,
            &mut ws.g,
            &mut evaluations,
            &mut gradient_evaluations,
        )?;

        let mut grad_norm = inf_norm(&ws.g);

        if grad_norm <= self.options.grad_tol {
            return Ok(LimitedMemorySr1StepSummary {
                value: fx,
                grad_norm,
                evaluations,
                gradient_evaluations,
                iterations: 0,
                negative_curvature_steps: 0,
                termination: TerminationReason::GradientTolerance,
            });
        }

        let mut cur_m = 0_usize;
        let mut gamma = 1.0_f64;
        let mut delta = self.options.initial_trust_radius;
        let mut iterations = 0_usize;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut m_valid = false;

        while iterations < self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            // Build exact compact L-SR1 eigendecomposition and solve trust-region subproblem.
            let sub = solve_exact_lsr1_tr_subproblem(n, cur_m, gamma, delta, ws, &mut m_valid);

            if sub.had_negative_curvature {
                negative_curvature_steps += 1;
            }

            if !sub.pred.is_finite() || sub.pred <= 0.0 || sub.p_norm <= 0.0 {
                if cur_m > 0 {
                    cur_m = 0;
                    gamma = 1.0;
                    m_valid = false;
                    continue;
                }

                termination = TerminationReason::Stalled;
                break;
            }

            for i in 0..n {
                ws.x_trial[i] = ws.x[i] + ws.p[i];
            }

            let trial_res = eval_value_grad(
                problem,
                &ws.x_trial,
                self.options.fd_step,
                &mut ws.fd_work,
                &mut ws.g_trial,
                &mut evaluations,
                &mut gradient_evaluations,
            );

            let (rho, f_trial_opt) = match trial_res {
                Ok(ft) if ft.is_finite() => ((fx - ft) / sub.pred, Some(ft)),
                _ => (-1.0, None),
            };

            // Compute secant pair (s, y) even on rejected steps (key L-SR1 property!).
            if f_trial_opt.is_some() {
                let mut ss = 0.0_f64;
                let mut sy = 0.0_f64;
                let mut yy = 0.0_f64;

                for i in 0..n {
                    let si = ws.p[i];
                    let yi = ws.g_trial[i] - ws.g[i];
                    ws.s_cur[i] = si;
                    ws.y_cur[i] = yi;
                    ss += si * si;
                    sy += si * yi;
                    yy += yi * yi;
                }

                // Compute B_k * s_cur in O(m * n) to check SR1 safeguard!
                apply_compact_lsr1_matvec(n, cur_m, gamma, m_valid, ws);

                let mut resid_norm_sq = 0.0_f64;
                let mut s_dot_resid = 0.0_f64;

                for i in 0..n {
                    let ri = ws.y_cur[i] - ws.bs_cur[i];
                    resid_norm_sq += ri * ri;
                    s_dot_resid += ws.s_cur[i] * ri;
                }

                let lhs = s_dot_resid.abs();
                let rhs = self.options.sr1_safeguard * ss.sqrt() * resid_norm_sq.sqrt();

                if ss > 1e-28 && lhs >= rhs && lhs > 1e-28 {
                    push_sr1_pair(n, ws, &mut cur_m, sy, ss);

                    if sy > 1e-12 * (ss * yy).sqrt().max(1e-30) {
                        gamma = (yy / sy).clamp(1e-4, 1e6);
                    } else if sy < -1e-12 * (ss * yy).sqrt().max(1e-30) {
                        // Keep gamma positive and well-separated from negative curvature
                        // so M_k stays nonsingular while Psi M^{-1} Psi^T captures the
                        // exact negative eigenvalue!
                        gamma = (yy / sy.abs()).clamp(1e-2, 1e5);
                    }
                }
            }

            // Trust-region acceptance and radius update (Conn–Gould–Toint / Nocedal–Wright Alg 6.2).
            if rho > self.options.eta
                && let Some(f_trial) = f_trial_opt
            {
                ws.x.copy_from_slice(&ws.x_trial);
                ws.g.copy_from_slice(&ws.g_trial);
                fx = f_trial;
                grad_norm = inf_norm(&ws.g);
            }

            if rho > 0.75 {
                if sub.p_norm >= 0.8 * delta {
                    delta = (2.0 * delta).min(self.options.max_trust_radius);
                }
            } else if rho < 0.1 {
                delta = 0.5 * sub.p_norm.min(delta);
            }

            iterations += 1;

            if grad_norm <= self.options.grad_tol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            if delta < self.options.min_trust_radius {
                termination = if grad_norm <= self.options.grad_tol * 10.0 {
                    TerminationReason::GradientTolerance
                } else {
                    TerminationReason::StepTolerance
                };
                break;
            }
        }

        Ok(LimitedMemorySr1StepSummary {
            value: fx,
            grad_norm,
            evaluations,
            gradient_evaluations,
            iterations,
            negative_curvature_steps,
            termination,
        })
    }
}

struct SubproblemResult {
    pred: f64,
    p_norm: f64,
    had_negative_curvature: bool,
}

/// Exact Brust–Erway–Marcia (2017) L-SR1 trust-region subproblem solve:
/// $\min_{\|p\|_2 \le \Delta} g^\top p + \frac{1}{2} p^\top B_k p$.
#[allow(clippy::too_many_lines)]
fn solve_exact_lsr1_tr_subproblem(
    n: usize,
    cur_m: usize,
    gamma_in: f64,
    delta: f64,
    ws: &mut LimitedMemorySr1Workspace,
    m_valid_out: &mut bool,
) -> SubproblemResult {
    let cap = ws.memory;
    let g_norm_sq = dot(&ws.g, &ws.g);
    let g_norm = g_norm_sq.sqrt();

    if g_norm <= 1e-300 {
        ws.p.fill(0.0);
        *m_valid_out = false;

        return SubproblemResult {
            pred: 0.0,
            p_norm: 0.0,
            had_negative_curvature: false,
        };
    }

    if cur_m == 0 {
        *m_valid_out = false;
        let step_scale = (1.0 / gamma_in.max(1e-12)).min(delta / g_norm);

        for i in 0..n {
            ws.p[i] = -step_scale * ws.g[i];
        }

        let p_norm = step_scale * g_norm;
        let pred = step_scale * g_norm_sq - 0.5 * gamma_in * p_norm * p_norm;

        return SubproblemResult {
            pred: pred.max(0.0),
            p_norm,
            had_negative_curvature: false,
        };
    }

    // 1. Assemble M_k = D_k + L_k + L_k^T - gamma * S_k^T S_k and invert via Jacobi eigen.
    //    If gamma lands on a singular eigenvalue of M_k, slightly perturb gamma.
    let mut gamma = gamma_in.max(1e-8);
    let mut inv_ok = false;

    for shift_try in 0..4 {
        if shift_try > 0 {
            gamma *= 1.37;
        }

        for i in 0..cur_m {
            for j in 0..=i {
                // D_k + L_k + L_k^T: for i >= j, entry is (S^T Y)_{i, j}.
                let val = ws.sy_mat[i * cap + j] - gamma * ws.ss_mat[i * cap + j];
                ws.m_mat[i * cur_m + j] = val;
                ws.m_mat[j * cur_m + i] = val;
            }
        }

        jacobi_symmetric_eigen_small(
            cur_m,
            &mut ws.m_mat[..cur_m * cur_m],
            &mut ws.m_u[..cur_m * cur_m],
            &mut ws.m_eigvals[..cur_m],
        );

        let max_ev = ws.m_eigvals[..cur_m]
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if max_ev <= 1e-24 {
            continue;
        }

        let min_ev = ws.m_eigvals[..cur_m]
            .iter()
            .fold(f64::INFINITY, |acc, &v| acc.min(v.abs()));

        if min_ev > 1e-11 * max_ev {
            // Reconstruct M^{-1} = U diag(1/lambda) U^T.
            for r in 0..cur_m {
                for c in 0..=r {
                    let mut acc = 0.0_f64;

                    for k in 0..cur_m {
                        acc += ws.m_u[r * cur_m + k] * ws.m_u[c * cur_m + k] / ws.m_eigvals[k];
                    }

                    ws.m_inv[r * cur_m + c] = acc;
                    ws.m_inv[c * cur_m + r] = acc;
                }
            }

            inv_ok = true;
            break;
        }
    }

    if !inv_ok {
        // Fallback to pure scaled steepest-descent trust-region step.
        *m_valid_out = false;
        let step_scale = (1.0 / gamma).min(delta / g_norm);

        for i in 0..n {
            ws.p[i] = -step_scale * ws.g[i];
        }

        let p_norm = step_scale * g_norm;
        let pred = step_scale * g_norm_sq - 0.5 * gamma * p_norm * p_norm;

        return SubproblemResult {
            pred: pred.max(0.0),
            p_norm,
            had_negative_curvature: false,
        };
    }

    *m_valid_out = true;

    // 2. Thin reorthogonalized Modified Gram–Schmidt QR of Psi = Y - gamma * S -> Q (n x r), R (r x cur_m).
    ws.r_mat[..cur_m * cur_m].fill(0.0);

    let mut rank = 0_usize;

    for col in 0..cur_m {
        let src_off = col * n;
        let dst_off = rank * n;

        let mut col_norm_sq = 0.0_f64;

        for i in 0..n {
            let psi_i = ws.y_hist[src_off + i] - gamma * ws.s_hist[src_off + i];
            ws.q_mat[dst_off + i] = psi_i;
            col_norm_sq += psi_i * psi_i;
        }

        let orig_norm = col_norm_sq.sqrt();

        // Two-pass MGS for machine-precision orthogonality of Q.
        for _pass in 0..2 {
            for prev in 0..rank {
                let prev_off = prev * n;
                let mut h = 0.0_f64;

                for i in 0..n {
                    h += ws.q_mat[prev_off + i] * ws.q_mat[dst_off + i];
                }

                ws.r_mat[prev * cur_m + col] += h;

                for i in 0..n {
                    ws.q_mat[dst_off + i] -= h * ws.q_mat[prev_off + i];
                }
            }
        }

        let mut rem_norm_sq = 0.0_f64;

        for i in 0..n {
            let qi = ws.q_mat[dst_off + i];
            rem_norm_sq += qi * qi;
        }

        let rem_norm = rem_norm_sq.sqrt();

        if rem_norm > 1e-12 * orig_norm.max(1e-30) {
            ws.r_mat[rank * cur_m + col] = rem_norm;
            let inv_rem = 1.0 / rem_norm;

            for i in 0..n {
                ws.q_mat[dst_off + i] *= inv_rem;
            }

            rank += 1;
        }
    }

    if rank == 0 {
        let step_scale = (1.0 / gamma).min(delta / g_norm);

        for i in 0..n {
            ws.p[i] = -step_scale * ws.g[i];
        }

        let p_norm = step_scale * g_norm;
        let pred = step_scale * g_norm_sq - 0.5 * gamma * p_norm * p_norm;

        return SubproblemResult {
            pred: pred.max(0.0),
            p_norm,
            had_negative_curvature: false,
        };
    }

    // 3. Form A = R * M^{-1} * R^T (rank x rank) and eigensolve A = U * Lambda_hat * U^T.
    for i in 0..rank {
        for j in 0..cur_m {
            let mut acc = 0.0_f64;

            for k in 0..cur_m {
                acc += ws.r_mat[i * cur_m + k] * ws.m_inv[k * cur_m + j];
            }

            ws.rm_tmp[i * cur_m + j] = acc;
        }
    }

    for i in 0..rank {
        for j in 0..=i {
            let mut acc = 0.0_f64;

            for k in 0..cur_m {
                acc += ws.rm_tmp[i * cur_m + k] * ws.r_mat[j * cur_m + k];
            }

            ws.a_mat[i * rank + j] = acc;
            ws.a_mat[j * rank + i] = acc;
        }
    }

    jacobi_symmetric_eigen_small(
        rank,
        &mut ws.a_mat[..rank * rank],
        &mut ws.u_mat[..rank * rank],
        &mut ws.eigvals[..rank],
    );

    // Shift eigenvalues: lambda_i = gamma + eigvals[i].
    let mut lambda_min = if rank < n { gamma } else { f64::INFINITY };
    let mut min_par_idx = None;

    for (i, ev) in ws.eigvals.iter_mut().enumerate().take(rank) {
        *ev += gamma;

        if *ev < lambda_min {
            lambda_min = *ev;
            min_par_idx = Some(i);
        }
    }

    let had_negative_curvature = lambda_min < 0.0;

    // 4. Project gradient g into eigenbasis: qt_g = Q^T g, g_par = U^T (Q^T g), g_perp = g - Q (Q^T g).
    ws.g_perp.copy_from_slice(&ws.g);

    for j in 0..rank {
        let q_off = j * n;
        let qg = dot(&ws.q_mat[q_off..q_off + n], &ws.g);
        ws.qt_g[j] = qg;

        for i in 0..n {
            ws.g_perp[i] -= qg * ws.q_mat[q_off + i];
        }
    }

    let g_perp_norm_sq = dot(&ws.g_perp, &ws.g_perp);

    for i in 0..rank {
        let mut acc = 0.0_f64;

        for j in 0..rank {
            acc += ws.u_mat[j * rank + i] * ws.qt_g[j];
        }

        ws.g_par[i] = acc;
    }

    // 5. Solve the exact (rank + 1)-dimensional Moré–Sorensen trust-region subproblem!
    let mut sigma_star = 0.0_f64;
    let mut hard_case_tau = 0.0_f64;
    let mut hard_case_idx: Option<usize> = None;

    if lambda_min > 0.0 {
        // Check interior unconstrained Newton solution first.
        let mut p_sq = g_perp_norm_sq / (gamma * gamma);

        for i in 0..rank {
            let ci = -ws.g_par[i] / ws.eigvals[i];
            ws.coeff_par[i] = ci;
            p_sq += ci * ci;
        }

        if p_sq <= delta * delta {
            return reconstruct_lsr1_step(
                n,
                rank,
                gamma,
                0.0,
                None,
                0.0,
                had_negative_curvature,
                ws,
            );
        }
    }

    // Boundary solution: sigma >= max(0, -lambda_min).
    let sigma_lower = (-lambda_min).max(0.0);

    // Check for the hard case at sigma = -lambda_min when lambda_min <= 0!
    let tol_eig = 1e-11 * lambda_min.abs().max(gamma).max(1.0);
    let mut g_min_sq = 0.0_f64;

    for i in 0..rank {
        if (ws.eigvals[i] - lambda_min).abs() <= tol_eig {
            g_min_sq += ws.g_par[i] * ws.g_par[i];
        }
    }

    if rank < n && (gamma - lambda_min).abs() <= tol_eig {
        g_min_sq += g_perp_norm_sq;
    }

    let mut is_hard_case = false;

    if lambda_min <= 0.0 && g_min_sq <= 1e-22 * g_norm_sq.max(1e-30) {
        let mut p_other_sq = if rank < n && (gamma - lambda_min).abs() > tol_eig {
            let denom = gamma + sigma_lower;
            g_perp_norm_sq / (denom * denom)
        } else {
            0.0
        };

        for i in 0..rank {
            if (ws.eigvals[i] - lambda_min).abs() > tol_eig {
                let denom = ws.eigvals[i] + sigma_lower;
                let ci = -ws.g_par[i] / denom;
                p_other_sq += ci * ci;
            }
        }

        if p_other_sq <= delta * delta {
            is_hard_case = true;
            sigma_star = sigma_lower;
            hard_case_tau = (delta * delta - p_other_sq).max(0.0).sqrt();
            hard_case_idx = min_par_idx;

            for i in 0..rank {
                if (ws.eigvals[i] - lambda_min).abs() > tol_eig {
                    ws.coeff_par[i] = -ws.g_par[i] / (ws.eigvals[i] + sigma_star);
                } else {
                    ws.coeff_par[i] = 0.0;
                }
            }
        }
    }

    if !is_hard_case {
        // Safeguarded Moré–Sorensen Newton solve of phi(sigma) = 1 / ||p(sigma)|| - 1 / delta = 0
        // on (sigma_lower, sigma_upper].
        let mut lo = sigma_lower;
        let mut hi = (sigma_lower + g_norm / delta).max(sigma_lower + 1.0);

        while secular_p_norm(
            rank,
            n,
            gamma,
            hi,
            g_perp_norm_sq,
            &ws.eigvals[..rank],
            &ws.g_par[..rank],
        ) > delta
        {
            hi *= 2.0;

            if hi > 1e18 {
                break;
            }
        }

        let mut sigma = (lo + 1e-6 * (hi - lo).max(1.0)).min(0.5 * (lo + hi));

        for _ in 0..60 {
            let (p_norm, p_norm_deriv) = secular_norm_and_deriv(
                rank,
                n,
                gamma,
                sigma,
                g_perp_norm_sq,
                &ws.eigvals[..rank],
                &ws.g_par[..rank],
            );

            if !p_norm.is_finite() || p_norm <= 1e-300 {
                sigma = 0.5 * (lo + hi);
                continue;
            }

            let phi = 1.0 / p_norm - 1.0 / delta;

            if (p_norm - delta).abs() <= 1e-12 * delta || (hi - lo) <= 1e-14 * sigma.max(1.0) {
                break;
            }

            if p_norm > delta {
                lo = lo.max(sigma);
            } else {
                hi = hi.min(sigma);
            }

            // phi'(sigma) = -p_norm_deriv / p_norm^2 > 0.
            let phi_deriv = -p_norm_deriv / (p_norm * p_norm);

            let newton = if phi_deriv.is_finite() && phi_deriv > 1e-30 {
                sigma - phi / phi_deriv
            } else {
                0.5 * (lo + hi)
            };

            if newton > lo && newton < hi {
                sigma = newton;
            } else {
                sigma = 0.5 * (lo + hi);
            }
        }

        sigma_star = sigma;

        for i in 0..rank {
            let denom = (ws.eigvals[i] + sigma_star).max(1e-15);
            ws.coeff_par[i] = -ws.g_par[i] / denom;
        }
    }

    reconstruct_lsr1_step(
        n,
        rank,
        gamma,
        sigma_star,
        hard_case_idx,
        hard_case_tau,
        had_negative_curvature,
        ws,
    )
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_lsr1_step(
    n: usize,
    rank: usize,
    gamma: f64,
    sigma_star: f64,
    hard_case_idx: Option<usize>,
    hard_case_tau: f64,
    had_negative_curvature: bool,
    ws: &mut LimitedMemorySr1Workspace,
) -> SubproblemResult {
    if let Some(h_idx) = hard_case_idx
        && hard_case_tau > 0.0
    {
        // Choose sign of hard-case eigenvector shift so g_par * coeff <= 0.
        let sign = if ws.g_par[h_idx] > 0.0 { -1.0 } else { 1.0 };
        ws.coeff_par[h_idx] += sign * hard_case_tau;
    }

    // coeff_q = U * coeff_par (length rank).
    for j in 0..rank {
        let mut acc = 0.0_f64;

        for i in 0..rank {
            acc += ws.u_mat[j * rank + i] * ws.coeff_par[i];
        }

        ws.coeff_q[j] = acc;
    }

    // p = -1 / (gamma + sigma_star) * g_perp + Q * coeff_q.
    let perp_denom = gamma + sigma_star;
    let perp_scale = if perp_denom.abs() > 1e-15 {
        -1.0 / perp_denom
    } else {
        0.0
    };

    for i in 0..n {
        ws.p[i] = perp_scale * ws.g_perp[i];
    }

    for j in 0..rank {
        let q_off = j * n;
        let cj = ws.coeff_q[j];

        for i in 0..n {
            ws.p[i] += cj * ws.q_mat[q_off + i];
        }
    }

    // Exact model reduction in eigenbasis:
    // q(p) = sum_i (g_par[i] * c_i + 0.5 * lambda_i * c_i^2) + g_perp^T p_perp + 0.5 * gamma * ||p_perp||^2.
    let g_perp_norm_sq = dot(&ws.g_perp, &ws.g_perp);
    let mut q_val =
        perp_scale * g_perp_norm_sq + 0.5 * gamma * perp_scale * perp_scale * g_perp_norm_sq;

    for i in 0..rank {
        let ci = ws.coeff_par[i];
        q_val += ws.g_par[i] * ci + 0.5 * ws.eigvals[i] * ci * ci;
    }

    let p_norm = dot(&ws.p, &ws.p).sqrt();

    SubproblemResult {
        pred: -q_val,
        p_norm,
        had_negative_curvature,
    }
}

#[inline]
fn secular_p_norm(
    rank: usize,
    n: usize,
    gamma: f64,
    sigma: f64,
    g_perp_norm_sq: f64,
    eigvals: &[f64],
    g_par: &[f64],
) -> f64 {
    let mut sum = if rank < n {
        let d = (gamma + sigma).max(1e-30);
        g_perp_norm_sq / (d * d)
    } else {
        0.0
    };

    for i in 0..rank {
        let d = (eigvals[i] + sigma).max(1e-30);
        sum += (g_par[i] * g_par[i]) / (d * d);
    }

    sum.sqrt()
}

#[inline]
fn secular_norm_and_deriv(
    rank: usize,
    n: usize,
    gamma: f64,
    sigma: f64,
    g_perp_norm_sq: f64,
    eigvals: &[f64],
    g_par: &[f64],
) -> (f64, f64) {
    let mut sum = 0.0_f64;
    let mut sum_cube = 0.0_f64;

    if rank < n {
        let d = (gamma + sigma).max(1e-30);
        let term = g_perp_norm_sq / (d * d);
        sum += term;
        sum_cube += term / d;
    }

    for i in 0..rank {
        let d = (eigvals[i] + sigma).max(1e-30);
        let term = (g_par[i] * g_par[i]) / (d * d);
        sum += term;
        sum_cube += term / d;
    }

    let norm = sum.sqrt();
    let deriv = if norm > 1e-300 { -sum_cube / norm } else { 0.0 };

    (norm, deriv)
}

/// Apply compact L-SR1 matrix-vector product `bs_cur = B_k * s_cur` in $O(m \cdot n)$ flops.
fn apply_compact_lsr1_matvec(
    n: usize,
    cur_m: usize,
    gamma: f64,
    m_valid: bool,
    ws: &mut LimitedMemorySr1Workspace,
) {
    for i in 0..n {
        ws.bs_cur[i] = gamma * ws.s_cur[i];
    }

    if cur_m == 0 || !m_valid {
        return;
    }

    // psi_t_s[k] = (y_k - gamma * s_k)^T s_cur.
    for k in 0..cur_m {
        let off = k * n;
        let mut acc = 0.0_f64;

        for i in 0..n {
            acc += (ws.y_hist[off + i] - gamma * ws.s_hist[off + i]) * ws.s_cur[i];
        }

        ws.psi_t_s[k] = acc;
    }

    // m_inv_psi_s = M^{-1} * psi_t_s.
    for j in 0..cur_m {
        let mut acc = 0.0_f64;

        for k in 0..cur_m {
            acc += ws.m_inv[j * cur_m + k] * ws.psi_t_s[k];
        }

        ws.m_inv_psi_s[j] = acc;
    }

    // bs_cur += Psi * m_inv_psi_s.
    for j in 0..cur_m {
        let off = j * n;
        let cj = ws.m_inv_psi_s[j];

        for i in 0..n {
            ws.bs_cur[i] += cj * (ws.y_hist[off + i] - gamma * ws.s_hist[off + i]);
        }
    }
}

/// Incrementally update packed `(S, Y)` history and Gram matrices `S^T S`, `S^T Y` in $O(m \cdot n)$.
fn push_sr1_pair(
    n: usize,
    ws: &mut LimitedMemorySr1Workspace,
    cur_m: &mut usize,
    sy: f64,
    ss: f64,
) {
    let cap = ws.memory;

    if *cur_m == cap {
        ws.s_hist.copy_within(n..(cap * n), 0);
        ws.y_hist.copy_within(n..(cap * n), 0);

        for i in 0..(cap - 1) {
            let src_row = (i + 1) * cap;
            let dst_row = i * cap;

            for j in 0..(cap - 1) {
                ws.sy_mat[dst_row + j] = ws.sy_mat[src_row + j + 1];
                ws.ss_mat[dst_row + j] = ws.ss_mat[src_row + j + 1];
            }
        }

        *cur_m -= 1;
    }

    let slot = *cur_m;
    let off = slot * n;

    ws.s_hist[off..off + n].copy_from_slice(&ws.s_cur[..n]);
    ws.y_hist[off..off + n].copy_from_slice(&ws.y_cur[..n]);
    *cur_m += 1;

    let s_new = &ws.s_hist[off..off + n];
    let y_new = &ws.y_hist[off..off + n];

    for i in 0..slot {
        let si = &ws.s_hist[i * n..(i + 1) * n];
        let yi = &ws.y_hist[i * n..(i + 1) * n];
        let s_dot = dot(si, s_new);

        ws.ss_mat[i * cap + slot] = s_dot;
        ws.ss_mat[slot * cap + i] = s_dot;
        ws.sy_mat[i * cap + slot] = dot(si, y_new);
        ws.sy_mat[slot * cap + i] = dot(s_new, yi);
    }

    ws.sy_mat[slot * cap + slot] = sy;
    ws.ss_mat[slot * cap + slot] = ss;
}

fn eval_value_grad<P: Objective + ?Sized>(
    problem: &P,
    x: &[f64],
    fd_step: Option<f64>,
    fd_work: &mut [f64],
    grad_out: &mut [f64],
    evaluations: &mut usize,
    gradient_evaluations: &mut usize,
) -> Result<f64> {
    if problem.has_gradient() {
        let fx = problem.eval_with_grad(x, grad_out)?;
        *evaluations += 1;
        *gradient_evaluations += 1;

        if !fx.is_finite() || !grad_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(fx)
    } else {
        let fx = problem.eval(x)?;
        *evaluations += 1;

        if !fx.is_finite() {
            return Err(Error::NonFinite);
        }

        let fd_evals =
            central_diff_grad_with_f0_into(problem, x, Some(fx), None, fd_step, fd_work, grad_out)?;
        *evaluations += fd_evals;
        *gradient_evaluations += 1;

        Ok(fx)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;

    for (&ai, &bi) in a.iter().zip(b.iter()) {
        s += ai * bi;
    }

    s
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}
