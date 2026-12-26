//! Box-constrained `L-BFGS-B` optimizer (Byrd–Lu–Nocedal–Zhu) with generalized
//! Cauchy point, projected conjugate-gradient subspace minimization, strong
//! Wolfe line search, and zero warm-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    Bounds, Error, Objective, OptimizationResult, Result, StopSignal, TerminationReason,
};

use crate::deriv::central_diff_grad_into;
use crate::lm::projected_grad_inf_norm;

/// Configuration for [`LbfgsB`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LbfgsBOptions {
    /// Number of L-BFGS curvature pairs retained (default `10`).
    pub memory: usize,
    /// Maximum outer L-BFGS-B iterations (default `500`).
    pub max_iterations: usize,
    /// Maximum function evaluations (`0` = unlimited, default `0`).
    pub max_evaluations: usize,
    /// Projected gradient infinity-norm tolerance $\|P(x - g) - x\|_\infty \le \text{grad\_tol}$ (default `1e-8`).
    pub grad_tol: f64,
    /// Relative function decrease tolerance $(f_k - f_{k+1}) / \max(1, |f_k|, |f_{k+1}|) \le \text{ftol}$ (default `1e-13`).
    pub ftol: f64,
    /// Step infinity-norm tolerance (default `1e-13`).
    pub step_tol: f64,
    /// Armijo sufficient-decrease constant $c_1 \in (0, 0.5)$ (default `1e-4`).
    pub c1: f64,
    /// Strong Wolfe curvature constant $c_2 \in (c_1, 1)$ (default `0.9`).
    pub c2: f64,
    /// Maximum line-search trial evaluations per iteration (default `25`).
    pub max_line_search_evals: usize,
    /// Optional explicit finite-difference step when analytical gradient is unavailable.
    pub fd_step: Option<f64>,
}

impl Default for LbfgsBOptions {
    fn default() -> Self {
        Self {
            memory: 10,
            max_iterations: 500,
            max_evaluations: 0,
            grad_tol: 1e-8,
            ftol: 1e-13,
            step_tol: 1e-13,
            c1: 1e-4,
            c2: 0.9,
            max_line_search_evals: 25,
            fd_step: None,
        }
    }
}

/// Summary of a zero-allocation [`LbfgsB::solve_in_place`] run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LbfgsBStepSummary {
    /// Final objective value $f(x^*)$.
    pub value: f64,
    /// Final projected gradient infinity norm.
    pub grad_norm: f64,
    /// Function evaluations performed.
    pub evaluations: usize,
    /// Gradient evaluations performed.
    pub gradient_evaluations: usize,
    /// Outer iterations completed.
    pub iterations: usize,
    /// Termination status.
    pub termination: TerminationReason,
}

/// Reusable workspace guaranteeing **zero heap allocations** inside warm
/// [`LbfgsB`] iterations.
pub struct LbfgsBWorkspace {
    dim: usize,
    memory: usize,
    x: Vec<f64>,
    x_prev: Vec<f64>,
    x_trial: Vec<f64>,
    g: Vec<f64>,
    g_prev: Vec<f64>,
    g_trial: Vec<f64>,
    xc: Vec<f64>,
    d: Vec<f64>,
    fd_work: Vec<f64>,
    // Packed history of up to `memory` (s, y) pairs in oldest-to-newest order.
    s_hist: Vec<f64>,
    y_hist: Vec<f64>,
    rho_hist: Vec<f64>,
    // Compact L-BFGS representation matrices for B = theta * I - W * M * W^T.
    sy_mat: Vec<f64>,
    ss_mat: Vec<f64>,
    m_mat: Vec<f64>,
    m_work: Vec<f64>,
    // Cauchy & subspace scratch vectors.
    t_break: Vec<f64>,
    order: Vec<usize>,
    free_mask: Vec<bool>,
    p_vec: Vec<f64>,
    c_vec: Vec<f64>,
    w_tmp: Vec<f64>,
    m_tmp: Vec<f64>,
    alpha_two_loop: Vec<f64>,
    q_two_loop: Vec<f64>,
    cg_r: Vec<f64>,
    cg_p: Vec<f64>,
    cg_ap: Vec<f64>,
    cg_x: Vec<f64>,
}

impl LbfgsBWorkspace {
    /// Pre-allocate all buffers required for `dim` variables and `memory` L-BFGS pairs.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or `memory == 0`.
    pub fn new(dim: usize, memory: usize) -> Result<Self> {
        if dim == 0 || memory == 0 {
            return Err(Error::InvalidParameter(
                "LbfgsBWorkspace requires dim >= 1 and memory >= 1",
            ));
        }

        let two_m = 2 * memory;

        Ok(Self {
            dim,
            memory,
            x: vec![0.0_f64; dim],
            x_prev: vec![0.0_f64; dim],
            x_trial: vec![0.0_f64; dim],
            g: vec![0.0_f64; dim],
            g_prev: vec![0.0_f64; dim],
            g_trial: vec![0.0_f64; dim],
            xc: vec![0.0_f64; dim],
            d: vec![0.0_f64; dim],
            fd_work: vec![0.0_f64; dim],
            s_hist: vec![0.0_f64; memory * dim],
            y_hist: vec![0.0_f64; memory * dim],
            rho_hist: vec![0.0_f64; memory],
            sy_mat: vec![0.0_f64; memory * memory],
            ss_mat: vec![0.0_f64; memory * memory],
            m_mat: vec![0.0_f64; two_m * two_m],
            m_work: vec![0.0_f64; two_m * (2 * two_m)],
            t_break: vec![0.0_f64; dim],
            order: vec![0usize; dim],
            free_mask: vec![true; dim],
            p_vec: vec![0.0_f64; two_m],
            c_vec: vec![0.0_f64; two_m],
            w_tmp: vec![0.0_f64; two_m],
            m_tmp: vec![0.0_f64; two_m],
            alpha_two_loop: vec![0.0_f64; memory],
            q_two_loop: vec![0.0_f64; dim],
            cg_r: vec![0.0_f64; dim],
            cg_p: vec![0.0_f64; dim],
            cg_ap: vec![0.0_f64; dim],
            cg_x: vec![0.0_f64; dim],
        })
    }

    /// Borrow the current solution vector stored in this workspace.
    #[inline]
    #[must_use]
    pub fn current_x(&self) -> &[f64] {
        &self.x
    }

    /// Borrow the current gradient vector stored in this workspace.
    #[inline]
    #[must_use]
    pub fn current_grad(&self) -> &[f64] {
        &self.g
    }
}

/// Box-constrained `L-BFGS-B` solver supporting analytical adjoint gradients
/// and automatic central finite-difference fallback.
#[derive(Clone, Copy, Debug, Default)]
pub struct LbfgsB {
    options: LbfgsBOptions,
}

impl LbfgsB {
    /// Construct a new `L-BFGS-B` solver with explicit [`LbfgsBOptions`].
    #[must_use]
    pub const fn new(options: LbfgsBOptions) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &LbfgsBOptions {
        &self.options
    }

    /// Minimize `problem` starting from `x0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, or callback failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<OptimizationResult>
    where
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let mut ws = LbfgsBWorkspace::new(problem.dim(), self.options.memory.max(1))?;
        let summary = self.solve_in_place(problem, x0, problem.bounds(), stop, &mut ws)?;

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

    /// Minimize `problem` reusing `ws` with **zero heap allocations** during the solve loop.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, invalid options, or callback failures.
    pub fn solve_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        bounds: Option<&Bounds>,
        stop: &S,
        ws: &mut LbfgsBWorkspace,
    ) -> Result<LbfgsBStepSummary>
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

        if !(0.0 < self.options.c1 && self.options.c1 < self.options.c2 && self.options.c2 < 1.0) {
            return Err(Error::InvalidParameter(
                "Wolfe constants must satisfy 0 < c1 < c2 < 1",
            ));
        }

        ws.x.copy_from_slice(x0);

        if let Some(b) = bounds {
            b.project_into(&mut ws.x);
        }

        let mut evaluations = 0usize;
        let mut gradient_evaluations = 0usize;

        let mut fx = eval_value_and_grad(
            problem,
            &ws.x,
            bounds,
            self.options.fd_step,
            &mut ws.fd_work,
            &mut ws.g,
            &mut evaluations,
            &mut gradient_evaluations,
        )?;

        let mut grad_norm = projected_grad_inf_norm(&ws.x, &ws.g, bounds);

        if grad_norm <= self.options.grad_tol {
            return Ok(LbfgsBStepSummary {
                value: fx,
                grad_norm,
                evaluations,
                gradient_evaluations,
                iterations: 0,
                termination: TerminationReason::GradientTolerance,
            });
        }

        let mut cur_m = 0usize;
        let mut theta = 1.0_f64;
        let mut iterations = 0usize;
        let mut termination = TerminationReason::BudgetExhausted;
        let has_bounds = bounds.is_some_and(|b| !b.is_unbounded());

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

            // Compute search direction d_k.
            let mut dir_ok = false;

            if !has_bounds {
                two_loop_direction(n, cur_m, theta, ws);
                dir_ok = dot_slice(&ws.g, &ws.d) < 0.0;
            } else if let Some(b) = bounds {
                let compact_ok = cur_m > 0 && build_compact_m(cur_m, theta, ws);
                compute_generalized_cauchy_point(n, cur_m, compact_ok, theta, b, ws);
                subspace_minimize_projected_cg(n, cur_m, compact_ok, theta, b, ws);

                for i in 0..n {
                    ws.d[i] = ws.cg_x[i] - ws.x[i];
                }

                dir_ok = dot_slice(&ws.g, &ws.d) < 0.0;
            }

            if !dir_ok {
                // Reset memory and fall back to projected negative gradient.
                cur_m = 0;
                theta = 1.0;

                for i in 0..n {
                    let step = -ws.g[i];
                    ws.d[i] = match bounds {
                        Some(b) => {
                            let lo = b.lower()[i];
                            let hi = b.upper()[i];

                            if (ws.x[i] <= lo && step < 0.0) || (ws.x[i] >= hi && step > 0.0) {
                                0.0
                            } else {
                                step
                            }
                        }
                        None => step,
                    };
                }
            }

            let dg0 = dot_slice(&ws.g, &ws.d);

            if !dg0.is_finite() || dg0 >= 0.0 {
                termination = TerminationReason::Stalled;
                break;
            }

            let alpha_max = max_feasible_step(&ws.x, &ws.d, bounds);

            if alpha_max <= 0.0 {
                termination = TerminationReason::Stalled;
                break;
            }

            let alpha_init = if cur_m == 0 {
                let d_norm = dot_slice(&ws.d, &ws.d).sqrt().max(1.0);
                (1.0 / d_norm).min(alpha_max)
            } else {
                1.0_f64.min(alpha_max)
            };

            ws.x_prev.copy_from_slice(&ws.x);
            ws.g_prev.copy_from_slice(&ws.g);

            let ls_res = strong_wolfe_line_search(
                problem,
                bounds,
                self.options,
                fx,
                dg0,
                alpha_init,
                alpha_max,
                ws,
                &mut evaluations,
                &mut gradient_evaluations,
            )?;

            let Some((alpha, f_new)) = ls_res else {
                // Retry once with cleared L-BFGS memory before declaring stall.
                if cur_m > 0 {
                    cur_m = 0;
                    theta = 1.0;
                    continue;
                }

                termination = TerminationReason::Stalled;
                break;
            };

            let prev_fx = fx;
            fx = f_new;
            ws.x.copy_from_slice(&ws.x_trial);
            ws.g.copy_from_slice(&ws.g_trial);

            // Compute s_k = x_{k+1} - x_k and y_k = g_{k+1} - g_k and update L-BFGS memory.
            let mut s_inf = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut yy = 0.0_f64;
            let mut ss = 0.0_f64;

            for i in 0..n {
                let si = ws.x[i] - ws.x_prev[i];
                let yi = ws.g[i] - ws.g_prev[i];
                s_inf = s_inf.max(si.abs());
                sy += si * yi;
                yy += yi * yi;
                ss += si * si;
                ws.x_trial[i] = si;
                ws.g_trial[i] = yi;
            }

            if sy > 1e-14 * (ss * yy).sqrt().max(1e-30) && yy > 0.0 {
                push_history_pair(n, ws, &mut cur_m, sy);
                theta = (yy / sy).clamp(1e-12, 1e12);
            }

            iterations += 1;
            grad_norm = projected_grad_inf_norm(&ws.x, &ws.g, bounds);

            if grad_norm <= self.options.grad_tol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            if s_inf <= self.options.step_tol && alpha > 0.0 {
                termination = TerminationReason::StepTolerance;
                break;
            }

            let denom = prev_fx.abs().max(fx.abs()).max(1.0);

            if (prev_fx - fx).abs() <= self.options.ftol * denom && grad_norm <= 1e-4 {
                termination = TerminationReason::ValueTolerance;
                break;
            }
        }

        Ok(LbfgsBStepSummary {
            value: fx,
            grad_norm,
            evaluations,
            gradient_evaluations,
            iterations,
            termination,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_value_and_grad<P: Objective + ?Sized>(
    problem: &P,
    x: &[f64],
    bounds: Option<&Bounds>,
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
        Ok(fx)
    } else {
        let fx = problem.eval(x)?;
        *evaluations += 1;
        let fd_evals = central_diff_grad_into(problem, x, bounds, fd_step, fd_work, grad_out)?;
        *evaluations += fd_evals;
        *gradient_evaluations += 1;
        Ok(fx)
    }
}

fn push_history_pair(n: usize, ws: &mut LbfgsBWorkspace, cur_m: &mut usize, sy: f64) {
    let cap = ws.memory;

    if *cur_m == cap {
        // Shift packed history left by one slot in place (zero allocations).
        ws.s_hist.copy_within(n..(cap * n), 0);
        ws.y_hist.copy_within(n..(cap * n), 0);
        ws.rho_hist.copy_within(1..cap, 0);
        *cur_m -= 1;
    }

    let slot = *cur_m;
    let off = slot * n;

    ws.s_hist[off..off + n].copy_from_slice(&ws.x_trial[..n]);
    ws.y_hist[off..off + n].copy_from_slice(&ws.g_trial[..n]);
    ws.rho_hist[slot] = 1.0 / sy;
    *cur_m += 1;

    // Refresh small m x m inner-product matrices S^T Y and S^T S.
    let m = *cur_m;

    for i in 0..m {
        let si = &ws.s_hist[i * n..(i + 1) * n];

        for j in 0..m {
            let yj = &ws.y_hist[j * n..(j + 1) * n];
            let sj = &ws.s_hist[j * n..(j + 1) * n];
            ws.sy_mat[i * cap + j] = dot_slice(si, yj);
            ws.ss_mat[i * cap + j] = dot_slice(si, sj);
        }
    }
}

/// Standard two-loop L-BFGS recursion for unconstrained steps (`ws.d = -H_k * g`).
fn two_loop_direction(n: usize, cur_m: usize, theta: f64, ws: &mut LbfgsBWorkspace) {
    ws.q_two_loop[..n].copy_from_slice(&ws.g[..n]);

    for k in (0..cur_m).rev() {
        let off = k * n;
        let a = ws.rho_hist[k] * dot_slice(&ws.s_hist[off..off + n], &ws.q_two_loop[..n]);
        ws.alpha_two_loop[k] = a;

        for i in 0..n {
            ws.q_two_loop[i] -= a * ws.y_hist[off + i];
        }
    }

    let inv_theta = 1.0 / theta;

    for i in 0..n {
        ws.d[i] = ws.q_two_loop[i] * inv_theta;
    }

    for k in 0..cur_m {
        let off = k * n;
        let beta = ws.rho_hist[k] * dot_slice(&ws.y_hist[off..off + n], &ws.d[..n]);
        let diff = ws.alpha_two_loop[k] - beta;

        for i in 0..n {
            ws.d[i] += ws.s_hist[off + i] * diff;
        }
    }

    for slot in ws.d.iter_mut().take(n) {
        *slot = -*slot;
    }
}

/// Build the `2m x 2m` middle matrix $M = \begin{bmatrix} -D & L^\top \\ L & \theta S^\top S \end{bmatrix}^{-1}$
/// via in-place Gauss–Jordan elimination with partial pivoting (zero heap allocations).
fn build_compact_m(cur_m: usize, theta: f64, ws: &mut LbfgsBWorkspace) -> bool {
    let k = 2 * cur_m;
    let cap = ws.memory;
    let stride = 2 * k;

    for r in 0..k {
        for c in 0..stride {
            ws.m_work[r * stride + c] = 0.0;
        }

        ws.m_work[r * stride + k + r] = 1.0;
    }

    for i in 0..cur_m {
        ws.m_work[i * stride + i] = -ws.sy_mat[i * cap + i];

        for j in 0..cur_m {
            if i > j {
                let lij = ws.sy_mat[i * cap + j];
                ws.m_work[(cur_m + i) * stride + j] = lij;
                ws.m_work[j * stride + (cur_m + i)] = lij;
            }

            ws.m_work[(cur_m + i) * stride + (cur_m + j)] = theta * ws.ss_mat[i * cap + j];
        }
    }

    // Partial-pivoted Gauss–Jordan on k x 2k augmented matrix.
    for col in 0..k {
        let mut piv_row = col;
        let mut piv_abs = ws.m_work[col * stride + col].abs();

        for r in (col + 1)..k {
            let v = ws.m_work[r * stride + col].abs();

            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }

        if !piv_abs.is_finite() || piv_abs < 1e-14 {
            return false;
        }

        if piv_row != col {
            for c in col..stride {
                let a = ws.m_work[col * stride + c];
                let b = ws.m_work[piv_row * stride + c];
                ws.m_work[col * stride + c] = b;
                ws.m_work[piv_row * stride + c] = a;
            }
        }

        let inv_piv = 1.0 / ws.m_work[col * stride + col];

        for c in col..stride {
            ws.m_work[col * stride + c] *= inv_piv;
        }

        for r in 0..k {
            if r == col {
                continue;
            }

            let factor = ws.m_work[r * stride + col];

            if factor != 0.0 {
                for c in col..stride {
                    ws.m_work[r * stride + c] -= factor * ws.m_work[col * stride + c];
                }
            }
        }
    }

    for r in 0..k {
        for c in 0..k {
            let v = ws.m_work[r * stride + k + c];

            if !v.is_finite() {
                return false;
            }

            ws.m_mat[r * k + c] = v;
        }
    }

    true
}

/// Compute `out = M * v` for the `2 * cur_m` vector `v`.
#[inline]
fn mul_m_vec(cur_m: usize, m_mat: &[f64], v: &[f64], out: &mut [f64]) {
    let k = 2 * cur_m;

    for r in 0..k {
        let row = &m_mat[r * k..(r + 1) * k];
        out[r] = dot_slice(row, &v[..k]);
    }
}

/// Compute `out = B_k * v = theta * v - W * (M * (W^T * v))` with zero heap allocations.
fn apply_compact_hessian(
    n: usize,
    cur_m: usize,
    compact_ok: bool,
    theta: f64,
    ws: &mut LbfgsBWorkspace,
    use_cg_p: bool,
) {
    let k = 2 * cur_m;

    if use_cg_p {
        for i in 0..n {
            ws.cg_ap[i] = theta * ws.cg_p[i];
        }
    }

    if !compact_ok || cur_m == 0 {
        return;
    }

    for j in 0..cur_m {
        let off = j * n;
        let mut dy = 0.0_f64;
        let mut ds = 0.0_f64;

        for i in 0..n {
            let vi = ws.cg_p[i];
            dy += ws.y_hist[off + i] * vi;
            ds += ws.s_hist[off + i] * vi;
        }

        ws.w_tmp[j] = dy;
        ws.w_tmp[cur_m + j] = theta * ds;
    }

    mul_m_vec(cur_m, &ws.m_mat, &ws.w_tmp, &mut ws.m_tmp);

    for j in 0..cur_m {
        let off = j * n;
        let my = ws.m_tmp[j];
        let ms = theta * ws.m_tmp[cur_m + j];

        for i in 0..n {
            ws.cg_ap[i] -= ws.y_hist[off + i] * my + ws.s_hist[off + i] * ms;
        }
    }

    let _ = k;
}

/// Byrd–Lu–Nocedal–Zhu Algorithm CP: exact Generalized Cauchy Point along the
/// piecewise-linear projected gradient path $x(t) = P_{[l, u]}(x - t g)$.
fn compute_generalized_cauchy_point(
    n: usize,
    cur_m: usize,
    compact_ok: bool,
    theta: f64,
    bounds: &Bounds,
    ws: &mut LbfgsBWorkspace,
) {
    let k = 2 * cur_m;
    let lo = bounds.lower();
    let hi = bounds.upper();
    let mut n_pos_breaks = 0usize;

    for i in 0..n {
        let gi = ws.g[i];
        let xi = ws.x[i];

        let ti = if gi < 0.0 && hi[i].is_finite() {
            (xi - hi[i]) / gi
        } else if gi > 0.0 && lo[i].is_finite() {
            (xi - lo[i]) / gi
        } else if gi == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };

        ws.t_break[i] = ti.max(0.0);
        ws.xc[i] = xi;

        if ws.t_break[i] == 0.0 {
            ws.d[i] = 0.0;
        } else {
            ws.d[i] = -gi;
            ws.order[n_pos_breaks] = i;
            n_pos_breaks += 1;
        }
    }

    if n_pos_breaks == 0 {
        return;
    }

    // Insertion/shell sort breakpoint indices by ascending t_break (zero allocations).
    sort_indices_by_key(&mut ws.order[..n_pos_breaks], &ws.t_break);

    ws.p_vec[..k].fill(0.0);
    ws.c_vec[..k].fill(0.0);

    if compact_ok && cur_m > 0 {
        for j in 0..cur_m {
            let off = j * n;
            ws.p_vec[j] = dot_slice(&ws.y_hist[off..off + n], &ws.d[..n]);
            ws.p_vec[cur_m + j] = theta * dot_slice(&ws.s_hist[off..off + n], &ws.d[..n]);
        }
    }

    let mut f_prime = -dot_slice(&ws.d, &ws.d);
    let mut f_double_prime = -theta * f_prime;

    if compact_ok && cur_m > 0 {
        mul_m_vec(cur_m, &ws.m_mat, &ws.p_vec, &mut ws.m_tmp);
        f_double_prime -= dot_slice(&ws.p_vec[..k], &ws.m_tmp[..k]);
    }

    f_double_prime = f_double_prime.max(1e-30);

    let mut dt_min = -f_prime / f_double_prime;
    let mut t_old = 0.0_f64;
    let mut idx = 0usize;

    while idx < n_pos_breaks {
        let b = ws.order[idx];
        let t_cur = ws.t_break[b];
        let dt = t_cur - t_old;

        if dt_min < dt {
            break;
        }

        // Advance to breakpoint t_cur and fix all variables tied at t_cur.
        if dt > 0.0 && compact_ok && cur_m > 0 {
            for j in 0..k {
                ws.c_vec[j] += dt * ws.p_vec[j];
            }
        }

        let mut j_idx = idx;

        while j_idx < n_pos_breaks && (ws.t_break[ws.order[j_idx]] - t_cur).abs() <= 1e-15 {
            let var = ws.order[j_idx];
            let zb = if ws.d[var] > 0.0 { hi[var] } else { lo[var] };
            let z_diff = zb - ws.x[var];
            ws.xc[var] = zb;
            ws.d[var] = 0.0;

            let gb = ws.g[var];
            let gb2 = gb * gb;
            f_prime += dt * f_double_prime + gb2 + theta * gb * z_diff;
            f_double_prime -= theta * gb2;

            if compact_ok && cur_m > 0 {
                for r in 0..cur_m {
                    let off = r * n;
                    ws.w_tmp[r] = ws.y_hist[off + var];
                    ws.w_tmp[cur_m + r] = theta * ws.s_hist[off + var];
                }

                mul_m_vec(cur_m, &ws.m_mat, &ws.w_tmp, &mut ws.m_tmp);

                let wb_m_c = dot_slice(&ws.m_tmp[..k], &ws.c_vec[..k]);
                let wb_m_p = dot_slice(&ws.m_tmp[..k], &ws.p_vec[..k]);
                let wb_m_wb = dot_slice(&ws.m_tmp[..k], &ws.w_tmp[..k]);

                f_prime -= gb * wb_m_c;
                f_double_prime -= 2.0 * gb * wb_m_p + gb2 * wb_m_wb;

                for r in 0..k {
                    ws.p_vec[r] += gb * ws.w_tmp[r];
                }
            }

            j_idx += 1;
        }

        t_old = t_cur;
        f_double_prime = f_double_prime.max(1e-30);
        dt_min = if f_prime < 0.0 {
            -f_prime / f_double_prime
        } else {
            0.0
        };
        idx = j_idx;
    }

    let dt_final = dt_min.max(0.0);
    let t_star = t_old + dt_final;

    for slot in &mut ws.order[idx..n_pos_breaks] {
        let var = *slot;
        ws.xc[var] = (ws.x[var] + t_star * ws.d[var]).clamp(lo[var], hi[var]);
    }
}

/// Minimize the quadratic L-BFGS model over the free variables identified by
/// the Generalized Cauchy Point using projected conjugate gradients inside `[l, u]`.
fn subspace_minimize_projected_cg(
    n: usize,
    cur_m: usize,
    compact_ok: bool,
    theta: f64,
    bounds: &Bounds,
    ws: &mut LbfgsBWorkspace,
) {
    let lo = bounds.lower();
    let hi = bounds.upper();

    ws.cg_x[..n].copy_from_slice(&ws.xc[..n]);

    let mut n_free = 0usize;

    for i in 0..n {
        let at_lo = lo[i].is_finite() && (ws.xc[i] - lo[i]).abs() <= 1e-14 * (1.0 + lo[i].abs());
        let at_hi = hi[i].is_finite() && (hi[i] - ws.xc[i]).abs() <= 1e-14 * (1.0 + hi[i].abs());
        let free = !at_lo && !at_hi;
        ws.free_mask[i] = free;

        if free {
            n_free += 1;
        }
    }

    if n_free == 0 {
        return;
    }

    // If all variables are free and Cauchy point stayed strictly interior, try exact two-loop step first.
    if n_free == n && cur_m > 0 {
        two_loop_direction(n, cur_m, theta, ws);
        let alpha_max = max_feasible_step(&ws.x, &ws.d, Some(bounds));

        if alpha_max >= 1.0 && dot_slice(&ws.g, &ws.d) < 0.0 {
            for i in 0..n {
                ws.cg_x[i] = (ws.x[i] + ws.d[i]).clamp(lo[i], hi[i]);
            }

            return;
        }
    }

    // Residual r = g + B_k (xc - x) restricted to the free set F.
    for i in 0..n {
        ws.cg_p[i] = ws.cg_x[i] - ws.x[i];
    }

    apply_compact_hessian(n, cur_m, compact_ok, theta, ws, true);

    let mut r_norm_sq = 0.0_f64;

    for i in 0..n {
        if ws.free_mask[i] {
            let ri = ws.g[i] + ws.cg_ap[i];
            ws.cg_r[i] = ri;
            ws.cg_p[i] = -ri;
            r_norm_sq += ri * ri;
        } else {
            ws.cg_r[i] = 0.0;
            ws.cg_p[i] = 0.0;
        }
    }

    let r0_norm = r_norm_sq.sqrt();

    if r0_norm <= 1e-14 {
        return;
    }

    let tol_cg = (0.1 * r0_norm).min(r0_norm * r0_norm.sqrt()).max(1e-12);
    let max_cg = n_free.min(40);

    for _ in 0..max_cg {
        apply_compact_hessian(n, cur_m, compact_ok, theta, ws, true);

        let mut p_ap = 0.0_f64;

        for i in 0..n {
            if ws.free_mask[i] {
                p_ap += ws.cg_p[i] * ws.cg_ap[i];
            } else {
                ws.cg_ap[i] = 0.0;
            }
        }

        let alpha_bound = max_feasible_step(&ws.cg_x, &ws.cg_p, Some(bounds));

        if p_ap <= 1e-30 {
            // Non-positive curvature along CG direction: advance to boundary if finite.
            if alpha_bound.is_finite() && alpha_bound > 0.0 {
                for i in 0..n {
                    if ws.free_mask[i] {
                        ws.cg_x[i] = (ws.cg_x[i] + alpha_bound * ws.cg_p[i]).clamp(lo[i], hi[i]);
                    }
                }
            }

            break;
        }

        let alpha_cg = r_norm_sq / p_ap;

        if alpha_cg >= alpha_bound {
            for i in 0..n {
                if ws.free_mask[i] {
                    ws.cg_x[i] = (ws.cg_x[i] + alpha_bound * ws.cg_p[i]).clamp(lo[i], hi[i]);
                }
            }

            break;
        }

        let mut r_new_norm_sq = 0.0_f64;

        for i in 0..n {
            if ws.free_mask[i] {
                ws.cg_x[i] = (ws.cg_x[i] + alpha_cg * ws.cg_p[i]).clamp(lo[i], hi[i]);
                ws.cg_r[i] += alpha_cg * ws.cg_ap[i];
                r_new_norm_sq += ws.cg_r[i] * ws.cg_r[i];
            }
        }

        if r_new_norm_sq.sqrt() <= tol_cg {
            break;
        }

        let beta = r_new_norm_sq / r_norm_sq;

        for i in 0..n {
            if ws.free_mask[i] {
                ws.cg_p[i] = -ws.cg_r[i] + beta * ws.cg_p[i];
            }
        }

        r_norm_sq = r_new_norm_sq;
    }

    // Safety check: if subspace step somehow lost descent, keep Cauchy point.
    let mut dir_dot = 0.0_f64;

    for i in 0..n {
        dir_dot += ws.g[i] * (ws.cg_x[i] - ws.x[i]);
    }

    if !dir_dot.is_finite() || dir_dot >= 0.0 {
        ws.cg_x[..n].copy_from_slice(&ws.xc[..n]);
    }
}

/// Nocedal–Wright strong Wolfe line search with zoom and box-bound ceiling `alpha_max`.
#[allow(clippy::too_many_arguments)]
fn strong_wolfe_line_search<P: Objective + ?Sized>(
    problem: &P,
    bounds: Option<&Bounds>,
    opts: LbfgsBOptions,
    f0: f64,
    dg0: f64,
    alpha_init: f64,
    alpha_max: f64,
    ws: &mut LbfgsBWorkspace,
    evaluations: &mut usize,
    gradient_evaluations: &mut usize,
) -> Result<Option<(f64, f64)>> {
    let n = ws.dim;
    let c1 = opts.c1;
    let c2 = opts.c2;
    let max_evals = opts.max_line_search_evals.max(5);

    let mut alpha_prev = 0.0_f64;
    let mut f_prev = f0;
    let mut dg_prev = dg0;
    let mut alpha = alpha_init.clamp(1e-16, alpha_max);
    let mut ls_evals = 0usize;

    while ls_evals < max_evals {
        for i in 0..n {
            let raw = ws.x[i] + alpha * ws.d[i];
            ws.x_trial[i] = match bounds {
                Some(b) => raw.clamp(b.lower()[i], b.upper()[i]),
                None => raw,
            };
        }

        let eval_res = eval_value_and_grad(
            problem,
            &ws.x_trial,
            bounds,
            opts.fd_step,
            &mut ws.fd_work,
            &mut ws.g_trial,
            evaluations,
            gradient_evaluations,
        );
        ls_evals += 1;

        let Ok(f_cur) = eval_res else {
            alpha *= 0.25;

            if alpha < 1e-16 {
                return Ok(None);
            }

            continue;
        };

        let dg_cur = dot_slice(&ws.g_trial, &ws.d);

        if f_cur > f0 + c1 * alpha * dg0 || (ls_evals > 1 && f_cur >= f_prev) {
            return zoom(
                problem,
                bounds,
                opts,
                f0,
                dg0,
                alpha_prev,
                f_prev,
                dg_prev,
                alpha,
                f_cur,
                dg_cur,
                max_evals.saturating_sub(ls_evals),
                ws,
                evaluations,
                gradient_evaluations,
            );
        }

        if dg_cur.abs() <= -c2 * dg0 {
            return Ok(Some((alpha, f_cur)));
        }

        if dg_cur >= 0.0 {
            return zoom(
                problem,
                bounds,
                opts,
                f0,
                dg0,
                alpha,
                f_cur,
                dg_cur,
                alpha_prev,
                f_prev,
                dg_prev,
                max_evals.saturating_sub(ls_evals),
                ws,
                evaluations,
                gradient_evaluations,
            );
        }

        // If we are already at the box boundary with sufficient decrease, accept cleanly.
        if (alpha_max - alpha).abs() <= 1e-14 * alpha_max.max(1.0) {
            return Ok(Some((alpha, f_cur)));
        }

        alpha_prev = alpha;
        f_prev = f_cur;
        dg_prev = dg_cur;
        alpha = (alpha * 2.0).min(alpha_max);
    }

    // Fallback: accept the last point if it strictly improved f0.
    let f_last = eval_value_and_grad(
        problem,
        &ws.x_trial,
        bounds,
        opts.fd_step,
        &mut ws.fd_work,
        &mut ws.g_trial,
        evaluations,
        gradient_evaluations,
    )?;

    if f_last < f0 {
        Ok(Some((alpha, f_last)))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn zoom<P: Objective + ?Sized>(
    problem: &P,
    bounds: Option<&Bounds>,
    opts: LbfgsBOptions,
    f0: f64,
    dg0: f64,
    mut a_lo: f64,
    mut f_lo: f64,
    mut dg_lo: f64,
    mut a_hi: f64,
    mut f_hi: f64,
    mut dg_hi: f64,
    budget: usize,
    ws: &mut LbfgsBWorkspace,
    evaluations: &mut usize,
    gradient_evaluations: &mut usize,
) -> Result<Option<(f64, f64)>> {
    let n = ws.dim;
    let c1 = opts.c1;
    let c2 = opts.c2;

    for _ in 0..budget.max(4) {
        let span = (a_hi - a_lo).abs();

        if span <= 1e-15 * a_lo.abs().max(a_hi.abs()).max(1.0) {
            break;
        }

        let a_j = cubic_safeguarded_step(a_lo, f_lo, dg_lo, a_hi, f_hi, dg_hi);

        for i in 0..n {
            let raw = ws.x[i] + a_j * ws.d[i];
            ws.x_trial[i] = match bounds {
                Some(b) => raw.clamp(b.lower()[i], b.upper()[i]),
                None => raw,
            };
        }

        let f_j = eval_value_and_grad(
            problem,
            &ws.x_trial,
            bounds,
            opts.fd_step,
            &mut ws.fd_work,
            &mut ws.g_trial,
            evaluations,
            gradient_evaluations,
        )?;
        let dg_j = dot_slice(&ws.g_trial, &ws.d);

        if f_j > f0 + c1 * a_j * dg0 || f_j >= f_lo {
            a_hi = a_j;
            f_hi = f_j;
            dg_hi = dg_j;
        } else {
            if dg_j.abs() <= -c2 * dg0 {
                return Ok(Some((a_j, f_j)));
            }

            if dg_j * (a_hi - a_lo) >= 0.0 {
                a_hi = a_lo;
                f_hi = f_lo;
                dg_hi = dg_lo;
            }

            a_lo = a_j;
            f_lo = f_j;
            dg_lo = dg_j;
        }
    }

    if a_lo > 0.0 && f_lo < f0 {
        for i in 0..n {
            let raw = ws.x[i] + a_lo * ws.d[i];
            ws.x_trial[i] = match bounds {
                Some(b) => raw.clamp(b.lower()[i], b.upper()[i]),
                None => raw,
            };
        }

        let f_best = eval_value_and_grad(
            problem,
            &ws.x_trial,
            bounds,
            opts.fd_step,
            &mut ws.fd_work,
            &mut ws.g_trial,
            evaluations,
            gradient_evaluations,
        )?;

        return Ok(Some((a_lo, f_best)));
    }

    Ok(None)
}

fn cubic_safeguarded_step(
    a_lo: f64,
    f_lo: f64,
    dg_lo: f64,
    a_hi: f64,
    f_hi: f64,
    dg_hi: f64,
) -> f64 {
    let lo = a_lo.min(a_hi);
    let hi = a_lo.max(a_hi);
    let margin = 0.1 * (hi - lo);

    let d1 = dg_lo + dg_hi - 3.0 * (f_lo - f_hi) / (a_lo - a_hi);
    let disc = d1 * d1 - dg_lo * dg_hi;

    if disc.is_finite() && disc >= 0.0 {
        let d2 = if a_hi > a_lo {
            disc.sqrt()
        } else {
            -disc.sqrt()
        };
        let denom = dg_hi - dg_lo + 2.0 * d2;

        if denom.abs() > 1e-30 {
            let cand = a_hi - (a_hi - a_lo) * (dg_hi + d2 - d1) / denom;

            if cand.is_finite() && cand >= lo + margin && cand <= hi - margin {
                return cand;
            }
        }
    }

    0.5 * (a_lo + a_hi)
}

fn max_feasible_step(x: &[f64], d: &[f64], bounds: Option<&Bounds>) -> f64 {
    let Some(b) = bounds else {
        return f64::INFINITY;
    };

    let lo = b.lower();
    let hi = b.upper();
    let mut alpha_max = f64::INFINITY;

    for i in 0..x.len() {
        let di = d[i];

        if di > 0.0 && hi[i].is_finite() {
            let step = ((hi[i] - x[i]) / di).max(0.0);

            if step < alpha_max {
                alpha_max = step;
            }
        } else if di < 0.0 && lo[i].is_finite() {
            let step = ((lo[i] - x[i]) / di).max(0.0);

            if step < alpha_max {
                alpha_max = step;
            }
        }
    }

    alpha_max
}

/// Zero-allocation in-place Shell sort on index slice keyed by `keys[idx]`.
fn sort_indices_by_key(indices: &mut [usize], keys: &[f64]) {
    let len = indices.len();
    let mut gap = len / 2;

    while gap > 0 {
        for i in gap..len {
            let cur = indices[i];
            let cur_key = keys[cur];
            let mut j = i;

            while j >= gap && keys[indices[j - gap]] > cur_key {
                indices[j] = indices[j - gap];
                j -= gap;
            }

            indices[j] = cur;
        }

        gap /= 2;
    }
}

#[inline]
pub(crate) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }

    acc
}
