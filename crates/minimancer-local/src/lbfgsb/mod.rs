//! Box-constrained `L-BFGS-B` optimizer (Byrd–Lu–Nocedal–Zhu) with generalized
//! Cauchy point, $m \times m$ SPD Schur-complement compact representation,
//! direct primal Woodbury + active-set projected CG subspace minimization,
//! zero-redundancy strong Wolfe line search, and zero warm-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    AdjointEvalStats, AdjointObjective, AdjointToScalarProblem, Bounds, Error, Objective,
    OptimizationResult, Result, StopSignal, TerminationReason,
};

use crate::deriv::central_diff_grad_with_f0_into;
mod subspace;

use self::subspace::{
    compute_generalized_cauchy_point, factor_schur_compact_m, subspace_minimize_woodbury_and_cg,
};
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
    pub(super) dim: usize,
    pub(super) memory: usize,
    pub(super) x: Vec<f64>,
    pub(super) x_prev: Vec<f64>,
    pub(super) x_trial: Vec<f64>,
    pub(super) x_lo: Vec<f64>,
    pub(super) g: Vec<f64>,
    pub(super) g_prev: Vec<f64>,
    pub(super) g_trial: Vec<f64>,
    pub(super) g_lo: Vec<f64>,
    pub(super) x_ls_prev: Vec<f64>,
    pub(super) g_ls_prev: Vec<f64>,
    pub(super) xc: Vec<f64>,
    pub(super) d: Vec<f64>,
    pub(super) fd_work: Vec<f64>,
    // Packed history of up to `memory` (s, y) pairs in oldest-to-newest order.
    pub(super) s_hist: Vec<f64>,
    pub(super) y_hist: Vec<f64>,
    pub(super) rho_hist: Vec<f64>,
    // Incrementally maintained m x m inner-product matrices S^T Y and S^T S.
    pub(super) sy_mat: Vec<f64>,
    pub(super) ss_mat: Vec<f64>,
    // m x m SPD Schur-complement lower Cholesky factor R (R R^T = theta S^T S + L D^-1 L^T).
    pub(super) schur_l: Vec<f64>,
    pub(super) schur_inv_diag: Vec<f64>,
    pub(super) schur_rhs: Vec<f64>,
    // Direct primal Woodbury 2m x 2m linear system buffers.
    pub(super) woodbury_mat: Vec<f64>,
    pub(super) woodbury_rhs: Vec<f64>,
    // Cauchy & subspace scratch vectors.
    pub(super) t_break: Vec<f64>,
    pub(super) order: Vec<usize>,
    pub(super) free_mask: Vec<bool>,
    pub(super) p_vec: Vec<f64>,
    pub(super) c_vec: Vec<f64>,
    pub(super) w_tmp: Vec<f64>,
    pub(super) m_tmp: Vec<f64>,
    pub(super) alpha_two_loop: Vec<f64>,
    pub(super) q_two_loop: Vec<f64>,
    pub(super) cg_r: Vec<f64>,
    pub(super) cg_p: Vec<f64>,
    pub(super) cg_ap: Vec<f64>,
    pub(super) cg_x: Vec<f64>,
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
            x_lo: vec![0.0_f64; dim],
            g: vec![0.0_f64; dim],
            g_prev: vec![0.0_f64; dim],
            g_trial: vec![0.0_f64; dim],
            g_lo: vec![0.0_f64; dim],
            x_ls_prev: vec![0.0_f64; dim],
            g_ls_prev: vec![0.0_f64; dim],
            xc: vec![0.0_f64; dim],
            d: vec![0.0_f64; dim],
            fd_work: vec![0.0_f64; dim],
            s_hist: vec![0.0_f64; memory * dim],
            y_hist: vec![0.0_f64; memory * dim],
            rho_hist: vec![0.0_f64; memory],
            sy_mat: vec![0.0_f64; memory * memory],
            ss_mat: vec![0.0_f64; memory * memory],
            schur_l: vec![0.0_f64; memory * memory],
            schur_inv_diag: vec![0.0_f64; memory],
            schur_rhs: vec![0.0_f64; memory],
            woodbury_mat: vec![0.0_f64; two_m * two_m],
            woodbury_rhs: vec![0.0_f64; two_m],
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

    /// Minimize an [`AdjointObjective`] directly using its combined value-and-gradient
    /// adjoint evaluation (zero finite-difference fallback) and return exact
    /// [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, or callback failures.
    pub fn solve_adjoint<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
    ) -> Result<(OptimizationResult, AdjointEvalStats)>
    where
        P: AdjointObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let adapter = AdjointToScalarProblem::new(problem);
        let result = self.solve(&adapter, x0, stop)?;

        Ok((result, adapter.stats()))
    }

    /// Minimize an [`AdjointObjective`] reusing `ws` with **zero warm-loop heap
    /// allocations** and zero finite-difference fallback, returning exact
    /// [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, invalid options, or callback failures.
    pub fn solve_adjoint_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        bounds: Option<&Bounds>,
        stop: &S,
        ws: &mut LbfgsBWorkspace,
    ) -> Result<(LbfgsBStepSummary, AdjointEvalStats)>
    where
        P: AdjointObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let adapter = AdjointToScalarProblem::new(problem);
        let eff_bounds = bounds.or_else(|| problem.bounds());
        let summary = self.solve_in_place(&adapter, x0, eff_bounds, stop, ws)?;

        Ok((summary, adapter.stats()))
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

        let mut counts = EvalCounts::default();

        let mut fx = eval_value_and_grad(
            problem,
            &ws.x,
            bounds,
            self.options.fd_step,
            &mut ws.fd_work,
            &mut ws.g,
            &mut counts,
        )?;

        let mut grad_norm = projected_grad_inf_norm(&ws.x, &ws.g, bounds);

        if grad_norm <= self.options.grad_tol {
            return Ok(LbfgsBStepSummary {
                value: fx,
                grad_norm,
                evaluations: counts.evaluations,
                gradient_evaluations: counts.gradient_evaluations,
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

            if self.options.max_evaluations > 0
                && counts.evaluations >= self.options.max_evaluations
            {
                termination = TerminationReason::BudgetExhausted;
                break;
            }

            // Compute search direction d_k.
            let mut dir_ok = false;

            if !has_bounds {
                two_loop_direction(n, cur_m, theta, ws);
                dir_ok = dot_slice(&ws.g, &ws.d) < 0.0;
            } else if let Some(b) = bounds {
                let compact_ok = cur_m > 0 && factor_schur_compact_m(cur_m, theta, ws);
                compute_generalized_cauchy_point(n, cur_m, compact_ok, theta, b, ws);
                subspace_minimize_woodbury_and_cg(n, cur_m, compact_ok, theta, b, ws);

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
                LineSearchInit {
                    f0: fx,
                    dg0,
                    alpha_init,
                    alpha_max,
                },
                ws,
                &mut counts,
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
                push_history_pair(n, ws, &mut cur_m, sy, ss);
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
            evaluations: counts.evaluations,
            gradient_evaluations: counts.gradient_evaluations,
            iterations,
            termination,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct EvalCounts {
    evaluations: usize,
    gradient_evaluations: usize,
}

#[derive(Clone, Copy)]
struct LineSearchInit {
    f0: f64,
    dg0: f64,
    alpha_init: f64,
    alpha_max: f64,
}

#[derive(Clone, Copy)]
struct BracketPoint {
    alpha: f64,
    f: f64,
    dg: f64,
}

fn eval_value_and_grad<P: Objective + ?Sized>(
    problem: &P,
    x: &[f64],
    bounds: Option<&Bounds>,
    fd_step: Option<f64>,
    fd_work: &mut [f64],
    grad_out: &mut [f64],
    counts: &mut EvalCounts,
) -> Result<f64> {
    if problem.has_gradient() {
        let fx = problem.eval_with_grad(x, grad_out)?;
        counts.evaluations += 1;
        counts.gradient_evaluations += 1;
        Ok(fx)
    } else {
        let fx = problem.eval(x)?;
        counts.evaluations += 1;
        let fd_evals = central_diff_grad_with_f0_into(
            problem,
            x,
            Some(fx),
            bounds,
            fd_step,
            fd_work,
            grad_out,
        )?;
        counts.evaluations += fd_evals;
        counts.gradient_evaluations += 1;
        Ok(fx)
    }
}

/// Incrementally update packed `(S, Y)` history and inner-product matrices
/// `S^T Y`, `S^T S` in strictly $O(m \cdot n)$ flops (no $O(m^2 n)$ full recompute!).
fn push_history_pair(n: usize, ws: &mut LbfgsBWorkspace, cur_m: &mut usize, sy: f64, ss: f64) {
    let cap = ws.memory;

    if *cur_m == cap {
        // Shift packed history and trailing (cap-1) x (cap-1) Gram blocks up-left by 1.
        ws.s_hist.copy_within(n..(cap * n), 0);
        ws.y_hist.copy_within(n..(cap * n), 0);
        ws.rho_hist.copy_within(1..cap, 0);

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

    ws.s_hist[off..off + n].copy_from_slice(&ws.x_trial[..n]);
    ws.y_hist[off..off + n].copy_from_slice(&ws.g_trial[..n]);
    ws.rho_hist[slot] = 1.0 / sy;
    *cur_m += 1;

    // Only compute the single new row & column `slot` of S^T Y and S^T S (O(m * n)!).
    let s_new = &ws.s_hist[off..off + n];
    let y_new = &ws.y_hist[off..off + n];

    for i in 0..slot {
        let si = &ws.s_hist[i * n..(i + 1) * n];
        let yi = &ws.y_hist[i * n..(i + 1) * n];
        let s_dot = dot_slice(si, s_new);

        ws.ss_mat[i * cap + slot] = s_dot;
        ws.ss_mat[slot * cap + i] = s_dot;
        ws.sy_mat[i * cap + slot] = dot_slice(si, y_new);
        ws.sy_mat[slot * cap + i] = dot_slice(s_new, yi);
    }

    ws.sy_mat[slot * cap + slot] = sy;
    ws.ss_mat[slot * cap + slot] = ss;
}

/// Standard two-loop L-BFGS recursion for unconstrained steps (`ws.d = -H_k * g`).
pub(super) fn two_loop_direction(n: usize, cur_m: usize, theta: f64, ws: &mut LbfgsBWorkspace) {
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

/// Nocedal–Wright strong Wolfe line search with zoom, cached `(x_lo, g_lo)`,
/// and box-bound ceiling `alpha_max` (zero redundant fallback evaluations!).
fn strong_wolfe_line_search<P: Objective + ?Sized>(
    problem: &P,
    bounds: Option<&Bounds>,
    opts: LbfgsBOptions,
    init: LineSearchInit,
    ws: &mut LbfgsBWorkspace,
    counts: &mut EvalCounts,
) -> Result<Option<(f64, f64)>> {
    let LineSearchInit {
        f0,
        dg0,
        alpha_init,
        alpha_max,
    } = init;
    let n = ws.dim;
    let c1 = opts.c1;
    let c2 = opts.c2;
    let max_evals = opts.max_line_search_evals.max(5);

    let mut alpha_prev = 0.0_f64;
    let mut f_prev = f0;
    let mut dg_prev = dg0;
    ws.x_ls_prev[..n].copy_from_slice(&ws.x[..n]);
    ws.g_ls_prev[..n].copy_from_slice(&ws.g[..n]);

    let mut alpha = alpha_init.clamp(1e-16, alpha_max);
    let mut ls_evals = 0usize;
    let mut last_valid_f = f64::INFINITY;
    let mut last_valid_alpha = 0.0_f64;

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
            counts,
        );
        ls_evals += 1;

        let Ok(f_cur) = eval_res else {
            alpha *= 0.25;

            if alpha < 1e-16 {
                return Ok(None);
            }

            continue;
        };

        last_valid_f = f_cur;
        last_valid_alpha = alpha;

        let dg_cur = dot_slice(&ws.g_trial, &ws.d);

        if f_cur > f0 + c1 * alpha * dg0 || (ls_evals > 1 && f_cur >= f_prev) {
            // Bracket [alpha_prev, alpha]: cache lo = alpha_prev into (x_lo, g_lo).
            ws.x_lo[..n].copy_from_slice(&ws.x_ls_prev[..n]);
            ws.g_lo[..n].copy_from_slice(&ws.g_ls_prev[..n]);

            return zoom(
                problem,
                bounds,
                opts,
                (f0, dg0),
                (
                    BracketPoint {
                        alpha: alpha_prev,
                        f: f_prev,
                        dg: dg_prev,
                    },
                    BracketPoint {
                        alpha,
                        f: f_cur,
                        dg: dg_cur,
                    },
                ),
                (max_evals.saturating_sub(ls_evals), ws, counts),
            );
        }

        if dg_cur.abs() <= -c2 * dg0 {
            return Ok(Some((alpha, f_cur)));
        }

        if dg_cur >= 0.0 {
            // Bracket [alpha, alpha_prev]: cache lo = alpha into (x_lo, g_lo).
            ws.x_lo[..n].copy_from_slice(&ws.x_trial[..n]);
            ws.g_lo[..n].copy_from_slice(&ws.g_trial[..n]);

            return zoom(
                problem,
                bounds,
                opts,
                (f0, dg0),
                (
                    BracketPoint {
                        alpha,
                        f: f_cur,
                        dg: dg_cur,
                    },
                    BracketPoint {
                        alpha: alpha_prev,
                        f: f_prev,
                        dg: dg_prev,
                    },
                ),
                (max_evals.saturating_sub(ls_evals), ws, counts),
            );
        }

        // If we are already at the box boundary with sufficient decrease, accept cleanly.
        if (alpha_max - alpha).abs() <= 1e-14 * alpha_max.max(1.0) {
            return Ok(Some((alpha, f_cur)));
        }

        alpha_prev = alpha;
        f_prev = f_cur;
        dg_prev = dg_cur;
        ws.x_ls_prev[..n].copy_from_slice(&ws.x_trial[..n]);
        ws.g_ls_prev[..n].copy_from_slice(&ws.g_trial[..n]);
        alpha = (alpha * 2.0).min(alpha_max);
    }

    // Fallback: reuse already-evaluated (ws.x_trial, ws.g_trial, last_valid_f) with ZERO extra eval!
    if last_valid_alpha > 0.0 && last_valid_f < f0 {
        Ok(Some((last_valid_alpha, last_valid_f)))
    } else if alpha_prev > 0.0 && f_prev < f0 {
        ws.x_trial[..n].copy_from_slice(&ws.x_ls_prev[..n]);
        ws.g_trial[..n].copy_from_slice(&ws.g_ls_prev[..n]);
        Ok(Some((alpha_prev, f_prev)))
    } else {
        Ok(None)
    }
}

fn zoom<P: Objective + ?Sized>(
    problem: &P,
    bounds: Option<&Bounds>,
    opts: LbfgsBOptions,
    base: (f64, f64),
    bracket: (BracketPoint, BracketPoint),
    state: (usize, &mut LbfgsBWorkspace, &mut EvalCounts),
) -> Result<Option<(f64, f64)>> {
    let (f0, dg0) = base;
    let (mut lo, mut hi) = bracket;
    let (budget, ws, counts) = state;
    let n = ws.dim;
    let c1 = opts.c1;
    let c2 = opts.c2;

    for _ in 0..budget.max(4) {
        let span = (hi.alpha - lo.alpha).abs();

        if span <= 1e-15 * lo.alpha.abs().max(hi.alpha.abs()).max(1.0) {
            break;
        }

        let a_j = cubic_safeguarded_step(lo.alpha, lo.f, lo.dg, hi.alpha, hi.f, hi.dg);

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
            counts,
        )?;
        let dg_j = dot_slice(&ws.g_trial, &ws.d);

        if f_j > f0 + c1 * a_j * dg0 || f_j >= lo.f {
            hi = BracketPoint {
                alpha: a_j,
                f: f_j,
                dg: dg_j,
            };
        } else {
            if dg_j.abs() <= -c2 * dg0 {
                return Ok(Some((a_j, f_j)));
            }

            if dg_j * (hi.alpha - lo.alpha) >= 0.0 {
                hi = lo;
            }

            lo = BracketPoint {
                alpha: a_j,
                f: f_j,
                dg: dg_j,
            };
            ws.x_lo[..n].copy_from_slice(&ws.x_trial[..n]);
            ws.g_lo[..n].copy_from_slice(&ws.g_trial[..n]);
        }
    }

    // Reuse cached (ws.x_lo, ws.g_lo) without re-evaluating objective/gradient!
    if lo.alpha > 0.0 && lo.f < f0 {
        ws.x_trial[..n].copy_from_slice(&ws.x_lo[..n]);
        ws.g_trial[..n].copy_from_slice(&ws.g_lo[..n]);
        return Ok(Some((lo.alpha, lo.f)));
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

pub(super) fn max_feasible_step(x: &[f64], d: &[f64], bounds: Option<&Bounds>) -> f64 {
    let Some(b) = bounds else {
        return f64::INFINITY;
    };

    max_feasible_step_with_idx(x, d, b).0
}

pub(super) fn max_feasible_step_with_idx(x: &[f64], d: &[f64], b: &Bounds) -> (f64, Option<usize>) {
    let lo = b.lower();
    let hi = b.upper();
    let mut alpha_max = f64::INFINITY;
    let mut hit_idx = None;

    for i in 0..x.len() {
        let di = d[i];

        if di > 0.0 && hi[i].is_finite() {
            let step = ((hi[i] - x[i]) / di).max(0.0);

            if step < alpha_max {
                alpha_max = step;
                hit_idx = Some(i);
            }
        } else if di < 0.0 && lo[i].is_finite() {
            let step = ((lo[i] - x[i]) / di).max(0.0);

            if step < alpha_max {
                alpha_max = step;
                hit_idx = Some(i);
            }
        }
    }

    (alpha_max, hit_idx)
}

/// Zero-allocation in-place Shell sort on index slice keyed by `keys[idx]`.
pub(super) fn sort_indices_by_key(indices: &mut [usize], keys: &[f64]) {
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
