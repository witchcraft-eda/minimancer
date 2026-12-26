//! `BOBYQA`-style quadratic trust-region interpolation solver (Powell 2009)
//! for noisy, black-box, and non-differentiable box-constrained objectives.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemBuffer, MemStack, Side, StackReq};
use gemmstone_dense::{Col, Mat, PivotedLdltWorkspace};
use minimancer_core::{
    Bounds, Error, Objective, OptimizationResult, Result, StopSignal, TerminationReason,
};

/// Configuration for [`Bobyqa`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BobyqaOptions {
    /// Number of quadratic interpolation points (`None` uses `2 * dim + 1`).
    pub num_interpolation_points: Option<usize>,
    /// Initial trust-region radius $\rho_{\text{beg}} > 0$ (default `0.5`).
    pub rho_beg: f64,
    /// Final stopping trust-region radius $\rho_{\text{end}} > 0$ (default `1e-6`).
    pub rho_end: f64,
    /// Maximum function evaluations (default `2000`).
    pub max_evaluations: usize,
    /// Maximum trust-region iterations (default `1000`).
    pub max_iterations: usize,
}

impl Default for BobyqaOptions {
    fn default() -> Self {
        Self {
            num_interpolation_points: None,
            rho_beg: 0.5,
            rho_end: 1e-6,
            max_evaluations: 2000,
            max_iterations: 1000,
        }
    }
}

/// Reusable buffers for [`Bobyqa`] quadratic model fitting and trust-region subproblems.
pub struct BobyqaWorkspace {
    dim: usize,
    npt: usize,
    points: Vec<f64>,
    f_vals: Vec<f64>,
    x_base: Vec<f64>,
    x_center: Vec<f64>,
    x_opt: Vec<f64>,
    x_trial: Vec<f64>,
    g_model: Vec<f64>,
    h_model: Vec<f64>,
    s_step: Vec<f64>,
    kkt_mat: Mat<f64>,
    kkt_rhs: Col<f64>,
    ldlt_ws: PivotedLdltWorkspace,
    scratch: MemBuffer,
    cg_g: Vec<f64>,
    cg_r: Vec<f64>,
    cg_p: Vec<f64>,
    cg_hp: Vec<f64>,
    cg_s: Vec<f64>,
}

impl BobyqaWorkspace {
    /// Pre-allocate buffers for `dim` variables and `npt` interpolation points.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or `npt` outside `[dim + 2, (dim + 1)(dim + 2)/2]`.
    pub fn new(dim: usize, npt: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter("BobyqaWorkspace requires dim >= 1"));
        }

        let max_npt = (dim + 1) * (dim + 2) / 2;

        if npt < dim + 2 || npt > max_npt {
            return Err(Error::InvalidParameter(
                "BOBYQA requires dim + 2 <= npt <= (dim + 1)(dim + 2)/2",
            ));
        }

        let kkt_dim = npt + dim + 1;

        Ok(Self {
            dim,
            npt,
            points: vec![0.0_f64; npt * dim],
            f_vals: vec![0.0_f64; npt],
            x_base: vec![0.0_f64; dim],
            x_center: vec![0.0_f64; dim],
            x_opt: vec![0.0_f64; dim],
            x_trial: vec![0.0_f64; dim],
            g_model: vec![0.0_f64; dim],
            h_model: vec![0.0_f64; dim * dim],
            s_step: vec![0.0_f64; dim],
            kkt_mat: Mat::<f64>::zeros(kkt_dim, kkt_dim),
            kkt_rhs: Col::<f64>::zeros(kkt_dim),
            ldlt_ws: PivotedLdltWorkspace::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
            cg_g: vec![0.0_f64; dim],
            cg_r: vec![0.0_f64; dim],
            cg_p: vec![0.0_f64; dim],
            cg_hp: vec![0.0_f64; dim],
            cg_s: vec![0.0_f64; dim],
        })
    }
}

/// Powell-style `BOBYQA` derivative-free quadratic trust-region interpolation solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bobyqa {
    options: BobyqaOptions,
}

impl Bobyqa {
    /// Construct a new `BOBYQA` solver with explicit [`BobyqaOptions`].
    #[must_use]
    pub const fn new(options: BobyqaOptions) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &BobyqaOptions {
        &self.options
    }

    /// Minimize `problem` starting from `x0` without requiring derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, mismatched dimensions, or callback failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<OptimizationResult>
    where
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();

        if x0.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }

        if !self.options.rho_beg.is_finite()
            || !self.options.rho_end.is_finite()
            || self.options.rho_beg <= 0.0
            || self.options.rho_end <= 0.0
            || self.options.rho_end > self.options.rho_beg
        {
            return Err(Error::InvalidParameter(
                "BOBYQA requires 0 < rho_end <= rho_beg",
            ));
        }

        let max_npt = (n + 1) * (n + 2) / 2;
        let npt = self
            .options
            .num_interpolation_points
            .unwrap_or(2 * n + 1)
            .clamp(n + 2, max_npt);
        let mut ws = BobyqaWorkspace::new(n, npt)?;
        let bounds = problem.bounds();

        let mut rho = self.options.rho_beg;

        if let Some(b) = bounds {
            for j in 0..n {
                let width = b.upper()[j] - b.lower()[j];

                if width.is_finite() && width > 0.0 {
                    rho = rho.min(0.45 * width);
                }
            }
        }

        let rho_end = self.options.rho_end.min(0.5 * rho);
        let mut delta = rho;

        ws.x_base.copy_from_slice(x0);

        if let Some(b) = bounds {
            b.project_into(&mut ws.x_base);
        }

        ws.x_center.copy_from_slice(&ws.x_base);

        let mut evaluations = 0usize;

        ws.points[0..n].copy_from_slice(&ws.x_base);
        ws.f_vals[0] = problem.eval(&ws.x_base)?;
        evaluations += 1;

        let mut k_best = 0usize;
        let mut next_pt = 1usize;

        // First n points: +rho along each axis.
        for j in 0..n {
            if next_pt >= npt {
                break;
            }

            let off = next_pt * n;
            ws.points[off..off + n].copy_from_slice(&ws.x_base);

            let step = feasible_axis_step(ws.x_base[j], rho, bounds, j);
            ws.points[off + j] = ws.x_base[j] + step;

            let fv = problem.eval(&ws.points[off..off + n])?;
            ws.f_vals[next_pt] = fv;
            evaluations += 1;

            if fv < ws.f_vals[k_best] {
                k_best = next_pt;
            }

            next_pt += 1;
        }

        // Next n points: opposite axis directions.
        for j in 0..n {
            if next_pt >= npt {
                break;
            }

            let off = next_pt * n;
            ws.points[off..off + n].copy_from_slice(&ws.x_base);

            let first_step = ws.points[(j + 1) * n + j] - ws.x_base[j];
            let step = opposite_axis_step(ws.x_base[j], first_step, rho, bounds, j);
            ws.points[off + j] = ws.x_base[j] + step;

            let fv = problem.eval(&ws.points[off..off + n])?;
            ws.f_vals[next_pt] = fv;
            evaluations += 1;

            if fv < ws.f_vals[k_best] {
                k_best = next_pt;
            }

            next_pt += 1;
        }

        // Extra points beyond 2n+1: pairwise combinations.
        'diag: for i in 0..n {
            for j in (i + 1)..n {
                if next_pt >= npt {
                    break 'diag;
                }

                let off = next_pt * n;
                ws.points[off..off + n].copy_from_slice(&ws.x_base);
                ws.points[off + i] = ws.points[(i + 1) * n + i];
                ws.points[off + j] = ws.points[(j + 1) * n + j];

                let fv = problem.eval(&ws.points[off..off + n])?;
                ws.f_vals[next_pt] = fv;
                evaluations += 1;

                if fv < ws.f_vals[k_best] {
                    k_best = next_pt;
                }

                next_pt += 1;
            }
        }

        ws.h_model.fill(0.0);
        ws.g_model.fill(0.0);
        let _ = update_min_frobenius_model(&mut ws, k_best, rho);

        let mut iterations = 0usize;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut consec_reject = 0usize;
        let mut geom_axis = 0usize;

        while iterations < self.options.max_iterations && evaluations < self.options.max_evaluations
        {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            let best_off = k_best * n;
            ws.x_opt.copy_from_slice(&ws.points[best_off..best_off + n]);
            let f_opt = ws.f_vals[k_best];

            // Shift model gradient to current x_opt if center moved.
            shift_model_center(&mut ws, k_best);

            let pred_red = solve_box_trust_region_cg(&mut ws, bounds, delta);
            let s_norm = l2_norm(&ws.s_step);

            if s_norm < 0.5 * rho {
                if let Some(far_idx) =
                    farthest_point_index(&ws, k_best, (2.0 * delta).max(2.5 * rho))
                {
                    if evaluations < self.options.max_evaluations {
                        geometry_refresh_point(
                            &mut ws,
                            k_best,
                            far_idx,
                            rho,
                            bounds,
                            &mut geom_axis,
                        );
                        let off = far_idx * n;

                        if let Ok(fv) = problem.eval(&ws.points[off..off + n]) {
                            ws.f_vals[far_idx] = fv;
                            evaluations += 1;

                            if fv < ws.f_vals[k_best] {
                                k_best = far_idx;
                            }

                            let _ = update_min_frobenius_model(&mut ws, k_best, rho);
                        }
                    }
                } else if rho <= rho_end {
                    termination = TerminationReason::Converged;
                    break;
                } else {
                    rho = next_rho(rho, rho_end);
                    delta = (0.5 * delta).max(rho);
                    consec_reject = 0;
                }

                iterations += 1;
                continue;
            }

            for j in 0..n {
                let raw = ws.x_opt[j] + ws.s_step[j];
                ws.x_trial[j] = match bounds {
                    Some(b) => raw.clamp(b.lower()[j], b.upper()[j]),
                    None => raw,
                };
            }

            let f_trial = problem.eval(&ws.x_trial).unwrap_or(f64::INFINITY);
            evaluations += 1;

            let act_red = f_opt - f_trial;
            let ratio = if pred_red > 1e-30 {
                act_red / pred_red
            } else if act_red > 0.0 {
                1.0
            } else {
                -1.0
            };

            if ratio <= 0.1 {
                delta = (0.5 * s_norm).max(rho);
            } else if ratio <= 0.7 {
                delta = (0.5 * delta).max(s_norm).max(rho);
            } else {
                delta = (2.0 * s_norm).max(delta).max(rho);
            }

            // Decide which interpolation point to replace: prefer the point farthest from x_opt.
            let replace_idx = select_replacement_index(&ws, k_best);
            let old_dist2 = dist_sq_to_point(&ws, replace_idx, &ws.x_opt);
            let trial_dist2 = dist_sq_slices(&ws.x_trial, &ws.x_opt);

            let should_insert = f_trial < f_opt || trial_dist2 < old_dist2 || ratio >= 0.1;

            let mut fit_ok = true;

            if should_insert {
                let rep_off = replace_idx * n;
                ws.points[rep_off..rep_off + n].copy_from_slice(&ws.x_trial);
                ws.f_vals[replace_idx] = f_trial;

                if f_trial < f_opt {
                    k_best = replace_idx;
                    consec_reject = 0;
                } else {
                    consec_reject += 1;
                }

                fit_ok = update_min_frobenius_model(&mut ws, k_best, rho);
            } else {
                consec_reject += 1;
            }

            if !fit_ok || consec_reject > n {
                if let Some(far_idx) = farthest_point_index(&ws, k_best, 2.0 * rho) {
                    if evaluations < self.options.max_evaluations {
                        geometry_refresh_point(
                            &mut ws,
                            k_best,
                            far_idx,
                            rho,
                            bounds,
                            &mut geom_axis,
                        );
                        let off = far_idx * n;

                        if let Ok(fv) = problem.eval(&ws.points[off..off + n]) {
                            ws.f_vals[far_idx] = fv;
                            evaluations += 1;

                            if fv < ws.f_vals[k_best] {
                                k_best = far_idx;
                            }

                            let _ = update_min_frobenius_model(&mut ws, k_best, rho);
                        }
                    }

                    consec_reject = 0;
                } else if rho <= rho_end {
                    termination = TerminationReason::Converged;
                    break;
                } else {
                    rho = next_rho(rho, rho_end);
                    delta = rho;
                    consec_reject = 0;
                }
            }

            iterations += 1;
        }

        let best_off = k_best * n;
        let x_best = ws.points[best_off..best_off + n].to_vec();
        let g_norm = ws.g_model.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        Ok(OptimizationResult {
            x: x_best,
            value: ws.f_vals[k_best],
            grad_norm: g_norm,
            constraint_violation: 0.0,
            evaluations,
            gradient_evaluations: 0,
            iterations,
            termination,
        })
    }
}

fn shift_model_center(ws: &mut BobyqaWorkspace, k_best: usize) {
    let n = ws.dim;
    let best_off = k_best * n;
    let mut moved = false;

    for i in 0..n {
        if (ws.points[best_off + i] - ws.x_center[i]).abs() > 0.0 {
            moved = true;
            break;
        }
    }

    if !moved {
        return;
    }

    // g_new = g_old + H * (x_new - x_old), H unchanged.
    for r in 0..n {
        let mut h_d = 0.0_f64;

        for c in 0..n {
            let dc = ws.points[best_off + c] - ws.x_center[c];
            h_d += ws.h_model[r * n + c] * dc;
        }

        ws.g_model[r] += h_d;
    }

    ws.x_center
        .copy_from_slice(&ws.points[best_off..best_off + n]);
}

/// Powell's incremental minimum-Frobenius-norm quadratic update:
/// finds $\Delta Q(s) = \Delta c + \Delta g^\top s + \frac{1}{2} s^\top \Delta H s$
/// minimizing $\|\Delta H\|_F^2$ subject to $Q_{\text{old}}(y_i) + \Delta Q(y_i - x_{\text{opt}}) = f_i$.
fn update_min_frobenius_model(ws: &mut BobyqaWorkspace, k_best: usize, rho: f64) -> bool {
    shift_model_center(ws, k_best);

    let n = ws.dim;
    let npt = ws.npt;
    let kkt_dim = npt + n + 1;
    let best_off = k_best * n;
    let f_opt = ws.f_vals[k_best];

    // Characteristic radius scale across interpolation set for well-conditioned KKT solve.
    let mut max_r2 = rho * rho;

    for i in 0..npt {
        let d2 = dist_sq_to_point(ws, i, &ws.x_center);

        if d2 > max_r2 {
            max_r2 = d2;
        }
    }

    let scale = max_r2.sqrt().max(1e-8);
    let inv_scale = 1.0 / scale;

    for c in 0..kkt_dim {
        for r in c..kkt_dim {
            ws.kkt_mat[(r, c)] = 0.0;
        }
    }

    for i in 0..npt {
        let pi = &ws.points[i * n..(i + 1) * n];

        for j in 0..=i {
            let pj = &ws.points[j * n..(j + 1) * n];
            let mut dot = 0.0_f64;

            for d in 0..n {
                let si = (pi[d] - ws.points[best_off + d]) * inv_scale;
                let sj = (pj[d] - ws.points[best_off + d]) * inv_scale;
                dot += si * sj;
            }

            ws.kkt_mat[(i, j)] = 0.5 * dot * dot;
        }

        ws.kkt_mat[(i, i)] += 1e-13;
        ws.kkt_mat[(npt, i)] = 1.0;

        for d in 0..n {
            ws.kkt_mat[(npt + 1 + d, i)] = (pi[d] - ws.points[best_off + d]) * inv_scale;
        }

        // Residual r_i = f_i - Q_old(y_i) preserves existing Hessian curvature!
        let mut q_old = f_opt;

        for r in 0..n {
            let sr = pi[r] - ws.points[best_off + r];
            let mut hs_r = 0.0_f64;

            for c in 0..n {
                let sc = pi[c] - ws.points[best_off + c];
                hs_r += ws.h_model[r * n + c] * sc;
            }

            q_old += ws.g_model[r] * sr + 0.5 * sr * hs_r;
        }

        ws.kkt_rhs[i] = ws.f_vals[i] - q_old;
    }

    for r in npt..kkt_dim {
        ws.kkt_rhs[r] = 0.0;
    }

    let factor_res = ws.ldlt_ws.factor(
        ws.kkt_mat.view(),
        Side::Lower,
        (Executor::Seq, MemStack::new(&mut ws.scratch)),
    );

    let Ok(factor) = factor_res else {
        return false;
    };

    if factor
        .solve_in_place(ws.kkt_rhs.view_mut().into_matrix())
        .is_err()
    {
        return false;
    }

    for d in 0..n {
        let dgd = ws.kkt_rhs[npt + 1 + d] * inv_scale;

        if !dgd.is_finite() {
            return false;
        }

        ws.g_model[d] += dgd;
    }

    let inv_scale2 = inv_scale * inv_scale;

    for i in 0..npt {
        let lam = ws.kkt_rhs[i];

        if !lam.is_finite() {
            return false;
        }

        let off = i * n;

        for r in 0..n {
            let sr = (ws.points[off + r] - ws.points[best_off + r]) * inv_scale;
            let coeff = lam * sr * inv_scale2;

            for c in 0..=r {
                let sc = (ws.points[off + c] - ws.points[best_off + c]) * inv_scale;
                ws.h_model[r * n + c] += coeff * sc;
            }
        }
    }

    for r in 0..n {
        for c in 0..r {
            ws.h_model[c * n + r] = ws.h_model[r * n + c];
        }
    }

    true
}

fn feasible_axis_step(x: f64, rho: f64, bounds: Option<&Bounds>, j: usize) -> f64 {
    let Some(b) = bounds else {
        return rho;
    };

    let lo = b.lower()[j];
    let hi = b.upper()[j];

    if hi.is_finite() && x + rho > hi {
        if lo.is_finite() && x - rho < lo {
            let up = hi - x;
            let dn = x - lo;

            if up >= dn { up } else { -dn }
        } else {
            -rho
        }
    } else {
        rho
    }
}

fn opposite_axis_step(x: f64, first_step: f64, rho: f64, bounds: Option<&Bounds>, j: usize) -> f64 {
    let cand = -first_step;
    let Some(b) = bounds else {
        return cand;
    };

    let lo = b.lower()[j];
    let hi = b.upper()[j];

    if x + cand >= lo && x + cand <= hi {
        cand
    } else if first_step > 0.0 && x + 2.0 * rho <= hi {
        2.0 * rho
    } else if first_step < 0.0 && x - 2.0 * rho >= lo {
        -2.0 * rho
    } else {
        0.5 * first_step
    }
}

/// Projected Steihaug–Toint truncated CG solving
/// `min_{||s||_2 <= delta, l <= x_opt + s <= u} g^T s + 0.5 s^T H s`.
fn solve_box_trust_region_cg(ws: &mut BobyqaWorkspace, bounds: Option<&Bounds>, delta: f64) -> f64 {
    let n = ws.dim;
    ws.cg_s.fill(0.0);

    for i in 0..n {
        let gi = ws.g_model[i];
        let blocked = match bounds {
            Some(b) => {
                (gi > 0.0 && ws.x_opt[i] <= b.lower()[i] + 1e-14)
                    || (gi < 0.0 && ws.x_opt[i] >= b.upper()[i] - 1e-14)
            }
            None => false,
        };
        ws.cg_g[i] = if blocked { 0.0 } else { gi };
        ws.cg_r[i] = ws.cg_g[i];
        ws.cg_p[i] = -ws.cg_r[i];
    }

    let mut r_sq: f64 = ws.cg_r.iter().map(|v| v * v).sum();

    if r_sq <= 1e-30 {
        ws.s_step.fill(0.0);
        return 0.0;
    }

    let delta2 = delta * delta;
    let tol_sq = (1e-8 * r_sq).max(1e-26);

    for _ in 0..(2 * n).max(10) {
        for r in 0..n {
            let mut acc = 0.0_f64;

            for c in 0..n {
                acc += ws.h_model[r * n + c] * ws.cg_p[c];
            }

            ws.cg_hp[r] = acc;
        }

        let p_hp: f64 = ws.cg_p.iter().zip(&ws.cg_hp).map(|(&a, &b)| a * b).sum();

        let alpha_tr = step_to_trust_ball(&ws.cg_s, &ws.cg_p, delta2);
        let alpha_box = step_to_box(&ws.x_opt, &ws.cg_s, &ws.cg_p, bounds);
        let alpha_lim = alpha_tr.min(alpha_box);

        if p_hp <= 1e-30 {
            if alpha_lim.is_finite() && alpha_lim > 0.0 {
                for i in 0..n {
                    ws.cg_s[i] += alpha_lim * ws.cg_p[i];
                }
            }

            break;
        }

        let alpha = r_sq / p_hp;

        if alpha >= alpha_lim {
            if alpha_lim.is_finite() && alpha_lim > 0.0 {
                for i in 0..n {
                    ws.cg_s[i] += alpha_lim * ws.cg_p[i];
                }
            }

            break;
        }

        let mut r_new_sq = 0.0_f64;

        for i in 0..n {
            ws.cg_s[i] += alpha * ws.cg_p[i];
            ws.cg_r[i] += alpha * ws.cg_hp[i];
            r_new_sq += ws.cg_r[i] * ws.cg_r[i];
        }

        if r_new_sq <= tol_sq {
            break;
        }

        let beta = r_new_sq / r_sq;

        for i in 0..n {
            ws.cg_p[i] = -ws.cg_r[i] + beta * ws.cg_p[i];
        }

        r_sq = r_new_sq;
    }

    for i in 0..n {
        ws.s_step[i] = match bounds {
            Some(b) => (ws.x_opt[i] + ws.cg_s[i]).clamp(b.lower()[i], b.upper()[i]) - ws.x_opt[i],
            None => ws.cg_s[i],
        };
    }

    let mut q_val = 0.0_f64;

    for r in 0..n {
        let sr = ws.s_step[r];
        let mut hs_r = 0.0_f64;

        for c in 0..n {
            hs_r += ws.h_model[r * n + c] * ws.s_step[c];
        }

        q_val += ws.g_model[r] * sr + 0.5 * sr * hs_r;
    }

    (-q_val).max(0.0)
}

fn step_to_trust_ball(s: &[f64], p: &[f64], delta2: f64) -> f64 {
    let mut ss = 0.0_f64;
    let mut sp = 0.0_f64;
    let mut pp = 0.0_f64;

    for (&si, &pi) in s.iter().zip(p.iter()) {
        ss += si * si;
        sp += si * pi;
        pp += pi * pi;
    }

    if pp <= 1e-30 {
        return 0.0;
    }

    let disc = (sp * sp + pp * (delta2 - ss)).max(0.0);
    ((-sp + disc.sqrt()) / pp).max(0.0)
}

fn step_to_box(x_opt: &[f64], s: &[f64], p: &[f64], bounds: Option<&Bounds>) -> f64 {
    let Some(b) = bounds else {
        return f64::INFINITY;
    };

    let lo = b.lower();
    let hi = b.upper();
    let mut best = f64::INFINITY;

    for i in 0..x_opt.len() {
        let cur = x_opt[i] + s[i];
        let pi = p[i];

        if pi > 0.0 && hi[i].is_finite() {
            best = best.min(((hi[i] - cur) / pi).max(0.0));
        } else if pi < 0.0 && lo[i].is_finite() {
            best = best.min(((lo[i] - cur) / pi).max(0.0));
        }
    }

    best
}

fn select_replacement_index(ws: &BobyqaWorkspace, k_best: usize) -> usize {
    let mut worst_idx = if k_best == 0 { 1 } else { 0 };
    let mut worst_d2 = -1.0_f64;

    for i in 0..ws.npt {
        if i == k_best {
            continue;
        }

        let d2 = dist_sq_to_point(ws, i, &ws.x_opt);

        if d2 > worst_d2 {
            worst_d2 = d2;
            worst_idx = i;
        }
    }

    worst_idx
}

fn farthest_point_index(ws: &BobyqaWorkspace, k_best: usize, threshold: f64) -> Option<usize> {
    let thresh2 = threshold * threshold;
    let mut best_d2 = thresh2;
    let mut found = None;

    for i in 0..ws.npt {
        if i == k_best {
            continue;
        }

        let d2 = dist_sq_to_point(ws, i, &ws.x_opt);

        if d2 > best_d2 {
            best_d2 = d2;
            found = Some(i);
        }
    }

    found
}

fn geometry_refresh_point(
    ws: &mut BobyqaWorkspace,
    k_best: usize,
    target_idx: usize,
    rho: f64,
    bounds: Option<&Bounds>,
    geom_axis: &mut usize,
) {
    let n = ws.dim;
    let best_off = k_best * n;
    let tgt_off = target_idx * n;

    // Pick an axis direction cycling across coordinates (and alternating +/- signs)
    // that maximizes separation from all remaining interpolation points!
    let mut best_cand = vec![0.0_f64; n];
    let mut best_min_d2 = -1.0_f64;

    for offset in 0..(2 * n) {
        let dir_id = (*geom_axis + offset) % (2 * n);
        let axis = dir_id % n;
        let sign = if dir_id < n { 1.0 } else { -1.0 };

        let mut cand = ws.points[best_off..best_off + n].to_vec();
        let raw = cand[axis] + sign * rho;
        cand[axis] = match bounds {
            Some(b) => raw.clamp(b.lower()[axis], b.upper()[axis]),
            None => raw,
        };

        let mut min_d2 = f64::INFINITY;

        for i in 0..ws.npt {
            if i == target_idx {
                continue;
            }

            let d2 = dist_sq_to_point(ws, i, &cand);

            if d2 < min_d2 {
                min_d2 = d2;
            }
        }

        if min_d2 > best_min_d2 {
            best_min_d2 = min_d2;
            best_cand = cand;
        }
    }

    *geom_axis = (*geom_axis + 1) % (2 * n);
    ws.points[tgt_off..tgt_off + n].copy_from_slice(&best_cand);
}

#[inline]
fn dist_sq_to_point(ws: &BobyqaWorkspace, idx: usize, pt: &[f64]) -> f64 {
    let n = ws.dim;
    let off = idx * n;
    dist_sq_slices(&ws.points[off..off + n], pt)
}

#[inline]
fn dist_sq_slices(a: &[f64], b: &[f64]) -> f64 {
    let mut d2 = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        d2 += diff * diff;
    }

    d2
}

#[inline]
fn next_rho(rho: f64, rho_end: f64) -> f64 {
    let ratio = rho / rho_end;

    if ratio <= 16.0 {
        rho_end
    } else if ratio <= 250.0 {
        ratio.sqrt() * rho_end
    } else {
        0.1 * rho
    }
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}
