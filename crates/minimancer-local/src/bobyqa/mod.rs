//! `BOBYQA`-style quadratic trust-region interpolation solver (Powell 2009)
//! featuring $O((n_{\text{pt}} + n)^2)$ rank-2 inverse-KKT updates (with
//! drift-checked `PivotedLdlt` fallback), poise-weighted point replacement,
//! zero-allocation trust-region `ALTMOV` Lagrange geometry refresh, and
//! active-set `TRSBOX` trust-region conjugate gradients.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
mod model;

use self::model::{
    altmov_geometry_refresh, rebuild_kkt_and_model, replace_point_and_update_model_from_alt,
    select_poise_weighted_replacement, shift_model_center,
};
use gemmstone_core::{MemBuffer, StackReq};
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

/// Reusable buffers for [`Bobyqa`] quadratic model fitting, $O((n_{\text{pt}} + n)^2)$
/// inverse-KKT updates, and active-set `TRSBOX` trust-region subproblems.
pub struct BobyqaWorkspace {
    pub(super) dim: usize,
    pub(super) npt: usize,
    pub(super) kkt_dim: usize,
    pub(super) points: Vec<f64>,
    pub(super) f_vals: Vec<f64>,
    pub(super) x_base: Vec<f64>,
    pub(super) x_base_ref: Vec<f64>,
    pub(super) kkt_scale: f64,
    pub(super) kkt_valid: bool,
    pub(super) updates_since_refactor: usize,
    pub(super) x_center: Vec<f64>,
    pub(super) x_opt: Vec<f64>,
    pub(super) x_trial: Vec<f64>,
    pub(super) g_model: Vec<f64>,
    pub(super) h_model: Vec<f64>,
    pub(super) s_step: Vec<f64>,
    pub(super) kkt_mat: Mat<f64>,
    pub(super) kkt_rhs: Col<f64>,
    pub(super) kkt_inv: Vec<f64>,
    pub(super) ldlt_ws: PivotedLdltWorkspace,
    pub(super) scratch: MemBuffer,
    // Rank-2 inverse-KKT & Lagrange evaluation scratch (zero warm allocations).
    pub(super) v_vec: Vec<f64>,
    pub(super) u_vec: Vec<f64>,
    pub(super) h_col: Vec<f64>,
    pub(super) w_col: Vec<f64>,
    pub(super) l_vals: Vec<f64>,
    pub(super) delta_h: Vec<f64>,
    pub(super) alt_cand: Vec<f64>,
    pub(super) alt_best: Vec<f64>,
    pub(super) alt_grad: Vec<f64>,
    // TRSBOX active-set CG scratch.
    pub(super) cg_fixed: Vec<bool>,
    pub(super) cg_g: Vec<f64>,
    pub(super) cg_r: Vec<f64>,
    pub(super) cg_p: Vec<f64>,
    pub(super) cg_hp: Vec<f64>,
    pub(super) cg_s: Vec<f64>,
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
            kkt_dim,
            points: vec![0.0_f64; npt * dim],
            f_vals: vec![0.0_f64; npt],
            x_base: vec![0.0_f64; dim],
            x_base_ref: vec![0.0_f64; dim],
            kkt_scale: 1.0,
            kkt_valid: false,
            updates_since_refactor: 0,
            x_center: vec![0.0_f64; dim],
            x_opt: vec![0.0_f64; dim],
            x_trial: vec![0.0_f64; dim],
            g_model: vec![0.0_f64; dim],
            h_model: vec![0.0_f64; dim * dim],
            s_step: vec![0.0_f64; dim],
            kkt_mat: Mat::<f64>::zeros(kkt_dim, kkt_dim),
            kkt_rhs: Col::<f64>::zeros(kkt_dim),
            kkt_inv: vec![0.0_f64; kkt_dim * kkt_dim],
            ldlt_ws: PivotedLdltWorkspace::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
            v_vec: vec![0.0_f64; kkt_dim],
            u_vec: vec![0.0_f64; kkt_dim],
            h_col: vec![0.0_f64; kkt_dim],
            w_col: vec![0.0_f64; kkt_dim],
            l_vals: vec![0.0_f64; npt],
            delta_h: vec![0.0_f64; dim * dim],
            alt_cand: vec![0.0_f64; dim],
            alt_best: vec![0.0_f64; dim],
            alt_grad: vec![0.0_f64; dim],
            cg_fixed: vec![false; dim],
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
        let _ = rebuild_kkt_and_model(&mut ws, k_best, rho);

        let mut iterations = 0usize;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut consec_reject = 0usize;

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

            let pred_red = solve_box_trust_region_trsbox(&mut ws, bounds, delta);
            let s_norm = l2_norm(&ws.s_step);

            if s_norm < 0.5 * rho {
                if let Some(far_idx) =
                    farthest_point_index(&ws, k_best, (2.0 * delta).max(2.5 * rho))
                {
                    if evaluations < self.options.max_evaluations {
                        let refresh_rad = (0.5 * delta).max(rho);
                        altmov_geometry_refresh(&mut ws, k_best, far_idx, refresh_rad, bounds);

                        if let Ok(fv) = problem.eval(&ws.alt_best) {
                            evaluations += 1;
                            let new_k_best = if fv < ws.f_vals[k_best] {
                                far_idx
                            } else {
                                k_best
                            };
                            let _ = replace_point_and_update_model_from_alt(
                                &mut ws, far_idx, fv, k_best, new_k_best, rho,
                            );
                            k_best = new_k_best;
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

            // Powell poise-weighted replacement index:
            //   argmax_{t != k_best} max(1, ||y_t - x_opt||^2 / delta^2)^2 * |l_t(x_trial)|.
            let replace_idx = select_poise_weighted_replacement(&mut ws, k_best, delta);
            let old_dist2 = dist_sq_to_point(&ws, replace_idx, &ws.x_opt);
            let trial_dist2 = dist_sq_slices(&ws.x_trial, &ws.x_opt);

            let should_insert = f_trial < f_opt || trial_dist2 < old_dist2 || ratio >= 0.1;

            let mut fit_ok = true;

            if should_insert {
                let new_k_best = if f_trial < f_opt {
                    consec_reject = 0;
                    replace_idx
                } else {
                    consec_reject += 1;
                    k_best
                };

                // Copy trial point without allocation by passing via alt_best buffer.
                ws.alt_best.copy_from_slice(&ws.x_trial);
                fit_ok = replace_point_and_update_model_from_alt(
                    &mut ws,
                    replace_idx,
                    f_trial,
                    k_best,
                    new_k_best,
                    rho,
                );
                k_best = new_k_best;
            } else {
                consec_reject += 1;
            }

            if !fit_ok || consec_reject > n {
                if let Some(far_idx) = farthest_point_index(&ws, k_best, 2.0 * rho) {
                    if evaluations < self.options.max_evaluations {
                        let refresh_rad = (0.5 * delta).max(rho);
                        altmov_geometry_refresh(&mut ws, k_best, far_idx, refresh_rad, bounds);

                        if let Ok(fv) = problem.eval(&ws.alt_best) {
                            evaluations += 1;
                            let new_k_best = if fv < ws.f_vals[k_best] {
                                far_idx
                            } else {
                                k_best
                            };
                            let _ = replace_point_and_update_model_from_alt(
                                &mut ws, far_idx, fv, k_best, new_k_best, rho,
                            );
                            k_best = new_k_best;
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

/// Active-set `TRSBOX` trust-region conjugate gradients solving
/// `min_{||s||_2 <= delta, l <= x_opt + s <= u} g^T s + 0.5 s^T H s`.
///
/// Whenever a step hits a box bound strictly inside the trust-region ball
/// (`alpha_box < alpha_tr`), advances to the bound, freezes the newly binding
/// coordinate, projects the updated residual onto the remaining free face, and
/// continues CG until hitting the trust-region ball or converging on the face!
fn solve_box_trust_region_trsbox(
    ws: &mut BobyqaWorkspace,
    bounds: Option<&Bounds>,
    delta: f64,
) -> f64 {
    let n = ws.dim;
    ws.cg_s.fill(0.0);

    let mut n_free = 0usize;

    for i in 0..n {
        let gi = ws.g_model[i];
        let blocked = match bounds {
            Some(b) => {
                (gi > 0.0 && ws.x_opt[i] <= b.lower()[i] + 1e-14)
                    || (gi < 0.0 && ws.x_opt[i] >= b.upper()[i] - 1e-14)
            }
            None => false,
        };
        ws.cg_fixed[i] = blocked;

        if blocked {
            ws.cg_g[i] = 0.0;
            ws.cg_r[i] = 0.0;
            ws.cg_p[i] = 0.0;
        } else {
            ws.cg_g[i] = gi;
            ws.cg_r[i] = gi;
            ws.cg_p[i] = -gi;
            n_free += 1;
        }
    }

    let mut r_sq: f64 = ws.cg_r.iter().map(|v| v * v).sum();

    if r_sq <= 1e-30 || n_free == 0 {
        ws.s_step.fill(0.0);
        return 0.0;
    }

    let delta2 = delta * delta;
    let tol_sq = (1e-8 * r_sq).max(1e-26);
    let max_iters = (3 * n).max(16);

    for _ in 0..max_iters {
        if n_free == 0 || r_sq <= tol_sq {
            break;
        }

        for r in 0..n {
            if ws.cg_fixed[r] {
                ws.cg_hp[r] = 0.0;
                continue;
            }

            let mut acc = 0.0_f64;

            for c in 0..n {
                if !ws.cg_fixed[c] {
                    acc += ws.h_model[r * n + c] * ws.cg_p[c];
                }
            }

            ws.cg_hp[r] = acc;
        }

        let mut p_hp = 0.0_f64;

        for i in 0..n {
            if !ws.cg_fixed[i] {
                p_hp += ws.cg_p[i] * ws.cg_hp[i];
            }
        }

        let alpha_tr = step_to_trust_ball(&ws.cg_s, &ws.cg_p, delta2);
        let (alpha_box, hit_idx) = step_to_box_with_idx(&ws.x_opt, &ws.cg_s, &ws.cg_p, bounds);

        if p_hp <= 1e-30 {
            if alpha_box < alpha_tr && alpha_box.is_finite() && alpha_box > 0.0 {
                for i in 0..n {
                    if !ws.cg_fixed[i] {
                        ws.cg_s[i] += alpha_box * ws.cg_p[i];
                    }
                }

                if let Some(hv) = hit_idx {
                    freeze_and_restart_trsbox(ws, bounds, hv, &mut n_free, &mut r_sq);
                    continue;
                }
            }

            let alpha_lim = alpha_tr.min(alpha_box);

            if alpha_lim.is_finite() && alpha_lim > 0.0 {
                for i in 0..n {
                    if !ws.cg_fixed[i] {
                        ws.cg_s[i] += alpha_lim * ws.cg_p[i];
                    }
                }
            }

            break;
        }

        let alpha = r_sq / p_hp;

        if alpha_box < alpha && alpha_box < alpha_tr && alpha_box.is_finite() {
            if alpha_box > 0.0 {
                for i in 0..n {
                    if !ws.cg_fixed[i] {
                        ws.cg_s[i] += alpha_box * ws.cg_p[i];
                    }
                }
            }

            if let Some(hv) = hit_idx {
                freeze_and_restart_trsbox(ws, bounds, hv, &mut n_free, &mut r_sq);
                continue;
            }

            break;
        }

        if alpha >= alpha_tr {
            if alpha_tr.is_finite() && alpha_tr > 0.0 {
                for i in 0..n {
                    if !ws.cg_fixed[i] {
                        ws.cg_s[i] += alpha_tr * ws.cg_p[i];
                    }
                }
            }

            break;
        }

        let mut r_new_sq = 0.0_f64;

        for i in 0..n {
            if !ws.cg_fixed[i] {
                ws.cg_s[i] += alpha * ws.cg_p[i];
                ws.cg_r[i] += alpha * ws.cg_hp[i];
                r_new_sq += ws.cg_r[i] * ws.cg_r[i];
            }
        }

        if r_new_sq <= tol_sq {
            break;
        }

        let beta = r_new_sq / r_sq;

        for i in 0..n {
            if !ws.cg_fixed[i] {
                ws.cg_p[i] = -ws.cg_r[i] + beta * ws.cg_p[i];
            }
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

fn freeze_and_restart_trsbox(
    ws: &mut BobyqaWorkspace,
    bounds: Option<&Bounds>,
    hit_var: usize,
    n_free: &mut usize,
    r_sq: &mut f64,
) {
    let n = ws.dim;

    if let Some(b) = bounds {
        ws.cg_s[hit_var] = (ws.x_opt[hit_var] + ws.cg_s[hit_var])
            .clamp(b.lower()[hit_var], b.upper()[hit_var])
            - ws.x_opt[hit_var];
    }

    if !ws.cg_fixed[hit_var] {
        ws.cg_fixed[hit_var] = true;
        *n_free = n_free.saturating_sub(1);
    }

    // Recompute exact model gradient r = g + H * s on remaining free subspace and restart CG!
    let mut new_r_sq = 0.0_f64;

    for r in 0..n {
        if ws.cg_fixed[r] {
            ws.cg_r[r] = 0.0;
            ws.cg_p[r] = 0.0;
            continue;
        }

        let mut hs_r = 0.0_f64;

        for c in 0..n {
            hs_r += ws.h_model[r * n + c] * ws.cg_s[c];
        }

        let ri = ws.g_model[r] + hs_r;
        ws.cg_r[r] = ri;
        ws.cg_p[r] = -ri;
        new_r_sq += ri * ri;
    }

    *r_sq = new_r_sq;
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

fn step_to_box_with_idx(
    x_opt: &[f64],
    s: &[f64],
    p: &[f64],
    bounds: Option<&Bounds>,
) -> (f64, Option<usize>) {
    let Some(b) = bounds else {
        return (f64::INFINITY, None);
    };

    let lo = b.lower();
    let hi = b.upper();
    let mut best = f64::INFINITY;
    let mut hit = None;

    for i in 0..x_opt.len() {
        let cur = x_opt[i] + s[i];
        let pi = p[i];

        if pi > 0.0 && hi[i].is_finite() {
            let cand = ((hi[i] - cur) / pi).max(0.0);

            if cand < best {
                best = cand;
                hit = Some(i);
            }
        } else if pi < 0.0 && lo[i].is_finite() {
            let cand = ((lo[i] - cur) / pi).max(0.0);

            if cand < best {
                best = cand;
                hit = Some(i);
            }
        }
    }

    (best, hit)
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

#[inline]
pub(super) fn dist_sq_to_point(ws: &BobyqaWorkspace, idx: usize, pt: &[f64]) -> f64 {
    let n = ws.dim;
    let off = idx * n;
    dist_sq_slices(&ws.points[off..off + n], pt)
}

#[inline]
pub(super) fn dist_sq_slices(a: &[f64], b: &[f64]) -> f64 {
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
pub(super) fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}
