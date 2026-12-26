//! Minimum-Frobenius quadratic interpolation model, $O((n_{\text{pt}} + n)^2)$
//! rank-2 inverse-KKT updates with `PivotedLdlt` fallback, poise-weighted
//! replacement selection, and zero-allocation `ALTMOV` Lagrange geometry refresh.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemStack, Side};
use minimancer_core::Bounds;

use super::{BobyqaWorkspace, dist_sq_slices, dist_sq_to_point, l2_norm};

pub(super) fn shift_model_center(ws: &mut BobyqaWorkspace, k_best: usize) {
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

/// Evaluate current quadratic model $Q(x) = f(x_{\text{center}}) + g^\top s + \frac{1}{2} s^\top H s$.
#[inline]
fn eval_quad_model(ws: &BobyqaWorkspace, k_center: usize, x: &[f64]) -> f64 {
    let n = ws.dim;
    let mut q = ws.f_vals[k_center];

    for r in 0..n {
        let sr = x[r] - ws.x_center[r];
        let mut hs_r = 0.0_f64;

        for c in 0..n {
            let sc = x[c] - ws.x_center[c];
            hs_r += ws.h_model[r * n + c] * sc;
        }

        q += ws.g_model[r] * sr + 0.5 * sr * hs_r;
    }

    q
}

/// Full $O((n_{\text{pt}} + n)^3)$ `PivotedLdlt` KKT rebuild and inverse computation
/// (called initially and only on drift/re-centering fallback).
pub(super) fn rebuild_kkt_and_model(ws: &mut BobyqaWorkspace, k_best: usize, rho: f64) -> bool {
    shift_model_center(ws, k_best);

    let n = ws.dim;
    let npt = ws.npt;
    let m = ws.kkt_dim;
    let best_off = k_best * n;
    let f_opt = ws.f_vals[k_best];

    ws.x_base_ref
        .copy_from_slice(&ws.points[best_off..best_off + n]);

    let mut max_r2 = rho * rho;

    for i in 0..npt {
        let d2 = dist_sq_to_point(ws, i, &ws.x_base_ref);

        if d2 > max_r2 {
            max_r2 = d2;
        }
    }

    let scale = max_r2.sqrt().max(1e-8);
    ws.kkt_scale = scale;
    let inv_scale = 1.0 / scale;

    for c in 0..m {
        for r in c..m {
            ws.kkt_mat[(r, c)] = 0.0;
        }
    }

    for i in 0..npt {
        let pi = &ws.points[i * n..(i + 1) * n];

        for j in 0..=i {
            let pj = &ws.points[j * n..(j + 1) * n];
            let mut dot = 0.0_f64;

            for d in 0..n {
                let si = (pi[d] - ws.x_base_ref[d]) * inv_scale;
                let sj = (pj[d] - ws.x_base_ref[d]) * inv_scale;
                dot += si * sj;
            }

            ws.kkt_mat[(i, j)] = 0.5 * dot * dot;
        }

        ws.kkt_mat[(i, i)] += 1e-13;
        ws.kkt_mat[(npt, i)] = 1.0;

        for d in 0..n {
            ws.kkt_mat[(npt + 1 + d, i)] = (pi[d] - ws.x_base_ref[d]) * inv_scale;
        }

        let q_old = eval_quad_model(ws, k_best, pi);
        ws.kkt_rhs[i] = ws.f_vals[i] - q_old;
    }

    for r in npt..m {
        ws.kkt_rhs[r] = 0.0;
    }

    let factor_res = ws.ldlt_ws.factor(
        ws.kkt_mat.view(),
        Side::Lower,
        (Executor::Seq, MemStack::new(&mut ws.scratch)),
    );

    let Ok(factor) = factor_res else {
        ws.kkt_valid = false;
        return false;
    };

    if factor
        .solve_in_place(ws.kkt_rhs.view_mut().into_matrix())
        .is_err()
    {
        ws.kkt_valid = false;
        return false;
    }

    for d in 0..n {
        let dgd = ws.kkt_rhs[npt + 1 + d] * inv_scale;

        if !dgd.is_finite() {
            ws.kkt_valid = false;
            return false;
        }

        ws.g_model[d] += dgd;
    }

    let inv_scale2 = inv_scale * inv_scale;

    for i in 0..npt {
        let lam = ws.kkt_rhs[i];

        if !lam.is_finite() {
            ws.kkt_valid = false;
            return false;
        }

        let off = i * n;

        for r in 0..n {
            let sr = (ws.points[off + r] - ws.x_base_ref[r]) * inv_scale;
            let coeff = lam * sr * inv_scale2;

            for c in 0..=r {
                let sc = (ws.points[off + c] - ws.x_base_ref[c]) * inv_scale;
                ws.h_model[r * n + c] += coeff * sc;
            }
        }
    }

    for r in 0..n {
        for c in 0..r {
            ws.h_model[c * n + r] = ws.h_model[r * n + c];
        }
    }

    // Populate explicit inverse H = W^{-1} column by column for subsequent O(m^2) updates.
    for col in 0..m {
        for r in 0..m {
            ws.kkt_rhs[r] = if r == col { 1.0 } else { 0.0 };
        }

        if factor
            .solve_in_place(ws.kkt_rhs.view_mut().into_matrix())
            .is_err()
        {
            ws.kkt_valid = false;
            return true;
        }

        for r in 0..m {
            let v = ws.kkt_rhs[r];

            if !v.is_finite() {
                ws.kkt_valid = false;
                return true;
            }

            ws.kkt_inv[r * m + col] = v;
        }
    }

    // Symmetrize H to prevent tiny triangular drift.
    for r in 0..m {
        for c in 0..r {
            let avg = 0.5 * (ws.kkt_inv[r * m + c] + ws.kkt_inv[c * m + r]);
            ws.kkt_inv[r * m + c] = avg;
            ws.kkt_inv[c * m + r] = avg;
        }
    }

    let _ = f_opt;
    ws.kkt_valid = true;
    ws.updates_since_refactor = 0;
    true
}

/// Powell $O((n_{\text{pt}} + n)^2)$ symmetric rank-2 inverse-KKT update when
/// replacing single point `replace_idx` with `ws.alt_best`, with automatic
/// drift/conditioning fallback to [`rebuild_kkt_and_model`].
pub(super) fn replace_point_and_update_model_from_alt(
    ws: &mut BobyqaWorkspace,
    replace_idx: usize,
    f_new: f64,
    k_best_old: usize,
    k_best_new: usize,
    rho: f64,
) -> bool {
    let n = ws.dim;
    let npt = ws.npt;
    let m = ws.kkt_dim;
    let rep_off = replace_idx * n;

    // Ensure model center matches k_best_old before computing exact residual delta_f.
    shift_model_center(ws, k_best_old);
    let q_old_new = eval_quad_model(ws, k_best_old, &ws.alt_best);
    let delta_f = f_new - q_old_new;

    // Check if full re-centering/refactor is warranted by drift or distance from x_base_ref.
    let need_refactor = !ws.kkt_valid
        || ws.updates_since_refactor >= 2 * npt
        || dist_sq_slices(&ws.alt_best, &ws.x_base_ref) > 64.0 * ws.kkt_scale * ws.kkt_scale
        || !delta_f.is_finite();

    if need_refactor {
        ws.points[rep_off..rep_off + n].copy_from_slice(&ws.alt_best);
        ws.f_vals[replace_idx] = f_new;
        return rebuild_kkt_and_model(ws, k_best_new, rho);
    }

    let inv_scale = 1.0 / ws.kkt_scale;

    // Build difference vector u = W_new[:, t] - W_old[:, t] (with u[t] = 0.5 * (W_new[t,t] - W_old[t,t])).
    for i in 0..npt {
        let pi = &ws.points[i * n..(i + 1) * n];

        if i == replace_idx {
            let mut old_sq = 0.0_f64;
            let mut new_sq = 0.0_f64;

            for d in 0..n {
                let so = (pi[d] - ws.x_base_ref[d]) * inv_scale;
                let sn = (ws.alt_best[d] - ws.x_base_ref[d]) * inv_scale;
                old_sq += so * so;
                new_sq += sn * sn;
            }

            let w_old_tt = 0.5 * old_sq * old_sq + 1e-13;
            let w_new_tt = 0.5 * new_sq * new_sq + 1e-13;
            ws.u_vec[i] = 0.5 * (w_new_tt - w_old_tt);
        } else {
            let mut dot_old = 0.0_f64;
            let mut dot_new = 0.0_f64;

            for d in 0..n {
                let si = (pi[d] - ws.x_base_ref[d]) * inv_scale;
                let so = (ws.points[rep_off + d] - ws.x_base_ref[d]) * inv_scale;
                let sn = (ws.alt_best[d] - ws.x_base_ref[d]) * inv_scale;
                dot_old += si * so;
                dot_new += si * sn;
            }

            ws.u_vec[i] = 0.5 * (dot_new * dot_new - dot_old * dot_old);
        }
    }

    ws.u_vec[npt] = 0.0;

    for d in 0..n {
        ws.u_vec[npt + 1 + d] = (ws.alt_best[d] - ws.points[rep_off + d]) * inv_scale;
    }

    // Commit new interpolation point.
    ws.points[rep_off..rep_off + n].copy_from_slice(&ws.alt_best);
    ws.f_vals[replace_idx] = f_new;

    // h = H[:, t], w = H * u  (O(m^2) flops!).
    for r in 0..m {
        ws.h_col[r] = ws.kkt_inv[r * m + replace_idx];
        let row = &ws.kkt_inv[r * m..(r + 1) * m];
        let mut acc = 0.0_f64;

        for c in 0..m {
            acc += row[c] * ws.u_vec[c];
        }

        ws.w_col[r] = acc;
    }

    let alpha = ws.h_col[replace_idx];
    let mut beta = 0.0_f64;
    let mut gamma = 0.0_f64;

    for r in 0..m {
        beta += ws.h_col[r] * ws.u_vec[r];
        gamma += ws.u_vec[r] * ws.w_col[r];
    }

    let tau = 1.0 + beta;
    let denom = alpha * gamma - tau * tau;

    if !denom.is_finite() || denom.abs() < 1e-10 {
        return rebuild_kkt_and_model(ws, k_best_new, rho);
    }

    // Symmetric rank-2 inverse update:
    //   H_new = H - (1 / denom) * (gamma * h h^T - tau * (h w^T + w h^T) + alpha * w w^T).
    let inv_d = 1.0 / denom;

    for r in 0..m {
        let hr = ws.h_col[r];
        let wr = ws.w_col[r];
        let g_hr = gamma * hr;
        let t_hr = tau * hr;
        let t_wr = tau * wr;
        let a_wr = alpha * wr;

        for c in 0..=r {
            let hc = ws.h_col[c];
            let wc = ws.w_col[c];
            let upd = inv_d * (g_hr * hc - t_hr * wc - t_wr * hc + a_wr * wc);
            let val = ws.kkt_inv[r * m + c] - upd;
            ws.kkt_inv[r * m + c] = val;
            ws.kkt_inv[c * m + r] = val;
        }
    }

    // Update quadratic model directly from column `replace_idx` of H_new scaled by `delta_f`!
    ws.delta_h.fill(0.0);
    let inv_scale2 = inv_scale * inv_scale;

    for i in 0..npt {
        let lam = delta_f * ws.kkt_inv[i * m + replace_idx];

        if !lam.is_finite() {
            return rebuild_kkt_and_model(ws, k_best_new, rho);
        }

        let off = i * n;

        for r in 0..n {
            let sr = (ws.points[off + r] - ws.x_base_ref[r]) * inv_scale;
            let coeff = lam * sr * inv_scale2;

            for c in 0..=r {
                let sc = (ws.points[off + c] - ws.x_base_ref[c]) * inv_scale;
                ws.delta_h[r * n + c] += coeff * sc;
            }
        }
    }

    for r in 0..n {
        for c in 0..r {
            ws.delta_h[c * n + r] = ws.delta_h[r * n + c];
        }
    }

    // Shift delta_g from x_base_ref to ws.x_center:
    //   delta_g_center = delta_g_base + delta_H * (x_center - x_base_ref).
    for r in 0..n {
        let dg_base = delta_f * ws.kkt_inv[(npt + 1 + r) * m + replace_idx] * inv_scale;

        if !dg_base.is_finite() {
            return rebuild_kkt_and_model(ws, k_best_new, rho);
        }

        let mut shift_r = 0.0_f64;

        for c in 0..n {
            shift_r += ws.delta_h[r * n + c] * (ws.x_center[c] - ws.x_base_ref[c]);
            ws.h_model[r * n + c] += ws.delta_h[r * n + c];
        }

        ws.g_model[r] += dg_base + shift_r;
    }

    ws.updates_since_refactor += 1;
    shift_model_center(ws, k_best_new);

    // Periodic interpolation-residual drift check every ~npt/2 updates.
    if ws.updates_since_refactor.is_multiple_of((npt / 2).max(4)) {
        let mut max_f = 1.0_f64;
        let mut max_err = 0.0_f64;

        for i in 0..npt {
            max_f = max_f.max(ws.f_vals[i].abs());
            let q_i = eval_quad_model(ws, k_best_new, &ws.points[i * n..(i + 1) * n]);
            max_err = max_err.max((q_i - ws.f_vals[i]).abs());
        }

        if !max_err.is_finite() || max_err > 1e-6 * max_f {
            return rebuild_kkt_and_model(ws, k_best_new, rho);
        }
    }

    true
}

/// Evaluate the basis vector `v(x_trial)` in scaled `x_base_ref` coordinates for Lagrange evaluation.
fn fill_basis_vec_from_trial(ws: &mut BobyqaWorkspace) {
    let n = ws.dim;
    let npt = ws.npt;
    let inv_scale = 1.0 / ws.kkt_scale;

    for i in 0..npt {
        let pi = &ws.points[i * n..(i + 1) * n];
        let mut dot = 0.0_f64;

        for d in 0..n {
            let si = (pi[d] - ws.x_base_ref[d]) * inv_scale;
            let sx = (ws.x_trial[d] - ws.x_base_ref[d]) * inv_scale;
            dot += si * sx;
        }

        ws.v_vec[i] = 0.5 * dot * dot;
    }

    ws.v_vec[npt] = 1.0;

    for d in 0..n {
        ws.v_vec[npt + 1 + d] = (ws.x_trial[d] - ws.x_base_ref[d]) * inv_scale;
    }
}

/// Powell's poise-weighted replacement index:
/// $\arg\max_{t \ne k_{\text{best}}} \max(1, \|y_t - x_{\text{opt}}\|^2 / \Delta^2)^2 \cdot |\ell_t(x_{\text{trial}})|$.
pub(super) fn select_poise_weighted_replacement(
    ws: &mut BobyqaWorkspace,
    k_best: usize,
    delta: f64,
) -> usize {
    let npt = ws.npt;
    let m = ws.kkt_dim;
    let inv_delta2 = 1.0 / (delta * delta).max(1e-30);

    if ws.kkt_valid {
        fill_basis_vec_from_trial(ws);

        for t in 0..npt {
            let row = &ws.kkt_inv[t * m..(t + 1) * m];
            let mut acc = 0.0_f64;

            for c in 0..m {
                acc += row[c] * ws.v_vec[c];
            }

            ws.l_vals[t] = acc;
        }
    } else {
        ws.l_vals.fill(1.0);
    }

    let mut worst_idx = if k_best == 0 { 1 } else { 0 };
    let mut best_score = -1.0_f64;

    for t in 0..npt {
        if t == k_best {
            continue;
        }

        let d2 = dist_sq_to_point(ws, t, &ws.x_opt);
        let weight = (d2 * inv_delta2).max(1.0);
        let l_abs = ws.l_vals[t].abs().max(1e-12);
        let score = weight * weight * l_abs;

        if score > best_score {
            best_score = score;
            worst_idx = t;
        }
    }

    worst_idx
}

/// Zero-allocation Powell `ALTMOV` geometry refresh: maximize $|\ell_{\text{target}}(x_{\text{opt}} + s)|$
/// over $\|s\|_2 \le \text{radius}, l \le x_{\text{opt}} + s \le u$ along the Lagrange gradient
/// (Cauchy ascent/descent), lines toward all interpolation points, and coordinate axes, writing
/// the best candidate into `ws.alt_best`.
pub(super) fn altmov_geometry_refresh(
    ws: &mut BobyqaWorkspace,
    k_best: usize,
    target_idx: usize,
    radius: f64,
    bounds: Option<&Bounds>,
) {
    let n = ws.dim;
    let npt = ws.npt;
    let m = ws.kkt_dim;
    let best_off = k_best * n;
    let inv_scale = 1.0 / ws.kkt_scale;

    let mut best_score = -1.0_f64;
    ws.alt_best
        .copy_from_slice(&ws.points[best_off..best_off + n]);

    // 1. Compute analytical gradient of l_{target} at x_opt in O(n * npt) (zero allocs!).
    if ws.kkt_valid {
        let inv_scale2 = inv_scale * inv_scale;

        for d in 0..n {
            ws.alt_grad[d] = ws.kkt_inv[target_idx * m + npt + 1 + d] * inv_scale;
        }

        for i in 0..npt {
            let lam = ws.kkt_inv[target_idx * m + i];
            let off = i * n;
            let mut dot = 0.0_f64;

            for d in 0..n {
                let si = (ws.points[off + d] - ws.x_base_ref[d]) * inv_scale;
                let so = (ws.points[best_off + d] - ws.x_base_ref[d]) * inv_scale;
                dot += si * so;
            }

            let coeff = lam * dot * inv_scale2;

            for d in 0..n {
                let si = (ws.points[off + d] - ws.x_base_ref[d]) * inv_scale;
                ws.alt_grad[d] += coeff * si;
            }
        }

        let g_norm = l2_norm(&ws.alt_grad);

        if g_norm > 1e-18 {
            for sign in [1.0_f64, -1.0_f64] {
                let scale = sign * radius / g_norm;

                for d in 0..n {
                    let raw = ws.points[best_off + d] + scale * ws.alt_grad[d];
                    ws.alt_cand[d] = match bounds {
                        Some(b) => raw.clamp(b.lower()[d], b.upper()[d]),
                        None => raw,
                    };
                }

                let score = score_alt_candidate(ws, target_idx);

                if score > best_score {
                    best_score = score;
                    ws.alt_best.copy_from_slice(&ws.alt_cand);
                }
            }
        }
    }

    // 2. Powell ALTMOV rays along lines connecting x_opt to every other interpolation point y_j.
    for j in 0..npt {
        if j == k_best {
            continue;
        }

        let j_off = j * n;
        let mut norm_sq = 0.0_f64;

        for d in 0..n {
            let diff = ws.points[j_off + d] - ws.points[best_off + d];
            norm_sq += diff * diff;
        }

        if norm_sq <= 1e-24 {
            continue;
        }

        let inv_n = radius / norm_sq.sqrt();

        for sign in [1.0_f64, -1.0_f64] {
            let step_s = sign * inv_n;

            for d in 0..n {
                let diff = ws.points[j_off + d] - ws.points[best_off + d];
                let raw = ws.points[best_off + d] + step_s * diff;
                ws.alt_cand[d] = match bounds {
                    Some(b) => raw.clamp(b.lower()[d], b.upper()[d]),
                    None => raw,
                };
            }

            let score = score_alt_candidate(ws, target_idx);

            if score > best_score {
                best_score = score;
                ws.alt_best.copy_from_slice(&ws.alt_cand);
            }
        }
    }

    // 3. Coordinate axis coverage (+/- radius * e_d) to guarantee full-rank fallback.
    for axis in 0..n {
        for sign in [1.0_f64, -1.0_f64] {
            ws.alt_cand
                .copy_from_slice(&ws.points[best_off..best_off + n]);
            let raw = ws.alt_cand[axis] + sign * radius;
            ws.alt_cand[axis] = match bounds {
                Some(b) => raw.clamp(b.lower()[axis], b.upper()[axis]),
                None => raw,
            };

            let score = score_alt_candidate(ws, target_idx);

            if score > best_score {
                best_score = score;
                ws.alt_best.copy_from_slice(&ws.alt_cand);
            }
        }
    }
}

fn score_alt_candidate(ws: &mut BobyqaWorkspace, target_idx: usize) -> f64 {
    let mut min_d2 = f64::INFINITY;

    for i in 0..ws.npt {
        if i == target_idx {
            continue;
        }

        let d2 = dist_sq_to_point(ws, i, &ws.alt_cand);

        if d2 < min_d2 {
            min_d2 = d2;
        }
    }

    if min_d2 <= 1e-20 {
        return -1.0;
    }

    if ws.kkt_valid {
        let cand_copy_eval = {
            let n = ws.dim;
            let npt = ws.npt;
            let inv_scale = 1.0 / ws.kkt_scale;

            for i in 0..npt {
                let pi = &ws.points[i * n..(i + 1) * n];
                let mut dot = 0.0_f64;

                for d in 0..n {
                    let si = (pi[d] - ws.x_base_ref[d]) * inv_scale;
                    let sx = (ws.alt_cand[d] - ws.x_base_ref[d]) * inv_scale;
                    dot += si * sx;
                }

                ws.v_vec[i] = 0.5 * dot * dot;
            }

            ws.v_vec[npt] = 1.0;

            for d in 0..n {
                ws.v_vec[npt + 1 + d] = (ws.alt_cand[d] - ws.x_base_ref[d]) * inv_scale;
            }

            let m = ws.kkt_dim;
            let row = &ws.kkt_inv[target_idx * m..(target_idx + 1) * m];
            let mut acc = 0.0_f64;

            for c in 0..m {
                acc += row[c] * ws.v_vec[c];
            }

            acc.abs()
        };

        cand_copy_eval + 1e-6 * min_d2.sqrt()
    } else {
        min_d2
    }
}
