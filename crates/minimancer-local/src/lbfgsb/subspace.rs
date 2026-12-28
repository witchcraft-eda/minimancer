//! Compact $m \times m$ SPD Schur-complement representation, Generalized Cauchy
//! Point (Algorithm CP), Byrd–Lu–Nocedal–Zhu direct primal Woodbury subspace
//! minimization, and active-set face-restarting projected CG.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::Bounds;

use super::{
    LbfgsBWorkspace, dot_slice, max_feasible_step, max_feasible_step_with_idx, sort_indices_by_key,
    two_loop_direction,
};

/// $K = \theta S^\top S + L D^{-1} L^\top = R R^\top$ of
/// $M^{-1} = \begin{bmatrix} -D & L^\top \\ L & \theta S^\top S \end{bmatrix}$
/// in $O(m^3 / 3)$ flops with zero heap allocations!
pub(super) fn factor_schur_compact_m(cur_m: usize, theta: f64, ws: &mut LbfgsBWorkspace) -> bool {
    let cap = ws.memory;

    // Verify all diagonal curvature entries D_i = s_i^T y_i are strictly positive.
    for i in 0..cur_m {
        let d_i = ws.sy_mat[i * cap + i];

        if !d_i.is_finite() || d_i <= 1e-30 {
            return false;
        }
    }

    // Form lower triangle of K = theta * S^T S + L * D^{-1} * L^T and factor R R^T = K in place.
    for i in 0..cur_m {
        for j in 0..=i {
            let mut sum = theta * ws.ss_mat[i * cap + j];

            // L is strictly lower triangular: L[i, p] nonzero for p < i, L[j, p] nonzero for p < j.
            for p in 0..j {
                let d_inv = ws.rho_hist[p];
                sum += ws.sy_mat[i * cap + p] * ws.sy_mat[j * cap + p] * d_inv;
            }

            // Cholesky elimination against previous columns q < j.
            for q in 0..j {
                sum -= ws.schur_l[i * cap + q] * ws.schur_l[j * cap + q];
            }

            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return false;
                }

                let diag = sum.sqrt();
                ws.schur_l[i * cap + i] = diag;
                ws.schur_inv_diag[i] = 1.0 / diag;
            } else {
                ws.schur_l[i * cap + j] = sum * ws.schur_inv_diag[j];
            }
        }
    }

    true
}

#[derive(Clone, Copy)]
struct CompactMView<'a> {
    cur_m: usize,
    cap: usize,
    sy_mat: &'a [f64],
    rho_hist: &'a [f64],
    schur_l: &'a [f64],
    schur_inv_diag: &'a [f64],
}

/// Apply `out = M * v` by solving $M^{-1} u = v$ via the factored `m x m` SPD
/// Schur complement $R R^\top$ in strictly $O(m^2)$ flops (zero heap allocations).
#[inline]
fn apply_compact_m(m: CompactMView<'_>, schur_rhs: &mut [f64], v: &[f64], out: &mut [f64]) {
    let CompactMView {
        cur_m,
        cap,
        sy_mat,
        rho_hist,
        schur_l,
        schur_inv_diag,
    } = m;

    // 1. r_2 = v_2 + L * D^{-1} * v_1
    for i in 0..cur_m {
        let mut rhs = v[cur_m + i];

        for j in 0..i {
            rhs += sy_mat[i * cap + j] * (v[j] * rho_hist[j]);
        }

        schur_rhs[i] = rhs;
    }

    // 2. Forward solve R * y = r_2
    for i in 0..cur_m {
        let mut sum = schur_rhs[i];

        for j in 0..i {
            sum -= schur_l[i * cap + j] * schur_rhs[j];
        }

        schur_rhs[i] = sum * schur_inv_diag[i];
    }

    // 3. Backward solve R^T * u_2 = y
    for i in (0..cur_m).rev() {
        let mut sum = schur_rhs[i];

        for j in (i + 1)..cur_m {
            sum -= schur_l[j * cap + i] * out[cur_m + j];
        }

        out[cur_m + i] = sum * schur_inv_diag[i];
    }

    // 4. u_1 = D^{-1} * (L^T * u_2 - v_1)
    for j in 0..cur_m {
        let mut sum = -v[j];

        for i in (j + 1)..cur_m {
            sum += sy_mat[i * cap + j] * out[cur_m + i];
        }

        out[j] = sum * rho_hist[j];
    }
}

/// Compute `ws.cg_ap = B_k * ws.cg_p = theta * p - W * (M * (W^T * p))` with zero allocations.
fn apply_compact_hessian(
    n: usize,
    cur_m: usize,
    compact_ok: bool,
    theta: f64,
    ws: &mut LbfgsBWorkspace,
) {
    for i in 0..n {
        ws.cg_ap[i] = theta * ws.cg_p[i];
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

    apply_compact_m(
        CompactMView {
            cur_m,
            cap: ws.memory,
            sy_mat: &ws.sy_mat,
            rho_hist: &ws.rho_hist,
            schur_l: &ws.schur_l,
            schur_inv_diag: &ws.schur_inv_diag,
        },
        &mut ws.schur_rhs,
        &ws.w_tmp,
        &mut ws.m_tmp,
    );

    for j in 0..cur_m {
        let off = j * n;
        let my = ws.m_tmp[j];
        let ms = theta * ws.m_tmp[cur_m + j];

        for i in 0..n {
            ws.cg_ap[i] -= ws.y_hist[off + i] * my + ws.s_hist[off + i] * ms;
        }
    }
}

/// Byrd–Lu–Nocedal–Zhu Algorithm CP: exact Generalized Cauchy Point along the
/// piecewise-linear projected gradient path $x(t) = P_{[l, u]}(x - t g)$.
pub(super) fn compute_generalized_cauchy_point(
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

    // Shell sort breakpoint indices by ascending t_break (zero allocations).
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
        apply_compact_m(
            CompactMView {
                cur_m,
                cap: ws.memory,
                sy_mat: &ws.sy_mat,
                rho_hist: &ws.rho_hist,
                schur_l: &ws.schur_l,
                schur_inv_diag: &ws.schur_inv_diag,
            },
            &mut ws.schur_rhs,
            &ws.p_vec,
            &mut ws.m_tmp,
        );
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

                apply_compact_m(
                    CompactMView {
                        cur_m,
                        cap: ws.memory,
                        sy_mat: &ws.sy_mat,
                        rho_hist: &ws.rho_hist,
                        schur_l: &ws.schur_l,
                        schur_inv_diag: &ws.schur_inv_diag,
                    },
                    &mut ws.schur_rhs,
                    &ws.w_tmp,
                    &mut ws.m_tmp,
                );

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
/// the Generalized Cauchy Point using Byrd–Lu–Nocedal–Zhu **direct primal
/// Woodbury** subspace minimization, falling back seamlessly to **active-set
/// face-restarting projected CG** when additional box bounds become active.
pub(super) fn subspace_minimize_woodbury_and_cg(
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

    apply_compact_hessian(n, cur_m, compact_ok, theta, ws);

    let mut r_norm_sq = 0.0_f64;

    for i in 0..n {
        if ws.free_mask[i] {
            let ri = ws.g[i] + ws.cg_ap[i];
            ws.cg_r[i] = ri;
            r_norm_sq += ri * ri;
        } else {
            ws.cg_r[i] = 0.0;
        }
    }

    let r0_norm = r_norm_sq.sqrt();

    if r0_norm <= 1e-14 {
        return;
    }

    // 1. Byrd–Lu–Nocedal–Zhu direct primal Woodbury solve on free subspace F:
    //    B_FF^{-1} = theta^{-1} I + theta^{-2} W_F (M^{-1} - theta^{-1} W_F^T W_F)^{-1} W_F^T.
    if compact_ok && cur_m > 0 && try_direct_woodbury_step(n, cur_m, theta, ws) {
        let mut r_dot_d = 0.0_f64;

        for i in 0..n {
            if ws.free_mask[i] {
                r_dot_d += ws.cg_r[i] * ws.cg_p[i];
            }
        }

        if r_dot_d.is_finite() && r_dot_d < 0.0 {
            let (alpha_bound, hit_var) = max_feasible_step_with_idx(&ws.cg_x, &ws.cg_p, bounds);

            if alpha_bound >= 1.0 {
                // Exact unconstrained minimizer on face F is strictly feasible!
                let mut dir_dot = 0.0_f64;

                for i in 0..n {
                    if ws.free_mask[i] {
                        ws.cg_x[i] = (ws.cg_x[i] + ws.cg_p[i]).clamp(lo[i], hi[i]);
                    }

                    dir_dot += ws.g[i] * (ws.cg_x[i] - ws.x[i]);
                }

                if dir_dot.is_finite() && dir_dot < 0.0 {
                    return;
                }

                ws.cg_x[..n].copy_from_slice(&ws.xc[..n]);
            } else if alpha_bound > 0.0 && alpha_bound.is_finite() {
                // Advance to the newly binding face and continue with active-set CG on remaining free vars!
                for i in 0..n {
                    if ws.free_mask[i] {
                        ws.cg_x[i] = (ws.cg_x[i] + alpha_bound * ws.cg_p[i]).clamp(lo[i], hi[i]);
                    }
                }

                if let Some(hv) = hit_var {
                    ws.free_mask[hv] = false;
                    n_free = n_free.saturating_sub(1);
                }

                // Refresh free residual r = g + B_k (cg_x - x).
                for i in 0..n {
                    ws.cg_p[i] = ws.cg_x[i] - ws.x[i];
                }

                apply_compact_hessian(n, cur_m, compact_ok, theta, ws);

                r_norm_sq = 0.0;

                for i in 0..n {
                    if ws.free_mask[i] {
                        let ri = ws.g[i] + ws.cg_ap[i];
                        ws.cg_r[i] = ri;
                        r_norm_sq += ri * ri;
                    } else {
                        ws.cg_r[i] = 0.0;
                    }
                }
            }
        }
    }

    // 2. Active-set face-restarting projected CG over remaining free variables.
    if n_free == 0 || r_norm_sq <= 1e-28 {
        return;
    }

    for i in 0..n {
        ws.cg_p[i] = if ws.free_mask[i] { -ws.cg_r[i] } else { 0.0 };
    }

    let tol_cg = (0.1 * r0_norm).min(r0_norm * r0_norm.sqrt()).max(1e-12);
    let max_cg = (2 * n_free).min(60);

    for _ in 0..max_cg {
        if n_free == 0 || r_norm_sq.sqrt() <= tol_cg {
            break;
        }

        apply_compact_hessian(n, cur_m, compact_ok, theta, ws);

        let mut p_ap = 0.0_f64;

        for i in 0..n {
            if ws.free_mask[i] {
                p_ap += ws.cg_p[i] * ws.cg_ap[i];
            } else {
                ws.cg_ap[i] = 0.0;
            }
        }

        let (alpha_bound, hit_var) = max_feasible_step_with_idx(&ws.cg_x, &ws.cg_p, bounds);

        if p_ap <= 1e-30 {
            if alpha_bound.is_finite() && alpha_bound > 0.0 {
                for i in 0..n {
                    if ws.free_mask[i] {
                        ws.cg_x[i] = (ws.cg_x[i] + alpha_bound * ws.cg_p[i]).clamp(lo[i], hi[i]);
                    }
                }

                if let Some(hv) = hit_var {
                    ws.free_mask[hv] = false;
                    n_free = n_free.saturating_sub(1);
                    r_norm_sq =
                        refresh_free_residual_and_restart_cg(n, cur_m, compact_ok, theta, ws);
                    continue;
                }
            }

            break;
        }

        let alpha_cg = r_norm_sq / p_ap;

        if alpha_cg >= alpha_bound {
            if alpha_bound.is_finite() && alpha_bound > 0.0 {
                for i in 0..n {
                    if ws.free_mask[i] {
                        ws.cg_x[i] = (ws.cg_x[i] + alpha_bound * ws.cg_p[i]).clamp(lo[i], hi[i]);
                    }
                }

                if let Some(hv) = hit_var {
                    ws.free_mask[hv] = false;
                    n_free = n_free.saturating_sub(1);
                    r_norm_sq =
                        refresh_free_residual_and_restart_cg(n, cur_m, compact_ok, theta, ws);
                    continue;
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
            } else {
                ws.cg_p[i] = 0.0;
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

/// Recompute free-face residual `r = g + B (cg_x - x)` and restart CG direction `p = -r`.
fn refresh_free_residual_and_restart_cg(
    n: usize,
    cur_m: usize,
    compact_ok: bool,
    theta: f64,
    ws: &mut LbfgsBWorkspace,
) -> f64 {
    for i in 0..n {
        ws.cg_p[i] = ws.cg_x[i] - ws.x[i];
    }

    apply_compact_hessian(n, cur_m, compact_ok, theta, ws);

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

    r_norm_sq
}

/// Solve the direct primal Woodbury system `N_c z = W_F^T r_F` where
/// `N_c = M^{-1} - theta^{-1} W_F^T W_F` (`2m x 2m`), writing
/// `ws.cg_p_F = -theta^{-1} r_F - theta^{-2} W_F z` with zero heap allocations.
fn try_direct_woodbury_step(n: usize, cur_m: usize, theta: f64, ws: &mut LbfgsBWorkspace) -> bool {
    let k = 2 * cur_m;
    let cap = ws.memory;
    let inv_theta = 1.0 / theta;

    // 1. Build N_c = M^{-1} - theta^{-1} W_F^T W_F (k x k) and rhs = W_F^T r_F.
    for r in 0..k {
        ws.woodbury_rhs[r] = 0.0;

        for c in 0..k {
            ws.woodbury_mat[r * k + c] = 0.0;
        }
    }

    // Stamp M^{-1} = [[-D, L^T], [L, theta * S^T S]].
    for i in 0..cur_m {
        ws.woodbury_mat[i * k + i] = -ws.sy_mat[i * cap + i];

        for j in 0..cur_m {
            if i > j {
                let lij = ws.sy_mat[i * cap + j];
                ws.woodbury_mat[(cur_m + i) * k + j] = lij;
                ws.woodbury_mat[j * k + (cur_m + i)] = lij;
            }

            ws.woodbury_mat[(cur_m + i) * k + (cur_m + j)] = theta * ws.ss_mat[i * cap + j];
        }
    }

    // Subtract theta^{-1} W_F^T W_F and accumulate W_F^T r_F over free indices.
    // W_F = [Y_F, theta * S_F], so:
    //   (1/theta) Y_F^T Y_F  in top-left,
    //   Y_F^T S_F            in top-right / bottom-left,
    //   theta * S_F^T S_F    in bottom-right.
    for p in 0..cur_m {
        let off_p = p * n;
        let mut yr = 0.0_f64;
        let mut sr = 0.0_f64;

        for i in 0..n {
            if ws.free_mask[i] {
                let ri = ws.cg_r[i];
                yr += ws.y_hist[off_p + i] * ri;
                sr += ws.s_hist[off_p + i] * ri;
            }
        }

        ws.woodbury_rhs[p] = yr;
        ws.woodbury_rhs[cur_m + p] = theta * sr;

        for q in 0..=p {
            let off_q = q * n;
            let mut yy = 0.0_f64;
            let mut ys = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut ss = 0.0_f64;

            for i in 0..n {
                if ws.free_mask[i] {
                    let yp = ws.y_hist[off_p + i];
                    let sp = ws.s_hist[off_p + i];
                    let yq = ws.y_hist[off_q + i];
                    let sq = ws.s_hist[off_q + i];
                    yy += yp * yq;
                    ys += yp * sq;
                    sy += sp * yq;
                    ss += sp * sq;
                }
            }

            ws.woodbury_mat[p * k + q] -= inv_theta * yy;
            ws.woodbury_mat[(cur_m + p) * k + (cur_m + q)] -= theta * ss;
            ws.woodbury_mat[p * k + (cur_m + q)] -= ys;
            ws.woodbury_mat[(cur_m + q) * k + p] -= ys;

            if p != q {
                ws.woodbury_mat[q * k + p] -= inv_theta * yy;
                ws.woodbury_mat[(cur_m + q) * k + (cur_m + p)] -= theta * ss;
                ws.woodbury_mat[q * k + (cur_m + p)] -= sy;
                ws.woodbury_mat[(cur_m + p) * k + q] -= sy;
            }
        }
    }

    // 2. Partial-pivoted Gaussian elimination on k x k system N_c z = rhs (k <= 20).
    for col in 0..k {
        let mut piv_row = col;
        let mut piv_abs = ws.woodbury_mat[col * k + col].abs();

        for r in (col + 1)..k {
            let v = ws.woodbury_mat[r * k + col].abs();

            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }

        if !piv_abs.is_finite() || piv_abs < 1e-14 {
            return false;
        }

        if piv_row != col {
            for c in col..k {
                ws.woodbury_mat.swap(col * k + c, piv_row * k + c);
            }

            ws.woodbury_rhs.swap(col, piv_row);
        }

        let inv_piv = 1.0 / ws.woodbury_mat[col * k + col];

        for r in (col + 1)..k {
            let factor = ws.woodbury_mat[r * k + col] * inv_piv;

            if factor != 0.0 {
                for c in (col + 1)..k {
                    ws.woodbury_mat[r * k + c] -= factor * ws.woodbury_mat[col * k + c];
                }

                ws.woodbury_rhs[r] -= factor * ws.woodbury_rhs[col];
            }
        }
    }

    // Back-substitution into ws.woodbury_rhs.
    for r in (0..k).rev() {
        let mut sum = ws.woodbury_rhs[r];

        for c in (r + 1)..k {
            sum -= ws.woodbury_mat[r * k + c] * ws.woodbury_rhs[c];
        }

        let val = sum / ws.woodbury_mat[r * k + r];

        if !val.is_finite() {
            return false;
        }

        ws.woodbury_rhs[r] = val;
    }

    // 3. Assemble delta_F = -theta^{-1} r_F - theta^{-2} W_F z into ws.cg_p.
    let inv_theta2 = inv_theta * inv_theta;

    for i in 0..n {
        ws.cg_p[i] = if ws.free_mask[i] {
            -inv_theta * ws.cg_r[i]
        } else {
            0.0
        };
    }

    for j in 0..cur_m {
        let off = j * n;
        let zy = inv_theta2 * ws.woodbury_rhs[j];
        let zs = inv_theta * ws.woodbury_rhs[cur_m + j];

        for i in 0..n {
            if ws.free_mask[i] {
                ws.cg_p[i] -= ws.y_hist[off + i] * zy + ws.s_hist[off + i] * zs;
            }
        }
    }

    true
}
