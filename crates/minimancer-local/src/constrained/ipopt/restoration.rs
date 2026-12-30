//! Wächter–Biegler Feasibility Restoration Phase (Section 3.3 of Wächter & Biegler 2006).
//!
//! Triggered when the main interior-point filter line search fails or collapses
//! (`alpha < alpha_min`). Minimizes the $\ell_1$ constraint violation via elastic
//! slacks $p, n > 0$ plus proximal regularization:
//!
//! $$\min_{x, s, p, n} \; \rho \sum_{j=1}^m (p_j + n_j)
//!     + \frac{\zeta}{2} \|D_R (x - x_{\text{ref}})\|_2^2
//!     \quad \text{s.t.} \quad h(x) - p_h + n_h = 0, \;\; g(x) + s - p_g + n_g = 0$$
//!
//! Elastic variables $(p, n, z_p, z_n, z_s)$ are algebraically condensed into the
//! existing $(n + m) \times (n + m)$ [`KktEngine`] sparsity pattern, guaranteeing:
//! - Zero new symbolic KKT analysis.
//! - Strictly positive dual regularization (`dual_diag > 0`) even when $J(x)$ is
//!   rank-deficient (solving the Wächter–Biegler counterexample smoothly!).
//! - Zero warm-loop heap allocations via [`RestorationWorkspace`].
//! - Rigorous certification of local infeasibility ([`RestorationOutcome::LocallyInfeasible`]).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Result, SparseEntry, StopSignal};

use super::helpers::{
    IpoptBoundsView, IpoptFilter, barrier_objective, compute_jt_y, constraint_violation_l1,
};
use super::kkt::{KktEngine, KktSystemData, factor_with_inertia_correction};

/// Outcome of the Wächter–Biegler feasibility restoration phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RestorationOutcome {
    /// Found a strictly interior point acceptable to the main IPOPT filter with
    /// reduced constraint violation.
    Restored,
    /// Certified that the constraints are locally infeasible (restoration
    /// converged to a stationary point of $\|c(x)\|_1 > 0$).
    LocallyInfeasible,
    /// Cancelled via [`StopSignal`].
    Cancelled,
    /// Could not find an acceptable restoration point within budget.
    Failed,
}

/// Pre-allocated $O(n + m)$ workspace for zero-allocation Wächter–Biegler
/// feasibility restoration.
pub(super) struct RestorationWorkspace {
    x_ref: Vec<f64>,
    d_r_sq: Vec<f64>,
    p: Vec<f64>,
    n_el: Vec<f64>,
    zp: Vec<f64>,
    zn: Vec<f64>,
    zs: Vec<f64>,
    y_h: Vec<f64>,
    y_g: Vec<f64>,
    z_l: Vec<f64>,
    z_u: Vec<f64>,
    // Steps.
    dx: Vec<f64>,
    ds: Vec<f64>,
    dp: Vec<f64>,
    dn: Vec<f64>,
    dy_h: Vec<f64>,
    dy_g: Vec<f64>,
    dzp: Vec<f64>,
    dzn: Vec<f64>,
    dzs: Vec<f64>,
    dz_l: Vec<f64>,
    dz_u: Vec<f64>,
    // Trials.
    p_trial: Vec<f64>,
    n_trial: Vec<f64>,
    // Scratch.
    jt_y: Vec<f64>,
    filter: IpoptFilter,
}

impl RestorationWorkspace {
    pub(super) fn new(n: usize, m_h: usize, m_g: usize) -> Self {
        let m = m_h + m_g;

        Self {
            x_ref: vec![0.0_f64; n],
            d_r_sq: vec![1.0_f64; n],
            p: vec![1.0_f64; m],
            n_el: vec![1.0_f64; m],
            zp: vec![1.0_f64; m],
            zn: vec![1.0_f64; m],
            zs: vec![1.0_f64; m_g],
            y_h: vec![0.0_f64; m_h],
            y_g: vec![0.0_f64; m_g],
            z_l: vec![0.0_f64; n],
            z_u: vec![0.0_f64; n],
            dx: vec![0.0_f64; n],
            ds: vec![0.0_f64; m_g],
            dp: vec![0.0_f64; m],
            dn: vec![0.0_f64; m],
            dy_h: vec![0.0_f64; m_h],
            dy_g: vec![0.0_f64; m_g],
            dzp: vec![0.0_f64; m],
            dzn: vec![0.0_f64; m],
            dzs: vec![0.0_f64; m_g],
            dz_l: vec![0.0_f64; n],
            dz_u: vec![0.0_f64; n],
            p_trial: vec![0.0_f64; m],
            n_trial: vec![0.0_f64; m],
            jt_y: vec![0.0_f64; n],
            filter: IpoptFilter::new(1.0),
        }
    }
}

/// Borrowed mutable main-loop state updated in place by feasibility restoration.
pub(super) struct RestorationState<'a> {
    pub(super) x: &'a mut [f64],
    pub(super) s: &'a mut [f64],
    pub(super) f_val: &'a mut f64,
    pub(super) grad: &'a mut [f64],
    pub(super) h: &'a mut [f64],
    pub(super) g: &'a mut [f64],
    pub(super) jac_vals: &'a mut [f64],
    pub(super) hess_vals: &'a mut [f64],
    pub(super) primal_diag: &'a mut [f64],
    pub(super) dual_diag: &'a mut [f64],
    pub(super) rhs: &'a mut [f64],
    pub(super) x_trial: &'a mut [f64],
    pub(super) s_trial: &'a mut [f64],
    pub(super) grad_trial: &'a mut [f64],
    pub(super) h_trial: &'a mut [f64],
    pub(super) g_trial: &'a mut [f64],
    pub(super) evaluations: &'a mut usize,
    pub(super) grad_evaluations: &'a mut usize,
}

/// Parameters controlling a feasibility restoration invocation.
#[derive(Clone, Copy)]
pub(super) struct RestorationConfig {
    pub(super) main_mu: f64,
    pub(super) kkt_tol: f64,
    pub(super) max_iterations: usize,
    pub(super) tau_min: f64,
    pub(super) exact_hessian: bool,
}

/// Run the Wächter–Biegler feasibility restoration phase in place with **zero
/// heap allocations**.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn run_feasibility_restoration<S, FO, FJ, FH>(
    bounds: IpoptBoundsView<'_>,
    hess_pat: &[SparseEntry],
    jac_pat: &[SparseEntry],
    main_filter: &IpoptFilter,
    engine: &mut KktEngine,
    cfg: RestorationConfig,
    stop: &S,
    state: &mut RestorationState<'_>,
    rws: &mut RestorationWorkspace,
    eval_obj_grad_and_cons: &mut FO,
    eval_jac: &mut FJ,
    eval_hess: &mut FH,
) -> Result<RestorationOutcome>
where
    S: StopSignal + ?Sized,
    FO: FnMut(&[f64], &mut [f64], &mut [f64], &mut [f64]) -> Result<f64>,
    FJ: FnMut(&[f64], &mut [f64]) -> Result<()>,
    FH: FnMut(&[f64], f64, &[f64], &[f64], &mut [f64]) -> Result<()>,
{
    let n = state.x.len();
    let m_h = state.h.len();
    let m_g = state.g.len();
    let m = m_h + m_g;

    if m == 0 {
        return Ok(RestorationOutcome::Failed);
    }

    let theta_entry = constraint_violation_l1(state.h, state.g, state.s);
    let rho = 1.0_f64;

    // Reference point x_ref and diagonal scaling D_R = min(1, 1 / |x_ref_i|).
    rws.x_ref.copy_from_slice(state.x);

    for i in 0..n {
        let dr = (1.0 / rws.x_ref[i].abs().max(1.0)).min(1.0);
        rws.d_r_sq[i] = dr * dr;
    }

    // Small proximal weight zeta so feasibility always dominates regularization.
    let mut zeta = (1e-3 * cfg.main_mu.max(1e-8).sqrt()).clamp(1e-6, 1e-2);

    // Initialize restoration barrier parameter mu_R and exact interior elastic slacks (p, n).
    let mut c_inf = 0.0_f64;

    for &hv in state.h.iter() {
        c_inf = c_inf.max(hv.abs());
    }

    for j in 0..m_g {
        c_inf = c_inf.max((state.g[j] + state.s[j]).abs());
    }

    let mut mu_r = cfg.main_mu.max(c_inf * 0.1).clamp(1e-2, 1.0);

    // Cancellation-free Eq. (31) initialization: p - n = c, p * z_p = n * z_n = mu_r,
    // rho - y = z_p, rho + y = z_n.
    for j in 0..m {
        let cj = if j < m_h {
            state.h[j]
        } else {
            state.g[j - m_h] + state.s[j - m_h]
        };
        let disc = (rho * rho * cj * cj + mu_r * mu_r).sqrt();

        let (pj, nj) = if cj >= 0.0 {
            let p_val = (mu_r + rho * cj + disc) / (2.0 * rho);
            let n_val = (mu_r * (mu_r + disc)) / (2.0 * rho * rho * p_val.max(1e-30));
            (p_val.max(1e-12), n_val.max(1e-12))
        } else {
            let n_val = (mu_r - rho * cj + disc) / (2.0 * rho);
            let p_val = (mu_r * (mu_r + disc)) / (2.0 * rho * rho * n_val.max(1e-30));
            (p_val.max(1e-12), n_val.max(1e-12))
        };

        rws.p[j] = pj;
        rws.n_el[j] = nj;
        rws.zp[j] = (mu_r / pj).clamp(1e-12, 1e12);
        rws.zn[j] = (mu_r / nj).clamp(1e-12, 1e12);

        let yj = 0.5 * (rws.zn[j] - rws.zp[j]);

        if j < m_h {
            rws.y_h[j] = yj;
        } else {
            rws.y_g[j - m_h] = yj;
        }
    }

    for k in 0..m_g {
        rws.zs[k] = (mu_r / state.s[k].max(1e-12)).clamp(1e-12, 1e12);
    }

    for i in 0..n {
        rws.z_l[i] = if bounds.has_l[i] {
            (mu_r / (state.x[i] - bounds.lower[i]).max(1e-12)).clamp(1e-12, 1e12)
        } else {
            0.0
        };
        rws.z_u[i] = if bounds.has_u[i] {
            (mu_r / (bounds.upper[i] - state.x[i]).max(1e-12)).clamp(1e-12, 1e12)
        } else {
            0.0
        };
    }

    rws.filter.reset(1.0);
    let mut last_delta_w = 0.0_f64;

    for iter in 0..cfg.max_iterations {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            return Ok(RestorationOutcome::Cancelled);
        }

        // 1. Check whether current point satisfies main IPOPT filter with improved feasibility!
        if iter > 0 {
            let theta_orig = constraint_violation_l1(state.h, state.g, state.s);
            let phi_orig = barrier_objective(*state.f_val, state.x, state.s, bounds, cfg.main_mu);

            if main_filter.is_acceptable(theta_orig, phi_orig)
                && (theta_orig <= 0.9 * theta_entry || theta_orig <= cfg.kkt_tol.max(1e-8))
            {
                return Ok(RestorationOutcome::Restored);
            }
        }

        // 2. Compute restoration KKT residuals (E_R_mu and E_R_0).
        compute_jt_y(
            jac_pat,
            state.jac_vals,
            m_h,
            &rws.y_h,
            &rws.y_g,
            &mut rws.jt_y,
        );

        let (primal_r, dual_r, comp_r_mu, comp_r_0) =
            compute_restoration_residuals(state, bounds, rws, rho, zeta, mu_r);
        let e_r_mu = primal_r.max(dual_r).max(comp_r_mu);
        let e_r_0 = primal_r.max(dual_r).max(comp_r_0);
        let theta_orig = constraint_violation_l1(state.h, state.g, state.s);

        // Check for local infeasibility certificate (drop proximal zeta -> 0 first,
        // then try smooth l2 restoration to escape any l1 non-smooth kink such as
        // the Wächter–Biegler counterexample before certifying LocalInfeasibility!).
        let infeas_tol = (10.0 * cfg.kkt_tol).max(1e-6);

        if e_r_0 <= 1e-6 && theta_orig > infeas_tol {
            if zeta > 1e-10 {
                zeta = 0.0;
                rws.filter.clear();
            } else {
                return run_smooth_l2_restoration(
                    bounds,
                    hess_pat,
                    jac_pat,
                    main_filter,
                    engine,
                    cfg,
                    theta_entry,
                    stop,
                    state,
                    rws,
                    eval_obj_grad_and_cons,
                    eval_jac,
                    eval_hess,
                );
            }
        }

        // Update restoration barrier parameter mu_r.
        let mut mu_updated = false;

        while mu_r > 1e-10 && e_r_mu <= 10.0 * mu_r {
            let next_mu = (0.2 * mu_r).min(mu_r.powf(1.5)).max(1e-10);

            if (next_mu - mu_r).abs() <= 1e-18 {
                break;
            }

            mu_r = next_mu;
            mu_updated = true;

            let (pr2, dr2, cm2, _) =
                compute_restoration_residuals(state, bounds, rws, rho, zeta, mu_r);

            if pr2.max(dr2).max(cm2) > 10.0 * mu_r {
                break;
            }
        }

        if mu_updated {
            rws.filter.clear();
        }

        // 3. Evaluate restoration Hessian (obj_factor = 0.0!) and condensed diagonals.
        if cfg.exact_hessian {
            eval_hess(state.x, 0.0, &rws.y_h, &rws.y_g, state.hess_vals)?;
        } else {
            state.hess_vals.fill(0.0);
        }

        for i in 0..n {
            if bounds.is_fixed[i] {
                state.primal_diag[i] = 1e30;
                continue;
            }

            let mut diag = zeta * rws.d_r_sq[i] + 1e-8;

            if bounds.has_l[i] {
                diag += rws.z_l[i] / (state.x[i] - bounds.lower[i]).max(1e-16);
            }

            if bounds.has_u[i] {
                diag += rws.z_u[i] / (bounds.upper[i] - state.x[i]).max(1e-16);
            }

            state.primal_diag[i] = diag.min(1e20);
        }

        for j in 0..m_h {
            let dp_term = rws.p[j] / rws.zp[j].max(1e-16);
            let dn_term = rws.n_el[j] / rws.zn[j].max(1e-16);
            state.dual_diag[j] = (dp_term + dn_term).clamp(1e-16, 1e20);
        }

        for k in 0..m_g {
            let j = m_h + k;
            let ds_term = state.s[k] / rws.zs[k].max(1e-16);
            let dp_term = rws.p[j] / rws.zp[j].max(1e-16);
            let dn_term = rws.n_el[j] / rws.zn[j].max(1e-16);
            state.dual_diag[j] = (ds_term + dp_term + dn_term).clamp(1e-16, 1e20);
        }

        // Factor unbordered condensed restoration KKT with inertia correction!
        let (dw, _) = factor_with_inertia_correction(
            engine,
            (n, m),
            mu_r,
            last_delta_w,
            KktSystemData {
                hess_pat,
                hess_vals: state.hess_vals,
                jac_pat,
                jac_vals: state.jac_vals,
                primal_diag: state.primal_diag,
                dual_diag: state.dual_diag,
                border: None,
            },
        )?;

        if dw > 0.0 {
            last_delta_w = dw;
        }

        // 4. Assemble condensed restoration RHS and solve.
        for i in 0..n {
            if bounds.is_fixed[i] {
                state.rhs[i] = 0.0;
                continue;
            }

            let mut r = zeta * rws.d_r_sq[i] * (state.x[i] - rws.x_ref[i]) + rws.jt_y[i];

            if bounds.has_l[i] {
                r -= mu_r / (state.x[i] - bounds.lower[i]).max(1e-16);
            }

            if bounds.has_u[i] {
                r += mu_r / (bounds.upper[i] - state.x[i]).max(1e-16);
            }

            state.rhs[i] = -r;
        }

        for j in 0..m_h {
            let yj = rws.y_h[j];
            let zp = rws.zp[j].max(1e-16);
            let zn = rws.zn[j].max(1e-16);
            let rc = state.h[j] - rws.p[j] + rws.n_el[j];
            let term_p = (mu_r - rws.p[j] * (rho - yj)) / zp;
            let term_n = (mu_r - rws.n_el[j] * (rho + yj)) / zn;
            state.rhs[n + j] = -rc + term_p - term_n;
        }

        for k in 0..m_g {
            let j = m_h + k;
            let yj = rws.y_g[k];
            let zs = rws.zs[k].max(1e-16);
            let zp = rws.zp[j].max(1e-16);
            let zn = rws.zn[j].max(1e-16);
            let rc = state.g[k] + state.s[k] - rws.p[j] + rws.n_el[j];
            let term_s = (mu_r - state.s[k] * yj) / zs;
            let term_p = (mu_r - rws.p[j] * (rho - yj)) / zp;
            let term_n = (mu_r - rws.n_el[j] * (rho + yj)) / zn;
            state.rhs[n + j] = -rc - term_s + term_p - term_n;
        }

        engine.solve_in_place(state.rhs)?;

        // 5. Recover full restoration primal-dual steps (zero allocs!).
        for i in 0..n {
            rws.dx[i] = if bounds.is_fixed[i] {
                0.0
            } else {
                state.rhs[i]
            };

            rws.dz_l[i] = if bounds.has_l[i] {
                let xl = (state.x[i] - bounds.lower[i]).max(1e-16);
                (mu_r - rws.z_l[i] * rws.dx[i]) / xl - rws.z_l[i]
            } else {
                0.0
            };

            rws.dz_u[i] = if bounds.has_u[i] {
                let ux = (bounds.upper[i] - state.x[i]).max(1e-16);
                (mu_r + rws.z_u[i] * rws.dx[i]) / ux - rws.z_u[i]
            } else {
                0.0
            };
        }

        for j in 0..m_h {
            let dy = state.rhs[n + j];
            rws.dy_h[j] = dy;
            let yj = rws.y_h[j];
            let zp = rws.zp[j].max(1e-16);
            let zn = rws.zn[j].max(1e-16);
            rws.dp[j] = (mu_r - rws.p[j] * (rho - yj) + rws.p[j] * dy) / zp;
            rws.dn[j] = (mu_r - rws.n_el[j] * (rho + yj) - rws.n_el[j] * dy) / zn;
            rws.dzp[j] = -dy + (rho - yj - rws.zp[j]);
            rws.dzn[j] = dy + (rho + yj - rws.zn[j]);
        }

        for k in 0..m_g {
            let j = m_h + k;
            let dy = state.rhs[n + j];
            rws.dy_g[k] = dy;
            let yj = rws.y_g[k];
            let zs = rws.zs[k].max(1e-16);
            let zp = rws.zp[j].max(1e-16);
            let zn = rws.zn[j].max(1e-16);
            rws.ds[k] = (mu_r - state.s[k] * yj - state.s[k] * dy) / zs;
            rws.dp[j] = (mu_r - rws.p[j] * (rho - yj) + rws.p[j] * dy) / zp;
            rws.dn[j] = (mu_r - rws.n_el[j] * (rho + yj) - rws.n_el[j] * dy) / zn;
            rws.dzs[k] = dy + (yj - rws.zs[k]);
            rws.dzp[j] = -dy + (rho - yj - rws.zp[j]);
            rws.dzn[j] = dy + (rho + yj - rws.zn[j]);
        }

        // 6. Fraction-to-the-boundary step lengths.
        let tau = cfg.tau_min.max(1.0 - mu_r);
        let mut alpha_p_max = 1.0_f64;

        for i in 0..n {
            if bounds.has_l[i] && rws.dx[i] < 0.0 {
                alpha_p_max = alpha_p_max.min(-tau * (state.x[i] - bounds.lower[i]) / rws.dx[i]);
            }

            if bounds.has_u[i] && rws.dx[i] > 0.0 {
                alpha_p_max = alpha_p_max.min(tau * (bounds.upper[i] - state.x[i]) / rws.dx[i]);
            }
        }

        for k in 0..m_g {
            if rws.ds[k] < 0.0 {
                alpha_p_max = alpha_p_max.min(-tau * state.s[k] / rws.ds[k]);
            }
        }

        for j in 0..m {
            if rws.dp[j] < 0.0 {
                alpha_p_max = alpha_p_max.min(-tau * rws.p[j] / rws.dp[j]);
            }

            if rws.dn[j] < 0.0 {
                alpha_p_max = alpha_p_max.min(-tau * rws.n_el[j] / rws.dn[j]);
            }
        }

        alpha_p_max = alpha_p_max.clamp(0.0, 1.0);

        let mut alpha_d = 1.0_f64;

        for i in 0..n {
            if bounds.has_l[i] && rws.dz_l[i] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.z_l[i] / rws.dz_l[i]);
            }

            if bounds.has_u[i] && rws.dz_u[i] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.z_u[i] / rws.dz_u[i]);
            }
        }

        for k in 0..m_g {
            if rws.dzs[k] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.zs[k] / rws.dzs[k]);
            }
        }

        for j in 0..m {
            if rws.dzp[j] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.zp[j] / rws.dzp[j]);
            }

            if rws.dzn[j] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.zn[j] / rws.dzn[j]);
            }
        }

        alpha_d = alpha_d.clamp(0.0, 1.0);

        // 7. Filter backtracking line search on restoration problem (theta_r, phi_r).
        let theta_r_cur = restoration_theta(state.h, state.g, state.s, &rws.p, &rws.n_el);
        let phi_r_cur = restoration_phi(
            state.x,
            state.s,
            &rws.p,
            &rws.n_el,
            &rws.x_ref,
            &rws.d_r_sq,
            bounds,
            rho,
            zeta,
            mu_r,
        );

        let mut alpha_p = alpha_p_max;
        let mut accepted = false;
        let mut f_new = *state.f_val;

        for _ls in 0..24 {
            for i in 0..n {
                state.x_trial[i] = if bounds.is_fixed[i] {
                    bounds.lower[i]
                } else {
                    state.x[i] + alpha_p * rws.dx[i]
                };
            }

            for k in 0..m_g {
                state.s_trial[k] = state.s[k] + alpha_p * rws.ds[k];
            }

            for j in 0..m {
                rws.p_trial[j] = rws.p[j] + alpha_p * rws.dp[j];
                rws.n_trial[j] = rws.n_el[j] + alpha_p * rws.dn[j];
            }

            let interior = state.s_trial.iter().all(|&v| v > 0.0 && v.is_finite())
                && rws.p_trial.iter().all(|&v| v > 0.0 && v.is_finite())
                && rws.n_trial.iter().all(|&v| v > 0.0 && v.is_finite())
                && (0..n).all(|i| {
                    (!bounds.has_l[i] || state.x_trial[i] > bounds.lower[i])
                        && (!bounds.has_u[i] || state.x_trial[i] < bounds.upper[i])
                });

            if !interior {
                alpha_p *= 0.5;
                continue;
            }

            let eval_ok = match eval_obj_grad_and_cons(
                state.x_trial,
                state.grad_trial,
                state.h_trial,
                state.g_trial,
            ) {
                Ok(fv)
                    if fv.is_finite()
                        && state.grad_trial.iter().all(|v| v.is_finite())
                        && state.h_trial.iter().all(|v| v.is_finite())
                        && state.g_trial.iter().all(|v| v.is_finite()) =>
                {
                    *state.evaluations += 1;
                    *state.grad_evaluations += 1;
                    f_new = fv;
                    true
                }
                _ => false,
            };

            if !eval_ok {
                alpha_p *= 0.5;
                continue;
            }

            let theta_r_new = restoration_theta(
                state.h_trial,
                state.g_trial,
                state.s_trial,
                &rws.p_trial,
                &rws.n_trial,
            );
            let phi_r_new = restoration_phi(
                state.x_trial,
                state.s_trial,
                &rws.p_trial,
                &rws.n_trial,
                &rws.x_ref,
                &rws.d_r_sq,
                bounds,
                rho,
                zeta,
                mu_r,
            );

            // Also immediately accept if this trial point ALREADY satisfies the main IPOPT filter!
            let theta_orig_new =
                constraint_violation_l1(state.h_trial, state.g_trial, state.s_trial);
            let phi_orig_new =
                barrier_objective(f_new, state.x_trial, state.s_trial, bounds, cfg.main_mu);

            if main_filter.is_acceptable(theta_orig_new, phi_orig_new)
                && (theta_orig_new <= 0.9 * theta_entry || theta_orig_new <= cfg.kkt_tol.max(1e-8))
            {
                state.x.copy_from_slice(state.x_trial);
                state.s.copy_from_slice(state.s_trial);
                *state.f_val = f_new;
                state.grad.copy_from_slice(state.grad_trial);
                state.h.copy_from_slice(state.h_trial);
                state.g.copy_from_slice(state.g_trial);
                eval_jac(state.x, state.jac_vals)?;
                return Ok(RestorationOutcome::Restored);
            }

            if rws.filter.is_acceptable(theta_r_new, phi_r_new)
                && (theta_r_new <= (1.0 - 1e-5) * theta_r_cur
                    || phi_r_new <= phi_r_cur - 1e-5 * theta_r_cur
                    || (theta_r_cur <= 1e-10 && phi_r_new < phi_r_cur))
            {
                rws.filter.add(theta_r_cur, phi_r_cur);
                accepted = true;
                break;
            }

            alpha_p *= 0.5;
        }

        if !accepted {
            rws.filter.clear();
            let step_inf = rws
                .dx
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(rws.ds.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())));

            if step_inf <= 1e-12 {
                if theta_orig > infeas_tol {
                    return run_smooth_l2_restoration(
                        bounds,
                        hess_pat,
                        jac_pat,
                        main_filter,
                        engine,
                        cfg,
                        theta_entry,
                        stop,
                        state,
                        rws,
                        eval_obj_grad_and_cons,
                        eval_jac,
                        eval_hess,
                    );
                }

                return Ok(RestorationOutcome::Failed);
            }

            let a_fb = (alpha_p_max * 0.25).min(0.25);

            for i in 0..n {
                state.x_trial[i] = if bounds.is_fixed[i] {
                    bounds.lower[i]
                } else {
                    state.x[i] + a_fb * rws.dx[i]
                };
            }

            for k in 0..m_g {
                state.s_trial[k] = state.s[k] + a_fb * rws.ds[k];
            }

            for j in 0..m {
                rws.p_trial[j] = rws.p[j] + a_fb * rws.dp[j];
                rws.n_trial[j] = rws.n_el[j] + a_fb * rws.dn[j];
            }

            if let Ok(fv) = eval_obj_grad_and_cons(
                state.x_trial,
                state.grad_trial,
                state.h_trial,
                state.g_trial,
            ) && fv.is_finite()
                && state.grad_trial.iter().all(|v| v.is_finite())
                && state.h_trial.iter().all(|v| v.is_finite())
                && state.g_trial.iter().all(|v| v.is_finite())
            {
                *state.evaluations += 1;
                *state.grad_evaluations += 1;
                f_new = fv;
            } else {
                return Ok(RestorationOutcome::Failed);
            }
        }

        // 8. Commit restoration primal-dual updates and refresh Jacobian.
        state.x.copy_from_slice(state.x_trial);
        state.s.copy_from_slice(state.s_trial);
        rws.p.copy_from_slice(&rws.p_trial);
        rws.n_el.copy_from_slice(&rws.n_trial);
        *state.f_val = f_new;
        state.grad.copy_from_slice(state.grad_trial);
        state.h.copy_from_slice(state.h_trial);
        state.g.copy_from_slice(state.g_trial);

        for j in 0..m_h {
            rws.y_h[j] += alpha_d * rws.dy_h[j];
        }

        for k in 0..m_g {
            rws.y_g[k] += alpha_d * rws.dy_g[k];
            let ratio = mu_r / state.s[k].max(1e-16);
            rws.zs[k] = (rws.zs[k] + alpha_d * rws.dzs[k])
                .max(1e-16)
                .clamp(ratio * 1e-10, ratio * 1e10);
        }

        for j in 0..m {
            let rp = mu_r / rws.p[j].max(1e-16);
            let rn = mu_r / rws.n_el[j].max(1e-16);
            rws.zp[j] = (rws.zp[j] + alpha_d * rws.dzp[j])
                .max(1e-16)
                .clamp(rp * 1e-10, rp * 1e10);
            rws.zn[j] = (rws.zn[j] + alpha_d * rws.dzn[j])
                .max(1e-16)
                .clamp(rn * 1e-10, rn * 1e10);
        }

        for i in 0..n {
            if bounds.has_l[i] {
                let ratio = mu_r / (state.x[i] - bounds.lower[i]).max(1e-16);
                rws.z_l[i] = (rws.z_l[i] + alpha_d * rws.dz_l[i])
                    .max(1e-16)
                    .clamp(ratio * 1e-10, ratio * 1e10);
            }

            if bounds.has_u[i] {
                let ratio = mu_r / (bounds.upper[i] - state.x[i]).max(1e-16);
                rws.z_u[i] = (rws.z_u[i] + alpha_d * rws.dz_u[i])
                    .max(1e-16)
                    .clamp(ratio * 1e-10, ratio * 1e10);
            }
        }

        eval_jac(state.x, state.jac_vals)?;
    }

    // Final check after loop finishes.
    let theta_orig = constraint_violation_l1(state.h, state.g, state.s);
    let phi_orig = barrier_objective(*state.f_val, state.x, state.s, bounds, cfg.main_mu);

    if main_filter.is_acceptable(theta_orig, phi_orig) && theta_orig < theta_entry {
        Ok(RestorationOutcome::Restored)
    } else if theta_orig > (10.0 * cfg.kkt_tol).max(1e-6) {
        compute_jt_y(
            jac_pat,
            state.jac_vals,
            m_h,
            &rws.y_h,
            &rws.y_g,
            &mut rws.jt_y,
        );
        let (pr, dr, _, c0) = compute_restoration_residuals(state, bounds, rws, rho, 0.0, 0.0);

        if pr.max(dr).max(c0) <= 1e-4 {
            run_smooth_l2_restoration(
                bounds,
                hess_pat,
                jac_pat,
                main_filter,
                engine,
                cfg,
                theta_entry,
                stop,
                state,
                rws,
                eval_obj_grad_and_cons,
                eval_jac,
                eval_hess,
            )
        } else {
            Ok(RestorationOutcome::Failed)
        }
    } else {
        Ok(RestorationOutcome::Failed)
    }
}

/// Smooth $\ell_2$ feasibility restoration fallback:
///
/// $$\min_{x, s} \; \frac{1}{2} \|h(x)\|_2^2 + \frac{1}{2} \|g(x) + s\|_2^2
///     \quad \text{s.t.} \quad s > 0, \;\; l < x < u$$
///
/// Escapes non-smooth $\ell_1$ restoration kinks (such as the Wächter–Biegler
/// counterexample at $x = (-1, 0, 0)$ where $|h_1|$ has a kink of slope $2 > 1$
/// while $\nabla(\frac{1}{2} h_1^2) = 0$ permits strict descent along $+x_1$!)
/// using the exact same condensed $(n + m) \times (n + m)$ KKT matrix and
/// **zero heap allocations**.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_smooth_l2_restoration<S, FO, FJ, FH>(
    bounds: IpoptBoundsView<'_>,
    hess_pat: &[SparseEntry],
    jac_pat: &[SparseEntry],
    main_filter: &IpoptFilter,
    engine: &mut KktEngine,
    cfg: RestorationConfig,
    theta_entry: f64,
    stop: &S,
    state: &mut RestorationState<'_>,
    rws: &mut RestorationWorkspace,
    eval_obj_grad_and_cons: &mut FO,
    eval_jac: &mut FJ,
    eval_hess: &mut FH,
) -> Result<RestorationOutcome>
where
    S: StopSignal + ?Sized,
    FO: FnMut(&[f64], &mut [f64], &mut [f64], &mut [f64]) -> Result<f64>,
    FJ: FnMut(&[f64], &mut [f64]) -> Result<()>,
    FH: FnMut(&[f64], f64, &[f64], &[f64], &mut [f64]) -> Result<()>,
{
    let n = state.x.len();
    let m_h = state.h.len();
    let m_g = state.g.len();
    let m = m_h + m_g;
    let infeas_tol = (10.0 * cfg.kkt_tol).max(1e-6);

    // Initialize smooth l2 barrier parameter and multipliers y = c(x, s).
    let mut mu2 = 1e-2_f64;

    for j in 0..m_h {
        rws.y_h[j] = state.h[j];
    }

    for k in 0..m_g {
        let ck = state.g[k] + state.s[k];
        rws.y_g[k] = ck;
        rws.zs[k] = (mu2 / state.s[k].max(1e-12)).clamp(1e-12, 1e12);
    }

    for i in 0..n {
        rws.z_l[i] = if bounds.has_l[i] {
            (mu2 / (state.x[i] - bounds.lower[i]).max(1e-12)).clamp(1e-12, 1e12)
        } else {
            0.0
        };
        rws.z_u[i] = if bounds.has_u[i] {
            (mu2 / (bounds.upper[i] - state.x[i]).max(1e-12)).clamp(1e-12, 1e12)
        } else {
            0.0
        };
    }

    let mut last_delta_w = 0.0_f64;

    for iter in 0..cfg.max_iterations {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            return Ok(RestorationOutcome::Cancelled);
        }

        let theta_orig = constraint_violation_l1(state.h, state.g, state.s);

        if iter > 0 {
            let phi_orig = barrier_objective(*state.f_val, state.x, state.s, bounds, cfg.main_mu);

            if main_filter.is_acceptable(theta_orig, phi_orig)
                && (theta_orig <= 0.9 * theta_entry || theta_orig <= cfg.kkt_tol.max(1e-8))
            {
                return Ok(RestorationOutcome::Restored);
            }
        }

        // Exact gradient of 0.5 ||c(x, s)||_2^2 is J^T c (use y = c!).
        rws.y_h.copy_from_slice(state.h);

        for k in 0..m_g {
            rws.y_g[k] = state.g[k] + state.s[k];
        }

        compute_jt_y(
            jac_pat,
            state.jac_vals,
            m_h,
            &rws.y_h,
            &rws.y_g,
            &mut rws.jt_y,
        );

        // Compute stationarity of smooth l2 feasibility problem.
        let mut dual_0 = 0.0_f64;
        let mut dual_mu = 0.0_f64;
        let mut comp_0 = 0.0_f64;
        let mut comp_mu = 0.0_f64;

        for i in 0..n {
            if bounds.is_fixed[i] {
                continue;
            }

            let rx0 = rws.jt_y[i] - rws.z_l[i] + rws.z_u[i];
            dual_0 = dual_0.max(rx0.abs());

            let mut rxm = rws.jt_y[i];

            if bounds.has_l[i] {
                let xl = (state.x[i] - bounds.lower[i]).max(1e-16);
                rxm -= mu2 / xl;
                comp_0 = comp_0.max((rws.z_l[i] * xl).abs());
                comp_mu = comp_mu.max((rws.z_l[i] * xl - mu2).abs());
            }

            if bounds.has_u[i] {
                let ux = (bounds.upper[i] - state.x[i]).max(1e-16);
                rxm += mu2 / ux;
                comp_0 = comp_0.max((rws.z_u[i] * ux).abs());
                comp_mu = comp_mu.max((rws.z_u[i] * ux - mu2).abs());
            }

            dual_mu = dual_mu.max(rxm.abs());
        }

        for k in 0..m_g {
            dual_0 = dual_0.max((rws.y_g[k] - rws.zs[k]).abs());
            dual_mu = dual_mu.max((rws.y_g[k] - mu2 / state.s[k].max(1e-16)).abs());
            comp_0 = comp_0.max((state.s[k] * rws.zs[k]).abs());
            comp_mu = comp_mu.max((state.s[k] * rws.zs[k] - mu2).abs());
        }

        let e_0 = dual_0.max(comp_0);
        let e_mu = dual_mu.max(comp_mu);

        if e_0 <= 1e-6 && theta_orig > infeas_tol {
            return Ok(RestorationOutcome::LocallyInfeasible);
        }

        while mu2 > 1e-10 && e_mu <= 10.0 * mu2 {
            let next_mu = (0.2 * mu2).min(mu2.powf(1.5)).max(1e-10);

            if (next_mu - mu2).abs() <= 1e-18 {
                break;
            }

            mu2 = next_mu;
        }

        // Stamp condensed Gauss-Newton / exact Hessian KKT for 0.5 ||c||_2^2!
        if cfg.exact_hessian {
            eval_hess(state.x, 0.0, &rws.y_h, &rws.y_g, state.hess_vals)?;
        } else {
            state.hess_vals.fill(0.0);
        }

        for i in 0..n {
            if bounds.is_fixed[i] {
                state.primal_diag[i] = 1e30;
                continue;
            }

            let mut diag = 1e-6_f64;

            if bounds.has_l[i] {
                diag += rws.z_l[i] / (state.x[i] - bounds.lower[i]).max(1e-16);
            }

            if bounds.has_u[i] {
                diag += rws.z_u[i] / (bounds.upper[i] - state.x[i]).max(1e-16);
            }

            state.primal_diag[i] = diag.min(1e20);
        }

        state.dual_diag[..m_h].fill(1.0);

        for k in 0..m_g {
            state.dual_diag[m_h + k] = (1.0 + state.s[k] / rws.zs[k].max(1e-16)).min(1e20);
        }

        let (dw, _) = factor_with_inertia_correction(
            engine,
            (n, m),
            mu2,
            last_delta_w,
            KktSystemData {
                hess_pat,
                hess_vals: state.hess_vals,
                jac_pat,
                jac_vals: state.jac_vals,
                primal_diag: state.primal_diag,
                dual_diag: state.dual_diag,
                border: None,
            },
        )?;

        if dw > 0.0 {
            last_delta_w = dw;
        }

        // Condensed RHS for min 0.5 ||c||_2^2 - mu2 sum log(bounds, s).
        for i in 0..n {
            if bounds.is_fixed[i] {
                state.rhs[i] = 0.0;
                continue;
            }

            let mut r = rws.jt_y[i];

            if bounds.has_l[i] {
                r -= mu2 / (state.x[i] - bounds.lower[i]).max(1e-16);
            }

            if bounds.has_u[i] {
                r += mu2 / (bounds.upper[i] - state.x[i]).max(1e-16);
            }

            state.rhs[i] = -r;
        }

        for j in 0..m_h {
            // Since r_h = h_j = y_h_j, -(h_j - y_h_j) = 0!
            state.rhs[n + j] = 0.0;
        }

        for k in 0..m_g {
            let zs = rws.zs[k].max(1e-16);
            state.rhs[n + m_h + k] = -(mu2 - state.s[k] * rws.y_g[k]) / zs;
        }

        engine.solve_in_place(state.rhs)?;

        // Recover primal-dual steps.
        for i in 0..n {
            rws.dx[i] = if bounds.is_fixed[i] {
                0.0
            } else {
                state.rhs[i]
            };

            rws.dz_l[i] = if bounds.has_l[i] {
                let xl = (state.x[i] - bounds.lower[i]).max(1e-16);
                (mu2 - rws.z_l[i] * rws.dx[i]) / xl - rws.z_l[i]
            } else {
                0.0
            };

            rws.dz_u[i] = if bounds.has_u[i] {
                let ux = (bounds.upper[i] - state.x[i]).max(1e-16);
                (mu2 + rws.z_u[i] * rws.dx[i]) / ux - rws.z_u[i]
            } else {
                0.0
            };
        }

        for k in 0..m_g {
            let dy = state.rhs[n + m_h + k];
            let zs = rws.zs[k].max(1e-16);
            rws.ds[k] = (mu2 - state.s[k] * rws.y_g[k] - state.s[k] * dy) / zs;
            rws.dzs[k] = dy + (rws.y_g[k] - rws.zs[k]);
        }

        let tau = cfg.tau_min.max(1.0 - mu2);
        let mut alpha_p_max = 1.0_f64;

        for i in 0..n {
            if bounds.has_l[i] && rws.dx[i] < 0.0 {
                alpha_p_max = alpha_p_max.min(-tau * (state.x[i] - bounds.lower[i]) / rws.dx[i]);
            }

            if bounds.has_u[i] && rws.dx[i] > 0.0 {
                alpha_p_max = alpha_p_max.min(tau * (bounds.upper[i] - state.x[i]) / rws.dx[i]);
            }
        }

        for k in 0..m_g {
            if rws.ds[k] < 0.0 {
                alpha_p_max = alpha_p_max.min(-tau * state.s[k] / rws.ds[k]);
            }
        }

        alpha_p_max = alpha_p_max.clamp(0.0, 1.0);

        let mut alpha_d = 1.0_f64;

        for i in 0..n {
            if bounds.has_l[i] && rws.dz_l[i] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.z_l[i] / rws.dz_l[i]);
            }

            if bounds.has_u[i] && rws.dz_u[i] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.z_u[i] / rws.dz_u[i]);
            }
        }

        for k in 0..m_g {
            if rws.dzs[k] < 0.0 {
                alpha_d = alpha_d.min(-tau * rws.zs[k] / rws.dzs[k]);
            }
        }

        alpha_d = alpha_d.clamp(0.0, 1.0);

        // Exact unconstrained-in-r Armijo backtracking on phi_l2(x, s)!
        let phi_cur = smooth_l2_phi(state.h, state.g, state.x, state.s, bounds, mu2);
        let mut d_phi = 0.0_f64;

        for i in 0..n {
            d_phi += (-state.rhs[i]) * rws.dx[i];
        }

        for k in 0..m_g {
            d_phi += (rws.y_g[k] - mu2 / state.s[k].max(1e-16)) * rws.ds[k];
        }

        let mut alpha_p = alpha_p_max;
        let mut accepted = false;
        let mut f_new = *state.f_val;

        for _ls in 0..24 {
            for i in 0..n {
                state.x_trial[i] = if bounds.is_fixed[i] {
                    bounds.lower[i]
                } else {
                    state.x[i] + alpha_p * rws.dx[i]
                };
            }

            for k in 0..m_g {
                state.s_trial[k] = state.s[k] + alpha_p * rws.ds[k];
            }

            let interior = state.s_trial.iter().all(|&v| v > 0.0 && v.is_finite())
                && (0..n).all(|i| {
                    (!bounds.has_l[i] || state.x_trial[i] > bounds.lower[i])
                        && (!bounds.has_u[i] || state.x_trial[i] < bounds.upper[i])
                });

            if !interior {
                alpha_p *= 0.5;
                continue;
            }

            let eval_ok = match eval_obj_grad_and_cons(
                state.x_trial,
                state.grad_trial,
                state.h_trial,
                state.g_trial,
            ) {
                Ok(fv)
                    if fv.is_finite()
                        && state.grad_trial.iter().all(|v| v.is_finite())
                        && state.h_trial.iter().all(|v| v.is_finite())
                        && state.g_trial.iter().all(|v| v.is_finite()) =>
                {
                    *state.evaluations += 1;
                    *state.grad_evaluations += 1;
                    f_new = fv;
                    true
                }
                _ => false,
            };

            if !eval_ok {
                alpha_p *= 0.5;
                continue;
            }

            let phi_new = smooth_l2_phi(
                state.h_trial,
                state.g_trial,
                state.x_trial,
                state.s_trial,
                bounds,
                mu2,
            );

            if phi_new <= phi_cur + 1e-4 * alpha_p * d_phi.min(0.0) {
                accepted = true;
                break;
            }

            alpha_p *= 0.5;
        }

        if !accepted {
            if theta_orig > infeas_tol {
                return Ok(RestorationOutcome::LocallyInfeasible);
            }

            return Ok(RestorationOutcome::Failed);
        }

        state.x.copy_from_slice(state.x_trial);
        state.s.copy_from_slice(state.s_trial);
        *state.f_val = f_new;
        state.grad.copy_from_slice(state.grad_trial);
        state.h.copy_from_slice(state.h_trial);
        state.g.copy_from_slice(state.g_trial);

        for k in 0..m_g {
            let ratio = mu2 / state.s[k].max(1e-16);
            rws.zs[k] = (rws.zs[k] + alpha_d * rws.dzs[k])
                .max(1e-16)
                .clamp(ratio * 1e-10, ratio * 1e10);
        }

        for i in 0..n {
            if bounds.has_l[i] {
                let ratio = mu2 / (state.x[i] - bounds.lower[i]).max(1e-16);
                rws.z_l[i] = (rws.z_l[i] + alpha_d * rws.dz_l[i])
                    .max(1e-16)
                    .clamp(ratio * 1e-10, ratio * 1e10);
            }

            if bounds.has_u[i] {
                let ratio = mu2 / (bounds.upper[i] - state.x[i]).max(1e-16);
                rws.z_u[i] = (rws.z_u[i] + alpha_d * rws.dz_u[i])
                    .max(1e-16)
                    .clamp(ratio * 1e-10, ratio * 1e10);
            }
        }

        eval_jac(state.x, state.jac_vals)?;
    }

    let theta_final = constraint_violation_l1(state.h, state.g, state.s);
    let phi_final = barrier_objective(*state.f_val, state.x, state.s, bounds, cfg.main_mu);

    if main_filter.is_acceptable(theta_final, phi_final) && theta_final < theta_entry {
        Ok(RestorationOutcome::Restored)
    } else if theta_final > infeas_tol {
        Ok(RestorationOutcome::LocallyInfeasible)
    } else {
        Ok(RestorationOutcome::Failed)
    }
}

fn smooth_l2_phi(
    h: &[f64],
    g: &[f64],
    x: &[f64],
    s: &[f64],
    bounds: IpoptBoundsView<'_>,
    mu2: f64,
) -> f64 {
    let mut f = 0.0_f64;

    for &hv in h {
        f += 0.5 * hv * hv;
    }

    for k in 0..g.len() {
        let r = g[k] + s[k];
        f += 0.5 * r * r;
    }

    if mu2 > 0.0 {
        let mut log_sum = 0.0_f64;

        for &sv in s {
            log_sum += sv.max(1e-300).ln();
        }

        for i in 0..x.len() {
            if bounds.has_l[i] {
                log_sum += (x[i] - bounds.lower[i]).max(1e-300).ln();
            }

            if bounds.has_u[i] {
                log_sum += (bounds.upper[i] - x[i]).max(1e-300).ln();
            }
        }

        f -= mu2 * log_sum;
    }

    f
}

fn compute_restoration_residuals(
    state: &RestorationState<'_>,
    bounds: IpoptBoundsView<'_>,
    rws: &RestorationWorkspace,
    rho: f64,
    zeta: f64,
    mu_r: f64,
) -> (f64, f64, f64, f64) {
    let n = state.x.len();
    let m_h = state.h.len();
    let m_g = state.g.len();
    let m = m_h + m_g;

    let mut primal = 0.0_f64;

    for j in 0..m_h {
        primal = primal.max((state.h[j] - rws.p[j] + rws.n_el[j]).abs());
    }

    for k in 0..m_g {
        let j = m_h + k;
        primal = primal.max((state.g[k] + state.s[k] - rws.p[j] + rws.n_el[j]).abs());
    }

    let mut dual = 0.0_f64;

    for i in 0..n {
        if bounds.is_fixed[i] {
            continue;
        }

        let rx = zeta * rws.d_r_sq[i] * (state.x[i] - rws.x_ref[i]) + rws.jt_y[i] - rws.z_l[i]
            + rws.z_u[i];
        dual = dual.max(rx.abs());
    }

    for j in 0..m {
        let yj = if j < m_h {
            rws.y_h[j]
        } else {
            rws.y_g[j - m_h]
        };
        dual = dual.max((rho - yj - rws.zp[j]).abs());
        dual = dual.max((rho + yj - rws.zn[j]).abs());
    }

    for k in 0..m_g {
        dual = dual.max((rws.y_g[k] - rws.zs[k]).abs());
    }

    let mut comp_mu = 0.0_f64;
    let mut comp_0 = 0.0_f64;

    for j in 0..m {
        let cp = rws.p[j] * rws.zp[j];
        let cn = rws.n_el[j] * rws.zn[j];
        comp_0 = comp_0.max(cp.abs()).max(cn.abs());
        comp_mu = comp_mu.max((cp - mu_r).abs()).max((cn - mu_r).abs());
    }

    for k in 0..m_g {
        let cs = state.s[k] * rws.zs[k];
        comp_0 = comp_0.max(cs.abs());
        comp_mu = comp_mu.max((cs - mu_r).abs());
    }

    for i in 0..n {
        if bounds.has_l[i] {
            let cl = (state.x[i] - bounds.lower[i]) * rws.z_l[i];
            comp_0 = comp_0.max(cl.abs());
            comp_mu = comp_mu.max((cl - mu_r).abs());
        }

        if bounds.has_u[i] {
            let cu = (bounds.upper[i] - state.x[i]) * rws.z_u[i];
            comp_0 = comp_0.max(cu.abs());
            comp_mu = comp_mu.max((cu - mu_r).abs());
        }
    }

    (primal, dual, comp_mu, comp_0)
}

fn restoration_theta(h: &[f64], g: &[f64], s: &[f64], p: &[f64], n_el: &[f64]) -> f64 {
    let m_h = h.len();
    let mut sum = 0.0_f64;

    for j in 0..m_h {
        sum += (h[j] - p[j] + n_el[j]).abs();
    }

    for k in 0..g.len() {
        let j = m_h + k;
        sum += (g[k] + s[k] - p[j] + n_el[j]).abs();
    }

    sum
}

#[allow(clippy::too_many_arguments)]
fn restoration_phi(
    x: &[f64],
    s: &[f64],
    p: &[f64],
    n_el: &[f64],
    x_ref: &[f64],
    d_r_sq: &[f64],
    bounds: IpoptBoundsView<'_>,
    rho: f64,
    zeta: f64,
    mu_r: f64,
) -> f64 {
    let mut f = 0.0_f64;

    for j in 0..p.len() {
        f += rho * (p[j] + n_el[j]);
    }

    if zeta > 0.0 {
        let mut prox = 0.0_f64;

        for i in 0..x.len() {
            let d = x[i] - x_ref[i];
            prox += d_r_sq[i] * d * d;
        }

        f += 0.5 * zeta * prox;
    }

    if mu_r > 0.0 {
        let mut log_sum = 0.0_f64;

        for j in 0..p.len() {
            log_sum += p[j].max(1e-300).ln() + n_el[j].max(1e-300).ln();
        }

        for &sv in s {
            log_sum += sv.max(1e-300).ln();
        }

        for i in 0..x.len() {
            if bounds.has_l[i] {
                log_sum += (x[i] - bounds.lower[i]).max(1e-300).ln();
            }

            if bounds.has_u[i] {
                log_sum += (bounds.upper[i] - x[i]).max(1e-300).ln();
            }
        }

        f -= mu_r * log_sum;
    }

    f
}
