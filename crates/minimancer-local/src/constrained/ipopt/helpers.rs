//! Filter line-search bookkeeping, barrier residuals, step recovery,
//! fraction-to-the-boundary rules, and finite-difference Lagrangian Hessians.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{ConstrainedProblem, Result};

use super::super::{eval_eq_jac, eval_ineq_jac, eval_obj_grad};
use minimancer_core::SparseEntry;

#[derive(Clone, Copy, Debug)]
struct FilterEntry {
    theta: f64,
    phi: f64,
}

#[derive(Clone, Debug)]
pub(super) struct IpoptFilter {
    entries: Vec<FilterEntry>,
    theta_max: f64,
    pub(super) theta_min: f64,
}

impl IpoptFilter {
    pub(super) fn new(theta_0: f64) -> Self {
        let theta_max = (1e4 * theta_0.max(1.0)).max(1e4);
        let theta_min = 1e-4 * theta_0.max(1.0);

        Self {
            entries: Vec::new(),
            theta_max,
            theta_min,
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(super) fn is_acceptable(&self, theta: f64, phi: f64) -> bool {
        const GAMMA_THETA: f64 = 1e-5;
        const GAMMA_PHI: f64 = 1e-5;

        if !theta.is_finite() || !phi.is_finite() || theta > self.theta_max {
            return false;
        }

        for e in &self.entries {
            if theta > (1.0 - GAMMA_THETA) * e.theta && phi > e.phi - GAMMA_PHI * e.theta {
                return false;
            }
        }

        true
    }

    pub(super) fn add(&mut self, theta: f64, phi: f64) {
        const GAMMA_THETA: f64 = 1e-5;
        const GAMMA_PHI: f64 = 1e-5;

        let new_t = (1.0 - GAMMA_THETA) * theta;
        let new_p = phi - GAMMA_PHI * theta;

        self.entries
            .retain(|e| !(e.theta >= new_t && e.phi >= new_p));
        self.entries.push(FilterEntry { theta, phi });
    }
}

/// `IPOPT`-class sparse & dense primal-dual interior-point nonlinear optimizer.
pub(super) fn compute_jt_y(
    jac_pat: &[SparseEntry],
    jac_vals: &[f64],
    m_h: usize,
    y_h: &[f64],
    y_g: &[f64],
    out: &mut [f64],
) {
    out.fill(0.0);

    for (entry, &v) in jac_pat.iter().zip(jac_vals.iter()) {
        let y_row = if entry.row < m_h {
            y_h[entry.row]
        } else {
            y_g[entry.row - m_h]
        };
        out[entry.col] += v * y_row;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_ipopt_residuals(
    x: &[f64],
    s: &[f64],
    grad: &[f64],
    jt_y: &[f64],
    h: &[f64],
    g: &[f64],
    y_g: &[f64],
    z_l: &[f64],
    z_u: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    is_fixed: &[bool],
    mu: f64,
) -> (f64, f64, f64, f64) {
    let mut primal = 0.0_f64;

    for &hv in h {
        primal = primal.max(hv.abs());
    }

    for &gv in g {
        primal = primal.max(gv.max(0.0));
    }

    let mut primal_slack = primal;

    for j in 0..g.len() {
        primal_slack = primal_slack.max((g[j] + s[j]).abs());
    }

    let mut dual = 0.0_f64;

    for i in 0..x.len() {
        if is_fixed[i] {
            continue;
        }

        let r = grad[i] + jt_y[i] - z_l[i] + z_u[i];
        dual = dual.max(r.abs());
    }

    let mut comp_0 = 0.0_f64;
    let mut comp_mu = 0.0_f64;

    for j in 0..g.len() {
        comp_0 = comp_0.max((y_g[j] * g[j]).abs());
        comp_mu = comp_mu.max((s[j] * y_g[j] - mu).abs());
    }

    for i in 0..x.len() {
        if has_l[i] {
            let xl = x[i] - lower[i];
            comp_0 = comp_0.max((z_l[i] * xl).abs());
            comp_mu = comp_mu.max((z_l[i] * xl - mu).abs());
        }

        if has_u[i] {
            let ux = upper[i] - x[i];
            comp_0 = comp_0.max((z_u[i] * ux).abs());
            comp_mu = comp_mu.max((z_u[i] * ux - mu).abs());
        }
    }

    let e_mu = primal_slack.max(dual).max(comp_mu);
    (primal, dual, comp_0, e_mu)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_barrier_rhs(
    n: usize,
    m_h: usize,
    m_g: usize,
    x: &[f64],
    _s: &[f64],
    grad: &[f64],
    jt_y: &[f64],
    h: &[f64],
    g: &[f64],
    y_g: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    is_fixed: &[bool],
    mu: f64,
    rhs: &mut [f64],
) {
    for i in 0..n {
        if is_fixed[i] {
            rhs[i] = 0.0;
            continue;
        }

        let mut r = grad[i] + jt_y[i];

        if has_l[i] {
            r -= mu / (x[i] - lower[i]).max(1e-16);
        }

        if has_u[i] {
            r += mu / (upper[i] - x[i]).max(1e-16);
        }

        rhs[i] = -r;
    }

    for i in 0..m_h {
        rhs[n + i] = -h[i];
    }

    for j in 0..m_g {
        rhs[n + m_h + j] = -(g[j] + mu / y_g[j].max(1e-16));
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn recover_primal_dual_steps(
    n: usize,
    m_h: usize,
    m_g: usize,
    sol: &[f64],
    x: &[f64],
    s: &[f64],
    y_g: &[f64],
    z_l: &[f64],
    z_u: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    is_fixed: &[bool],
    mu: f64,
    dx: &mut [f64],
    dy_h: &mut [f64],
    dy_g: &mut [f64],
    ds: &mut [f64],
    dz_l: &mut [f64],
    dz_u: &mut [f64],
) {
    for i in 0..n {
        dx[i] = if is_fixed[i] { 0.0 } else { sol[i] };

        if has_l[i] {
            let xl = (x[i] - lower[i]).max(1e-16);
            dz_l[i] = (mu - z_l[i] * dx[i]) / xl - z_l[i];
        } else {
            dz_l[i] = 0.0;
        }

        if has_u[i] {
            let ux = (upper[i] - x[i]).max(1e-16);
            dz_u[i] = (mu + z_u[i] * dx[i]) / ux - z_u[i];
        } else {
            dz_u[i] = 0.0;
        }
    }

    dy_h.copy_from_slice(&sol[n..(n + m_h)]);

    for j in 0..m_g {
        dy_g[j] = sol[n + m_h + j];
        let yg = y_g[j].max(1e-16);
        ds[j] = (mu - s[j] * dy_g[j]) / yg - s[j];
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn max_primal_step(
    x: &[f64],
    dx: &[f64],
    s: &[f64],
    ds: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    tau: f64,
) -> f64 {
    let mut alpha = 1.0_f64;

    for i in 0..x.len() {
        if has_l[i] && dx[i] < 0.0 {
            let cand = -tau * (x[i] - lower[i]) / dx[i];
            alpha = alpha.min(cand);
        }

        if has_u[i] && dx[i] > 0.0 {
            let cand = tau * (upper[i] - x[i]) / dx[i];
            alpha = alpha.min(cand);
        }
    }

    for j in 0..s.len() {
        if ds[j] < 0.0 {
            let cand = -tau * s[j] / ds[j];
            alpha = alpha.min(cand);
        }
    }

    alpha.clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn max_dual_step(
    y_g: &[f64],
    dy_g: &[f64],
    z_l: &[f64],
    dz_l: &[f64],
    z_u: &[f64],
    dz_u: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    tau: f64,
) -> f64 {
    let mut alpha = 1.0_f64;

    for j in 0..y_g.len() {
        if dy_g[j] < 0.0 {
            let cand = -tau * y_g[j] / dy_g[j];
            alpha = alpha.min(cand);
        }
    }

    for i in 0..z_l.len() {
        if has_l[i] && dz_l[i] < 0.0 {
            let cand = -tau * z_l[i] / dz_l[i];
            alpha = alpha.min(cand);
        }

        if has_u[i] && dz_u[i] < 0.0 {
            let cand = -tau * z_u[i] / dz_u[i];
            alpha = alpha.min(cand);
        }
    }

    alpha.clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_complementarity_pair(
    x: &[f64],
    dx: &[f64],
    s: &[f64],
    ds: &[f64],
    y_g: &[f64],
    dy_g: &[f64],
    z_l: &[f64],
    dz_l: &[f64],
    z_u: &[f64],
    dz_u: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    ap: f64,
    ad: f64,
) -> (f64, f64) {
    let mut cur = 0.0_f64;
    let mut aff = 0.0_f64;
    let mut count = 0_usize;

    for j in 0..s.len() {
        cur += s[j] * y_g[j];
        aff += (s[j] + ap * ds[j]).max(0.0) * (y_g[j] + ad * dy_g[j]).max(0.0);
        count += 1;
    }

    for i in 0..x.len() {
        if has_l[i] {
            let xl = x[i] - lower[i];
            cur += xl * z_l[i];
            aff += (xl + ap * dx[i]).max(0.0) * (z_l[i] + ad * dz_l[i]).max(0.0);
            count += 1;
        }

        if has_u[i] {
            let ux = upper[i] - x[i];
            cur += ux * z_u[i];
            aff += (ux - ap * dx[i]).max(0.0) * (z_u[i] + ad * dz_u[i]).max(0.0);
            count += 1;
        }
    }

    if count == 0 {
        (0.0, 0.0)
    } else {
        (cur / (count as f64), aff / (count as f64))
    }
}

pub(super) fn constraint_violation_l1(h: &[f64], g: &[f64], s: &[f64]) -> f64 {
    let mut sum = 0.0_f64;

    for &hv in h {
        sum += hv.abs();
    }

    for j in 0..g.len() {
        sum += (g[j] + s[j]).abs();
    }

    sum
}

#[allow(clippy::too_many_arguments)]
pub(super) fn barrier_objective(
    f_val: f64,
    x: &[f64],
    s: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    mu: f64,
) -> f64 {
    if mu <= 0.0 {
        return f_val;
    }

    let mut log_sum = 0.0_f64;

    for &sv in s {
        log_sum += sv.max(1e-300).ln();
    }

    for i in 0..x.len() {
        if has_l[i] {
            log_sum += (x[i] - lower[i]).max(1e-300).ln();
        }

        if has_u[i] {
            log_sum += (upper[i] - x[i]).max(1e-300).ln();
        }
    }

    f_val - mu * log_sum
}

#[allow(clippy::too_many_arguments)]
pub(super) fn barrier_directional_deriv(
    grad: &[f64],
    dx: &[f64],
    x: &[f64],
    s: &[f64],
    ds: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    mu: f64,
) -> f64 {
    let mut d = 0.0_f64;

    for i in 0..x.len() {
        d += grad[i] * dx[i];

        if mu > 0.0 {
            if has_l[i] {
                d -= mu * dx[i] / (x[i] - lower[i]).max(1e-16);
            }

            if has_u[i] {
                d += mu * dx[i] / (upper[i] - x[i]).max(1e-16);
            }
        }
    }

    if mu > 0.0 {
        for j in 0..s.len() {
            d -= mu * ds[j] / s[j].max(1e-16);
        }
    }

    d
}

pub(super) fn eval_fd_lagrangian_hessian<P: ConstrainedProblem + ?Sized>(
    problem: &P,
    x: &[f64],
    obj_f: f64,
    lh: &[f64],
    lg: &[f64],
    hess_out: &mut [f64],
    eval_count: &mut usize,
) -> Result<()> {
    let n = problem.dim();
    let m_h = problem.num_equalities();
    let m_g = problem.num_inequalities();
    let mut work = x.to_vec();
    let mut gp = vec![0.0_f64; n];
    let mut gm = vec![0.0_f64; n];
    let mut jhp = vec![0.0_f64; m_h * n];
    let mut jhm = vec![0.0_f64; m_h * n];
    let mut jgp = vec![0.0_f64; m_g * n];
    let mut jgm = vec![0.0_f64; m_g * n];
    let mut dummy_g = 0_usize;

    for j in 0..n {
        let h_step = 1.0e-5_f64 * x[j].abs().max(1.0);
        let orig = work[j];

        work[j] = orig + h_step;
        let _ = eval_obj_grad(problem, &work, &mut gp, eval_count, &mut dummy_g)?;
        eval_eq_jac(problem, &work, &mut jhp, eval_count)?;
        eval_ineq_jac(problem, &work, &mut jgp, eval_count)?;

        work[j] = orig - h_step;
        let _ = eval_obj_grad(problem, &work, &mut gm, eval_count, &mut dummy_g)?;
        eval_eq_jac(problem, &work, &mut jhm, eval_count)?;
        eval_ineq_jac(problem, &work, &mut jgm, eval_count)?;

        work[j] = orig;
        let inv_2h = 0.5 / h_step;

        for i in 0..n {
            let mut l_p = obj_f * gp[i];
            let mut l_m = obj_f * gm[i];

            for r in 0..m_h {
                l_p += lh[r] * jhp[r * n + i];
                l_m += lh[r] * jhm[r * n + i];
            }

            for r in 0..m_g {
                l_p += lg[r] * jgp[r * n + i];
                l_m += lg[r] * jgm[r * n + i];
            }

            hess_out[i * n + j] = (l_p - l_m) * inv_2h;
        }
    }

    // Symmetrize finite-difference Hessian.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (hess_out[i * n + j] + hess_out[j * n + i]);
            hess_out[i * n + j] = avg;
            hess_out[j * n + i] = avg;
        }
    }

    Ok(())
}
