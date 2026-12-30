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

const MAX_FILTER_ENTRIES: usize = 256;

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
            entries: Vec::with_capacity(MAX_FILTER_ENTRIES),
            theta_max,
            theta_min,
        }
    }

    pub(super) fn reset(&mut self, theta_0: f64) {
        self.entries.clear();
        self.theta_max = (1e4 * theta_0.max(1.0)).max(1e4);
        self.theta_min = 1e-4 * theta_0.max(1.0);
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

        if self.entries.len() == self.entries.capacity() && !self.entries.is_empty() {
            // Evict oldest entry in place so warm iterations never reallocate!
            self.entries.remove(0);
        }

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

/// Borrowed variable box-bound metadata for interior-point helpers.
#[derive(Clone, Copy)]
pub(super) struct IpoptBoundsView<'a> {
    pub(super) lower: &'a [f64],
    pub(super) upper: &'a [f64],
    pub(super) has_l: &'a [bool],
    pub(super) has_u: &'a [bool],
    pub(super) is_fixed: &'a [bool],
}

/// Borrowed primal-dual iterate state for interior-point residual, RHS, and step helpers.
#[derive(Clone, Copy)]
pub(super) struct IpoptStateView<'a> {
    pub(super) x: &'a [f64],
    pub(super) s: &'a [f64],
    pub(super) grad: &'a [f64],
    pub(super) jt_y: &'a [f64],
    pub(super) h: &'a [f64],
    pub(super) g: &'a [f64],
    pub(super) y_g: &'a [f64],
    pub(super) z_l: &'a [f64],
    pub(super) z_u: &'a [f64],
}

/// Borrowed primal-dual search direction slices.
#[derive(Clone, Copy)]
pub(super) struct IpoptStepView<'a> {
    pub(super) dx: &'a [f64],
    pub(super) ds: &'a [f64],
    pub(super) dy_g: &'a [f64],
    pub(super) dz_l: &'a [f64],
    pub(super) dz_u: &'a [f64],
}

/// Mutable output buffers for recovering primal-dual search directions from the condensed KKT solve.
pub(super) struct IpoptStepMut<'a> {
    pub(super) dx: &'a mut [f64],
    pub(super) dy_h: &'a mut [f64],
    pub(super) dy_g: &'a mut [f64],
    pub(super) ds: &'a mut [f64],
    pub(super) dz_l: &'a mut [f64],
    pub(super) dz_u: &'a mut [f64],
}

pub(super) fn compute_ipopt_residuals(
    state: IpoptStateView<'_>,
    bounds: IpoptBoundsView<'_>,
    mu: f64,
) -> (f64, f64, f64, f64) {
    let IpoptStateView {
        x,
        s,
        grad,
        jt_y,
        h,
        g,
        y_g,
        z_l,
        z_u,
    } = state;
    let IpoptBoundsView {
        lower,
        upper,
        has_l,
        has_u,
        is_fixed,
    } = bounds;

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

pub(super) fn assemble_barrier_rhs(
    state: IpoptStateView<'_>,
    bounds: IpoptBoundsView<'_>,
    mu: f64,
    rhs: &mut [f64],
) {
    let IpoptStateView {
        x,
        grad,
        jt_y,
        h,
        g,
        y_g,
        ..
    } = state;
    let IpoptBoundsView {
        lower,
        upper,
        has_l,
        has_u,
        is_fixed,
    } = bounds;
    let n = x.len();
    let m_h = h.len();
    let m_g = g.len();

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

pub(super) fn recover_primal_dual_steps(
    sol: &[f64],
    state: IpoptStateView<'_>,
    bounds: IpoptBoundsView<'_>,
    mu: f64,
    out: IpoptStepMut<'_>,
) {
    let IpoptStateView {
        x,
        s,
        h,
        g,
        y_g,
        z_l,
        z_u,
        ..
    } = state;
    let IpoptBoundsView {
        lower,
        upper,
        has_l,
        has_u,
        is_fixed,
    } = bounds;
    let IpoptStepMut {
        dx,
        dy_h,
        dy_g,
        ds,
        dz_l,
        dz_u,
    } = out;
    let n = x.len();
    let m_h = h.len();
    let m_g = g.len();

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

pub(super) fn max_primal_step(
    x: &[f64],
    dx: &[f64],
    s: &[f64],
    ds: &[f64],
    bounds: IpoptBoundsView<'_>,
    tau: f64,
) -> f64 {
    let IpoptBoundsView {
        lower,
        upper,
        has_l,
        has_u,
        ..
    } = bounds;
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

pub(super) fn max_dual_step(
    state: IpoptStateView<'_>,
    step: IpoptStepView<'_>,
    bounds: IpoptBoundsView<'_>,
    tau: f64,
) -> f64 {
    let mut alpha = 1.0_f64;

    for j in 0..state.y_g.len() {
        if step.dy_g[j] < 0.0 {
            let cand = -tau * state.y_g[j] / step.dy_g[j];
            alpha = alpha.min(cand);
        }
    }

    for i in 0..state.z_l.len() {
        if bounds.has_l[i] && step.dz_l[i] < 0.0 {
            let cand = -tau * state.z_l[i] / step.dz_l[i];
            alpha = alpha.min(cand);
        }

        if bounds.has_u[i] && step.dz_u[i] < 0.0 {
            let cand = -tau * state.z_u[i] / step.dz_u[i];
            alpha = alpha.min(cand);
        }
    }

    alpha.clamp(0.0, 1.0)
}

pub(super) fn compute_complementarity_pair(
    state: IpoptStateView<'_>,
    step: IpoptStepView<'_>,
    bounds: IpoptBoundsView<'_>,
    ap: f64,
    ad: f64,
) -> (f64, f64) {
    let IpoptStateView {
        x,
        s,
        y_g,
        z_l,
        z_u,
        ..
    } = state;
    let IpoptStepView {
        dx,
        ds,
        dy_g,
        dz_l,
        dz_u,
    } = step;
    let IpoptBoundsView {
        lower,
        upper,
        has_l,
        has_u,
        ..
    } = bounds;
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

pub(super) fn barrier_objective(
    f_val: f64,
    x: &[f64],
    s: &[f64],
    bounds: IpoptBoundsView<'_>,
    mu: f64,
) -> f64 {
    if mu <= 0.0 {
        return f_val;
    }

    let IpoptBoundsView {
        lower,
        upper,
        has_l,
        has_u,
        ..
    } = bounds;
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

pub(super) fn barrier_directional_deriv(
    grad: &[f64],
    dx: &[f64],
    x: &[f64],
    s: &[f64],
    ds: &[f64],
    bounds: IpoptBoundsView<'_>,
    mu: f64,
) -> f64 {
    let IpoptBoundsView {
        lower,
        upper,
        has_l,
        has_u,
        ..
    } = bounds;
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
