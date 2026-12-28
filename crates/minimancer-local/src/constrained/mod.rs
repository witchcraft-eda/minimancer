//! Nonlinear constrained optimization solvers (`SqpSolver` and `InteriorPointSolver`).
//!
//! Solves general smooth nonlinear programs of the form:
//!
//! $$\min_{x \in \mathbb{R}^n} f(x) \quad \text{s.t.} \quad
//!   g(x) \le 0, \quad h(x) = 0, \quad l \le x \le u$$
//!
//! - [`SqpSolver`]: Trust-region filter-line-search Sequential Quadratic Programming
//!   with Powell-damped BFGS Lagrangian Hessian updates and elastic-relaxed convex
//!   QP subproblems (`#![no_std] + alloc`, ideal for medium-scale tightly constrained
//!   problems).
//! - [`InteriorPointSolver`]: `IPOPT`-class primal-dual interior-point solver with
//!   Wächter–Biegler filter line search, exact inertia correction, second-order
//!   correction (SOC), and zero-allocation sparse KKT `LDLᵀ` refactorization via
//!   `gemmstone-sparse` under the `sparse` feature (with a `#![no_std] + alloc`
//!   dense Bunch–Kaufman fallback).

pub mod ipopt;
mod small_qp;
mod small_sqp;
pub mod sqp;

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Bounds, ConstrainedProblem, Error, Result, TerminationReason};

pub use ipopt::{
    HessianApproximation, InteriorPointOptions, InteriorPointSolver, SparseKktWorkspace,
};
pub use sqp::{SqpOptions, SqpSolver};

/// Complete primal-dual solution and KKT certification returned by [`SqpSolver`]
/// and [`InteriorPointSolver`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConstrainedResult {
    /// Optimal primal decision vector $x^* \in \mathbb{R}^n$.
    pub x: Vec<f64>,
    /// Objective value $f(x^*)$.
    pub value: f64,
    /// Non-negative Lagrange multipliers $\lambda_g \ge 0$ for inequalities $g(x) \le 0$.
    pub lambda_g: Vec<f64>,
    /// Lagrange multipliers $\lambda_h$ for equalities $h(x) = 0$.
    pub lambda_h: Vec<f64>,
    /// Non-negative lower box-bound multipliers $z_L \ge 0$ (`0.0` where $l_i = -\infty$).
    pub z_lower: Vec<f64>,
    /// Non-negative upper box-bound multipliers $z_U \ge 0$ (`0.0` where $u_i = +\infty$).
    pub z_upper: Vec<f64>,
    /// Unscaled primal infeasibility $\max(\|h\|_\infty, \|\max(0, g)\|_\infty, \|\text{box viol}\|_\infty)$.
    pub primal_feasibility: f64,
    /// Unscaled dual stationarity residual $\|\nabla f + J_h^\top \lambda_h + J_g^\top \lambda_g - z_L + z_U\|_\infty$.
    pub dual_feasibility: f64,
    /// Unscaled complementarity residual $\max(\|\lambda_g \odot g\|_\infty, \|z_L \odot (x - l)\|_\infty, \|z_U \odot (u - x)\|_\infty)$.
    pub complementarity: f64,
    /// Overall KKT optimality residual $\max(\text{primal}, \text{dual}, \text{complementarity})$.
    pub kkt_residual: f64,
    /// Total objective/constraint evaluations performed.
    pub evaluations: usize,
    /// Total gradient/Jacobian evaluations performed.
    pub gradient_evaluations: usize,
    /// Total major solver iterations completed.
    pub iterations: usize,
    /// Reason the solver terminated.
    pub termination: TerminationReason,
}

/// Evaluate objective gradient analytically when supported, else via central finite differences.
pub(crate) fn eval_obj_grad<P: ConstrainedProblem + ?Sized>(
    problem: &P,
    x: &[f64],
    grad_out: &mut [f64],
    eval_count: &mut usize,
    grad_count: &mut usize,
) -> Result<f64> {
    if problem.has_analytic_derivatives() {
        *eval_count += 1;
        *grad_count += 1;
        return problem.eval_objective_grad(x, grad_out);
    }

    let f0 = problem.eval_objective(x)?;
    *eval_count += 1;
    eval_obj_grad_fd_only(problem, x, grad_out, eval_count, grad_count)?;

    Ok(f0)
}

/// Evaluate central-FD objective gradient when `f(x)` has already been computed.
pub(crate) fn eval_obj_grad_fd_only<P: ConstrainedProblem + ?Sized>(
    problem: &P,
    x: &[f64],
    grad_out: &mut [f64],
    eval_count: &mut usize,
    grad_count: &mut usize,
) -> Result<()> {
    let n = problem.dim();
    let mut work = x.to_vec();

    for j in 0..n {
        let h = 6.0e-6_f64 * x[j].abs().max(1.0);
        let orig = work[j];
        work[j] = orig + h;
        let fp = problem.eval_objective(&work)?;
        work[j] = orig - h;
        let fm = problem.eval_objective(&work)?;
        work[j] = orig;
        *eval_count += 2;
        grad_out[j] = (fp - fm) / (2.0 * h);
    }

    *grad_count += 1;

    Ok(())
}

/// Evaluate inequality Jacobian `m_g × n` (row-major) analytically or via central FD.
pub(crate) fn eval_ineq_jac<P: ConstrainedProblem + ?Sized>(
    problem: &P,
    x: &[f64],
    jg_out: &mut [f64],
    eval_count: &mut usize,
) -> Result<()> {
    let m_g = problem.num_inequalities();

    if m_g == 0 {
        return Ok(());
    }

    if problem.has_analytic_derivatives() {
        return problem.eval_inequality_jacobian(x, jg_out);
    }

    let n = problem.dim();
    let mut work = x.to_vec();
    let mut gp = vec![0.0_f64; m_g];
    let mut gm = vec![0.0_f64; m_g];

    for j in 0..n {
        let h = 6.0e-6_f64 * x[j].abs().max(1.0);
        let orig = work[j];
        work[j] = orig + h;
        problem.eval_inequalities(&work, &mut gp)?;
        work[j] = orig - h;
        problem.eval_inequalities(&work, &mut gm)?;
        work[j] = orig;
        *eval_count += 2;

        let inv_2h = 0.5 / h;

        for i in 0..m_g {
            jg_out[i * n + j] = (gp[i] - gm[i]) * inv_2h;
        }
    }

    Ok(())
}

/// Evaluate equality Jacobian `m_h × n` (row-major) analytically or via central FD.
pub(crate) fn eval_eq_jac<P: ConstrainedProblem + ?Sized>(
    problem: &P,
    x: &[f64],
    jh_out: &mut [f64],
    eval_count: &mut usize,
) -> Result<()> {
    let m_h = problem.num_equalities();

    if m_h == 0 {
        return Ok(());
    }

    if problem.has_analytic_derivatives() {
        return problem.eval_equality_jacobian(x, jh_out);
    }

    let n = problem.dim();
    let mut work = x.to_vec();
    let mut hp = vec![0.0_f64; m_h];
    let mut hm = vec![0.0_f64; m_h];

    for j in 0..n {
        let h = 6.0e-6_f64 * x[j].abs().max(1.0);
        let orig = work[j];
        work[j] = orig + h;
        problem.eval_equalities(&work, &mut hp)?;
        work[j] = orig - h;
        problem.eval_equalities(&work, &mut hm)?;
        work[j] = orig;
        *eval_count += 2;

        let inv_2h = 0.5 / h;

        for i in 0..m_h {
            jh_out[i * n + j] = (hp[i] - hm[i]) * inv_2h;
        }
    }

    Ok(())
}

/// Borrowed primal-dual state for dense KKT residual evaluation.
#[derive(Clone, Copy)]
pub(crate) struct DenseKktView<'a> {
    pub(crate) x: &'a [f64],
    pub(crate) grad: &'a [f64],
    pub(crate) h: &'a [f64],
    pub(crate) g: &'a [f64],
    pub(crate) jh: &'a [f64],
    pub(crate) jg: &'a [f64],
    pub(crate) lambda_h: &'a [f64],
    pub(crate) lambda_g: &'a [f64],
    pub(crate) z_l: &'a [f64],
    pub(crate) z_u: &'a [f64],
    pub(crate) bounds: Option<&'a Bounds>,
}

/// Compute unscaled `(primal_feas, dual_feas, complementarity)` KKT residuals
/// from dense gradients and Jacobians.
pub(crate) fn compute_dense_kkt(view: DenseKktView<'_>) -> (f64, f64, f64) {
    let DenseKktView {
        x,
        grad,
        h,
        g,
        jh,
        jg,
        lambda_h,
        lambda_g,
        z_l,
        z_u,
        bounds,
    } = view;

    let n = x.len();
    let m_h = h.len();
    let m_g = g.len();

    let mut primal = 0.0_f64;

    for &hv in h {
        primal = primal.max(hv.abs());
    }

    for &gv in g {
        primal = primal.max(gv.max(0.0));
    }

    if let Some(b) = bounds {
        let lo = b.lower();
        let hi = b.upper();

        for i in 0..n {
            if lo[i].is_finite() {
                primal = primal.max((lo[i] - x[i]).max(0.0));
            }

            if hi[i].is_finite() {
                primal = primal.max((x[i] - hi[i]).max(0.0));
            }
        }
    }

    let mut dual = 0.0_f64;

    for j in 0..n {
        let mut r = grad[j] - z_l[j] + z_u[j];

        for i in 0..m_h {
            r += jh[i * n + j] * lambda_h[i];
        }

        for i in 0..m_g {
            r += jg[i * n + j] * lambda_g[i];
        }

        dual = dual.max(r.abs());
    }

    let mut comp = 0.0_f64;

    for i in 0..m_g {
        comp = comp.max((lambda_g[i] * g[i]).abs());
    }

    if let Some(b) = bounds {
        let lo = b.lower();
        let hi = b.upper();

        for i in 0..n {
            if lo[i].is_finite() {
                comp = comp.max((z_l[i] * (x[i] - lo[i])).abs());
            }

            if hi[i].is_finite() {
                comp = comp.max((z_u[i] * (hi[i] - x[i])).abs());
            }
        }
    }

    (primal, dual, comp)
}

/// Powell-damped BFGS symmetric positive-definite update on a dense `n × n`
/// row-major Hessian approximation `b_mat`:
///
/// Ensures $s^\top \hat{y} \ge 0.2 \, s^\top B s$ so $B$ stays strictly SPD.
pub(crate) fn powell_bfgs_update(b_mat: &mut [f64], n: usize, s: &[f64], y: &[f64]) {
    let mut bs = vec![0.0_f64; n];
    let mut r = vec![0.0_f64; n];

    powell_bfgs_update_with_scratch(b_mat, n, s, y, &mut bs, &mut r);
}

/// Zero-allocation Powell-damped BFGS update using caller-owned scratch slices
/// `bs` and `r` of length `n`.
pub(crate) fn powell_bfgs_update_with_scratch(
    b_mat: &mut [f64],
    n: usize,
    s: &[f64],
    y: &[f64],
    bs: &mut [f64],
    r: &mut [f64],
) {
    let mut s_bs = 0.0_f64;
    let mut s_y = 0.0_f64;

    for i in 0..n {
        let mut acc = 0.0_f64;
        let row = &b_mat[i * n..(i + 1) * n];

        for j in 0..n {
            acc += row[j] * s[j];
        }

        bs[i] = acc;
        s_bs += s[i] * acc;
        s_y += s[i] * y[i];
    }

    if !s_bs.is_finite() || s_bs <= 1e-18 || !s_y.is_finite() {
        return;
    }

    let theta = if s_y >= 0.2 * s_bs {
        1.0
    } else {
        let denom = s_bs - s_y;

        if denom.abs() <= 1e-18 {
            return;
        }

        (0.8 * s_bs / denom).clamp(0.0, 1.0)
    };

    let mut s_r = 0.0_f64;

    for i in 0..n {
        let ri = theta * y[i] + (1.0 - theta) * bs[i];
        r[i] = ri;
        s_r += s[i] * ri;
    }

    if !s_r.is_finite() || s_r <= 1e-18 {
        return;
    }

    let inv_sbs = 1.0 / s_bs;
    let inv_sr = 1.0 / s_r;

    for i in 0..n {
        let bsi = bs[i];
        let ri = r[i];

        for j in 0..=i {
            let delta = (ri * r[j]) * inv_sr - (bsi * bs[j]) * inv_sbs;
            let val = b_mat[i * n + j] + delta;
            b_mat[i * n + j] = val;
            b_mat[j * n + i] = val;
        }
    }
}

/// Validate initial primal vector dimensions and finiteness.
pub(crate) fn validate_x0(n: usize, x0: &[f64]) -> Result<()> {
    if n == 0 {
        return Err(Error::InvalidParameter("problem dimension must be >= 1"));
    }

    if x0.len() != n {
        return Err(Error::DimensionMismatch {
            expected: n,
            actual: x0.len(),
        });
    }

    if !x0.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    Ok(())
}
