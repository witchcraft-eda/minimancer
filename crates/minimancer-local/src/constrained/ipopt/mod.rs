//! `IPOPT`-class Sparse & Dense Primal-Dual Interior-Point NLP Solver.
//!
//! Solves smooth general constrained nonlinear programs:
//!
//! $$\min_{x \in \mathbb{R}^n} f(x) \quad \text{s.t.} \quad
//!   h(x) = 0, \quad g(x) \le 0, \quad l \le x \le u$$

mod helpers;
mod kkt;

use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    AdjointEvalStats, AdjointToConstrainedProblem, Bounds, ConstrainedProblem,
    MultiOutputAdjointProblem, Result, SparseConstrainedProblem, SparseEntry, StopSignal,
    TerminationReason,
};

pub use kkt::SparseKktWorkspace;

use self::helpers::{
    IpoptBoundsView, IpoptFilter, IpoptStateView, IpoptStepMut, IpoptStepView,
    assemble_barrier_rhs, barrier_directional_deriv, barrier_objective,
    compute_complementarity_pair, compute_ipopt_residuals, compute_jt_y, constraint_violation_l1,
    eval_fd_lagrangian_hessian, max_dual_step, max_primal_step, recover_primal_dual_steps,
};
use self::kkt::{KktEngine, KktSystemData, factor_with_inertia_correction};
use super::{
    ConstrainedResult, DenseKktView, compute_dense_kkt, eval_eq_jac, eval_ineq_jac, eval_obj_grad,
    eval_obj_grad_fd_only, powell_bfgs_update, validate_x0,
};

/// Lagrangian Hessian strategy for dense [`ConstrainedProblem`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HessianApproximation {
    /// Use exact analytical Lagrangian Hessian when `problem.has_lagrangian_hessian()`,
    /// otherwise Powell-damped BFGS.
    Auto,
    /// Force Powell-damped BFGS approximation even if an exact Hessian exists.
    Bfgs,
    /// Approximate the Lagrangian Hessian via central finite differences of $\nabla_x \mathcal{L}$
    /// (accurate for small dense problems without analytical Hessians).
    FiniteDifference,
}

/// Configuration options for [`InteriorPointSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InteriorPointOptions {
    /// Target KKT optimality tolerance $\max(\text{primal}, \text{dual}, \text{comp}) \le \text{kkt\_tol}$ (default `1e-9`).
    pub kkt_tol: f64,
    /// Maximum interior-point iterations (default `300`).
    pub max_iterations: usize,
    /// Initial log-barrier parameter $\mu_0 > 0$ (default `0.1`).
    pub initial_mu: f64,
    /// Minimum barrier parameter floor (default `1e-12`).
    pub min_mu: f64,
    /// Monotone barrier reduction factor $\kappa_\mu \in (0, 1)$ (default `0.2`).
    pub mu_linear_decrease_factor: f64,
    /// Superlinear barrier reduction exponent $\theta_\mu \in (1, 2)$ (default `1.5`).
    pub mu_superlinear_decrease_power: f64,
    /// Fraction-to-the-boundary floor $\tau_{\min} \in (0.9, 1)$ (default `0.995`).
    pub tau_min: f64,
    /// Enable Mehrotra affine-probing predictor–corrector acceleration on sparse/exact-Hessian steps (default `true`).
    pub use_mehrotra: bool,
    /// Enable Second-Order Correction (SOC) against the Maratos effect (default `true`).
    pub use_soc: bool,
    /// Hessian approximation policy for dense [`ConstrainedProblem`]s (default `Auto`).
    pub hessian_approximation: HessianApproximation,
}

impl Default for InteriorPointOptions {
    fn default() -> Self {
        Self {
            kkt_tol: 1e-9,
            max_iterations: 300,
            initial_mu: 0.1,
            min_mu: 1e-12,
            mu_linear_decrease_factor: 0.2,
            mu_superlinear_decrease_power: 1.5,
            tau_min: 0.995,
            use_mehrotra: true,
            use_soc: true,
            hessian_approximation: HessianApproximation::Auto,
        }
    }
}

/// `IPOPT`-class sparse & dense primal-dual interior-point nonlinear optimizer.
#[derive(Clone, Copy, Debug)]
pub struct InteriorPointSolver {
    options: InteriorPointOptions,
}

impl InteriorPointSolver {
    /// Create a new [`InteriorPointSolver`] with the given [`InteriorPointOptions`].
    #[inline]
    #[must_use]
    pub const fn new(options: InteriorPointOptions) -> Self {
        Self { options }
    }

    /// Solve a large-scale [`SparseConstrainedProblem`] with exact sparse
    /// Jacobian and Lagrangian Hessian patterns (using zero-allocation
    /// `gemmstone-sparse` `SparseLdlt` under the `sparse` feature!).
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, or numerical failures.
    pub fn solve_sparse<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: SparseConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        validate_x0(n, x0)?;

        let bounds = problem.bounds();
        let jac_pat = problem.jacobian_pattern();
        let hess_pat = problem.hessian_lower_pattern();

        let mut engine = KktEngine::new(n, m_h, m_g, hess_pat, jac_pat)?;

        self.run_interior_point_core(
            n,
            m_h,
            m_g,
            bounds,
            x0,
            stop,
            &mut engine,
            hess_pat,
            jac_pat,
            true,
            |x, grad, h, g| {
                let f = problem.eval_objective_and_grad(x, grad)?;
                problem.eval_constraints(x, h, g)?;
                Ok(f)
            },
            |x, jv| problem.eval_jacobian_values(x, jv),
            |x, obj_f, lh, lg, hv| problem.eval_hessian_values(x, obj_f, lh, lg, hv),
        )
    }

    /// Solve a [`MultiOutputAdjointProblem`] directly as a constrained nonlinear
    /// program (`outputs[0]` = objective, next `num_equalities` = $h(x) = 0$,
    /// remaining `num_inequalities` = $g(x) \le 0$) using exact adjoint
    /// gradients and constraint Jacobians with zero finite-difference fallback
    /// (under default [`HessianApproximation::Auto`] or
    /// [`HessianApproximation::Bfgs`]), returning exact [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects mismatched output counts, invalid starting points, or numerical
    /// failures.
    pub fn solve_adjoint<P, S>(
        &self,
        problem: &P,
        num_equalities: usize,
        num_inequalities: usize,
        x0: &[f64],
        stop: &S,
    ) -> Result<(ConstrainedResult, AdjointEvalStats)>
    where
        P: MultiOutputAdjointProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let adapter = AdjointToConstrainedProblem::new(problem, num_equalities, num_inequalities)?;
        let result = self.solve(&adapter, x0, stop)?;

        Ok((result, adapter.stats()))
    }

    /// Solve a dense [`ConstrainedProblem`] (automatically using analytical
    /// derivatives and exact Lagrangian Hessian when supplied, or central FD
    /// and Powell-damped BFGS / FD Hessian otherwise!).
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, or numerical failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: ConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        validate_x0(n, x0)?;

        let m = m_h + m_g;
        let bounds = problem.bounds();

        // Full lower-triangular dense Hessian pattern and full m x n Jacobian pattern.
        let mut hess_pat = Vec::with_capacity(n * (n + 1) / 2);

        for r in 0..n {
            for c in 0..=r {
                hess_pat.push(SparseEntry::new(r, c));
            }
        }

        let mut jac_pat = Vec::with_capacity(m * n);

        for r in 0..m {
            for c in 0..n {
                jac_pat.push(SparseEntry::new(r, c));
            }
        }

        let mut engine = KktEngine::new(n, m_h, m_g, &hess_pat, &jac_pat)?;

        let use_exact_hess = match self.options.hessian_approximation {
            HessianApproximation::Auto => problem.has_lagrangian_hessian(),
            HessianApproximation::Bfgs | HessianApproximation::FiniteDifference => false,
        };
        let use_fd_hess = !use_exact_hess
            && matches!(
                self.options.hessian_approximation,
                HessianApproximation::FiniteDifference
            );

        let eval_counter = Cell::new(0_usize);
        let grad_counter = Cell::new(0_usize);
        let mut full_hess = vec![0.0_f64; n * n];
        let mut jh_buf = vec![0.0_f64; m_h * n];
        let mut jg_buf = vec![0.0_f64; m_g * n];

        let analytic_derivs = problem.has_analytic_derivatives();

        let mut res = self.run_interior_point_core(
            n,
            m_h,
            m_g,
            bounds,
            x0,
            stop,
            &mut engine,
            &hess_pat,
            &jac_pat,
            use_exact_hess || use_fd_hess,
            |x, grad, h, g| {
                let mut ec = eval_counter.get();
                let mut gc = grad_counter.get();

                let val = if analytic_derivs {
                    ec += 1;
                    gc += 1;
                    problem.eval_all_values_and_obj_grad(x, grad, h, g)?
                } else {
                    let f0 = problem.eval_all_values(x, h, g)?;
                    ec += 1;
                    eval_obj_grad_fd_only(problem, x, grad, &mut ec, &mut gc)?;
                    f0
                };

                eval_counter.set(ec);
                grad_counter.set(gc);
                Ok(val)
            },
            |x, jv| {
                if analytic_derivs {
                    if m_h > 0 || m_g > 0 {
                        problem.eval_constraint_jacobians(x, &mut jh_buf, &mut jg_buf)?;
                    }
                } else {
                    let mut ec = eval_counter.get();
                    eval_eq_jac(problem, x, &mut jh_buf, &mut ec)?;
                    eval_ineq_jac(problem, x, &mut jg_buf, &mut ec)?;
                    eval_counter.set(ec);
                }

                for i in 0..m_h {
                    let dst = &mut jv[i * n..(i + 1) * n];
                    dst.copy_from_slice(&jh_buf[i * n..(i + 1) * n]);
                }

                for i in 0..m_g {
                    let dst = &mut jv[(m_h + i) * n..(m_h + i + 1) * n];
                    dst.copy_from_slice(&jg_buf[i * n..(i + 1) * n]);
                }

                Ok(())
            },
            |x, obj_f, lh, lg, hv| {
                if use_exact_hess {
                    problem.eval_lagrangian_hessian(x, obj_f, lg, lh, &mut full_hess)?;
                } else if use_fd_hess {
                    let mut ec = eval_counter.get();
                    eval_fd_lagrangian_hessian(problem, x, obj_f, lh, lg, &mut full_hess, &mut ec)?;
                    eval_counter.set(ec);
                } else {
                    // Identity placeholder; BFGS Hessian is managed directly inside the core loop!
                    full_hess.fill(0.0);

                    for i in 0..n {
                        full_hess[i * n + i] = 1.0;
                    }
                }

                let mut k = 0_usize;

                for r in 0..n {
                    for c in 0..=r {
                        hv[k] = full_hess[r * n + c];
                        k += 1;
                    }
                }

                Ok(())
            },
        )?;

        // Recompute exact dense unscaled KKT residuals for the returned summary.
        let mut g_final = vec![0.0_f64; m_g];
        let mut h_final = vec![0.0_f64; m_h];
        let mut grad_final = vec![0.0_f64; n];
        let mut ec = eval_counter.get();
        let mut gc = grad_counter.get();

        if analytic_derivs {
            ec += 1;
            gc += 1;
            let _ = problem.eval_all_values_and_obj_grad(
                &res.x,
                &mut grad_final,
                &mut h_final,
                &mut g_final,
            );

            if m_h > 0 || m_g > 0 {
                let _ = problem.eval_constraint_jacobians(&res.x, &mut jh_buf, &mut jg_buf);
            }
        } else {
            let _ = eval_obj_grad(problem, &res.x, &mut grad_final, &mut ec, &mut gc);

            if m_h > 0 {
                let _ = problem.eval_equalities(&res.x, &mut h_final);
                let _ = eval_eq_jac(problem, &res.x, &mut jh_buf, &mut ec);
            }

            if m_g > 0 {
                let _ = problem.eval_inequalities(&res.x, &mut g_final);
                let _ = eval_ineq_jac(problem, &res.x, &mut jg_buf, &mut ec);
            }
        }

        let (p_feas, d_feas, comp) = compute_dense_kkt(DenseKktView {
            x: &res.x,
            grad: &grad_final,
            h: &h_final,
            g: &g_final,
            jh: &jh_buf,
            jg: &jg_buf,
            lambda_h: &res.lambda_h,
            lambda_g: &res.lambda_g,
            z_l: &res.z_lower,
            z_u: &res.z_upper,
            bounds,
        });
        res.primal_feasibility = p_feas;
        res.dual_feasibility = d_feas;
        res.complementarity = comp;
        res.kkt_residual = p_feas.max(d_feas).max(comp);
        res.evaluations = res.evaluations.max(ec);
        res.gradient_evaluations = res.gradient_evaluations.max(gc);

        Ok(res)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_interior_point_core<S, FO, FJ, FH>(
        &self,
        n: usize,
        m_h: usize,
        m_g: usize,
        bounds: Option<&Bounds>,
        x0: &[f64],
        stop: &S,
        engine: &mut KktEngine,
        hess_pat: &[SparseEntry],
        jac_pat: &[SparseEntry],
        exact_hessian: bool,
        mut eval_obj_grad_and_cons: FO,
        mut eval_jac: FJ,
        mut eval_hess: FH,
    ) -> Result<ConstrainedResult>
    where
        S: StopSignal + ?Sized,
        FO: FnMut(&[f64], &mut [f64], &mut [f64], &mut [f64]) -> Result<f64>,
        FJ: FnMut(&[f64], &mut [f64]) -> Result<()>,
        FH: FnMut(&[f64], f64, &[f64], &[f64], &mut [f64]) -> Result<()>,
    {
        let m = m_h + m_g;
        let kkt_dim = n + m;
        let kkt_tol = self.options.kkt_tol.max(1e-14);

        // Identify finite box bounds & fixed variables.
        let mut has_l = vec![false; n];
        let mut has_u = vec![false; n];
        let mut is_fixed = vec![false; n];
        let mut lower = vec![f64::NEG_INFINITY; n];
        let mut upper = vec![f64::INFINITY; n];

        if let Some(b) = bounds {
            let lo = b.lower();
            let hi = b.upper();

            for i in 0..n {
                lower[i] = lo[i];
                upper[i] = hi[i];

                if lo[i].is_finite() && hi[i].is_finite() && (hi[i] - lo[i]).abs() <= 1e-14 {
                    is_fixed[i] = true;
                } else {
                    has_l[i] = lo[i].is_finite();
                    has_u[i] = hi[i].is_finite();
                }
            }
        }

        // 1. Push initial x strictly inside finite box bounds (IPOPT Section 3.6).
        let mut x = x0.to_vec();

        for i in 0..n {
            if is_fixed[i] {
                x[i] = lower[i];
            } else if has_l[i] && has_u[i] {
                let width = upper[i] - lower[i];
                let margin = (0.01 * width)
                    .min(0.01 * lower[i].abs().max(1.0))
                    .min(0.01 * upper[i].abs().max(1.0))
                    .max(1e-8 * width);
                x[i] = x[i].clamp(lower[i] + margin, upper[i] - margin);
            } else if has_l[i] {
                let margin = (0.01 * lower[i].abs().max(1.0)).max(1e-4);

                if x[i] < lower[i] + margin {
                    x[i] = lower[i] + margin;
                }
            } else if has_u[i] {
                let margin = (0.01 * upper[i].abs().max(1.0)).max(1e-4);

                if x[i] > upper[i] - margin {
                    x[i] = upper[i] - margin;
                }
            }
        }

        // Reusable evaluation and KKT buffers (pre-allocated ONCE!).
        let mut grad = vec![0.0_f64; n];
        let mut h = vec![0.0_f64; m_h];
        let mut g = vec![0.0_f64; m_g];
        let mut jac_vals = vec![0.0_f64; jac_pat.len()];
        let mut hess_vals = vec![0.0_f64; hess_pat.len()];
        let mut primal_diag = vec![0.0_f64; n];
        let mut dual_diag = vec![0.0_f64; m];
        let mut rhs = vec![0.0_f64; kkt_dim];
        let mut rhs_work = vec![0.0_f64; kkt_dim];
        let mut jt_y = vec![0.0_f64; n];

        let mut x_trial = vec![0.0_f64; n];
        let mut s_trial = vec![0.0_f64; m_g];
        let mut h_trial = vec![0.0_f64; m_h];
        let mut g_trial = vec![0.0_f64; m_g];
        let mut grad_trial = vec![0.0_f64; n];

        let mut dx = vec![0.0_f64; n];
        let mut dy_h = vec![0.0_f64; m_h];
        let mut dy_g = vec![0.0_f64; m_g];
        let mut ds = vec![0.0_f64; m_g];
        let mut dz_l = vec![0.0_f64; n];
        let mut dz_u = vec![0.0_f64; n];

        let mut dx_c = vec![0.0_f64; n];
        let mut dy_h_c = vec![0.0_f64; m_h];
        let mut dy_g_c = vec![0.0_f64; m_g];
        let mut ds_c = vec![0.0_f64; m_g];
        let mut dz_l_c = vec![0.0_f64; n];
        let mut dz_u_c = vec![0.0_f64; n];
        let mut rhs_soc = vec![0.0_f64; kkt_dim];
        let mut dx_soc = vec![0.0_f64; n];
        let mut ds_soc = vec![0.0_f64; m_g];

        // Dense BFGS matrix (only populated when `!exact_hessian`).
        let mut bfgs_b: Vec<f64> = if exact_hessian {
            Vec::new()
        } else {
            let mut b = vec![0.0_f64; n * n];

            for i in 0..n {
                b[i * n + i] = 1.0;
            }

            b
        };
        let mut prev_x = vec![0.0_f64; n];
        let mut prev_grad = vec![0.0_f64; n];
        let mut prev_jac_vals = vec![0.0_f64; jac_pat.len()];
        let mut have_prev_bfgs = false;

        let mut f_val = eval_obj_grad_and_cons(&x, &mut grad, &mut h, &mut g)?;
        eval_jac(&x, &mut jac_vals)?;
        let mut evaluations = 1_usize;
        let mut grad_evaluations = 1_usize;

        // Initialize slacks s > 0 and dual multipliers.
        let mut s = vec![0.0_f64; m_g];

        for j in 0..m_g {
            s[j] = if g[j] < -1e-2 {
                -g[j]
            } else {
                1.0_f64.max(0.1 * g[j].abs())
            };
        }

        let mut y_h = vec![0.0_f64; m_h];
        let mut y_g = vec![1.0_f64; m_g];
        let mut z_l = vec![0.0_f64; n];
        let mut z_u = vec![0.0_f64; n];

        for i in 0..n {
            if has_l[i] {
                z_l[i] = 1.0;
            }

            if has_u[i] {
                z_u[i] = 1.0;
            }
        }

        let has_ineq_or_bounds = m_g > 0 || has_l.iter().any(|&b| b) || has_u.iter().any(|&b| b);
        let mut mu = if has_ineq_or_bounds {
            self.options.initial_mu.max(1e-6)
        } else {
            0.0
        };

        // Least-squares initialization for equality multipliers y_h when m_h > 0.
        if m_h > 0 {
            hess_vals.fill(0.0);
            primal_diag.fill(1.0);
            dual_diag.fill(0.0);

            if engine
                .stamp_and_factor(
                    KktSystemData {
                        hess_pat,
                        hess_vals: &hess_vals,
                        jac_pat,
                        jac_vals: &jac_vals,
                        primal_diag: &primal_diag,
                        dual_diag: &dual_diag,
                    },
                    0.0,
                    1e-8,
                )
                .is_ok()
            {
                for i in 0..n {
                    rhs[i] = -(grad[i] - z_l[i] + z_u[i]);
                }

                for i in 0..m {
                    rhs[n + i] = 0.0;
                }

                if engine.solve_in_place(&mut rhs).is_ok() {
                    let y_inf = rhs[n..(n + m_h)]
                        .iter()
                        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

                    if y_inf.is_finite() && y_inf <= 1e3 {
                        y_h.copy_from_slice(&rhs[n..(n + m_h)]);
                    }
                }
            }
        }

        let theta_0 = constraint_violation_l1(&h, &g, &s);
        let mut filter = IpoptFilter::new(theta_0);
        let mut last_delta_w = 0.0_f64;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut iterations = 0_usize;

        for iter in 0..self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            iterations = iter;

            let bounds_view = IpoptBoundsView {
                lower: &lower,
                upper: &upper,
                has_l: &has_l,
                has_u: &has_u,
                is_fixed: &is_fixed,
            };

            // Compute J^T y into `jt_y` (0 allocs!).
            compute_jt_y(jac_pat, &jac_vals, m_h, &y_h, &y_g, &mut jt_y);

            let state_view = IpoptStateView {
                x: &x,
                s: &s,
                grad: &grad,
                jt_y: &jt_y,
                h: &h,
                g: &g,
                y_g: &y_g,
                z_l: &z_l,
                z_u: &z_u,
            };

            // Evaluate unscaled NLP KKT residuals (E_0) and barrier KKT residuals (E_mu).
            let (p_feas, d_feas, comp_0, e_mu) =
                compute_ipopt_residuals(state_view, bounds_view, mu);
            let kkt_0 = p_feas.max(d_feas).max(comp_0);

            if kkt_0 <= kkt_tol {
                termination = TerminationReason::Converged;
                break;
            }

            // Update barrier parameter mu whenever barrier subproblem is sufficiently solved!
            if has_ineq_or_bounds {
                let mut mu_updated = false;

                while mu > self.options.min_mu && e_mu <= 10.0 * mu {
                    let next_mu = (self.options.mu_linear_decrease_factor * mu)
                        .min(mu.powf(self.options.mu_superlinear_decrease_power))
                        .max(kkt_tol * 0.05)
                        .max(self.options.min_mu);

                    if (next_mu - mu).abs() <= 1e-18 {
                        break;
                    }

                    mu = next_mu;
                    mu_updated = true;

                    let (_, _, _, new_emu) = compute_ipopt_residuals(state_view, bounds_view, mu);

                    if new_emu > 10.0 * mu {
                        break;
                    }
                }

                if mu_updated {
                    filter.clear();
                }
            }

            // Evaluate (or stamp BFGS) Lagrangian Hessian.
            if exact_hessian {
                eval_hess(&x, 1.0, &y_h, &y_g, &mut hess_vals)?;
            } else {
                let mut k = 0_usize;

                for r in 0..n {
                    for c in 0..=r {
                        hess_vals[k] = bfgs_b[r * n + c];
                        k += 1;
                    }
                }
            }

            // Assemble barrier diagonal terms Sigma_x and Sigma_s^{-1}.
            for i in 0..n {
                if is_fixed[i] {
                    primal_diag[i] = 1e30;
                    continue;
                }

                let mut diag = 0.0_f64;

                if has_l[i] {
                    diag += z_l[i] / (x[i] - lower[i]).max(1e-16);
                }

                if has_u[i] {
                    diag += z_u[i] / (upper[i] - x[i]).max(1e-16);
                }

                primal_diag[i] = diag.min(1e20);
            }

            for slot in dual_diag.iter_mut().take(m_h) {
                *slot = 0.0;
            }

            for j in 0..m_g {
                dual_diag[m_h + j] = (s[j] / y_g[j].max(1e-16)).clamp(1e-16, 1e20);
            }

            // Factor KKT with Wächter–Biegler Algorithm IC inertia correction!
            let (delta_w_used, _delta_c_used) = factor_with_inertia_correction(
                engine,
                (n, m),
                mu,
                last_delta_w,
                KktSystemData {
                    hess_pat,
                    hess_vals: &hess_vals,
                    jac_pat,
                    jac_vals: &jac_vals,
                    primal_diag: &primal_diag,
                    dual_diag: &dual_diag,
                },
            )?;

            if delta_w_used > 0.0 {
                last_delta_w = delta_w_used;
            }

            // Assemble condensed primal-dual barrier RHS.
            assemble_barrier_rhs(state_view, bounds_view, mu, &mut rhs);

            // Optional Mehrotra predictor-corrector acceleration when exact Hessian
            // is available and barrier constraints exist!
            let mut used_mehrotra = false;

            if self.options.use_mehrotra && has_ineq_or_bounds && exact_hessian && p_feas < 1e-1 {
                // 1. Solve affine predictor (mu = 0) reusing the ALREADY-FACTORED KKT matrix!
                assemble_barrier_rhs(state_view, bounds_view, 0.0, &mut rhs_work);

                if engine.solve_in_place(&mut rhs_work).is_ok() {
                    recover_primal_dual_steps(
                        &rhs_work,
                        state_view,
                        bounds_view,
                        0.0,
                        IpoptStepMut {
                            dx: &mut dx,
                            dy_h: &mut dy_h,
                            dy_g: &mut dy_g,
                            ds: &mut ds,
                            dz_l: &mut dz_l,
                            dz_u: &mut dz_u,
                        },
                    );

                    let step_view = IpoptStepView {
                        dx: &dx,
                        ds: &ds,
                        dy_g: &dy_g,
                        dz_l: &dz_l,
                        dz_u: &dz_u,
                    };
                    let ap_aff = max_primal_step(&x, &dx, &s, &ds, bounds_view, 1.0);
                    let ad_aff = max_dual_step(state_view, step_view, bounds_view, 1.0);
                    let (mu_cur, mu_aff) = compute_complementarity_pair(
                        state_view,
                        step_view,
                        bounds_view,
                        ap_aff,
                        ad_aff,
                    );

                    if mu_cur > 1e-16 && mu_aff.is_finite() {
                        let sigma = (mu_aff / mu_cur).clamp(0.0, 1.0).powi(3).clamp(1e-4, 0.5);
                        let mu_meh = (sigma * mu_cur).min(mu).max(kkt_tol * 0.05);

                        // Assemble Mehrotra predictor-corrector RHS with 2nd-order cross terms.
                        assemble_barrier_rhs(state_view, bounds_view, mu_meh, &mut rhs_work);

                        for i in 0..n {
                            if is_fixed[i] {
                                rhs_work[i] = 0.0;
                                continue;
                            }

                            if has_l[i] {
                                rhs_work[i] -= (dx[i] * dz_l[i]) / (x[i] - lower[i]).max(1e-16);
                            }

                            if has_u[i] {
                                rhs_work[i] -= (dx[i] * dz_u[i]) / (upper[i] - x[i]).max(1e-16);
                            }
                        }

                        for j in 0..m_g {
                            rhs_work[n + m_h + j] += (ds[j] * dy_g[j]) / y_g[j].max(1e-16);
                        }

                        if engine.solve_in_place(&mut rhs_work).is_ok() {
                            // Recover corrector steps including cross terms (zero heap allocs!).
                            dz_l_c.fill(0.0);
                            dz_u_c.fill(0.0);

                            for i in 0..n {
                                dx_c[i] = if is_fixed[i] { 0.0 } else { rhs_work[i] };

                                if has_l[i] {
                                    let xl = (x[i] - lower[i]).max(1e-16);
                                    dz_l_c[i] =
                                        (mu_meh - dx[i] * dz_l[i] - z_l[i] * dx_c[i]) / xl - z_l[i];
                                }

                                if has_u[i] {
                                    let ux = (upper[i] - x[i]).max(1e-16);
                                    dz_u_c[i] =
                                        (mu_meh + dx[i] * dz_u[i] + z_u[i] * dx_c[i]) / ux - z_u[i];
                                }
                            }

                            dy_h_c.copy_from_slice(&rhs_work[n..(n + m_h)]);

                            for j in 0..m_g {
                                dy_g_c[j] = rhs_work[n + m_h + j];
                                let yg = y_g[j].max(1e-16);
                                ds_c[j] = (mu_meh - ds[j] * dy_g[j] - s[j] * dy_g_c[j]) / yg - s[j];
                            }

                            if dx_c.iter().all(|v| v.is_finite())
                                && ds_c.iter().all(|v| v.is_finite())
                            {
                                dx.copy_from_slice(&dx_c);
                                dy_h.copy_from_slice(&dy_h_c);
                                dy_g.copy_from_slice(&dy_g_c);
                                ds.copy_from_slice(&ds_c);
                                dz_l.copy_from_slice(&dz_l_c);
                                dz_u.copy_from_slice(&dz_u_c);
                                used_mehrotra = true;
                            }
                        }
                    }
                }
            }

            // Standard monotone barrier step if Mehrotra was skipped or produced non-finite values.
            if !used_mehrotra {
                rhs_work.copy_from_slice(&rhs);
                engine.solve_in_place(&mut rhs_work)?;
                recover_primal_dual_steps(
                    &rhs_work,
                    state_view,
                    bounds_view,
                    mu,
                    IpoptStepMut {
                        dx: &mut dx,
                        dy_h: &mut dy_h,
                        dy_g: &mut dy_g,
                        ds: &mut ds,
                        dz_l: &mut dz_l,
                        dz_u: &mut dz_u,
                    },
                );
            }

            // Fraction-to-the-boundary step lengths.
            let tau = self.options.tau_min.max(1.0 - mu);
            let mut alpha_p_max = max_primal_step(&x, &dx, &s, &ds, bounds_view, tau);
            let mut alpha_d = max_dual_step(
                state_view,
                IpoptStepView {
                    dx: &dx,
                    ds: &ds,
                    dy_g: &dy_g,
                    dz_l: &dz_l,
                    dz_u: &dz_u,
                },
                bounds_view,
                tau,
            );

            // If Mehrotra step is very short, retry with pure monotone barrier step!
            if used_mehrotra && alpha_p_max < 0.1 {
                rhs_work.copy_from_slice(&rhs);
                engine.solve_in_place(&mut rhs_work)?;
                recover_primal_dual_steps(
                    &rhs_work,
                    state_view,
                    bounds_view,
                    mu,
                    IpoptStepMut {
                        dx: &mut dx,
                        dy_h: &mut dy_h,
                        dy_g: &mut dy_g,
                        ds: &mut ds,
                        dz_l: &mut dz_l,
                        dz_u: &mut dz_u,
                    },
                );
                alpha_p_max = max_primal_step(&x, &dx, &s, &ds, bounds_view, tau);
                alpha_d = max_dual_step(
                    state_view,
                    IpoptStepView {
                        dx: &dx,
                        ds: &ds,
                        dy_g: &dy_g,
                        dz_l: &dz_l,
                        dz_u: &dz_u,
                    },
                    bounds_view,
                    tau,
                );
            }

            let theta_cur = constraint_violation_l1(&h, &g, &s);
            let phi_cur = barrier_objective(f_val, &x, &s, bounds_view, mu);
            let d_phi = barrier_directional_deriv(&grad, &dx, &x, &s, &ds, bounds_view, mu);

            // Filter backtracking line search (+ Second-Order Correction on curved constraints!).
            let mut alpha_p = alpha_p_max;
            let mut accepted = false;
            let mut f_new = f_val;
            let mut tried_soc = false;

            for _ls in 0..24 {
                for i in 0..n {
                    x_trial[i] = if is_fixed[i] {
                        lower[i]
                    } else {
                        x[i] + alpha_p * dx[i]
                    };
                }

                for j in 0..m_g {
                    s_trial[j] = s[j] + alpha_p * ds[j];
                }

                // Verify strict interiority before evaluating nonlinear objective/constraints.
                let interior = s_trial.iter().all(|&sv| sv > 0.0 && sv.is_finite())
                    && (0..n).all(|i| {
                        (!has_l[i] || x_trial[i] > lower[i]) && (!has_u[i] || x_trial[i] < upper[i])
                    });

                if !interior {
                    alpha_p *= 0.5;
                    continue;
                }

                let eval_ok = match eval_obj_grad_and_cons(
                    &x_trial,
                    &mut grad_trial,
                    &mut h_trial,
                    &mut g_trial,
                ) {
                    Ok(fv)
                        if fv.is_finite()
                            && grad_trial.iter().all(|v| v.is_finite())
                            && h_trial.iter().all(|v| v.is_finite())
                            && g_trial.iter().all(|v| v.is_finite()) =>
                    {
                        evaluations += 1;
                        grad_evaluations += 1;
                        f_new = fv;
                        true
                    }
                    _ => false,
                };

                if !eval_ok {
                    alpha_p *= 0.5;
                    continue;
                }

                let theta_new = constraint_violation_l1(&h_trial, &g_trial, &s_trial);
                let phi_new = barrier_objective(f_new, &x_trial, &s_trial, bounds_view, mu);

                // Check Wächter–Biegler filter + switching Armijo condition!
                let switching = theta_cur <= filter.theta_min
                    && d_phi < 0.0
                    && alpha_p * (-d_phi).powf(2.3) > 1e-4 * theta_cur.powf(1.1);

                let step_ok = if !filter.is_acceptable(theta_new, phi_new) {
                    false
                } else if switching {
                    phi_new <= phi_cur + 1e-4 * alpha_p * d_phi
                } else {
                    theta_new <= (1.0 - 1e-5) * theta_cur || phi_new <= phi_cur - 1e-5 * theta_cur
                };

                if step_ok {
                    if !switching {
                        filter.add(theta_cur, phi_cur);
                    }

                    accepted = true;
                    break;
                }

                // Second-Order Correction (SOC) on first rejected full step if infeasibility grew!
                if self.options.use_soc
                    && !tried_soc
                    && m > 0
                    && (alpha_p - alpha_p_max).abs() <= 1e-12
                    && theta_new > theta_cur
                {
                    tried_soc = true;
                    rhs_soc.copy_from_slice(&rhs);

                    for i in 0..m_h {
                        rhs_soc[n + i] = -(alpha_p * h[i] + h_trial[i]);
                    }

                    for j in 0..m_g {
                        let c_soc = alpha_p * (g[j] + s[j]) + (g_trial[j] + s_trial[j]);
                        rhs_soc[n + m_h + j] = -(c_soc - s[j] + mu / y_g[j].max(1e-16));
                    }

                    if engine.solve_in_place(&mut rhs_soc).is_ok() {
                        for i in 0..n {
                            dx_soc[i] = if is_fixed[i] { 0.0 } else { rhs_soc[i] };
                        }

                        for j in 0..m_g {
                            let yg = y_g[j].max(1e-16);
                            let dyg_s = rhs_soc[n + m_h + j];
                            ds_soc[j] = (mu - s[j] * dyg_s) / yg - s[j];
                        }

                        let a_soc = max_primal_step(&x, &dx_soc, &s, &ds_soc, bounds_view, tau);

                        if a_soc > 0.25 {
                            for i in 0..n {
                                x_trial[i] = if is_fixed[i] {
                                    lower[i]
                                } else {
                                    x[i] + a_soc * dx_soc[i]
                                };
                            }

                            for j in 0..m_g {
                                s_trial[j] = s[j] + a_soc * ds_soc[j];
                            }

                            if let Ok(fv) = eval_obj_grad_and_cons(
                                &x_trial,
                                &mut grad_trial,
                                &mut h_trial,
                                &mut g_trial,
                            ) && fv.is_finite()
                                && grad_trial.iter().all(|v| v.is_finite())
                                && h_trial.iter().all(|v| v.is_finite())
                                && g_trial.iter().all(|v| v.is_finite())
                            {
                                evaluations += 1;
                                grad_evaluations += 1;
                                let t_soc = constraint_violation_l1(&h_trial, &g_trial, &s_trial);
                                let p_soc =
                                    barrier_objective(fv, &x_trial, &s_trial, bounds_view, mu);

                                if filter.is_acceptable(t_soc, p_soc)
                                    && (t_soc <= (1.0 - 1e-5) * theta_cur
                                        || p_soc <= phi_cur - 1e-5 * theta_cur)
                                {
                                    f_new = fv;
                                    accepted = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                alpha_p *= 0.5;
            }

            if !accepted {
                // Fallback: clear filter once and take a small safeguarded step (or terminate if tiny).
                filter.clear();
                let step_norm = dx
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                    .max(ds.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())));

                if step_norm <= 1e-13 {
                    termination = TerminationReason::StepTolerance;
                    break;
                }

                let a_fb = (alpha_p_max * 0.25).min(0.25);

                for i in 0..n {
                    x_trial[i] = if is_fixed[i] {
                        lower[i]
                    } else {
                        x[i] + a_fb * dx[i]
                    };
                }

                for j in 0..m_g {
                    s_trial[j] = s[j] + a_fb * ds[j];
                }

                if let Ok(fv) =
                    eval_obj_grad_and_cons(&x_trial, &mut grad_trial, &mut h_trial, &mut g_trial)
                    && fv.is_finite()
                    && grad_trial.iter().all(|v| v.is_finite())
                    && h_trial.iter().all(|v| v.is_finite())
                    && g_trial.iter().all(|v| v.is_finite())
                {
                    f_new = fv;
                    evaluations += 1;
                    grad_evaluations += 1;
                } else {
                    termination = TerminationReason::Stalled;
                    break;
                }
            }

            // Save previous state for Powell-damped BFGS update if needed.
            if !exact_hessian {
                prev_x.copy_from_slice(&x);
                prev_grad.copy_from_slice(&grad);
                prev_jac_vals.copy_from_slice(&jac_vals);
                have_prev_bfgs = true;
            }

            // Commit primal, slack, and dual updates.
            x.copy_from_slice(&x_trial);
            s.copy_from_slice(&s_trial);
            f_val = f_new;
            grad.copy_from_slice(&grad_trial);
            h.copy_from_slice(&h_trial);
            g.copy_from_slice(&g_trial);

            for i in 0..m_h {
                y_h[i] += alpha_d * dy_h[i];
            }

            for j in 0..m_g {
                y_g[j] = (y_g[j] + alpha_d * dy_g[j]).max(1e-16);

                // IPOPT dual complementarity safeguard (Section 3.9).
                if mu > 0.0 {
                    let ratio = mu / s[j].max(1e-16);
                    y_g[j] = y_g[j].clamp(ratio * 1e-10, ratio * 1e10);
                }
            }

            for i in 0..n {
                if has_l[i] {
                    z_l[i] = (z_l[i] + alpha_d * dz_l[i]).max(1e-16);

                    if mu > 0.0 {
                        let ratio = mu / (x[i] - lower[i]).max(1e-16);
                        z_l[i] = z_l[i].clamp(ratio * 1e-10, ratio * 1e10);
                    }
                }

                if has_u[i] {
                    z_u[i] = (z_u[i] + alpha_d * dz_u[i]).max(1e-16);

                    if mu > 0.0 {
                        let ratio = mu / (upper[i] - x[i]).max(1e-16);
                        z_u[i] = z_u[i].clamp(ratio * 1e-10, ratio * 1e10);
                    }
                }
            }

            eval_jac(&x, &mut jac_vals)?;

            // Update Powell-damped BFGS Lagrangian Hessian when not using exact Hessian!
            if !exact_hessian && have_prev_bfgs {
                let mut s_step = vec![0.0_f64; n];
                let mut y_lag = vec![0.0_f64; n];
                let mut jt_y_old = vec![0.0_f64; n];
                let mut jt_y_new = vec![0.0_f64; n];
                compute_jt_y(jac_pat, &prev_jac_vals, m_h, &y_h, &y_g, &mut jt_y_old);
                compute_jt_y(jac_pat, &jac_vals, m_h, &y_h, &y_g, &mut jt_y_new);

                for i in 0..n {
                    s_step[i] = x[i] - prev_x[i];
                    y_lag[i] = (grad[i] + jt_y_new[i]) - (prev_grad[i] + jt_y_old[i]);
                }

                powell_bfgs_update(&mut bfgs_b, n, &s_step, &y_lag);
            }
        }

        // Compute final unscaled KKT summary.
        compute_jt_y(jac_pat, &jac_vals, m_h, &y_h, &y_g, &mut jt_y);
        let (p_feas, d_feas, comp_0, _) = compute_ipopt_residuals(
            IpoptStateView {
                x: &x,
                s: &s,
                grad: &grad,
                jt_y: &jt_y,
                h: &h,
                g: &g,
                y_g: &y_g,
                z_l: &z_l,
                z_u: &z_u,
            },
            IpoptBoundsView {
                lower: &lower,
                upper: &upper,
                has_l: &has_l,
                has_u: &has_u,
                is_fixed: &is_fixed,
            },
            0.0,
        );

        Ok(ConstrainedResult {
            x,
            value: f_val,
            lambda_g: y_g,
            lambda_h: y_h,
            z_lower: z_l,
            z_upper: z_u,
            primal_feasibility: p_feas,
            dual_feasibility: d_feas,
            complementarity: comp_0,
            kkt_residual: p_feas.max(d_feas).max(comp_0),
            evaluations,
            gradient_evaluations: grad_evaluations,
            iterations,
            termination,
        })
    }
}
