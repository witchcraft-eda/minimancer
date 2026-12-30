//! Matrix-free Byrd–Omojokun Composite-Step Truncated-Newton SQP
//! (`TruncatedNewtonSqp`) over [`ConstrainedHvp`].
//!
//! Scales smoothly to $P = 500\text{–}20,000+$ nonlinearly constrained variables
//! in strictly $O(n + m)$ memory and **zero warm-loop heap allocations**, without
//! ever materializing dense $n \times n$ Hessians or dense $m \times n$ Jacobians.
//!
//! Algorithm:
//! - For equality-constrained NLPs ($m_g = 0$, no finite box bounds): pure
//!   Byrd–Omojokun composite-step trust-region SQP (normal step via Steihaug–Toint
//!   CG on $\|h + J_h v\|_2^2$, least-squares multipliers via matrix-free CG,
//!   tangential step via projected Steihaug–Toint CG over `eval_lagrangian_hvp`,
//!   exact $\ell_2$ merit function with adaptive penalty and Second-Order Correction).
//! - When inequality constraints $g(x) \le 0$ or finite box bounds are present:
//!   Byrd–Hribar–Nocedal scaled-slack interior-point extension inside the exact
//!   same matrix-free composite-step framework.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{ConstrainedHvp, Error, Result, StopSignal, TerminationReason};

use super::{ConstrainedResult, validate_x0};

/// Configuration options for [`TruncatedNewtonSqp`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TruncatedNewtonSqpOptions {
    /// Target unscaled KKT optimality tolerance (default `1e-8`).
    pub kkt_tol: f64,
    /// Maximum major SQP iterations (default `300`).
    pub max_iterations: usize,
    /// Maximum inner CG iterations for normal, multiplier, projection, and tangential solves (`0` = `min(max(n + m, 64), 500)`, default `0`).
    pub max_cg_iterations: usize,
    /// Initial trust-region $\ell_2$ radius $\Delta_0 > 0$ (default `2.0`).
    pub initial_trust_radius: f64,
    /// Maximum trust-region radius $\Delta_{\max}$ (default `1e4`).
    pub max_trust_radius: f64,
    /// Minimum trust-region radius before step-tolerance exit (default `1e-12`).
    pub min_trust_radius: f64,
    /// Normal-step trust-region contraction factor $\zeta \in (0, 1)$ (default `0.8`).
    pub normal_step_fraction: f64,
    /// Merit-ratio acceptance threshold $\eta \in (0, 0.25)$ (default `1e-3`).
    pub eta: f64,
    /// Initial $\ell_2$ merit penalty weight $\nu_0 > 0$ (default `10.0`).
    pub initial_penalty: f64,
    /// Initial log-barrier parameter $\mu_0 > 0$ when inequalities/bounds exist (default `0.1`).
    pub initial_mu: f64,
    /// Minimum barrier parameter floor (default `1e-12`).
    pub min_mu: f64,
    /// Enable matrix-free Second-Order Correction (SOC) against Maratos curvature (default `true`).
    pub use_soc: bool,
    /// Tikhonov regularization $\epsilon_{\text{reg}}$ for matrix-free $(J J^\top + \epsilon_{\text{reg}} I)$ solves (default `1e-12`).
    pub jacobian_reg: f64,
}

impl Default for TruncatedNewtonSqpOptions {
    fn default() -> Self {
        Self {
            kkt_tol: 1e-8,
            max_iterations: 300,
            max_cg_iterations: 0,
            initial_trust_radius: 2.0,
            max_trust_radius: 1e4,
            min_trust_radius: 1e-12,
            normal_step_fraction: 0.8,
            eta: 1e-3,
            initial_penalty: 10.0,
            initial_mu: 0.1,
            min_mu: 1e-12,
            use_soc: true,
            jacobian_reg: 1e-12,
        }
    }
}

/// Summary of a zero-allocation [`TruncatedNewtonSqp::solve_in_place`] run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TruncatedNewtonSqpStepSummary {
    /// Final objective value $f(x^*)$.
    pub value: f64,
    /// Unscaled primal infeasibility.
    pub primal_feasibility: f64,
    /// Unscaled dual stationarity residual.
    pub dual_feasibility: f64,
    /// Unscaled complementarity residual.
    pub complementarity: f64,
    /// Overall KKT residual $\max(\text{primal}, \text{dual}, \text{comp})$.
    pub kkt_residual: f64,
    /// Total objective/constraint evaluations.
    pub evaluations: usize,
    /// Total objective gradient evaluations.
    pub gradient_evaluations: usize,
    /// Total Lagrangian HVP evaluations.
    pub hvp_evaluations: usize,
    /// Total major SQP iterations completed.
    pub iterations: usize,
    /// Termination status.
    pub termination: TerminationReason,
}

/// Reusable $O(n + m)$ workspace guaranteeing **zero heap allocations** inside
/// warm [`TruncatedNewtonSqp`] iterations.
pub struct TruncatedNewtonSqpWorkspace {
    n: usize,
    m_h: usize,
    m_g: usize,
    // Bounds metadata + optimal barrier diagonal scaling D_x, D_s.
    lower: Vec<f64>,
    upper: Vec<f64>,
    has_l: Vec<bool>,
    has_u: Vec<bool>,
    dx_scale: Vec<f64>,
    ds_scale: Vec<f64>,
    tmp_vx: Vec<f64>,
    // Primal-dual state.
    x: Vec<f64>,
    s: Vec<f64>,
    grad: Vec<f64>,
    g_tilde_x: Vec<f64>,
    g_tilde_s: Vec<f64>,
    h: Vec<f64>,
    g: Vec<f64>,
    c_h: Vec<f64>,
    c_g: Vec<f64>,
    lambda_h: Vec<f64>,
    lambda_g: Vec<f64>,
    z_l: Vec<f64>,
    z_u: Vec<f64>,
    jt_lam: Vec<f64>,
    // Trial buffers.
    x_trial: Vec<f64>,
    s_trial: Vec<f64>,
    grad_trial: Vec<f64>,
    h_trial: Vec<f64>,
    g_trial: Vec<f64>,
    // Composite-step vectors (normal v, tangential t, total p, SOC).
    v_x: Vec<f64>,
    v_s: Vec<f64>,
    t_x: Vec<f64>,
    t_s: Vec<f64>,
    p_x: Vec<f64>,
    p_s: Vec<f64>,
    soc_x: Vec<f64>,
    soc_s: Vec<f64>,
    // Normal-step & tangential-step CG scratch (all O(n + m)!).
    cg_r_x: Vec<f64>,
    cg_r_s: Vec<f64>,
    cg_z_x: Vec<f64>,
    cg_z_s: Vec<f64>,
    cg_d_x: Vec<f64>,
    cg_d_s: Vec<f64>,
    cg_w_x: Vec<f64>,
    cg_w_s: Vec<f64>,
    // Constraint-space (J J^T) CG scratch for multiplier & nullspace projector.
    jjt_rhs_h: Vec<f64>,
    jjt_rhs_g: Vec<f64>,
    jjt_sol_h: Vec<f64>,
    jjt_sol_g: Vec<f64>,
    jjt_r_h: Vec<f64>,
    jjt_r_g: Vec<f64>,
    jjt_d_h: Vec<f64>,
    jjt_d_g: Vec<f64>,
    jjt_ad_h: Vec<f64>,
    jjt_ad_g: Vec<f64>,
    jjt_tmp_x: Vec<f64>,
    jjt_tmp_s: Vec<f64>,
    // Temporary constraint-sized vectors for JVP results.
    jv_h: Vec<f64>,
    jv_g: Vec<f64>,
    // W * v buffer.
    wv_x: Vec<f64>,
    wv_s: Vec<f64>,
}

impl TruncatedNewtonSqpWorkspace {
    /// Pre-allocate all $O(n + m)$ buffers for `n` variables, `m_h` equalities,
    /// and `m_g` inequalities.
    ///
    /// # Errors
    ///
    /// Rejects `n == 0`.
    pub fn new(n: usize, m_h: usize, m_g: usize) -> Result<Self> {
        if n == 0 {
            return Err(Error::InvalidParameter(
                "TruncatedNewtonSqpWorkspace requires dim >= 1",
            ));
        }

        Ok(Self {
            n,
            m_h,
            m_g,
            lower: vec![f64::NEG_INFINITY; n],
            upper: vec![f64::INFINITY; n],
            has_l: vec![false; n],
            has_u: vec![false; n],
            dx_scale: vec![1.0_f64; n],
            ds_scale: vec![1.0_f64; m_g],
            tmp_vx: vec![0.0_f64; n],
            x: vec![0.0_f64; n],
            s: vec![0.0_f64; m_g],
            grad: vec![0.0_f64; n],
            g_tilde_x: vec![0.0_f64; n],
            g_tilde_s: vec![0.0_f64; m_g],
            h: vec![0.0_f64; m_h],
            g: vec![0.0_f64; m_g],
            c_h: vec![0.0_f64; m_h],
            c_g: vec![0.0_f64; m_g],
            lambda_h: vec![0.0_f64; m_h],
            lambda_g: vec![0.0_f64; m_g],
            z_l: vec![0.0_f64; n],
            z_u: vec![0.0_f64; n],
            jt_lam: vec![0.0_f64; n],
            x_trial: vec![0.0_f64; n],
            s_trial: vec![0.0_f64; m_g],
            grad_trial: vec![0.0_f64; n],
            h_trial: vec![0.0_f64; m_h],
            g_trial: vec![0.0_f64; m_g],
            v_x: vec![0.0_f64; n],
            v_s: vec![0.0_f64; m_g],
            t_x: vec![0.0_f64; n],
            t_s: vec![0.0_f64; m_g],
            p_x: vec![0.0_f64; n],
            p_s: vec![0.0_f64; m_g],
            soc_x: vec![0.0_f64; n],
            soc_s: vec![0.0_f64; m_g],
            cg_r_x: vec![0.0_f64; n],
            cg_r_s: vec![0.0_f64; m_g],
            cg_z_x: vec![0.0_f64; n],
            cg_z_s: vec![0.0_f64; m_g],
            cg_d_x: vec![0.0_f64; n],
            cg_d_s: vec![0.0_f64; m_g],
            cg_w_x: vec![0.0_f64; n],
            cg_w_s: vec![0.0_f64; m_g],
            jjt_rhs_h: vec![0.0_f64; m_h],
            jjt_rhs_g: vec![0.0_f64; m_g],
            jjt_sol_h: vec![0.0_f64; m_h],
            jjt_sol_g: vec![0.0_f64; m_g],
            jjt_r_h: vec![0.0_f64; m_h],
            jjt_r_g: vec![0.0_f64; m_g],
            jjt_d_h: vec![0.0_f64; m_h],
            jjt_d_g: vec![0.0_f64; m_g],
            jjt_ad_h: vec![0.0_f64; m_h],
            jjt_ad_g: vec![0.0_f64; m_g],
            jjt_tmp_x: vec![0.0_f64; n],
            jjt_tmp_s: vec![0.0_f64; m_g],
            jv_h: vec![0.0_f64; m_h],
            jv_g: vec![0.0_f64; m_g],
            wv_x: vec![0.0_f64; n],
            wv_s: vec![0.0_f64; m_g],
        })
    }

    /// Borrow the current primal solution $x$.
    #[inline]
    #[must_use]
    pub fn current_x(&self) -> &[f64] {
        &self.x
    }

    /// Borrow the current equality multipliers $\lambda_h$.
    #[inline]
    #[must_use]
    pub fn current_lambda_h(&self) -> &[f64] {
        &self.lambda_h
    }

    /// Borrow the current inequality multipliers $\lambda_g$.
    #[inline]
    #[must_use]
    pub fn current_lambda_g(&self) -> &[f64] {
        &self.lambda_g
    }
}

/// Matrix-free Byrd–Omojokun Composite-Step Truncated-Newton SQP solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct TruncatedNewtonSqp {
    options: TruncatedNewtonSqpOptions,
}

impl TruncatedNewtonSqp {
    /// Construct a new [`TruncatedNewtonSqp`] solver with explicit options.
    #[inline]
    #[must_use]
    pub const fn new(options: TruncatedNewtonSqpOptions) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &TruncatedNewtonSqpOptions {
        &self.options
    }

    /// Solve a matrix-free [`ConstrainedHvp`] problem starting from `x0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, invalid options,
    /// or evaluation failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: ConstrainedHvp + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        let mut ws = TruncatedNewtonSqpWorkspace::new(n, m_h, m_g)?;
        let summary = self.solve_in_place(problem, x0, stop, &mut ws)?;

        Ok(ConstrainedResult {
            x: ws.x.clone(),
            value: summary.value,
            lambda_g: ws.lambda_g.clone(),
            lambda_h: ws.lambda_h.clone(),
            z_lower: ws.z_l.clone(),
            z_upper: ws.z_u.clone(),
            primal_feasibility: summary.primal_feasibility,
            dual_feasibility: summary.dual_feasibility,
            complementarity: summary.complementarity,
            kkt_residual: summary.kkt_residual,
            evaluations: summary.evaluations,
            gradient_evaluations: summary.gradient_evaluations,
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    /// Solve `problem` reusing `ws` with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, invalid options,
    /// or evaluation failures.
    #[allow(clippy::too_many_lines)]
    pub fn solve_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
        ws: &mut TruncatedNewtonSqpWorkspace,
    ) -> Result<TruncatedNewtonSqpStepSummary>
    where
        P: ConstrainedHvp + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        let m = m_h + m_g;

        validate_x0(n, x0)?;

        if ws.n != n || ws.m_h != m_h || ws.m_g != m_g {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: ws.n,
            });
        }

        if !(0.0 < self.options.eta && self.options.eta < 0.25)
            || !(0.0 < self.options.normal_step_fraction && self.options.normal_step_fraction < 1.0)
            || !(self.options.initial_trust_radius > 0.0
                && self.options.initial_trust_radius.is_finite())
        {
            return Err(Error::InvalidParameter(
                "invalid TruncatedNewtonSqp parameters",
            ));
        }

        // Load box bounds metadata into pre-allocated workspace slices.
        ws.lower.fill(f64::NEG_INFINITY);
        ws.upper.fill(f64::INFINITY);
        ws.has_l.fill(false);
        ws.has_u.fill(false);
        ws.dx_scale.fill(1.0);
        ws.ds_scale.fill(1.0);

        let mut any_bounds = false;

        if let Some(b) = problem.bounds() {
            let lo = b.lower();
            let hi = b.upper();

            for i in 0..n {
                ws.lower[i] = lo[i];
                ws.upper[i] = hi[i];
                ws.has_l[i] = lo[i].is_finite();
                ws.has_u[i] = hi[i].is_finite();

                if ws.has_l[i] || ws.has_u[i] {
                    any_bounds = true;
                }
            }
        }

        ws.x.copy_from_slice(x0);

        // Push x strictly inside finite box bounds if present.
        if any_bounds {
            for i in 0..n {
                if ws.has_l[i] && ws.has_u[i] {
                    let width = (ws.upper[i] - ws.lower[i]).max(1e-12);
                    let margin = (0.01 * width).min(0.05).max(1e-8 * width);
                    ws.x[i] = ws.x[i].clamp(ws.lower[i] + margin, ws.upper[i] - margin);
                } else if ws.has_l[i] {
                    let margin = (0.01 * ws.lower[i].abs().max(1.0)).max(1e-4);

                    if ws.x[i] < ws.lower[i] + margin {
                        ws.x[i] = ws.lower[i] + margin;
                    }
                } else if ws.has_u[i] {
                    let margin = (0.01 * ws.upper[i].abs().max(1.0)).max(1e-4);

                    if ws.x[i] > ws.upper[i] - margin {
                        ws.x[i] = ws.upper[i] - margin;
                    }
                }
            }
        }

        let mut evaluations = 1_usize;
        let mut gradient_evaluations = 1_usize;
        let mut hvp_evaluations = 0_usize;

        let mut f_val =
            problem.eval_all_values_and_obj_grad(&ws.x, &mut ws.grad, &mut ws.h, &mut ws.g)?;

        if !f_val.is_finite()
            || !ws.grad.iter().all(|v| v.is_finite())
            || !ws.h.iter().all(|v| v.is_finite())
            || !ws.g.iter().all(|v| v.is_finite())
        {
            return Err(Error::NonFinite);
        }

        // Initialize slacks s > 0 for inequalities g(x) + s = 0.
        for j in 0..m_g {
            ws.s[j] = if ws.g[j] < -1e-2 {
                -ws.g[j]
            } else {
                1.0_f64.max(0.1 * ws.g[j].abs())
            };
        }

        ws.lambda_h.fill(0.0);
        ws.lambda_g.fill(if m_g > 0 { 1.0 } else { 0.0 });
        ws.z_l.fill(0.0);
        ws.z_u.fill(0.0);

        let has_barrier = m_g > 0 || any_bounds;
        let mut mu = if has_barrier {
            self.options.initial_mu.max(1e-6)
        } else {
            0.0
        };

        let kkt_tol = self.options.kkt_tol.max(1e-14);
        let max_cg = if self.options.max_cg_iterations == 0 {
            (n + m).clamp(64, 500)
        } else {
            self.options.max_cg_iterations
        };

        let mut delta = self.options.initial_trust_radius;
        let mut nu = self.options.initial_penalty.max(1.0);
        let mut iterations = 0_usize;
        let mut termination = TerminationReason::BudgetExhausted;

        // Track last computed KKT residual.
        let mut last_kkt = 0.0_f64;
        let _ = last_kkt;

        for iter in 0..self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            iterations = iter;

            // Assemble combined constraint residual c = [h(x); g(x) + s] and scaled barrier gradient.
            assemble_constraints_and_barrier_grad(ws, mu);

            let eff_reg = if has_barrier {
                self.options.jacobian_reg.min(1e-4 * mu * mu).max(1e-24)
            } else {
                self.options.jacobian_reg
            };

            // Step 0: Least-squares Lagrange multiplier update via matrix-free CG on (J~ J~^T) lam = -J~ g~.
            if m > 0 {
                solve_least_squares_multipliers(problem, ws, max_cg, eff_reg)?;
            }

            // Recover optimal non-negative bound multipliers z_L >= 0, z_U >= 0
            // from stationarity r = grad + J^T lam on near-active bounds, and 0 on
            // strictly interior variables (exact KKT certification without 1/(x-l) amplification!).
            if m > 0 {
                problem.eval_vjp(&ws.x, &ws.lambda_h, &ws.lambda_g, &mut ws.jt_lam)?;
            } else {
                ws.jt_lam.fill(0.0);
            }

            recover_bound_multipliers(ws, mu);

            // Evaluate unscaled NLP KKT residual and scaled barrier subproblem residual E_mu.
            let (pf, df, cf, e_mu) = compute_kkt_residuals(ws, mu);
            let kkt_0 = pf.max(df).max(cf);
            last_kkt = kkt_0;

            if kkt_0 <= kkt_tol {
                termination = TerminationReason::Converged;
                break;
            }

            // Drive barrier parameter mu -> 0 once barrier subproblem is solved tightly enough.
            if has_barrier && mu > self.options.min_mu && e_mu <= 10.0 * mu.max(kkt_tol) {
                let next_mu = (0.2 * mu)
                    .min(mu.powf(1.5))
                    .max(kkt_tol * 0.05)
                    .max(self.options.min_mu);

                if next_mu < mu {
                    mu = next_mu;
                    let eff_reg_new = self.options.jacobian_reg.min(1e-4 * mu * mu).max(1e-24);
                    assemble_constraints_and_barrier_grad(ws, mu);

                    if m > 0 {
                        solve_least_squares_multipliers(problem, ws, max_cg, eff_reg_new)?;
                    }

                    let scaled_rad = ((n + m_g) as f64)
                        .sqrt()
                        .max(self.options.initial_trust_radius);
                    delta = delta.max(scaled_rad).min(self.options.max_trust_radius);
                }
            }

            let c_norm = pair_norm(&ws.c_h, &ws.c_g);

            // Step 1: Byrd–Omojokun normal step `v` minimizing 0.5 ||c + J~ v||_2^2 in ||v|| <= zeta * delta.
            let v_radius = self.options.normal_step_fraction * delta;
            let v_norm = if m > 0 && c_norm > 1e-15 {
                solve_normal_step_cg(problem, ws, v_radius, max_cg)?
            } else {
                ws.v_x.fill(0.0);
                ws.v_s.fill(0.0);
                0.0
            };

            // Step 2: Tangential step `t` in ker(J~) minimizing q(v + t) inside ||v + t|| <= delta
            // using projected Steihaug–Toint CG over `eval_lagrangian_hvp`.
            let tan_hit_boundary = solve_tangential_step_projected_cg(
                problem,
                ws,
                mu,
                delta,
                v_norm,
                max_cg,
                eff_reg,
                &mut hvp_evaluations,
            )?;

            // Composite step p = v + t.
            for i in 0..n {
                ws.p_x[i] = ws.v_x[i] + ws.t_x[i];
            }

            for j in 0..m_g {
                ws.p_s[j] = ws.v_s[j] + ws.t_s[j];
            }

            // Enforce fraction-to-the-boundary on slacks s > 0 and finite box bounds l < x < u.
            if has_barrier {
                let tau_ftb = 0.995_f64.max(1.0 - mu);
                let mut alpha_ftb = 1.0_f64;

                for j in 0..m_g {
                    let step_sj = ws.ds_scale[j] * ws.p_s[j];

                    if step_sj < 0.0 {
                        alpha_ftb = alpha_ftb.min(-tau_ftb * ws.s[j] / step_sj);
                    }
                }

                for i in 0..n {
                    let step_xi = ws.dx_scale[i] * ws.p_x[i];

                    if ws.has_l[i] && step_xi < 0.0 {
                        alpha_ftb = alpha_ftb.min(-tau_ftb * (ws.x[i] - ws.lower[i]) / step_xi);
                    }

                    if ws.has_u[i] && step_xi > 0.0 {
                        alpha_ftb = alpha_ftb.min(tau_ftb * (ws.upper[i] - ws.x[i]) / step_xi);
                    }
                }

                alpha_ftb = alpha_ftb.clamp(0.0, 1.0);

                if alpha_ftb < 1.0 {
                    for slot in &mut ws.p_x {
                        *slot *= alpha_ftb;
                    }

                    for slot in &mut ws.p_s {
                        *slot *= alpha_ftb;
                    }
                }
            }

            let p_norm = pair_norm(&ws.p_x, &ws.p_s);

            if !p_norm.is_finite() || p_norm <= 1e-16 {
                delta *= 0.25;

                if delta < self.options.min_trust_radius {
                    termination = TerminationReason::StepTolerance;
                    break;
                }

                continue;
            }

            // Compute exact quadratic model change q(p) = g~^T p + 0.5 p^T W~ p and linearized constraint norm.
            let w_state = WStateView {
                x: &ws.x,
                lambda_h: &ws.lambda_h,
                lambda_g: &ws.lambda_g,
                lower: &ws.lower,
                upper: &ws.upper,
                has_l: &ws.has_l,
                has_u: &ws.has_u,
                dx_scale: &ws.dx_scale,
            };
            apply_w_tilde(
                problem,
                w_state,
                mu,
                &ws.p_x,
                &ws.p_s,
                &mut ws.tmp_vx,
                &mut ws.wv_x,
                &mut ws.wv_s,
                &mut hvp_evaluations,
            )?;
            let g_dot_p = pair_dot(&ws.g_tilde_x, &ws.g_tilde_s, &ws.p_x, &ws.p_s);
            let p_w_p = pair_dot(&ws.p_x, &ws.p_s, &ws.wv_x, &ws.wv_s);
            let q_p = g_dot_p + 0.5 * p_w_p;

            let c_lin_norm = if m > 0 {
                apply_j_tilde(
                    problem,
                    &ws.x,
                    &ws.dx_scale,
                    &ws.ds_scale,
                    &ws.p_x,
                    &ws.p_s,
                    &mut ws.tmp_vx,
                    &mut ws.jv_h,
                    &mut ws.jv_g,
                )?;

                let mut sq = 0.0_f64;

                for i in 0..m_h {
                    let r = ws.c_h[i] + ws.jv_h[i];
                    sq += r * r;
                }

                for j in 0..m_g {
                    let r = ws.c_g[j] + ws.jv_g[j];
                    sq += r * r;
                }

                sq.sqrt()
            } else {
                0.0
            };

            let delta_c_lin = (c_norm - c_lin_norm).max(0.0);

            // Byrd–Omojokun adaptive l2 merit penalty update (Nocedal & Wright Eq. (18.61)).
            if delta_c_lin > 1e-14 && -q_p + nu * delta_c_lin < 0.5 * nu * delta_c_lin {
                let req = (q_p / (0.5 * delta_c_lin) + 1.0).clamp(nu, 1e10);
                nu = nu.max(req);
            }

            let pred = -q_p + nu * delta_c_lin;

            // Evaluate trial iterate (x + D_x * p_x, s + D_s * p_s).
            for i in 0..n {
                ws.x_trial[i] = ws.x[i] + ws.dx_scale[i] * ws.p_x[i];
            }

            for j in 0..m_g {
                ws.s_trial[j] = ws.s[j] + ws.ds_scale[j] * ws.p_s[j];
            }

            let phi_cur = barrier_phi(
                f_val, &ws.x, &ws.s, &ws.lower, &ws.upper, &ws.has_l, &ws.has_u, mu,
            );
            let merit_cur = phi_cur + nu * c_norm;

            let trial_eval = problem.eval_all_values_and_obj_grad(
                &ws.x_trial,
                &mut ws.grad_trial,
                &mut ws.h_trial,
                &mut ws.g_trial,
            );
            evaluations += 1;
            gradient_evaluations += 1;

            let mut accepted = false;
            let mut rho = -1.0_f64;
            let mut f_new = f_val;

            if let Ok(ft) = trial_eval
                && ft.is_finite()
                && ws.grad_trial.iter().all(|v| v.is_finite())
                && ws.h_trial.iter().all(|v| v.is_finite())
                && ws.g_trial.iter().all(|v| v.is_finite())
                && ws.s_trial.iter().all(|&sv| sv > 0.0 && sv.is_finite())
            {
                let c_trial_norm = constraint_l2_norm(&ws.h_trial, &ws.g_trial, &ws.s_trial);
                let phi_trial = barrier_phi(
                    ft,
                    &ws.x_trial,
                    &ws.s_trial,
                    &ws.lower,
                    &ws.upper,
                    &ws.has_l,
                    &ws.has_u,
                    mu,
                );
                let merit_trial = phi_trial + nu * c_trial_norm;
                let ared = merit_cur - merit_trial;

                if pred > 1e-16 && ared.is_finite() {
                    rho = ared / pred;
                } else if merit_trial < merit_cur {
                    rho = 1.0;
                }

                if rho >= self.options.eta {
                    accepted = true;
                    f_new = ft;
                } else if self.options.use_soc && m > 0 && c_trial_norm > c_norm * 0.99 {
                    // Matrix-free Second-Order Correction (SOC): solve normal step for c(x + p).
                    if try_soc_step(
                        problem,
                        ws,
                        delta,
                        max_cg,
                        mu,
                        has_barrier,
                        nu,
                        merit_cur,
                        pred,
                        self.options.eta,
                        &mut evaluations,
                        &mut gradient_evaluations,
                        &mut f_new,
                    )? {
                        accepted = true;
                        rho = 1.0;
                    }
                }
            }

            if accepted {
                ws.x.copy_from_slice(&ws.x_trial);
                ws.s.copy_from_slice(&ws.s_trial);
                ws.grad.copy_from_slice(&ws.grad_trial);
                ws.h.copy_from_slice(&ws.h_trial);
                ws.g.copy_from_slice(&ws.g_trial);
                f_val = f_new;

                if rho > 0.75 && (tan_hit_boundary || p_norm >= 0.85 * delta) {
                    delta = (2.0 * delta).min(self.options.max_trust_radius);
                }
            } else {
                delta = 0.25 * p_norm.min(delta);

                if delta < self.options.min_trust_radius {
                    termination = if last_kkt <= kkt_tol * 10.0 {
                        TerminationReason::Converged
                    } else {
                        TerminationReason::StepTolerance
                    };
                    break;
                }
            }
        }

        // Final KKT check on exit.
        if m > 0 {
            let _ = problem.eval_vjp(&ws.x, &ws.lambda_h, &ws.lambda_g, &mut ws.jt_lam);
        } else {
            ws.jt_lam.fill(0.0);
        }

        recover_bound_multipliers(ws, 0.0);

        let (p_feas, d_feas, comp, _) = compute_kkt_residuals(ws, 0.0);

        let kkt_residual = p_feas.max(d_feas).max(comp);

        if kkt_residual <= kkt_tol && termination == TerminationReason::BudgetExhausted {
            termination = TerminationReason::Converged;
        }

        Ok(TruncatedNewtonSqpStepSummary {
            value: f_val,
            primal_feasibility: p_feas,
            dual_feasibility: d_feas,
            complementarity: comp,
            kkt_residual,
            evaluations,
            gradient_evaluations,
            hvp_evaluations,
            iterations,
            termination,
        })
    }
}

fn assemble_constraints_and_barrier_grad(ws: &mut TruncatedNewtonSqpWorkspace, mu: f64) {
    ws.c_h.copy_from_slice(&ws.h);

    for j in 0..ws.m_g {
        ws.c_g[j] = ws.g[j] + ws.s[j];
        let sj = ws.s[j].max(1e-16);
        ws.ds_scale[j] = sj;
        ws.g_tilde_s[j] = -mu;
    }

    for i in 0..ws.n {
        let mut dxi = 1.0_f64;

        if mu > 0.0 {
            if ws.has_l[i] {
                dxi = dxi.min((ws.x[i] - ws.lower[i]).max(1e-12));
            }

            if ws.has_u[i] {
                dxi = dxi.min((ws.upper[i] - ws.x[i]).max(1e-12));
            }
        }

        ws.dx_scale[i] = dxi;

        let mut gi = ws.grad[i];

        if mu > 0.0 {
            if ws.has_l[i] {
                gi -= mu / (ws.x[i] - ws.lower[i]).max(1e-16);
            }

            if ws.has_u[i] {
                gi += mu / (ws.upper[i] - ws.x[i]).max(1e-16);
            }
        }

        ws.g_tilde_x[i] = dxi * gi;
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_j_tilde<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    x: &[f64],
    dx_scale: &[f64],
    ds_scale: &[f64],
    vx: &[f64],
    vs: &[f64],
    tmp_vx: &mut [f64],
    out_h: &mut [f64],
    out_g: &mut [f64],
) -> Result<()> {
    for i in 0..x.len() {
        tmp_vx[i] = dx_scale[i] * vx[i];
    }

    problem.eval_jvp(x, tmp_vx, out_h, out_g)?;

    for j in 0..ds_scale.len() {
        out_g[j] += ds_scale[j] * vs[j];
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_jt_tilde<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    x: &[f64],
    dx_scale: &[f64],
    ds_scale: &[f64],
    uh: &[f64],
    ug: &[f64],
    out_x: &mut [f64],
    out_s: &mut [f64],
) -> Result<()> {
    problem.eval_vjp(x, uh, ug, out_x)?;

    for i in 0..x.len() {
        out_x[i] *= dx_scale[i];
    }

    for j in 0..ds_scale.len() {
        out_s[j] = ds_scale[j] * ug[j];
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct WStateView<'a> {
    x: &'a [f64],
    lambda_h: &'a [f64],
    lambda_g: &'a [f64],
    lower: &'a [f64],
    upper: &'a [f64],
    has_l: &'a [bool],
    has_u: &'a [bool],
    dx_scale: &'a [f64],
}

#[allow(clippy::too_many_arguments)]
fn apply_w_tilde<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    state: WStateView<'_>,
    mu: f64,
    vx: &[f64],
    vs: &[f64],
    tmp_vx: &mut [f64],
    out_x: &mut [f64],
    out_s: &mut [f64],
    hvp_evals: &mut usize,
) -> Result<()> {
    for i in 0..state.x.len() {
        tmp_vx[i] = state.dx_scale[i] * vx[i];
    }

    problem.eval_lagrangian_hvp(state.x, 1.0, state.lambda_h, state.lambda_g, tmp_vx, out_x)?;
    *hvp_evals += 1;

    for i in 0..state.x.len() {
        out_x[i] *= state.dx_scale[i];
    }

    if mu > 0.0 {
        for i in 0..state.x.len() {
            let mut h_bar = 0.0_f64;

            if state.has_l[i] {
                let d = (state.x[i] - state.lower[i]).max(1e-16);
                h_bar += mu / (d * d);
            }

            if state.has_u[i] {
                let d = (state.upper[i] - state.x[i]).max(1e-16);
                h_bar += mu / (d * d);
            }

            let dxi = state.dx_scale[i];
            out_x[i] += (dxi * dxi * h_bar) * vx[i];
        }

        for j in 0..vs.len() {
            out_s[j] = mu * vs[j];
        }
    } else {
        out_s.fill(0.0);
    }

    Ok(())
}

/// Matrix-free CG solve of `(J~ J~^T + reg * I) sol = rhs` using `ws.jjt_*` buffers.
fn solve_jjt_system_cg<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    ws: &mut TruncatedNewtonSqpWorkspace,
    max_cg: usize,
    reg: f64,
    rel_tol: f64,
    warm_start: bool,
) -> Result<()> {
    let m_h = ws.m_h;
    let m_g = ws.m_g;

    if !warm_start {
        ws.jjt_sol_h.fill(0.0);
        ws.jjt_sol_g.fill(0.0);
    }

    let rhs_norm = pair_norm(&ws.jjt_rhs_h, &ws.jjt_rhs_g);

    if rhs_norm <= 1e-30 {
        ws.jjt_sol_h.fill(0.0);
        ws.jjt_sol_g.fill(0.0);
        return Ok(());
    }

    if warm_start {
        // r = rhs - (J~ J~^T + reg I) sol.
        apply_jt_tilde(
            problem,
            &ws.x,
            &ws.dx_scale,
            &ws.ds_scale,
            &ws.jjt_sol_h,
            &ws.jjt_sol_g,
            &mut ws.jjt_tmp_x,
            &mut ws.jjt_tmp_s,
        )?;
        apply_j_tilde(
            problem,
            &ws.x,
            &ws.dx_scale,
            &ws.ds_scale,
            &ws.jjt_tmp_x,
            &ws.jjt_tmp_s,
            &mut ws.tmp_vx,
            &mut ws.jjt_ad_h,
            &mut ws.jjt_ad_g,
        )?;

        for i in 0..m_h {
            ws.jjt_r_h[i] = ws.jjt_rhs_h[i] - (ws.jjt_ad_h[i] + reg * ws.jjt_sol_h[i]);
        }

        for j in 0..m_g {
            ws.jjt_r_g[j] = ws.jjt_rhs_g[j] - (ws.jjt_ad_g[j] + reg * ws.jjt_sol_g[j]);
        }
    } else {
        ws.jjt_r_h.copy_from_slice(&ws.jjt_rhs_h);
        ws.jjt_r_g.copy_from_slice(&ws.jjt_rhs_g);
    }

    ws.jjt_d_h.copy_from_slice(&ws.jjt_r_h);
    ws.jjt_d_g.copy_from_slice(&ws.jjt_r_g);

    let mut rr = pair_dot(&ws.jjt_r_h, &ws.jjt_r_g, &ws.jjt_r_h, &ws.jjt_r_g);
    let tol_sq = (rel_tol * rhs_norm).powi(2).max(1e-28);

    for _ in 0..max_cg {
        if rr <= tol_sq {
            break;
        }

        apply_jt_tilde(
            problem,
            &ws.x,
            &ws.dx_scale,
            &ws.ds_scale,
            &ws.jjt_d_h,
            &ws.jjt_d_g,
            &mut ws.jjt_tmp_x,
            &mut ws.jjt_tmp_s,
        )?;
        apply_j_tilde(
            problem,
            &ws.x,
            &ws.dx_scale,
            &ws.ds_scale,
            &ws.jjt_tmp_x,
            &ws.jjt_tmp_s,
            &mut ws.tmp_vx,
            &mut ws.jjt_ad_h,
            &mut ws.jjt_ad_g,
        )?;

        let mut d_ad = 0.0_f64;

        for i in 0..m_h {
            let val = ws.jjt_ad_h[i] + reg * ws.jjt_d_h[i];
            ws.jjt_ad_h[i] = val;
            d_ad += ws.jjt_d_h[i] * val;
        }

        for j in 0..m_g {
            let val = ws.jjt_ad_g[j] + reg * ws.jjt_d_g[j];
            ws.jjt_ad_g[j] = val;
            d_ad += ws.jjt_d_g[j] * val;
        }

        if !d_ad.is_finite() || d_ad <= 1e-30 {
            break;
        }

        let alpha = rr / d_ad;

        for i in 0..m_h {
            ws.jjt_sol_h[i] += alpha * ws.jjt_d_h[i];
            ws.jjt_r_h[i] -= alpha * ws.jjt_ad_h[i];
        }

        for j in 0..m_g {
            ws.jjt_sol_g[j] += alpha * ws.jjt_d_g[j];
            ws.jjt_r_g[j] -= alpha * ws.jjt_ad_g[j];
        }

        let rr_new = pair_dot(&ws.jjt_r_h, &ws.jjt_r_g, &ws.jjt_r_h, &ws.jjt_r_g);

        if !rr_new.is_finite() || rr_new <= tol_sq {
            break;
        }

        let beta = rr_new / rr;

        for i in 0..m_h {
            ws.jjt_d_h[i] = ws.jjt_r_h[i] + beta * ws.jjt_d_h[i];
        }

        for j in 0..m_g {
            ws.jjt_d_g[j] = ws.jjt_r_g[j] + beta * ws.jjt_d_g[j];
        }

        rr = rr_new;
    }

    Ok(())
}

/// Matrix-free least-squares multipliers solving `(J~ J~^T + reg I) lambda = -J~ g~`.
fn solve_least_squares_multipliers<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    ws: &mut TruncatedNewtonSqpWorkspace,
    max_cg: usize,
    reg: f64,
) -> Result<()> {
    apply_j_tilde(
        problem,
        &ws.x,
        &ws.dx_scale,
        &ws.s,
        &ws.g_tilde_x,
        &ws.g_tilde_s,
        &mut ws.tmp_vx,
        &mut ws.jjt_rhs_h,
        &mut ws.jjt_rhs_g,
    )?;

    for slot in &mut ws.jjt_rhs_h {
        *slot = -*slot;
    }

    for slot in &mut ws.jjt_rhs_g {
        *slot = -*slot;
    }

    ws.jjt_sol_h.copy_from_slice(&ws.lambda_h);
    ws.jjt_sol_g.copy_from_slice(&ws.lambda_g);

    solve_jjt_system_cg(problem, ws, max_cg, reg, 1e-10, true)?;

    ws.lambda_h.copy_from_slice(&ws.jjt_sol_h);

    for j in 0..ws.m_g {
        // Inequality multipliers stay non-negative for complementarity.
        ws.lambda_g[j] = ws.jjt_sol_g[j].max(0.0);
    }

    Ok(())
}

/// Project `(u_x, u_s)` onto $\ker(\tilde{J})$ into `(z_x, z_s)` via matrix-free CG.
fn project_onto_nullspace<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    ws: &mut TruncatedNewtonSqpWorkspace,
    max_cg: usize,
    reg: f64,
) -> Result<()> {
    let m = ws.m_h + ws.m_g;

    if m == 0 {
        ws.cg_z_x.copy_from_slice(&ws.cg_r_x);
        ws.cg_z_s.copy_from_slice(&ws.cg_r_s);
        return Ok(());
    }

    // Solve (J~ J~^T + reg I) w = J~ r.
    apply_j_tilde(
        problem,
        &ws.x,
        &ws.dx_scale,
        &ws.s,
        &ws.cg_r_x,
        &ws.cg_r_s,
        &mut ws.tmp_vx,
        &mut ws.jjt_rhs_h,
        &mut ws.jjt_rhs_g,
    )?;

    solve_jjt_system_cg(problem, ws, max_cg, reg, 1e-10, false)?;

    // z = r - J~^T w.
    apply_jt_tilde(
        problem,
        &ws.x,
        &ws.dx_scale,
        &ws.s,
        &ws.jjt_sol_h,
        &ws.jjt_sol_g,
        &mut ws.jjt_tmp_x,
        &mut ws.jjt_tmp_s,
    )?;

    for i in 0..ws.n {
        ws.cg_z_x[i] = ws.cg_r_x[i] - ws.jjt_tmp_x[i];
    }

    for j in 0..ws.m_g {
        ws.cg_z_s[j] = ws.cg_r_s[j] - ws.jjt_tmp_s[j];
    }

    Ok(())
}

/// Matrix-free Steihaug–Toint CG normal step:
/// $\min_{\|v\|_2 \le v_{\text{radius}}} \frac{1}{2} \|c + \tilde{J} v\|_2^2$.
/// Writes `(ws.v_x, ws.v_s)` and returns $\|v\|_2$.
fn solve_normal_step_cg<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    ws: &mut TruncatedNewtonSqpWorkspace,
    v_radius: f64,
    max_cg: usize,
) -> Result<f64> {
    let n = ws.n;
    let m_g = ws.m_g;
    let rad_sq = v_radius * v_radius;

    ws.v_x.fill(0.0);
    ws.v_s.fill(0.0);

    // Gradient at v = 0 is r_0 = J~^T c.
    apply_jt_tilde(
        problem,
        &ws.x,
        &ws.dx_scale,
        &ws.s,
        &ws.c_h,
        &ws.c_g,
        &mut ws.cg_r_x,
        &mut ws.cg_r_s,
    )?;

    let mut rr = pair_dot(&ws.cg_r_x, &ws.cg_r_s, &ws.cg_r_x, &ws.cg_r_s);

    if !rr.is_finite() || rr <= 1e-30 {
        return Ok(0.0);
    }

    let tol_sq = (1e-10 * rr).max(1e-28);

    for i in 0..n {
        ws.cg_d_x[i] = -ws.cg_r_x[i];
    }

    for j in 0..m_g {
        ws.cg_d_s[j] = -ws.cg_r_s[j];
    }

    let mut v_sq = 0.0_f64;

    for _ in 0..max_cg {
        // Compute A d = J~^T (J~ d), with d^T A d = ||J~ d||_2^2 >= 0!
        apply_j_tilde(
            problem,
            &ws.x,
            &ws.dx_scale,
            &ws.ds_scale,
            &ws.cg_d_x,
            &ws.cg_d_s,
            &mut ws.tmp_vx,
            &mut ws.jv_h,
            &mut ws.jv_g,
        )?;
        let dad = pair_dot(&ws.jv_h, &ws.jv_g, &ws.jv_h, &ws.jv_g);

        if !dad.is_finite() || dad <= 1e-30 {
            break;
        }

        let alpha = rr / dad;
        let vd = pair_dot(&ws.v_x, &ws.v_s, &ws.cg_d_x, &ws.cg_d_s);
        let dd = pair_dot(&ws.cg_d_x, &ws.cg_d_s, &ws.cg_d_x, &ws.cg_d_s);
        let v_next_sq = v_sq + 2.0 * alpha * vd + alpha * alpha * dd;

        if v_next_sq >= rad_sq {
            let tau = positive_tr_root(v_sq, vd, dd, rad_sq);

            for i in 0..n {
                ws.v_x[i] += tau * ws.cg_d_x[i];
            }

            for j in 0..m_g {
                ws.v_s[j] += tau * ws.cg_d_s[j];
            }

            return Ok(v_radius);
        }

        apply_jt_tilde(
            problem,
            &ws.x,
            &ws.dx_scale,
            &ws.ds_scale,
            &ws.jv_h,
            &ws.jv_g,
            &mut ws.cg_w_x,
            &mut ws.cg_w_s,
        )?;

        for i in 0..n {
            ws.v_x[i] += alpha * ws.cg_d_x[i];
            ws.cg_r_x[i] += alpha * ws.cg_w_x[i];
        }

        for j in 0..m_g {
            ws.v_s[j] += alpha * ws.cg_d_s[j];
            ws.cg_r_s[j] += alpha * ws.cg_w_s[j];
        }

        v_sq = v_next_sq;

        let rr_new = pair_dot(&ws.cg_r_x, &ws.cg_r_s, &ws.cg_r_x, &ws.cg_r_s);

        if !rr_new.is_finite() || rr_new <= tol_sq {
            break;
        }

        let beta = rr_new / rr;

        for i in 0..n {
            ws.cg_d_x[i] = -ws.cg_r_x[i] + beta * ws.cg_d_x[i];
        }

        for j in 0..m_g {
            ws.cg_d_s[j] = -ws.cg_r_s[j] + beta * ws.cg_d_s[j];
        }

        rr = rr_new;
    }

    Ok(v_sq.max(0.0).sqrt())
}

/// Projected Steihaug–Toint CG tangential step:
/// $\min_{\tilde{J} t = 0, \; \|v + t\|_2 \le \Delta} (\tilde{g} + \tilde{W} v)^\top t + \frac{1}{2} t^\top \tilde{W} t$.
/// Returns `true` if the tangential step hit the trust-region boundary.
#[allow(clippy::too_many_arguments)]
fn solve_tangential_step_projected_cg<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    ws: &mut TruncatedNewtonSqpWorkspace,
    mu: f64,
    delta: f64,
    v_norm: f64,
    max_cg: usize,
    reg: f64,
    hvp_evals: &mut usize,
) -> Result<bool> {
    let n = ws.n;
    let m_g = ws.m_g;
    let delta_sq = delta * delta;

    ws.t_x.fill(0.0);
    ws.t_s.fill(0.0);

    if v_norm >= delta * (1.0 - 1e-12) {
        return Ok(true);
    }

    // r_0 = g~ + W~ v.
    if v_norm > 0.0 {
        let w_state = WStateView {
            x: &ws.x,
            lambda_h: &ws.lambda_h,
            lambda_g: &ws.lambda_g,
            lower: &ws.lower,
            upper: &ws.upper,
            has_l: &ws.has_l,
            has_u: &ws.has_u,
            dx_scale: &ws.dx_scale,
        };
        apply_w_tilde(
            problem,
            w_state,
            mu,
            &ws.v_x,
            &ws.v_s,
            &mut ws.tmp_vx,
            &mut ws.wv_x,
            &mut ws.wv_s,
            hvp_evals,
        )?;

        for i in 0..n {
            ws.cg_r_x[i] = ws.g_tilde_x[i] + ws.wv_x[i];
        }

        for j in 0..m_g {
            ws.cg_r_s[j] = ws.g_tilde_s[j] + ws.wv_s[j];
        }
    } else {
        ws.cg_r_x.copy_from_slice(&ws.g_tilde_x);
        ws.cg_r_s.copy_from_slice(&ws.g_tilde_s);
    }

    // z_0 = P_{ker(J~)}(r_0), d_0 = -z_0.
    project_onto_nullspace(problem, ws, max_cg, reg)?;

    let mut rz = pair_dot(&ws.cg_r_x, &ws.cg_r_s, &ws.cg_z_x, &ws.cg_z_s);

    if !rz.is_finite() || rz <= 1e-30 {
        return Ok(false);
    }

    let z0_norm = rz.sqrt();
    let cg_tol = if mu > 0.0 {
        (0.05_f64.min(z0_norm) * z0_norm).max(1e-13 * z0_norm)
    } else {
        (0.5_f64.min(z0_norm.sqrt()) * z0_norm).max(1e-13 * z0_norm)
    };

    for i in 0..n {
        ws.cg_d_x[i] = -ws.cg_z_x[i];
    }

    for j in 0..m_g {
        ws.cg_d_s[j] = -ws.cg_z_s[j];
    }

    for _ in 0..max_cg {
        let w_state = WStateView {
            x: &ws.x,
            lambda_h: &ws.lambda_h,
            lambda_g: &ws.lambda_g,
            lower: &ws.lower,
            upper: &ws.upper,
            has_l: &ws.has_l,
            has_u: &ws.has_u,
            dx_scale: &ws.dx_scale,
        };
        apply_w_tilde(
            problem,
            w_state,
            mu,
            &ws.cg_d_x,
            &ws.cg_d_s,
            &mut ws.tmp_vx,
            &mut ws.cg_w_x,
            &mut ws.cg_w_s,
            hvp_evals,
        )?;

        let dwd = pair_dot(&ws.cg_d_x, &ws.cg_d_s, &ws.cg_w_x, &ws.cg_w_s);
        let dd = pair_dot(&ws.cg_d_x, &ws.cg_d_s, &ws.cg_d_x, &ws.cg_d_s);

        if dd <= 1e-30 {
            break;
        }

        // Current composite vector u = v + t: track ||u + tau d||^2 <= delta^2.
        let mut uu = 0.0_f64;
        let mut ud = 0.0_f64;

        for i in 0..n {
            let ui = ws.v_x[i] + ws.t_x[i];
            uu += ui * ui;
            ud += ui * ws.cg_d_x[i];
        }

        for j in 0..m_g {
            let uj = ws.v_s[j] + ws.t_s[j];
            uu += uj * uj;
            ud += uj * ws.cg_d_s[j];
        }

        if !dwd.is_finite() || dwd <= 1e-16 * dd.max(1.0) {
            // Negative or zero curvature in the null space -> step to TR boundary!
            let tau = positive_tr_root(uu, ud, dd, delta_sq);

            for i in 0..n {
                ws.t_x[i] += tau * ws.cg_d_x[i];
            }

            for j in 0..m_g {
                ws.t_s[j] += tau * ws.cg_d_s[j];
            }

            return Ok(true);
        }

        let alpha = rz / dwd;
        let u_next_sq = uu + 2.0 * alpha * ud + alpha * alpha * dd;

        if u_next_sq >= delta_sq {
            let tau = positive_tr_root(uu, ud, dd, delta_sq);

            for i in 0..n {
                ws.t_x[i] += tau * ws.cg_d_x[i];
            }

            for j in 0..m_g {
                ws.t_s[j] += tau * ws.cg_d_s[j];
            }

            return Ok(true);
        }

        for i in 0..n {
            ws.t_x[i] += alpha * ws.cg_d_x[i];
            ws.cg_r_x[i] += alpha * ws.cg_w_x[i];
        }

        for j in 0..m_g {
            ws.t_s[j] += alpha * ws.cg_d_s[j];
            ws.cg_r_s[j] += alpha * ws.cg_w_s[j];
        }

        project_onto_nullspace(problem, ws, max_cg, reg)?;

        let rz_new = pair_dot(&ws.cg_r_x, &ws.cg_r_s, &ws.cg_z_x, &ws.cg_z_s);

        if !rz_new.is_finite() || rz_new <= 0.0 || rz_new.sqrt() <= cg_tol {
            break;
        }

        let beta = rz_new / rz;

        for i in 0..n {
            ws.cg_d_x[i] = -ws.cg_z_x[i] + beta * ws.cg_d_x[i];
        }

        for j in 0..m_g {
            ws.cg_d_s[j] = -ws.cg_z_s[j] + beta * ws.cg_d_s[j];
        }

        rz = rz_new;
    }

    Ok(false)
}

/// Matrix-free Second-Order Correction (SOC) against Maratos curvature:
/// solves a minimum-norm correction `p_soc` for `c(x + p)` using `J~(x)`.
#[allow(clippy::too_many_arguments)]
fn try_soc_step<P: ConstrainedHvp + ?Sized>(
    problem: &P,
    ws: &mut TruncatedNewtonSqpWorkspace,
    delta: f64,
    max_cg: usize,
    mu: f64,
    has_barrier: bool,
    nu: f64,
    merit_cur: f64,
    pred: f64,
    eta: f64,
    evaluations: &mut usize,
    gradient_evaluations: &mut usize,
    f_new_out: &mut f64,
) -> Result<bool> {
    let n = ws.n;
    let m_h = ws.m_h;
    let m_g = ws.m_g;

    // Solve (J~ J~^T + reg I) w = -c(x_trial, s_trial), then p_soc = J~^T w.
    for i in 0..m_h {
        ws.jjt_rhs_h[i] = -ws.h_trial[i];
    }

    for j in 0..m_g {
        ws.jjt_rhs_g[j] = -(ws.g_trial[j] + ws.s_trial[j]);
    }

    solve_jjt_system_cg(problem, ws, max_cg / 2 + 16, 1e-10, 1e-6, false)?;

    apply_jt_tilde(
        problem,
        &ws.x,
        &ws.dx_scale,
        &ws.s,
        &ws.jjt_sol_h,
        &ws.jjt_sol_g,
        &mut ws.soc_x,
        &mut ws.soc_s,
    )?;

    let soc_norm = pair_norm(&ws.soc_x, &ws.soc_s);

    if !soc_norm.is_finite() || soc_norm > delta {
        return Ok(false);
    }

    for i in 0..n {
        ws.x_trial[i] = ws.x[i] + ws.dx_scale[i] * (ws.p_x[i] + ws.soc_x[i]);
    }

    for j in 0..m_g {
        ws.s_trial[j] = ws.s[j] + ws.ds_scale[j] * (ws.p_s[j] + ws.soc_s[j]);
    }

    if has_barrier {
        let interior = ws.s_trial.iter().all(|&sv| sv > 0.0 && sv.is_finite())
            && (0..n).all(|i| {
                (!ws.has_l[i] || ws.x_trial[i] > ws.lower[i])
                    && (!ws.has_u[i] || ws.x_trial[i] < ws.upper[i])
            });

        if !interior {
            return Ok(false);
        }
    }

    let eval = problem.eval_all_values_and_obj_grad(
        &ws.x_trial,
        &mut ws.grad_trial,
        &mut ws.h_trial,
        &mut ws.g_trial,
    );
    *evaluations += 1;
    *gradient_evaluations += 1;

    if let Ok(ft) = eval
        && ft.is_finite()
        && ws.grad_trial.iter().all(|v| v.is_finite())
        && ws.h_trial.iter().all(|v| v.is_finite())
        && ws.g_trial.iter().all(|v| v.is_finite())
    {
        let c_soc_norm = constraint_l2_norm(&ws.h_trial, &ws.g_trial, &ws.s_trial);
        let phi_soc = barrier_phi(
            ft,
            &ws.x_trial,
            &ws.s_trial,
            &ws.lower,
            &ws.upper,
            &ws.has_l,
            &ws.has_u,
            mu,
        );
        let merit_soc = phi_soc + nu * c_soc_norm;
        let ared = merit_cur - merit_soc;

        if pred > 1e-16 && ared >= eta * pred {
            *f_new_out = ft;
            return Ok(true);
        }
    }

    Ok(false)
}

fn recover_bound_multipliers(ws: &mut TruncatedNewtonSqpWorkspace, mu: f64) {
    for i in 0..ws.n {
        let r = ws.grad[i] + ws.jt_lam[i];
        let mut zl = 0.0_f64;
        let mut zu = 0.0_f64;

        if ws.has_l[i] {
            let xl = (ws.x[i] - ws.lower[i]).max(0.0);

            if r > 0.0 && xl <= 1e-2 {
                zl = r;
            } else if mu > 0.0 {
                zl = (mu / xl.max(1e-16)).min(1e16);
            }
        }

        if ws.has_u[i] {
            let ux = (ws.upper[i] - ws.x[i]).max(0.0);

            if r < 0.0 && ux <= 1e-2 {
                zu = -r;
            } else if mu > 0.0 {
                zu = (mu / ux.max(1e-16)).min(1e16);
            }
        }

        ws.z_l[i] = zl;
        ws.z_u[i] = zu;
    }
}

fn compute_kkt_residuals(ws: &TruncatedNewtonSqpWorkspace, mu: f64) -> (f64, f64, f64, f64) {
    let mut primal = 0.0_f64;

    for &hv in &ws.h {
        primal = primal.max(hv.abs());
    }

    for &gv in &ws.g {
        primal = primal.max(gv.max(0.0));
    }

    let mut primal_slack = primal;

    for j in 0..ws.m_g {
        primal_slack = primal_slack.max((ws.g[j] + ws.s[j]).abs());
    }

    let mut dual = 0.0_f64;
    let mut dual_scaled = 0.0_f64;

    for i in 0..ws.n {
        let r = ws.grad[i] + ws.jt_lam[i] - ws.z_l[i] + ws.z_u[i];
        dual = dual.max(r.abs());
        dual_scaled = dual_scaled.max((ws.dx_scale[i] * r).abs());
    }

    let mut comp_0 = 0.0_f64;
    let mut comp_mu = 0.0_f64;

    for j in 0..ws.m_g {
        comp_0 = comp_0.max((ws.lambda_g[j] * ws.g[j]).abs());
        comp_mu = comp_mu.max((ws.s[j] * ws.lambda_g[j] - mu).abs());
    }

    for i in 0..ws.n {
        if ws.has_l[i] {
            let xl = ws.x[i] - ws.lower[i];
            comp_0 = comp_0.max((ws.z_l[i] * xl).abs());
            comp_mu = comp_mu.max((ws.z_l[i] * xl - mu).abs());
        }

        if ws.has_u[i] {
            let ux = ws.upper[i] - ws.x[i];
            comp_0 = comp_0.max((ws.z_u[i] * ux).abs());
            comp_mu = comp_mu.max((ws.z_u[i] * ux - mu).abs());
        }
    }

    let e_mu = primal_slack.max(dual_scaled).max(comp_mu);

    (primal, dual, comp_0, e_mu)
}

#[allow(clippy::too_many_arguments)]
fn barrier_phi(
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

#[inline]
fn constraint_l2_norm(h: &[f64], g: &[f64], s: &[f64]) -> f64 {
    let mut sq = 0.0_f64;

    for &hv in h {
        sq += hv * hv;
    }

    for j in 0..g.len() {
        let r = g[j] + s[j];
        sq += r * r;
    }

    sq.sqrt()
}

#[inline]
fn positive_tr_root(uu: f64, ud: f64, dd: f64, delta_sq: f64) -> f64 {
    let rem = (delta_sq - uu).max(0.0);

    if dd <= 1e-300 {
        return 0.0;
    }

    let disc = (ud * ud + dd * rem).max(0.0).sqrt();

    if ud >= 0.0 {
        rem / (ud + disc).max(1e-300)
    } else {
        (-ud + disc) / dd
    }
}

#[inline]
fn pair_dot(ax: &[f64], as_: &[f64], bx: &[f64], bs: &[f64]) -> f64 {
    let mut sum = 0.0_f64;

    for (&a, &b) in ax.iter().zip(bx.iter()) {
        sum += a * b;
    }

    for (&a, &b) in as_.iter().zip(bs.iter()) {
        sum += a * b;
    }

    sum
}

#[inline]
fn pair_norm(ax: &[f64], as_: &[f64]) -> f64 {
    pair_dot(ax, as_, ax, as_).sqrt()
}
