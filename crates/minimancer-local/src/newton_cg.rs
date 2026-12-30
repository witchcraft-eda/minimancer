//! Matrix-free Steihaug–Toint Trust-Region Newton-CG (`TrustRegionNewtonCg`).
//!
//! Solves smooth large-scale unconstrained minimization problems
//! $\min_{x \in \mathbb{R}^n} f(x)$ using only gradients $\nabla f(x)$ and
//! directional Hessian-vector products $\nabla^2 f(x) v$ ([`HessianVectorProduct`]),
//! in strictly $O(n)$ memory and **zero warm-loop heap allocations**.
//!
//! Supports:
//! - Symmetric positive-definite preconditioning ($M^{-1}$) in the $M$-norm
//!   trust region $\|p\|_M \le \Delta_k$ without requiring explicit $M$.
//! - Exact negative-curvature boundary termination ($d^\top H d \le 0$).
//! - Optional zero-allocation Lanczos negative-curvature saddle-point escape
//!   when encountering stationary saddle points ($\|\nabla f\| \le \text{tol}$,
//!   $\lambda_{\min}(\nabla^2 f) < 0$).
//! - Eisenstat–Walker superlinear/quadratic forcing sequence.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    Error, HessianVectorProduct, OptimizationResult, Preconditioner, Result, StopSignal,
    TerminationReason,
};

use crate::deriv::central_diff_grad_with_f0_into;

const MAX_LANCZOS_STEPS: usize = 24;

/// Configuration options for [`TrustRegionNewtonCg`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrustRegionNewtonCgOptions {
    /// Maximum outer trust-region iterations (default `500`).
    pub max_iterations: usize,
    /// Maximum inner Steihaug–Toint CG iterations per outer step (`0` = `dim`, default `0`).
    pub max_cg_iterations: usize,
    /// Gradient infinity-norm stopping tolerance $\|\nabla f(x)\|_\infty \le \text{grad\_tol}$ (default `1e-8`).
    pub grad_tol: f64,
    /// Minimum trust-region radius before stagnation exit (default `1e-12`).
    pub min_trust_radius: f64,
    /// Initial trust-region radius $\Delta_0 > 0$ (default `1.0`).
    pub initial_trust_radius: f64,
    /// Maximum trust-region radius $\Delta_{\max}$ (default `1e4`).
    pub max_trust_radius: f64,
    /// Step acceptance threshold $\eta \in (0, 0.25)$ (default `0.1`).
    pub eta: f64,
    /// Eisenstat–Walker forcing exponent $\theta \in (0, 1]$ for
    /// $\|r\| \le \min(0.5, \|g\|^\theta) \|g\|$ (default `0.5`).
    pub cg_tol_exponent: f64,
    /// Probe for negative curvature via matrix-free Lanczos when first-order
    /// stationarity is reached to escape strict saddle points (default `true`).
    pub escape_saddle_points: bool,
    /// Minimum negative eigenvalue magnitude $-\lambda_{\min} > \text{second\_order\_tol}$
    /// required to trigger a saddle-escape step (default `1e-6`).
    pub second_order_tol: f64,
    /// Number of Lanczos steps for saddle-point negative-curvature probing (default `15`).
    pub saddle_probe_steps: usize,
}

impl Default for TrustRegionNewtonCgOptions {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            max_cg_iterations: 0,
            grad_tol: 1e-8,
            min_trust_radius: 1e-12,
            initial_trust_radius: 1.0,
            max_trust_radius: 1e4,
            eta: 0.1,
            cg_tol_exponent: 0.5,
            escape_saddle_points: true,
            second_order_tol: 1e-6,
            saddle_probe_steps: 15,
        }
    }
}

/// Summary of a zero-allocation [`TrustRegionNewtonCg::solve_in_place`] run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrustRegionNewtonCgStepSummary {
    /// Final objective value $f(x^*)$.
    pub value: f64,
    /// Final gradient infinity norm $\|\nabla f(x^*)\|_\infty$.
    pub grad_norm: f64,
    /// Total objective evaluations.
    pub evaluations: usize,
    /// Total gradient evaluations.
    pub gradient_evaluations: usize,
    /// Total Hessian-vector product evaluations.
    pub hvp_evaluations: usize,
    /// Total inner CG iterations across all outer steps.
    pub cg_iterations: usize,
    /// Number of steps terminated due to negative curvature or saddle escape.
    pub negative_curvature_steps: usize,
    /// Outer trust-region iterations completed.
    pub iterations: usize,
    /// Termination status.
    pub termination: TerminationReason,
}

/// Reusable $O(n)$ workspace guaranteeing **zero heap allocations** inside warm
/// [`TrustRegionNewtonCg`] iterations.
pub struct TrustRegionNewtonCgWorkspace {
    dim: usize,
    x: Vec<f64>,
    x_trial: Vec<f64>,
    g: Vec<f64>,
    g_trial: Vec<f64>,
    p: Vec<f64>,
    r: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
    hd: Vec<f64>,
    fd_work: Vec<f64>,
    // Fixed-size stack-equivalent Lanczos probe buffers (zero alloc, O(1) size).
    lanczos_alpha: [f64; MAX_LANCZOS_STEPS],
    lanczos_beta: [f64; MAX_LANCZOS_STEPS],
    lanczos_t: [f64; MAX_LANCZOS_STEPS * MAX_LANCZOS_STEPS],
    lanczos_u: [f64; MAX_LANCZOS_STEPS * MAX_LANCZOS_STEPS],
    lanczos_eigvals: [f64; MAX_LANCZOS_STEPS],
}

impl TrustRegionNewtonCgWorkspace {
    /// Pre-allocate all $O(n)$ buffers required for `dim` optimization variables.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0`.
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter(
                "TrustRegionNewtonCgWorkspace requires dim >= 1",
            ));
        }

        Ok(Self {
            dim,
            x: vec![0.0_f64; dim],
            x_trial: vec![0.0_f64; dim],
            g: vec![0.0_f64; dim],
            g_trial: vec![0.0_f64; dim],
            p: vec![0.0_f64; dim],
            r: vec![0.0_f64; dim],
            y: vec![0.0_f64; dim],
            d: vec![0.0_f64; dim],
            hd: vec![0.0_f64; dim],
            fd_work: vec![0.0_f64; dim],
            lanczos_alpha: [0.0; MAX_LANCZOS_STEPS],
            lanczos_beta: [0.0; MAX_LANCZOS_STEPS],
            lanczos_t: [0.0; MAX_LANCZOS_STEPS * MAX_LANCZOS_STEPS],
            lanczos_u: [0.0; MAX_LANCZOS_STEPS * MAX_LANCZOS_STEPS],
            lanczos_eigvals: [0.0; MAX_LANCZOS_STEPS],
        })
    }

    /// Borrow the current solution vector stored in this workspace.
    #[inline]
    #[must_use]
    pub fn current_x(&self) -> &[f64] {
        &self.x
    }

    /// Borrow the current gradient vector stored in this workspace.
    #[inline]
    #[must_use]
    pub fn current_grad(&self) -> &[f64] {
        &self.g
    }
}

/// Matrix-free Steihaug–Toint Trust-Region Newton-CG solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrustRegionNewtonCg {
    options: TrustRegionNewtonCgOptions,
}

impl TrustRegionNewtonCg {
    /// Create a new [`TrustRegionNewtonCg`] solver with explicit options.
    #[inline]
    #[must_use]
    pub const fn new(options: TrustRegionNewtonCgOptions) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &TrustRegionNewtonCgOptions {
        &self.options
    }

    /// Minimize `problem` starting from `x0` using `problem`'s built-in
    /// preconditioner (if provided) or the identity preconditioner.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, non-finite inputs, or
    /// callback failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<OptimizationResult>
    where
        P: HessianVectorProduct + ?Sized,
        S: StopSignal + ?Sized,
    {
        let mut ws = TrustRegionNewtonCgWorkspace::new(problem.dim())?;
        let summary = self.solve_in_place(problem, x0, stop, &mut ws)?;

        Ok(OptimizationResult {
            x: ws.x.clone(),
            value: summary.value,
            grad_norm: summary.grad_norm,
            constraint_violation: 0.0,
            evaluations: summary.evaluations,
            gradient_evaluations: summary.gradient_evaluations,
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    /// Minimize `problem` starting from `x0` with an external [`Preconditioner`].
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, non-finite inputs, or
    /// callback failures.
    pub fn solve_with_preconditioner<P, M, S>(
        &self,
        problem: &P,
        precond: &M,
        x0: &[f64],
        stop: &S,
    ) -> Result<OptimizationResult>
    where
        P: HessianVectorProduct + ?Sized,
        M: Preconditioner + ?Sized,
        S: StopSignal + ?Sized,
    {
        let mut ws = TrustRegionNewtonCgWorkspace::new(problem.dim())?;
        let summary =
            self.solve_in_place_with_preconditioner(problem, Some(precond), x0, stop, &mut ws)?;

        Ok(OptimizationResult {
            x: ws.x.clone(),
            value: summary.value,
            grad_norm: summary.grad_norm,
            constraint_violation: 0.0,
            evaluations: summary.evaluations,
            gradient_evaluations: summary.gradient_evaluations,
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    /// Minimize `problem` reusing `ws` with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, non-finite inputs, or
    /// callback failures.
    pub fn solve_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
        ws: &mut TrustRegionNewtonCgWorkspace,
    ) -> Result<TrustRegionNewtonCgStepSummary>
    where
        P: HessianVectorProduct + ?Sized,
        S: StopSignal + ?Sized,
    {
        self.solve_in_place_with_preconditioner::<P, minimancer_core::IdentityPreconditioner, S>(
            problem, None, x0, stop, ws,
        )
    }

    /// Minimize `problem` reusing `ws` with an optional external [`Preconditioner`]
    /// and **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, dimension mismatches, non-finite inputs, or
    /// callback failures.
    #[allow(clippy::too_many_lines)]
    pub fn solve_in_place_with_preconditioner<P, M, S>(
        &self,
        problem: &P,
        precond: Option<&M>,
        x0: &[f64],
        stop: &S,
        ws: &mut TrustRegionNewtonCgWorkspace,
    ) -> Result<TrustRegionNewtonCgStepSummary>
    where
        P: HessianVectorProduct + ?Sized,
        M: Preconditioner + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();

        if x0.len() != n || ws.dim != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }

        if let Some(m) = precond
            && m.dim() != n
        {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: m.dim(),
            });
        }

        if !x0.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        if !(0.0 < self.options.eta && self.options.eta < 0.25)
            || !(self.options.initial_trust_radius > 0.0
                && self.options.initial_trust_radius.is_finite())
            || !self.options.max_trust_radius.is_finite()
            || self.options.max_trust_radius < self.options.initial_trust_radius
        {
            return Err(Error::InvalidParameter(
                "invalid TrustRegionNewtonCg trust-region parameters",
            ));
        }

        ws.x.copy_from_slice(x0);

        let mut evaluations = 0_usize;
        let mut gradient_evaluations = 0_usize;
        let mut hvp_evaluations = 0_usize;
        let mut cg_iterations = 0_usize;
        let mut negative_curvature_steps = 0_usize;

        let mut fx = eval_obj_and_grad(
            problem,
            &ws.x,
            &mut ws.fd_work,
            &mut ws.g,
            &mut evaluations,
            &mut gradient_evaluations,
        )?;

        let mut grad_norm = inf_norm(&ws.g);
        let mut delta = self.options.initial_trust_radius;
        let max_cg = if self.options.max_cg_iterations == 0 {
            n
        } else {
            self.options.max_cg_iterations
        };

        let mut iterations = 0_usize;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut saddle_seed = 1_u64;

        while iterations < self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            if grad_norm <= self.options.grad_tol {
                if self.options.escape_saddle_points
                    && let Some((lambda_min, dir_ok)) = probe_negative_curvature_lanczos(
                        problem,
                        self.options.saddle_probe_steps,
                        self.options.second_order_tol,
                        saddle_seed,
                        ws,
                        &mut hvp_evaluations,
                    )?
                    && dir_ok
                {
                    saddle_seed = saddle_seed.wrapping_add(1);

                    // Pick the sign along unit eigenvector `ws.p` that does not
                    // ascend along `g` and yields function decrease.
                    let g_dot_v = dot(&ws.g, &ws.p);
                    let sign = if g_dot_v > 0.0 { -1.0 } else { 1.0 };
                    let step_len = delta.max(1e-2).min(self.options.max_trust_radius);

                    for slot in ws.p.iter_mut().take(n) {
                        *slot *= sign * step_len;
                    }

                    let pred =
                        -((g_dot_v * sign * step_len) + 0.5 * lambda_min * step_len * step_len);

                    let mut accepted_saddle = false;
                    let mut scale = 1.0_f64;

                    for _ in 0..12 {
                        for i in 0..n {
                            ws.x_trial[i] = ws.x[i] + scale * ws.p[i];
                        }

                        if let Ok(f_trial) = eval_obj_and_grad(
                            problem,
                            &ws.x_trial,
                            &mut ws.fd_work,
                            &mut ws.g_trial,
                            &mut evaluations,
                            &mut gradient_evaluations,
                        ) && f_trial.is_finite()
                            && f_trial < fx - 1e-12 * pred.abs().max(1e-15)
                        {
                            fx = f_trial;
                            ws.x.copy_from_slice(&ws.x_trial);
                            ws.g.copy_from_slice(&ws.g_trial);
                            grad_norm = inf_norm(&ws.g);
                            delta = (scale * step_len).clamp(
                                self.options.min_trust_radius,
                                self.options.max_trust_radius,
                            );
                            negative_curvature_steps += 1;
                            iterations += 1;
                            accepted_saddle = true;
                            break;
                        }

                        scale *= 0.5;
                    }

                    if accepted_saddle {
                        continue;
                    }
                }

                termination = TerminationReason::GradientTolerance;
                break;
            }

            // Solve Steihaug–Toint preconditioned trust-region subproblem in O(n) memory.
            let cg_out = steihaug_toint_cg(
                problem,
                precond,
                delta,
                max_cg,
                self.options.cg_tol_exponent,
                ws,
                &mut hvp_evaluations,
            )?;
            cg_iterations += cg_out.iters;

            if cg_out.negative_curvature {
                negative_curvature_steps += 1;
            }

            if !cg_out.pred.is_finite() || cg_out.pred <= 0.0 || cg_out.p_m_norm <= 0.0 {
                termination = TerminationReason::Stalled;
                break;
            }

            for i in 0..n {
                ws.x_trial[i] = ws.x[i] + ws.p[i];
            }

            let eval_res = if problem.has_gradient() {
                eval_obj_and_grad(
                    problem,
                    &ws.x_trial,
                    &mut ws.fd_work,
                    &mut ws.g_trial,
                    &mut evaluations,
                    &mut gradient_evaluations,
                )
            } else {
                evaluations += 1;
                problem.eval(&ws.x_trial)
            };

            let (rho, f_trial_ok) = match eval_res {
                Ok(ft) if ft.is_finite() => ((fx - ft) / cg_out.pred, Some(ft)),
                _ => (-1.0, None),
            };

            if rho < 0.25 {
                delta = 0.25 * cg_out.p_m_norm.min(delta);
            } else if rho > 0.75 && cg_out.hit_boundary {
                delta = (2.0 * delta).min(self.options.max_trust_radius);
            }

            if rho > self.options.eta
                && let Some(f_trial) = f_trial_ok
            {
                ws.x.copy_from_slice(&ws.x_trial);
                fx = f_trial;

                if problem.has_gradient() {
                    ws.g.copy_from_slice(&ws.g_trial);
                } else {
                    let fd_evals = central_diff_grad_with_f0_into(
                        problem,
                        &ws.x,
                        Some(fx),
                        None,
                        None,
                        &mut ws.fd_work,
                        &mut ws.g,
                    )?;
                    evaluations += fd_evals;
                    gradient_evaluations += 1;
                }

                grad_norm = inf_norm(&ws.g);
            }

            iterations += 1;

            if delta < self.options.min_trust_radius {
                termination = if grad_norm <= self.options.grad_tol * 10.0 {
                    TerminationReason::GradientTolerance
                } else {
                    TerminationReason::StepTolerance
                };
                break;
            }
        }

        Ok(TrustRegionNewtonCgStepSummary {
            value: fx,
            grad_norm,
            evaluations,
            gradient_evaluations,
            hvp_evaluations,
            cg_iterations,
            negative_curvature_steps,
            iterations,
            termination,
        })
    }
}

struct SteihaugCgResult {
    pred: f64,
    p_m_norm: f64,
    iters: usize,
    hit_boundary: bool,
    negative_curvature: bool,
}

fn apply_prec<P, M>(
    problem: &P,
    precond: Option<&M>,
    x: &[f64],
    r: &[f64],
    y: &mut [f64],
) -> Result<()>
where
    P: HessianVectorProduct + ?Sized,
    M: Preconditioner + ?Sized,
{
    if let Some(m) = precond {
        m.apply(r, y)
    } else if problem.has_preconditioner() {
        problem.apply_preconditioner(x, r, y)
    } else {
        y.copy_from_slice(r);
        Ok(())
    }
}

/// Preconditioned Steihaug–Toint CG in $M$-norm trust region $\|p\|_M \le \Delta$.
#[allow(clippy::too_many_arguments)]
fn steihaug_toint_cg<P, M>(
    problem: &P,
    precond: Option<&M>,
    delta: f64,
    max_cg: usize,
    tol_exp: f64,
    ws: &mut TrustRegionNewtonCgWorkspace,
    hvp_evals: &mut usize,
) -> Result<SteihaugCgResult>
where
    P: HessianVectorProduct + ?Sized,
    M: Preconditioner + ?Sized,
{
    let n = ws.dim;
    let delta_sq = delta * delta;

    ws.p.fill(0.0);
    ws.r.copy_from_slice(&ws.g);
    apply_prec(problem, precond, &ws.x, &ws.r, &mut ws.y)?;

    let mut ry = dot(&ws.r, &ws.y);

    if !ry.is_finite() || ry <= 0.0 {
        return Ok(SteihaugCgResult {
            pred: 0.0,
            p_m_norm: 0.0,
            iters: 0,
            hit_boundary: false,
            negative_curvature: false,
        });
    }

    for i in 0..n {
        ws.d[i] = -ws.y[i];
    }

    let r0_norm = ry.sqrt();
    let cg_tol = (0.5_f64.min(r0_norm.powf(tol_exp)) * r0_norm).max(1e-14 * r0_norm);

    let mut p_m_p = 0.0_f64;
    let mut p_m_d = 0.0_f64;
    let mut d_m_d = ry;
    let mut q_val = 0.0_f64;
    let mut iters = 0_usize;

    for _ in 0..max_cg {
        problem.eval_hvp(&ws.x, &ws.d, &mut ws.hd)?;
        *hvp_evals += 1;
        iters += 1;

        let dhd = dot(&ws.d, &ws.hd);
        let r_dot_d = dot(&ws.r, &ws.d);

        if !dhd.is_finite() || dhd <= 1e-18 * d_m_d.max(1.0) {
            // Non-positive curvature along `d`: step to trust-region boundary
            // picking the root yielding strictly larger quadratic model decrease.
            let (tau_pos, tau_neg) = trust_region_boundary_roots(p_m_p, p_m_d, d_m_d, delta_sq);
            let q_pos = q_val + tau_pos * r_dot_d + 0.5 * tau_pos * tau_pos * dhd;
            let q_neg = q_val + tau_neg * r_dot_d + 0.5 * tau_neg * tau_neg * dhd;
            let (tau, q_best) = if q_pos <= q_neg {
                (tau_pos, q_pos)
            } else {
                (tau_neg, q_neg)
            };

            for i in 0..n {
                ws.p[i] += tau * ws.d[i];
            }

            return Ok(SteihaugCgResult {
                pred: -q_best,
                p_m_norm: delta,
                iters,
                hit_boundary: true,
                negative_curvature: true,
            });
        }

        let alpha = ry / dhd;
        let p_m_p_next = p_m_p + 2.0 * alpha * p_m_d + alpha * alpha * d_m_d;

        if p_m_p_next >= delta_sq {
            let (tau_pos, _) = trust_region_boundary_roots(p_m_p, p_m_d, d_m_d, delta_sq);
            let q_final = q_val + tau_pos * r_dot_d + 0.5 * tau_pos * tau_pos * dhd;

            for i in 0..n {
                ws.p[i] += tau_pos * ws.d[i];
            }

            return Ok(SteihaugCgResult {
                pred: -q_final,
                p_m_norm: delta,
                iters,
                hit_boundary: true,
                negative_curvature: false,
            });
        }

        for i in 0..n {
            ws.p[i] += alpha * ws.d[i];
            ws.r[i] += alpha * ws.hd[i];
        }

        q_val += alpha * r_dot_d + 0.5 * alpha * alpha * dhd;
        p_m_p = p_m_p_next;

        apply_prec(problem, precond, &ws.x, &ws.r, &mut ws.y)?;
        let ry_new = dot(&ws.r, &ws.y);

        if !ry_new.is_finite() || ry_new <= 0.0 || ry_new.sqrt() <= cg_tol {
            return Ok(SteihaugCgResult {
                pred: -q_val,
                p_m_norm: p_m_p.max(0.0).sqrt(),
                iters,
                hit_boundary: false,
                negative_curvature: false,
            });
        }

        let beta = ry_new / ry;
        let p_r_new = dot(&ws.p, &ws.r);
        let r_new_d = dot(&ws.r, &ws.d);

        p_m_d = -p_r_new + beta * (p_m_d + alpha * d_m_d);
        d_m_d = (ry_new - 2.0 * beta * r_new_d + beta * beta * d_m_d).max(1e-30);
        ry = ry_new;

        for i in 0..n {
            ws.d[i] = -ws.y[i] + beta * ws.d[i];
        }
    }

    Ok(SteihaugCgResult {
        pred: -q_val,
        p_m_norm: p_m_p.max(0.0).sqrt(),
        iters,
        hit_boundary: false,
        negative_curvature: false,
    })
}

/// Solve `d_m_d * tau^2 + 2 * p_m_d * tau + (p_m_p - delta_sq) = 0`, returning
/// `(tau_pos >= 0, tau_neg <= 0)` without catastrophic cancellation.
#[inline]
fn trust_region_boundary_roots(p_m_p: f64, p_m_d: f64, d_m_d: f64, delta_sq: f64) -> (f64, f64) {
    let rem = (delta_sq - p_m_p).max(0.0);
    let disc = (p_m_d * p_m_d + d_m_d * rem).max(0.0).sqrt();

    if d_m_d <= 1e-300 {
        return (0.0, 0.0);
    }

    if p_m_d >= 0.0 {
        let denom = (p_m_d + disc).max(1e-300);
        let tau_pos = rem / denom;
        let tau_neg = -(p_m_d + disc) / d_m_d;
        (tau_pos, tau_neg)
    } else {
        let tau_pos = (-p_m_d + disc) / d_m_d;
        let denom = (-p_m_d + disc).max(1e-300);
        let tau_neg = -rem / denom;
        (tau_pos, tau_neg)
    }
}

/// Zero-allocation two-pass Lanczos probe for detecting negative curvature
/// $\lambda_{\min}(\nabla^2 f(x)) < -\text{tol}$ at a stationary saddle point.
///
/// If negative curvature is found, writes a unit negative-curvature eigenvector
/// into `ws.p` and returns `Ok(Some((lambda_min, true)))`.
fn probe_negative_curvature_lanczos<P: HessianVectorProduct + ?Sized>(
    problem: &P,
    max_steps: usize,
    second_order_tol: f64,
    seed: u64,
    ws: &mut TrustRegionNewtonCgWorkspace,
    hvp_evals: &mut usize,
) -> Result<Option<(f64, bool)>> {
    let n = ws.dim;
    let steps = max_steps.clamp(1, MAX_LANCZOS_STEPS).min(n);

    // Deterministic dense probe vector (non-zero projection on every coordinate).
    fill_deterministic_unit_vec(&mut ws.d, seed);
    ws.r.fill(0.0);

    let mut actual_k = 0_usize;
    let mut beta_prev = 0.0_f64;

    for j in 0..steps {
        problem.eval_hvp(&ws.x, &ws.d, &mut ws.hd)?;
        *hvp_evals += 1;

        let alpha = dot(&ws.d, &ws.hd);

        if !alpha.is_finite() {
            return Ok(None);
        }

        ws.lanczos_alpha[j] = alpha;
        actual_k = j + 1;

        let mut beta_sq = 0.0_f64;

        for i in 0..n {
            let wi = ws.hd[i] - alpha * ws.d[i] - beta_prev * ws.r[i];
            ws.y[i] = wi;
            beta_sq += wi * wi;
        }

        let beta = beta_sq.sqrt();
        ws.lanczos_beta[j] = beta;

        if !beta.is_finite() || beta <= 1e-12 {
            break;
        }

        let inv_beta = 1.0 / beta;
        ws.r.copy_from_slice(&ws.d);

        for i in 0..n {
            ws.d[i] = ws.y[i] * inv_beta;
        }

        beta_prev = beta;
    }

    if actual_k == 0 {
        return Ok(None);
    }

    // Build symmetric tridiagonal matrix T (actual_k x actual_k) and eigensolve via Jacobi.
    ws.lanczos_t[..actual_k * actual_k].fill(0.0);

    for j in 0..actual_k {
        ws.lanczos_t[j * actual_k + j] = ws.lanczos_alpha[j];

        if j + 1 < actual_k {
            let b = ws.lanczos_beta[j];
            ws.lanczos_t[j * actual_k + (j + 1)] = b;
            ws.lanczos_t[(j + 1) * actual_k + j] = b;
        }
    }

    jacobi_symmetric_eigen_small(
        actual_k,
        &mut ws.lanczos_t[..actual_k * actual_k],
        &mut ws.lanczos_u[..actual_k * actual_k],
        &mut ws.lanczos_eigvals[..actual_k],
    );

    let mut min_idx = 0_usize;
    let mut min_val = ws.lanczos_eigvals[0];

    for (j, &ev) in ws.lanczos_eigvals.iter().enumerate().take(actual_k).skip(1) {
        if ev < min_val {
            min_val = ev;
            min_idx = j;
        }
    }

    if min_val >= -second_order_tol {
        return Ok(None);
    }

    // Pass 2: Reconstruct the Ritz eigenvector `ws.p = sum_j u[j, min_idx] * q_j`
    // in O(n) memory without storing the Lanczos basis!
    fill_deterministic_unit_vec(&mut ws.d, seed);
    ws.r.fill(0.0);
    ws.p.fill(0.0);
    beta_prev = 0.0;

    for j in 0..actual_k {
        let coeff = ws.lanczos_u[j * actual_k + min_idx];

        for i in 0..n {
            ws.p[i] += coeff * ws.d[i];
        }

        if j + 1 >= actual_k {
            break;
        }

        problem.eval_hvp(&ws.x, &ws.d, &mut ws.hd)?;
        *hvp_evals += 1;

        let alpha = ws.lanczos_alpha[j];
        let beta = ws.lanczos_beta[j];

        if beta <= 1e-12 {
            break;
        }

        let inv_beta = 1.0 / beta;

        for i in 0..n {
            ws.y[i] = (ws.hd[i] - alpha * ws.d[i] - beta_prev * ws.r[i]) * inv_beta;
        }

        ws.r.copy_from_slice(&ws.d);
        ws.d.copy_from_slice(&ws.y);
        beta_prev = beta;
    }

    let p_norm = dot(&ws.p, &ws.p).sqrt();

    if !p_norm.is_finite() || p_norm <= 1e-14 {
        return Ok(None);
    }

    let inv_p = 1.0 / p_norm;

    for slot in &mut ws.p {
        *slot *= inv_p;
    }

    // Verify exact Rayleigh quotient on the reconstructed unit vector.
    problem.eval_hvp(&ws.x, &ws.p, &mut ws.hd)?;
    *hvp_evals += 1;
    let rayleigh = dot(&ws.p, &ws.hd);

    if rayleigh.is_finite() && rayleigh < -second_order_tol {
        Ok(Some((rayleigh, true)))
    } else {
        Ok(None)
    }
}

fn fill_deterministic_unit_vec(v: &mut [f64], seed: u64) {
    let mut state = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut norm_sq = 0.0_f64;

    for slot in v.iter_mut() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let bits = (state >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
        let val = 2.0 * bits - 1.0;
        *slot = val;
        norm_sq += val * val;
    }

    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-30);

    for slot in v.iter_mut() {
        *slot *= inv_norm;
    }
}

/// Zero-allocation classical Jacobi symmetric eigensolver for small `k × k`
/// symmetric row-major matrices (`a` is destroyed, eigenvectors returned as
/// columns of `u`, eigenvalues in `eigvals`).
pub(crate) fn jacobi_symmetric_eigen_small(
    k: usize,
    a: &mut [f64],
    u: &mut [f64],
    eigvals: &mut [f64],
) {
    for r in 0..k {
        for c in 0..k {
            u[r * k + c] = if r == c { 1.0 } else { 0.0 };
        }
    }

    if k <= 1 {
        if k == 1 {
            eigvals[0] = a[0];
        }

        return;
    }

    let max_sweeps = 64;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;

        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                max_off = max_off.max(apq.abs());

                if apq.abs() <= 1e-15 * (a[p * k + p].abs() + a[q * k + q].abs()).max(1e-30) {
                    continue;
                }

                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;

                for r in 0..k {
                    if r == p || r == q {
                        continue;
                    }

                    let arp = a[r * k + p];
                    let arq = a[r * k + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a[r * k + p] = new_rp;
                    a[p * k + r] = new_rp;
                    a[r * k + q] = new_rq;
                    a[q * k + r] = new_rq;
                }

                for r in 0..k {
                    let urp = u[r * k + p];
                    let urq = u[r * k + q];
                    u[r * k + p] = c * urp - s * urq;
                    u[r * k + q] = s * urp + c * urq;
                }
            }
        }

        if max_off <= 1e-15 {
            break;
        }
    }

    for i in 0..k {
        eigvals[i] = a[i * k + i];
    }
}

fn eval_obj_and_grad<P: HessianVectorProduct + ?Sized>(
    problem: &P,
    x: &[f64],
    fd_work: &mut [f64],
    grad_out: &mut [f64],
    evaluations: &mut usize,
    gradient_evaluations: &mut usize,
) -> Result<f64> {
    if problem.has_gradient() {
        let fx = problem.eval_with_grad(x, grad_out)?;
        *evaluations += 1;
        *gradient_evaluations += 1;

        if !fx.is_finite() || !grad_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(fx)
    } else {
        let fx = problem.eval(x)?;
        *evaluations += 1;

        if !fx.is_finite() {
            return Err(Error::NonFinite);
        }

        let fd_evals =
            central_diff_grad_with_f0_into(problem, x, Some(fx), None, None, fd_work, grad_out)?;
        *evaluations += fd_evals;
        *gradient_evaluations += 1;

        Ok(fx)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;

    for (&ai, &bi) in a.iter().zip(b.iter()) {
        s += ai * bi;
    }

    s
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}
