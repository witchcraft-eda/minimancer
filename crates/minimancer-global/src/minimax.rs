//! Continuous-box robust minimax optimization ([`RobustMinimaxSolver`]) solving
//! $\min_{\mathbf{x} \in \mathcal{X}} \max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}, \boldsymbol{\theta})$
//! over continuous PVT / uncertainty boxes $\Theta$.
//!
//! Pairs multi-start adversarial inner maximization (`L-BFGS-B` + `BOBYQA` +
//! optional mathematically certified [`CertifiedGlobalMinimizer`] verification)
//! that discovers hidden **interior worst-case corners** missed by classical
//! $2^d$ vertex grids with outer cutting-plane / smooth log-sum-exp design
//! centering (`Cpk` and worst-case specification margin).

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::normal_inv_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interval::{EnclosureError, Interval, MultiTaylorModel};
use broomstick_stats::qmc::OwenSobol;
use minimancer_core::{
    Bounds, CounterRng, Error, Objective, Result, StopSignal, TerminationReason,
};
use minimancer_local::{Bobyqa, BobyqaOptions, LbfgsB, LbfgsBOptions};

use crate::certified::{CertifiedGlobalMinimizer, CertifiedGlobalOptions, CertifiedOptimum};

/// Two-block objective $f(\mathbf{x}, \boldsymbol{\theta})$ over a design domain
/// $\mathcal{X}$ and a continuous uncertainty / PVT box $\Theta$.
pub trait RobustObjective {
    /// Dimension of design vector $\mathbf{x} \in \mathcal{X}$.
    fn design_dim(&self) -> usize;

    /// Dimension of continuous uncertainty vector $\boldsymbol{\theta} \in \Theta$.
    fn uncertainty_dim(&self) -> usize;

    /// Evaluate $f(\mathbf{x}, \boldsymbol{\theta})$ (to be minimized over $\mathbf{x}$
    /// in worst-case over $\boldsymbol{\theta}$).
    ///
    /// # Errors
    ///
    /// Propagates domain or evaluation failures.
    fn eval(&self, x: &[f64], theta: &[f64]) -> Result<f64>;

    /// Box bounds $\mathcal{X}$ for the design vector $\mathbf{x}$.
    fn design_bounds(&self) -> &Bounds;

    /// Continuous uncertainty box $\Theta$ for the environmental / PVT vector $\boldsymbol{\theta}$.
    fn uncertainty_bounds(&self) -> &Bounds;

    /// Return `true` when [`Self::eval_with_theta_grad`] supplies exact $\nabla_{\boldsymbol{\theta}} f$.
    #[inline]
    fn has_theta_gradient(&self) -> bool {
        false
    }

    /// Evaluate $f(\mathbf{x}, \boldsymbol{\theta})$ and write $\nabla_{\boldsymbol{\theta}} f(\mathbf{x}, \boldsymbol{\theta})$
    /// into `grad_theta_out` (`len == uncertainty_dim()`).
    ///
    /// # Errors
    ///
    /// Propagates domain or evaluation failures.
    fn eval_with_theta_grad(
        &self,
        x: &[f64],
        theta: &[f64],
        grad_theta_out: &mut [f64],
    ) -> Result<f64> {
        let _ = grad_theta_out;
        self.eval(x, theta)
    }

    /// Return `true` when [`Self::eval_with_design_grad`] supplies exact $\nabla_{\mathbf{x}} f$.
    #[inline]
    fn has_design_gradient(&self) -> bool {
        false
    }

    /// Evaluate $f(\mathbf{x}, \boldsymbol{\theta})$ and write $\nabla_{\mathbf{x}} f(\mathbf{x}, \boldsymbol{\theta})$
    /// into `grad_x_out` (`len == design_dim()`).
    ///
    /// # Errors
    ///
    /// Propagates domain or evaluation failures.
    fn eval_with_design_grad(
        &self,
        x: &[f64],
        theta: &[f64],
        grad_x_out: &mut [f64],
    ) -> Result<f64> {
        let _ = grad_x_out;
        self.eval(x, theta)
    }
}

/// Closure wrapper implementing [`RobustObjective`] for quick prototyping and tests.
pub struct FnRobustObjective<F> {
    design_bounds: Bounds,
    uncertainty_bounds: Bounds,
    func: F,
}

impl<F> FnRobustObjective<F>
where
    F: Fn(&[f64], &[f64]) -> Result<f64>,
{
    /// Construct a derivative-free [`RobustObjective`] from bounds and a closure.
    #[must_use]
    pub const fn new(design_bounds: Bounds, uncertainty_bounds: Bounds, func: F) -> Self {
        Self {
            design_bounds,
            uncertainty_bounds,
            func,
        }
    }
}

impl<F> RobustObjective for FnRobustObjective<F>
where
    F: Fn(&[f64], &[f64]) -> Result<f64>,
{
    fn design_dim(&self) -> usize {
        self.design_bounds.dim()
    }

    fn uncertainty_dim(&self) -> usize {
        self.uncertainty_bounds.dim()
    }

    fn eval(&self, x: &[f64], theta: &[f64]) -> Result<f64> {
        (self.func)(x, theta)
    }

    fn design_bounds(&self) -> &Bounds {
        &self.design_bounds
    }

    fn uncertainty_bounds(&self) -> &Bounds {
        &self.uncertainty_bounds
    }
}

/// Local optimizer used inside the adversarial inner maximization $\max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}, \boldsymbol{\theta})$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum InnerMaximizerKind {
    /// Multi-start box-constrained `L-BFGS-B` (analytic or central-FD gradient).
    LbfgsB,
    /// Multi-start derivative-free quadratic trust-region `BOBYQA`.
    Bobyqa,
    /// Hybrid: `L-BFGS-B` across top restarts plus `BOBYQA` polish on the best interior seed.
    Hybrid,
}

/// Configuration for [`RobustMinimaxSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RobustMinimaxOptions {
    /// Maximum outer cutting-plane / adversarial exchange iterations (default `25`).
    pub max_outer_iters: usize,
    /// Equilibrium stopping tolerance on adversarial exchange gap
    /// $f(\mathbf{x}, \boldsymbol{\theta}_{\text{new}}) - \max_{k \in \mathcal{C}} f(\mathbf{x}, \boldsymbol{\theta}^{(k)})$
    /// (default `1e-5`).
    pub exchange_tol: f64,
    /// Number of quasi-random Owen-Sobol interior probes inside $\Theta$ per inner search (default `64`).
    pub inner_screen_samples: usize,
    /// Number of top inner seeds refined locally in $\Theta$ (default `6`).
    pub inner_restarts: usize,
    /// Maximum local iterations per inner restart (default `80`).
    pub inner_max_iters: usize,
    /// Local solver strategy for adversarial inner maximization (default [`InnerMaximizerKind::Hybrid`]).
    pub inner_solver: InnerMaximizerKind,
    /// Initial log-sum-exp smoothing sharpness $\beta_0$ for outer minimax master problem (default `12.0`).
    pub lse_beta_init: f64,
    /// Maximum log-sum-exp smoothing sharpness $\beta_{\max}$ reached during continuation (default `512.0`).
    pub lse_beta_max: f64,
    /// Optional design-centering weight $\lambda_{\text{nom}} \ge 0$ on nominal $\theta_{\text{mid}}$
    /// (default `0.0` for pure worst-case minimax).
    pub nominal_weight: f64,
    /// Maximum retained active adversarial corners in $\mathcal{C}$ (default `24`).
    pub max_active_corners: usize,
    /// Optional upper specification limit `USL` for worst-case margin (`USL - worst`) and `Cpk` estimation.
    pub spec_limit: Option<f64>,
    /// Half-width of $\Theta$ expressed in standard deviations $k_\sigma$ when estimating `Cpk` (default `3.0`).
    pub box_k_sigma: f64,
    /// Number of Owen-Sobol Gaussian draws used for `Cpk` estimation when `spec_limit` is `Some` (default `256`).
    pub cpk_samples: usize,
    /// Deterministic seed (default `42`).
    pub seed: u64,
}

impl Default for RobustMinimaxOptions {
    fn default() -> Self {
        Self {
            max_outer_iters: 25,
            exchange_tol: 1e-5,
            inner_screen_samples: 64,
            inner_restarts: 6,
            inner_max_iters: 80,
            inner_solver: InnerMaximizerKind::Hybrid,
            lse_beta_init: 12.0,
            lse_beta_max: 512.0,
            nominal_weight: 0.0,
            max_active_corners: 24,
            spec_limit: None,
            box_k_sigma: 3.0,
            cpk_samples: 256,
            seed: 42,
        }
    }
}

/// Worst-case corner discovered inside the continuous box $\Theta$ for a fixed design $\mathbf{x}$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorstCaseCorner {
    /// Adversarial uncertainty vector $\boldsymbol{\theta}^* \in \Theta$ maximizing $f(\mathbf{x}, \boldsymbol{\theta})$.
    pub theta: Vec<f64>,
    /// Continuous worst-case value $f(\mathbf{x}, \boldsymbol{\theta}^*)$.
    pub worst_value: f64,
    /// Best worst-case value seen across classical box vertices alone.
    pub vertex_only_value: f64,
    /// Vertex attaining `vertex_only_value`.
    pub vertex_theta: Vec<f64>,
    /// Excess worst-case degradation missed by vertex-only corners:
    /// `(worst_value - vertex_only_value).max(0.0)`.
    pub interior_gap: f64,
    /// Number of objective evaluations spent in this inner search.
    pub evaluations: usize,
}

/// Complete report from [`RobustMinimaxSolver`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RobustMinimaxResult {
    /// Optimal centered design vector $\mathbf{x}^* \in \mathcal{X}$.
    pub x: Vec<f64>,
    /// Active worst-case corner $\boldsymbol{\theta}^* \in \Theta$ at $\mathbf{x}^*$.
    pub worst_theta: Vec<f64>,
    /// Worst-case cost $\max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}^*, \boldsymbol{\theta})$.
    pub worst_value: f64,
    /// Worst-case cost over classical box vertices alone at $\mathbf{x}^*$.
    pub vertex_only_worst_value: f64,
    /// Hidden interior corner degradation at $\mathbf{x}^*$ (`worst_value - vertex_only_worst_value`).
    pub interior_gap: f64,
    /// Nominal cost $f(\mathbf{x}^*, \boldsymbol{\theta}_{\text{mid}})$.
    pub nominal_value: f64,
    /// Worst-case specification margin `spec_limit - worst_value` when `spec_limit` is configured.
    pub worst_case_margin: Option<f64>,
    /// Estimated process capability index $C_{pk} = (\text{USL} - \mu) / (3 \sigma)$ under
    /// Gaussian $\Theta = \pm k_\sigma \sigma$ when `spec_limit` is configured.
    pub estimated_cpk: Option<f64>,
    /// Active adversarial corner set $\mathcal{C}$ discovered during optimization.
    pub active_corners: Vec<Vec<f64>>,
    /// Number of outer adversarial exchange iterations executed.
    pub outer_iterations: usize,
    /// Total objective evaluations across outer and inner stages.
    pub evaluations: usize,
    /// Final adversarial exchange gap $\Delta_{\text{adv}}$.
    pub exchange_gap: f64,
    /// Certified worst-case enclosure `Some((lo, hi))` when solved with certified inner verification.
    pub certified_worst_enclosure: Option<(f64, f64)>,
    /// Termination status.
    pub termination: TerminationReason,
}

/// Continuous-box robust minimax and design-centering optimizer.
#[derive(Clone, Copy, Debug)]
pub struct RobustMinimaxSolver {
    options: RobustMinimaxOptions,
}

impl Default for RobustMinimaxSolver {
    fn default() -> Self {
        Self::new(RobustMinimaxOptions::default())
    }
}

impl RobustMinimaxSolver {
    /// Construct a [`RobustMinimaxSolver`] with explicit [`RobustMinimaxOptions`].
    #[inline]
    #[must_use]
    pub const fn new(options: RobustMinimaxOptions) -> Self {
        Self { options }
    }

    /// Return the active [`RobustMinimaxOptions`].
    #[inline]
    #[must_use]
    pub const fn options(&self) -> RobustMinimaxOptions {
        self.options
    }

    /// Discover the continuous worst-case corner $\arg\max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}, \boldsymbol{\theta})$
    /// for a fixed design `x`, comparing continuous multi-start search against
    /// classical box vertices to quantify any hidden interior corner gap.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-bounded uncertainty boxes, or evaluation failures.
    pub fn find_worst_case<P, S>(
        &self,
        problem: &P,
        x: &[f64],
        warm_corners: &[Vec<f64>],
        stop: &S,
    ) -> Result<WorstCaseCorner>
    where
        P: RobustObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        validate_robust_problem(problem, x)?;
        self.find_worst_case_inner(problem, x, warm_corners, self.options.seed, stop)
    }

    /// Parallel fail-fast continuous worst-corner violation screener over
    /// `cauldrun_scheduler::WorkScheduler` and [`cauldrun_scheduler::ExecutionContext`].
    ///
    /// Searches $\Theta$ for any corner (vertex or continuous interior point)
    /// violating `f(x, theta) > spec_limit` in two speculative stages:
    /// 1. Screens box vertices, midpoint, warm corners, and Owen-Sobol interior
    ///    probes in parallel via
    ///    [`cauldrun_scheduler::Dispatch::try_for_each_short_circuit`], aborting
    ///    sibling probe evaluations in `< 1 µs` on the first violation.
    /// 2. Launches diverse multi-start adversarial local maximizers (`L-BFGS-B` /
    ///    `BOBYQA`) in parallel via [`cauldrun_scheduler::Dispatch::race`] with
    ///    [`minimancer_core::CauldrunTaskStop`], aborting all sibling restarts
    ///    in `< 1 µs` the instant any restart crosses `spec_limit`.
    ///
    /// Returns `Ok(Some(corner))` with `corner.worst_value > spec_limit` on
    /// violation, or `Ok(None)` if all probes and restarts stay `<= spec_limit`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] if `ctx` cancels or expires before finding a
    /// violation, or rejects invalid dimensions, bounds, or non-finite `spec_limit`.
    #[cfg(feature = "parallel")]
    pub fn find_spec_violation_parallel<P>(
        &self,
        problem: &P,
        x: &[f64],
        spec_limit: f64,
        warm_corners: &[Vec<f64>],
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
    ) -> Result<Option<WorstCaseCorner>>
    where
        P: RobustObjective + Sync + ?Sized,
    {
        use core::cell::RefCell;
        use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

        enum ProbeAbort {
            Violated { idx: usize, val: f64 },
            EvalError(Error),
            Cancelled,
        }

        struct SpecHitNegInner<'a, P: RobustObjective + ?Sized> {
            problem: &'a P,
            x: &'a [f64],
            spec_limit: f64,
            hit: RefCell<Option<(Vec<f64>, f64)>>,
            evals: core::cell::Cell<usize>,
        }

        impl<P: RobustObjective + ?Sized> Objective for SpecHitNegInner<'_, P> {
            fn dim(&self) -> usize {
                self.problem.uncertainty_dim()
            }

            fn eval(&self, theta: &[f64]) -> Result<f64> {
                let val = self.problem.eval(self.x, theta)?;
                self.evals.set(self.evals.get().saturating_add(1));

                if val.is_finite() && val > self.spec_limit {
                    *self.hit.borrow_mut() = Some((theta.to_vec(), val));
                    return Err(Error::Cancelled);
                }

                Ok(-val)
            }

            fn has_gradient(&self) -> bool {
                self.problem.has_theta_gradient()
            }

            fn eval_with_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64> {
                let val = self.problem.eval_with_theta_grad(self.x, theta, grad_out)?;
                self.evals.set(self.evals.get().saturating_add(1));

                if val.is_finite() && val > self.spec_limit {
                    *self.hit.borrow_mut() = Some((theta.to_vec(), val));
                    return Err(Error::Cancelled);
                }

                for g in grad_out.iter_mut() {
                    *g = -*g;
                }

                Ok(-val)
            }

            fn bounds(&self) -> Option<&Bounds> {
                Some(self.problem.uncertainty_bounds())
            }
        }

        validate_robust_problem(problem, x)?;

        if !spec_limit.is_finite() {
            return Err(Error::InvalidParameter("spec_limit must be finite"));
        }

        if ctx.check_checkpoint().is_err() {
            return Err(Error::Cancelled);
        }

        let dt = problem.uncertainty_dim();
        let t_bounds = problem.uncertainty_bounds();
        let lo = t_bounds.lower();
        let hi = t_bounds.upper();

        let mut probes: Vec<(Vec<f64>, bool)> = Vec::new();

        if dt <= 5 {
            let n_verts = 1_usize << dt;

            for mask in 0..n_verts {
                let mut v = vec![0.0_f64; dt];

                for j in 0..dt {
                    v[j] = if (mask & (1 << j)) == 0 { lo[j] } else { hi[j] };
                }

                probes.push((v, true));
            }
        } else {
            let mut rng = CounterRng::new(self.options.seed ^ 0x55AA_1234);

            for k in 0..32_usize {
                let mut v = vec![0.0_f64; dt];

                for j in 0..dt {
                    let pick_hi = if k == 0 {
                        false
                    } else if k == 1 {
                        true
                    } else {
                        rng.next_f64() >= 0.5
                    };
                    v[j] = if pick_hi { hi[j] } else { lo[j] };
                }

                probes.push((v, true));
            }
        }

        probes.push((bounds_midpoint(t_bounds), false));

        for wc in warm_corners {
            if wc.len() == dt {
                let mut proj = wc.clone();
                t_bounds.project_into(&mut proj);
                probes.push((proj, false));
            }
        }

        let n_screen = self.options.inner_screen_samples.max(8);
        let mut qmc = if dt <= 1024 {
            OwenSobol::new(dt, self.options.seed).ok()
        } else {
            None
        };
        let mut rng = CounterRng::new(self.options.seed.wrapping_add(17));
        let mut unit = vec![0.0_f64; dt];

        for _ in 0..n_screen {
            if let Some(seq) = qmc.as_mut() {
                if seq.next_into(&mut unit).is_err() {
                    for slot in &mut unit {
                        *slot = rng.next_f64();
                    }
                }
            } else {
                for slot in &mut unit {
                    *slot = rng.next_f64();
                }
            }

            let mut pt = vec![0.0_f64; dt];

            for j in 0..dt {
                pt[j] = lo[j] + unit[j] * (hi[j] - lo[j]);
            }

            probes.push((pt, false));
        }

        let probe_recorded: Vec<AtomicBool> =
            (0..probes.len()).map(|_| AtomicBool::new(false)).collect();
        let probe_vals: Vec<AtomicU64> = (0..probes.len()).map(|_| AtomicU64::new(0)).collect();
        let probe_eval_count = AtomicUsize::new(0);

        let probe_res = scheduler
            .with_context(ctx)
            .grain(1)
            .on_cancel(|| ProbeAbort::Cancelled)
            .try_for_each_short_circuit(probes.len(), |idx, task_ctx| {
                if ctx.check_checkpoint().is_err() {
                    return Err(ProbeAbort::Cancelled);
                }

                if task_ctx.is_cancelled() {
                    return Ok(());
                }

                match problem.eval(x, &probes[idx].0) {
                    Ok(val) => {
                        probe_eval_count.fetch_add(1, Ordering::Relaxed);

                        if !val.is_finite() {
                            return Err(ProbeAbort::EvalError(Error::NonFinite));
                        }

                        probe_vals[idx].store(val.to_bits(), Ordering::Relaxed);
                        probe_recorded[idx].store(true, Ordering::Release);

                        if val > spec_limit {
                            return Err(ProbeAbort::Violated { idx, val });
                        }

                        Ok(())
                    }
                    Err(Error::Cancelled) if !ctx.is_cancelled() => Ok(()),
                    Err(Error::Cancelled) => Err(ProbeAbort::Cancelled),
                    Err(err) => Err(ProbeAbort::EvalError(err)),
                }
            });

        let mut evaluations = probe_eval_count.load(Ordering::Acquire);
        let mut vertex_only_value = f64::NEG_INFINITY;
        let mut vertex_theta = vec![0.0_f64; dt];
        let mut seeds: Vec<(Vec<f64>, f64)> = Vec::with_capacity(probes.len());

        for (idx, (pt, is_vertex)) in probes.iter().enumerate() {
            if !probe_recorded[idx].load(Ordering::Acquire) {
                continue;
            }

            let val = f64::from_bits(probe_vals[idx].load(Ordering::Relaxed));

            if *is_vertex && val > vertex_only_value {
                vertex_only_value = val;
                vertex_theta.copy_from_slice(pt);
            }

            seeds.push((pt.clone(), val));
        }

        match probe_res {
            Err((_, ProbeAbort::EvalError(err))) => return Err(err),
            Err((_, ProbeAbort::Cancelled)) => return Err(Error::Cancelled),
            Err((_, ProbeAbort::Violated { idx, val })) => {
                let viol_theta = probes[idx].0.clone();

                // Ensure `vertex_only_value` reflects an actual box-vertex baseline even when a
                // parallel interior probe short-circuited before any vertex lane finished.
                if !probes[idx].1 && !vertex_only_value.is_finite() {
                    for (v_idx, (pt, is_vertex)) in probes.iter().enumerate() {
                        if !*is_vertex || probe_recorded[v_idx].load(Ordering::Acquire) {
                            continue;
                        }

                        if let Ok(v_val) = problem.eval(x, pt)
                            && v_val.is_finite()
                        {
                            evaluations += 1;

                            if v_val > vertex_only_value {
                                vertex_only_value = v_val;
                                vertex_theta.copy_from_slice(pt);
                            }
                        }
                    }
                }

                if !vertex_only_value.is_finite() {
                    vertex_only_value = val;
                    vertex_theta.copy_from_slice(&viol_theta);
                }

                return Ok(Some(WorstCaseCorner {
                    theta: viol_theta,
                    worst_value: val,
                    vertex_only_value,
                    vertex_theta,
                    interior_gap: (val - vertex_only_value).max(0.0),
                    evaluations,
                }));
            }
            Ok(()) => {
                if ctx.is_cancelled() {
                    return Err(Error::Cancelled);
                }
            }
        }

        if seeds.is_empty() {
            return Ok(None);
        }

        seeds.sort_by(|a, b| b.1.total_cmp(&a.1));

        let k_restarts = self.options.inner_restarts.max(1).min(seeds.len());
        let span = bounds_min_span(t_bounds).max(1e-4);
        let min_sep2 = (0.05 * span) * (0.05 * span);
        let mut chosen: Vec<&[f64]> = Vec::with_capacity(k_restarts);

        for (pt, _) in &seeds {
            if chosen.len() >= k_restarts {
                break;
            }

            if chosen.iter().all(|c| dist_sq(c, pt) >= min_sep2) {
                chosen.push(pt.as_slice());
            }
        }

        if chosen.is_empty() {
            chosen.push(seeds[0].0.as_slice());
        }

        let lbfgs = LbfgsB::new(LbfgsBOptions {
            max_iterations: self.options.inner_max_iters.max(20),
            grad_tol: 1e-8,
            ftol: 1e-13,
            ..LbfgsBOptions::default()
        });
        let bobyqa = Bobyqa::new(BobyqaOptions {
            rho_beg: (0.25 * span).clamp(1e-4, 0.5),
            rho_end: 1e-7,
            max_evaluations: (self.options.inner_max_iters * (dt + 2)).clamp(80, 1200),
            max_iterations: (self.options.inner_max_iters * (dt + 2)).clamp(80, 1200),
            ..BobyqaOptions::default()
        });

        let restart_evals = AtomicUsize::new(0);
        let winner = scheduler
            .with_context(ctx)
            .grain(1)
            .race(chosen.len(), |idx, task_ctx| {
                if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                    return None;
                }

                let start = chosen[idx];
                let stop = minimancer_core::CauldrunTaskStop::new(ctx);
                let obj = SpecHitNegInner {
                    problem,
                    x,
                    spec_limit,
                    hit: RefCell::new(None),
                    evals: core::cell::Cell::new(0),
                };

                let check_solver_res =
                    |res: Result<minimancer_core::OptimizationResult>| -> Option<(Vec<f64>, f64)> {
                        if let Some(hit) = obj.hit.borrow_mut().take() {
                            return Some(hit);
                        }

                        if let Ok(r) = res {
                            let val = -r.value;

                            if val.is_finite() && val > spec_limit {
                                return Some((r.x, val));
                            }
                        }

                        None
                    };

                let found = match self.options.inner_solver {
                    InnerMaximizerKind::LbfgsB => check_solver_res(lbfgs.solve(&obj, start, &stop)),
                    InnerMaximizerKind::Bobyqa => {
                        check_solver_res(bobyqa.solve(&obj, start, &stop))
                    }
                    InnerMaximizerKind::Hybrid => check_solver_res(lbfgs.solve(&obj, start, &stop))
                        .or_else(|| {
                            if idx < 2 && !stop.is_cancelled() {
                                check_solver_res(bobyqa.solve(&obj, start, &stop))
                            } else {
                                None
                            }
                        }),
                };

                restart_evals.fetch_add(obj.evals.get(), Ordering::Relaxed);
                found
            });

        evaluations = evaluations.saturating_add(restart_evals.load(Ordering::Acquire));

        if let Some((_, (viol_theta, val))) = winner {
            return Ok(Some(WorstCaseCorner {
                theta: viol_theta,
                worst_value: val,
                vertex_only_value,
                vertex_theta,
                interior_gap: (val - vertex_only_value).max(0.0),
                evaluations,
            }));
        }

        if ctx.is_cancelled() {
            return Err(Error::Cancelled);
        }

        Ok(None)
    }

    /// Mathematically certify the exact continuous worst-case corner over $\Theta \subset \mathbb{R}^D$
    /// for a fixed design using [`CertifiedGlobalMinimizer::maximize`], proving no hidden
    /// interior corner can escape detection.
    ///
    /// # Errors
    ///
    /// Propagates interval enclosure or option validation errors.
    pub fn verify_worst_case_certified<const D: usize, const ORD: usize, F, S>(
        &self,
        uncertainty_box: [Interval<f64>; D],
        cert_options: CertifiedGlobalOptions,
        stop: &S,
        f_tm: F,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
        S: StopSignal + ?Sized,
    {
        let minimizer = CertifiedGlobalMinimizer::new(cert_options);
        minimizer.maximize(
            uncertainty_box,
            minimancer_core::EvalBudget::default(),
            stop,
            f_tm,
        )
    }

    /// Solve the continuous-box robust minimax problem
    /// $\min_{\mathbf{x} \in \mathcal{X}} \max_{\boldsymbol{\theta} \in \Theta} f(\mathbf{x}, \boldsymbol{\theta})$
    /// via adversarial corner exchange coupled with smooth log-sum-exp outer design centering.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, invalid bounds/options, or evaluation failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<RobustMinimaxResult>
    where
        P: RobustObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        self.solve_internal(
            problem,
            x0,
            stop,
            None::<&fn(&[f64]) -> Result<(f64, f64, Vec<f64>)>>,
        )
    }

    /// Solve the continuous-box robust minimax problem with **mathematically certified**
    /// inner worst-case verification at every outer iterate via [`CertifiedGlobalMinimizer::maximize`].
    ///
    /// `f_tm_for_x(x, theta_vars)` builds the [`MultiTaylorModel`] of $f(\mathbf{x}, \boldsymbol{\theta})$
    /// with respect to $\boldsymbol{\theta} \in \Theta$ for fixed design `x`.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, invalid bounds/options, or interval evaluation errors.
    pub fn solve_with_certified_inner<const D: usize, const ORD: usize, P, F, S>(
        &self,
        problem: &P,
        x0: &[f64],
        uncertainty_box: [Interval<f64>; D],
        cert_options: CertifiedGlobalOptions,
        stop: &S,
        f_tm_for_x: F,
    ) -> Result<RobustMinimaxResult>
    where
        P: RobustObjective + ?Sized,
        F: Fn(
            &[f64],
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
        S: StopSignal + ?Sized,
    {
        if problem.uncertainty_dim() != D {
            return Err(Error::DimensionMismatch {
                expected: D,
                actual: problem.uncertainty_dim(),
            });
        }

        let cert_oracle = |x: &[f64]| -> Result<(f64, f64, Vec<f64>)> {
            let opt = self.verify_worst_case_certified::<D, ORD, _, _>(
                uncertainty_box,
                cert_options,
                stop,
                |vars| f_tm_for_x(x, vars),
            )?;

            Ok((
                opt.lower_bound(),
                opt.upper_bound(),
                opt.witness_point.to_vec(),
            ))
        };

        self.solve_internal(problem, x0, stop, Some(&cert_oracle))
    }

    fn solve_internal<P, S, C>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
        cert_oracle: Option<&C>,
    ) -> Result<RobustMinimaxResult>
    where
        P: RobustObjective + ?Sized,
        S: StopSignal + ?Sized,
        C: Fn(&[f64]) -> Result<(f64, f64, Vec<f64>)>,
    {
        validate_robust_problem(problem, x0)?;

        let dx = problem.design_dim();
        let dt = problem.uncertainty_dim();
        let x_bounds = problem.design_bounds();
        let t_bounds = problem.uncertainty_bounds();

        let mut x_cur = x0.to_vec();
        x_bounds.project_into(&mut x_cur);

        let theta_mid = bounds_midpoint(t_bounds);
        let mut active_corners: Vec<Vec<f64>> = Vec::new();
        active_corners.push(theta_mid.clone());

        let mut total_evals = 0_usize;

        // Seed active corner set with the true continuous worst case at x0.
        let wc0 =
            self.find_worst_case_inner(problem, &x_cur, &active_corners, self.options.seed, stop)?;
        total_evals += wc0.evaluations;

        let mut best_x = x_cur.clone();
        let mut best_theta = wc0.theta.clone();
        let mut best_worst = wc0.worst_value;
        let mut best_vertex_worst = wc0.vertex_only_value;
        let mut best_cert_encl: Option<(f64, f64)> = None;

        if let Some(oracle) = cert_oracle {
            let (c_lo, c_hi, c_theta) = oracle(&x_cur)?;
            best_cert_encl = Some((c_lo, c_hi));

            let c_val = problem.eval(&x_cur, &c_theta)?;
            total_evals += 1;

            if c_val > best_worst {
                best_worst = c_val;
                best_theta = c_theta.clone();
            }

            push_unique_corner(
                &mut active_corners,
                c_theta,
                t_bounds,
                self.options.max_active_corners,
            );
        }

        push_unique_corner(
            &mut active_corners,
            wc0.theta,
            t_bounds,
            self.options.max_active_corners,
        );

        let mut outer_iterations = 0_usize;
        let mut last_gap = f64::INFINITY;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut beta = self.options.lse_beta_init.max(1.0);

        for outer in 0..self.options.max_outer_iters.max(1) {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            outer_iterations = outer + 1;

            // 1. Outer master optimization over active adversarial corner set C
            //    (smooth log-sum-exp continuation + optional exact max BOBYQA polish).
            let master = OuterMasterObjective {
                problem,
                corners: &active_corners,
                theta_mid: &theta_mid,
                beta,
                nominal_weight: self.options.nominal_weight.max(0.0),
            };

            let lbfgs = LbfgsB::new(LbfgsBOptions {
                max_iterations: 120,
                grad_tol: 1e-7,
                ftol: 1e-12,
                ..LbfgsBOptions::default()
            });

            if let Ok(res) = lbfgs.solve(&master, &x_cur, stop) {
                total_evals += res.evaluations;
                x_cur.copy_from_slice(&res.x);
            }

            // Polish exact piecewise-max over active corners with derivative-free BOBYQA for sharp saddle ridges.
            if dx <= 20 && active_corners.len() >= 2 {
                let exact_master = OuterExactMaxObjective {
                    problem,
                    corners: &active_corners,
                    theta_mid: &theta_mid,
                    nominal_weight: self.options.nominal_weight.max(0.0),
                };
                let span = bounds_min_span(x_bounds).max(1e-3);
                let bobyqa = Bobyqa::new(BobyqaOptions {
                    rho_beg: (0.15 * span).clamp(1e-4, 0.5),
                    rho_end: 1e-6,
                    max_evaluations: (40 * (dx + 2)).min(800),
                    max_iterations: (40 * (dx + 2)).min(800),
                    ..BobyqaOptions::default()
                });

                if let Ok(res) = bobyqa.solve(&exact_master, &x_cur, stop) {
                    total_evals += res.evaluations;
                    x_cur.copy_from_slice(&res.x);
                }
            }

            // Evaluate current active-set worst value at x_cur.
            let mut active_max = f64::NEG_INFINITY;

            for corner in &active_corners {
                let v = problem.eval(&x_cur, corner)?;
                total_evals += 1;

                if v > active_max {
                    active_max = v;
                }
            }

            // 2. Adversarial inner maximization over the CONTINUOUS uncertainty box Theta!
            let inner_seed = self
                .options
                .seed
                .wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul((outer + 1) as u64));
            let mut wc =
                self.find_worst_case_inner(problem, &x_cur, &active_corners, inner_seed, stop)?;
            total_evals += wc.evaluations;

            let mut cur_cert_encl: Option<(f64, f64)> = None;

            if let Some(oracle) = cert_oracle {
                let (c_lo, c_hi, c_theta) = oracle(&x_cur)?;
                cur_cert_encl = Some((c_lo, c_hi));
                let c_val = problem.eval(&x_cur, &c_theta)?;
                total_evals += 1;

                if c_val > wc.worst_value {
                    wc.worst_value = c_val;
                    wc.theta = c_theta;
                    wc.interior_gap = (wc.worst_value - wc.vertex_only_value).max(0.0);
                }
            }

            if wc.worst_value < best_worst {
                best_worst = wc.worst_value;
                best_x.copy_from_slice(&x_cur);
                best_theta = wc.theta.clone();
                best_vertex_worst = wc.vertex_only_value;
                best_cert_encl = cur_cert_encl;
            }

            last_gap = (wc.worst_value - active_max).max(0.0);

            if last_gap <= self.options.exchange_tol && beta >= self.options.lse_beta_max * 0.5 {
                termination = TerminationReason::Converged;
                break;
            }

            // Append newly discovered adversarial corner and tighten LSE temperature.
            push_unique_corner(
                &mut active_corners,
                wc.theta,
                t_bounds,
                self.options.max_active_corners,
            );
            beta = (beta * 2.0).min(self.options.lse_beta_max.max(self.options.lse_beta_init));

            // Keep outer search anchored near the best certified worst-case design.
            x_cur.copy_from_slice(&best_x);
        }

        // Final certified verification at best_x if oracle is attached and missing.
        if best_cert_encl.is_none()
            && let Some(oracle) = cert_oracle
        {
            let (c_lo, c_hi, _) = oracle(&best_x)?;
            best_cert_encl = Some((c_lo, c_hi));
        }

        let nominal_value = problem.eval(&best_x, &theta_mid)?;
        total_evals += 1;

        let worst_case_margin = self.options.spec_limit.map(|usl| usl - best_worst);
        let estimated_cpk = if let Some(usl) = self.options.spec_limit {
            let (cpk, cpk_evals) = estimate_cpk_qmc(
                problem,
                &best_x,
                usl,
                self.options.box_k_sigma.max(0.5),
                self.options.cpk_samples.max(32),
                self.options.seed.wrapping_add(0xC0FF_EE01),
            )?;
            total_evals += cpk_evals;
            Some(cpk)
        } else {
            None
        };

        let _ = dt;

        Ok(RobustMinimaxResult {
            x: best_x,
            worst_theta: best_theta,
            worst_value: best_worst,
            vertex_only_worst_value: best_vertex_worst,
            interior_gap: (best_worst - best_vertex_worst).max(0.0),
            nominal_value,
            worst_case_margin,
            estimated_cpk,
            active_corners,
            outer_iterations,
            evaluations: total_evals,
            exchange_gap: last_gap,
            certified_worst_enclosure: best_cert_encl,
            termination,
        })
    }

    fn find_worst_case_inner<P, S>(
        &self,
        problem: &P,
        x: &[f64],
        warm_corners: &[Vec<f64>],
        seed: u64,
        stop: &S,
    ) -> Result<WorstCaseCorner>
    where
        P: RobustObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let dt = problem.uncertainty_dim();
        let t_bounds = problem.uncertainty_bounds();
        let lo = t_bounds.lower();
        let hi = t_bounds.upper();

        let mut evaluations = 0_usize;
        let mut seeds: Vec<(Vec<f64>, f64)> = Vec::new();
        let mut vertex_only_value = f64::NEG_INFINITY;
        let mut vertex_theta = vec![0.0_f64; dt];

        // 1. Evaluate box vertices (all 2^dt for dt <= 5, deterministic vertex subset for larger dt).
        let mut eval_and_record =
            |pt: Vec<f64>, is_vertex: bool, seeds: &mut Vec<(Vec<f64>, f64)>| -> Result<()> {
                let val = problem.eval(x, &pt)?;
                evaluations += 1;

                if is_vertex && val > vertex_only_value {
                    vertex_only_value = val;
                    vertex_theta.copy_from_slice(&pt);
                }

                seeds.push((pt, val));
                Ok(())
            };

        if dt <= 5 {
            let n_verts = 1_usize << dt;

            for mask in 0..n_verts {
                let mut v = vec![0.0_f64; dt];

                for j in 0..dt {
                    v[j] = if (mask & (1 << j)) == 0 { lo[j] } else { hi[j] };
                }

                eval_and_record(v, true, &mut seeds)?;
            }
        } else {
            let mut rng = CounterRng::new(seed ^ 0x55AA_1234);

            for k in 0..32_usize {
                let mut v = vec![0.0_f64; dt];

                for j in 0..dt {
                    let pick_hi = if k == 0 {
                        false
                    } else if k == 1 {
                        true
                    } else {
                        rng.next_f64() >= 0.5
                    };
                    v[j] = if pick_hi { hi[j] } else { lo[j] };
                }

                eval_and_record(v, true, &mut seeds)?;
            }
        }

        // 2. Evaluate box midpoint and warm active corners.
        eval_and_record(bounds_midpoint(t_bounds), false, &mut seeds)?;

        for wc in warm_corners {
            if wc.len() == dt {
                let mut proj = wc.clone();
                t_bounds.project_into(&mut proj);
                eval_and_record(proj, false, &mut seeds)?;
            }
        }

        // 3. Quasi-random Owen-Sobol interior probes inside Theta to uncover hidden interior ridges/peaks!
        let n_screen = self.options.inner_screen_samples.max(8);
        let mut qmc = if dt <= 1024 {
            OwenSobol::new(dt, seed).ok()
        } else {
            None
        };
        let mut rng = CounterRng::new(seed.wrapping_add(17));
        let mut unit = vec![0.0_f64; dt];

        for _ in 0..n_screen {
            if let Some(seq) = qmc.as_mut() {
                if seq.next_into(&mut unit).is_err() {
                    for slot in &mut unit {
                        *slot = rng.next_f64();
                    }
                }
            } else {
                for slot in &mut unit {
                    *slot = rng.next_f64();
                }
            }

            let mut pt = vec![0.0_f64; dt];

            for j in 0..dt {
                pt[j] = lo[j] + unit[j] * (hi[j] - lo[j]);
            }

            eval_and_record(pt, false, &mut seeds)?;
        }

        // Sort descending by objective value and launch local restarts on top seeds.
        seeds.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut best_theta = seeds[0].0.clone();
        let mut best_val = seeds[0].1;

        let neg_inner = NegInnerObjective { problem, x };
        let k_restarts = self.options.inner_restarts.max(1).min(seeds.len());
        let span = bounds_min_span(t_bounds).max(1e-4);

        let lbfgs = LbfgsB::new(LbfgsBOptions {
            max_iterations: self.options.inner_max_iters.max(20),
            grad_tol: 1e-8,
            ftol: 1e-13,
            ..LbfgsBOptions::default()
        });
        let bobyqa = Bobyqa::new(BobyqaOptions {
            rho_beg: (0.25 * span).clamp(1e-4, 0.5),
            rho_end: 1e-7,
            max_evaluations: (self.options.inner_max_iters * (dt + 2)).clamp(80, 1200),
            max_iterations: (self.options.inner_max_iters * (dt + 2)).clamp(80, 1200),
            ..BobyqaOptions::default()
        });

        // Pick diverse top seeds so restarts don't collapse onto the same corner.
        let mut chosen: Vec<&[f64]> = Vec::with_capacity(k_restarts);
        let min_sep2 = (0.05 * span) * (0.05 * span);

        for (pt, _) in &seeds {
            if chosen.len() >= k_restarts {
                break;
            }

            if chosen.iter().all(|c| dist_sq(c, pt) >= min_sep2) {
                chosen.push(pt.as_slice());
            }
        }

        if chosen.is_empty() {
            chosen.push(seeds[0].0.as_slice());
        }

        for (idx, &start) in chosen.iter().enumerate() {
            if stop.is_cancelled() {
                break;
            }

            match self.options.inner_solver {
                InnerMaximizerKind::LbfgsB => {
                    if let Ok(res) = lbfgs.solve(&neg_inner, start, stop) {
                        evaluations += res.evaluations;
                        let val = -res.value;

                        if val.is_finite() && val > best_val {
                            best_val = val;
                            best_theta = res.x;
                        }
                    }
                }
                InnerMaximizerKind::Bobyqa => {
                    if let Ok(res) = bobyqa.solve(&neg_inner, start, stop) {
                        evaluations += res.evaluations;
                        let val = -res.value;

                        if val.is_finite() && val > best_val {
                            best_val = val;
                            best_theta = res.x;
                        }
                    }
                }
                InnerMaximizerKind::Hybrid => {
                    if let Ok(res) = lbfgs.solve(&neg_inner, start, stop) {
                        evaluations += res.evaluations;
                        let val = -res.value;

                        if val.is_finite() && val > best_val {
                            best_val = val;
                            best_theta = res.x;
                        }
                    }

                    if idx < 2
                        && let Ok(res) = bobyqa.solve(&neg_inner, start, stop)
                    {
                        evaluations += res.evaluations;
                        let val = -res.value;

                        if val.is_finite() && val > best_val {
                            best_val = val;
                            best_theta = res.x;
                        }
                    }
                }
            }
        }

        Ok(WorstCaseCorner {
            theta: best_theta,
            worst_value: best_val,
            vertex_only_value,
            vertex_theta,
            interior_gap: (best_val - vertex_only_value).max(0.0),
            evaluations,
        })
    }
}

struct NegInnerObjective<'a, P: RobustObjective + ?Sized> {
    problem: &'a P,
    x: &'a [f64],
}

impl<P: RobustObjective + ?Sized> Objective for NegInnerObjective<'_, P> {
    fn dim(&self) -> usize {
        self.problem.uncertainty_dim()
    }

    fn eval(&self, theta: &[f64]) -> Result<f64> {
        Ok(-self.problem.eval(self.x, theta)?)
    }

    fn has_gradient(&self) -> bool {
        self.problem.has_theta_gradient()
    }

    fn eval_with_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let val = self.problem.eval_with_theta_grad(self.x, theta, grad_out)?;

        for g in grad_out.iter_mut() {
            *g = -*g;
        }

        Ok(-val)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.problem.uncertainty_bounds())
    }
}

struct OuterMasterObjective<'a, P: RobustObjective + ?Sized> {
    problem: &'a P,
    corners: &'a [Vec<f64>],
    theta_mid: &'a [f64],
    beta: f64,
    nominal_weight: f64,
}

impl<P: RobustObjective + ?Sized> Objective for OuterMasterObjective<'_, P> {
    fn dim(&self) -> usize {
        self.problem.design_dim()
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut vals = Vec::with_capacity(self.corners.len());
        let mut max_v = f64::NEG_INFINITY;

        for corner in self.corners {
            let v = self.problem.eval(x, corner)?;

            if v > max_v {
                max_v = v;
            }

            vals.push(v);
        }

        let mut sum_exp = 0.0_f64;

        for &v in &vals {
            sum_exp += (self.beta * (v - max_v)).exp();
        }

        let mut out = max_v + sum_exp.ln() / self.beta;

        if self.nominal_weight > 0.0 {
            out += self.nominal_weight * self.problem.eval(x, self.theta_mid)?;
        }

        Ok(out)
    }

    fn has_gradient(&self) -> bool {
        self.problem.has_design_gradient()
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let dx = self.problem.design_dim();
        let k = self.corners.len();
        let mut vals = Vec::with_capacity(k);
        let mut grads = vec![0.0_f64; k * dx];
        let mut max_v = f64::NEG_INFINITY;

        for (idx, corner) in self.corners.iter().enumerate() {
            let g_slice = &mut grads[idx * dx..(idx + 1) * dx];
            let v = self.problem.eval_with_design_grad(x, corner, g_slice)?;

            if v > max_v {
                max_v = v;
            }

            vals.push(v);
        }

        let mut weights = Vec::with_capacity(k);
        let mut sum_exp = 0.0_f64;

        for &v in &vals {
            let w = (self.beta * (v - max_v)).exp();
            sum_exp += w;
            weights.push(w);
        }

        grad_out[..dx].fill(0.0);
        let inv_sum = 1.0 / sum_exp;

        for (idx, &w) in weights.iter().enumerate() {
            let p = w * inv_sum;
            let g_slice = &grads[idx * dx..(idx + 1) * dx];

            for i in 0..dx {
                grad_out[i] += p * g_slice[i];
            }
        }

        let mut out = max_v + sum_exp.ln() / self.beta;

        if self.nominal_weight > 0.0 {
            let mut g_nom = vec![0.0_f64; dx];
            let v_nom = self
                .problem
                .eval_with_design_grad(x, self.theta_mid, &mut g_nom)?;
            out += self.nominal_weight * v_nom;

            for i in 0..dx {
                grad_out[i] += self.nominal_weight * g_nom[i];
            }
        }

        Ok(out)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.problem.design_bounds())
    }
}

struct OuterExactMaxObjective<'a, P: RobustObjective + ?Sized> {
    problem: &'a P,
    corners: &'a [Vec<f64>],
    theta_mid: &'a [f64],
    nominal_weight: f64,
}

impl<P: RobustObjective + ?Sized> Objective for OuterExactMaxObjective<'_, P> {
    fn dim(&self) -> usize {
        self.problem.design_dim()
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut max_v = f64::NEG_INFINITY;

        for corner in self.corners {
            let v = self.problem.eval(x, corner)?;

            if v > max_v {
                max_v = v;
            }
        }

        if self.nominal_weight > 0.0 {
            max_v += self.nominal_weight * self.problem.eval(x, self.theta_mid)?;
        }

        Ok(max_v)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.problem.design_bounds())
    }
}

fn validate_robust_problem<P: RobustObjective + ?Sized>(problem: &P, x: &[f64]) -> Result<()> {
    let dx = problem.design_dim();
    let dt = problem.uncertainty_dim();

    if dx == 0 || dt == 0 {
        return Err(Error::InvalidParameter(
            "design and uncertainty dimensions must be >= 1",
        ));
    }

    if x.len() != dx {
        return Err(Error::DimensionMismatch {
            expected: dx,
            actual: x.len(),
        });
    }

    if problem.design_bounds().dim() != dx || problem.uncertainty_bounds().dim() != dt {
        return Err(Error::DimensionMismatch {
            expected: dx,
            actual: problem.design_bounds().dim(),
        });
    }

    for (&lo, &hi) in problem
        .uncertainty_bounds()
        .lower()
        .iter()
        .zip(problem.uncertainty_bounds().upper().iter())
    {
        if !lo.is_finite() || !hi.is_finite() || hi < lo {
            return Err(Error::InvalidParameter(
                "uncertainty box Theta must have finite bounds",
            ));
        }
    }

    Ok(())
}

fn bounds_midpoint(b: &Bounds) -> Vec<f64> {
    b.lower()
        .iter()
        .zip(b.upper().iter())
        .map(|(&lo, &hi)| {
            if lo.is_finite() && hi.is_finite() {
                0.5 * (lo + hi)
            } else {
                0.0
            }
        })
        .collect()
}

fn bounds_min_span(b: &Bounds) -> f64 {
    let mut s = f64::INFINITY;

    for (&lo, &hi) in b.lower().iter().zip(b.upper().iter()) {
        if lo.is_finite() && hi.is_finite() && hi > lo {
            s = s.min(hi - lo);
        }
    }

    if s.is_finite() { s } else { 1.0 }
}

fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        s += d * d;
    }

    s
}

fn push_unique_corner(
    corners: &mut Vec<Vec<f64>>,
    cand: Vec<f64>,
    t_bounds: &Bounds,
    max_len: usize,
) {
    let span = bounds_min_span(t_bounds).max(1e-6);
    let tol2 = (1e-4 * span) * (1e-4 * span);

    if corners.iter().any(|c| dist_sq(c, &cand) <= tol2) {
        return;
    }

    if corners.len() >= max_len.max(2) {
        // Retain index 0 (nominal midpoint) and drop oldest adversarial corner at index 1.
        corners.remove(1);
    }

    corners.push(cand);
}

fn estimate_cpk_qmc<P: RobustObjective + ?Sized>(
    problem: &P,
    x: &[f64],
    usl: f64,
    k_sigma: f64,
    n_samples: usize,
    seed: u64,
) -> Result<(f64, usize)> {
    let dt = problem.uncertainty_dim();
    let lo = problem.uncertainty_bounds().lower();
    let hi = problem.uncertainty_bounds().upper();
    let mut qmc = if dt <= 1024 {
        OwenSobol::new(dt, seed).ok()
    } else {
        None
    };
    let mut rng = CounterRng::new(seed);
    let mut unit = vec![0.0_f64; dt];
    let mut theta = vec![0.0_f64; dt];

    // Online Welford mean & variance across QMC Gaussian draws mapped onto Theta.
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut count = 0_usize;

    for _ in 0..n_samples {
        if let Some(seq) = qmc.as_mut() {
            if seq.next_into(&mut unit).is_err() {
                for slot in &mut unit {
                    *slot = rng.next_f64();
                }
            }
        } else {
            for slot in &mut unit {
                *slot = rng.next_f64();
            }
        }

        for j in 0..dt {
            let mid = 0.5 * (lo[j] + hi[j]);
            let sigma_j = 0.5 * (hi[j] - lo[j]) / k_sigma;
            let u = unit[j].clamp(1e-12, 1.0 - 1e-12);
            let z = normal_inv_cdf(u);
            theta[j] = (mid + sigma_j * z).clamp(lo[j], hi[j]);
        }

        let val = problem.eval(x, &theta)?;
        count += 1;
        let delta = val - mean;
        mean += delta / (count as f64);
        m2 += delta * (val - mean);
    }

    let std_dev = if count > 1 {
        (m2 / ((count - 1) as f64)).max(0.0).sqrt()
    } else {
        0.0
    };

    let cpk = if std_dev > 1e-15 {
        (usl - mean) / (3.0 * std_dev)
    } else if usl >= mean {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };

    Ok((cpk, count))
}
