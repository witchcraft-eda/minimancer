//! Single-objective and constrained Bayesian optimization (`BayesianOptimizer`)
//! supporting value-only GP, Gradient-Enhanced Kriging (`GEK`), Constrained
//! `LogCEI`, Kriging Believer parallel `qEI`/`qCEI` batching over $O(N^2)$
//! incremental Cholesky updates, and mixed continuous/discrete `TuRBO` trust regions.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::OwenSobol;
use minimancer_core::{
    AdjointEvalStats, AdjointObjective, AskTellSolver, BestSolution, Candidate, CounterRng,
    DesignSpace, Error, Result, TerminationReason, TrialEvaluation, TrialStatus,
};

use crate::acquisition::{
    AcquisitionKind, AcquisitionOptOptions, eval_acq_scalar, maximize_acquisition,
};
use crate::qlog_acq::{QLogEiOptions, maximize_qlog_ei_candidate};
use crate::surrogate::{IncrementalGek, IncrementalGp, SurrogateModel, SurrogateWorkspace};

/// Configuration for `TuRBO`-style trust-region Bayesian optimization
/// (Eriksson et al. 2019), enabling smooth scaling to `30–100` mixed
/// continuous + discrete/grid sizing parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TurboOptions {
    /// Initial trust-region side length $L_0 \in (0, 1]$ (default `0.8`).
    pub initial_length: f64,
    /// Minimum trust-region side length $L_{\min}$ triggering a clean restart (default `0.5^7`).
    pub min_length: f64,
    /// Maximum trust-region side length $L_{\max}$ (default `1.0`).
    pub max_length: f64,
    /// Consecutive improvements required to double $L$ (default `3`).
    pub success_tolerance: usize,
    /// Consecutive non-improvements required to halve $L$ (`0` uses `max(4, dim)`).
    pub failure_tolerance: usize,
    /// Scale trust-region axes proportionally to ARD GP length scales (default `true`).
    pub ard_scaling: bool,
}

impl Default for TurboOptions {
    fn default() -> Self {
        Self {
            initial_length: 0.8,
            min_length: 0.007_812_5, // 2^-7
            max_length: 1.0,
            success_tolerance: 3,
            failure_tolerance: 0,
            ard_scaling: true,
        }
    }
}

/// Configuration for [`BayesianOptimizer`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoOptions {
    /// Number of initial Owen-Sobol design points before fitting the first surrogate
    /// (`0` auto-selects `max(4, min(2 * dim, 20))` for GP or `max(3, min(dim + 1, 8))` for GEK).
    pub num_initial_points: usize,
    /// Whether to condition on exact gradients (`GEK`) when provided in [`TrialEvaluation::gradient`].
    pub use_gradients: bool,
    /// Number of hard inequality constraints $g_j(x) \le 0$ (`0` = unconstrained).
    pub num_constraints: usize,
    /// Whether to use ARD per-axis length scales (default `true` for `dim <= 20`, isotropic above unless TuRBO).
    pub use_ard: bool,
    /// Refit GP/GEK hyperparameters via exact analytical MLE every `refit_interval` observations
    /// (between refits, uses $O(N^2)$ incremental Cholesky append!).
    pub refit_interval: usize,
    /// Observation noise variance $\sigma_n^2$ for values (default `1e-6`).
    pub value_noise: f64,
    /// Observation noise variance $\sigma_g^2$ for gradients (default `1e-5`).
    pub grad_noise: f64,
    /// Acquisition function (default `LogExpectedImprovement`).
    pub acquisition: AcquisitionKind,
    /// Acquisition optimizer settings.
    pub acq_options: AcquisitionOptOptions,
    /// Optional `TuRBO` trust-region mode for high-dimensional / mixed discrete optimization.
    pub turbo: Option<TurboOptions>,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for BoOptions {
    fn default() -> Self {
        Self {
            num_initial_points: 0,
            use_gradients: false,
            num_constraints: 0,
            use_ard: true,
            refit_interval: 5,
            value_noise: 1e-6,
            grad_noise: 1e-5,
            acquisition: AcquisitionKind::default(),
            acq_options: AcquisitionOptOptions::default(),
            turbo: None,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct TurboState {
    length: f64,
    success_count: usize,
    failure_count: usize,
    best_val_in_tr: f64,
    restarts: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct ObservedPoint {
    unit: Vec<f64>,
    value: f64,
    unit_grad: Option<Vec<f64>>,
    constraints: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum QLogEiMode {
    Standard(QLogEiOptions),
    Noisy(QLogEiOptions),
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SurrogateSnapshot {
    kernel: GpKernel,
    value_noise: f64,
    grad_noise: f64,
    is_gek: bool,
}

impl SurrogateSnapshot {
    fn from_model(model: &SurrogateModel) -> Self {
        match model {
            SurrogateModel::Gp(gp) => Self {
                kernel: gp.kernel().clone(),
                value_noise: gp.noise_variance(),
                grad_noise: 0.0,
                is_gek: false,
            },
            SurrogateModel::Gek(gek) => Self {
                kernel: gek.kernel().clone(),
                value_noise: gek.value_noise(),
                grad_noise: gek.grad_noise(),
                is_gek: true,
            },
            SurrogateModel::Nystrom(ngp) => Self {
                kernel: ngp.kernel().clone(),
                value_noise: ngp.noise_variance(),
                grad_noise: 0.0,
                is_gek: false,
            },
        }
    }
}

/// Complete serializable checkpoint of [`BayesianOptimizer`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoCheckpoint {
    space: DesignSpace,
    options: BoOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<ObservedPoint>,
    pending: Vec<Candidate>,
    best: Option<BestSolution>,
    turbo_state: Option<TurboState>,
    obs_since_refit: usize,
    obj_surrogate: Option<SurrogateSnapshot>,
    constraint_surrogates: Vec<SurrogateSnapshot>,
    #[cfg_attr(feature = "serde", serde(default))]
    qlog_ei_mode: Option<QLogEiMode>,
}

/// Gradient-Enhanced & Constrained Bayesian Optimizer (`GP`, `GEK`, `LogCEI`,
/// pending-aware batch `qLogEI` / `qLogNoisyEI` / Kriging Believer `qEI`/`qCEI`,
/// and `TuRBO` trust-region BO) implementing [`AskTellSolver`].
#[derive(Clone, Debug)]
pub struct BayesianOptimizer {
    space: DesignSpace,
    options: BoOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<ObservedPoint>,
    pending: Vec<Candidate>,
    best: Option<BestSolution>,
    turbo_state: Option<TurboState>,
    obj_surrogate: Option<SurrogateModel>,
    constraint_surrogates: Vec<SurrogateModel>,
    obs_since_refit: usize,
    qlog_ei_mode: Option<QLogEiMode>,
}

impl BayesianOptimizer {
    /// Construct a new [`BayesianOptimizer`] over `space`.
    ///
    /// # Errors
    ///
    /// Rejects invalid noise variances or `TuRBO` length bounds.
    pub fn new(space: DesignSpace, options: BoOptions) -> Result<Self> {
        if !options.value_noise.is_finite()
            || options.value_noise < 0.0
            || !options.grad_noise.is_finite()
            || options.grad_noise < 0.0
        {
            return Err(Error::InvalidParameter(
                "BO noise variances must be finite and non-negative",
            ));
        }

        if let Some(t) = options.turbo
            && (t.min_length <= 0.0 || t.initial_length < t.min_length || t.max_length > 1.0)
        {
            return Err(Error::InvalidParameter(
                "invalid TuRBO trust-region lengths",
            ));
        }

        let dim = space.dim();
        let n_init = if options.num_initial_points == 0 {
            if options.use_gradients {
                (dim + 1).clamp(3, 8)
            } else {
                (2 * dim).clamp(4, 20)
            }
        } else {
            options.num_initial_points.max(2)
        };

        let init_queue = sample_qmc_unit(dim, n_init, options.seed.wrapping_add(1))?;
        let turbo_state = options.turbo.map(|t| TurboState {
            length: t.initial_length,
            success_count: 0,
            failure_count: 0,
            best_val_in_tr: f64::INFINITY,
            restarts: 0,
        });

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            init_queue,
            observations: Vec::new(),
            pending: Vec::new(),
            best: None,
            turbo_state,
            obj_surrogate: None,
            constraint_surrogates: Vec::new(),
            obs_since_refit: 0,
            qlog_ei_mode: None,
        })
    }

    /// Enable joint QMC log-space **`qLogEI`** acquisition conditioned on all
    /// currently in-flight pending trials over the full joint posterior covariance!
    #[must_use]
    pub const fn with_qlog_ei(mut self, options: QLogEiOptions) -> Self {
        self.qlog_ei_mode = Some(QLogEiMode::Standard(options));
        self
    }

    /// Enable joint QMC log-space **`qLogNoisyEI`** acquisition conditioned on
    /// all currently in-flight pending trials and noisy observed baselines!
    #[must_use]
    pub const fn with_qlog_noisy_ei(mut self, options: QLogEiOptions) -> Self {
        self.qlog_ei_mode = Some(QLogEiMode::Noisy(options));
        self
    }

    /// Borrow the currently fitted objective surrogate, if initialized.
    #[inline]
    #[must_use]
    pub const fn objective_surrogate(&self) -> Option<&SurrogateModel> {
        self.obj_surrogate.as_ref()
    }

    /// Current `TuRBO` trust-region side length, if `TuRBO` mode is enabled.
    #[inline]
    #[must_use]
    pub fn turbo_length(&self) -> Option<f64> {
        self.turbo_state.as_ref().map(|t| t.length)
    }

    /// Number of `TuRBO` restarts triggered so far.
    #[inline]
    #[must_use]
    pub fn turbo_restarts(&self) -> usize {
        self.turbo_state.as_ref().map_or(0, |t| t.restarts)
    }

    /// Evaluate a proposed [`Candidate`] directly on an [`AdjointObjective`]
    /// ($1$ forward + $1$ adjoint solve, zero finite differences) and return a
    /// gradient-bearing [`TrialEvaluation`] ready for [`AskTellSolver::tell`].
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-finite adjoint outputs.
    pub fn evaluate_adjoint_candidate<P: AdjointObjective + ?Sized>(
        &self,
        problem: &P,
        candidate: &Candidate,
    ) -> Result<(TrialEvaluation, AdjointEvalStats)> {
        let dim = self.space.dim();

        if problem.dim() != dim || candidate.point.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                actual: if problem.dim() != dim {
                    problem.dim()
                } else {
                    candidate.point.len()
                },
            });
        }

        let mut grad = vec![0.0_f64; dim];
        let val = problem.eval_value_and_grad(&candidate.point, &mut grad)?;
        let ev = TrialEvaluation::with_gradient(candidate.id, val, grad);

        Ok((ev, AdjointEvalStats::new(1, 1)))
    }

    fn initial_kernel(&self, values: &[f64]) -> GpKernel {
        let dim = self.space.dim();
        let mean = values.iter().sum::<f64>() / (values.len().max(1) as f64);
        let var = (values.iter().map(|&y| (y - mean).powi(2)).sum::<f64>()
            / (values.len().max(1) as f64))
            .clamp(1e-4, 1e6);

        if self.options.use_ard && dim <= 24 {
            GpKernel::ArdMatern52 {
                length_scales: vec![0.4; dim],
                variance: var,
            }
        } else {
            GpKernel::Matern52 {
                length_scale: 0.4 * (dim as f64).sqrt().min(4.0),
                variance: var,
            }
        }
    }

    fn fit_all_surrogates(&mut self) -> Result<()> {
        let n = self.observations.len();

        if n < 2 {
            return Ok(());
        }

        let pts: Vec<&[f64]> = self
            .observations
            .iter()
            .map(|o| o.unit.as_slice())
            .collect();
        let vals: Vec<f64> = self.observations.iter().map(|o| o.value).collect();
        // Warm-start MLE from the previous fitted objective kernel when available!
        let init_k = self
            .obj_surrogate
            .as_ref()
            .map_or_else(|| self.initial_kernel(&vals), |s| s.kernel().clone());
        let reserve = n + 32;
        let fit_opts = GpFitOptions::default()
            .with_max_iters(40)
            .with_length_scale_bounds(0.02, 5.0);

        let all_have_grad =
            self.options.use_gradients && self.observations.iter().all(|o| o.unit_grad.is_some());

        let obj_model = if all_have_grad {
            let grads: Vec<&[f64]> = self
                .observations
                .iter()
                .map(|o| o.unit_grad.as_deref().expect("checked above"))
                .collect();

            match IncrementalGek::fit_mle(
                &pts,
                &vals,
                &grads,
                init_k.clone(),
                self.options.value_noise,
                self.options.grad_noise,
                fit_opts,
                reserve,
            ) {
                Ok(gek) => SurrogateModel::Gek(gek),
                Err(_) => SurrogateModel::Gp(IncrementalGp::fit_mle(
                    &pts,
                    &vals,
                    init_k,
                    self.options.value_noise.max(1e-6),
                    fit_opts,
                    reserve,
                )?),
            }
        } else {
            SurrogateModel::Gp(IncrementalGp::fit_mle(
                &pts,
                &vals,
                init_k,
                self.options.value_noise.max(1e-6),
                fit_opts,
                reserve,
            )?)
        };

        self.obj_surrogate = Some(obj_model);

        // Fit independent GP surrogates for each hard inequality constraint g_j(x) <= 0,
        // warm-starting each constraint's hyperparameters from its previous fit!
        let prev_cons_kernels: Vec<GpKernel> = self
            .constraint_surrogates
            .iter()
            .map(|s| s.kernel().clone())
            .collect();
        self.constraint_surrogates.clear();

        for c_idx in 0..self.options.num_constraints {
            let c_vals: Vec<f64> = self
                .observations
                .iter()
                .map(|o| o.constraints.get(c_idx).copied().unwrap_or(0.0))
                .collect();
            let c_k = prev_cons_kernels
                .get(c_idx)
                .cloned()
                .unwrap_or_else(|| self.initial_kernel(&c_vals));
            let c_gp = IncrementalGp::fit_mle(
                &pts,
                &c_vals,
                c_k,
                self.options.value_noise.max(1e-6),
                fit_opts,
                reserve,
            )?;
            self.constraint_surrogates.push(SurrogateModel::Gp(c_gp));
        }

        self.obs_since_refit = 0;
        Ok(())
    }

    fn try_incremental_append(&mut self, obs: &ObservedPoint) -> bool {
        let Some(ref mut obj_s) = self.obj_surrogate else {
            return false;
        };

        let mut ws = SurrogateWorkspace::with_capacity(
            (self.observations.len() + 2) * (self.space.dim() + 1),
            self.space.dim(),
        );

        let obj_ok = match obj_s {
            SurrogateModel::Gp(gp) => gp.append_observation(&obs.unit, obs.value, &mut ws).is_ok(),
            SurrogateModel::Gek(gek) => match obs.unit_grad.as_deref() {
                Some(g) => gek.append_site(&obs.unit, obs.value, g, &mut ws).is_ok(),
                None => false,
            },
            SurrogateModel::Nystrom(_) => false,
        };

        if !obj_ok {
            return false;
        }

        for (c_idx, cg) in self.constraint_surrogates.iter_mut().enumerate() {
            let val = obs.constraints.get(c_idx).copied().unwrap_or(0.0);

            if let SurrogateModel::Gp(gp) = cg
                && gp.append_observation(&obs.unit, val, &mut ws).is_err()
            {
                return false;
            }
        }

        true
    }

    fn search_box(&self) -> (Vec<f64>, Vec<f64>) {
        let d = self.space.dim();
        let (Some(turbo_opts), Some(turbo), Some(best)) = (
            self.options.turbo,
            self.turbo_state.as_ref(),
            self.best.as_ref(),
        ) else {
            return (vec![0.0_f64; d], vec![1.0_f64; d]);
        };

        let center = &best.unit_point;
        let mut weights = vec![1.0_f64; d];

        if turbo_opts.ard_scaling
            && let Some(ref s) = self.obj_surrogate
        {
            let ls = s.length_scales(d);
            let mut log_mean = 0.0_f64;

            for &l in &ls {
                log_mean += l.max(1e-6).ln();
            }

            let geo_mean = (log_mean / (d as f64)).exp();

            for j in 0..d {
                weights[j] = (ls[j] / geo_mean).clamp(0.25, 4.0);
            }
        }

        let mut half_widths = vec![0.0_f64; d];

        for j in 0..d {
            half_widths[j] = 0.5 * (turbo.length * weights[j]).min(1.0);
        }

        // Enforce rounding-aware discrete step floor so TuRBO trust regions never
        // freeze inside a single integer / grid / E-series rounding cell!
        self.space
            .rounding_aware_box(center, &half_widths)
            .unwrap_or_else(|_| (vec![0.0_f64; d], vec![1.0_f64; d]))
    }

    fn update_turbo(&mut self, val: f64, feasible: bool) {
        let (Some(opts), Some(state)) = (self.options.turbo, self.turbo_state.as_mut()) else {
            return;
        };

        let fail_tol = if opts.failure_tolerance == 0 {
            self.space.dim().max(4)
        } else {
            opts.failure_tolerance
        };

        if feasible
            && (!state.best_val_in_tr.is_finite()
                || val < state.best_val_in_tr - 1e-6 * state.best_val_in_tr.abs().max(1.0))
        {
            state.best_val_in_tr = val;
            state.success_count += 1;
            state.failure_count = 0;
        } else {
            state.success_count = 0;
            state.failure_count += 1;
        }

        if state.success_count >= opts.success_tolerance {
            state.length = (2.0 * state.length).min(opts.max_length);
            state.success_count = 0;
        } else if state.failure_count >= fail_tol {
            state.length *= 0.5;
            state.failure_count = 0;
        }

        if state.length < opts.min_length {
            // Restart TuRBO trust region with fresh Sobol probes!
            state.length = opts.initial_length;
            state.success_count = 0;
            state.failure_count = 0;
            state.best_val_in_tr = f64::INFINITY;
            state.restarts += 1;

            let n_restart = self.space.dim().clamp(4, 12);

            if let Ok(pts) = sample_qmc_unit(
                self.space.dim(),
                n_restart,
                self.options
                    .seed
                    .wrapping_add(1009 * (state.restarts as u64)),
            ) {
                self.init_queue.extend(pts);
            }
        }
    }

    fn best_feasible_value(&self) -> Option<f64> {
        self.best
            .as_ref()
            .and_then(|b| b.feasible.then_some(b.scalar_value()))
    }
}

impl AskTellSolver for BayesianOptimizer {
    type Checkpoint = BoCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let mut out = Vec::with_capacity(batch_size);

        // Drain initial DOE / TuRBO restart points first.
        let has_discrete = self.space.has_discrete();

        while out.len() < batch_size && !self.init_queue.is_empty() {
            let raw_unit = self.init_queue.remove(0);
            let (mut unit, mut point) = if has_discrete {
                self.space.snap_unit(&raw_unit)?
            } else {
                let p = self.space.decode(&raw_unit)?;
                (raw_unit, p)
            };

            if has_discrete
                && self
                    .observations
                    .iter()
                    .map(|o| o.unit.as_slice())
                    .chain(self.pending.iter().map(|c| c.unit_point.as_slice()))
                    .any(|existing| l2_dist_sq(existing, &unit) < 1e-10)
            {
                let d = self.space.dim();

                for attempt in 0..16_usize {
                    let axis = ((self.rng.next_u64() as usize) + attempt) % d;
                    let var = &self.space.variables()[axis];

                    if var.is_continuous() {
                        unit[axis] = self.rng.next_f64();
                    } else {
                        let step = if (attempt & 1) == 0 { 1_i64 } else { -1_i64 };
                        unit[axis] = var.step_discrete(unit[axis], step);
                    }

                    let (su, sp) = self.space.snap_unit(&unit)?;

                    if !self
                        .observations
                        .iter()
                        .map(|o| o.unit.as_slice())
                        .chain(self.pending.iter().map(|c| c.unit_point.as_slice()))
                        .any(|existing| l2_dist_sq(existing, &su) < 1e-10)
                    {
                        unit = su;
                        point = sp;
                        break;
                    }
                }
            }

            let id = self.next_id;
            self.next_id += 1;

            let cand = Candidate {
                id,
                unit_point: unit,
                point,
                fidelity: 0,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        if out.len() == batch_size {
            return Ok(out);
        }

        if self.obj_surrogate.is_none() {
            self.fit_all_surrogates()?;
        }

        let Some(base_obj) = self.obj_surrogate.clone() else {
            // Fallback uniform point if fewer than 2 observations exist.
            while out.len() < batch_size {
                let mut u = vec![0.0_f64; self.space.dim()];

                for slot in &mut u {
                    *slot = self.rng.next_f64();
                }

                let point = self.space.decode(&u)?;
                let id = self.next_id;
                self.next_id += 1;
                let cand = Candidate {
                    id,
                    unit_point: u,
                    point,
                    fidelity: 0,
                };
                self.pending.push(cand.clone());
                out.push(cand);
            }

            return Ok(out);
        };

        let (lo, hi) = self.search_box();
        let best_feas = self.best_feasible_value();
        let mut extra_seeds: Vec<Vec<f64>> = self
            .best
            .as_ref()
            .map(|b| vec![b.unit_point.clone()])
            .unwrap_or_default();

        // Seed multi-start acquisition optimization with exact ±1 discrete neighbors
        // of the incumbent inside the rounding-aware trust region!
        if has_discrete && let Some(ref b) = self.best {
            for (j, var) in self.space.variables().iter().enumerate() {
                if var.is_continuous() {
                    continue;
                }

                for dir in [-1_i64, 1_i64] {
                    let stepped = var.step_discrete(b.unit_point[j], dir);

                    if (stepped - b.unit_point[j]).abs() > 1e-12
                        && stepped >= lo[j] - 1e-12
                        && stepped <= hi[j] + 1e-12
                    {
                        let mut nb = b.unit_point.clone();
                        nb[j] = stepped.clamp(lo[j], hi[j]);
                        extra_seeds.push(nb);
                    }
                }
            }
        }

        // Condition fantasy surrogates AND joint QMC acquisitions on ALL currently
        // active `self.pending` trials BEFORE generating any new candidates, eliminating
        // duplicate recommendations across asynchronous concurrent worker pools!
        let total_cap = self.observations.len() + self.pending.len() + batch_size + 8;
        let mut fantasy_obj = base_obj.clone();
        let mut fantasy_cons = self.constraint_surrogates.clone();

        if let SurrogateModel::Gp(ref mut gp) = fantasy_obj {
            gp.reserve_capacity(total_cap);
        }

        for cg in &mut fantasy_cons {
            if let SurrogateModel::Gp(gp) = cg {
                gp.reserve_capacity(total_cap);
            }
        }

        let mut ws =
            SurrogateWorkspace::with_capacity(total_cap * (self.space.dim() + 1), self.space.dim());
        let mut specs_buf = Vec::with_capacity(self.options.num_constraints);
        let mut conditioned_pts: Vec<Vec<f64>> =
            Vec::with_capacity(self.pending.len() + batch_size);

        for pend in &self.pending {
            let pu = &pend.unit_point;

            let near_obs_or_cond = self
                .observations
                .iter()
                .map(|o| o.unit.as_slice())
                .chain(conditioned_pts.iter().map(Vec::as_slice))
                .any(|existing| l2_dist_sq(existing, pu) < 1e-12);

            if !near_obs_or_cond {
                if let Ok(pred) = fantasy_obj.predict_with_workspace(pu, &mut ws) {
                    match &mut fantasy_obj {
                        SurrogateModel::Gp(gp) => {
                            let _ = gp.append_observation(pu, pred.mean, &mut ws);
                        }
                        SurrogateModel::Gek(gek) => {
                            if let Ok(pg) = gek.predict_with_gradient(pu) {
                                let _ = gek.append_site(pu, pg.mean, &pg.mean_grad, &mut ws);
                            }
                        }
                        SurrogateModel::Nystrom(_) => {}
                    }
                }

                for cg in &mut fantasy_cons {
                    if let SurrogateModel::Gp(gp) = cg
                        && let Ok(cp) = gp.predict_with_workspace(pu, &mut ws)
                    {
                        let _ = gp.append_observation(pu, cp.mean, &mut ws);
                    }
                }

                conditioned_pts.push(pu.clone());
            }
        }

        while out.len() < batch_size {
            let acq_seed = self.rng.next_u64();

            let raw_cand_u = if let Some(qlog_mode) = self.qlog_ei_mode
                && fantasy_cons.is_empty()
                && let SurrogateModel::Gp(ref base_gp) = base_obj
            {
                let mut q_opts = match qlog_mode {
                    QLogEiMode::Standard(o) | QLogEiMode::Noisy(o) => o,
                };
                q_opts.seed = acq_seed;
                let pend_refs: Vec<&[f64]> = self
                    .pending
                    .iter()
                    .map(|c| c.unit_point.as_slice())
                    .collect();
                let target_best = match qlog_mode {
                    QLogEiMode::Standard(_) => Some(best_feas.unwrap_or(0.0)),
                    QLogEiMode::Noisy(_) => None,
                };
                let (u_best, _) = maximize_qlog_ei_candidate(
                    base_gp,
                    &pend_refs,
                    target_best,
                    &lo,
                    &hi,
                    self.options.acq_options.num_screen_samples.min(256),
                    self.options.acq_options.num_restarts.min(4),
                    q_opts,
                )?;
                u_best
            } else {
                let (u_best, _) = maximize_acquisition(
                    &fantasy_obj,
                    &fantasy_cons,
                    best_feas,
                    self.options.acquisition,
                    &lo,
                    &hi,
                    &extra_seeds,
                    self.options.acq_options,
                    acq_seed,
                )?;
                u_best
            };

            // Snap discrete/grid coordinates BEFORE duplicate detection so two continuous
            // proposals in the same rounding cell are caught immediately!
            let (mut cand_u, mut point) = if has_discrete {
                self.space.snap_unit(&raw_cand_u)?
            } else {
                let p = self.space.decode(&raw_cand_u)?;
                (raw_cand_u, p)
            };

            let is_dup = |u: &[f64]| -> bool {
                self.observations
                    .iter()
                    .map(|o| o.unit.as_slice())
                    .chain(self.pending.iter().map(|c| c.unit_point.as_slice()))
                    .chain(out.iter().map(|c| c.unit_point.as_slice()))
                    .any(|existing| l2_dist_sq(existing, u) < 1e-10)
            };

            if has_discrete {
                // Rounding-aware acquisition polish: evaluate exact acquisition at the
                // snapped L-BFGS-B proposal (if unseen) AND all unseen ±1 discrete neighbors
                // around both the proposal and the incumbent inside [lo, hi], picking the
                // highest-acquisition unseen canonical discrete cell!
                let mut best_alt: Option<(Vec<f64>, Vec<f64>, f64)> = None;

                if !is_dup(&cand_u) {
                    let score = eval_acq_scalar(
                        &fantasy_obj,
                        &fantasy_cons,
                        best_feas,
                        self.options.acquisition,
                        &cand_u,
                        &mut ws,
                        &mut specs_buf,
                    )
                    .unwrap_or(f64::NEG_INFINITY);
                    best_alt = Some((cand_u.clone(), point.clone(), score));
                }

                let mut anchors = vec![cand_u.clone()];

                if let Some(ref b) = self.best {
                    anchors.push(b.unit_point.clone());
                }

                let dirs: &[i64] = if is_dup(&cand_u) {
                    &[-1_i64, 1_i64, -2_i64, 2_i64]
                } else {
                    &[-1_i64, 1_i64]
                };

                for anchor in &anchors {
                    for (j, var) in self.space.variables().iter().enumerate() {
                        if var.is_continuous() {
                            continue;
                        }

                        for &dir in dirs {
                            let stepped = var.step_discrete(anchor[j], dir);

                            if (stepped - anchor[j]).abs() <= 1e-12
                                || stepped < lo[j] - 1e-12
                                || stepped > hi[j] + 1e-12
                            {
                                continue;
                            }

                            let mut trial_u = anchor.clone();
                            trial_u[j] = stepped;
                            let (su, sp) = self.space.snap_unit(&trial_u)?;

                            if is_dup(&su) {
                                continue;
                            }

                            let score = eval_acq_scalar(
                                &fantasy_obj,
                                &fantasy_cons,
                                best_feas,
                                self.options.acquisition,
                                &su,
                                &mut ws,
                                &mut specs_buf,
                            )
                            .unwrap_or(f64::NEG_INFINITY);

                            if best_alt.as_ref().is_none_or(|b| score > b.2) {
                                best_alt = Some((su, sp, score));
                            }
                        }
                    }
                }

                if let Some((su, sp, _)) = best_alt {
                    cand_u = su;
                    point = sp;
                } else {
                    // Fallback: random discrete/continuous probes inside [lo, hi].
                    for _ in 0..32_usize {
                        let mut trial_u = vec![0.0_f64; self.space.dim()];

                        for j in 0..self.space.dim() {
                            trial_u[j] = lo[j] + (hi[j] - lo[j]) * self.rng.next_f64();
                        }

                        let (su, sp) = self.space.snap_unit(&trial_u)?;

                        if !is_dup(&su) {
                            cand_u = su;
                            point = sp;
                            break;
                        }
                    }
                }
            } else if is_dup(&cand_u) {
                for _attempt in 0..16_usize {
                    for j in 0..self.space.dim() {
                        let span = (hi[j] - lo[j]).max(0.05);
                        cand_u[j] =
                            (cand_u[j] + 0.05 * span * self.rng.next_normal()).clamp(lo[j], hi[j]);
                    }

                    if !is_dup(&cand_u) {
                        break;
                    }
                }

                point = self.space.decode(&cand_u)?;
            }

            // Kriging Believer fantasy conditioning for subsequent batch members (q > 1).
            if out.len() + 1 < batch_size {
                if let Ok(pred) = fantasy_obj.predict_with_workspace(&cand_u, &mut ws) {
                    match &mut fantasy_obj {
                        SurrogateModel::Gp(gp) => {
                            let _ = gp.append_observation(&cand_u, pred.mean, &mut ws);
                        }
                        SurrogateModel::Gek(gek) => {
                            if let Ok(pg) = gek.predict_with_gradient(&cand_u) {
                                let _ = gek.append_site(&cand_u, pg.mean, &pg.mean_grad, &mut ws);
                            }
                        }
                        SurrogateModel::Nystrom(_) => {}
                    }
                }

                for cg in &mut fantasy_cons {
                    if let SurrogateModel::Gp(gp) = cg
                        && let Ok(cp) = gp.predict_with_workspace(&cand_u, &mut ws)
                    {
                        let _ = gp.append_observation(&cand_u, cp.mean, &mut ws);
                    }
                }
            }

            let id = self.next_id;
            self.next_id += 1;
            let cand = Candidate {
                id,
                unit_point: cand_u,
                point,
                fidelity: 0,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        let mut need_full_refit = false;

        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|c| c.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let cand = self.pending.swap_remove(pos);

            self.evaluations += 1;

            if ev.status != TrialStatus::Ok || ev.objectives.is_empty() {
                continue;
            }

            let val = ev.objectives[0];

            if !val.is_finite() {
                continue;
            }

            let viol = ev.total_constraint_violation();
            let feas = ev.is_feasible();

            let unit_grad = if let Some(ref gx) = ev.gradient {
                let mut gu = vec![0.0_f64; self.space.dim()];
                self.space
                    .chain_gradient_into(&cand.unit_point, gx, &mut gu)?;
                Some(gu)
            } else {
                None
            };

            let obs = ObservedPoint {
                unit: cand.unit_point.clone(),
                value: val,
                unit_grad,
                constraints: ev.constraints.clone(),
            };

            self.update_turbo(val, feas);

            let replace = match &self.best {
                None => true,
                Some(cur) => {
                    if feas && !cur.feasible {
                        true
                    } else if !feas && cur.feasible {
                        false
                    } else if !feas {
                        viol < cur.constraint_violation
                    } else {
                        val < cur.scalar_value()
                    }
                }
            };

            if replace {
                self.best = Some(BestSolution {
                    point: cand.point,
                    unit_point: cand.unit_point,
                    objectives: vec![val],
                    constraint_violation: viol,
                    feasible: feas,
                    evaluations: self.evaluations,
                    iterations: self.iterations + 1,
                    total_cost: self.evaluations as f64,
                    termination: TerminationReason::BudgetExhausted,
                });
            }

            self.observations.push(obs);
            self.obs_since_refit += 1;

            if self.obj_surrogate.is_some()
                && self.obs_since_refit < self.options.refit_interval.max(1)
            {
                let latest = self.observations.last().expect("just pushed").clone();

                if !self.try_incremental_append(&latest) {
                    need_full_refit = true;
                }
            } else {
                need_full_refit = true;
            }
        }

        if need_full_refit && self.observations.len() >= 2 && self.init_queue.is_empty() {
            self.fit_all_surrogates()?;
        }

        self.iterations += 1;
        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        self.best.clone()
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }

    fn iterations(&self) -> usize {
        self.iterations
    }

    fn is_finished(&self) -> bool {
        false
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        None
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        BoCheckpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            init_queue: self.init_queue.clone(),
            observations: self.observations.clone(),
            pending: self.pending.clone(),
            best: self.best.clone(),
            turbo_state: self.turbo_state.clone(),
            obs_since_refit: self.obs_since_refit,
            obj_surrogate: self
                .obj_surrogate
                .as_ref()
                .map(SurrogateSnapshot::from_model),
            constraint_surrogates: self
                .constraint_surrogates
                .iter()
                .map(SurrogateSnapshot::from_model)
                .collect(),
            qlog_ei_mode: self.qlog_ei_mode,
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        let mut bo = Self {
            space: cp.space,
            options: cp.options,
            rng: cp.rng,
            next_id: cp.next_id,
            evaluations: cp.evaluations,
            iterations: cp.iterations,
            init_queue: cp.init_queue,
            observations: cp.observations,
            pending: cp.pending,
            best: cp.best,
            turbo_state: cp.turbo_state,
            obj_surrogate: None,
            constraint_surrogates: Vec::new(),
            obs_since_refit: cp.obs_since_refit,
            qlog_ei_mode: cp.qlog_ei_mode,
        };

        if bo.observations.len() >= 2 && bo.init_queue.is_empty() {
            if let Some(snap) = cp.obj_surrogate {
                let n = bo.observations.len();
                let reserve = n + 32;
                let pts: Vec<&[f64]> = bo.observations.iter().map(|o| o.unit.as_slice()).collect();
                let vals: Vec<f64> = bo.observations.iter().map(|o| o.value).collect();
                let all_have_grad = bo.observations.iter().all(|o| o.unit_grad.is_some());

                let obj_model = if snap.is_gek && all_have_grad {
                    let grads: Vec<&[f64]> = bo
                        .observations
                        .iter()
                        .map(|o| o.unit_grad.as_deref().expect("checked above"))
                        .collect();

                    SurrogateModel::Gek(IncrementalGek::fit(
                        &pts,
                        &vals,
                        &grads,
                        snap.kernel,
                        snap.value_noise,
                        snap.grad_noise,
                        reserve,
                    )?)
                } else {
                    SurrogateModel::Gp(IncrementalGp::fit(
                        &pts,
                        &vals,
                        snap.kernel,
                        snap.value_noise,
                        reserve,
                    )?)
                };

                bo.obj_surrogate = Some(obj_model);

                for (c_idx, c_snap) in cp.constraint_surrogates.into_iter().enumerate() {
                    let c_vals: Vec<f64> = bo
                        .observations
                        .iter()
                        .map(|o| o.constraints.get(c_idx).copied().unwrap_or(0.0))
                        .collect();
                    let c_gp = IncrementalGp::fit(
                        &pts,
                        &c_vals,
                        c_snap.kernel,
                        c_snap.value_noise,
                        reserve,
                    )?;
                    bo.constraint_surrogates.push(SurrogateModel::Gp(c_gp));
                }
            } else {
                bo.fit_all_surrogates()?;
            }
        }

        Ok(bo)
    }
}

pub(crate) fn sample_qmc_unit(dim: usize, count: usize, seed: u64) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(count);

    if dim <= 1024 {
        let mut seq = OwenSobol::new(dim, seed)
            .map_err(|_| Error::InvalidParameter("OwenSobol init failed"))?;
        let mut buf = vec![0.0_f64; dim];

        for _ in 0..count {
            seq.next_into(&mut buf)
                .map_err(|_| Error::InvalidParameter("OwenSobol draw failed"))?;
            out.push(buf.clone());
        }
    } else {
        let mut rng = CounterRng::new(seed);

        for _ in 0..count {
            let mut buf = vec![0.0_f64; dim];

            for slot in &mut buf {
                *slot = rng.next_f64();
            }

            out.push(buf);
        }
    }

    Ok(out)
}

#[inline]
pub(crate) fn l2_dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}
