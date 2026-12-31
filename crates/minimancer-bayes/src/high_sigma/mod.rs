//! Solido-class Active-Learning High-Sigma (`4σ–6σ+`) rare-event failure-boundary
//! discovery (`AK-MCS` & `AK-SS`), Clopper–Pearson confidence certification,
//! process capability (`Cpk`), and Sobol/SRC mismatch-contribution Pareto ranking.
//!
//! Operates in standard normal mismatch space $\mathbf{u} \sim \mathcal{N}(\mathbf{0}, I_d)$
//! for a limit-state function $g(\mathbf{u})$ with failure event $g(\mathbf{u}) \le t$
//! (default threshold $t = 0$).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`, supporting
//! synchronous execution, transport-agnostic [`AskTellSolver`] batches, and
//! parallel `cauldrun::WorkScheduler` evaluation under the `parallel` feature.

mod pareto;
mod screening;
mod subset;

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::{normal_cdf, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::acquisition::{ActiveLearningCriterion, select_ak_mcs_batch};
use broomstick_stats::confidence::{ConfidenceInterval, clopper_pearson};
use broomstick_stats::qmc::{MAX_SOBOL_DIM, OwenSobol};
use minimancer_core::{
    AskTellSolver, BestSolution, Candidate, CounterRng, Error, EvalBudget, Result, StopSignal,
    TerminationReason, TrialEvaluation, TrialStatus, run_ask_tell_sync,
};

use crate::bo::l2_dist_sq;
use crate::surrogate::{IncrementalGek, IncrementalGp, SurrogateModel, SurrogateWorkspace};

#[cfg(feature = "parallel")]
use cauldrun_scheduler::{ExecutionContext, JobPriority, TaskContext, WorkScheduler};
#[cfg(feature = "parallel")]
use minimancer_core::{run_ask_tell_parallel, run_ask_tell_parallel_with_context};

pub use self::screening::{
    HighSigmaScreenWorkspace, StreamingScreenSummary, screen_gp_pool_with_workspace,
};

use self::pareto::{compute_cpk, compute_sobol_src_pareto, generate_initial_gaussian_doe, l2_norm};
use self::screening::extract_worst_from_ws;
use self::subset::SubsetState;

/// High-sigma active-learning estimation strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HighSigmaMethod {
    /// Start with fast streaming `AK-MCS`; automatically promote to `AK-SS`
    /// when failures are rarer than `15 / pool_size` (typical for `4.5σ–6σ+`).
    Auto,
    /// Active-Learning Monte Carlo Simulation (`AK-MCS`, Echard et al. 2011)
    /// over a streaming `pool_size` (`100k–1M+`) Owen-Sobol Gaussian pool.
    AkMcs,
    /// Active-Learning Subset Simulation (`AK-SS`, Huang et al. 2016) walking
    /// conditional MMA MCMC levels down to `6σ+` ($p \sim 10^{-10}$).
    AkSs,
}

/// Configuration for [`ActiveHighSigmaEstimator`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HighSigmaOptions {
    /// Failure threshold $t$; a sample fails whenever $g(\mathbf{u}) \le t$ (default `0.0`).
    pub threshold: f64,
    /// Optional upper specification limit for two-sided $C_{pk}$ (default `None`).
    pub upper_threshold: Option<f64>,
    /// Estimation strategy (`Auto`, `AkMcs`, or `AkSs`; default `Auto`).
    pub method: HighSigmaMethod,
    /// Active-learning boundary criterion (`EchardU` or `BichonEff`; default `EchardU`).
    pub criterion: ActiveLearningCriterion,
    /// Echard stopping threshold $\min U(u) \ge u_{\text{target}}$ (default `2.0`).
    pub u_target: f64,
    /// Two-sided confidence level $1 - \alpha \in (0, 1)$ for Clopper–Pearson bounds (default `0.95`).
    pub confidence: f64,
    /// Initial Owen-Sobol DOE count (`0` uses `clamp(3 * dim, 12, 36)`).
    pub num_initial_points: usize,
    /// Outer standard-deviation spread for the inflated half of the initial DOE (default `2.2`).
    pub initial_spread_sigma: f64,
    /// Hard cap on exact limit-state evaluations (default `300`).
    pub max_exact_evaluations: usize,
    /// Streaming candidate pool size for `AK-MCS` screening (default `100_000`; supports `1_000_000+`).
    pub pool_size: usize,
    /// Samples per conditional Subset Simulation level for `AK-SS` (default `4_000`).
    pub subset_samples_per_level: usize,
    /// Conditional level probability $p_0 \in (0, 0.5]$ for `AK-SS` (default `0.1`).
    pub subset_level_prob: f64,
    /// Maximum conditional Subset Simulation levels (default `14`, reaching past `7σ`).
    pub subset_max_levels: usize,
    /// Component-wise Modified Metropolis–Hastings proposal std $\sigma_p$ (default `1.0`).
    pub subset_proposal_std: f64,
    /// Maximum exact enrichment evaluations per `AK-SS` conditional level (default `24`).
    pub max_enrich_per_level: usize,
    /// Minimum Euclidean separation in $u$-space between simultaneous batch queries (default `0.25`).
    pub min_batch_separation: f64,
    /// Condition on exact limit-state gradients via `IncrementalGek` when supplied (default `false`).
    pub use_gradients: bool,
    /// Use ARD Matérn-5/2 kernel when `dim <= 16` (default `true`).
    pub use_ard: bool,
    /// Surrogate observation noise variance (default `1e-7`).
    pub noise_variance: f64,
    /// Gradient observation noise variance when `use_gradients == true` (default `1e-5`).
    pub grad_noise_variance: f64,
    /// Refit GP hyperparameters every `refit_interval` exact evaluations (default `4`).
    pub refit_interval: usize,
    /// Saltelli base sample count $N$ for surrogate Sobol/SRC Pareto (`0` disables; default `512`).
    pub sobol_base_samples: usize,
    /// Maximum number of worst failing mismatch vectors retained in [`HighSigmaReport`] (default `10`).
    pub top_failures_keep: usize,
    /// Deterministic RNG / QMC scramble seed (default `42`).
    pub seed: u64,
}

impl Default for HighSigmaOptions {
    fn default() -> Self {
        Self {
            threshold: 0.0,
            upper_threshold: None,
            method: HighSigmaMethod::Auto,
            criterion: ActiveLearningCriterion::EchardU,
            u_target: 2.0,
            confidence: 0.95,
            num_initial_points: 0,
            initial_spread_sigma: 2.2,
            max_exact_evaluations: 300,
            pool_size: 100_000,
            subset_samples_per_level: 4_000,
            subset_level_prob: 0.1,
            subset_max_levels: 14,
            subset_proposal_std: 1.0,
            max_enrich_per_level: 24,
            min_batch_separation: 0.25,
            use_gradients: false,
            use_ard: true,
            noise_variance: 1e-7,
            grad_noise_variance: 1e-5,
            refit_interval: 4,
            sobol_base_samples: 512,
            top_failures_keep: 10,
            seed: 42,
        }
    }
}

/// One failing mismatch vector recorded during high-sigma screening or exact verification.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FailureSample {
    /// Standard-normal mismatch vector $\mathbf{u} \in \mathbb{R}^d$.
    pub u: Vec<f64>,
    /// Limit-state value $g(\mathbf{u})$ (failing whenever $\le t$).
    pub limit_state: f64,
    /// Euclidean distance $\|\mathbf{u}\|_2$ from nominal (in $\sigma$ units).
    pub radius_sigma: f64,
    /// `true` if `limit_state` came from an exact simulation, `false` if from the converged GP.
    pub exact: bool,
}

/// One entry in the Sobol / SRC Mismatch-Contribution Pareto ("Top Offenders").
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OffenderRank {
    /// Zero-based mismatch variable index.
    pub param_index: usize,
    /// First-order (main-effect) Sobol sensitivity index $S_i$.
    pub first_order: f64,
    /// Total-effect Sobol sensitivity index $S_{T_i}$ (ranking key).
    pub total_order: f64,
    /// Standardized Regression Coefficient (`SRC`) $\beta_i$ (signed sensitivity direction).
    pub src_coefficient: f64,
    /// Normalized share of total-effect variance contribution in `[0, 1]`.
    pub variance_share: f64,
}

/// Certified high-sigma reliability and mismatch-contribution report.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HighSigmaReport {
    /// Estimated failure probability $\hat{P}_f = P(g(\mathbf{u}) \le t)$.
    pub failure_prob: f64,
    /// Estimated parametric yield $1 - \hat{P}_f$.
    pub yield_rate: f64,
    /// Equivalent one-sided normal yield sigma $\beta = -\Phi^{-1}(\hat{P}_f)$.
    pub equivalent_sigma: f64,
    /// Estimated standard error of `failure_prob`.
    pub std_error: f64,
    /// Coefficient of variation `std_error / failure_prob` (`0.0` if `failure_prob == 0`).
    pub cov: f64,
    /// Conservative two-sided Clopper–Pearson confidence interval on `failure_prob`.
    pub clopper_pearson_ci: ConfidenceInterval,
    /// Estimated process capability index $C_{pk}$.
    pub cpk: f64,
    /// Unconditional surrogate response mean $\mathbb{E}[g(\mathbf{u})]$.
    pub response_mean: f64,
    /// Unconditional surrogate response standard deviation $\operatorname{Std}(g(\mathbf{u}))$.
    pub response_std: f64,
    /// Method ultimately executed (`AkMcs` or `AkSs`).
    pub method_used: HighSigmaMethod,
    /// Total exact limit-state evaluations dispatched.
    pub exact_evaluations: usize,
    /// Total mismatch vectors screened on the GP surrogate.
    pub surrogate_screened: usize,
    /// Number of Subset Simulation conditional levels completed (`1` for `AK-MCS`).
    pub subset_levels: usize,
    /// Final minimum Echard $U$-value across the active boundary pool.
    pub min_u: f64,
    /// Whether Echard's stopping criterion (`min_u >= u_target`) was certified.
    pub converged: bool,
    /// Worst failing mismatch vectors (sorted by `limit_state` ascending).
    pub worst_failures: Vec<FailureSample>,
    /// Mismatch-contribution Pareto table ranked descending by total-effect Sobol $S_{T_i}$.
    pub pareto: Vec<OffenderRank>,
    /// Linear `SRC` coefficient of determination $R^2 \in [0, 1]$.
    pub src_r_squared: f64,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct ExactObs {
    pub(super) u: Vec<f64>,
    pub(super) value: f64,
    pub(super) grad: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) enum EstimatorPhase {
    InitDoe,
    AkMcs,
    AkSs,
    Finished,
}

#[cfg(feature = "serde")]
mod serde_f64_inf {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(val: &f64, serializer: S) -> core::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if val.is_finite() {
            serializer.serialize_some(val)
        } else {
            serializer.serialize_none()
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> core::result::Result<f64, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt = Option::<f64>::deserialize(deserializer)?;
        Ok(opt.unwrap_or(f64::INFINITY))
    }
}

/// Complete serializable checkpoint of [`ActiveHighSigmaEstimator`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HighSigmaCheckpoint {
    dim: usize,
    options: HighSigmaOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    phase: EstimatorPhase,
    active_method: HighSigmaMethod,
    ak_mcs_stage_full: bool,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<ExactObs>,
    pending: Vec<Candidate>,
    obs_since_refit: usize,
    subset: SubsetState,
    surrogate_screened: usize,
    final_pf: f64,
    final_std_error: f64,
    final_cov: f64,
    final_ci: ConfidenceInterval,
    #[cfg_attr(feature = "serde", serde(with = "serde_f64_inf"))]
    final_min_u: f64,
    final_mean: f64,
    final_std: f64,
    final_levels: usize,
    converged: bool,
    surrogate_worst: Vec<FailureSample>,
    best: Option<BestSolution>,
}

/// Solido-class Active-Learning High-Sigma (`4σ–6σ+`) failure-boundary estimator.
///
/// Screens `100k–1M+` standard-normal mismatch vectors on a GP / GEK surrogate
/// using 8-query blocked screening, dispatches exact evaluations strictly near
/// the active failure boundary in parallel [`AskTellSolver`] batches, and
/// certifies failure probability, Clopper–Pearson confidence intervals, `Cpk`,
/// worst failing samples, and $O(n N d)$ Sobol/SRC mismatch-contribution Pareto rankings.
#[derive(Clone, Debug)]
pub struct ActiveHighSigmaEstimator {
    dim: usize,
    options: HighSigmaOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    phase: EstimatorPhase,
    active_method: HighSigmaMethod,
    ak_mcs_stage_full: bool,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<ExactObs>,
    pending: Vec<Candidate>,
    surrogate: Option<SurrogateModel>,
    obs_since_refit: usize,
    subset: SubsetState,
    surrogate_screened: usize,
    final_pf: f64,
    final_std_error: f64,
    final_cov: f64,
    final_ci: ConfidenceInterval,
    final_min_u: f64,
    final_mean: f64,
    final_std: f64,
    final_levels: usize,
    converged: bool,
    surrogate_worst: Vec<FailureSample>,
    best: Option<BestSolution>,
}

impl ActiveHighSigmaEstimator {
    /// Construct a new [`ActiveHighSigmaEstimator`] over `dim`-dimensional
    /// standard normal mismatch space $\mathbf{u} \sim \mathcal{N}(\mathbf{0}, I_d)$.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or invalid numerical options.
    pub fn new(dim: usize, options: HighSigmaOptions) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter("high-sigma dimension must be >= 1"));
        }

        if !options.threshold.is_finite()
            || !options.u_target.is_finite()
            || options.u_target < 0.0
            || !options.confidence.is_finite()
            || options.confidence <= 0.0
            || options.confidence >= 1.0
            || !options.initial_spread_sigma.is_finite()
            || options.initial_spread_sigma <= 0.0
            || options.max_exact_evaluations < 4
            || options.pool_size < 64
            || options.subset_samples_per_level < 40
            || !options.subset_level_prob.is_finite()
            || options.subset_level_prob <= 0.0
            || options.subset_level_prob > 0.5
            || options.subset_max_levels == 0
            || !options.subset_proposal_std.is_finite()
            || options.subset_proposal_std <= 0.0
        {
            return Err(Error::InvalidParameter(
                "invalid HighSigmaOptions parameter",
            ));
        }

        let mut rng = CounterRng::new(options.seed);
        let n_init = if options.num_initial_points == 0 {
            (3 * dim).clamp(12, 36).min(options.max_exact_evaluations)
        } else {
            options
                .num_initial_points
                .max(4)
                .min(options.max_exact_evaluations)
        };

        let init_queue =
            generate_initial_gaussian_doe(dim, n_init, options.initial_spread_sigma, &mut rng);
        let subset = SubsetState::new(options.subset_max_levels, &mut rng);

        let default_ci = ConfidenceInterval {
            lower: 0.0,
            upper: 1.0,
            point_estimate: 0.0,
            confidence: options.confidence,
        };

        Ok(Self {
            dim,
            options,
            rng,
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            phase: EstimatorPhase::InitDoe,
            active_method: options.method,
            ak_mcs_stage_full: options.pool_size <= 25_000,
            init_queue,
            observations: Vec::new(),
            pending: Vec::new(),
            surrogate: None,
            obs_since_refit: 0,
            subset,
            surrogate_screened: 0,
            final_pf: 0.0,
            final_std_error: 0.0,
            final_cov: 0.0,
            final_ci: default_ci,
            final_min_u: 0.0,
            final_mean: 0.0,
            final_std: 0.0,
            final_levels: 0,
            converged: false,
            surrogate_worst: Vec::new(),
            best: None,
        })
    }

    /// Dimensionality $d$ of the mismatch vector $\mathbf{u} \sim \mathcal{N}(\mathbf{0}, I_d)$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Borrow the fitted GP / GEK limit-state surrogate, if initialized.
    #[inline]
    #[must_use]
    pub const fn surrogate(&self) -> Option<&SurrogateModel> {
        self.surrogate.as_ref()
    }

    /// Run the active-learning high-sigma estimation synchronously and emit the
    /// certified [`HighSigmaReport`].
    ///
    /// # Errors
    ///
    /// Propagates solver, surrogate, or sensitivity-analysis errors.
    pub fn estimate_sync<E, F>(
        &mut self,
        batch_size: usize,
        stop: &E,
        mut limit_state: F,
    ) -> Result<HighSigmaReport>
    where
        E: StopSignal + ?Sized,
        F: FnMut(&[f64]) -> f64,
    {
        let budget = EvalBudget::max_evaluations(self.options.max_exact_evaluations);
        let _ = run_ask_tell_sync(self, batch_size.max(1), budget, stop, |cand| {
            let g = limit_state(&cand.point);
            TrialEvaluation::scalar(cand.id, g)
        })?;

        self.report()
    }

    /// Run the active-learning high-sigma estimation with parallel `cauldrun`
    /// batch evaluations and emit the certified [`HighSigmaReport`].
    ///
    /// # Errors
    ///
    /// Propagates scheduler, solver, surrogate, or sensitivity-analysis errors.
    #[cfg(feature = "parallel")]
    pub fn estimate_parallel<E, F>(
        &mut self,
        scheduler: &WorkScheduler,
        batch_size: usize,
        stop: &E,
        limit_state: F,
    ) -> Result<HighSigmaReport>
    where
        E: StopSignal + Sync + ?Sized,
        F: Fn(&[f64]) -> f64 + Send + Sync,
    {
        let budget = EvalBudget::max_evaluations(self.options.max_exact_evaluations);
        let _ = run_ask_tell_parallel(
            self,
            scheduler,
            JobPriority::Batch,
            batch_size.max(1),
            budget,
            stop,
            |cand| {
                let g = limit_state(&cand.point);
                TrialEvaluation::scalar(cand.id, g)
            },
        )?;

        self.report()
    }

    /// Run the active-learning high-sigma estimation with parallel `cauldrun`
    /// batch evaluations governed by a unified [`ExecutionContext`]
    /// (`JobPriority`, `CancelToken`, `Deadline`, `PauseBarrier`, `MemoryBudget`,
    /// and `LaneCap`) and emit the certified [`HighSigmaReport`].
    ///
    /// # Errors
    ///
    /// Propagates scheduler, solver, surrogate, or sensitivity-analysis errors.
    #[cfg(feature = "parallel")]
    pub fn estimate_parallel_with_context<F>(
        &mut self,
        scheduler: &WorkScheduler,
        ctx: &alloc::sync::Arc<ExecutionContext>,
        batch_size: usize,
        limit_state: F,
    ) -> Result<HighSigmaReport>
    where
        F: Fn(&[f64], &mut TaskContext<'_>) -> f64 + Send + Sync,
    {
        let budget = EvalBudget::max_evaluations(self.options.max_exact_evaluations);
        let _ = run_ask_tell_parallel_with_context(
            self,
            scheduler,
            ctx,
            batch_size.max(1),
            budget,
            |cand, task_ctx| {
                let g = limit_state(&cand.point, task_ctx);
                TrialEvaluation::scalar(cand.id, g)
            },
        )?;

        self.report()
    }

    /// Compute and return the complete certified [`HighSigmaReport`] (including
    /// Clopper–Pearson CI, `Cpk`, worst failing samples, and Sobol/SRC Pareto).
    ///
    /// If the estimator stopped early (e.g. budget cap), finalizes the estimate
    /// using the latest fitted surrogate.
    ///
    /// # Errors
    ///
    /// Returns an error if fewer than 2 exact evaluations have been recorded.
    pub fn report(&mut self) -> Result<HighSigmaReport> {
        if self.surrogate.is_none() && self.observations.len() >= 2 {
            self.fit_surrogate()?;
        }

        if !matches!(self.phase, EstimatorPhase::Finished) && self.surrogate.is_some() {
            match self.active_method {
                HighSigmaMethod::AkMcs => {
                    let _ = self.run_ak_mcs_screen_and_maybe_finish(true)?;
                }
                HighSigmaMethod::AkSs | HighSigmaMethod::Auto => {
                    self.finalize_subset_current_surrogate()?;
                }
            }
        }

        let pf = self.final_pf.clamp(0.0, 1.0);
        let yield_rate = (1.0 - pf).clamp(0.0, 1.0);
        let equivalent_sigma = if pf <= 0.0 {
            f64::INFINITY
        } else if pf >= 1.0 {
            f64::NEG_INFINITY
        } else {
            -normal_inv_cdf(pf)
        };

        let cpk = compute_cpk(
            self.final_mean,
            self.final_std,
            self.options.threshold,
            self.options.upper_threshold,
        );

        let worst_failures = self.collect_worst_failures();
        let (pareto, src_r_squared) = match self.surrogate {
            Some(ref surr) => compute_sobol_src_pareto(
                surr,
                self.dim,
                self.options.sobol_base_samples,
                self.options.seed,
            )?,
            None => (Vec::new(), 0.0),
        };

        Ok(HighSigmaReport {
            failure_prob: pf,
            yield_rate,
            equivalent_sigma,
            std_error: self.final_std_error,
            cov: self.final_cov,
            clopper_pearson_ci: self.final_ci,
            cpk,
            response_mean: self.final_mean,
            response_std: self.final_std,
            method_used: match self.active_method {
                HighSigmaMethod::AkMcs => HighSigmaMethod::AkMcs,
                HighSigmaMethod::AkSs | HighSigmaMethod::Auto => HighSigmaMethod::AkSs,
            },
            exact_evaluations: self.evaluations,
            surrogate_screened: self.surrogate_screened,
            subset_levels: self.final_levels.max(1),
            min_u: self.final_min_u,
            converged: self.converged,
            worst_failures,
            pareto,
            src_r_squared,
        })
    }

    fn initial_kernel(&self, vals: &[f64]) -> GpKernel {
        let mean = vals.iter().sum::<f64>() / (vals.len().max(1) as f64);
        let var = (vals.iter().map(|&y| (y - mean).powi(2)).sum::<f64>()
            / (vals.len().max(1) as f64))
            .clamp(1e-4, 1e8);
        let ls = 3.5 * (self.dim as f64).sqrt().min(4.0);

        if self.options.use_ard && self.dim <= 16 {
            GpKernel::ArdMatern52 {
                length_scales: vec![ls; self.dim],
                variance: var,
            }
        } else {
            GpKernel::Matern52 {
                length_scale: ls,
                variance: var,
            }
        }
    }

    fn fit_surrogate(&mut self) -> Result<()> {
        let n = self.observations.len();

        if n < 2 {
            return Ok(());
        }

        let pts: Vec<&[f64]> = self.observations.iter().map(|o| o.u.as_slice()).collect();
        let vals: Vec<f64> = self.observations.iter().map(|o| o.value).collect();
        // Warm-start MLE refits from previous fitted kernel instead of cold-starting!
        let init_k = self
            .surrogate
            .as_ref()
            .map_or_else(|| self.initial_kernel(&vals), |s| s.kernel().clone());
        let reserve = n + 48;
        let (max_iters, grad_tol) = if self.surrogate.is_some() {
            (12, 1e-3)
        } else {
            (45, 1e-5)
        };
        let fit_opts = GpFitOptions::default()
            .with_max_iters(max_iters)
            .with_grad_tol(grad_tol)
            .with_length_scale_bounds(0.3, 60.0);

        let all_grads =
            self.options.use_gradients && self.observations.iter().all(|o| o.grad.is_some());

        let model = if all_grads {
            let grads: Vec<&[f64]> = self
                .observations
                .iter()
                .map(|o| o.grad.as_deref().expect("checked"))
                .collect();

            match IncrementalGek::fit_mle(
                &pts,
                &vals,
                &grads,
                init_k.clone(),
                self.options.noise_variance.max(1e-8),
                self.options.grad_noise_variance.max(1e-6),
                fit_opts,
                reserve,
            ) {
                Ok(gek) => SurrogateModel::Gek(gek),
                Err(_) => SurrogateModel::Gp(IncrementalGp::fit_mle(
                    &pts,
                    &vals,
                    init_k,
                    self.options.noise_variance.max(1e-7),
                    fit_opts,
                    reserve,
                )?),
            }
        } else {
            SurrogateModel::Gp(IncrementalGp::fit_mle(
                &pts,
                &vals,
                init_k,
                self.options.noise_variance.max(1e-7),
                fit_opts,
                reserve,
            )?)
        };

        self.surrogate = Some(model);
        self.obs_since_refit = 0;
        Ok(())
    }

    fn try_incremental_append(&mut self, obs: &ExactObs) -> bool {
        let Some(ref mut surr) = self.surrogate else {
            return false;
        };

        let mut ws = SurrogateWorkspace::with_capacity(
            (self.observations.len() + 2) * (self.dim + 1),
            self.dim,
        );

        match surr {
            SurrogateModel::Gp(gp) => gp.append_observation(&obs.u, obs.value, &mut ws).is_ok(),
            SurrogateModel::Gek(gek) => {
                if let Some(ref g) = obs.grad {
                    gek.append_site(&obs.u, obs.value, g, &mut ws).is_ok()
                } else {
                    false
                }
            }
            SurrogateModel::Nystrom(_) => false,
        }
    }

    fn run_ak_mcs_screen_and_maybe_finish(&mut self, force_finish: bool) -> Result<Vec<Vec<f64>>> {
        let Some(ref surr) = self.surrogate else {
            return Ok(Vec::new());
        };

        // Multi-stage pool ramp: enrich quickly on 25k QMC samples first, then
        // escalate to the full pool (e.g. 1,000,000+) once the boundary is sharp!
        loop {
            let active_pool = if self.ak_mcs_stage_full || force_finish {
                self.options.pool_size
            } else {
                self.options.pool_size.min(25_000)
            };

            let keep_boundary = 256_usize;
            let keep_worst = self.options.top_failures_keep.max(1);
            let mut ws = HighSigmaScreenWorkspace::with_capacity(
                surr.obs_rows() + 8,
                self.dim,
                keep_boundary,
                keep_worst,
            );
            let mut qmc = if self.dim <= MAX_SOBOL_DIM {
                OwenSobol::new(self.dim, self.options.seed ^ 0xA11C_E551).ok()
            } else {
                None
            };

            let summary = screen_gp_pool_with_workspace(
                surr,
                self.dim,
                active_pool,
                self.options.threshold,
                self.options.u_target,
                self.options.criterion,
                self.options.seed ^ 0xA11C_E551,
                qmc.as_mut(),
                &mut ws,
            )?;
            self.surrogate_screened += summary.screened;

            let pf = (summary.fail_count as f64) / (summary.screened as f64);
            let se = (pf * (1.0 - pf) / (summary.screened as f64)).sqrt();
            let cov = if pf > 0.0 { se / pf } else { 0.0 };
            let ci = clopper_pearson(
                summary.fail_count as u64,
                summary.screened as u64,
                self.options.confidence,
            )
            .map_err(|_| Error::InvalidParameter("clopper-pearson failed"))?;

            self.final_pf = pf;
            self.final_std_error = se;
            self.final_cov = cov;
            self.final_ci = ci;
            self.final_min_u = summary.min_u;
            self.final_mean = summary.response_mean;
            self.final_std = summary.response_std;
            self.final_levels = 1;
            self.surrogate_worst = extract_worst_from_ws(&ws);

            if !self.ak_mcs_stage_full
                && !force_finish
                && (summary.min_u >= self.options.u_target
                    || self.evaluations >= self.options.max_exact_evaluations)
            {
                self.ak_mcs_stage_full = true;
                continue;
            }

            if summary.min_u >= self.options.u_target
                || self.evaluations >= self.options.max_exact_evaluations
                || force_finish
            {
                self.converged = summary.min_u >= self.options.u_target;
                self.phase = EstimatorPhase::Finished;
                return Ok(Vec::new());
            }

            // Filter out already-evaluated points before batch diversity selection.
            let d = self.dim;
            let mut cand_vecs: Vec<Vec<f64>> = Vec::with_capacity(ws.boundary_len);
            let mut cand_means: Vec<f64> = Vec::with_capacity(ws.boundary_len);
            let mut cand_stds: Vec<f64> = Vec::with_capacity(ws.boundary_len);

            for i in 0..ws.boundary_len {
                let u = &ws.boundary_coords[i * d..(i + 1) * d];

                if !self.is_already_sampled(u) {
                    cand_vecs.push(u.to_vec());
                    cand_means.push(ws.boundary_means[i]);
                    cand_stds.push(ws.boundary_stds[i]);
                }
            }

            if cand_vecs.is_empty() {
                if !self.ak_mcs_stage_full {
                    self.ak_mcs_stage_full = true;
                    continue;
                }

                self.converged = true;
                self.phase = EstimatorPhase::Finished;
                return Ok(Vec::new());
            }

            let refs: Vec<&[f64]> = cand_vecs.iter().map(Vec::as_slice).collect();
            let chosen = select_ak_mcs_batch(
                &refs,
                &cand_means,
                &cand_stds,
                self.options.threshold,
                cand_vecs.len().min(32),
                self.options.min_batch_separation,
                self.options.criterion,
            )
            .map_err(|_| Error::InvalidParameter("AK-MCS batch selection failed"))?;

            return Ok(chosen.into_iter().map(|i| cand_vecs[i].clone()).collect());
        }
    }

    pub(super) fn is_already_sampled(&self, u: &[f64]) -> bool {
        self.observations.iter().any(|o| l2_dist_sq(&o.u, u) < 1e-8)
            || self.pending.iter().any(|c| l2_dist_sq(&c.point, u) < 1e-8)
    }

    fn collect_worst_failures(&self) -> Vec<FailureSample> {
        let mut all: Vec<FailureSample> = Vec::new();

        for obs in &self.observations {
            if obs.value <= self.options.threshold {
                all.push(FailureSample {
                    u: obs.u.clone(),
                    limit_state: obs.value,
                    radius_sigma: l2_norm(&obs.u),
                    exact: true,
                });
            }
        }

        for sample in &self.surrogate_worst {
            if !all.iter().any(|e| l2_dist_sq(&e.u, &sample.u) < 1e-6) {
                all.push(sample.clone());
            }
        }

        all.sort_by(|a, b| a.limit_state.total_cmp(&b.limit_state));
        all.truncate(self.options.top_failures_keep);
        all
    }

    fn make_candidate(&mut self, u: Vec<f64>) -> Candidate {
        let unit_point: Vec<f64> = u.iter().map(|&v| normal_cdf(v)).collect();
        let id = self.next_id;
        self.next_id += 1;

        let cand = Candidate {
            id,
            unit_point,
            point: u,
            fidelity: 0,
        };
        self.pending.push(cand.clone());
        cand
    }
}

impl AskTellSolver for ActiveHighSigmaEstimator {
    type Checkpoint = HighSigmaCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        if matches!(self.phase, EstimatorPhase::Finished) {
            return Ok(Vec::new());
        }

        if matches!(self.phase, EstimatorPhase::InitDoe) {
            let mut out = Vec::with_capacity(batch_size);

            while out.len() < batch_size && !self.init_queue.is_empty() {
                let u = self.init_queue.remove(0);
                out.push(self.make_candidate(u));
            }

            if !out.is_empty() {
                return Ok(out);
            }

            if self.surrogate.is_none() && self.observations.len() >= 2 {
                self.fit_surrogate()?;
            }

            match self.options.method {
                HighSigmaMethod::AkMcs => {
                    self.active_method = HighSigmaMethod::AkMcs;
                    self.phase = EstimatorPhase::AkMcs;
                }
                HighSigmaMethod::AkSs => {
                    self.active_method = HighSigmaMethod::AkSs;
                    self.phase = EstimatorPhase::AkSs;
                }
                HighSigmaMethod::Auto => {
                    let pilot_n = self.options.pool_size.min(50_000);
                    let pilot_fails = if let Some(ref surr) = self.surrogate {
                        let mut ws = HighSigmaScreenWorkspace::with_capacity(
                            surr.obs_rows() + 8,
                            self.dim,
                            16,
                            4,
                        );
                        let mut qmc = if self.dim <= MAX_SOBOL_DIM {
                            OwenSobol::new(self.dim, self.options.seed ^ 0xB007_1001).ok()
                        } else {
                            None
                        };
                        let sum = screen_gp_pool_with_workspace(
                            surr,
                            self.dim,
                            pilot_n,
                            self.options.threshold,
                            self.options.u_target,
                            self.options.criterion,
                            self.options.seed ^ 0xB007_1001,
                            qmc.as_mut(),
                            &mut ws,
                        )?;
                        self.surrogate_screened += sum.screened;
                        sum.fail_count
                    } else {
                        0
                    };

                    if pilot_fails >= 15 {
                        self.active_method = HighSigmaMethod::AkMcs;
                        self.phase = EstimatorPhase::AkMcs;
                    } else {
                        self.active_method = HighSigmaMethod::AkSs;
                        self.phase = EstimatorPhase::AkSs;
                    }
                }
            }
        }

        let next_points = match self.phase {
            EstimatorPhase::AkMcs => {
                let mut pts = self.run_ak_mcs_screen_and_maybe_finish(false)?;
                pts.truncate(batch_size);
                pts
            }
            EstimatorPhase::AkSs => self.advance_subset_and_select_batch(batch_size)?,
            EstimatorPhase::InitDoe | EstimatorPhase::Finished => Vec::new(),
        };

        let mut out = Vec::with_capacity(next_points.len());

        for u in next_points {
            out.push(self.make_candidate(u));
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

            if self
                .best
                .as_ref()
                .is_none_or(|cur| val < cur.scalar_value())
            {
                self.best = Some(BestSolution {
                    point: cand.point.clone(),
                    unit_point: cand.unit_point.clone(),
                    objectives: vec![val],
                    constraint_violation: 0.0,
                    feasible: val <= self.options.threshold,
                    evaluations: self.evaluations,
                    iterations: self.iterations + 1,
                    total_cost: self.evaluations as f64,
                    termination: TerminationReason::BudgetExhausted,
                });
            }

            let obs = ExactObs {
                u: cand.point,
                value: val,
                grad: ev.gradient.clone(),
            };
            self.observations.push(obs);
            self.obs_since_refit += 1;

            if self.surrogate.is_some() && self.obs_since_refit < self.options.refit_interval.max(1)
            {
                let latest = self.observations.last().expect("just pushed").clone();

                if !self.try_incremental_append(&latest) {
                    need_full_refit = true;
                }
            } else {
                need_full_refit = true;
            }
        }

        if need_full_refit && self.init_queue.is_empty() && self.observations.len() >= 2 {
            self.fit_surrogate()?;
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
        matches!(self.phase, EstimatorPhase::Finished)
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        if matches!(self.phase, EstimatorPhase::Finished) {
            if self.converged {
                Some(TerminationReason::TargetReached)
            } else {
                Some(TerminationReason::BudgetExhausted)
            }
        } else {
            None
        }
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        HighSigmaCheckpoint {
            dim: self.dim,
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            phase: self.phase.clone(),
            active_method: self.active_method,
            ak_mcs_stage_full: self.ak_mcs_stage_full,
            init_queue: self.init_queue.clone(),
            observations: self.observations.clone(),
            pending: self.pending.clone(),
            obs_since_refit: self.obs_since_refit,
            subset: self.subset.clone(),
            surrogate_screened: self.surrogate_screened,
            final_pf: self.final_pf,
            final_std_error: self.final_std_error,
            final_cov: self.final_cov,
            final_ci: self.final_ci,
            final_min_u: self.final_min_u,
            final_mean: self.final_mean,
            final_std: self.final_std,
            final_levels: self.final_levels,
            converged: self.converged,
            surrogate_worst: self.surrogate_worst.clone(),
            best: self.best.clone(),
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        let mut est = Self {
            dim: cp.dim,
            options: cp.options,
            rng: cp.rng,
            next_id: cp.next_id,
            evaluations: cp.evaluations,
            iterations: cp.iterations,
            phase: cp.phase,
            active_method: cp.active_method,
            ak_mcs_stage_full: cp.ak_mcs_stage_full,
            init_queue: cp.init_queue,
            observations: cp.observations,
            pending: cp.pending,
            surrogate: None,
            obs_since_refit: cp.obs_since_refit,
            subset: cp.subset,
            surrogate_screened: cp.surrogate_screened,
            final_pf: cp.final_pf,
            final_std_error: cp.final_std_error,
            final_cov: cp.final_cov,
            final_ci: cp.final_ci,
            final_min_u: cp.final_min_u,
            final_mean: cp.final_mean,
            final_std: cp.final_std,
            final_levels: cp.final_levels,
            converged: cp.converged,
            surrogate_worst: cp.surrogate_worst,
            best: cp.best,
        };

        if est.init_queue.is_empty() && est.observations.len() >= 2 {
            est.fit_surrogate()?;
        }

        Ok(est)
    }
}
