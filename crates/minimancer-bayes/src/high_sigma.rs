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

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::{normal_cdf, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::acquisition::{
    ActiveLearningCriterion, ak_mcs_status, bichon_eff_scaled, select_ak_mcs_batch,
};
use broomstick_stats::confidence::{ConfidenceInterval, clopper_pearson};
use broomstick_stats::qmc::{MAX_SOBOL_DIM, OwenSobol, Sobol};
use broomstick_stats::sensitivity::{sobol_indices_from_samples, src_coefficients};
use minimancer_core::{
    AskTellSolver, BestSolution, Candidate, CounterRng, Error, EvalBudget, Result, StopSignal,
    TerminationReason, TrialEvaluation, TrialStatus, run_ask_tell_sync,
};

use crate::bo::l2_dist_sq;
use crate::surrogate::{IncrementalGek, IncrementalGp, SurrogateModel, SurrogateWorkspace};

#[cfg(feature = "parallel")]
use cauldrun_scheduler::{JobPriority, WorkScheduler};
#[cfg(feature = "parallel")]
use minimancer_core::run_ask_tell_parallel;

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

/// Reusable zero-allocation scratch workspace for streaming million-point
/// surrogate screening via [`screen_gp_pool_with_workspace`].
#[derive(Clone, Debug)]
pub struct HighSigmaScreenWorkspace {
    dim: usize,
    keep_boundary: usize,
    keep_worst: usize,
    surrogate_ws: SurrogateWorkspace,
    u_buf: Vec<f64>,
    qmc_buf: Vec<f64>,
    boundary_coords: Vec<f64>,
    boundary_scores: Vec<f64>,
    boundary_means: Vec<f64>,
    boundary_stds: Vec<f64>,
    boundary_len: usize,
    worst_coords: Vec<f64>,
    worst_vals: Vec<f64>,
    worst_len: usize,
}

impl HighSigmaScreenWorkspace {
    /// Pre-allocate scratch buffers for streaming GP screening in `dim` dimensions
    /// against a surrogate with up to `max_obs_rows` Cholesky rows.
    #[must_use]
    pub fn with_capacity(
        max_obs_rows: usize,
        dim: usize,
        keep_boundary: usize,
        keep_worst: usize,
    ) -> Self {
        let kb = keep_boundary.max(1);
        let kw = keep_worst.max(1);

        Self {
            dim,
            keep_boundary: kb,
            keep_worst: kw,
            surrogate_ws: SurrogateWorkspace::with_capacity(max_obs_rows, dim),
            u_buf: vec![0.0_f64; dim],
            qmc_buf: vec![0.0_f64; dim],
            boundary_coords: vec![0.0_f64; kb * dim],
            boundary_scores: vec![f64::NEG_INFINITY; kb],
            boundary_means: vec![0.0_f64; kb],
            boundary_stds: vec![0.0_f64; kb],
            boundary_len: 0,
            worst_coords: vec![0.0_f64; kw * dim],
            worst_vals: vec![f64::INFINITY; kw],
            worst_len: 0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.boundary_len = 0;
        self.worst_len = 0;
    }
}

/// Summary statistics from one streaming [`screen_gp_pool_with_workspace`] pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingScreenSummary {
    /// Number of candidate mismatch vectors screened.
    pub screened: usize,
    /// Number of vectors with predicted mean $\hat{\mu}(\mathbf{u}) \le t$.
    pub fail_count: usize,
    /// Number of candidates that required the $O(M^2)$ variance solve (the rest
    /// were mathematically certified safe by the exact $O(M)$ mean-first bound).
    pub variance_solves: usize,
    /// Minimum Echard $U$-value observed across the screened pool (exact whenever `< u_target`).
    pub min_u: f64,
    /// Unconditional surrogate response mean across the screened pool.
    pub response_mean: f64,
    /// Unconditional surrogate response standard deviation across the screened pool.
    pub response_std: f64,
}

/// Stream `pool_size` standard-normal mismatch vectors through `surrogate` with
/// **zero heap allocations** inside the hot loop, using an exact $O(M)$
/// mean-first lower bound ($U(\mathbf{u}) \ge |\hat{\mu}(\mathbf{u}) - t| / \sigma_{\text{prior}}$)
/// to skip the $O(M^2)$ variance solve on points far from the failure boundary.
///
/// The top boundary candidates and worst failing vectors are populated inside `ws`.
///
/// # Errors
///
/// Rejects dimension mismatches, non-finite thresholds, or zero `pool_size`.
#[allow(clippy::too_many_arguments)]
pub fn screen_gp_pool_with_workspace(
    surrogate: &SurrogateModel,
    dim: usize,
    pool_size: usize,
    threshold: f64,
    u_target: f64,
    criterion: ActiveLearningCriterion,
    seed: u64,
    mut qmc: Option<&mut OwenSobol>,
    ws: &mut HighSigmaScreenWorkspace,
) -> Result<StreamingScreenSummary> {
    if dim == 0 || ws.dim != dim {
        return Err(Error::DimensionMismatch {
            expected: dim,
            actual: ws.dim,
        });
    }

    if pool_size == 0 || !threshold.is_finite() || !u_target.is_finite() || u_target < 0.0 {
        return Err(Error::InvalidParameter(
            "invalid streaming screen parameters",
        ));
    }

    ws.reset();
    let mut rng = CounterRng::new(seed);
    let mut fail_count = 0_usize;
    let mut variance_solves = 0_usize;
    let mut min_u = f64::INFINITY;
    let mut min_retained_score = f64::NEG_INFINITY;

    // Welford online mean & M2 for unconditional Cpk.
    let mut w_mean = 0.0_f64;
    let mut w_m2 = 0.0_f64;

    for idx in 0..pool_size {
        if let Some(seq) = qmc.as_deref_mut() {
            let _ = seq.next_into(&mut ws.qmc_buf[..dim]);

            for j in 0..dim {
                let p = ws.qmc_buf[j].clamp(1e-12, 1.0 - 1e-12);
                ws.u_buf[j] = fast_normal_inv_cdf(p);
            }
        } else {
            for slot in ws.u_buf.iter_mut().take(dim) {
                *slot = rng.next_normal();
            }
        }

        let mean = surrogate.predict_mean_with_workspace(&ws.u_buf[..dim], &mut ws.surrogate_ws)?;

        let count_f = (idx + 1) as f64;
        let delta = mean - w_mean;
        w_mean += delta / count_f;
        w_m2 += delta * (mean - w_mean);

        if mean <= threshold {
            fail_count += 1;
            insert_worst_from_u_buf(ws, mean);
        }

        let abs_diff = (mean - threshold).abs();

        // Compute the exact variance threshold below which this candidate is mathematically
        // guaranteed to satisfy U >= cutoff_u (and EFF == 0 for BichonEff when outside band):
        //   var <= (abs_diff / cutoff_u)^2  ==>  abs_diff / sqrt(var) >= cutoff_u!
        let cutoff_u = match criterion {
            ActiveLearningCriterion::EchardU => {
                if min_retained_score.is_finite() {
                    (-min_retained_score).max(u_target)
                } else {
                    f64::INFINITY
                }
            }
            ActiveLearningCriterion::BichonEff { band_sigma } => {
                if ws.boundary_len < ws.keep_boundary {
                    f64::INFINITY
                } else {
                    band_sigma.max(u_target)
                }
            }
        };

        let var_stop = if cutoff_u.is_finite() && cutoff_u > 0.0 {
            let ratio = abs_diff / cutoff_u;
            ratio * ratio
        } else {
            -1.0
        };

        let Some(var) =
            surrogate.finish_variance_bounded_with_workspace(var_stop, &mut ws.surrogate_ws)?
        else {
            if cutoff_u < min_u {
                min_u = cutoff_u;
            }

            continue;
        };

        variance_solves += 1;
        let sd = var.sqrt();

        let u_val = if sd <= 1e-15 {
            if abs_diff == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            abs_diff / sd
        };

        if u_val < min_u {
            min_u = u_val;
        }

        let priority = match criterion {
            ActiveLearningCriterion::EchardU => -u_val,
            ActiveLearningCriterion::BichonEff { band_sigma } => {
                if sd <= 1e-15 {
                    0.0
                } else {
                    bichon_eff_scaled(mean, sd, threshold, band_sigma).map_or(0.0, |v| v.value)
                }
            }
        };

        if priority > min_retained_score || ws.boundary_len < ws.keep_boundary {
            min_retained_score = insert_boundary_from_u_buf(ws, priority, mean, sd);
        }
    }

    let response_std = if pool_size > 1 {
        (w_m2 / (pool_size as f64)).max(0.0).sqrt()
    } else {
        0.0
    };

    Ok(StreamingScreenSummary {
        screened: pool_size,
        fail_count,
        variance_solves,
        min_u,
        response_mean: w_mean,
        response_std,
    })
}

/// Zero-allocation helper borrowing `ws.u_buf` and writing into `ws.boundary_*` cleanly.
#[inline]
fn insert_boundary_from_u_buf(
    ws: &mut HighSigmaScreenWorkspace,
    score: f64,
    mean: f64,
    std: f64,
) -> f64 {
    let d = ws.dim;

    if ws.boundary_len < ws.keep_boundary {
        let slot = ws.boundary_len;
        ws.boundary_coords[slot * d..(slot + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.boundary_scores[slot] = score;
        ws.boundary_means[slot] = mean;
        ws.boundary_stds[slot] = std;
        ws.boundary_len += 1;

        if ws.boundary_len < ws.keep_boundary {
            return f64::NEG_INFINITY;
        }
    } else {
        let mut min_idx = 0_usize;
        let mut min_score = ws.boundary_scores[0];

        for (i, &s) in ws
            .boundary_scores
            .iter()
            .enumerate()
            .take(ws.boundary_len)
            .skip(1)
        {
            if s < min_score {
                min_score = s;
                min_idx = i;
            }
        }

        if score <= min_score {
            return min_score;
        }

        ws.boundary_coords[min_idx * d..(min_idx + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.boundary_scores[min_idx] = score;
        ws.boundary_means[min_idx] = mean;
        ws.boundary_stds[min_idx] = std;
    }

    let mut min_score = ws.boundary_scores[0];

    for &s in ws.boundary_scores.iter().take(ws.boundary_len).skip(1) {
        if s < min_score {
            min_score = s;
        }
    }

    min_score
}

/// Zero-allocation helper inserting `ws.u_buf` into `ws.worst_*` without split-borrow issues.
#[inline]
fn insert_worst_from_u_buf(ws: &mut HighSigmaScreenWorkspace, val: f64) {
    let d = ws.dim;

    if ws.worst_len < ws.keep_worst {
        let slot = ws.worst_len;
        ws.worst_coords[slot * d..(slot + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.worst_vals[slot] = val;
        ws.worst_len += 1;
        return;
    }

    let mut max_idx = 0_usize;
    let mut max_val = ws.worst_vals[0];

    for (i, &v) in ws.worst_vals.iter().enumerate().take(ws.worst_len).skip(1) {
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }

    if val < max_val {
        ws.worst_coords[max_idx * d..(max_idx + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.worst_vals[max_idx] = val;
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct ExactObs {
    u: Vec<f64>,
    value: f64,
    grad: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum EstimatorPhase {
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

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SubsetState {
    level: usize,
    level_enrich_count: usize,
    log_pf: f64,
    cov_sq_sum: f64,
    prev_threshold: Option<f64>,
    prev_seeds: Vec<Vec<f64>>,
    level_rng_seeds: Vec<u64>,
    nominal_mean: f64,
    nominal_std: f64,
    nominal_recorded: bool,
}

impl SubsetState {
    fn new(max_levels: usize, rng: &mut CounterRng) -> Self {
        let mut level_rng_seeds = Vec::with_capacity(max_levels.max(1));

        for _ in 0..max_levels.max(1) {
            level_rng_seeds.push(rng.next_u64());
        }

        Self {
            level: 0,
            level_enrich_count: 0,
            log_pf: 0.0,
            cov_sq_sum: 0.0,
            prev_threshold: None,
            prev_seeds: Vec::new(),
            level_rng_seeds,
            nominal_mean: 0.0,
            nominal_std: 0.0,
            nominal_recorded: false,
        }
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
/// Screens `100k–1M+` standard-normal mismatch vectors on a GP / GEK surrogate,
/// dispatches exact evaluations strictly near the active failure boundary in
/// parallel [`AskTellSolver`] batches, and certifies failure probability,
/// Clopper–Pearson confidence intervals, `Cpk`, worst failing samples, and
/// Sobol/SRC mismatch-contribution Pareto rankings.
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
        let (pareto, src_r_squared) = self.compute_sobol_src_pareto()?;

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
        let init_k = self.initial_kernel(&vals);
        let reserve = n + 48;
        let fit_opts = GpFitOptions::default()
            .with_max_iters(45)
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

            // If we just certified the 25k staging pool, immediately escalate to the full pool!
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

    fn advance_subset_and_select_batch(&mut self, batch_size: usize) -> Result<Vec<Vec<f64>>> {
        let Some(ref surr) = self.surrogate else {
            return Ok(Vec::new());
        };

        let n_seeds = ((self.options.subset_samples_per_level as f64)
            * self.options.subset_level_prob)
            .round()
            .max(1.0) as usize;
        let chain_len = (self.options.subset_samples_per_level / n_seeds).max(2);
        let n_actual = n_seeds * chain_len;
        let p0_eff = (n_seeds as f64) / (n_actual as f64);
        let mut sws = SurrogateWorkspace::with_capacity(surr.obs_rows() + 8, self.dim);

        let mut pool_coords = vec![0.0_f64; n_actual * self.dim];
        let mut pool_means = vec![0.0_f64; n_actual];
        let mut pool_stds = vec![0.0_f64; n_actual];

        loop {
            let level = self.subset.level;
            let level_seed = self.subset.level_rng_seeds[level];

            // 1. Generate conditional level pool purely on the GP surrogate (millisecond runtime!).
            if level == 0 {
                generate_level0_gaussian_pool(self.dim, n_actual, level_seed, &mut pool_coords);
            } else {
                generate_mma_level_pool(
                    self.dim,
                    &self.subset.prev_seeds,
                    chain_len,
                    self.subset.prev_threshold.unwrap_or(f64::INFINITY),
                    self.options.subset_proposal_std,
                    level_seed,
                    surr,
                    &mut sws,
                    &mut pool_coords,
                )?;
            }

            // 2. Predict surrogate (mean, std) across the level pool.
            for i in 0..n_actual {
                let u = &pool_coords[i * self.dim..(i + 1) * self.dim];
                let pred = surr.predict_with_workspace(u, &mut sws)?;
                pool_means[i] = pred.mean;
                pool_stds[i] = pred.std_dev;
            }
            self.surrogate_screened += n_actual;

            if level == 0 {
                let (m, s) = mean_and_std(&pool_means);
                self.subset.nominal_mean = m;
                self.subset.nominal_std = s;
                self.subset.nominal_recorded = true;
            }

            // 3. Determine intermediate level threshold t_k = max(t_final, q_{p0}(mu)).
            let mut order: Vec<usize> = (0..n_actual).collect();
            order.sort_by(|&a, &b| pool_means[a].total_cmp(&pool_means[b]));

            let level_fails = pool_means
                .iter()
                .filter(|&&y| y <= self.options.threshold)
                .count();
            let raw_thresh =
                f64::midpoint(pool_means[order[n_seeds - 1]], pool_means[order[n_seeds]]);
            let is_final = level_fails >= n_seeds
                || raw_thresh <= self.options.threshold
                || level + 1 >= self.options.subset_max_levels;
            let t_k = if is_final {
                self.options.threshold
            } else {
                raw_thresh.max(self.options.threshold)
            };

            let status = ak_mcs_status(&pool_means, &pool_stds, t_k, self.options.u_target)
                .map_err(|_| Error::InvalidParameter("AK-SS status computation failed"))?;

            // 4. If boundary uncertainty exceeds target and budget permits, dispatch active batch!
            let can_enrich = !status.converged_u
                && self.subset.level_enrich_count < self.options.max_enrich_per_level
                && self.evaluations < self.options.max_exact_evaluations;

            if can_enrich {
                let mut cand_vecs: Vec<Vec<f64>> = Vec::new();
                let mut cand_means: Vec<f64> = Vec::new();
                let mut cand_stds: Vec<f64> = Vec::new();

                for i in 0..n_actual {
                    let u = &pool_coords[i * self.dim..(i + 1) * self.dim];

                    if !self.is_already_sampled(u) {
                        cand_vecs.push(u.to_vec());
                        cand_means.push(pool_means[i]);
                        cand_stds.push(pool_stds[i]);
                    }
                }

                if !cand_vecs.is_empty() {
                    let want = batch_size
                        .min(self.options.max_enrich_per_level - self.subset.level_enrich_count)
                        .min(self.options.max_exact_evaluations - self.evaluations)
                        .max(1);
                    let refs: Vec<&[f64]> = cand_vecs.iter().map(Vec::as_slice).collect();
                    let chosen = select_ak_mcs_batch(
                        &refs,
                        &cand_means,
                        &cand_stds,
                        t_k,
                        want,
                        self.options.min_batch_separation,
                        self.options.criterion,
                    )
                    .map_err(|_| Error::InvalidParameter("AK-SS batch selection failed"))?;

                    if !chosen.is_empty() {
                        self.subset.level_enrich_count += chosen.len();
                        return Ok(chosen.into_iter().map(|i| cand_vecs[i].clone()).collect());
                    }
                }
            }

            // 5. Level certified (or capped): accumulate probability & CoV and advance!
            if is_final {
                self.finish_subset_level(
                    &pool_coords,
                    &pool_means,
                    n_seeds,
                    chain_len,
                    level_fails,
                    status.min_u,
                )?;
                return Ok(Vec::new());
            }

            let gamma = if level == 0 {
                0.0
            } else {
                estimate_chain_gamma(&pool_means, n_seeds, chain_len, t_k, p0_eff)
            };
            self.subset.log_pf += p0_eff.ln();
            self.subset.cov_sq_sum +=
                ((1.0 - p0_eff) / (p0_eff * (n_actual as f64))) * (1.0 + gamma);
            self.subset.prev_threshold = Some(t_k);
            self.subset.prev_seeds = order
                .iter()
                .take(n_seeds)
                .map(|&idx| pool_coords[idx * self.dim..(idx + 1) * self.dim].to_vec())
                .collect();
            self.subset.level += 1;
            self.subset.level_enrich_count = 0;
        }
    }

    fn finish_subset_level(
        &mut self,
        pool_coords: &[f64],
        pool_means: &[f64],
        n_seeds: usize,
        chain_len: usize,
        level_fails: usize,
        min_u: f64,
    ) -> Result<()> {
        let n_actual = n_seeds * chain_len;
        let level = self.subset.level;

        if level_fails == 0 {
            self.final_pf = 0.0;
            self.final_std_error = 0.0;
            self.final_cov = 0.0;
            self.final_ci = clopper_pearson(0, n_actual as u64, self.options.confidence)
                .map_err(|_| Error::InvalidParameter("clopper-pearson failed"))?;
        } else {
            let p_last = (level_fails as f64) / (n_actual as f64);
            let gamma = if level == 0 {
                0.0
            } else {
                estimate_chain_gamma(
                    pool_means,
                    n_seeds,
                    chain_len,
                    self.options.threshold,
                    p_last,
                )
            };

            let log_pf = self.subset.log_pf + p_last.ln();
            let cov_sq = self.subset.cov_sq_sum
                + ((1.0 - p_last) / (p_last * (n_actual as f64))) * (1.0 + gamma);
            let pf = log_pf.exp().clamp(0.0, 1.0);
            let cov = cov_sq.max(0.0).sqrt();
            let se = pf * cov;

            self.final_pf = pf;
            self.final_cov = cov;
            self.final_std_error = se;
            self.final_ci = subset_clopper_pearson_ci(pf, cov, n_actual, self.options.confidence)?;
        }

        self.final_min_u = min_u;
        self.final_mean = self.subset.nominal_mean;
        self.final_std = self.subset.nominal_std;
        self.final_levels = level + 1;
        self.converged = min_u >= self.options.u_target;
        self.surrogate_worst = extract_worst_from_pool(
            pool_coords,
            pool_means,
            self.dim,
            self.options.threshold,
            self.options.top_failures_keep,
        );
        self.phase = EstimatorPhase::Finished;
        Ok(())
    }

    fn finalize_subset_current_surrogate(&mut self) -> Result<()> {
        // Complete remaining subset levels purely on the latest surrogate without
        // requesting additional exact evaluations.
        let saved_cap = self.options.max_exact_evaluations;
        self.options.max_exact_evaluations = self.evaluations;
        let _ = self.advance_subset_and_select_batch(1)?;
        self.options.max_exact_evaluations = saved_cap;
        Ok(())
    }

    fn is_already_sampled(&self, u: &[f64]) -> bool {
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

    fn compute_sobol_src_pareto(&self) -> Result<(Vec<OffenderRank>, f64)> {
        let n = self.options.sobol_base_samples;

        if n < 8 {
            return Ok((Vec::new(), 0.0));
        }

        let Some(ref surr) = self.surrogate else {
            return Ok((Vec::new(), 0.0));
        };

        let d = self.dim;
        let mut sws = SurrogateWorkspace::with_capacity(surr.obs_rows() + 8, d);
        let mut a_flat = vec![0.0_f64; n * d];
        let mut b_flat = vec![0.0_f64; n * d];

        if 2 * d <= MAX_SOBOL_DIM {
            let mut qmc = Sobol::with_scramble(2 * d, self.options.seed ^ 0x50B0_1111)
                .map_err(|_| Error::InvalidParameter("sobol init failed"))?;
            qmc.seek(1);
            let mut row = vec![0.0_f64; 2 * d];

            for k in 0..n {
                qmc.next_into(&mut row)
                    .map_err(|_| Error::InvalidParameter("sobol draw failed"))?;

                for j in 0..d {
                    a_flat[k * d + j] = fast_normal_inv_cdf(row[j].clamp(1e-12, 1.0 - 1e-12));
                    b_flat[k * d + j] = fast_normal_inv_cdf(row[d + j].clamp(1e-12, 1.0 - 1e-12));
                }
            }
        } else {
            let mut rng = CounterRng::new(self.options.seed ^ 0x50B0_1111);

            for slot in &mut a_flat {
                *slot = rng.next_normal();
            }

            for slot in &mut b_flat {
                *slot = rng.next_normal();
            }
        }

        let mut y_a = vec![0.0_f64; n];
        let mut y_b = vec![0.0_f64; n];
        let mut y_ab_flat = vec![0.0_f64; d * n];
        let mut pt = vec![0.0_f64; d];

        for k in 0..n {
            let row_a = &a_flat[k * d..(k + 1) * d];
            let row_b = &b_flat[k * d..(k + 1) * d];
            y_a[k] = surr.predict_mean_with_workspace(row_a, &mut sws)?;
            y_b[k] = surr.predict_mean_with_workspace(row_b, &mut sws)?;

            pt.copy_from_slice(row_a);

            for j in 0..d {
                let saved = pt[j];
                pt[j] = row_b[j];
                y_ab_flat[j * n + k] = surr.predict_mean_with_workspace(&pt, &mut sws)?;
                pt[j] = saved;
            }
        }

        let y_ab_slices: Vec<&[f64]> = (0..d).map(|j| &y_ab_flat[j * n..(j + 1) * n]).collect();
        let sobol_rep = sobol_indices_from_samples(&y_a, &y_b, &y_ab_slices)
            .map_err(|_| Error::InvalidParameter("sobol index calculation failed"))?;

        let (src_coeffs, r2) = match src_coefficients(&a_flat, d, &y_a) {
            Ok(reg) => (reg.coefficients, reg.r_squared),
            Err(_) => (vec![0.0; d], 0.0),
        };

        let st_sum: f64 = sobol_rep.total_order.iter().map(|&v| v.max(0.0)).sum();

        let mut pareto: Vec<OffenderRank> = (0..d)
            .map(|j| {
                let st = sobol_rep.total_order[j].max(0.0);
                let share = if st_sum > 0.0 { st / st_sum } else { 0.0 };

                OffenderRank {
                    param_index: j,
                    first_order: sobol_rep.first_order[j],
                    total_order: sobol_rep.total_order[j],
                    src_coefficient: src_coeffs[j],
                    variance_share: share,
                }
            })
            .collect();

        pareto.sort_by(|a, b| {
            b.total_order
                .total_cmp(&a.total_order)
                .then_with(|| a.param_index.cmp(&b.param_index))
        });

        Ok((pareto, r2))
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

            // All initial DOE points dispatched; fit surrogate and pick active phase.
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
                    // Quick pilot screen on the fitted GP to detect whether failures
                    // are rare enough to require Subset Simulation (AK-SS).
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

fn generate_initial_gaussian_doe(
    dim: usize,
    n_init: usize,
    spread_sigma: f64,
    rng: &mut CounterRng,
) -> Vec<Vec<f64>> {
    let mut pts = Vec::with_capacity(n_init);
    let seed = rng.next_u64();
    let mut qmc = if dim <= MAX_SOBOL_DIM {
        OwenSobol::new(dim, seed).ok()
    } else {
        None
    };
    let mut buf = vec![0.0_f64; dim];
    let n_core = n_init / 2;

    for i in 0..n_init {
        let scale = if i < n_core { 1.0 } else { spread_sigma };

        if let Some(ref mut seq) = qmc {
            let _ = seq.next_into(&mut buf);

            for slot in &mut buf {
                *slot = scale * fast_normal_inv_cdf(slot.clamp(1e-12, 1.0 - 1e-12));
            }
        } else {
            for slot in &mut buf {
                *slot = scale * rng.next_normal();
            }
        }

        pts.push(buf.clone());
    }

    pts
}

fn generate_level0_gaussian_pool(dim: usize, n: usize, seed: u64, out: &mut [f64]) {
    if dim <= MAX_SOBOL_DIM
        && let Ok(mut qmc) = OwenSobol::new(dim, seed)
    {
        for i in 0..n {
            let row = &mut out[i * dim..(i + 1) * dim];
            let _ = qmc.next_into(row);

            for slot in row.iter_mut() {
                *slot = fast_normal_inv_cdf(slot.clamp(1e-12, 1.0 - 1e-12));
            }
        }

        return;
    }

    let mut rng = CounterRng::new(seed);

    for slot in out.iter_mut().take(n * dim) {
        *slot = rng.next_normal();
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_mma_level_pool(
    dim: usize,
    prev_seeds: &[Vec<f64>],
    chain_len: usize,
    prev_threshold: f64,
    proposal_std: f64,
    seed: u64,
    surr: &SurrogateModel,
    ws: &mut SurrogateWorkspace,
    out: &mut [f64],
) -> Result<()> {
    let mut rng = CounterRng::new(seed);
    let mut cand = vec![0.0_f64; dim];

    for (s, seed_vec) in prev_seeds.iter().enumerate() {
        let base = s * chain_len;
        out[base * dim..(base + 1) * dim].copy_from_slice(seed_vec);

        for step in 1..chain_len {
            let prev_idx = base + step - 1;
            let cur_idx = base + step;

            // Component-wise Modified Metropolis–Hastings against standard normal N(0, 1).
            for j in 0..dim {
                let xj = out[prev_idx * dim + j];
                let prop = xj + proposal_std * rng.next_normal();
                let log_acc = 0.5 * (xj * xj - prop * prop);

                if log_acc >= 0.0 || rng.next_f64().max(1e-300).ln() < log_acc {
                    cand[j] = prop;
                } else {
                    cand[j] = xj;
                }
            }

            let y_cand = surr.predict_mean_with_workspace(&cand, ws)?;

            if y_cand <= prev_threshold {
                out[cur_idx * dim..(cur_idx + 1) * dim].copy_from_slice(&cand);
            } else {
                let prev_start = prev_idx * dim;
                let cur_start = cur_idx * dim;

                for j in 0..dim {
                    out[cur_start + j] = out[prev_start + j];
                }
            }
        }
    }

    Ok(())
}

/// Au & Beck (2001) Eq. (27) Markov chain correlation factor $\gamma$ across
/// `n_seeds` independent chains of length `chain_len`.
fn estimate_chain_gamma(
    responses: &[f64],
    n_seeds: usize,
    chain_len: usize,
    threshold: f64,
    p: f64,
) -> f64 {
    if chain_len <= 1 || p <= 0.0 || p >= 1.0 {
        return 0.0;
    }

    let r0 = p * (1.0 - p);

    if r0 <= 0.0 {
        return 0.0;
    }

    let mut gamma = 0.0_f64;

    for lag in 1..chain_len {
        let mut sum_prod = 0.0_f64;
        let pairs_per_chain = chain_len - lag;

        for s in 0..n_seeds {
            let base = s * chain_len;

            for j in 0..pairs_per_chain {
                let a = usize::from(responses[base + j] <= threshold);
                let b = usize::from(responses[base + j + lag] <= threshold);
                sum_prod += (a * b) as f64;
            }
        }

        let rk = sum_prod / ((n_seeds * pairs_per_chain) as f64) - p * p;
        let rho_k = rk / r0;
        let weight = 1.0 - (lag as f64) / (chain_len as f64);
        gamma += 2.0 * weight * rho_k;
    }

    gamma.max(0.0)
}

/// Construct a conservative Clopper–Pearson interval matching Subset Simulation's
/// effective binomial sample size (`k_eff ≈ 1 / cov^2`, `n_eff = k_eff / pf`),
/// falling back cleanly to a log-normal CI if `n_eff` overflows `u64`.
fn subset_clopper_pearson_ci(
    pf: f64,
    cov: f64,
    min_trials: usize,
    confidence: f64,
) -> Result<ConfidenceInterval> {
    if pf <= 0.0 {
        return clopper_pearson(0, min_trials as u64, confidence)
            .map_err(|_| Error::InvalidParameter("clopper-pearson failed"));
    }

    if pf >= 1.0 {
        return clopper_pearson(min_trials as u64, min_trials as u64, confidence)
            .map_err(|_| Error::InvalidParameter("clopper-pearson failed"));
    }

    let cov_clamped = cov.max(1e-4);
    let k_eff_f = ((1.0 - pf) / (cov_clamped * cov_clamped)).clamp(1.0, 10_000.0);
    let n_eff_f = (k_eff_f / pf).round();

    if n_eff_f.is_finite() && n_eff_f >= k_eff_f && n_eff_f < 1e15 {
        let k_u = (k_eff_f.round() as u64).max(1);
        let n_u = (n_eff_f as u64).max(k_u);

        if let Ok(mut ci) = clopper_pearson(k_u, n_u, confidence)
            && ci.lower <= pf
            && pf <= ci.upper
            && ci.upper > ci.lower
        {
            ci.point_estimate = pf;
            return Ok(ci);
        }
    }

    // Extreme tail fallback (e.g. > 7.5 sigma where n_eff > 1e15): exact log-normal CI.
    let z = -normal_inv_cdf(0.5 * (1.0 - confidence));
    let factor = (z * cov_clamped).exp();

    Ok(ConfidenceInterval {
        lower: (pf / factor).clamp(0.0, 1.0),
        upper: (pf * factor).clamp(0.0, 1.0),
        point_estimate: pf,
        confidence,
    })
}

fn compute_cpk(mean: f64, std: f64, lsl: f64, usl: Option<f64>) -> f64 {
    if !std.is_finite() || std <= 0.0 {
        return if mean > lsl { f64::INFINITY } else { 0.0 };
    }

    let cpl = (mean - lsl) / (3.0 * std);

    match usl {
        Some(u) => cpl.min((u - mean) / (3.0 * std)),
        None => cpl,
    }
}

fn mean_and_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }

    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, var.max(0.0).sqrt())
}

/// Fast minimax rational inverse standard-normal CDF (Acklam 2003, max
/// relative error `< 1.15e-9` on `(1e-12, 1 - 1e-12)`) for million-point
/// streaming QMC-to-Gaussian screening in nanoseconds per sample.
#[inline]
fn fast_normal_inv_cdf(p: f64) -> f64 {
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        num / den
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
        num / den
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -(num / den)
    }
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn extract_worst_from_ws(ws: &HighSigmaScreenWorkspace) -> Vec<FailureSample> {
    let d = ws.dim;
    let mut out = Vec::with_capacity(ws.worst_len);

    for i in 0..ws.worst_len {
        let u = ws.worst_coords[i * d..(i + 1) * d].to_vec();
        let radius_sigma = l2_norm(&u);
        out.push(FailureSample {
            u,
            limit_state: ws.worst_vals[i],
            radius_sigma,
            exact: false,
        });
    }

    out.sort_by(|a, b| a.limit_state.total_cmp(&b.limit_state));
    out
}

fn extract_worst_from_pool(
    pool_coords: &[f64],
    pool_means: &[f64],
    dim: usize,
    threshold: f64,
    keep: usize,
) -> Vec<FailureSample> {
    let mut failing: Vec<(usize, f64)> = pool_means
        .iter()
        .enumerate()
        .filter(|&(_, &m)| m <= threshold)
        .map(|(i, &m)| (i, m))
        .collect();
    failing.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut out = Vec::with_capacity(keep.min(failing.len()));

    for (idx, val) in failing {
        if out.len() >= keep {
            break;
        }

        let u = pool_coords[idx * dim..(idx + 1) * dim].to_vec();

        if out
            .iter()
            .any(|s: &FailureSample| l2_dist_sq(&s.u, &u) < 1e-6)
        {
            continue;
        }

        let radius_sigma = l2_norm(&u);
        out.push(FailureSample {
            u,
            limit_state: val,
            radius_sigma,
            exact: false,
        });
    }

    out
}
