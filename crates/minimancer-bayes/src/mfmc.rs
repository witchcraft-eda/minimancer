//! Unbiased Multi-Fidelity Monte Carlo (`MFMC`, Peherstorfer–Willcox–Gunzburger)
//! and Adaptive Multi-Level Monte Carlo (`MLMC`, Giles) control-variate
//! estimators with zero warm-loop heap allocations.
//!
//! Provides:
//! - [`MfmcEstimator`] & [`estimate_pilot_statistics`]: multi-level ($K \ge 2$)
//!   control-variate estimation with automatic Peherstorfer admissibility
//!   verification and level pruning, closed-form MSE-optimal nested sample
//!   allocation, strictly unbiased mean and variance estimators, and unbiased
//!   tail-probability (`3σ–6σ` yield) & quantile control-variate estimators
//!   (including importance-weighted extensions).
//! - [`MlmcEstimator`]: streaming telescoping multi-level Monte Carlo with
//!   per-level Welford mean/variance tracking (`alloc_count == 0`), automatic
//!   weak/strong/cost convergence-rate $(\alpha, \beta, \gamma)$ estimation,
//!   Giles optimal sample allocation, and adaptive level refinement until
//!   remaining discretization bias drops below $\varepsilon / \sqrt{2}$.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::{normal_cdf, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

const Z_95: f64 = 1.959_963_984_540_054;
const INV_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Streaming 1D Welford accumulator with exact Chan parallel merge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Welford1D {
    count: usize,
    mean: f64,
    m2: f64,
}

impl Welford1D {
    #[inline]
    fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    #[inline]
    fn variance(&self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }

        (self.m2 / ((self.count - 1) as f64)).max(0.0)
    }

    #[inline]
    fn combine(a: Self, b: Self) -> Self {
        if a.count == 0 {
            return b;
        }

        if b.count == 0 {
            return a;
        }

        let total = a.count + b.count;
        let na = a.count as f64;
        let nb = b.count as f64;
        let n_tot = total as f64;
        let delta = b.mean - a.mean;
        let mean = a.mean + delta * (nb / n_tot);
        let m2 = a.m2 + b.m2 + delta * delta * (na * nb / n_tot);

        Self {
            count: total,
            mean,
            m2,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.count = 0;
        self.mean = 0.0;
        self.m2 = 0.0;
    }
}

/// Streaming paired Welford accumulator for exact unbiased sample covariance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PairedWelford {
    count: usize,
    mean_x: f64,
    mean_y: f64,
    c_xy: f64,
}

impl PairedWelford {
    #[inline]
    fn push(&mut self, x: f64, y: f64) {
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        let dx = x - self.mean_x;
        let dy = y - self.mean_y;

        self.mean_x += dx * inv_n;
        self.mean_y += dy * inv_n;
        self.c_xy += dx * (y - self.mean_y);
    }

    #[inline]
    fn covariance(&self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }

        self.c_xy / ((self.count - 1) as f64)
    }
}

// ============================================================================
// Multi-Fidelity Monte Carlo (MFMC — Peherstorfer–Willcox–Gunzburger 2016)
// ============================================================================

/// Pilot statistics and Peherstorfer admissibility selection across $K \ge 2$
/// fidelity models (index `0` = exact high-fidelity oracle; indices `1..K` =
/// low-fidelity surrogates).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfmcPilotStats {
    /// Per-level unit evaluation costs $w_0, \dots, w_{K-1}$.
    pub costs: Vec<f64>,
    /// Pilot sample means $\hat{\mu}_k$ for all $K$ levels.
    pub means: Vec<f64>,
    /// Pilot unbiased sample variances $\hat{\sigma}_k^2$ for all $K$ levels.
    pub variances: Vec<f64>,
    /// Pilot Pearson correlations $\hat{\rho}_{0,k}$ with the high-fidelity
    /// oracle ($\hat{\rho}_{0,0} = 1$).
    pub correlations: Vec<f64>,
    /// Optimal mean control-variate weights $\alpha_k^* = \rho_{0,k} \sigma_0 / \sigma_k$.
    pub optimal_alphas: Vec<f64>,
    /// Optimal sample-variance control-variate weights $\beta_k^*$ for unbiased
    /// multi-fidelity variance estimation.
    pub optimal_var_betas: Vec<f64>,
    /// Admissible model indices selected by Peherstorfer model selection
    /// (always begins with `0`, ordered by strictly decreasing $|\rho|$ and
    /// strictly decreasing unit cost $w$).
    pub active_levels: Vec<usize>,
    /// Surrogate level indices pruned because they violated admissibility or
    /// failed to improve MSE at fixed budget.
    pub pruned_levels: Vec<usize>,
    /// Theoretical variance ratio $\gamma = \operatorname{Var}^*(\hat{\mu}_{\text{MF}}) / \operatorname{Var}(\hat{\mu}_{\text{MC}}) \in (0, 1]$
    /// at equal computational budget.
    pub theoretical_variance_ratio: f64,
    /// Theoretical MSE/variance reduction factor $1 / \gamma \ge 1.0$.
    pub theoretical_speedup: f64,
    /// Number of paired pilot draws used to estimate statistics.
    pub pilot_samples: usize,
}

/// Closed-form optimal nested sample allocation produced by
/// [`MfmcPilotStats::allocate_samples`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfmcAllocation {
    /// Original model indices of the active fidelity hierarchy (starts with `0`).
    pub active_levels: Vec<usize>,
    /// Unit evaluation costs of the active levels ($w_0 > w_1 > \dots > 0$).
    pub active_costs: Vec<f64>,
    /// Optimal integer nested sample counts $m_0 \le m_1 \le \dots \le m_{L-1}$.
    pub sample_counts: Vec<usize>,
    /// Mean control-variate weights aligned with `active_levels` (`alphas[0] = 1.0`).
    pub alphas: Vec<f64>,
    /// Sample-variance control-variate weights aligned with `active_levels`
    /// (`var_betas[0] = 1.0`).
    pub var_betas: Vec<f64>,
    /// Pilot means aligned with `active_levels`.
    pub pilot_means: Vec<f64>,
    /// Pilot variances aligned with `active_levels`.
    pub pilot_variances: Vec<f64>,
    /// Pilot correlations with level `0` aligned with `active_levels`.
    pub pilot_correlations: Vec<f64>,
    /// Target computational budget $B$.
    pub budget: f64,
    /// Exact computational cost $\sum_j w_j m_j \le B$ of this integer plan.
    pub actual_cost: f64,
    /// Theoretical variance of $\hat{\mu}_{\text{MF}}$ under this sample plan.
    pub theoretical_mean_variance: f64,
    /// Equivalent brute-force single-fidelity MC variance at budget `actual_cost`.
    pub equivalent_mc_variance: f64,
    /// Expected variance reduction ratio `equivalent_mc_variance / theoretical_mean_variance`.
    pub expected_variance_reduction: f64,
}

/// Strictly unbiased multi-fidelity mean and variance summary returned by
/// [`MfmcEstimator::estimate`] with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfmcEstimate {
    /// Strictly unbiased multi-fidelity mean $\hat{\mu}_{\text{MF}}$.
    pub mean: f64,
    /// Empirical variance of the mean estimator $\widehat{\operatorname{Var}}(\hat{\mu}_{\text{MF}})$.
    pub mean_variance_empirical: f64,
    /// Theoretical variance of the mean estimator from pilot correlations.
    pub mean_variance_theoretical: f64,
    /// Standard error $\sqrt{\widehat{\operatorname{Var}}(\hat{\mu}_{\text{MF}})}$.
    pub mean_std_error: f64,
    /// Lower 95% confidence interval bound on the mean.
    pub ci95_low: f64,
    /// Upper 95% confidence interval bound on the mean.
    pub ci95_high: f64,
    /// Strictly unbiased multi-fidelity variance estimate $\widehat{\operatorname{Var}}_{\text{MF}}(Y_0)$
    /// (unclamped so expectation over macro-replications is exact).
    pub variance: f64,
    /// Non-negative standard deviation estimate $\sqrt{\max(\text{variance}, 0)}$.
    pub std_dev: f64,
    /// Number of exact high-fidelity oracle evaluations recorded ($m_0$).
    pub high_fidelity_samples: usize,
    /// Total computational cost spent across all recorded samples.
    pub total_cost: f64,
    /// Empirical variance reduction ratio relative to single-fidelity MC at the
    /// same total cost.
    pub empirical_variance_reduction: f64,
}

/// Control-variate indicator family for tail-probability and quantile estimation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TailControlVariateKind {
    /// Hard calibrated indicator $\mathbf{1}[\hat{\mu}_0 + \alpha_k (Y_k - \hat{\mu}_k) > \tau]$.
    HardIndicator,
    /// Smooth conditional-probit indicator
    /// $\Phi((\hat{\mu}_0 + \alpha_k (Y_k - \hat{\mu}_k) - \tau) / b_k)$.
    /// Setting `bandwidth <= 0.0` automatically selects the pilot residual
    /// standard deviation $\hat{\sigma}_0 \sqrt{1 - \hat{\rho}_k^2}$.
    SmoothIndicator {
        /// Smoothing bandwidth $b_k$ (`<= 0.0` selects automatic residual std).
        bandwidth: f64,
    },
}

impl Default for TailControlVariateKind {
    fn default() -> Self {
        Self::SmoothIndicator { bandwidth: 0.0 }
    }
}

/// Unbiased multi-fidelity tail-probability $P(Y_0 > \tau)$ estimate and yield
/// telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfmcTailEstimate {
    /// Threshold $\tau$.
    pub threshold: f64,
    /// Strictly unbiased tail probability estimate $\hat{p}_{\text{MF}}(\tau)$
    /// (unclamped to preserve exact unbiasedness).
    pub probability: f64,
    /// Probability clamped to `[0.0, 1.0]` for downstream reporting.
    pub probability_clamped: f64,
    /// Estimated variance of $\hat{p}_{\text{MF}}(\tau)$.
    pub variance: f64,
    /// Standard error $\sqrt{\text{variance}}$.
    pub std_error: f64,
    /// Lower 95% confidence bound (clamped to `[0.0, 1.0]`).
    pub ci95_low: f64,
    /// Upper 95% confidence bound (clamped to `[0.0, 1.0]`).
    pub ci95_high: f64,
    /// Equivalent one-sided Gaussian yield sigma $\Phi^{-1}(1 - p_{\text{clamped}})$.
    pub equivalent_sigma: f64,
    /// Effective sample size of the high-fidelity base batch ($m_0$ for standard
    /// MC; Kish ESS for importance sampling).
    pub effective_sample_size: f64,
    /// Estimated variance reduction ratio relative to single-fidelity MC at
    /// equal budget.
    pub variance_reduction_vs_mc: f64,
}

/// Multi-fidelity quantile estimate $\hat{Q}_{\text{MF}}(q)$ obtained by
/// inverting the unbiased multi-fidelity survival/CDF control-variate estimator.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfmcQuantileEstimate {
    /// Requested quantile probability $q \in (0, 1)$.
    pub quantile_prob: f64,
    /// Estimated quantile $\hat{Q}_{\text{MF}}(q)$.
    pub quantile: f64,
    /// Multi-fidelity CDF value $\hat{F}_{\text{MF}}(\hat{Q})$ at the root.
    pub cdf_at_quantile: f64,
    /// Asymptotic standard error $\text{SE}(\hat{F}(\hat{Q})) / \hat{f}(\hat{Q})$.
    pub std_error: f64,
    /// Lower 95% confidence bound on the quantile.
    pub ci95_low: f64,
    /// Upper 95% confidence bound on the quantile.
    pub ci95_high: f64,
    /// Effective sample size of the high-fidelity base batch.
    pub effective_sample_size: f64,
}

/// Estimate pilot moments, correlations $\rho_{0,k}$, optimal control-variate
/// coefficients $(\alpha_k^*, \beta_k^*)$, and Peherstorfer-admissible active
/// fidelity levels from paired pilot draws across $K \ge 2$ models.
///
/// Level `0` must be the exact high-fidelity oracle; levels `1..K` are
/// lower-fidelity candidate surrogates. Surrogates that violate Peherstorfer's
/// cost-correlation admissibility inequality or fail to improve estimator MSE
/// are pruned cleanly into [`MfmcPilotStats::pruned_levels`].
///
/// # Errors
///
/// Rejects fewer than 2 levels, mismatched slice lengths, fewer than 3 pilot
/// samples, non-positive or non-finite costs, or non-finite sample values.
pub fn estimate_pilot_statistics(
    costs: &[f64],
    pilot_samples: &[&[f64]],
) -> Result<MfmcPilotStats> {
    let k_models = costs.len();

    if k_models < 2 {
        return Err(Error::InvalidParameter(
            "MFMC requires at least 2 fidelity levels",
        ));
    }

    if pilot_samples.len() != k_models {
        return Err(Error::DimensionMismatch {
            expected: k_models,
            actual: pilot_samples.len(),
        });
    }

    for &cost in costs {
        if !cost.is_finite() || cost <= 0.0 {
            return Err(Error::InvalidParameter(
                "all MFMC model costs must be finite and strictly positive",
            ));
        }
    }

    let n_pilot = pilot_samples[0].len();

    if n_pilot < 3 {
        return Err(Error::InvalidParameter(
            "MFMC pilot requires at least 3 paired samples",
        ));
    }

    for samples in pilot_samples {
        if samples.len() != n_pilot {
            return Err(Error::DimensionMismatch {
                expected: n_pilot,
                actual: samples.len(),
            });
        }

        for &val in *samples {
            if !val.is_finite() {
                return Err(Error::NonFinite);
            }
        }
    }

    let mut means = vec![0.0_f64; k_models];
    let mut variances = vec![0.0_f64; k_models];

    for lvl in 0..k_models {
        let mut wf = Welford1D::default();

        for &val in pilot_samples[lvl] {
            wf.push(val);
        }

        means[lvl] = wf.mean;
        variances[lvl] = wf.variance();
    }

    let mut correlations = vec![0.0_f64; k_models];
    let mut optimal_alphas = vec![0.0_f64; k_models];
    let mut optimal_var_betas = vec![0.0_f64; k_models];

    correlations[0] = 1.0;
    optimal_alphas[0] = 1.0;
    optimal_var_betas[0] = 1.0;

    let std0 = variances[0].sqrt();
    let y0 = pilot_samples[0];
    let mu0 = means[0];

    for lvl in 1..k_models {
        let yk = pilot_samples[lvl];
        let muk = means[lvl];
        let stdk = variances[lvl].sqrt();

        let mut cov_xy = PairedWelford::default();
        let mut cov_sq = PairedWelford::default();
        let mut var_sq_k = Welford1D::default();

        for i in 0..n_pilot {
            let d0 = y0[i] - mu0;
            let dk = yk[i] - muk;
            let sq0 = d0 * d0;
            let sqk = dk * dk;

            cov_xy.push(y0[i], yk[i]);
            cov_sq.push(sq0, sqk);
            var_sq_k.push(sqk);
        }

        if std0 > 1e-15 && stdk > 1e-15 {
            let cov = cov_xy.covariance();
            let rho = (cov / (std0 * stdk)).clamp(-1.0, 1.0);
            let alpha = rho * std0 / stdk;

            correlations[lvl] = rho;
            optimal_alphas[lvl] = alpha;

            let v_sq_k = var_sq_k.variance();

            optimal_var_betas[lvl] = if v_sq_k > 1e-24 {
                cov_sq.covariance() / v_sq_k
            } else {
                alpha * alpha
            };
        }
    }

    let (active_levels, theoretical_variance_ratio) =
        select_admissible_levels(costs, &correlations);

    let mut pruned_levels = Vec::new();

    for lvl in 1..k_models {
        if !active_levels.contains(&lvl) {
            pruned_levels.push(lvl);
        }
    }

    let theoretical_speedup = if theoretical_variance_ratio > 0.0 {
        1.0 / theoretical_variance_ratio
    } else {
        1.0
    };

    Ok(MfmcPilotStats {
        costs: costs.to_vec(),
        means,
        variances,
        correlations,
        optimal_alphas,
        optimal_var_betas,
        active_levels,
        pruned_levels,
        theoretical_variance_ratio,
        theoretical_speedup,
        pilot_samples: n_pilot,
    })
}

/// Verify Peherstorfer's admissibility condition and compute the theoretical
/// budget-normalized variance ratio $\gamma(S) \in (0, 1]$ for an ordered
/// candidate subset `subset` beginning with `0`.
fn check_admissible_and_gamma(
    costs: &[f64],
    correlations: &[f64],
    subset: &[usize],
) -> Option<f64> {
    let m = subset.len();

    if m == 0 || subset[0] != 0 {
        return None;
    }

    if m == 1 {
        return Some(1.0);
    }

    let w0 = costs[0];

    for j in 1..m {
        let prev = subset[j - 1];
        let curr = subset[j];
        let w_prev = costs[prev];
        let w_curr = costs[curr];

        if w_curr >= w_prev || w_curr <= 0.0 {
            return None;
        }

        let r2_prev = correlations[prev] * correlations[prev];
        let r2_curr = correlations[curr] * correlations[curr];
        let r2_next = if j + 1 < m {
            let next = subset[j + 1];
            correlations[next] * correlations[next]
        } else {
            0.0
        };

        let num = r2_prev - r2_curr;
        let den = r2_curr - r2_next;

        if num <= 1e-15 || den <= 1e-15 {
            return None;
        }

        // Peherstorfer et al. (2016) Theorem 3.4 admissibility condition:
        // w_{k-1} / w_k > (rho_{k-1}^2 - rho_k^2) / (rho_k^2 - rho_{k+1}^2).
        if (w_prev / w_curr) <= (num / den) * (1.0 + 1e-12) {
            return None;
        }
    }

    let mut sum_term = 0.0_f64;

    for j in 0..m {
        let curr = subset[j];
        let r2_curr = correlations[curr] * correlations[curr];
        let r2_next = if j + 1 < m {
            let next = subset[j + 1];
            correlations[next] * correlations[next]
        } else {
            0.0
        };
        let dr2 = (r2_curr - r2_next).max(0.0);

        sum_term += ((costs[curr] / w0) * dr2).sqrt();
    }

    let gamma = sum_term * sum_term;

    if gamma.is_finite() && gamma > 0.0 {
        Some(gamma)
    } else {
        None
    }
}

fn select_admissible_levels(costs: &[f64], correlations: &[f64]) -> (Vec<usize>, f64) {
    let w0 = costs[0];
    let mut candidates: Vec<usize> = (1..costs.len())
        .filter(|&k| costs[k] < w0 && correlations[k].abs() > 1e-9)
        .collect();

    // Order candidate surrogates by strictly descending |rho| (tie-broken by ascending cost).
    candidates.sort_unstable_by(|&a, &b| {
        correlations[b]
            .abs()
            .total_cmp(&correlations[a].abs())
            .then_with(|| costs[a].total_cmp(&costs[b]))
            .then_with(|| a.cmp(&b))
    });

    if candidates.is_empty() {
        return (vec![0], 1.0);
    }

    // Exact globally optimal subset search for up to 12 candidate surrogates (<= 4096 subsets).
    if candidates.len() <= 12 {
        let mut best_subset = vec![0_usize];
        let mut best_gamma = 1.0_f64;
        let mut scratch = Vec::with_capacity(candidates.len() + 1);
        let mask_limit = 1_usize << candidates.len();

        for mask in 1..mask_limit {
            scratch.clear();
            scratch.push(0);

            for (bit, &lvl) in candidates.iter().enumerate() {
                if (mask & (1_usize << bit)) != 0 {
                    scratch.push(lvl);
                }
            }

            if let Some(gamma) = check_admissible_and_gamma(costs, correlations, &scratch)
                && gamma + 1e-12 < best_gamma
            {
                best_gamma = gamma;
                best_subset.clear();
                best_subset.extend_from_slice(&scratch);
            }
        }

        return (best_subset, best_gamma);
    }

    // Greedy backward pruning fallback for very large K > 13.
    let mut active = Vec::with_capacity(candidates.len() + 1);
    active.push(0);

    for lvl in candidates {
        let last = active[active.len() - 1];

        if costs[lvl] < costs[last] && correlations[lvl].abs() < correlations[last].abs() - 1e-12 {
            active.push(lvl);
        }
    }

    while active.len() > 1 {
        if let Some(gamma) = check_admissible_and_gamma(costs, correlations, &active) {
            if gamma < 1.0 {
                return (active, gamma);
            }

            return (vec![0], 1.0);
        }

        // Remove the first level violating admissibility.
        let mut drop_pos = active.len() - 1;

        for j in 1..active.len() {
            let prev = active[j - 1];
            let curr = active[j];
            let r2_prev = correlations[prev] * correlations[prev];
            let r2_curr = correlations[curr] * correlations[curr];
            let r2_next = if j + 1 < active.len() {
                let next = active[j + 1];
                correlations[next] * correlations[next]
            } else {
                0.0
            };

            let num = r2_prev - r2_curr;
            let den = (r2_curr - r2_next).max(1e-30);

            if (costs[prev] / costs[curr]) <= num / den {
                drop_pos = j;
                break;
            }
        }

        active.remove(drop_pos);
    }

    (vec![0], 1.0)
}

impl MfmcPilotStats {
    /// Compute the Peherstorfer-optimal nested sample allocation specifically
    /// tuned for estimating a tail probability $P(Y_0 > \tau)$ (with optional
    /// importance-sampling likelihood ratios $W_i = p(x_i) / q(x_i)$), using
    /// pilot correlations of the weighted indicator / smooth-indicator control
    /// variates rather than raw continuous correlations.
    ///
    /// Returns `(tail_allocation, tail_alphas)` aligned with the selected
    /// active levels so [`MfmcEstimator::estimate_tail_probability`] and
    /// [`MfmcEstimator::estimate_tail_probability_is`] achieve maximal
    /// variance reduction on rare `3σ–6σ` events.
    ///
    /// # Errors
    ///
    /// Rejects invalid budgets, mismatched slice lengths, fewer than 3 pilot
    /// draws, negative weights, or non-finite values.
    pub fn allocate_tail_samples(
        &self,
        pilot_samples: &[&[f64]],
        importance_weights: Option<&[f64]>,
        threshold: f64,
        cv_kind: TailControlVariateKind,
        budget: f64,
    ) -> Result<(MfmcAllocation, Vec<f64>)> {
        let k_models = self.costs.len();

        if pilot_samples.len() != k_models {
            return Err(Error::DimensionMismatch {
                expected: k_models,
                actual: pilot_samples.len(),
            });
        }

        if !threshold.is_finite() {
            return Err(Error::NonFinite);
        }

        let n_pilot = pilot_samples[0].len();

        if n_pilot < 3 {
            return Err(Error::InvalidParameter(
                "tail pilot allocation requires at least 3 paired samples",
            ));
        }

        if let Some(weights) = importance_weights {
            if weights.len() < n_pilot {
                return Err(Error::DimensionMismatch {
                    expected: n_pilot,
                    actual: weights.len(),
                });
            }

            for &w in &weights[..n_pilot] {
                if !w.is_finite() || w < 0.0 {
                    return Err(Error::InvalidParameter(
                        "importance weights must be finite and non-negative",
                    ));
                }
            }
        }

        // Transform pilot draws into weighted indicator / smooth-indicator values.
        let mut transformed: Vec<Vec<f64>> =
            (0..k_models).map(|_| Vec::with_capacity(n_pilot)).collect();
        let mu0 = self.means[0];
        let var0 = self.variances[0];

        for i in 0..n_pilot {
            let y0 = pilot_samples[0][i];

            if !y0.is_finite() {
                return Err(Error::NonFinite);
            }

            let w = importance_weights.map_or(1.0, |ws| ws[i]);
            let z0 = if y0 > threshold { w } else { 0.0 };
            transformed[0].push(z0);

            for lvl in 1..k_models {
                if pilot_samples[lvl].len() != n_pilot {
                    return Err(Error::DimensionMismatch {
                        expected: n_pilot,
                        actual: pilot_samples[lvl].len(),
                    });
                }

                let yk = pilot_samples[lvl][i];

                if !yk.is_finite() {
                    return Err(Error::NonFinite);
                }

                let cal = mu0 + self.optimal_alphas[lvl] * (yk - self.means[lvl]);
                let hk = match cv_kind {
                    TailControlVariateKind::HardIndicator => {
                        if cal > threshold {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    TailControlVariateKind::SmoothIndicator { bandwidth } => {
                        let bw = if bandwidth > 0.0 {
                            bandwidth
                        } else {
                            let rho = self.correlations[lvl];
                            (var0 * (1.0 - rho * rho).max(1e-4)).sqrt().max(1e-9)
                        };
                        let z = (cal - threshold) / bw;

                        if z >= 8.5 {
                            1.0
                        } else if z <= -8.5 {
                            0.0
                        } else {
                            normal_cdf(z)
                        }
                    }
                };

                transformed[lvl].push(w * hk);
            }
        }

        let trans_refs: Vec<&[f64]> = transformed.iter().map(Vec::as_slice).collect();
        let tail_pilot = estimate_pilot_statistics(&self.costs, &trans_refs)?;
        let mut alloc = tail_pilot.allocate_samples(budget)?;
        let tail_alphas = alloc.alphas.clone();

        // Restore raw model calibration parameters onto `alloc` so downstream
        // `eval_tail_control_variate` uses the true (mu_k, var_k, rho_k, alpha_k).
        for (slot, &lvl) in alloc.active_levels.iter().enumerate() {
            alloc.alphas[slot] = self.optimal_alphas[lvl];
            alloc.var_betas[slot] = self.optimal_var_betas[lvl];
            alloc.pilot_means[slot] = self.means[lvl];
            alloc.pilot_variances[slot] = self.variances[lvl];
            alloc.pilot_correlations[slot] = self.correlations[lvl];
        }

        Ok((alloc, tail_alphas))
    }

    /// Compute the closed-form MSE-optimal nested sample allocation
    /// $m_0^* \le m_1^* \le \dots \le m_{L-1}^*$ for fixed computational
    /// budget `budget`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite budgets or budgets too small to accommodate at least
    /// `2` nested draws across the active fidelity hierarchy.
    pub fn allocate_samples(&self, budget: f64) -> Result<MfmcAllocation> {
        if !budget.is_finite() || budget <= 0.0 {
            return Err(Error::InvalidParameter(
                "MFMC budget must be finite and strictly positive",
            ));
        }

        let n_active = self.active_levels.len();
        let active_costs: Vec<f64> = self.active_levels.iter().map(|&i| self.costs[i]).collect();
        let min_cost_two = 2.0 * active_costs.iter().sum::<f64>();

        if budget < min_cost_two {
            return Err(Error::InvalidParameter(
                "MFMC budget is insufficient for at least 2 nested evaluations of active levels",
            ));
        }

        let alphas: Vec<f64> = self
            .active_levels
            .iter()
            .map(|&i| self.optimal_alphas[i])
            .collect();
        let var_betas: Vec<f64> = self
            .active_levels
            .iter()
            .map(|&i| self.optimal_var_betas[i])
            .collect();
        let pilot_means: Vec<f64> = self.active_levels.iter().map(|&i| self.means[i]).collect();
        let pilot_variances: Vec<f64> = self
            .active_levels
            .iter()
            .map(|&i| self.variances[i])
            .collect();
        let pilot_correlations: Vec<f64> = self
            .active_levels
            .iter()
            .map(|&i| self.correlations[i])
            .collect();

        let mut ratios = vec![1.0_f64; n_active];

        if n_active > 1 {
            let w0 = active_costs[0];
            let r1_sq = pilot_correlations[1] * pilot_correlations[1];
            let denom_base = (1.0 - r1_sq).max(1e-15);

            for j in 1..n_active {
                let r_curr_sq = pilot_correlations[j] * pilot_correlations[j];
                let r_next_sq = if j + 1 < n_active {
                    pilot_correlations[j + 1] * pilot_correlations[j + 1]
                } else {
                    0.0
                };
                let dr2 = (r_curr_sq - r_next_sq).max(1e-15);

                ratios[j] = ((w0 * dr2) / (active_costs[j] * denom_base))
                    .sqrt()
                    .max(1.0);
            }
        }

        let weighted_ratio_sum: f64 = active_costs
            .iter()
            .zip(ratios.iter())
            .map(|(&w, &r)| w * r)
            .sum();
        let m0_real = budget / weighted_ratio_sum;

        let mut sample_counts = vec![2_usize; n_active];

        for j in 0..n_active {
            let raw = (m0_real * ratios[j]).floor();
            let count = if raw < 2.0 { 2 } else { raw as usize };

            sample_counts[j] = if j == 0 {
                count
            } else {
                count.max(sample_counts[j - 1])
            };
        }

        // Guarantee actual cost <= budget even after integer rounding.
        let mut actual_cost: f64 = active_costs
            .iter()
            .zip(sample_counts.iter())
            .map(|(&w, &m)| w * (m as f64))
            .sum();

        while actual_cost > budget * (1.0 + 1e-12) {
            let mut reduced = false;

            for j in (0..n_active).rev() {
                let min_allowed = if j == 0 { 2 } else { sample_counts[j - 1] };

                if sample_counts[j] > min_allowed {
                    sample_counts[j] -= 1;
                    actual_cost -= active_costs[j];
                    reduced = true;
                    break;
                }
            }

            if !reduced {
                if sample_counts[0] > 2 {
                    sample_counts[0] -= 1;

                    for j in 1..n_active {
                        sample_counts[j] = sample_counts[j].min(sample_counts[j - 1]).max(2);
                    }

                    actual_cost = active_costs
                        .iter()
                        .zip(sample_counts.iter())
                        .map(|(&w, &m)| w * (m as f64))
                        .sum();
                } else {
                    break;
                }
            }
        }

        // Spend any leftover fractional budget on extra draws of the cheapest surrogate.
        let last = n_active - 1;
        let rem_budget = (budget - actual_cost).max(0.0);
        let extra = (rem_budget / active_costs[last]).floor() as usize;

        if extra > 0 {
            sample_counts[last] = sample_counts[last].saturating_add(extra);
            actual_cost += (extra as f64) * active_costs[last];
        }

        let var0 = pilot_variances[0];
        let mut sum_var_term = 0.0_f64;

        for j in 0..n_active {
            let r_curr_sq = pilot_correlations[j] * pilot_correlations[j];
            let r_next_sq = if j + 1 < n_active {
                pilot_correlations[j + 1] * pilot_correlations[j + 1]
            } else {
                0.0
            };

            sum_var_term += (r_curr_sq - r_next_sq).max(0.0) / (sample_counts[j] as f64);
        }

        let theoretical_mean_variance = var0 * sum_var_term;
        let eq_mc_samples = (actual_cost / active_costs[0]).max(1.0);
        let equivalent_mc_variance = var0 / eq_mc_samples;
        let expected_variance_reduction = if theoretical_mean_variance > 0.0 {
            equivalent_mc_variance / theoretical_mean_variance
        } else {
            1.0
        };

        Ok(MfmcAllocation {
            active_levels: self.active_levels.clone(),
            active_costs,
            sample_counts,
            alphas,
            var_betas,
            pilot_means,
            pilot_variances,
            pilot_correlations,
            budget,
            actual_cost,
            theoretical_mean_variance,
            equivalent_mc_variance,
            expected_variance_reduction,
        })
    }
}

/// Optimal Multi-Fidelity Monte Carlo estimator (Peherstorfer–Willcox–Gunzburger)
/// with streaming zero-allocation sample ingestion (`alloc_count == 0`),
/// strictly unbiased mean & sample-variance estimation, and unbiased
/// tail-probability (`3σ–6σ` yield) & quantile control-variate estimators.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfmcEstimator {
    allocation: MfmcAllocation,
    high_welford: Welford1D,
    prefix_prev: Vec<Welford1D>,
    tail: Vec<Welford1D>,
    block_z: Vec<Welford1D>,
    recorded_cost: f64,
}

impl MfmcEstimator {
    /// Construct a streaming [`MfmcEstimator`] from a pilot-derived
    /// [`MfmcAllocation`].
    ///
    /// # Errors
    ///
    /// Rejects empty allocations, non-monotonic sample counts, or invalid
    /// parameters.
    pub fn from_allocation(allocation: MfmcAllocation) -> Result<Self> {
        let n_active = allocation.active_levels.len();

        if n_active == 0 {
            return Err(Error::InvalidParameter(
                "MFMC allocation must contain at least 1 active level",
            ));
        }

        if allocation.active_costs.len() != n_active
            || allocation.sample_counts.len() != n_active
            || allocation.alphas.len() != n_active
            || allocation.var_betas.len() != n_active
            || allocation.pilot_means.len() != n_active
            || allocation.pilot_variances.len() != n_active
            || allocation.pilot_correlations.len() != n_active
        {
            return Err(Error::DimensionMismatch {
                expected: n_active,
                actual: allocation.sample_counts.len(),
            });
        }

        if allocation.sample_counts[0] < 2 {
            return Err(Error::InvalidParameter(
                "high-fidelity sample count m_0 must be >= 2",
            ));
        }

        for j in 1..n_active {
            if allocation.sample_counts[j] < allocation.sample_counts[j - 1] {
                return Err(Error::InvalidParameter(
                    "MFMC nested sample counts must satisfy m_0 <= m_1 <= ... <= m_{L-1}",
                ));
            }
        }

        for &alpha in &allocation.alphas {
            if !alpha.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        for &beta in &allocation.var_betas {
            if !beta.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        Ok(Self {
            allocation,
            high_welford: Welford1D::default(),
            prefix_prev: vec![Welford1D::default(); n_active],
            tail: vec![Welford1D::default(); n_active],
            block_z: vec![Welford1D::default(); n_active],
            recorded_cost: 0.0,
        })
    }

    /// Borrow the underlying [`MfmcAllocation`].
    #[inline]
    #[must_use]
    pub const fn allocation(&self) -> &MfmcAllocation {
        &self.allocation
    }

    /// Number of active fidelity levels $L \ge 1$.
    #[inline]
    #[must_use]
    pub fn num_active_levels(&self) -> usize {
        self.allocation.active_levels.len()
    }

    /// Reset all streaming accumulators while keeping pre-allocated buffers
    /// (zero heap allocations).
    pub fn reset(&mut self) {
        self.high_welford.reset();

        for wf in &mut self.prefix_prev {
            wf.reset();
        }

        for wf in &mut self.tail {
            wf.reset();
        }

        for wf in &mut self.block_z {
            wf.reset();
        }

        self.recorded_cost = 0.0;
    }

    /// Record a single sample `value` at `active_level` and nested draw index
    /// `sample_index` with **zero heap allocations**.
    ///
    /// Prefer [`Self::record_nested_sample`] when feeding paired evaluations so
    /// empirical high-to-low covariances are tracked directly.
    ///
    /// # Errors
    ///
    /// Rejects out-of-range level/sample indices or non-finite values.
    pub fn record_level_sample(
        &mut self,
        active_level: usize,
        sample_index: usize,
        value: f64,
    ) -> Result<()> {
        let n_active = self.allocation.active_levels.len();

        if active_level >= n_active {
            return Err(Error::InvalidParameter("active_level out of bounds"));
        }

        if sample_index >= self.allocation.sample_counts[active_level] {
            return Err(Error::InvalidParameter(
                "sample_index exceeds allocated count for level",
            ));
        }

        if !value.is_finite() {
            return Err(Error::NonFinite);
        }

        if active_level == 0 {
            self.high_welford.push(value);
        } else if sample_index < self.allocation.sample_counts[active_level - 1] {
            self.prefix_prev[active_level].push(value);
        } else {
            self.tail[active_level].push(value);
        }

        self.recorded_cost += self.allocation.active_costs[active_level];

        Ok(())
    }

    /// Record one nested draw at `sample_index` evaluated across active levels
    /// `start_active_level..num_active_levels` with **zero heap allocations**.
    ///
    /// Specifically:
    /// - For `sample_index < m_0`: pass `start_active_level = 0` and all `L`
    ///   paired model evaluations `values[0..L]`.
    /// - For `m_{r-1} <= sample_index < m_r`: pass `start_active_level = r` and
    ///   the remaining `L - r` cheaper model evaluations `values[0..L-r]`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths, invalid indices, or non-finite values.
    pub fn record_nested_sample(
        &mut self,
        sample_index: usize,
        start_active_level: usize,
        values: &[f64],
    ) -> Result<()> {
        let n_active = self.allocation.active_levels.len();

        if start_active_level >= n_active {
            return Err(Error::InvalidParameter("start_active_level out of bounds"));
        }

        let expected_len = n_active - start_active_level;

        if values.len() != expected_len {
            return Err(Error::DimensionMismatch {
                expected: expected_len,
                actual: values.len(),
            });
        }

        for &val in values {
            if !val.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        for (offset, &val) in values.iter().enumerate() {
            let lvl = start_active_level + offset;

            if sample_index >= self.allocation.sample_counts[lvl] {
                return Err(Error::InvalidParameter(
                    "sample_index exceeds allocated count for level",
                ));
            }

            if lvl == 0 {
                self.high_welford.push(val);
            } else if sample_index < self.allocation.sample_counts[lvl - 1] {
                self.prefix_prev[lvl].push(val);
            } else {
                self.tail[lvl].push(val);
            }

            self.recorded_cost += self.allocation.active_costs[lvl];
        }

        // Accumulate exact disjoint-block linear combination Z^{(s)}_i for
        // strictly non-negative, unbiased empirical variance of the MFMC mean.
        let s = start_active_level;
        let m_s = self.allocation.sample_counts[s] as f64;
        let lead_coeff = if s == 0 {
            1.0 / m_s
        } else {
            self.allocation.alphas[s] / m_s
        };
        let mut z_val = lead_coeff * values[0];

        for lvl in (s + 1)..n_active {
            let m_prev = self.allocation.sample_counts[lvl - 1] as f64;
            let m_curr = self.allocation.sample_counts[lvl] as f64;
            let coeff = self.allocation.alphas[lvl] * ((1.0 / m_curr) - (1.0 / m_prev));

            z_val += coeff * values[lvl - s];
        }

        self.block_z[s].push(z_val);

        Ok(())
    }

    /// Compute the strictly unbiased multi-fidelity mean, variance, standard
    /// error, and 95% confidence interval with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects estimates requested before at least `2` high-fidelity samples
    /// (and at least `2` prefix samples on each active surrogate with tail
    /// draws) have been recorded.
    pub fn estimate(&self) -> Result<MfmcEstimate> {
        let m0 = self.high_welford.count;

        if m0 < 2 {
            return Err(Error::InvalidParameter(
                "at least 2 high-fidelity samples are required to compute MFMC estimate",
            ));
        }

        let n_active = self.allocation.active_levels.len();
        let var0 = self.high_welford.variance();

        let mut mean = self.high_welford.mean;
        let mut unbiased_var = var0;

        for lvl in 1..n_active {
            let prev = self.prefix_prev[lvl];
            let tail = self.tail[lvl];
            let full = Welford1D::combine(prev, tail);

            if prev.count < 2 || full.count <= prev.count {
                continue;
            }

            let alpha = self.allocation.alphas[lvl];
            let beta = self.allocation.var_betas[lvl];

            mean += alpha * (full.mean - prev.mean);
            unbiased_var += beta * (full.variance() - prev.variance());
        }

        // Exact disjoint-block empirical variance when nested draws populate the
        // allocated blocks; otherwise scale theoretical variance by empirical var0.
        let mut blocks_complete = true;

        for s in 0..n_active {
            let expected_block = if s == 0 {
                self.allocation.sample_counts[0]
            } else {
                self.allocation.sample_counts[s] - self.allocation.sample_counts[s - 1]
            };

            if expected_block >= 2 && self.block_z[s].count != expected_block {
                blocks_complete = false;
                break;
            }
        }

        let emp_mean_var = if blocks_complete {
            let mut sum_var = 0.0_f64;

            for block in self.block_z.iter().take(n_active) {
                let ns = block.count;

                if ns >= 2 {
                    sum_var += (ns as f64) * block.variance();
                }
            }

            sum_var
        } else if self.allocation.pilot_variances[0] > 1e-30 {
            self.allocation.theoretical_mean_variance * (var0 / self.allocation.pilot_variances[0])
        } else {
            var0 / (m0 as f64)
        };

        let var_floor = (1e-18 * var0 / (m0 as f64)).max(1e-30);
        let mean_variance_empirical = emp_mean_var.max(var_floor);
        let mean_std_error = mean_variance_empirical.sqrt();
        let half_ci = Z_95 * mean_std_error;

        let total_cost = self.recorded_cost;
        let w0 = self.allocation.active_costs[0];
        let eq_mc_var = if total_cost > 0.0 {
            var0 * (w0 / total_cost)
        } else {
            var0 / (m0 as f64)
        };
        let empirical_variance_reduction = if mean_variance_empirical > 0.0 {
            eq_mc_var / mean_variance_empirical
        } else {
            1.0
        };

        Ok(MfmcEstimate {
            mean,
            mean_variance_empirical,
            mean_variance_theoretical: self.allocation.theoretical_mean_variance,
            mean_std_error,
            ci95_low: mean - half_ci,
            ci95_high: mean + half_ci,
            variance: unbiased_var,
            std_dev: unbiased_var.max(0.0).sqrt(),
            high_fidelity_samples: m0,
            total_cost,
            empirical_variance_reduction,
        })
    }

    /// Estimate optimal control-variate weights for tail probability
    /// $P(Y_0 > \tau)$ on an independent paired pilot batch (`pilot_samples[k]`
    /// aligned with `self.allocation().active_levels[k]`).
    ///
    /// Using these pilot-estimated weights in [`Self::estimate_tail_probability`]
    /// preserves **strict unbiasedness** on the production batch.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths, fewer than 3 pilot draws, or
    /// non-finite values.
    pub fn estimate_pilot_tail_alphas(
        &self,
        pilot_samples: &[&[f64]],
        threshold: f64,
        cv_kind: TailControlVariateKind,
    ) -> Result<Vec<f64>> {
        let n_active = self.allocation.active_levels.len();

        if pilot_samples.len() != n_active {
            return Err(Error::DimensionMismatch {
                expected: n_active,
                actual: pilot_samples.len(),
            });
        }

        if !threshold.is_finite() {
            return Err(Error::NonFinite);
        }

        let n_pilot = pilot_samples[0].len();

        if n_pilot < 3 {
            return Err(Error::InvalidParameter(
                "pilot tail alpha estimation requires at least 3 samples",
            ));
        }

        let mut tail_alphas = vec![1.0_f64; n_active];

        for lvl in 1..n_active {
            if pilot_samples[lvl].len() != n_pilot {
                return Err(Error::DimensionMismatch {
                    expected: n_pilot,
                    actual: pilot_samples[lvl].len(),
                });
            }

            let mut cov = PairedWelford::default();
            let mut var_h = Welford1D::default();

            for i in 0..n_pilot {
                let y0 = pilot_samples[0][i];
                let yk = pilot_samples[lvl][i];

                if !y0.is_finite() || !yk.is_finite() {
                    return Err(Error::NonFinite);
                }

                let ind0 = if y0 > threshold { 1.0 } else { 0.0 };
                let hk = self.eval_tail_control_variate(lvl, yk, threshold, cv_kind);

                cov.push(ind0, hk);
                var_h.push(hk);
            }

            let vh = var_h.variance();

            tail_alphas[lvl] = if vh > 1e-18 {
                (cov.covariance() / vh).clamp(-4.0, 4.0)
            } else {
                1.0
            };
        }

        Ok(tail_alphas)
    }

    /// Compute the strictly unbiased multi-fidelity tail probability
    /// $P(Y_0 > \tau)$ over nested sample arrays `nested_samples` (where
    /// `nested_samples[lvl]` has length `m_lvl` aligned with
    /// `self.allocation().active_levels`).
    ///
    /// When `tail_alphas` is `None`, uses weight `1.0` for every surrogate
    /// level (which is both strictly unbiased and theoretically optimal for the
    /// conditional-probit [`TailControlVariateKind::SmoothIndicator`]).
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths, non-monotonic lengths, or non-finite
    /// values.
    pub fn estimate_tail_probability(
        &self,
        nested_samples: &[&[f64]],
        threshold: f64,
        cv_kind: TailControlVariateKind,
        tail_alphas: Option<&[f64]>,
    ) -> Result<MfmcTailEstimate> {
        self.estimate_tail_probability_core(nested_samples, None, threshold, cv_kind, tail_alphas)
    }

    /// Compute the strictly unbiased **importance-weighted** multi-fidelity
    /// tail probability $P(Y_0 > \tau)$ for rare `3σ–6σ` events using
    /// likelihood-ratio weights $W_i = p(x_i) / q(x_i)$ (`importance_weights.len()
    /// >= nested_samples[L - 1].len()`).
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths, negative or non-finite importance
    /// weights, or non-finite sample values.
    pub fn estimate_tail_probability_is(
        &self,
        nested_samples: &[&[f64]],
        importance_weights: &[f64],
        threshold: f64,
        cv_kind: TailControlVariateKind,
        tail_alphas: Option<&[f64]>,
    ) -> Result<MfmcTailEstimate> {
        self.estimate_tail_probability_core(
            nested_samples,
            Some(importance_weights),
            threshold,
            cv_kind,
            tail_alphas,
        )
    }

    /// Estimate the multi-fidelity $q$-quantile $\hat{Q}_{\text{MF}}(q)$
    /// (`0.0 < quantile_prob < 1.0`) by inverting the unbiased multi-fidelity
    /// tail-probability estimator $\hat{p}_{\text{MF}}(\tau) = 1 - q$.
    ///
    /// # Errors
    ///
    /// Rejects `quantile_prob` outside `(0, 1)`, mismatched slice lengths, or
    /// non-finite sample values.
    pub fn estimate_quantile(
        &self,
        nested_samples: &[&[f64]],
        quantile_prob: f64,
        cv_kind: TailControlVariateKind,
    ) -> Result<MfmcQuantileEstimate> {
        self.estimate_quantile_core(nested_samples, None, quantile_prob, cv_kind)
    }

    /// Estimate the importance-weighted multi-fidelity $q$-quantile
    /// $\hat{Q}_{\text{MF-IS}}(q)$ (supporting `3σ–6σ` extreme tail quantiles).
    ///
    /// # Errors
    ///
    /// Rejects `quantile_prob` outside `(0, 1)`, mismatched slice lengths,
    /// negative weights, or non-finite values.
    pub fn estimate_quantile_is(
        &self,
        nested_samples: &[&[f64]],
        importance_weights: &[f64],
        quantile_prob: f64,
        cv_kind: TailControlVariateKind,
    ) -> Result<MfmcQuantileEstimate> {
        self.estimate_quantile_core(
            nested_samples,
            Some(importance_weights),
            quantile_prob,
            cv_kind,
        )
    }

    #[inline]
    fn level_tail_cv_params(
        &self,
        lvl: usize,
        cv_kind: TailControlVariateKind,
    ) -> (f64, f64, Option<f64>) {
        let mu0 = self.allocation.pilot_means[0];
        let muk = self.allocation.pilot_means[lvl];
        let alpha = self.allocation.alphas[lvl];
        let shift = mu0 - alpha * muk;

        let inv_bw = match cv_kind {
            TailControlVariateKind::HardIndicator => None,
            TailControlVariateKind::SmoothIndicator { bandwidth } => {
                let bw = if bandwidth > 0.0 {
                    bandwidth
                } else {
                    let var0 = self.allocation.pilot_variances[0];
                    let rho = self.allocation.pilot_correlations[lvl];
                    let resid_var = var0 * (1.0 - rho * rho).max(1e-4);

                    resid_var.sqrt().max(1e-9)
                };

                Some(1.0 / bw)
            }
        };

        (alpha, shift, inv_bw)
    }

    #[inline]
    fn eval_tail_cv_precomputed(
        alpha: f64,
        shift: f64,
        inv_bw: Option<f64>,
        yk: f64,
        threshold: f64,
    ) -> f64 {
        let diff = shift + alpha * yk - threshold;

        match inv_bw {
            None => {
                if diff > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Some(ibw) => {
                let z = diff * ibw;

                if z >= 8.5 {
                    1.0
                } else if z <= -8.5 {
                    0.0
                } else {
                    normal_cdf(z)
                }
            }
        }
    }

    #[inline]
    fn eval_tail_control_variate(
        &self,
        lvl: usize,
        yk: f64,
        threshold: f64,
        cv_kind: TailControlVariateKind,
    ) -> f64 {
        let (alpha, shift, inv_bw) = self.level_tail_cv_params(lvl, cv_kind);

        Self::eval_tail_cv_precomputed(alpha, shift, inv_bw, yk, threshold)
    }

    fn eval_tail_prob_scalar(
        &self,
        nested_samples: &[&[f64]],
        importance_weights: Option<&[f64]>,
        threshold: f64,
        cv_kind: TailControlVariateKind,
        tail_alphas: Option<&[f64]>,
    ) -> f64 {
        let n_active = self.allocation.active_levels.len();
        let m0 = nested_samples[0].len();
        let mut sum0 = 0.0_f64;

        for i in 0..m0 {
            if nested_samples[0][i] > threshold {
                sum0 += importance_weights.map_or(1.0, |ws| ws[i]);
            }
        }

        let mut prob = sum0 / (m0 as f64);

        for lvl in 1..n_active {
            let m_prev = nested_samples[lvl - 1].len();
            let m_curr = nested_samples[lvl].len();

            if m_curr <= m_prev {
                continue;
            }

            let alpha_k = tail_alphas.map_or(1.0, |a| a[lvl]);
            let (cal_alpha, cal_shift, inv_bw) = self.level_tail_cv_params(lvl, cv_kind);
            let slice = nested_samples[lvl];
            let mut sum_prev = 0.0_f64;
            let mut sum_tail = 0.0_f64;

            if let Some(ws) = importance_weights {
                for i in 0..m_prev {
                    sum_prev += ws[i]
                        * Self::eval_tail_cv_precomputed(
                            cal_alpha, cal_shift, inv_bw, slice[i], threshold,
                        );
                }

                for i in m_prev..m_curr {
                    sum_tail += ws[i]
                        * Self::eval_tail_cv_precomputed(
                            cal_alpha, cal_shift, inv_bw, slice[i], threshold,
                        );
                }
            } else {
                for &yk in &slice[..m_prev] {
                    sum_prev +=
                        Self::eval_tail_cv_precomputed(cal_alpha, cal_shift, inv_bw, yk, threshold);
                }

                for &yk in &slice[m_prev..m_curr] {
                    sum_tail +=
                        Self::eval_tail_cv_precomputed(cal_alpha, cal_shift, inv_bw, yk, threshold);
                }
            }

            let mean_prev = sum_prev / (m_prev as f64);
            let mean_full = (sum_prev + sum_tail) / (m_curr as f64);

            prob += alpha_k * (mean_full - mean_prev);
        }

        prob
    }

    fn validate_nested_slices(
        &self,
        nested_samples: &[&[f64]],
        importance_weights: Option<&[f64]>,
    ) -> Result<()> {
        let n_active = self.allocation.active_levels.len();

        if nested_samples.len() != n_active {
            return Err(Error::DimensionMismatch {
                expected: n_active,
                actual: nested_samples.len(),
            });
        }

        if nested_samples[0].len() < 2 {
            return Err(Error::InvalidParameter(
                "nested_samples[0] must contain at least 2 high-fidelity draws",
            ));
        }

        for lvl in 1..n_active {
            if nested_samples[lvl].len() < nested_samples[lvl - 1].len() {
                return Err(Error::InvalidParameter(
                    "nested_samples lengths must be monotonically non-decreasing",
                ));
            }
        }

        let max_len = nested_samples[n_active - 1].len();

        if let Some(weights) = importance_weights {
            if weights.len() < max_len {
                return Err(Error::DimensionMismatch {
                    expected: max_len,
                    actual: weights.len(),
                });
            }

            for &w in &weights[..max_len] {
                if !w.is_finite() || w < 0.0 {
                    return Err(Error::InvalidParameter(
                        "importance weights must be finite and non-negative",
                    ));
                }
            }
        }

        for slice in nested_samples {
            for &val in *slice {
                if !val.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }

        Ok(())
    }

    fn estimate_tail_probability_core(
        &self,
        nested_samples: &[&[f64]],
        importance_weights: Option<&[f64]>,
        threshold: f64,
        cv_kind: TailControlVariateKind,
        tail_alphas: Option<&[f64]>,
    ) -> Result<MfmcTailEstimate> {
        if !threshold.is_finite() {
            return Err(Error::NonFinite);
        }

        self.validate_nested_slices(nested_samples, importance_weights)?;

        let n_active = self.allocation.active_levels.len();

        if let Some(alphas) = tail_alphas {
            if alphas.len() != n_active {
                return Err(Error::DimensionMismatch {
                    expected: n_active,
                    actual: alphas.len(),
                });
            }

            for &a in alphas {
                if !a.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }

        let m0 = nested_samples[0].len();
        let mut wf0 = Welford1D::default();
        let mut sum_w = 0.0_f64;
        let mut sum_w2 = 0.0_f64;

        for i in 0..m0 {
            let w = importance_weights.map_or(1.0, |ws| ws[i]);
            let ind = if nested_samples[0][i] > threshold {
                1.0
            } else {
                0.0
            };

            wf0.push(w * ind);
            sum_w += w;
            sum_w2 += w * w;
        }

        let ess = if sum_w2 > 0.0 {
            (sum_w * sum_w) / sum_w2
        } else {
            m0 as f64
        };

        let var0 = wf0.variance();
        let mut prob = wf0.mean;
        let mut total_cost = (m0 as f64) * self.allocation.active_costs[0];
        let mut cv_params: Vec<(f64, f64, Option<f64>)> = Vec::with_capacity(n_active);
        cv_params.push((1.0, 0.0, None));

        for lvl in 1..n_active {
            cv_params.push(self.level_tail_cv_params(lvl, cv_kind));
        }

        for lvl in 1..n_active {
            let m_prev = nested_samples[lvl - 1].len();
            let m_curr = nested_samples[lvl].len();
            total_cost += (m_curr as f64) * self.allocation.active_costs[lvl];

            if m_curr <= m_prev {
                continue;
            }

            let alpha_k = tail_alphas.map_or(1.0, |a| a[lvl]);
            let (cal_alpha, cal_shift, inv_bw) = cv_params[lvl];
            let mut sum_prev = 0.0_f64;
            let mut sum_tail = 0.0_f64;

            for i in 0..m_prev {
                let w = importance_weights.map_or(1.0, |ws| ws[i]);
                sum_prev += w * Self::eval_tail_cv_precomputed(
                    cal_alpha,
                    cal_shift,
                    inv_bw,
                    nested_samples[lvl][i],
                    threshold,
                );
            }

            for i in m_prev..m_curr {
                let w = importance_weights.map_or(1.0, |ws| ws[i]);
                sum_tail += w * Self::eval_tail_cv_precomputed(
                    cal_alpha,
                    cal_shift,
                    inv_bw,
                    nested_samples[lvl][i],
                    threshold,
                );
            }

            let mean_prev = sum_prev / (m_prev as f64);
            let mean_full = (sum_prev + sum_tail) / (m_curr as f64);

            prob += alpha_k * (mean_full - mean_prev);
        }

        // Exact disjoint-block unbiased empirical variance of the tail estimator
        // (guaranteed non-negative with zero catastrophic cancellation).
        let mut est_var = 0.0_f64;

        for s in 0..n_active {
            let start = if s == 0 {
                0
            } else {
                nested_samples[s - 1].len()
            };
            let end = nested_samples[s].len();

            if end <= start + 1 {
                continue;
            }

            let m_s = nested_samples[s].len() as f64;
            let lead_coeff = if s == 0 {
                1.0 / m_s
            } else {
                tail_alphas.map_or(1.0, |a| a[s]) / m_s
            };
            let (s_alpha, s_shift, s_inv_bw) = cv_params[s];
            let mut block_wf = Welford1D::default();

            for i in start..end {
                let w = importance_weights.map_or(1.0, |ws| ws[i]);
                let lead_val = if s == 0 {
                    if nested_samples[0][i] > threshold {
                        w
                    } else {
                        0.0
                    }
                } else {
                    w * Self::eval_tail_cv_precomputed(
                        s_alpha,
                        s_shift,
                        s_inv_bw,
                        nested_samples[s][i],
                        threshold,
                    )
                };

                let mut z_val = lead_coeff * lead_val;

                for lvl in (s + 1)..n_active {
                    let m_prev = nested_samples[lvl - 1].len() as f64;
                    let m_curr = nested_samples[lvl].len() as f64;

                    if m_curr <= m_prev {
                        continue;
                    }

                    let alpha_k = tail_alphas.map_or(1.0, |a| a[lvl]);
                    let coeff = alpha_k * ((1.0 / m_curr) - (1.0 / m_prev));
                    let (k_alpha, k_shift, k_inv_bw) = cv_params[lvl];
                    let hk = w * Self::eval_tail_cv_precomputed(
                        k_alpha,
                        k_shift,
                        k_inv_bw,
                        nested_samples[lvl][i],
                        threshold,
                    );

                    z_val += coeff * hk;
                }

                block_wf.push(z_val);
            }

            est_var += ((end - start) as f64) * block_wf.variance();
        }

        let var_floor = (1e-18 * var0 / (m0 as f64)).max(1e-30);
        let variance = est_var.max(var_floor);
        let std_error = variance.sqrt();
        let prob_clamped = prob.clamp(0.0, 1.0);
        let ci95_low = (prob - Z_95 * std_error).clamp(0.0, 1.0);
        let ci95_high = (prob + Z_95 * std_error).clamp(0.0, 1.0);

        let equivalent_sigma = if prob_clamped <= 1e-15 {
            8.0
        } else if prob_clamped >= 1.0 - 1e-15 {
            -8.0
        } else {
            normal_inv_cdf((1.0 - prob_clamped).clamp(1e-15, 1.0 - 1e-15))
        };

        let w0 = self.allocation.active_costs[0];
        let eq_mc_var = if total_cost > 0.0 {
            var0 * (w0 / total_cost)
        } else {
            var0 / (m0 as f64)
        };
        let variance_reduction_vs_mc = if variance > 0.0 {
            eq_mc_var / variance
        } else {
            1.0
        };

        Ok(MfmcTailEstimate {
            threshold,
            probability: prob,
            probability_clamped: prob_clamped,
            variance,
            std_error,
            ci95_low,
            ci95_high,
            equivalent_sigma,
            effective_sample_size: ess,
            variance_reduction_vs_mc,
        })
    }

    fn estimate_quantile_core(
        &self,
        nested_samples: &[&[f64]],
        importance_weights: Option<&[f64]>,
        quantile_prob: f64,
        cv_kind: TailControlVariateKind,
    ) -> Result<MfmcQuantileEstimate> {
        if !quantile_prob.is_finite() || quantile_prob <= 0.0 || quantile_prob >= 1.0 {
            return Err(Error::InvalidParameter(
                "quantile_prob must lie strictly inside (0.0, 1.0)",
            ));
        }

        self.validate_nested_slices(nested_samples, importance_weights)?;

        let n_active = self.allocation.active_levels.len();
        let target_tail = 1.0 - quantile_prob;

        // Establish initial bracket from observed high-fidelity and calibrated surrogate range.
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;

        for &y0 in nested_samples[0] {
            lo = lo.min(y0);
            hi = hi.max(y0);
        }

        let finest_surr = n_active - 1;
        let mu0 = self.allocation.pilot_means[0];
        let mu_s = self.allocation.pilot_means[finest_surr];
        let alpha_s = self.allocation.alphas[finest_surr];

        for &ys in nested_samples[finest_surr] {
            let cal = mu0 + alpha_s * (ys - mu_s);
            lo = lo.min(cal);
            hi = hi.max(cal);
        }

        let span = (hi - lo).max(self.allocation.pilot_variances[0].sqrt().max(1e-3));
        lo -= 0.5 * span;
        hi += 0.5 * span;

        let eval_tail = |tau: f64| -> f64 {
            self.eval_tail_prob_scalar(nested_samples, importance_weights, tau, cv_kind, None)
        };

        for _ in 0..24 {
            if eval_tail(lo) > target_tail {
                break;
            }

            lo -= span;
        }

        for _ in 0..24 {
            if eval_tail(hi) < target_tail {
                break;
            }

            hi += span;
        }

        let mut mid = 0.5 * (lo + hi);

        for _ in 0..36 {
            mid = 0.5 * (lo + hi);

            if (hi - lo) <= 1e-8 * (1.0 + mid.abs()) {
                break;
            }

            let p_mid = eval_tail(mid);

            if p_mid > target_tail {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let tail_at_root = self.estimate_tail_probability_core(
            nested_samples,
            importance_weights,
            mid,
            cv_kind,
            None,
        )?;

        // Estimate local density f_0(mid) via Gaussian KDE on calibrated abundant samples
        // (weighted by importance_weights when IS is active).
        let surr_slice = nested_samples[finest_surr];
        let n_surr = surr_slice.len();
        let sigma_ref = self.allocation.pilot_variances[0]
            .sqrt()
            .max(span * 0.1)
            .max(1e-6);
        let kde_bw = (1.06 * sigma_ref * (n_surr as f64).powf(-0.2)).max(1e-6);
        let inv_bw = 1.0 / kde_bw;

        let mut density_num = 0.0_f64;
        let mut weight_den = 0.0_f64;

        for (i, &ys) in surr_slice.iter().enumerate() {
            let cal = mu0 + alpha_s * (ys - mu_s);
            let z = (mid - cal) * inv_bw;
            let k_val = INV_SQRT_2PI * (-0.5 * z * z).exp() * inv_bw;
            let w = importance_weights.map_or(1.0, |ws| ws[i]);

            density_num += w * k_val;
            weight_den += 1.0;
        }

        let density = (density_num / weight_den.max(1.0)).max(1e-12);
        let std_error = tail_at_root.std_error / density;
        let half_ci = Z_95 * std_error;

        Ok(MfmcQuantileEstimate {
            quantile_prob,
            quantile: mid,
            cdf_at_quantile: 1.0 - tail_at_root.probability,
            std_error,
            ci95_low: mid - half_ci,
            ci95_high: mid + half_ci,
            effective_sample_size: tail_at_root.effective_sample_size,
        })
    }
}

// ============================================================================
// Adaptive Multi-Level Monte Carlo (MLMC — Giles 2008 / 2015)
// ============================================================================

/// Configuration for [`MlmcEstimator`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MlmcOptions {
    /// Geometric mesh/step refinement factor $M \ge 2.0$ between adjacent
    /// levels (default `2.0`).
    pub refinement_factor: f64,
    /// Initial number of active levels `0..min_levels` (must be `>= 2`;
    /// default `3`).
    pub min_levels: usize,
    /// Maximum pre-allocated level capacity (must be `>= min_levels`;
    /// default `12`).
    pub max_levels: usize,
    /// Initial pilot samples drawn per level before optimal allocation
    /// (must be `>= 4`; default `50`).
    pub initial_samples: usize,
    /// Fallback weak convergence rate $\alpha$ before $\ge 3$ levels are
    /// populated (default `1.0`).
    pub default_alpha: f64,
    /// Fallback strong variance decay rate $\beta$ (default `2.0`).
    pub default_beta: f64,
    /// Fallback cost growth rate $\gamma$ (default `1.0`).
    pub default_gamma: f64,
    /// Safety lower bound on estimated $\alpha$ for remaining-bias tests
    /// (default `0.5`).
    pub min_alpha: f64,
    /// When `true` (default), uses Giles' conservative two-level bias bound
    /// $\max(|\hat{Y}_L|, |\hat{Y}_{L-1}| / M^\alpha) / (M^\alpha - 1)$;
    /// when `false`, uses $|\hat{Y}_L| / (M^\alpha - 1)$.
    pub conservative_bias_check: bool,
    /// Optional total computational cost cap (`None` for uncapped).
    pub max_total_cost: Option<f64>,
}

impl Default for MlmcOptions {
    fn default() -> Self {
        Self {
            refinement_factor: 2.0,
            min_levels: 3,
            max_levels: 12,
            initial_samples: 50,
            default_alpha: 1.0,
            default_beta: 2.0,
            default_gamma: 1.0,
            min_alpha: 0.5,
            conservative_bias_check: true,
            max_total_cost: None,
        }
    }
}

impl MlmcOptions {
    fn validate(&self) -> Result<()> {
        if !self.refinement_factor.is_finite() || self.refinement_factor < 2.0 {
            return Err(Error::InvalidParameter(
                "MLMC refinement_factor M must be finite and >= 2.0",
            ));
        }

        if self.min_levels < 2 {
            return Err(Error::InvalidParameter("MLMC min_levels must be >= 2"));
        }

        if self.max_levels < self.min_levels {
            return Err(Error::InvalidParameter(
                "MLMC max_levels must be >= min_levels",
            ));
        }

        if self.initial_samples < 4 {
            return Err(Error::InvalidParameter("MLMC initial_samples must be >= 4"));
        }

        if !self.default_alpha.is_finite() || self.default_alpha <= 0.0 {
            return Err(Error::InvalidParameter("default_alpha must be > 0.0"));
        }

        if !self.default_beta.is_finite() || self.default_beta <= 0.0 {
            return Err(Error::InvalidParameter("default_beta must be > 0.0"));
        }

        if !self.default_gamma.is_finite() || self.default_gamma <= 0.0 {
            return Err(Error::InvalidParameter("default_gamma must be > 0.0"));
        }

        if !self.min_alpha.is_finite() || self.min_alpha <= 0.0 {
            return Err(Error::InvalidParameter("min_alpha must be > 0.0"));
        }

        if let Some(cap) = self.max_total_cost
            && (!cap.is_finite() || cap <= 0.0)
        {
            return Err(Error::InvalidParameter(
                "max_total_cost must be finite and > 0.0 when specified",
            ));
        }

        Ok(())
    }
}

/// Per-level streaming statistics maintained by [`MlmcEstimator`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MlmcLevelStats {
    /// Zero-based discretization level index $\ell$.
    pub level: usize,
    /// Number of paired samples $N_\ell$ recorded at this level.
    pub samples: usize,
    /// Empirical mean $\hat{Y}_\ell = \overline{P_\ell - P_{\ell-1}}$ (or $\overline{P_0}$ for $\ell = 0$).
    pub diff_mean: f64,
    /// Empirical unbiased variance $V_\ell = \widehat{\operatorname{Var}}(P_\ell - P_{\ell-1})$.
    pub diff_variance: f64,
    /// Empirical mean $\overline{P_\ell}$ of the fine-level quantity.
    pub fine_mean: f64,
    /// Empirical unbiased variance of $P_\ell$.
    pub fine_variance: f64,
    /// Average computational cost per paired draw $C_\ell$.
    pub unit_cost: f64,
    /// Cumulative computational cost $N_\ell C_\ell$ at this level.
    pub total_cost: f64,
}

/// Zero-allocation scalar summary of [`MlmcEstimator`] state.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MlmcSummary {
    /// Number of active discretization levels ($L + 1$).
    pub num_levels: usize,
    /// Telescoping MLMC mean estimate $\sum_{\ell=0}^L \hat{Y}_\ell$.
    pub mean: f64,
    /// Estimator variance $\sum_{\ell=0}^L V_\ell / N_\ell$.
    pub variance: f64,
    /// Estimator standard error $\sqrt{\text{variance}}$.
    pub std_error: f64,
    /// Lower 95% confidence bound on the mean.
    pub ci95_low: f64,
    /// Upper 95% confidence bound on the mean.
    pub ci95_high: f64,
    /// Estimated weak convergence rate $\alpha$.
    pub alpha: f64,
    /// Estimated strong variance decay rate $\beta$.
    pub beta: f64,
    /// Estimated cost growth rate $\gamma$.
    pub gamma: f64,
    /// Estimated remaining discretization bias at level $L$.
    pub remaining_bias: f64,
    /// Combined root-mean-square error estimate $\sqrt{\text{variance} + \text{remaining\_bias}^2}$.
    pub estimated_rmse: f64,
    /// Cumulative computational cost across all levels.
    pub total_cost: f64,
}

/// Complete report returned by [`MlmcEstimator::run_adaptive`] or
/// [`MlmcEstimator::estimate`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MlmcEstimate {
    /// Scalar telescoping mean, variance, rates, bias, and cost summary.
    pub summary: MlmcSummary,
    /// Target RMSE $\varepsilon$ requested by the caller.
    pub target_rmse: f64,
    /// Whether both variance ($\le \varepsilon^2 / 2$) and remaining weak bias
    /// ($< \varepsilon / \sqrt{2}$) converged within `max_levels` and
    /// `max_total_cost`.
    pub converged: bool,
    /// Per-level sample, mean, variance, and cost diagnostics.
    pub level_stats: Vec<MlmcLevelStats>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct LevelAccumulator {
    diff: Welford1D,
    fine: Welford1D,
    total_cost: f64,
}

impl LevelAccumulator {
    #[inline]
    fn unit_cost(&self) -> f64 {
        if self.diff.count == 0 {
            0.0
        } else {
            self.total_cost / (self.diff.count as f64)
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.diff.reset();
        self.fine.reset();
        self.total_cost = 0.0;
    }
}

/// Adaptive Multi-Level Monte Carlo estimator (Giles 2008 / 2015) with
/// pre-allocated per-level Welford accumulators (`alloc_count == 0` in warm
/// updates, rate estimation, and optimal sample-allocation loops).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MlmcEstimator {
    options: MlmcOptions,
    active_levels: usize,
    accumulators: Vec<LevelAccumulator>,
}

impl MlmcEstimator {
    /// Construct a new [`MlmcEstimator`] pre-allocated up to
    /// `options.max_levels`.
    ///
    /// # Errors
    ///
    /// Rejects invalid [`MlmcOptions`].
    pub fn new(options: MlmcOptions) -> Result<Self> {
        options.validate()?;

        Ok(Self {
            options,
            active_levels: options.min_levels,
            accumulators: vec![LevelAccumulator::default(); options.max_levels],
        })
    }

    /// Active MLMC configuration.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> MlmcOptions {
        self.options
    }

    /// Number of currently active discretization levels ($L + 1$).
    #[inline]
    #[must_use]
    pub const fn active_levels(&self) -> usize {
        self.active_levels
    }

    /// Reset all per-level accumulators and restore `active_levels = min_levels`
    /// with **zero heap allocations**.
    pub fn reset(&mut self) {
        for acc in &mut self.accumulators {
            acc.reset();
        }

        self.active_levels = self.options.min_levels;
    }

    /// Record one coupled fine/coarse realization `(p_fine, p_coarse)` with
    /// evaluation `cost` at `level` in $O(1)$ time with **zero heap
    /// allocations**.
    ///
    /// For `level == 0`, the telescoping quantity is $Y_0 = P_0 = \text{p\_fine}$
    /// (`p_coarse` is ignored). For `level >= 1`, $Y_\ell = P_\ell - P_{\ell-1}$.
    ///
    /// # Errors
    ///
    /// Rejects out-of-range `level >= self.active_levels()`, non-finite values,
    /// or non-positive `cost`.
    pub fn record_level_pair(
        &mut self,
        level: usize,
        p_fine: f64,
        p_coarse: f64,
        cost: f64,
    ) -> Result<()> {
        if level >= self.active_levels {
            return Err(Error::InvalidParameter("MLMC level out of active bounds"));
        }

        if !p_fine.is_finite() || !p_coarse.is_finite() {
            return Err(Error::NonFinite);
        }

        if !cost.is_finite() || cost <= 0.0 {
            return Err(Error::InvalidParameter(
                "MLMC sample cost must be finite and strictly positive",
            ));
        }

        let diff = if level == 0 {
            p_fine
        } else {
            p_fine - p_coarse
        };

        let acc = &mut self.accumulators[level];
        acc.diff.push(diff);
        acc.fine.push(p_fine);
        acc.total_cost += cost;

        Ok(())
    }

    /// Activate one finer level $L + 1$ with **zero heap allocations** (up to
    /// `options.max_levels`), returning the new finest level index.
    ///
    /// # Errors
    ///
    /// Rejects activation when `active_levels == options.max_levels`.
    pub fn add_level(&mut self) -> Result<usize> {
        if self.active_levels >= self.options.max_levels {
            return Err(Error::InvalidParameter(
                "MLMC estimator has reached max_levels capacity",
            ));
        }

        let new_level = self.active_levels;
        self.accumulators[new_level].reset();
        self.active_levels += 1;

        Ok(new_level)
    }

    /// Inspect statistics for active level `level`.
    ///
    /// # Errors
    ///
    /// Rejects `level >= self.active_levels()`.
    pub fn level_stats(&self, level: usize) -> Result<MlmcLevelStats> {
        if level >= self.active_levels {
            return Err(Error::InvalidParameter("MLMC level out of active bounds"));
        }

        let acc = &self.accumulators[level];

        Ok(MlmcLevelStats {
            level,
            samples: acc.diff.count,
            diff_mean: acc.diff.mean,
            diff_variance: acc.diff.variance(),
            fine_mean: acc.fine.mean,
            fine_variance: acc.fine.variance(),
            unit_cost: acc.unit_cost(),
            total_cost: acc.total_cost,
        })
    }

    /// Estimate weak convergence rate $\alpha$, strong variance decay rate
    /// $\beta$, and cost growth rate $\gamma$ via ordinary least squares over
    /// active levels $\ell \ge 1$ with **zero heap allocations**.
    #[must_use]
    pub fn estimate_rates(&self) -> (f64, f64, f64) {
        let log_m = self.options.refinement_factor.ln();

        let alpha = ols_slope_over_levels(1..self.active_levels, |lvl| {
            let acc = &self.accumulators[lvl];

            if acc.diff.count >= 2 && acc.diff.mean.abs() > 1e-18 {
                Some(-(acc.diff.mean.abs().ln()) / log_m)
            } else {
                None
            }
        })
        .map_or(self.options.default_alpha, |a| {
            a.max(self.options.min_alpha)
        });

        let beta = ols_slope_over_levels(1..self.active_levels, |lvl| {
            let acc = &self.accumulators[lvl];
            let v = acc.diff.variance();

            if acc.diff.count >= 2 && v > 1e-30 {
                Some(-(v.ln()) / log_m)
            } else {
                None
            }
        })
        .map_or(self.options.default_beta, |b| b.max(0.25));

        let gamma = ols_slope_over_levels(1..self.active_levels, |lvl| {
            let acc = &self.accumulators[lvl];
            let c = acc.unit_cost();

            if acc.diff.count >= 1 && c > 0.0 {
                Some(c.ln() / log_m)
            } else {
                None
            }
        })
        .map_or(self.options.default_gamma, |g| g.max(0.1));

        (alpha, beta, gamma)
    }

    /// Estimate remaining weak discretization bias at the finest active level
    /// $L$ with **zero heap allocations**.
    #[must_use]
    pub fn remaining_bias(&self) -> f64 {
        let (alpha, _, _) = self.estimate_rates();

        self.remaining_bias_with_alpha(alpha)
    }

    fn remaining_bias_with_alpha(&self, alpha: f64) -> f64 {
        let m_alpha = self.options.refinement_factor.powf(alpha);
        let denom = (m_alpha - 1.0).max(1e-9);
        let finest = self.active_levels - 1;
        let y_l = self.accumulators[finest].diff.mean.abs();

        if self.options.conservative_bias_check && finest >= 2 {
            let y_prev = self.accumulators[finest - 1].diff.mean.abs();

            y_l.max(y_prev / m_alpha) / denom
        } else {
            y_l / denom
        }
    }

    /// Return `true` iff remaining discretization bias exceeds
    /// `target_rmse / sqrt(2)` and another level can be added within
    /// `max_levels` (**zero heap allocations**).
    ///
    /// # Errors
    ///
    /// Rejects non-finite or non-positive `target_rmse`.
    pub fn needs_extra_level(&self, target_rmse: f64) -> Result<bool> {
        if !target_rmse.is_finite() || target_rmse <= 0.0 {
            return Err(Error::InvalidParameter(
                "target_rmse must be finite and strictly positive",
            ));
        }

        if self.active_levels >= self.options.max_levels {
            return Ok(false);
        }

        Ok(self.remaining_bias() >= target_rmse * INV_SQRT_2)
    }

    /// Compute Giles' optimal sample counts
    /// $N_\ell^* = \lceil 2 \varepsilon^{-2} \sqrt{V_\ell / C_\ell} \sum_j \sqrt{V_j C_j} \rceil$
    /// into `out[..self.active_levels()]` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects non-positive `target_rmse` or `out.len() < self.active_levels()`.
    pub fn optimal_samples_into(&self, target_rmse: f64, out: &mut [usize]) -> Result<()> {
        if !target_rmse.is_finite() || target_rmse <= 0.0 {
            return Err(Error::InvalidParameter(
                "target_rmse must be finite and strictly positive",
            ));
        }

        if out.len() < self.active_levels {
            return Err(Error::DimensionMismatch {
                expected: self.active_levels,
                actual: out.len(),
            });
        }

        let (_, beta, gamma) = self.estimate_rates();
        let m_factor = self.options.refinement_factor;
        let mut sum_sqrt_vc = 0.0_f64;

        for lvl in 0..self.active_levels {
            let (v_l, c_l) = self.effective_level_var_cost(lvl, beta, gamma, m_factor);
            sum_sqrt_vc += (v_l * c_l).sqrt();
        }

        let factor = 2.0 / (target_rmse * target_rmse);

        for (lvl, slot) in out.iter_mut().enumerate().take(self.active_levels) {
            let (v_l, c_l) = self.effective_level_var_cost(lvl, beta, gamma, m_factor);

            let raw = if sum_sqrt_vc > 0.0 && v_l > 0.0 && c_l > 0.0 {
                (factor * (v_l / c_l).sqrt() * sum_sqrt_vc).ceil()
            } else {
                self.options.initial_samples as f64
            };

            let clamped = raw
                .max(self.options.initial_samples as f64)
                .min((usize::MAX / 4) as f64);

            *slot = clamped as usize;
        }

        Ok(())
    }

    /// Compute additional samples `N_l^*.saturating_sub(N_l)` needed at each
    /// active level into `out[..self.active_levels()]` with **zero heap
    /// allocations**, returning the total additional samples across all levels.
    ///
    /// # Errors
    ///
    /// Rejects non-positive `target_rmse` or `out.len() < self.active_levels()`.
    pub fn additional_samples_into(&self, target_rmse: f64, out: &mut [usize]) -> Result<usize> {
        self.optimal_samples_into(target_rmse, out)?;

        let mut total_extra = 0_usize;

        for (lvl, slot) in out.iter_mut().enumerate().take(self.active_levels) {
            let extra = slot.saturating_sub(self.accumulators[lvl].diff.count);
            *slot = extra;
            total_extra = total_extra.saturating_add(extra);
        }

        Ok(total_extra)
    }

    /// Produce a zero-allocation scalar [`MlmcSummary`] of the current
    /// telescoping estimate, variance, convergence rates, remaining bias, and
    /// cumulative cost.
    #[must_use]
    pub fn summary(&self) -> MlmcSummary {
        let (alpha, beta, gamma) = self.estimate_rates();
        let remaining_bias = self.remaining_bias_with_alpha(alpha);

        let mut mean = 0.0_f64;
        let mut variance = 0.0_f64;
        let mut total_cost = 0.0_f64;

        for acc in self.accumulators.iter().take(self.active_levels) {
            if acc.diff.count > 0 {
                mean += acc.diff.mean;
                total_cost += acc.total_cost;
            }

            if acc.diff.count >= 2 {
                variance += acc.diff.variance() / (acc.diff.count as f64);
            }
        }

        let std_error = variance.max(0.0).sqrt();
        let half_ci = Z_95 * std_error;
        let estimated_rmse = (variance + remaining_bias * remaining_bias).sqrt();

        MlmcSummary {
            num_levels: self.active_levels,
            mean,
            variance,
            std_error,
            ci95_low: mean - half_ci,
            ci95_high: mean + half_ci,
            alpha,
            beta,
            gamma,
            remaining_bias,
            estimated_rmse,
            total_cost,
        }
    }

    /// Build a full [`MlmcEstimate`] report for a given `target_rmse`.
    ///
    /// # Errors
    ///
    /// Rejects non-positive `target_rmse`.
    pub fn estimate(&self, target_rmse: f64) -> Result<MlmcEstimate> {
        if !target_rmse.is_finite() || target_rmse <= 0.0 {
            return Err(Error::InvalidParameter(
                "target_rmse must be finite and strictly positive",
            ));
        }

        let summary = self.summary();
        let mut level_stats = Vec::with_capacity(self.active_levels);

        for lvl in 0..self.active_levels {
            level_stats.push(self.level_stats(lvl)?);
        }

        let converged = summary.variance <= 0.5 * target_rmse * target_rmse
            && summary.remaining_bias < target_rmse * INV_SQRT_2;

        Ok(MlmcEstimate {
            summary,
            target_rmse,
            converged,
            level_stats,
        })
    }

    /// Run Giles' complete adaptive Multi-Level Monte Carlo algorithm to reach
    /// root-mean-square error `target_rmse` ($\varepsilon$), dynamically
    /// sampling optimal per-level counts and appending finer levels until
    /// remaining discretization bias drops below $\varepsilon / \sqrt{2}$.
    ///
    /// The callback `eval_level_pair(level, sample_index)` returns
    /// `(p_fine, p_coarse, cost)` (for `level == 0`, `p_coarse` may be `0.0`).
    ///
    /// # Errors
    ///
    /// Rejects non-positive `target_rmse` or propagates callback errors.
    pub fn run_adaptive<F>(
        &mut self,
        target_rmse: f64,
        mut eval_level_pair: F,
    ) -> Result<MlmcEstimate>
    where
        F: FnMut(usize, usize) -> Result<(f64, f64, f64)>,
    {
        if !target_rmse.is_finite() || target_rmse <= 0.0 {
            return Err(Error::InvalidParameter(
                "target_rmse must be finite and strictly positive",
            ));
        }

        let mut extra_buf = vec![0_usize; self.options.max_levels];

        // 1. Ensure every initially active level has at least `initial_samples`.
        for lvl in 0..self.active_levels {
            while self.accumulators[lvl].diff.count < self.options.initial_samples {
                let sample_idx = self.accumulators[lvl].diff.count;
                let (p_fine, p_coarse, cost) = eval_level_pair(lvl, sample_idx)?;
                self.record_level_pair(lvl, p_fine, p_coarse, cost)?;
            }
        }

        // 2. Adaptive optimal sample allocation + level refinement loop.
        for _iter in 0..64 {
            let total_extra =
                self.additional_samples_into(target_rmse, &mut extra_buf[..self.active_levels])?;

            if total_extra > 0 {
                let mut total_cost = self.total_cost_spent();

                for (lvl, &extra) in extra_buf.iter().enumerate().take(self.active_levels) {
                    for _ in 0..extra {
                        if self.cost_cap_reached(total_cost) {
                            return self.estimate(target_rmse);
                        }

                        let sample_idx = self.accumulators[lvl].diff.count;
                        let (p_fine, p_coarse, cost) = eval_level_pair(lvl, sample_idx)?;
                        self.record_level_pair(lvl, p_fine, p_coarse, cost)?;
                        total_cost += cost;
                    }
                }
            }

            let cur_summary = self.summary();
            let variance_ok = cur_summary.variance <= 0.5 * target_rmse * target_rmse;
            let bias_ok = cur_summary.remaining_bias < target_rmse * INV_SQRT_2;

            if !bias_ok && self.active_levels < self.options.max_levels {
                if self.cost_cap_reached(self.total_cost_spent()) {
                    break;
                }

                let new_lvl = self.add_level()?;

                for _ in 0..self.options.initial_samples {
                    if self.cost_cap_reached(self.total_cost_spent()) {
                        break;
                    }

                    let sample_idx = self.accumulators[new_lvl].diff.count;
                    let (p_fine, p_coarse, cost) = eval_level_pair(new_lvl, sample_idx)?;
                    self.record_level_pair(new_lvl, p_fine, p_coarse, cost)?;
                }

                continue;
            }

            if (variance_ok && bias_ok)
                || (total_extra == 0
                    && (variance_ok || self.cost_cap_reached(cur_summary.total_cost)))
            {
                break;
            }
        }

        self.estimate(target_rmse)
    }

    #[inline]
    fn cost_cap_reached(&self, total_cost: f64) -> bool {
        self.options
            .max_total_cost
            .is_some_and(|cap| total_cost >= cap)
    }

    fn total_cost_spent(&self) -> f64 {
        let mut total = 0.0_f64;

        for acc in self.accumulators.iter().take(self.active_levels) {
            total += acc.total_cost;
        }

        total
    }

    fn effective_level_var_cost(
        &self,
        lvl: usize,
        beta: f64,
        gamma: f64,
        m_factor: f64,
    ) -> (f64, f64) {
        let acc = &self.accumulators[lvl];
        let v_raw = acc.diff.variance();
        let c_raw = acc.unit_cost();

        let v_eff = if acc.diff.count >= 2 && v_raw > 0.0 {
            v_raw
        } else if lvl > 0 {
            let (v_prev, _) = self.effective_level_var_cost(lvl - 1, beta, gamma, m_factor);
            v_prev / m_factor.powf(beta)
        } else {
            0.0
        };

        let c_eff = if acc.diff.count >= 1 && c_raw > 0.0 {
            c_raw
        } else if lvl > 0 {
            let (_, c_prev) = self.effective_level_var_cost(lvl - 1, beta, gamma, m_factor);
            c_prev * m_factor.powf(gamma)
        } else {
            1.0
        };

        (v_eff, c_eff)
    }
}

/// Zero-allocation ordinary least squares slope over level indices `range`.
fn ols_slope_over_levels<F>(range: core::ops::Range<usize>, mut y_fn: F) -> Option<f64>
where
    F: FnMut(usize) -> Option<f64>,
{
    let mut n = 0_usize;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xy = 0.0_f64;

    for lvl in range {
        if let Some(y) = y_fn(lvl) {
            let x = lvl as f64;
            n += 1;
            sum_x += x;
            sum_y += y;
            sum_xx += x * x;
            sum_xy += x * y;
        }
    }

    if n < 2 {
        return None;
    }

    let nf = n as f64;
    let denom = nf * sum_xx - sum_x * sum_x;

    if denom.abs() <= 1e-18 {
        return None;
    }

    let slope = (nf * sum_xy - sum_x * sum_y) / denom;

    if slope.is_finite() { Some(slope) } else { None }
}
