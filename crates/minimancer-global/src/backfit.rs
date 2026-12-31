//! Bayesian posterior model back-fitting ([`BayesianBackfitter`]) composing
//! `minimancer-local`'s `L-BFGS-B` MAP warm-start with `broomstick-stats`'s
//! `#![no_std]` `NUTS` / `HMC` samplers, smooth Stan-style unconstrained
//! parameter reparameterization (with exact log-Jacobian corrections for
//! bounded physical parameters), online Welford summary statistics, split-$\hat{R}$,
//! bulk effective sample size (`ESS`), and empirical credible intervals.
//!
//! Recovers full posterior distributions over hidden physical shifts
//! (such as $\Delta V_{th}$, $\Delta L_{\text{bond}}$, $C_{\text{sub}}$) from
//! noisy measurements.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
pub use broomstick_stats::mcmc::{
    HmcConfig, MassMatrix, MassMatrixAdaptation, NutsConfig, effective_sample_size, split_rhat,
};
use broomstick_stats::mcmc::{McmcSampleReport, hmc_sample, nuts_sample};
use broomstick_stats::order_stats::quantile_sorted;
use minimancer_core::{
    Bounds, CounterRng, Error, Objective, Result, StopSignal, TerminationReason,
};
use minimancer_local::{LbfgsB, LbfgsBOptions};

/// Differentiable unnormalized log posterior density $\log \pi(\boldsymbol{\theta} \mid \mathbf{y})$
/// over physical parameters $\boldsymbol{\theta} \in \mathbb{R}^d$.
pub trait LogPosterior {
    /// Parameter space dimensionality $d$.
    fn dim(&self) -> usize;

    /// Evaluate $\log \pi(\boldsymbol{\theta} \mid \mathbf{y})$ and write its exact
    /// gradient $\nabla_{\boldsymbol{\theta}} \log \pi(\boldsymbol{\theta} \mid \mathbf{y})$
    /// into `grad_out` (`len == dim()`).
    ///
    /// # Errors
    ///
    /// Propagates evaluation or domain failures.
    fn log_prob_and_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64>;

    /// Optional box constraints on physical parameters (handled automatically via
    /// smooth bijective logit/exp transforms with exact log-Jacobian determinants).
    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

/// Ergonomic Gaussian-likelihood + independent Gaussian-prior [`LogPosterior`]
/// wrapper for Silicon-Twin physical model back-fitting:
///
/// $$\log \pi(\boldsymbol{\theta} \mid \mathbf{y}) =
///   -\frac{1}{2} \sum_{i=1}^{m} \left(\frac{\hat{y}_i(\boldsymbol{\theta}) - y_i}{\sigma_i}\right)^2
///   -\frac{1}{2} \sum_{j=1}^{d} \left(\frac{\theta_j - \mu_{0,j}}{s_{0,j}}\right)^2$$
pub struct GaussianBackfitProblem<F> {
    dim: usize,
    observations: Vec<f64>,
    inv_obs_var: Vec<f64>,
    prior_mean: Vec<f64>,
    inv_prior_var: Vec<f64>,
    bounds: Option<Bounds>,
    forward_model: F,
}

impl<F> GaussianBackfitProblem<F>
where
    F: Fn(&[f64], &mut [f64], &mut [f64]) -> Result<()>,
{
    /// Construct a Gaussian-likelihood back-fitting posterior.
    ///
    /// `forward_model(theta, pred_out, jac_row_major_out)` fills `pred_out` of
    /// length `m = observations.len()` and row-major Jacobian `jac_row_major_out`
    /// of length `m * dim` where entry `i * dim + j` is $\partial \hat{y}_i / \partial \theta_j$.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched dimensions, or non-positive/non-finite noise or prior stds.
    pub fn new(
        observations: Vec<f64>,
        obs_noise_std: Vec<f64>,
        prior_mean: Vec<f64>,
        prior_std: Vec<f64>,
        bounds: Option<Bounds>,
        forward_model: F,
    ) -> Result<Self> {
        let m = observations.len();
        let d = prior_mean.len();

        if m == 0 || d == 0 {
            return Err(Error::InvalidParameter(
                "observations and prior dimensions must be >= 1",
            ));
        }

        if obs_noise_std.len() != m {
            return Err(Error::DimensionMismatch {
                expected: m,
                actual: obs_noise_std.len(),
            });
        }

        if prior_std.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: prior_std.len(),
            });
        }

        if let Some(ref b) = bounds
            && b.dim() != d
        {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: b.dim(),
            });
        }

        let mut inv_obs_var = Vec::with_capacity(m);

        for (&y, &s) in observations.iter().zip(obs_noise_std.iter()) {
            if !y.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(Error::InvalidParameter(
                    "observations must be finite and noise std must be > 0",
                ));
            }

            inv_obs_var.push(1.0 / (s * s));
        }

        let mut inv_prior_var = Vec::with_capacity(d);

        for (&mu, &s) in prior_mean.iter().zip(prior_std.iter()) {
            if !mu.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(Error::InvalidParameter(
                    "prior means must be finite and prior std must be > 0",
                ));
            }

            inv_prior_var.push(1.0 / (s * s));
        }

        Ok(Self {
            dim: d,
            observations,
            inv_obs_var,
            prior_mean,
            inv_prior_var,
            bounds,
            forward_model,
        })
    }
}

impl<F> LogPosterior for GaussianBackfitProblem<F>
where
    F: Fn(&[f64], &mut [f64], &mut [f64]) -> Result<()>,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_prob_and_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let d = self.dim;
        let m = self.observations.len();

        if theta.len() != d || grad_out.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: theta.len().min(grad_out.len()),
            });
        }

        let mut pred = vec![0.0_f64; m];
        let mut jac = vec![0.0_f64; m * d];
        (self.forward_model)(theta, &mut pred, &mut jac)?;

        let mut log_p = 0.0_f64;
        grad_out[..d].fill(0.0);

        for i in 0..m {
            let resid = pred[i] - self.observations[i];
            let w = self.inv_obs_var[i];
            log_p -= 0.5 * resid * resid * w;
            let coeff = -resid * w;
            let row = &jac[i * d..(i + 1) * d];

            for j in 0..d {
                grad_out[j] += coeff * row[j];
            }
        }

        for j in 0..d {
            let diff = theta[j] - self.prior_mean[j];
            let w = self.inv_prior_var[j];
            log_p -= 0.5 * diff * diff * w;
            grad_out[j] -= diff * w;
        }

        Ok(log_p)
    }

    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

/// Posterior MCMC sampler engine used by [`BayesianBackfitter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BackfitSampler {
    /// Adaptive No-U-Turn Sampler (`NUTS`, Hoffman & Gelman 2014; default).
    Nuts,
    /// Fixed-trajectory Hamiltonian Monte Carlo (`HMC`).
    Hmc {
        /// Number of symplectic leapfrog steps per transition (`>= 1`).
        num_leapfrog_steps: usize,
    },
}

/// Configuration for [`BayesianBackfitter`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BackfitOptions {
    /// Number of independent Markov chains (default `4` for reliable split-$\hat{R}$).
    pub num_chains: usize,
    /// Warmup adaptation iterations per chain (default `400`).
    pub num_warmup: usize,
    /// Post-warmup posterior draws recorded per chain (default `600`).
    pub num_samples: usize,
    /// Sampler kernel (`NUTS` or fixed-step `HMC`, default [`BackfitSampler::Nuts`]).
    pub sampler: BackfitSampler,
    /// Initial leapfrog step size hint $\epsilon_0 > 0$ (default `0.1`).
    pub initial_step_size: f64,
    /// Maximum NUTS binary trajectory tree depth (default `10`).
    pub max_tree_depth: usize,
    /// Target dual-averaging acceptance probability (default `0.8`).
    pub target_accept: f64,
    /// Inverse mass-matrix adaptation scheme during warmup (default [`MassMatrixAdaptation::Diagonal`]).
    pub mass_matrix_adaptation: MassMatrixAdaptation,
    /// Maximum `L-BFGS-B` iterations for MAP warm-start (`0` skips MAP warm-start, default `200`).
    pub map_max_iters: usize,
    /// Gradient tolerance for MAP warm-start (default `1e-7`).
    pub map_grad_tol: f64,
    /// Standard deviation of overdispersed Gaussian jitter around MAP in unconstrained space
    /// to initialize independent chains (default `0.05`).
    pub map_jitter: f64,
    /// Central credible interval probability mass in `(0, 1)` (default `0.95`).
    pub credible_level: f64,
    /// Maximum acceptable split-$\hat{R}$ threshold for declaring `converged = true` (default `1.05`).
    pub rhat_threshold: f64,
    /// Deterministic base seed (default `42`).
    pub seed: u64,
}

impl Default for BackfitOptions {
    fn default() -> Self {
        Self {
            num_chains: 4,
            num_warmup: 400,
            num_samples: 600,
            sampler: BackfitSampler::Nuts,
            initial_step_size: 0.1,
            max_tree_depth: 10,
            target_accept: 0.8,
            mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
            map_max_iters: 200,
            map_grad_tol: 1e-7,
            map_jitter: 0.05,
            credible_level: 0.95,
            rhat_threshold: 1.05,
            seed: 42,
        }
    }
}

impl BackfitOptions {
    fn validate(&self) -> Result<()> {
        if self.num_chains == 0 || self.num_samples < 4 {
            return Err(Error::InvalidParameter(
                "num_chains must be >= 1 and num_samples must be >= 4",
            ));
        }

        if !self.initial_step_size.is_finite()
            || self.initial_step_size <= 0.0
            || !self.target_accept.is_finite()
            || !(0.05..0.999).contains(&self.target_accept)
            || !self.map_jitter.is_finite()
            || self.map_jitter < 0.0
            || !self.credible_level.is_finite()
            || !(0.0..1.0).contains(&self.credible_level)
            || !self.rhat_threshold.is_finite()
            || self.rhat_threshold <= 1.0
        {
            return Err(Error::InvalidParameter(
                "invalid BayesianBackfitter options",
            ));
        }

        Ok(())
    }
}

/// Recorded draws and transition telemetry for a single MCMC chain in physical coordinates.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChainDraws {
    /// Number of recorded post-warmup draws.
    pub num_samples: usize,
    /// Parameter dimensionality $d$.
    pub dim: usize,
    /// Row-major physical parameter draws (`len == num_samples * dim`).
    pub samples: Vec<f64>,
    /// Unnormalized log posterior values (in unconstrained sampling coordinates) per draw.
    pub log_probs: Vec<f64>,
    /// Adapted leapfrog step size $\bar{\epsilon}$.
    pub final_step_size: f64,
    /// Mean acceptance statistic across post-warmup draws.
    pub mean_accept_prob: f64,
    /// Number of Hamiltonian divergences encountered post-warmup.
    pub divergences: usize,
    /// Total leapfrog gradient evaluations post-warmup.
    pub total_leapfrog_steps: usize,
}

impl ChainDraws {
    /// Borrow draw `index` (`0 <= index < num_samples`) as a slice of length `dim`.
    #[inline]
    #[must_use]
    pub fn sample(&self, index: usize) -> &[f64] {
        let start = index * self.dim;
        &self.samples[start..start + self.dim]
    }
}

/// Full posterior distribution summary, credible intervals, and multi-chain
/// convergence diagnostics returned by [`BayesianBackfitter`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BackfitResult {
    /// MAP parameter estimate found by `L-BFGS-B` warm-start.
    pub map_estimate: Vec<f64>,
    /// Unnormalized log posterior density at `map_estimate`.
    pub map_log_prob: f64,
    /// Online Welford posterior mean vector across all pooled chains.
    pub posterior_mean: Vec<f64>,
    /// Online Welford unbiased posterior standard deviation vector across all pooled chains.
    pub posterior_std: Vec<f64>,
    /// Empirical posterior median vector (`q50`).
    pub posterior_median: Vec<f64>,
    /// Central credible interval probability level (e.g. `0.95`).
    pub credible_level: f64,
    /// Per-parameter central credible intervals `(lower, upper)`.
    pub credible_intervals: Vec<(f64, f64)>,
    /// Gelman–Rubin–Vehtari split-$\hat{R}$ per parameter.
    pub split_rhat: Vec<f64>,
    /// Worst (maximum) split-$\hat{R}$ across all parameters.
    pub max_split_rhat: f64,
    /// Bulk effective sample size (`ESS`) per parameter.
    pub ess: Vec<f64>,
    /// Minimum bulk `ESS` across all parameters.
    pub min_ess: f64,
    /// Total post-warmup Hamiltonian divergences across all chains.
    pub total_divergences: usize,
    /// Mean acceptance probability across all chains.
    pub mean_accept_prob: f64,
    /// Individual chain draws in physical coordinates.
    pub chains: Vec<ChainDraws>,
    /// Whether `max_split_rhat <= rhat_threshold` and `total_divergences == 0`.
    pub converged: bool,
    /// Termination status.
    pub termination: TerminationReason,
}

/// MAP-warm-started `NUTS` / `HMC` Bayesian posterior back-fitting solver.
#[derive(Clone, Copy, Debug)]
pub struct BayesianBackfitter {
    options: BackfitOptions,
}

impl Default for BayesianBackfitter {
    fn default() -> Self {
        Self::new(BackfitOptions::default())
    }
}

impl BayesianBackfitter {
    /// Construct a [`BayesianBackfitter`] with explicit [`BackfitOptions`].
    #[inline]
    #[must_use]
    pub const fn new(options: BackfitOptions) -> Self {
        Self { options }
    }

    /// Return the active [`BackfitOptions`].
    #[inline]
    #[must_use]
    pub const fn options(&self) -> BackfitOptions {
        self.options
    }

    /// Run MAP warm-start (`L-BFGS-B`) followed by multi-chain `NUTS` / `HMC`
    /// sampling sequentially (`#![no_std]` compatible) and compute Welford
    /// statistics, split-$\hat{R}$, `ESS`, and credible intervals.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions/options, non-finite posterior evaluations, or MCMC failures.
    pub fn fit<P, S>(&self, posterior: &P, initial: &[f64], stop: &S) -> Result<BackfitResult>
    where
        P: LogPosterior + ?Sized,
        S: StopSignal + ?Sized,
    {
        self.options.validate()?;
        let (z_map, map_theta, map_lp) = self.compute_map_warm_start(posterior, initial, stop)?;
        let chain_inits = self.build_chain_inits(&z_map);
        let mut raw_reports = Vec::with_capacity(self.options.num_chains);

        for (c_idx, z0) in chain_inits.iter().enumerate() {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                return Err(Error::Cancelled);
            }

            let report = self.run_single_chain(posterior, z0, c_idx)?;
            raw_reports.push(report);
        }

        self.summarize_chains(posterior.bounds(), map_theta, map_lp, raw_reports)
    }

    /// Run MAP warm-start followed by **parallel** multi-chain `NUTS` / `HMC`
    /// across `cauldrun_scheduler::WorkScheduler` with bit-identical per-chain
    /// seeded replay compared to [`Self::fit`]!
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions/options, non-finite posterior evaluations, or MCMC failures.
    #[cfg(feature = "parallel")]
    pub fn fit_parallel<P, S>(
        &self,
        posterior: &P,
        initial: &[f64],
        scheduler: &cauldrun_scheduler::WorkScheduler,
        priority: cauldrun_core::JobPriority,
        stop: &S,
    ) -> Result<BackfitResult>
    where
        P: LogPosterior + Sync + ?Sized,
        S: StopSignal + Sync + ?Sized,
    {
        self.options.validate()?;
        let (z_map, map_theta, map_lp) = self.compute_map_warm_start(posterior, initial, stop)?;
        let chain_inits = self.build_chain_inits(&z_map);

        let results = scheduler.par_map_indexed(chain_inits.len(), priority, |c_idx, _| {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                return Err(Error::Cancelled);
            }

            self.run_single_chain(posterior, &chain_inits[c_idx], c_idx)
        });

        let mut raw_reports = Vec::with_capacity(results.len());

        for r in results {
            raw_reports.push(r?);
        }

        self.summarize_chains(posterior.bounds(), map_theta, map_lp, raw_reports)
    }

    /// Run MAP warm-start followed by **parallel** multi-chain `NUTS` / `HMC`
    /// governed by a unified [`cauldrun_scheduler::ExecutionContext`]
    /// (`JobPriority`, `CancelToken`, `Deadline`, `PauseBarrier`, and `LaneCap`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] if `ctx` cancels or expires, or rejects
    /// invalid dimensions/options, non-finite posterior evaluations, or MCMC failures.
    #[cfg(feature = "parallel")]
    pub fn fit_parallel_with_context<P>(
        &self,
        posterior: &P,
        initial: &[f64],
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
    ) -> Result<BackfitResult>
    where
        P: LogPosterior + Sync + ?Sized,
    {
        self.options.validate()?;

        if ctx.check_checkpoint().is_err() {
            return Err(Error::Cancelled);
        }

        let (z_map, map_theta, map_lp) =
            self.compute_map_warm_start(posterior, initial, ctx.as_ref())?;
        let chain_inits = self.build_chain_inits(&z_map);

        let raw_reports = scheduler
            .with_context(ctx)
            .grain(1)
            .on_cancel(|| Error::Cancelled)
            .try_map_index(chain_inits.len(), |c_idx, task_ctx| {
                if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                    return Err(Error::Cancelled);
                }

                self.run_single_chain(posterior, &chain_inits[c_idx], c_idx)
            })?;

        self.summarize_chains(posterior.bounds(), map_theta, map_lp, raw_reports)
    }

    fn compute_map_warm_start<P, S>(
        &self,
        posterior: &P,
        initial: &[f64],
        stop: &S,
    ) -> Result<(Vec<f64>, Vec<f64>, f64)>
    where
        P: LogPosterior + ?Sized,
        S: StopSignal + ?Sized,
    {
        let d = posterior.dim();

        if d == 0 {
            return Err(Error::InvalidParameter("posterior dimension must be >= 1"));
        }

        if initial.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: initial.len(),
            });
        }

        let bounds = posterior.bounds();
        let z0 = to_unconstrained(initial, bounds);

        let z_map = if self.options.map_max_iters > 0 {
            let neg_lp = NegUnconstrainedLogPosterior { posterior, bounds };
            let lbfgs = LbfgsB::new(LbfgsBOptions {
                max_iterations: self.options.map_max_iters,
                grad_tol: self.options.map_grad_tol,
                ftol: 1e-13,
                ..LbfgsBOptions::default()
            });

            match lbfgs.solve(&neg_lp, &z0, stop) {
                Ok(res) if res.x.iter().all(|v| v.is_finite()) => res.x,
                _ => z0,
            }
        } else {
            z0
        };

        let mut map_theta = vec![0.0_f64; d];
        from_unconstrained_into(&z_map, bounds, &mut map_theta);

        let mut g_tmp = vec![0.0_f64; d];
        let map_lp = posterior.log_prob_and_grad(&map_theta, &mut g_tmp)?;

        if !map_lp.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok((z_map, map_theta, map_lp))
    }

    fn build_chain_inits(&self, z_map: &[f64]) -> Vec<Vec<f64>> {
        let d = z_map.len();
        let mut inits = Vec::with_capacity(self.options.num_chains);

        for c in 0..self.options.num_chains {
            let mut rng = CounterRng::with_stream(self.options.seed, (c as u64) + 1);
            let mut z = z_map.to_vec();

            if self.options.map_jitter > 0.0 {
                for slot in z.iter_mut().take(d) {
                    *slot += self.options.map_jitter * rng.next_normal();
                }
            }

            inits.push(z);
        }

        inits
    }

    fn run_single_chain<P: LogPosterior + ?Sized>(
        &self,
        posterior: &P,
        z0: &[f64],
        chain_idx: usize,
    ) -> Result<McmcSampleReport> {
        let d = posterior.dim();
        let bounds = posterior.bounds();
        let chain_seed = self
            .options
            .seed
            .wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul((chain_idx as u64) + 1));

        let mut theta_buf = vec![0.0_f64; d];
        let mut grad_theta_buf = vec![0.0_f64; d];

        let mut eval_fn = |z: &[f64], grad_z_out: &mut [f64]| -> f64 {
            eval_unconstrained_log_prob_and_grad(
                posterior,
                bounds,
                z,
                &mut theta_buf,
                &mut grad_theta_buf,
                grad_z_out,
            )
        };

        let res = match self.options.sampler {
            BackfitSampler::Nuts => {
                let cfg = NutsConfig {
                    num_samples: self.options.num_samples,
                    num_warmup: self.options.num_warmup,
                    initial_step_size: self.options.initial_step_size,
                    max_tree_depth: self.options.max_tree_depth,
                    target_accept: self.options.target_accept,
                    adapt_step_size: true,
                    mass_matrix_adaptation: self.options.mass_matrix_adaptation,
                    initial_mass_matrix: None,
                    max_energy_error: 1_000.0,
                    seed: chain_seed,
                };
                nuts_sample(z0, &cfg, &mut eval_fn)
            }
            BackfitSampler::Hmc { num_leapfrog_steps } => {
                let cfg = HmcConfig {
                    num_samples: self.options.num_samples,
                    num_warmup: self.options.num_warmup,
                    step_size: self.options.initial_step_size,
                    num_leapfrog_steps: num_leapfrog_steps.max(1),
                    target_accept: self.options.target_accept,
                    adapt_step_size: true,
                    mass_matrix_adaptation: self.options.mass_matrix_adaptation,
                    initial_mass_matrix: None,
                    max_energy_error: 1_000.0,
                    seed: chain_seed,
                };
                hmc_sample(z0, &cfg, &mut eval_fn)
            }
        };

        res.map_err(|_| Error::InvalidParameter("MCMC chain failed during posterior sampling"))
    }

    fn summarize_chains(
        &self,
        bounds: Option<&Bounds>,
        map_estimate: Vec<f64>,
        map_log_prob: f64,
        raw_reports: Vec<McmcSampleReport>,
    ) -> Result<BackfitResult> {
        let d = map_estimate.len();
        let n_chains = raw_reports.len();
        let mut chains = Vec::with_capacity(n_chains);
        let mut total_divergences = 0_usize;
        let mut accept_sum = 0.0_f64;

        // Online Welford accumulators across all pooled physical draws.
        let mut w_mean = vec![0.0_f64; d];
        let mut w_m2 = vec![0.0_f64; d];
        let mut w_count = 0_usize;

        for report in raw_reports {
            let n = report.num_samples;
            let mut phys_samples = vec![0.0_f64; n * d];

            for i in 0..n {
                let z_row = report.sample(i);
                let p_row = &mut phys_samples[i * d..(i + 1) * d];
                from_unconstrained_into(z_row, bounds, p_row);

                w_count += 1;
                let inv_n = 1.0 / (w_count as f64);

                for j in 0..d {
                    let delta = p_row[j] - w_mean[j];
                    w_mean[j] += delta * inv_n;
                    w_m2[j] += delta * (p_row[j] - w_mean[j]);
                }
            }

            total_divergences += report.divergences;
            accept_sum += report.mean_accept_prob;

            chains.push(ChainDraws {
                num_samples: n,
                dim: d,
                samples: phys_samples,
                log_probs: report.log_probs,
                final_step_size: report.final_step_size,
                mean_accept_prob: report.mean_accept_prob,
                divergences: report.divergences,
                total_leapfrog_steps: report.total_leapfrog_steps,
            });
        }

        let mut posterior_std = vec![0.0_f64; d];

        if w_count > 1 {
            let inv_nm1 = 1.0 / ((w_count - 1) as f64);

            for j in 0..d {
                posterior_std[j] = (w_m2[j] * inv_nm1).max(0.0).sqrt();
            }
        }

        let alpha = 0.5 * (1.0 - self.options.credible_level);
        let mut posterior_median = Vec::with_capacity(d);
        let mut credible_intervals = Vec::with_capacity(d);
        let mut rhat_vec = Vec::with_capacity(d);
        let mut ess_vec = Vec::with_capacity(d);
        let mut max_split_rhat = 1.0_f64;
        let mut min_ess = f64::INFINITY;

        let mut pooled = Vec::with_capacity(w_count);

        for j in 0..d {
            pooled.clear();
            let mut traces: Vec<Vec<f64>> = Vec::with_capacity(n_chains);

            for chain in &chains {
                let mut tr = Vec::with_capacity(chain.num_samples);

                for i in 0..chain.num_samples {
                    let val = chain.samples[i * d + j];
                    tr.push(val);
                    pooled.push(val);
                }

                traces.push(tr);
            }

            let trace_refs: Vec<&[f64]> = traces.iter().map(Vec::as_slice).collect();
            let rhat = split_rhat(&trace_refs).unwrap_or(f64::INFINITY);
            let ess = effective_sample_size(&trace_refs).unwrap_or(0.0);

            max_split_rhat = max_split_rhat.max(rhat);
            min_ess = min_ess.min(ess);
            rhat_vec.push(rhat);
            ess_vec.push(ess);

            pooled.sort_by(f64::total_cmp);
            let med = quantile_sorted(&pooled, 0.5).unwrap_or(w_mean[j]);
            let q_lo = quantile_sorted(&pooled, alpha).unwrap_or(pooled[0]);
            let q_hi = quantile_sorted(&pooled, 1.0 - alpha)
                .unwrap_or(*pooled.last().unwrap_or(&w_mean[j]));
            posterior_median.push(med);
            credible_intervals.push((q_lo, q_hi));
        }

        let converged = max_split_rhat <= self.options.rhat_threshold && total_divergences == 0;
        let termination = if converged {
            TerminationReason::Converged
        } else {
            TerminationReason::BudgetExhausted
        };

        Ok(BackfitResult {
            map_estimate,
            map_log_prob,
            posterior_mean: w_mean,
            posterior_std,
            posterior_median,
            credible_level: self.options.credible_level,
            credible_intervals,
            split_rhat: rhat_vec,
            max_split_rhat,
            ess: ess_vec,
            min_ess: if min_ess.is_finite() { min_ess } else { 0.0 },
            total_divergences,
            mean_accept_prob: accept_sum / (n_chains.max(1) as f64),
            chains,
            converged,
            termination,
        })
    }
}

struct NegUnconstrainedLogPosterior<'a, P: LogPosterior + ?Sized> {
    posterior: &'a P,
    bounds: Option<&'a Bounds>,
}

impl<P: LogPosterior + ?Sized> Objective for NegUnconstrainedLogPosterior<'_, P> {
    fn dim(&self) -> usize {
        self.posterior.dim()
    }

    fn eval(&self, z: &[f64]) -> Result<f64> {
        let d = self.posterior.dim();
        let mut grad = vec![0.0_f64; d];
        self.eval_with_grad(z, &mut grad)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, z: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let d = self.posterior.dim();
        let mut theta = vec![0.0_f64; d];
        let mut g_theta = vec![0.0_f64; d];
        let lp = eval_unconstrained_log_prob_and_grad(
            self.posterior,
            self.bounds,
            z,
            &mut theta,
            &mut g_theta,
            grad_out,
        );

        if !lp.is_finite() || !grad_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        for g in grad_out.iter_mut() {
            *g = -*g;
        }

        Ok(-lp)
    }
}

#[inline]
fn sigmoid_stable(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn log_sigmoid_pair(z: f64) -> (f64, f64) {
    // Returns (ln(sigma(z)), ln(1 - sigma(z))) without overflow/underflow.
    if z >= 0.0 {
        let l1p = (-z).exp().ln_1p();
        (-l1p, -z - l1p)
    } else {
        let l1p = z.exp().ln_1p();
        (z - l1p, -l1p)
    }
}

fn to_unconstrained(theta: &[f64], bounds: Option<&Bounds>) -> Vec<f64> {
    let Some(b) = bounds else {
        return theta.to_vec();
    };

    let mut z = Vec::with_capacity(theta.len());
    let lo = b.lower();
    let hi = b.upper();

    for i in 0..theta.len() {
        let a = lo[i];
        let c = hi[i];
        let x = theta[i];

        let zi = match (a.is_finite(), c.is_finite()) {
            (true, true) => {
                let span = (c - a).max(1e-15);
                let p = ((x - a) / span).clamp(1e-7, 1.0 - 1e-7);
                (p / (1.0 - p)).ln()
            }
            (true, false) => (x - a).max(1e-7).ln(),
            (false, true) => (c - x).max(1e-7).ln(),
            (false, false) => x,
        };

        z.push(zi);
    }

    z
}

fn from_unconstrained_into(z: &[f64], bounds: Option<&Bounds>, theta_out: &mut [f64]) {
    let Some(b) = bounds else {
        theta_out.copy_from_slice(z);
        return;
    };

    let lo = b.lower();
    let hi = b.upper();

    for i in 0..z.len() {
        let a = lo[i];
        let c = hi[i];
        let zi = z[i];

        theta_out[i] = match (a.is_finite(), c.is_finite()) {
            (true, true) => a + (c - a) * sigmoid_stable(zi),
            (true, false) => a + zi.clamp(-500.0, 500.0).exp(),
            (false, true) => c - zi.clamp(-500.0, 500.0).exp(),
            (false, false) => zi,
        };
    }
}

fn eval_unconstrained_log_prob_and_grad<P: LogPosterior + ?Sized>(
    posterior: &P,
    bounds: Option<&Bounds>,
    z: &[f64],
    theta_buf: &mut [f64],
    grad_theta_buf: &mut [f64],
    grad_z_out: &mut [f64],
) -> f64 {
    let d = z.len();

    let Some(b) = bounds else {
        return match posterior.log_prob_and_grad(z, grad_z_out) {
            Ok(lp) if lp.is_finite() && grad_z_out.iter().all(|v| v.is_finite()) => lp,
            _ => {
                grad_z_out.fill(0.0);
                f64::NEG_INFINITY
            }
        };
    };

    let lo = b.lower();
    let hi = b.upper();
    let mut log_jac = 0.0_f64;

    for i in 0..d {
        let a = lo[i];
        let c = hi[i];
        let zi = z[i];

        if !zi.is_finite() {
            grad_z_out.fill(0.0);
            return f64::NEG_INFINITY;
        }

        match (a.is_finite(), c.is_finite()) {
            (true, true) => {
                let span = c - a;

                if span <= 0.0 {
                    grad_z_out.fill(0.0);
                    return f64::NEG_INFINITY;
                }

                let sig = sigmoid_stable(zi);
                let (ls, l1ms) = log_sigmoid_pair(zi);
                theta_buf[i] = a + span * sig;
                log_jac += span.ln() + ls + l1ms;
            }
            (true, false) => {
                if zi > 500.0 || zi < -500.0 {
                    grad_z_out.fill(0.0);
                    return f64::NEG_INFINITY;
                }

                theta_buf[i] = a + zi.exp();
                log_jac += zi;
            }
            (false, true) => {
                if zi > 500.0 || zi < -500.0 {
                    grad_z_out.fill(0.0);
                    return f64::NEG_INFINITY;
                }

                theta_buf[i] = c - zi.exp();
                log_jac += zi;
            }
            (false, false) => {
                theta_buf[i] = zi;
            }
        }
    }

    let Ok(base_lp) = posterior.log_prob_and_grad(theta_buf, grad_theta_buf) else {
        grad_z_out.fill(0.0);
        return f64::NEG_INFINITY;
    };

    if !base_lp.is_finite() || !grad_theta_buf.iter().all(|v| v.is_finite()) {
        grad_z_out.fill(0.0);
        return f64::NEG_INFINITY;
    }

    for i in 0..d {
        let a = lo[i];
        let c = hi[i];
        let zi = z[i];

        grad_z_out[i] = match (a.is_finite(), c.is_finite()) {
            (true, true) => {
                let span = c - a;
                let sig = sigmoid_stable(zi);
                grad_theta_buf[i] * span * sig * (1.0 - sig) + (1.0 - 2.0 * sig)
            }
            (true, false) => grad_theta_buf[i] * zi.exp() + 1.0,
            (false, true) => -grad_theta_buf[i] * zi.exp() + 1.0,
            (false, false) => grad_theta_buf[i],
        };
    }

    base_lp + log_jac
}
