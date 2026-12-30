//! Heteroscedastic ([`HeteroscedasticGp`]) and outlier-resistant Student-$t$
//! ([`StudentTGp`]) Gaussian Process surrogates.
//!
//! - [`HeteroscedasticGp`] supports both explicit per-observation noise
//!   variances $\sigma_i^2$ and Most-Likely Heteroscedastic GP (`MLHGP`,
//!   Kersting et al. 2007) where a secondary GP models the input-dependent
//!   log-noise field $\log \sigma^2(x)$ using exact LOO squared residuals.
//! - [`StudentTGp`] uses the exact Normal-Gamma scale-mixture variational/EM
//!   representation of the Student-$t_\nu$ likelihood with median/MAD robust
//!   standardization, guaranteeing a strictly positive-definite covariance
//!   system on every iteration while rejecting extreme $50\text{–}100\sigma$
//!   measurement outliers.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel, GpPrediction, GpPredictionWithGradient};
use minimancer_core::{Error, Result};

use crate::cholesky_inc::IncrementalCholesky;
use crate::surrogate::{
    IncrementalGp, KernelFamily, SurrogateWorkspace, eval_kernel_fast,
    eval_kernel_with_grad_a_fast, precompute_inv_l2,
};

/// Predictive distribution returned by [`HeteroscedasticGp::predict`], separating
/// epistemic latent variance from predicted input-dependent aleatoric noise variance.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeteroscedasticPrediction {
    /// Posterior latent mean $\hat{\mu}(x)$.
    pub mean: f64,
    /// Epistemic latent function variance $\mathrm{Var}[f(x) \mid \mathbf{y}] \ge 0$.
    pub epistemic_variance: f64,
    /// Predicted input-dependent aleatoric observation noise variance $\hat{\sigma}_n^2(x) \ge 0$.
    pub aleatoric_variance: f64,
    /// Total predictive observation variance $\mathrm{Var}[y(x) \mid \mathbf{y}]$.
    pub total_variance: f64,
    /// Epistemic posterior standard deviation $\sqrt{\text{epistemic\_variance}}$.
    pub std_dev: f64,
}

/// Configuration for Kersting et al. (2007) Most-Likely Heteroscedastic GP
/// (`MLHGP`) fitting in [`HeteroscedasticGp::fit_learned`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeteroscedasticGpOptions {
    /// Number of alternating signal-GP / log-noise-GP EM iterations (default `5`).
    pub num_em_iters: usize,
    /// Lower clamp on estimated per-site noise variance $\sigma_i^2$ (default `1e-6`).
    pub min_noise_variance: f64,
    /// Upper clamp on estimated per-site noise variance $\sigma_i^2$ (default `1e4`).
    pub max_noise_variance: f64,
    /// Observation noise variance used when fitting the secondary log-noise GP (default `0.25`).
    pub log_noise_gp_nugget: f64,
    /// Maximum MLE iterations for signal and log-noise GP hyperparameter fits (default `35`).
    pub mle_max_iters: usize,
}

impl Default for HeteroscedasticGpOptions {
    fn default() -> Self {
        Self {
            num_em_iters: 5,
            min_noise_variance: 1e-6,
            max_noise_variance: 1e4,
            log_noise_gp_nugget: 0.25,
            mle_max_iters: 35,
        }
    }
}

/// Heteroscedastic Gaussian Process supporting either explicit per-observation
/// noise variances $\sigma_i^2$ or a learned input-dependent log-noise GP.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeteroscedasticGp {
    dim: usize,
    n: usize,
    kernel: GpKernel,
    family: KernelFamily,
    variance: f64,
    inv_l2: Vec<f64>,
    prior_mean: f64,
    points: Vec<f64>,
    noise_variances: Vec<f64>,
    alpha: Vec<f64>,
    chol: IncrementalCholesky,
    /// Optional secondary GP modeling $\log \sigma_n^2(x)$ (present when fit via `fit_learned`).
    log_noise_gp: Option<IncrementalGp>,
}

impl HeteroscedasticGp {
    /// Fit a [`HeteroscedasticGp`] with explicitly provided per-observation noise
    /// variances `noise_variances` ($\sigma_i^2 > 0$).
    ///
    /// # Errors
    ///
    /// Rejects mismatched shapes, non-positive noise variances, or Cholesky failures.
    pub fn fit_with_variances(
        points: &[&[f64]],
        values: &[f64],
        noise_variances: &[f64],
        kernel: GpKernel,
    ) -> Result<Self> {
        let n = points.len();

        if n == 0 || values.len() != n || noise_variances.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n.max(1),
                actual: values.len().min(noise_variances.len()),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::InvalidParameter(
                "HeteroscedasticGp dimension must be >= 1",
            ));
        }

        let prior_mean = values.iter().sum::<f64>() / (n as f64);
        let mut flat = Vec::with_capacity(n * dim);
        let mut centered_y = Vec::with_capacity(n);

        for i in 0..n {
            if points[i].len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: points[i].len(),
                });
            }

            if !values[i].is_finite()
                || !noise_variances[i].is_finite()
                || noise_variances[i] <= 0.0
                || !points[i].iter().all(|v| v.is_finite())
            {
                return Err(Error::InvalidParameter(
                    "HeteroscedasticGp inputs must be finite and noise variances > 0",
                ));
            }

            flat.extend_from_slice(points[i]);
            centered_y.push(values[i] - prior_mean);
        }

        build_hetero_gp(
            dim,
            n,
            flat,
            prior_mean,
            &centered_y,
            noise_variances.to_vec(),
            kernel,
            None,
        )
    }

    /// Fit a Most-Likely Heteroscedastic GP (`MLHGP`, Kersting et al. 2007),
    /// alternating signal-GP fitting and a secondary log-noise GP trained on
    /// exact Leave-One-Out squared residuals!
    ///
    /// # Errors
    ///
    /// Rejects invalid inputs or GP factorization failures.
    pub fn fit_learned(
        points: &[&[f64]],
        values: &[f64],
        initial_kernel: GpKernel,
        options: HeteroscedasticGpOptions,
    ) -> Result<Self> {
        let n = points.len();

        if n < 3 || values.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n.max(3),
                actual: values.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0
            || !options.min_noise_variance.is_finite()
            || options.min_noise_variance <= 0.0
            || options.max_noise_variance < options.min_noise_variance
        {
            return Err(Error::InvalidParameter("invalid HeteroscedasticGpOptions"));
        }

        let fit_opts = GpFitOptions::default()
            .with_max_iters(options.mle_max_iters)
            .with_length_scale_bounds(0.02, 10.0)
            .with_optimize_noise(true, options.min_noise_variance, options.max_noise_variance);

        // 1. Initial homoscedastic MLE GP.
        let init_gp = IncrementalGp::fit_mle(
            points,
            values,
            initial_kernel,
            options.min_noise_variance.max(1e-3),
            fit_opts,
            n,
        )?;
        let signal_kernel = init_gp.kernel().clone();

        let prior_mean = values.iter().sum::<f64>() / (n as f64);
        let mut flat = Vec::with_capacity(n * dim);
        let mut centered_y = Vec::with_capacity(n);

        for i in 0..n {
            if points[i].len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: points[i].len(),
                });
            }

            flat.extend_from_slice(points[i]);
            centered_y.push(values[i] - prior_mean);
        }

        let mut noise_vars = vec![
            init_gp
                .noise_variance()
                .clamp(options.min_noise_variance, options.max_noise_variance);
            n
        ];
        let mut cur_gp = build_hetero_gp(
            dim,
            n,
            flat.clone(),
            prior_mean,
            &centered_y,
            noise_vars.clone(),
            signal_kernel.clone(),
            None,
        )?;

        let mut log_noise_gp: Option<IncrementalGp> = None;
        let mut l_inv_t = vec![0.0_f64; n * n];
        let mut k_inv = vec![0.0_f64; n * n];
        let mut log_resids = vec![0.0_f64; n];
        let mut ws = SurrogateWorkspace::with_capacity(n, dim);

        let em_iters = options.num_em_iters.max(1);

        for _ in 0..em_iters {
            // Exact GP Leave-One-Out residual: y_i - mu_{-i}(x_i) = alpha_i / (K^{-1})_{ii}!
            cur_gp.chol.compute_inverse_into(&mut l_inv_t, &mut k_inv);

            for i in 0..n {
                let kinv_ii = k_inv[i * n + i].max(1e-12);
                let loo_err = cur_gp.alpha[i] / kinv_ii;
                let r2 = (loo_err * loo_err)
                    .clamp(options.min_noise_variance, options.max_noise_variance);
                // Bias correction for log(chi^2_1) -> E[log(eps^2)] = log(sigma^2) + psi(1/2) + log(2)
                // (~ -1.27036); adding +0.6 keeps variance estimates conservative and smooth!
                log_resids[i] = r2.ln() + 0.6;
            }

            let noise_init_k = match &log_noise_gp {
                Some(prev) => prev.kernel().clone(),
                None => GpKernel::Matern52 {
                    length_scale: 0.4,
                    variance: 1.0,
                },
            };

            let ngp_opts = GpFitOptions::default()
                .with_max_iters(options.mle_max_iters.min(25))
                .with_length_scale_bounds(0.05, 10.0)
                .with_optimize_noise(false, 1e-6, 1.0);

            let fitted_ngp = IncrementalGp::fit_mle(
                points,
                &log_resids,
                noise_init_k,
                options.log_noise_gp_nugget.max(1e-2),
                ngp_opts,
                n,
            )
            .or_else(|_| {
                IncrementalGp::fit(
                    points,
                    &log_resids,
                    GpKernel::Matern52 {
                        length_scale: 0.5,
                        variance: 1.0,
                    },
                    options.log_noise_gp_nugget.max(1e-2),
                    n,
                )
            })?;

            for i in 0..n {
                let pred = fitted_ngp.predict_with_workspace(points[i], &mut ws)?;
                let est = (pred.mean + 0.5 * pred.variance.min(2.0))
                    .clamp(-30.0, 20.0)
                    .exp()
                    .clamp(options.min_noise_variance, options.max_noise_variance);
                noise_vars[i] = est;
            }

            log_noise_gp = Some(fitted_ngp);
            cur_gp = build_hetero_gp(
                dim,
                n,
                flat.clone(),
                prior_mean,
                &centered_y,
                noise_vars.clone(),
                signal_kernel.clone(),
                log_noise_gp.clone(),
            )?;
        }

        Ok(cur_gp)
    }

    /// Input dimensionality $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training observations $N$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Return `true` if empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Borrow per-observation noise variances $\sigma_i^2$.
    #[inline]
    #[must_use]
    pub fn noise_variances(&self) -> &[f64] {
        &self.noise_variances
    }

    /// Borrow the covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Predict posterior mean, epistemic variance, and input-dependent aleatoric variance at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn predict(&self, x: &[f64]) -> Result<HeteroscedasticPrediction> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.n;
        let mut k_star = vec![0.0_f64; n];
        let mut mean = self.prior_mean;

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let k = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
            k_star[i] = k;
            mean += k * self.alpha[i];
        }

        let mut v = vec![0.0_f64; n];
        self.chol.solve_lower(&k_star, &mut v)?;
        let v_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let epistemic_variance = (self.variance - v_sq).max(0.0);

        let aleatoric_variance = if let Some(ref ngp) = self.log_noise_gp {
            let mut ws = SurrogateWorkspace::with_capacity(n, d);
            let np = ngp.predict_with_workspace(x, &mut ws)?;
            (np.mean + 0.5 * np.variance.min(2.0))
                .clamp(-30.0, 20.0)
                .exp()
        } else {
            self.noise_variances.iter().sum::<f64>() / (n.max(1) as f64)
        };

        let total_variance = epistemic_variance + aleatoric_variance;

        Ok(HeteroscedasticPrediction {
            mean,
            epistemic_variance,
            aleatoric_variance,
            total_variance,
            std_dev: epistemic_variance.sqrt(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_hetero_gp(
    dim: usize,
    n: usize,
    flat: Vec<f64>,
    prior_mean: f64,
    centered_y: &[f64],
    noise_variances: Vec<f64>,
    kernel: GpKernel,
    log_noise_gp: Option<IncrementalGp>,
) -> Result<HeteroscedasticGp> {
    let family = KernelFamily::from_kernel(&kernel);
    let variance = kernel.variance();
    let inv_l2 = precompute_inv_l2(&kernel, dim);

    let mut gram = vec![0.0_f64; n * n];

    for i in 0..n {
        let pi = &flat[i * dim..(i + 1) * dim];
        gram[i * n + i] = variance + noise_variances[i];

        for j in 0..i {
            let pj = &flat[j * dim..(j + 1) * dim];
            let k = eval_kernel_fast(family, variance, &inv_l2, pi, pj);
            gram[i * n + j] = k;
            gram[j * n + i] = k;
        }
    }

    let mut chol = IncrementalCholesky::with_capacity(n);
    let mut jitter = 0.0_f64;

    for attempt in 0..6 {
        if attempt > 0 {
            let dj = if attempt == 1 { 1e-10 } else { jitter * 10.0 };

            for i in 0..n {
                gram[i * n + i] += dj;
            }

            jitter += dj;
        }

        if chol.factor_dense_in_place(n, &gram).is_ok() {
            break;
        }

        if attempt == 5 {
            return Err(Error::LinearAlgebra(
                "HeteroscedasticGp Cholesky factorization failed",
            ));
        }
    }

    let mut tmp = vec![0.0_f64; n];
    let mut alpha = vec![0.0_f64; n];
    chol.solve_spd(centered_y, &mut tmp, &mut alpha)?;

    Ok(HeteroscedasticGp {
        dim,
        n,
        kernel,
        family,
        variance,
        inv_l2,
        prior_mean,
        points: flat,
        noise_variances,
        alpha,
        chol,
        log_noise_gp,
    })
}

/// Configuration for outlier-resistant Student-$t$ GP ([`StudentTGp`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StudentTGpOptions {
    /// Student-$t$ degrees of freedom $\nu > 0$ (smaller = heavier tails; default `3.0`).
    pub df: f64,
    /// Base inlier observation noise variance $\sigma^2 > 0$ (default `1e-3`).
    pub noise_variance: f64,
    /// Maximum variational/EM scale-mixture iterations (default `30`).
    pub max_em_iters: usize,
    /// Relative convergence tolerance on latent mean vector $\hat{\mathbf{f}}$ (default `1e-6`).
    pub tol: f64,
}

impl Default for StudentTGpOptions {
    fn default() -> Self {
        Self {
            df: 3.0,
            noise_variance: 1e-3,
            max_em_iters: 30,
            tol: 1e-6,
        }
    }
}

/// Outlier-resistant Gaussian Process with Student-$t_\nu$ observation likelihood
/// solved via the guaranteed-SPD Normal-Gamma variational scale-mixture EM
/// algorithm with median/MAD robust centering.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StudentTGp {
    dim: usize,
    n: usize,
    df: f64,
    base_noise_variance: f64,
    kernel: GpKernel,
    family: KernelFamily,
    variance: f64,
    inv_l2: Vec<f64>,
    prior_mean: f64,
    points: Vec<f64>,
    /// Posterior precision weights $\lambda_i = \mathbb{E}[\tau_i] \in (0, (\nu+1)/\nu]$
    /// (tiny $\lambda_i \ll 1$ automatically down-weights extreme outliers!).
    weights: Vec<f64>,
    alpha: Vec<f64>,
    chol: IncrementalCholesky,
}

impl StudentTGp {
    /// Fit an outlier-resistant [`StudentTGp`] to `(points, values)`.
    ///
    /// # Errors
    ///
    /// Rejects invalid inputs, non-positive `df`/`noise_variance`, or Cholesky failures.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        options: StudentTGpOptions,
    ) -> Result<Self> {
        let n = points.len();

        if n == 0 || values.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n.max(1),
                actual: values.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0
            || !options.df.is_finite()
            || options.df <= 0.0
            || !options.noise_variance.is_finite()
            || options.noise_variance <= 0.0
            || options.max_em_iters == 0
        {
            return Err(Error::InvalidParameter("invalid StudentTGpOptions"));
        }

        let mut flat = Vec::with_capacity(n * dim);

        for i in 0..n {
            if points[i].len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: points[i].len(),
                });
            }

            if !values[i].is_finite() || !points[i].iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }

            flat.extend_from_slice(points[i]);
        }

        // Robust median centering so 100-sigma outliers cannot corrupt prior_mean!
        let prior_mean = median(values);
        let centered_y: Vec<f64> = values.iter().map(|&y| y - prior_mean).collect();
        let mad_scale = (1.4826 * median_abs_dev(&centered_y)).max(options.noise_variance.sqrt());

        let family = KernelFamily::from_kernel(&kernel);
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(&kernel, dim);

        // Precompute pure prior Gram K (n x n) once.
        let mut k_prior = vec![0.0_f64; n * n];

        for i in 0..n {
            let pi = &flat[i * dim..(i + 1) * dim];
            k_prior[i * n + i] = variance;

            for j in 0..i {
                let pj = &flat[j * dim..(j + 1) * dim];
                let k = eval_kernel_fast(family, variance, &inv_l2, pi, pj);
                k_prior[i * n + j] = k;
                k_prior[j * n + i] = k;
            }
        }

        // Initialize precision weights smoothly from MAD-standardized residuals so massive
        // outliers start strongly down-weighted on EM iteration 0!
        let nu = options.df;
        let mut weights = vec![1.0_f64; n];

        for i in 0..n {
            let z = centered_y[i] / (2.0 * mad_scale).max(1e-12);
            weights[i] = ((nu + 1.0) / (nu + z * z)).clamp(1e-8, (nu + 1.0) / nu);
        }

        let mut gram = vec![0.0_f64; n * n];
        let mut chol = IncrementalCholesky::with_capacity(n);
        let mut tmp = vec![0.0_f64; n];
        let mut alpha = vec![0.0_f64; n];
        let mut f_hat = vec![0.0_f64; n];
        let mut f_prev = vec![0.0_f64; n];
        let mut l_inv_t = vec![0.0_f64; n * n];
        let mut k_inv = vec![0.0_f64; n * n];

        for _iter in 0..options.max_em_iters {
            // M-step: assemble K + diag(sigma^2 / lambda_i) and factor via Cholesky.
            gram.copy_from_slice(&k_prior);

            for i in 0..n {
                let eff_noise = (options.noise_variance / weights[i]).min(1e12);
                gram[i * n + i] += eff_noise;
            }

            let mut jitter = 0.0_f64;

            for attempt in 0..5 {
                if attempt > 0 {
                    let dj = if attempt == 1 { 1e-10 } else { jitter * 10.0 };

                    for i in 0..n {
                        gram[i * n + i] += dj;
                    }

                    jitter += dj;
                }

                if chol.factor_dense_in_place(n, &gram).is_ok() {
                    break;
                }

                if attempt == 4 {
                    return Err(Error::LinearAlgebra(
                        "StudentTGp Cholesky factorization failed",
                    ));
                }
            }

            chol.solve_spd(&centered_y, &mut tmp, &mut alpha)?;
            chol.compute_inverse_into(&mut l_inv_t, &mut k_inv);

            // Posterior latent mean f_hat_i = y_i - eff_noise_i * alpha_i
            // Posterior latent variance v_hat_i = eff_noise_i - eff_noise_i^2 * (K_tilde^{-1})_{ii}
            let mut max_delta = 0.0_f64;
            let mut f_scale = 1.0_f64;

            for i in 0..n {
                let eff_noise = (options.noise_variance / weights[i]).min(1e12);
                let fi = centered_y[i] - eff_noise * alpha[i];
                let vi = (eff_noise - eff_noise * eff_noise * k_inv[i * n + i]).max(0.0);

                max_delta = max_delta.max((fi - f_hat[i]).abs());
                f_scale = f_scale.max(fi.abs());
                f_prev[i] = f_hat[i];
                f_hat[i] = fi;

                // Variational E-step: E[lambda_i] = (nu + 1) / (nu + ((y_i - f_i)^2 + v_i) / sigma^2).
                let resid = centered_y[i] - fi;
                let expected_sq = resid * resid + vi;
                weights[i] =
                    ((nu + 1.0) / (nu + expected_sq / options.noise_variance)).clamp(1e-10, 1e6);
            }

            if max_delta <= options.tol * f_scale {
                break;
            }
        }

        Ok(Self {
            dim,
            n,
            df: options.df,
            base_noise_variance: options.noise_variance,
            kernel,
            family,
            variance,
            inv_l2,
            prior_mean,
            points: flat,
            weights,
            alpha,
            chol,
        })
    }

    /// Input dimensionality $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training observations $N$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Return `true` if empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Student-$t$ degrees of freedom $\nu$.
    #[inline]
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Base inlier observation noise variance $\sigma^2$.
    #[inline]
    #[must_use]
    pub const fn base_noise_variance(&self) -> f64 {
        self.base_noise_variance
    }

    /// Learned variational precision weights $\lambda_i$ (`<< 1` for detected outliers).
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Borrow the covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Predict outlier-robust latent posterior mean and variance at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn predict(&self, x: &[f64]) -> Result<GpPrediction> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.n;
        let mut k_star = vec![0.0_f64; n];
        let mut mean = self.prior_mean;

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let k = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
            k_star[i] = k;
            mean += k * self.alpha[i];
        }

        let mut v = vec![0.0_f64; n];
        self.chol.solve_lower(&k_star, &mut v)?;
        let v_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.variance - v_sq).max(0.0);

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict outlier-robust latent posterior mean, variance, and exact spatial gradients at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.n;
        let mut k_star = vec![0.0_f64; n];
        let mut dk_star = vec![0.0_f64; n * d];
        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let gk = &mut dk_star[i * d..(i + 1) * d];
            let k =
                eval_kernel_with_grad_a_fast(self.family, self.variance, &self.inv_l2, x, pi, gk);
            k_star[i] = k;
            let ai = self.alpha[i];
            mean += k * ai;

            for axis in 0..d {
                mean_grad[axis] += gk[axis] * ai;
            }
        }

        let mut v = vec![0.0_f64; n];
        let mut kinv_k = vec![0.0_f64; n];
        self.chol.solve_lower(&k_star, &mut v)?;
        self.chol.solve_upper_t(&v, &mut kinv_k)?;

        let v_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.variance - v_sq).max(0.0);

        let mut variance_grad = vec![0.0_f64; d];

        for i in 0..n {
            let coeff = -2.0 * kinv_k[i];
            let gk = &dk_star[i * d..(i + 1) * d];

            for axis in 0..d {
                variance_grad[axis] += coeff * gk[axis];
            }
        }

        Ok(GpPredictionWithGradient {
            mean,
            variance,
            std_dev: variance.sqrt(),
            mean_grad,
            variance_grad,
        })
    }
}

fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }

    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;

    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn median_abs_dev(centered: &[f64]) -> f64 {
    let abs_vals: Vec<f64> = centered.iter().map(|v| v.abs()).collect();
    median(&abs_vals)
}
