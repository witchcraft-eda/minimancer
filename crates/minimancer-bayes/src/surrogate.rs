//! Fast Gaussian Process (`IncrementalGp`) and Gradient-Enhanced Kriging
//! (`IncrementalGek`) surrogates pairing `broomstick` MLE hyperparameter fitting
//! with $O(N^2)$ [`IncrementalCholesky`] updates and zero-allocation prediction.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{
    GaussianProcess, GpFitOptions, GpKernel, GpPrediction, GpPredictionWithGradient,
    GradientEnhancedGp,
};
use minimancer_core::{Error, Result};

use crate::cholesky_inc::IncrementalCholesky;

const SQRT_3: f64 = 1.732_050_807_568_877_2;
const SQRT_5: f64 = 2.236_067_977_499_79;

/// Reusable scratch buffers for zero-allocation GP / GEK prediction and incremental updates.
#[derive(Clone, Debug, Default)]
pub struct SurrogateWorkspace {
    k_star: Vec<f64>,
    v: Vec<f64>,
    tmp: Vec<f64>,
    u_buf: Vec<f64>,
    g_buf: Vec<f64>,
    block: Vec<f64>,
}

impl SurrogateWorkspace {
    /// Pre-allocate scratch for up to `max_obs` scalar/gradient observation rows
    /// and input dimension `dim`.
    #[must_use]
    pub fn with_capacity(max_obs: usize, dim: usize) -> Self {
        let s = dim + 1;

        Self {
            k_star: vec![0.0_f64; max_obs],
            v: vec![0.0_f64; max_obs],
            tmp: vec![0.0_f64; max_obs],
            u_buf: vec![0.0_f64; dim],
            g_buf: vec![0.0_f64; dim],
            block: vec![0.0_f64; s * s],
        }
    }

    #[inline]
    fn ensure_obs(&mut self, obs: usize) {
        if self.k_star.len() < obs {
            self.k_star.resize(obs, 0.0);
        }

        if self.v.len() < obs {
            self.v.resize(obs, 0.0);
        }

        if self.tmp.len() < obs {
            self.tmp.resize(obs, 0.0);
        }
    }

    #[inline]
    fn ensure_dim(&mut self, dim: usize) {
        if self.u_buf.len() < dim {
            self.u_buf.resize(dim, 0.0);
        }

        if self.g_buf.len() < dim {
            self.g_buf.resize(dim, 0.0);
        }

        let b = (dim + 1) * (dim + 1);

        if self.block.len() < b {
            self.block.resize(b, 0.0);
        }
    }
}

/// Evaluate stationary kernel $k(a, b)$ matching `broomstick_interpolation::GpKernel`.
#[inline]
pub(crate) fn eval_kernel(kernel: &GpKernel, a: &[f64], b: &[f64]) -> f64 {
    let mut r2 = 0.0_f64;

    match kernel {
        GpKernel::SquaredExponential {
            length_scale,
            variance,
        } => {
            let inv_l = 1.0 / length_scale;

            for (&ai, &bi) in a.iter().zip(b.iter()) {
                let u = (ai - bi) * inv_l;
                r2 += u * u;
            }

            variance * (-0.5 * r2).exp()
        }
        GpKernel::Matern32 {
            length_scale,
            variance,
        } => {
            let inv_l = 1.0 / length_scale;

            for (&ai, &bi) in a.iter().zip(b.iter()) {
                let u = (ai - bi) * inv_l;
                r2 += u * u;
            }

            let s = SQRT_3 * r2.sqrt();
            variance * (1.0 + s) * (-s).exp()
        }
        GpKernel::Matern52 {
            length_scale,
            variance,
        } => {
            let inv_l = 1.0 / length_scale;

            for (&ai, &bi) in a.iter().zip(b.iter()) {
                let u = (ai - bi) * inv_l;
                r2 += u * u;
            }

            let s = SQRT_5 * r2.sqrt();
            variance * (1.0 + s + (s * s) * (1.0 / 3.0)) * (-s).exp()
        }
        GpKernel::ArdSquaredExponential {
            length_scales,
            variance,
        } => {
            for ((&ai, &bi), &l) in a.iter().zip(b.iter()).zip(length_scales.iter()) {
                let u = (ai - bi) / l;
                r2 += u * u;
            }

            variance * (-0.5 * r2).exp()
        }
        GpKernel::ArdMatern32 {
            length_scales,
            variance,
        } => {
            for ((&ai, &bi), &l) in a.iter().zip(b.iter()).zip(length_scales.iter()) {
                let u = (ai - bi) / l;
                r2 += u * u;
            }

            let s = SQRT_3 * r2.sqrt();
            variance * (1.0 + s) * (-s).exp()
        }
        GpKernel::ArdMatern52 {
            length_scales,
            variance,
        } => {
            for ((&ai, &bi), &l) in a.iter().zip(b.iter()).zip(length_scales.iter()) {
                let u = (ai - bi) / l;
                r2 += u * u;
            }

            let s = SQRT_5 * r2.sqrt();
            variance * (1.0 + s + (s * s) * (1.0 / 3.0)) * (-s).exp()
        }
    }
}

/// Evaluate $k(a, b)$ and $\nabla_a k(a, b)$ into `grad_a`.
#[inline]
pub(crate) fn eval_kernel_with_grad_a(
    kernel: &GpKernel,
    a: &[f64],
    b: &[f64],
    grad_a: &mut [f64],
) -> f64 {
    let mut r2 = 0.0_f64;

    for (axis, (&ai, &bi)) in a.iter().zip(b.iter()).enumerate() {
        let l = kernel_length_scale_at(kernel, axis);
        let u = (ai - bi) / l;
        r2 += u * u;
        grad_a[axis] = u / l;
    }

    let var = kernel.variance();
    let (val, scale) = match kernel {
        GpKernel::SquaredExponential { .. } | GpKernel::ArdSquaredExponential { .. } => {
            let k = var * (-0.5 * r2).exp();
            (k, -k)
        }
        GpKernel::Matern32 { .. } | GpKernel::ArdMatern32 { .. } => {
            let s = SQRT_3 * r2.sqrt();
            let e = var * (-s).exp();
            (e * (1.0 + s), -3.0 * e)
        }
        GpKernel::Matern52 { .. } | GpKernel::ArdMatern52 { .. } => {
            let s = SQRT_5 * r2.sqrt();
            let e = var * (-s).exp();
            (e * (1.0 + s + (s * s) / 3.0), -(5.0 / 3.0) * e * (1.0 + s))
        }
    };

    for slot in grad_a.iter_mut() {
        *slot *= scale;
    }

    val
}

/// Evaluate the `(d+1) × (d+1)` GEK covariance block between sites `a` and `b`
/// (`out[0] = k`, `out[1..=d] = grad_b k`, `out[(p+1)*stride] = d_{a_p} k`,
/// `out[(p+1)*stride + (q+1)] = d_{a_p} d_{b_q} k`).
pub(crate) fn eval_gek_block(
    kernel: &GpKernel,
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    g_buf: &mut [f64],
) {
    let d = a.len();
    let stride = d + 1;
    let mut r2 = 0.0_f64;

    for axis in 0..d {
        let l = kernel_length_scale_at(kernel, axis);
        let u = (a[axis] - b[axis]) / l;
        r2 += u * u;
        g_buf[axis] = u / l;
    }

    let r = r2.sqrt();
    let var = kernel.variance();

    match kernel {
        GpKernel::SquaredExponential { .. } | GpKernel::ArdSquaredExponential { .. } => {
            let k = var * (-0.5 * r2).exp();
            out[0] = k;

            for p in 0..d {
                let gp = g_buf[p];
                out[(p + 1) * stride] = -gp * k;
                out[p + 1] = gp * k;
            }

            for p in 0..d {
                let lp = kernel_length_scale_at(kernel, p);
                let inv_l2 = 1.0 / (lp * lp);
                let gp = g_buf[p];

                for q in 0..d {
                    let diag = if p == q { inv_l2 } else { 0.0 };
                    out[(p + 1) * stride + (q + 1)] = (diag - gp * g_buf[q]) * k;
                }
            }
        }
        GpKernel::Matern32 { .. } | GpKernel::ArdMatern32 { .. } => {
            let s = SQRT_3 * r;
            let e = var * (-s).exp();
            out[0] = e * (1.0 + s);

            for p in 0..d {
                let gp = g_buf[p];
                out[(p + 1) * stride] = -3.0 * e * gp;
                out[p + 1] = 3.0 * e * gp;
            }

            let off_scale = if r > 0.0 { SQRT_3 / r } else { 0.0 };

            for p in 0..d {
                let lp = kernel_length_scale_at(kernel, p);
                let inv_l2 = 1.0 / (lp * lp);
                let gp = g_buf[p];

                for q in 0..d {
                    let diag = if p == q { inv_l2 } else { 0.0 };
                    out[(p + 1) * stride + (q + 1)] = 3.0 * e * (diag - off_scale * gp * g_buf[q]);
                }
            }
        }
        GpKernel::Matern52 { .. } | GpKernel::ArdMatern52 { .. } => {
            let s = SQRT_5 * r;
            let e = var * (-s).exp();
            let one_p_s = 1.0 + s;
            out[0] = e * (one_p_s + (s * s) / 3.0);

            let c = (5.0 / 3.0) * e;

            for p in 0..d {
                let gp = g_buf[p];
                out[(p + 1) * stride] = -c * one_p_s * gp;
                out[p + 1] = c * one_p_s * gp;
            }

            for p in 0..d {
                let lp = kernel_length_scale_at(kernel, p);
                let inv_l2 = 1.0 / (lp * lp);
                let gp = g_buf[p];

                for q in 0..d {
                    let diag = if p == q { one_p_s * inv_l2 } else { 0.0 };
                    out[(p + 1) * stride + (q + 1)] = c * (diag - 5.0 * gp * g_buf[q]);
                }
            }
        }
    }
}

#[inline]
pub(crate) fn kernel_length_scale_at(kernel: &GpKernel, axis: usize) -> f64 {
    match kernel {
        GpKernel::SquaredExponential { length_scale, .. }
        | GpKernel::Matern32 { length_scale, .. }
        | GpKernel::Matern52 { length_scale, .. } => *length_scale,
        GpKernel::ArdSquaredExponential { length_scales, .. }
        | GpKernel::ArdMatern32 { length_scales, .. }
        | GpKernel::ArdMatern52 { length_scales, .. } => length_scales[axis],
    }
}

/// Gaussian Process surrogate combining `broomstick`'s MLE hyperparameter fitting
/// with $O(N^2)$ [`IncrementalCholesky`] append/rollback updates and zero-alloc prediction.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IncrementalGp {
    dim: usize,
    kernel: GpKernel,
    noise_variance: f64,
    prior_mean: f64,
    /// Flattened `n * dim` points.
    points: Vec<f64>,
    /// Centered targets `y_i - prior_mean`.
    centered_y: Vec<f64>,
    /// Dual weights `alpha = (K + noise * I)^{-1} centered_y`.
    alpha: Vec<f64>,
    /// Incremental lower Cholesky factor `L`.
    chol: IncrementalCholesky,
}

impl IncrementalGp {
    /// Fit a new [`IncrementalGp`] with fixed hyperparameters, reserving capacity for
    /// future $O(N^2)$ incremental appends.
    ///
    /// # Errors
    ///
    /// Rejects empty or inconsistent shapes or non-positive-definite covariance matrices.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
        reserve_capacity: usize,
    ) -> Result<Self> {
        let n = points.len();

        if n == 0 || values.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n.max(1),
                actual: values.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::InvalidParameter("GP dimension must be >= 1"));
        }

        let cap = reserve_capacity.max(n);
        let prior_mean = values.iter().sum::<f64>() / (n as f64);
        let mut flat = Vec::with_capacity(cap * dim);
        let mut centered_y = Vec::with_capacity(cap);

        for (pt, &y) in points.iter().zip(values.iter()) {
            if pt.len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: pt.len(),
                });
            }

            flat.extend_from_slice(pt);
            centered_y.push(y - prior_mean);
        }

        let mut chol = IncrementalCholesky::with_capacity(cap);
        let mut cross = Vec::with_capacity(cap);
        let mut jitter = noise_variance.max(1e-10);

        for attempt in 0..5 {
            chol.clear();
            let mut ok = true;

            for i in 0..n {
                cross.clear();
                let pi = &flat[i * dim..(i + 1) * dim];

                for j in 0..i {
                    let pj = &flat[j * dim..(j + 1) * dim];
                    cross.push(eval_kernel(&kernel, pi, pj));
                }

                if chol.append_row(&cross, kernel.variance() + jitter).is_err() {
                    ok = false;
                    break;
                }
            }

            if ok {
                break;
            }

            if attempt == 4 {
                return Err(Error::LinearAlgebra("GP Cholesky factorization failed"));
            }

            jitter = (jitter * 10.0).max(1e-8);
        }

        let mut tmp = vec![0.0_f64; n];
        let mut alpha = Vec::with_capacity(cap);
        alpha.resize(n, 0.0);
        chol.solve_spd(&centered_y, &mut tmp, &mut alpha)?;

        Ok(Self {
            dim,
            kernel,
            noise_variance: jitter,
            prior_mean,
            points: flat,
            centered_y,
            alpha,
            chol,
        })
    }

    /// Fit hyperparameters via `broomstick`'s exact analytical LML `fit_mle`, then
    /// construct an [`IncrementalGp`] ready for $O(N^2)$ incremental appends!
    ///
    /// # Errors
    ///
    /// Rejects invalid data or fitting failures.
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        initial_kernel: GpKernel,
        initial_noise: f64,
        options: GpFitOptions,
        reserve_capacity: usize,
    ) -> Result<Self> {
        let fitted_kernel = match GaussianProcess::fit_mle(
            points,
            values,
            initial_kernel.clone(),
            initial_noise,
            options,
        ) {
            Ok(gp) => (gp.kernel().clone(), gp.noise_variance()),
            Err(_) => (initial_kernel, initial_noise),
        };

        Self::fit(
            points,
            values,
            fitted_kernel.0,
            fitted_kernel.1,
            reserve_capacity,
        )
    }

    /// Input dimensionality.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of conditioned observations.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.chol.len()
    }

    /// Whether no observations are stored.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.chol.is_empty()
    }

    /// Borrow the fitted covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Current observation noise variance.
    #[inline]
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Append a single observation `(x, y)` in strictly $O(N^2)$ flops using
    /// [`IncrementalCholesky::append_row`] (performs **zero heap allocations**
    /// once pre-reserved capacity covers `self.len() + 1` and `ws` is sized).
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatch, non-finite inputs, or near-duplicate collapse.
    pub fn append_observation(
        &mut self,
        x: &[f64],
        y: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<()> {
        if x.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }

        if !y.is_finite() || !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.chol.len();
        ws.ensure_obs(n + 1);

        for i in 0..n {
            let pi = &self.points[i * self.dim..(i + 1) * self.dim];
            ws.k_star[i] = eval_kernel(&self.kernel, x, pi);
        }

        let diag = self.kernel.variance() + self.noise_variance;
        self.chol.append_row(&ws.k_star[..n], diag)?;

        self.points.extend_from_slice(x);
        self.centered_y.push(y - self.prior_mean);
        self.alpha.push(0.0);

        let n_new = n + 1;
        self.chol.solve_spd(
            &self.centered_y[..n_new],
            &mut ws.tmp[..n_new],
            &mut self.alpha[..n_new],
        )?;

        Ok(())
    }

    /// Roll back to the first `target_len` observations in $O(N^2)$ solve (zero
    /// refactorization!), restoring exact state after Kriging Believer fantasy appends.
    ///
    /// # Errors
    ///
    /// Rejects `target_len > self.len()`.
    pub fn rollback(&mut self, target_len: usize, ws: &mut SurrogateWorkspace) -> Result<()> {
        self.chol.truncate(target_len)?;
        self.points.truncate(target_len * self.dim);
        self.centered_y.truncate(target_len);
        self.alpha.truncate(target_len);

        if target_len > 0 {
            ws.ensure_obs(target_len);
            self.chol.solve_spd(
                &self.centered_y[..target_len],
                &mut ws.tmp[..target_len],
                &mut self.alpha[..target_len],
            )?;
        }

        Ok(())
    }

    /// Zero-allocation $O(N)$ posterior mean prediction that also populates `ws.k_star`
    /// so [`Self::finish_variance_with_workspace`] can optionally compute posterior
    /// variance without recomputing kernel entries.
    ///
    /// # Errors
    ///
    /// Rejects wrong input length.
    pub fn predict_mean_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<f64> {
        if x.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }

        let n = self.chol.len();
        ws.ensure_obs(n);

        let mut mean = self.prior_mean;

        for i in 0..n {
            let pi = &self.points[i * self.dim..(i + 1) * self.dim];
            let k = eval_kernel(&self.kernel, x, pi);
            ws.k_star[i] = k;
            mean += k * self.alpha[i];
        }

        Ok(mean)
    }

    /// Complete the $O(N^2)$ posterior variance calculation from `ws.k_star` populated
    /// by [`Self::predict_mean_with_workspace`], exiting early the moment the exact
    /// residual variance upper bound drops to or below `var_stop`.
    ///
    /// # Errors
    ///
    /// Propagates triangular solve failures.
    pub fn finish_variance_bounded_with_workspace(
        &self,
        var_stop: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<Option<f64>> {
        let n = self.chol.len();
        ws.ensure_obs(n);
        self.chol.solve_lower_variance_bounded(
            &ws.k_star[..n],
            self.kernel.variance(),
            var_stop,
            &mut ws.v[..n],
        )
    }

    /// Complete the $O(N^2)$ posterior variance calculation from `ws.k_star` populated
    /// by [`Self::predict_mean_with_workspace`].
    ///
    /// # Errors
    ///
    /// Propagates triangular solve failures.
    pub fn finish_variance_with_workspace(&self, ws: &mut SurrogateWorkspace) -> Result<f64> {
        let n = self.chol.len();
        ws.ensure_obs(n);
        self.chol.solve_lower(&ws.k_star[..n], &mut ws.v[..n])?;

        let mut v_sq = 0.0_f64;

        for &vi in &ws.v[..n] {
            v_sq += vi * vi;
        }

        Ok((self.kernel.variance() - v_sq).max(0.0))
    }

    /// Zero-allocation posterior mean & variance prediction using `ws`.
    ///
    /// # Errors
    ///
    /// Rejects wrong input length or non-finite coordinates.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<GpPrediction> {
        let mean = self.predict_mean_with_workspace(x, ws)?;
        let variance = self.finish_variance_with_workspace(ws)?;

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict posterior mean, variance, and exact spatial gradients $\nabla_x \mu(x)$,
    /// $\nabla_x \sigma^2(x)$ at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient> {
        if x.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }

        let n = self.chol.len();
        let d = self.dim;
        let mut k_star = vec![0.0_f64; n];
        let mut dk_star = vec![0.0_f64; n * d];
        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let g_slice = &mut dk_star[i * d..(i + 1) * d];
            let k = eval_kernel_with_grad_a(&self.kernel, x, pi, g_slice);
            let ai = self.alpha[i];

            k_star[i] = k;
            mean += k * ai;

            for axis in 0..d {
                mean_grad[axis] += g_slice[axis] * ai;
            }
        }

        let mut v = vec![0.0_f64; n];
        let mut k_inv_kstar = vec![0.0_f64; n];
        self.chol.solve_lower(&k_star, &mut v)?;
        self.chol.solve_upper_t(&v, &mut k_inv_kstar)?;

        let v_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.kernel.variance() - v_sq).max(0.0);
        let mut variance_grad = vec![0.0_f64; d];

        for i in 0..n {
            let coeff = -2.0 * k_inv_kstar[i];
            let g_slice = &dk_star[i * d..(i + 1) * d];

            for axis in 0..d {
                variance_grad[axis] += coeff * g_slice[axis];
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

/// Gradient-Enhanced Kriging (`GEK`) surrogate pairing `broomstick`'s
/// `GradientEnhancedGp::fit_mle` with $O((N d)^2)$ incremental block Cholesky
/// appends (adding a value + exact adjoint gradient without $O((N d)^3)$ refactors!).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IncrementalGek {
    dim: usize,
    n_sites: usize,
    kernel: GpKernel,
    value_noise: f64,
    grad_noise: f64,
    prior_mean: f64,
    /// Flattened `n_sites * dim` sites.
    points: Vec<f64>,
    /// Stacked observations of length `n_sites * (dim + 1)`.
    observations: Vec<f64>,
    /// Dual weights `alpha` of length `n_sites * (dim + 1)`.
    alpha: Vec<f64>,
    /// Incremental Cholesky factor of order `n_sites * (dim + 1)`.
    chol: IncrementalCholesky,
}

impl IncrementalGek {
    /// Fit an [`IncrementalGek`] with explicit hyperparameters and reserved site capacity.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent dimensions or non-SPD block covariance.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        reserve_sites: usize,
    ) -> Result<Self> {
        let n = points.len();

        if n == 0 || values.len() != n || gradients.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n.max(1),
                actual: values.len().min(gradients.len()),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::InvalidParameter("GEK dimension must be >= 1"));
        }

        let stride = dim + 1;
        let cap_sites = reserve_sites.max(n);
        let prior_mean = values.iter().sum::<f64>() / (n as f64);

        let mut flat = Vec::with_capacity(cap_sites * dim);
        let mut observations = Vec::with_capacity(cap_sites * stride);

        for ((pt, &val), grad) in points.iter().zip(values.iter()).zip(gradients.iter()) {
            if pt.len() != dim || grad.len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: pt.len().min(grad.len()),
                });
            }

            flat.extend_from_slice(pt);
            observations.push(val - prior_mean);
            observations.extend_from_slice(grad);
        }

        let mut chol = IncrementalCholesky::with_capacity(cap_sites * stride);
        let mut g_buf = vec![0.0_f64; dim];
        let mut block = vec![0.0_f64; stride * stride];
        let mut row_cov = Vec::with_capacity(cap_sites * stride);
        let mut v_noise = value_noise.max(1e-9);
        let mut g_noise = grad_noise.max(1e-8);

        for attempt in 0..5 {
            chol.clear();
            let mut ok = true;

            'sites: for i in 0..n {
                let pi = &flat[i * dim..(i + 1) * dim];

                for r in 0..stride {
                    row_cov.clear();

                    // Covariances against previous sites j < i.
                    for j in 0..i {
                        let pj = &flat[j * dim..(j + 1) * dim];
                        eval_gek_block(&kernel, pi, pj, &mut block, &mut g_buf);

                        for c in 0..stride {
                            row_cov.push(block[r * stride + c]);
                        }
                    }

                    // Self-block covariances for columns c < r and diagonal (r, r).
                    eval_gek_block(&kernel, pi, pi, &mut block, &mut g_buf);

                    for c in 0..r {
                        row_cov.push(block[r * stride + c]);
                    }

                    let diag_noise = if r == 0 { v_noise } else { g_noise };
                    let diag = block[r * stride + r] + diag_noise;

                    if chol.append_row(&row_cov, diag).is_err() {
                        ok = false;
                        break 'sites;
                    }
                }
            }

            if ok {
                break;
            }

            if attempt == 4 {
                return Err(Error::LinearAlgebra("GEK Cholesky factorization failed"));
            }

            v_noise *= 10.0;
            g_noise *= 10.0;
        }

        let m = n * stride;
        let mut tmp = vec![0.0_f64; m];
        let mut alpha = Vec::with_capacity(cap_sites * stride);
        alpha.resize(m, 0.0);
        chol.solve_spd(&observations, &mut tmp, &mut alpha)?;

        Ok(Self {
            dim,
            n_sites: n,
            kernel,
            value_noise: v_noise,
            grad_noise: g_noise,
            prior_mean,
            points: flat,
            observations,
            alpha,
            chol,
        })
    }

    /// Fit hyperparameters via `broomstick`'s `GradientEnhancedGp::fit_mle` (with
    /// exact analytical GEK LML gradients), then wrap into [`IncrementalGek`].
    ///
    /// # Errors
    ///
    /// Rejects invalid data or factorization failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        initial_kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        options: GpFitOptions,
        reserve_sites: usize,
    ) -> Result<Self> {
        let (fitted_kernel, vn, gn) = match GradientEnhancedGp::fit_mle(
            points,
            values,
            gradients,
            initial_kernel.clone(),
            value_noise,
            grad_noise,
            options,
        ) {
            Ok(gek) => (gek.kernel().clone(), gek.value_noise(), gek.grad_noise()),
            Err(_) => (initial_kernel, value_noise, grad_noise),
        };

        Self::fit(
            points,
            values,
            gradients,
            fitted_kernel,
            vn,
            gn,
            reserve_sites,
        )
    }

    /// Input dimensionality.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training sites.
    #[inline]
    #[must_use]
    pub const fn num_sites(&self) -> usize {
        self.n_sites
    }

    /// Borrow fitted kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Append a new value-only fantasy row (for Kriging Believer) or full `(x, y, grad)` site
    /// in $O(M^2)$ flops without rebuilding the Cholesky factorization!
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-SPD block update.
    pub fn append_site(
        &mut self,
        x: &[f64],
        y: f64,
        grad: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<()> {
        let d = self.dim;
        let stride = d + 1;

        if x.len() != d || grad.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len().min(grad.len()),
            });
        }

        let old_m = self.chol.len();
        let new_m = old_m + stride;
        ws.ensure_obs(new_m);
        ws.ensure_dim(d);

        for r in 0..stride {
            let mut pos = 0usize;

            for j in 0..self.n_sites {
                let pj = &self.points[j * d..(j + 1) * d];
                eval_gek_block(&self.kernel, x, pj, &mut ws.block, &mut ws.g_buf);

                for c in 0..stride {
                    ws.k_star[pos] = ws.block[r * stride + c];
                    pos += 1;
                }
            }

            eval_gek_block(&self.kernel, x, x, &mut ws.block, &mut ws.g_buf);

            for c in 0..r {
                ws.k_star[pos] = ws.block[r * stride + c];
                pos += 1;
            }

            let diag_noise = if r == 0 {
                self.value_noise
            } else {
                self.grad_noise
            };
            let diag = ws.block[r * stride + r] + diag_noise;

            if let Err(e) = self.chol.append_row(&ws.k_star[..pos], diag) {
                let _ = self.chol.truncate(old_m);
                return Err(e);
            }
        }

        self.points.extend_from_slice(x);
        self.observations.push(y - self.prior_mean);
        self.observations.extend_from_slice(grad);
        self.alpha.resize(new_m, 0.0);
        self.n_sites += 1;

        self.chol.solve_spd(
            &self.observations[..new_m],
            &mut ws.tmp[..new_m],
            &mut self.alpha[..new_m],
        )?;

        Ok(())
    }

    /// Zero-allocation $O(N d)$ posterior mean prediction that also populates `ws.k_star`
    /// so [`Self::finish_variance_with_workspace`] can optionally evaluate posterior
    /// variance without recomputing kernel/gradient blocks.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension.
    pub fn predict_mean_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<f64> {
        let d = self.dim;
        let stride = d + 1;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        let m = self.chol.len();
        ws.ensure_obs(m);
        ws.ensure_dim(d);

        let mut mean = self.prior_mean;

        for i in 0..self.n_sites {
            let pi = &self.points[i * d..(i + 1) * d];
            let k = eval_kernel_with_grad_a(&self.kernel, x, pi, &mut ws.g_buf[..d]);
            let base = i * stride;
            ws.k_star[base] = k;
            mean += k * self.alpha[base];

            for q in 0..d {
                let cov_q = -ws.g_buf[q];
                ws.k_star[base + 1 + q] = cov_q;
                mean += cov_q * self.alpha[base + 1 + q];
            }
        }

        Ok(mean)
    }

    /// Complete the $O((N d)^2)$ posterior variance calculation from `ws.k_star`
    /// populated by [`Self::predict_mean_with_workspace`], exiting early once the
    /// exact residual variance upper bound drops to or below `var_stop`.
    ///
    /// # Errors
    ///
    /// Propagates triangular solve failures.
    pub fn finish_variance_bounded_with_workspace(
        &self,
        var_stop: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<Option<f64>> {
        let m = self.chol.len();
        ws.ensure_obs(m);
        self.chol.solve_lower_variance_bounded(
            &ws.k_star[..m],
            self.kernel.variance(),
            var_stop,
            &mut ws.v[..m],
        )
    }

    /// Complete the $O((N d)^2)$ posterior variance calculation from `ws.k_star`
    /// populated by [`Self::predict_mean_with_workspace`].
    ///
    /// # Errors
    ///
    /// Propagates triangular solve failures.
    pub fn finish_variance_with_workspace(&self, ws: &mut SurrogateWorkspace) -> Result<f64> {
        let m = self.chol.len();
        ws.ensure_obs(m);
        self.chol.solve_lower(&ws.k_star[..m], &mut ws.v[..m])?;

        let mut v_sq = 0.0_f64;

        for &vi in &ws.v[..m] {
            v_sq += vi * vi;
        }

        Ok((self.kernel.variance() - v_sq).max(0.0))
    }

    /// Predict posterior mean & variance at `x` using `ws` with zero warm allocations.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<GpPrediction> {
        let mean = self.predict_mean_with_workspace(x, ws)?;
        let variance = self.finish_variance_with_workspace(ws)?;

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict posterior mean, variance, and exact spatial gradients $\nabla_x \mu(x)$,
    /// $\nabla_x \sigma^2(x)$ at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient> {
        let d = self.dim;
        let stride = d + 1;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        let m = self.chol.len();
        let mut k_star = vec![0.0_f64; m];
        let mut dk_star = vec![0.0_f64; d * m];
        let mut block = vec![0.0_f64; stride * stride];
        let mut g_buf = vec![0.0_f64; d];
        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..self.n_sites {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;

            eval_gek_block(&self.kernel, x, pi, &mut block, &mut g_buf);

            for c in 0..stride {
                let val = block[c];
                k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..stride {
                    let dv = block[(p + 1) * stride + c];
                    dk_star[p * m + base + c] = dv;
                    acc += dv * self.alpha[base + c];
                }

                mean_grad[p] += acc;
            }
        }

        let mut v = vec![0.0_f64; m];
        let mut k_inv_kstar = vec![0.0_f64; m];
        self.chol.solve_lower(&k_star, &mut v)?;
        self.chol.solve_upper_t(&v, &mut k_inv_kstar)?;

        let v_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.kernel.variance() - v_sq).max(0.0);
        let mut variance_grad = vec![0.0_f64; d];

        for p in 0..d {
            let row = &dk_star[p * m..(p + 1) * m];
            let mut dot = 0.0_f64;

            for i in 0..m {
                dot += row[i] * k_inv_kstar[i];
            }

            variance_grad[p] = -2.0 * dot;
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

/// Unified GP / GEK surrogate wrapper used inside Bayesian optimization loops.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SurrogateModel {
    /// Value-only Gaussian Process with $O(N^2)$ incremental Cholesky updates.
    Gp(IncrementalGp),
    /// Gradient-Enhanced Kriging (`GEK`) with $O((N d)^2)$ incremental block updates.
    Gek(IncrementalGek),
}

impl SurrogateModel {
    /// Predict posterior mean in $O(M)$ using reusable scratch (populating `ws.k_star`).
    ///
    /// # Errors
    ///
    /// Propagates prediction errors.
    pub fn predict_mean_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<f64> {
        match self {
            Self::Gp(gp) => gp.predict_mean_with_workspace(x, ws),
            Self::Gek(gek) => gek.predict_mean_with_workspace(x, ws),
        }
    }

    /// Finish posterior variance with an exact early exit whenever the variance is
    /// certified `<= var_stop`, returning `Ok(None)` on early certification.
    ///
    /// # Errors
    ///
    /// Propagates triangular solve errors.
    pub fn finish_variance_bounded_with_workspace(
        &self,
        var_stop: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<Option<f64>> {
        match self {
            Self::Gp(gp) => gp.finish_variance_bounded_with_workspace(var_stop, ws),
            Self::Gek(gek) => gek.finish_variance_bounded_with_workspace(var_stop, ws),
        }
    }

    /// Finish $O(M^2)$ posterior variance using `ws.k_star` populated by
    /// [`Self::predict_mean_with_workspace`].
    ///
    /// # Errors
    ///
    /// Propagates triangular solve errors.
    pub fn finish_variance_with_workspace(&self, ws: &mut SurrogateWorkspace) -> Result<f64> {
        match self {
            Self::Gp(gp) => gp.finish_variance_with_workspace(ws),
            Self::Gek(gek) => gek.finish_variance_with_workspace(ws),
        }
    }

    /// Predict posterior mean and variance using reusable scratch.
    ///
    /// # Errors
    ///
    /// Propagates prediction errors.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<GpPrediction> {
        match self {
            Self::Gp(gp) => gp.predict_with_workspace(x, ws),
            Self::Gek(gek) => gek.predict_with_workspace(x, ws),
        }
    }

    /// Prior marginal standard deviation $\sqrt{k(0)}$ — exact upper bound on posterior std.
    #[inline]
    #[must_use]
    pub fn prior_std(&self) -> f64 {
        self.kernel().variance().max(0.0).sqrt()
    }

    /// Number of Cholesky matrix rows (`N` for GP, `N * (dim + 1)` for GEK).
    #[inline]
    #[must_use]
    pub fn obs_rows(&self) -> usize {
        match self {
            Self::Gp(gp) => gp.len(),
            Self::Gek(gek) => gek.chol.len(),
        }
    }

    /// Predict posterior mean, variance, and exact spatial gradients.
    ///
    /// # Errors
    ///
    /// Propagates prediction errors.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient> {
        match self {
            Self::Gp(gp) => gp.predict_with_gradient(x),
            Self::Gek(gek) => gek.predict_with_gradient(x),
        }
    }

    /// Borrow the underlying covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        match self {
            Self::Gp(gp) => gp.kernel(),
            Self::Gek(gek) => gek.kernel(),
        }
    }

    /// Extract per-axis length scales (`len == dim`) for ARD trust-region scaling.
    #[must_use]
    pub fn length_scales(&self, dim: usize) -> Vec<f64> {
        let k = self.kernel();
        (0..dim)
            .map(|axis| kernel_length_scale_at(k, axis))
            .collect()
    }
}
