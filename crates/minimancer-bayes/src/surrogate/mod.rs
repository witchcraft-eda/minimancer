//! Fast Gaussian Process (`IncrementalGp`) and Gradient-Enhanced Kriging
//! (`IncrementalGek`) surrogates featuring direct warm-started analytical LML
//! hyperparameter fitting (zero discarded Cholesky factorizations!),
//! precomputed reciprocal length scales, single-block GEK assembly, 8-query
//! blocked screening, $O(n N d)$ Saltelli rank-1 Sobol evaluation, and
//! zero-allocation value + gradient prediction.

mod gek;
mod mle;

pub use self::gek::IncrementalGek;
pub(crate) use self::gek::eval_adjoint_batch;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel, GpPrediction, GpPredictionWithGradient};
use minimancer_core::{Error, Result};

use crate::cholesky_inc::IncrementalCholesky;
use crate::nystrom::NystromGp;

pub(crate) const SQRT_3: f64 = 1.732_050_807_568_877_2;
pub(crate) const SQRT_5: f64 = 2.236_067_977_499_79;

/// Lightweight kernel family tag paired with precomputed reciprocal length scales
/// `inv_l` and `inv_l2` for division-free hot loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum KernelFamily {
    SquaredExponential,
    Matern32,
    Matern52,
}

impl KernelFamily {
    #[inline]
    pub(crate) const fn from_kernel(kernel: &GpKernel) -> Self {
        match kernel {
            GpKernel::SquaredExponential { .. } | GpKernel::ArdSquaredExponential { .. } => {
                Self::SquaredExponential
            }
            GpKernel::Matern32 { .. } | GpKernel::ArdMatern32 { .. } => Self::Matern32,
            GpKernel::Matern52 { .. } | GpKernel::ArdMatern52 { .. } => Self::Matern52,
        }
    }
}

/// Scalar posterior prediction returned by zero-allocation gradient queries
/// (`predict_with_gradient_with_workspace`), with spatial gradients written
/// directly into caller slices / [`SurrogateWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpGradPrediction {
    /// Posterior mean estimate $\hat{y}(x)$.
    pub mean: f64,
    /// Non-negative latent posterior variance $\sigma^2(x) \ge 0$.
    pub variance: f64,
    /// Posterior standard deviation $\sigma(x) = \sqrt{\sigma^2(x)}$.
    pub std_dev: f64,
}

/// Reusable scratch buffers for zero-allocation GP / GEK value, gradient,
/// blocked 8-query screening, Saltelli rank-1 Sobol, and incremental updates.
#[derive(Clone, Debug, Default)]
pub struct SurrogateWorkspace {
    pub(super) k_star: Vec<f64>,
    pub(super) k_star_8: Vec<f64>,
    pub(super) v: Vec<f64>,
    pub(super) tmp: Vec<f64>,
    pub(super) dk_star: Vec<f64>,
    pub(super) k_inv_kstar: Vec<f64>,
    pub(super) mean_grad: Vec<f64>,
    pub(super) var_grad: Vec<f64>,
    pub(super) sd_grad: Vec<f64>,
    pub(super) u_buf: Vec<f64>,
    pub(super) g_buf: Vec<f64>,
    pub(super) block: Vec<f64>,
    pub(super) gek_rows: Vec<f64>,
    pub(super) r2_base: Vec<f64>,
    pub(crate) u_proj: Vec<f64>,
}

impl SurrogateWorkspace {
    /// Pre-allocate scratch for up to `max_obs` scalar/gradient observation rows
    /// and input dimension `dim`.
    #[must_use]
    pub fn with_capacity(max_obs: usize, dim: usize) -> Self {
        let s = dim + 1;

        Self {
            k_star: vec![0.0_f64; max_obs],
            k_star_8: vec![0.0_f64; 8 * max_obs],
            v: vec![0.0_f64; max_obs],
            tmp: vec![0.0_f64; max_obs],
            dk_star: vec![0.0_f64; max_obs * dim],
            k_inv_kstar: vec![0.0_f64; max_obs],
            mean_grad: vec![0.0_f64; dim],
            var_grad: vec![0.0_f64; dim],
            sd_grad: vec![0.0_f64; dim],
            u_buf: vec![0.0_f64; dim],
            g_buf: vec![0.0_f64; dim],
            block: vec![0.0_f64; s * s],
            gek_rows: vec![0.0_f64; s * max_obs],
            r2_base: vec![0.0_f64; max_obs],
            u_proj: Vec::new(),
        }
    }

    /// Borrow the posterior mean gradient $\nabla_x \mu(x)$ computed by the most recent
    /// `predict_with_gradient_with_workspace` call.
    #[inline]
    #[must_use]
    pub fn mean_grad(&self, dim: usize) -> &[f64] {
        &self.mean_grad[..dim]
    }

    /// Borrow the posterior variance gradient $\nabla_x \sigma^2(x)$ computed by the most recent
    /// `predict_with_gradient_with_workspace` call.
    #[inline]
    #[must_use]
    pub fn variance_grad(&self, dim: usize) -> &[f64] {
        &self.var_grad[..dim]
    }

    /// Borrow the posterior standard-deviation gradient $\nabla_x \sigma(x)$ computed by the most
    /// recent `predict_with_gradient_with_workspace` call.
    #[inline]
    #[must_use]
    pub fn std_dev_grad(&self, dim: usize) -> &[f64] {
        &self.sd_grad[..dim]
    }

    #[inline]
    pub(super) fn ensure_obs(&mut self, obs: usize) {
        if self.k_star.len() < obs {
            self.k_star.resize(obs, 0.0);
        }

        if self.k_star_8.len() < 8 * obs {
            self.k_star_8.resize(8 * obs, 0.0);
        }

        if self.v.len() < obs {
            self.v.resize(obs, 0.0);
        }

        if self.tmp.len() < obs {
            self.tmp.resize(obs, 0.0);
        }

        if self.k_inv_kstar.len() < obs {
            self.k_inv_kstar.resize(obs, 0.0);
        }

        if self.r2_base.len() < obs {
            self.r2_base.resize(obs, 0.0);
        }
    }

    #[inline]
    pub(super) fn ensure_obs_dim(&mut self, obs: usize, dim: usize) {
        self.ensure_obs(obs);
        self.ensure_dim(dim);

        let od = obs * dim;

        if self.dk_star.len() < od {
            self.dk_star.resize(od, 0.0);
        }

        let gr = (dim + 1) * obs;

        if self.gek_rows.len() < gr {
            self.gek_rows.resize(gr, 0.0);
        }
    }

    #[inline]
    pub(crate) fn ensure_u_proj(&mut self, rank: usize) {
        let need = rank.max(1);

        if self.u_proj.len() < need {
            self.u_proj.resize(need, 0.0);
        }
    }

    #[inline]
    pub(crate) fn ensure_dim(&mut self, dim: usize) {
        if self.mean_grad.len() < dim {
            self.mean_grad.resize(dim, 0.0);
        }

        if self.var_grad.len() < dim {
            self.var_grad.resize(dim, 0.0);
        }

        if self.sd_grad.len() < dim {
            self.sd_grad.resize(dim, 0.0);
        }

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

#[inline]
pub(crate) fn precompute_inv_l2(kernel: &GpKernel, dim: usize) -> Vec<f64> {
    let mut inv_l2 = Vec::with_capacity(dim);

    for axis in 0..dim {
        let il = 1.0 / kernel_length_scale_at(kernel, axis);
        inv_l2.push(il * il);
    }

    inv_l2
}

#[inline]
pub(crate) fn eval_kernel_from_r2(family: KernelFamily, variance: f64, r2: f64) -> f64 {
    match family {
        KernelFamily::SquaredExponential => variance * (-0.5 * r2).exp(),
        KernelFamily::Matern32 => {
            let s = SQRT_3 * r2.sqrt();
            variance * (1.0 + s) * (-s).exp()
        }
        KernelFamily::Matern52 => {
            let s = SQRT_5 * r2.sqrt();
            variance * (1.0 + s + (s * s) * (1.0 / 3.0)) * (-s).exp()
        }
    }
}

/// Division-free stationary kernel evaluation using precomputed `inv_l2`.
#[inline]
pub(crate) fn eval_kernel_fast(
    family: KernelFamily,
    variance: f64,
    inv_l2: &[f64],
    a: &[f64],
    b: &[f64],
) -> f64 {
    let mut r2 = 0.0_f64;

    for ((&ai, &bi), &il2) in a.iter().zip(b.iter()).zip(inv_l2.iter()) {
        let diff = ai - bi;
        r2 += diff * diff * il2;
    }

    eval_kernel_from_r2(family, variance, r2)
}

/// Division-free evaluation of $k(a, b)$ and $\nabla_a k(a, b)$ into `grad_a`.
#[inline]
pub(crate) fn eval_kernel_with_grad_a_fast(
    family: KernelFamily,
    variance: f64,
    inv_l2: &[f64],
    a: &[f64],
    b: &[f64],
    grad_a: &mut [f64],
) -> f64 {
    let mut r2 = 0.0_f64;

    for (axis, ((&ai, &bi), &il2)) in a.iter().zip(b.iter()).zip(inv_l2.iter()).enumerate() {
        let diff = ai - bi;
        let g = diff * il2;
        r2 += diff * g;
        grad_a[axis] = g;
    }

    let (val, scale) = match family {
        KernelFamily::SquaredExponential => {
            let k = variance * (-0.5 * r2).exp();
            (k, -k)
        }
        KernelFamily::Matern32 => {
            let s = SQRT_3 * r2.sqrt();
            let e = variance * (-s).exp();
            (e * (1.0 + s), -3.0 * e)
        }
        KernelFamily::Matern52 => {
            let s = SQRT_5 * r2.sqrt();
            let e = variance * (-s).exp();
            (e * (1.0 + s + (s * s) / 3.0), -(5.0 / 3.0) * e * (1.0 + s))
        }
    };

    for slot in grad_a.iter_mut() {
        *slot *= scale;
    }

    val
}

/// Division-free `(d+1) × (d+1)` GEK covariance block between sites `a` and `b`
/// using precomputed `inv_l2`.
pub(crate) fn eval_gek_block_fast(
    family: KernelFamily,
    variance: f64,
    inv_l2: &[f64],
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    g_buf: &mut [f64],
) {
    let d = a.len();
    let stride = d + 1;
    let mut r2 = 0.0_f64;

    for axis in 0..d {
        let diff = a[axis] - b[axis];
        let g = diff * inv_l2[axis];
        r2 += diff * g;
        g_buf[axis] = g;
    }

    let r = r2.sqrt();

    match family {
        KernelFamily::SquaredExponential => {
            let k = variance * (-0.5 * r2).exp();
            out[0] = k;

            for p in 0..d {
                let gp = g_buf[p];
                out[(p + 1) * stride] = -gp * k;
                out[p + 1] = gp * k;
            }

            for p in 0..d {
                let il2 = inv_l2[p];
                let gp = g_buf[p];
                let row = (p + 1) * stride;

                for q in 0..d {
                    let diag = if p == q { il2 } else { 0.0 };
                    out[row + (q + 1)] = (diag - gp * g_buf[q]) * k;
                }
            }
        }
        KernelFamily::Matern32 => {
            let s = SQRT_3 * r;
            let e = variance * (-s).exp();
            let e3 = 3.0 * e;
            out[0] = e * (1.0 + s);

            for p in 0..d {
                let gp = g_buf[p];
                out[(p + 1) * stride] = -e3 * gp;
                out[p + 1] = e3 * gp;
            }

            let off_scale = if r > 0.0 { SQRT_3 / r } else { 0.0 };

            for p in 0..d {
                let il2 = inv_l2[p];
                let gp = g_buf[p];
                let row = (p + 1) * stride;

                for q in 0..d {
                    let diag = if p == q { il2 } else { 0.0 };
                    out[row + (q + 1)] = e3 * (diag - off_scale * gp * g_buf[q]);
                }
            }
        }
        KernelFamily::Matern52 => {
            let s = SQRT_5 * r;
            let e = variance * (-s).exp();
            let one_p_s = 1.0 + s;
            out[0] = e * (one_p_s + (s * s) * (1.0 / 3.0));

            let c = (5.0 / 3.0) * e;
            let c_aps = c * one_p_s;

            for p in 0..d {
                let gp = g_buf[p];
                out[(p + 1) * stride] = -c_aps * gp;
                out[p + 1] = c_aps * gp;
            }

            for p in 0..d {
                let il2 = inv_l2[p];
                let gp = g_buf[p];
                let row = (p + 1) * stride;

                for q in 0..d {
                    let diag = if p == q { one_p_s * il2 } else { 0.0 };
                    out[row + (q + 1)] = c * (diag - 5.0 * gp * g_buf[q]);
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

/// Joint posterior mean, full $q \times q$ covariance, and spatial derivatives
/// evaluated at a batch of $q$ query points $X_q = [x_1, \dots, x_q]$.
#[derive(Clone, Debug)]
pub struct JointPosteriorWithGrad {
    /// Batch size $q$.
    pub q: usize,
    /// Input dimensionality $d$.
    pub dim: usize,
    /// Joint posterior mean vector $\boldsymbol{\mu} \in \mathbb{R}^q$.
    pub mean: Vec<f64>,
    /// Row-major symmetric $q \times q$ posterior covariance $\Sigma_{q \times q}$.
    pub cov: Vec<f64>,
    /// Row-major $q \times d$ gradient $\partial \mu_a / \partial x_{a, j}$ (`a * dim + j`).
    pub d_mean: Vec<f64>,
    /// Row-major $q \times q \times d$ partial derivative $\partial \Sigma_{a, b} / \partial x_{a, j}$
    /// indexed as `(a * q + b) * dim + j`.
    pub d_cov_self: Vec<f64>,
}

/// Gaussian Process surrogate combining direct analytical-LML hyperparameter fitting
/// with $O(N^2)$ [`IncrementalCholesky`] append/rollback updates, division-free
/// precomputed reciprocal length scales, and zero-allocation value+gradient prediction.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IncrementalGp {
    dim: usize,
    kernel: GpKernel,
    family: KernelFamily,
    variance: f64,
    inv_l2: Vec<f64>,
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

pub(crate) struct FactoredGpParts {
    pub(crate) dim: usize,
    pub(crate) kernel: GpKernel,
    pub(crate) noise_variance: f64,
    pub(crate) prior_mean: f64,
    pub(crate) points: Vec<f64>,
    pub(crate) centered_y: Vec<f64>,
    pub(crate) alpha: Vec<f64>,
    pub(crate) chol: IncrementalCholesky,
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

        let family = KernelFamily::from_kernel(&kernel);
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(&kernel, dim);

        let mut gram = vec![0.0_f64; n * n];

        for i in 0..n {
            let pi = &flat[i * dim..(i + 1) * dim];
            gram[i * n + i] = variance;

            for j in 0..i {
                let pj = &flat[j * dim..(j + 1) * dim];
                let k = eval_kernel_fast(family, variance, &inv_l2, pi, pj);
                gram[i * n + j] = k;
                gram[j * n + i] = k;
            }
        }

        let mut chol = IncrementalCholesky::with_capacity(cap);
        let mut jitter = noise_variance.max(1e-10);
        let mut prev_jitter = 0.0_f64;

        for attempt in 0..5 {
            let dj = jitter - prev_jitter;

            for i in 0..n {
                gram[i * n + i] += dj;
            }

            prev_jitter = jitter;

            if chol.factor_dense_in_place(n, &gram).is_ok() {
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
            family,
            variance,
            inv_l2,
            noise_variance: jitter,
            prior_mean,
            points: flat,
            centered_y,
            alpha,
            chol,
        })
    }

    /// Fit hyperparameters via direct warm-started analytical LML optimization
    /// over [`IncrementalCholesky`] (splitting value-only Armijo trials from
    /// accepted gradient steps and retaining `(L, alpha)` directly with **zero**
    /// discarded $O(N^3)$ Cholesky factorizations!).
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
        mle::fit_gp_mle_direct(
            points,
            values,
            initial_kernel,
            initial_noise,
            options,
            reserve_capacity,
        )
    }

    pub(crate) fn from_factored(parts: FactoredGpParts) -> Self {
        let FactoredGpParts {
            dim,
            kernel,
            noise_variance,
            prior_mean,
            points,
            centered_y,
            alpha,
            chol,
        } = parts;
        let family = KernelFamily::from_kernel(&kernel);
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(&kernel, dim);

        Self {
            dim,
            kernel,
            family,
            variance,
            inv_l2,
            noise_variance,
            prior_mean,
            points,
            centered_y,
            alpha,
            chol,
        }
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

    /// Prior constant mean $\bar{y}$ subtracted before GP fitting.
    #[inline]
    #[must_use]
    pub const fn prior_mean(&self) -> f64 {
        self.prior_mean
    }

    /// Flattened row-major `n * dim` training points.
    #[inline]
    #[must_use]
    pub fn points(&self) -> &[f64] {
        &self.points
    }

    /// Centered training targets `y_i - prior_mean` of length `n`.
    #[inline]
    #[must_use]
    pub fn centered_y(&self) -> &[f64] {
        &self.centered_y
    }

    /// Dual weights $\boldsymbol{\alpha} = (K + \sigma_n^2 I)^{-1}(\mathbf{y} - \bar{y})$.
    #[inline]
    #[must_use]
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }

    /// Borrow the underlying incremental Cholesky factor $L$ ($L L^\top = K + \sigma_n^2 I$).
    #[inline]
    #[must_use]
    pub const fn cholesky(&self) -> &IncrementalCholesky {
        &self.chol
    }

    /// Ensure internal storage can accommodate at least `min_cap` observations
    /// without reallocating during fantasy or incremental appends.
    pub fn reserve_capacity(&mut self, min_cap: usize) {
        self.chol.reserve(min_cap);

        if self.points.capacity() < min_cap * self.dim {
            self.points.reserve(min_cap * self.dim - self.points.len());
        }

        if self.centered_y.capacity() < min_cap {
            self.centered_y.reserve(min_cap - self.centered_y.len());
        }

        if self.alpha.capacity() < min_cap {
            self.alpha.reserve(min_cap - self.alpha.len());
        }
    }

    /// Compute the exact joint posterior mean $\boldsymbol{\mu} \in \mathbb{R}^q$
    /// and full symmetric $q \times q$ posterior covariance matrix
    /// $\Sigma_{q \times q} = K_{qq} - K_{qN}(K_{NN} + \sigma_n^2 I)^{-1} K_{Nq}$
    /// for a batch of $q$ query points `xs`.
    ///
    /// # Errors
    ///
    /// Rejects empty query batches, mismatched dimensions, or triangular solve failures.
    pub fn posterior_joint(&self, xs: &[&[f64]]) -> Result<(Vec<f64>, Vec<f64>)> {
        let q = xs.len();
        let d = self.dim;
        let n = self.chol.len();

        if q == 0 {
            return Err(Error::InvalidParameter("posterior_joint requires q >= 1"));
        }

        for &x in xs {
            if x.len() != d {
                return Err(Error::DimensionMismatch {
                    expected: d,
                    actual: x.len(),
                });
            }

            if !x.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }
        }

        let mut mean = vec![self.prior_mean; q];
        let mut v_mat = vec![0.0_f64; q * n];
        let mut k_buf = vec![0.0_f64; n];

        for a in 0..q {
            let xa = xs[a];
            let mut m_a = self.prior_mean;

            for i in 0..n {
                let pi = &self.points[i * d..(i + 1) * d];
                let k = eval_kernel_fast(self.family, self.variance, &self.inv_l2, xa, pi);
                k_buf[i] = k;
                m_a += k * self.alpha[i];
            }

            mean[a] = m_a;
            self.chol
                .solve_lower(&k_buf, &mut v_mat[a * n..(a + 1) * n])?;
        }

        let mut cov = vec![0.0_f64; q * q];

        for a in 0..q {
            let va = &v_mat[a * n..(a + 1) * n];

            for b in 0..=a {
                let vb = &v_mat[b * n..(b + 1) * n];
                let k_ab = if a == b {
                    self.variance
                } else {
                    eval_kernel_fast(self.family, self.variance, &self.inv_l2, xs[a], xs[b])
                };

                let mut dot_v = 0.0_f64;

                for i in 0..n {
                    dot_v += va[i] * vb[i];
                }

                let mut c = k_ab - dot_v;

                if a == b {
                    c = c.max(0.0);
                }

                cov[a * q + b] = c;
                cov[b * q + a] = c;
            }
        }

        Ok((mean, cov))
    }

    /// Compute the exact joint posterior $(\boldsymbol{\mu}, \Sigma_{q \times q})$
    /// together with exact analytical spatial derivatives $\partial \mu_a / \partial x_a$
    /// and $\partial \Sigma_{a, b} / \partial x_a$ for reverse-mode joint QMC acquisitions!
    ///
    /// # Errors
    ///
    /// Rejects empty query batches, mismatched dimensions, or triangular solve failures.
    pub fn posterior_joint_with_grad(&self, xs: &[&[f64]]) -> Result<JointPosteriorWithGrad> {
        let q = xs.len();
        let d = self.dim;
        let n = self.chol.len();

        if q == 0 {
            return Err(Error::InvalidParameter(
                "posterior_joint_with_grad requires q >= 1",
            ));
        }

        for &x in xs {
            if x.len() != d {
                return Err(Error::DimensionMismatch {
                    expected: d,
                    actual: x.len(),
                });
            }

            if !x.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }
        }

        let mut mean = vec![self.prior_mean; q];
        let mut d_mean = vec![0.0_f64; q * d];
        let mut v_mat = vec![0.0_f64; q * n];
        let mut kinv_k_mat = vec![0.0_f64; q * n];
        let mut dk_mat = vec![0.0_f64; q * n * d];
        let mut k_buf = vec![0.0_f64; n];

        for a in 0..q {
            let xa = xs[a];
            let mut m_a = self.prior_mean;
            let dm_a = &mut d_mean[a * d..(a + 1) * d];

            for i in 0..n {
                let pi = &self.points[i * d..(i + 1) * d];
                let gk = &mut dk_mat[(a * n + i) * d..(a * n + i + 1) * d];
                let k = eval_kernel_with_grad_a_fast(
                    self.family,
                    self.variance,
                    &self.inv_l2,
                    xa,
                    pi,
                    gk,
                );
                let ai = self.alpha[i];
                k_buf[i] = k;
                m_a += k * ai;

                for axis in 0..d {
                    dm_a[axis] += gk[axis] * ai;
                }
            }

            mean[a] = m_a;
            self.chol
                .solve_lower(&k_buf, &mut v_mat[a * n..(a + 1) * n])?;
            self.chol.solve_upper_t(
                &v_mat[a * n..(a + 1) * n],
                &mut kinv_k_mat[a * n..(a + 1) * n],
            )?;
        }

        let mut cov = vec![0.0_f64; q * q];
        let mut d_cov_self = vec![0.0_f64; q * q * d];
        let mut grad_ab = vec![0.0_f64; d];

        for a in 0..q {
            let va = &v_mat[a * n..(a + 1) * n];

            for b in 0..q {
                let vb = &v_mat[b * n..(b + 1) * n];
                let kinv_kb = &kinv_k_mat[b * n..(b + 1) * n];
                let dc = &mut d_cov_self[(a * q + b) * d..(a * q + b + 1) * d];

                if a == b {
                    let mut dot_v = 0.0_f64;

                    for &val in va.iter().take(n) {
                        dot_v += val * val;
                    }

                    cov[a * q + a] = (self.variance - dot_v).max(0.0);

                    for i in 0..n {
                        let coeff = -2.0 * kinv_kb[i];
                        let gk = &dk_mat[(a * n + i) * d..(a * n + i + 1) * d];

                        for axis in 0..d {
                            dc[axis] += coeff * gk[axis];
                        }
                    }
                } else {
                    let k_ab = eval_kernel_with_grad_a_fast(
                        self.family,
                        self.variance,
                        &self.inv_l2,
                        xs[a],
                        xs[b],
                        &mut grad_ab,
                    );
                    let mut dot_v = 0.0_f64;

                    for i in 0..n {
                        dot_v += va[i] * vb[i];
                    }

                    cov[a * q + b] = k_ab - dot_v;
                    dc.copy_from_slice(&grad_ab);

                    for i in 0..n {
                        let coeff = -kinv_kb[i];
                        let gk = &dk_mat[(a * n + i) * d..(a * n + i + 1) * d];

                        for axis in 0..d {
                            dc[axis] += coeff * gk[axis];
                        }
                    }
                }
            }
        }

        Ok(JointPosteriorWithGrad {
            q,
            dim: d,
            mean,
            cov,
            d_mean,
            d_cov_self,
        })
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
            ws.k_star[i] = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
        }

        let diag = self.variance + self.noise_variance;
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
        let d = self.dim;

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let k = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
            ws.k_star[i] = k;
            mean += k * self.alpha[i];
        }

        Ok(mean)
    }

    /// Evaluate posterior means for a batch of 8 queries (`queries` has length `8 * dim`)
    /// simultaneously against each training site in registers/L1 cache, saving all 8
    /// `k_star` rows into `ws.k_star_8` so variance solves NEVER recompute kernel entries!
    #[inline]
    pub(crate) fn predict_means_batch8_into(
        &self,
        queries: &[f64],
        means_out: &mut [f64; 8],
        ws: &mut SurrogateWorkspace,
    ) {
        let n = self.chol.len();
        let d = self.dim;
        ws.ensure_obs(n);

        let var = self.variance;
        let family = self.family;
        let inv_l2 = &self.inv_l2;

        let mut m0 = self.prior_mean;
        let mut m1 = self.prior_mean;
        let mut m2 = self.prior_mean;
        let mut m3 = self.prior_mean;
        let mut m4 = self.prior_mean;
        let mut m5 = self.prior_mean;
        let mut m6 = self.prior_mean;
        let mut m7 = self.prior_mean;

        let q0 = &queries[0..d];
        let q1 = &queries[d..2 * d];
        let q2 = &queries[2 * d..3 * d];
        let q3 = &queries[3 * d..4 * d];
        let q4 = &queries[4 * d..5 * d];
        let q5 = &queries[5 * d..6 * d];
        let q6 = &queries[6 * d..7 * d];
        let q7 = &queries[7 * d..8 * d];

        let ks = &mut ws.k_star_8[..8 * n];

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let ai = self.alpha[i];

            let mut r0 = 0.0_f64;
            let mut r1 = 0.0_f64;
            let mut r2 = 0.0_f64;
            let mut r3 = 0.0_f64;
            let mut r4 = 0.0_f64;
            let mut r5 = 0.0_f64;
            let mut r6 = 0.0_f64;
            let mut r7 = 0.0_f64;

            for axis in 0..d {
                let p = pi[axis];
                let il2 = inv_l2[axis];
                let d0 = q0[axis] - p;
                let d1 = q1[axis] - p;
                let d2 = q2[axis] - p;
                let d3 = q3[axis] - p;
                let d4 = q4[axis] - p;
                let d5 = q5[axis] - p;
                let d6 = q6[axis] - p;
                let d7 = q7[axis] - p;

                r0 += d0 * d0 * il2;
                r1 += d1 * d1 * il2;
                r2 += d2 * d2 * il2;
                r3 += d3 * d3 * il2;
                r4 += d4 * d4 * il2;
                r5 += d5 * d5 * il2;
                r6 += d6 * d6 * il2;
                r7 += d7 * d7 * il2;
            }

            let k0 = eval_kernel_from_r2(family, var, r0);
            let k1 = eval_kernel_from_r2(family, var, r1);
            let k2 = eval_kernel_from_r2(family, var, r2);
            let k3 = eval_kernel_from_r2(family, var, r3);
            let k4 = eval_kernel_from_r2(family, var, r4);
            let k5 = eval_kernel_from_r2(family, var, r5);
            let k6 = eval_kernel_from_r2(family, var, r6);
            let k7 = eval_kernel_from_r2(family, var, r7);

            ks[i] = k0;
            ks[n + i] = k1;
            ks[2 * n + i] = k2;
            ks[3 * n + i] = k3;
            ks[4 * n + i] = k4;
            ks[5 * n + i] = k5;
            ks[6 * n + i] = k6;
            ks[7 * n + i] = k7;

            m0 += k0 * ai;
            m1 += k1 * ai;
            m2 += k2 * ai;
            m3 += k3 * ai;
            m4 += k4 * ai;
            m5 += k5 * ai;
            m6 += k6 * ai;
            m7 += k7 * ai;
        }

        *means_out = [m0, m1, m2, m3, m4, m5, m6, m7];
    }

    /// Finish variance-bounded solve directly from `ws.k_star_8[slot]` populated
    /// by [`Self::predict_means_batch8_into`] (ZERO recomputed kernel evaluations!).
    #[inline]
    pub(crate) fn finish_variance_bounded_batch_slot_with_workspace(
        &self,
        slot: usize,
        var_stop: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<Option<f64>> {
        let n = self.chol.len();
        self.chol.solve_lower_variance_bounded(
            &ws.k_star_8[slot * n..(slot + 1) * n],
            self.variance,
            var_stop,
            &mut ws.v[..n],
        )
    }

    /// Evaluate $y_A$, $y_B$, and all $d$ single-coordinate Saltelli perturbations
    /// $y_{AB^{(j)}}$ in strictly $O(n d)$ total flops using rank-1 squared-distance
    /// deltas (`r2_ab = r2_a - (a_j - p_ij)^2 * inv_l2[j] + (b_j - p_ij)^2 * inv_l2[j]`)!
    pub(crate) fn predict_sobol_ab_row_with_workspace(
        &self,
        row_a: &[f64],
        row_b: &[f64],
        y_ab_out: &mut [f64],
        ws: &mut SurrogateWorkspace,
    ) -> (f64, f64) {
        let n = self.chol.len();
        let d = self.dim;
        ws.ensure_obs(n);

        let mut ya = self.prior_mean;
        let mut yb = self.prior_mean;
        y_ab_out[..d].fill(self.prior_mean);

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let ai = self.alpha[i];
            let mut r2_a = 0.0_f64;
            let mut r2_b = 0.0_f64;

            for axis in 0..d {
                let da = row_a[axis] - pi[axis];
                let db = row_b[axis] - pi[axis];
                let il2 = self.inv_l2[axis];
                r2_a += da * da * il2;
                r2_b += db * db * il2;
            }

            ya += eval_kernel_from_r2(self.family, self.variance, r2_a) * ai;
            yb += eval_kernel_from_r2(self.family, self.variance, r2_b) * ai;

            for axis in 0..d {
                let da = row_a[axis] - pi[axis];
                let db = row_b[axis] - pi[axis];
                let il2 = self.inv_l2[axis];
                let r2_ab = (r2_a - da * da * il2 + db * db * il2).max(0.0);
                y_ab_out[axis] += eval_kernel_from_r2(self.family, self.variance, r2_ab) * ai;
            }
        }

        (ya, yb)
    }

    /// Populate `ws.k_star` for query `x` and run the exact early-exit variance solve.
    #[inline]
    pub(crate) fn eval_variance_bounded_with_workspace(
        &self,
        x: &[f64],
        var_stop: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<Option<f64>> {
        let n = self.chol.len();
        let d = self.dim;
        ws.ensure_obs(n);

        if self.variance <= var_stop {
            return Ok(None);
        }

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            ws.k_star[i] = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
        }

        self.chol.solve_lower_variance_bounded(
            &ws.k_star[..n],
            self.variance,
            var_stop,
            &mut ws.v[..n],
        )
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
            self.variance,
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

        Ok((self.variance - v_sq).max(0.0))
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

    /// Zero-allocation posterior mean, variance, and exact spatial gradients
    /// $\nabla_x \mu(x)$, $\nabla_x \sigma^2(x)$, $\nabla_x \sigma(x)$ stored
    /// directly inside `ws` (`ws.mean_grad(dim)`, `ws.variance_grad(dim)`,
    /// `ws.std_dev_grad(dim)`).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or triangular solve failures.
    pub fn predict_with_gradient_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<GpGradPrediction> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        let n = self.chol.len();
        ws.ensure_obs_dim(n, d);

        let mut mean = self.prior_mean;
        ws.mean_grad[..d].fill(0.0);

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let g_slice = &mut ws.dk_star[i * d..(i + 1) * d];
            let k = eval_kernel_with_grad_a_fast(
                self.family,
                self.variance,
                &self.inv_l2,
                x,
                pi,
                g_slice,
            );
            let ai = self.alpha[i];

            ws.k_star[i] = k;
            mean += k * ai;

            for axis in 0..d {
                ws.mean_grad[axis] += g_slice[axis] * ai;
            }
        }

        self.chol.solve_lower(&ws.k_star[..n], &mut ws.v[..n])?;
        self.chol
            .solve_upper_t(&ws.v[..n], &mut ws.k_inv_kstar[..n])?;

        let mut v_sq = 0.0_f64;

        for &vi in &ws.v[..n] {
            v_sq += vi * vi;
        }

        let variance = (self.variance - v_sq).max(0.0);
        let std_dev = variance.sqrt();

        ws.var_grad[..d].fill(0.0);

        for i in 0..n {
            let coeff = -2.0 * ws.k_inv_kstar[i];
            let g_slice = &ws.dk_star[i * d..(i + 1) * d];

            for axis in 0..d {
                ws.var_grad[axis] += coeff * g_slice[axis];
            }
        }

        if std_dev > 0.0 {
            let inv_2sd = 0.5 / std_dev;

            for axis in 0..d {
                ws.sd_grad[axis] = ws.var_grad[axis] * inv_2sd;
            }
        } else {
            ws.sd_grad[..d].fill(0.0);
        }

        Ok(GpGradPrediction {
            mean,
            variance,
            std_dev,
        })
    }

    /// Predict posterior mean, variance, and exact spatial gradients $\nabla_x \mu(x)$,
    /// $\nabla_x \sigma^2(x)$ at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient> {
        let mut ws = SurrogateWorkspace::with_capacity(self.chol.len(), self.dim);
        let pred = self.predict_with_gradient_with_workspace(x, &mut ws)?;

        Ok(GpPredictionWithGradient {
            mean: pred.mean,
            variance: pred.variance,
            std_dev: pred.std_dev,
            mean_grad: ws.mean_grad[..self.dim].to_vec(),
            variance_grad: ws.var_grad[..self.dim].to_vec(),
        })
    }
}

/// Unified GP / GEK / Nyström surrogate wrapper used inside Bayesian optimization loops.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SurrogateModel {
    /// Value-only Gaussian Process with $O(N^2)$ incremental Cholesky updates.
    Gp(IncrementalGp),
    /// Gradient-Enhanced Kriging (`GEK`) with $O((N d)^2)$ incremental block updates.
    Gek(IncrementalGek),
    /// Large-$N$ Randomized / Landmark Nyström PCG Gaussian Process (`NystromGp`).
    Nystrom(Box<NystromGp>),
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
            Self::Nystrom(ngp) => ngp.predict_mean_with_surrogate_workspace(x, ws),
        }
    }

    /// Evaluate 8 posterior means at once using blocked training-site traversal (GP)
    /// or sequential workspace evaluation (GEK / Nyström).
    ///
    /// # Errors
    ///
    /// Propagates prediction errors.
    pub(crate) fn predict_means_batch8_with_workspace(
        &self,
        queries: &[f64],
        dim: usize,
        means_out: &mut [f64; 8],
        ws: &mut SurrogateWorkspace,
    ) -> Result<()> {
        match self {
            Self::Gp(gp) => {
                gp.predict_means_batch8_into(queries, means_out, ws);
                Ok(())
            }
            Self::Gek(gek) => {
                for (q, slot) in means_out.iter_mut().enumerate() {
                    *slot =
                        gek.predict_mean_with_workspace(&queries[q * dim..(q + 1) * dim], ws)?;
                }

                Ok(())
            }
            Self::Nystrom(ngp) => {
                for (q, slot) in means_out.iter_mut().enumerate() {
                    *slot = ngp.predict_mean_with_surrogate_workspace(
                        &queries[q * dim..(q + 1) * dim],
                        ws,
                    )?;
                }

                Ok(())
            }
        }
    }

    /// Finish variance-bounded solve for batch slot `slot` (`0..8`) populated by
    /// [`Self::predict_means_batch8_with_workspace`] without recomputing GP kernel rows!
    pub(crate) fn finish_variance_bounded_batch_slot_with_workspace(
        &self,
        slot: usize,
        x: &[f64],
        var_stop: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<Option<f64>> {
        match self {
            Self::Gp(gp) => {
                gp.finish_variance_bounded_batch_slot_with_workspace(slot, var_stop, ws)
            }
            Self::Gek(gek) => {
                let _ = gek.predict_mean_with_workspace(x, ws)?;
                gek.finish_variance_bounded_with_workspace(var_stop, ws)
            }
            Self::Nystrom(ngp) => {
                let pred = ngp.predict_with_surrogate_workspace(x, ws)?;
                Ok((pred.variance > var_stop).then_some(pred.variance))
            }
        }
    }

    /// Populate `ws.k_star` for query `x` and run the exact variance-bounded solve.
    ///
    /// # Errors
    ///
    /// Propagates prediction errors.
    pub(crate) fn eval_variance_bounded_with_workspace(
        &self,
        x: &[f64],
        var_stop: f64,
        ws: &mut SurrogateWorkspace,
    ) -> Result<Option<f64>> {
        match self {
            Self::Gp(gp) => gp.eval_variance_bounded_with_workspace(x, var_stop, ws),
            Self::Gek(gek) => {
                let _ = gek.predict_mean_with_workspace(x, ws)?;
                gek.finish_variance_bounded_with_workspace(var_stop, ws)
            }
            Self::Nystrom(ngp) => {
                let pred = ngp.predict_with_surrogate_workspace(x, ws)?;
                Ok((pred.variance > var_stop).then_some(pred.variance))
            }
        }
    }

    /// Evaluate $y_A$, $y_B$, and all $d$ Saltelli rank-1 coordinate-swapped means
    /// in $O(n d)$ for GP (or standard GEK / Nyström workspace calls).
    ///
    /// # Errors
    ///
    /// Propagates prediction errors.
    pub(crate) fn predict_sobol_ab_row_with_workspace(
        &self,
        row_a: &[f64],
        row_b: &[f64],
        y_ab_out: &mut [f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<(f64, f64)> {
        match self {
            Self::Gp(gp) => Ok(gp.predict_sobol_ab_row_with_workspace(row_a, row_b, y_ab_out, ws)),
            Self::Gek(_) | Self::Nystrom(_) => {
                let d = row_a.len();
                ws.ensure_dim(d);
                let ya = self.predict_mean_with_workspace(row_a, ws)?;
                let yb = self.predict_mean_with_workspace(row_b, ws)?;
                ws.u_buf[..d].copy_from_slice(row_a);

                for j in 0..d {
                    let saved = ws.u_buf[j];
                    ws.u_buf[j] = row_b[j];
                    let mut pt_tmp = [0.0_f64; 64];

                    if d <= 64 {
                        pt_tmp[..d].copy_from_slice(&ws.u_buf[..d]);
                        y_ab_out[j] = self.predict_mean_with_workspace(&pt_tmp[..d], ws)?;
                    } else {
                        let copy = ws.u_buf[..d].to_vec();
                        y_ab_out[j] = self.predict_mean_with_workspace(&copy, ws)?;
                    }

                    ws.u_buf[j] = saved;
                }

                Ok((ya, yb))
            }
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
            Self::Nystrom(ngp) => {
                let v = ngp.finish_variance_with_surrogate_workspace(ws);
                Ok((v > var_stop).then_some(v))
            }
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
            Self::Nystrom(ngp) => Ok(ngp.finish_variance_with_surrogate_workspace(ws)),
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
            Self::Nystrom(ngp) => ngp.predict_with_surrogate_workspace(x, ws),
        }
    }

    /// Zero-allocation posterior mean, variance, and exact spatial gradients stored
    /// in `ws` (`ws.mean_grad`, `ws.variance_grad`, `ws.std_dev_grad`).
    ///
    /// # Errors
    ///
    /// Propagates prediction errors.
    pub fn predict_with_gradient_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<GpGradPrediction> {
        match self {
            Self::Gp(gp) => gp.predict_with_gradient_with_workspace(x, ws),
            Self::Gek(gek) => gek.predict_with_gradient_with_workspace(x, ws),
            Self::Nystrom(ngp) => ngp.predict_with_gradient_with_surrogate_workspace(x, ws),
        }
    }

    /// Prior marginal standard deviation $\sqrt{k(0)}$ — exact upper bound on posterior std.
    #[inline]
    #[must_use]
    pub fn prior_std(&self) -> f64 {
        self.kernel().variance().max(0.0).sqrt()
    }

    /// Number of Cholesky / Nyström observation rows (`N` for GP/Nyström, `N * (dim + 1)` for GEK).
    #[inline]
    #[must_use]
    pub fn obs_rows(&self) -> usize {
        match self {
            Self::Gp(gp) => gp.len(),
            Self::Gek(gek) => gek.obs_rows(),
            Self::Nystrom(ngp) => ngp.len(),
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
            Self::Nystrom(ngp) => ngp.predict_with_gradient(x),
        }
    }

    /// Borrow the underlying covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        match self {
            Self::Gp(gp) => gp.kernel(),
            Self::Gek(gek) => gek.kernel(),
            Self::Nystrom(ngp) => ngp.kernel(),
        }
    }

    /// Current scalar observation noise variance.
    #[inline]
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        match self {
            Self::Gp(gp) => gp.noise_variance(),
            Self::Gek(gek) => gek.value_noise(),
            Self::Nystrom(ngp) => ngp.noise_variance(),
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
