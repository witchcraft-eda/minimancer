//! Titsias (2009) Collapsed Variational Free Energy (`VFE` / `SVGP`)
//! inducing-point Gaussian Process ([`VariationalGp`]) with $O(N M^2 + M^3)$
//! fitting, exact collapsed ELBO + analytical $O(N M^2)$ hyperparameter MLE,
//! and exact $O(M^2)$ posterior prediction & spatial gradients.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel, GpPrediction, GpPredictionWithGradient};
use minimancer_core::{Bounds, CounterRng, Error, NoStop, Objective, Result};
use minimancer_local::{LbfgsB, LbfgsBOptions};

use crate::cholesky_inc::IncrementalCholesky;
use crate::surrogate::{
    KernelFamily, SQRT_3, SQRT_5, eval_kernel_fast, eval_kernel_from_r2,
    eval_kernel_with_grad_a_fast, precompute_inv_l2,
};

/// Configuration for [`VariationalGp`] (Titsias VFE inducing-point GP).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VariationalGpOptions {
    /// Number of inducing points $M \ll N$ (default `64`).
    pub num_inducing: usize,
    /// Relative Cholesky jitter added to $K_{MM}$ for numerical stability (default `1e-8`).
    pub jitter: f64,
    /// Deterministic PRNG seed used for farthest-point inducing selection (default `42`).
    pub seed: u64,
}

impl Default for VariationalGpOptions {
    fn default() -> Self {
        Self {
            num_inducing: 64,
            jitter: 1e-8,
            seed: 42,
        }
    }
}

impl VariationalGpOptions {
    fn validate(&self) -> Result<()> {
        if self.num_inducing == 0 || !self.jitter.is_finite() || self.jitter <= 0.0 {
            return Err(Error::InvalidParameter("invalid VariationalGpOptions"));
        }

        Ok(())
    }
}

/// Titsias (2009) Collapsed Variational Free Energy (`VFE` / `SVGP`) sparse
/// Gaussian Process surrogate.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VariationalGp {
    dim: usize,
    n_train: usize,
    m: usize,
    kernel: GpKernel,
    family: KernelFamily,
    variance: f64,
    inv_l2: Vec<f64>,
    noise_variance: f64,
    prior_mean: f64,
    /// Flattened row-major `m * dim` inducing locations $Z$.
    inducing: Vec<f64>,
    /// Lower Cholesky factor $L_M$ of $K_{MM} + \epsilon I$.
    chol_m: IncrementalCholesky,
    /// Lower Cholesky factor $L_A$ of $A = I_M + \sigma_n^{-2} V V^\top$.
    chol_a: IncrementalCholesky,
    /// Variational dual weights $\boldsymbol{\beta} = L_M^{-\top} L_A^{-\top} \mathbf{c} / \sigma_n$.
    beta: Vec<f64>,
    /// Collapsed variational evidence lower bound $\mathcal{F}_{\text{VFE}}$.
    elbo: f64,
}

struct VfeState {
    chol_m: IncrementalCholesky,
    chol_a: IncrementalCholesky,
    k_mn: Vec<f64>,
    beta: Vec<f64>,
    resid: Vec<f64>,
    elbo: f64,
    trace_gap: f64,
}

impl VariationalGp {
    /// Fit a [`VariationalGp`] with fixed hyperparameters using farthest-point
    /// inducing locations selected from `points`.
    ///
    /// # Errors
    ///
    /// Rejects empty/mismatched inputs, non-positive noise variance, or factorization failures.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
        options: VariationalGpOptions,
    ) -> Result<Self> {
        options.validate()?;

        let (dim, flat_x, prior_mean, centered_y) = validate_and_pack(points, values)?;

        if !noise_variance.is_finite() || noise_variance <= 0.0 {
            return Err(Error::InvalidParameter(
                "VariationalGp noise_variance must be finite and > 0",
            ));
        }

        let n = points.len();
        let m = options.num_inducing.min(n).max(1);
        let inducing = select_inducing_farthest(n, dim, &flat_x, m, options.seed);

        Self::fit_with_flat_inducing(
            dim,
            n,
            &flat_x,
            prior_mean,
            &centered_y,
            m,
            inducing,
            kernel,
            noise_variance,
            options.jitter,
        )
    }

    /// Fit a [`VariationalGp`] using explicitly provided inducing locations `inducing_points`.
    ///
    /// # Errors
    ///
    /// Rejects empty/mismatched inputs, non-positive noise variance, or factorization failures.
    pub fn fit_with_inducing(
        points: &[&[f64]],
        values: &[f64],
        inducing_points: &[&[f64]],
        kernel: GpKernel,
        noise_variance: f64,
        jitter: f64,
    ) -> Result<Self> {
        let (dim, flat_x, prior_mean, centered_y) = validate_and_pack(points, values)?;

        if inducing_points.is_empty() {
            return Err(Error::InvalidParameter(
                "VariationalGp requires at least 1 inducing point",
            ));
        }

        if !noise_variance.is_finite()
            || noise_variance <= 0.0
            || !jitter.is_finite()
            || jitter <= 0.0
        {
            return Err(Error::InvalidParameter(
                "VariationalGp noise_variance and jitter must be finite and > 0",
            ));
        }

        let m = inducing_points.len();
        let mut flat_z = Vec::with_capacity(m * dim);

        for z in inducing_points {
            if z.len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: z.len(),
                });
            }

            if !z.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }

            flat_z.extend_from_slice(z);
        }

        Self::fit_with_flat_inducing(
            dim,
            points.len(),
            &flat_x,
            prior_mean,
            &centered_y,
            m,
            flat_z,
            kernel,
            noise_variance,
            jitter,
        )
    }

    /// Fit [`VariationalGp`] hyperparameters by maximizing the exact collapsed
    /// Titsias VFE ELBO $\mathcal{F}_{\text{VFE}}$ via analytical-gradient `L-BFGS-B`
    /// in strictly $O(N M^2 + M^3)$ per step!
    ///
    /// # Errors
    ///
    /// Rejects invalid data, options, or factorization failures.
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        initial_kernel: GpKernel,
        initial_noise: f64,
        fit_opts: GpFitOptions,
        vfe_opts: VariationalGpOptions,
    ) -> Result<Self> {
        vfe_opts.validate()?;

        let (dim, flat_x, prior_mean, centered_y) = validate_and_pack(points, values)?;

        if !initial_noise.is_finite() || initial_noise <= 0.0 {
            return Err(Error::InvalidParameter(
                "VariationalGp initial_noise must be finite and > 0",
            ));
        }

        let n = points.len();
        let m = vfe_opts.num_inducing.min(n).max(1);
        let flat_z = select_inducing_farthest(n, dim, &flat_x, m, vfe_opts.seed);

        let is_ard = matches!(
            initial_kernel,
            GpKernel::ArdSquaredExponential { .. }
                | GpKernel::ArdMatern32 { .. }
                | GpKernel::ArdMatern52 { .. }
        );
        let family = KernelFamily::from_kernel(&initial_kernel);
        let n_ls = if is_ard { dim } else { 1 };
        let opt_noise = fit_opts.optimize_noise;
        let n_params = n_ls + 1 + usize::from(opt_noise);

        let ls_lo = fit_opts.min_length_scale.max(1e-6).ln();
        let ls_hi = fit_opts
            .max_length_scale
            .max(fit_opts.min_length_scale)
            .ln();
        let var_lo = fit_opts.min_variance.max(1e-10).ln();
        let var_hi = fit_opts.max_variance.max(fit_opts.min_variance).ln();

        let mut theta0 = Vec::with_capacity(n_params);
        let mut lo = Vec::with_capacity(n_params);
        let mut hi = Vec::with_capacity(n_params);

        match &initial_kernel {
            GpKernel::SquaredExponential { length_scale, .. }
            | GpKernel::Matern32 { length_scale, .. }
            | GpKernel::Matern52 { length_scale, .. } => {
                theta0.push(length_scale.max(1e-6).ln().clamp(ls_lo, ls_hi));
                lo.push(ls_lo);
                hi.push(ls_hi);
            }
            GpKernel::ArdSquaredExponential { length_scales, .. }
            | GpKernel::ArdMatern32 { length_scales, .. }
            | GpKernel::ArdMatern52 { length_scales, .. } => {
                for &ls in length_scales.iter().take(dim) {
                    theta0.push(ls.max(1e-6).ln().clamp(ls_lo, ls_hi));
                    lo.push(ls_lo);
                    hi.push(ls_hi);
                }
            }
        }

        theta0.push(
            initial_kernel
                .variance()
                .max(1e-10)
                .ln()
                .clamp(var_lo, var_hi),
        );
        lo.push(var_lo);
        hi.push(var_hi);

        if opt_noise {
            let n_lo = fit_opts.min_noise.max(1e-10).ln();
            let n_hi = fit_opts.max_noise.max(fit_opts.min_noise).ln();
            theta0.push(initial_noise.max(1e-10).ln().clamp(n_lo, n_hi));
            lo.push(n_lo);
            hi.push(n_hi);
        }

        let bounds = Bounds::new(lo, hi)?;

        let obj = VfeMleObjective {
            dim,
            n,
            m,
            flat_x: &flat_x,
            flat_z: &flat_z,
            centered_y: &centered_y,
            family,
            is_ard,
            n_ls,
            opt_noise,
            fixed_noise: initial_noise.max(1e-10),
            jitter: vfe_opts.jitter,
            bounds: &bounds,
        };

        let lbfgs = LbfgsB::new(LbfgsBOptions {
            memory: 8,
            max_iterations: fit_opts.max_iters.clamp(5, 60),
            grad_tol: 1e-6,
            ftol: 1e-10,
            ..LbfgsBOptions::default()
        });

        let best_theta = match lbfgs.solve(&obj, &theta0, &NoStop) {
            Ok(res) if res.x.iter().all(|v| v.is_finite()) => res.x,
            _ => theta0,
        };

        let (best_kernel, best_noise) = unpack_theta(
            &best_theta,
            family,
            is_ard,
            n_ls,
            opt_noise,
            initial_noise.max(1e-10),
        );

        Self::fit_with_flat_inducing(
            dim,
            n,
            &flat_x,
            prior_mean,
            &centered_y,
            m,
            flat_z,
            best_kernel,
            best_noise,
            vfe_opts.jitter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_with_flat_inducing(
        dim: usize,
        n: usize,
        flat_x: &[f64],
        prior_mean: f64,
        centered_y: &[f64],
        m: usize,
        flat_z: Vec<f64>,
        kernel: GpKernel,
        noise_variance: f64,
        jitter: f64,
    ) -> Result<Self> {
        let family = KernelFamily::from_kernel(&kernel);
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(&kernel, dim);

        let st = build_vfe_state(
            dim,
            n,
            m,
            flat_x,
            &flat_z,
            centered_y,
            family,
            variance,
            &inv_l2,
            noise_variance,
            jitter,
        )?;

        Ok(Self {
            dim,
            n_train: n,
            m,
            kernel,
            family,
            variance,
            inv_l2,
            noise_variance,
            prior_mean,
            inducing: flat_z,
            chol_m: st.chol_m,
            chol_a: st.chol_a,
            beta: st.beta,
            elbo: st.elbo,
        })
    }

    /// Input dimensionality $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training points $N$.
    #[inline]
    #[must_use]
    pub const fn num_train(&self) -> usize {
        self.n_train
    }

    /// Number of inducing points $M$.
    #[inline]
    #[must_use]
    pub const fn num_inducing(&self) -> usize {
        self.m
    }

    /// Collapsed Titsias variational evidence lower bound $\mathcal{F}_{\text{VFE}}$.
    #[inline]
    #[must_use]
    pub const fn elbo(&self) -> f64 {
        self.elbo
    }

    /// Borrow the fitted covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Fitted observation noise variance $\sigma_n^2$.
    #[inline]
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Predict posterior mean and variational variance at `x` in $O(M^2)$ time.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite query coordinates.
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

        let m = self.m;
        let mut k_star = vec![0.0_f64; m];
        let mut mean = self.prior_mean;

        for j in 0..m {
            let zj = &self.inducing[j * d..(j + 1) * d];
            let k = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, zj);
            k_star[j] = k;
            mean += k * self.beta[j];
        }

        let mut u = vec![0.0_f64; m];
        let mut w = vec![0.0_f64; m];
        self.chol_m.solve_lower(&k_star, &mut u)?;
        self.chol_a.solve_lower(&u, &mut w)?;

        let mut u_sq = 0.0_f64;
        let mut w_sq = 0.0_f64;

        for j in 0..m {
            u_sq += u[j] * u[j];
            w_sq += w[j] * w[j];
        }

        let variance = (self.variance - u_sq + w_sq).max(0.0);

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict posterior mean, variational variance, and exact spatial gradients
    /// $\nabla_x \mu(x)$, $\nabla_x \sigma^2(x)$ at `x` in $O(M^2 + M d)$ time.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite query coordinates.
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

        let m = self.m;
        let mut k_star = vec![0.0_f64; m];
        let mut dk_star = vec![0.0_f64; m * d];
        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for j in 0..m {
            let zj = &self.inducing[j * d..(j + 1) * d];
            let gk = &mut dk_star[j * d..(j + 1) * d];
            let k =
                eval_kernel_with_grad_a_fast(self.family, self.variance, &self.inv_l2, x, zj, gk);
            k_star[j] = k;
            let bj = self.beta[j];
            mean += k * bj;

            for axis in 0..d {
                mean_grad[axis] += gk[axis] * bj;
            }
        }

        let mut u = vec![0.0_f64; m];
        let mut w = vec![0.0_f64; m];
        self.chol_m.solve_lower(&k_star, &mut u)?;
        self.chol_a.solve_lower(&u, &mut w)?;

        let mut u_sq = 0.0_f64;
        let mut w_sq = 0.0_f64;

        for j in 0..m {
            u_sq += u[j] * u[j];
            w_sq += w[j] * w[j];
        }

        let variance = (self.variance - u_sq + w_sq).max(0.0);

        // grad(sigma^2) = -2 * (d k_*)^T L_M^{-T} (u - L_A^{-T} w)
        let mut a_inv_u = vec![0.0_f64; m];
        self.chol_a.solve_upper_t(&w, &mut a_inv_u)?;

        let mut diff = vec![0.0_f64; m];

        for j in 0..m {
            diff[j] = u[j] - a_inv_u[j];
        }

        let mut p_vec = vec![0.0_f64; m];
        self.chol_m.solve_upper_t(&diff, &mut p_vec)?;

        let mut var_grad = vec![0.0_f64; d];

        for j in 0..m {
            let coeff = -2.0 * p_vec[j];
            let gk = &dk_star[j * d..(j + 1) * d];

            for axis in 0..d {
                var_grad[axis] += coeff * gk[axis];
            }
        }

        Ok(GpPredictionWithGradient {
            mean,
            variance,
            std_dev: variance.sqrt(),
            mean_grad,
            variance_grad: var_grad,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_vfe_state(
    dim: usize,
    n: usize,
    m: usize,
    flat_x: &[f64],
    flat_z: &[f64],
    centered_y: &[f64],
    family: KernelFamily,
    variance: f64,
    inv_l2: &[f64],
    noise_variance: f64,
    jitter: f64,
) -> Result<VfeState> {
    let mut k_mm = vec![0.0_f64; m * m];

    for i in 0..m {
        let zi = &flat_z[i * dim..(i + 1) * dim];
        k_mm[i * m + i] = variance;

        for j in 0..i {
            let zj = &flat_z[j * dim..(j + 1) * dim];
            let k = eval_kernel_fast(family, variance, inv_l2, zi, zj);
            k_mm[i * m + j] = k;
            k_mm[j * m + i] = k;
        }
    }

    let mut chol_m = IncrementalCholesky::with_capacity(m);
    let mut cur_jitter = jitter * variance.max(1e-12);
    let mut work = k_mm.clone();
    let mut factored = false;

    for _ in 0..8 {
        for i in 0..m {
            work[i * m + i] = k_mm[i * m + i] + cur_jitter;
        }

        if chol_m.factor_dense_in_place(m, &work).is_ok() {
            factored = true;
            break;
        }

        work.copy_from_slice(&k_mm);
        cur_jitter *= 10.0;
    }

    if !factored {
        return Err(Error::LinearAlgebra(
            "VariationalGp K_MM Cholesky factorization failed",
        ));
    }

    // Build K_MN (m x n stored column-major by training point i: k_mn[i * m + j] = k(z_j, x_i))
    // and V = L_M^{-1} K_MN (same column-major layout: v_mat[i * m + j]).
    let mut k_mn = vec![0.0_f64; n * m];
    let mut v_mat = vec![0.0_f64; n * m];
    let mut v_fro_sq = 0.0_f64;

    for i in 0..n {
        let xi = &flat_x[i * dim..(i + 1) * dim];
        let k_col = &mut k_mn[i * m..(i + 1) * m];

        for j in 0..m {
            let zj = &flat_z[j * dim..(j + 1) * dim];
            k_col[j] = eval_kernel_fast(family, variance, inv_l2, zj, xi);
        }

        let v_col = &mut v_mat[i * m..(i + 1) * m];
        chol_m.solve_lower(k_col, v_col)?;

        for &val in v_col.iter() {
            v_fro_sq += val * val;
        }
    }

    // A = I_M + (1 / noise) * V * V^T
    let inv_noise = 1.0 / noise_variance;
    let inv_sigma = inv_noise.sqrt();
    let mut a_mat = vec![0.0_f64; m * m];

    for j in 0..m {
        a_mat[j * m + j] = 1.0;
    }

    for i in 0..n {
        let vi = &v_mat[i * m..(i + 1) * m];

        for r in 0..m {
            let vr = vi[r] * inv_noise;

            for c in 0..=r {
                a_mat[r * m + c] += vr * vi[c];
            }
        }
    }

    for r in 0..m {
        for c in (r + 1)..m {
            a_mat[r * m + c] = a_mat[c * m + r];
        }
    }

    let mut chol_a = IncrementalCholesky::with_capacity(m);
    chol_a.factor_dense_in_place(m, &a_mat)?;

    // b = (1 / sigma_n) * V * y_centered, c = L_A^{-1} b
    let mut b_vec = vec![0.0_f64; m];

    for i in 0..n {
        let yi = centered_y[i] * inv_sigma;
        let vi = &v_mat[i * m..(i + 1) * m];

        for j in 0..m {
            b_vec[j] += vi[j] * yi;
        }
    }

    let mut c_vec = vec![0.0_f64; m];
    chol_a.solve_lower(&b_vec, &mut c_vec)?;

    let mut w_vec = vec![0.0_f64; m];
    chol_a.solve_upper_t(&c_vec, &mut w_vec)?;

    let mut beta = vec![0.0_f64; m];
    chol_m.solve_upper_t(&w_vec, &mut beta)?;

    for slot in &mut beta {
        *slot *= inv_sigma;
    }

    // Residual r = y - K_NM beta, ||y||^2, ||c||^2, trace_gap = tr(K_NN) - ||V||_F^2.
    let mut y_sq = 0.0_f64;
    let mut c_sq = 0.0_f64;
    let mut resid = vec![0.0_f64; n];

    for i in 0..n {
        let yi = centered_y[i];
        y_sq += yi * yi;

        let k_col = &k_mn[i * m..(i + 1) * m];
        let mut pred_i = 0.0_f64;

        for j in 0..m {
            pred_i += k_col[j] * beta[j];
        }

        resid[i] = yi - pred_i;
    }

    for &ci in &c_vec {
        c_sq += ci * ci;
    }

    let trace_gap = ((n as f64) * variance - v_fro_sq).max(0.0);
    let log_det_a = chol_a.log_det();
    let elbo = -0.5 * (n as f64) * core::f64::consts::TAU.ln()
        - 0.5 * (n as f64) * noise_variance.ln()
        - 0.5 * log_det_a
        - 0.5 * inv_noise * (y_sq - c_sq).max(0.0)
        - 0.5 * inv_noise * trace_gap;

    Ok(VfeState {
        chol_m,
        chol_a,
        k_mn,
        beta,
        resid,
        elbo,
        trace_gap,
    })
}

struct VfeMleObjective<'a> {
    dim: usize,
    n: usize,
    m: usize,
    flat_x: &'a [f64],
    flat_z: &'a [f64],
    centered_y: &'a [f64],
    family: KernelFamily,
    is_ard: bool,
    n_ls: usize,
    opt_noise: bool,
    fixed_noise: f64,
    jitter: f64,
    bounds: &'a Bounds,
}

impl Objective for VfeMleObjective<'_> {
    fn dim(&self) -> usize {
        self.n_ls + 1 + usize::from(self.opt_noise)
    }

    fn eval(&self, theta: &[f64]) -> Result<f64> {
        let (kernel, noise) = unpack_theta(
            theta,
            self.family,
            self.is_ard,
            self.n_ls,
            self.opt_noise,
            self.fixed_noise,
        );
        let inv_l2 = precompute_inv_l2(&kernel, self.dim);
        let st = build_vfe_state(
            self.dim,
            self.n,
            self.m,
            self.flat_x,
            self.flat_z,
            self.centered_y,
            self.family,
            kernel.variance(),
            &inv_l2,
            noise,
            self.jitter,
        )?;

        if !st.elbo.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(-st.elbo)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let (kernel, noise) = unpack_theta(
            theta,
            self.family,
            self.is_ard,
            self.n_ls,
            self.opt_noise,
            self.fixed_noise,
        );
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(&kernel, self.dim);

        let st = build_vfe_state(
            self.dim,
            self.n,
            self.m,
            self.flat_x,
            self.flat_z,
            self.centered_y,
            self.family,
            variance,
            &inv_l2,
            noise,
            self.jitter,
        )?;

        if !st.elbo.is_finite() {
            return Err(Error::NonFinite);
        }

        let m = self.m;
        let n = self.n;
        let d = self.dim;
        let inv_noise = 1.0 / noise;

        // Compute A^{-1} (m x m) and K_MM^{-1} (m x m) via IncrementalCholesky::compute_inverse_into.
        let mut scratch = vec![0.0_f64; m * m];
        let mut a_inv = vec![0.0_f64; m * m];
        st.chol_a.compute_inverse_into(&mut scratch, &mut a_inv);

        // Build M_diff = L_M^{-T} (I_M - A^{-1}) L_M^{-1} = K_MM^{-1} - noise * Sigma_M.
        let mut l_m_inv_t = vec![0.0_f64; m * m];
        let mut k_mm_inv = vec![0.0_f64; m * m];
        st.chol_m
            .compute_inverse_into(&mut l_m_inv_t, &mut k_mm_inv);

        // Solve L_M^T * S_col = A^{-1} * L_M^{-1} -> sigma_scaled = L_M^{-T} A^{-1} L_M^{-1} = noise * Sigma_M.
        // Note column j of L_M^{-1} is row j of l_m_inv_t!
        let mut tmp_m = vec![0.0_f64; m];
        let mut sol_m = vec![0.0_f64; m];
        let mut p_mm = k_mm_inv.clone();

        for j in 0..m {
            let l_col_j = &l_m_inv_t[j * m..(j + 1) * m];

            for r in 0..m {
                let mut acc = 0.0_f64;

                for c in j..m {
                    acc += a_inv[r * m + c] * l_col_j[c];
                }

                tmp_m[r] = acc;
            }

            st.chol_m.solve_upper_t(&tmp_m, &mut sol_m)?;

            for r in 0..m {
                p_mm[r * m + j] -= sol_m[r];
            }
        }

        // Exact G_MN = dF / dK_MN (stored column-major i * m + j):
        //   G_MN[:, i] = beta * (resid[i] / noise) + P_MM * K_MN[:, i]
        // And G_MM = dF / dK_MM = -0.5 * (G_MN * K_NM) * K_MM^{-1}!
        let mut g_mn = vec![0.0_f64; n * m];
        let mut g_mn_knm = vec![0.0_f64; m * m];

        for i in 0..n {
            let alpha_i = st.resid[i] * inv_noise;
            let k_col = &st.k_mn[i * m..(i + 1) * m];
            let g_col = &mut g_mn[i * m..(i + 1) * m];

            for r in 0..m {
                let mut acc = st.beta[r] * alpha_i;
                let p_row = &p_mm[r * m..(r + 1) * m];

                for c in 0..m {
                    acc += p_row[c] * k_col[c];
                }

                g_col[r] = acc;
            }

            for r in 0..m {
                let gr = g_col[r];

                for c in 0..m {
                    g_mn_knm[r * m + c] += gr * k_col[c];
                }
            }
        }

        // G_MM = -0.5 * g_mn_knm * K_MM^{-1} (symmetrized).
        let mut g_mm = vec![0.0_f64; m * m];

        for r in 0..m {
            for c in 0..m {
                let mut acc = 0.0_f64;

                for k in 0..m {
                    acc += g_mn_knm[r * m + k] * k_mm_inv[k * m + c];
                }

                g_mm[r * m + c] = -0.5 * acc;
            }
        }

        // Accumulate d(ELBO) / d(log ls) and d(ELBO) / d(log var) in O(N M d + M^2 d)!
        let mut d_ls = vec![0.0_f64; self.n_ls];
        let mut d_var = -0.5 * (n as f64) * variance * inv_noise;

        // Contribution from K_MN:
        for i in 0..n {
            let xi = &self.flat_x[i * d..(i + 1) * d];
            let g_col = &g_mn[i * m..(i + 1) * m];

            for j in 0..m {
                let zj = &self.flat_z[j * d..(j + 1) * d];
                let mut r2 = 0.0_f64;

                for axis in 0..d {
                    let diff = zj[axis] - xi[axis];
                    r2 += diff * diff * inv_l2[axis];
                }

                let k_val = st.k_mn[i * m + j];
                let dk_dr2 = eval_dk_dr2(self.family, variance, r2);
                let g_ji = g_col[j];

                d_var += g_ji * k_val;

                let coeff = -2.0 * g_ji * dk_dr2;

                if self.is_ard {
                    for axis in 0..d {
                        let diff = zj[axis] - xi[axis];
                        d_ls[axis] += coeff * (diff * diff * inv_l2[axis]);
                    }
                } else {
                    d_ls[0] += coeff * r2;
                }
            }
        }

        // Contribution from K_MM:
        for r in 0..m {
            let zr = &self.flat_z[r * d..(r + 1) * d];
            d_var += g_mm[r * m + r] * variance;

            for c in 0..r {
                let zc = &self.flat_z[c * d..(c + 1) * d];
                let mut r2 = 0.0_f64;

                for axis in 0..d {
                    let diff = zr[axis] - zc[axis];
                    r2 += diff * diff * inv_l2[axis];
                }

                let k_rc = eval_kernel_from_r2(self.family, variance, r2);
                let dk_dr2 = eval_dk_dr2(self.family, variance, r2);
                let g_sym = g_mm[r * m + c] + g_mm[c * m + r];

                d_var += g_sym * k_rc;

                let coeff = -2.0 * g_sym * dk_dr2;

                if self.is_ard {
                    for axis in 0..d {
                        let diff = zr[axis] - zc[axis];
                        d_ls[axis] += coeff * (diff * diff * inv_l2[axis]);
                    }
                } else {
                    d_ls[0] += coeff * r2;
                }
            }
        }

        // Minimize negative ELBO -> negate gradients!
        for j in 0..self.n_ls {
            grad_out[j] = -d_ls[j];
        }

        grad_out[self.n_ls] = -d_var;

        if self.opt_noise {
            let mut tr_a_inv = 0.0_f64;

            for j in 0..m {
                tr_a_inv += a_inv[j * m + j];
            }

            let resid_sq: f64 = st.resid.iter().map(|&r| r * r).sum();
            let d_log_noise = -0.5 * ((n as f64) - (m as f64) + tr_a_inv)
                + 0.5 * (resid_sq + st.trace_gap) * inv_noise;
            grad_out[self.n_ls + 1] = -d_log_noise;
        }

        Ok(-st.elbo)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
    }
}

fn validate_and_pack(
    points: &[&[f64]],
    values: &[f64],
) -> Result<(usize, Vec<f64>, f64, Vec<f64>)> {
    let n = points.len();

    if n == 0 || values.len() != n {
        return Err(Error::DimensionMismatch {
            expected: n.max(1),
            actual: values.len(),
        });
    }

    let dim = points[0].len();

    if dim == 0 {
        return Err(Error::InvalidParameter(
            "VariationalGp dimension must be >= 1",
        ));
    }

    let prior_mean = values.iter().sum::<f64>() / (n as f64);
    let mut flat = Vec::with_capacity(n * dim);
    let mut centered_y = Vec::with_capacity(n);

    for (pt, &y) in points.iter().zip(values.iter()) {
        if pt.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                actual: pt.len(),
            });
        }

        if !y.is_finite() || !pt.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        flat.extend_from_slice(pt);
        centered_y.push(y - prior_mean);
    }

    Ok((dim, flat, prior_mean, centered_y))
}

fn select_inducing_farthest(
    n: usize,
    dim: usize,
    flat: &[f64],
    count: usize,
    seed: u64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(count * dim);
    let mut min_d2 = vec![f64::INFINITY; n];
    let mut rng = CounterRng::new(seed);
    let mut cur = (rng.next_u64() as usize) % n;

    for _ in 0..count {
        let pc = &flat[cur * dim..(cur + 1) * dim];
        out.extend_from_slice(pc);

        let mut best_idx = 0_usize;
        let mut best_d2 = -1.0_f64;

        for i in 0..n {
            let pi = &flat[i * dim..(i + 1) * dim];
            let mut d2 = 0.0_f64;

            for a in 0..dim {
                let diff = pi[a] - pc[a];
                d2 += diff * diff;
            }

            if d2 < min_d2[i] {
                min_d2[i] = d2;
            }

            if min_d2[i] > best_d2 {
                best_d2 = min_d2[i];
                best_idx = i;
            }
        }

        cur = best_idx;
    }

    out
}

#[inline]
fn eval_dk_dr2(family: KernelFamily, variance: f64, r2: f64) -> f64 {
    match family {
        KernelFamily::SquaredExponential => -0.5 * variance * (-0.5 * r2).exp(),
        KernelFamily::Matern32 => {
            let s = SQRT_3 * r2.sqrt();
            -1.5 * variance * (-s).exp()
        }
        KernelFamily::Matern52 => {
            let s = SQRT_5 * r2.sqrt();
            -(5.0 / 6.0) * variance * (1.0 + s) * (-s).exp()
        }
    }
}

fn unpack_theta(
    theta: &[f64],
    family: KernelFamily,
    is_ard: bool,
    n_ls: usize,
    opt_noise: bool,
    fixed_noise: f64,
) -> (GpKernel, f64) {
    let var = theta[n_ls].exp();
    let noise = if opt_noise {
        theta[n_ls + 1].exp()
    } else {
        fixed_noise
    };

    let kernel = if is_ard {
        let ls: Vec<f64> = theta[..n_ls].iter().map(|&t| t.exp()).collect();

        match family {
            KernelFamily::SquaredExponential => GpKernel::ArdSquaredExponential {
                length_scales: ls,
                variance: var,
            },
            KernelFamily::Matern32 => GpKernel::ArdMatern32 {
                length_scales: ls,
                variance: var,
            },
            KernelFamily::Matern52 => GpKernel::ArdMatern52 {
                length_scales: ls,
                variance: var,
            },
        }
    } else {
        let ls = theta[0].exp();

        match family {
            KernelFamily::SquaredExponential => GpKernel::SquaredExponential {
                length_scale: ls,
                variance: var,
            },
            KernelFamily::Matern32 => GpKernel::Matern32 {
                length_scale: ls,
                variance: var,
            },
            KernelFamily::Matern52 => GpKernel::Matern52 {
                length_scale: ls,
                variance: var,
            },
        }
    };

    (kernel, noise)
}
