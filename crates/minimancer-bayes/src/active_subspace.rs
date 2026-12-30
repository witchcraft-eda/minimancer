//! PLS and Constantine Active-Subspace Gradient-Enhanced Kriging
//! ([`ActiveSubspaceGek`]) for high-dimensional gradient-rich optimization.
//!
//! Extracts an $r$-dimensional orthonormal active subspace $W \in \mathbb{R}^{d \times r}$
//! ($r \ll d$) either from exact adjoint gradients via Constantine's gradient
//! covariance SVD (`SubspaceMethod::ActiveSubspace`, using an $O(N^2 d)$ dual
//! Gram eigen-reduction whenever $N \le d$) or via NIPALS Partial Least Squares
//! (`SubspaceMethod::Pls`), fits a low-dimensional [`IncrementalGek`] inside
//! $\mathbb{R}^r$, and pulls exact predictions and spatial gradients back to
//! $\mathbb{R}^d$ via $\nabla_x \mu = W \nabla_z \mu$, $\nabla_x \sigma^2 = W \nabla_z \sigma^2$.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel, GpPrediction, GpPredictionWithGradient};
use minimancer_core::{Error, Result};

use crate::surrogate::{IncrementalGek, IncrementalGp, SurrogateWorkspace};

/// Linear dimensionality-reduction strategy used by [`ActiveSubspaceGek`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SubspaceMethod {
    /// Constantine (2015) Active Subspace via leading eigenvectors of
    /// $C = \frac{1}{N} \sum_{i=1}^N \nabla f(x_i) \nabla f(x_i)^\top$.
    ActiveSubspace,
    /// Gradient-aware Partial Least Squares (`PLS` / NIPALS) extracting orthonormal
    /// latent directions maximizing covariance with $(y, \nabla f)$.
    Pls,
}

/// Configuration for [`ActiveSubspaceGek`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ActiveSubspaceOptions {
    /// Subspace extraction algorithm (default [`SubspaceMethod::ActiveSubspace`]).
    pub method: SubspaceMethod,
    /// Maximum subspace dimension $r_{\max} \le d$ (default `6`).
    pub max_subspace_dim: usize,
    /// Cumulative spectral energy threshold in `(0, 1]` for automatic rank selection
    /// (`1.0` keeps all `max_subspace_dim` components; default `0.99`).
    pub energy_threshold: f64,
    /// Value observation noise variance in the reduced GEK (default `1e-6`).
    pub value_noise: f64,
    /// Projected gradient observation noise variance in the reduced GEK (default `1e-5`).
    pub grad_noise: f64,
    /// Whether to run MLE hyperparameter optimization inside the reduced subspace (default `true`).
    pub optimize_hyperparams: bool,
    /// Maximum MLE iterations inside the reduced subspace (default `35`).
    pub mle_max_iters: usize,
}

impl Default for ActiveSubspaceOptions {
    fn default() -> Self {
        Self {
            method: SubspaceMethod::ActiveSubspace,
            max_subspace_dim: 6,
            energy_threshold: 0.99,
            value_noise: 1e-6,
            grad_noise: 1e-5,
            optimize_hyperparams: true,
            mle_max_iters: 35,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum ReducedSurrogate {
    Gek(IncrementalGek),
    Gp(IncrementalGp),
}

/// High-dimensional Active-Subspace / PLS Gradient-Enhanced Kriging surrogate.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ActiveSubspaceGek {
    input_dim: usize,
    subspace_dim: usize,
    method: SubspaceMethod,
    /// Center $\bar{x} \in \mathbb{R}^d$ subtracted prior to projection.
    center: Vec<f64>,
    /// Row-major `input_dim × subspace_dim` orthonormal basis $W$ ($W^\top W = I_r$).
    basis_w: Vec<f64>,
    /// Leading singular values (or PLS score norms) of the extracted subspace.
    singular_values: Vec<f64>,
    /// Inner reduced-dimension GEK (or GP fallback if GEK factorization fails).
    inner: ReducedSurrogate,
}

impl ActiveSubspaceGek {
    /// Fit an [`ActiveSubspaceGek`] to `points` ($N \times d$), `values` ($N$),
    /// and exact `gradients` ($N \times d$).
    ///
    /// # Errors
    ///
    /// Rejects empty/mismatched inputs, non-finite values, or inner surrogate failures.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        options: ActiveSubspaceOptions,
    ) -> Result<Self> {
        let n = points.len();

        if n < 2 || values.len() != n || gradients.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n.max(2),
                actual: values.len().min(gradients.len()),
            });
        }

        let d = points[0].len();

        if d == 0 || options.max_subspace_dim == 0 {
            return Err(Error::InvalidParameter(
                "ActiveSubspaceGek input_dim and max_subspace_dim must be >= 1",
            ));
        }

        if !options.energy_threshold.is_finite()
            || options.energy_threshold <= 0.0
            || options.energy_threshold > 1.0
        {
            return Err(Error::InvalidParameter(
                "ActiveSubspaceGek energy_threshold must be in (0, 1]",
            ));
        }

        let mut center = vec![0.0_f64; d];
        let mut flat_x = Vec::with_capacity(n * d);
        let mut flat_g = Vec::with_capacity(n * d);

        for i in 0..n {
            if points[i].len() != d || gradients[i].len() != d {
                return Err(Error::DimensionMismatch {
                    expected: d,
                    actual: points[i].len().min(gradients[i].len()),
                });
            }

            if !values[i].is_finite()
                || !points[i].iter().all(|v| v.is_finite())
                || !gradients[i].iter().all(|v| v.is_finite())
            {
                return Err(Error::NonFinite);
            }

            for j in 0..d {
                center[j] += points[i][j];
            }

            flat_x.extend_from_slice(points[i]);
            flat_g.extend_from_slice(gradients[i]);
        }

        let inv_n = 1.0 / (n as f64);

        for slot in &mut center {
            *slot *= inv_n;
        }

        let max_r = options.max_subspace_dim.min(d).min(n);

        let (basis_w, singular_values, r) = match options.method {
            SubspaceMethod::ActiveSubspace => {
                extract_active_subspace_svd(n, d, &flat_g, max_r, options.energy_threshold)
            }
            SubspaceMethod::Pls => {
                extract_pls_subspace(n, d, &flat_x, &center, values, &flat_g, max_r)
            }
        };

        // Project points z_i = W^T (x_i - center) and gradients g_{z,i} = W^T g_i.
        let mut z_pts = Vec::with_capacity(n);
        let mut gz_pts = Vec::with_capacity(n);

        for i in 0..n {
            let xi = &flat_x[i * d..(i + 1) * d];
            let gi = &flat_g[i * d..(i + 1) * d];
            let mut zi = vec![0.0_f64; r];
            let mut gzi = vec![0.0_f64; r];

            for axis in 0..d {
                let dx = xi[axis] - center[axis];
                let gx = gi[axis];
                let w_row = &basis_w[axis * r..(axis + 1) * r];

                for c in 0..r {
                    zi[c] += dx * w_row[c];
                    gzi[c] += gx * w_row[c];
                }
            }

            z_pts.push(zi);
            gz_pts.push(gzi);
        }

        let z_refs: Vec<&[f64]> = z_pts.iter().map(Vec::as_slice).collect();
        let gz_refs: Vec<&[f64]> = gz_pts.iter().map(Vec::as_slice).collect();

        // Estimate reasonable initial length scales per reduced coordinate.
        let mut init_ls = vec![0.5_f64; r];

        for c in 0..r {
            let mut z_min = f64::INFINITY;
            let mut z_max = f64::NEG_INFINITY;

            for zi in &z_pts {
                z_min = z_min.min(zi[c]);
                z_max = z_max.max(zi[c]);
            }

            init_ls[c] = (0.4 * (z_max - z_min)).clamp(0.05, 5.0);
        }

        let y_mean = values.iter().sum::<f64>() * inv_n;
        let y_var =
            (values.iter().map(|&y| (y - y_mean).powi(2)).sum::<f64>() * inv_n).clamp(1e-4, 1e6);

        let init_kernel = GpKernel::ArdMatern52 {
            length_scales: init_ls,
            variance: y_var,
        };

        let fit_opts = GpFitOptions::default()
            .with_max_iters(options.mle_max_iters)
            .with_length_scale_bounds(1e-2, 20.0);

        let inner = if options.optimize_hyperparams {
            match IncrementalGek::fit_mle(
                &z_refs,
                values,
                &gz_refs,
                init_kernel.clone(),
                options.value_noise,
                options.grad_noise,
                fit_opts,
                n + 8,
            ) {
                Ok(gek) => ReducedSurrogate::Gek(gek),
                Err(_) => match IncrementalGek::fit(
                    &z_refs,
                    values,
                    &gz_refs,
                    init_kernel.clone(),
                    options.value_noise.max(1e-5),
                    options.grad_noise.max(1e-4),
                    n + 8,
                ) {
                    Ok(gek) => ReducedSurrogate::Gek(gek),
                    Err(_) => ReducedSurrogate::Gp(IncrementalGp::fit_mle(
                        &z_refs,
                        values,
                        init_kernel,
                        options.value_noise.max(1e-5),
                        fit_opts,
                        n + 8,
                    )?),
                },
            }
        } else {
            match IncrementalGek::fit(
                &z_refs,
                values,
                &gz_refs,
                init_kernel.clone(),
                options.value_noise,
                options.grad_noise,
                n + 8,
            ) {
                Ok(gek) => ReducedSurrogate::Gek(gek),
                Err(_) => ReducedSurrogate::Gp(IncrementalGp::fit(
                    &z_refs,
                    values,
                    init_kernel,
                    options.value_noise.max(1e-5),
                    n + 8,
                )?),
            }
        };

        Ok(Self {
            input_dim: d,
            subspace_dim: r,
            method: options.method,
            center,
            basis_w,
            singular_values,
            inner,
        })
    }

    /// Original ambient input dimensionality $d$.
    #[inline]
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Extracted active subspace dimensionality $r \le d$.
    #[inline]
    #[must_use]
    pub const fn subspace_dim(&self) -> usize {
        self.subspace_dim
    }

    /// Subspace extraction method used.
    #[inline]
    #[must_use]
    pub const fn method(&self) -> SubspaceMethod {
        self.method
    }

    /// Borrow the row-major `input_dim × subspace_dim` orthonormal basis $W$.
    #[inline]
    #[must_use]
    pub fn basis(&self) -> &[f64] {
        &self.basis_w
    }

    /// Borrow the leading singular values (or PLS score weights) of the subspace.
    #[inline]
    #[must_use]
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// Project a high-dimensional point `x` ($d$) into reduced coordinates $z = W^\top (x - \bar{x})$ ($r$).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite inputs.
    pub fn project(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.input_dim {
            return Err(Error::DimensionMismatch {
                expected: self.input_dim,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let r = self.subspace_dim;
        let mut z = vec![0.0_f64; r];

        for axis in 0..self.input_dim {
            let dx = x[axis] - self.center[axis];
            let w_row = &self.basis_w[axis * r..(axis + 1) * r];

            for c in 0..r {
                z[c] += dx * w_row[c];
            }
        }

        Ok(z)
    }

    /// Predict posterior mean and variance at ambient point `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension, non-finite coordinates, or inner prediction errors.
    pub fn predict(&self, x: &[f64]) -> Result<GpPrediction> {
        let z = self.project(x)?;
        let r = self.subspace_dim;
        let mut ws = SurrogateWorkspace::with_capacity(
            match &self.inner {
                ReducedSurrogate::Gek(g) => g.obs_rows(),
                ReducedSurrogate::Gp(g) => g.len(),
            },
            r,
        );

        match &self.inner {
            ReducedSurrogate::Gek(gek) => gek.predict_with_workspace(&z, &mut ws),
            ReducedSurrogate::Gp(gp) => gp.predict_with_workspace(&z, &mut ws),
        }
    }

    /// Predict posterior mean, variance, and exact pulled-back ambient gradients
    /// $\nabla_x \mu = W \nabla_z \mu$, $\nabla_x \sigma^2 = W \nabla_z \sigma^2$.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension, non-finite coordinates, or inner prediction errors.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient> {
        let z = self.project(x)?;
        let pred_z = match &self.inner {
            ReducedSurrogate::Gek(gek) => gek.predict_with_gradient(&z)?,
            ReducedSurrogate::Gp(gp) => gp.predict_with_gradient(&z)?,
        };

        let d = self.input_dim;
        let r = self.subspace_dim;
        let mut mean_grad = vec![0.0_f64; d];
        let mut variance_grad = vec![0.0_f64; d];

        for axis in 0..d {
            let w_row = &self.basis_w[axis * r..(axis + 1) * r];
            let mut gm = 0.0_f64;
            let mut gv = 0.0_f64;

            for c in 0..r {
                gm += w_row[c] * pred_z.mean_grad[c];
                gv += w_row[c] * pred_z.variance_grad[c];
            }

            mean_grad[axis] = gm;
            variance_grad[axis] = gv;
        }

        Ok(GpPredictionWithGradient {
            mean: pred_z.mean,
            variance: pred_z.variance,
            std_dev: pred_z.std_dev,
            mean_grad,
            variance_grad,
        })
    }
}

/// Extract Constantine's Active Subspace via exact symmetric eigendecomposition
/// of $G^\top G$ (when $N \le d$, $O(N^2 d)$) or $G G^\top$ (when $d < N$, $O(N d^2)$).
fn extract_active_subspace_svd(
    n: usize,
    d: usize,
    flat_g: &[f64],
    max_r: usize,
    energy_threshold: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    let inv_n = 1.0 / (n as f64);

    if n <= d {
        // Dual Gram matrix M = (1/N) G_rows * G_rows^T (n x n).
        let mut gram = vec![0.0_f64; n * n];

        for i in 0..n {
            let gi = &flat_g[i * d..(i + 1) * d];

            for j in 0..=i {
                let gj = &flat_g[j * d..(j + 1) * d];
                let mut dot = 0.0_f64;

                for axis in 0..d {
                    dot += gi[axis] * gj[axis];
                }

                let val = dot * inv_n;
                gram[i * n + j] = val;
                gram[j * n + i] = val;
            }
        }

        let (eigs, vecs) = symmetric_jacobi_eigen(&gram, n);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eigs[b].total_cmp(&eigs[a]));

        let total_energy: f64 = eigs.iter().map(|&e| e.max(0.0)).sum();
        let r = pick_rank(&order, &eigs, max_r, energy_threshold, total_energy);

        let mut basis_w = vec![0.0_f64; d * r];
        let mut svs = Vec::with_capacity(r);

        for c in 0..r {
            let idx = order[c];
            let eig = eigs[idx].max(0.0);
            svs.push(eig.sqrt());

            // w_c = G^T v_c / ||G^T v_c||
            let mut col = vec![0.0_f64; d];

            for i in 0..n {
                let coeff = vecs[i * n + idx];
                let gi = &flat_g[i * d..(i + 1) * d];

                for axis in 0..d {
                    col[axis] += coeff * gi[axis];
                }
            }

            // Modified Gram-Schmidt against previously accepted columns for exact orthonormality.
            orthonormalize_column(&mut col, &basis_w, d, r, c);

            for axis in 0..d {
                basis_w[axis * r + c] = col[axis];
            }
        }

        (basis_w, svs, r)
    } else {
        // Primal covariance matrix C = (1/N) G^T G (d x d).
        let mut cov = vec![0.0_f64; d * d];

        for i in 0..n {
            let gi = &flat_g[i * d..(i + 1) * d];

            for a in 0..d {
                let ga = gi[a] * inv_n;

                for b in 0..=a {
                    cov[a * d + b] += ga * gi[b];
                }
            }
        }

        for a in 0..d {
            for b in (a + 1)..d {
                cov[a * d + b] = cov[b * d + a];
            }
        }

        let (eigs, vecs) = symmetric_jacobi_eigen(&cov, d);
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| eigs[b].total_cmp(&eigs[a]));

        let total_energy: f64 = eigs.iter().map(|&e| e.max(0.0)).sum();
        let r = pick_rank(&order, &eigs, max_r, energy_threshold, total_energy);

        let mut basis_w = vec![0.0_f64; d * r];
        let mut svs = Vec::with_capacity(r);

        for c in 0..r {
            let idx = order[c];
            svs.push(eigs[idx].max(0.0).sqrt());

            for axis in 0..d {
                basis_w[axis * r + c] = vecs[axis * d + idx];
            }
        }

        (basis_w, svs, r)
    }
}

/// Gradient-augmented NIPALS Partial Least Squares (`PLS`) subspace extraction.
fn extract_pls_subspace(
    n: usize,
    d: usize,
    flat_x: &[f64],
    center: &[f64],
    values: &[f64],
    flat_g: &[f64],
    max_r: usize,
) -> (Vec<f64>, Vec<f64>, usize) {
    let mut x_res = vec![0.0_f64; n * d];

    for i in 0..n {
        for j in 0..d {
            x_res[i * d + j] = flat_x[i * d + j] - center[j];
        }
    }

    let y_mean = values.iter().sum::<f64>() / (n as f64);
    let mut y_res: Vec<f64> = values.iter().map(|&y| y - y_mean).collect();
    let mut g_res = flat_g.to_vec();

    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(max_r);
    let mut weights: Vec<f64> = Vec::with_capacity(max_r);

    for _ in 0..max_r {
        // Combine X^T y_res direction with leading mean-gradient alignment!
        let mut w = vec![0.0_f64; d];

        for i in 0..n {
            let yi = y_res[i];
            let xi = &x_res[i * d..(i + 1) * d];

            for j in 0..d {
                w[j] += xi[j] * yi;
            }
        }

        let mut w_norm = l2_norm(&w);

        if w_norm <= 1e-14 {
            // Fall back to residual gradient energy direction if y_res is exhausted.
            for i in 0..n {
                let gi = &g_res[i * d..(i + 1) * d];
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };

                for j in 0..d {
                    w[j] += s * gi[j];
                }
            }

            w_norm = l2_norm(&w);
        }

        // Deflate w against previously extracted orthonormal basis columns.
        for prev in &cols {
            let proj = dot_slice(&w, prev);

            for j in 0..d {
                w[j] -= proj * prev[j];
            }
        }

        let norm_after = l2_norm(&w);

        if norm_after <= 1e-12 {
            break;
        }

        for slot in &mut w {
            *slot /= norm_after;
        }

        // Compute latent scores t = X_res * w and deflate X_res, y_res, g_res.
        let mut t = vec![0.0_f64; n];
        let mut t_sq = 0.0_f64;

        for i in 0..n {
            let xi = &x_res[i * d..(i + 1) * d];
            let ti = dot_slice(xi, &w);
            t[i] = ti;
            t_sq += ti * ti;
        }

        if t_sq > 1e-18 {
            let mut p_load = vec![0.0_f64; d];
            let mut q_load = 0.0_f64;

            for i in 0..n {
                let ti = t[i];
                q_load += ti * y_res[i];
                let xi = &x_res[i * d..(i + 1) * d];

                for j in 0..d {
                    p_load[j] += ti * xi[j];
                }
            }

            let inv_t_sq = 1.0 / t_sq;
            q_load *= inv_t_sq;

            for slot in &mut p_load {
                *slot *= inv_t_sq;
            }

            for i in 0..n {
                let ti = t[i];
                y_res[i] -= ti * q_load;
                let xi = &mut x_res[i * d..(i + 1) * d];

                for j in 0..d {
                    xi[j] -= ti * p_load[j];
                }
            }
        }

        for i in 0..n {
            let gi = &mut g_res[i * d..(i + 1) * d];
            let proj = dot_slice(gi, &w);

            for j in 0..d {
                gi[j] -= proj * w[j];
            }
        }

        weights.push(w_norm);
        cols.push(w);
    }

    if cols.is_empty() {
        let mut e0 = vec![0.0_f64; d];
        e0[0] = 1.0;
        cols.push(e0);
        weights.push(1.0);
    }

    let r = cols.len();
    let mut basis_w = vec![0.0_f64; d * r];

    for (c, col) in cols.iter().enumerate() {
        for axis in 0..d {
            basis_w[axis * r + c] = col[axis];
        }
    }

    (basis_w, weights, r)
}

fn pick_rank(
    order: &[usize],
    eigs: &[f64],
    max_r: usize,
    energy_threshold: f64,
    total_energy: f64,
) -> usize {
    if total_energy <= 1e-24 {
        return 1;
    }

    let mut cum = 0.0_f64;
    let mut r = 0_usize;

    for &idx in order.iter().take(max_r) {
        let e = eigs[idx].max(0.0);

        if r > 0 && e <= 1e-14 * eigs[order[0]].max(1.0) {
            break;
        }

        cum += e;
        r += 1;

        if cum / total_energy >= energy_threshold {
            break;
        }
    }

    r.max(1)
}

fn orthonormalize_column(col: &mut [f64], basis_w: &[f64], d: usize, r: usize, cur_col: usize) {
    for _pass in 0..2 {
        for prev in 0..cur_col {
            let mut proj = 0.0_f64;

            for axis in 0..d {
                proj += col[axis] * basis_w[axis * r + prev];
            }

            for axis in 0..d {
                col[axis] -= proj * basis_w[axis * r + prev];
            }
        }
    }

    let nrm = l2_norm(col);

    if nrm > 1e-14 {
        let inv = 1.0 / nrm;

        for slot in col.iter_mut() {
            *slot *= inv;
        }
    } else {
        // Fallback: pick canonical basis axis least aligned with prior columns.
        for candidate in 0..d {
            col.fill(0.0);
            col[candidate] = 1.0;

            for prev in 0..cur_col {
                let proj = basis_w[candidate * r + prev];

                for axis in 0..d {
                    col[axis] -= proj * basis_w[axis * r + prev];
                }
            }

            let cn = l2_norm(col);

            if cn > 1e-8 {
                let inv = 1.0 / cn;

                for slot in col.iter_mut() {
                    *slot *= inv;
                }

                break;
            }
        }
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }

    s
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    dot_slice(v, v).sqrt()
}

fn symmetric_jacobi_eigen(a_in: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; m * m];

    for i in 0..m {
        v[i * m + i] = 1.0;
    }

    for _ in 0..60_usize {
        let mut max_off = 0.0_f64;

        for p in 0..m {
            for q in (p + 1)..m {
                max_off = max_off.max(a[p * m + q].abs());
            }
        }

        if max_off <= 1e-13 {
            break;
        }

        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];

                if apq.abs() <= 1e-15 * (a[p * m + p].abs() + a[q * m + q].abs()).max(1e-30) {
                    continue;
                }

                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for k in 0..m {
                    if k == p || k == q {
                        continue;
                    }

                    let akp = a[k * m + p];
                    let akq = a[k * m + q];
                    let new_p = c * akp - s * akq;
                    let new_q = s * akp + c * akq;
                    a[k * m + p] = new_p;
                    a[p * m + k] = new_p;
                    a[k * m + q] = new_q;
                    a[q * m + k] = new_q;
                }

                for k in 0..m {
                    let vkp = v[k * m + p];
                    let vkq = v[k * m + q];
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut eigs = Vec::with_capacity(m);

    for i in 0..m {
        eigs.push(a[i * m + i]);
    }

    (eigs, v)
}
