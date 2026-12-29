//! Gradient-Enhanced Kriging (`IncrementalGek`) surrogate with single-block
//! `(d+1) × (d+1)` covariance assembly, direct warm-started analytical MLE,
//! and zero-allocation value + gradient prediction.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel, GpPrediction, GpPredictionWithGradient};
use minimancer_core::{AdjointEvalStats, AdjointObjective, Error, Result};

use crate::cholesky_inc::IncrementalCholesky;

use super::{
    GpGradPrediction, KernelFamily, SurrogateWorkspace, eval_gek_block_fast,
    eval_kernel_with_grad_a_fast, mle, precompute_inv_l2,
};

pub(crate) struct FactoredGekParts {
    pub(crate) dim: usize,
    pub(crate) n_sites: usize,
    pub(crate) kernel: GpKernel,
    pub(crate) value_noise: f64,
    pub(crate) grad_noise: f64,
    pub(crate) prior_mean: f64,
    pub(crate) points: Vec<f64>,
    pub(crate) observations: Vec<f64>,
    pub(crate) alpha: Vec<f64>,
    pub(crate) chol: IncrementalCholesky,
}

/// Gradient-Enhanced Kriging (`GEK`) surrogate pairing direct analytical-LML
/// hyperparameter fitting with single-block `(d+1) × (d+1)` assembly and
/// $O((N d)^2)$ incremental block Cholesky appends.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IncrementalGek {
    dim: usize,
    n_sites: usize,
    kernel: GpKernel,
    family: KernelFamily,
    variance: f64,
    inv_l2: Vec<f64>,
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
    /// Fit an [`IncrementalGek`] with explicit hyperparameters and reserved site capacity,
    /// assembling each `(d+1) × (d+1)` site-pair block strictly ONCE!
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

        let family = KernelFamily::from_kernel(&kernel);
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(&kernel, dim);

        let m = n * stride;
        let mut gram = vec![0.0_f64; m * m];
        let mut g_buf = vec![0.0_f64; dim];
        let mut block = vec![0.0_f64; stride * stride];

        // Single-pass symmetric block assembly: compute each (d+1)x(d+1) site-pair block ONCE!
        for i in 0..n {
            let pi = &flat[i * dim..(i + 1) * dim];
            let row_base = i * stride;

            for j in 0..=i {
                let pj = &flat[j * dim..(j + 1) * dim];
                let col_base = j * stride;

                eval_gek_block_fast(family, variance, &inv_l2, pi, pj, &mut block, &mut g_buf);

                for r in 0..stride {
                    let gr = (row_base + r) * m + col_base;
                    let br = r * stride;

                    for c in 0..stride {
                        let val = block[br + c];
                        gram[gr + c] = val;

                        if i != j {
                            gram[(col_base + c) * m + (row_base + r)] = val;
                        }
                    }
                }
            }
        }

        let mut chol = IncrementalCholesky::with_capacity(cap_sites * stride);
        let mut v_noise = value_noise.max(1e-9);
        let mut g_noise = grad_noise.max(1e-8);
        let mut prev_v_noise = 0.0_f64;
        let mut prev_g_noise = 0.0_f64;

        for attempt in 0..5 {
            let dv = v_noise - prev_v_noise;
            let dg = g_noise - prev_g_noise;

            for i in 0..n {
                let base = i * stride;
                gram[base * m + base] += dv;

                for r in 1..stride {
                    gram[(base + r) * m + (base + r)] += dg;
                }
            }

            prev_v_noise = v_noise;
            prev_g_noise = g_noise;

            if chol.factor_dense_in_place(m, &gram).is_ok() {
                break;
            }

            if attempt == 4 {
                return Err(Error::LinearAlgebra("GEK Cholesky factorization failed"));
            }

            v_noise *= 10.0;
            g_noise *= 10.0;
        }

        let mut tmp = vec![0.0_f64; m];
        let mut alpha = Vec::with_capacity(cap_sites * stride);
        alpha.resize(m, 0.0);
        chol.solve_spd(&observations, &mut tmp, &mut alpha)?;

        Ok(Self {
            dim,
            n_sites: n,
            kernel,
            family,
            variance,
            inv_l2,
            value_noise: v_noise,
            grad_noise: g_noise,
            prior_mean,
            points: flat,
            observations,
            alpha,
            chol,
        })
    }

    /// Fit hyperparameters via direct warm-started analytical-LML optimization
    /// using single-block `(d+1) × (d+1)` assembly and retaining `(L, alpha)`
    /// directly without discarding the final Cholesky factorization!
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
        mle::fit_gek_mle_direct(mle::GekMleInput {
            points,
            values,
            gradients,
            initial_kernel,
            value_noise,
            grad_noise,
            options,
            reserve_sites,
        })
    }

    /// Evaluate a batch of design points directly on an [`AdjointObjective`]
    /// ($1$ forward + $1$ adjoint solve per site, zero finite differences) and
    /// fit an [`IncrementalGek`] surrogate with explicit hyperparameters.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched points, non-finite adjoint evaluations, or
    /// Cholesky factorization failures.
    pub fn fit_adjoint<P: AdjointObjective + ?Sized>(
        problem: &P,
        points: &[&[f64]],
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        reserve_sites: usize,
    ) -> Result<(Self, AdjointEvalStats)> {
        let (values, flat_grads, stats) = eval_adjoint_batch(problem, points)?;
        let dim = problem.dim();
        let grad_refs: Vec<&[f64]> = (0..points.len())
            .map(|i| &flat_grads[i * dim..(i + 1) * dim])
            .collect();

        let gek = Self::fit(
            points,
            &values,
            &grad_refs,
            kernel,
            value_noise,
            grad_noise,
            reserve_sites,
        )?;

        Ok((gek, stats))
    }

    /// Evaluate a batch of design points directly on an [`AdjointObjective`]
    /// ($1$ forward + $1$ adjoint solve per site, zero finite differences) and
    /// fit an [`IncrementalGek`] surrogate with direct analytical-LML MLE
    /// hyperparameter optimization.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched points, non-finite adjoint evaluations, or
    /// MLE / Cholesky failures.
    pub fn fit_adjoint_mle<P: AdjointObjective + ?Sized>(
        problem: &P,
        points: &[&[f64]],
        initial_kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        options: GpFitOptions,
        reserve_sites: usize,
    ) -> Result<(Self, AdjointEvalStats)> {
        let (values, flat_grads, stats) = eval_adjoint_batch(problem, points)?;
        let dim = problem.dim();
        let grad_refs: Vec<&[f64]> = (0..points.len())
            .map(|i| &flat_grads[i * dim..(i + 1) * dim])
            .collect();

        let gek = Self::fit_mle(
            points,
            &values,
            &grad_refs,
            initial_kernel,
            value_noise,
            grad_noise,
            options,
            reserve_sites,
        )?;

        Ok((gek, stats))
    }

    pub(crate) fn from_factored(parts: FactoredGekParts) -> Self {
        let FactoredGekParts {
            dim,
            n_sites,
            kernel,
            value_noise,
            grad_noise,
            prior_mean,
            points,
            observations,
            alpha,
            chol,
        } = parts;
        let family = KernelFamily::from_kernel(&kernel);
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(&kernel, dim);

        Self {
            dim,
            n_sites,
            kernel,
            family,
            variance,
            inv_l2,
            value_noise,
            grad_noise,
            prior_mean,
            points,
            observations,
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

    /// Number of training sites.
    #[inline]
    #[must_use]
    pub const fn num_sites(&self) -> usize {
        self.n_sites
    }

    /// Total Cholesky observation rows `n_sites * (dim + 1)`.
    #[inline]
    #[must_use]
    pub const fn obs_rows(&self) -> usize {
        self.chol.len()
    }

    /// Borrow fitted kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Current value observation noise variance.
    #[inline]
    #[must_use]
    pub const fn value_noise(&self) -> f64 {
        self.value_noise
    }

    /// Current gradient observation noise variance.
    #[inline]
    #[must_use]
    pub const fn grad_noise(&self) -> f64 {
        self.grad_noise
    }

    /// Append a full `(x, y, grad)` site in $O(M^2)$ flops computing each
    /// `(d+1) × (d+1)` site-pair block strictly ONCE with zero warm allocations!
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
        self.append_site_core(x, y, Some(grad), ws)
    }

    /// Evaluate a single point `x` directly on an [`AdjointObjective`] ($1$
    /// forward + $1$ adjoint solve, zero finite differences) and append the
    /// resulting `(x, y, grad)` site in $O(M^2)$ flops with **zero warm-loop
    /// heap allocations** when site capacity and `ws` are pre-reserved.
    ///
    /// Returns the evaluated scalar value $f(x)$ and exact [`AdjointEvalStats`].
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-finite adjoint outputs, or non-SPD
    /// Cholesky updates.
    pub fn append_adjoint_site<P: AdjointObjective + ?Sized>(
        &mut self,
        problem: &P,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<(f64, AdjointEvalStats)> {
        let d = self.dim;

        if problem.dim() != d || x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: if problem.dim() != d {
                    problem.dim()
                } else {
                    x.len()
                },
            });
        }

        ws.ensure_dim(d);

        let y = problem.eval_value_and_grad(x, &mut ws.u_buf[..d])?;

        if !y.is_finite() || !ws.u_buf[..d].iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        self.append_site_core(x, y, None, ws)?;

        Ok((y, AdjointEvalStats::new(1, 1)))
    }

    /// Evaluate and incrementally append a batch of points directly from an
    /// [`AdjointObjective`] with **zero warm-loop heap allocations** when site
    /// capacity and `ws` are pre-reserved.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-finite adjoint outputs, or non-SPD
    /// Cholesky updates.
    pub fn append_adjoint_sites_batch<P: AdjointObjective + ?Sized>(
        &mut self,
        problem: &P,
        points: &[&[f64]],
        ws: &mut SurrogateWorkspace,
    ) -> Result<AdjointEvalStats> {
        let mut total = AdjointEvalStats::default();

        for &pt in points {
            let (_, step_stats) = self.append_adjoint_site(problem, pt, ws)?;
            total = total.merge(step_stats);
        }

        Ok(total)
    }

    fn append_site_core(
        &mut self,
        x: &[f64],
        y: f64,
        grad: Option<&[f64]>,
        ws: &mut SurrogateWorkspace,
    ) -> Result<()> {
        let d = self.dim;
        let stride = d + 1;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if let Some(g) = grad
            && g.len() != d
        {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: g.len(),
            });
        }

        let old_m = self.chol.len();
        let new_m = old_m + stride;
        ws.ensure_obs_dim(new_m, d);

        // Precompute all `n_sites` cross-blocks + self-block ONCE into `ws.gek_rows` (stride × new_m)!
        for j in 0..self.n_sites {
            let pj = &self.points[j * d..(j + 1) * d];
            let col_base = j * stride;

            eval_gek_block_fast(
                self.family,
                self.variance,
                &self.inv_l2,
                x,
                pj,
                &mut ws.block,
                &mut ws.g_buf,
            );

            for r in 0..stride {
                let dst = r * new_m + col_base;
                let src = r * stride;
                ws.gek_rows[dst..dst + stride].copy_from_slice(&ws.block[src..src + stride]);
            }
        }

        eval_gek_block_fast(
            self.family,
            self.variance,
            &self.inv_l2,
            x,
            x,
            &mut ws.block,
            &mut ws.g_buf,
        );

        for r in 0..stride {
            let dst = r * new_m + old_m;
            let src = r * stride;
            ws.gek_rows[dst..dst + stride].copy_from_slice(&ws.block[src..src + stride]);
        }

        for r in 0..stride {
            let row_slice = &ws.gek_rows[r * new_m..r * new_m + old_m + r];
            let diag_noise = if r == 0 {
                self.value_noise
            } else {
                self.grad_noise
            };
            let diag = ws.gek_rows[r * new_m + old_m + r] + diag_noise;

            if let Err(e) = self.chol.append_row(row_slice, diag) {
                let _ = self.chol.truncate(old_m);
                return Err(e);
            }
        }

        self.points.extend_from_slice(x);
        self.observations.push(y - self.prior_mean);

        match grad {
            Some(g) => self.observations.extend_from_slice(g),
            None => self.observations.extend_from_slice(&ws.u_buf[..d]),
        }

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
            let k = eval_kernel_with_grad_a_fast(
                self.family,
                self.variance,
                &self.inv_l2,
                x,
                pi,
                &mut ws.g_buf[..d],
            );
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
            self.variance,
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

        Ok((self.variance - v_sq).max(0.0))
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

    /// Zero-allocation posterior mean, variance, and exact spatial gradients
    /// stored inside `ws` (`ws.mean_grad(dim)`, `ws.variance_grad(dim)`,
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
        let stride = d + 1;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        let m = self.chol.len();
        ws.ensure_obs_dim(m, d);

        let mut mean = self.prior_mean;
        ws.mean_grad[..d].fill(0.0);

        for i in 0..self.n_sites {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;

            eval_gek_block_fast(
                self.family,
                self.variance,
                &self.inv_l2,
                x,
                pi,
                &mut ws.block,
                &mut ws.g_buf,
            );

            for c in 0..stride {
                let val = ws.block[c];
                ws.k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..stride {
                    let dv = ws.block[(p + 1) * stride + c];
                    ws.dk_star[p * m + base + c] = dv;
                    acc += dv * self.alpha[base + c];
                }

                ws.mean_grad[p] += acc;
            }
        }

        self.chol.solve_lower(&ws.k_star[..m], &mut ws.v[..m])?;
        self.chol
            .solve_upper_t(&ws.v[..m], &mut ws.k_inv_kstar[..m])?;

        let mut v_sq = 0.0_f64;

        for &vi in &ws.v[..m] {
            v_sq += vi * vi;
        }

        let variance = (self.variance - v_sq).max(0.0);
        let std_dev = variance.sqrt();

        for p in 0..d {
            let row = &ws.dk_star[p * m..(p + 1) * m];
            let mut dot = 0.0_f64;

            for i in 0..m {
                dot += row[i] * ws.k_inv_kstar[i];
            }

            ws.var_grad[p] = -2.0 * dot;
        }

        if std_dev > 0.0 {
            let inv_2sd = 0.5 / std_dev;

            for p in 0..d {
                ws.sd_grad[p] = ws.var_grad[p] * inv_2sd;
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

pub(crate) fn eval_adjoint_batch<P: AdjointObjective + ?Sized>(
    problem: &P,
    points: &[&[f64]],
) -> Result<(Vec<f64>, Vec<f64>, AdjointEvalStats)> {
    let n = points.len();
    let dim = problem.dim();

    if n == 0 {
        return Err(Error::InvalidParameter("at least one point is required"));
    }

    if dim == 0 {
        return Err(Error::InvalidParameter("GEK dimension must be >= 1"));
    }

    let mut values = Vec::with_capacity(n);
    let mut flat_grads = vec![0.0_f64; n * dim];
    let mut stats = AdjointEvalStats::default();

    for (i, &pt) in points.iter().enumerate() {
        if pt.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                actual: pt.len(),
            });
        }

        let grad_slot = &mut flat_grads[i * dim..(i + 1) * dim];
        let val = problem.eval_value_and_grad(pt, grad_slot)?;

        if !val.is_finite() || !grad_slot.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        values.push(val);
        stats.record_forward(1);
        stats.record_adjoint(1);
    }

    Ok((values, flat_grads, stats))
}
