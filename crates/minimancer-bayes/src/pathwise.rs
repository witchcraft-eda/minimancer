//! Wilson et al. (2020) Pathwise Random Fourier Features (`RFF`) + exact
//! Matheron Posterior Update Thompson Sampling ([`PathwiseGpSampler`]).
//!
//! Draws continuous, differentiable exact-posterior function realizations
//!
//! $$f^{(s)}(x) = \bar{y} + \sum_{m=1}^{M} w_m^{(s)} \sqrt{\frac{2\sigma_f^2}{M}} \cos(\boldsymbol{\omega}_m^\top x + b_m) + \sum_{i=1}^{N} v_i^{(s)} k(x, x_i)$$
//!
//! supporting **Squared Exponential**, **Matérn-3/2**, and **Matérn-5/2**
//! (isotropic & ARD) via exact Bochner spectral densities (Gaussian / Gamma-mixed
//! multivariate Student-$t$). Scales cleanly to batch sizes $q = 16\text{–}256$
//! in $O(q)$ per sample with exact analytical gradients!
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::OwenSobol;
use minimancer_core::{CounterRng, Error, Result};

use crate::surrogate::{
    IncrementalGp, KernelFamily, eval_kernel_fast, eval_kernel_with_grad_a_fast,
    kernel_length_scale_at, precompute_inv_l2,
};

/// Configuration for [`PathwiseGpSampler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PathwiseSampleOptions {
    /// Number of Random Fourier Features $M$ approximating the stationary GP prior (default `256`).
    pub num_features: usize,
    /// Deterministic PRNG seed for spectral frequencies and sample draws (default `42`).
    pub seed: u64,
}

impl Default for PathwiseSampleOptions {
    fn default() -> Self {
        Self {
            num_features: 256,
            seed: 42,
        }
    }
}

/// A single continuous, differentiable function draw $f^{(s)}(\cdot)$ from an
/// [`IncrementalGp`] posterior produced by [`PathwiseGpSampler`].
#[derive(Clone, Debug)]
pub struct PathwisePosteriorSample<'a> {
    sampler: &'a PathwiseGpSampler<'a>,
    weights: Vec<f64>,
    matheron_v: Vec<f64>,
}

impl PathwisePosteriorSample<'_> {
    /// Evaluate the sampled posterior function $f^{(s)}(x)$ at `x` in $O((M + N) d)$ time.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn eval(&self, x: &[f64]) -> Result<f64> {
        let s = self.sampler;
        let d = s.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let mut prior_val = 0.0_f64;

        for m in 0..s.num_features {
            let om = &s.omega[m * d..(m + 1) * d];
            let mut dot = s.phases[m];

            for axis in 0..d {
                dot += om[axis] * x[axis];
            }

            prior_val += self.weights[m] * dot.cos();
        }

        prior_val *= s.rff_scale;

        let mut update_val = 0.0_f64;
        let pts = s.gp.points();
        let n = s.gp.len();

        for i in 0..n {
            let pi = &pts[i * d..(i + 1) * d];
            let k_i = eval_kernel_fast(s.family, s.variance, &s.inv_l2, x, pi);
            update_val += self.matheron_v[i] * k_i;
        }

        Ok(s.gp.prior_mean() + prior_val + update_val)
    }

    /// Evaluate both $f^{(s)}(x)$ and its exact spatial gradient $\nabla_x f^{(s)}(x)$
    /// into `grad_out` (`len == dim`).
    ///
    /// # Errors
    ///
    /// Rejects wrong slice lengths or non-finite inputs.
    pub fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let s = self.sampler;
        let d = s.dim;

        if x.len() != d || grad_out.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len().min(grad_out.len()),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        grad_out.fill(0.0);
        let mut prior_val = 0.0_f64;

        for m in 0..s.num_features {
            let om = &s.omega[m * d..(m + 1) * d];
            let mut arg = s.phases[m];

            for axis in 0..d {
                arg += om[axis] * x[axis];
            }

            let wm = self.weights[m] * s.rff_scale;
            prior_val += wm * arg.cos();
            let grad_coeff = -wm * arg.sin();

            for axis in 0..d {
                grad_out[axis] += grad_coeff * om[axis];
            }
        }

        let mut update_val = 0.0_f64;
        let mut gk = vec![0.0_f64; d];
        let pts = s.gp.points();
        let n = s.gp.len();

        for i in 0..n {
            let pi = &pts[i * d..(i + 1) * d];
            let k_i = eval_kernel_with_grad_a_fast(s.family, s.variance, &s.inv_l2, x, pi, &mut gk);
            let vi = self.matheron_v[i];
            update_val += vi * k_i;

            for axis in 0..d {
                grad_out[axis] += vi * gk[axis];
            }
        }

        Ok(s.gp.prior_mean() + prior_val + update_val)
    }
}

/// Wilson et al. (2020) Pathwise RFF + Matheron GP Posterior Sampler.
///
/// Precomputes the $N \times M$ training feature matrix $\Phi(X)$ ONCE so
/// drawing $q = 16\text{–}256$ posterior functions and minimizing them over a
/// shared candidate set runs in $O(q)$ per sample!
#[derive(Clone, Debug)]
pub struct PathwiseGpSampler<'a> {
    gp: &'a IncrementalGp,
    dim: usize,
    num_features: usize,
    family: KernelFamily,
    variance: f64,
    inv_l2: Vec<f64>,
    rff_scale: f64,
    /// Row-major `num_features × dim` spectral frequencies $\omega_m$.
    omega: Vec<f64>,
    /// Phases $b_m \sim \mathrm{Uniform}[0, 2\pi)$ (`len == num_features`).
    phases: Vec<f64>,
    /// Row-major `n × num_features` cached training features $\Phi(X)$.
    phi_train: Vec<f64>,
}

impl<'a> PathwiseGpSampler<'a> {
    /// Construct a [`PathwiseGpSampler`] for an [`IncrementalGp`], sampling exact
    /// Bochner spectral frequencies and caching $\Phi(X)$.
    ///
    /// # Errors
    ///
    /// Rejects `num_features == 0` or empty GP.
    pub fn new(gp: &'a IncrementalGp, options: PathwiseSampleOptions) -> Result<Self> {
        if options.num_features == 0 {
            return Err(Error::InvalidParameter(
                "PathwiseSampleOptions num_features must be >= 1",
            ));
        }

        if gp.is_empty() {
            return Err(Error::InvalidParameter(
                "PathwiseGpSampler requires a non-empty IncrementalGp",
            ));
        }

        let d = gp.dim();
        let n = gp.len();
        let m_feat = options.num_features;
        let kernel = gp.kernel();
        let family = KernelFamily::from_kernel(kernel);
        let variance = kernel.variance();
        let inv_l2 = precompute_inv_l2(kernel, d);
        let inv_l: Vec<f64> = (0..d)
            .map(|axis| 1.0 / kernel_length_scale_at(kernel, axis).max(1e-12))
            .collect();

        let mut rng = CounterRng::new(options.seed);
        let mut omega = vec![0.0_f64; m_feat * d];
        let mut phases = vec![0.0_f64; m_feat];

        for m in 0..m_feat {
            // Exact Bochner spectral scale factor for stationary SE / Matérn-3/2 / Matérn-5/2:
            //   SE: scale = 1.0
            //   Matérn-nu: omega = (g / l) / sqrt(Gamma(nu, 1) / nu)
            let scale = match family {
                KernelFamily::SquaredExponential => 1.0,
                KernelFamily::Matern32 => {
                    let g = sample_gamma_marsaglia(1.5, &mut rng);
                    (1.5 / g.max(1e-12)).sqrt()
                }
                KernelFamily::Matern52 => {
                    let g = sample_gamma_marsaglia(2.5, &mut rng);
                    (2.5 / g.max(1e-12)).sqrt()
                }
            };

            let om = &mut omega[m * d..(m + 1) * d];

            for axis in 0..d {
                om[axis] = rng.next_normal() * inv_l[axis] * scale;
            }

            phases[m] = rng.next_f64() * core::f64::consts::TAU;
        }

        let rff_scale = (2.0 * variance / (m_feat as f64)).sqrt();
        let pts = gp.points();
        let mut phi_train = vec![0.0_f64; n * m_feat];

        for i in 0..n {
            let pi = &pts[i * d..(i + 1) * d];
            let phi_row = &mut phi_train[i * m_feat..(i + 1) * m_feat];

            for m in 0..m_feat {
                let om = &omega[m * d..(m + 1) * d];
                let mut arg = phases[m];

                for axis in 0..d {
                    arg += om[axis] * pi[axis];
                }

                phi_row[m] = rff_scale * arg.cos();
            }
        }

        Ok(Self {
            gp,
            dim: d,
            num_features: m_feat,
            family,
            variance,
            inv_l2,
            rff_scale,
            omega,
            phases,
            phi_train,
        })
    }

    /// Draw `q` independent exact posterior function realizations $f^{(0)}, \dots, f^{(q-1)}$
    /// in $O(q (N M + N^2))$ time.
    ///
    /// # Errors
    ///
    /// Propagates triangular solve failures.
    pub fn draw_samples(&self, q: usize, seed: u64) -> Result<Vec<PathwisePosteriorSample<'_>>> {
        let n = self.gp.len();
        let m_feat = self.num_features;
        let chol = self.gp.cholesky();
        let centered_y = self.gp.centered_y();
        let noise_sd = self.gp.noise_variance().max(0.0).sqrt();

        let mut rng = CounterRng::new(seed);
        let mut samples = Vec::with_capacity(q);
        let mut rhs = vec![0.0_f64; n];
        let mut tmp = vec![0.0_f64; n];

        for _ in 0..q {
            let mut weights = vec![0.0_f64; m_feat];

            for slot in &mut weights {
                *slot = rng.next_normal();
            }

            // rhs = (y - prior_mean) - Phi(X) * w - eps, eps ~ N(0, noise_var * I)
            for i in 0..n {
                let phi_row = &self.phi_train[i * m_feat..(i + 1) * m_feat];
                let mut f_prior_i = 0.0_f64;

                for m in 0..m_feat {
                    f_prior_i += phi_row[m] * weights[m];
                }

                let eps = noise_sd * rng.next_normal();
                rhs[i] = centered_y[i] - f_prior_i - eps;
            }

            let mut matheron_v = vec![0.0_f64; n];
            chol.solve_spd(&rhs, &mut tmp, &mut matheron_v)?;

            samples.push(PathwisePosteriorSample {
                sampler: self,
                weights,
                matheron_v,
            });
        }

        Ok(samples)
    }

    /// Evaluate `q` posterior samples across a shared slice of `candidates`
    /// (row-major `n_cand * dim`), computing the shared candidate RFF & kernel
    /// rows ONCE so batch Thompson Sampling scales to $q = 16\text{–}256$ in
    /// strictly $O(n_{\text{cand}} (M + N) d + n_{\text{cand}} (M + N) q)$ time!
    ///
    /// Returns `(best_cand_idx, best_sampled_value)` for each of the `q` draws.
    ///
    /// # Errors
    ///
    /// Rejects empty candidate sets, dimension mismatches, or solve failures.
    pub fn minimize_over_candidates(
        &self,
        candidates_flat: &[f64],
        n_cand: usize,
        q: usize,
        seed: u64,
    ) -> Result<Vec<(usize, f64)>> {
        let d = self.dim;

        if n_cand == 0 || q == 0 || candidates_flat.len() != n_cand * d {
            return Err(Error::DimensionMismatch {
                expected: n_cand.max(1) * d,
                actual: candidates_flat.len(),
            });
        }

        let samples = self.draw_samples(q, seed)?;
        let n = self.gp.len();
        let m_feat = self.num_features;
        let pts = self.gp.points();
        let prior_mean = self.gp.prior_mean();

        let mut best_idx = vec![0_usize; q];
        let mut best_val = vec![f64::INFINITY; q];

        // Reusable per-candidate feature & kernel vectors (O(M + N) memory — zero O(n_cand * M) alloc!).
        let mut phi_c = vec![0.0_f64; m_feat];
        let mut k_c = vec![0.0_f64; n];

        for c in 0..n_cand {
            let xc = &candidates_flat[c * d..(c + 1) * d];

            // Compute RFF features ONCE for candidate c across all q samples!
            for m in 0..m_feat {
                let om = &self.omega[m * d..(m + 1) * d];
                let mut arg = self.phases[m];

                for axis in 0..d {
                    arg += om[axis] * xc[axis];
                }

                phi_c[m] = self.rff_scale * arg.cos();
            }

            // Compute kernel vector k(x_c, X) ONCE for candidate c across all q samples!
            for i in 0..n {
                let pi = &pts[i * d..(i + 1) * d];
                k_c[i] = eval_kernel_fast(self.family, self.variance, &self.inv_l2, xc, pi);
            }

            // Dot against all q posterior draws!
            for (s_idx, sample) in samples.iter().enumerate() {
                let mut val = prior_mean;

                for m in 0..m_feat {
                    val += phi_c[m] * sample.weights[m];
                }

                for i in 0..n {
                    val += k_c[i] * sample.matheron_v[i];
                }

                if val < best_val[s_idx] {
                    best_val[s_idx] = val;
                    best_idx[s_idx] = c;
                }
            }
        }

        let mut out = Vec::with_capacity(q);

        for s_idx in 0..q {
            out.push((best_idx[s_idx], best_val[s_idx]));
        }

        Ok(out)
    }

    /// Propose a batch of `q` Thompson-Sampling points inside box `[lo, hi]`
    /// evaluated over `n_candidates` Owen-Sobol (or uniform when `dim > 1024`)
    /// candidate locations, scaling smoothly to $q = 16\text{–}256$!
    ///
    /// Returns `Vec<(point, sampled_value)>` of length `q`.
    ///
    /// # Errors
    ///
    /// Rejects invalid bounds, zero batch/candidate counts, or solve failures.
    pub fn propose_batch_ts(
        &self,
        q: usize,
        lo: &[f64],
        hi: &[f64],
        n_candidates: usize,
        seed: u64,
    ) -> Result<Vec<(Vec<f64>, f64)>> {
        let d = self.dim;

        if lo.len() != d || hi.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: lo.len().min(hi.len()),
            });
        }

        let nc = n_candidates.max(q).max(32);
        let mut cands = vec![0.0_f64; nc * d];
        let mut rng = CounterRng::new(seed.wrapping_add(17));

        if d <= 1024
            && let Ok(mut sobol) = OwenSobol::new(d, seed.wrapping_add(31))
        {
            for c in 0..nc {
                let row = &mut cands[c * d..(c + 1) * d];

                if sobol.next_into(row).is_err() {
                    for slot in row.iter_mut() {
                        *slot = rng.next_f64();
                    }
                }

                for axis in 0..d {
                    row[axis] = lo[axis] + row[axis] * (hi[axis] - lo[axis]);
                }
            }
        } else {
            for c in 0..nc {
                let row = &mut cands[c * d..(c + 1) * d];

                for axis in 0..d {
                    row[axis] = lo[axis] + rng.next_f64() * (hi[axis] - lo[axis]);
                }
            }
        }

        let winners = self.minimize_over_candidates(&cands, nc, q, seed.wrapping_add(97))?;
        let mut out = Vec::with_capacity(q);

        for (idx, val) in winners {
            out.push((cands[idx * d..(idx + 1) * d].to_vec(), val));
        }

        Ok(out)
    }
}

/// Exact Marsaglia–Tsang (2000) sampler for $\mathrm{Gamma}(\alpha, 1)$ with $\alpha \ge 1$.
fn sample_gamma_marsaglia(alpha: f64, rng: &mut CounterRng) -> f64 {
    let d = alpha - (1.0 / 3.0);
    let c = 1.0 / (9.0 * d).sqrt();

    for _ in 0..1024 {
        let x = rng.next_normal();
        let v_root = 1.0 + c * x;

        if v_root <= 0.0 {
            continue;
        }

        let v = v_root * v_root * v_root;
        let u = rng.next_f64().clamp(1e-15, 1.0 - 1e-15);
        let x2 = x * x;

        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }

        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }

    alpha
}
