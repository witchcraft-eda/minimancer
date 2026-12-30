//! Numerically stable log-space joint QMC Bayesian optimization acquisitions:
//! Ament et al. (2023) `qLogEI` and `qLogNoisyEI` over the full $q \times q$
//! (or $(q + p) \times (q + p)$ pending-conditioned) GP posterior covariance
//! $\Sigma$ using Owen-Sobol QMC reparameterization, `log_softplus` / `log_h` /
//! `log_sum_exp` stabilization, and exact reverse-mode Cholesky VJP gradients!
//!
//! Eliminates vanishing gradients in flat/distant regions (even $10\sigma$ below
//! the incumbent where linear `EI` underflows to `0.0`).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::OwenSobol;
use minimancer_core::{Bounds, CounterRng, Error, NoStop, Objective, Result};
use minimancer_local::{LbfgsB, LbfgsBOptions};

use crate::cholesky_inc::IncrementalCholesky;
use crate::surrogate::IncrementalGp;

/// Configuration for joint QMC [`eval_qlog_ei`] and [`eval_qlog_noisy_ei`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QLogEiOptions {
    /// Number of Owen-Sobol QMC reparameterization base samples $S$ (default `128`).
    pub mc_samples: usize,
    /// Smooth ReLU temperature $\tau_0 > 0$ in $\log\mathrm{softplus}_{\tau_0}(u)$ (default `1e-3`).
    pub tau_relu: f64,
    /// Smooth batch-maximum temperature $\tau_{\max} > 0$ in $\tau_{\max} \mathrm{LSE}(a / \tau_{\max})$ (default `1e-2`).
    pub tau_max: f64,
    /// Maximum number of best observed baseline points included in `qLogNoisyEI` (default `16`).
    pub max_noisy_baselines: usize,
    /// Relative Cholesky jitter added to $\Sigma_{q \times q}$ (default `1e-8`).
    pub jitter: f64,
    /// Deterministic seed for Owen-Sobol base samples (default `42`).
    pub seed: u64,
}

impl Default for QLogEiOptions {
    fn default() -> Self {
        Self {
            mc_samples: 128,
            tau_relu: 1e-3,
            tau_max: 1e-2,
            max_noisy_baselines: 16,
            jitter: 1e-8,
            seed: 42,
        }
    }
}

impl QLogEiOptions {
    fn validate(&self) -> Result<()> {
        if self.mc_samples == 0
            || !self.tau_relu.is_finite()
            || self.tau_relu <= 0.0
            || !self.tau_max.is_finite()
            || self.tau_max <= 0.0
            || !self.jitter.is_finite()
            || self.jitter < 0.0
        {
            return Err(Error::InvalidParameter("invalid QLogEiOptions"));
        }

        Ok(())
    }
}

/// Numerically stable $\log \sum_i \exp(v_i)$ returning `f64::NEG_INFINITY` on empty slices.
#[must_use]
pub fn log_sum_exp(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NEG_INFINITY;
    }

    let mut max_v = f64::NEG_INFINITY;

    for &v in vals {
        if v > max_v {
            max_v = v;
        }
    }

    if !max_v.is_finite() {
        return max_v;
    }

    let mut sum_exp = 0.0_f64;

    for &v in vals {
        sum_exp += (v - max_v).exp();
    }

    max_v + sum_exp.ln()
}

/// Numerically stable evaluation of $\log(\mathrm{softplus}_\tau(x)) = \log(\tau \ln(1 + e^{x/\tau}))$
/// together with its exact derivative w.r.t. $x$.
///
/// Even at $x / \tau = -10{,}000$ (far below the incumbent), returns finite value
/// $\ln(\tau) + x / \tau$ with strictly positive derivative $1 / \tau$ (never underflows!).
#[inline]
#[must_use]
pub fn log_softplus_and_deriv(x: f64, tau: f64) -> (f64, f64) {
    let u = x / tau;

    if u > 32.0 {
        // softplus(u) = u + O(e^-32) => log(tau * u) = log(x), deriv = 1 / x.
        (x.ln(), 1.0 / x)
    } else if u < -32.0 {
        // log(1 + e^u) = e^u (1 - e^u/2 + ...) => log(tau * softplus(u)) = log(tau) + u,
        // derivative w.r.t. x is (1 / tau) * (1 - 0.5 * e^u) -> 1 / tau > 0!
        (tau.ln() + u, 1.0 / tau)
    } else {
        let (sp, sig) = if u >= 0.0 {
            let em = (-u).exp();
            (u + em.ln_1p(), 1.0 / (1.0 + em))
        } else {
            let ep = u.exp();
            (ep.ln_1p(), ep / (1.0 + ep))
        };

        let val = tau.ln() + sp.ln();
        let deriv = sig / (tau * sp);
        (val, deriv)
    }
}

/// Numerically stable Ament et al. (2023) scalar $\log h(z) = \log(\phi(z) + z \Phi(z))$
/// and its exact derivative $\frac{d}{dz} \log h(z)$ across the entire real line
/// including deep negative tails ($z = -100$ where $\phi(z) + z\Phi(z) < 10^{-2170}$!).
#[must_use]
pub fn log_h_and_deriv(z: f64) -> (f64, f64) {
    const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
    const HALF_LN_TAU: f64 = 0.918_938_533_204_672_7;

    if z > -1.0 {
        let pdf = INV_SQRT_TAU * (-0.5 * z * z).exp();
        let cdf = normal_cdf(z);
        let h = (pdf + z * cdf).max(1e-300);
        (h.ln(), cdf / h)
    } else if z > -25.0 {
        // Use scaled complementary error-function form: h(z) = phi(z) * (1 + z * Phi(z)/phi(z))
        // via asymptotic / exact ratio for moderate negative z.
        let pdf = INV_SQRT_TAU * (-0.5 * z * z).exp();
        let cdf = normal_cdf(z);
        let h = pdf + z * cdf;

        if h > 1e-250 {
            (h.ln(), cdf / h)
        } else {
            log_h_asymptotic(z, HALF_LN_TAU)
        }
    } else {
        // Exact asymptotic expansion as z -> -inf (Ament et al. 2023 Appendix B):
        //   phi(z) + z Phi(z) ~ phi(z) * (1/z^2 - 3/z^4 + 15/z^6 - 105/z^8)
        //   Phi(z) / (phi(z) + z Phi(z)) ~ |z| * (1 - 2/z^2 + 10/z^4)
        log_h_asymptotic(z, HALF_LN_TAU)
    }
}

#[inline]
fn log_h_asymptotic(z: f64, half_ln_tau: f64) -> (f64, f64) {
    let inv_z2 = 1.0 / (z * z);
    let series = inv_z2 * (1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2);
    let log_h = -half_ln_tau - 0.5 * z * z + series.max(1e-300).ln();

    // Exact derivative: d/dz log h(z) = Phi(z) / h(z).
    // Since Phi(z) ~ phi(z)/|z| * (1 - 1/z^2 + 3/z^4 - 15/z^6),
    // Phi(z) / h(z) ~ (1/|z|) * (1 - 1/z^2 + 3/z^4) / (1/z^2 - 3/z^4 + 15/z^6)
    //               = |z| * (1 + 2/z^2 - 6/z^4 + ...) > 0!
    let t = -z;
    let num = 1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2;
    let den = (1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2).max(1e-12);
    let deriv = t * (num / den);

    (log_h, deriv)
}

/// Evaluate Ament et al. (2023) joint QMC **`qLogEI`** for a batch of $q$
/// candidate points `xs` conditioned on optional in-flight `pending` points,
/// using the full $(q + p) \times (q + p)$ GP posterior covariance $\Sigma$.
///
/// # Errors
///
/// Rejects empty `xs`, invalid options, dimension mismatches, or factorization failures.
pub fn eval_qlog_ei(
    gp: &IncrementalGp,
    xs: &[&[f64]],
    pending: &[&[f64]],
    best_f: f64,
    options: QLogEiOptions,
) -> Result<f64> {
    options.validate()?;

    if xs.is_empty() {
        return Err(Error::InvalidParameter("qLogEI requires q >= 1"));
    }

    if !best_f.is_finite() {
        return Err(Error::NonFinite);
    }

    let q = xs.len();
    let total = q + pending.len();
    let mut all_pts: Vec<&[f64]> = Vec::with_capacity(total);
    all_pts.extend_from_slice(xs);
    all_pts.extend_from_slice(pending);

    let (mean, cov) = gp.posterior_joint(&all_pts)?;
    let chol = factor_cov_with_jitter(total, &cov, options.jitter)?;
    let z_samples = generate_normal_qmc(total, options.mc_samples, options.seed);

    let mut f_draw = vec![0.0_f64; total];
    let mut a_draw = vec![0.0_f64; total];
    let mut sample_logs = vec![0.0_f64; options.mc_samples];

    for s in 0..options.mc_samples {
        let z = &z_samples[s * total..(s + 1) * total];
        apply_lower_mul_add(&chol, &mean, z, &mut f_draw);

        for i in 0..total {
            let (ls, _) = log_softplus_and_deriv(best_f - f_draw[i], options.tau_relu);
            a_draw[i] = ls / options.tau_max;
        }

        sample_logs[s] = options.tau_max * log_sum_exp(&a_draw);
    }

    Ok(log_sum_exp(&sample_logs) - (options.mc_samples as f64).ln())
}

/// Evaluate Ament et al. (2023) joint QMC **`qLogEI`** together with its **exact
/// analytical gradient** $\nabla_{X_q} \mathrm{qLogEI}(X_q \mid X_{\text{pending}})$
/// (`grad_out.len() == xs.len() * gp.dim()`) via reverse-mode Cholesky VJP!
///
/// # Errors
///
/// Rejects empty `xs`, mismatched `grad_out`, invalid options, or solve failures.
pub fn eval_qlog_ei_with_grad(
    gp: &IncrementalGp,
    xs: &[&[f64]],
    pending: &[&[f64]],
    best_f: f64,
    options: QLogEiOptions,
    grad_out: &mut [f64],
) -> Result<f64> {
    options.validate()?;

    let q = xs.len();
    let d = gp.dim();

    if q == 0 || grad_out.len() != q * d {
        return Err(Error::DimensionMismatch {
            expected: q.max(1) * d,
            actual: grad_out.len(),
        });
    }

    if !best_f.is_finite() {
        return Err(Error::NonFinite);
    }

    let total = q + pending.len();
    let mut all_pts: Vec<&[f64]> = Vec::with_capacity(total);
    all_pts.extend_from_slice(xs);
    all_pts.extend_from_slice(pending);

    let post = gp.posterior_joint_with_grad(&all_pts)?;
    let chol = factor_cov_with_jitter(total, &post.cov, options.jitter)?;
    let z_samples = generate_normal_qmc(total, options.mc_samples, options.seed);

    let n_mc = options.mc_samples;
    let mut sample_logs = vec![0.0_f64; n_mc];
    let mut a_all = vec![0.0_f64; n_mc * total];
    let mut dsp_all = vec![0.0_f64; n_mc * total];
    let mut f_draw = vec![0.0_f64; total];

    // Forward pass over QMC samples.
    for s in 0..n_mc {
        let z = &z_samples[s * total..(s + 1) * total];
        apply_lower_mul_add(&chol, &post.mean, z, &mut f_draw);

        let a_row = &mut a_all[s * total..(s + 1) * total];
        let dsp_row = &mut dsp_all[s * total..(s + 1) * total];

        for i in 0..total {
            let (ls, dls) = log_softplus_and_deriv(best_f - f_draw[i], options.tau_relu);
            a_row[i] = ls / options.tau_max;
            dsp_row[i] = dls;
        }

        sample_logs[s] = options.tau_max * log_sum_exp(a_row);
    }

    let lse_all = log_sum_exp(&sample_logs);
    let value = lse_all - (n_mc as f64).ln();

    // Reverse pass: accumulate mean_bar (len total) and L_bar (total x total lower-triangular).
    let mut mean_bar = vec![0.0_f64; total];
    let mut l_bar = vec![0.0_f64; total * total];

    for s in 0..n_mc {
        let w_s = (sample_logs[s] - lse_all).exp();
        let a_row = &a_all[s * total..(s + 1) * total];
        let dsp_row = &dsp_all[s * total..(s + 1) * total];
        let lse_a = sample_logs[s] / options.tau_max;
        let z = &z_samples[s * total..(s + 1) * total];

        for i in 0..total {
            let p_si = (a_row[i] - lse_a).exp();
            // d(value) / d(f_i^(s)) = -w_s * p_si * dsp_row[i]
            let f_bar = -w_s * p_si * dsp_row[i];
            mean_bar[i] += f_bar;

            for j in 0..=i {
                l_bar[i * total + j] += f_bar * z[j];
            }
        }
    }

    // Exact reverse-mode Cholesky VJP: L_bar -> symmetric Sigma_bar!
    let sigma_bar = cholesky_vjp(&chol, &l_bar)?;

    // Chain back to candidate coordinates X_q (first q entries of all_pts).
    grad_out.fill(0.0);

    for a in 0..q {
        let g_a = &mut grad_out[a * d..(a + 1) * d];
        let mb_a = mean_bar[a];
        let dm_a = &post.d_mean[a * d..(a + 1) * d];

        for axis in 0..d {
            g_a[axis] += mb_a * dm_a[axis];
        }

        for b in 0..total {
            let weight = if a == b {
                sigma_bar[a * total + a]
            } else {
                2.0 * sigma_bar[a * total + b]
            };
            let dc = &post.d_cov_self[(a * total + b) * d..(a * total + b + 1) * d];

            for axis in 0..d {
                g_a[axis] += weight * dc[axis];
            }
        }
    }

    Ok(value)
}

/// Evaluate Ament et al. (2023) / Letham et al. (2019) joint QMC **`qLogNoisyEI`**
/// over the joint posterior of `[xs; pending; best_observed_baselines]`, properly
/// integrating out observation noise in the incumbent value!
///
/// # Errors
///
/// Rejects empty `xs`, invalid options, dimension mismatches, or solve failures.
pub fn eval_qlog_noisy_ei(
    gp: &IncrementalGp,
    xs: &[&[f64]],
    pending: &[&[f64]],
    options: QLogEiOptions,
) -> Result<f64> {
    let q = xs.len();
    let d = gp.dim();
    let mut dummy_grad = vec![0.0_f64; q * d];
    eval_qlog_noisy_ei_inner(gp, xs, pending, options, &mut dummy_grad, false)
}

/// Evaluate **`qLogNoisyEI`** together with its **exact analytical gradient**
/// $\nabla_{X_q} \mathrm{qLogNoisyEI}(X_q \mid X_{\text{pending}})$ via exact
/// reverse-mode Cholesky VJP across candidates, pending points, and noisy
/// observed baseline points!
///
/// # Errors
///
/// Rejects empty `xs`, mismatched `grad_out`, invalid options, or solve failures.
pub fn eval_qlog_noisy_ei_with_grad(
    gp: &IncrementalGp,
    xs: &[&[f64]],
    pending: &[&[f64]],
    options: QLogEiOptions,
    grad_out: &mut [f64],
) -> Result<f64> {
    eval_qlog_noisy_ei_inner(gp, xs, pending, options, grad_out, true)
}

fn eval_qlog_noisy_ei_inner(
    gp: &IncrementalGp,
    xs: &[&[f64]],
    pending: &[&[f64]],
    options: QLogEiOptions,
    grad_out: &mut [f64],
    compute_grad: bool,
) -> Result<f64> {
    options.validate()?;

    let q = xs.len();
    let d = gp.dim();

    if q == 0 {
        return Err(Error::InvalidParameter("qLogNoisyEI requires q >= 1"));
    }

    if compute_grad && grad_out.len() != q * d {
        return Err(Error::DimensionMismatch {
            expected: q * d,
            actual: grad_out.len(),
        });
    }

    let n_obs = gp.len();

    if n_obs == 0 {
        return Err(Error::InvalidParameter(
            "qLogNoisyEI requires a non-empty IncrementalGp",
        ));
    }

    // Select the top-K lowest-target observed training sites as noisy baseline incumbents.
    let n_base = options.max_noisy_baselines.max(1).min(n_obs);
    let cy = gp.centered_y();
    let mut obs_order: Vec<usize> = (0..n_obs).collect();
    obs_order.sort_by(|&a, &b| cy[a].total_cmp(&cy[b]));
    obs_order.truncate(n_base);

    let pts = gp.points();
    let n_cand_pend = q + pending.len();
    let total = n_cand_pend + n_base;

    let mut all_pts: Vec<&[f64]> = Vec::with_capacity(total);
    all_pts.extend_from_slice(xs);
    all_pts.extend_from_slice(pending);

    for &idx in &obs_order {
        all_pts.push(&pts[idx * d..(idx + 1) * d]);
    }

    let post = if compute_grad {
        Some(gp.posterior_joint_with_grad(&all_pts)?)
    } else {
        None
    };

    let (mean_ref, cov_ref) = if let Some(ref p) = post {
        (p.mean.as_slice(), p.cov.as_slice())
    } else {
        let (m, c) = gp.posterior_joint(&all_pts)?;
        let chol = factor_cov_with_jitter(total, &c, options.jitter)?;
        let z_samples = generate_normal_qmc(total, options.mc_samples, options.seed);

        let mut f_draw = vec![0.0_f64; total];
        let mut a_draw = vec![0.0_f64; n_cand_pend];
        let mut sample_logs = vec![0.0_f64; options.mc_samples];

        for s in 0..options.mc_samples {
            let z = &z_samples[s * total..(s + 1) * total];
            apply_lower_mul_add(&chol, &m, z, &mut f_draw);

            let mut best_base = f64::INFINITY;

            for b in 0..n_base {
                let fb = f_draw[n_cand_pend + b];

                if fb < best_base {
                    best_base = fb;
                }
            }

            for i in 0..n_cand_pend {
                let (ls, _) = log_softplus_and_deriv(best_base - f_draw[i], options.tau_relu);
                a_draw[i] = ls / options.tau_max;
            }

            sample_logs[s] = options.tau_max * log_sum_exp(&a_draw);
        }

        return Ok(log_sum_exp(&sample_logs) - (options.mc_samples as f64).ln());
    };

    let chol = factor_cov_with_jitter(total, cov_ref, options.jitter)?;
    let z_samples = generate_normal_qmc(total, options.mc_samples, options.seed);

    let n_mc = options.mc_samples;
    let mut sample_logs = vec![0.0_f64; n_mc];
    let mut a_all = vec![0.0_f64; n_mc * n_cand_pend];
    let mut dsp_all = vec![0.0_f64; n_mc * n_cand_pend];
    let mut best_base_idx = vec![0_usize; n_mc];
    let mut f_draw = vec![0.0_f64; total];

    for s in 0..n_mc {
        let z = &z_samples[s * total..(s + 1) * total];
        apply_lower_mul_add(&chol, mean_ref, z, &mut f_draw);

        let mut best_b = 0_usize;
        let mut best_val = f_draw[n_cand_pend];

        for b in 1..n_base {
            let fb = f_draw[n_cand_pend + b];

            if fb < best_val {
                best_val = fb;
                best_b = b;
            }
        }

        best_base_idx[s] = best_b;

        let a_row = &mut a_all[s * n_cand_pend..(s + 1) * n_cand_pend];
        let dsp_row = &mut dsp_all[s * n_cand_pend..(s + 1) * n_cand_pend];

        for i in 0..n_cand_pend {
            let (ls, dls) = log_softplus_and_deriv(best_val - f_draw[i], options.tau_relu);
            a_row[i] = ls / options.tau_max;
            dsp_row[i] = dls;
        }

        sample_logs[s] = options.tau_max * log_sum_exp(a_row);
    }

    let lse_all = log_sum_exp(&sample_logs);
    let value = lse_all - (n_mc as f64).ln();

    // Reverse pass across ALL `total` joint nodes (candidates + pending + baselines).
    let mut mean_bar = vec![0.0_f64; total];
    let mut l_bar = vec![0.0_f64; total * total];

    for s in 0..n_mc {
        let w_s = (sample_logs[s] - lse_all).exp();
        let a_row = &a_all[s * n_cand_pend..(s + 1) * n_cand_pend];
        let dsp_row = &dsp_all[s * n_cand_pend..(s + 1) * n_cand_pend];
        let lse_a = sample_logs[s] / options.tau_max;
        let z = &z_samples[s * total..(s + 1) * total];
        let base_node = n_cand_pend + best_base_idx[s];
        let mut base_bar = 0.0_f64;

        for i in 0..n_cand_pend {
            let p_si = (a_row[i] - lse_a).exp();
            let g_i = w_s * p_si * dsp_row[i];
            let f_bar_i = -g_i;
            mean_bar[i] += f_bar_i;
            base_bar += g_i;

            for j in 0..=i {
                l_bar[i * total + j] += f_bar_i * z[j];
            }
        }

        mean_bar[base_node] += base_bar;

        for j in 0..=base_node {
            l_bar[base_node * total + j] += base_bar * z[j];
        }
    }

    let sigma_bar = cholesky_vjp(&chol, &l_bar)?;
    let Some(ref post_data) = post else {
        return Ok(value);
    };

    grad_out.fill(0.0);

    for a in 0..q {
        let g_a = &mut grad_out[a * d..(a + 1) * d];
        let mb_a = mean_bar[a];
        let dm_a = &post_data.d_mean[a * d..(a + 1) * d];

        for axis in 0..d {
            g_a[axis] += mb_a * dm_a[axis];
        }

        for b in 0..total {
            let weight = if a == b {
                sigma_bar[a * total + a]
            } else {
                2.0 * sigma_bar[a * total + b]
            };
            let dc = &post_data.d_cov_self[(a * total + b) * d..(a * total + b + 1) * d];

            for axis in 0..d {
                g_a[axis] += weight * dc[axis];
            }
        }
    }

    Ok(value)
}

/// Maximize joint `qLogEI` (or `qLogNoisyEI` when `best_f` is `None`) for a
/// single pending-aware candidate `x` inside `[lo, hi]` using Owen-Sobol QMC
/// screening followed by exact-gradient `L-BFGS-B` restarts!
///
/// # Errors
///
/// Rejects invalid bounds or solver errors.
#[allow(clippy::too_many_arguments)]
pub fn maximize_qlog_ei_candidate(
    gp: &IncrementalGp,
    pending: &[&[f64]],
    best_f: Option<f64>,
    lo: &[f64],
    hi: &[f64],
    num_screen: usize,
    num_restarts: usize,
    options: QLogEiOptions,
) -> Result<(Vec<f64>, f64)> {
    options.validate()?;

    let d = gp.dim();

    if lo.len() != d || hi.len() != d {
        return Err(Error::DimensionMismatch {
            expected: d,
            actual: lo.len().min(hi.len()),
        });
    }

    let bounds = Bounds::new(lo.to_vec(), hi.to_vec())?;
    let n_screen = num_screen.max(32);
    let k_restarts = num_restarts.max(1);

    let mut rng = CounterRng::new(options.seed.wrapping_add(503));
    let mut sobol = if d <= 1024 {
        OwenSobol::new(d, options.seed.wrapping_add(709)).ok()
    } else {
        None
    };

    let mut scored: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_screen);
    let mut pt = vec![0.0_f64; d];

    for _ in 0..n_screen {
        if let Some(ref mut seq) = sobol {
            if seq.next_into(&mut pt).is_err() {
                for slot in &mut pt {
                    *slot = rng.next_f64();
                }
            }
        } else {
            for slot in &mut pt {
                *slot = rng.next_f64();
            }
        }

        for j in 0..d {
            pt[j] = lo[j] + pt[j] * (hi[j] - lo[j]);
        }

        let val = match best_f {
            Some(bf) => eval_qlog_ei(gp, &[pt.as_slice()], pending, bf, options),
            None => eval_qlog_noisy_ei(gp, &[pt.as_slice()], pending, options),
        };

        if let Ok(v) = val
            && v.is_finite()
        {
            scored.push((pt.clone(), v));
        }
    }

    if scored.is_empty() {
        let mid: Vec<f64> = (0..d).map(|j| 0.5 * (lo[j] + hi[j])).collect();
        return Ok((mid, f64::NEG_INFINITY));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut best_x = scored[0].0.clone();
    let mut best_val = scored[0].1;

    let obj = NegQLogEiSingle {
        gp,
        pending,
        best_f,
        options,
        bounds: &bounds,
    };

    let lbfgs = LbfgsB::new(LbfgsBOptions {
        memory: 8,
        max_iterations: 25,
        grad_tol: 1e-6,
        ..LbfgsBOptions::default()
    });

    for (start, _) in scored.iter().take(k_restarts) {
        if let Ok(res) = lbfgs.solve(&obj, start, &NoStop) {
            let score = -res.value;

            if score.is_finite() && score > best_val {
                best_val = score;
                best_x = res.x;
            }
        }
    }

    Ok((best_x, best_val))
}

struct NegQLogEiSingle<'a> {
    gp: &'a IncrementalGp,
    pending: &'a [&'a [f64]],
    best_f: Option<f64>,
    options: QLogEiOptions,
    bounds: &'a Bounds,
}

impl Objective for NegQLogEiSingle<'_> {
    fn dim(&self) -> usize {
        self.gp.dim()
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let v = match self.best_f {
            Some(bf) => eval_qlog_ei(self.gp, &[x], self.pending, bf, self.options)?,
            None => eval_qlog_noisy_ei(self.gp, &[x], self.pending, self.options)?,
        };
        Ok(-v)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let v = match self.best_f {
            Some(bf) => {
                eval_qlog_ei_with_grad(self.gp, &[x], self.pending, bf, self.options, grad_out)?
            }
            None => {
                eval_qlog_noisy_ei_with_grad(self.gp, &[x], self.pending, self.options, grad_out)?
            }
        };

        for g in grad_out.iter_mut() {
            *g = -*g;
        }

        Ok(-v)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
    }
}

pub(crate) fn factor_cov_with_jitter(
    n: usize,
    cov: &[f64],
    base_jitter: f64,
) -> Result<IncrementalCholesky> {
    let mut work = cov.to_vec();
    let diag_scale = (0..n)
        .map(|i| cov[i * n + i].abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let mut jitter = base_jitter.max(1e-12) * diag_scale;
    let mut chol = IncrementalCholesky::with_capacity(n);

    for _ in 0..10 {
        for i in 0..n {
            work[i * n + i] = cov[i * n + i].max(0.0) + jitter;
        }

        if chol.factor_dense_in_place(n, &work).is_ok() {
            return Ok(chol);
        }

        work.copy_from_slice(cov);
        jitter *= 10.0;
    }

    Err(Error::LinearAlgebra(
        "joint posterior covariance Cholesky factorization failed",
    ))
}

#[inline]
pub(crate) fn apply_lower_mul_add(
    chol: &IncrementalCholesky,
    mean: &[f64],
    z: &[f64],
    out: &mut [f64],
) {
    let n = chol.len();

    for i in 0..n {
        let mut acc = mean[i];

        for (j, &zj) in z.iter().enumerate().take(i + 1) {
            acc += chol.get(i, j) * zj;
        }

        out[i] = acc;
    }
}

/// Exact reverse-mode Cholesky VJP (`L_bar -> symmetric Sigma_bar`) using
/// Smith (1995) / Murray (2016):
///   `S = Phi(L^T * L_bar)`
///   `Y = L^{-T} * S * L^{-1}`
///   `Sigma_bar = 0.5 * (Y + Y^T)`.
pub(crate) fn cholesky_vjp(chol: &IncrementalCholesky, l_bar: &[f64]) -> Result<Vec<f64>> {
    let n = chol.len();

    // 1. P = L^T * L_bar -> S = Phi(P) (lower triangle with halved diagonal).
    let mut s_mat = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..=i {
            let mut acc = 0.0_f64;

            for k in i..n {
                acc += chol.get(k, i) * l_bar[k * n + j];
            }

            s_mat[i * n + j] = if i == j { 0.5 * acc } else { acc };
        }
    }

    // 2. Solve L * X^T = S^T <=> X = S * L^{-1} (solve each row r of S: L^T x_r = s_r).
    let mut x_mat = vec![0.0_f64; n * n];
    let mut rhs = vec![0.0_f64; n];
    let mut sol = vec![0.0_f64; n];

    for r in 0..n {
        rhs.copy_from_slice(&s_mat[r * n..(r + 1) * n]);
        chol.solve_upper_t(&rhs, &mut sol)?;
        x_mat[r * n..(r + 1) * n].copy_from_slice(&sol);
    }

    // 3. Solve L^T * Y = X column-by-column.
    let mut y_mat = vec![0.0_f64; n * n];

    for c in 0..n {
        for r in 0..n {
            rhs[r] = x_mat[r * n + c];
        }

        chol.solve_upper_t(&rhs, &mut sol)?;

        for r in 0..n {
            y_mat[r * n + c] = sol[r];
        }
    }

    // 4. Symmetrize Sigma_bar = 0.5 * (Y + Y^T).
    let mut sigma_bar = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..=i {
            let v = 0.5 * (y_mat[i * n + j] + y_mat[j * n + i]);
            sigma_bar[i * n + j] = v;
            sigma_bar[j * n + i] = v;
        }
    }

    Ok(sigma_bar)
}

/// Generate `n_samples` QMC normal vectors of length `dim` using Owen-Sobol + Acklam probit.
pub(crate) fn generate_normal_qmc(dim: usize, n_samples: usize, seed: u64) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_samples * dim];
    let mut rng = CounterRng::new(seed.wrapping_add(13));

    if dim <= 1024
        && let Ok(mut sobol) = OwenSobol::new(dim, seed)
    {
        let mut u = vec![0.0_f64; dim];

        for s in 0..n_samples {
            if sobol.next_into(&mut u).is_err() {
                for slot in &mut u {
                    *slot = rng.next_f64();
                }
            }

            let dst = &mut out[s * dim..(s + 1) * dim];

            for j in 0..dim {
                dst[j] = normal_inv_cdf_acklam(u[j].clamp(1e-12, 1.0 - 1e-12));
            }
        }
    } else {
        for slot in &mut out {
            *slot = rng.next_normal();
        }
    }

    out
}

/// Peter Acklam (2003) rational approximation to the standard normal quantile
/// $\Phi^{-1}(p)$ accurate to `< 1.15e-9` across $(0, 1)$, pure `#![no_std]`.
#[inline]
pub(crate) fn normal_inv_cdf_acklam(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}
