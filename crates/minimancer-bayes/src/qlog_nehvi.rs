//! General $M$-objective ($M \ge 2$) exact disjoint Pareto hyperbox
//! decomposition ([`NdBoxDecomposition`]) and constrained log-space stabilized
//! **`qLogNEHVI`** ([`eval_qlog_nehvi`]) lifting the `m in {2, 3}` cap to
//! arbitrary objective counts $M = 2, 3, 4, \dots$ with inequality constraint
//! GPs $g_c(x) \le 0$ and pending-trial conditioning!
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

use crate::qlog_acq::{
    apply_lower_mul_add, factor_cov_with_jitter, generate_normal_qmc, log_softplus_and_deriv,
    log_sum_exp,
};
use crate::surrogate::IncrementalGp;

/// A single axis-aligned $M$-dimensional hyperbox $[\ell, u] \subset \mathbb{R}^M$
/// in the exact disjoint decomposition of the non-dominated region below a reference point.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Hyperbox {
    /// Lower corner $\ell \in (\mathbb{R} \cup \{-\infty\})^M$.
    pub lower: Vec<f64>,
    /// Upper corner $u \in \mathbb{R}^M$ ($\ell_k < u_k$ for all $k$).
    pub upper: Vec<f64>,
}

/// Exact disjoint hyperbox partitioning of the non-dominated region
/// $\{y \in \mathbb{R}^M : y \le r \text{ and } \nexists p \in \mathcal{P},\, p \le y\}$
/// for **arbitrary** $M \ge 2$ minimization objectives!
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NdBoxDecomposition {
    m: usize,
    reference: Vec<f64>,
    boxes: Vec<Hyperbox>,
}

impl NdBoxDecomposition {
    /// Construct the exact disjoint non-dominated hyperbox partitioning for a
    /// Pareto front `front` and minimization `reference` point of length $M \ge 2$.
    ///
    /// # Errors
    ///
    /// Rejects `reference.len() < 2` or non-finite reference coordinates.
    pub fn build(front: &[Vec<f64>], reference: &[f64]) -> Result<Self> {
        let m = reference.len();

        if m < 2 {
            return Err(Error::InvalidParameter(
                "NdBoxDecomposition requires at least 2 objectives",
            ));
        }

        if !reference.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        // Filter to finite points strictly dominating the reference point, then extract ND front.
        let mut active: Vec<&[f64]> = front
            .iter()
            .filter(|p| {
                p.len() == m
                    && p.iter().all(|v| v.is_finite())
                    && p.iter().zip(reference.iter()).all(|(&y, &r)| y < r)
            })
            .map(Vec::as_slice)
            .collect();

        active = extract_nondominated_slices(&active);

        let mut boxes = vec![Hyperbox {
            lower: vec![f64::NEG_INFINITY; m],
            upper: reference.to_vec(),
        }];

        for &p in &active {
            boxes = split_boxes_by_point(boxes, p, m);
        }

        Ok(Self {
            m,
            reference: reference.to_vec(),
            boxes,
        })
    }

    /// Number of objectives $M \ge 2$.
    #[inline]
    #[must_use]
    pub const fn num_objectives(&self) -> usize {
        self.m
    }

    /// Borrow the minimization reference point.
    #[inline]
    #[must_use]
    pub fn reference(&self) -> &[f64] {
        &self.reference
    }

    /// Borrow the exact disjoint non-dominated hyperboxes.
    #[inline]
    #[must_use]
    pub fn boxes(&self) -> &[Hyperbox] {
        &self.boxes
    }

    /// Compute the **exact** dominated hypervolume $\mathrm{HV}(\mathcal{P}, r)$
    /// for **arbitrary** $M \ge 2$ (`M = 2, 3, 4, ...`) via exact bounded disjoint
    /// box decomposition!
    ///
    /// # Errors
    ///
    /// Rejects `reference.len() < 2` or non-finite reference coordinates.
    pub fn dominated_hypervolume(front: &[Vec<f64>], reference: &[f64]) -> Result<f64> {
        let m = reference.len();

        if m < 2 {
            return Err(Error::InvalidParameter(
                "dominated_hypervolume requires at least 2 objectives",
            ));
        }

        if !reference.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let active: Vec<&[f64]> = front
            .iter()
            .filter(|p| {
                p.len() == m
                    && p.iter().all(|v| v.is_finite())
                    && p.iter().zip(reference.iter()).all(|(&y, &r)| y < r)
            })
            .map(Vec::as_slice)
            .collect();

        let nd = extract_nondominated_slices(&active);

        if nd.is_empty() {
            return Ok(0.0);
        }

        // Compute tight lower bounding corner below all ND points so every box is finite.
        let mut lo_bound = vec![f64::INFINITY; m];

        for &p in &nd {
            for k in 0..m {
                if p[k] < lo_bound[k] {
                    lo_bound[k] = p[k];
                }
            }
        }

        let mut total_vol = 1.0_f64;

        for k in 0..m {
            total_vol *= (reference[k] - lo_bound[k]).max(0.0);
        }

        let mut boxes = vec![Hyperbox {
            lower: lo_bound,
            upper: reference.to_vec(),
        }];

        for &p in &nd {
            boxes = split_boxes_by_point(boxes, p, m);
        }

        let mut nondom_vol = 0.0_f64;

        for b in &boxes {
            let mut v = 1.0_f64;

            for k in 0..m {
                v *= (b.upper[k] - b.lower[k]).max(0.0);
            }

            nondom_vol += v;
        }

        Ok((total_vol - nondom_vol).max(0.0))
    }
}

/// Configuration for constrained general-$M$ log-space **`qLogNEHVI`**
/// ([`eval_qlog_nehvi`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QLogNehviOptions {
    /// Number of joint QMC Sobol posterior samples $S$ (default `64`).
    pub mc_samples: usize,
    /// Smooth ReLU temperature $\tau_0 > 0$ for log-space box improvement (default `1e-3`).
    pub tau_relu: f64,
    /// Smooth feasibility sigmoid temperature $\tau_{\text{feas}} > 0$ for $g_c(x) \le 0$ (default `1e-2`).
    pub tau_feas: f64,
    /// Smooth batch-max temperature $\tau_{\max} > 0$ (default `1e-2`).
    pub tau_max: f64,
    /// Relative Cholesky jitter for joint posterior covariances (default `1e-8`).
    pub jitter: f64,
    /// Deterministic PRNG seed for Owen-Sobol base draws (default `42`).
    pub seed: u64,
}

impl Default for QLogNehviOptions {
    fn default() -> Self {
        Self {
            mc_samples: 64,
            tau_relu: 1e-3,
            tau_feas: 1e-2,
            tau_max: 1e-2,
            jitter: 1e-8,
            seed: 42,
        }
    }
}

impl QLogNehviOptions {
    fn validate(&self) -> Result<()> {
        if self.mc_samples == 0
            || !self.tau_relu.is_finite()
            || self.tau_relu <= 0.0
            || !self.tau_feas.is_finite()
            || self.tau_feas <= 0.0
            || !self.tau_max.is_finite()
            || self.tau_max <= 0.0
            || !self.jitter.is_finite()
            || self.jitter < 0.0
        {
            return Err(Error::InvalidParameter("invalid QLogNehviOptions"));
        }

        Ok(())
    }
}

/// Evaluate constrained general-$M$ ($M \ge 2$) log-space **`qLogNEHVI`** for a
/// batch of candidate points `xs` conditioned on optional in-flight `pending`
/// points, $M$ objective GPs `obj_gps`, and $C \ge 0$ inequality constraint GPs
/// `constraint_gps` ($g_c(x) \le 0$).
///
/// Uses full joint $(q + p) \times (q + p)$ posterior covariances per objective
/// and constraint, exact disjoint $M$-dimensional box decomposition, smooth
/// log-sigmoid feasibility weighting, and `log_softplus` / `log_sum_exp`
/// stabilization so scores remain finite and informative even when all candidates
/// lie strictly outside the reference point or inside infeasible regions!
///
/// # Errors
///
/// Rejects empty `xs`, mismatched objective count, invalid options, or Cholesky failures.
pub fn eval_qlog_nehvi(
    obj_gps: &[IncrementalGp],
    constraint_gps: &[IncrementalGp],
    boxes: &NdBoxDecomposition,
    xs: &[&[f64]],
    pending: &[&[f64]],
    options: QLogNehviOptions,
) -> Result<f64> {
    options.validate()?;

    let m = boxes.num_objectives();

    if obj_gps.len() != m {
        return Err(Error::DimensionMismatch {
            expected: m,
            actual: obj_gps.len(),
        });
    }

    let q = xs.len();

    if q == 0 {
        return Err(Error::InvalidParameter("qLogNEHVI requires q >= 1"));
    }

    let total = q + pending.len();
    let n_cons = constraint_gps.len();
    let mut all_pts: Vec<&[f64]> = Vec::with_capacity(total);
    all_pts.extend_from_slice(xs);
    all_pts.extend_from_slice(pending);

    // Compute joint posterior means & Cholesky factors for every objective and constraint GP.
    let mut obj_means = Vec::with_capacity(m);
    let mut obj_chols = Vec::with_capacity(m);

    for gp in obj_gps {
        let (mu, cov) = gp.posterior_joint(&all_pts)?;
        let chol = factor_cov_with_jitter(total, &cov, options.jitter)?;
        obj_means.push(mu);
        obj_chols.push(chol);
    }

    let mut con_means = Vec::with_capacity(n_cons);
    let mut con_chols = Vec::with_capacity(n_cons);

    for cgp in constraint_gps {
        let (mu, cov) = cgp.posterior_joint(&all_pts)?;
        let chol = factor_cov_with_jitter(total, &cov, options.jitter)?;
        con_means.push(mu);
        con_chols.push(chol);
    }

    // Draw joint Owen-Sobol standard normals across all (m + n_cons) * total latent dims.
    let z_dim = (m + n_cons) * total;
    let z_all = generate_normal_qmc(z_dim, options.mc_samples, options.seed);

    let n_mc = options.mc_samples;
    let mut sample_log_hvi = vec![0.0_f64; n_mc];
    let mut f_draw = vec![0.0_f64; m * total];
    let mut g_draw = vec![0.0_f64; n_cons * total];
    let mut log_feas = vec![0.0_f64; total];
    let mut box_logs = Vec::with_capacity(boxes.boxes().len().max(1));
    let mut cand_box_logs = vec![0.0_f64; total];

    let tau_r = options.tau_relu;
    let tau_f = options.tau_feas;
    let tau_m = options.tau_max;

    for s in 0..n_mc {
        let z_row = &z_all[s * z_dim..(s + 1) * z_dim];

        for k in 0..m {
            let z_k = &z_row[k * total..(k + 1) * total];
            apply_lower_mul_add(
                &obj_chols[k],
                &obj_means[k],
                z_k,
                &mut f_draw[k * total..(k + 1) * total],
            );
        }

        for c in 0..n_cons {
            let z_c = &z_row[(m + c) * total..(m + c + 1) * total];
            apply_lower_mul_add(
                &con_chols[c],
                &con_means[c],
                z_c,
                &mut g_draw[c * total..(c + 1) * total],
            );
        }

        // Smooth log-feasibility indicator: log sigma(-g / tau_f) = -softplus(g / tau_f).
        for i in 0..total {
            let mut lf = 0.0_f64;

            for c in 0..n_cons {
                let u = g_draw[c * total + i] / tau_f;
                let sp = if u > 30.0 {
                    u
                } else if u < -30.0 {
                    0.0
                } else if u >= 0.0 {
                    u + (-u).exp().ln_1p()
                } else {
                    u.exp().ln_1p()
                };
                lf -= sp;
            }

            log_feas[i] = lf;
        }

        // Compute log hypervolume improvement across all disjoint boxes in sample s.
        box_logs.clear();

        for b in boxes.boxes() {
            // If exact positive batch HVI exists inside box b and feasibility isn't deeply negative,
            // compute exact disjoint union volume inside box b; seamlessly fall back to smooth
            // log_softplus box volume when candidates lie outside box b (zero vanishing gradients!).
            let exact_hvi = exact_box_batch_hvi(b, m, total, &f_draw, &log_feas);

            if exact_hvi > 1e-30 {
                box_logs.push(exact_hvi.ln());
            } else {
                for i in 0..total {
                    let mut log_vol_i = log_feas[i];

                    for k in 0..m {
                        let fk = f_draw[k * total + i];
                        let eff_f = if b.lower[k].is_finite() {
                            // Smoothly clamp fk >= b.lower[k] so box width never exceeds u_k - l_k!
                            b.lower[k] + softplus(fk - b.lower[k], tau_r)
                        } else {
                            fk
                        };
                        let (ls, _) = log_softplus_and_deriv(b.upper[k] - eff_f, tau_r);
                        log_vol_i += ls;
                    }

                    cand_box_logs[i] = log_vol_i / tau_m;
                }

                box_logs.push(tau_m * log_sum_exp(&cand_box_logs));
            }
        }

        sample_log_hvi[s] = log_sum_exp(&box_logs);
    }

    Ok(log_sum_exp(&sample_log_hvi) - (n_mc as f64).ln())
}

/// Fast marginal / independent-posterior evaluation of constrained log-space
/// single-candidate `LogEHVI` at pre-computed objective & constraint `(means, stds)`
/// — ideal for high-speed QMC screening in $M \ge 2$ constrained MOBO!
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_qlog_ehvi_marginal(
    boxes: &NdBoxDecomposition,
    obj_means: &[f64],
    obj_stds: &[f64],
    con_means: &[f64],
    con_stds: &[f64],
    z_samples: &[f64],
    mc_samples: usize,
    tau_relu: f64,
    tau_feas: f64,
) -> f64 {
    let m = boxes.num_objectives();
    let n_cons = con_means.len();
    let stride = m + n_cons;

    if mc_samples == 0 || z_samples.len() < mc_samples * stride {
        return f64::NEG_INFINITY;
    }

    let mut sample_logs = Vec::with_capacity(mc_samples);
    let mut box_logs = Vec::with_capacity(boxes.boxes().len().max(1));

    for s in 0..mc_samples {
        let z = &z_samples[s * stride..(s + 1) * stride];
        let mut lf = 0.0_f64;

        for c in 0..n_cons {
            let gc = con_means[c] + con_stds[c].max(0.0) * z[m + c];
            let u = gc / tau_feas;
            let sp = if u > 30.0 {
                u
            } else if u < -30.0 {
                0.0
            } else if u >= 0.0 {
                u + (-u).exp().ln_1p()
            } else {
                u.exp().ln_1p()
            };
            lf -= sp;
        }

        box_logs.clear();

        for b in boxes.boxes() {
            let mut log_v = lf;

            for k in 0..m {
                let fk = obj_means[k] + obj_stds[k].max(0.0) * z[k];
                let eff_f = if b.lower[k].is_finite() {
                    b.lower[k] + softplus(fk - b.lower[k], tau_relu)
                } else {
                    fk
                };
                let (ls, _) = log_softplus_and_deriv(b.upper[k] - eff_f, tau_relu);
                log_v += ls;
            }

            box_logs.push(log_v);
        }

        sample_logs.push(log_sum_exp(&box_logs));
    }

    log_sum_exp(&sample_logs) - (mc_samples as f64).ln()
}

/// Exact disjoint union volume contributed by `total` candidate draws inside box `b`,
/// weighted by smooth feasibility probability $\exp(\text{log\_feas}_i)$.
fn exact_box_batch_hvi(
    b: &Hyperbox,
    m: usize,
    total: usize,
    f_draw: &[f64],
    log_feas: &[f64],
) -> f64 {
    // Collect active candidates that strictly improve inside box b with non-trivial feasibility.
    let mut active_pts: Vec<Vec<f64>> = Vec::new();
    let mut active_weights: Vec<f64> = Vec::new();

    for i in 0..total {
        if log_feas[i] < -40.0 {
            continue;
        }

        let mut inside = true;
        let mut clamped = vec![0.0_f64; m];

        for k in 0..m {
            let fk = f_draw[k * total + i];

            if fk >= b.upper[k] {
                inside = false;
                break;
            }

            clamped[k] = if b.lower[k].is_finite() {
                fk.max(b.lower[k])
            } else {
                fk
            };
        }

        if inside {
            active_pts.push(clamped);
            active_weights.push(log_feas[i].exp());
        }
    }

    if active_pts.is_empty() {
        return 0.0;
    }

    if active_pts.len() == 1 {
        let mut vol = active_weights[0];

        for k in 0..m {
            vol *= (b.upper[k] - active_pts[0][k]).max(0.0);
        }

        return vol;
    }

    // Multiple active candidates inside box b: compute exact disjoint union volume
    // weighted conservatively by their feasibility probabilities via incremental splitting!
    let mut rem_boxes = vec![Hyperbox {
        lower: b.lower.clone(),
        upper: b.upper.clone(),
    }];

    // Sort active candidates descending by feasibility weight so highest-feasibility points claim volume first.
    let mut order: Vec<usize> = (0..active_pts.len()).collect();
    order.sort_by(|&a, &c| active_weights[c].total_cmp(&active_weights[a]));

    let mut total_hvi = 0.0_f64;

    for idx in order {
        let p = &active_pts[idx];
        let w = active_weights[idx];
        let mut next_boxes = Vec::with_capacity(rem_boxes.len() * 2);

        for rb in rem_boxes {
            let mut intersects = true;

            for k in 0..m {
                if p[k] >= rb.upper[k] {
                    intersects = false;
                    break;
                }
            }

            if !intersects {
                next_boxes.push(rb);
                continue;
            }

            // Volume claimed by candidate p inside rb: prod_k (rb.upper[k] - max(p[k], rb.lower[k])).
            let mut claimed = 1.0_f64;

            for k in 0..m {
                let lo_k = if rb.lower[k].is_finite() {
                    p[k].max(rb.lower[k])
                } else {
                    p[k]
                };
                claimed *= (rb.upper[k] - lo_k).max(0.0);
            }

            total_hvi += w * claimed;

            // Split rb \ [p, rb.upper] into <= m disjoint remainder boxes.
            for k in 0..m {
                let p_gt_lo = if rb.lower[k].is_finite() {
                    p[k] > rb.lower[k]
                } else {
                    true
                };

                if !p_gt_lo {
                    continue;
                }

                let mut lo = vec![0.0_f64; m];
                let mut hi = vec![0.0_f64; m];
                let mut valid = true;

                for j in 0..m {
                    if j < k {
                        lo[j] = if rb.lower[j].is_finite() {
                            p[j].max(rb.lower[j])
                        } else {
                            p[j]
                        };
                        hi[j] = rb.upper[j];
                    } else if j == k {
                        lo[j] = rb.lower[j];
                        hi[j] = p[j];
                    } else {
                        lo[j] = rb.lower[j];
                        hi[j] = rb.upper[j];
                    }

                    if lo[j].is_finite() && lo[j] >= hi[j] {
                        valid = false;
                        break;
                    }
                }

                if valid {
                    next_boxes.push(Hyperbox {
                        lower: lo,
                        upper: hi,
                    });
                }
            }
        }

        rem_boxes = next_boxes;

        if rem_boxes.is_empty() {
            break;
        }
    }

    total_hvi
}

#[inline]
fn softplus(x: f64, tau: f64) -> f64 {
    let u = x / tau;

    if u > 30.0 {
        x
    } else if u < -30.0 {
        0.0
    } else if u >= 0.0 {
        tau * (u + (-u).exp().ln_1p())
    } else {
        tau * u.exp().ln_1p()
    }
}

fn extract_nondominated_slices<'a>(pts: &[&'a [f64]]) -> Vec<&'a [f64]> {
    let mut out: Vec<&'a [f64]> = Vec::new();

    'outer: for (i, &pi) in pts.iter().enumerate() {
        for (j, &pj) in pts.iter().enumerate() {
            if i == j {
                continue;
            }

            let mut all_le = true;
            let mut any_lt = false;

            for (&vj, &vi) in pj.iter().zip(pi.iter()) {
                if vj > vi {
                    all_le = false;
                    break;
                }

                if vj < vi {
                    any_lt = true;
                }
            }

            if all_le && (any_lt || j < i) {
                continue 'outer;
            }
        }

        out.push(pi);
    }

    out
}

/// Split every box $B = [\ell, u]$ intersecting the dominated orthant $[p, +\infty)^M$
/// into at most $M$ strictly disjoint remaining boxes covering $B \setminus [p, u]$.
fn split_boxes_by_point(boxes: Vec<Hyperbox>, p: &[f64], m: usize) -> Vec<Hyperbox> {
    let mut next = Vec::with_capacity(boxes.len() * 2);

    for b in boxes {
        let mut intersects = true;

        for k in 0..m {
            if p[k] >= b.upper[k] {
                intersects = false;
                break;
            }
        }

        if !intersects {
            next.push(b);
            continue;
        }

        for k in 0..m {
            let p_gt_lo = if b.lower[k].is_finite() {
                p[k] > b.lower[k]
            } else {
                true
            };

            if !p_gt_lo {
                continue;
            }

            let mut lo = vec![0.0_f64; m];
            let mut hi = vec![0.0_f64; m];
            let mut valid = true;

            for j in 0..m {
                if j < k {
                    lo[j] = if b.lower[j].is_finite() {
                        p[j].max(b.lower[j])
                    } else {
                        p[j]
                    };
                    hi[j] = b.upper[j];
                } else if j == k {
                    lo[j] = b.lower[j];
                    hi[j] = p[j];
                } else {
                    lo[j] = b.lower[j];
                    hi[j] = b.upper[j];
                }

                if lo[j].is_finite() && lo[j] >= hi[j] {
                    valid = false;
                    break;
                }
            }

            if valid {
                next.push(Hyperbox {
                    lower: lo,
                    upper: hi,
                });
            }
        }
    }

    next
}
