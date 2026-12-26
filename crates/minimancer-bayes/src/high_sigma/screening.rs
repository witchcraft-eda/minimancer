//! Zero-allocation 8-query blocked streaming GP screening (`100k–1M+` points)
//! with exact $O(M)$ mean-first early certification and Acklam rational inverse-normal CDF.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::acquisition::{ActiveLearningCriterion, bichon_eff_scaled};
use broomstick_stats::qmc::OwenSobol;
use minimancer_core::{CounterRng, Error, Result};

use crate::surrogate::{SurrogateModel, SurrogateWorkspace};

use super::FailureSample;
use super::pareto::l2_norm;

/// Reusable zero-allocation scratch workspace for 8-query blocked streaming
/// million-point surrogate screening via [`screen_gp_pool_with_workspace`].
#[derive(Clone, Debug)]
pub struct HighSigmaScreenWorkspace {
    pub(super) dim: usize,
    pub(super) keep_boundary: usize,
    pub(super) keep_worst: usize,
    pub(super) surrogate_ws: SurrogateWorkspace,
    u_buf: Vec<f64>,
    qmc_buf: Vec<f64>,
    u_batch: Vec<f64>,
    pub(super) boundary_coords: Vec<f64>,
    pub(super) boundary_scores: Vec<f64>,
    pub(super) boundary_means: Vec<f64>,
    pub(super) boundary_stds: Vec<f64>,
    pub(super) boundary_len: usize,
    pub(super) worst_coords: Vec<f64>,
    pub(super) worst_vals: Vec<f64>,
    pub(super) worst_len: usize,
}

impl HighSigmaScreenWorkspace {
    /// Pre-allocate scratch buffers for streaming GP screening in `dim` dimensions
    /// against a surrogate with up to `max_obs_rows` Cholesky rows.
    #[must_use]
    pub fn with_capacity(
        max_obs_rows: usize,
        dim: usize,
        keep_boundary: usize,
        keep_worst: usize,
    ) -> Self {
        let kb = keep_boundary.max(1);
        let kw = keep_worst.max(1);

        Self {
            dim,
            keep_boundary: kb,
            keep_worst: kw,
            surrogate_ws: SurrogateWorkspace::with_capacity(max_obs_rows, dim),
            u_buf: vec![0.0_f64; dim],
            qmc_buf: vec![0.0_f64; dim],
            u_batch: vec![0.0_f64; 8 * dim],
            boundary_coords: vec![0.0_f64; kb * dim],
            boundary_scores: vec![f64::NEG_INFINITY; kb],
            boundary_means: vec![0.0_f64; kb],
            boundary_stds: vec![0.0_f64; kb],
            boundary_len: 0,
            worst_coords: vec![0.0_f64; kw * dim],
            worst_vals: vec![f64::INFINITY; kw],
            worst_len: 0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.boundary_len = 0;
        self.worst_len = 0;
    }
}

/// Summary statistics from one streaming [`screen_gp_pool_with_workspace`] pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingScreenSummary {
    /// Number of candidate mismatch vectors screened.
    pub screened: usize,
    /// Number of vectors with predicted mean $\hat{\mu}(\mathbf{u}) \le t$.
    pub fail_count: usize,
    /// Number of candidates that required the $O(M^2)$ variance solve (the rest
    /// were mathematically certified safe by the exact $O(M)$ mean-first bound).
    pub variance_solves: usize,
    /// Minimum Echard $U$-value observed across the screened pool (exact whenever `< u_target`).
    pub min_u: f64,
    /// Unconditional surrogate response mean across the screened pool.
    pub response_mean: f64,
    /// Unconditional surrogate response standard deviation across the screened pool.
    pub response_std: f64,
}

/// Stream `pool_size` standard-normal mismatch vectors through `surrogate` in
/// **8-query blocked batches** with **zero heap allocations** inside the hot loop,
/// using an exact $O(M)$ mean-first lower bound ($U(\mathbf{u}) \ge |\hat{\mu}(\mathbf{u}) - t| / \sigma_{\text{prior}}$)
/// to skip the $O(M^2)$ variance solve on points far from the failure boundary.
///
/// The top boundary candidates and worst failing vectors are populated inside `ws`.
///
/// # Errors
///
/// Rejects dimension mismatches, non-finite thresholds, or zero `pool_size`.
#[allow(clippy::too_many_arguments)]
pub fn screen_gp_pool_with_workspace(
    surrogate: &SurrogateModel,
    dim: usize,
    pool_size: usize,
    threshold: f64,
    u_target: f64,
    criterion: ActiveLearningCriterion,
    seed: u64,
    mut qmc: Option<&mut OwenSobol>,
    ws: &mut HighSigmaScreenWorkspace,
) -> Result<StreamingScreenSummary> {
    if dim == 0 || ws.dim != dim {
        return Err(Error::DimensionMismatch {
            expected: dim,
            actual: ws.dim,
        });
    }

    if pool_size == 0 || !threshold.is_finite() || !u_target.is_finite() || u_target < 0.0 {
        return Err(Error::InvalidParameter(
            "invalid streaming screen parameters",
        ));
    }

    ws.reset();
    let mut rng = CounterRng::new(seed);
    let mut fail_count = 0_usize;
    let mut variance_solves = 0_usize;
    let mut min_u = f64::INFINITY;
    let mut min_retained_score = f64::NEG_INFINITY;
    let prior_var = surrogate.kernel().variance().max(0.0);

    // Welford online mean & M2 for unconditional Cpk.
    let mut w_mean = 0.0_f64;
    let mut w_m2 = 0.0_f64;

    let mut idx = 0_usize;
    let mut means8 = [0.0_f64; 8];

    // 8-query blocked hot loop (zero heap allocations!).
    while idx + 8 <= pool_size {
        for q in 0..8 {
            let dst = &mut ws.u_batch[q * dim..(q + 1) * dim];

            if let Some(seq) = qmc.as_deref_mut() {
                let _ = seq.next_into(&mut ws.qmc_buf[..dim]);

                for j in 0..dim {
                    let p = ws.qmc_buf[j].clamp(1e-12, 1.0 - 1e-12);
                    dst[j] = fast_normal_inv_cdf(p);
                }
            } else {
                for slot in dst.iter_mut() {
                    *slot = rng.next_normal();
                }
            }
        }

        surrogate.predict_means_batch8_with_workspace(
            &ws.u_batch,
            dim,
            &mut means8,
            &mut ws.surrogate_ws,
        )?;

        for (q, &mean) in means8.iter().enumerate() {
            let count_f = (idx + q + 1) as f64;
            let delta = mean - w_mean;
            w_mean += delta / count_f;
            w_m2 += delta * (mean - w_mean);

            if mean <= threshold {
                fail_count += 1;
                ws.u_buf[..dim].copy_from_slice(&ws.u_batch[q * dim..(q + 1) * dim]);
                insert_worst_from_u_buf(ws, mean);
            }

            let abs_diff = (mean - threshold).abs();
            let cutoff_u = match criterion {
                ActiveLearningCriterion::EchardU => {
                    if min_retained_score.is_finite() {
                        (-min_retained_score).max(u_target)
                    } else {
                        f64::INFINITY
                    }
                }
                ActiveLearningCriterion::BichonEff { band_sigma } => {
                    if ws.boundary_len < ws.keep_boundary {
                        f64::INFINITY
                    } else {
                        band_sigma.max(u_target)
                    }
                }
            };

            let var_stop = if cutoff_u.is_finite() && cutoff_u > 0.0 {
                let ratio = abs_diff / cutoff_u;
                ratio * ratio
            } else {
                -1.0
            };

            // Instant O(1) mean-first certification before ANY kernel/Cholesky work!
            if prior_var <= var_stop {
                if cutoff_u < min_u {
                    min_u = cutoff_u;
                }

                continue;
            }

            ws.u_buf[..dim].copy_from_slice(&ws.u_batch[q * dim..(q + 1) * dim]);

            let Some(var) = surrogate.finish_variance_bounded_batch_slot_with_workspace(
                q,
                &ws.u_buf[..dim],
                var_stop,
                &mut ws.surrogate_ws,
            )?
            else {
                if cutoff_u < min_u {
                    min_u = cutoff_u;
                }

                continue;
            };

            variance_solves += 1;
            let sd = var.sqrt();
            let u_val = if sd <= 1e-15 {
                if abs_diff == 0.0 { 0.0 } else { f64::INFINITY }
            } else {
                abs_diff / sd
            };

            if u_val < min_u {
                min_u = u_val;
            }

            let priority = match criterion {
                ActiveLearningCriterion::EchardU => -u_val,
                ActiveLearningCriterion::BichonEff { band_sigma } => {
                    if sd <= 1e-15 {
                        0.0
                    } else {
                        bichon_eff_scaled(mean, sd, threshold, band_sigma).map_or(0.0, |v| v.value)
                    }
                }
            };

            if priority > min_retained_score || ws.boundary_len < ws.keep_boundary {
                min_retained_score = insert_boundary_from_u_buf(ws, priority, mean, sd);
            }
        }

        idx += 8;
    }

    // Remainder samples (< 8).
    while idx < pool_size {
        if let Some(seq) = qmc.as_deref_mut() {
            let _ = seq.next_into(&mut ws.qmc_buf[..dim]);

            for j in 0..dim {
                let p = ws.qmc_buf[j].clamp(1e-12, 1.0 - 1e-12);
                ws.u_buf[j] = fast_normal_inv_cdf(p);
            }
        } else {
            for slot in ws.u_buf.iter_mut().take(dim) {
                *slot = rng.next_normal();
            }
        }

        let mean = surrogate.predict_mean_with_workspace(&ws.u_buf[..dim], &mut ws.surrogate_ws)?;
        let count_f = (idx + 1) as f64;
        let delta = mean - w_mean;
        w_mean += delta / count_f;
        w_m2 += delta * (mean - w_mean);

        if mean <= threshold {
            fail_count += 1;
            insert_worst_from_u_buf(ws, mean);
        }

        let abs_diff = (mean - threshold).abs();
        let cutoff_u = match criterion {
            ActiveLearningCriterion::EchardU => {
                if min_retained_score.is_finite() {
                    (-min_retained_score).max(u_target)
                } else {
                    f64::INFINITY
                }
            }
            ActiveLearningCriterion::BichonEff { band_sigma } => {
                if ws.boundary_len < ws.keep_boundary {
                    f64::INFINITY
                } else {
                    band_sigma.max(u_target)
                }
            }
        };

        let var_stop = if cutoff_u.is_finite() && cutoff_u > 0.0 {
            let ratio = abs_diff / cutoff_u;
            ratio * ratio
        } else {
            -1.0
        };

        let Some(var) =
            surrogate.finish_variance_bounded_with_workspace(var_stop, &mut ws.surrogate_ws)?
        else {
            if cutoff_u < min_u {
                min_u = cutoff_u;
            }

            idx += 1;
            continue;
        };

        variance_solves += 1;
        let sd = var.sqrt();
        let u_val = if sd <= 1e-15 {
            if abs_diff == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            abs_diff / sd
        };

        if u_val < min_u {
            min_u = u_val;
        }

        let priority = match criterion {
            ActiveLearningCriterion::EchardU => -u_val,
            ActiveLearningCriterion::BichonEff { band_sigma } => {
                if sd <= 1e-15 {
                    0.0
                } else {
                    bichon_eff_scaled(mean, sd, threshold, band_sigma).map_or(0.0, |v| v.value)
                }
            }
        };

        if priority > min_retained_score || ws.boundary_len < ws.keep_boundary {
            min_retained_score = insert_boundary_from_u_buf(ws, priority, mean, sd);
        }

        idx += 1;
    }

    let response_std = if pool_size > 1 {
        (w_m2 / (pool_size as f64)).max(0.0).sqrt()
    } else {
        0.0
    };

    Ok(StreamingScreenSummary {
        screened: pool_size,
        fail_count,
        variance_solves,
        min_u,
        response_mean: w_mean,
        response_std,
    })
}

/// Zero-allocation helper borrowing `ws.u_buf` and writing into `ws.boundary_*` cleanly.
#[inline]
fn insert_boundary_from_u_buf(
    ws: &mut HighSigmaScreenWorkspace,
    score: f64,
    mean: f64,
    std: f64,
) -> f64 {
    let d = ws.dim;

    if ws.boundary_len < ws.keep_boundary {
        let slot = ws.boundary_len;
        ws.boundary_coords[slot * d..(slot + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.boundary_scores[slot] = score;
        ws.boundary_means[slot] = mean;
        ws.boundary_stds[slot] = std;
        ws.boundary_len += 1;

        if ws.boundary_len < ws.keep_boundary {
            return f64::NEG_INFINITY;
        }
    } else {
        let mut min_idx = 0_usize;
        let mut min_score = ws.boundary_scores[0];

        for (i, &s) in ws
            .boundary_scores
            .iter()
            .enumerate()
            .take(ws.boundary_len)
            .skip(1)
        {
            if s < min_score {
                min_score = s;
                min_idx = i;
            }
        }

        if score <= min_score {
            return min_score;
        }

        ws.boundary_coords[min_idx * d..(min_idx + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.boundary_scores[min_idx] = score;
        ws.boundary_means[min_idx] = mean;
        ws.boundary_stds[min_idx] = std;
    }

    let mut min_score = ws.boundary_scores[0];

    for &s in ws.boundary_scores.iter().take(ws.boundary_len).skip(1) {
        if s < min_score {
            min_score = s;
        }
    }

    min_score
}

/// Zero-allocation helper inserting `ws.u_buf` into `ws.worst_*` without split-borrow issues.
#[inline]
fn insert_worst_from_u_buf(ws: &mut HighSigmaScreenWorkspace, val: f64) {
    let d = ws.dim;

    if ws.worst_len < ws.keep_worst {
        let slot = ws.worst_len;
        ws.worst_coords[slot * d..(slot + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.worst_vals[slot] = val;
        ws.worst_len += 1;
        return;
    }

    let mut max_idx = 0_usize;
    let mut max_val = ws.worst_vals[0];

    for (i, &v) in ws.worst_vals.iter().enumerate().take(ws.worst_len).skip(1) {
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }

    if val < max_val {
        ws.worst_coords[max_idx * d..(max_idx + 1) * d].copy_from_slice(&ws.u_buf[..d]);
        ws.worst_vals[max_idx] = val;
    }
}

pub(super) fn extract_worst_from_ws(ws: &HighSigmaScreenWorkspace) -> Vec<FailureSample> {
    let d = ws.dim;
    let mut out = Vec::with_capacity(ws.worst_len);

    for i in 0..ws.worst_len {
        let u = ws.worst_coords[i * d..(i + 1) * d].to_vec();
        let radius_sigma = l2_norm(&u);
        out.push(FailureSample {
            u,
            limit_state: ws.worst_vals[i],
            radius_sigma,
            exact: false,
        });
    }

    out.sort_by(|a, b| a.limit_state.total_cmp(&b.limit_state));
    out
}

/// Fast minimax rational inverse standard-normal CDF (Acklam 2003, max
/// relative error `< 1.15e-9` on `(1e-12, 1 - 1e-12)`) for million-point
/// streaming QMC-to-Gaussian screening in nanoseconds per sample.
#[inline]
pub(crate) fn fast_normal_inv_cdf(p: f64) -> f64 {
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        num / den
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
        num / den
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -(num / den)
    }
}
