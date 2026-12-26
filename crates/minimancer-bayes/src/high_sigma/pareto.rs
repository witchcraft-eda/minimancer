//! $O(n N d)$ Saltelli rank-1 Sobol sensitivity & SRC mismatch-contribution
//! Pareto ranking, process capability (`Cpk`), and initial Gaussian DOE helpers.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::qmc::{MAX_SOBOL_DIM, OwenSobol, Sobol};
use broomstick_stats::sensitivity::{sobol_indices_from_samples, src_coefficients};
use minimancer_core::{CounterRng, Error, Result};

use crate::surrogate::{SurrogateModel, SurrogateWorkspace};

use super::OffenderRank;
use super::screening::fast_normal_inv_cdf;

/// Compute total-effect & first-order Sobol sensitivity indices and Standardized
/// Regression Coefficients (`SRC`) in strictly $O(n N d)$ flops via rank-1
/// coordinate squared-distance deltas!
pub(super) fn compute_sobol_src_pareto(
    surr: &SurrogateModel,
    dim: usize,
    base_samples: usize,
    seed: u64,
) -> Result<(Vec<OffenderRank>, f64)> {
    let n = base_samples;

    if n < 8 {
        return Ok((Vec::new(), 0.0));
    }

    let d = dim;
    let mut sws = SurrogateWorkspace::with_capacity(surr.obs_rows() + 8, d);
    let mut a_flat = vec![0.0_f64; n * d];
    let mut b_flat = vec![0.0_f64; n * d];

    if 2 * d <= MAX_SOBOL_DIM {
        let mut qmc = Sobol::with_scramble(2 * d, seed ^ 0x50B0_1111)
            .map_err(|_| Error::InvalidParameter("sobol init failed"))?;
        qmc.seek(1);
        let mut row = vec![0.0_f64; 2 * d];

        for k in 0..n {
            qmc.next_into(&mut row)
                .map_err(|_| Error::InvalidParameter("sobol draw failed"))?;

            for j in 0..d {
                a_flat[k * d + j] = fast_normal_inv_cdf(row[j].clamp(1e-12, 1.0 - 1e-12));
                b_flat[k * d + j] = fast_normal_inv_cdf(row[d + j].clamp(1e-12, 1.0 - 1e-12));
            }
        }
    } else {
        let mut rng = CounterRng::new(seed ^ 0x50B0_1111);

        for slot in &mut a_flat {
            *slot = rng.next_normal();
        }

        for slot in &mut b_flat {
            *slot = rng.next_normal();
        }
    }

    let mut y_a = vec![0.0_f64; n];
    let mut y_b = vec![0.0_f64; n];
    let mut y_ab_flat = vec![0.0_f64; d * n];
    let mut y_ab_row = vec![0.0_f64; d];

    for k in 0..n {
        let row_a = &a_flat[k * d..(k + 1) * d];
        let row_b = &b_flat[k * d..(k + 1) * d];

        let (ya, yb) =
            surr.predict_sobol_ab_row_with_workspace(row_a, row_b, &mut y_ab_row, &mut sws)?;
        y_a[k] = ya;
        y_b[k] = yb;

        for j in 0..d {
            y_ab_flat[j * n + k] = y_ab_row[j];
        }
    }

    let y_ab_slices: Vec<&[f64]> = (0..d).map(|j| &y_ab_flat[j * n..(j + 1) * n]).collect();
    let sobol_rep = sobol_indices_from_samples(&y_a, &y_b, &y_ab_slices)
        .map_err(|_| Error::InvalidParameter("sobol index calculation failed"))?;

    let (src_coeffs, r2) = match src_coefficients(&a_flat, d, &y_a) {
        Ok(reg) => (reg.coefficients, reg.r_squared),
        Err(_) => (vec![0.0; d], 0.0),
    };

    let st_sum: f64 = sobol_rep.total_order.iter().map(|&v| v.max(0.0)).sum();

    let mut pareto: Vec<OffenderRank> = (0..d)
        .map(|j| {
            let st = sobol_rep.total_order[j].max(0.0);
            let share = if st_sum > 0.0 { st / st_sum } else { 0.0 };

            OffenderRank {
                param_index: j,
                first_order: sobol_rep.first_order[j],
                total_order: sobol_rep.total_order[j],
                src_coefficient: src_coeffs[j],
                variance_share: share,
            }
        })
        .collect();

    pareto.sort_by(|a, b| {
        b.total_order
            .total_cmp(&a.total_order)
            .then_with(|| a.param_index.cmp(&b.param_index))
    });

    Ok((pareto, r2))
}

pub(super) fn generate_initial_gaussian_doe(
    dim: usize,
    n_init: usize,
    spread_sigma: f64,
    rng: &mut CounterRng,
) -> Vec<Vec<f64>> {
    let mut pts = Vec::with_capacity(n_init);
    let seed = rng.next_u64();
    let mut qmc = if dim <= MAX_SOBOL_DIM {
        OwenSobol::new(dim, seed).ok()
    } else {
        None
    };
    let mut buf = vec![0.0_f64; dim];
    let n_core = n_init / 2;

    for i in 0..n_init {
        let scale = if i < n_core { 1.0 } else { spread_sigma };

        if let Some(ref mut seq) = qmc {
            let _ = seq.next_into(&mut buf);

            for slot in &mut buf {
                *slot = scale * fast_normal_inv_cdf(slot.clamp(1e-12, 1.0 - 1e-12));
            }
        } else {
            for slot in &mut buf {
                *slot = scale * rng.next_normal();
            }
        }

        pts.push(buf.clone());
    }

    pts
}

pub(super) fn compute_cpk(mean: f64, std: f64, lsl: f64, usl: Option<f64>) -> f64 {
    if !std.is_finite() || std <= 0.0 {
        return if mean > lsl { f64::INFINITY } else { 0.0 };
    }

    let cpl = (mean - lsl) / (3.0 * std);

    match usl {
        Some(u) => cpl.min((u - mean) / (3.0 * std)),
        None => cpl,
    }
}

pub(super) fn mean_and_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }

    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, var.max(0.0).sqrt())
}

#[inline]
pub(super) fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}
