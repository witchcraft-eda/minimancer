//! Active-Learning Subset Simulation (`AK-SS`) conditional MMA MCMC levels
//! with retained surrogate means, rejected-step `(mean, std)` caching, exact
//! mean-first $U$-value lower-bound filtering, and zero wasted `bichon_eff` work!

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::normal_inv_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::acquisition::{ActiveLearningCriterion, bichon_eff_scaled};
use broomstick_stats::confidence::{ConfidenceInterval, clopper_pearson};
use broomstick_stats::qmc::{MAX_SOBOL_DIM, OwenSobol};
use minimancer_core::{CounterRng, Error, Result};

use crate::bo::l2_dist_sq;
use crate::surrogate::{SurrogateModel, SurrogateWorkspace};

use super::pareto::{l2_norm, mean_and_std};
use super::screening::fast_normal_inv_cdf;
use super::{ActiveHighSigmaEstimator, EstimatorPhase, FailureSample};

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct SubsetState {
    pub(super) level: usize,
    pub(super) level_enrich_count: usize,
    pub(super) log_pf: f64,
    pub(super) cov_sq_sum: f64,
    pub(super) prev_threshold: Option<f64>,
    pub(super) prev_seeds: Vec<Vec<f64>>,
    pub(super) level_rng_seeds: Vec<u64>,
    pub(super) nominal_mean: f64,
    pub(super) nominal_std: f64,
    pub(super) nominal_recorded: bool,
}

impl SubsetState {
    pub(super) fn new(max_levels: usize, rng: &mut CounterRng) -> Self {
        let mut level_rng_seeds = Vec::with_capacity(max_levels.max(1));

        for _ in 0..max_levels.max(1) {
            level_rng_seeds.push(rng.next_u64());
        }

        Self {
            level: 0,
            level_enrich_count: 0,
            log_pf: 0.0,
            cov_sq_sum: 0.0,
            prev_threshold: None,
            prev_seeds: Vec::new(),
            level_rng_seeds,
            nominal_mean: 0.0,
            nominal_std: 0.0,
            nominal_recorded: false,
        }
    }
}

impl ActiveHighSigmaEstimator {
    pub(super) fn advance_subset_and_select_batch(
        &mut self,
        batch_size: usize,
    ) -> Result<Vec<Vec<f64>>> {
        let Some(ref surr) = self.surrogate else {
            return Ok(Vec::new());
        };

        let d = self.dim;
        let n_seeds = ((self.options.subset_samples_per_level as f64)
            * self.options.subset_level_prob)
            .round()
            .max(1.0) as usize;
        let chain_len = (self.options.subset_samples_per_level / n_seeds).max(2);
        let n_actual = n_seeds * chain_len;
        let p0_eff = (n_seeds as f64) / (n_actual as f64);
        let mut sws = SurrogateWorkspace::with_capacity(surr.obs_rows() + 8, d);

        let mut pool_coords = vec![0.0_f64; n_actual * d];
        let mut pool_means = vec![0.0_f64; n_actual];
        let mut is_duplicate = vec![false; n_actual];
        let prior_var = surr.kernel().variance().max(0.0);

        loop {
            let level = self.subset.level;
            let level_seed = self.subset.level_rng_seeds[level];

            // 1. Generate conditional level pool AND retain surrogate means in ONE pass!
            if level == 0 {
                generate_level0_gaussian_pool(d, n_actual, level_seed, &mut pool_coords);
                is_duplicate.fill(false);

                // Blocked 8-query mean evaluation!
                let mut idx = 0_usize;
                let mut means8 = [0.0_f64; 8];

                while idx + 8 <= n_actual {
                    surr.predict_means_batch8_with_workspace(
                        &pool_coords[idx * d..(idx + 8) * d],
                        d,
                        &mut means8,
                        &mut sws,
                    )?;
                    pool_means[idx..idx + 8].copy_from_slice(&means8);
                    idx += 8;
                }

                while idx < n_actual {
                    let u = &pool_coords[idx * d..(idx + 1) * d];
                    pool_means[idx] = surr.predict_mean_with_workspace(u, &mut sws)?;
                    idx += 1;
                }
            } else {
                generate_mma_level_pool_with_means(
                    MmaLevelParams {
                        dim: d,
                        prev_seeds: &self.subset.prev_seeds,
                        chain_len,
                        prev_threshold: self.subset.prev_threshold.unwrap_or(f64::INFINITY),
                        proposal_std: self.options.subset_proposal_std,
                        seed: level_seed,
                    },
                    surr,
                    &mut sws,
                    MmaLevelBuffers {
                        coords: &mut pool_coords,
                        means: &mut pool_means,
                        is_duplicate: &mut is_duplicate,
                    },
                )?;
            }

            self.surrogate_screened += n_actual;

            if level == 0 {
                let (m, s) = mean_and_std(&pool_means);
                self.subset.nominal_mean = m;
                self.subset.nominal_std = s;
                self.subset.nominal_recorded = true;
            }

            // 2. Determine intermediate level threshold t_k = max(t_final, q_{p0}(mu))
            //    purely from retained means BEFORE running ANY O(M^2) variance solves!
            let mut order: Vec<usize> = (0..n_actual).collect();
            order.sort_by(|&a, &b| pool_means[a].total_cmp(&pool_means[b]));

            let level_fails = pool_means
                .iter()
                .filter(|&&y| y <= self.options.threshold)
                .count();
            let raw_thresh =
                f64::midpoint(pool_means[order[n_seeds - 1]], pool_means[order[n_seeds]]);
            let is_final = level_fails >= n_seeds
                || raw_thresh <= self.options.threshold
                || level + 1 >= self.options.subset_max_levels;
            let t_k = if is_final {
                self.options.threshold
            } else {
                raw_thresh.max(self.options.threshold)
            };

            let budget_allows_enrich = self.subset.level_enrich_count
                < self.options.max_enrich_per_level
                && self.evaluations < self.options.max_exact_evaluations;

            // 3. Exact mean-first U lower-bound variance scan with dynamic cutoff tightening!
            //    Skips:
            //    (a) every rejected MCMC duplicate (reusing cached std from previous step!),
            //    (b) every sample certified safe by |mean - t_k| / prior_std >= dyn_cutoff_u,
            //    (c) bichon_eff_scaled completely when criterion is EchardU!
            let base_cutoff_u = match self.options.criterion {
                ActiveLearningCriterion::EchardU => self.options.u_target,
                ActiveLearningCriterion::BichonEff { band_sigma } => {
                    band_sigma.max(self.options.u_target)
                }
            };
            let is_echard = matches!(self.options.criterion, ActiveLearningCriterion::EchardU);
            let keep_uncertain = (batch_size * 16).clamp(32, 96);

            let mut min_u = f64::INFINITY;
            let mut dyn_cutoff_u = base_cutoff_u;
            let mut last_std_opt: Option<f64> = None;
            let mut uncertain: Vec<(usize, f64)> = Vec::with_capacity(keep_uncertain);

            for i in 0..n_actual {
                let mean = pool_means[i];
                let abs_diff = (mean - t_k).abs();

                // Reuse cached variance result for rejected MCMC duplicates (exact same u!).
                let sd_opt = if is_duplicate[i] {
                    last_std_opt
                } else {
                    let var_stop = if dyn_cutoff_u > 0.0 {
                        let ratio = abs_diff / dyn_cutoff_u;
                        ratio * ratio
                    } else {
                        -1.0
                    };

                    let res = if prior_var <= var_stop {
                        None
                    } else {
                        let u = &pool_coords[i * d..(i + 1) * d];
                        surr.eval_variance_bounded_with_workspace(u, var_stop, &mut sws)?
                            .map(f64::sqrt)
                    };
                    last_std_opt = res;
                    res
                };

                let Some(sd) = sd_opt else {
                    if dyn_cutoff_u < min_u {
                        min_u = dyn_cutoff_u;
                    }

                    continue;
                };

                let u_val = if sd <= 1e-15 {
                    if abs_diff == 0.0 { 0.0 } else { f64::INFINITY }
                } else {
                    abs_diff / sd
                };

                if u_val < min_u {
                    min_u = u_val;

                    if !budget_allows_enrich && is_echard {
                        dyn_cutoff_u = dyn_cutoff_u.min(min_u);
                    }
                }

                // Only retain top `keep_uncertain` unique non-duplicate boundary candidates;
                // once full under EchardU, tighten `dyn_cutoff_u` to the worst retained U!
                if budget_allows_enrich && !is_duplicate[i] && u_val < base_cutoff_u {
                    let priority = match self.options.criterion {
                        ActiveLearningCriterion::EchardU => -u_val,
                        ActiveLearningCriterion::BichonEff { band_sigma } => {
                            if sd <= 1e-15 {
                                0.0
                            } else {
                                bichon_eff_scaled(mean, sd, t_k, band_sigma)
                                    .map_or(0.0, |v| v.value)
                            }
                        }
                    };

                    if uncertain.len() < keep_uncertain {
                        uncertain.push((i, priority));

                        if is_echard && uncertain.len() == keep_uncertain {
                            let worst_p = uncertain
                                .iter()
                                .map(|&(_, p)| p)
                                .fold(f64::INFINITY, f64::min);
                            dyn_cutoff_u = dyn_cutoff_u.min(-worst_p);
                        }
                    } else {
                        let mut min_pos = 0_usize;
                        let mut min_p = uncertain[0].1;

                        for (pos, &(_, p)) in uncertain.iter().enumerate().skip(1) {
                            if p < min_p {
                                min_p = p;
                                min_pos = pos;
                            }
                        }

                        if priority > min_p {
                            uncertain[min_pos] = (i, priority);

                            if is_echard {
                                let worst_p = uncertain
                                    .iter()
                                    .map(|&(_, p)| p)
                                    .fold(f64::INFINITY, f64::min);
                                dyn_cutoff_u = dyn_cutoff_u.min(-worst_p);
                            }
                        }
                    }
                }
            }

            let converged_u = min_u >= self.options.u_target;

            // 4. If boundary uncertainty exceeds target and budget permits, select diverse batch!
            if !converged_u && budget_allows_enrich && !uncertain.is_empty() {
                uncertain.sort_by(|a, b| b.1.total_cmp(&a.1));

                let want = batch_size
                    .min(self.options.max_enrich_per_level - self.subset.level_enrich_count)
                    .min(self.options.max_exact_evaluations - self.evaluations)
                    .max(1);
                let min_sep_sq =
                    self.options.min_batch_separation * self.options.min_batch_separation;

                let mut chosen_pts: Vec<Vec<f64>> = Vec::with_capacity(want);

                for &(idx, _) in &uncertain {
                    if chosen_pts.len() >= want {
                        break;
                    }

                    let u = &pool_coords[idx * d..(idx + 1) * d];

                    if self.is_already_sampled(u) {
                        continue;
                    }

                    if chosen_pts
                        .iter()
                        .any(|prev| l2_dist_sq(prev, u) < min_sep_sq)
                    {
                        continue;
                    }

                    chosen_pts.push(u.to_vec());
                }

                // If strict separation excluded all beyond the first, fill remaining from top ranked.
                if chosen_pts.is_empty() {
                    for &(idx, _) in &uncertain {
                        let u = &pool_coords[idx * d..(idx + 1) * d];

                        if !self.is_already_sampled(u) {
                            chosen_pts.push(u.to_vec());
                            break;
                        }
                    }
                }

                if !chosen_pts.is_empty() {
                    self.subset.level_enrich_count += chosen_pts.len();
                    return Ok(chosen_pts);
                }
            }

            // 5. Level certified (or capped): accumulate probability & CoV and advance!
            if is_final {
                self.finish_subset_level(
                    &pool_coords,
                    &pool_means,
                    n_seeds,
                    chain_len,
                    level_fails,
                    min_u,
                )?;
                return Ok(Vec::new());
            }

            let gamma = if level == 0 {
                0.0
            } else {
                estimate_chain_gamma(&pool_means, n_seeds, chain_len, t_k, p0_eff)
            };
            self.subset.log_pf += p0_eff.ln();
            self.subset.cov_sq_sum +=
                ((1.0 - p0_eff) / (p0_eff * (n_actual as f64))) * (1.0 + gamma);
            self.subset.prev_threshold = Some(t_k);
            self.subset.prev_seeds = order
                .iter()
                .take(n_seeds)
                .map(|&idx| pool_coords[idx * d..(idx + 1) * d].to_vec())
                .collect();
            self.subset.level += 1;
            self.subset.level_enrich_count = 0;
        }
    }

    fn finish_subset_level(
        &mut self,
        pool_coords: &[f64],
        pool_means: &[f64],
        n_seeds: usize,
        chain_len: usize,
        level_fails: usize,
        min_u: f64,
    ) -> Result<()> {
        let n_actual = n_seeds * chain_len;
        let level = self.subset.level;

        if level_fails == 0 {
            self.final_pf = 0.0;
            self.final_std_error = 0.0;
            self.final_cov = 0.0;
            self.final_ci = clopper_pearson(0, n_actual as u64, self.options.confidence)
                .map_err(|_| Error::InvalidParameter("clopper-pearson failed"))?;
        } else {
            let p_last = (level_fails as f64) / (n_actual as f64);
            let gamma = if level == 0 {
                0.0
            } else {
                estimate_chain_gamma(
                    pool_means,
                    n_seeds,
                    chain_len,
                    self.options.threshold,
                    p_last,
                )
            };

            let log_pf = self.subset.log_pf + p_last.ln();
            let cov_sq = self.subset.cov_sq_sum
                + ((1.0 - p_last) / (p_last * (n_actual as f64))) * (1.0 + gamma);
            let pf = log_pf.exp().clamp(0.0, 1.0);
            let cov = cov_sq.max(0.0).sqrt();
            let se = pf * cov;

            self.final_pf = pf;
            self.final_cov = cov;
            self.final_std_error = se;
            self.final_ci = subset_clopper_pearson_ci(pf, cov, n_actual, self.options.confidence)?;
        }

        self.final_min_u = min_u;
        self.final_mean = self.subset.nominal_mean;
        self.final_std = self.subset.nominal_std;
        self.final_levels = level + 1;
        self.converged = min_u >= self.options.u_target;
        self.surrogate_worst = extract_worst_from_pool(
            pool_coords,
            pool_means,
            self.dim,
            self.options.threshold,
            self.options.top_failures_keep,
        );
        self.phase = EstimatorPhase::Finished;
        Ok(())
    }

    pub(super) fn finalize_subset_current_surrogate(&mut self) -> Result<()> {
        let saved_cap = self.options.max_exact_evaluations;
        self.options.max_exact_evaluations = self.evaluations;
        let _ = self.advance_subset_and_select_batch(1)?;
        self.options.max_exact_evaluations = saved_cap;
        Ok(())
    }
}

fn generate_level0_gaussian_pool(dim: usize, n: usize, seed: u64, out: &mut [f64]) {
    if dim <= MAX_SOBOL_DIM
        && let Ok(mut qmc) = OwenSobol::new(dim, seed)
    {
        for i in 0..n {
            let row = &mut out[i * dim..(i + 1) * dim];
            let _ = qmc.next_into(row);

            for slot in row.iter_mut() {
                *slot = fast_normal_inv_cdf(slot.clamp(1e-12, 1.0 - 1e-12));
            }
        }

        return;
    }

    let mut rng = CounterRng::new(seed);

    for slot in out.iter_mut().take(n * dim) {
        *slot = rng.next_normal();
    }
}

#[derive(Clone, Copy)]
struct MmaLevelParams<'a> {
    dim: usize,
    prev_seeds: &'a [Vec<f64>],
    chain_len: usize,
    prev_threshold: f64,
    proposal_std: f64,
    seed: u64,
}

struct MmaLevelBuffers<'a> {
    coords: &'a mut [f64],
    means: &'a mut [f64],
    is_duplicate: &'a mut [bool],
}

/// Generate conditional MMA MCMC chains while retaining every predicted surrogate
/// mean directly into `out.means` AND tagging rejected copies in `out.is_duplicate`!
fn generate_mma_level_pool_with_means(
    params: MmaLevelParams<'_>,
    surr: &SurrogateModel,
    ws: &mut SurrogateWorkspace,
    out: MmaLevelBuffers<'_>,
) -> Result<()> {
    let MmaLevelParams {
        dim,
        prev_seeds,
        chain_len,
        prev_threshold,
        proposal_std,
        seed,
    } = params;
    let MmaLevelBuffers {
        coords: coords_out,
        means: means_out,
        is_duplicate,
    } = out;

    let mut rng = CounterRng::new(seed);
    let mut cand = vec![0.0_f64; dim];

    for (s, seed_vec) in prev_seeds.iter().enumerate() {
        let base = s * chain_len;
        coords_out[base * dim..(base + 1) * dim].copy_from_slice(seed_vec);
        means_out[base] = surr.predict_mean_with_workspace(seed_vec, ws)?;
        is_duplicate[base] = false;

        for step in 1..chain_len {
            let prev_idx = base + step - 1;
            let cur_idx = base + step;

            // Component-wise Modified Metropolis–Hastings against standard normal N(0, 1).
            for j in 0..dim {
                let xj = coords_out[prev_idx * dim + j];
                let prop = xj + proposal_std * rng.next_normal();
                let log_acc = 0.5 * (xj * xj - prop * prop);

                if log_acc >= 0.0 || rng.next_f64().max(1e-300).ln() < log_acc {
                    cand[j] = prop;
                } else {
                    cand[j] = xj;
                }
            }

            let y_cand = surr.predict_mean_with_workspace(&cand, ws)?;

            if y_cand <= prev_threshold {
                coords_out[cur_idx * dim..(cur_idx + 1) * dim].copy_from_slice(&cand);
                means_out[cur_idx] = y_cand;
                is_duplicate[cur_idx] = false;
            } else {
                let prev_start = prev_idx * dim;
                let cur_start = cur_idx * dim;

                for j in 0..dim {
                    coords_out[cur_start + j] = coords_out[prev_start + j];
                }

                means_out[cur_idx] = means_out[prev_idx];
                is_duplicate[cur_idx] = true;
            }
        }
    }

    Ok(())
}

/// Au & Beck (2001) Eq. (27) Markov chain correlation factor $\gamma$ across
/// `n_seeds` independent chains of length `chain_len`.
fn estimate_chain_gamma(
    responses: &[f64],
    n_seeds: usize,
    chain_len: usize,
    threshold: f64,
    p: f64,
) -> f64 {
    if chain_len <= 1 || p <= 0.0 || p >= 1.0 {
        return 0.0;
    }

    let r0 = p * (1.0 - p);

    if r0 <= 0.0 {
        return 0.0;
    }

    let mut gamma = 0.0_f64;

    for lag in 1..chain_len {
        let mut sum_prod = 0.0_f64;
        let pairs_per_chain = chain_len - lag;

        for s in 0..n_seeds {
            let base = s * chain_len;

            for j in 0..pairs_per_chain {
                let a = usize::from(responses[base + j] <= threshold);
                let b = usize::from(responses[base + j + lag] <= threshold);
                sum_prod += (a * b) as f64;
            }
        }

        let rk = sum_prod / ((n_seeds * pairs_per_chain) as f64) - p * p;
        let rho_k = rk / r0;
        let weight = 1.0 - (lag as f64) / (chain_len as f64);
        gamma += 2.0 * weight * rho_k;
    }

    gamma.max(0.0)
}

/// Construct a conservative Clopper–Pearson interval matching Subset Simulation's
/// effective binomial sample size (`k_eff ≈ 1 / cov^2`, `n_eff = k_eff / pf`),
/// falling back cleanly to a log-normal CI if `n_eff` overflows `u64`.
fn subset_clopper_pearson_ci(
    pf: f64,
    cov: f64,
    min_trials: usize,
    confidence: f64,
) -> Result<ConfidenceInterval> {
    if pf <= 0.0 {
        return clopper_pearson(0, min_trials as u64, confidence)
            .map_err(|_| Error::InvalidParameter("clopper-pearson failed"));
    }

    if pf >= 1.0 {
        return clopper_pearson(min_trials as u64, min_trials as u64, confidence)
            .map_err(|_| Error::InvalidParameter("clopper-pearson failed"));
    }

    let cov_clamped = cov.max(1e-4);
    let k_eff_f = ((1.0 - pf) / (cov_clamped * cov_clamped)).clamp(1.0, 10_000.0);
    let n_eff_f = (k_eff_f / pf).round();

    if n_eff_f.is_finite() && n_eff_f >= k_eff_f && n_eff_f < 1e15 {
        let k_u = (k_eff_f.round() as u64).max(1);
        let n_u = (n_eff_f as u64).max(k_u);

        if let Ok(mut ci) = clopper_pearson(k_u, n_u, confidence)
            && ci.lower <= pf
            && pf <= ci.upper
            && ci.upper > ci.lower
        {
            ci.point_estimate = pf;
            return Ok(ci);
        }
    }

    // Extreme tail fallback (e.g. > 7.5 sigma where n_eff > 1e15): exact log-normal CI.
    let z = -normal_inv_cdf(0.5 * (1.0 - confidence));
    let factor = (z * cov_clamped).exp();

    Ok(ConfidenceInterval {
        lower: (pf / factor).clamp(0.0, 1.0),
        upper: (pf * factor).clamp(0.0, 1.0),
        point_estimate: pf,
        confidence,
    })
}

fn extract_worst_from_pool(
    pool_coords: &[f64],
    pool_means: &[f64],
    dim: usize,
    threshold: f64,
    keep: usize,
) -> Vec<FailureSample> {
    let mut failing: Vec<(usize, f64)> = pool_means
        .iter()
        .enumerate()
        .filter(|&(_, &m)| m <= threshold)
        .map(|(i, &m)| (i, m))
        .collect();
    failing.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut out = Vec::with_capacity(keep.min(failing.len()));

    for (idx, val) in failing {
        if out.len() >= keep {
            break;
        }

        let u = pool_coords[idx * dim..(idx + 1) * dim].to_vec();

        if out
            .iter()
            .any(|s: &FailureSample| l2_dist_sq(&s.u, &u) < 1e-6)
        {
            continue;
        }

        let radius_sigma = l2_norm(&u);
        out.push(FailureSample {
            u,
            limit_state: val,
            radius_sigma,
            exact: false,
        });
    }

    out
}
