//! Eriksson et al. (2019) Multi-Trust-Region Bayesian Optimization (**`TuRBO-M`**)
//! powered by Wilson et al. Pathwise RFF + Matheron Thompson Sampling, ARD
//! trust-region rescaling, high-D Sobol coordinate perturbation masking
//! ($p_{\text{mask}} = \min(1, 20 / d)$), automatic expand/shrink/restart per
//! trust region, and full async pending-trial awareness!
//!
//! Scales cleanly to $d = 50\text{–}100+$ continuous and mixed spaces with
//! $M$ independent local trust-region GP models competing via joint Thompson
//! sampling.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::OwenSobol;
use minimancer_core::{
    AskTellSolver, BestSolution, Candidate, CounterRng, DesignSpace, Error, Result,
    TerminationReason, TrialEvaluation, TrialStatus,
};

use crate::bo::{l2_dist_sq, sample_qmc_unit};
use crate::pathwise::{PathwiseGpSampler, PathwiseSampleOptions};
use crate::saasbo::fit_sparse_map_ard_gp;
use crate::surrogate::{IncrementalGp, SurrogateWorkspace, kernel_length_scale_at};

/// Configuration for [`TurboMOptimizer`] (`TuRBO-M`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TurboMOptions {
    /// Number of independent local trust regions $M \ge 1$ (default `5`).
    pub num_trust_regions: usize,
    /// Initial Owen-Sobol points evaluated per trust region before fitting GP
    /// (`0` uses `max(4, min(dim, 12))`).
    pub num_init_per_tr: usize,
    /// Initial trust-region side length $L_0 \in (0, 1]$ (default `0.8`).
    pub initial_length: f64,
    /// Minimum trust-region side length $L_{\min}$ triggering a clean restart (default `2^-7`).
    pub min_length: f64,
    /// Maximum trust-region side length $L_{\max}$ (default `1.0`).
    pub max_length: f64,
    /// Consecutive improvements required to double $L_m$ (default `3`).
    pub success_tolerance: usize,
    /// Consecutive non-improvements required to halve $L_m$ (`0` uses `max(4, dim / 2)`).
    pub failure_tolerance: usize,
    /// Number of Thompson-sampling candidate perturbations evaluated per trust region (default `1024`).
    pub num_candidates: usize,
    /// Number of Random Fourier Features used by [`PathwiseGpSampler`] (default `256`).
    pub num_rff_features: usize,
    /// Observation noise variance $\sigma_n^2$ (default `1e-5`).
    pub noise_variance: f64,
    /// Enable ARD per-axis length scales inside each trust region (default `true`).
    pub use_ard: bool,
    /// Refit local GP hyperparameters via MLE every `refit_interval` observations per TR (default `3`).
    pub refit_interval: usize,
    /// Maximum MLE iterations per local GP refit (default `25`).
    pub mle_max_iters: usize,
    /// Maximum local observations retained per trust region for $O(N_{\text{loc}}^3)$ speed (default `160`).
    pub max_local_obs: usize,
    /// Deterministic PRNG seed (default `42`).
    pub seed: u64,
}

impl Default for TurboMOptions {
    fn default() -> Self {
        Self {
            num_trust_regions: 5,
            num_init_per_tr: 0,
            initial_length: 0.8,
            min_length: 0.007_812_5,
            max_length: 1.0,
            success_tolerance: 3,
            failure_tolerance: 0,
            num_candidates: 1024,
            num_rff_features: 256,
            noise_variance: 1e-5,
            use_ard: true,
            refit_interval: 3,
            mle_max_iters: 25,
            max_local_obs: 160,
            seed: 42,
        }
    }
}

impl TurboMOptions {
    fn validate(&self) -> Result<()> {
        if self.num_trust_regions == 0
            || self.min_length <= 0.0
            || self.initial_length < self.min_length
            || self.max_length > 1.0
            || self.initial_length > self.max_length
            || self.num_candidates == 0
            || self.num_rff_features == 0
            || !self.noise_variance.is_finite()
            || self.noise_variance <= 0.0
        {
            return Err(Error::InvalidParameter("invalid TurboMOptions"));
        }

        Ok(())
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct TrObs {
    unit: Vec<f64>,
    value: f64,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct TrustRegionState {
    length: f64,
    success_count: usize,
    failure_count: usize,
    best_val: f64,
    best_unit: Vec<f64>,
    restarts: usize,
    init_queue: Vec<Vec<f64>>,
    obs: Vec<TrObs>,
    obs_since_refit: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    y_min: f64,
    #[cfg_attr(feature = "serde", serde(default = "default_one"))]
    y_scale: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    y_mean: f64,
    #[cfg_attr(feature = "serde", serde(default = "default_one"))]
    y_std: f64,
    #[cfg_attr(feature = "serde", serde(skip))]
    gp: Option<IncrementalGp>,
}

#[cfg(feature = "serde")]
const fn default_one() -> f64 {
    1.0
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PendingTrCandidate {
    cand: Candidate,
    tr_idx: usize,
}

/// Complete serializable checkpoint of [`TurboMOptimizer`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TurboMCheckpoint {
    space: DesignSpace,
    options: TurboMOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    regions: Vec<TrustRegionState>,
    pending: Vec<PendingTrCandidate>,
    best: Option<BestSolution>,
}

/// Multi-Trust-Region Bayesian Optimizer (`TuRBO-M`, Eriksson et al. 2019)
/// implementing [`AskTellSolver`] with Pathwise RFF + Matheron Thompson Sampling
/// and full async pending-trial conditioning.
#[derive(Clone, Debug)]
pub struct TurboMOptimizer {
    space: DesignSpace,
    options: TurboMOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    regions: Vec<TrustRegionState>,
    pending: Vec<PendingTrCandidate>,
    best: Option<BestSolution>,
}

impl TurboMOptimizer {
    /// Construct a new [`TurboMOptimizer`] over `space`.
    ///
    /// # Errors
    ///
    /// Rejects invalid [`TurboMOptions`] or QMC initialization errors.
    pub fn new(space: DesignSpace, options: TurboMOptions) -> Result<Self> {
        options.validate()?;

        let dim = space.dim();
        let n_init = if options.num_init_per_tr == 0 {
            dim.clamp(4, 10)
        } else {
            options.num_init_per_tr.max(2)
        };

        let mut regions = Vec::with_capacity(options.num_trust_regions);

        for m in 0..options.num_trust_regions {
            let seed_m = options
                .seed
                .wrapping_add(10_007_u64.wrapping_mul((m as u64) + 1));
            let init_queue = sample_qmc_unit(dim, n_init, seed_m)?;

            regions.push(TrustRegionState {
                length: options.initial_length,
                success_count: 0,
                failure_count: 0,
                best_val: f64::INFINITY,
                best_unit: vec![0.5_f64; dim],
                restarts: 0,
                init_queue,
                obs: Vec::new(),
                obs_since_refit: 0,
                y_min: 0.0,
                y_scale: 1.0,
                y_mean: 0.0,
                y_std: 1.0,
                gp: None,
            });
        }

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            regions,
            pending: Vec::new(),
            best: None,
        })
    }

    /// Number of independent trust regions $M$.
    #[inline]
    #[must_use]
    pub fn num_trust_regions(&self) -> usize {
        self.regions.len()
    }

    /// Current trust-region side lengths $L_0, \dots, L_{M-1}$.
    #[must_use]
    pub fn trust_region_lengths(&self) -> Vec<f64> {
        self.regions.iter().map(|r| r.length).collect()
    }

    /// Total trust-region restarts triggered across all $M$ regions.
    #[must_use]
    pub fn total_restarts(&self) -> usize {
        self.regions.iter().map(|r| r.restarts).sum()
    }

    fn fit_region_gp(&mut self, tr_idx: usize) -> Result<()> {
        let dim = self.space.dim();
        let region = &mut self.regions[tr_idx];
        let n = region.obs.len();

        if n < 2 {
            return Ok(());
        }

        // Apply order-preserving log1p warping + z-standardization so heavy-tailed
        // objectives (like Branin) stay well-conditioned and Thompson Sampling
        // properly exploits deep minima rather than chasing uncalibrated prior spikes!
        let pts: Vec<&[f64]> = region.obs.iter().map(|o| o.unit.as_slice()).collect();
        let raw_vals: Vec<f64> = region.obs.iter().map(|o| o.value).collect();
        let mut sorted_raw = raw_vals.clone();
        sorted_raw.sort_by(f64::total_cmp);
        let y_min = sorted_raw[0];
        let q75 = sorted_raw[(3 * n) / 4];
        let q25 = sorted_raw[n / 4];
        let y_scale = (q75 - q25).max(sorted_raw[n - 1] - y_min).max(1e-6);

        let warped: Vec<f64> = raw_vals
            .iter()
            .map(|&y| ((y - y_min).max(0.0) / y_scale).ln_1p())
            .collect();
        let mean = warped.iter().sum::<f64>() / (n as f64);
        let var = warped.iter().map(|&w| (w - mean).powi(2)).sum::<f64>() / (n as f64);
        let std = var.sqrt().max(1e-6);
        let std_vals: Vec<f64> = warped.iter().map(|&w| (w - mean) / std).collect();

        region.y_min = y_min;
        region.y_scale = y_scale;
        region.y_mean = mean;
        region.y_std = std;

        let reserve = n + 32;

        // For high-D ARD (dim > 12), use Half-Cauchy sparse MAP-regularized ARD GP so
        // irrelevant dummy dimensions automatically grow huge length scales instead of
        // overfitting small local observation archives!
        let gp = if self.options.use_ard && dim > 12 {
            fit_sparse_map_ard_gp(&pts, &std_vals, 0.15, self.options.mle_max_iters, reserve)?
        } else {
            let init_ls = (0.5 * (dim as f64).sqrt()).clamp(0.4, 8.0);
            let max_ls = (4.0 * (dim as f64).sqrt()).max(10.0);

            let init_kernel = region.gp.as_ref().map_or_else(
                || {
                    if self.options.use_ard {
                        GpKernel::ArdMatern52 {
                            length_scales: vec![init_ls; dim],
                            variance: 1.0,
                        }
                    } else {
                        GpKernel::Matern52 {
                            length_scale: init_ls,
                            variance: 1.0,
                        }
                    }
                },
                |prev| prev.kernel().clone(),
            );

            let fit_opts = GpFitOptions::default()
                .with_max_iters(self.options.mle_max_iters)
                .with_length_scale_bounds(0.05, max_ls)
                .with_optimize_noise(false, 1e-6, 1.0);

            IncrementalGp::fit_mle(
                &pts,
                &std_vals,
                init_kernel.clone(),
                self.options.noise_variance.max(1e-4),
                fit_opts,
                reserve,
            )
            .or_else(|_| {
                IncrementalGp::fit(
                    &pts,
                    &std_vals,
                    init_kernel,
                    self.options.noise_variance.max(1e-3),
                    reserve,
                )
            })?
        };

        region.gp = Some(gp);
        region.obs_since_refit = 0;
        Ok(())
    }

    fn tr_box(&self, tr_idx: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let d = self.space.dim();
        let region = &self.regions[tr_idx];
        let center = &region.best_unit;
        let mut weights = vec![1.0_f64; d];
        let mut inv_rel_ls = vec![1.0_f64; d];

        if self.options.use_ard
            && let Some(ref gp) = region.gp
        {
            let k = gp.kernel();
            let mut log_sum = 0.0_f64;

            for (j, slot) in weights.iter_mut().enumerate().take(d) {
                let ls = kernel_length_scale_at(k, j).max(1e-4);
                *slot = ls;
                log_sum += ls.ln();
            }

            let geo_mean = (log_sum / (d as f64)).exp();

            for j in 0..d {
                let rel = weights[j] / geo_mean;
                inv_rel_ls[j] = (1.0 / rel.max(1e-3)).clamp(0.25, 10.0);
                weights[j] = rel.clamp(0.25, 2.0);
            }
        }

        let mut lo = vec![0.0_f64; d];
        let mut hi = vec![1.0_f64; d];

        for j in 0..d {
            let hw = 0.5 * (region.length * weights[j]).min(1.0);
            lo[j] = (center[j] - hw).clamp(0.0, 1.0);
            hi[j] = (center[j] + hw).clamp(0.0, 1.0);

            if hi[j] <= lo[j] + 1e-9 {
                lo[j] = (center[j] - 0.02).clamp(0.0, 1.0);
                hi[j] = (center[j] + 0.02).clamp(0.0, 1.0);
            }
        }

        (lo, hi, inv_rel_ls)
    }

    /// Generate Eriksson et al. (2019) high-D masked Sobol perturbations around `center`
    /// inside `[lo, hi]` with ARD-informed coordinate perturbation probability
    /// `p_j = clamp(min(1, 20 / d) * (geo_mean / l_j), 0.15, 1.0)` so active dimensions
    /// are perturbed on almost every candidate even in 100D+!
    fn generate_tr_candidates(
        &mut self,
        center: &[f64],
        lo: &[f64],
        hi: &[f64],
        inv_rel_ls: &[f64],
        n_cand: usize,
    ) -> Vec<f64> {
        let d = self.space.dim();
        let base_prob = (20.0 / (d as f64)).min(1.0);
        let seed = self.rng.next_u64();
        let mut sobol = if d <= 1024 {
            OwenSobol::new(d, seed).ok()
        } else {
            None
        };

        let mut out = vec![0.0_f64; n_cand * d];
        let mut raw = vec![0.0_f64; d];

        for c in 0..n_cand {
            if let Some(ref mut seq) = sobol {
                if seq.next_into(&mut raw).is_err() {
                    for slot in &mut raw {
                        *slot = self.rng.next_f64();
                    }
                }
            } else {
                for slot in &mut raw {
                    *slot = self.rng.next_f64();
                }
            }

            let row = &mut out[c * d..(c + 1) * d];
            row.copy_from_slice(center);

            let mut perturbed_any = false;

            for j in 0..d {
                let p_j = if base_prob >= 1.0 {
                    1.0
                } else {
                    (base_prob * inv_rel_ls[j]).clamp(0.1, 1.0)
                };

                if p_j >= 1.0 || self.rng.next_f64() < p_j {
                    row[j] = lo[j] + raw[j] * (hi[j] - lo[j]);
                    perturbed_any = true;
                }
            }

            if !perturbed_any {
                let axis = (self.rng.next_u64() as usize) % d;
                row[axis] = lo[axis] + raw[axis] * (hi[axis] - lo[axis]);
            }
        }

        out
    }

    fn is_duplicate(&self, u: &[f64], extra: &[Candidate]) -> bool {
        self.regions
            .iter()
            .flat_map(|r| r.obs.iter().map(|o| o.unit.as_slice()))
            .chain(self.pending.iter().map(|p| p.cand.unit_point.as_slice()))
            .chain(extra.iter().map(|c| c.unit_point.as_slice()))
            .any(|existing| l2_dist_sq(existing, u) < 1e-10)
    }
}

impl AskTellSolver for TurboMOptimizer {
    type Checkpoint = TurboMCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let d = self.space.dim();
        let m_regions = self.regions.len();
        let mut out = Vec::with_capacity(batch_size);

        // 1. Round-robin drain any initial DOE or restart queues across trust regions.
        let mut rr = 0_usize;

        while out.len() < batch_size {
            let mut found = false;

            for offset in 0..m_regions {
                let tr_idx = (rr + offset) % m_regions;

                if let Some(u) = self.regions[tr_idx].init_queue.first().cloned() {
                    self.regions[tr_idx].init_queue.remove(0);
                    let point = self.space.decode(&u)?;
                    let id = self.next_id;
                    self.next_id += 1;
                    let cand = Candidate {
                        id,
                        unit_point: u,
                        point,
                        fidelity: 0,
                    };
                    self.pending.push(PendingTrCandidate {
                        cand: cand.clone(),
                        tr_idx,
                    });
                    out.push(cand);
                    rr = (tr_idx + 1) % m_regions;
                    found = true;
                    break;
                }
            }

            if !found {
                break;
            }
        }

        if out.len() == batch_size {
            return Ok(out);
        }

        // Ensure every region with >= 2 observations has an up-to-date local GP.
        for tr_idx in 0..m_regions {
            if self.regions[tr_idx].gp.is_none() && self.regions[tr_idx].obs.len() >= 2 {
                self.fit_region_gp(tr_idx)?;
            }
        }

        let q_rem = batch_size - out.len();

        // 2. For each ready trust region, build a pending-conditioned local fantasy GP
        //    (incorporating ALL active in-flight `self.pending` trials!) and draw `q_rem`
        //    Pathwise RFF + Matheron Thompson samples over its high-D masked candidate set!
        let mut best_slot_val = vec![f64::INFINITY; q_rem];
        let mut best_slot_tr = vec![0_usize; q_rem];
        let mut best_slot_u: Vec<Option<Vec<f64>>> = vec![None; q_rem];

        let active_pending: Vec<Vec<f64>> = self
            .pending
            .iter()
            .map(|p| p.cand.unit_point.clone())
            .collect();

        for tr_idx in 0..m_regions {
            let Some(base_gp) = self.regions[tr_idx].gp.clone() else {
                continue;
            };

            let mut fantasy_gp = base_gp;
            fantasy_gp.reserve_capacity(fantasy_gp.len() + active_pending.len() + 4);
            let mut ws =
                SurrogateWorkspace::with_capacity(fantasy_gp.len() + active_pending.len() + 4, d);

            // Condition local TR GP on ALL active in-flight pending trials via Kriging Believer
            // so async workers never collide on identical proposals!
            for pu in &active_pending {
                if let Ok(pred) = fantasy_gp.predict_with_workspace(pu, &mut ws) {
                    let _ = fantasy_gp.append_observation(pu, pred.mean, &mut ws);
                }
            }

            let center = self.regions[tr_idx].best_unit.clone();
            let y_min = self.regions[tr_idx].y_min;
            let y_scale = self.regions[tr_idx].y_scale;
            let y_mean = self.regions[tr_idx].y_mean;
            let y_std = self.regions[tr_idx].y_std;
            let (lo, hi, inv_rel_ls) = self.tr_box(tr_idx);
            let n_cand = self.options.num_candidates;
            let cands = self.generate_tr_candidates(&center, &lo, &hi, &inv_rel_ls, n_cand);

            let rff_seed = self.rng.next_u64();
            let ts_seed = self.rng.next_u64();

            let sampler = PathwiseGpSampler::new(
                &fantasy_gp,
                PathwiseSampleOptions {
                    num_features: self.options.num_rff_features,
                    seed: rff_seed,
                },
            )?;

            let winners = sampler.minimize_over_candidates(&cands, n_cand, q_rem, ts_seed)?;

            for (slot, (cand_idx, std_val)) in winners.into_iter().enumerate() {
                // Invert monotone log1p + z-standardization back to raw objective scale
                // so all M trust regions compete fairly!
                let warped_val = (y_mean + y_std * std_val).clamp(-10.0, 20.0);
                let sampled_val = y_min + y_scale * warped_val.exp_m1();

                if sampled_val < best_slot_val[slot] {
                    best_slot_val[slot] = sampled_val;
                    best_slot_tr[slot] = tr_idx;
                    best_slot_u[slot] = Some(cands[cand_idx * d..(cand_idx + 1) * d].to_vec());
                }
            }
        }

        // 3. Emit the winning global-TS candidates across all M trust regions, deduplicating cleanly.
        for slot in 0..q_rem {
            let tr_idx = best_slot_tr[slot];
            let mut cand_u = if let Some(u) = best_slot_u[slot].take() {
                u
            } else {
                let mut u = vec![0.0_f64; d];

                for val in &mut u {
                    *val = self.rng.next_f64();
                }

                u
            };

            if self.is_duplicate(&cand_u, &out) {
                let (lo, hi, _) = self.tr_box(tr_idx);

                for j in 0..d {
                    let span = (hi[j] - lo[j]).max(0.05);
                    cand_u[j] =
                        (cand_u[j] + 0.05 * span * self.rng.next_normal()).clamp(lo[j], hi[j]);
                }
            }

            let point = self.space.decode(&cand_u)?;
            let id = self.next_id;
            self.next_id += 1;
            let cand = Candidate {
                id,
                unit_point: cand_u,
                point,
                fidelity: 0,
            };
            self.pending.push(PendingTrCandidate {
                cand: cand.clone(),
                tr_idx,
            });
            out.push(cand);
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        let dim = self.space.dim();
        let fail_tol = if self.options.failure_tolerance == 0 {
            (dim / 4).clamp(4, 16)
        } else {
            self.options.failure_tolerance
        };
        let mut dirty_regions = vec![false; self.regions.len()];

        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|p| p.cand.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let pend = self.pending.swap_remove(pos);
            self.evaluations += 1;

            if ev.status != TrialStatus::Ok || ev.objectives.is_empty() {
                continue;
            }

            let val = ev.objectives[0];

            if !val.is_finite() {
                continue;
            }

            let viol = ev.total_constraint_violation();
            let feas = ev.is_feasible();
            let tr_idx = pend.tr_idx;

            // Update global best incumbent.
            let replace_global = match &self.best {
                None => true,
                Some(cur) => {
                    if feas && !cur.feasible {
                        true
                    } else if !feas && cur.feasible {
                        false
                    } else if !feas {
                        viol < cur.constraint_violation
                    } else {
                        val < cur.scalar_value()
                    }
                }
            };

            if replace_global {
                self.best = Some(BestSolution {
                    point: pend.cand.point,
                    unit_point: pend.cand.unit_point.clone(),
                    objectives: vec![val],
                    constraint_violation: viol,
                    feasible: feas,
                    evaluations: self.evaluations,
                    iterations: self.iterations + 1,
                    total_cost: self.evaluations as f64,
                    termination: TerminationReason::BudgetExhausted,
                });
            }

            // Update owning trust region state (expand / shrink / restart).
            let region = &mut self.regions[tr_idx];
            let effective_val = if feas { val } else { 1e12 + 1e6 * viol };

            let improved = !region.best_val.is_finite()
                || effective_val < region.best_val - 1e-4 * region.best_val.abs().max(1.0);

            if improved {
                region.best_val = effective_val;
                region.best_unit = pend.cand.unit_point.clone();
                region.success_count += 1;
                region.failure_count = 0;
            } else {
                region.success_count = 0;
                region.failure_count += 1;
            }

            if region.success_count >= self.options.success_tolerance {
                region.length = (2.0 * region.length).min(self.options.max_length);
                region.success_count = 0;
            } else if region.failure_count >= fail_tol {
                region.length *= 0.5;
                region.failure_count = 0;
            }

            region.obs.push(TrObs {
                unit: pend.cand.unit_point.clone(),
                value: effective_val,
            });
            region.obs_since_refit += 1;

            // Trim oldest non-best observations if local archive exceeds max_local_obs.
            if region.obs.len() > self.options.max_local_obs {
                let mut worst_idx = 0_usize;
                let mut worst_val = f64::NEG_INFINITY;

                for (i, o) in region.obs.iter().enumerate() {
                    if o.value > worst_val {
                        worst_val = o.value;
                        worst_idx = i;
                    }
                }

                region.obs.swap_remove(worst_idx);
                region.gp = None;
            }

            if region.length < self.options.min_length {
                // Restart collapsed trust region with fresh global Sobol probes!
                region.length = self.options.initial_length;
                region.success_count = 0;
                region.failure_count = 0;
                region.best_val = f64::INFINITY;
                region.restarts += 1;
                region.obs.clear();
                region.gp = None;
                region.obs_since_refit = 0;

                let n_restart = if self.options.num_init_per_tr == 0 {
                    dim.clamp(4, 10)
                } else {
                    self.options.num_init_per_tr.max(2)
                };
                let seed_r = self
                    .options
                    .seed
                    .wrapping_add(100_003_u64.wrapping_mul((region.restarts as u64) + 1))
                    .wrapping_add(997 * (tr_idx as u64));

                if let Ok(pts) = sample_qmc_unit(dim, n_restart, seed_r) {
                    region.init_queue = pts;
                }
            } else if region.gp.is_some()
                && region.obs_since_refit < self.options.refit_interval.max(1)
            {
                let mut ws = SurrogateWorkspace::with_capacity(region.obs.len() + 4, dim);
                let warped_eff = ((effective_val - region.y_min).max(0.0) / region.y_scale).ln_1p();
                let std_eff = (warped_eff - region.y_mean) / region.y_std;

                if let Some(ref mut gp) = region.gp
                    && gp
                        .append_observation(&pend.cand.unit_point, std_eff, &mut ws)
                        .is_err()
                {
                    dirty_regions[tr_idx] = true;
                }
            } else if region.obs.len() >= 2 && region.init_queue.is_empty() {
                dirty_regions[tr_idx] = true;
            }
        }

        for (tr_idx, dirty) in dirty_regions.into_iter().enumerate() {
            if dirty {
                self.fit_region_gp(tr_idx)?;
            }
        }

        self.iterations += 1;
        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        self.best.clone()
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }

    fn iterations(&self) -> usize {
        self.iterations
    }

    fn is_finished(&self) -> bool {
        false
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        None
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        TurboMCheckpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            regions: self.regions.clone(),
            pending: self.pending.clone(),
            best: self.best.clone(),
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        let mut solver = Self {
            space: cp.space,
            options: cp.options,
            rng: cp.rng,
            next_id: cp.next_id,
            evaluations: cp.evaluations,
            iterations: cp.iterations,
            regions: cp.regions,
            pending: cp.pending,
            best: cp.best,
        };

        for tr_idx in 0..solver.regions.len() {
            if solver.regions[tr_idx].obs.len() >= 2 && solver.regions[tr_idx].init_queue.is_empty()
            {
                solver.fit_region_gp(tr_idx)?;
            }
        }

        Ok(solver)
    }
}
