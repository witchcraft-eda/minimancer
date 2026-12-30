//! Eriksson & Jankowiak (2021) Sparse Axis-Aligned Subspace Bayesian
//! Optimization (**`SAASBO`**) lifting the `dim <= 24` ARD cap to $d = 50\text{–}100+$!
//!
//! Places a hierarchical Half-Cauchy global-local sparsity prior over inverse
//! squared length scales $\rho_j = 1 / \ell_j^2$:
//!
//! $$\tau \sim \mathrm{HalfCauchy}(\alpha), \qquad
//!   \rho_j \mid \tau \sim \mathrm{HalfCauchy}(\tau) \quad (j = 1 \dots d),$$
//!
//! samples the exact $(d + 3)$-dimensional hyperparameter posterior directly via
//! `broomstick-stats`'s `#![no_std]` **`NUTS`** sampler (`nuts_sample`),
//! retains $L$ posterior GP models, and optimizes the marginalized, pending-aware
//! `LogEI` acquisition with exact analytical gradients!
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::GpKernel;
use broomstick_stats::OwenSobol;
use broomstick_stats::acquisition::{ObjectiveSense, log_expected_improvement};
use broomstick_stats::mcmc::{MassMatrixAdaptation, NutsConfig, nuts_sample};
use minimancer_core::{
    AskTellSolver, BestSolution, Bounds, Candidate, CounterRng, DesignSpace, Error, NoStop,
    Objective, Result, TerminationReason, TrialEvaluation, TrialStatus,
};
use minimancer_local::{LbfgsB, LbfgsBOptions, LbfgsBWorkspace};

use crate::bo::{l2_dist_sq, sample_qmc_unit};
use crate::cholesky_inc::IncrementalCholesky;
use crate::surrogate::{
    IncrementalGp, KernelFamily, SQRT_5, SurrogateWorkspace, eval_kernel_from_r2,
};

/// Configuration for [`SaasBoOptimizer`] (`SAASBO`, Eriksson & Jankowiak 2021).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SaasBoOptions {
    /// Number of initial Owen-Sobol points (`0` uses `max(12, min(2 * dim, 24))`).
    pub num_initial_points: usize,
    /// Global Half-Cauchy sparsity scale $\alpha > 0$ for $\tau \sim \mathrm{HalfCauchy}(\alpha)$
    /// (smaller = stronger shrinkage on irrelevant dimensions; default `0.1`).
    pub alpha_global: f64,
    /// Number of `NUTS` warmup adaptation steps per refit (default `64`).
    pub num_warmup: usize,
    /// Number of post-warmup `NUTS` draws per refit (default `64`).
    pub num_samples: usize,
    /// Number of thinned posterior GP models $L$ retained for marginalized acquisition (default `8`).
    pub num_posterior_models: usize,
    /// Maximum `NUTS` binary trajectory tree depth (default `5`).
    pub max_tree_depth: usize,
    /// Initial `L-BFGS-B` MAP warm-start iterations before launching `NUTS` (default `25`).
    pub map_warm_start_iters: usize,
    /// Refit the SAASBO NUTS posterior every `refit_interval` new observations (default `4`).
    pub refit_interval: usize,
    /// Number of QMC + active-subspace screening points per acquisition step (default `512`).
    pub num_screen_samples: usize,
    /// Number of `L-BFGS-B` local restarts optimizing marginalized `LogEI` (default `4`).
    pub num_restarts: usize,
    /// Deterministic PRNG seed (default `42`).
    pub seed: u64,
}

impl Default for SaasBoOptions {
    fn default() -> Self {
        Self {
            num_initial_points: 0,
            alpha_global: 0.1,
            num_warmup: 64,
            num_samples: 64,
            num_posterior_models: 8,
            max_tree_depth: 5,
            map_warm_start_iters: 25,
            refit_interval: 4,
            num_screen_samples: 512,
            num_restarts: 4,
            seed: 42,
        }
    }
}

impl SaasBoOptions {
    fn validate(&self) -> Result<()> {
        if !self.alpha_global.is_finite()
            || self.alpha_global <= 0.0
            || self.num_samples == 0
            || self.num_posterior_models == 0
            || self.max_tree_depth == 0
            || self.num_screen_samples == 0
            || self.num_restarts == 0
        {
            return Err(Error::InvalidParameter("invalid SaasBoOptions"));
        }

        Ok(())
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SaasObs {
    unit: Vec<f64>,
    value: f64,
}

/// Complete serializable checkpoint of [`SaasBoOptimizer`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SaasBoCheckpoint {
    space: DesignSpace,
    options: SaasBoOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<SaasObs>,
    pending: Vec<Candidate>,
    best: Option<BestSolution>,
    obs_since_refit: usize,
    median_inv_l2: Vec<f64>,
    last_z_map: Vec<f64>,
}

/// High-Dimensional Sparse Axis-Aligned Subspace Bayesian Optimizer (**`SAASBO`**)
/// powered by `NUTS` posterior sampling over Half-Cauchy global-local ARD priors,
/// implementing [`AskTellSolver`] with full async pending-trial conditioning!
#[derive(Clone, Debug)]
pub struct SaasBoOptimizer {
    space: DesignSpace,
    options: SaasBoOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<SaasObs>,
    pending: Vec<Candidate>,
    best: Option<BestSolution>,
    obs_since_refit: usize,
    /// Ensemble of $L$ posterior Matérn-5/2 ARD GP models drawn via NUTS.
    posterior_gps: Vec<IncrementalGp>,
    /// Posterior median inverse squared length scales $\hat{\rho}_j = 1 / \hat{\ell}_j^2$
    /// (large $\hat{\rho}_j$ identifies active dimensions automatically!).
    median_inv_l2: Vec<f64>,
    /// Last MAP / posterior-center unconstrained vector `z` for warm-starting subsequent refits.
    last_z_map: Vec<f64>,
    /// Standardized target mean & std used by `posterior_gps`.
    y_mean: f64,
    y_std: f64,
}

impl SaasBoOptimizer {
    /// Construct a new [`SaasBoOptimizer`] over `space` (supporting $d = 2\text{–}200+$!).
    ///
    /// # Errors
    ///
    /// Rejects invalid [`SaasBoOptions`] or QMC initialization errors.
    pub fn new(space: DesignSpace, options: SaasBoOptions) -> Result<Self> {
        options.validate()?;

        let dim = space.dim();
        let n_init = if options.num_initial_points == 0 {
            (2 * dim).clamp(10, 24)
        } else {
            options.num_initial_points.max(4)
        };
        let init_queue = sample_qmc_unit(dim, n_init, options.seed.wrapping_add(1))?;

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            init_queue,
            observations: Vec::new(),
            pending: Vec::new(),
            best: None,
            obs_since_refit: 0,
            posterior_gps: Vec::new(),
            median_inv_l2: vec![0.1_f64; dim],
            last_z_map: Vec::new(),
            y_mean: 0.0,
            y_std: 1.0,
        })
    }

    /// Borrow the posterior median inverse squared length scales $\hat{\rho}_j = 1/\hat{\ell}_j^2$.
    ///
    /// Active dimensions acquire significantly larger $\hat{\rho}_j$ than irrelevant dimensions!
    #[inline]
    #[must_use]
    pub fn median_inv_length_scales_sq(&self) -> &[f64] {
        &self.median_inv_l2
    }

    /// Number of currently fitted posterior GP models $L$.
    #[inline]
    #[must_use]
    pub fn num_posterior_models(&self) -> usize {
        self.posterior_gps.len()
    }

    fn fit_saas_posterior(&mut self) -> Result<()> {
        let n = self.observations.len();

        if n < 3 {
            return Ok(());
        }

        let d = self.space.dim();
        let mut flat_x = Vec::with_capacity(n * d);
        let mut raw_y = Vec::with_capacity(n);

        for obs in &self.observations {
            flat_x.extend_from_slice(&obs.unit);
            raw_y.push(obs.value);
        }

        let y_mean = raw_y.iter().sum::<f64>() / (n as f64);
        let y_var = raw_y.iter().map(|&y| (y - y_mean).powi(2)).sum::<f64>() / (n as f64);
        let y_std = y_var.sqrt().max(1e-6);
        let std_y: Vec<f64> = raw_y.iter().map(|&y| (y - y_mean) / y_std).collect();

        self.y_mean = y_mean;
        self.y_std = y_std;

        // Non-centered unconstrained parameter vector z of length d + 3 (eliminates Neal's funnel!):
        //   z[0]      = log(tau)          (global sparsity scale, tau ~ HalfCauchy(alpha))
        //   z[1..d+1] = log(tilde_rho_j)  (local scales, tilde_rho_j ~ HalfCauchy(1), rho_j = tau * tilde_rho_j)
        //   z[d+1]    = log(variance)     (signal variance)
        //   z[d+2]    = log(noise)        (observation noise variance)
        let p_dim = d + 3;
        let init_tau = (self.options.alpha_global * 0.25)
            .min(1.0 / (d as f64))
            .max(1e-4);
        let mut z_neutral = vec![0.0_f64; p_dim];
        z_neutral[0] = init_tau.ln();
        z_neutral[d + 1] = 0.0;
        z_neutral[d + 2] = (1e-2_f64).ln();

        // 1. Fast L-BFGS-B MAP warm-start on the non-centered SAAS log-posterior!
        //    Evaluate both a neutral sparse start (preventing early small-n dimension lock-out
        //    where an active axis is crushed to a flat-gradient local minimum) and a floor-lifted
        //    warm start from `last_z_map`, keeping whichever reaches higher log-posterior.
        let mut lo = vec![-10.0_f64; p_dim];
        let mut hi = vec![12.0_f64; p_dim];
        lo[0] = -10.0;
        hi[0] = 0.0;
        lo[d + 1] = -3.0;
        hi[d + 1] = 3.0;
        lo[d + 2] = -12.0;
        hi[d + 2] = -3.0; // Cap noise <= ~0.05 to prevent the white-noise LML collapse trap!
        let bounds = Bounds::new(lo, hi)?;

        let scratch_cell = RefCell::new(SaasLmlScratch::new(n));
        let map_obj = NegSaasLogPosterior {
            n,
            d,
            flat_x: &flat_x,
            std_y: &std_y,
            alpha_global: self.options.alpha_global,
            bounds: &bounds,
            scratch: &scratch_cell,
        };

        let mut z0 = z_neutral.clone();
        let mut best_map_val = f64::INFINITY;

        if self.options.map_warm_start_iters > 0 {
            let lbfgs = LbfgsB::new(LbfgsBOptions {
                memory: 8,
                max_iterations: self.options.map_warm_start_iters,
                grad_tol: 1e-3,
                ftol: 1e-7,
                ..LbfgsBOptions::default()
            });

            if let Ok(res) = lbfgs.solve(&map_obj, &z_neutral, &NoStop)
                && res.value.is_finite()
                && res.x.iter().all(|v| v.is_finite())
            {
                best_map_val = res.value;
                z0 = res.x;
            }

            if self.last_z_map.len() == p_dim {
                let mut z_warm = self.last_z_map.clone();

                for slot in &mut z_warm[1..=d] {
                    *slot = slot.max(-1.0);
                }

                if let Ok(res) = lbfgs.solve(&map_obj, &z_warm, &NoStop)
                    && res.value.is_finite()
                    && res.value < best_map_val
                    && res.x.iter().all(|v| v.is_finite())
                {
                    z0 = res.x;
                }
            }
        }

        self.last_z_map = z0.clone();

        // 2. Sample exact SAASBO hyperparameter posterior via `broomstick_stats::mcmc::nuts_sample`!
        let nuts_seed = self.rng.next_u64();
        let cfg = NutsConfig {
            num_samples: self.options.num_samples,
            num_warmup: self.options.num_warmup,
            initial_step_size: 0.05,
            max_tree_depth: self.options.max_tree_depth,
            target_accept: 0.8,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: nuts_seed,
        };

        let mut nuts_scratch = SaasLmlScratch::new(n);
        let alpha_g = self.options.alpha_global;
        let mut eval_lp = |z: &[f64], grad_out: &mut [f64]| -> f64 {
            eval_saas_log_posterior(
                n,
                d,
                &flat_x,
                &std_y,
                alpha_g,
                z,
                grad_out,
                &mut nuts_scratch,
            )
        };

        let draws: Vec<Vec<f64>> = match nuts_sample(&z0, &cfg, &mut eval_lp) {
            Ok(report) if report.samples.len() >= p_dim => report
                .samples
                .chunks_exact(p_dim)
                .map(|c| c.to_vec())
                .collect(),
            _ => vec![z0.clone()],
        };

        // Thin to `num_posterior_models` evenly spaced draws (always retaining at least MAP fallback).
        let target_l = self.options.num_posterior_models.min(draws.len()).max(1);
        let stride = (draws.len() / target_l).max(1);
        let mut selected: Vec<&[f64]> = Vec::with_capacity(target_l);

        for idx in (0..draws.len()).step_by(stride).take(target_l) {
            selected.push(&draws[idx]);
        }

        if selected.is_empty() {
            selected.push(&z0);
        }

        // Update posterior median inverse squared length scales rho_j = tau * tilde_rho_j!
        let mut rho_col = Vec::with_capacity(selected.len());

        for j in 0..d {
            rho_col.clear();

            for z in &selected {
                let log_rho = (z[0] + z[1 + j]).clamp(-14.0, 8.0);
                rho_col.push(log_rho.exp());
            }

            rho_col.sort_by(f64::total_cmp);
            self.median_inv_l2[j] = rho_col[rho_col.len() / 2];
        }

        // 3. Build `L` exact Matérn-5/2 ARD `IncrementalGp` models on standardized targets!
        let pts: Vec<&[f64]> = self
            .observations
            .iter()
            .map(|o| o.unit.as_slice())
            .collect();
        let reserve = n + 32;
        self.posterior_gps.clear();

        for z in &selected {
            let ls: Vec<f64> = (0..d)
                .map(|j| {
                    let log_rho = (z[0] + z[1 + j]).clamp(-14.0, 8.0);
                    (-0.5 * log_rho).exp().clamp(0.01, 500.0)
                })
                .collect();
            let var = z[d + 1].clamp(-6.0, 6.0).exp().clamp(1e-4, 1e3);
            let noise = z[d + 2].clamp(-13.0, -2.5).exp().clamp(1e-6, 0.08);
            let kernel = GpKernel::ArdMatern52 {
                length_scales: ls,
                variance: var,
            };

            if let Ok(gp) = IncrementalGp::fit(&pts, &std_y, kernel, noise, reserve) {
                self.posterior_gps.push(gp);
            }
        }

        if self.posterior_gps.is_empty() {
            let ls: Vec<f64> = (0..d)
                .map(|j| {
                    let log_rho = (z0[0] + z0[1 + j]).clamp(-14.0, 8.0);
                    (-0.5 * log_rho).exp().clamp(0.01, 500.0)
                })
                .collect();
            let gp = IncrementalGp::fit(
                &pts,
                &std_y,
                GpKernel::ArdMatern52 {
                    length_scales: ls,
                    variance: 1.0,
                },
                1e-4,
                reserve,
            )?;
            self.posterior_gps.push(gp);
        }

        self.obs_since_refit = 0;
        Ok(())
    }

    fn select_marginalized_candidate(
        &mut self,
        fantasy_gps: &[IncrementalGp],
        avoid: &[Candidate],
    ) -> Result<Vec<f64>> {
        let d = self.space.dim();
        let n_models = fantasy_gps.len();
        let best_std_y = self
            .best
            .as_ref()
            .map_or(0.0, |b| (b.scalar_value() - self.y_mean) / self.y_std);

        // Identify active dimensions (top-weighted by posterior median rho_j) for focused local perturbations!
        let mut dim_order: Vec<usize> = (0..d).collect();
        dim_order.sort_by(|&a, &b| self.median_inv_l2[b].total_cmp(&self.median_inv_l2[a]));
        let n_active = d.min(12);

        let n_screen = self.options.num_screen_samples.max(64);
        let seed = self.rng.next_u64();
        let mut sobol = if d <= 1024 {
            OwenSobol::new(d, seed).ok()
        } else {
            None
        };

        let max_obs = fantasy_gps
            .iter()
            .map(IncrementalGp::len)
            .max()
            .unwrap_or(16);
        let mut ws = SurrogateWorkspace::with_capacity(max_obs + 4, d);
        let mut scored: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_screen + 128);
        let mut pt = vec![0.0_f64; d];

        let eval_avg_log_ei = |u: &[f64], ws: &mut SurrogateWorkspace| -> f64 {
            let mut sum = 0.0_f64;

            for gp in fantasy_gps {
                if let Ok(pred) = gp.predict_with_workspace(u, ws)
                    && let Ok(v) = log_expected_improvement(
                        pred.mean,
                        pred.std_dev.max(1e-9),
                        best_std_y,
                        0.0,
                        ObjectiveSense::Minimize,
                    )
                {
                    sum += v.value;
                }
            }

            sum / (n_models as f64)
        };

        // 1. Half global Owen-Sobol + half active-subspace perturbations around best incumbent!
        let n_global = n_screen / 2;
        let incumbent_u = self.best.as_ref().map(|b| b.unit_point.clone());

        for idx in 0..n_screen {
            if let Some(ref mut seq) = sobol {
                if seq.next_into(&mut pt).is_err() {
                    for slot in &mut pt {
                        *slot = self.rng.next_f64();
                    }
                }
            } else {
                for slot in &mut pt {
                    *slot = self.rng.next_f64();
                }
            }

            if idx >= n_global
                && let Some(ref best_u) = incumbent_u
            {
                // Perturb predominantly along the highest-relevance active dimensions!
                let mut cand = best_u.clone();
                let radius = if idx % 2 == 0 { 0.35 } else { 1.0 };

                for &axis in dim_order.iter().take(n_active) {
                    if radius >= 1.0 {
                        cand[axis] = pt[axis];
                    } else {
                        cand[axis] =
                            (best_u[axis] + radius * (2.0 * pt[axis] - 1.0)).clamp(0.0, 1.0);
                    }
                }

                let score = eval_avg_log_ei(&cand, &mut ws);

                if score.is_finite() {
                    scored.push((cand, score));
                }
            } else {
                let score = eval_avg_log_ei(&pt, &mut ws);

                if score.is_finite() {
                    scored.push((pt.clone(), score));
                }
            }
        }

        if scored.is_empty() {
            return Ok(vec![0.5; d]);
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        // 2. Refine top restarts via exact analytical-gradient `L-BFGS-B` on marginalized LogEI!
        let bounds = Bounds::new(vec![0.0; d], vec![1.0; d])?;
        let lbfgs = LbfgsB::new(LbfgsBOptions {
            memory: 8,
            max_iterations: 25,
            grad_tol: 1e-6,
            ..LbfgsBOptions::default()
        });
        let mut lbfgs_ws = LbfgsBWorkspace::new(d, 8)?;
        let ws_cell = RefCell::new(SurrogateWorkspace::with_capacity(max_obs + 4, d));
        let neg_acq = NegMarginalizedLogEi {
            dim: d,
            gps: fantasy_gps,
            best_f: best_std_y,
            bounds: &bounds,
            ws: &ws_cell,
        };

        let mut best_u = scored[0].0.clone();
        let mut best_score = scored[0].1;

        for (start, _) in scored.iter().take(self.options.num_restarts) {
            if let Ok(summary) =
                lbfgs.solve_in_place(&neg_acq, start, Some(&bounds), &NoStop, &mut lbfgs_ws)
            {
                let sc = -summary.value;

                if sc.is_finite() && sc > best_score {
                    best_score = sc;
                    best_u = lbfgs_ws.current_x().to_vec();
                }
            }
        }

        let is_dup = |u: &[f64]| -> bool {
            self.observations
                .iter()
                .map(|o| o.unit.as_slice())
                .chain(self.pending.iter().map(|c| c.unit_point.as_slice()))
                .chain(avoid.iter().map(|c| c.unit_point.as_slice()))
                .any(|existing| l2_dist_sq(existing, u) < 1e-10)
        };

        if is_dup(&best_u) {
            for &axis in dim_order.iter().take(n_active) {
                best_u[axis] = (best_u[axis] + 0.05 * self.rng.next_normal()).clamp(0.0, 1.0);
            }
        }

        Ok(best_u)
    }
}

impl AskTellSolver for SaasBoOptimizer {
    type Checkpoint = SaasBoCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let d = self.space.dim();
        let mut out = Vec::with_capacity(batch_size);

        while out.len() < batch_size && !self.init_queue.is_empty() {
            let u = self.init_queue.remove(0);
            let point = self.space.decode(&u)?;
            let id = self.next_id;
            self.next_id += 1;
            let cand = Candidate {
                id,
                unit_point: u,
                point,
                fidelity: 0,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        if out.len() == batch_size {
            return Ok(out);
        }

        if self.posterior_gps.is_empty() && self.observations.len() >= 3 {
            self.fit_saas_posterior()?;
        }

        if self.posterior_gps.is_empty() {
            while out.len() < batch_size {
                let mut u = vec![0.0_f64; d];

                for slot in &mut u {
                    *slot = self.rng.next_f64();
                }

                let point = self.space.decode(&u)?;
                let id = self.next_id;
                self.next_id += 1;
                let cand = Candidate {
                    id,
                    unit_point: u,
                    point,
                    fidelity: 0,
                };
                self.pending.push(cand.clone());
                out.push(cand);
            }

            return Ok(out);
        }

        // Condition ALL L posterior GP models on ALL currently active `self.pending` trials!
        let mut fantasy_gps = self.posterior_gps.clone();
        let extra_cap = self.observations.len() + self.pending.len() + batch_size + 8;
        let mut ws = SurrogateWorkspace::with_capacity(extra_cap, d);

        for gp in &mut fantasy_gps {
            gp.reserve_capacity(extra_cap);

            for pend in &self.pending {
                if let Ok(pred) = gp.predict_with_workspace(&pend.unit_point, &mut ws) {
                    let _ = gp.append_observation(&pend.unit_point, pred.mean, &mut ws);
                }
            }
        }

        while out.len() < batch_size {
            let cand_u = self.select_marginalized_candidate(&fantasy_gps, &out)?;
            let point = self.space.decode(&cand_u)?;

            if out.len() + 1 < batch_size {
                for gp in &mut fantasy_gps {
                    if let Ok(pred) = gp.predict_with_workspace(&cand_u, &mut ws) {
                        let _ = gp.append_observation(&cand_u, pred.mean, &mut ws);
                    }
                }
            }

            let id = self.next_id;
            self.next_id += 1;
            let cand = Candidate {
                id,
                unit_point: cand_u,
                point,
                fidelity: 0,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        let mut need_refit = false;

        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|c| c.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let cand = self.pending.swap_remove(pos);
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

            let replace = match &self.best {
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

            if replace {
                self.best = Some(BestSolution {
                    point: cand.point,
                    unit_point: cand.unit_point.clone(),
                    objectives: vec![val],
                    constraint_violation: viol,
                    feasible: feas,
                    evaluations: self.evaluations,
                    iterations: self.iterations + 1,
                    total_cost: self.evaluations as f64,
                    termination: TerminationReason::BudgetExhausted,
                });
            }

            let eff_val = if feas { val } else { 1e12 + 1e6 * viol };
            self.observations.push(SaasObs {
                unit: cand.unit_point.clone(),
                value: eff_val,
            });
            self.obs_since_refit += 1;

            if !self.posterior_gps.is_empty()
                && self.obs_since_refit < self.options.refit_interval.max(1)
            {
                let std_val = (eff_val - self.y_mean) / self.y_std;
                let mut ws = SurrogateWorkspace::with_capacity(
                    self.observations.len() + 4,
                    self.space.dim(),
                );
                let mut all_ok = true;

                for gp in &mut self.posterior_gps {
                    if gp
                        .append_observation(&cand.unit_point, std_val, &mut ws)
                        .is_err()
                    {
                        all_ok = false;
                        break;
                    }
                }

                if !all_ok {
                    need_refit = true;
                }
            } else {
                need_refit = true;
            }
        }

        if need_refit && self.observations.len() >= 3 && self.init_queue.is_empty() {
            self.fit_saas_posterior()?;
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
        SaasBoCheckpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            init_queue: self.init_queue.clone(),
            observations: self.observations.clone(),
            pending: self.pending.clone(),
            best: self.best.clone(),
            obs_since_refit: self.obs_since_refit,
            median_inv_l2: self.median_inv_l2.clone(),
            last_z_map: self.last_z_map.clone(),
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
            init_queue: cp.init_queue,
            observations: cp.observations,
            pending: cp.pending,
            best: cp.best,
            obs_since_refit: cp.obs_since_refit,
            posterior_gps: Vec::new(),
            median_inv_l2: cp.median_inv_l2,
            last_z_map: cp.last_z_map,
            y_mean: 0.0,
            y_std: 1.0,
        };

        if solver.observations.len() >= 3 && solver.init_queue.is_empty() {
            solver.fit_saas_posterior()?;
        }

        Ok(solver)
    }
}

pub(crate) struct SaasLmlScratch {
    gram: Vec<f64>,
    r2_mat: Vec<f64>,
    chol: IncrementalCholesky,
    tmp: Vec<f64>,
    alpha: Vec<f64>,
    l_inv_t: Vec<f64>,
    k_inv: Vec<f64>,
    rho: Vec<f64>,
}

impl SaasLmlScratch {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            gram: vec![0.0_f64; n * n],
            r2_mat: vec![0.0_f64; n * n],
            chol: IncrementalCholesky::with_capacity(n),
            tmp: vec![0.0_f64; n],
            alpha: vec![0.0_f64; n],
            l_inv_t: vec![0.0_f64; n * n],
            k_inv: vec![0.0_f64; n * n],
            rho: Vec::new(),
        }
    }
}

/// Fit a single sparse MAP-regularized ARD Matérn-5/2 GP using the SAAS
/// Half-Cauchy global-local sparsity prior via fast `L-BFGS-B` MAP optimization
/// (prevents high-D ARD overfitting on $d = 20\text{–}200+$ when $N \ll d$!).
pub(crate) fn fit_sparse_map_ard_gp(
    points: &[&[f64]],
    std_y: &[f64],
    alpha_global: f64,
    max_iters: usize,
    reserve: usize,
) -> Result<IncrementalGp> {
    let n = points.len();
    let d = points[0].len();
    let mut flat_x = Vec::with_capacity(n * d);

    for p in points {
        flat_x.extend_from_slice(p);
    }

    let p_dim = d + 3;
    let mut z0 = vec![0.0_f64; p_dim];
    let init_tau = (alpha_global * 0.25).min(1.0 / (d as f64)).max(1e-4);
    z0[0] = init_tau.ln();

    for j in 0..d {
        z0[1 + j] = 0.0;
    }

    z0[d + 1] = 0.0;
    z0[d + 2] = (1e-2_f64).ln();

    let mut lo = vec![-10.0_f64; p_dim];
    let mut hi = vec![12.0_f64; p_dim];
    lo[0] = -10.0;
    hi[0] = 0.0;
    lo[d + 1] = -3.0;
    hi[d + 1] = 3.0;
    lo[d + 2] = -12.0;
    hi[d + 2] = -3.0;
    let bounds = Bounds::new(lo, hi)?;

    let scratch_cell = RefCell::new(SaasLmlScratch::new(n));
    let map_obj = NegSaasLogPosterior {
        n,
        d,
        flat_x: &flat_x,
        std_y,
        alpha_global,
        bounds: &bounds,
        scratch: &scratch_cell,
    };

    let lbfgs = LbfgsB::new(LbfgsBOptions {
        memory: 8,
        max_iterations: max_iters.max(8),
        grad_tol: 1e-3,
        ftol: 1e-7,
        ..LbfgsBOptions::default()
    });

    let z_best = match lbfgs.solve(&map_obj, &z0, &NoStop) {
        Ok(res) if res.x.iter().all(|v| v.is_finite()) => res.x,
        _ => z0,
    };

    let ls: Vec<f64> = (0..d)
        .map(|j| {
            let log_rho = (z_best[0] + z_best[1 + j]).clamp(-12.0, 8.0);
            (-0.5 * log_rho).exp().clamp(0.02, 200.0)
        })
        .collect();
    let var = z_best[d + 1].clamp(-4.0, 4.0).exp().clamp(1e-3, 1e2);
    let noise = z_best[d + 2].clamp(-12.0, -3.0).exp().clamp(1e-5, 0.05);

    IncrementalGp::fit(
        points,
        std_y,
        GpKernel::ArdMatern52 {
            length_scales: ls,
            variance: var,
        },
        noise,
        reserve,
    )
}

/// Evaluate exact non-centered SAASBO log-posterior $\log p(\mathbf{z} \mid \mathbf{y})$
/// and its analytical gradient w.r.t. $\mathbf{z} = (\log \tau, \log \tilde{\rho}_1, \dots, \log \tilde{\rho}_d, \log \sigma_f^2, \log \sigma_n^2)$
/// where $\rho_j = \tau \cdot \tilde{\rho}_j = 1 / \ell_j^2$!
#[allow(clippy::too_many_arguments)]
fn eval_saas_log_posterior(
    n: usize,
    d: usize,
    flat_x: &[f64],
    std_y: &[f64],
    alpha_global: f64,
    z: &[f64],
    grad_out: &mut [f64],
    sc: &mut SaasLmlScratch,
) -> f64 {
    grad_out.fill(0.0);

    if !z.iter().all(|v| v.is_finite()) {
        return f64::NEG_INFINITY;
    }

    // Soft containment for extreme NUTS excursions to avoid overflow or white-noise collapse.
    if z[0] < -16.0
        || z[0] > 4.0
        || z[d + 1] < -8.0
        || z[d + 1] > 8.0
        || z[d + 2] < -16.0
        || z[d + 2] > -2.0
    {
        return f64::NEG_INFINITY;
    }

    let log_tau = z[0];
    let tau = log_tau.exp();
    let var = z[d + 1].exp();
    let noise = z[d + 2].exp();

    if sc.rho.len() != d {
        sc.rho.resize(d, 0.0);
    }

    for j in 0..d {
        let log_rho = log_tau + z[1 + j];

        if log_rho < -25.0 || log_rho > 12.0 {
            return f64::NEG_INFINITY;
        }

        sc.rho[j] = log_rho.exp();
    }

    // 1. Non-centered hierarchical Half-Cauchy global-local sparsity log-prior (100% factorized!):
    //    tau ~ HalfCauchy(alpha_global / d) so total dummy distance sum_j rho_j stays O(alpha_global) in high D!
    //    tilde_rho_j ~ HalfCauchy(1) independently!
    let mut log_prior = 0.0_f64;
    let eff_alpha = (alpha_global / ((d as f64).max(1.0))).max(1e-4);
    let r_tau = tau / eff_alpha;
    let r_tau2 = r_tau * r_tau;
    log_prior += log_tau - eff_alpha.ln() - r_tau2.ln_1p();
    grad_out[0] += 1.0 - (2.0 * r_tau2) / (1.0 + r_tau2);

    for j in 0..d {
        let zj = z[1 + j];
        let tr = zj.exp();
        let tr2 = tr * tr;
        log_prior += zj - tr2.ln_1p();
        grad_out[1 + j] += 1.0 - (2.0 * tr2) / (1.0 + tr2);
    }

    // LogNormal(0, 1) on log(var) and LogNormal(-8, 1.5) on log(noise).
    let lv = z[d + 1];
    log_prior -= 0.5 * lv * lv;
    grad_out[d + 1] -= lv;

    let ln_mu = -8.0_f64;
    let ln_var = 2.25_f64;
    let ln_diff = z[d + 2] - ln_mu;
    log_prior -= 0.5 * ln_diff * ln_diff / ln_var;
    grad_out[d + 2] -= ln_diff / ln_var;

    // 2. Assemble Matérn-5/2 Gram matrix K + noise * I in O(N^2 d).
    for i in 0..n {
        let pi = &flat_x[i * d..(i + 1) * d];
        sc.r2_mat[i * n + i] = 0.0;
        sc.gram[i * n + i] = var + noise + 1e-8;

        for j in 0..i {
            let pj = &flat_x[j * d..(j + 1) * d];
            let mut r2 = 0.0_f64;

            for axis in 0..d {
                let diff = pi[axis] - pj[axis];
                r2 += diff * diff * sc.rho[axis];
            }

            let k = eval_kernel_from_r2(KernelFamily::Matern52, var, r2);
            sc.r2_mat[i * n + j] = r2;
            sc.r2_mat[j * n + i] = r2;
            sc.gram[i * n + j] = k;
            sc.gram[j * n + i] = k;
        }
    }

    if sc.chol.factor_dense_in_place(n, &sc.gram).is_err() {
        return f64::NEG_INFINITY;
    }

    if sc
        .chol
        .solve_spd(std_y, &mut sc.tmp, &mut sc.alpha)
        .is_err()
    {
        return f64::NEG_INFINITY;
    }

    let mut y_dot_alpha = 0.0_f64;

    for i in 0..n {
        y_dot_alpha += std_y[i] * sc.alpha[i];
    }

    let lml = -0.5 * (y_dot_alpha + sc.chol.log_det() + (n as f64) * core::f64::consts::TAU.ln());

    if !lml.is_finite() {
        return f64::NEG_INFINITY;
    }

    // 3. Exact analytical LML gradient via W = alpha alpha^T - K^{-1} in O(N^3 + N^2 d)!
    //    Chain rule for log(rho_axis) = log(tau) + log(tilde_rho_axis):
    //      d(LML)/d(log tilde_rho_axis) = d(LML)/d(log rho_axis)
    //      d(LML)/d(log tau)            = sum_axis d(LML)/d(log rho_axis)
    sc.chol.compute_inverse_into(&mut sc.l_inv_t, &mut sc.k_inv);

    let mut g_var = 0.0_f64;
    let mut g_noise = 0.0_f64;
    let mut g_tau_lml = 0.0_f64;

    for i in 0..n {
        let ai = sc.alpha[i];
        let w_ii = ai * ai - sc.k_inv[i * n + i];
        g_var += 0.5 * w_ii * var;
        g_noise += 0.5 * w_ii * noise;

        let pi = &flat_x[i * d..(i + 1) * d];

        for j in 0..i {
            let w_ij = ai * sc.alpha[j] - sc.k_inv[i * n + j];
            let k_ij = sc.gram[i * n + j];
            g_var += w_ij * k_ij;

            let r2 = sc.r2_mat[i * n + j];
            let s = SQRT_5 * r2.sqrt();
            let dk_dr2 = -(5.0 / 6.0) * var * (1.0 + s) * (-s).exp();
            let coeff = w_ij * dk_dr2;
            let pj = &flat_x[j * d..(j + 1) * d];

            for axis in 0..d {
                let diff = pi[axis] - pj[axis];
                let d_lml_axis = coeff * diff * diff * sc.rho[axis];
                grad_out[1 + axis] += d_lml_axis;
                g_tau_lml += d_lml_axis;
            }
        }
    }

    grad_out[0] += g_tau_lml;
    grad_out[d + 1] += g_var;
    grad_out[d + 2] += g_noise;

    lml + log_prior
}

struct NegSaasLogPosterior<'a> {
    n: usize,
    d: usize,
    flat_x: &'a [f64],
    std_y: &'a [f64],
    alpha_global: f64,
    bounds: &'a Bounds,
    scratch: &'a RefCell<SaasLmlScratch>,
}

impl Objective for NegSaasLogPosterior<'_> {
    fn dim(&self) -> usize {
        self.d + 3
    }

    fn eval(&self, z: &[f64]) -> Result<f64> {
        let mut grad = vec![0.0_f64; self.d + 3];
        self.eval_with_grad(z, &mut grad)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, z: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let mut sc = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow"))?;
        let lp = eval_saas_log_posterior(
            self.n,
            self.d,
            self.flat_x,
            self.std_y,
            self.alpha_global,
            z,
            grad_out,
            &mut sc,
        );

        if !lp.is_finite() {
            return Err(Error::NonFinite);
        }

        for slot in grad_out.iter_mut() {
            *slot = -*slot;
        }

        Ok(-lp)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
    }
}

struct NegMarginalizedLogEi<'a> {
    dim: usize,
    gps: &'a [IncrementalGp],
    best_f: f64,
    bounds: &'a Bounds,
    ws: &'a RefCell<SurrogateWorkspace>,
}

impl Objective for NegMarginalizedLogEi<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut ws = self
            .ws
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow"))?;
        let mut sum = 0.0_f64;

        for gp in self.gps {
            let p = gp.predict_with_workspace(x, &mut ws)?;
            let v = log_expected_improvement(
                p.mean,
                p.std_dev.max(1e-9),
                self.best_f,
                0.0,
                ObjectiveSense::Minimize,
            )
            .map_err(|_| Error::NonFinite)?;
            sum += v.value;
        }

        Ok(-sum / (self.gps.len() as f64))
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let d = self.dim;
        grad_out[..d].fill(0.0);
        let mut ws = self
            .ws
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow"))?;
        let mut sum = 0.0_f64;
        let inv_l = 1.0 / (self.gps.len() as f64);

        for gp in self.gps {
            let p = gp.predict_with_gradient_with_workspace(x, &mut ws)?;
            let v = log_expected_improvement(
                p.mean,
                p.std_dev.max(1e-9),
                self.best_f,
                0.0,
                ObjectiveSense::Minimize,
            )
            .map_err(|_| Error::NonFinite)?;
            sum += v.value;

            let mg = ws.mean_grad(d);
            let sg = ws.std_dev_grad(d);

            for axis in 0..d {
                grad_out[axis] -= inv_l * (v.d_mean * mg[axis] + v.d_std * sg[axis]);
            }
        }

        Ok(-sum * inv_l)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
    }
}
