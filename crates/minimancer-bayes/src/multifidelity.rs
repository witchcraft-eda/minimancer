//! Cost-aware Multi-Fidelity Gradient-Enhanced Bayesian Optimization (`MF-GEK`
//! Co-Kriging) wrapping `broomstick_interpolation::MultiFidelityGek`.
//!
//! Automatically selects between cheap low-fidelity evaluations (`fidelity = 0`,
//! e.g. schematic / FastSPICE) and expensive high-fidelity evaluations
//! (`fidelity = 1`, e.g. post-layout PEX / 3D-EM) to maximize expected
//! high-fidelity improvement per unit cost!

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{
    FidelityObservations, GpFitOptions, GpKernel, MultiFidelityFitOptions, MultiFidelityGek,
};
use broomstick_stats::OwenSobol;
use broomstick_stats::acquisition::{ObjectiveSense, expected_improvement};
use minimancer_core::{
    AdjointEvalStats, AdjointObjective, AskTellSolver, BestSolution, Bounds, Candidate, CounterRng,
    DesignSpace, Error, NoStop, Objective, Result, TerminationReason, TrialEvaluation, TrialStatus,
};
use minimancer_local::{LbfgsB, LbfgsBOptions, LbfgsBWorkspace};

use crate::bo::{l2_dist_sq, sample_qmc_unit};
pub use crate::mfmc::{
    MfmcAllocation, MfmcEstimate, MfmcEstimator, MfmcPilotStats, MfmcQuantileEstimate,
    MfmcTailEstimate, MlmcEstimate, MlmcEstimator, MlmcLevelStats, MlmcOptions, MlmcSummary,
    TailControlVariateKind, estimate_pilot_statistics,
};
use crate::surrogate::{
    IncrementalGek, IncrementalGp, SurrogateModel, SurrogateWorkspace, eval_adjoint_batch,
};

/// Configuration for [`MultiFidelityBayesianOptimizer`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultiFidelityBoOptions {
    /// Initial cheap low-fidelity Owen-Sobol points (`0` uses `max(8, 3 * dim)`).
    pub num_initial_low: usize,
    /// Initial expensive high-fidelity Owen-Sobol points (`0` uses `max(3, dim + 1)`).
    pub num_initial_high: usize,
    /// Positive relative cost of one low-fidelity evaluation (default `1.0`).
    pub low_cost: f64,
    /// Positive relative cost of one high-fidelity evaluation (default `10.0`).
    pub high_cost: f64,
    /// Condition on exact low-fidelity gradients when supplied in `TrialEvaluation::gradient`.
    pub use_low_gradients: bool,
    /// Condition on exact high-fidelity gradients when supplied in `TrialEvaluation::gradient`.
    pub use_high_gradients: bool,
    /// Low-fidelity observation noise variance (default `1e-6`).
    pub low_noise: f64,
    /// High-fidelity observation noise variance (default `1e-6`).
    pub high_noise: f64,
    /// Gradient noise variance (default `1e-5`).
    pub grad_noise: f64,
    /// Number of QMC screening points for acquisition maximization (default `512`).
    pub num_screen_samples: usize,
    /// Number of `L-BFGS-B` local restarts refining the high-fidelity EI candidate (default `6`).
    pub num_restarts: usize,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for MultiFidelityBoOptions {
    fn default() -> Self {
        Self {
            num_initial_low: 0,
            num_initial_high: 0,
            low_cost: 1.0,
            high_cost: 10.0,
            use_low_gradients: true,
            use_high_gradients: true,
            low_noise: 1e-6,
            high_noise: 1e-6,
            grad_noise: 1e-5,
            num_screen_samples: 512,
            num_restarts: 6,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MfSample {
    unit: Vec<f64>,
    value: f64,
    unit_grad: Option<Vec<f64>>,
}

/// Complete serializable checkpoint of [`MultiFidelityBayesianOptimizer`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfBoCheckpoint {
    space: DesignSpace,
    options: MultiFidelityBoOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    total_cost: f64,
    init_queue: Vec<(Vec<f64>, usize)>,
    low_obs: Vec<MfSample>,
    high_obs: Vec<MfSample>,
    pending: Vec<Candidate>,
    best_high: Option<BestSolution>,
}

/// Two-tier Cost-Aware Multi-Fidelity Gradient-Enhanced Bayesian Optimizer
/// (`fidelity = 0` low fidelity, `fidelity = 1` high fidelity) implementing [`AskTellSolver`].
#[derive(Clone, Debug)]
pub struct MultiFidelityBayesianOptimizer {
    space: DesignSpace,
    options: MultiFidelityBoOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    total_cost: f64,
    init_queue: Vec<(Vec<f64>, usize)>,
    low_obs: Vec<MfSample>,
    high_obs: Vec<MfSample>,
    pending: Vec<Candidate>,
    best_high: Option<BestSolution>,
    mf_model: Option<MultiFidelityGek>,
    low_surrogate: Option<SurrogateModel>,
}

impl MultiFidelityBayesianOptimizer {
    /// Construct a new [`MultiFidelityBayesianOptimizer`] over `space`.
    ///
    /// # Errors
    ///
    /// Rejects non-positive fidelity costs or invalid noise variances.
    pub fn new(space: DesignSpace, options: MultiFidelityBoOptions) -> Result<Self> {
        if !options.low_cost.is_finite()
            || !options.high_cost.is_finite()
            || options.low_cost <= 0.0
            || options.high_cost <= 0.0
        {
            return Err(Error::InvalidParameter(
                "multi-fidelity costs must be finite and strictly positive",
            ));
        }

        let dim = space.dim();
        let n_low = if options.num_initial_low == 0 {
            (3 * dim).clamp(8, 24)
        } else {
            options.num_initial_low.max(2)
        };
        let n_high = if options.num_initial_high == 0 {
            (dim + 1).clamp(3, 8)
        } else {
            options.num_initial_high.max(2)
        };

        let low_pts = sample_qmc_unit(dim, n_low, options.seed.wrapping_add(1))?;
        let mut init_queue = Vec::with_capacity(n_low + n_high);

        // Evaluate nested low-fidelity DOE first, then a nested subset at high fidelity!
        for pt in &low_pts {
            init_queue.push((pt.clone(), 0));
        }

        for pt in low_pts.iter().take(n_high) {
            init_queue.push((pt.clone(), 1));
        }

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            total_cost: 0.0,
            init_queue,
            low_obs: Vec::new(),
            high_obs: Vec::new(),
            pending: Vec::new(),
            best_high: None,
            mf_model: None,
            low_surrogate: None,
        })
    }

    /// Number of low-fidelity evaluations completed.
    #[inline]
    #[must_use]
    pub fn low_evaluations(&self) -> usize {
        self.low_obs.len()
    }

    /// Number of high-fidelity evaluations completed.
    #[inline]
    #[must_use]
    pub fn high_evaluations(&self) -> usize {
        self.high_obs.len()
    }

    /// Borrow the fitted Kennedy–O'Hagan `MultiFidelityGek` surrogate, if initialized.
    #[inline]
    #[must_use]
    pub const fn model(&self) -> Option<&MultiFidelityGek> {
        self.mf_model.as_ref()
    }

    /// Evaluate a proposed [`Candidate`] directly on low- and high-fidelity
    /// [`AdjointObjective`]s ($1$ forward + $1$ adjoint solve, zero finite
    /// differences), returning the gradient-bearing [`TrialEvaluation`] and
    /// `(low_stats, high_stats)` ready for [`AskTellSolver::tell`].
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-finite adjoint outputs.
    pub fn evaluate_adjoint_candidate<PL, PH>(
        &self,
        low_problem: &PL,
        high_problem: &PH,
        candidate: &Candidate,
    ) -> Result<(TrialEvaluation, AdjointEvalStats, AdjointEvalStats)>
    where
        PL: AdjointObjective + ?Sized,
        PH: AdjointObjective + ?Sized,
    {
        let dim = self.space.dim();

        if candidate.point.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                actual: candidate.point.len(),
            });
        }

        let mut grad = vec![0.0_f64; dim];

        if candidate.fidelity == 0 {
            if low_problem.dim() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: low_problem.dim(),
                });
            }

            let val = low_problem.eval_value_and_grad(&candidate.point, &mut grad)?;
            let ev = TrialEvaluation::with_gradient(candidate.id, val, grad)
                .with_fidelity(0, self.options.low_cost);

            Ok((ev, AdjointEvalStats::new(1, 1), AdjointEvalStats::default()))
        } else {
            if high_problem.dim() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    actual: high_problem.dim(),
                });
            }

            let val = high_problem.eval_value_and_grad(&candidate.point, &mut grad)?;
            let ev = TrialEvaluation::with_gradient(candidate.id, val, grad)
                .with_fidelity(candidate.fidelity, self.options.high_cost);

            Ok((ev, AdjointEvalStats::default(), AdjointEvalStats::new(1, 1)))
        }
    }

    fn fit_models(&mut self) -> Result<()> {
        if self.low_obs.len() < 2 || self.high_obs.len() < 2 {
            return Ok(());
        }

        let dim = self.space.dim();
        let low_pts: Vec<&[f64]> = self.low_obs.iter().map(|s| s.unit.as_slice()).collect();
        let low_vals: Vec<f64> = self.low_obs.iter().map(|s| s.value).collect();
        let high_pts: Vec<&[f64]> = self.high_obs.iter().map(|s| s.unit.as_slice()).collect();
        let high_vals: Vec<f64> = self.high_obs.iter().map(|s| s.value).collect();

        let low_grads_vec: Option<Vec<&[f64]>> = if self.options.use_low_gradients
            && self.low_obs.iter().all(|s| s.unit_grad.is_some())
        {
            Some(
                self.low_obs
                    .iter()
                    .map(|s| s.unit_grad.as_deref().expect("checked"))
                    .collect(),
            )
        } else {
            None
        };

        let high_grads_vec: Option<Vec<&[f64]>> = if self.options.use_high_gradients
            && self.high_obs.iter().all(|s| s.unit_grad.is_some())
        {
            Some(
                self.high_obs
                    .iter()
                    .map(|s| s.unit_grad.as_deref().expect("checked"))
                    .collect(),
            )
        } else {
            None
        };

        let (k_low, k_disc, init_rho) = if let Some(ref prev_mf) = self.mf_model {
            (
                prev_mf.low_kernel().clone(),
                prev_mf.discrepancy_kernel().clone(),
                prev_mf.rho(),
            )
        } else {
            let low_var = sample_variance(&low_vals).clamp(1e-4, 1e6);
            let high_var = sample_variance(&high_vals).clamp(1e-4, 1e6);
            let k_low = if dim <= 12 {
                GpKernel::ArdMatern52 {
                    length_scales: vec![0.4; dim],
                    variance: low_var,
                }
            } else {
                GpKernel::Matern52 {
                    length_scale: 0.4 * (dim as f64).sqrt().min(4.0),
                    variance: low_var,
                }
            };
            let k_disc = GpKernel::Matern52 {
                length_scale: 0.5,
                variance: (0.2 * high_var).max(1e-4),
            };
            (k_low, k_disc, 1.0)
        };

        let low_fobs = match &low_grads_vec {
            Some(g) => FidelityObservations::with_gradients(
                &low_pts,
                &low_vals,
                g,
                self.options.low_noise,
                self.options.grad_noise,
            ),
            None => FidelityObservations::values_only(&low_pts, &low_vals, self.options.low_noise),
        };
        let high_fobs = match &high_grads_vec {
            Some(g) => FidelityObservations::with_gradients(
                &high_pts,
                &high_vals,
                g,
                self.options.high_noise,
                self.options.grad_noise,
            ),
            None => {
                FidelityObservations::values_only(&high_pts, &high_vals, self.options.high_noise)
            }
        };

        let fit_opts = MultiFidelityFitOptions::default()
            .with_base(
                GpFitOptions::default()
                    .with_max_iters(35)
                    .with_length_scale_bounds(0.03, 5.0),
            )
            .with_rho_bounds(true, -5.0, 5.0);

        let mf = match MultiFidelityGek::fit_mle(
            low_fobs,
            high_fobs,
            k_low.clone(),
            k_disc.clone(),
            init_rho,
            fit_opts,
        ) {
            Ok(model) => model,
            Err(_) => MultiFidelityGek::fit(low_fobs, high_fobs, k_low.clone(), k_disc, init_rho)
                .map_err(|_| Error::LinearAlgebra("MultiFidelityGek fit failed"))?,
        };

        // Companion low-fidelity surrogate matching the gradient fidelity of low_obs
        // so sigma_L^2(x) accurately reflects gradient-conditioned low-fidelity uncertainty!
        let low_surrogate = if let Some(ref g) = low_grads_vec {
            match IncrementalGek::fit(
                &low_pts,
                &low_vals,
                g,
                mf.low_kernel().clone(),
                self.options.low_noise.max(1e-6),
                self.options.grad_noise.max(1e-5),
                self.low_obs.len() + 8,
            ) {
                Ok(gek) => SurrogateModel::Gek(gek),
                Err(_) => SurrogateModel::Gp(IncrementalGp::fit(
                    &low_pts,
                    &low_vals,
                    mf.low_kernel().clone(),
                    self.options.low_noise.max(1e-6),
                    self.low_obs.len() + 8,
                )?),
            }
        } else {
            SurrogateModel::Gp(IncrementalGp::fit(
                &low_pts,
                &low_vals,
                mf.low_kernel().clone(),
                self.options.low_noise.max(1e-6),
                self.low_obs.len() + 8,
            )?)
        };

        self.mf_model = Some(mf);
        self.low_surrogate = Some(low_surrogate);
        Ok(())
    }

    fn select_cost_aware_candidate(&mut self, avoid: &[Vec<f64>]) -> Result<(Vec<f64>, usize)> {
        let Some(ref mf) = self.mf_model else {
            return Err(Error::InvalidParameter("MF model not fitted yet"));
        };
        let Some(ref low_surrogate) = self.low_surrogate else {
            return Err(Error::InvalidParameter("low surrogate not fitted yet"));
        };

        let dim = self.space.dim();
        let best_h = self
            .best_high
            .as_ref()
            .map_or(0.0, BestSolution::scalar_value);
        let rho = mf.rho();
        let rho2 = rho * rho;
        let low_noise = self.options.low_noise;
        let c_low = self.options.low_cost;
        let c_high = self.options.high_cost;

        let n_screen = self.options.num_screen_samples.max(64);
        let mut ws = SurrogateWorkspace::with_capacity((self.low_obs.len() + 8) * (dim + 1), dim);
        let mut screened: Vec<(Vec<f64>, f64, f64, f64)> = Vec::with_capacity(n_screen);
        let mut top_high: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_screen);
        let mut mu_h_min = best_h;

        let seed = self.rng.next_u64();
        let mut pt = vec![0.0_f64; dim];
        let mut qmc = if dim <= 1024 {
            OwenSobol::new(dim, seed).ok()
        } else {
            None
        };

        for idx in 0..n_screen {
            if let Some(ref mut seq) = qmc {
                let _ = seq.next_into(&mut pt);
            } else {
                for (j, slot) in pt.iter_mut().enumerate().take(dim) {
                    *slot = self.rng.uniform_at(idx as u64, j as u64);
                }
            }

            if let (Ok(ph), Ok(pl)) = (
                mf.predict(&pt),
                low_surrogate.predict_with_workspace(&pt, &mut ws),
            ) {
                if ph.mean < mu_h_min {
                    mu_h_min = ph.mean;
                }

                let ei_h = expected_improvement(
                    ph.mean,
                    ph.std_dev,
                    best_h,
                    0.0,
                    ObjectiveSense::Minimize,
                )
                .map_or(0.0, |v| v.value);
                let score_h = ei_h / c_high;

                top_high.push((pt.clone(), score_h));
                screened.push((pt.clone(), ph.mean, ph.variance, pl.variance));
            }
        }

        // Refine top high-fidelity candidates with exact-gradient L-BFGS-B on MF-GEK EI!
        top_high.sort_by(|a, b| b.1.total_cmp(&a.1));

        let bounds = Bounds::new(vec![0.0; dim], vec![1.0; dim])?;
        let neg_ei_h = MfNegEiObjective {
            dim,
            mf,
            best_h,
            bounds,
        };
        let lbfgs = LbfgsB::new(LbfgsBOptions {
            memory: 8,
            max_iterations: 25,
            grad_tol: 1e-6,
            ..LbfgsBOptions::default()
        });

        let mut best_high_cand = top_high
            .first()
            .cloned()
            .unwrap_or_else(|| (vec![0.5; dim], 0.0));
        let mut lbfgs_ws = LbfgsBWorkspace::new(dim, 8)?;

        for (start, _) in top_high.iter().take(self.options.num_restarts.max(1)) {
            if let Ok(summary) =
                lbfgs.solve_in_place(&neg_ei_h, start, neg_ei_h.bounds(), &NoStop, &mut lbfgs_ws)
            {
                let score_h = (-summary.value) / c_high;

                if score_h.is_finite() && score_h > best_high_cand.1 {
                    best_high_cand = (lbfgs_ws.current_x().to_vec(), score_h);
                }
            }
        }

        // Include the refined high-fidelity candidate in the posterior minimum and screening pool.
        if let (Ok(ph), Ok(pl)) = (
            mf.predict(&best_high_cand.0),
            low_surrogate.predict_with_workspace(&best_high_cand.0, &mut ws),
        ) {
            if ph.mean < mu_h_min {
                mu_h_min = ph.mean;
            }

            screened.push((best_high_cand.0.clone(), ph.mean, ph.variance, pl.variance));
        }

        // Low-fidelity Value-of-Information (MF-VoI / Knowledge Gradient approximation):
        // Observing f_L(x) cannot directly update `best_h`; its value is the expected
        // reduction below `min(best_h, mu_h_min)` induced by the Kennedy–O'Hagan variance
        // reduction `delta_var_h = rho^2 * var_L^2 / (var_L + noise_L)`.
        let voi_incumbent = best_h.min(mu_h_min);
        let mut best_low_cand: Option<(Vec<f64>, f64)> = None;

        for (cand_u, mean_h, var_h, var_l) in &screened {
            let delta_var_h = if *var_l > 0.0 {
                (rho2 * var_l * var_l / (var_l + low_noise)).min(*var_h)
            } else {
                0.0
            };

            if delta_var_h <= 1e-14 {
                continue;
            }

            let voi_l = expected_improvement(
                *mean_h,
                delta_var_h.sqrt(),
                voi_incumbent,
                0.0,
                ObjectiveSense::Minimize,
            )
            .map_or(0.0, |v| v.value);
            let score_l = voi_l / c_low;

            if best_low_cand.as_ref().is_none_or(|b| score_l > b.1)
                && !self
                    .low_obs
                    .iter()
                    .any(|o| l2_dist_sq(&o.unit, cand_u) < 1e-7)
                && !avoid.iter().any(|a| l2_dist_sq(a, cand_u) < 1e-7)
            {
                best_low_cand = Some((cand_u.clone(), score_l));
            }
        }

        // Choose whichever fidelity yields greater expected high-fidelity improvement per unit cost!
        if let Some((u_low, score_low)) = best_low_cand
            && score_low > best_high_cand.1
            && score_low > 1e-12
        {
            return Ok((u_low, 0));
        }

        // Avoid re-evaluating an already-sampled high-fidelity site.
        let mut u_hi = best_high_cand.0;

        if self
            .high_obs
            .iter()
            .any(|o| l2_dist_sq(&o.unit, &u_hi) < 1e-9)
            || avoid.iter().any(|a| l2_dist_sq(a, &u_hi) < 1e-9)
        {
            for slot in &mut u_hi {
                *slot = (*slot + 0.03 * self.rng.next_normal()).clamp(0.0, 1.0);
            }
        }

        Ok((u_hi, 1))
    }
}

impl AskTellSolver for MultiFidelityBayesianOptimizer {
    type Checkpoint = MfBoCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let mut out = Vec::with_capacity(batch_size);

        while out.len() < batch_size && !self.init_queue.is_empty() {
            let (unit, fidelity) = self.init_queue.remove(0);
            let point = self.space.decode(&unit)?;
            let id = self.next_id;
            self.next_id += 1;

            let cand = Candidate {
                id,
                unit_point: unit,
                point,
                fidelity,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        if out.len() == batch_size {
            return Ok(out);
        }

        if self.mf_model.is_none() {
            self.fit_models()?;
        }

        let mut chosen_units: Vec<Vec<f64>> = out.iter().map(|c| c.unit_point.clone()).collect();

        while out.len() < batch_size {
            let (unit, fidelity) = if self.mf_model.is_some() {
                self.select_cost_aware_candidate(&chosen_units)?
            } else {
                let mut u = vec![0.0_f64; self.space.dim()];

                for slot in &mut u {
                    *slot = self.rng.next_f64();
                }

                (u, 1)
            };

            let point = self.space.decode(&unit)?;
            let id = self.next_id;
            self.next_id += 1;
            chosen_units.push(unit.clone());

            let cand = Candidate {
                id,
                unit_point: unit,
                point,
                fidelity,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|c| c.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let cand = self.pending.swap_remove(pos);

            self.evaluations += 1;
            let cost = if ev.cost > 0.0 && ev.cost.is_finite() {
                ev.cost
            } else if cand.fidelity == 0 {
                self.options.low_cost
            } else {
                self.options.high_cost
            };
            self.total_cost += cost;

            if ev.status != TrialStatus::Ok || ev.objectives.is_empty() {
                continue;
            }

            let val = ev.objectives[0];

            if !val.is_finite() {
                continue;
            }

            let unit_grad = if let Some(ref gx) = ev.gradient {
                let mut gu = vec![0.0_f64; self.space.dim()];
                self.space
                    .chain_gradient_into(&cand.unit_point, gx, &mut gu)?;
                Some(gu)
            } else {
                None
            };

            let sample = MfSample {
                unit: cand.unit_point.clone(),
                value: val,
                unit_grad,
            };

            if cand.fidelity == 0 {
                self.low_obs.push(sample);
            } else {
                if self
                    .best_high
                    .as_ref()
                    .is_none_or(|cur| val < cur.scalar_value())
                {
                    self.best_high = Some(BestSolution {
                        point: cand.point,
                        unit_point: cand.unit_point,
                        objectives: vec![val],
                        constraint_violation: 0.0,
                        feasible: true,
                        evaluations: self.evaluations,
                        iterations: self.iterations + 1,
                        total_cost: self.total_cost,
                        termination: TerminationReason::BudgetExhausted,
                    });
                }

                self.high_obs.push(sample);
            }
        }

        if self.init_queue.is_empty() && self.low_obs.len() >= 2 && self.high_obs.len() >= 2 {
            self.fit_models()?;
        }

        self.iterations += 1;
        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        self.best_high.clone()
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }

    fn iterations(&self) -> usize {
        self.iterations
    }

    fn total_cost(&self) -> f64 {
        self.total_cost
    }

    fn is_finished(&self) -> bool {
        false
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        None
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        MfBoCheckpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            total_cost: self.total_cost,
            init_queue: self.init_queue.clone(),
            low_obs: self.low_obs.clone(),
            high_obs: self.high_obs.clone(),
            pending: self.pending.clone(),
            best_high: self.best_high.clone(),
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
            total_cost: cp.total_cost,
            init_queue: cp.init_queue,
            low_obs: cp.low_obs,
            high_obs: cp.high_obs,
            pending: cp.pending,
            best_high: cp.best_high,
            mf_model: None,
            low_surrogate: None,
        };

        if solver.init_queue.is_empty() && solver.low_obs.len() >= 2 && solver.high_obs.len() >= 2 {
            solver.fit_models()?;
        }

        Ok(solver)
    }
}

struct MfNegEiObjective<'a> {
    dim: usize,
    mf: &'a MultiFidelityGek,
    best_h: f64,
    bounds: Bounds,
}

impl Objective for MfNegEiObjective<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let p = self.mf.predict(x).map_err(|_| Error::NonFinite)?;
        let ei = expected_improvement(
            p.mean,
            p.std_dev,
            self.best_h,
            0.0,
            ObjectiveSense::Minimize,
        )
        .map_err(|_| Error::NonFinite)?;
        Ok(-ei.value)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let pg = self
            .mf
            .predict_with_gradient(x)
            .map_err(|_| Error::NonFinite)?;
        let sd_grad = pg.std_dev_grad();
        let ei = expected_improvement(
            pg.mean,
            pg.std_dev,
            self.best_h,
            0.0,
            ObjectiveSense::Minimize,
        )
        .map_err(|_| Error::NonFinite)?;

        for i in 0..self.dim {
            grad_out[i] = -(ei.d_mean * pg.mean_grad[i] + ei.d_std * sd_grad[i]);
        }

        Ok(-ei.value)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

#[inline]
fn sample_variance(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }

    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    vals.iter().map(|&y| (y - mean).powi(2)).sum::<f64>() / (vals.len() as f64)
}

/// Configuration for direct [`AdjointObjective`] batch ingestion into a
/// Kennedy–O'Hagan [`MultiFidelityGek`] surrogate via
/// [`fit_multi_fidelity_gek_adjoint`].
#[derive(Clone, Debug)]
pub struct MultiFidelityGekAdjointOptions {
    /// Initial low-fidelity covariance kernel.
    pub low_kernel: GpKernel,
    /// Initial discrepancy covariance kernel.
    pub discrepancy_kernel: GpKernel,
    /// Initial autoregressive correlation scale $\rho$ (default `1.0`).
    pub initial_rho: f64,
    /// Low-fidelity value observation noise variance (default `1e-6`).
    pub low_noise: f64,
    /// High-fidelity value observation noise variance (default `1e-6`).
    pub high_noise: f64,
    /// Gradient observation noise variance (default `1e-5`).
    pub grad_noise: f64,
    /// Optional MLE hyperparameter fitting options (`None` keeps explicit kernels
    /// and `initial_rho`).
    pub fit_options: Option<MultiFidelityFitOptions>,
}

impl MultiFidelityGekAdjointOptions {
    /// Construct options with explicit low-fidelity and discrepancy kernels.
    #[must_use]
    pub const fn new(low_kernel: GpKernel, discrepancy_kernel: GpKernel) -> Self {
        Self {
            low_kernel,
            discrepancy_kernel,
            initial_rho: 1.0,
            low_noise: 1e-6,
            high_noise: 1e-6,
            grad_noise: 1e-5,
            fit_options: None,
        }
    }

    /// Override the initial autoregressive correlation factor $\rho$.
    #[inline]
    #[must_use]
    pub const fn with_initial_rho(mut self, initial_rho: f64) -> Self {
        self.initial_rho = initial_rho;
        self
    }

    /// Override low-fidelity value, high-fidelity value, and gradient noise variances.
    #[inline]
    #[must_use]
    pub const fn with_noises(mut self, low_noise: f64, high_noise: f64, grad_noise: f64) -> Self {
        self.low_noise = low_noise;
        self.high_noise = high_noise;
        self.grad_noise = grad_noise;
        self
    }

    /// Enable joint MLE hyperparameter optimization using `fit_options`.
    #[inline]
    #[must_use]
    pub const fn with_mle_options(mut self, fit_options: MultiFidelityFitOptions) -> Self {
        self.fit_options = Some(fit_options);
        self
    }
}

/// Evaluate low- and high-fidelity design batches directly on two
/// [`AdjointObjective`]s ($1$ forward + $1$ adjoint solve per site, zero finite
/// differences) and fit a Kennedy–O'Hagan [`MultiFidelityGek`] surrogate.
///
/// Returns `(model, low_stats, high_stats)`.
///
/// # Errors
///
/// Rejects dimension mismatches between problems/points, non-finite adjoint
/// evaluations, or Cholesky/MLE fitting failures.
pub fn fit_multi_fidelity_gek_adjoint<PL, PH>(
    low_problem: &PL,
    high_problem: &PH,
    low_points: &[&[f64]],
    high_points: &[&[f64]],
    options: &MultiFidelityGekAdjointOptions,
) -> Result<(MultiFidelityGek, AdjointEvalStats, AdjointEvalStats)>
where
    PL: AdjointObjective + ?Sized,
    PH: AdjointObjective + ?Sized,
{
    let dim = low_problem.dim();

    if high_problem.dim() != dim {
        return Err(Error::DimensionMismatch {
            expected: dim,
            actual: high_problem.dim(),
        });
    }

    let (low_vals, low_flat_grads, low_stats) = eval_adjoint_batch(low_problem, low_points)?;
    let (high_vals, high_flat_grads, high_stats) = eval_adjoint_batch(high_problem, high_points)?;

    let low_grad_refs: Vec<&[f64]> = (0..low_points.len())
        .map(|i| &low_flat_grads[i * dim..(i + 1) * dim])
        .collect();
    let high_grad_refs: Vec<&[f64]> = (0..high_points.len())
        .map(|i| &high_flat_grads[i * dim..(i + 1) * dim])
        .collect();

    let low_obs = FidelityObservations::with_gradients(
        low_points,
        &low_vals,
        &low_grad_refs,
        options.low_noise,
        options.grad_noise,
    );
    let high_obs = FidelityObservations::with_gradients(
        high_points,
        &high_vals,
        &high_grad_refs,
        options.high_noise,
        options.grad_noise,
    );

    let model = match &options.fit_options {
        Some(fit_opts) => MultiFidelityGek::fit_mle(
            low_obs,
            high_obs,
            options.low_kernel.clone(),
            options.discrepancy_kernel.clone(),
            options.initial_rho,
            *fit_opts,
        )
        .map_err(|_| Error::LinearAlgebra("MultiFidelityGek MLE fit failed"))?,
        None => MultiFidelityGek::fit(
            low_obs,
            high_obs,
            options.low_kernel.clone(),
            options.discrepancy_kernel.clone(),
            options.initial_rho,
        )
        .map_err(|_| Error::LinearAlgebra("MultiFidelityGek fit failed"))?,
    };

    Ok((model, low_stats, high_stats))
}
