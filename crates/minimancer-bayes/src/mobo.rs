//! Multi-Objective Bayesian Optimization (`qNEHVI` & exact 2D/3D `EHVI`)
//! with analytical `L-BFGS-B` acquisition refinement and Kriging Believer
//! parallel batching over $O(N^2)$ incremental Cholesky updates.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::OwenSobol;
use broomstick_stats::acquisition::{
    ObjectiveSense, ehvi_2d, ehvi_3d, hypervolume_2d, hypervolume_3d, qnehvi,
};
use minimancer_core::{
    AskTellSolver, BestSolution, Bounds, Candidate, CounterRng, DesignSpace, Error, NoStop,
    Objective, Result, TerminationReason, TrialEvaluation, TrialStatus,
};
use minimancer_local::{LbfgsB, LbfgsBOptions};

use crate::bo::{l2_dist_sq, sample_qmc_unit};
use crate::surrogate::{IncrementalGp, SurrogateWorkspace};

/// Configuration for [`MultiObjectiveBayesianOptimizer`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MoboOptions {
    /// Reference point for dominated hypervolume computation (`len == 2` or `3`, all minimized).
    pub reference_point: Vec<f64>,
    /// Number of initial Owen-Sobol points (`0` uses `max(6, 2 * dim + 2)`).
    pub num_initial_points: usize,
    /// Number of QMC screening points evaluated per acquisition step (default `512`).
    pub num_screen_samples: usize,
    /// Number of `L-BFGS-B` local restarts per batch candidate (default `6`).
    pub num_restarts: usize,
    /// Number of QMC reparameterization samples used by `qnehvi` scoring (default `64`).
    pub qnehvi_mc_samples: usize,
    /// Observation noise variance per objective GP (default `1e-6`).
    pub noise_variance: f64,
    /// Refit objective GP hyperparameters via MLE every `refit_interval` observations (default `4`).
    pub refit_interval: usize,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl MoboOptions {
    /// Construct default options for a 2D or 3D hypervolume `reference_point`.
    #[must_use]
    pub fn new(reference_point: Vec<f64>) -> Self {
        Self {
            reference_point,
            num_initial_points: 0,
            num_screen_samples: 512,
            num_restarts: 6,
            qnehvi_mc_samples: 64,
            noise_variance: 1e-6,
            refit_interval: 4,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MoboObs {
    unit: Vec<f64>,
    point: Vec<f64>,
    objectives: Vec<f64>,
    feasible: bool,
}

/// Complete serializable checkpoint of [`MultiObjectiveBayesianOptimizer`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MoboCheckpoint {
    space: DesignSpace,
    options: MoboOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<MoboObs>,
    pending: Vec<Candidate>,
    obs_since_refit: usize,
}

/// Multi-Objective Bayesian Optimizer using independent ARD GP surrogates per
/// objective with exact analytical `EHVI` (`L-BFGS-B`) and batched `qNEHVI`
/// (Kriging Believer + Owen-Sobol QMC reparameterization).
#[derive(Clone, Debug)]
pub struct MultiObjectiveBayesianOptimizer {
    space: DesignSpace,
    options: MoboOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<MoboObs>,
    pending: Vec<Candidate>,
    surrogates: Vec<IncrementalGp>,
    obs_since_refit: usize,
}

impl MultiObjectiveBayesianOptimizer {
    /// Construct a new [`MultiObjectiveBayesianOptimizer`] for 2D or 3D Pareto fronts.
    ///
    /// # Errors
    ///
    /// Rejects `reference_point.len() ∉ {2, 3}` or non-finite reference coordinates.
    pub fn new(space: DesignSpace, options: MoboOptions) -> Result<Self> {
        let m = options.reference_point.len();

        if m != 2 && m != 3 {
            return Err(Error::InvalidParameter(
                "MOBO currently supports 2 or 3 objectives (reference_point.len() in {2, 3})",
            ));
        }

        if !options.reference_point.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let dim = space.dim();
        let n_init = if options.num_initial_points == 0 {
            (2 * dim + 2).clamp(6, 20)
        } else {
            options.num_initial_points.max(3)
        };
        let seed = options.seed;
        let init_queue = sample_qmc_unit(dim, n_init, seed.wrapping_add(1))?;

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            init_queue,
            observations: Vec::new(),
            pending: Vec::new(),
            surrogates: Vec::new(),
            obs_since_refit: 0,
        })
    }

    /// Extract all non-dominated feasible objective vectors observed so far.
    #[must_use]
    pub fn pareto_objectives(&self) -> Vec<Vec<f64>> {
        let feasible: Vec<&Vec<f64>> = self
            .observations
            .iter()
            .filter(|o| o.feasible)
            .map(|o| &o.objectives)
            .collect();

        let n = feasible.len();
        let mut front = Vec::new();

        'outer: for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }

                let mut all_le = true;
                let mut any_lt = false;

                for (&fj, &fi) in feasible[j].iter().zip(feasible[i].iter()) {
                    if fj > fi {
                        all_le = false;
                        break;
                    }

                    if fj < fi {
                        any_lt = true;
                    }
                }

                if all_le && any_lt {
                    continue 'outer;
                }
            }

            front.push(feasible[i].clone());
        }

        front.sort_by(|a, b| a[0].total_cmp(&b[0]));
        front
    }

    /// Compute the exact current dominated hypervolume above `options.reference_point`.
    ///
    /// # Errors
    ///
    /// Propagates hypervolume evaluation errors.
    pub fn hypervolume(&self) -> Result<f64> {
        let front = self.pareto_objectives();

        if self.options.reference_point.len() == 2 {
            let pts: Vec<[f64; 2]> = front.iter().map(|p| [p[0], p[1]]).collect();
            hypervolume_2d(
                &pts,
                [
                    self.options.reference_point[0],
                    self.options.reference_point[1],
                ],
                [ObjectiveSense::Minimize; 2],
            )
            .map_err(|_| Error::NonFinite)
        } else {
            let pts: Vec<[f64; 3]> = front.iter().map(|p| [p[0], p[1], p[2]]).collect();
            hypervolume_3d(
                &pts,
                [
                    self.options.reference_point[0],
                    self.options.reference_point[1],
                    self.options.reference_point[2],
                ],
                [ObjectiveSense::Minimize; 3],
            )
            .map_err(|_| Error::NonFinite)
        }
    }

    fn fit_surrogates(&mut self) -> Result<()> {
        let n = self.observations.len();

        if n < 2 {
            return Ok(());
        }

        let dim = self.space.dim();
        let m = self.options.reference_point.len();
        let pts: Vec<&[f64]> = self
            .observations
            .iter()
            .map(|o| o.unit.as_slice())
            .collect();
        let fit_opts = GpFitOptions::default()
            .with_max_iters(35)
            .with_length_scale_bounds(0.03, 5.0);
        let reserve = n + 32;

        self.surrogates.clear();

        for k in 0..m {
            let vals: Vec<f64> = self.observations.iter().map(|o| o.objectives[k]).collect();
            let mean = vals.iter().sum::<f64>() / (n as f64);
            let var = (vals.iter().map(|&y| (y - mean).powi(2)).sum::<f64>() / (n as f64))
                .clamp(1e-4, 1e6);
            let init_k = if dim <= 12 {
                GpKernel::ArdMatern52 {
                    length_scales: vec![0.4; dim],
                    variance: var,
                }
            } else {
                GpKernel::Matern52 {
                    length_scale: 0.5,
                    variance: var,
                }
            };

            let gp = IncrementalGp::fit_mle(
                &pts,
                &vals,
                init_k,
                self.options.noise_variance.max(1e-6),
                fit_opts,
                reserve,
            )?;
            self.surrogates.push(gp);
        }

        self.obs_since_refit = 0;
        Ok(())
    }

    fn select_ehvi_candidate(
        &mut self,
        surrogates: &[IncrementalGp],
        front: &[Vec<f64>],
        pending_means: &[Vec<f64>],
        pending_stds: &[Vec<f64>],
        avoid: &[Vec<f64>],
    ) -> Result<Vec<f64>> {
        let dim = self.space.dim();
        let m = self.options.reference_point.len();
        let n_screen = self.options.num_screen_samples.max(64);
        let mut ws = SurrogateWorkspace::with_capacity(self.observations.len() + 16, dim);
        let mut scored: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_screen);
        let seed = self.rng.next_u64();
        let mut pt = vec![0.0_f64; dim];
        let mut qmc = if dim <= 1024 {
            OwenSobol::new(dim, seed).ok()
        } else {
            None
        };

        let front_2d: Vec<[f64; 2]> = if m == 2 {
            front.iter().map(|p| [p[0], p[1]]).collect()
        } else {
            Vec::new()
        };
        let front_3d: Vec<[f64; 3]> = if m == 3 {
            front.iter().map(|p| [p[0], p[1], p[2]]).collect()
        } else {
            Vec::new()
        };

        for idx in 0..n_screen {
            if let Some(ref mut seq) = qmc {
                let _ = seq.next_into(&mut pt);
            } else {
                for (j, slot) in pt.iter_mut().enumerate().take(dim) {
                    *slot = self.rng.uniform_at(idx as u64, j as u64);
                }
            }

            let mut means = [0.0_f64; 3];
            let mut stds = [0.0_f64; 3];
            let mut ok = true;

            for k in 0..m {
                if let Ok(p) = surrogates[k].predict_with_workspace(&pt, &mut ws) {
                    means[k] = p.mean;
                    stds[k] = p.std_dev;
                } else {
                    ok = false;
                    break;
                }
            }

            if !ok {
                continue;
            }

            let score = if m == 2 {
                ehvi_2d(
                    [means[0], means[1]],
                    [stds[0], stds[1]],
                    &front_2d,
                    [
                        self.options.reference_point[0],
                        self.options.reference_point[1],
                    ],
                    [ObjectiveSense::Minimize; 2],
                )
                .map_or(0.0, |v| v.value)
            } else {
                ehvi_3d(
                    means,
                    stds,
                    &front_3d,
                    [
                        self.options.reference_point[0],
                        self.options.reference_point[1],
                        self.options.reference_point[2],
                    ],
                    [ObjectiveSense::Minimize; 3],
                )
                .map_or(0.0, |v| v.value)
            };

            scored.push((pt.clone(), score));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let bounds = Bounds::new(vec![0.0; dim], vec![1.0; dim])?;
        let lbfgs = LbfgsB::new(LbfgsBOptions {
            memory: 8,
            max_iterations: 25,
            grad_tol: 1e-6,
            ..LbfgsBOptions::default()
        });

        let neg_ehvi = NegEhviObjective {
            dim,
            surrogates,
            front_2d: &front_2d,
            front_3d: &front_3d,
            reference: &self.options.reference_point,
            bounds,
        };

        let mut refined: Vec<(Vec<f64>, f64)> = Vec::new();

        for (start, base_score) in scored.iter().take(self.options.num_restarts.max(1)) {
            if let Ok(res) = lbfgs.solve(&neg_ehvi, start, &NoStop) {
                let s = -res.value;

                if s.is_finite() && s >= *base_score {
                    refined.push((res.x, s));
                } else {
                    refined.push((start.clone(), *base_score));
                }
            } else {
                refined.push((start.clone(), *base_score));
            }
        }

        // For batch q > 1, re-rank refined candidates using joint QMC qNEHVI against already-selected batch members!
        let mut best_u = refined
            .first()
            .map_or_else(|| vec![0.5; dim], |(u, _)| u.clone());

        if !pending_means.is_empty() && !refined.is_empty() {
            let front_refs: Vec<&[f64]> = front.iter().map(Vec::as_slice).collect();
            let senses = vec![ObjectiveSense::Minimize; m];
            let mut best_q = f64::NEG_INFINITY;

            for (cand_u, _) in &refined {
                let mut c_mean = vec![0.0_f64; m];
                let mut c_std = vec![0.0_f64; m];

                for k in 0..m {
                    if let Ok(p) = surrogates[k].predict_with_workspace(cand_u, &mut ws) {
                        c_mean[k] = p.mean;
                        c_std[k] = p.std_dev;
                    }
                }

                let mut all_means: Vec<&[f64]> = pending_means.iter().map(Vec::as_slice).collect();
                let mut all_stds: Vec<&[f64]> = pending_stds.iter().map(Vec::as_slice).collect();
                all_means.push(&c_mean);
                all_stds.push(&c_std);

                if let Ok(qval) = qnehvi(
                    &all_means,
                    &all_stds,
                    &front_refs,
                    &self.options.reference_point,
                    &senses,
                    self.options.qnehvi_mc_samples.max(16),
                    seed,
                ) && qval > best_q
                {
                    best_q = qval;
                    best_u = cand_u.clone();
                }
            }
        } else if let Some((u, _)) = refined.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            best_u = u.clone();
        }

        if self
            .observations
            .iter()
            .map(|o| o.unit.as_slice())
            .chain(avoid.iter().map(Vec::as_slice))
            .any(|existing| l2_dist_sq(existing, &best_u) < 1e-9)
        {
            for slot in &mut best_u {
                *slot = (*slot + 0.04 * self.rng.next_normal()).clamp(0.0, 1.0);
            }
        }

        Ok(best_u)
    }
}

impl AskTellSolver for MultiObjectiveBayesianOptimizer {
    type Checkpoint = MoboCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let mut out = Vec::with_capacity(batch_size);

        while out.len() < batch_size && !self.init_queue.is_empty() {
            let unit = self.init_queue.remove(0);
            let point = self.space.decode(&unit)?;
            let id = self.next_id;
            self.next_id += 1;

            let cand = Candidate {
                id,
                unit_point: unit,
                point,
                fidelity: 0,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        if out.len() == batch_size {
            return Ok(out);
        }

        if self.surrogates.is_empty() {
            self.fit_surrogates()?;
        }

        let m = self.options.reference_point.len();
        let mut fantasy_surrogates = self.surrogates.clone();
        let mut front = self.pareto_objectives();
        let mut pending_means: Vec<Vec<f64>> = Vec::new();
        let mut pending_stds: Vec<Vec<f64>> = Vec::new();
        let mut avoid: Vec<Vec<f64>> = out.iter().map(|c| c.unit_point.clone()).collect();
        let mut ws = SurrogateWorkspace::with_capacity(
            self.observations.len() + batch_size + 8,
            self.space.dim(),
        );

        while out.len() < batch_size {
            let cand_u = if !fantasy_surrogates.is_empty() {
                self.select_ehvi_candidate(
                    &fantasy_surrogates,
                    &front,
                    &pending_means,
                    &pending_stds,
                    &avoid,
                )?
            } else {
                let mut u = vec![0.0_f64; self.space.dim()];

                for slot in &mut u {
                    *slot = self.rng.next_f64();
                }

                u
            };

            if out.len() + 1 < batch_size && !fantasy_surrogates.is_empty() {
                let mut f_mean = vec![0.0_f64; m];
                let mut f_std = vec![0.0_f64; m];

                for k in 0..m {
                    if let Ok(p) = fantasy_surrogates[k].predict_with_workspace(&cand_u, &mut ws) {
                        f_mean[k] = p.mean;
                        f_std[k] = p.std_dev;
                        let _ = fantasy_surrogates[k].append_observation(&cand_u, p.mean, &mut ws);
                    }
                }

                front.push(f_mean.clone());
                pending_means.push(f_mean);
                pending_stds.push(f_std);
            }

            let point = self.space.decode(&cand_u)?;
            let id = self.next_id;
            self.next_id += 1;
            avoid.push(cand_u.clone());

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
        let m = self.options.reference_point.len();
        let mut need_refit = false;
        let mut ws = SurrogateWorkspace::with_capacity(
            self.observations.len() + evaluations.len() + 8,
            self.space.dim(),
        );

        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|c| c.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let cand = self.pending.swap_remove(pos);

            self.evaluations += 1;

            if ev.status != TrialStatus::Ok || ev.objectives.len() != m {
                continue;
            }

            if !ev.objectives.iter().all(|v| v.is_finite()) {
                continue;
            }

            let obs = MoboObs {
                unit: cand.unit_point,
                point: cand.point,
                objectives: ev.objectives.clone(),
                feasible: ev.is_feasible(),
            };

            if !self.surrogates.is_empty()
                && self.obs_since_refit + 1 < self.options.refit_interval.max(1)
            {
                let mut ok = true;

                for k in 0..m {
                    if self.surrogates[k]
                        .append_observation(&obs.unit, obs.objectives[k], &mut ws)
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                }

                if !ok {
                    need_refit = true;
                }
            } else {
                need_refit = true;
            }

            self.observations.push(obs);
            self.obs_since_refit += 1;
        }

        if need_refit && self.observations.len() >= 2 && self.init_queue.is_empty() {
            self.fit_surrogates()?;
        }

        self.iterations += 1;
        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        let front = self.pareto_objectives();
        let lead = front.first()?;
        let obs = self
            .observations
            .iter()
            .find(|o| o.feasible && o.objectives == *lead)?;

        Some(BestSolution {
            point: obs.point.clone(),
            unit_point: obs.unit.clone(),
            objectives: obs.objectives.clone(),
            constraint_violation: 0.0,
            feasible: true,
            evaluations: self.evaluations,
            iterations: self.iterations,
            total_cost: self.evaluations as f64,
            termination: TerminationReason::BudgetExhausted,
        })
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
        MoboCheckpoint {
            space: self.space.clone(),
            options: self.options.clone(),
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            init_queue: self.init_queue.clone(),
            observations: self.observations.clone(),
            pending: self.pending.clone(),
            obs_since_refit: self.obs_since_refit,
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
            surrogates: Vec::new(),
            obs_since_refit: cp.obs_since_refit,
        };

        if solver.observations.len() >= 2 && solver.init_queue.is_empty() {
            solver.fit_surrogates()?;
        }

        Ok(solver)
    }
}

struct NegEhviObjective<'a> {
    dim: usize,
    surrogates: &'a [IncrementalGp],
    front_2d: &'a [[f64; 2]],
    front_3d: &'a [[f64; 3]],
    reference: &'a [f64],
    bounds: Bounds,
}

impl Objective for NegEhviObjective<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let m = self.reference.len();
        let mut ws = SurrogateWorkspace::with_capacity(self.surrogates[0].len() + 4, self.dim);

        if m == 2 {
            let p0 = self.surrogates[0].predict_with_workspace(x, &mut ws)?;
            let p1 = self.surrogates[1].predict_with_workspace(x, &mut ws)?;
            let v = ehvi_2d(
                [p0.mean, p1.mean],
                [p0.std_dev, p1.std_dev],
                self.front_2d,
                [self.reference[0], self.reference[1]],
                [ObjectiveSense::Minimize; 2],
            )
            .map_err(|_| Error::NonFinite)?;
            Ok(-v.value)
        } else {
            let p0 = self.surrogates[0].predict_with_workspace(x, &mut ws)?;
            let p1 = self.surrogates[1].predict_with_workspace(x, &mut ws)?;
            let p2 = self.surrogates[2].predict_with_workspace(x, &mut ws)?;
            let v = ehvi_3d(
                [p0.mean, p1.mean, p2.mean],
                [p0.std_dev, p1.std_dev, p2.std_dev],
                self.front_3d,
                [self.reference[0], self.reference[1], self.reference[2]],
                [ObjectiveSense::Minimize; 3],
            )
            .map_err(|_| Error::NonFinite)?;
            Ok(-v.value)
        }
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        grad_out.fill(0.0);
        let m = self.reference.len();

        if m == 2 {
            let p0 = self.surrogates[0].predict_with_gradient(x)?;
            let p1 = self.surrogates[1].predict_with_gradient(x)?;
            let s0 = p0.std_dev_grad();
            let s1 = p1.std_dev_grad();
            let v = ehvi_2d(
                [p0.mean, p1.mean],
                [p0.std_dev, p1.std_dev],
                self.front_2d,
                [self.reference[0], self.reference[1]],
                [ObjectiveSense::Minimize; 2],
            )
            .map_err(|_| Error::NonFinite)?;

            for i in 0..self.dim {
                grad_out[i] = -(v.d_mean[0] * p0.mean_grad[i]
                    + v.d_std[0] * s0[i]
                    + v.d_mean[1] * p1.mean_grad[i]
                    + v.d_std[1] * s1[i]);
            }

            Ok(-v.value)
        } else {
            let p0 = self.surrogates[0].predict_with_gradient(x)?;
            let p1 = self.surrogates[1].predict_with_gradient(x)?;
            let p2 = self.surrogates[2].predict_with_gradient(x)?;
            let s0 = p0.std_dev_grad();
            let s1 = p1.std_dev_grad();
            let s2 = p2.std_dev_grad();
            let v = ehvi_3d(
                [p0.mean, p1.mean, p2.mean],
                [p0.std_dev, p1.std_dev, p2.std_dev],
                self.front_3d,
                [self.reference[0], self.reference[1], self.reference[2]],
                [ObjectiveSense::Minimize; 3],
            )
            .map_err(|_| Error::NonFinite)?;

            for i in 0..self.dim {
                grad_out[i] = -(v.d_mean[0] * p0.mean_grad[i]
                    + v.d_std[0] * s0[i]
                    + v.d_mean[1] * p1.mean_grad[i]
                    + v.d_std[1] * s1[i]
                    + v.d_mean[2] * p2.mean_grad[i]
                    + v.d_std[2] * s2[i]);
            }

            Ok(-v.value)
        }
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}
