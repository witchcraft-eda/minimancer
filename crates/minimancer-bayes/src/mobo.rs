//! Multi-Objective Bayesian Optimization (`qNEHVI` & exact 2D/3D `EHVI`)
//! with cached $O(P \log P)$ disjoint Pareto box decompositions, exact analytical
//! `L-BFGS-B` acquisition refinement reusing a single workspace, warm-started
//! MLE refits, rounding-aware mixed-integer/discrete-grid EDA candidate snapping,
//! and Kriging Believer parallel batching without fantasy double-counting.

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::OwenSobol;
use broomstick_stats::acquisition::{
    ObjectiveSense, QnehviWorkspace, hypervolume_2d, hypervolume_3d,
};
use minimancer_core::{
    AskTellSolver, BestSolution, Bounds, Candidate, CounterRng, DesignSpace, Error, NoStop,
    Objective, Result, TerminationReason, TrialEvaluation, TrialStatus,
};
use minimancer_local::{LbfgsB, LbfgsBOptions, LbfgsBWorkspace};

use crate::bo::{l2_dist_sq, sample_qmc_unit};
use crate::mobo_boxes::ParetoBoxCache;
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
/// objective with cached disjoint-box exact analytical `EHVI` (`L-BFGS-B`),
/// rounding-aware mixed-integer/discrete-grid EDA candidate snapping, and
/// batched `qNEHVI` (Kriging Believer + Owen-Sobol QMC reparameterization).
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
        let mut front: Vec<Vec<f64>> = self
            .pareto_indices()
            .into_iter()
            .map(|idx| self.observations[idx].objectives.clone())
            .collect();

        front.sort_by(|a, b| a[0].total_cmp(&b[0]));
        front
    }

    fn pareto_indices(&self) -> Vec<usize> {
        let feasible: Vec<usize> = self
            .observations
            .iter()
            .enumerate()
            .filter_map(|(idx, o)| o.feasible.then_some(idx))
            .collect();

        let n = feasible.len();
        let mut nd = Vec::new();

        'outer: for i in 0..n {
            let fi = &self.observations[feasible[i]].objectives;

            for j in 0..n {
                if i == j {
                    continue;
                }

                let fj = &self.observations[feasible[j]].objectives;
                let mut all_le = true;
                let mut any_lt = false;

                for (&vj, &vi) in fj.iter().zip(fi.iter()) {
                    if vj > vi {
                        all_le = false;
                        break;
                    }

                    if vj < vi {
                        any_lt = true;
                    }
                }

                if all_le && any_lt {
                    continue 'outer;
                }
            }

            nd.push(feasible[i]);
        }

        nd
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

        // Warm-start MLE refits from previous fitted objective kernels!
        let prev_kernels: Vec<GpKernel> = self
            .surrogates
            .iter()
            .map(|gp| gp.kernel().clone())
            .collect();
        self.surrogates.clear();

        for k in 0..m {
            let vals: Vec<f64> = self.observations.iter().map(|o| o.objectives[k]).collect();
            let init_k = prev_kernels.get(k).cloned().unwrap_or_else(|| {
                let mean = vals.iter().sum::<f64>() / (n as f64);
                let var = (vals.iter().map(|&y| (y - mean).powi(2)).sum::<f64>() / (n as f64))
                    .clamp(1e-4, 1e6);

                if dim <= 12 {
                    GpKernel::ArdMatern52 {
                        length_scales: vec![0.4; dim],
                        variance: var,
                    }
                } else {
                    GpKernel::Matern52 {
                        length_scale: 0.5,
                        variance: var,
                    }
                }
            });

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

    fn select_ehvi_candidate(&mut self, ctx: EhviSelectCtx<'_>) -> Result<Vec<f64>> {
        let EhviSelectCtx {
            fantasy_surrogates,
            fantasy_box_cache,
            base_box_cache,
            pending_means,
            pending_stds,
            avoid,
        } = ctx;
        let dim = self.space.dim();
        let m = self.options.reference_point.len();
        let has_discrete = self.space.has_discrete();
        let n_screen = self.options.num_screen_samples.max(64);
        let k_restarts = self.options.num_restarts.max(1);
        let mut ws = SurrogateWorkspace::with_capacity(self.observations.len() + 16, dim);
        let mut scored: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_screen + 64);
        let seed = self.rng.next_u64();
        let mut raw_pt = vec![0.0_f64; dim];
        let mut pt = vec![0.0_f64; dim];
        let mut phys_buf = vec![0.0_f64; dim];
        let mut qmc = if dim <= 1024 {
            OwenSobol::new(dim, seed).ok()
        } else {
            None
        };

        let eval_ehvi_pt = |u: &[f64], ws: &mut SurrogateWorkspace| -> Option<f64> {
            let mut means = [0.0_f64; 3];
            let mut stds = [0.0_f64; 3];

            for k in 0..m {
                let p = fantasy_surrogates[k].predict_with_workspace(u, ws).ok()?;
                means[k] = p.mean;
                stds[k] = p.std_dev;
            }

            Some(fantasy_box_cache.eval_ehvi(means, stds))
        };

        for idx in 0..n_screen {
            if let Some(ref mut seq) = qmc {
                let _ = seq.next_into(&mut raw_pt);
            } else {
                for (j, slot) in raw_pt.iter_mut().enumerate().take(dim) {
                    *slot = self.rng.uniform_at(idx as u64, j as u64);
                }
            }

            if has_discrete {
                if self
                    .space
                    .snap_unit_into(&raw_pt, &mut pt, &mut phys_buf)
                    .is_err()
                {
                    continue;
                }
            } else {
                pt.copy_from_slice(&raw_pt);
            }

            if let Some(score) = eval_ehvi_pt(&pt, &mut ws) {
                scored.push((pt.clone(), score));
            }
        }

        // Augment screening pool with exact ±1 discrete neighbors around Pareto incumbents
        // so discrete finger / NFIN / E96 Pareto frontiers are explored cleanly!
        if has_discrete {
            let pareto_idx = self.pareto_indices();
            let mut added = 0_usize;

            'nb: for idx in pareto_idx {
                let base_u = &self.observations[idx].unit;

                for (j, var) in self.space.variables().iter().enumerate() {
                    if var.is_continuous() {
                        continue;
                    }

                    for dir in [-1_i64, 1_i64] {
                        let stepped = var.step_discrete(base_u[j], dir);

                        if (stepped - base_u[j]).abs() <= 1e-12 {
                            continue;
                        }

                        let mut nb = base_u.clone();
                        nb[j] = stepped;

                        if let Some(score) = eval_ehvi_pt(&nb, &mut ws) {
                            scored.push((nb, score));
                            added += 1;

                            if added >= 64 {
                                break 'nb;
                            }
                        }
                    }
                }
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let bounds = Bounds::new(vec![0.0; dim], vec![1.0; dim])?;
        let lbfgs = LbfgsB::new(LbfgsBOptions {
            memory: 8,
            max_iterations: 25,
            grad_tol: 1e-6,
            ..LbfgsBOptions::default()
        });
        let mut lbfgs_ws = LbfgsBWorkspace::new(dim, 8)?;
        let ws_cell = RefCell::new(EhviScratch {
            surr_ws: SurrogateWorkspace::with_capacity(self.observations.len() + 16, dim),
            m_grads: [vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]],
            s_grads: [vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]],
        });

        let neg_ehvi = NegEhviObjective {
            dim,
            m,
            surrogates: fantasy_surrogates,
            box_cache: fantasy_box_cache,
            bounds: &bounds,
            scratch: &ws_cell,
        };

        let mut refined: Vec<(Vec<f64>, f64)> = Vec::with_capacity(k_restarts + 2 * dim);

        for (start, base_score) in scored.iter().take(k_restarts) {
            if let Ok(summary) =
                lbfgs.solve_in_place(&neg_ehvi, start, Some(&bounds), &NoStop, &mut lbfgs_ws)
            {
                if has_discrete {
                    if let Ok((snapped_u, _)) = self.space.snap_unit(lbfgs_ws.current_x()) {
                        let snap_score = eval_ehvi_pt(&snapped_u, &mut ws).unwrap_or(-1.0);

                        if snap_score.is_finite() && snap_score >= *base_score {
                            refined.push((snapped_u, snap_score));
                        } else {
                            refined.push((start.clone(), *base_score));
                        }
                    } else {
                        refined.push((start.clone(), *base_score));
                    }
                } else {
                    let s = -summary.value;

                    if s.is_finite() && s >= *base_score {
                        refined.push((lbfgs_ws.current_x().to_vec(), s));
                    } else {
                        refined.push((start.clone(), *base_score));
                    }
                }
            } else {
                refined.push((start.clone(), *base_score));
            }
        }

        // Evaluate ±1 discrete neighbors around the top refined candidate so snapping
        // after L-BFGS-B never misses a higher-EHVI adjacent discrete slot!
        if has_discrete && let Some((top_u, _)) = refined.first().cloned() {
            for (j, var) in self.space.variables().iter().enumerate() {
                if var.is_continuous() {
                    continue;
                }

                for dir in [-1_i64, 1_i64] {
                    let stepped = var.step_discrete(top_u[j], dir);

                    if (stepped - top_u[j]).abs() <= 1e-12 {
                        continue;
                    }

                    let mut nb = top_u.clone();
                    nb[j] = stepped;

                    if let Some(score) = eval_ehvi_pt(&nb, &mut ws) {
                        refined.push((nb, score));
                    }
                }
            }
        }

        let is_dup = |u: &[f64]| -> bool {
            self.observations
                .iter()
                .map(|o| o.unit.as_slice())
                .chain(self.pending.iter().map(|c| c.unit_point.as_slice()))
                .chain(avoid.iter().map(Vec::as_slice))
                .any(|existing| l2_dist_sq(existing, u) < 1e-9)
        };

        // Prefer unseen canonical candidates when ranking by joint qNEHVI (q > 1) or EHVI.
        let unseen_refined: Vec<&(Vec<f64>, f64)> =
            refined.iter().filter(|(u, _)| !is_dup(u)).collect();
        let rank_pool: Vec<&(Vec<f64>, f64)> = if !unseen_refined.is_empty() {
            unseen_refined
        } else {
            refined.iter().collect()
        };

        let mut best_u = rank_pool
            .first()
            .map_or_else(|| vec![0.5; dim], |(u, _)| u.clone());

        if !pending_means.is_empty() && !rank_pool.is_empty() {
            let mut best_q = f64::NEG_INFINITY;
            let q = pending_means.len() + 1;
            let mc_samples = self.options.qnehvi_mc_samples.max(64);

            if let Ok(mut q_ws) = QnehviWorkspace::new(m, q, mc_samples, seed) {
                if m == 2 {
                    let mut all_means: Vec<[f64; 2]> =
                        pending_means.iter().map(|v| [v[0], v[1]]).collect();
                    let mut all_stds: Vec<[f64; 2]> = pending_stds
                        .iter()
                        .map(|v| [v[0].max(0.0), v[1].max(0.0)])
                        .collect();
                    all_means.push([0.0; 2]);
                    all_stds.push([0.0; 2]);

                    for (cand_u, _) in &rank_pool {
                        for k in 0..2 {
                            if let Ok(p) =
                                self.surrogates[k].predict_with_workspace(cand_u, &mut ws)
                            {
                                all_means[q - 1][k] = p.mean;
                                all_stds[q - 1][k] = p.std_dev.max(0.0);
                            }

                            if let Ok(fp) =
                                fantasy_surrogates[k].predict_with_workspace(cand_u, &mut ws)
                            {
                                all_stds[q - 1][k] = fp.std_dev.max(0.0);
                            }
                        }

                        let qval = base_box_cache
                            .eval_qnehvi_2d_with_workspace(&all_means, &all_stds, &mut q_ws);

                        if qval > best_q {
                            best_q = qval;
                            best_u = cand_u.clone();
                        }
                    }
                } else {
                    let mut all_means: Vec<[f64; 3]> =
                        pending_means.iter().map(|v| [v[0], v[1], v[2]]).collect();
                    let mut all_stds: Vec<[f64; 3]> = pending_stds
                        .iter()
                        .map(|v| [v[0].max(0.0), v[1].max(0.0), v[2].max(0.0)])
                        .collect();
                    all_means.push([0.0; 3]);
                    all_stds.push([0.0; 3]);

                    for (cand_u, _) in &rank_pool {
                        for k in 0..3 {
                            if let Ok(p) =
                                self.surrogates[k].predict_with_workspace(cand_u, &mut ws)
                            {
                                all_means[q - 1][k] = p.mean;
                                all_stds[q - 1][k] = p.std_dev.max(0.0);
                            }

                            if let Ok(fp) =
                                fantasy_surrogates[k].predict_with_workspace(cand_u, &mut ws)
                            {
                                all_stds[q - 1][k] = fp.std_dev.max(0.0);
                            }
                        }

                        let qval = base_box_cache
                            .eval_qnehvi_3d_with_workspace(&all_means, &all_stds, &mut q_ws);

                        if qval > best_q {
                            best_q = qval;
                            best_u = cand_u.clone();
                        }
                    }
                }
            } else if let Some((u, _)) = rank_pool.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                best_u = u.clone();
            }
        } else if let Some((u, _)) = rank_pool.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            best_u = u.clone();
        }

        if is_dup(&best_u) {
            if has_discrete {
                if let Some((u, _)) = scored.iter().find(|(u, _)| !is_dup(u)) {
                    best_u = u.clone();
                } else {
                    for _ in 0..32_usize {
                        for slot in &mut raw_pt {
                            *slot = self.rng.next_f64();
                        }

                        if let Ok((su, _)) = self.space.snap_unit(&raw_pt)
                            && !is_dup(&su)
                        {
                            best_u = su;
                            break;
                        }
                    }
                }
            } else {
                for slot in &mut best_u {
                    *slot = (*slot + 0.04 * self.rng.next_normal()).clamp(0.0, 1.0);
                }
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

        let has_discrete = self.space.has_discrete();
        let mut out = Vec::with_capacity(batch_size);

        while out.len() < batch_size && !self.init_queue.is_empty() {
            let raw_unit = self.init_queue.remove(0);
            let (mut unit, mut point) = if has_discrete {
                self.space.snap_unit(&raw_unit)?
            } else {
                let p = self.space.decode(&raw_unit)?;
                (raw_unit, p)
            };

            if has_discrete
                && self
                    .observations
                    .iter()
                    .map(|o| o.unit.as_slice())
                    .chain(self.pending.iter().map(|c| c.unit_point.as_slice()))
                    .any(|existing| l2_dist_sq(existing, &unit) < 1e-9)
            {
                let d = self.space.dim();

                for attempt in 0..16_usize {
                    let axis = ((self.rng.next_u64() as usize) + attempt) % d;
                    let var = &self.space.variables()[axis];

                    if var.is_continuous() {
                        unit[axis] = self.rng.next_f64();
                    } else {
                        let step = if (attempt & 1) == 0 { 1_i64 } else { -1_i64 };
                        unit[axis] = var.step_discrete(unit[axis], step);
                    }

                    let (su, sp) = self.space.snap_unit(&unit)?;

                    if !self
                        .observations
                        .iter()
                        .map(|o| o.unit.as_slice())
                        .chain(self.pending.iter().map(|c| c.unit_point.as_slice()))
                        .any(|existing| l2_dist_sq(existing, &su) < 1e-9)
                    {
                        unit = su;
                        point = sp;
                        break;
                    }
                }
            }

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
        // Keep base_front (true observed front) strictly separate from fantasy_front!
        let base_front = self.pareto_objectives();
        let base_box_cache = ParetoBoxCache::build(&base_front, &self.options.reference_point);
        let mut fantasy_front = base_front;
        let mut pending_means: Vec<Vec<f64>> = Vec::new();
        let mut pending_stds: Vec<Vec<f64>> = Vec::new();
        let mut avoid: Vec<Vec<f64>> = out.iter().map(|c| c.unit_point.clone()).collect();
        let mut ws = SurrogateWorkspace::with_capacity(
            self.observations.len() + batch_size + 8,
            self.space.dim(),
        );

        while out.len() < batch_size {
            let raw_cand_u = if !fantasy_surrogates.is_empty() {
                let fantasy_box_cache = if pending_means.is_empty() {
                    base_box_cache.clone()
                } else {
                    ParetoBoxCache::build(&fantasy_front, &self.options.reference_point)
                };

                self.select_ehvi_candidate(EhviSelectCtx {
                    fantasy_surrogates: &fantasy_surrogates,
                    fantasy_box_cache: &fantasy_box_cache,
                    base_box_cache: &base_box_cache,
                    pending_means: &pending_means,
                    pending_stds: &pending_stds,
                    avoid: &avoid,
                })?
            } else {
                let mut u = vec![0.0_f64; self.space.dim()];

                for slot in &mut u {
                    *slot = self.rng.next_f64();
                }

                u
            };

            let (cand_u, point) = if has_discrete {
                self.space.snap_unit(&raw_cand_u)?
            } else {
                let p = self.space.decode(&raw_cand_u)?;
                (raw_cand_u, p)
            };

            if out.len() + 1 < batch_size && !fantasy_surrogates.is_empty() {
                // Record true-surrogate marginal (mean, std) for joint qNEHVI re-ranking,
                // while updating fantasy_surrogates + fantasy_front for diverse sequential proposals!
                let mut base_mean = vec![0.0_f64; m];
                let mut base_std = vec![0.0_f64; m];
                let mut f_mean = vec![0.0_f64; m];

                for k in 0..m {
                    if let Ok(bp) = self.surrogates[k].predict_with_workspace(&cand_u, &mut ws) {
                        base_mean[k] = bp.mean;
                        base_std[k] = bp.std_dev;
                    }

                    if let Ok(fp) = fantasy_surrogates[k].predict_with_workspace(&cand_u, &mut ws) {
                        f_mean[k] = fp.mean;
                        let _ = fantasy_surrogates[k].append_observation(&cand_u, fp.mean, &mut ws);
                    }
                }

                fantasy_front.push(f_mean);
                pending_means.push(base_mean);
                pending_stds.push(base_std);
            }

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

#[derive(Clone, Copy)]
struct EhviSelectCtx<'a> {
    fantasy_surrogates: &'a [IncrementalGp],
    fantasy_box_cache: &'a ParetoBoxCache,
    base_box_cache: &'a ParetoBoxCache,
    pending_means: &'a [Vec<f64>],
    pending_stds: &'a [Vec<f64>],
    avoid: &'a [Vec<f64>],
}

struct EhviScratch {
    surr_ws: SurrogateWorkspace,
    m_grads: [Vec<f64>; 3],
    s_grads: [Vec<f64>; 3],
}

struct NegEhviObjective<'a, 'b> {
    dim: usize,
    m: usize,
    surrogates: &'a [IncrementalGp],
    box_cache: &'a ParetoBoxCache,
    bounds: &'a Bounds,
    scratch: &'b RefCell<EhviScratch>,
}

impl Objective for NegEhviObjective<'_, '_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut sc = self.scratch.borrow_mut();
        let mut means = [0.0_f64; 3];
        let mut stds = [0.0_f64; 3];

        for k in 0..self.m {
            let p = self.surrogates[k].predict_with_workspace(x, &mut sc.surr_ws)?;
            means[k] = p.mean;
            stds[k] = p.std_dev;
        }

        Ok(-self.box_cache.eval_ehvi(means, stds))
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let d = self.dim;
        let mut guard = self.scratch.borrow_mut();
        let sc = &mut *guard;
        let mut means = [0.0_f64; 3];
        let mut stds = [0.0_f64; 3];

        for k in 0..self.m {
            let p = self.surrogates[k].predict_with_gradient_with_workspace(x, &mut sc.surr_ws)?;
            means[k] = p.mean;
            stds[k] = p.std_dev;
            sc.m_grads[k][..d].copy_from_slice(sc.surr_ws.mean_grad(d));
            sc.s_grads[k][..d].copy_from_slice(sc.surr_ws.std_dev_grad(d));
        }

        let (val, dm, ds) = self.box_cache.eval_ehvi_with_grad(means, stds);

        for i in 0..d {
            let mut acc = 0.0_f64;

            for k in 0..self.m {
                acc += dm[k] * sc.m_grads[k][i] + ds[k] * sc.s_grads[k][i];
            }

            grad_out[i] = -acc;
        }

        Ok(-val)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
    }
}
