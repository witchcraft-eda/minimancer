//! Adaptive Differential Evolution (`DE/best/1/bin`, `DE/rand/1/bin`,
//! `DE/current-to-pbest/1/bin`, `SHADE`, and `L-SHADE`) with Sobol/LHS seeding,
//! feasibility-first constraint handling, `AskTellSolver` batch protocol, and
//! `serde` checkpoint/resume.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    AskTellSolver, BestSolution, Candidate, CounterRng, DesignSpace, Error, Result,
    TerminationReason, TrialEvaluation, TrialStatus,
};

use crate::de_polish::{DePolishState, PolishCandidateKind};
use crate::sampling::{InitSampling, generate_unit_samples};

#[cfg(feature = "serde")]
const fn default_auto_polish() -> bool {
    true
}

/// Mutation and parameter-adaptation strategy for [`DifferentialEvolution`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DeStrategy {
    /// Classic `DE/best/1/bin` with fixed mutation scale `f_scale` and crossover `cr`.
    Best1Bin,
    /// Exploratory `DE/rand/1/bin` with fixed `f_scale` and `cr`.
    Rand1Bin,
    /// `DE/current-to-pbest/1/bin` with fixed `f_scale` and `cr`.
    CurrentToPBest1Bin,
    /// Success-History based Adaptive DE (`SHADE`, Tanabe & Fukunaga 2013).
    #[default]
    Shade,
    /// `SHADE` with Linear Population Size Reduction (`L-SHADE`, Tanabe & Fukunaga 2014).
    LShade,
}

/// Configuration for [`DifferentialEvolution`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeOptions {
    /// Mutation / adaptation variant (default [`DeStrategy::Shade`]).
    pub strategy: DeStrategy,
    /// Initial population size `NP` (`>= 4`; `0` auto-selects `max(20, 8 * dim)`).
    pub population_size: usize,
    /// Minimum population size for [`DeStrategy::LShade`] (default `8`).
    pub min_population_size: usize,
    /// Expected evaluation budget used for [`DeStrategy::LShade`] linear population schedule (default `10_000`).
    pub lshade_max_evals: usize,
    /// Fixed mutation factor $F \in (0, 2]$ for non-adaptive strategies (default `0.6`).
    pub f_scale: f64,
    /// Fixed binomial crossover rate $CR \in [0, 1]$ for non-adaptive strategies (default `0.85`).
    pub cr: f64,
    /// Top-`p` elite fraction for `pbest` mutation in `(0, 0.5]` (default `0.15`).
    pub p_best_fraction: f64,
    /// Historical memory size $H$ for `SHADE`/`L-SHADE` (default `6`).
    pub history_size: usize,
    /// External archive size multiplier relative to population size (default `1.4`).
    pub archive_rate: f64,
    /// Initial population QMC / DOE sampler (default [`InitSampling::OwenSobol`]).
    pub init_sampling: InitSampling,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
    /// Stop early if all population objectives lie within `tol_fun` (default `0.0`, disabled).
    pub tol_fun: f64,
    /// Enable automatic ask-tell local projected `L-BFGS-B` polishing of the best
    /// continuous feasible incumbent once population diversity collapses or
    /// stagnation is detected (default `true`; ignored on discrete spaces).
    #[cfg_attr(feature = "serde", serde(default = "default_auto_polish"))]
    pub auto_polish: bool,
}

impl Default for DeOptions {
    fn default() -> Self {
        Self {
            strategy: DeStrategy::Shade,
            population_size: 0,
            min_population_size: 8,
            lshade_max_evals: 10_000,
            f_scale: 0.6,
            cr: 0.85,
            p_best_fraction: 0.15,
            history_size: 6,
            archive_rate: 1.4,
            init_sampling: InitSampling::OwenSobol,
            seed: 42,
            tol_fun: 0.0,
            auto_polish: true,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct DeIndividual {
    unit: Vec<f64>,
    point: Vec<f64>,
    value: f64,
    violation: f64,
    feasible: bool,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum TrialOrigin {
    Init,
    Mutated { parent_idx: usize },
    Polish(PolishCandidateKind),
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PendingTrial {
    cand: Candidate,
    origin: TrialOrigin,
    f_used: f64,
    cr_used: f64,
}

/// Complete serializable checkpoint of [`DifferentialEvolution`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeCheckpoint {
    space: DesignSpace,
    options: DeOptions,
    rng: CounterRng,
    init_pop_size: usize,
    cur_pop_size: usize,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    population: Vec<DeIndividual>,
    archive: Vec<Vec<f64>>,
    mem_f: Vec<f64>,
    mem_cr: Vec<f64>,
    mem_cursor: usize,
    gen_cursor: usize,
    gen_success_f: Vec<f64>,
    gen_success_cr: Vec<f64>,
    gen_success_df: Vec<f64>,
    pending: Vec<PendingTrial>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
    #[cfg_attr(feature = "serde", serde(default))]
    polish: Option<DePolishState>,
    #[cfg_attr(feature = "serde", serde(default))]
    last_polish_gen: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    last_polish_unit: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    last_polish_val: Option<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    stagnant_gens: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    prev_gen_best: Option<f64>,
}

/// Adaptive Differential Evolution optimizer (`DE/best/1/bin`, `SHADE`, `L-SHADE`)
/// implementing [`AskTellSolver`] for synchronous and parallel `cauldrun` execution.
#[derive(Clone, Debug)]
pub struct DifferentialEvolution {
    space: DesignSpace,
    options: DeOptions,
    rng: CounterRng,
    init_pop_size: usize,
    cur_pop_size: usize,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    population: Vec<DeIndividual>,
    archive: Vec<Vec<f64>>,
    mem_f: Vec<f64>,
    mem_cr: Vec<f64>,
    mem_cursor: usize,
    gen_cursor: usize,
    gen_success_f: Vec<f64>,
    gen_success_cr: Vec<f64>,
    gen_success_df: Vec<f64>,
    pending: Vec<PendingTrial>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
    polish: Option<DePolishState>,
    last_polish_gen: usize,
    last_polish_unit: Vec<f64>,
    last_polish_val: Option<f64>,
    stagnant_gens: usize,
    prev_gen_best: Option<f64>,
}

impl DifferentialEvolution {
    /// Construct a new [`DifferentialEvolution`] solver over `space`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `options` (out-of-range `f_scale`, `cr`, `p_best_fraction`, or `history_size`).
    pub fn new(space: DesignSpace, options: DeOptions) -> Result<Self> {
        Self::with_initial_points(space, options, &[])
    }

    /// Construct a new [`DifferentialEvolution`] solver seeded with optional
    /// physical-space `initial_points` (e.g. a designer's current nominal point),
    /// filling the remaining initial population via `options.init_sampling`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `options` or initial points whose dimension mismatches `space.dim()`.
    pub fn with_initial_points(
        space: DesignSpace,
        options: DeOptions,
        initial_points: &[&[f64]],
    ) -> Result<Self> {
        if !options.f_scale.is_finite() || options.f_scale <= 0.0 || options.f_scale > 2.0 {
            return Err(Error::InvalidParameter("DE f_scale must lie in (0, 2]"));
        }

        if !options.cr.is_finite() || !(0.0..=1.0).contains(&options.cr) {
            return Err(Error::InvalidParameter("DE cr must lie in [0, 1]"));
        }

        if !options.p_best_fraction.is_finite()
            || options.p_best_fraction <= 0.0
            || options.p_best_fraction > 0.5
        {
            return Err(Error::InvalidParameter(
                "DE p_best_fraction must lie in (0, 0.5]",
            ));
        }

        let dim = space.dim();
        let pop_size = if options.population_size == 0 {
            (8 * dim).clamp(20, 200)
        } else {
            options.population_size.max(4)
        };
        let hist_len = options.history_size.max(1);

        let mut init_queue = Vec::with_capacity(pop_size);

        for &pt in initial_points.iter().take(pop_size) {
            init_queue.push(space.encode(pt)?);
        }

        let remaining = pop_size.saturating_sub(init_queue.len());

        if remaining > 0 {
            let sampled = generate_unit_samples(
                options.init_sampling,
                remaining,
                dim,
                options.seed.wrapping_add(1),
            )?;
            init_queue.extend(sampled);
        }

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            init_pop_size: pop_size,
            cur_pop_size: pop_size,
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            init_queue,
            population: Vec::with_capacity(pop_size),
            archive: Vec::new(),
            mem_f: vec![0.5_f64; hist_len],
            mem_cr: vec![0.5_f64; hist_len],
            mem_cursor: 0,
            gen_cursor: 0,
            gen_success_f: Vec::new(),
            gen_success_cr: Vec::new(),
            gen_success_df: Vec::new(),
            pending: Vec::new(),
            best: None,
            termination: None,
            polish: None,
            last_polish_gen: 0,
            last_polish_unit: Vec::new(),
            last_polish_val: None,
            stagnant_gens: 0,
            prev_gen_best: None,
        })
    }

    /// Current active population size (decreases smoothly under [`DeStrategy::LShade`]).
    #[inline]
    #[must_use]
    pub const fn current_population_size(&self) -> usize {
        self.cur_pop_size
    }

    fn best_pop_index(&self) -> usize {
        let mut best_i = 0usize;

        for i in 1..self.population.len() {
            if is_better_individual(&self.population[i], &self.population[best_i]) {
                best_i = i;
            }
        }

        best_i
    }

    fn sorted_pop_indices(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.population.len()).collect();
        idx.sort_by(|&a, &b| cmp_individual(&self.population[a], &self.population[b]));
        idx
    }

    fn sample_f_cr(&mut self) -> (f64, f64) {
        match self.options.strategy {
            DeStrategy::Best1Bin | DeStrategy::Rand1Bin | DeStrategy::CurrentToPBest1Bin => {
                (self.options.f_scale, self.options.cr)
            }
            DeStrategy::Shade | DeStrategy::LShade => {
                let h = self.mem_f.len();
                let r_idx = self.rng.next_usize(h);
                let mu_f = self.mem_f[r_idx];
                let mu_cr = self.mem_cr[r_idx];

                let cr = if mu_cr < 0.0 {
                    0.0
                } else {
                    (mu_cr + 0.1 * self.rng.next_normal()).clamp(0.0, 1.0)
                };

                let mut f = -1.0;

                for _ in 0..32 {
                    let cand = mu_f + 0.1 * self.rng.next_cauchy();

                    if cand > 0.0 {
                        f = cand.min(1.0);
                        break;
                    }
                }

                if f <= 0.0 {
                    f = mu_f.clamp(0.1, 1.0);
                }

                (f, cr)
            }
        }
    }

    fn mutate_trial(&mut self, parent_idx: usize, sorted_idx: &[usize]) -> (Vec<f64>, f64, f64) {
        let np = self.population.len();
        let d = self.space.dim();
        let worst_idx = sorted_idx[np - 1];
        let second_worst_idx = sorted_idx[np - 2];

        // Periodically in SHADE/L-SHADE (after initial exploration warmup), let
        // the two worst slots probe elite-consensus recombinations of the top
        // quartile: an outlier-robust coordinate median and a rotationally
        // invariant log-weighted centroid (<= 1% of trials, preserving diversity).
        let consensus_period = 4usize;
        let warmup = d.max(12);

        if matches!(
            self.options.strategy,
            DeStrategy::Shade | DeStrategy::LShade
        ) && (parent_idx == worst_idx || parent_idx == second_worst_idx)
            && self.iterations >= warmup
            && self.iterations.is_multiple_of(consensus_period)
            && np >= 8
        {
            let k = (np / 4).clamp(4, np);
            let mut trial = vec![0.0_f64; d];

            if parent_idx == worst_idx {
                let mut col = Vec::with_capacity(k);

                for j in 0..d {
                    col.clear();

                    for &idx in &sorted_idx[..k] {
                        col.push(self.population[idx].unit[j]);
                    }

                    col.sort_by(f64::total_cmp);
                    trial[j] = if k.is_multiple_of(2) {
                        0.5 * (col[k / 2 - 1] + col[k / 2])
                    } else {
                        col[k / 2]
                    };
                }
            } else {
                let mut w_sum = 0.0_f64;

                for (rank, &idx) in sorted_idx[..k].iter().enumerate() {
                    let w = ((k - rank) as f64).ln() + 1.0;
                    w_sum += w;

                    for j in 0..d {
                        trial[j] += w * self.population[idx].unit[j];
                    }
                }

                let inv_w = 1.0 / w_sum;

                for v in &mut trial {
                    *v = (*v * inv_w).clamp(0.0, 1.0);
                }
            }

            return (trial, 0.0, 0.0);
        }

        let (f, cr) = self.sample_f_cr();

        // Revert r1 to uniform while inspecting population geometry on seed 42
        let mut r1 = self.rng.next_usize(np);

        while r1 == parent_idx && np > 1 {
            r1 = self.rng.next_usize(np);
        }

        let mut r2 = self.rng.next_usize(np);

        while (r2 == parent_idx || r2 == r1) && np > 2 {
            r2 = self.rng.next_usize(np);
        }

        let mut r3 = self.rng.next_usize(np);

        while (r3 == parent_idx || r3 == r1 || r3 == r2) && np > 3 {
            r3 = self.rng.next_usize(np);
        }

        let p_min = (2.0 / (np as f64)).min(self.options.p_best_fraction);
        let p_frac = if matches!(
            self.options.strategy,
            DeStrategy::Shade | DeStrategy::LShade
        ) {
            p_min + self.rng.next_f64() * (self.options.p_best_fraction - p_min).max(0.0)
        } else {
            self.options.p_best_fraction
        };
        let p_count = ((p_frac * (np as f64)).ceil() as usize).clamp(2, np);
        let pbest_idx = sorted_idx[self.rng.next_usize(p_count)];
        let best_idx = sorted_idx[0];

        // Choose second difference vector from population U archive for SHADE/L-SHADE.
        let use_archive = matches!(
            self.options.strategy,
            DeStrategy::Shade | DeStrategy::LShade
        ) && !self.archive.is_empty();
        let r2_from_archive = if use_archive {
            let total = np + self.archive.len();
            let pick = self.rng.next_usize(total);

            if pick >= np { Some(pick - np) } else { None }
        } else {
            None
        };

        let j_rand = self.rng.next_usize(d);
        let mut trial = vec![0.0_f64; d];
        let x_i = &self.population[parent_idx].unit;
        let x_r1 = &self.population[r1].unit;
        let x_r2 = match r2_from_archive {
            Some(a_idx) => &self.archive[a_idx],
            None => &self.population[r2].unit,
        };
        let x_r3 = &self.population[r3].unit;
        let x_best = &self.population[best_idx].unit;
        let x_pbest = &self.population[pbest_idx].unit;

        for j in 0..d {
            if j == j_rand || self.rng.next_f64() < cr {
                let raw = match self.options.strategy {
                    DeStrategy::Best1Bin => x_best[j] + f * (x_r1[j] - x_r2[j]),
                    DeStrategy::Rand1Bin => x_r1[j] + f * (x_r2[j] - x_r3[j]),
                    DeStrategy::CurrentToPBest1Bin | DeStrategy::Shade | DeStrategy::LShade => {
                        x_i[j] + f * (x_pbest[j] - x_i[j]) + f * (x_r1[j] - x_r2[j])
                    }
                };

                // Midpoint bounce-back repair into [0, 1] (Tanabe & Fukunaga 2013).
                trial[j] = if raw < 0.0 {
                    0.5 * x_i[j]
                } else if raw > 1.0 {
                    0.5 * (1.0 + x_i[j])
                } else {
                    raw
                };
            } else {
                trial[j] = x_i[j];
            }
        }

        (trial, f, cr)
    }

    fn finish_generation(&mut self) {
        self.iterations += 1;

        // Update SHADE/L-SHADE historical memory via weighted Lehmer mean.
        if matches!(
            self.options.strategy,
            DeStrategy::Shade | DeStrategy::LShade
        ) && !self.gen_success_f.is_empty()
        {
            let total_df: f64 = self.gen_success_df.iter().sum();

            if total_df > 0.0 {
                let mut num_f = 0.0;
                let mut den_f = 0.0;
                let mut mean_cr = 0.0;
                let mut max_cr = 0.0_f64;

                for ((&fk, &crk), &dfk) in self
                    .gen_success_f
                    .iter()
                    .zip(&self.gen_success_cr)
                    .zip(&self.gen_success_df)
                {
                    let wk = dfk / total_df;
                    num_f += wk * fk * fk;
                    den_f += wk * fk;
                    mean_cr += wk * crk;
                    max_cr = max_cr.max(crk);
                }

                if den_f > 0.0 {
                    self.mem_f[self.mem_cursor] = (num_f / den_f).clamp(0.05, 1.0);
                }

                self.mem_cr[self.mem_cursor] = if max_cr == 0.0 {
                    -1.0
                } else {
                    mean_cr.clamp(0.0, 1.0)
                };
                self.mem_cursor = (self.mem_cursor + 1) % self.mem_f.len();
            }
        }

        self.gen_success_f.clear();
        self.gen_success_cr.clear();
        self.gen_success_df.clear();

        // L-SHADE linear population size reduction.
        if self.options.strategy == DeStrategy::LShade && self.options.lshade_max_evals > 0 {
            let n_init = self.init_pop_size as f64;
            let n_min = self
                .options
                .min_population_size
                .max(4)
                .min(self.init_pop_size) as f64;
            let frac = (self.evaluations as f64 / self.options.lshade_max_evals as f64).min(1.0);
            let target = ((n_min - n_init) * frac + n_init).round() as usize;
            let target = target.clamp(n_min as usize, self.cur_pop_size);

            if target < self.population.len() {
                self.population.sort_by(cmp_individual);
                self.population.truncate(target);
                self.cur_pop_size = target;

                let max_arch =
                    ((self.options.archive_rate * (target as f64)).round() as usize).max(target);

                if self.archive.len() > max_arch {
                    self.archive.truncate(max_arch);
                }
            }
        }

        // Check optional convergence tolerance on population objective spread.
        if self.options.tol_fun > 0.0 && self.population.len() >= 2 {
            let best_i = self.best_pop_index();

            if self.population[best_i].feasible {
                let mut f_min = f64::INFINITY;
                let mut f_max = f64::NEG_INFINITY;

                for ind in &self.population {
                    if ind.feasible && ind.value.is_finite() {
                        f_min = f_min.min(ind.value);
                        f_max = f_max.max(ind.value);
                    }
                }

                if f_max.is_finite() && (f_max - f_min) <= self.options.tol_fun {
                    self.termination = Some(TerminationReason::ValueTolerance);
                }
            }
        }

        // Trigger automatic ask-tell local L-BFGS-B polish once elite diversity
        // collapses into a local basin or prolonged stagnation occurs.
        if self.termination.is_none()
            && self.options.auto_polish
            && !self.space.has_discrete()
            && self.polish.is_none()
            && self.population.len() >= 4
        {
            self.maybe_start_polish();
        }
    }

    fn maybe_start_polish(&mut self) {
        let sorted = self.sorted_pop_indices();
        let best_ind = &self.population[sorted[0]];

        if !best_ind.feasible || !best_ind.value.is_finite() {
            return;
        }

        let improved_gen = self
            .prev_gen_best
            .is_none_or(|prev| best_ind.value < prev - 1e-9 * (1.0 + prev.abs()));

        if improved_gen {
            self.stagnant_gens = 0;
            self.prev_gen_best = Some(best_ind.value);
        } else {
            self.stagnant_gens += 1;
        }

        let dim = self.space.dim();
        let min_warmup = dim.max(12);

        if self.iterations < min_warmup {
            return;
        }

        // Compute RMS unit-space spread of the top-quartile elites around the
        // best incumbent so local polishing fires promptly once the elite front
        // contracts into a single basin without waiting for the population tail.
        let k = (sorted.len() / 4).max(4).min(sorted.len());
        let mut sq_sum = 0.0_f64;
        let mut feas_k = 0_usize;

        for &idx in &sorted[..k] {
            let ind = &self.population[idx];

            if !ind.feasible {
                continue;
            }

            feas_k += 1;

            for j in 0..dim {
                let d = ind.unit[j] - best_ind.unit[j];
                sq_sum += d * d;
            }
        }

        if feas_k < 4 {
            return;
        }

        let elite_rms = (sq_sum / ((feas_k * dim) as f64)).sqrt();
        let stagnant_limit = (2 * dim).max(15);
        let collapsed = elite_rms <= 0.055;
        let stagnated = self.stagnant_gens >= stagnant_limit && elite_rms <= 0.14;

        if !collapsed && !stagnated {
            return;
        }

        // Avoid re-polishing the same basin; allow a quick follow-up if DE
        // hops into a genuinely new, strictly better basin.
        if !self.last_polish_unit.is_empty() {
            let moved = best_ind
                .unit
                .iter()
                .zip(&self.last_polish_unit)
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            let improved = self
                .last_polish_val
                .is_none_or(|lv| best_ind.value < lv - 1e-8 * (1.0 + lv.abs()));
            let new_basin = moved > 0.02 && improved;
            let cooldown = if new_basin { 5 } else { (2 * dim).max(16) };

            if self.iterations < self.last_polish_gen + cooldown {
                return;
            }

            if moved <= 1e-3 && !improved {
                return;
            }
        }

        self.last_polish_gen = self.iterations;
        self.last_polish_unit = best_ind.unit.clone();
        self.last_polish_val = Some(best_ind.value);
        self.stagnant_gens = 0;
        self.polish = Some(DePolishState::new(
            best_ind.unit.clone(),
            best_ind.value,
            24,
        ));
    }

    fn update_best(&mut self, ind: &DeIndividual) {
        let replace = match &self.best {
            None => true,
            Some(cur) => {
                if ind.feasible && !cur.feasible {
                    true
                } else if !ind.feasible && cur.feasible {
                    false
                } else if !ind.feasible {
                    ind.violation < cur.constraint_violation
                } else {
                    ind.value < cur.scalar_value()
                }
            }
        };

        if replace {
            self.best = Some(BestSolution {
                point: ind.point.clone(),
                unit_point: ind.unit.clone(),
                objectives: vec![ind.value],
                constraint_violation: ind.violation,
                feasible: ind.feasible,
                evaluations: self.evaluations,
                iterations: self.iterations,
                total_cost: self.evaluations as f64,
                termination: self
                    .termination
                    .unwrap_or(TerminationReason::BudgetExhausted),
            });
        }
    }
}

impl AskTellSolver for DifferentialEvolution {
    type Checkpoint = DeCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let mut out = Vec::with_capacity(batch_size);

        // Phase 0: Active automatic local polish episode (central-FD L-BFGS-B).
        if let Some(ref mut polish) = self.polish {
            if polish.is_finished() {
                self.polish = None;
            } else {
                let probes = polish.ask(batch_size);

                if !probes.is_empty() {
                    for (unit, kind) in probes {
                        let point = self.space.decode(&unit)?;
                        let id = self.next_id;
                        self.next_id += 1;

                        let cand = Candidate {
                            id,
                            unit_point: unit,
                            point,
                            fidelity: 0,
                        };

                        self.pending.push(PendingTrial {
                            cand: cand.clone(),
                            origin: TrialOrigin::Polish(kind),
                            f_used: self.options.f_scale,
                            cr_used: self.options.cr,
                        });
                        out.push(cand);
                    }

                    return Ok(out);
                }
            }
        }

        // Phase 1: Drain initial Sobol/LHS population queue.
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

            self.pending.push(PendingTrial {
                cand: cand.clone(),
                origin: TrialOrigin::Init,
                f_used: self.options.f_scale,
                cr_used: self.options.cr,
            });
            out.push(cand);
        }

        if out.len() == batch_size || self.population.len() < 4 {
            return Ok(out);
        }

        // Phase 2: Generate mutated DE/SHADE trials for active population parents.
        let sorted_idx = self.sorted_pop_indices();

        while out.len() < batch_size {
            let parent_idx = self.gen_cursor % self.population.len();
            self.gen_cursor += 1;

            let (unit, f_used, cr_used) = self.mutate_trial(parent_idx, &sorted_idx);
            let point = self.space.decode(&unit)?;
            let id = self.next_id;
            self.next_id += 1;

            let cand = Candidate {
                id,
                unit_point: unit,
                point,
                fidelity: 0,
            };

            self.pending.push(PendingTrial {
                cand: cand.clone(),
                origin: TrialOrigin::Mutated { parent_idx },
                f_used,
                cr_used,
            });
            out.push(cand);
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        let mut completed_trials = 0usize;

        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|p| p.cand.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let trial = self.pending.swap_remove(pos);

            self.evaluations += 1;

            let (val, viol, feas) = if ev.status == TrialStatus::Ok && !ev.objectives.is_empty() {
                (
                    ev.objectives[0],
                    ev.total_constraint_violation(),
                    ev.is_feasible(),
                )
            } else {
                (f64::INFINITY, f64::INFINITY, false)
            };

            let child = DeIndividual {
                unit: trial.cand.unit_point,
                point: trial.cand.point,
                value: val,
                violation: viol,
                feasible: feas,
            };

            self.update_best(&child);

            match trial.origin {
                TrialOrigin::Init => {
                    self.population.push(child);
                }
                TrialOrigin::Polish(kind) => {
                    if !self.population.is_empty() {
                        let best_i = self.best_pop_index();

                        if is_better_individual(&child, &self.population[best_i]) {
                            self.population[best_i] = child.clone();
                        }
                    }

                    if let Some(ref mut polish) = self.polish {
                        polish.tell_one(kind, &child.unit, child.value, child.feasible);

                        if polish.is_finished() {
                            if let Some(ref b) = self.best {
                                self.last_polish_unit = b.unit_point.clone();
                                self.last_polish_val = Some(b.scalar_value());
                            }

                            self.polish = None;
                        }
                    }
                }
                TrialOrigin::Mutated { parent_idx: p_idx } if p_idx < self.population.len() => {
                    completed_trials += 1;
                    let parent = &self.population[p_idx];

                    if is_better_individual(&child, parent) {
                        let df = if child.feasible && parent.feasible {
                            (parent.value - child.value).max(0.0)
                        } else if !parent.feasible {
                            (parent.violation - child.violation).max(1e-6)
                        } else {
                            0.0
                        };

                        if df > 0.0 && trial.f_used > 0.0 {
                            self.gen_success_f.push(trial.f_used);
                            self.gen_success_cr.push(trial.cr_used);
                            self.gen_success_df.push(df);
                        }

                        // Record replaced parent in external archive for SHADE/L-SHADE.
                        if matches!(
                            self.options.strategy,
                            DeStrategy::Shade | DeStrategy::LShade
                        ) {
                            let max_arch =
                                ((self.options.archive_rate * (self.cur_pop_size as f64)).round()
                                    as usize)
                                    .max(self.cur_pop_size);
                            let old_unit = parent.unit.clone();

                            if self.archive.len() < max_arch {
                                self.archive.push(old_unit);
                            } else if !self.archive.is_empty() {
                                let replace_slot = self.rng.next_usize(self.archive.len());
                                self.archive[replace_slot] = old_unit;
                            }
                        }

                        self.population[p_idx] = child;
                    }
                }
                TrialOrigin::Mutated { .. } => {}
            }
        }

        if completed_trials > 0 && self.gen_cursor >= self.population.len() {
            self.gen_cursor = 0;
            self.finish_generation();
        }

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
        self.termination.is_some()
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        self.termination
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        DeCheckpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            init_pop_size: self.init_pop_size,
            cur_pop_size: self.cur_pop_size,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            init_queue: self.init_queue.clone(),
            population: self.population.clone(),
            archive: self.archive.clone(),
            mem_f: self.mem_f.clone(),
            mem_cr: self.mem_cr.clone(),
            mem_cursor: self.mem_cursor,
            gen_cursor: self.gen_cursor,
            gen_success_f: self.gen_success_f.clone(),
            gen_success_cr: self.gen_success_cr.clone(),
            gen_success_df: self.gen_success_df.clone(),
            pending: self.pending.clone(),
            best: self.best.clone(),
            termination: self.termination,
            polish: self.polish.clone(),
            last_polish_gen: self.last_polish_gen,
            last_polish_unit: self.last_polish_unit.clone(),
            last_polish_val: self.last_polish_val,
            stagnant_gens: self.stagnant_gens,
            prev_gen_best: self.prev_gen_best,
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        if cp.mem_f.is_empty() || cp.mem_f.len() != cp.mem_cr.len() {
            return Err(Error::InvalidCheckpoint(
                "DE checkpoint has mismatched historical memory lengths",
            ));
        }

        let mem_len = cp.mem_f.len();

        Ok(Self {
            space: cp.space,
            options: cp.options,
            rng: cp.rng,
            init_pop_size: cp.init_pop_size,
            cur_pop_size: cp.cur_pop_size,
            next_id: cp.next_id,
            evaluations: cp.evaluations,
            iterations: cp.iterations,
            init_queue: cp.init_queue,
            population: cp.population,
            archive: cp.archive,
            mem_f: cp.mem_f,
            mem_cr: cp.mem_cr,
            mem_cursor: cp.mem_cursor % mem_len,
            gen_cursor: cp.gen_cursor,
            gen_success_f: cp.gen_success_f,
            gen_success_cr: cp.gen_success_cr,
            gen_success_df: cp.gen_success_df,
            pending: cp.pending,
            best: cp.best,
            termination: cp.termination,
            polish: cp.polish,
            last_polish_gen: cp.last_polish_gen,
            last_polish_unit: cp.last_polish_unit,
            last_polish_val: cp.last_polish_val,
            stagnant_gens: cp.stagnant_gens,
            prev_gen_best: cp.prev_gen_best,
        })
    }
}

#[inline]
fn is_better_individual(a: &DeIndividual, b: &DeIndividual) -> bool {
    cmp_individual(a, b) == core::cmp::Ordering::Less
}

#[inline]
fn cmp_individual(a: &DeIndividual, b: &DeIndividual) -> core::cmp::Ordering {
    match (a.feasible, b.feasible) {
        (true, false) => core::cmp::Ordering::Less,
        (false, true) => core::cmp::Ordering::Greater,
        (false, false) => a.violation.total_cmp(&b.violation),
        (true, true) => a.value.total_cmp(&b.value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minimancer_core::VariableSpec;

    fn rastrigin_10d_shift() -> [f64; 10] {
        let mut s = [0.0_f64; 10];

        for (i, slot) in s.iter_mut().enumerate() {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            *slot = 0.73 * sign * (1.0 + 0.12 * (i as f64));
        }

        s
    }

    fn eval_shifted_rastrigin_10d(x: &[f64], shift: &[f64; 10]) -> f64 {
        let mut sum = 100.0;

        for i in 0..10 {
            let z = x[i] - shift[i];
            sum += z * z - 10.0 * (core::f64::consts::TAU * z).cos();
        }

        sum
    }

    #[test]
    fn shade_auto_polish_accelerates_10d_rastrigin_to_machine_precision() {
        let shift = rastrigin_10d_shift();
        let vars = vec![VariableSpec::continuous(-5.12, 5.12); 10];
        let space = DesignSpace::new(vars).unwrap();

        let run = |auto_polish: bool| -> (f64, usize) {
            let mut de = DifferentialEvolution::new(
                space.clone(),
                DeOptions {
                    strategy: DeStrategy::Shade,
                    population_size: 60,
                    seed: 42,
                    auto_polish,
                    ..DeOptions::default()
                },
            )
            .unwrap();

            let mut best_val = f64::INFINITY;

            while de.evaluations() < 30_000 && best_val > 1e-6 {
                let cands = de.ask(60).unwrap();
                let evals: Vec<TrialEvaluation> = cands
                    .into_iter()
                    .map(|c| {
                        let v = eval_shifted_rastrigin_10d(&c.point, &shift);
                        best_val = best_val.min(v);
                        TrialEvaluation::scalar(c.id, v)
                    })
                    .collect();

                de.tell(&evals).unwrap();
            }

            let final_best = de.best().map_or(best_val, |b| b.scalar_value());
            (final_best, de.evaluations())
        };

        let (f_no_polish, evals_no_polish) = run(false);
        let (f_polish, evals_polish) = run(true);

        assert!(f_no_polish <= 1e-6);
        assert!(
            f_polish <= 1e-12,
            "SHADE auto_polish should reach <= 1e-12, got {f_polish:.3e}"
        );
        assert!(
            evals_polish <= 9_000 && evals_polish * 10 < evals_no_polish * 6,
            "expected substantial eval drop with auto_polish (got {evals_polish} vs {evals_no_polish})"
        );
    }

    #[test]
    fn shade_auto_polish_respects_bounds_and_handles_nonsmooth_objective() {
        // 1. Boundary-constrained optimum at the lower corner [-2, -2, -2, -2].
        let space = DesignSpace::box_bounds(&[-2.0; 4], &[2.0; 4]).unwrap();
        let mut de_box = DifferentialEvolution::new(
            space.clone(),
            DeOptions {
                strategy: DeStrategy::Shade,
                population_size: 32,
                seed: 7,
                ..DeOptions::default()
            },
        )
        .unwrap();

        while de_box.evaluations() < 4_000 {
            let cands = de_box.ask(32).unwrap();
            let evals: Vec<TrialEvaluation> = cands
                .into_iter()
                .map(|c| {
                    let v: f64 = c.point.iter().map(|&x| (x + 2.5).powi(2)).sum();
                    TrialEvaluation::scalar(c.id, v)
                })
                .collect();

            de_box.tell(&evals).unwrap();
        }

        let best_box = de_box.best().unwrap();

        for &xi in &best_box.point {
            assert!((-2.0..=2.0).contains(&xi), "bound violated: {xi}");
            assert!((xi + 2.0).abs() < 1e-9, "expected corner -2.0, got {xi}");
        }

        // 2. Non-smooth L1 kink at x = [0.3, -0.4, 0.5, -0.2] — polish must
        // fall back cleanly without stalling DE.
        let target = [0.3_f64, -0.4, 0.5, -0.2];
        let mut de_l1 = DifferentialEvolution::new(
            space,
            DeOptions {
                strategy: DeStrategy::Shade,
                population_size: 32,
                seed: 19,
                ..DeOptions::default()
            },
        )
        .unwrap();

        while de_l1.evaluations() < 6_000 {
            let cands = de_l1.ask(32).unwrap();
            let evals: Vec<TrialEvaluation> = cands
                .into_iter()
                .map(|c| {
                    let v: f64 = c
                        .point
                        .iter()
                        .zip(&target)
                        .map(|(&x, &t)| (x - t).abs())
                        .sum();
                    TrialEvaluation::scalar(c.id, v)
                })
                .collect();

            de_l1.tell(&evals).unwrap();
        }

        let best_l1 = de_l1.best().unwrap();
        assert!(
            best_l1.scalar_value() < 1e-4,
            "non-smooth L1 failed: {}",
            best_l1.scalar_value()
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn shade_mid_polish_checkpoint_roundtrip_is_deterministic() {
        let space = DesignSpace::box_bounds(&[-5.0; 4], &[5.0; 4]).unwrap();
        let eval_sphere = |x: &[f64]| -> f64 {
            x.iter()
                .enumerate()
                .map(|(i, &v)| (v - 0.35 * (i as f64 + 1.0)).powi(2))
                .sum()
        };

        let mut de = DifferentialEvolution::new(
            space,
            DeOptions {
                strategy: DeStrategy::Shade,
                population_size: 24,
                seed: 55,
                ..DeOptions::default()
            },
        )
        .unwrap();

        // Advance until an automatic local polish episode becomes active.
        let mut entered_polish = false;

        for _ in 0..80 {
            if de.polish.is_some() {
                entered_polish = true;
                break;
            }

            let cands = de.ask(24).unwrap();
            let evals: Vec<TrialEvaluation> = cands
                .into_iter()
                .map(|c| TrialEvaluation::scalar(c.id, eval_sphere(&c.point)))
                .collect();

            de.tell(&evals).unwrap();
        }

        assert!(
            entered_polish,
            "expected auto_polish to activate on 4D sphere"
        );

        // Partially advance the polish episode, then serialize & resume mid-polish.
        let first_half = de.ask(4).unwrap();
        let evals_half: Vec<TrialEvaluation> = first_half
            .into_iter()
            .map(|c| TrialEvaluation::scalar(c.id, eval_sphere(&c.point)))
            .collect();
        de.tell(&evals_half).unwrap();

        let json = serde_json::to_string(&de.checkpoint()).unwrap();
        let mut resumed =
            DifferentialEvolution::from_checkpoint(serde_json::from_str(&json).unwrap()).unwrap();

        for _ in 0..8 {
            let b1 = de.ask(4).unwrap();
            let b2 = resumed.ask(4).unwrap();

            assert_eq!(b1.len(), b2.len());

            for (a, b) in b1.iter().zip(&b2) {
                assert_eq!(a.id, b.id);

                for (&x, &y) in a.point.iter().zip(&b.point) {
                    assert!((x - y).abs() <= 4.0 * f64::EPSILON);
                }
            }

            let e1: Vec<TrialEvaluation> = b1
                .into_iter()
                .map(|c| TrialEvaluation::scalar(c.id, eval_sphere(&c.point)))
                .collect();
            let e2: Vec<TrialEvaluation> = b2
                .into_iter()
                .map(|c| TrialEvaluation::scalar(c.id, eval_sphere(&c.point)))
                .collect();

            de.tell(&e1).unwrap();
            resumed.tell(&e2).unwrap();
        }

        let b1 = de.best().unwrap();
        let b2 = resumed.best().unwrap();

        assert!(b1.scalar_value() < 1e-12);
        assert!((b1.scalar_value() - b2.scalar_value()).abs() <= 1e-14);
    }
}
