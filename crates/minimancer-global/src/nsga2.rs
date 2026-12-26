//! Multi-objective evolutionary Pareto optimizer (`NSGA-II`) with hard-constraint
//! feasibility-first domination, SBX crossover, polynomial mutation, exact 2D/3D
//! hypervolume indicator, and $R2$ indicator.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::acquisition::{ObjectiveSense, hypervolume_2d, hypervolume_3d};
use minimancer_core::{
    AskTellSolver, BestSolution, Candidate, CounterRng, DesignSpace, Error, Result,
    TerminationReason, TrialEvaluation, TrialStatus,
};

use crate::sampling::{InitSampling, generate_unit_samples};

#[cfg(feature = "serde")]
mod serde_f64_inf {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &f64, s: S) -> Result<S::Ok, S::Error> {
        if val.is_finite() {
            s.serialize_some(val)
        } else {
            s.serialize_none()
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::INFINITY))
    }
}

/// Configuration for [`Nsga2`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Nsga2Options {
    /// Number of minimized objectives (`>= 2`).
    pub num_objectives: usize,
    /// Population size `N` (even integer `>= 8`, default `80`).
    pub population_size: usize,
    /// Maximum size of the external non-dominated Pareto archive (`0` disables archiving,
    /// returning only the current parent population's front; default `1024`).
    pub max_archive_size: usize,
    /// SBX crossover probability $p_c \in [0, 1]$ (default `0.9`).
    pub crossover_prob: f64,
    /// SBX distribution index $\eta_c > 0$ (default `15.0`).
    pub crossover_eta: f64,
    /// Polynomial mutation probability per gene (`None` uses `1.0 / dim`).
    pub mutation_prob: Option<f64>,
    /// Polynomial mutation distribution index $\eta_m > 0$ (default `20.0`).
    pub mutation_eta: f64,
    /// Initial population DOE sampler (default [`InitSampling::OwenSobol`]).
    pub init_sampling: InitSampling,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for Nsga2Options {
    fn default() -> Self {
        Self {
            num_objectives: 2,
            population_size: 80,
            max_archive_size: 1024,
            crossover_prob: 0.9,
            crossover_eta: 15.0,
            mutation_prob: None,
            mutation_eta: 20.0,
            init_sampling: InitSampling::OwenSobol,
            seed: 42,
        }
    }
}

/// One evaluated solution stored in the [`Nsga2`] population or Pareto front.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ParetoIndividual {
    /// Physical coordinates decoded through [`DesignSpace`].
    pub point: Vec<f64>,
    /// Normalized coordinates in `[0, 1]^d`.
    pub unit_point: Vec<f64>,
    /// Evaluated objective vector (all minimized).
    pub objectives: Vec<f64>,
    /// Total positive constraint violation $\sum_j \max(0, g_j(x))$.
    #[cfg_attr(feature = "serde", serde(with = "serde_f64_inf"))]
    pub constraint_violation: f64,
    /// Whether all hard constraints are satisfied (`constraint_violation == 0`).
    pub feasible: bool,
    /// Non-dominated front rank (`0` = Pareto optimal front).
    pub rank: usize,
    /// NSGA-II crowding distance inside its front (`f64::INFINITY` for extremes).
    #[cfg_attr(feature = "serde", serde(with = "serde_f64_inf"))]
    pub crowding_distance: f64,
}

/// Complete serializable checkpoint of [`Nsga2`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Nsga2Checkpoint {
    space: DesignSpace,
    options: Nsga2Options,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    parents: Vec<ParetoIndividual>,
    offspring: Vec<ParetoIndividual>,
    archive: Vec<ParetoIndividual>,
    pending: Vec<Candidate>,
}

/// Constrained `NSGA-II` multi-objective evolutionary optimizer with
/// feasibility-first constrained domination and exact hypervolume / $R2$ quality metrics.
#[derive(Clone, Debug)]
pub struct Nsga2 {
    space: DesignSpace,
    options: Nsga2Options,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    parents: Vec<ParetoIndividual>,
    offspring: Vec<ParetoIndividual>,
    archive: Vec<ParetoIndividual>,
    pending: Vec<Candidate>,
}

impl Nsga2 {
    /// Construct a new [`Nsga2`] optimizer over `space`.
    ///
    /// # Errors
    ///
    /// Rejects `num_objectives < 2`, `population_size < 4`, or invalid SBX/PM parameters.
    pub fn new(space: DesignSpace, options: Nsga2Options) -> Result<Self> {
        if options.num_objectives < 2 {
            return Err(Error::InvalidParameter(
                "NSGA-II requires num_objectives >= 2",
            ));
        }

        if options.population_size < 4 {
            return Err(Error::InvalidParameter(
                "NSGA-II requires population_size >= 4",
            ));
        }

        if !options.crossover_prob.is_finite()
            || !(0.0..=1.0).contains(&options.crossover_prob)
            || !options.crossover_eta.is_finite()
            || options.crossover_eta <= 0.0
            || !options.mutation_eta.is_finite()
            || options.mutation_eta <= 0.0
        {
            return Err(Error::InvalidParameter(
                "invalid NSGA-II crossover or mutation parameters",
            ));
        }

        let pop_size = options.population_size;
        let init_queue = generate_unit_samples(
            options.init_sampling,
            pop_size,
            space.dim(),
            options.seed.wrapping_add(1),
        )?;

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            init_queue,
            parents: Vec::with_capacity(pop_size),
            offspring: Vec::with_capacity(pop_size),
            archive: Vec::new(),
            pending: Vec::new(),
        })
    }

    /// Return the current non-dominated feasible Pareto front (incorporating the
    /// external Pareto archive when `max_archive_size > 0`), or the least-violating
    /// rank-0 solutions if no feasible point has been found yet.
    #[must_use]
    pub fn pareto_front(&self) -> Vec<ParetoIndividual> {
        if self.options.max_archive_size > 0 && !self.archive.is_empty() {
            let mut front = self.archive.clone();
            front.sort_by(|a, b| a.objectives[0].total_cmp(&b.objectives[0]));
            return front;
        }

        let mut front: Vec<ParetoIndividual> = self
            .parents
            .iter()
            .filter(|ind| ind.rank == 0 && ind.feasible)
            .cloned()
            .collect();

        if front.is_empty() {
            front = self
                .parents
                .iter()
                .filter(|ind| ind.rank == 0)
                .cloned()
                .collect();
        }

        front.sort_by(|a, b| a.objectives[0].total_cmp(&b.objectives[0]));
        front
    }

    fn update_archive_with_front(&mut self, candidates: &[ParetoIndividual]) {
        let cap = self.options.max_archive_size;

        if cap == 0 {
            return;
        }

        let mut changed = false;

        for cand in candidates {
            if !cand.feasible {
                continue;
            }

            let mut dominated_or_dup = false;

            for existing in &self.archive {
                if constrained_dominates(existing, cand)
                    || existing
                        .objectives
                        .iter()
                        .zip(&cand.objectives)
                        .all(|(&a, &b)| (a - b).abs() <= 1e-12)
                {
                    dominated_or_dup = true;
                    break;
                }
            }

            if dominated_or_dup {
                continue;
            }

            self.archive
                .retain(|existing| !constrained_dominates(cand, existing));

            let mut item = cand.clone();
            item.rank = 0;
            self.archive.push(item);
            changed = true;
        }

        if changed && self.archive.len() > cap {
            let indices: Vec<usize> = (0..self.archive.len()).collect();
            assign_crowding_distance(&mut self.archive, &indices, self.options.num_objectives);
            self.archive
                .sort_by(|a, b| b.crowding_distance.total_cmp(&a.crowding_distance));
            self.archive.truncate(cap);
        }
    }

    /// Borrow the entire current parent population.
    #[inline]
    #[must_use]
    pub fn population(&self) -> &[ParetoIndividual] {
        &self.parents
    }

    /// Compute the exact 2D or 3D dominated hypervolume of the current feasible
    /// Pareto front with respect to `reference` (all objectives minimized).
    ///
    /// # Errors
    ///
    /// Rejects objective dimensions other than 2 or 3 or non-finite reference coordinates.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        let front = self.pareto_front();
        let pts: Vec<Vec<f64>> = front
            .iter()
            .filter(|ind| ind.feasible)
            .map(|ind| ind.objectives.clone())
            .collect();

        hypervolume_indicator(&pts, reference)
    }

    /// Compute the $R2$ Chebyshev indicator of the current feasible Pareto front
    /// relative to `utopia` and a uniform simplex weight set of `num_weights` vectors.
    ///
    /// # Errors
    ///
    /// Rejects mismatched `utopia` length or `num_weights == 0`.
    pub fn r2(&self, utopia: &[f64], num_weights: usize) -> Result<f64> {
        let front = self.pareto_front();
        let pts: Vec<Vec<f64>> = front
            .iter()
            .filter(|ind| ind.feasible)
            .map(|ind| ind.objectives.clone())
            .collect();

        r2_indicator(&pts, utopia, num_weights)
    }

    fn binary_tournament(&mut self) -> usize {
        let n = self.parents.len();
        let a = self.rng.next_usize(n);
        let b = self.rng.next_usize(n);

        let pa = &self.parents[a];
        let pb = &self.parents[b];

        if pa.rank < pb.rank {
            a
        } else if pb.rank < pa.rank {
            b
        } else if pa.crowding_distance > pb.crowding_distance {
            a
        } else if pb.crowding_distance > pa.crowding_distance {
            b
        } else if self.rng.next_f64() < 0.5 {
            a
        } else {
            b
        }
    }

    fn make_child_pair(&mut self) -> (Vec<f64>, Vec<f64>) {
        let p1 = self.binary_tournament();
        let p2 = self.binary_tournament();
        let d = self.space.dim();
        let mut c1 = self.parents[p1].unit_point.clone();
        let mut c2 = self.parents[p2].unit_point.clone();

        // Simulated Binary Crossover (SBX).
        if self.rng.next_f64() <= self.options.crossover_prob {
            let eta_c = self.options.crossover_eta;

            for j in 0..d {
                if self.rng.next_f64() <= 0.5 && (c1[j] - c2[j]).abs() > 1e-14 {
                    let y1 = c1[j].min(c2[j]);
                    let y2 = c1[j].max(c2[j]);
                    let rand = self.rng.next_f64();

                    let beta = 1.0 + (2.0 * y1) / (y2 - y1);
                    let alpha = 2.0 - beta.powf(-(eta_c + 1.0));
                    let beta_q = if rand <= 1.0 / alpha {
                        (rand * alpha).powf(1.0 / (eta_c + 1.0))
                    } else {
                        (1.0 / (2.0 - rand * alpha)).powf(1.0 / (eta_c + 1.0))
                    };
                    let child1 = (0.5 * ((y1 + y2) - beta_q * (y2 - y1))).clamp(0.0, 1.0);

                    let beta2 = 1.0 + (2.0 * (1.0 - y2)) / (y2 - y1);
                    let alpha2 = 2.0 - beta2.powf(-(eta_c + 1.0));
                    let beta_q2 = if rand <= 1.0 / alpha2 {
                        (rand * alpha2).powf(1.0 / (eta_c + 1.0))
                    } else {
                        (1.0 / (2.0 - rand * alpha2)).powf(1.0 / (eta_c + 1.0))
                    };
                    let child2 = (0.5 * ((y1 + y2) + beta_q2 * (y2 - y1))).clamp(0.0, 1.0);

                    if self.rng.next_f64() < 0.5 {
                        c1[j] = child1;
                        c2[j] = child2;
                    } else {
                        c1[j] = child2;
                        c2[j] = child1;
                    }
                }
            }
        }

        // Polynomial Mutation (PM).
        let p_mut = self.options.mutation_prob.unwrap_or(1.0 / (d as f64));
        let eta_m = self.options.mutation_eta;

        polynomial_mutate(&mut c1, p_mut, eta_m, &mut self.rng);
        polynomial_mutate(&mut c2, p_mut, eta_m, &mut self.rng);

        (c1, c2)
    }

    fn environmental_selection(&mut self) {
        let mut combined = Vec::with_capacity(self.parents.len() + self.offspring.len());
        combined.append(&mut self.parents);
        combined.append(&mut self.offspring);

        let fronts = fast_non_dominated_sort(&mut combined);
        let target = self.options.population_size;
        let mut next_parents = Vec::with_capacity(target);
        let mut rank0_archive_batch = Vec::new();

        for (front_rank, mut front) in fronts.into_iter().enumerate() {
            assign_crowding_distance(&mut combined, &front, self.options.num_objectives);

            if front_rank == 0 && self.options.max_archive_size > 0 {
                rank0_archive_batch.extend(front.iter().map(|&idx| combined[idx].clone()));
            }

            if next_parents.len() + front.len() <= target {
                for idx in front {
                    next_parents.push(combined[idx].clone());
                }
            } else {
                front.sort_by(|&a, &b| {
                    combined[b]
                        .crowding_distance
                        .total_cmp(&combined[a].crowding_distance)
                });
                let need = target - next_parents.len();

                for idx in front.into_iter().take(need) {
                    next_parents.push(combined[idx].clone());
                }

                break;
            }
        }

        self.parents = next_parents;

        if !rank0_archive_batch.is_empty() {
            self.update_archive_with_front(&rank0_archive_batch);
        }

        self.iterations += 1;
    }
}

impl AskTellSolver for Nsga2 {
    type Checkpoint = Nsga2Checkpoint;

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

        if out.len() == batch_size || self.parents.len() < 2 {
            return Ok(out);
        }

        while out.len() < batch_size {
            let (u1, u2) = self.make_child_pair();

            for unit in [u1, u2] {
                if out.len() >= batch_size {
                    break;
                }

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
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        let m = self.options.num_objectives;

        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|c| c.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let cand = self.pending.swap_remove(pos);

            self.evaluations += 1;

            let (objs, viol, feas) = if ev.status == TrialStatus::Ok && ev.objectives.len() == m {
                (
                    ev.objectives.clone(),
                    ev.total_constraint_violation(),
                    ev.is_feasible(),
                )
            } else {
                (vec![f64::INFINITY; m], f64::INFINITY, false)
            };

            let ind = ParetoIndividual {
                point: cand.point,
                unit_point: cand.unit_point,
                objectives: objs,
                constraint_violation: viol,
                feasible: feas,
                rank: usize::MAX,
                crowding_distance: 0.0,
            };

            if self.parents.len() < self.options.population_size {
                self.parents.push(ind);

                if self.parents.len() == self.options.population_size {
                    let fronts = fast_non_dominated_sort(&mut self.parents);

                    for front in fronts {
                        assign_crowding_distance(&mut self.parents, &front, m);
                    }
                }
            } else {
                self.offspring.push(ind);

                if self.offspring.len() >= self.options.population_size {
                    self.environmental_selection();
                }
            }
        }

        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        let front = self.pareto_front();
        let lead = front.first()?;

        Some(BestSolution {
            point: lead.point.clone(),
            unit_point: lead.unit_point.clone(),
            objectives: lead.objectives.clone(),
            constraint_violation: lead.constraint_violation,
            feasible: lead.feasible,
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
        Nsga2Checkpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            init_queue: self.init_queue.clone(),
            parents: self.parents.clone(),
            offspring: self.offspring.clone(),
            archive: self.archive.clone(),
            pending: self.pending.clone(),
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        if cp.options.num_objectives < 2 {
            return Err(Error::InvalidCheckpoint(
                "NSGA-II checkpoint has num_objectives < 2",
            ));
        }

        Ok(Self {
            space: cp.space,
            options: cp.options,
            rng: cp.rng,
            next_id: cp.next_id,
            evaluations: cp.evaluations,
            iterations: cp.iterations,
            init_queue: cp.init_queue,
            parents: cp.parents,
            offspring: cp.offspring,
            archive: cp.archive,
            pending: cp.pending,
        })
    }
}

/// Hard-constraint feasibility-first Pareto domination: returns `true` iff `a`
/// strictly constrained-dominates `b` (all objectives minimized).
#[inline]
#[must_use]
pub fn constrained_dominates(a: &ParetoIndividual, b: &ParetoIndividual) -> bool {
    match (a.feasible, b.feasible) {
        (true, false) => true,
        (false, true) => false,
        (false, false) => a.constraint_violation < b.constraint_violation,
        (true, true) => {
            let mut strictly_better = false;

            for (&fa, &fb) in a.objectives.iter().zip(b.objectives.iter()) {
                if fa > fb {
                    return false;
                }

                if fa < fb {
                    strictly_better = true;
                }
            }

            strictly_better
        }
    }
}

/// Return indices of non-dominated points (all objectives minimized).
#[must_use]
pub fn non_dominated_indices(points: &[Vec<f64>]) -> Vec<usize> {
    let n = points.len();
    let mut out = Vec::new();

    'outer: for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }

            let mut all_le = true;
            let mut any_lt = false;

            for (&fj, &fi) in points[j].iter().zip(points[i].iter()) {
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

        out.push(i);
    }

    out
}

/// Exact 2D or 3D dominated hypervolume indicator (all objectives minimized)
/// powered by `broomstick_stats::acquisition::{hypervolume_2d, hypervolume_3d}`.
///
/// # Errors
///
/// Rejects objective dimensions outside `{2, 3}`, mismatched point lengths, or
/// non-finite coordinates.
pub fn hypervolume_indicator(points: &[Vec<f64>], reference: &[f64]) -> Result<f64> {
    match reference.len() {
        2 => {
            let mut pts = Vec::with_capacity(points.len());

            for p in points {
                if p.len() != 2 {
                    return Err(Error::DimensionMismatch {
                        expected: 2,
                        actual: p.len(),
                    });
                }

                pts.push([p[0], p[1]]);
            }

            hypervolume_2d(
                &pts,
                [reference[0], reference[1]],
                [ObjectiveSense::Minimize; 2],
            )
            .map_err(|_| Error::NonFinite)
        }
        3 => {
            let mut pts = Vec::with_capacity(points.len());

            for p in points {
                if p.len() != 3 {
                    return Err(Error::DimensionMismatch {
                        expected: 3,
                        actual: p.len(),
                    });
                }

                pts.push([p[0], p[1], p[2]]);
            }

            hypervolume_3d(
                &pts,
                [reference[0], reference[1], reference[2]],
                [ObjectiveSense::Minimize; 3],
            )
            .map_err(|_| Error::NonFinite)
        }
        other => Err(Error::DimensionMismatch {
            expected: 2,
            actual: other,
        }),
    }
}

/// Chebyshev $R2$ quality indicator for arbitrary objective dimension $M \ge 2$
/// (lower is better; `0.0` if `utopia` is attained):
///
/// $$R2(A, W, z^*) = \frac{1}{|W|} \sum_{w \in W} \min_{a \in A} \max_{m=1..M} w_m |a_m - z^*_m|.$$
///
/// # Errors
///
/// Rejects empty `points`, `utopia.len() < 2`, `num_weights == 0`, or mismatched lengths.
pub fn r2_indicator(points: &[Vec<f64>], utopia: &[f64], num_weights: usize) -> Result<f64> {
    let m = utopia.len();

    if m < 2 || num_weights == 0 || points.is_empty() {
        return Err(Error::InvalidParameter(
            "R2 indicator requires >= 2 objectives, >= 1 weight, and non-empty points",
        ));
    }

    for p in points {
        if p.len() != m {
            return Err(Error::DimensionMismatch {
                expected: m,
                actual: p.len(),
            });
        }
    }

    // Generate deterministic simplex weight vectors.
    let weights = generate_simplex_weights(m, num_weights);
    let mut sum = 0.0_f64;

    for w in &weights {
        let mut best_tcheby = f64::INFINITY;

        for p in points {
            let mut val = 0.0_f64;

            for k in 0..m {
                let d = w[k] * (p[k] - utopia[k]).abs();

                if d > val {
                    val = d;
                }
            }

            if val < best_tcheby {
                best_tcheby = val;
            }
        }

        sum += best_tcheby;
    }

    Ok(sum / (weights.len() as f64))
}

fn generate_simplex_weights(m: usize, num_weights: usize) -> Vec<Vec<f64>> {
    if m == 2 {
        let n = num_weights.max(2);
        return (0..n)
            .map(|i| {
                let w0 = (i as f64) / ((n - 1) as f64);
                vec![w0, 1.0 - w0]
            })
            .collect();
    }

    // Deterministic Dirichlet(1,...,1) simplex projection via CounterRng.
    let mut rng = CounterRng::new(0x5232_5747_0001);
    let mut out = Vec::with_capacity(num_weights);

    for _ in 0..num_weights {
        let mut w = vec![0.0_f64; m];
        let mut s = 0.0_f64;

        for slot in &mut w {
            let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let e = -u.ln();
            *slot = e;
            s += e;
        }

        for slot in &mut w {
            *slot /= s;
        }

        out.push(w);
    }

    out
}

fn polynomial_mutate(u: &mut [f64], prob: f64, eta_m: f64, rng: &mut CounterRng) {
    for slot in u.iter_mut() {
        if rng.next_f64() > prob {
            continue;
        }

        let y = *slot;
        let delta1 = y;
        let delta2 = 1.0 - y;
        let rand = rng.next_f64();
        let mut_pow = 1.0 / (eta_m + 1.0);

        let delta_q = if rand < 0.5 {
            let xy = 1.0 - delta1;
            let val = 2.0 * rand + (1.0 - 2.0 * rand) * xy.powf(eta_m + 1.0);
            val.powf(mut_pow) - 1.0
        } else {
            let xy = 1.0 - delta2;
            let val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * xy.powf(eta_m + 1.0);
            1.0 - val.powf(mut_pow)
        };

        *slot = (y + delta_q).clamp(0.0, 1.0);
    }
}

fn fast_non_dominated_sort(pop: &mut [ParetoIndividual]) -> Vec<Vec<usize>> {
    let n = pop.len();
    let mut dominated_by: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut dom_count = vec![0usize; n];
    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut first_front = Vec::new();

    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }

            if constrained_dominates(&pop[p], &pop[q]) {
                dominated_by[p].push(q);
            } else if constrained_dominates(&pop[q], &pop[p]) {
                dom_count[p] += 1;
            }
        }

        if dom_count[p] == 0 {
            pop[p].rank = 0;
            first_front.push(p);
        }
    }

    let mut cur_rank = 0usize;
    let mut cur_front = first_front;

    while !cur_front.is_empty() {
        let mut next_front = Vec::new();

        for &p in &cur_front {
            for &q in &dominated_by[p] {
                dom_count[q] = dom_count[q].saturating_sub(1);

                if dom_count[q] == 0 {
                    pop[q].rank = cur_rank + 1;
                    next_front.push(q);
                }
            }
        }

        fronts.push(cur_front);
        cur_front = next_front;
        cur_rank += 1;
    }

    fronts
}

fn assign_crowding_distance(pop: &mut [ParetoIndividual], front: &[usize], m: usize) {
    for &idx in front {
        pop[idx].crowding_distance = 0.0;
    }

    if front.len() <= 2 {
        for &idx in front {
            pop[idx].crowding_distance = f64::INFINITY;
        }

        return;
    }

    let mut order = front.to_vec();

    for obj_k in 0..m {
        order.sort_by(|&a, &b| pop[a].objectives[obj_k].total_cmp(&pop[b].objectives[obj_k]));

        let f_min = pop[order[0]].objectives[obj_k];
        let f_max = pop[order[order.len() - 1]].objectives[obj_k];

        pop[order[0]].crowding_distance = f64::INFINITY;
        pop[order[order.len() - 1]].crowding_distance = f64::INFINITY;

        let span = f_max - f_min;

        if !span.is_finite() || span <= 1e-30 {
            continue;
        }

        // Penalize exact objective duplicates inside a front so diversity stays maximal.
        for i in 1..order.len() {
            let same = pop[order[i]]
                .objectives
                .iter()
                .zip(&pop[order[i - 1]].objectives)
                .all(|(&a, &b)| (a - b).abs() <= 1e-13);

            if same {
                pop[order[i]].crowding_distance = -1.0;
            }
        }

        for i in 1..(order.len() - 1) {
            let prev = pop[order[i - 1]].objectives[obj_k];
            let next = pop[order[i + 1]].objectives[obj_k];

            if pop[order[i]].crowding_distance.is_finite() && pop[order[i]].crowding_distance >= 0.0
            {
                pop[order[i]].crowding_distance += (next - prev) / span;
            }
        }
    }
}
