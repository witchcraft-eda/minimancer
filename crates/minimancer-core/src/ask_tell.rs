//! Batch Ask/Tell optimization protocol, results, checkpointing, and execution drivers.

use alloc::vec;
use alloc::vec::Vec;

use crate::{EvalBudget, Result, StopSignal, TerminationReason};

/// One candidate design point proposed by an [`AskTellSolver`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Candidate {
    /// Unique monotonic identifier pairing this proposal with its [`TrialEvaluation`].
    pub id: u64,
    /// Normalized coordinates in `[0, 1]^d`.
    pub unit_point: Vec<f64>,
    /// Physical coordinates decoded through [`crate::DesignSpace`].
    pub point: Vec<f64>,
    /// Fidelity level index (`0` for single-fidelity solvers).
    pub fidelity: usize,
}

/// Evaluation outcome status reported back to an [`AskTellSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrialStatus {
    /// Objective (and optional gradient/constraints) evaluated cleanly.
    Ok,
    /// Evaluation succeeded numerically, but domain-specific invariants were violated.
    Infeasible,
    /// Evaluation failed or diverged (e.g. simulator non-convergence).
    Failed,
}

/// Evaluation response for a previously proposed [`Candidate`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrialEvaluation {
    /// Matching [`Candidate::id`].
    pub id: u64,
    /// Evaluated objective values (length `1` for scalar, `>= 2` for multi-objective).
    pub objectives: Vec<f64>,
    /// Optional exact physical-space gradient $\nabla_x f(x)$ (length `dim`).
    pub gradient: Option<Vec<f64>>,
    /// Inequality constraint values $g_j(x) \le 0$ (empty if unconstrained).
    pub constraints: Vec<f64>,
    /// Fidelity tier at which the evaluation was performed.
    pub fidelity: usize,
    /// Positive relative cost charged against [`EvalBudget::max_cost`].
    pub cost: f64,
    /// Evaluation completion status.
    pub status: TrialStatus,
}

impl TrialEvaluation {
    /// Construct a clean scalar evaluation with unit cost.
    #[must_use]
    pub fn scalar(id: u64, value: f64) -> Self {
        let status = if value.is_finite() {
            TrialStatus::Ok
        } else {
            TrialStatus::Failed
        };

        Self {
            id,
            objectives: vec![value],
            gradient: None,
            constraints: Vec::new(),
            fidelity: 0,
            cost: 1.0,
            status,
        }
    }

    /// Construct a scalar evaluation paired with an exact gradient.
    #[must_use]
    pub fn with_gradient(id: u64, value: f64, gradient: Vec<f64>) -> Self {
        let ok = value.is_finite() && gradient.iter().all(|g| g.is_finite());

        Self {
            id,
            objectives: vec![value],
            gradient: Some(gradient),
            constraints: Vec::new(),
            fidelity: 0,
            cost: 1.0,
            status: if ok {
                TrialStatus::Ok
            } else {
                TrialStatus::Failed
            },
        }
    }

    /// Construct a constrained scalar evaluation (`constraints[j] <= 0` is feasible).
    #[must_use]
    pub fn with_constraints(id: u64, value: f64, constraints: Vec<f64>) -> Self {
        let ok = value.is_finite() && constraints.iter().all(|c| c.is_finite());

        Self {
            id,
            objectives: vec![value],
            gradient: None,
            constraints,
            fidelity: 0,
            cost: 1.0,
            status: if ok {
                TrialStatus::Ok
            } else {
                TrialStatus::Failed
            },
        }
    }

    /// Construct a multi-objective evaluation with optional constraints (`g <= 0`).
    #[must_use]
    pub fn multi_objective(id: u64, objectives: Vec<f64>, constraints: Vec<f64>) -> Self {
        let ok = !objectives.is_empty()
            && objectives.iter().all(|v| v.is_finite())
            && constraints.iter().all(|c| c.is_finite());

        Self {
            id,
            objectives,
            gradient: None,
            constraints,
            fidelity: 0,
            cost: 1.0,
            status: if ok {
                TrialStatus::Ok
            } else {
                TrialStatus::Failed
            },
        }
    }

    /// Construct a failed trial evaluation (e.g. simulator divergence).
    #[must_use]
    pub const fn failed(id: u64) -> Self {
        Self {
            id,
            objectives: Vec::new(),
            gradient: None,
            constraints: Vec::new(),
            fidelity: 0,
            cost: 1.0,
            status: TrialStatus::Failed,
        }
    }

    /// Tag this evaluation with a fidelity level and relative cost.
    #[inline]
    #[must_use]
    pub const fn with_fidelity(mut self, fidelity: usize, cost: f64) -> Self {
        self.fidelity = fidelity;
        self.cost = cost;
        self
    }

    /// Compute total positive constraint violation $\sum_j \max(0, g_j(x))$.
    #[inline]
    #[must_use]
    pub fn total_constraint_violation(&self) -> f64 {
        let mut sum = 0.0_f64;

        for &g in &self.constraints {
            if g > 0.0 {
                sum += g;
            }
        }

        sum
    }

    /// Return `true` when `status == TrialStatus::Ok` and all constraints satisfy `g_j <= 0`.
    #[inline]
    #[must_use]
    pub fn is_feasible(&self) -> bool {
        self.status == TrialStatus::Ok && self.constraints.iter().all(|&g| g <= 0.0)
    }
}

/// Best incumbent solution tracked by an [`AskTellSolver`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BestSolution {
    /// Physical coordinates of the best incumbent.
    pub point: Vec<f64>,
    /// Normalized `[0, 1]^d` coordinates of the best incumbent.
    pub unit_point: Vec<f64>,
    /// Objective value(s) at `point`.
    pub objectives: Vec<f64>,
    /// Total positive inequality violation $\sum_j \max(0, g_j(x))$.
    pub constraint_violation: f64,
    /// Whether all constraints are satisfied (`constraint_violation == 0`).
    pub feasible: bool,
    /// Total evaluations completed so far.
    pub evaluations: usize,
    /// Total solver iterations or generations completed so far.
    pub iterations: usize,
    /// Cumulative fidelity-weighted cost consumed so far.
    pub total_cost: f64,
    /// Final or current termination status.
    pub termination: TerminationReason,
}

impl BestSolution {
    /// Return the primary scalar objective (`objectives[0]`), or `f64::INFINITY` if empty.
    #[inline]
    #[must_use]
    pub fn scalar_value(&self) -> f64 {
        self.objectives.first().copied().unwrap_or(f64::INFINITY)
    }
}

/// Summary returned by single-shot local or pipeline optimizers.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptimizationResult {
    /// Optimal decision vector $x^*$.
    pub x: Vec<f64>,
    /// Objective value $f(x^*)$ (or $\frac{1}{2} \|r(x^*)\|_2^2$ for least squares).
    pub value: f64,
    /// Projected gradient or KKT dual residual infinity norm at `x`.
    pub grad_norm: f64,
    /// Maximum constraint violation at `x` (`0.0` for unconstrained problems).
    pub constraint_violation: f64,
    /// Number of objective / residual evaluations performed.
    pub evaluations: usize,
    /// Number of gradient / Jacobian evaluations performed.
    pub gradient_evaluations: usize,
    /// Number of solver iterations completed.
    pub iterations: usize,
    /// Reason the solver terminated.
    pub termination: TerminationReason,
}

/// Transport-agnostic batch Ask/Tell optimization protocol.
///
/// Decouples solver mathematics from evaluation execution so callers can run
/// synchronously in `#![no_std]`, in parallel across `cauldrun::WorkScheduler`,
/// on batched GPU kernels, or asynchronously over distributed workers, while
/// preserving deterministic replay and `serde` checkpoint/resume.
pub trait AskTellSolver {
    /// Serializable snapshot capturing the entire internal state of the solver.
    type Checkpoint: Clone;

    /// Propose up to `batch_size` candidate points for evaluation.
    ///
    /// # Errors
    ///
    /// Returns an error if `batch_size == 0` or internal candidate generation fails.
    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>>;

    /// Report completed [`TrialEvaluation`]s back to the solver.
    ///
    /// # Errors
    ///
    /// Rejects unknown candidate IDs or malformed objective/constraint dimensions.
    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()>;

    /// Return the best incumbent solution observed so far, if any.
    fn best(&self) -> Option<BestSolution>;

    /// Total number of evaluated trials reported via [`Self::tell`].
    fn evaluations(&self) -> usize;

    /// Total number of solver iterations or generations completed.
    fn iterations(&self) -> usize;

    /// Cumulative fidelity-weighted cost reported so far.
    #[inline]
    fn total_cost(&self) -> f64 {
        self.evaluations() as f64
    }

    /// Whether the solver has reached an internal stopping condition.
    fn is_finished(&self) -> bool;

    /// Current internal termination reason, if finished.
    fn termination_reason(&self) -> Option<TerminationReason>;

    /// Capture a deterministic checkpoint of the solver's full internal state.
    fn checkpoint(&self) -> Self::Checkpoint;

    /// Restore a solver from a previously captured checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidCheckpoint`] if the checkpoint fails validation.
    fn from_checkpoint(checkpoint: Self::Checkpoint) -> Result<Self>
    where
        Self: Sized;
}

/// Drive any [`AskTellSolver`] synchronously in pure `#![no_std] + alloc`,
/// enforcing `budget` and cooperative `stop` checks between batches and trials.
///
/// # Errors
///
/// Propagates solver `ask`/`tell` errors or returns [`crate::Error::InvalidParameter`]
/// when `batch_size == 0`.
pub fn run_ask_tell_sync<S, E, F>(
    solver: &mut S,
    batch_size: usize,
    budget: EvalBudget,
    stop: &E,
    mut evaluate: F,
) -> Result<Option<BestSolution>>
where
    S: AskTellSolver,
    E: StopSignal + ?Sized,
    F: FnMut(&Candidate) -> TrialEvaluation,
{
    if batch_size == 0 {
        return Err(crate::Error::InvalidParameter(
            "ask/tell batch_size must be >= 1",
        ));
    }

    let mut final_reason = None;

    while !solver.is_finished() {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            final_reason = Some(TerminationReason::Cancelled);
            break;
        }

        if budget.is_exhausted(
            solver.evaluations(),
            solver.iterations(),
            solver.total_cost(),
        ) {
            final_reason = Some(TerminationReason::BudgetExhausted);
            break;
        }

        if let Some(best) = solver.best()
            && budget.target_reached(best.feasible, best.scalar_value())
        {
            final_reason = Some(TerminationReason::TargetReached);
            break;
        }

        let remaining_evals = budget
            .max_evaluations
            .map(|limit| limit.saturating_sub(solver.evaluations()));
        let req_batch = remaining_evals.map_or(batch_size, |rem| batch_size.min(rem));

        if req_batch == 0 {
            final_reason = Some(TerminationReason::BudgetExhausted);
            break;
        }

        let candidates = solver.ask(req_batch)?;

        if candidates.is_empty() {
            break;
        }

        let mut evals = Vec::with_capacity(candidates.len());
        let mut cancelled_mid_batch = false;

        for cand in &candidates {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                cancelled_mid_batch = true;
                break;
            }

            evals.push(evaluate(cand));
        }

        if !evals.is_empty() {
            solver.tell(&evals)?;
        }

        if cancelled_mid_batch {
            final_reason = Some(TerminationReason::Cancelled);
            break;
        }
    }

    Ok(solver.best().map(|mut best| {
        if let Some(reason) = final_reason.or_else(|| solver.termination_reason()) {
            best.termination = reason;
        }

        best
    }))
}

/// Drive any [`AskTellSolver`] in parallel across `cauldrun_scheduler::WorkScheduler`,
/// evaluating each proposed batch with deterministic index ordering before calling `tell`.
///
/// Because `WorkScheduler::par_map_indexed` preserves candidate order deterministically,
/// seeded solvers produce bit-identical trajectories across 1 vs. N worker threads.
///
/// # Errors
///
/// Propagates solver `ask`/`tell` errors or returns [`crate::Error::InvalidParameter`]
/// when `batch_size == 0`.
#[cfg(feature = "parallel")]
pub fn run_ask_tell_parallel<S, E, F>(
    solver: &mut S,
    scheduler: &cauldrun_scheduler::WorkScheduler,
    priority: cauldrun_core::JobPriority,
    batch_size: usize,
    budget: EvalBudget,
    stop: &E,
    evaluate: F,
) -> Result<Option<BestSolution>>
where
    S: AskTellSolver,
    E: StopSignal + Sync + ?Sized,
    F: Fn(&Candidate) -> TrialEvaluation + Sync,
{
    if batch_size == 0 {
        return Err(crate::Error::InvalidParameter(
            "ask/tell batch_size must be >= 1",
        ));
    }

    let mut final_reason = None;

    while !solver.is_finished() {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            final_reason = Some(TerminationReason::Cancelled);
            break;
        }

        if budget.is_exhausted(
            solver.evaluations(),
            solver.iterations(),
            solver.total_cost(),
        ) {
            final_reason = Some(TerminationReason::BudgetExhausted);
            break;
        }

        if let Some(best) = solver.best()
            && budget.target_reached(best.feasible, best.scalar_value())
        {
            final_reason = Some(TerminationReason::TargetReached);
            break;
        }

        let remaining_evals = budget
            .max_evaluations
            .map(|limit| limit.saturating_sub(solver.evaluations()));
        let req_batch = remaining_evals.map_or(batch_size, |rem| batch_size.min(rem));

        if req_batch == 0 {
            final_reason = Some(TerminationReason::BudgetExhausted);
            break;
        }

        let candidates = solver.ask(req_batch)?;

        if candidates.is_empty() {
            break;
        }

        let evals = scheduler.par_map_indexed(candidates.len(), priority, |idx, _| {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                TrialEvaluation::failed(candidates[idx].id)
            } else {
                evaluate(&candidates[idx])
            }
        });

        if stop.is_cancelled() {
            let valid: Vec<TrialEvaluation> = evals
                .into_iter()
                .filter(|e| e.status != TrialStatus::Failed || !e.objectives.is_empty())
                .collect();

            if !valid.is_empty() {
                solver.tell(&valid)?;
            }

            final_reason = Some(TerminationReason::Cancelled);
            break;
        }

        solver.tell(&evals)?;
    }

    Ok(solver.best().map(|mut best| {
        if let Some(reason) = final_reason.or_else(|| solver.termination_reason()) {
            best.termination = reason;
        }

        best
    }))
}

/// Drive any [`AskTellSolver`] in parallel across `cauldrun_scheduler::WorkScheduler`
/// governed by a unified [`cauldrun_scheduler::ExecutionContext`].
///
/// Propagates `JobPriority`, cooperative `CancelToken`, `Deadline`, `PauseBarrier`,
/// `MemoryBudget`, and `LaneCap` into every parallel candidate batch via
/// `scheduler.with_context(ctx)` while preserving canonical candidate ordering
/// for deterministic seeded replay across 1 vs. N lanes.
///
/// # Errors
///
/// Propagates solver `ask`/`tell` errors or returns [`crate::Error::InvalidParameter`]
/// when `batch_size == 0`.
#[cfg(feature = "parallel")]
pub fn run_ask_tell_parallel_with_context<S, F>(
    solver: &mut S,
    scheduler: &cauldrun_scheduler::WorkScheduler,
    ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
    batch_size: usize,
    budget: EvalBudget,
    evaluate: F,
) -> Result<Option<BestSolution>>
where
    S: AskTellSolver,
    F: Fn(&Candidate, &mut cauldrun_scheduler::TaskContext<'_>) -> TrialEvaluation + Sync,
{
    if batch_size == 0 {
        return Err(crate::Error::InvalidParameter(
            "ask/tell batch_size must be >= 1",
        ));
    }

    let mut final_reason = None;

    while !solver.is_finished() {
        if ctx.check_checkpoint().is_err() {
            final_reason = Some(TerminationReason::Cancelled);
            break;
        }

        if budget.is_exhausted(
            solver.evaluations(),
            solver.iterations(),
            solver.total_cost(),
        ) {
            final_reason = Some(TerminationReason::BudgetExhausted);
            break;
        }

        if let Some(best) = solver.best()
            && budget.target_reached(best.feasible, best.scalar_value())
        {
            final_reason = Some(TerminationReason::TargetReached);
            break;
        }

        let remaining_evals = budget
            .max_evaluations
            .map(|limit| limit.saturating_sub(solver.evaluations()));
        let req_batch = remaining_evals.map_or(batch_size, |rem| batch_size.min(rem));

        if req_batch == 0 {
            final_reason = Some(TerminationReason::BudgetExhausted);
            break;
        }

        let candidates = solver.ask(req_batch)?;

        if candidates.is_empty() {
            break;
        }

        let batch_res =
            scheduler
                .with_context(ctx)
                .grain(1)
                .map_index(candidates.len(), |idx, task_ctx| {
                    if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                        return TrialEvaluation::failed(candidates[idx].id);
                    }

                    evaluate(&candidates[idx], task_ctx)
                });

        match batch_res {
            Ok(evals) => {
                if ctx.is_cancelled() {
                    let valid: Vec<TrialEvaluation> = evals
                        .into_iter()
                        .filter(|e| e.status != TrialStatus::Failed || !e.objectives.is_empty())
                        .collect();

                    if !valid.is_empty() {
                        solver.tell(&valid)?;
                    }

                    final_reason = Some(TerminationReason::Cancelled);
                    break;
                }

                solver.tell(&evals)?;
            }
            Err(_) => {
                final_reason = Some(TerminationReason::Cancelled);
                break;
            }
        }
    }

    Ok(solver.best().map(|mut best| {
        if let Some(reason) = final_reason.or_else(|| solver.termination_reason()) {
            best.termination = reason;
        }

        best
    }))
}

/// Speculatively evaluate `candidates` in parallel under `ctx` using
/// `WorkScheduler::race`, returning the first `(candidate_index, TrialEvaluation)`
/// that satisfies `predicate` and aborting all sibling evaluations in `< 1 µs`.
///
/// Inside `evaluate`, callers should poll `task_ctx.is_cancelled()` (or pass
/// [`crate::CauldrunTaskStop`] into inner local solvers) so losing sibling tasks
/// exit immediately once a winner claims the race or `ctx` cancels/expires.
#[cfg(feature = "parallel")]
pub fn race_candidates_with_context<F, P>(
    candidates: &[Candidate],
    scheduler: &cauldrun_scheduler::WorkScheduler,
    ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
    evaluate: F,
    predicate: P,
) -> Option<(usize, TrialEvaluation)>
where
    F: Fn(&Candidate, &mut cauldrun_scheduler::TaskContext<'_>) -> TrialEvaluation + Sync,
    P: Fn(&TrialEvaluation) -> bool + Sync,
{
    if candidates.is_empty() || ctx.check_checkpoint().is_err() {
        return None;
    }

    scheduler
        .with_context(ctx)
        .grain(1)
        .race(candidates.len(), |idx, task_ctx| {
            if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                return None;
            }

            let eval = evaluate(&candidates[idx], task_ctx);

            if predicate(&eval) { Some(eval) } else { None }
        })
}

/// Drive any [`AskTellSolver`] asynchronously across `num_workers` concurrent
/// threads without batch barriers (straggler-free execution!).
///
/// Immediately dispatches a fresh pending-aware trial via `solver.ask(1)` the
/// instant ANY worker finishes and reports its [`TrialEvaluation`] via
/// `solver.tell(&[eval])`, keeping all workers continuously saturated even
/// under heavy heterogeneous evaluation latencies.
///
/// # Errors
///
/// Propagates solver `ask`/`tell` errors or returns [`crate::Error::InvalidParameter`]
/// when `num_workers == 0`.
#[cfg(feature = "std")]
pub fn run_ask_tell_async<S, E, F>(
    solver: &mut S,
    num_workers: usize,
    budget: EvalBudget,
    stop: &E,
    evaluate: F,
) -> Result<Option<BestSolution>>
where
    S: AskTellSolver,
    E: StopSignal + Sync + ?Sized,
    F: Fn(&Candidate) -> TrialEvaluation + Sync,
{
    if num_workers == 0 {
        return Err(crate::Error::InvalidParameter(
            "async num_workers must be >= 1",
        ));
    }

    let mut final_reason = None;
    let mut dispatched_total = solver.evaluations();

    std::thread::scope(|scope| -> Result<()> {
        let (done_tx, done_rx) = std::sync::mpsc::channel::<(usize, TrialEvaluation)>();
        let mut job_txs: Vec<Option<std::sync::mpsc::Sender<Candidate>>> =
            Vec::with_capacity(num_workers);

        for worker_id in 0..num_workers {
            let (jtx, jrx) = std::sync::mpsc::channel::<Candidate>();
            let dtx = done_tx.clone();
            let eval_ref = &evaluate;

            scope.spawn(move || {
                while let Ok(cand) = jrx.recv() {
                    stop.wait_if_paused();

                    let ev = if stop.is_cancelled() {
                        TrialEvaluation::failed(cand.id)
                    } else {
                        eval_ref(&cand)
                    };

                    if dtx.send((worker_id, ev)).is_err() {
                        break;
                    }
                }
            });

            job_txs.push(Some(jtx));
        }

        drop(done_tx);

        let mut in_flight = 0_usize;

        // Helper closure-equivalent loop to saturate idle workers immediately.
        let mut idle_workers: Vec<usize> = (0..num_workers).rev().collect();

        let can_dispatch = |solver: &S, dispatched: usize| -> bool {
            if solver.is_finished() || stop.is_cancelled() {
                return false;
            }

            if budget.is_exhausted(
                solver.evaluations(),
                solver.iterations(),
                solver.total_cost(),
            ) {
                return false;
            }

            if let Some(limit) = budget.max_evaluations
                && dispatched >= limit
            {
                return false;
            }

            if let Some(best) = solver.best()
                && budget.target_reached(best.feasible, best.scalar_value())
            {
                return false;
            }

            true
        };

        // Initial fill: issue pending-aware 1-at-a-time proposals so every worker
        // immediately conditions on all previously dispatched in-flight trials!
        while let Some(worker_id) = idle_workers.pop() {
            stop.wait_if_paused();

            if !can_dispatch(solver, dispatched_total) {
                idle_workers.push(worker_id);
                break;
            }

            let cands = solver.ask(1)?;

            let Some(cand) = cands.into_iter().next() else {
                idle_workers.push(worker_id);
                break;
            };

            if let Some(ref tx) = job_txs[worker_id]
                && tx.send(cand).is_ok()
            {
                in_flight += 1;
                dispatched_total += 1;
            }
        }

        // Event-driven straggler-free completion + immediate re-dispatch loop!
        while in_flight > 0 {
            let Ok((worker_id, ev)) = done_rx.recv() else {
                break;
            };

            in_flight -= 1;

            let was_cancelled = stop.is_cancelled();

            if !was_cancelled || ev.status != TrialStatus::Failed || !ev.objectives.is_empty() {
                solver.tell(&[ev])?;
            }

            if was_cancelled {
                final_reason = Some(TerminationReason::Cancelled);
                continue;
            }

            if let Some(best) = solver.best()
                && budget.target_reached(best.feasible, best.scalar_value())
            {
                final_reason = Some(TerminationReason::TargetReached);
                continue;
            }

            if budget.is_exhausted(
                solver.evaluations(),
                solver.iterations(),
                solver.total_cost(),
            ) {
                final_reason = Some(TerminationReason::BudgetExhausted);
                continue;
            }

            if can_dispatch(solver, dispatched_total) {
                let cands = solver.ask(1)?;

                if let Some(cand) = cands.into_iter().next()
                    && let Some(ref tx) = job_txs[worker_id]
                    && tx.send(cand).is_ok()
                {
                    in_flight += 1;
                    dispatched_total += 1;
                }
            }
        }

        // Close worker channels cleanly so scoped threads join immediately.
        for slot in &mut job_txs {
            *slot = None;
        }

        Ok(())
    })?;

    if final_reason.is_none() {
        if stop.is_cancelled() {
            final_reason = Some(TerminationReason::Cancelled);
        } else if budget.is_exhausted(
            solver.evaluations(),
            solver.iterations(),
            solver.total_cost(),
        ) {
            final_reason = Some(TerminationReason::BudgetExhausted);
        }
    }

    Ok(solver.best().map(|mut best| {
        if let Some(reason) = final_reason.or_else(|| solver.termination_reason()) {
            best.termination = reason;
        }

        best
    }))
}
