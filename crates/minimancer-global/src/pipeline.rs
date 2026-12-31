//! Hybrid Global-to-Local optimization pipeline composing an [`AskTellSolver`]
//! (synchronous or parallel over `cauldrun::WorkScheduler`) with automatic local
//! polish (`L-BFGS-B`, `BOBYQA`, or `Nelder-Mead`).

use alloc::vec::Vec;

use minimancer_core::{
    AskTellSolver, Bounds, DesignSpace, EvalBudget, Objective, OptimizationResult, Result,
    StopSignal, TerminationReason, TrialEvaluation, run_ask_tell_sync,
};
use minimancer_local::{
    Bobyqa, BobyqaOptions, LbfgsB, LbfgsBOptions, NelderMead, NelderMeadOptions,
};

/// Choice of local refinement stage executed after global screening.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LocalPolish {
    /// Disable local polish and return the global winner directly.
    None,
    /// Box-constrained `L-BFGS-B` polish (uses exact gradients when available, else central FD).
    LbfgsB(LbfgsBOptions),
    /// Derivative-free `BOBYQA` quadratic trust-region polish.
    Bobyqa(BobyqaOptions),
    /// Derivative-free adaptive `Nelder-Mead` simplex polish.
    NelderMead(NelderMeadOptions),
}

impl Default for LocalPolish {
    fn default() -> Self {
        Self::LbfgsB(LbfgsBOptions::default())
    }
}

/// Complete report from [`GlobalLocalPipeline`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipelineResult {
    /// Final winning design vector (snapped to [`DesignSpace`]).
    pub x: Vec<f64>,
    /// Final objective value at `x`.
    pub value: f64,
    /// Objective value found by the global stage before local polish.
    pub global_value: f64,
    /// Evaluations consumed by the global stage.
    pub global_evaluations: usize,
    /// Evaluations consumed by the local polish stage.
    pub local_evaluations: usize,
    /// Total evaluations (`global_evaluations + local_evaluations`).
    pub total_evaluations: usize,
    /// Final termination reason.
    pub termination: TerminationReason,
}

/// Composes global [`AskTellSolver`] exploration with automatic local refinement.
#[derive(Clone, Copy, Debug)]
pub struct GlobalLocalPipeline {
    /// Batch size requested from the global solver on each iteration.
    pub batch_size: usize,
    /// Budget allocated to the global screening stage.
    pub global_budget: EvalBudget,
    /// Local polish solver invoked on the best global incumbent.
    pub polish: LocalPolish,
}

impl GlobalLocalPipeline {
    /// Construct a pipeline with explicit batch size, global budget, and local polisher.
    #[must_use]
    pub const fn new(batch_size: usize, global_budget: EvalBudget, polish: LocalPolish) -> Self {
        Self {
            batch_size,
            global_budget,
            polish,
        }
    }

    /// Execute the global-to-local pipeline synchronously in pure `#![no_std] + alloc`.
    ///
    /// # Errors
    ///
    /// Propagates solver, domain, or objective evaluation errors.
    pub fn run_sync<G, P, S>(
        &self,
        global_solver: &mut G,
        space: &DesignSpace,
        problem: &P,
        stop: &S,
    ) -> Result<PipelineResult>
    where
        G: AskTellSolver,
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let best_opt = run_ask_tell_sync(
            global_solver,
            self.batch_size,
            self.global_budget,
            stop,
            |cand| match problem.eval(&cand.point) {
                Ok(val) => TrialEvaluation::scalar(cand.id, val),
                Err(_) => TrialEvaluation::failed(cand.id),
            },
        )?;

        self.finish_with_polish(best_opt, global_solver.evaluations(), space, problem, stop)
    }

    /// Execute the global stage in parallel across `cauldrun_scheduler::WorkScheduler`
    /// with deterministic index-ordered updates (bit-identical across 1 vs. N threads),
    /// followed by local polish on the winning incumbent.
    ///
    /// # Errors
    ///
    /// Propagates solver, domain, or objective evaluation errors.
    #[cfg(feature = "parallel")]
    pub fn run_parallel<G, P, S>(
        &self,
        global_solver: &mut G,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        priority: cauldrun_core::JobPriority,
        space: &DesignSpace,
        problem: &P,
        stop: &S,
    ) -> Result<PipelineResult>
    where
        G: AskTellSolver,
        P: Objective + Sync + ?Sized,
        S: StopSignal + Sync + ?Sized,
    {
        let best_opt = minimancer_core::run_ask_tell_parallel(
            global_solver,
            scheduler,
            priority,
            self.batch_size,
            self.global_budget,
            stop,
            |cand| match problem.eval(&cand.point) {
                Ok(val) => TrialEvaluation::scalar(cand.id, val),
                Err(_) => TrialEvaluation::failed(cand.id),
            },
        )?;

        self.finish_with_polish(best_opt, global_solver.evaluations(), space, problem, stop)
    }

    /// Execute the global stage in parallel across `cauldrun_scheduler::WorkScheduler`
    /// governed by a unified [`cauldrun_scheduler::ExecutionContext`] (`JobPriority`,
    /// `CancelToken`, `Deadline`, `PauseBarrier`, and `LaneCap`), followed by local
    /// polish honoring the same context.
    ///
    /// # Errors
    ///
    /// Propagates solver, domain, or objective evaluation errors.
    #[cfg(feature = "parallel")]
    pub fn run_parallel_with_context<G, P>(
        &self,
        global_solver: &mut G,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
        space: &DesignSpace,
        problem: &P,
    ) -> Result<PipelineResult>
    where
        G: AskTellSolver,
        P: Objective + Sync + ?Sized,
    {
        let best_opt = minimancer_core::run_ask_tell_parallel_with_context(
            global_solver,
            scheduler,
            ctx,
            self.batch_size,
            self.global_budget,
            |cand, _| match problem.eval(&cand.point) {
                Ok(val) => TrialEvaluation::scalar(cand.id, val),
                Err(_) => TrialEvaluation::failed(cand.id),
            },
        )?;

        self.finish_with_polish(
            best_opt,
            global_solver.evaluations(),
            space,
            problem,
            ctx.as_ref(),
        )
    }

    fn finish_with_polish<P, S>(
        &self,
        best_opt: Option<minimancer_core::BestSolution>,
        global_evaluations: usize,
        space: &DesignSpace,
        problem: &P,
        stop: &S,
    ) -> Result<PipelineResult>
    where
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let Some(global_best) = best_opt else {
            return Ok(PipelineResult {
                x: space.decode(&alloc::vec![0.5; space.dim()])?,
                value: f64::INFINITY,
                global_value: f64::INFINITY,
                global_evaluations,
                local_evaluations: 0,
                total_evaluations: global_evaluations,
                termination: TerminationReason::Cancelled,
            });
        };

        let global_val = global_best.scalar_value();
        let mut x_best = global_best.point.clone();
        let mut val_best = global_val;
        let mut local_evals = 0usize;
        let mut termination = global_best.termination;

        if stop.is_cancelled() {
            return Ok(PipelineResult {
                x: x_best,
                value: val_best,
                global_value: global_val,
                global_evaluations,
                local_evaluations: 0,
                total_evaluations: global_evaluations,
                termination: TerminationReason::Cancelled,
            });
        }

        let bounds = Bounds::from_design_space(space);
        let bounded = BoundedAdapter { problem, bounds };

        let local_res: Option<OptimizationResult> = match self.polish {
            LocalPolish::None => None,
            LocalPolish::LbfgsB(opts) => LbfgsB::new(opts).solve(&bounded, &x_best, stop).ok(),
            LocalPolish::Bobyqa(opts) => Bobyqa::new(opts).solve(&bounded, &x_best, stop).ok(),
            LocalPolish::NelderMead(opts) => {
                NelderMead::new(opts).solve(&bounded, &x_best, stop).ok()
            }
        };

        if let Some(mut res) = local_res {
            local_evals = res.evaluations;

            if space.has_discrete() {
                space.snap_into(&mut res.x)?;
                local_evals += 1;

                if let Ok(snapped_val) = problem.eval(&res.x)
                    && snapped_val < val_best
                {
                    x_best = res.x;
                    val_best = snapped_val;
                    termination = res.termination;
                }
            } else if res.value < val_best {
                x_best = res.x;
                val_best = res.value;
                termination = res.termination;
            }
        }

        Ok(PipelineResult {
            x: x_best,
            value: val_best,
            global_value: global_val,
            global_evaluations,
            local_evaluations: local_evals,
            total_evaluations: global_evaluations + local_evals,
            termination,
        })
    }
}

struct BoundedAdapter<'a, P: Objective + ?Sized> {
    problem: &'a P,
    bounds: Bounds,
}

impl<P: Objective + ?Sized> Objective for BoundedAdapter<'_, P> {
    fn dim(&self) -> usize {
        self.problem.dim()
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        self.problem.eval(x)
    }

    fn has_gradient(&self) -> bool {
        self.problem.has_gradient()
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        self.problem.eval_with_grad(x, grad_out)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}
