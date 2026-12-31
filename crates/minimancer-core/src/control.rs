//! Evaluation budgets, termination reasons, and cooperative cancellation/pause signals.

use core::sync::atomic::{AtomicBool, Ordering};

/// Resource limits controlling when an optimization loop terminates cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EvalBudget {
    /// Maximum total objective/residual evaluations (`None` = unlimited).
    pub max_evaluations: Option<usize>,
    /// Maximum solver iterations or generations (`None` = unlimited).
    pub max_iterations: Option<usize>,
    /// Maximum cumulative fidelity-weighted evaluation cost (`None` = unlimited).
    pub max_cost: Option<f64>,
    /// Early-stop target scalar objective value (`None` = disabled).
    pub target_value: Option<f64>,
}

impl EvalBudget {
    /// Construct a budget bounded by a maximum evaluation count.
    #[inline]
    #[must_use]
    pub const fn max_evaluations(max_evaluations: usize) -> Self {
        Self {
            max_evaluations: Some(max_evaluations),
            max_iterations: None,
            max_cost: None,
            target_value: None,
        }
    }

    /// Construct a budget bounded by a maximum iteration/generation count.
    #[inline]
    #[must_use]
    pub const fn max_iterations(max_iterations: usize) -> Self {
        Self {
            max_evaluations: None,
            max_iterations: Some(max_iterations),
            max_cost: None,
            target_value: None,
        }
    }

    /// Set a maximum evaluation count.
    #[inline]
    #[must_use]
    pub const fn with_max_evaluations(mut self, max_evaluations: usize) -> Self {
        self.max_evaluations = Some(max_evaluations);
        self
    }

    /// Set a maximum iteration/generation count.
    #[inline]
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = Some(max_iterations);
        self
    }

    /// Set a maximum cumulative fidelity cost.
    #[inline]
    #[must_use]
    pub const fn with_max_cost(mut self, max_cost: f64) -> Self {
        self.max_cost = Some(max_cost);
        self
    }

    /// Set an early-stop target objective value.
    #[inline]
    #[must_use]
    pub const fn with_target_value(mut self, target_value: f64) -> Self {
        self.target_value = Some(target_value);
        self
    }

    /// Check whether any evaluation/iteration/cost limit has been reached.
    #[inline]
    #[must_use]
    pub fn is_exhausted(&self, evaluations: usize, iterations: usize, total_cost: f64) -> bool {
        if let Some(limit) = self.max_evaluations
            && evaluations >= limit
        {
            return true;
        }

        if let Some(limit) = self.max_iterations
            && iterations >= limit
        {
            return true;
        }

        if let Some(limit) = self.max_cost
            && total_cost >= limit
        {
            return true;
        }

        false
    }

    /// Check whether a feasible scalar objective has reached `target_value`.
    #[inline]
    #[must_use]
    pub fn target_reached(&self, feasible: bool, value: f64) -> bool {
        if !feasible || !value.is_finite() {
            return false;
        }

        self.target_value.is_some_and(|target| value <= target)
    }
}

/// Reason why a solver stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TerminationReason {
    /// First-order KKT or optimality condition satisfied.
    Converged,
    /// Projected gradient norm fell below tolerance.
    GradientTolerance,
    /// Step size fell below tolerance.
    StepTolerance,
    /// Relative or absolute objective improvement fell below tolerance.
    ValueTolerance,
    /// User-specified target objective was reached.
    TargetReached,
    /// Evaluation, iteration, or cost budget was exhausted.
    BudgetExhausted,
    /// Cooperative cancellation was requested.
    Cancelled,
    /// Progress stalled without satisfying optimality tolerances.
    Stalled,
    /// Constraints were certified locally infeasible (e.g. by feasibility restoration).
    Infeasible,
    /// A numerical breakdown (e.g. non-finite or singular step) prevented further progress.
    NumericalFailure,
}

impl TerminationReason {
    /// Return `true` if termination represents a normal convergence or target hit.
    #[inline]
    #[must_use]
    pub const fn is_converged(self) -> bool {
        matches!(
            self,
            Self::Converged
                | Self::GradientTolerance
                | Self::StepTolerance
                | Self::ValueTolerance
                | Self::TargetReached
        )
    }
}

/// Cooperative cancellation and pause-barrier hook usable in both `#![no_std]`
/// and `cauldrun_scheduler` environments.
pub trait StopSignal {
    /// Return `true` if cancellation has been requested.
    fn is_cancelled(&self) -> bool;

    /// Block or yield while a pause barrier is active.
    #[inline]
    fn wait_if_paused(&self) {}
}

/// Zero-overhead [`StopSignal`] that never cancels or pauses.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoStop;

impl StopSignal for NoStop {
    #[inline]
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// Lock-free `#![no_std]` cancellation flag backed by [`AtomicBool`].
#[derive(Debug, Default)]
pub struct AtomicStop {
    cancelled: AtomicBool,
}

impl AtomicStop {
    /// Create a new non-cancelled signal.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
        }
    }

    /// Trigger cancellation for all observers holding a reference to this signal.
    #[inline]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Reset the cancellation flag to `false`.
    #[inline]
    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
    }
}

impl StopSignal for AtomicStop {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

impl<S: StopSignal + ?Sized> StopSignal for &S {
    #[inline]
    fn is_cancelled(&self) -> bool {
        (**self).is_cancelled()
    }

    #[inline]
    fn wait_if_paused(&self) {
        (**self).wait_if_paused();
    }
}

/// [`StopSignal`] adapter bridging `cauldrun_scheduler::CancelToken` and an
/// optional `cauldrun_scheduler::PauseBarrier`.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy)]
pub struct CauldrunControl<'a> {
    cancel: &'a cauldrun_scheduler::CancelToken,
    pause: Option<&'a cauldrun_scheduler::PauseBarrier>,
}

#[cfg(feature = "parallel")]
impl<'a> CauldrunControl<'a> {
    /// Wrap a `cauldrun` cancellation token without a pause barrier.
    #[inline]
    #[must_use]
    pub const fn new(cancel: &'a cauldrun_scheduler::CancelToken) -> Self {
        Self {
            cancel,
            pause: None,
        }
    }

    /// Attach a `cauldrun` pause barrier for interactive preemption.
    #[inline]
    #[must_use]
    pub const fn with_pause(mut self, pause: &'a cauldrun_scheduler::PauseBarrier) -> Self {
        self.pause = Some(pause);
        self
    }

    /// Borrow the underlying cancellation token.
    #[inline]
    #[must_use]
    pub const fn cancel_token(&self) -> &'a cauldrun_scheduler::CancelToken {
        self.cancel
    }

    /// Borrow the optional pause barrier.
    #[inline]
    #[must_use]
    pub const fn pause_barrier(&self) -> Option<&'a cauldrun_scheduler::PauseBarrier> {
        self.pause
    }

    /// Construct a [`CauldrunControl`] borrowing the cancellation token (including
    /// any attached deadline) and optional pause barrier of a `cauldrun`
    /// [`cauldrun_scheduler::ExecutionContext`].
    #[inline]
    #[must_use]
    pub fn from_execution_context(ctx: &'a cauldrun_scheduler::ExecutionContext) -> Self {
        Self {
            cancel: ctx.cancel_token(),
            pause: ctx.pause_barrier().map(alloc::sync::Arc::as_ref),
        }
    }
}

#[cfg(feature = "parallel")]
impl StopSignal for CauldrunControl<'_> {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    #[inline]
    fn wait_if_paused(&self) {
        if let Some(pause) = self.pause
            && pause.is_pause_requested()
        {
            let _guard = pause.enter_active();
        }
    }
}

#[cfg(feature = "parallel")]
impl StopSignal for cauldrun_scheduler::ExecutionContext {
    #[inline]
    fn is_cancelled(&self) -> bool {
        Self::is_cancelled(self)
    }

    #[inline]
    fn wait_if_paused(&self) {
        let _ = self.check_checkpoint();
    }
}

#[cfg(feature = "parallel")]
impl StopSignal for alloc::sync::Arc<cauldrun_scheduler::ExecutionContext> {
    #[inline]
    fn is_cancelled(&self) -> bool {
        (**self).is_cancelled()
    }

    #[inline]
    fn wait_if_paused(&self) {
        let _ = (**self).check_checkpoint();
    }
}

/// [`StopSignal`] adapter for solvers executing inside a `cauldrun` parallel
/// task (`WorkScheduler::race`, `try_for_each_short_circuit`, or `with_context`).
///
/// Combines `< 1 µs` lock-free scoped sibling-abort detection
/// (`cauldrun_scheduler::is_ambient_cancelled`) with cooperative cancellation,
/// deadline expiration, and `PauseBarrier` quiescing from an attached
/// [`cauldrun_scheduler::ExecutionContext`].
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Debug)]
pub struct CauldrunTaskStop<'a> {
    ctx: &'a cauldrun_scheduler::ExecutionContext,
}

#[cfg(feature = "parallel")]
impl<'a> CauldrunTaskStop<'a> {
    /// Wrap `ctx` for cooperative cancellation inside a `cauldrun` worker task.
    #[inline]
    #[must_use]
    pub const fn new(ctx: &'a cauldrun_scheduler::ExecutionContext) -> Self {
        Self { ctx }
    }

    /// Borrow the underlying [`cauldrun_scheduler::ExecutionContext`].
    #[inline]
    #[must_use]
    pub const fn execution_context(&self) -> &'a cauldrun_scheduler::ExecutionContext {
        self.ctx
    }
}

#[cfg(feature = "parallel")]
impl StopSignal for CauldrunTaskStop<'_> {
    #[inline]
    fn is_cancelled(&self) -> bool {
        cauldrun_scheduler::is_ambient_cancelled() || self.ctx.is_cancelled()
    }

    #[inline]
    fn wait_if_paused(&self) {
        if !cauldrun_scheduler::is_ambient_cancelled() {
            let _ = self.ctx.check_checkpoint();
        }
    }
}
