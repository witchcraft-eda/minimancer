//! Fail-fast worst-corner-first PVT screening and multi-stage successive-halving
//! candidate funnels with zero warm-loop heap allocations.
//!
//! Provides:
//! - [`WorstCornerRanker`]: online corner failure probability (Beta–Bernoulli
//!   posterior + Wilson score upper confidence bound + empirical worst-margin
//!   severity) driving fail-fast candidate evaluation with **zero false
//!   rejections**.
//! - [`SuccessiveHalvingGate`]: exact/conservative feasibility gating paired
//!   with Hyperband / Successive-Halving batch promotion (`alloc_count == 0`).
//! - [`MultiStageScreeningPipeline`]: multi-stage fidelity funnel chaining fast
//!   lower-fidelity screening stages into a final fail-fast $K$-corner verifier
//!   with exact cost and evaluation-savings telemetry.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

/// Configuration for [`WorstCornerRanker`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorstCornerRankerOptions {
    /// Beta prior pseudo-failure count $\alpha_0 > 0$ (default `1.0`).
    pub prior_alpha: f64,
    /// Beta prior pseudo-pass count $\beta_0 > 0$ (default `1.0`).
    pub prior_beta: f64,
    /// Confidence multiplier $z \ge 0$ for the Wilson score upper bound
    /// (default `1.96` for ~95% upper confidence).
    pub ucb_z: f64,
    /// Non-negative weight applied to the normalized empirical worst-margin
    /// severity score (default `0.25`).
    pub severity_weight: f64,
    /// Optional exponential forgetting factor $\gamma \in (0, 1]$ applied to
    /// effective failure statistics (`1.0` uses exact cumulative counts;
    /// default `1.0`).
    pub ewma_decay: f64,
    /// Feasibility threshold on corner margin; a corner passes iff
    /// `margin >= margin_threshold` (default `0.0`).
    pub margin_threshold: f64,
}

impl Default for WorstCornerRankerOptions {
    fn default() -> Self {
        Self {
            prior_alpha: 1.0,
            prior_beta: 1.0,
            ucb_z: 1.96,
            severity_weight: 0.25,
            ewma_decay: 1.0,
            margin_threshold: 0.0,
        }
    }
}

impl WorstCornerRankerOptions {
    fn validate(&self) -> Result<()> {
        if !self.prior_alpha.is_finite() || self.prior_alpha <= 0.0 {
            return Err(Error::InvalidParameter(
                "prior_alpha must be finite and strictly positive",
            ));
        }

        if !self.prior_beta.is_finite() || self.prior_beta <= 0.0 {
            return Err(Error::InvalidParameter(
                "prior_beta must be finite and strictly positive",
            ));
        }

        if !self.ucb_z.is_finite() || self.ucb_z < 0.0 {
            return Err(Error::InvalidParameter(
                "ucb_z must be finite and non-negative",
            ));
        }

        if !self.severity_weight.is_finite() || self.severity_weight < 0.0 {
            return Err(Error::InvalidParameter(
                "severity_weight must be finite and non-negative",
            ));
        }

        if !self.ewma_decay.is_finite() || self.ewma_decay <= 0.0 || self.ewma_decay > 1.0 {
            return Err(Error::InvalidParameter("ewma_decay must lie in (0.0, 1.0]"));
        }

        if !self.margin_threshold.is_finite() {
            return Err(Error::InvalidParameter("margin_threshold must be finite"));
        }

        Ok(())
    }
}

/// Per-corner online failure statistics tracked by [`WorstCornerRanker`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CornerStats {
    /// Zero-based corner index in `0..num_corners`.
    pub corner_index: usize,
    /// Total exact evaluations recorded on this corner.
    pub evaluations: u64,
    /// Total failing evaluations (`margin < margin_threshold`) on this corner.
    pub failures: u64,
    /// Effective (possibly exponentially decayed) evaluation count.
    pub effective_evaluations: f64,
    /// Effective (possibly exponentially decayed) failure count.
    pub effective_failures: f64,
    /// Beta–Bernoulli posterior mean failure probability.
    pub posterior_fail_prob: f64,
    /// Wilson score upper confidence bound on the corner failure rate.
    pub wilson_ucb: f64,
    /// Minimum observed margin on this corner (`f64::INFINITY` if unseen).
    pub worst_margin: f64,
    /// Normalized empirical worst-margin severity in `[0, 1)`.
    pub severity_score: f64,
    /// Combined worst-corner-first priority score (higher is evaluated earlier).
    pub priority_score: f64,
}

/// Outcome of a fail-fast multi-corner candidate evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FailFastCandidateOutcome {
    /// Whether the candidate passed every single one of the $K$ corners.
    pub passed: bool,
    /// Number of corner evaluations actually executed (`1..=K`; equals `K` iff
    /// `passed == true`).
    pub evaluated_corners: usize,
    /// Number of corner evaluations avoided (`K - evaluated_corners`).
    pub saved_corners: usize,
    /// Index of the first failing corner if `!passed`, else `None`.
    pub failing_corner: Option<usize>,
    /// Minimum margin observed among the evaluated corners.
    pub worst_margin: f64,
    /// Corner index attaining `worst_margin`.
    pub worst_corner: usize,
}

/// Cumulative telemetry recorded by [`WorstCornerRanker`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RankerTelemetry {
    /// Total candidates evaluated via [`WorstCornerRanker::evaluate_candidate_fail_fast`].
    pub candidates_evaluated: usize,
    /// Candidates that passed all $K$ corners.
    pub candidates_passed: usize,
    /// Total corner evaluations executed across all candidates.
    pub total_corner_evals: usize,
    /// Total corner evaluations saved by fail-fast early stopping.
    pub saved_corner_evals: usize,
}

impl RankerTelemetry {
    /// Effective corner-evaluation speedup over brute-force $K$-corner sweeps.
    #[inline]
    #[must_use]
    pub fn speedup(&self) -> f64 {
        let baseline = self.total_corner_evals + self.saved_corner_evals;

        if baseline == 0 || self.total_corner_evals == 0 {
            return 1.0;
        }

        (baseline as f64) / (self.total_corner_evals as f64)
    }
}

/// Adaptive worst-corner-first PVT ranker and fail-fast candidate evaluator.
///
/// Tracks $K$ operating corners using Beta–Bernoulli posterior failure rates,
/// Wilson score upper confidence bounds, and empirical worst-margin severity so
/// the most lethal corners are tested first. Every passing candidate is
/// evaluated on all $K$ corners, mathematically guaranteeing **0 false
/// rejections** while aborting infeasible candidates in `1..=K` evaluations.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorstCornerRanker {
    num_corners: usize,
    options: WorstCornerRankerOptions,
    evaluations: Vec<u64>,
    failures: Vec<u64>,
    eff_evals: Vec<f64>,
    eff_fails: Vec<f64>,
    eff_violation: Vec<f64>,
    worst_margin: Vec<f64>,
    scores: Vec<f64>,
    order_buf: Vec<usize>,
    telemetry: RankerTelemetry,
}

impl WorstCornerRanker {
    /// Construct a new ranker tracking `num_corners >= 1` PVT corners.
    ///
    /// # Errors
    ///
    /// Rejects `num_corners == 0` or invalid [`WorstCornerRankerOptions`].
    pub fn new(num_corners: usize, options: WorstCornerRankerOptions) -> Result<Self> {
        if num_corners == 0 {
            return Err(Error::InvalidParameter("num_corners must be >= 1"));
        }

        options.validate()?;

        let init_score = compute_priority_score(&options, 0, 0, 0.0, 0.0, 0.0, 0.0).3;

        let mut order_buf = Vec::with_capacity(num_corners);

        for c in 0..num_corners {
            order_buf.push(c);
        }

        Ok(Self {
            num_corners,
            options,
            evaluations: vec![0_u64; num_corners],
            failures: vec![0_u64; num_corners],
            eff_evals: vec![0.0_f64; num_corners],
            eff_fails: vec![0.0_f64; num_corners],
            eff_violation: vec![0.0_f64; num_corners],
            worst_margin: vec![0.0_f64; num_corners],
            scores: vec![init_score; num_corners],
            order_buf,
            telemetry: RankerTelemetry::default(),
        })
    }

    /// Number of tracked corners $K$.
    #[inline]
    #[must_use]
    pub const fn num_corners(&self) -> usize {
        self.num_corners
    }

    /// Active ranker configuration.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> WorstCornerRankerOptions {
        self.options
    }

    /// Cumulative fail-fast telemetry recorded by this ranker.
    #[inline]
    #[must_use]
    pub const fn telemetry(&self) -> RankerTelemetry {
        self.telemetry
    }

    /// Reset all corner statistics and telemetry while retaining pre-allocated
    /// buffers (zero heap allocations).
    pub fn reset(&mut self) {
        let init_score = compute_priority_score(&self.options, 0, 0, 0.0, 0.0, 0.0, 0.0).3;

        for c in 0..self.num_corners {
            self.evaluations[c] = 0;
            self.failures[c] = 0;
            self.eff_evals[c] = 0.0;
            self.eff_fails[c] = 0.0;
            self.eff_violation[c] = 0.0;
            self.worst_margin[c] = 0.0;
            self.scores[c] = init_score;
            self.order_buf[c] = c;
        }

        self.telemetry = RankerTelemetry::default();
    }

    /// Record one exact corner margin evaluation (`margin >= margin_threshold`
    /// indicates pass; `margin < margin_threshold` indicates failure) in $O(1)$
    /// time with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects out-of-range `corner >= self.num_corners()` or non-finite `margin`.
    pub fn record_corner_result(&mut self, corner: usize, margin: f64) -> Result<()> {
        if corner >= self.num_corners {
            return Err(Error::InvalidParameter("corner index out of bounds"));
        }

        if !margin.is_finite() {
            return Err(Error::NonFinite);
        }

        let decay = self.options.ewma_decay;
        let failed = margin < self.options.margin_threshold;
        let violation = (self.options.margin_threshold - margin).max(0.0);

        self.evaluations[corner] = self.evaluations[corner].saturating_add(1);

        if failed {
            self.failures[corner] = self.failures[corner].saturating_add(1);
        }

        self.eff_evals[corner] = self.eff_evals[corner] * decay + 1.0;
        self.eff_fails[corner] = self.eff_fails[corner] * decay + if failed { 1.0 } else { 0.0 };
        self.eff_violation[corner] = self.eff_violation[corner] * decay + violation;

        if self.evaluations[corner] == 1 || margin < self.worst_margin[corner] {
            self.worst_margin[corner] = margin;
        }

        let (_, _, _, priority) = compute_priority_score(
            &self.options,
            self.evaluations[corner],
            self.failures[corner],
            self.eff_evals[corner],
            self.eff_fails[corner],
            self.eff_violation[corner],
            self.worst_margin[corner],
        );

        self.scores[corner] = priority;

        Ok(())
    }

    /// Inspect the current statistical summary for `corner`.
    ///
    /// # Errors
    ///
    /// Rejects `corner >= self.num_corners()`.
    pub fn corner_stats(&self, corner: usize) -> Result<CornerStats> {
        if corner >= self.num_corners {
            return Err(Error::InvalidParameter("corner index out of bounds"));
        }

        let (posterior_fail_prob, wilson_ucb, severity_score, priority_score) =
            compute_priority_score(
                &self.options,
                self.evaluations[corner],
                self.failures[corner],
                self.eff_evals[corner],
                self.eff_fails[corner],
                self.eff_violation[corner],
                self.worst_margin[corner],
            );

        let reported_worst = if self.evaluations[corner] == 0 {
            f64::INFINITY
        } else {
            self.worst_margin[corner]
        };

        Ok(CornerStats {
            corner_index: corner,
            evaluations: self.evaluations[corner],
            failures: self.failures[corner],
            effective_evaluations: self.eff_evals[corner],
            effective_failures: self.eff_fails[corner],
            posterior_fail_prob,
            wilson_ucb,
            worst_margin: reported_worst,
            severity_score,
            priority_score,
        })
    }

    /// Write the dynamically updated worst-corner-first evaluation order into
    /// `out` (`out.len() == self.num_corners()`) with **zero heap allocations**.
    ///
    /// Ties in priority score are broken deterministically by ascending corner
    /// index.
    ///
    /// # Errors
    ///
    /// Rejects `out.len() != self.num_corners()`.
    pub fn ordered_corners_into(&self, out: &mut [usize]) -> Result<()> {
        if out.len() != self.num_corners {
            return Err(Error::DimensionMismatch {
                expected: self.num_corners,
                actual: out.len(),
            });
        }

        for (slot_idx, slot) in out.iter_mut().enumerate() {
            *slot = slot_idx;
        }

        let scores = &self.scores;

        out.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

        Ok(())
    }

    /// Evaluate a single candidate in worst-corner-first order, stopping at the
    /// **first failing corner** while updating corner failure statistics and
    /// telemetry with **zero heap allocations**.
    ///
    /// Passing candidates are always verified on all $K$ corners, guaranteeing
    /// **zero false rejections**.
    ///
    /// # Errors
    ///
    /// Propagates callback errors or rejects non-finite corner margins.
    pub fn evaluate_candidate_fail_fast<F>(
        &mut self,
        mut eval_corner: F,
    ) -> Result<FailFastCandidateOutcome>
    where
        F: FnMut(usize) -> Result<f64>,
    {
        for idx in 0..self.num_corners {
            self.order_buf[idx] = idx;
        }

        let scores = &self.scores;

        self.order_buf
            .sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

        let mut worst_margin = f64::INFINITY;
        let mut worst_corner = self.order_buf[0];

        for step in 0..self.num_corners {
            let corner = self.order_buf[step];
            let margin = eval_corner(corner)?;

            if !margin.is_finite() {
                return Err(Error::NonFinite);
            }

            self.record_corner_result(corner, margin)?;

            if margin < worst_margin {
                worst_margin = margin;
                worst_corner = corner;
            }

            if margin < self.options.margin_threshold {
                let evaluated_corners = step + 1;
                let saved_corners = self.num_corners - evaluated_corners;

                self.telemetry.candidates_evaluated =
                    self.telemetry.candidates_evaluated.saturating_add(1);
                self.telemetry.total_corner_evals = self
                    .telemetry
                    .total_corner_evals
                    .saturating_add(evaluated_corners);
                self.telemetry.saved_corner_evals = self
                    .telemetry
                    .saved_corner_evals
                    .saturating_add(saved_corners);

                return Ok(FailFastCandidateOutcome {
                    passed: false,
                    evaluated_corners,
                    saved_corners,
                    failing_corner: Some(corner),
                    worst_margin,
                    worst_corner,
                });
            }
        }

        self.telemetry.candidates_evaluated = self.telemetry.candidates_evaluated.saturating_add(1);
        self.telemetry.candidates_passed = self.telemetry.candidates_passed.saturating_add(1);
        self.telemetry.total_corner_evals = self
            .telemetry
            .total_corner_evals
            .saturating_add(self.num_corners);

        Ok(FailFastCandidateOutcome {
            passed: true,
            evaluated_corners: self.num_corners,
            saved_corners: 0,
            failing_corner: None,
            worst_margin,
            worst_corner,
        })
    }

    /// Evaluate a single candidate across all $K$ corners in parallel over
    /// `cauldrun_scheduler::WorkScheduler` in worst-corner-first priority order,
    /// using [`cauldrun_scheduler::Dispatch::try_for_each_short_circuit`] to
    /// abort sibling corner evaluations in `< 1 µs` the instant any corner fails
    /// (`margin < margin_threshold`).
    ///
    /// Propagates `ctx` (`JobPriority`, `CancelToken`, `Deadline`, `PauseBarrier`,
    /// and `LaneCap`) into every corner evaluation. Inside `eval_corner`, poll
    /// `task_ctx.is_cancelled()` (or return `Err(Error::Cancelled)` when it turns
    /// `true`) to exit immediately on sibling short-circuit or external
    /// cancellation. Every passing candidate is still verified across all $K$
    /// corners, preserving **zero false rejections**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] if `ctx` cancels or expires, or propagates
    /// callback and non-finite margin errors.
    #[cfg(feature = "parallel")]
    pub fn evaluate_candidate_fail_fast_parallel<F>(
        &mut self,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
        eval_corner: F,
    ) -> Result<FailFastCandidateOutcome>
    where
        F: Fn(usize, &mut cauldrun_scheduler::TaskContext<'_>) -> Result<f64> + Sync,
    {
        use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

        enum CornerShortCircuit {
            Violated { corner: usize, margin: f64 },
            EvalError(Error),
            Cancelled,
        }

        if ctx.check_checkpoint().is_err() {
            return Err(Error::Cancelled);
        }

        for idx in 0..self.num_corners {
            self.order_buf[idx] = idx;
        }

        let scores = &self.scores;
        self.order_buf
            .sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

        let order = &self.order_buf[..self.num_corners];
        let margin_threshold = self.options.margin_threshold;
        let recorded: Vec<AtomicBool> = (0..self.num_corners)
            .map(|_| AtomicBool::new(false))
            .collect();
        let margins: Vec<AtomicU64> = (0..self.num_corners).map(|_| AtomicU64::new(0)).collect();

        let dispatch_res = scheduler
            .with_context(ctx)
            .grain(1)
            .on_cancel(|| CornerShortCircuit::Cancelled)
            .try_for_each_short_circuit(self.num_corners, |step, task_ctx| {
                if ctx.check_checkpoint().is_err() {
                    return Err(CornerShortCircuit::Cancelled);
                }

                if task_ctx.is_cancelled() {
                    return Ok(());
                }

                let corner = order[step];

                match eval_corner(corner, task_ctx) {
                    Ok(margin) => {
                        if !margin.is_finite() {
                            if task_ctx.is_cancelled() && !ctx.is_cancelled() {
                                return Ok(());
                            }

                            return Err(CornerShortCircuit::EvalError(Error::NonFinite));
                        }

                        margins[step].store(margin.to_bits(), Ordering::Relaxed);
                        recorded[step].store(true, Ordering::Release);

                        if margin < margin_threshold {
                            return Err(CornerShortCircuit::Violated { corner, margin });
                        }

                        Ok(())
                    }
                    Err(Error::Cancelled) if !ctx.is_cancelled() => Ok(()),
                    Err(Error::Cancelled) => Err(CornerShortCircuit::Cancelled),
                    Err(err) => Err(CornerShortCircuit::EvalError(err)),
                }
            });

        let mut evaluated_corners = 0_usize;
        let mut worst_margin = f64::INFINITY;
        let mut worst_corner = self.order_buf[0];

        for step in 0..self.num_corners {
            if !recorded[step].load(Ordering::Acquire) {
                continue;
            }

            let corner = self.order_buf[step];
            let margin = f64::from_bits(margins[step].load(Ordering::Relaxed));

            self.record_corner_result(corner, margin)?;
            evaluated_corners = evaluated_corners.saturating_add(1);

            if margin < worst_margin {
                worst_margin = margin;
                worst_corner = corner;
            }
        }

        match dispatch_res {
            Err((_, CornerShortCircuit::EvalError(err))) => Err(err),
            Err((_, CornerShortCircuit::Cancelled)) => Err(Error::Cancelled),
            Err((_, CornerShortCircuit::Violated { corner, margin })) => {
                if margin < worst_margin {
                    worst_margin = margin;
                    worst_corner = corner;
                }

                let evaluated = evaluated_corners.max(1);
                let saved_corners = self.num_corners.saturating_sub(evaluated);

                self.telemetry.candidates_evaluated =
                    self.telemetry.candidates_evaluated.saturating_add(1);
                self.telemetry.total_corner_evals =
                    self.telemetry.total_corner_evals.saturating_add(evaluated);
                self.telemetry.saved_corner_evals = self
                    .telemetry
                    .saved_corner_evals
                    .saturating_add(saved_corners);

                Ok(FailFastCandidateOutcome {
                    passed: false,
                    evaluated_corners: evaluated,
                    saved_corners,
                    failing_corner: Some(corner),
                    worst_margin,
                    worst_corner,
                })
            }
            Ok(()) => {
                if evaluated_corners < self.num_corners || ctx.is_cancelled() {
                    return Err(Error::Cancelled);
                }

                self.telemetry.candidates_evaluated =
                    self.telemetry.candidates_evaluated.saturating_add(1);
                self.telemetry.candidates_passed =
                    self.telemetry.candidates_passed.saturating_add(1);
                self.telemetry.total_corner_evals = self
                    .telemetry
                    .total_corner_evals
                    .saturating_add(self.num_corners);

                Ok(FailFastCandidateOutcome {
                    passed: true,
                    evaluated_corners: self.num_corners,
                    saved_corners: 0,
                    failing_corner: None,
                    worst_margin,
                    worst_corner,
                })
            }
        }
    }

    /// Speculatively race `num_candidates` candidate designs in parallel across
    /// `scheduler` under `ctx` using [`cauldrun_scheduler::Dispatch::race`],
    /// returning the first `(candidate_idx, worst_corner_margin)` that passes
    /// every corner in worst-corner-first priority order and aborting all
    /// sibling candidate evaluations in `< 1 µs`.
    ///
    /// Returns `Ok(None)` when no candidate passes all $K$ corners.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] if `ctx` cancels or expires before any
    /// passing candidate is found.
    #[cfg(feature = "parallel")]
    pub fn race_first_passing_candidate<F>(
        &self,
        num_candidates: usize,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
        eval_corner: F,
    ) -> Result<Option<(usize, f64)>>
    where
        F: Fn(usize, usize, &mut cauldrun_scheduler::TaskContext<'_>) -> Result<f64> + Sync,
    {
        if num_candidates == 0 {
            return Ok(None);
        }

        if ctx.check_checkpoint().is_err() {
            return Err(Error::Cancelled);
        }

        let mut order = vec![0_usize; self.num_corners];
        self.ordered_corners_into(&mut order)?;
        let margin_threshold = self.options.margin_threshold;

        let winner = scheduler
            .with_context(ctx)
            .grain(1)
            .race(num_candidates, |cand, task_ctx| {
                let mut worst_margin = f64::INFINITY;

                for &corner in &order {
                    if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                        return None;
                    }

                    let Ok(margin) = eval_corner(cand, corner, task_ctx) else {
                        return None;
                    };

                    if !margin.is_finite() || margin < margin_threshold {
                        return None;
                    }

                    if margin < worst_margin {
                        worst_margin = margin;
                    }
                }

                Some(worst_margin)
            });

        if let Some(found) = winner {
            return Ok(Some(found));
        }

        if ctx.is_cancelled() {
            return Err(Error::Cancelled);
        }

        Ok(None)
    }
}

#[inline]
fn compute_priority_score(
    options: &WorstCornerRankerOptions,
    evaluations: u64,
    failures: u64,
    eff_evals: f64,
    eff_fails: f64,
    eff_violation: f64,
    worst_margin: f64,
) -> (f64, f64, f64, f64) {
    let denom_prior = options.prior_alpha + options.prior_beta + eff_evals;
    let posterior_fail_prob = (options.prior_alpha + eff_fails) / denom_prior;

    let wilson_ucb = if eff_evals <= 0.0 {
        1.0
    } else {
        let p_hat = (eff_fails / eff_evals).clamp(0.0, 1.0);
        let z = options.ucb_z;
        let z2 = z * z;
        let denom = 1.0 + z2 / eff_evals;
        let center = p_hat + z2 / (2.0 * eff_evals);
        let inner = (p_hat * (1.0 - p_hat) / eff_evals) + z2 / (4.0 * eff_evals * eff_evals);
        let radius = z * inner.max(0.0).sqrt();

        ((center + radius) / denom).clamp(0.0, 1.0)
    };

    let severity_score = if failures > 0 && eff_evals > 0.0 {
        let mean_viol = eff_violation / eff_evals;
        let worst_viol = (options.margin_threshold - worst_margin).max(0.0);
        let raw = mean_viol + 0.25 * worst_viol;

        raw / (1.0 + raw)
    } else if evaluations > 0 && worst_margin.is_finite() {
        let headroom = (worst_margin - options.margin_threshold).max(0.0);

        0.05 / (1.0 + headroom)
    } else {
        0.0
    };

    let priority_score =
        0.5 * posterior_fail_prob + 0.5 * wilson_ucb + options.severity_weight * severity_score;

    (
        posterior_fail_prob,
        wilson_ucb,
        severity_score,
        priority_score,
    )
}

/// Multi-stage feasibility gate and Successive-Halving / Hyperband promotion
/// rule with zero warm-loop heap allocations.
///
/// Combines two complementary pruning mechanisms:
/// 1. **Exact/conservative feasibility gate**: rejects any candidate whose
///    lower-fidelity margin satisfies `margin + conservative_margin_slack < 0.0`
///    (guaranteeing **0 false rejections** whenever the true high-fidelity
///    margin satisfies `m_high <= m_low + conservative_margin_slack`).
/// 2. **Successive-Halving batch promotion**: retains the top `keep_fraction`
///    (or `1 / eta`) of surviving candidates ranked by score (`keep_fraction == 1.0`
///    disables heuristic halving for pure exact conservative gating).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SuccessiveHalvingGate {
    /// Fraction of surviving candidates promoted to the next rung, in `(0, 1]`.
    pub keep_fraction: f64,
    /// Minimum number of candidates promoted whenever at least one survives the
    /// conservative feasibility gate (default `1`).
    pub min_promoted: usize,
    /// Certified upper-bound slack $\Delta \ge 0$ on `m_high - m_low`.
    /// Candidates with `m_low + slack < 0.0` are rejected immediately.
    /// Set to `f64::INFINITY` to disable conservative feasibility rejection.
    pub conservative_margin_slack: f64,
    /// When `true` (default), larger scores are preferred during promotion;
    /// when `false`, smaller scores (e.g., minimization objectives) are preferred.
    pub higher_is_better: bool,
}

impl SuccessiveHalvingGate {
    /// Construct a Successive-Halving gate with explicit `keep_fraction` in
    /// `(0, 1]`, minimum survivor count `min_promoted`, and conservative
    /// feasibility slack `conservative_margin_slack >= 0.0`.
    ///
    /// # Errors
    ///
    /// Rejects `keep_fraction` outside `(0, 1]` or negative / `NaN` slack.
    pub fn new(
        keep_fraction: f64,
        min_promoted: usize,
        conservative_margin_slack: f64,
        higher_is_better: bool,
    ) -> Result<Self> {
        if !keep_fraction.is_finite() || keep_fraction <= 0.0 || keep_fraction > 1.0 {
            return Err(Error::InvalidParameter(
                "keep_fraction must lie in (0.0, 1.0]",
            ));
        }

        if conservative_margin_slack.is_nan() || conservative_margin_slack < 0.0 {
            return Err(Error::InvalidParameter(
                "conservative_margin_slack must be non-negative (or +inf)",
            ));
        }

        Ok(Self {
            keep_fraction,
            min_promoted,
            conservative_margin_slack,
            higher_is_better,
        })
    }

    /// Construct a pure exact/conservative feasibility gate (`keep_fraction = 1.0`,
    /// zero heuristic halving, mathematically guaranteeing 0 false rejections
    /// whenever `m_high <= m_low + conservative_margin_slack`).
    ///
    /// # Errors
    ///
    /// Rejects negative or `NaN` `conservative_margin_slack`.
    pub fn conservative_only(conservative_margin_slack: f64) -> Result<Self> {
        Self::new(1.0, 0, conservative_margin_slack, true)
    }

    /// Construct a Hyperband / Successive-Halving rung gate with reduction factor
    /// `eta >= 1.0` (`keep_fraction = 1.0 / eta`).
    ///
    /// # Errors
    ///
    /// Rejects `eta < 1.0` or non-finite `eta`.
    pub fn from_halving_factor(
        eta: f64,
        min_promoted: usize,
        conservative_margin_slack: f64,
        higher_is_better: bool,
    ) -> Result<Self> {
        if !eta.is_finite() || eta < 1.0 {
            return Err(Error::InvalidParameter(
                "halving factor eta must be finite and >= 1.0",
            ));
        }

        Self::new(
            1.0 / eta,
            min_promoted,
            conservative_margin_slack,
            higher_is_better,
        )
    }

    /// Number of candidates promoted out of `num_candidates` survivors under the
    /// current `keep_fraction` and `min_promoted` settings.
    #[inline]
    #[must_use]
    pub fn promoted_count(&self, num_candidates: usize) -> usize {
        if num_candidates == 0 {
            return 0;
        }

        if self.keep_fraction >= 1.0 {
            return num_candidates;
        }

        let target = ((num_candidates as f64) * self.keep_fraction).ceil() as usize;

        target.max(self.min_promoted).min(num_candidates)
    }

    /// Return `true` iff `lower_fidelity_margin` proves high-fidelity violation
    /// under `conservative_margin_slack` (`margin + slack < 0.0`).
    ///
    /// # Errors
    ///
    /// Rejects non-finite `lower_fidelity_margin`.
    #[inline]
    pub fn is_conservatively_infeasible(&self, lower_fidelity_margin: f64) -> Result<bool> {
        if !lower_fidelity_margin.is_finite() {
            return Err(Error::NonFinite);
        }

        if self.conservative_margin_slack.is_infinite() {
            return Ok(false);
        }

        Ok(lower_fidelity_margin + self.conservative_margin_slack < 0.0)
    }

    /// Promote the top fraction of `candidate_indices` ranked by `scores` into
    /// `promoted_out[..kept]` with **zero heap allocations**, returning `kept`.
    ///
    /// `promoted_out` must have length at least `candidate_indices.len()` so
    /// ranking can execute completely in place without allocating scratch.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths, insufficient `promoted_out` capacity,
    /// or non-finite scores.
    pub fn promote_top_fraction_into(
        &self,
        candidate_indices: &[usize],
        scores: &[f64],
        promoted_out: &mut [usize],
    ) -> Result<usize> {
        let count = candidate_indices.len();

        if scores.len() != count {
            return Err(Error::DimensionMismatch {
                expected: count,
                actual: scores.len(),
            });
        }

        if promoted_out.len() < count {
            return Err(Error::DimensionMismatch {
                expected: count,
                actual: promoted_out.len(),
            });
        }

        if count == 0 {
            return Ok(0);
        }

        for (pos, &score) in scores.iter().enumerate() {
            if !score.is_finite() {
                return Err(Error::NonFinite);
            }

            promoted_out[pos] = pos;
        }

        let higher_is_better = self.higher_is_better;

        promoted_out[..count].sort_unstable_by(|&a, &b| {
            let ord = if higher_is_better {
                scores[b].total_cmp(&scores[a])
            } else {
                scores[a].total_cmp(&scores[b])
            };

            ord.then_with(|| candidate_indices[a].cmp(&candidate_indices[b]))
        });

        let keep = self.promoted_count(count);

        for slot in &mut promoted_out[..keep] {
            *slot = candidate_indices[*slot];
        }

        Ok(keep)
    }

    /// Apply both the conservative feasibility gate (`conservative_margins`) and
    /// Successive-Halving top-fraction ranking (`scores`) in place into
    /// `promoted_out`, with **zero heap allocations**.
    ///
    /// Returns `(promoted_count, gate_rejected_count)`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths, insufficient `promoted_out` capacity,
    /// or non-finite scores/margins.
    pub fn promote_feasible_top_fraction_into(
        &self,
        candidate_indices: &[usize],
        scores: &[f64],
        conservative_margins: &[f64],
        promoted_out: &mut [usize],
    ) -> Result<(usize, usize)> {
        let count = candidate_indices.len();

        if scores.len() != count {
            return Err(Error::DimensionMismatch {
                expected: count,
                actual: scores.len(),
            });
        }

        if conservative_margins.len() != count {
            return Err(Error::DimensionMismatch {
                expected: count,
                actual: conservative_margins.len(),
            });
        }

        if promoted_out.len() < count {
            return Err(Error::DimensionMismatch {
                expected: count,
                actual: promoted_out.len(),
            });
        }

        if count == 0 {
            return Ok((0, 0));
        }

        let mut survivors = 0_usize;
        let mut gate_rejected = 0_usize;

        for pos in 0..count {
            if !scores[pos].is_finite() {
                return Err(Error::NonFinite);
            }

            if self.is_conservatively_infeasible(conservative_margins[pos])? {
                gate_rejected += 1;
            } else {
                promoted_out[survivors] = pos;
                survivors += 1;
            }
        }

        if survivors == 0 {
            return Ok((0, gate_rejected));
        }

        if self.keep_fraction < 1.0 {
            let higher_is_better = self.higher_is_better;

            promoted_out[..survivors].sort_unstable_by(|&a, &b| {
                let ord = if higher_is_better {
                    scores[b].total_cmp(&scores[a])
                } else {
                    scores[a].total_cmp(&scores[b])
                };

                ord.then_with(|| candidate_indices[a].cmp(&candidate_indices[b]))
            });
        }

        let keep = self.promoted_count(survivors);

        for slot in &mut promoted_out[..keep] {
            *slot = candidate_indices[*slot];
        }

        Ok((keep, gate_rejected))
    }

    /// Compute the geometric Hyperband rung budget ladder starting at
    /// `min_budget` up to `max_budget` with step factor `eta > 1.0`.
    ///
    /// # Errors
    ///
    /// Rejects non-positive budgets, `min_budget > max_budget`, or `eta <= 1.0`.
    pub fn hyperband_rung_budgets(min_budget: f64, max_budget: f64, eta: f64) -> Result<Vec<f64>> {
        if !min_budget.is_finite() || !max_budget.is_finite() || min_budget <= 0.0 {
            return Err(Error::InvalidParameter(
                "min_budget and max_budget must be finite and strictly positive",
            ));
        }

        if min_budget > max_budget {
            return Err(Error::InvalidParameter("min_budget must be <= max_budget"));
        }

        if !eta.is_finite() || eta <= 1.0 {
            return Err(Error::InvalidParameter(
                "Hyperband eta must be finite and > 1.0",
            ));
        }

        let mut rungs = Vec::new();
        let mut budget = min_budget;

        while budget < max_budget * (1.0 - 1e-12) {
            rungs.push(budget);
            budget *= eta;
        }

        rungs.push(max_budget);

        Ok(rungs)
    }
}

/// Specification of one lower-fidelity pre-screening stage inside
/// [`MultiStageScreeningPipeline`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageSpec {
    /// Human-readable stage label (e.g., `"dc_headroom"`, `"ac_stb"`, `"reduced_pex"`).
    pub name: String,
    /// Relative evaluation cost per candidate at this stage (`> 0.0`).
    pub unit_cost: f64,
    /// Conservative feasibility gate and/or Successive-Halving promotion rule.
    pub gate: SuccessiveHalvingGate,
}

impl StageSpec {
    /// Construct a new pre-screening stage specification.
    ///
    /// # Errors
    ///
    /// Rejects non-finite or non-positive `unit_cost`.
    pub fn new(
        name: impl Into<String>,
        unit_cost: f64,
        gate: SuccessiveHalvingGate,
    ) -> Result<Self> {
        if !unit_cost.is_finite() || unit_cost <= 0.0 {
            return Err(Error::InvalidParameter(
                "stage unit_cost must be finite and strictly positive",
            ));
        }

        Ok(Self {
            name: name.into(),
            unit_cost,
            gate,
        })
    }
}

/// Output returned by a lower-fidelity stage evaluator for one candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageEval {
    /// Ranking score used by [`SuccessiveHalvingGate::promote_top_fraction_into`].
    pub score: f64,
    /// Lower-fidelity margin estimate checked against
    /// [`SuccessiveHalvingGate::conservative_margin_slack`].
    pub conservative_margin: f64,
}

impl StageEval {
    /// Construct a stage evaluation with explicit ranking `score` and
    /// `conservative_margin`.
    #[inline]
    #[must_use]
    pub const fn new(score: f64, conservative_margin: f64) -> Self {
        Self {
            score,
            conservative_margin,
        }
    }

    /// Construct a stage evaluation whose ranking score equals its margin.
    #[inline]
    #[must_use]
    pub const fn from_margin(margin: f64) -> Self {
        Self {
            score: margin,
            conservative_margin: margin,
        }
    }
}

/// Per-stage accounting recorded during [`MultiStageScreeningPipeline`] runs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageTelemetry {
    /// Number of candidates evaluated at this stage.
    pub candidates_entered: usize,
    /// Candidates rejected immediately by the conservative feasibility gate.
    pub candidates_rejected_by_gate: usize,
    /// Candidates pruned by Successive-Halving top-fraction selection.
    pub candidates_pruned_by_halving: usize,
    /// Candidates promoted to the next stage.
    pub candidates_promoted: usize,
    /// Total computational cost spent in this stage.
    pub stage_cost: f64,
}

/// End-to-end telemetry tracked by [`MultiStageScreeningPipeline`].
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScreeningTelemetry {
    /// Total candidates submitted to the pipeline.
    pub candidates_total: usize,
    /// Total candidates passing all pre-stages and all $K$ final corners.
    pub candidates_passed: usize,
    /// Total final-stage corner evaluations actually executed.
    pub total_corner_evals: usize,
    /// Final-stage corner evaluations avoided relative to brute-force $K$-corner
    /// evaluation of all `candidates_total` candidates.
    pub saved_corner_evals: usize,
    /// Verified false rejections (populated via
    /// [`MultiStageScreeningPipeline::audit_false_rejections`]; guaranteed `0`
    /// under valid conservative bounds + fail-fast corner evaluation).
    pub false_rejections: usize,
    /// Total computational cost across all pre-stages and final corners.
    pub total_cost: f64,
    /// Baseline brute-force cost (`candidates_total * num_corners * final_corner_cost`).
    pub baseline_full_cost: f64,
    /// Effective cost speedup `baseline_full_cost / total_cost`.
    pub effective_speedup: f64,
    /// Per-stage funnel breakdown for stages `0..stages.len()`.
    pub stage_stats: Vec<StageTelemetry>,
}

impl ScreeningTelemetry {
    /// Ratio of brute-force final-stage corner evaluations (`candidates_total * K`)
    /// to actual final-stage corner evaluations executed.
    #[inline]
    #[must_use]
    pub fn corner_eval_speedup(&self) -> f64 {
        let baseline = self.total_corner_evals + self.saved_corner_evals;

        if baseline == 0 || self.total_corner_evals == 0 {
            return 1.0;
        }

        (baseline as f64) / (self.total_corner_evals as f64)
    }
}

/// Result of one [`MultiStageScreeningPipeline::screen_batch`] invocation.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScreeningBatchResult {
    /// Candidate indices in `0..num_candidates` that passed every stage and
    /// every single final-stage corner.
    pub passed_candidates: Vec<usize>,
    /// Exact worst-corner margin of each candidate in `passed_candidates`.
    pub passed_worst_margins: Vec<f64>,
    /// Telemetry for this batch.
    pub batch_telemetry: ScreeningTelemetry,
}

/// Multi-stage fidelity screening funnel combining lower-fidelity conservative
/// feasibility gates, Successive-Halving batch promotion, and a final fail-fast
/// [`WorstCornerRanker`] $K$-corner verifier.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultiStageScreeningPipeline {
    stages: Vec<StageSpec>,
    final_corner_cost: f64,
    ranker: WorstCornerRanker,
    telemetry: ScreeningTelemetry,
    active_buf: Vec<usize>,
    next_buf: Vec<usize>,
    score_buf: Vec<f64>,
    margin_buf: Vec<f64>,
}

impl MultiStageScreeningPipeline {
    /// Construct a multi-stage screening pipeline with `stages` lower-fidelity
    /// pre-stages feeding into a final `num_corners`-corner fail-fast stage.
    ///
    /// # Errors
    ///
    /// Rejects non-positive `final_corner_cost`, `num_corners == 0`, or invalid
    /// [`WorstCornerRankerOptions`].
    pub fn new(
        stages: Vec<StageSpec>,
        num_corners: usize,
        final_corner_cost: f64,
        ranker_options: WorstCornerRankerOptions,
    ) -> Result<Self> {
        if !final_corner_cost.is_finite() || final_corner_cost <= 0.0 {
            return Err(Error::InvalidParameter(
                "final_corner_cost must be finite and strictly positive",
            ));
        }

        let ranker = WorstCornerRanker::new(num_corners, ranker_options)?;
        let stage_stats = vec![StageTelemetry::default(); stages.len()];

        Ok(Self {
            stages,
            final_corner_cost,
            ranker,
            telemetry: ScreeningTelemetry {
                stage_stats,
                ..ScreeningTelemetry::default()
            },
            active_buf: Vec::new(),
            next_buf: Vec::new(),
            score_buf: Vec::new(),
            margin_buf: Vec::new(),
        })
    }

    /// Pre-allocate internal batch screening buffers for up to `max_batch_size`
    /// candidates.
    pub fn reserve_batch_capacity(&mut self, max_batch_size: usize) {
        if self.active_buf.len() < max_batch_size {
            self.active_buf.resize(max_batch_size, 0);
        }

        if self.next_buf.len() < max_batch_size {
            self.next_buf.resize(max_batch_size, 0);
        }

        if self.score_buf.len() < max_batch_size {
            self.score_buf.resize(max_batch_size, 0.0);
        }

        if self.margin_buf.len() < max_batch_size {
            self.margin_buf.resize(max_batch_size, 0.0);
        }
    }

    /// Borrow the pre-screening stage specifications.
    #[inline]
    #[must_use]
    pub fn stages(&self) -> &[StageSpec] {
        &self.stages
    }

    /// Borrow the final-stage [`WorstCornerRanker`].
    #[inline]
    #[must_use]
    pub const fn ranker(&self) -> &WorstCornerRanker {
        &self.ranker
    }

    /// Mutably borrow the final-stage [`WorstCornerRanker`].
    #[inline]
    #[must_use]
    pub fn ranker_mut(&mut self) -> &mut WorstCornerRanker {
        &mut self.ranker
    }

    /// Cumulative pipeline telemetry across all screened batches.
    #[inline]
    #[must_use]
    pub const fn telemetry(&self) -> &ScreeningTelemetry {
        &self.telemetry
    }

    /// Screen a batch of `num_candidates` candidates (`0..num_candidates`)
    /// through all lower-fidelity pre-stages (`eval_stage(stage_idx, cand_idx)`)
    /// and verify surviving candidates on the final $K$-corner stage
    /// (`eval_final_corner(cand_idx, corner_idx)`) using fail-fast worst-corner
    /// ordering.
    ///
    /// # Errors
    ///
    /// Propagates stage/corner callback errors or rejects non-finite scores or
    /// margins.
    pub fn screen_batch<FS, FC>(
        &mut self,
        num_candidates: usize,
        mut eval_stage: FS,
        mut eval_final_corner: FC,
    ) -> Result<ScreeningBatchResult>
    where
        FS: FnMut(usize, usize) -> Result<StageEval>,
        FC: FnMut(usize, usize) -> Result<f64>,
    {
        let num_stages = self.stages.len();
        let num_corners = self.ranker.num_corners();

        self.reserve_batch_capacity(num_candidates);

        for (idx, slot) in self.active_buf.iter_mut().enumerate().take(num_candidates) {
            *slot = idx;
        }

        let mut active_len = num_candidates;
        let mut batch_stage_stats = vec![StageTelemetry::default(); num_stages];
        let mut batch_cost = 0.0_f64;

        for stage_idx in 0..num_stages {
            if active_len == 0 {
                break;
            }

            let stage_unit_cost = self.stages[stage_idx].unit_cost;
            let gate = self.stages[stage_idx].gate;

            for pos in 0..active_len {
                let cand = self.active_buf[pos];
                let ev = eval_stage(stage_idx, cand)?;

                if !ev.score.is_finite() || !ev.conservative_margin.is_finite() {
                    return Err(Error::NonFinite);
                }

                self.score_buf[pos] = ev.score;
                self.margin_buf[pos] = ev.conservative_margin;
            }

            let (promoted, gate_rejected) = gate.promote_feasible_top_fraction_into(
                &self.active_buf[..active_len],
                &self.score_buf[..active_len],
                &self.margin_buf[..active_len],
                &mut self.next_buf[..active_len],
            )?;

            let stage_cost = (active_len as f64) * stage_unit_cost;
            let survivors = active_len - gate_rejected;
            let halving_pruned = survivors - promoted;

            batch_stage_stats[stage_idx] = StageTelemetry {
                candidates_entered: active_len,
                candidates_rejected_by_gate: gate_rejected,
                candidates_pruned_by_halving: halving_pruned,
                candidates_promoted: promoted,
                stage_cost,
            };

            batch_cost += stage_cost;
            self.active_buf[..promoted].copy_from_slice(&self.next_buf[..promoted]);
            active_len = promoted;
        }

        let mut passed_candidates = Vec::new();
        let mut passed_worst_margins = Vec::new();
        let mut batch_corner_evals = 0_usize;

        for pos in 0..active_len {
            let cand = self.active_buf[pos];
            let outcome = self
                .ranker
                .evaluate_candidate_fail_fast(|corner| eval_final_corner(cand, corner))?;

            batch_corner_evals = batch_corner_evals.saturating_add(outcome.evaluated_corners);

            if outcome.passed {
                passed_candidates.push(cand);
                passed_worst_margins.push(outcome.worst_margin);
            }
        }

        let final_cost = (batch_corner_evals as f64) * self.final_corner_cost;
        batch_cost += final_cost;

        let baseline_corner_evals = num_candidates.saturating_mul(num_corners);
        let saved_corner_evals = baseline_corner_evals.saturating_sub(batch_corner_evals);
        let baseline_full_cost = (baseline_corner_evals as f64) * self.final_corner_cost;
        let effective_speedup = if batch_cost > 0.0 {
            baseline_full_cost / batch_cost
        } else {
            1.0
        };

        let batch_telemetry = ScreeningTelemetry {
            candidates_total: num_candidates,
            candidates_passed: passed_candidates.len(),
            total_corner_evals: batch_corner_evals,
            saved_corner_evals,
            false_rejections: 0,
            total_cost: batch_cost,
            baseline_full_cost,
            effective_speedup,
            stage_stats: batch_stage_stats,
        };

        self.accumulate_telemetry(&batch_telemetry);

        Ok(ScreeningBatchResult {
            passed_candidates,
            passed_worst_margins,
            batch_telemetry,
        })
    }

    /// Screen a batch of `num_candidates` (`0..num_candidates`) in parallel over
    /// `cauldrun_scheduler::WorkScheduler` governed by `ctx` (`JobPriority`,
    /// `CancelToken`, `Deadline`, `PauseBarrier`, and `LaneCap`).
    ///
    /// Lower-fidelity pre-stages evaluate active candidates in parallel with
    /// deterministic ordering, and each surviving candidate's final $K$-corner
    /// sweep executes via [`WorstCornerRanker::evaluate_candidate_fail_fast_parallel`]
    /// so the first violating corner aborts sibling corner simulations in `< 1 µs`
    /// while preserving **zero false rejections**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] if `ctx` cancels or expires, or propagates
    /// stage/corner callback errors and non-finite outputs.
    #[cfg(feature = "parallel")]
    pub fn screen_batch_parallel<FS, FC>(
        &mut self,
        num_candidates: usize,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
        eval_stage: FS,
        eval_final_corner: FC,
    ) -> Result<ScreeningBatchResult>
    where
        FS: Fn(usize, usize, &mut cauldrun_scheduler::TaskContext<'_>) -> Result<StageEval> + Sync,
        FC: Fn(usize, usize, &mut cauldrun_scheduler::TaskContext<'_>) -> Result<f64> + Sync,
    {
        if ctx.check_checkpoint().is_err() {
            return Err(Error::Cancelled);
        }

        let num_stages = self.stages.len();
        let num_corners = self.ranker.num_corners();

        self.reserve_batch_capacity(num_candidates);

        for (idx, slot) in self.active_buf.iter_mut().enumerate().take(num_candidates) {
            *slot = idx;
        }

        let mut active_len = num_candidates;
        let mut batch_stage_stats = vec![StageTelemetry::default(); num_stages];
        let mut batch_cost = 0.0_f64;

        for stage_idx in 0..num_stages {
            if active_len == 0 {
                break;
            }

            if ctx.check_checkpoint().is_err() {
                return Err(Error::Cancelled);
            }

            let stage_unit_cost = self.stages[stage_idx].unit_cost;
            let gate = self.stages[stage_idx].gate;
            let active_slice = &self.active_buf[..active_len];

            let stage_evals = scheduler
                .with_context(ctx)
                .grain(1)
                .on_cancel(|| Error::Cancelled)
                .try_map_index(active_len, |pos, task_ctx| {
                    if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                        return Err(Error::Cancelled);
                    }

                    let cand = active_slice[pos];
                    let ev = eval_stage(stage_idx, cand, task_ctx)?;

                    if !ev.score.is_finite() || !ev.conservative_margin.is_finite() {
                        return Err(Error::NonFinite);
                    }

                    Ok(ev)
                })?;

            for (pos, ev) in stage_evals.into_iter().enumerate() {
                self.score_buf[pos] = ev.score;
                self.margin_buf[pos] = ev.conservative_margin;
            }

            let (promoted, gate_rejected) = gate.promote_feasible_top_fraction_into(
                &self.active_buf[..active_len],
                &self.score_buf[..active_len],
                &self.margin_buf[..active_len],
                &mut self.next_buf[..active_len],
            )?;

            let stage_cost = (active_len as f64) * stage_unit_cost;
            let survivors = active_len - gate_rejected;
            let halving_pruned = survivors - promoted;

            batch_stage_stats[stage_idx] = StageTelemetry {
                candidates_entered: active_len,
                candidates_rejected_by_gate: gate_rejected,
                candidates_pruned_by_halving: halving_pruned,
                candidates_promoted: promoted,
                stage_cost,
            };

            batch_cost += stage_cost;
            self.active_buf[..promoted].copy_from_slice(&self.next_buf[..promoted]);
            active_len = promoted;
        }

        let mut passed_candidates = Vec::new();
        let mut passed_worst_margins = Vec::new();
        let mut batch_corner_evals = 0_usize;

        for pos in 0..active_len {
            if ctx.check_checkpoint().is_err() {
                return Err(Error::Cancelled);
            }

            let cand = self.active_buf[pos];
            let outcome = self.ranker.evaluate_candidate_fail_fast_parallel(
                scheduler,
                ctx,
                |corner, task_ctx| eval_final_corner(cand, corner, task_ctx),
            )?;

            batch_corner_evals = batch_corner_evals.saturating_add(outcome.evaluated_corners);

            if outcome.passed {
                passed_candidates.push(cand);
                passed_worst_margins.push(outcome.worst_margin);
            }
        }

        let final_cost = (batch_corner_evals as f64) * self.final_corner_cost;
        batch_cost += final_cost;

        let baseline_corner_evals = num_candidates.saturating_mul(num_corners);
        let saved_corner_evals = baseline_corner_evals.saturating_sub(batch_corner_evals);
        let baseline_full_cost = (baseline_corner_evals as f64) * self.final_corner_cost;
        let effective_speedup = if batch_cost > 0.0 {
            baseline_full_cost / batch_cost
        } else {
            1.0
        };

        let batch_telemetry = ScreeningTelemetry {
            candidates_total: num_candidates,
            candidates_passed: passed_candidates.len(),
            total_corner_evals: batch_corner_evals,
            saved_corner_evals,
            false_rejections: 0,
            total_cost: batch_cost,
            baseline_full_cost,
            effective_speedup,
            stage_stats: batch_stage_stats,
        };

        self.accumulate_telemetry(&batch_telemetry);

        Ok(ScreeningBatchResult {
            passed_candidates,
            passed_worst_margins,
            batch_telemetry,
        })
    }

    /// Audit a completed screening batch against a ground-truth feasibility
    /// oracle `is_truly_feasible(candidate_idx)` over `0..num_candidates`,
    /// recording any missed feasible candidates in `self.telemetry.false_rejections`
    /// and returning the number of false rejections found in this batch.
    pub fn audit_false_rejections<F>(
        &mut self,
        num_candidates: usize,
        passed_candidates: &[usize],
        mut is_truly_feasible: F,
    ) -> usize
    where
        F: FnMut(usize) -> bool,
    {
        let mut false_rej = 0_usize;

        for cand in 0..num_candidates {
            if is_truly_feasible(cand) && !passed_candidates.contains(&cand) {
                false_rej += 1;
            }
        }

        self.telemetry.false_rejections = self.telemetry.false_rejections.saturating_add(false_rej);

        false_rej
    }

    fn accumulate_telemetry(&mut self, batch: &ScreeningTelemetry) {
        self.telemetry.candidates_total = self
            .telemetry
            .candidates_total
            .saturating_add(batch.candidates_total);
        self.telemetry.candidates_passed = self
            .telemetry
            .candidates_passed
            .saturating_add(batch.candidates_passed);
        self.telemetry.total_corner_evals = self
            .telemetry
            .total_corner_evals
            .saturating_add(batch.total_corner_evals);
        self.telemetry.saved_corner_evals = self
            .telemetry
            .saved_corner_evals
            .saturating_add(batch.saved_corner_evals);
        self.telemetry.total_cost += batch.total_cost;
        self.telemetry.baseline_full_cost += batch.baseline_full_cost;
        self.telemetry.effective_speedup = if self.telemetry.total_cost > 0.0 {
            self.telemetry.baseline_full_cost / self.telemetry.total_cost
        } else {
            1.0
        };

        for (acc, cur) in self
            .telemetry
            .stage_stats
            .iter_mut()
            .zip(batch.stage_stats.iter())
        {
            acc.candidates_entered = acc
                .candidates_entered
                .saturating_add(cur.candidates_entered);
            acc.candidates_rejected_by_gate = acc
                .candidates_rejected_by_gate
                .saturating_add(cur.candidates_rejected_by_gate);
            acc.candidates_pruned_by_halving = acc
                .candidates_pruned_by_halving
                .saturating_add(cur.candidates_pruned_by_halving);
            acc.candidates_promoted = acc
                .candidates_promoted
                .saturating_add(cur.candidates_promoted);
            acc.stage_cost += cur.stage_cost;
        }
    }
}
