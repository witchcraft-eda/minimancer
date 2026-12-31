//! Certified continuous-box global branch-and-bound optimization
//! ([`CertifiedGlobalMinimizer`]) powered by `broomstick-interval`'s
//! [`MultiTaylorModel`] enclosures, Taylor-model smear bisection, first-order
//! monotonicity face-pruning, second-order 1×1 & 2×2 Hessian principal-minor
//! non-convexity rejection, N-D Hansen–Sengupta Krawczyk stationary-point
//! contraction, and deterministic parallel `cauldrun` wave expansion.
//!
//! Guarantees that **zero** global minimizers or maximizers can ever be missed
//! anywhere in a continuous $D$-dimensional parameter box $\mathbf{B} \subset \mathbb{R}^D$,
//! even when stopped early by a [`StopSignal`] (`CancelToken`) or [`EvalBudget`].

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;

pub use broomstick_interval::{EnclosureError, Interval, MultiTaylorModel};
use minimancer_core::{Error, EvalBudget, Result, StopSignal, TerminationReason};

/// Configuration for [`CertifiedGlobalMinimizer`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CertifiedGlobalOptions {
    /// Target width of the certified global optimum enclosure
    /// $\overline{f^*} - \underline{f^*} \le \text{value\_tol}$ (default `1e-8`).
    pub value_tol: f64,
    /// Minimum box infinity-norm width below which a box is not bisected further (default `1e-8`).
    pub box_tol: f64,
    /// Hard cap on box evaluations before returning a still-certified enclosure (default `25_000`).
    pub max_boxes: usize,
    /// Number of lowest-lower-bound boxes expanded together per parallel wave (default `16`).
    pub parallel_batch_size: usize,
}

impl Default for CertifiedGlobalOptions {
    fn default() -> Self {
        Self {
            value_tol: 1e-8,
            box_tol: 1e-8,
            max_boxes: 25_000,
            parallel_batch_size: 16,
        }
    }
}

impl CertifiedGlobalOptions {
    /// Override value and box width tolerances.
    #[must_use]
    pub const fn with_tolerances(mut self, value_tol: f64, box_tol: f64) -> Self {
        self.value_tol = value_tol;
        self.box_tol = box_tol;
        self
    }

    /// Override maximum box evaluations.
    #[must_use]
    pub const fn with_max_boxes(mut self, max_boxes: usize) -> Self {
        self.max_boxes = max_boxes;
        self
    }

    /// Override parallel wave expansion batch size.
    #[must_use]
    pub const fn with_parallel_batch_size(mut self, batch_size: usize) -> Self {
        self.parallel_batch_size = batch_size;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.value_tol.is_finite()
            || self.value_tol < 0.0
            || !self.box_tol.is_finite()
            || self.box_tol < 0.0
            || self.max_boxes == 0
            || self.parallel_batch_size == 0
        {
            return Err(Error::InvalidParameter(
                "certified global options must be finite, non-negative, and max_boxes/batch_size >= 1",
            ));
        }

        Ok(())
    }
}

/// Mathematically certified continuous global minimum (or maximum) over a
/// $D$-dimensional box $\mathbf{B}$.
#[derive(Clone, Debug, PartialEq)]
pub struct CertifiedOptimum<const D: usize> {
    /// Mathematically sound enclosure $[\underline{f^*}, \overline{f^*}]$
    /// guaranteed to contain the exact continuous global optimum $f^*$.
    pub value_enclosure: Interval<f64>,
    /// Feasible point $\hat{\mathbf{x}} \in \mathbf{B}$ attaining the certified
    /// incumbent bound.
    pub witness_point: [f64; D],
    /// Exhaustive list of remaining candidate sub-boxes whose union is
    /// guaranteed to contain **every** global optimizer $\mathbf{x}^* \in \mathbf{B}$.
    pub optimizer_boxes: Vec<[Interval<f64>; D]>,
    /// Total number of sub-box Taylor-model evaluations performed.
    pub boxes_evaluated: usize,
    /// Number of sub-boxes eliminated by cutoff, monotonicity, convexity, or Krawczyk pruning.
    pub boxes_pruned: usize,
    /// Whether `value_tol` or `box_tol` termination was achieved prior to stopping.
    pub converged: bool,
    /// Reason the branch-and-bound loop terminated.
    pub termination: TerminationReason,
}

impl<const D: usize> CertifiedOptimum<D> {
    /// Certified lower bound $\underline{f^*} \le f^*$.
    #[inline]
    #[must_use]
    pub fn lower_bound(&self) -> f64 {
        self.value_enclosure.lower().unwrap_or(f64::NEG_INFINITY)
    }

    /// Certified upper bound $\overline{f^*} \ge f^*$.
    #[inline]
    #[must_use]
    pub fn upper_bound(&self) -> f64 {
        self.value_enclosure.upper().unwrap_or(f64::INFINITY)
    }

    /// Certified enclosure width $\overline{f^*} - \underline{f^*}$.
    #[inline]
    #[must_use]
    pub fn enclosure_width(&self) -> f64 {
        self.value_enclosure.width().unwrap_or(f64::INFINITY)
    }

    /// Check whether `pt` lies inside at least one certified candidate optimizer box.
    #[must_use]
    pub fn boxes_contain(&self, pt: &[f64; D]) -> bool {
        self.optimizer_boxes.iter().any(|b| {
            b.iter()
                .zip(pt.iter())
                .all(|(iv, &coord)| iv.contains(coord))
        })
    }
}

/// Certified simultaneous continuous global minimum and maximum over $\mathbf{B}$.
#[derive(Clone, Debug, PartialEq)]
pub struct CertifiedExtrema<const D: usize> {
    /// Certified continuous global minimum over $\mathbf{B}$.
    pub min: CertifiedOptimum<D>,
    /// Certified continuous global maximum over $\mathbf{B}$.
    pub max: CertifiedOptimum<D>,
    /// Certified global range $[\underline{f_{\min}}, \overline{f_{\max}}]$ over $\mathbf{B}$.
    pub range: Interval<f64>,
}

/// Ergonomic certified branch-and-bound global minimizer over continuous $D$-D boxes.
#[derive(Clone, Copy, Debug)]
pub struct CertifiedGlobalMinimizer {
    options: CertifiedGlobalOptions,
}

impl Default for CertifiedGlobalMinimizer {
    fn default() -> Self {
        Self::new(CertifiedGlobalOptions::default())
    }
}

impl CertifiedGlobalMinimizer {
    /// Create a [`CertifiedGlobalMinimizer`] with explicit [`CertifiedGlobalOptions`].
    #[inline]
    #[must_use]
    pub const fn new(options: CertifiedGlobalOptions) -> Self {
        Self { options }
    }

    /// Return the active [`CertifiedGlobalOptions`].
    #[inline]
    #[must_use]
    pub const fn options(&self) -> CertifiedGlobalOptions {
        self.options
    }

    /// Certify the exact continuous global minimum $\min_{\mathbf{x} \in \mathbf{B}} f(\mathbf{x})$
    /// using [`MultiTaylorModel`] branch-and-bound while honoring `budget` and `stop`.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    pub fn minimize<const D: usize, const ORD: usize, F, S>(
        &self,
        domain: [Interval<f64>; D],
        budget: EvalBudget,
        stop: &S,
        f_tm: F,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
        S: StopSignal + ?Sized,
    {
        run_bnb_serial::<D, ORD, _, _, _>(domain, self.options, budget, stop, &f_tm, |_, b| Some(b))
    }

    /// Certify the exact continuous global maximum $\max_{\mathbf{x} \in \mathbf{B}} f(\mathbf{x})$
    /// using [`MultiTaylorModel`] branch-and-bound while honoring `budget` and `stop`.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    pub fn maximize<const D: usize, const ORD: usize, F, S>(
        &self,
        domain: [Interval<f64>; D],
        budget: EvalBudget,
        stop: &S,
        f_tm: F,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
        S: StopSignal + ?Sized,
    {
        let neg_min = run_bnb_serial::<D, ORD, _, _, _>(
            domain,
            self.options,
            budget,
            stop,
            &|vars| Ok(-f_tm(vars)?),
            |_, b| Some(b),
        )?;

        Ok(negate_optimum(neg_min))
    }

    /// Certify BOTH the exact continuous global minimum and global maximum over `domain`.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    pub fn extrema<const D: usize, const ORD: usize, F, S>(
        &self,
        domain: [Interval<f64>; D],
        budget: EvalBudget,
        stop: &S,
        f_tm: F,
    ) -> Result<CertifiedExtrema<D>>
    where
        F: Fn(
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
        S: StopSignal + ?Sized,
    {
        let min = self.minimize(domain, budget, stop, &f_tm)?;
        let max = self.maximize(domain, budget, stop, &f_tm)?;
        let range = min.value_enclosure.hull(max.value_enclosure);

        Ok(CertifiedExtrema { min, max, range })
    }

    /// Certify the exact continuous global minimum accelerated by **first-order
    /// monotonicity face-pruning**, **1×1 & 2×2 Hessian principal-minor
    /// non-convexity rejection**, and **N-D Krawczyk stationary-point contraction**.
    ///
    /// `grad_iv` must return a sound interval enclosure of $\nabla f(\mathbf{X})$,
    /// and `hess_iv` must return a sound interval enclosure of $\nabla^2 f(\mathbf{X})$.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    pub fn minimize_krawczyk<const D: usize, const ORD: usize, F, G, H, S>(
        &self,
        domain: [Interval<f64>; D],
        budget: EvalBudget,
        stop: &S,
        f_tm: F,
        grad_iv: G,
        hess_iv: H,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
        G: Fn(&[Interval<f64>; D]) -> [Interval<f64>; D],
        H: Fn(&[Interval<f64>; D]) -> [[Interval<f64>; D]; D],
        S: StopSignal + ?Sized,
    {
        run_bnb_serial::<D, ORD, _, _, _>(domain, self.options, budget, stop, &f_tm, |root, b| {
            prune_monotonicity_hessian_krawczyk(root, b, &grad_iv, &hess_iv)
        })
    }

    /// Deterministic parallel wave-expanded certified global minimization over
    /// `cauldrun_scheduler::WorkScheduler`!
    ///
    /// Expands up to `options.parallel_batch_size` lowest-lower-bound boxes per
    /// wave across `scheduler`, merging child evaluations in strict index order
    /// so certified enclosures and trajectories are reproducible across thread counts.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    #[cfg(feature = "parallel")]
    pub fn minimize_parallel<const D: usize, const ORD: usize, F, S>(
        &self,
        domain: [Interval<f64>; D],
        scheduler: &cauldrun_scheduler::WorkScheduler,
        priority: cauldrun_core::JobPriority,
        budget: EvalBudget,
        stop: &S,
        f_tm: F,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
                &[MultiTaylorModel<f64, D, ORD>; D],
            ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>
            + Sync,
        S: StopSignal + Sync + ?Sized,
    {
        run_bnb_parallel::<D, ORD, _, _, _>(
            domain,
            self.options,
            ParallelWaveCtx {
                scheduler,
                priority,
                exec_ctx: None,
            },
            budget,
            stop,
            &f_tm,
            |_, b| Some(b),
        )
    }

    /// Deterministic parallel wave-expanded certified global minimization
    /// governed by a unified [`cauldrun_scheduler::ExecutionContext`]
    /// (`JobPriority`, `CancelToken`, `Deadline`, `PauseBarrier`, and `LaneCap`).
    ///
    /// Even when stopped mid-wave by an expired deadline or cancellation signal,
    /// retains all unexpanded boxes so the returned [`CertifiedOptimum`] remains
    /// mathematically sound.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    #[cfg(feature = "parallel")]
    pub fn minimize_parallel_with_context<const D: usize, const ORD: usize, F>(
        &self,
        domain: [Interval<f64>; D],
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
        budget: EvalBudget,
        f_tm: F,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
                &[MultiTaylorModel<f64, D, ORD>; D],
            ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>
            + Sync,
    {
        run_bnb_parallel::<D, ORD, _, _, _>(
            domain,
            self.options,
            ParallelWaveCtx {
                scheduler,
                priority: ctx.priority(),
                exec_ctx: Some(ctx),
            },
            budget,
            ctx.as_ref(),
            &f_tm,
            |_, b| Some(b),
        )
    }

    /// Deterministic parallel wave-expanded certified global minimization with
    /// first-order monotonicity, Hessian convexity, and N-D Krawczyk contraction!
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    #[cfg(feature = "parallel")]
    #[allow(clippy::too_many_arguments)]
    pub fn minimize_krawczyk_parallel<const D: usize, const ORD: usize, F, G, H, S>(
        &self,
        domain: [Interval<f64>; D],
        scheduler: &cauldrun_scheduler::WorkScheduler,
        priority: cauldrun_core::JobPriority,
        budget: EvalBudget,
        stop: &S,
        f_tm: F,
        grad_iv: G,
        hess_iv: H,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
                &[MultiTaylorModel<f64, D, ORD>; D],
            ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>
            + Sync,
        G: Fn(&[Interval<f64>; D]) -> [Interval<f64>; D] + Sync,
        H: Fn(&[Interval<f64>; D]) -> [[Interval<f64>; D]; D] + Sync,
        S: StopSignal + Sync + ?Sized,
    {
        run_bnb_parallel::<D, ORD, _, _, _>(
            domain,
            self.options,
            ParallelWaveCtx {
                scheduler,
                priority,
                exec_ctx: None,
            },
            budget,
            stop,
            &f_tm,
            |root, b| prune_monotonicity_hessian_krawczyk(root, b, &grad_iv, &hess_iv),
        )
    }

    /// Deterministic parallel wave-expanded Krawczyk-accelerated certified
    /// global minimization governed by a unified
    /// [`cauldrun_scheduler::ExecutionContext`].
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
    #[cfg(feature = "parallel")]
    #[allow(clippy::too_many_arguments)]
    pub fn minimize_krawczyk_parallel_with_context<const D: usize, const ORD: usize, F, G, H>(
        &self,
        domain: [Interval<f64>; D],
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
        budget: EvalBudget,
        f_tm: F,
        grad_iv: G,
        hess_iv: H,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
                &[MultiTaylorModel<f64, D, ORD>; D],
            ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>
            + Sync,
        G: Fn(&[Interval<f64>; D]) -> [Interval<f64>; D] + Sync,
        H: Fn(&[Interval<f64>; D]) -> [[Interval<f64>; D]; D] + Sync,
    {
        run_bnb_parallel::<D, ORD, _, _, _>(
            domain,
            self.options,
            ParallelWaveCtx {
                scheduler,
                priority: ctx.priority(),
                exec_ctx: Some(ctx),
            },
            budget,
            ctx.as_ref(),
            &f_tm,
            |root, b| prune_monotonicity_hessian_krawczyk(root, b, &grad_iv, &hess_iv),
        )
    }

    /// Certify whether $f(\mathbf{x}) \ge \text{lower\_bound}$ everywhere on
    /// `domain` using parallel branch-and-bound with
    /// [`cauldrun_scheduler::Dispatch::try_for_each_short_circuit`].
    ///
    /// - If the certified global lower bound reaches `>= lower_bound`, returns
    ///   immediately proving no violating point exists anywhere in `domain`
    ///   (`opt.lower_bound() >= lower_bound`).
    /// - The instant ANY parallel sub-box evaluation finds a certified
    ///   counterexample witness $\hat{\mathbf{x}}$ with
    ///   $\overline{f(\hat{\mathbf{x}})} < \text{lower\_bound}$, sibling sub-box
    ///   evaluations abort in `< 1 µs` and the returned [`CertifiedOptimum`]
    ///   carries that counterexample in `witness_point` with
    ///   `opt.upper_bound() < lower_bound` and [`TerminationReason::TargetReached`].
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, non-finite `lower_bound`, empty/unbounded boxes, invalid
    /// options, or evaluator domain errors.
    #[cfg(feature = "parallel")]
    pub fn certify_lower_bound_parallel<const D: usize, const ORD: usize, F>(
        &self,
        domain: [Interval<f64>; D],
        lower_bound: f64,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
        budget: EvalBudget,
        f_tm: F,
    ) -> Result<CertifiedOptimum<D>>
    where
        F: Fn(
                &[MultiTaylorModel<f64, D, ORD>; D],
            ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>
            + Sync,
    {
        if !lower_bound.is_finite() {
            return Err(Error::InvalidParameter("lower_bound must be finite"));
        }

        run_bnb_certify_lower_bound_parallel::<D, ORD, _>(
            domain,
            lower_bound,
            self.options,
            scheduler,
            ctx,
            budget,
            &f_tm,
        )
    }
}

#[inline]
fn negate_optimum<const D: usize>(neg_min: CertifiedOptimum<D>) -> CertifiedOptimum<D> {
    CertifiedOptimum {
        value_enclosure: -neg_min.value_enclosure,
        witness_point: neg_min.witness_point,
        optimizer_boxes: neg_min.optimizer_boxes,
        boxes_evaluated: neg_min.boxes_evaluated,
        boxes_pruned: neg_min.boxes_pruned,
        converged: neg_min.converged,
        termination: neg_min.termination,
    }
}

#[derive(Clone, Debug)]
struct QueueNode<const D: usize> {
    lower_bound: f64,
    width: f64,
    split_axis: usize,
    bounds: [Interval<f64>; D],
}

impl<const D: usize> PartialEq for QueueNode<D> {
    fn eq(&self, other: &Self) -> bool {
        self.lower_bound.to_bits() == other.lower_bound.to_bits()
            && self.width.to_bits() == other.width.to_bits()
    }
}

impl<const D: usize> Eq for QueueNode<D> {}

impl<const D: usize> PartialOrd for QueueNode<D> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<const D: usize> Ord for QueueNode<D> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lower_bound
            .total_cmp(&self.lower_bound)
            .then_with(|| self.width.total_cmp(&other.width))
    }
}

struct ChildEval<const D: usize> {
    pruned: bool,
    lower_bound: f64,
    width: f64,
    split_axis: usize,
    bounds: [Interval<f64>; D],
    incumbent: Option<(f64, [f64; D])>,
}

fn map_enclosure_err(err: EnclosureError) -> Error {
    match err {
        EnclosureError::NaN | EnclosureError::Indeterminate | EnclosureError::InfinitePoint => {
            Error::NonFinite
        }
        EnclosureError::Empty
        | EnclosureError::ReversedBounds
        | EnclosureError::DivisionByZero
        | EnclosureError::OutsideDomain
        | EnclosureError::InvalidDecimal => Error::InvalidParameter("interval enclosure failure"),
    }
}

fn validate_domain<const D: usize>(domain: &[Interval<f64>; D]) -> Result<()> {
    if D == 0 {
        return Err(Error::InvalidParameter(
            "certified box dimension must be >= 1",
        ));
    }

    for iv in domain {
        if iv.is_empty() || !iv.is_bounded() {
            return Err(Error::InvalidParameter(
                "certified domain intervals must be non-empty and bounded",
            ));
        }
    }

    Ok(())
}

fn box_max_width_and_axis<const D: usize>(b: &[Interval<f64>; D]) -> (f64, usize) {
    let mut best_w = 0.0_f64;
    let mut best_axis = 0_usize;

    for (axis, iv) in b.iter().enumerate() {
        let w = iv.width().unwrap_or(0.0);

        if w > best_w {
            best_w = w;
            best_axis = axis;
        }
    }

    (best_w, best_axis)
}

fn box_midpoint<const D: usize>(b: &[Interval<f64>; D]) -> Option<[f64; D]> {
    let mut mid = [0.0_f64; D];

    for (axis, iv) in b.iter().enumerate() {
        mid[axis] = iv.midpoint()?;
    }

    Some(mid)
}

fn choose_smear_axis<const D: usize, const ORD: usize>(
    b: &[Interval<f64>; D],
    tm: &MultiTaylorModel<f64, D, ORD>,
) -> usize {
    let (_, widest_axis) = box_max_width_and_axis(b);

    if ORD == 0 {
        return widest_axis;
    }

    let mut best_axis = widest_axis;
    let mut best_smear = -1.0_f64;
    let mut best_width = -1.0_f64;

    for axis in 0..D {
        if b[axis].bisect().is_none() {
            continue;
        }

        let w = b[axis].width().unwrap_or(0.0);
        let mut e1 = [0_u8; D];
        e1[axis] = 1;
        let c1 = tm.coeff(e1).abs();

        let c2 = if ORD >= 2 {
            let mut e2 = [0_u8; D];
            e2[axis] = 2;
            tm.coeff(e2).abs()
        } else {
            0.0
        };

        let smear = c1 + c2;

        if smear.is_finite() && (smear > best_smear || (smear == best_smear && w > best_width)) {
            best_smear = smear;
            best_width = w;
            best_axis = axis;
        }
    }

    if best_smear > 0.0 {
        best_axis
    } else {
        widest_axis
    }
}

fn candidate_from_tm<const D: usize, const ORD: usize>(
    b: &[Interval<f64>; D],
    tm: &MultiTaylorModel<f64, D, ORD>,
) -> Option<([f64; D], [f64; D])> {
    if ORD == 0 {
        return None;
    }

    let mut t_star = [0.0_f64; D];
    let mut x_star = [0.0_f64; D];

    for axis in 0..D {
        let (lo, hi) = b[axis].bounds()?;
        let mid = b[axis].midpoint()?;
        let rad = 0.5 * (hi - lo);

        if rad <= 0.0 {
            t_star[axis] = 0.0;
            x_star[axis] = mid;
            continue;
        }

        let mut e1 = [0_u8; D];
        e1[axis] = 1;
        let c1 = tm.coeff(e1);

        let t_ax = if ORD >= 2 {
            let mut e2 = [0_u8; D];
            e2[axis] = 2;
            let c2 = tm.coeff(e2);

            if c2 > 1e-14 {
                (-c1 / (2.0 * c2)).clamp(-1.0, 1.0)
            } else if c1 > 0.0 {
                -1.0
            } else if c1 < 0.0 {
                1.0
            } else {
                0.0
            }
        } else if c1 > 0.0 {
            -1.0
        } else if c1 < 0.0 {
            1.0
        } else {
            0.0
        };

        t_star[axis] = t_ax;
        x_star[axis] = (mid + rad * t_ax).clamp(lo, hi);
    }

    Some((t_star, x_star))
}

fn eval_point_certified<const D: usize, const ORD: usize, F>(
    pt: &[f64; D],
    f_tm: &F,
) -> core::result::Result<Interval<f64>, EnclosureError>
where
    F: Fn(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
{
    let mut point_box = [Interval::ZERO; D];

    for axis in 0..D {
        point_box[axis] = Interval::point(pt[axis])?;
    }

    let vars = MultiTaylorModel::<f64, D, ORD>::variables(point_box)?;
    let tm = f_tm(&vars)?;

    Ok(tm.enclosure())
}

fn eval_child_box<const D: usize, const ORD: usize, F, P>(
    domain: &[Interval<f64>; D],
    child_raw: [Interval<f64>; D],
    current_best_upper: f64,
    f_tm: &F,
    prune: &P,
) -> Result<ChildEval<D>>
where
    F: Fn(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
    P: Fn(&[Interval<f64>; D], [Interval<f64>; D]) -> Option<[Interval<f64>; D]>,
{
    let Some(child) = prune(domain, child_raw) else {
        return Ok(ChildEval {
            pruned: true,
            lower_bound: f64::INFINITY,
            width: 0.0,
            split_axis: 0,
            bounds: child_raw,
            incumbent: None,
        });
    };

    let vars = MultiTaylorModel::<f64, D, ORD>::variables(child).map_err(map_enclosure_err)?;
    let tm = f_tm(&vars).map_err(map_enclosure_err)?;
    let enc = tm.enclosure();

    let Some(lb) = enc.lower() else {
        return Ok(ChildEval {
            pruned: true,
            lower_bound: f64::INFINITY,
            width: 0.0,
            split_axis: 0,
            bounds: child,
            incumbent: None,
        });
    };

    let mut local_best = current_best_upper;
    let mut incumbent = None;

    // Fast certified midpoint incumbent directly from TM constant + remainder via eval_point(0).
    if let Some(mid) = box_midpoint(&child) {
        if let Ok(mid_iv) = tm.eval_point([0.0; D])
            && let Some(mid_hi) = mid_iv.upper()
            && mid_hi.is_finite()
            && mid_hi < local_best
        {
            local_best = mid_hi;
            incumbent = Some((mid_hi, mid));
        }

        if lb <= local_best
            && let Some((t_star, x_star)) = candidate_from_tm::<D, ORD>(&child, &tm)
        {
            let promising = tm
                .eval_point(t_star)
                .ok()
                .and_then(Interval::lower)
                .is_none_or(|lo| lo < local_best);

            if promising
                && let Ok(pt_iv) = eval_point_certified(&x_star, f_tm)
                && let Some(pt_hi) = pt_iv.upper()
                && pt_hi.is_finite()
                && pt_hi < local_best
            {
                local_best = pt_hi;
                incumbent = Some((pt_hi, x_star));
            }
        }
    }

    if lb > local_best {
        return Ok(ChildEval {
            pruned: true,
            lower_bound: lb,
            width: 0.0,
            split_axis: 0,
            bounds: child,
            incumbent,
        });
    }

    let (width, _) = box_max_width_and_axis(&child);
    let split_axis = choose_smear_axis::<D, ORD>(&child, &tm);

    Ok(ChildEval {
        pruned: false,
        lower_bound: lb,
        width,
        split_axis,
        bounds: child,
        incumbent,
    })
}

fn effective_box_cap(options: CertifiedGlobalOptions, budget: EvalBudget) -> usize {
    budget
        .max_evaluations
        .map_or(options.max_boxes, |lim| options.max_boxes.min(lim))
}

#[cfg(feature = "parallel")]
#[derive(Clone, Copy)]
struct ParallelWaveCtx<'a> {
    scheduler: &'a cauldrun_scheduler::WorkScheduler,
    priority: cauldrun_core::JobPriority,
    exec_ctx: Option<&'a alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>>,
}

#[derive(Clone, Copy)]
struct BnbSummary<const D: usize> {
    best_upper: f64,
    witness_point: [f64; D],
    boxes_evaluated: usize,
    boxes_pruned: usize,
    termination: TerminationReason,
}

fn finalize_certified<const D: usize>(
    mut heap: BinaryHeap<QueueNode<D>>,
    mut finished: Vec<QueueNode<D>>,
    summary: BnbSummary<D>,
    options: CertifiedGlobalOptions,
) -> Result<CertifiedOptimum<D>> {
    let BnbSummary {
        best_upper,
        witness_point,
        boxes_evaluated,
        boxes_pruned,
        termination,
    } = summary;

    while let Some(item) = heap.pop() {
        if item.lower_bound <= best_upper {
            finished.push(item);
        }
    }

    finished.retain(|item| item.lower_bound <= best_upper);

    let global_lower = finished
        .iter()
        .map(|item| item.lower_bound)
        .fold(best_upper, f64::min);

    let value_enclosure =
        Interval::from_bounds(global_lower, best_upper).map_err(map_enclosure_err)?;
    let all_small = finished.iter().all(|item| item.width <= options.box_tol);
    let converged = (best_upper - global_lower) <= options.value_tol || all_small;

    let optimizer_boxes: Vec<[Interval<f64>; D]> =
        finished.into_iter().map(|item| item.bounds).collect();

    Ok(CertifiedOptimum {
        value_enclosure,
        witness_point,
        optimizer_boxes,
        boxes_evaluated,
        boxes_pruned,
        converged,
        termination,
    })
}

fn run_bnb_serial<const D: usize, const ORD: usize, F, P, S>(
    domain: [Interval<f64>; D],
    options: CertifiedGlobalOptions,
    budget: EvalBudget,
    stop: &S,
    f_tm: &F,
    prune: P,
) -> Result<CertifiedOptimum<D>>
where
    F: Fn(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
    P: Fn(&[Interval<f64>; D], [Interval<f64>; D]) -> Option<[Interval<f64>; D]>,
    S: StopSignal + ?Sized,
{
    validate_domain(&domain)?;
    options.validate()?;

    let box_cap = effective_box_cap(options, budget);
    let mut best_upper = f64::INFINITY;
    let mut witness_point =
        box_midpoint(&domain).ok_or(Error::InvalidParameter("domain midpoint unavailable"))?;
    let mut boxes_evaluated = 0_usize;
    let mut boxes_pruned = 0_usize;

    if let Ok(iv) = eval_point_certified(&witness_point, f_tm)
        && let Some(hi) = iv.upper()
        && hi.is_finite()
    {
        best_upper = hi;
    }

    let mut heap: BinaryHeap<QueueNode<D>> = BinaryHeap::new();
    let mut finished: Vec<QueueNode<D>> = Vec::new();
    let mut min_finished_lb = f64::INFINITY;

    let root_eval = eval_child_box::<D, ORD, _, _>(&domain, domain, best_upper, f_tm, &prune)?;
    boxes_evaluated += 1;

    if let Some((hi, pt)) = root_eval.incumbent
        && hi < best_upper
    {
        best_upper = hi;
        witness_point = pt;
    }

    if !root_eval.pruned {
        heap.push(QueueNode {
            lower_bound: root_eval.lower_bound,
            width: root_eval.width,
            split_axis: root_eval.split_axis,
            bounds: root_eval.bounds,
        });
    } else {
        boxes_pruned += 1;
    }

    let mut termination = TerminationReason::ValueTolerance;

    while let Some(item) = heap.pop() {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            heap.push(item);
            termination = TerminationReason::Cancelled;
            break;
        }

        if item.lower_bound > best_upper {
            boxes_pruned += 1;
            continue;
        }

        let global_lb = min_finished_lb.min(item.lower_bound);

        if best_upper - global_lb <= options.value_tol {
            finished.push(item);
            termination = TerminationReason::ValueTolerance;
            break;
        }

        if let Some(target) = budget.target_value
            && best_upper <= target
            && best_upper - global_lb <= options.value_tol.max(1e-6)
        {
            finished.push(item);
            termination = TerminationReason::TargetReached;
            break;
        }

        if item.width <= options.box_tol {
            min_finished_lb = min_finished_lb.min(item.lower_bound);
            finished.push(item);
            continue;
        }

        if boxes_evaluated >= box_cap {
            finished.push(item);
            termination = TerminationReason::BudgetExhausted;
            break;
        }

        let split_axis = if item.bounds[item.split_axis].bisect().is_some() {
            item.split_axis
        } else {
            box_max_width_and_axis(&item.bounds).1
        };

        let Some((lo_half, hi_half)) = item.bounds[split_axis].bisect() else {
            min_finished_lb = min_finished_lb.min(item.lower_bound);
            finished.push(item);
            continue;
        };

        let mut left = item.bounds;
        left[split_axis] = lo_half;
        let mut right = item.bounds;
        right[split_axis] = hi_half;

        for child_raw in [left, right] {
            if boxes_evaluated >= box_cap {
                let (w, axis) = box_max_width_and_axis(&child_raw);
                min_finished_lb = min_finished_lb.min(item.lower_bound);
                finished.push(QueueNode {
                    lower_bound: item.lower_bound,
                    width: w,
                    split_axis: axis,
                    bounds: child_raw,
                });
                termination = TerminationReason::BudgetExhausted;
                continue;
            }

            let eval =
                eval_child_box::<D, ORD, _, _>(&domain, child_raw, best_upper, f_tm, &prune)?;
            boxes_evaluated += 1;

            if let Some((hi, pt)) = eval.incumbent
                && hi < best_upper
            {
                best_upper = hi;
                witness_point = pt;
            }

            if eval.pruned || eval.lower_bound > best_upper {
                boxes_pruned += 1;
                continue;
            }

            let node = QueueNode {
                lower_bound: eval.lower_bound,
                width: eval.width,
                split_axis: eval.split_axis,
                bounds: eval.bounds,
            };

            if node.width <= options.box_tol {
                min_finished_lb = min_finished_lb.min(node.lower_bound);
                finished.push(node);
            } else {
                heap.push(node);
            }
        }
    }

    if heap.is_empty() && termination == TerminationReason::ValueTolerance {
        let global_lb = finished
            .iter()
            .map(|item| item.lower_bound)
            .fold(best_upper, f64::min);

        if best_upper - global_lb > options.value_tol {
            termination = TerminationReason::StepTolerance;
        }
    }

    finalize_certified(
        heap,
        finished,
        BnbSummary {
            best_upper,
            witness_point,
            boxes_evaluated,
            boxes_pruned,
            termination,
        },
        options,
    )
}

#[cfg(feature = "parallel")]
fn run_bnb_parallel<const D: usize, const ORD: usize, F, P, S>(
    domain: [Interval<f64>; D],
    options: CertifiedGlobalOptions,
    wave_ctx: ParallelWaveCtx<'_>,
    budget: EvalBudget,
    stop: &S,
    f_tm: &F,
    prune: P,
) -> Result<CertifiedOptimum<D>>
where
    F: Fn(
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>
        + Sync,
    P: Fn(&[Interval<f64>; D], [Interval<f64>; D]) -> Option<[Interval<f64>; D]> + Sync,
    S: StopSignal + Sync + ?Sized,
{
    let ParallelWaveCtx {
        scheduler,
        priority,
        exec_ctx,
    } = wave_ctx;

    validate_domain(&domain)?;
    options.validate()?;

    let box_cap = effective_box_cap(options, budget);
    let mut best_upper = f64::INFINITY;
    let mut witness_point =
        box_midpoint(&domain).ok_or(Error::InvalidParameter("domain midpoint unavailable"))?;
    let mut boxes_evaluated = 0_usize;
    let mut boxes_pruned = 0_usize;

    if let Ok(iv) = eval_point_certified(&witness_point, f_tm)
        && let Some(hi) = iv.upper()
        && hi.is_finite()
    {
        best_upper = hi;
    }

    let mut heap: BinaryHeap<QueueNode<D>> = BinaryHeap::new();
    let mut finished: Vec<QueueNode<D>> = Vec::new();
    let mut min_finished_lb = f64::INFINITY;

    let root_eval = eval_child_box::<D, ORD, _, _>(&domain, domain, best_upper, f_tm, &prune)?;
    boxes_evaluated += 1;

    if let Some((hi, pt)) = root_eval.incumbent
        && hi < best_upper
    {
        best_upper = hi;
        witness_point = pt;
    }

    if !root_eval.pruned {
        heap.push(QueueNode {
            lower_bound: root_eval.lower_bound,
            width: root_eval.width,
            split_axis: root_eval.split_axis,
            bounds: root_eval.bounds,
        });
    } else {
        boxes_pruned += 1;
    }

    let mut termination = TerminationReason::ValueTolerance;
    let mut pending_children: Vec<([Interval<f64>; D], f64)> =
        Vec::with_capacity(2 * options.parallel_batch_size);

    while !heap.is_empty() {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            termination = TerminationReason::Cancelled;
            break;
        }

        // Check global gap against lowest active node before expanding a wave.
        while let Some(top) = heap.peek() {
            if top.lower_bound > best_upper {
                let _ = heap.pop();
                boxes_pruned += 1;
            } else {
                break;
            }
        }

        let Some(top) = heap.peek() else {
            break;
        };

        let global_lb = min_finished_lb.min(top.lower_bound);

        if best_upper - global_lb <= options.value_tol {
            termination = TerminationReason::ValueTolerance;
            break;
        }

        if boxes_evaluated >= box_cap {
            termination = TerminationReason::BudgetExhausted;
            break;
        }

        pending_children.clear();
        let remaining_slots = box_cap.saturating_sub(boxes_evaluated);
        let max_parents = options.parallel_batch_size.min(remaining_slots.div_ceil(2));

        for _ in 0..max_parents {
            let Some(item) = heap.pop() else {
                break;
            };

            if item.lower_bound > best_upper {
                boxes_pruned += 1;
                continue;
            }

            if item.width <= options.box_tol {
                min_finished_lb = min_finished_lb.min(item.lower_bound);
                finished.push(item);
                continue;
            }

            let split_axis = if item.bounds[item.split_axis].bisect().is_some() {
                item.split_axis
            } else {
                box_max_width_and_axis(&item.bounds).1
            };

            let Some((lo_half, hi_half)) = item.bounds[split_axis].bisect() else {
                min_finished_lb = min_finished_lb.min(item.lower_bound);
                finished.push(item);
                continue;
            };

            let mut left = item.bounds;
            left[split_axis] = lo_half;
            let mut right = item.bounds;
            right[split_axis] = hi_half;

            pending_children.push((left, item.lower_bound));

            if pending_children.len() < remaining_slots {
                pending_children.push((right, item.lower_bound));
            } else {
                let (w, axis) = box_max_width_and_axis(&right);
                min_finished_lb = min_finished_lb.min(item.lower_bound);
                finished.push(QueueNode {
                    lower_bound: item.lower_bound,
                    width: w,
                    split_axis: axis,
                    bounds: right,
                });
            }
        }

        if pending_children.is_empty() {
            continue;
        }

        let wave_upper = best_upper;
        let eval_results = if let Some(ctx) = exec_ctx {
            match scheduler.with_context(ctx).grain(1).map_index(
                pending_children.len(),
                |idx, task_ctx| {
                    if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                        return Err(Error::Cancelled);
                    }

                    let (child_raw, _) = pending_children[idx];
                    eval_child_box::<D, ORD, _, _>(&domain, child_raw, wave_upper, f_tm, &prune)
                },
            ) {
                Ok(results) => results,
                Err(_) => {
                    for &(child_raw, parent_lb) in &pending_children {
                        let (w, axis) = box_max_width_and_axis(&child_raw);
                        min_finished_lb = min_finished_lb.min(parent_lb);
                        finished.push(QueueNode {
                            lower_bound: parent_lb,
                            width: w,
                            split_axis: axis,
                            bounds: child_raw,
                        });
                    }

                    termination = TerminationReason::Cancelled;
                    break;
                }
            }
        } else {
            scheduler.par_map_indexed(pending_children.len(), priority, |idx, _| {
                stop.wait_if_paused();
                let (child_raw, _) = pending_children[idx];
                eval_child_box::<D, ORD, _, _>(&domain, child_raw, wave_upper, f_tm, &prune)
            })
        };

        // Merge wave results in strict deterministic index order!
        let mut wave_cancelled = false;

        for (idx, res) in eval_results.into_iter().enumerate() {
            let eval = match res {
                Ok(ev) => ev,
                Err(Error::Cancelled) if exec_ctx.is_some() => {
                    let (child_raw, parent_lb) = pending_children[idx];
                    let (w, axis) = box_max_width_and_axis(&child_raw);
                    min_finished_lb = min_finished_lb.min(parent_lb);
                    finished.push(QueueNode {
                        lower_bound: parent_lb,
                        width: w,
                        split_axis: axis,
                        bounds: child_raw,
                    });
                    wave_cancelled = true;
                    continue;
                }
                Err(err) => return Err(err),
            };

            boxes_evaluated += 1;

            if let Some((hi, pt)) = eval.incumbent
                && hi < best_upper
            {
                best_upper = hi;
                witness_point = pt;
            }

            if eval.pruned || eval.lower_bound > best_upper {
                boxes_pruned += 1;
                continue;
            }

            let node = QueueNode {
                lower_bound: eval.lower_bound,
                width: eval.width,
                split_axis: eval.split_axis,
                bounds: eval.bounds,
            };

            if node.width <= options.box_tol {
                min_finished_lb = min_finished_lb.min(node.lower_bound);
                finished.push(node);
            } else {
                heap.push(node);
            }
        }

        if wave_cancelled {
            termination = TerminationReason::Cancelled;
            break;
        }
    }

    finalize_certified(
        heap,
        finished,
        BnbSummary {
            best_upper,
            witness_point,
            boxes_evaluated,
            boxes_pruned,
            termination,
        },
        options,
    )
}

#[cfg(feature = "parallel")]
fn run_bnb_certify_lower_bound_parallel<const D: usize, const ORD: usize, F>(
    domain: [Interval<f64>; D],
    lower_bound: f64,
    options: CertifiedGlobalOptions,
    scheduler: &cauldrun_scheduler::WorkScheduler,
    ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
    budget: EvalBudget,
    f_tm: &F,
) -> Result<CertifiedOptimum<D>>
where
    F: Fn(
            &[MultiTaylorModel<f64, D, ORD>; D],
        ) -> core::result::Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>
        + Sync,
{
    use std::sync::Mutex;

    enum CertifyAbort<const D: usize> {
        Counterexample { upper: f64, point: [f64; D] },
        EvalError(Error),
        Cancelled,
    }

    validate_domain(&domain)?;
    options.validate()?;

    let box_cap = effective_box_cap(options, budget);
    let mut best_upper = f64::INFINITY;
    let mut witness_point =
        box_midpoint(&domain).ok_or(Error::InvalidParameter("domain midpoint unavailable"))?;
    let mut boxes_evaluated = 0_usize;
    let mut boxes_pruned = 0_usize;

    if let Ok(iv) = eval_point_certified(&witness_point, f_tm)
        && let Some(hi) = iv.upper()
        && hi.is_finite()
    {
        best_upper = hi;
    }

    let mut heap: BinaryHeap<QueueNode<D>> = BinaryHeap::new();
    let mut finished: Vec<QueueNode<D>> = Vec::new();
    let mut min_finished_lb = f64::INFINITY;

    let root_eval =
        eval_child_box::<D, ORD, _, _>(&domain, domain, best_upper, f_tm, &|_, b| Some(b))?;
    boxes_evaluated += 1;

    if let Some((hi, pt)) = root_eval.incumbent
        && hi < best_upper
    {
        best_upper = hi;
        witness_point = pt;
    }

    if !root_eval.pruned {
        heap.push(QueueNode {
            lower_bound: root_eval.lower_bound,
            width: root_eval.width,
            split_axis: root_eval.split_axis,
            bounds: root_eval.bounds,
        });
    } else {
        boxes_pruned += 1;
    }

    let mut termination = TerminationReason::ValueTolerance;
    let mut pending_children: Vec<([Interval<f64>; D], f64)> =
        Vec::with_capacity(2 * options.parallel_batch_size);

    while !heap.is_empty() {
        if ctx.check_checkpoint().is_err() {
            termination = TerminationReason::Cancelled;
            break;
        }

        if best_upper < lower_bound {
            termination = TerminationReason::TargetReached;
            break;
        }

        while let Some(top) = heap.peek() {
            if top.lower_bound > best_upper {
                let _ = heap.pop();
                boxes_pruned += 1;
            } else {
                break;
            }
        }

        let Some(top) = heap.peek() else {
            break;
        };

        let global_lb = min_finished_lb.min(top.lower_bound);

        if global_lb >= lower_bound {
            termination = TerminationReason::TargetReached;
            break;
        }

        if best_upper - global_lb <= options.value_tol {
            termination = TerminationReason::ValueTolerance;
            break;
        }

        if boxes_evaluated >= box_cap {
            termination = TerminationReason::BudgetExhausted;
            break;
        }

        pending_children.clear();
        let remaining_slots = box_cap.saturating_sub(boxes_evaluated);
        let max_parents = options.parallel_batch_size.min(remaining_slots.div_ceil(2));

        for _ in 0..max_parents {
            let Some(item) = heap.pop() else {
                break;
            };

            if item.lower_bound > best_upper {
                boxes_pruned += 1;
                continue;
            }

            if item.width <= options.box_tol {
                min_finished_lb = min_finished_lb.min(item.lower_bound);
                finished.push(item);
                continue;
            }

            let split_axis = if item.bounds[item.split_axis].bisect().is_some() {
                item.split_axis
            } else {
                box_max_width_and_axis(&item.bounds).1
            };

            let Some((lo_half, hi_half)) = item.bounds[split_axis].bisect() else {
                min_finished_lb = min_finished_lb.min(item.lower_bound);
                finished.push(item);
                continue;
            };

            let mut left = item.bounds;
            left[split_axis] = lo_half;
            let mut right = item.bounds;
            right[split_axis] = hi_half;

            pending_children.push((left, item.lower_bound));

            if pending_children.len() < remaining_slots {
                pending_children.push((right, item.lower_bound));
            } else {
                let (w, axis) = box_max_width_and_axis(&right);
                min_finished_lb = min_finished_lb.min(item.lower_bound);
                finished.push(QueueNode {
                    lower_bound: item.lower_bound,
                    width: w,
                    split_axis: axis,
                    bounds: right,
                });
            }
        }

        if pending_children.is_empty() {
            continue;
        }

        let wave_upper = best_upper;
        let slots: Vec<Mutex<Option<ChildEval<D>>>> = (0..pending_children.len())
            .map(|_| Mutex::new(None))
            .collect();

        let wave_res = scheduler
            .with_context(ctx)
            .grain(1)
            .on_cancel(|| CertifyAbort::Cancelled)
            .try_for_each_short_circuit(pending_children.len(), |idx, task_ctx| {
                if ctx.check_checkpoint().is_err() {
                    return Err(CertifyAbort::Cancelled);
                }

                if task_ctx.is_cancelled() {
                    return Ok(());
                }

                let (child_raw, _) = pending_children[idx];
                let eval = eval_child_box::<D, ORD, _, _>(
                    &domain,
                    child_raw,
                    wave_upper,
                    f_tm,
                    &|_, b| Some(b),
                )
                .map_err(CertifyAbort::EvalError)?;

                let counterexample = eval
                    .incumbent
                    .filter(|(hi, _)| hi.is_finite() && *hi < lower_bound);

                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(eval);

                if let Some((upper, point)) = counterexample {
                    return Err(CertifyAbort::Counterexample { upper, point });
                }

                Ok(())
            });

        for (idx, slot) in slots.into_iter().enumerate() {
            let maybe_eval = slot.into_inner().unwrap_or_else(|e| e.into_inner());

            if let Some(eval) = maybe_eval {
                boxes_evaluated += 1;

                if let Some((hi, pt)) = eval.incumbent
                    && hi < best_upper
                {
                    best_upper = hi;
                    witness_point = pt;
                }

                if eval.pruned || eval.lower_bound > best_upper {
                    boxes_pruned += 1;
                    continue;
                }

                let node = QueueNode {
                    lower_bound: eval.lower_bound,
                    width: eval.width,
                    split_axis: eval.split_axis,
                    bounds: eval.bounds,
                };

                if node.width <= options.box_tol {
                    min_finished_lb = min_finished_lb.min(node.lower_bound);
                    finished.push(node);
                } else {
                    heap.push(node);
                }
            } else {
                let (child_raw, parent_lb) = pending_children[idx];
                let (w, axis) = box_max_width_and_axis(&child_raw);
                min_finished_lb = min_finished_lb.min(parent_lb);
                finished.push(QueueNode {
                    lower_bound: parent_lb,
                    width: w,
                    split_axis: axis,
                    bounds: child_raw,
                });
            }
        }

        match wave_res {
            Ok(()) => {}
            Err((_, CertifyAbort::Counterexample { upper, point })) => {
                if upper < best_upper {
                    best_upper = upper;
                    witness_point = point;
                }

                termination = TerminationReason::TargetReached;
                break;
            }
            Err((_, CertifyAbort::Cancelled)) => {
                termination = TerminationReason::Cancelled;
                break;
            }
            Err((_, CertifyAbort::EvalError(err))) => return Err(err),
        }
    }

    finalize_certified(
        heap,
        finished,
        BnbSummary {
            best_upper,
            witness_point,
            boxes_evaluated,
            boxes_pruned,
            termination,
        },
        options,
    )
}

/// Sound first-order monotonicity face-pruning, second-order 1×1 & 2×2 Hessian
/// principal-minor non-convexity rejection, and N-D Krawczyk stationary contraction.
fn prune_monotonicity_hessian_krawczyk<const D: usize, G, H>(
    root: &[Interval<f64>; D],
    mut b: [Interval<f64>; D],
    grad_iv: &G,
    hess_iv: &H,
) -> Option<[Interval<f64>; D]>
where
    G: Fn(&[Interval<f64>; D]) -> [Interval<f64>; D],
    H: Fn(&[Interval<f64>; D]) -> [[Interval<f64>; D]; D],
{
    let g = grad_iv(&b);

    // 1. First-order monotonicity face pruning.
    for axis in 0..D {
        let (r_lo, r_hi) = root[axis].bounds()?;
        let (b_lo, b_hi) = b[axis].bounds()?;
        let (g_lo, g_hi) = g[axis].bounds()?;

        if g_lo > 0.0 {
            if b_lo > r_lo {
                return None;
            }

            b[axis] = Interval::point(r_lo).ok()?;
        } else if g_hi < 0.0 {
            if b_hi < r_hi {
                return None;
            }

            b[axis] = Interval::point(r_hi).ok()?;
        }
    }

    // Track which axes lie strictly inside the root box interior.
    let mut is_interior = [false; D];
    let mut all_interior = true;

    for axis in 0..D {
        let (r_lo, r_hi) = root[axis].bounds()?;
        let (b_lo, b_hi) = b[axis].bounds()?;
        let strict = b_lo > r_lo && b_hi < r_hi;
        is_interior[axis] = strict;

        if !strict {
            all_interior = false;
        }
    }

    if !is_interior.iter().any(|&flag| flag) {
        return Some(b);
    }

    let h = hess_iv(&b);

    // 2. Second-order 1x1 diagonal convexity check on every strictly interior axis.
    for axis in 0..D {
        if is_interior[axis]
            && let Some(h_hi) = h[axis][axis].upper()
            && h_hi < 0.0
        {
            return None;
        }
    }

    // 3. Second-order 2x2 principal minor non-convexity check on pairs of strictly interior axes.
    for i in 0..D {
        if !is_interior[i] {
            continue;
        }

        for j in (i + 1)..D {
            if !is_interior[j] {
                continue;
            }

            let minor = h[i][i] * h[j][j] - h[i][j].square();

            if let Some(m_hi) = minor.upper()
                && m_hi < 0.0
            {
                return None;
            }
        }
    }

    // 4. N-D Krawczyk stationary-point contraction on strictly interior boxes.
    if !all_interior {
        return Some(b);
    }

    let mid = box_midpoint(&b)?;
    let mut mid_box = [Interval::ZERO; D];

    for axis in 0..D {
        mid_box[axis] = Interval::point(mid[axis]).ok()?;
    }

    let g_mid = grad_iv(&mid_box);
    let mut h_mid_f64 = [[0.0_f64; D]; D];

    for i in 0..D {
        for j in 0..D {
            h_mid_f64[i][j] = h[i][j].midpoint()?;
        }
    }

    let Some(y_inv) = invert_small_matrix(&h_mid_f64) else {
        return Some(b);
    };

    let mut dx = [Interval::ZERO; D];

    for axis in 0..D {
        dx[axis] = b[axis] - mid_box[axis];
    }

    // Compute K(b) = m - Y g(m) + (I - Y H(b)) (b - m) in outward-rounded Interval arithmetic.
    let mut contracted = b;

    for i in 0..D {
        let mut yg = Interval::ZERO;

        for k in 0..D {
            let y_ik = Interval::point(y_inv[i][k]).ok()?;
            yg += y_ik * g_mid[k];
        }

        let mut corr = Interval::ZERO;

        for j in 0..D {
            let mut yh_ij = Interval::ZERO;

            for k in 0..D {
                let y_ik = Interval::point(y_inv[i][k]).ok()?;
                yh_ij += y_ik * h[k][j];
            }

            let eye = if i == j {
                Interval::ONE
            } else {
                Interval::ZERO
            };
            corr += (eye - yh_ij) * dx[j];
        }

        let k_i = mid_box[i] - yg + corr;
        let next = b[i].intersection(k_i);

        if next.is_empty() {
            return None;
        }

        contracted[i] = next;
    }

    Some(contracted)
}

/// Invert a small dense $D \times D$ matrix in `f64` via partial-pivoting Gauss–Jordan.
fn invert_small_matrix<const D: usize>(mat: &[[f64; D]; D]) -> Option<[[f64; D]; D]> {
    let mut a = *mat;
    let mut inv = [[0.0_f64; D]; D];
    let mut scale = 0.0_f64;

    for i in 0..D {
        inv[i][i] = 1.0;

        for &val in &a[i] {
            if !val.is_finite() {
                return None;
            }

            scale = scale.max(val.abs());
        }
    }

    if scale == 0.0 {
        return None;
    }

    let eps = 1e-12 * scale;

    for col in 0..D {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();

        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();

            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }

        if pivot_abs <= eps {
            return None;
        }

        if pivot_row != col {
            a.swap(col, pivot_row);
            inv.swap(col, pivot_row);
        }

        let inv_piv = 1.0 / a[col][col];

        for j in 0..D {
            a[col][j] *= inv_piv;
            inv[col][j] *= inv_piv;
        }

        for row in 0..D {
            if row == col {
                continue;
            }

            let factor = a[row][col];

            if factor != 0.0 {
                for j in 0..D {
                    a[row][j] -= factor * a[col][j];
                    inv[row][j] -= factor * inv[col][j];
                }
            }
        }
    }

    Some(inv)
}
