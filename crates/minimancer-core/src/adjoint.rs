//! First-class reverse-mode adjoint / Vector-Jacobian Product (`VJP`) traits,
//! solve counters, and zero-overhead adapters bridging adjoint problems directly
//! into `minimancer`'s [`Objective`], [`LeastSquaresResidual`], and
//! [`ConstrainedProblem`] solver traits without finite-difference fallback.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::{Bounds, ConstrainedProblem, Error, LeastSquaresResidual, Objective, Result};

/// Inline stack scratch capacity for zero-allocation multi-output VJP and
/// constrained adapter evaluations when `num_outputs <= ADJOINT_STACK_CAP`.
const ADJOINT_STACK_CAP: usize = 64;

/// Exact forward and reverse-mode adjoint solve counters for verifying
/// $O(1)$ forward-solve scaling as parameter count $P$ grows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdjointEvalStats {
    /// Total number of forward evaluations (value, residual, or output solves).
    pub forward_evals: usize,
    /// Total number of reverse-mode adjoint back-solves (each scalar gradient,
    /// VJP, or Jacobian row back-solve).
    pub adjoint_evals: usize,
}

impl AdjointEvalStats {
    /// Construct a new [`AdjointEvalStats`] snapshot.
    #[inline]
    #[must_use]
    pub const fn new(forward_evals: usize, adjoint_evals: usize) -> Self {
        Self {
            forward_evals,
            adjoint_evals,
        }
    }

    /// Total combined forward and adjoint solves (`forward_evals + adjoint_evals`).
    #[inline]
    #[must_use]
    pub const fn total_solves(self) -> usize {
        self.forward_evals.saturating_add(self.adjoint_evals)
    }

    /// Increment the forward evaluation count in place.
    #[inline]
    pub const fn record_forward(&mut self, count: usize) {
        self.forward_evals = self.forward_evals.saturating_add(count);
    }

    /// Increment the adjoint back-solve count in place.
    #[inline]
    pub const fn record_adjoint(&mut self, count: usize) {
        self.adjoint_evals = self.adjoint_evals.saturating_add(count);
    }

    /// Return the componentwise sum of `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        Self {
            forward_evals: self.forward_evals.saturating_add(other.forward_evals),
            adjoint_evals: self.adjoint_evals.saturating_add(other.adjoint_evals),
        }
    }

    /// Ratio of a baseline (e.g., finite-difference) forward evaluation count
    /// over `self.forward_evals` (`>= 10.0` indicates a `>= 10x` forward-solve
    /// reduction).
    #[inline]
    #[must_use]
    pub fn forward_speedup_vs(self, baseline_forward_evals: usize) -> f64 {
        if self.forward_evals == 0 {
            if baseline_forward_evals == 0 {
                1.0
            } else {
                f64::INFINITY
            }
        } else {
            (baseline_forward_evals as f64) / (self.forward_evals as f64)
        }
    }
}

/// Lock-free `#![no_std]` atomic counter recording [`AdjointEvalStats`] behind
/// shared (`&self`) references with zero heap allocations.
#[derive(Debug, Default)]
pub struct AdjointEvalTracker {
    forward_evals: AtomicUsize,
    adjoint_evals: AtomicUsize,
}

impl AdjointEvalTracker {
    /// Construct a zeroed [`AdjointEvalTracker`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            forward_evals: AtomicUsize::new(0),
            adjoint_evals: AtomicUsize::new(0),
        }
    }

    /// Atomically add `count` forward evaluations.
    #[inline]
    pub fn record_forward(&self, count: usize) {
        self.forward_evals.fetch_add(count, Ordering::Relaxed);
    }

    /// Atomically add `count` adjoint back-solves.
    #[inline]
    pub fn record_adjoint(&self, count: usize) {
        self.adjoint_evals.fetch_add(count, Ordering::Relaxed);
    }

    /// Read a point-in-time [`AdjointEvalStats`] snapshot.
    #[inline]
    #[must_use]
    pub fn snapshot(&self) -> AdjointEvalStats {
        AdjointEvalStats {
            forward_evals: self.forward_evals.load(Ordering::Relaxed),
            adjoint_evals: self.adjoint_evals.load(Ordering::Relaxed),
        }
    }

    /// Reset both forward and adjoint counters to zero.
    #[inline]
    pub fn reset(&self) {
        self.forward_evals.store(0, Ordering::Relaxed);
        self.adjoint_evals.store(0, Ordering::Relaxed);
    }
}

impl Clone for AdjointEvalTracker {
    fn clone(&self) -> Self {
        let snap = self.snapshot();

        Self {
            forward_evals: AtomicUsize::new(snap.forward_evals),
            adjoint_evals: AtomicUsize::new(snap.adjoint_evals),
        }
    }
}

/// Scalar objective $f: \mathbb{R}^P \to \mathbb{R}$ equipped with exact
/// reverse-mode adjoint gradient evaluation in one combined call (representing
/// $1$ forward solve + $1$ `ConjTrans` adjoint back-solve instead of $2P$
/// finite-difference solves).
pub trait AdjointObjective {
    /// Number of optimization parameters $P$.
    fn dim(&self) -> usize;

    /// Evaluate the scalar objective $f(x)$ alone ($1$ forward solve, $0$
    /// adjoint back-solves).
    ///
    /// # Errors
    ///
    /// Returns an error if `x` has wrong length, evaluation fails, or $f(x)$
    /// is non-finite.
    fn eval_value(&self, x: &[f64]) -> Result<f64>;

    /// Evaluate both the scalar objective $f(x)$ and its exact gradient
    /// $\nabla f(x) \in \mathbb{R}^P$ into `grad_out` in a single combined call
    /// ($1$ forward solve + $1$ adjoint back-solve).
    ///
    /// # Errors
    ///
    /// Returns an error if `x` or `grad_out` has wrong length, evaluation
    /// fails, or any output is non-finite.
    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64>;

    /// Whether [`Self::eval_hessian`] supplies an exact analytical Hessian.
    #[inline]
    fn has_hessian(&self) -> bool {
        false
    }

    /// Evaluate the symmetric $P \times P$ Hessian $\nabla^2 f(x)$ in row-major
    /// order into `hess_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] by default unless overridden.
    fn eval_hessian(&self, _x: &[f64], _hess_out: &mut [f64]) -> Result<()> {
        Err(Error::NotSupported("analytic hessian not provided"))
    }

    /// Optional componentwise box bounds.
    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

impl<T: AdjointObjective + ?Sized> AdjointObjective for &T {
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }

    #[inline]
    fn eval_value(&self, x: &[f64]) -> Result<f64> {
        (**self).eval_value(x)
    }

    #[inline]
    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        (**self).eval_value_and_grad(x, grad_out)
    }

    #[inline]
    fn has_hessian(&self) -> bool {
        (**self).has_hessian()
    }

    #[inline]
    fn eval_hessian(&self, x: &[f64], hess_out: &mut [f64]) -> Result<()> {
        (**self).eval_hessian(x, hess_out)
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        (**self).bounds()
    }
}

/// Multi-output optimization problem $r: \mathbb{R}^P \to \mathbb{R}^M$
/// supporting reverse-mode Vector-Jacobian Products ($J(x)^\top w$ in $O(1)$
/// adjoint solves) and row-wise Jacobian assembly ($M$ adjoint back-solves,
/// independent of parameter count $P$).
pub trait MultiOutputAdjointProblem {
    /// Number of optimization parameters $P$.
    fn dim(&self) -> usize;

    /// Number of scalar outputs $M$ (residuals, constraints, or combined
    /// objective + constraint specs).
    fn num_outputs(&self) -> usize;

    /// Evaluate the $M$-element output vector $r(x)$ into `outputs_out`
    /// ($1$ forward solve).
    ///
    /// # Errors
    ///
    /// Returns an error if input/output slice lengths mismatch, evaluation
    /// fails, or any output is non-finite.
    fn eval_outputs(&self, x: &[f64], outputs_out: &mut [f64]) -> Result<()>;

    /// Compute the Vector-Jacobian Product $J(x)^\top w \in \mathbb{R}^P$ into
    /// `out_grad` for cotangent weights `weights` (`len == M`) in $O(1)$
    /// adjoint back-solves.
    ///
    /// # Errors
    ///
    /// Returns an error if slice lengths mismatch, evaluation fails, or any
    /// gradient component is non-finite.
    fn vjp(&self, x: &[f64], weights: &[f64], out_grad: &mut [f64]) -> Result<()>;

    /// Evaluate the full $M \times P$ row-major Jacobian
    /// $J_{ij} = \partial r_i / \partial x_j$ into `jac_out` (`len == M * P`)
    /// in $M$ adjoint back-solves (independent of $P$).
    ///
    /// Defaults to calling [`Self::vjp`] for each unit output basis vector
    /// $e_i$ (zero heap allocations for $M \le 64$). Implementors backed by a
    /// factored linear solver can override this to reuse one factorization
    /// across all $M$ right-hand sides.
    ///
    /// # Errors
    ///
    /// Returns an error if slice lengths mismatch or any adjoint solve fails.
    fn jacobian_rows(&self, x: &[f64], jac_out: &mut [f64]) -> Result<()> {
        let p = self.dim();
        let m = self.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(jac_out.len(), m.saturating_mul(p))?;

        with_zeroed_buf(m, |weights| {
            for row in 0..m {
                weights[row] = 1.0;
                let row_out = &mut jac_out[row * p..(row + 1) * p];
                let res = self.vjp(x, weights, row_out);
                weights[row] = 0.0;
                res?;
            }

            Ok(())
        })
    }

    /// Evaluate both $r(x)$ into `outputs_out` and $J(x)^\top w$ into
    /// `out_grad` in a single combined call ($1$ forward solve + $1$ adjoint
    /// back-solve).
    ///
    /// Defaults to invoking [`Self::eval_outputs`] followed by [`Self::vjp`].
    /// Implementors can override this to share the forward state factorization.
    ///
    /// # Errors
    ///
    /// Propagates dimension mismatches or evaluation failures.
    fn eval_outputs_and_vjp(
        &self,
        x: &[f64],
        weights: &[f64],
        outputs_out: &mut [f64],
        out_grad: &mut [f64],
    ) -> Result<()> {
        self.eval_outputs(x, outputs_out)?;
        self.vjp(x, weights, out_grad)
    }

    /// Evaluate both $r(x)$ into `outputs_out` and the full $M \times P$
    /// row-major Jacobian into `jac_out` in a single combined call ($1$ forward
    /// solve + $M$ adjoint back-solves).
    ///
    /// Defaults to invoking [`Self::eval_outputs`] followed by
    /// [`Self::jacobian_rows`].
    ///
    /// # Errors
    ///
    /// Propagates dimension mismatches or evaluation failures.
    fn eval_outputs_and_jacobian(
        &self,
        x: &[f64],
        outputs_out: &mut [f64],
        jac_out: &mut [f64],
    ) -> Result<()> {
        self.eval_outputs(x, outputs_out)?;
        self.jacobian_rows(x, jac_out)
    }

    /// Optional componentwise box bounds.
    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

impl<T: MultiOutputAdjointProblem + ?Sized> MultiOutputAdjointProblem for &T {
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        (**self).num_outputs()
    }

    #[inline]
    fn eval_outputs(&self, x: &[f64], outputs_out: &mut [f64]) -> Result<()> {
        (**self).eval_outputs(x, outputs_out)
    }

    #[inline]
    fn vjp(&self, x: &[f64], weights: &[f64], out_grad: &mut [f64]) -> Result<()> {
        (**self).vjp(x, weights, out_grad)
    }

    #[inline]
    fn jacobian_rows(&self, x: &[f64], jac_out: &mut [f64]) -> Result<()> {
        (**self).jacobian_rows(x, jac_out)
    }

    #[inline]
    fn eval_outputs_and_vjp(
        &self,
        x: &[f64],
        weights: &[f64],
        outputs_out: &mut [f64],
        out_grad: &mut [f64],
    ) -> Result<()> {
        (**self).eval_outputs_and_vjp(x, weights, outputs_out, out_grad)
    }

    #[inline]
    fn eval_outputs_and_jacobian(
        &self,
        x: &[f64],
        outputs_out: &mut [f64],
        jac_out: &mut [f64],
    ) -> Result<()> {
        (**self).eval_outputs_and_jacobian(x, outputs_out, jac_out)
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        (**self).bounds()
    }
}

/// Closure adapter implementing [`AdjointObjective`].
#[derive(Clone, Debug)]
pub struct FnAdjointObjective<F, G> {
    dim: usize,
    bounds: Option<Bounds>,
    f_val: F,
    f_val_grad: G,
}

impl<F, G> FnAdjointObjective<F, G>
where
    F: Fn(&[f64]) -> Result<f64>,
    G: Fn(&[f64], &mut [f64]) -> Result<f64>,
{
    /// Wrap value and combined `(value, gradient)` closures of dimension `dim`.
    #[must_use]
    pub const fn new(dim: usize, f_val: F, f_val_grad: G) -> Self {
        Self {
            dim,
            bounds: None,
            f_val,
            f_val_grad,
        }
    }

    /// Attach optional box bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }
}

impl<F, G> AdjointObjective for FnAdjointObjective<F, G>
where
    F: Fn(&[f64]) -> Result<f64>,
    G: Fn(&[f64], &mut [f64]) -> Result<f64>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn eval_value(&self, x: &[f64]) -> Result<f64> {
        validate_dim(x.len(), self.dim)?;

        let val = (self.f_val)(x)?;

        if !val.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(val)
    }

    #[inline]
    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        validate_dim(x.len(), self.dim)?;
        validate_dim(grad_out.len(), self.dim)?;

        let val = (self.f_val_grad)(x, grad_out)?;

        if !val.is_finite() || !grad_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(val)
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

/// Closure adapter implementing [`MultiOutputAdjointProblem`].
#[derive(Clone, Debug)]
pub struct FnMultiOutputAdjoint<F, V> {
    dim: usize,
    num_outputs: usize,
    bounds: Option<Bounds>,
    eval_fn: F,
    vjp_fn: V,
}

impl<F, V> FnMultiOutputAdjoint<F, V>
where
    F: Fn(&[f64], &mut [f64]) -> Result<()>,
    V: Fn(&[f64], &[f64], &mut [f64]) -> Result<()>,
{
    /// Wrap forward output and reverse-mode VJP closures.
    #[must_use]
    pub const fn new(dim: usize, num_outputs: usize, eval_fn: F, vjp_fn: V) -> Self {
        Self {
            dim,
            num_outputs,
            bounds: None,
            eval_fn,
            vjp_fn,
        }
    }

    /// Attach optional box bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }
}

impl<F, V> MultiOutputAdjointProblem for FnMultiOutputAdjoint<F, V>
where
    F: Fn(&[f64], &mut [f64]) -> Result<()>,
    V: Fn(&[f64], &[f64], &mut [f64]) -> Result<()>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    #[inline]
    fn eval_outputs(&self, x: &[f64], outputs_out: &mut [f64]) -> Result<()> {
        validate_dim(x.len(), self.dim)?;
        validate_dim(outputs_out.len(), self.num_outputs)?;

        (self.eval_fn)(x, outputs_out)?;

        if !outputs_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    #[inline]
    fn vjp(&self, x: &[f64], weights: &[f64], out_grad: &mut [f64]) -> Result<()> {
        validate_dim(x.len(), self.dim)?;
        validate_dim(weights.len(), self.num_outputs)?;
        validate_dim(out_grad.len(), self.dim)?;

        (self.vjp_fn)(x, weights, out_grad)?;

        if !out_grad.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

/// Scalarizes a [`MultiOutputAdjointProblem`] into a weighted linear objective
/// $f(x) = w^\top r(x)$ whose exact gradient $\nabla f(x) = J(x)^\top w$ is
/// evaluated in $1$ forward solve + $1$ VJP adjoint back-solve (zero warm-loop
/// heap allocations for $M \le 64$).
#[derive(Clone, Debug)]
pub struct WeightedAdjointObjective<P> {
    inner: P,
    weights: Vec<f64>,
    bounds: Option<Bounds>,
}

impl<P: MultiOutputAdjointProblem> WeightedAdjointObjective<P> {
    /// Construct a weighted linear scalarization $w^\top r(x)$.
    ///
    /// # Errors
    ///
    /// Rejects weight vectors whose length differs from `inner.num_outputs()`
    /// or containing non-finite weights.
    pub fn new(inner: P, weights: Vec<f64>) -> Result<Self> {
        validate_dim(weights.len(), inner.num_outputs())?;

        if !weights.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(Self {
            inner,
            weights,
            bounds: None,
        })
    }

    /// Attach or override box bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Borrow the underlying multi-output problem.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.inner
    }

    /// Borrow the scalarization weight vector.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

impl<P: MultiOutputAdjointProblem> AdjointObjective for WeightedAdjointObjective<P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn eval_value(&self, x: &[f64]) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;

        with_zeroed_buf(m, |outputs| {
            self.inner.eval_outputs(x, outputs)?;

            let mut acc = 0.0_f64;

            for (&w, &r) in self.weights.iter().zip(outputs.iter()) {
                acc += w * r;
            }

            if !acc.is_finite() {
                return Err(Error::NonFinite);
            }

            Ok(acc)
        })
    }

    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(grad_out.len(), p)?;

        with_zeroed_buf(m, |outputs| {
            self.inner
                .eval_outputs_and_vjp(x, &self.weights, outputs, grad_out)?;

            let mut acc = 0.0_f64;

            for (&w, &r) in self.weights.iter().zip(outputs.iter()) {
                acc += w * r;
            }

            if !acc.is_finite() || !grad_out.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }

            Ok(acc)
        })
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref().or_else(|| self.inner.bounds())
    }
}

/// Scalarizes a [`MultiOutputAdjointProblem`] into the least-squares objective
/// $f(x) = \frac{1}{2} \|r(x)\|_2^2$ whose exact gradient
/// $\nabla f(x) = J(x)^\top r(x)$ requires only $1$ forward solve + $1$ VJP
/// adjoint back-solve regardless of both $M$ and $P$ (zero warm-loop heap
/// allocations for $M \le 64$).
#[derive(Clone, Debug)]
pub struct LeastSquaresAdjointObjective<P> {
    inner: P,
    bounds: Option<Bounds>,
}

impl<P: MultiOutputAdjointProblem> LeastSquaresAdjointObjective<P> {
    /// Wrap a multi-output problem as the scalar least-squares objective
    /// $\frac{1}{2}\|r(x)\|_2^2$.
    #[must_use]
    pub const fn new(inner: P) -> Self {
        Self {
            inner,
            bounds: None,
        }
    }

    /// Attach or override box bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Borrow the underlying multi-output problem.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.inner
    }
}

impl<P: MultiOutputAdjointProblem> AdjointObjective for LeastSquaresAdjointObjective<P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn eval_value(&self, x: &[f64]) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;

        with_zeroed_buf(m, |outputs| {
            self.inner.eval_outputs(x, outputs)?;

            let mut sum_sq = 0.0_f64;

            for &r in outputs.iter() {
                sum_sq += r * r;
            }

            let val = 0.5 * sum_sq;

            if !val.is_finite() {
                return Err(Error::NonFinite);
            }

            Ok(val)
        })
    }

    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(grad_out.len(), p)?;

        with_zeroed_buf(m, |outputs| {
            self.inner.eval_outputs(x, outputs)?;

            let mut sum_sq = 0.0_f64;

            for &r in outputs.iter() {
                sum_sq += r * r;
            }

            let val = 0.5 * sum_sq;

            if !val.is_finite() {
                return Err(Error::NonFinite);
            }

            self.inner.vjp(x, outputs, grad_out)?;

            if !grad_out.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }

            Ok(val)
        })
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref().or_else(|| self.inner.bounds())
    }
}

/// Zero-overhead adapter bridging any [`AdjointObjective`] into [`Objective`]
/// with guaranteed analytical gradients (`has_gradient() == true`, zero
/// finite-difference fallback), exact [`AdjointEvalStats`] tracking, and zero
/// warm-loop heap allocations.
#[derive(Clone, Debug)]
pub struct AdjointToScalarProblem<A> {
    inner: A,
    bounds: Option<Bounds>,
    tracker: AdjointEvalTracker,
}

impl<A: AdjointObjective> AdjointToScalarProblem<A> {
    /// Wrap an [`AdjointObjective`] into a tracked [`Objective`].
    #[must_use]
    pub const fn new(inner: A) -> Self {
        Self {
            inner,
            bounds: None,
            tracker: AdjointEvalTracker::new(),
        }
    }

    /// Attach or override box bounds on this adapter.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Snapshot cumulative `(forward_evals, adjoint_evals)` recorded through
    /// this adapter.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> AdjointEvalStats {
        self.tracker.snapshot()
    }

    /// Reset internal forward and adjoint counters to zero.
    #[inline]
    pub fn reset_stats(&self) {
        self.tracker.reset();
    }

    /// Borrow the underlying [`AdjointObjective`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &A {
        &self.inner
    }

    /// Consume the adapter and return the underlying [`AdjointObjective`].
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> A {
        self.inner
    }
}

impl<A: AdjointObjective> Objective for AdjointToScalarProblem<A> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn eval(&self, x: &[f64]) -> Result<f64> {
        validate_dim(x.len(), self.inner.dim())?;

        let val = self.inner.eval_value(x)?;
        self.tracker.record_forward(1);

        if !val.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(val)
    }

    #[inline]
    fn has_gradient(&self) -> bool {
        true
    }

    #[inline]
    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let p = self.inner.dim();

        validate_dim(x.len(), p)?;
        validate_dim(grad_out.len(), p)?;

        let val = self.inner.eval_value_and_grad(x, grad_out)?;
        self.tracker.record_forward(1);
        self.tracker.record_adjoint(1);

        if !val.is_finite() || !grad_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(val)
    }

    #[inline]
    fn has_hessian(&self) -> bool {
        self.inner.has_hessian()
    }

    #[inline]
    fn eval_hessian(&self, x: &[f64], hess_out: &mut [f64]) -> Result<()> {
        let p = self.inner.dim();

        validate_dim(x.len(), p)?;
        validate_dim(hess_out.len(), p.saturating_mul(p))?;

        self.inner.eval_hessian(x, hess_out)
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref().or_else(|| self.inner.bounds())
    }
}

/// Zero-overhead adapter bridging any [`MultiOutputAdjointProblem`] into
/// [`LeastSquaresResidual`] with guaranteed analytical $M \times P$ adjoint
/// Jacobians (`has_jacobian() == true`, zero finite-difference fallback),
/// exact [`AdjointEvalStats`] tracking, and zero warm-loop heap allocations.
#[derive(Clone, Debug)]
pub struct AdjointToLeastSquares<P> {
    inner: P,
    bounds: Option<Bounds>,
    tracker: AdjointEvalTracker,
}

impl<P: MultiOutputAdjointProblem> AdjointToLeastSquares<P> {
    /// Wrap a [`MultiOutputAdjointProblem`] into a tracked
    /// [`LeastSquaresResidual`].
    #[must_use]
    pub const fn new(inner: P) -> Self {
        Self {
            inner,
            bounds: None,
            tracker: AdjointEvalTracker::new(),
        }
    }

    /// Attach or override box bounds on this adapter.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Snapshot cumulative `(forward_evals, adjoint_evals)` recorded through
    /// this adapter.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> AdjointEvalStats {
        self.tracker.snapshot()
    }

    /// Reset internal forward and adjoint counters to zero.
    #[inline]
    pub fn reset_stats(&self) {
        self.tracker.reset();
    }

    /// Borrow the underlying [`MultiOutputAdjointProblem`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.inner
    }

    /// Consume the adapter and return the underlying problem.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> P {
        self.inner
    }
}

impl<P: MultiOutputAdjointProblem> LeastSquaresResidual for AdjointToLeastSquares<P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn num_residuals(&self) -> usize {
        self.inner.num_outputs()
    }

    #[inline]
    fn eval_residuals(&self, x: &[f64], residuals_out: &mut [f64]) -> Result<()> {
        validate_dim(x.len(), self.inner.dim())?;
        validate_dim(residuals_out.len(), self.inner.num_outputs())?;

        self.inner.eval_outputs(x, residuals_out)?;
        self.tracker.record_forward(1);

        if !residuals_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    #[inline]
    fn has_jacobian(&self) -> bool {
        true
    }

    #[inline]
    fn eval_jacobian(&self, x: &[f64], jac_row_major_out: &mut [f64]) -> Result<()> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(jac_row_major_out.len(), m.saturating_mul(p))?;

        self.inner.jacobian_rows(x, jac_row_major_out)?;
        self.tracker.record_adjoint(m);

        if !jac_row_major_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref().or_else(|| self.inner.bounds())
    }
}

/// Zero-overhead adapter bridging a [`MultiOutputAdjointProblem`] into
/// [`ConstrainedProblem`] with guaranteed analytical adjoint gradients and
/// constraint Jacobians (`has_analytic_derivatives() == true`), fused single-forward
/// evaluation hooks, exact [`AdjointEvalStats`] tracking, and zero warm-loop
/// heap allocations for $M \le 64$.
///
/// Output vector layout:
/// - `outputs[0]`: scalar objective $f(x)$
/// - `outputs[1 .. 1 + num_equalities]`: equality constraints $h(x) = 0$
/// - `outputs[1 + num_equalities .. 1 + num_equalities + num_inequalities]`:
///   inequality constraints $g(x) \le 0$
#[derive(Clone, Debug)]
pub struct AdjointToConstrainedProblem<P> {
    inner: P,
    num_equalities: usize,
    num_inequalities: usize,
    bounds: Option<Bounds>,
    tracker: AdjointEvalTracker,
}

impl<P: MultiOutputAdjointProblem> AdjointToConstrainedProblem<P> {
    /// Wrap a [`MultiOutputAdjointProblem`] whose output vector contains
    /// `[f(x), h_0(x), ..., h_{m_eq-1}(x), g_0(x), ..., g_{m_ineq-1}(x)]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if
    /// `1 + num_equalities + num_inequalities != inner.num_outputs()`.
    pub fn new(inner: P, num_equalities: usize, num_inequalities: usize) -> Result<Self> {
        let expected = 1_usize
            .saturating_add(num_equalities)
            .saturating_add(num_inequalities);
        let actual = inner.num_outputs();

        if actual != expected {
            return Err(Error::DimensionMismatch { expected, actual });
        }

        Ok(Self {
            inner,
            num_equalities,
            num_inequalities,
            bounds: None,
            tracker: AdjointEvalTracker::new(),
        })
    }

    /// Attach or override box bounds on this adapter.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Snapshot cumulative `(forward_evals, adjoint_evals)` recorded through
    /// this adapter.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> AdjointEvalStats {
        self.tracker.snapshot()
    }

    /// Reset internal forward and adjoint counters to zero.
    #[inline]
    pub fn reset_stats(&self) {
        self.tracker.reset();
    }

    /// Borrow the underlying [`MultiOutputAdjointProblem`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.inner
    }

    /// Consume the adapter and return the underlying problem.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> P {
        self.inner
    }

    fn eval_rows_into(
        &self,
        x: &[f64],
        start_row: usize,
        rows: usize,
        out: &mut [f64],
    ) -> Result<()> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(out.len(), rows.saturating_mul(p))?;

        if rows == 0 {
            return Ok(());
        }

        with_zeroed_buf(m, |weights| {
            for local in 0..rows {
                let row = start_row + local;
                weights[row] = 1.0;
                let dst = &mut out[local * p..(local + 1) * p];
                let res = self.inner.vjp(x, weights, dst);
                weights[row] = 0.0;
                res?;

                if !dst.iter().all(|v| v.is_finite()) {
                    return Err(Error::NonFinite);
                }
            }

            Ok(())
        })?;

        self.tracker.record_adjoint(rows);

        Ok(())
    }
}

impl<P: MultiOutputAdjointProblem> ConstrainedProblem for AdjointToConstrainedProblem<P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn num_inequalities(&self) -> usize {
        self.num_inequalities
    }

    #[inline]
    fn num_equalities(&self) -> usize {
        self.num_equalities
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;

        let val = with_zeroed_buf(m, |outputs| {
            self.inner.eval_outputs(x, outputs)?;
            Ok(outputs[0])
        })?;

        self.tracker.record_forward(1);

        if !val.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(val)
    }

    fn eval_objective_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(grad_out.len(), p)?;

        let val = with_two_zeroed_bufs(m, |outputs, weights| {
            weights[0] = 1.0;
            self.inner
                .eval_outputs_and_vjp(x, weights, outputs, grad_out)?;
            Ok(outputs[0])
        })?;

        self.tracker.record_forward(1);
        self.tracker.record_adjoint(1);

        if !val.is_finite() || !grad_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(val)
    }

    fn eval_inequalities(&self, x: &[f64], g_out: &mut [f64]) -> Result<()> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(g_out.len(), self.num_inequalities)?;

        if self.num_inequalities == 0 {
            return Ok(());
        }

        let start = 1 + self.num_equalities;

        with_zeroed_buf(m, |outputs| {
            self.inner.eval_outputs(x, outputs)?;
            g_out.copy_from_slice(&outputs[start..start + self.num_inequalities]);
            Ok(())
        })?;

        self.tracker.record_forward(1);

        if !g_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    fn eval_inequality_jacobian(&self, x: &[f64], jg_out: &mut [f64]) -> Result<()> {
        self.eval_rows_into(x, 1 + self.num_equalities, self.num_inequalities, jg_out)
    }

    fn eval_equalities(&self, x: &[f64], h_out: &mut [f64]) -> Result<()> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(h_out.len(), self.num_equalities)?;

        if self.num_equalities == 0 {
            return Ok(());
        }

        with_zeroed_buf(m, |outputs| {
            self.inner.eval_outputs(x, outputs)?;
            h_out.copy_from_slice(&outputs[1..1 + self.num_equalities]);
            Ok(())
        })?;

        self.tracker.record_forward(1);

        if !h_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    fn eval_equality_jacobian(&self, x: &[f64], jh_out: &mut [f64]) -> Result<()> {
        self.eval_rows_into(x, 1, self.num_equalities, jh_out)
    }

    fn eval_all_values(&self, x: &[f64], h_out: &mut [f64], g_out: &mut [f64]) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(h_out.len(), self.num_equalities)?;
        validate_dim(g_out.len(), self.num_inequalities)?;

        let eq_end = 1 + self.num_equalities;

        let val = with_zeroed_buf(m, |outputs| {
            self.inner.eval_outputs(x, outputs)?;

            if !outputs.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }

            if self.num_equalities > 0 {
                h_out.copy_from_slice(&outputs[1..eq_end]);
            }

            if self.num_inequalities > 0 {
                g_out.copy_from_slice(&outputs[eq_end..m]);
            }

            Ok(outputs[0])
        })?;

        self.tracker.record_forward(1);

        Ok(val)
    }

    fn eval_all_values_and_obj_grad(
        &self,
        x: &[f64],
        grad_out: &mut [f64],
        h_out: &mut [f64],
        g_out: &mut [f64],
    ) -> Result<f64> {
        let p = self.inner.dim();
        let m = self.inner.num_outputs();

        validate_dim(x.len(), p)?;
        validate_dim(grad_out.len(), p)?;
        validate_dim(h_out.len(), self.num_equalities)?;
        validate_dim(g_out.len(), self.num_inequalities)?;

        let eq_end = 1 + self.num_equalities;

        let val = with_two_zeroed_bufs(m, |outputs, weights| {
            weights[0] = 1.0;
            self.inner
                .eval_outputs_and_vjp(x, weights, outputs, grad_out)?;

            if !outputs.iter().all(|v| v.is_finite()) || !grad_out.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }

            if self.num_equalities > 0 {
                h_out.copy_from_slice(&outputs[1..eq_end]);
            }

            if self.num_inequalities > 0 {
                g_out.copy_from_slice(&outputs[eq_end..m]);
            }

            Ok(outputs[0])
        })?;

        self.tracker.record_forward(1);
        self.tracker.record_adjoint(1);

        Ok(val)
    }

    fn eval_constraint_jacobians(
        &self,
        x: &[f64],
        jh_out: &mut [f64],
        jg_out: &mut [f64],
    ) -> Result<()> {
        let p = self.inner.dim();

        validate_dim(x.len(), p)?;
        validate_dim(jh_out.len(), self.num_equalities.saturating_mul(p))?;
        validate_dim(jg_out.len(), self.num_inequalities.saturating_mul(p))?;

        if self.num_equalities > 0 {
            self.eval_rows_into(x, 1, self.num_equalities, jh_out)?;
        }

        if self.num_inequalities > 0 {
            self.eval_rows_into(x, 1 + self.num_equalities, self.num_inequalities, jg_out)?;
        }

        Ok(())
    }

    #[inline]
    fn has_analytic_derivatives(&self) -> bool {
        true
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref().or_else(|| self.inner.bounds())
    }
}

#[inline]
fn validate_dim(actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Error::DimensionMismatch { expected, actual });
    }

    Ok(())
}

#[inline]
fn with_zeroed_buf<R>(len: usize, f: impl FnOnce(&mut [f64]) -> Result<R>) -> Result<R> {
    if len <= ADJOINT_STACK_CAP {
        let mut stack = [0.0_f64; ADJOINT_STACK_CAP];
        f(&mut stack[..len])
    } else {
        let mut heap = vec![0.0_f64; len];
        f(&mut heap)
    }
}

#[inline]
fn with_two_zeroed_bufs<R>(
    len: usize,
    f: impl FnOnce(&mut [f64], &mut [f64]) -> Result<R>,
) -> Result<R> {
    if len <= ADJOINT_STACK_CAP {
        let mut stack_a = [0.0_f64; ADJOINT_STACK_CAP];
        let mut stack_b = [0.0_f64; ADJOINT_STACK_CAP];
        f(&mut stack_a[..len], &mut stack_b[..len])
    } else {
        let mut heap_a = vec![0.0_f64; len];
        let mut heap_b = vec![0.0_f64; len];
        f(&mut heap_a, &mut heap_b)
    }
}
