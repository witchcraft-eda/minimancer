//! Domain-agnostic optimization problem traits and box-bound descriptors.

use alloc::vec;
use alloc::vec::Vec;

use crate::{DesignSpace, Error, Result};

/// Componentwise box bounds `lower[i] <= x[i] <= upper[i]`, allowing
/// `f64::NEG_INFINITY` and `f64::INFINITY` for half-bounded or unbounded axes.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Bounds {
    /// Construct validated box bounds (`lower[i] <= upper[i]`, no NaNs).
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched vectors, NaN entries, or inverted bounds.
    pub fn new(lower: Vec<f64>, upper: Vec<f64>) -> Result<Self> {
        if lower.is_empty() {
            return Err(Error::InvalidParameter("bounds dimension must be >= 1"));
        }

        if lower.len() != upper.len() {
            return Err(Error::DimensionMismatch {
                expected: lower.len(),
                actual: upper.len(),
            });
        }

        for (index, (&lo, &hi)) in lower.iter().zip(upper.iter()).enumerate() {
            if lo.is_nan() || hi.is_nan() {
                return Err(Error::InvalidVariable {
                    index,
                    reason: "bound cannot be NaN",
                });
            }

            if hi < lo {
                return Err(Error::InvalidVariable {
                    index,
                    reason: "upper bound is smaller than lower bound",
                });
            }
        }

        Ok(Self { lower, upper })
    }

    /// Construct completely unbounded box constraints `(-inf, +inf)^dim`.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0`.
    pub fn unbounded(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter("bounds dimension must be >= 1"));
        }

        Ok(Self {
            lower: vec![f64::NEG_INFINITY; dim],
            upper: vec![f64::INFINITY; dim],
        })
    }

    /// Construct box bounds matching a [`DesignSpace`]'s physical lower and upper limits.
    #[must_use]
    pub fn from_design_space(space: &DesignSpace) -> Self {
        Self {
            lower: space.lower_bounds(),
            upper: space.upper_bounds(),
        }
    }

    /// Dimensionality of the bounds.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.lower.len()
    }

    /// Lower bound slice.
    #[inline]
    #[must_use]
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }

    /// Upper bound slice.
    #[inline]
    #[must_use]
    pub fn upper(&self) -> &[f64] {
        &self.upper
    }

    /// Whether every axis is completely unbounded.
    #[inline]
    #[must_use]
    pub fn is_unbounded(&self) -> bool {
        self.lower.iter().all(|&v| v == f64::NEG_INFINITY)
            && self.upper.iter().all(|&v| v == f64::INFINITY)
    }

    /// Project `x` onto `[lower, upper]` in place with zero allocations.
    #[inline]
    pub fn project_into(&self, x: &mut [f64]) {
        for ((slot, &lo), &hi) in x.iter_mut().zip(&self.lower).zip(&self.upper) {
            *slot = slot.clamp(lo, hi);
        }
    }

    /// Check whether `x` satisfies all box bounds within `tol >= 0`.
    #[inline]
    #[must_use]
    pub fn is_feasible(&self, x: &[f64], tol: f64) -> bool {
        if x.len() != self.lower.len() {
            return false;
        }

        x.iter()
            .zip(&self.lower)
            .zip(&self.upper)
            .all(|((&xi, &lo), &hi)| xi.is_finite() && xi >= lo - tol && xi <= hi + tol)
    }
}

/// Scalar minimization objective $f: \mathbb{R}^n \to \mathbb{R}$ with optional
/// analytical gradient and Hessian hooks.
pub trait Objective {
    /// Number of optimization variables $n$.
    fn dim(&self) -> usize;

    /// Evaluate the scalar objective $f(x)$.
    ///
    /// # Errors
    ///
    /// Returns an error if `x` has wrong length or evaluation fails.
    fn eval(&self, x: &[f64]) -> Result<f64>;

    /// Whether [`Self::eval_with_grad`] provides exact analytical gradients.
    #[inline]
    fn has_gradient(&self) -> bool {
        false
    }

    /// Evaluate both $f(x)$ and its gradient $\nabla f(x)$ into `grad_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] by default unless overridden.
    fn eval_with_grad(&self, _x: &[f64], _grad_out: &mut [f64]) -> Result<f64> {
        Err(Error::NotSupported("analytic gradient not provided"))
    }

    /// Whether [`Self::eval_hessian`] provides exact analytical Hessians.
    #[inline]
    fn has_hessian(&self) -> bool {
        false
    }

    /// Evaluate the symmetric $n \times n$ Hessian $\nabla^2 f(x)$ in row-major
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

/// Nonlinear least-squares residual $r: \mathbb{R}^n \to \mathbb{R}^m$,
/// minimizing $\frac{1}{2} \|r(x)\|_2^2$.
pub trait LeastSquaresResidual {
    /// Number of optimization variables $n$.
    fn dim(&self) -> usize;

    /// Number of residual components $m$.
    fn num_residuals(&self) -> usize;

    /// Evaluate residual vector $r(x)$ into `residuals_out` (`len == m`).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid input dimensions or evaluation failure.
    fn eval_residuals(&self, x: &[f64], residuals_out: &mut [f64]) -> Result<()>;

    /// Whether [`Self::eval_jacobian`] provides an exact analytical Jacobian.
    #[inline]
    fn has_jacobian(&self) -> bool {
        false
    }

    /// Evaluate the $m \times n$ Jacobian $J_{ij} = \partial r_i / \partial x_j$
    /// in row-major order into `jac_row_major_out` (`len == m * n`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] by default unless overridden.
    fn eval_jacobian(&self, _x: &[f64], _jac_row_major_out: &mut [f64]) -> Result<()> {
        Err(Error::NotSupported("analytic jacobian not provided"))
    }

    /// Optional componentwise box bounds.
    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

/// General nonlinear constrained optimization problem:
///
/// $$\min_x f(x) \quad \text{s.t.} \quad g(x) \le 0, \quad h(x) = 0, \quad l \le x \le u.$$
pub trait ConstrainedProblem {
    /// Number of primal decision variables $n$.
    fn dim(&self) -> usize;

    /// Number of inequality constraints $g_i(x) \le 0$.
    fn num_inequalities(&self) -> usize;

    /// Number of equality constraints $h_j(x) = 0$.
    fn num_equalities(&self) -> usize;

    /// Evaluate objective $f(x)$.
    ///
    /// # Errors
    ///
    /// Returns an error if evaluation fails or produces non-finite values.
    fn eval_objective(&self, x: &[f64]) -> Result<f64>;

    /// Evaluate objective $f(x)$ and its gradient $\nabla f(x)$ into `grad_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] if analytical gradients are not implemented.
    fn eval_objective_grad(&self, _x: &[f64], _grad_out: &mut [f64]) -> Result<f64> {
        Err(Error::NotSupported("analytic objective gradient"))
    }

    /// Evaluate inequality residuals $g(x) \le 0$ into `g_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid lengths or evaluation failure.
    fn eval_inequalities(&self, x: &[f64], g_out: &mut [f64]) -> Result<()>;

    /// Evaluate the `m_ineq × n` inequality Jacobian $\nabla g(x)$ in row-major
    /// order into `jg_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] if analytical Jacobians are not implemented.
    fn eval_inequality_jacobian(&self, _x: &[f64], _jg_out: &mut [f64]) -> Result<()> {
        Err(Error::NotSupported("analytic inequality jacobian"))
    }

    /// Evaluate equality residuals $h(x) = 0$ into `h_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid lengths or evaluation failure.
    fn eval_equalities(&self, x: &[f64], h_out: &mut [f64]) -> Result<()>;

    /// Evaluate the `m_eq × n` equality Jacobian $\nabla h(x)$ in row-major
    /// order into `jh_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] if analytical Jacobians are not implemented.
    fn eval_equality_jacobian(&self, _x: &[f64], _jh_out: &mut [f64]) -> Result<()> {
        Err(Error::NotSupported("analytic equality jacobian"))
    }

    /// Evaluate objective $f(x)$, equalities $h(x)$, and inequalities $g(x)$
    /// in a single combined call.
    ///
    /// Defaults to invoking [`Self::eval_objective`], [`Self::eval_equalities`],
    /// and [`Self::eval_inequalities`] sequentially. Multi-output adjoint
    /// adapters override this to share a single forward solve across all outputs.
    ///
    /// # Errors
    ///
    /// Propagates evaluation failures or non-finite values.
    fn eval_all_values(&self, x: &[f64], h_out: &mut [f64], g_out: &mut [f64]) -> Result<f64> {
        let f = self.eval_objective(x)?;

        if !h_out.is_empty() {
            self.eval_equalities(x, h_out)?;
        }

        if !g_out.is_empty() {
            self.eval_inequalities(x, g_out)?;
        }

        Ok(f)
    }

    /// Evaluate objective $f(x)$, its analytical gradient $\nabla f(x)$,
    /// equalities $h(x)$, and inequalities $g(x)$ in a single combined call.
    ///
    /// Defaults to invoking [`Self::eval_objective_grad`],
    /// [`Self::eval_equalities`], and [`Self::eval_inequalities`] sequentially.
    /// Multi-output adjoint adapters override this to share one forward solve
    /// and one objective adjoint back-solve.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] if analytical objective gradients are
    /// unavailable, or propagates evaluation failures.
    fn eval_all_values_and_obj_grad(
        &self,
        x: &[f64],
        grad_out: &mut [f64],
        h_out: &mut [f64],
        g_out: &mut [f64],
    ) -> Result<f64> {
        let f = self.eval_objective_grad(x, grad_out)?;

        if !h_out.is_empty() {
            self.eval_equalities(x, h_out)?;
        }

        if !g_out.is_empty() {
            self.eval_inequalities(x, g_out)?;
        }

        Ok(f)
    }

    /// Evaluate both equality and inequality Jacobians (`jh_out` and `jg_out`)
    /// in a single combined call.
    ///
    /// Defaults to invoking [`Self::eval_equality_jacobian`] and
    /// [`Self::eval_inequality_jacobian`] sequentially.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] if analytical constraint Jacobians are
    /// unavailable, or propagates evaluation failures.
    fn eval_constraint_jacobians(
        &self,
        x: &[f64],
        jh_out: &mut [f64],
        jg_out: &mut [f64],
    ) -> Result<()> {
        if !jh_out.is_empty() {
            self.eval_equality_jacobian(x, jh_out)?;
        }

        if !jg_out.is_empty() {
            self.eval_inequality_jacobian(x, jg_out)?;
        }

        Ok(())
    }

    /// Whether exact analytical objective gradient and constraint Jacobians are provided.
    #[inline]
    fn has_analytic_derivatives(&self) -> bool {
        false
    }

    /// Whether [`Self::eval_lagrangian_hessian`] provides the exact Hessian of
    /// $\mathcal{L}(x, \lambda_g, \lambda_h) = \sigma f(x) + \lambda_g^\top g(x) + \lambda_h^\top h(x)$.
    #[inline]
    fn has_lagrangian_hessian(&self) -> bool {
        false
    }

    /// Evaluate the symmetric $n \times n$ Hessian of the Lagrangian in row-major
    /// order into `hess_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] unless overridden.
    fn eval_lagrangian_hessian(
        &self,
        _x: &[f64],
        _obj_factor: f64,
        _lambda_g: &[f64],
        _lambda_h: &[f64],
        _hess_out: &mut [f64],
    ) -> Result<()> {
        Err(Error::NotSupported("analytic lagrangian hessian"))
    }

    /// Optional componentwise box bounds.
    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

/// Sparsity pattern entry `(row, col)` for sparse Jacobians and symmetric
/// lower-triangular Hessians.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseEntry {
    /// Zero-based row index.
    pub row: usize,
    /// Zero-based column index.
    pub col: usize,
}

impl SparseEntry {
    /// Construct a new `(row, col)` sparsity entry.
    #[inline]
    #[must_use]
    pub const fn new(row: usize, col: usize) -> Self {
        Self { row, col }
    }
}

/// Large-scale sparse nonlinear constrained optimization problem suitable for
/// sparse primal-dual interior-point (`IPOPT`-class) solvers.
///
/// Represents:
/// $$\min_x f(x) \quad \text{s.t.} \quad g(x) \le 0, \quad h(x) = 0, \quad l \le x \le u$$
/// with fixed sparsity patterns for constraint Jacobians and the lower triangle
/// of the Lagrangian Hessian so symbolic KKT ordering is computed once.
pub trait SparseConstrainedProblem {
    /// Number of primal decision variables $n$.
    fn dim(&self) -> usize;

    /// Number of inequality constraints $g(x) \le 0$.
    fn num_inequalities(&self) -> usize;

    /// Number of equality constraints $h(x) = 0$.
    fn num_equalities(&self) -> usize;

    /// Fixed sparsity structure of the combined constraint Jacobian
    /// $J = \begin{bmatrix} J_h \\ J_g \end{bmatrix}$ (`m_eq + m_ineq` rows, `n` columns).
    fn jacobian_pattern(&self) -> &[SparseEntry];

    /// Fixed sparsity structure of the lower triangle (`row >= col`) of the
    /// Lagrangian Hessian $\nabla_{xx}^2 \mathcal{L}$.
    fn hessian_lower_pattern(&self) -> &[SparseEntry];

    /// Evaluate $f(x)$ and write $\nabla f(x)$ into `grad_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on evaluation failure or non-finite values.
    fn eval_objective_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64>;

    /// Evaluate equalities $h(x)$ into `h_out` and inequalities $g(x)$ into `g_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on evaluation failure or non-finite values.
    fn eval_constraints(&self, x: &[f64], h_out: &mut [f64], g_out: &mut [f64]) -> Result<()>;

    /// Evaluate nonzero values of the combined constraint Jacobian in the exact
    /// order of [`Self::jacobian_pattern`] into `values_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on evaluation failure or length mismatch.
    fn eval_jacobian_values(&self, x: &[f64], values_out: &mut [f64]) -> Result<()>;

    /// Evaluate nonzero values of the lower-triangular Lagrangian Hessian
    /// $\sigma \nabla^2 f(x) + \sum \lambda_{h,i} \nabla^2 h_i(x) + \sum \lambda_{g,j} \nabla^2 g_j(x)$
    /// in the exact order of [`Self::hessian_lower_pattern`] into `values_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on evaluation failure or length mismatch.
    fn eval_hessian_values(
        &self,
        x: &[f64],
        obj_factor: f64,
        lambda_h: &[f64],
        lambda_g: &[f64],
        values_out: &mut [f64],
    ) -> Result<()>;

    /// Optional componentwise box bounds.
    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

/// Multi-objective minimization problem $F: \mathbb{R}^n \to \mathbb{R}^k$ with
/// optional hard inequality constraints $g(x) \le 0$.
pub trait MultiObjective {
    /// Number of decision variables $n$.
    fn dim(&self) -> usize;

    /// Number of scalar objectives $k \ge 2$ (all minimized).
    fn num_objectives(&self) -> usize;

    /// Number of hard inequality constraints $g(x) \le 0$.
    #[inline]
    fn num_constraints(&self) -> usize {
        0
    }

    /// Evaluate all $k$ objectives into `objectives_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch or evaluation failure.
    fn eval_objectives(&self, x: &[f64], objectives_out: &mut [f64]) -> Result<()>;

    /// Evaluate all inequality constraints $g(x) \le 0$ into `constraints_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch or evaluation failure.
    fn eval_constraints(&self, _x: &[f64], _constraints_out: &mut [f64]) -> Result<()> {
        Ok(())
    }
}

/// Multi-fidelity scalar objective supporting tiered approximations (e.g.
/// schematic/FastSPICE low fidelity vs. post-layout PEX high fidelity) with
/// relative evaluation costs.
pub trait MultiFidelityObjective {
    /// Number of decision variables $n$.
    fn dim(&self) -> usize;

    /// Number of fidelity tiers (`0` = lowest/cheapest, `num_fidelities - 1` = highest/exact).
    fn num_fidelities(&self) -> usize;

    /// Relative positive evaluation cost for `fidelity` (for example `1.0` vs `20.0`).
    fn fidelity_cost(&self, fidelity: usize) -> f64;

    /// Evaluate the objective at `x` and tier `fidelity`.
    ///
    /// # Errors
    ///
    /// Rejects out-of-range fidelity indices, mismatched lengths, or non-finite values.
    fn eval_fidelity(&self, x: &[f64], fidelity: usize) -> Result<f64>;

    /// Whether tier `fidelity` supplies exact analytical gradients.
    #[inline]
    fn has_gradient(&self, _fidelity: usize) -> bool {
        false
    }

    /// Evaluate objective and analytical gradient at tier `fidelity`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] unless overridden.
    fn eval_fidelity_with_grad(
        &self,
        _x: &[f64],
        _fidelity: usize,
        _grad_out: &mut [f64],
    ) -> Result<f64> {
        Err(Error::NotSupported(
            "analytic multi-fidelity gradient not provided",
        ))
    }
}

/// Closure adapter implementing [`Objective`] for value-only functions.
#[derive(Clone, Debug)]
pub struct FnObjective<F> {
    dim: usize,
    bounds: Option<Bounds>,
    f: F,
}

impl<F> FnObjective<F>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    /// Wrap a fallible objective closure of dimensionality `dim`.
    #[must_use]
    pub const fn new(dim: usize, f: F) -> Self {
        Self {
            dim,
            bounds: None,
            f,
        }
    }

    /// Attach optional box bounds to this objective.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }
}

impl<F> Objective for FnObjective<F>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn eval(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }

        let val = (self.f)(x)?;

        if !val.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(val)
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

/// Closure adapter implementing [`Objective`] with an exact analytical gradient.
#[derive(Clone, Debug)]
pub struct FnGradObjective<F, G> {
    dim: usize,
    bounds: Option<Bounds>,
    f: F,
    g: G,
}

impl<F, G> FnGradObjective<F, G>
where
    F: Fn(&[f64]) -> Result<f64>,
    G: Fn(&[f64], &mut [f64]) -> Result<f64>,
{
    /// Wrap value and `(value, gradient)` closures.
    #[must_use]
    pub const fn new(dim: usize, f: F, g: G) -> Self {
        Self {
            dim,
            bounds: None,
            f,
            g,
        }
    }

    /// Attach optional box bounds to this objective.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }
}

impl<F, G> Objective for FnGradObjective<F, G>
where
    F: Fn(&[f64]) -> Result<f64>,
    G: Fn(&[f64], &mut [f64]) -> Result<f64>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn eval(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }

        let val = (self.f)(x)?;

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
        if x.len() != self.dim || grad_out.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len().min(grad_out.len()),
            });
        }

        let val = (self.g)(x, grad_out)?;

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

/// Contiguous Structure-of-Arrays (`SoA`) batched objective evaluation trait
/// for zero-gather SIMD / auto-vectorized and parallel evolutionary sweeps.
///
/// Input layout `coords_soa` has length `dim * batch_size`, where coordinate
/// axis `j in 0..dim` across all `batch_size` candidates sits contiguously at
/// `&coords_soa[j * batch_size .. (j + 1) * batch_size]`.
pub trait BatchObjective {
    /// Number of optimization variables $d$.
    fn dim(&self) -> usize;

    /// Evaluate `batch_size` candidates stored in SoA layout `coords_soa`
    /// (`len == dim * batch_size`) and write their scalar objective values into
    /// `values_out` (`len == batch_size`) with zero allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on wrong slice lengths or propagates
    /// evaluation errors and non-finite outputs.
    fn eval_batch_soa(
        &self,
        coords_soa: &[f64],
        batch_size: usize,
        values_out: &mut [f64],
    ) -> Result<()>;

    /// Optional componentwise box bounds.
    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

/// Transpose row-major Array-of-Structures `aos` (`batch_size × dim`) into
/// contiguous Structure-of-Arrays `soa_out` (`dim × batch_size`) with zero
/// heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if slice lengths do not equal `batch_size * dim`.
pub fn transpose_aos_to_soa(
    aos: &[f64],
    batch_size: usize,
    dim: usize,
    soa_out: &mut [f64],
) -> Result<()> {
    let expected = batch_size.saturating_mul(dim);

    if aos.len() != expected || soa_out.len() != expected {
        return Err(Error::DimensionMismatch {
            expected,
            actual: aos.len().min(soa_out.len()),
        });
    }

    for j in 0..dim {
        let dst = &mut soa_out[j * batch_size..(j + 1) * batch_size];

        for (k, slot) in dst.iter_mut().enumerate() {
            *slot = aos[k * dim + j];
        }
    }

    Ok(())
}

/// Closure adapter implementing [`BatchObjective`] directly over contiguous SoA slices.
#[derive(Clone, Debug)]
pub struct FnBatchObjective<F> {
    dim: usize,
    bounds: Option<Bounds>,
    f: F,
}

impl<F> FnBatchObjective<F>
where
    F: Fn(&[f64], usize, &mut [f64]) -> Result<()>,
{
    /// Wrap a fallible SoA batch objective closure of dimension `dim`.
    #[must_use]
    pub const fn new(dim: usize, f: F) -> Self {
        Self {
            dim,
            bounds: None,
            f,
        }
    }

    /// Attach optional box bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }
}

impl<F> BatchObjective for FnBatchObjective<F>
where
    F: Fn(&[f64], usize, &mut [f64]) -> Result<()>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval_batch_soa(
        &self,
        coords_soa: &[f64],
        batch_size: usize,
        values_out: &mut [f64],
    ) -> Result<()> {
        let expected = self.dim.saturating_mul(batch_size);

        if coords_soa.len() != expected || values_out.len() != batch_size {
            return Err(Error::DimensionMismatch {
                expected,
                actual: coords_soa.len(),
            });
        }

        (self.f)(coords_soa, batch_size, values_out)?;

        if !values_out.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

/// Adapter lifting any scalar [`Objective`] into a [`BatchObjective`] with a
/// single reusable point buffer (`O(d)` scratch, zero per-candidate heap allocs).
pub struct SoaBatchAdapter<'a, P: Objective + ?Sized> {
    inner: &'a P,
    scratch: core::cell::RefCell<Vec<f64>>,
}

impl<'a, P: Objective + ?Sized> SoaBatchAdapter<'a, P> {
    /// Wrap any scalar [`Objective`] for batched SoA evaluation.
    #[must_use]
    pub fn new(inner: &'a P) -> Self {
        Self {
            inner,
            scratch: core::cell::RefCell::new(vec![0.0_f64; inner.dim()]),
        }
    }
}

impl<P: Objective + ?Sized> BatchObjective for SoaBatchAdapter<'_, P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn eval_batch_soa(
        &self,
        coords_soa: &[f64],
        batch_size: usize,
        values_out: &mut [f64],
    ) -> Result<()> {
        let d = self.inner.dim();
        let expected = d.saturating_mul(batch_size);

        if coords_soa.len() != expected || values_out.len() != batch_size {
            return Err(Error::DimensionMismatch {
                expected,
                actual: coords_soa.len(),
            });
        }

        let mut pt = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of SoaBatchAdapter"))?;

        for (k, slot) in values_out.iter_mut().enumerate() {
            for j in 0..d {
                pt[j] = coords_soa[j * batch_size + k];
            }

            let val = self.inner.eval(&pt)?;

            if !val.is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = val;
        }

        Ok(())
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.inner.bounds()
    }
}

/// Parallel [`BatchObjective`] adapter distributing SoA population evaluations
/// across `cauldrun_scheduler::WorkScheduler` with deterministic ordering and
/// optional [`cauldrun_scheduler::ExecutionContext`] propagation.
#[cfg(feature = "parallel")]
pub struct CauldrunBatchObjective<'a, P: Objective + Sync + ?Sized> {
    inner: &'a P,
    scheduler: &'a cauldrun_scheduler::WorkScheduler,
    priority: cauldrun_core::JobPriority,
    exec_ctx: Option<alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>>,
}

#[cfg(feature = "parallel")]
impl<'a, P: Objective + Sync + ?Sized> CauldrunBatchObjective<'a, P> {
    /// Wrap any `Sync` [`Objective`] to evaluate SoA batches in parallel across
    /// `scheduler` at `priority`.
    #[must_use]
    pub const fn new(
        inner: &'a P,
        scheduler: &'a cauldrun_scheduler::WorkScheduler,
        priority: cauldrun_core::JobPriority,
    ) -> Self {
        Self {
            inner,
            scheduler,
            priority,
            exec_ctx: None,
        }
    }

    /// Wrap any `Sync` [`Objective`] to evaluate SoA batches in parallel across
    /// `scheduler` governed by `ctx` (`JobPriority`, `CancelToken`, `Deadline`,
    /// `PauseBarrier`, and `LaneCap`).
    #[must_use]
    pub fn with_context(
        inner: &'a P,
        scheduler: &'a cauldrun_scheduler::WorkScheduler,
        ctx: alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
    ) -> Self {
        let priority = ctx.priority();

        Self {
            inner,
            scheduler,
            priority,
            exec_ctx: Some(ctx),
        }
    }
}

#[cfg(feature = "parallel")]
impl<P: Objective + Sync + ?Sized> BatchObjective for CauldrunBatchObjective<'_, P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn eval_batch_soa(
        &self,
        coords_soa: &[f64],
        batch_size: usize,
        values_out: &mut [f64],
    ) -> Result<()> {
        let d = self.inner.dim();
        let expected = d.saturating_mul(batch_size);

        if coords_soa.len() != expected || values_out.len() != batch_size {
            return Err(Error::DimensionMismatch {
                expected,
                actual: coords_soa.len(),
            });
        }

        let eval_slot = |k: usize| -> Result<f64> {
            let mut pt = vec![0.0_f64; d];

            for j in 0..d {
                pt[j] = coords_soa[j * batch_size + k];
            }

            let val = self.inner.eval(&pt)?;

            if !val.is_finite() {
                return Err(Error::NonFinite);
            }

            Ok(val)
        };

        let results = if let Some(ref ctx) = self.exec_ctx {
            if ctx.check_checkpoint().is_err() {
                return Err(Error::Cancelled);
            }

            self.scheduler
                .with_context(ctx)
                .grain(1)
                .on_cancel(|| Error::Cancelled)
                .try_map_index(batch_size, |k, task_ctx| {
                    if ctx.check_checkpoint().is_err() || task_ctx.is_cancelled() {
                        return Err(Error::Cancelled);
                    }

                    eval_slot(k)
                })?
        } else {
            let mapped = self
                .scheduler
                .par_map_indexed(batch_size, self.priority, |k, _| eval_slot(k));
            let mut vals = Vec::with_capacity(batch_size);

            for res in mapped {
                vals.push(res?);
            }

            vals
        };

        values_out.copy_from_slice(&results);

        Ok(())
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.inner.bounds()
    }
}
