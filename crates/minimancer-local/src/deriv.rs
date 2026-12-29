//! Automatic central finite-difference and complex-step derivative checking,
//! plus zero-allocation finite-difference scratch helpers for local solvers.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_differentiation::{
    complex_step_with, optimal_step_central, perturb, try_jacobian_into,
};
use broomstick_views::MatrixViewMut;
use minimancer_core::{
    AdjointObjective, AdjointToLeastSquares, AdjointToScalarProblem, Bounds, Error,
    LeastSquaresResidual, MultiOutputAdjointProblem, Objective, Result, WeightedAdjointObjective,
};

/// Configuration for [`DerivativeChecker`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DerivativeCheckOptions {
    /// Optional explicit finite-difference step (`None` uses optimal central step $\varepsilon^{1/3}$).
    pub step: Option<f64>,
    /// Complex-step imaginary perturbation $h$ (default `1e-30`).
    pub complex_step_h: f64,
    /// Relative tolerance for passing verification (default `1e-5`).
    pub rtol: f64,
    /// Absolute tolerance for passing verification (default `1e-7`).
    pub atol: f64,
}

impl Default for DerivativeCheckOptions {
    fn default() -> Self {
        Self {
            step: None,
            complex_step_h: 1e-30,
            rtol: 1e-5,
            atol: 1e-7,
        }
    }
}

/// Summary of an analytical-vs-numerical derivative verification run.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DerivativeCheckReport {
    /// Maximum absolute error across all entries.
    pub max_abs_error: f64,
    /// Maximum relative error $\frac{|a - n|}{\max(1, |a|, |n|)}$ across all entries.
    pub max_rel_error: f64,
    /// Flat index `(row, col)` of the worst mismatch (`row = 0` for gradients).
    pub worst_entry: (usize, usize),
    /// Analytical derivative at `worst_entry`.
    pub worst_analytic: f64,
    /// Reference numerical derivative at `worst_entry`.
    pub worst_numeric: f64,
    /// Whether every entry satisfied `|a - n| <= atol + rtol * max(|a|, |n|)`.
    pub passed: bool,
}

/// Automatic central finite-difference and complex-step verification harness
/// for user-supplied adjoint gradients and Jacobians.
#[derive(Clone, Copy, Debug, Default)]
pub struct DerivativeChecker {
    options: DerivativeCheckOptions,
}

impl DerivativeChecker {
    /// Construct a checker with explicit [`DerivativeCheckOptions`].
    #[must_use]
    pub const fn new(options: DerivativeCheckOptions) -> Self {
        Self { options }
    }

    /// Borrow the active options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &DerivativeCheckOptions {
        &self.options
    }

    /// Verify [`Objective::eval_with_grad`] at `x` against central finite differences.
    ///
    /// # Errors
    ///
    /// Returns an error if the objective lacks an analytic gradient, if `x` has
    /// wrong dimension, or if evaluation fails.
    pub fn check_objective_gradient<P: Objective + ?Sized>(
        &self,
        problem: &P,
        x: &[f64],
    ) -> Result<DerivativeCheckReport> {
        let n = problem.dim();

        if x.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x.len(),
            });
        }

        if !problem.has_gradient() {
            return Err(Error::NotSupported(
                "objective does not supply analytic gradients",
            ));
        }

        let mut analytic = vec![0.0_f64; n];
        let mut numeric = vec![0.0_f64; n];
        let mut work = vec![0.0_f64; n];

        let f0 = problem.eval_with_grad(x, &mut analytic)?;
        central_diff_grad_with_f0_into(
            problem,
            x,
            Some(f0),
            problem.bounds(),
            self.options.step,
            &mut work,
            &mut numeric,
        )?;

        Ok(compare_slices(
            &analytic,
            &numeric,
            1,
            n,
            self.options.atol,
            self.options.rtol,
        ))
    }

    /// Verify an analytic gradient slice `analytic_grad` at `x` against machine-precision
    /// complex-step differentiation `Im(f(x + i h e_j)) / h` for analytic functions.
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths, non-finite inputs, or non-finite callback outputs.
    pub fn check_complex_step_gradient<F>(
        &self,
        f_complex: F,
        x: &[f64],
        analytic_grad: &[f64],
    ) -> Result<DerivativeCheckReport>
    where
        F: Fn(&[Complex64]) -> Complex64,
    {
        let n = x.len();

        if analytic_grad.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: analytic_grad.len(),
            });
        }

        let h = self.options.complex_step_h;
        let mut z: Vec<Complex64> = x.iter().map(|&xi| Complex64::new(xi, 0.0)).collect();
        let mut numeric = vec![0.0_f64; n];

        for j in 0..n {
            let xj = x[j];
            let deriv = complex_step_with(
                |zj| {
                    z[j] = zj;
                    let val = f_complex(&z);
                    z[j] = Complex64::new(xj, 0.0);
                    val
                },
                xj,
                h,
            )
            .map_err(|_| Error::NonFinite)?;

            numeric[j] = deriv;
        }

        Ok(compare_slices(
            analytic_grad,
            &numeric,
            1,
            n,
            self.options.atol,
            self.options.rtol,
        ))
    }

    /// Verify [`LeastSquaresResidual::eval_jacobian`] at `x` against checked central
    /// finite differences from `broomstick_differentiation::try_jacobian_into`.
    ///
    /// # Errors
    ///
    /// Rejects missing analytic Jacobians, mismatched dimensions, or callback failures.
    pub fn check_jacobian<P: LeastSquaresResidual + ?Sized>(
        &self,
        problem: &P,
        x: &[f64],
    ) -> Result<DerivativeCheckReport> {
        let n = problem.dim();
        let m = problem.num_residuals();

        if x.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x.len(),
            });
        }

        if !problem.has_jacobian() {
            return Err(Error::NotSupported(
                "residual problem does not supply analytic jacobian",
            ));
        }

        let mut analytic = vec![0.0_f64; m * n];
        problem.eval_jacobian(x, &mut analytic)?;

        let steps: Vec<f64> = x
            .iter()
            .map(|&xi| {
                self.options
                    .step
                    .unwrap_or_else(|| optimal_step_central(xi, 1.0))
            })
            .collect();
        let mut numeric = vec![0.0_f64; m * n];
        let view = MatrixViewMut::from_row_major(&mut numeric, m, n)
            .map_err(|_| Error::InvalidParameter("invalid jacobian shape"))?;

        try_jacobian_into(|pt, out| problem.eval_residuals(pt, out), x, &steps, view).map_err(
            |err| match err {
                broomstick_differentiation::Error::Evaluation(e) => e,
                _ => Error::NonFinite,
            },
        )?;

        Ok(compare_slices(
            &analytic,
            &numeric,
            m,
            n,
            self.options.atol,
            self.options.rtol,
        ))
    }

    /// Verify an [`AdjointObjective`] gradient at `x` against central finite
    /// differences.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch or evaluation failure.
    pub fn check_adjoint_objective<P: AdjointObjective + ?Sized>(
        &self,
        problem: &P,
        x: &[f64],
    ) -> Result<DerivativeCheckReport> {
        let adapter = AdjointToScalarProblem::new(problem);
        self.check_objective_gradient(&adapter, x)
    }

    /// Verify a [`MultiOutputAdjointProblem`]'s full $M \times P$ Jacobian
    /// (`jacobian_rows`) at `x` against central finite differences.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch or evaluation failure.
    pub fn check_multi_output_adjoint<P: MultiOutputAdjointProblem + ?Sized>(
        &self,
        problem: &P,
        x: &[f64],
    ) -> Result<DerivativeCheckReport> {
        let adapter = AdjointToLeastSquares::new(problem);
        self.check_jacobian(&adapter, x)
    }

    /// Verify a [`MultiOutputAdjointProblem`]'s Vector-Jacobian Product
    /// $J(x)^\top w$ (`vjp`) at `x` against central finite differences of the
    /// scalarized objective $w^\top r(x)$.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch, non-finite weights, or
    /// evaluation failure.
    pub fn check_vjp<P: MultiOutputAdjointProblem + ?Sized>(
        &self,
        problem: &P,
        x: &[f64],
        weights: &[f64],
    ) -> Result<DerivativeCheckReport> {
        let weighted = WeightedAdjointObjective::new(problem, weights.to_vec())?;
        self.check_adjoint_objective(&weighted, x)
    }
}

fn compare_slices(
    analytic: &[f64],
    numeric: &[f64],
    rows: usize,
    cols: usize,
    atol: f64,
    rtol: f64,
) -> DerivativeCheckReport {
    let mut max_abs_error = 0.0_f64;
    let mut max_rel_error = 0.0_f64;
    let mut worst_entry = (0usize, 0usize);
    let mut worst_analytic = 0.0_f64;
    let mut worst_numeric = 0.0_f64;
    let mut passed = true;

    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let a = analytic[idx];
            let b = numeric[idx];
            let abs_err = (a - b).abs();
            let scale = a.abs().max(b.abs());
            let rel_err = abs_err / scale.max(1.0);

            if !abs_err.is_finite() || abs_err > atol + rtol * scale {
                passed = false;
            }

            if abs_err > max_abs_error || !abs_err.is_finite() {
                max_abs_error = abs_err;
                max_rel_error = rel_err;
                worst_entry = (r, c);
                worst_analytic = a;
                worst_numeric = b;
            }
        }
    }

    DerivativeCheckReport {
        max_abs_error,
        max_rel_error,
        worst_entry,
        worst_analytic,
        worst_numeric,
        passed,
    }
}

/// Zero-allocation central (or boundary-safe one-sided) finite-difference gradient
/// writing into `grad_out` using caller-supplied `work` (`len == x.len()`).
///
/// Reuses a caller-supplied `f0_cached = Some(f(x))` on active box boundaries to
/// avoid redundant center evaluations along every boundary coordinate.
///
/// # Errors
///
/// Propagates objective evaluation failures or non-finite values.
pub(crate) fn central_diff_grad_with_f0_into<P: Objective + ?Sized>(
    problem: &P,
    x: &[f64],
    mut f0_cached: Option<f64>,
    bounds: Option<&Bounds>,
    explicit_step: Option<f64>,
    work: &mut [f64],
    grad_out: &mut [f64],
) -> Result<usize> {
    let n = x.len();
    work[..n].copy_from_slice(x);

    let mut evals = 0usize;

    for j in 0..n {
        let xj = x[j];
        let h = explicit_step.unwrap_or_else(|| optimal_step_central(xj, 1.0));
        let lo_bound = bounds.map_or(f64::NEG_INFINITY, |b| b.lower()[j]);
        let hi_bound = bounds.map_or(f64::INFINITY, |b| b.upper()[j]);

        let raw_hi = perturb(xj, h).unwrap_or(xj + h);
        let raw_lo = perturb(xj, -h).unwrap_or(xj - h);

        let hi = raw_hi.min(hi_bound);
        let lo = raw_lo.max(lo_bound);

        if hi > xj && lo < xj {
            work[j] = hi;
            let f_hi = problem.eval(&work[..n])?;
            work[j] = lo;
            let f_lo = problem.eval(&work[..n])?;
            work[j] = xj;
            evals += 2;
            grad_out[j] = (f_hi - f_lo) / (hi - lo);
        } else if hi > xj {
            let f0 = match f0_cached {
                Some(v) => v,
                None => {
                    let v = problem.eval(&work[..n])?;
                    evals += 1;
                    f0_cached = Some(v);
                    v
                }
            };

            work[j] = hi;
            let f_hi = problem.eval(&work[..n])?;
            work[j] = xj;
            evals += 1;
            grad_out[j] = (f_hi - f0) / (hi - xj);
        } else if lo < xj {
            let f0 = match f0_cached {
                Some(v) => v,
                None => {
                    let v = problem.eval(&work[..n])?;
                    evals += 1;
                    f0_cached = Some(v);
                    v
                }
            };

            work[j] = lo;
            let f_lo = problem.eval(&work[..n])?;
            work[j] = xj;
            evals += 1;
            grad_out[j] = (f0 - f_lo) / (xj - lo);
        } else {
            grad_out[j] = 0.0;
        }

        if !grad_out[j].is_finite() {
            return Err(Error::NonFinite);
        }
    }

    Ok(evals)
}

/// Optional bounds and step configuration for finite-difference Jacobian helpers.
#[derive(Clone, Copy)]
pub(crate) struct FdJacConfig<'a> {
    pub(crate) bounds: Option<&'a Bounds>,
    pub(crate) explicit_step: Option<f64>,
}

/// Caller-supplied scratch buffers for zero-allocation finite-difference Jacobians.
pub(crate) struct FdJacScratch<'a> {
    pub(crate) work_x: &'a mut [f64],
    pub(crate) r_hi: &'a mut [f64],
    pub(crate) r_lo: &'a mut [f64],
}

/// Zero-allocation central (or boundary-safe one-sided) finite-difference Jacobian
/// writing row-major `m × n` entries into `jac_out` using caller-supplied scratch.
///
/// # Errors
///
/// Propagates residual evaluation failures or non-finite values.
pub(crate) fn central_diff_jacobian_into<P: LeastSquaresResidual + ?Sized>(
    problem: &P,
    x: &[f64],
    r_center: &[f64],
    cfg: FdJacConfig<'_>,
    scratch: FdJacScratch<'_>,
    jac_out: &mut [f64],
) -> Result<usize> {
    let FdJacConfig {
        bounds,
        explicit_step,
    } = cfg;
    let FdJacScratch { work_x, r_hi, r_lo } = scratch;

    let n = x.len();
    let m = r_center.len();
    work_x[..n].copy_from_slice(x);

    let mut evals = 0usize;

    for j in 0..n {
        let xj = x[j];
        let h = explicit_step.unwrap_or_else(|| optimal_step_central(xj, 1.0));
        let lo_bound = bounds.map_or(f64::NEG_INFINITY, |b| b.lower()[j]);
        let hi_bound = bounds.map_or(f64::INFINITY, |b| b.upper()[j]);

        let raw_hi = perturb(xj, h).unwrap_or(xj + h);
        let raw_lo = perturb(xj, -h).unwrap_or(xj - h);

        let hi = raw_hi.min(hi_bound);
        let lo = raw_lo.max(lo_bound);

        if hi > xj && lo < xj {
            work_x[j] = hi;
            problem.eval_residuals(&work_x[..n], &mut r_hi[..m])?;
            work_x[j] = lo;
            problem.eval_residuals(&work_x[..n], &mut r_lo[..m])?;
            work_x[j] = xj;
            evals += 2;

            let inv_span = 1.0 / (hi - lo);

            for i in 0..m {
                let d = (r_hi[i] - r_lo[i]) * inv_span;

                if !d.is_finite() {
                    return Err(Error::NonFinite);
                }

                jac_out[i * n + j] = d;
            }
        } else if hi > xj {
            work_x[j] = hi;
            problem.eval_residuals(&work_x[..n], &mut r_hi[..m])?;
            work_x[j] = xj;
            evals += 1;

            let inv_span = 1.0 / (hi - xj);

            for i in 0..m {
                let d = (r_hi[i] - r_center[i]) * inv_span;

                if !d.is_finite() {
                    return Err(Error::NonFinite);
                }

                jac_out[i * n + j] = d;
            }
        } else if lo < xj {
            work_x[j] = lo;
            problem.eval_residuals(&work_x[..n], &mut r_lo[..m])?;
            work_x[j] = xj;
            evals += 1;

            let inv_span = 1.0 / (xj - lo);

            for i in 0..m {
                let d = (r_center[i] - r_lo[i]) * inv_span;

                if !d.is_finite() {
                    return Err(Error::NonFinite);
                }

                jac_out[i * n + j] = d;
            }
        } else {
            for i in 0..m {
                jac_out[i * n + j] = 0.0;
            }
        }
    }

    Ok(evals)
}

/// Zero-allocation boundary-safe forward (or backward at upper bound) finite-difference
/// Jacobian requiring only `n` residual evaluations per step (half of central FD!).
///
/// # Errors
///
/// Propagates residual evaluation failures or non-finite values.
pub(crate) fn forward_diff_jacobian_into<P: LeastSquaresResidual + ?Sized>(
    problem: &P,
    x: &[f64],
    r_center: &[f64],
    cfg: FdJacConfig<'_>,
    work_x: &mut [f64],
    r_pert: &mut [f64],
    jac_out: &mut [f64],
) -> Result<usize> {
    const SQRT_EPS: f64 = 1.490_116_119_384_765_6e-8;
    let FdJacConfig {
        bounds,
        explicit_step,
    } = cfg;

    let n = x.len();
    let m = r_center.len();
    work_x[..n].copy_from_slice(x);

    let mut evals = 0usize;

    for j in 0..n {
        let xj = x[j];
        let h = explicit_step.unwrap_or_else(|| SQRT_EPS * xj.abs().max(1.0));
        let lo_bound = bounds.map_or(f64::NEG_INFINITY, |b| b.lower()[j]);
        let hi_bound = bounds.map_or(f64::INFINITY, |b| b.upper()[j]);

        let raw_hi = perturb(xj, h).unwrap_or(xj + h);
        let raw_lo = perturb(xj, -h).unwrap_or(xj - h);
        let hi = raw_hi.min(hi_bound);
        let lo = raw_lo.max(lo_bound);

        let (target, sign_fwd) = if hi - xj >= 0.5 * h && hi > xj {
            (hi, true)
        } else if xj - lo > 0.0 {
            (lo, false)
        } else if hi > xj {
            (hi, true)
        } else {
            for i in 0..m {
                jac_out[i * n + j] = 0.0;
            }

            continue;
        };

        work_x[j] = target;
        problem.eval_residuals(&work_x[..n], &mut r_pert[..m])?;
        work_x[j] = xj;
        evals += 1;

        let inv_span = if sign_fwd {
            1.0 / (target - xj)
        } else {
            1.0 / (xj - target)
        };

        for i in 0..m {
            let diff = if sign_fwd {
                r_pert[i] - r_center[i]
            } else {
                r_center[i] - r_pert[i]
            };
            let d = diff * inv_span;

            if !d.is_finite() {
                return Err(Error::NonFinite);
            }

            jac_out[i * n + j] = d;
        }
    }

    Ok(evals)
}
