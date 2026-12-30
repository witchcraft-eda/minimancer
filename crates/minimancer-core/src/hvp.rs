//! Matrix-free second-order Hessian-vector product (`HVP`), Jacobian-vector
//! product (`JVP`), and vector-Jacobian product (`VJP`) traits and adapters.
//!
//! Designed for large-scale ($P = 500\text{–}20,000+$) matrix-free second-order
//! optimization (`TrustRegionNewtonCg`, `TruncatedNewtonSqp`, and symmetric
//! sparse Hessian coloring) in $O(n)$ memory without materializing dense
//! $n \times n$ Hessians or $m \times n$ Jacobians.

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::{Bounds, ConstrainedProblem, Error, Objective, Result, SparseConstrainedProblem};

/// Symmetric positive-definite preconditioner $M^{-1}$ for matrix-free
/// Krylov / Newton-CG solvers.
pub trait Preconditioner {
    /// Dimension $n$ of the vector space.
    fn dim(&self) -> usize;

    /// Apply $z_{\text{out}} \leftarrow M^{-1} r$ with zero allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `r` or `z_out` has wrong length.
    fn apply(&self, r: &[f64], z_out: &mut [f64]) -> Result<()>;
}

/// Identity preconditioner $M^{-1} = I$ (zero-cost no-op copy).
#[derive(Clone, Copy, Debug)]
pub struct IdentityPreconditioner {
    dim: usize,
}

impl IdentityPreconditioner {
    /// Construct an identity preconditioner for dimension `dim`.
    #[inline]
    #[must_use]
    pub const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl Preconditioner for IdentityPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn apply(&self, r: &[f64], z_out: &mut [f64]) -> Result<()> {
        if r.len() != self.dim || z_out.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: r.len().min(z_out.len()),
            });
        }

        z_out.copy_from_slice(r);

        Ok(())
    }
}

/// Positive diagonal (Jacobi) preconditioner $M^{-1} = \mathrm{diag}(d_i^{-1})$.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagonalPreconditioner {
    inv_diag: Vec<f64>,
}

impl DiagonalPreconditioner {
    /// Construct from positive diagonal entries $d_i > 0$ (stores $d_i^{-1}$).
    ///
    /// # Errors
    ///
    /// Rejects empty, non-finite, or non-positive diagonal entries.
    pub fn from_diag(diag: &[f64]) -> Result<Self> {
        if diag.is_empty() {
            return Err(Error::InvalidParameter(
                "preconditioner dimension must be >= 1",
            ));
        }

        let mut inv_diag = Vec::with_capacity(diag.len());

        for &d in diag {
            if !d.is_finite() || d <= 0.0 {
                return Err(Error::InvalidParameter(
                    "diagonal preconditioner entries must be finite and strictly positive",
                ));
            }

            inv_diag.push(1.0 / d);
        }

        Ok(Self { inv_diag })
    }

    /// Update inverse-diagonal entries in place from positive diagonal entries
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects length mismatches or non-positive / non-finite values.
    pub fn update_from_diag(&mut self, diag: &[f64]) -> Result<()> {
        if diag.len() != self.inv_diag.len() {
            return Err(Error::DimensionMismatch {
                expected: self.inv_diag.len(),
                actual: diag.len(),
            });
        }

        for (slot, &d) in self.inv_diag.iter_mut().zip(diag.iter()) {
            if !d.is_finite() || d <= 0.0 {
                return Err(Error::InvalidParameter(
                    "diagonal preconditioner entries must be finite and strictly positive",
                ));
            }

            *slot = 1.0 / d;
        }

        Ok(())
    }
}

impl Preconditioner for DiagonalPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.inv_diag.len()
    }

    #[inline]
    fn apply(&self, r: &[f64], z_out: &mut [f64]) -> Result<()> {
        if r.len() != self.inv_diag.len() || z_out.len() != self.inv_diag.len() {
            return Err(Error::DimensionMismatch {
                expected: self.inv_diag.len(),
                actual: r.len().min(z_out.len()),
            });
        }

        for ((slot, &ri), &inv_d) in z_out.iter_mut().zip(r.iter()).zip(self.inv_diag.iter()) {
            *slot = ri * inv_d;
        }

        Ok(())
    }
}

/// Matrix-free second-order objective providing directional Hessian-vector
/// products $\nabla^2 f(x) v$ in $O(n)$ memory.
pub trait HessianVectorProduct: Objective {
    /// Compute the Hessian-vector product $h_v = \nabla^2 f(x) v$ into `hv_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch, non-finite values, or callback failure.
    fn eval_hvp(&self, x: &[f64], v: &[f64], hv_out: &mut [f64]) -> Result<()>;

    /// Whether [`Self::apply_preconditioner`] supplies a problem-specific
    /// positive-definite preconditioner $M(x)^{-1}$.
    #[inline]
    fn has_preconditioner(&self) -> bool {
        false
    }

    /// Apply a symmetric positive-definite preconditioner $z_{\text{out}} = M(x)^{-1} r$
    /// at iterate `x`. Defaults to the identity operator.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch or non-finite values.
    #[inline]
    fn apply_preconditioner(&self, x: &[f64], r: &[f64], z_out: &mut [f64]) -> Result<()> {
        let n = self.dim();

        if x.len() != n || r.len() != n || z_out.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x.len().min(r.len()).min(z_out.len()),
            });
        }

        z_out.copy_from_slice(r);

        Ok(())
    }
}

/// Directional finite-difference scheme used by [`FdHvpObjective`] and
/// [`eval_fd_hvp_into`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FdHvpMode {
    /// Forward directional difference $(\nabla f(x + h v) - \nabla f(x)) / h$
    /// (1 gradient evaluation when $\nabla f(x)$ is supplied).
    Forward,
    /// Central directional difference $(\nabla f(x + h v) - \nabla f(x - h v)) / (2 h)$
    /// ($O(\varepsilon^{2/3})$ accuracy, symmetric, default).
    #[default]
    Central,
}

/// Zero-allocation directional finite-difference Hessian-vector product for any
/// [`Objective`] with analytical gradients.
///
/// Writes $\nabla^2 f(x) v$ into `hv_out` using caller-owned scratch slices
/// `x_work`, `g_work`, and `g_base` (each of length `obj.dim()`). When
/// `mode == FdHvpMode::Forward` and `grad_at_x` is `Some(g)`, only a single
/// gradient evaluation at $x + h v$ is performed.
///
/// # Errors
///
/// Returns [`Error::NotSupported`] if `obj` does not provide analytical gradients,
/// [`Error::DimensionMismatch`] on mismatched slice lengths, or propagates
/// evaluation failures and non-finite outputs.
#[allow(clippy::too_many_arguments)]
pub fn eval_fd_hvp_into<P: Objective + ?Sized>(
    obj: &P,
    x: &[f64],
    grad_at_x: Option<&[f64]>,
    v: &[f64],
    mode: FdHvpMode,
    explicit_step: Option<f64>,
    x_work: &mut [f64],
    g_work: &mut [f64],
    g_base: &mut [f64],
    hv_out: &mut [f64],
) -> Result<()> {
    let n = obj.dim();

    if x.len() != n
        || v.len() != n
        || x_work.len() != n
        || g_work.len() != n
        || g_base.len() != n
        || hv_out.len() != n
    {
        return Err(Error::DimensionMismatch {
            expected: n,
            actual: x
                .len()
                .min(v.len())
                .min(x_work.len())
                .min(g_work.len())
                .min(g_base.len())
                .min(hv_out.len()),
        });
    }

    if !obj.has_gradient() {
        return Err(Error::NotSupported(
            "directional FD HVP requires an objective with analytic gradients",
        ));
    }

    let mut v_norm_sq = 0.0_f64;
    let mut x_norm_sq = 0.0_f64;

    for i in 0..n {
        v_norm_sq += v[i] * v[i];
        x_norm_sq += x[i] * x[i];
    }

    if !v_norm_sq.is_finite() || !x_norm_sq.is_finite() {
        return Err(Error::NonFinite);
    }

    let v_norm = v_norm_sq.sqrt();

    if v_norm <= 1e-300 {
        hv_out.fill(0.0);
        return Ok(());
    }

    let scale = 1.0 + x_norm_sq.sqrt();

    let h = match explicit_step {
        Some(step) if step.is_finite() && step > 0.0 => step,
        Some(_) => {
            return Err(Error::InvalidParameter(
                "FD HVP step size must be finite and strictly positive",
            ));
        }
        None => {
            let eps = match mode {
                FdHvpMode::Forward => 1.490_116_119_384_765_6e-8,
                FdHvpMode::Central => 6.0e-6,
            };

            eps * scale / v_norm
        }
    };

    match mode {
        FdHvpMode::Forward => {
            let g0: &[f64] = match grad_at_x {
                Some(g) => {
                    if g.len() != n {
                        return Err(Error::DimensionMismatch {
                            expected: n,
                            actual: g.len(),
                        });
                    }

                    g
                }
                None => {
                    let _ = obj.eval_with_grad(x, g_base)?;
                    g_base
                }
            };

            for i in 0..n {
                x_work[i] = x[i] + h * v[i];
            }

            let _ = obj.eval_with_grad(x_work, g_work)?;
            let inv_h = 1.0 / h;

            for i in 0..n {
                let val = (g_work[i] - g0[i]) * inv_h;

                if !val.is_finite() {
                    return Err(Error::NonFinite);
                }

                hv_out[i] = val;
            }
        }
        FdHvpMode::Central => {
            for i in 0..n {
                x_work[i] = x[i] + h * v[i];
            }

            let _ = obj.eval_with_grad(x_work, g_work)?;

            for i in 0..n {
                x_work[i] = x[i] - h * v[i];
            }

            let _ = obj.eval_with_grad(x_work, g_base)?;
            let inv_2h = 0.5 / h;

            for i in 0..n {
                let val = (g_work[i] - g_base[i]) * inv_2h;

                if !val.is_finite() {
                    return Err(Error::NonFinite);
                }

                hv_out[i] = val;
            }
        }
    }

    Ok(())
}

struct FdHvpScratch {
    x_work: Vec<f64>,
    g_work: Vec<f64>,
    g_base: Vec<f64>,
}

/// Zero-allocation directional finite-difference [`HessianVectorProduct`]
/// adapter wrapping any [`Objective`] with analytical gradients.
pub struct FdHvpObjective<P> {
    inner: P,
    mode: FdHvpMode,
    explicit_step: Option<f64>,
    scratch: RefCell<FdHvpScratch>,
}

impl<P: Objective> FdHvpObjective<P> {
    /// Wrap `inner` using central directional finite differences (`O(eps^(2/3))`
    /// accuracy, pre-allocated $O(n)$ scratch for zero-allocation `eval_hvp`).
    #[must_use]
    pub fn new(inner: P) -> Self {
        let n = inner.dim();

        Self {
            inner,
            mode: FdHvpMode::Central,
            explicit_step: None,
            scratch: RefCell::new(FdHvpScratch {
                x_work: vec![0.0_f64; n],
                g_work: vec![0.0_f64; n],
                g_base: vec![0.0_f64; n],
            }),
        }
    }

    /// Select [`FdHvpMode::Forward`] or [`FdHvpMode::Central`].
    #[must_use]
    pub const fn with_mode(mut self, mode: FdHvpMode) -> Self {
        self.mode = mode;
        self
    }

    /// Override the automatic directional perturbation step size `h`.
    #[must_use]
    pub const fn with_step(mut self, step: f64) -> Self {
        self.explicit_step = Some(step);
        self
    }

    /// Borrow the wrapped objective.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.inner
    }
}

impl<P: Objective> Objective for FdHvpObjective<P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn eval(&self, x: &[f64]) -> Result<f64> {
        self.inner.eval(x)
    }

    #[inline]
    fn has_gradient(&self) -> bool {
        self.inner.has_gradient()
    }

    #[inline]
    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        self.inner.eval_with_grad(x, grad_out)
    }

    #[inline]
    fn has_hessian(&self) -> bool {
        self.inner.has_hessian()
    }

    #[inline]
    fn eval_hessian(&self, x: &[f64], hess_out: &mut [f64]) -> Result<()> {
        self.inner.eval_hessian(x, hess_out)
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.inner.bounds()
    }
}

impl<P: Objective> HessianVectorProduct for FdHvpObjective<P> {
    fn eval_hvp(&self, x: &[f64], v: &[f64], hv_out: &mut [f64]) -> Result<()> {
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of FdHvpObjective"))?;

        let FdHvpScratch {
            x_work,
            g_work,
            g_base,
        } = &mut *scratch;

        eval_fd_hvp_into(
            &self.inner,
            x,
            None,
            v,
            self.mode,
            self.explicit_step,
            x_work,
            g_work,
            g_base,
            hv_out,
        )
    }
}

/// Closure adapter implementing [`Objective`] and [`HessianVectorProduct`].
#[derive(Clone, Debug)]
pub struct FnHvpObjective<F, G, H> {
    dim: usize,
    bounds: Option<Bounds>,
    f: F,
    g: G,
    hvp: H,
}

impl<F, G, H> FnHvpObjective<F, G, H>
where
    F: Fn(&[f64]) -> Result<f64>,
    G: Fn(&[f64], &mut [f64]) -> Result<f64>,
    H: Fn(&[f64], &[f64], &mut [f64]) -> Result<()>,
{
    /// Wrap value, `(value, gradient)`, and Hessian-vector product closures.
    #[must_use]
    pub const fn new(dim: usize, f: F, g: G, hvp: H) -> Self {
        Self {
            dim,
            bounds: None,
            f,
            g,
            hvp,
        }
    }

    /// Attach optional box bounds to this objective.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }
}

impl<F, G, H> Objective for FnHvpObjective<F, G, H>
where
    F: Fn(&[f64]) -> Result<f64>,
    G: Fn(&[f64], &mut [f64]) -> Result<f64>,
    H: Fn(&[f64], &[f64], &mut [f64]) -> Result<()>,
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

impl<F, G, H> HessianVectorProduct for FnHvpObjective<F, G, H>
where
    F: Fn(&[f64]) -> Result<f64>,
    G: Fn(&[f64], &mut [f64]) -> Result<f64>,
    H: Fn(&[f64], &[f64], &mut [f64]) -> Result<()>,
{
    #[inline]
    fn eval_hvp(&self, x: &[f64], v: &[f64], hv_out: &mut [f64]) -> Result<()> {
        if x.len() != self.dim || v.len() != self.dim || hv_out.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len().min(v.len()).min(hv_out.len()),
            });
        }

        (self.hvp)(x, v, hv_out)?;

        if !hv_out.iter().all(|val| val.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }
}

/// Matrix-free nonlinearly constrained problem supporting Lagrangian
/// Hessian-vector products (`eval_lagrangian_hvp`), constraint Jacobian-vector
/// products (`eval_jvp`), and constraint vector-Jacobian products (`eval_vjp`)
/// in $O(n + m)$ memory without materializing dense Hessians or Jacobians.
pub trait ConstrainedHvp: ConstrainedProblem {
    /// Compute the Lagrangian Hessian-vector product
    ///
    /// $$h_v = \left(\sigma \nabla^2 f(x) + \sum_{i=1}^{m_h} \lambda_{h,i} \nabla^2 h_i(x)
    ///   + \sum_{j=1}^{m_g} \lambda_{g,j} \nabla^2 g_j(x)\right) v$$
    ///
    /// into `hv_out`.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch, non-finite values, or evaluation failure.
    fn eval_lagrangian_hvp(
        &self,
        x: &[f64],
        obj_factor: f64,
        lambda_h: &[f64],
        lambda_g: &[f64],
        v: &[f64],
        hv_out: &mut [f64],
    ) -> Result<()>;

    /// Compute the constraint Jacobian-vector products
    /// $j_{h,v} = J_h(x) v$ (`len == m_h`) and $j_{g,v} = J_g(x) v$ (`len == m_g`).
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch, non-finite values, or evaluation failure.
    fn eval_jvp(
        &self,
        x: &[f64],
        v: &[f64],
        jh_v_out: &mut [f64],
        jg_v_out: &mut [f64],
    ) -> Result<()>;

    /// Compute the combined constraint vector-Jacobian product
    /// $J_h(x)^\top u_h + J_g(x)^\top u_g$ into `jtu_out` (`len == n`).
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch, non-finite values, or evaluation failure.
    fn eval_vjp(&self, x: &[f64], u_h: &[f64], u_g: &[f64], jtu_out: &mut [f64]) -> Result<()>;
}

struct SparseHvpScratch {
    jac_vals: Vec<f64>,
    hess_vals: Vec<f64>,
    grad_tmp: Vec<f64>,
    h_tmp: Vec<f64>,
    g_tmp: Vec<f64>,
}

/// Matrix-free $O(\text{nnz})$ [`ConstrainedHvp`] adapter wrapping any
/// [`SparseConstrainedProblem`] without materializing dense $n \times n$ or
/// $m \times n$ matrices.
pub struct SparseToConstrainedHvp<P> {
    inner: P,
    scratch: RefCell<SparseHvpScratch>,
}

impl<P: SparseConstrainedProblem> SparseToConstrainedHvp<P> {
    /// Wrap a [`SparseConstrainedProblem`] with pre-allocated sparse value
    /// scratch buffers (`O(nnz)` memory, zero warm-loop heap allocations).
    #[must_use]
    pub fn new(inner: P) -> Self {
        let j_nnz = inner.jacobian_pattern().len();
        let h_nnz = inner.hessian_lower_pattern().len();
        let n = inner.dim();
        let m_h = inner.num_equalities();
        let m_g = inner.num_inequalities();

        Self {
            inner,
            scratch: RefCell::new(SparseHvpScratch {
                jac_vals: vec![0.0_f64; j_nnz],
                hess_vals: vec![0.0_f64; h_nnz],
                grad_tmp: vec![0.0_f64; n],
                h_tmp: vec![0.0_f64; m_h],
                g_tmp: vec![0.0_f64; m_g],
            }),
        }
    }

    /// Borrow the underlying [`SparseConstrainedProblem`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.inner
    }
}

impl<P: SparseConstrainedProblem> ConstrainedProblem for SparseToConstrainedHvp<P> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn num_inequalities(&self) -> usize {
        self.inner.num_inequalities()
    }

    #[inline]
    fn num_equalities(&self) -> usize {
        self.inner.num_equalities()
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of SparseToConstrainedHvp"))?;

        self.inner.eval_objective_and_grad(x, &mut scratch.grad_tmp)
    }

    fn eval_objective_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        self.inner.eval_objective_and_grad(x, grad_out)
    }

    fn eval_inequalities(&self, x: &[f64], g_out: &mut [f64]) -> Result<()> {
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of SparseToConstrainedHvp"))?;

        self.inner.eval_constraints(x, &mut scratch.h_tmp, g_out)
    }

    fn eval_equalities(&self, x: &[f64], h_out: &mut [f64]) -> Result<()> {
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of SparseToConstrainedHvp"))?;

        self.inner.eval_constraints(x, h_out, &mut scratch.g_tmp)
    }

    fn eval_all_values(&self, x: &[f64], h_out: &mut [f64], g_out: &mut [f64]) -> Result<f64> {
        let f = self.eval_objective(x)?;
        self.inner.eval_constraints(x, h_out, g_out)?;
        Ok(f)
    }

    fn eval_all_values_and_obj_grad(
        &self,
        x: &[f64],
        grad_out: &mut [f64],
        h_out: &mut [f64],
        g_out: &mut [f64],
    ) -> Result<f64> {
        let f = self.inner.eval_objective_and_grad(x, grad_out)?;
        self.inner.eval_constraints(x, h_out, g_out)?;
        Ok(f)
    }

    #[inline]
    fn has_analytic_derivatives(&self) -> bool {
        true
    }

    #[inline]
    fn bounds(&self) -> Option<&Bounds> {
        self.inner.bounds()
    }
}

impl<P: SparseConstrainedProblem> ConstrainedHvp for SparseToConstrainedHvp<P> {
    fn eval_lagrangian_hvp(
        &self,
        x: &[f64],
        obj_factor: f64,
        lambda_h: &[f64],
        lambda_g: &[f64],
        v: &[f64],
        hv_out: &mut [f64],
    ) -> Result<()> {
        let n = self.inner.dim();

        if x.len() != n || v.len() != n || hv_out.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x.len().min(v.len()).min(hv_out.len()),
            });
        }

        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of SparseToConstrainedHvp"))?;

        self.inner.eval_hessian_values(
            x,
            obj_factor,
            lambda_h,
            lambda_g,
            &mut scratch.hess_vals,
        )?;

        hv_out.fill(0.0);

        for (entry, &val) in self
            .inner
            .hessian_lower_pattern()
            .iter()
            .zip(scratch.hess_vals.iter())
        {
            hv_out[entry.row] += val * v[entry.col];

            if entry.row != entry.col {
                hv_out[entry.col] += val * v[entry.row];
            }
        }

        Ok(())
    }

    fn eval_jvp(
        &self,
        x: &[f64],
        v: &[f64],
        jh_v_out: &mut [f64],
        jg_v_out: &mut [f64],
    ) -> Result<()> {
        let n = self.inner.dim();
        let m_h = self.inner.num_equalities();
        let m_g = self.inner.num_inequalities();

        if x.len() != n || v.len() != n || jh_v_out.len() != m_h || jg_v_out.len() != m_g {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x.len().min(v.len()),
            });
        }

        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of SparseToConstrainedHvp"))?;

        self.inner.eval_jacobian_values(x, &mut scratch.jac_vals)?;

        jh_v_out.fill(0.0);
        jg_v_out.fill(0.0);

        for (entry, &val) in self
            .inner
            .jacobian_pattern()
            .iter()
            .zip(scratch.jac_vals.iter())
        {
            if entry.row < m_h {
                jh_v_out[entry.row] += val * v[entry.col];
            } else {
                jg_v_out[entry.row - m_h] += val * v[entry.col];
            }
        }

        Ok(())
    }

    fn eval_vjp(&self, x: &[f64], u_h: &[f64], u_g: &[f64], jtu_out: &mut [f64]) -> Result<()> {
        let n = self.inner.dim();
        let m_h = self.inner.num_equalities();
        let m_g = self.inner.num_inequalities();

        if x.len() != n || u_h.len() != m_h || u_g.len() != m_g || jtu_out.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x.len().min(jtu_out.len()),
            });
        }

        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| Error::InvalidParameter("re-entrant borrow of SparseToConstrainedHvp"))?;

        self.inner.eval_jacobian_values(x, &mut scratch.jac_vals)?;

        jtu_out.fill(0.0);

        for (entry, &val) in self
            .inner
            .jacobian_pattern()
            .iter()
            .zip(scratch.jac_vals.iter())
        {
            let u_val = if entry.row < m_h {
                u_h[entry.row]
            } else {
                u_g[entry.row - m_h]
            };

            jtu_out[entry.col] += val * u_val;
        }

        Ok(())
    }
}
