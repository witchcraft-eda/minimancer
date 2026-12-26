//! `IPOPT`-class Sparse & Dense Primal-Dual Interior-Point NLP Solver.
//!
//! Solves smooth general constrained nonlinear programs:
//!
//! $$\min_{x \in \mathbb{R}^n} f(x) \quad \text{s.t.} \quad
//!   h(x) = 0, \quad g(x) \le 0, \quad l \le x \le u$$
//!
//! Features:
//! - Condensed symmetric indefinite $(n + m_h + m_g) \times (n + m_h + m_g)$ KKT
//!   formulation (inequality slacks $s > 0$ and box-bound duals $z_L, z_U > 0$
//!   eliminated analytically at every iteration),
//! - Under the `sparse` feature: **pattern-locked zero-allocation** CSC KKT
//!   stamping + `gemmstone-sparse` [`gemmstone_sparse::SparseLdltWorkspace`] with
//!   single symbolic AMD analysis, `1×1`/`2×2` Bunch–Kaufman pivoting, exact
//!   inertia reporting, and zero-allocation warm `factor`/`solve_vec_in_place`,
//! - Under `#![no_std] + alloc` (or small dense problems): exact dense
//!   `gemmstone_dense::PivotedLdltWorkspace` Bunch–Kaufman inertia-aware backend,
//! - Wächter–Biegler (2006) inertia correction Algorithm IC, adaptive/monotone
//!   barrier reduction with Mehrotra predictor–corrector probing, filter line
//!   search with switching condition, and Second-Order Correction (SOC).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemBuffer, MemStack, Side, StackReq};
use gemmstone_dense::PivotedLdltWorkspace;
use gemmstone_matrix::{Col, Mat};
use minimancer_core::{
    Bounds, ConstrainedProblem, Error, Result, SparseConstrainedProblem, SparseEntry, StopSignal,
    TerminationReason,
};

#[cfg(feature = "sparse")]
use gemmstone_core::VectorViewMut;
#[cfg(feature = "sparse")]
use gemmstone_sparse::{
    CholeskyOptions, CompressedMat, CompressedPattern, Major, SparseLdltWorkspace,
};

use super::{
    ConstrainedResult, compute_dense_kkt, eval_eq_jac, eval_ineq_jac, eval_obj_grad,
    powell_bfgs_update, validate_x0,
};

/// Lagrangian Hessian strategy for dense [`ConstrainedProblem`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HessianApproximation {
    /// Use exact analytical Lagrangian Hessian when `problem.has_lagrangian_hessian()`,
    /// otherwise Powell-damped BFGS.
    Auto,
    /// Force Powell-damped BFGS approximation even if an exact Hessian exists.
    Bfgs,
    /// Approximate the Lagrangian Hessian via central finite differences of $\nabla_x \mathcal{L}$
    /// (accurate for small dense problems without analytical Hessians).
    FiniteDifference,
}

/// Configuration options for [`InteriorPointSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InteriorPointOptions {
    /// Target KKT optimality tolerance $\max(\text{primal}, \text{dual}, \text{comp}) \le \text{kkt\_tol}$ (default `1e-9`).
    pub kkt_tol: f64,
    /// Maximum interior-point iterations (default `300`).
    pub max_iterations: usize,
    /// Initial log-barrier parameter $\mu_0 > 0$ (default `0.1`).
    pub initial_mu: f64,
    /// Minimum barrier parameter floor (default `1e-12`).
    pub min_mu: f64,
    /// Monotone barrier reduction factor $\kappa_\mu \in (0, 1)$ (default `0.2`).
    pub mu_linear_decrease_factor: f64,
    /// Superlinear barrier reduction exponent $\theta_\mu \in (1, 2)$ (default `1.5`).
    pub mu_superlinear_decrease_power: f64,
    /// Fraction-to-the-boundary floor $\tau_{\min} \in (0.9, 1)$ (default `0.995`).
    pub tau_min: f64,
    /// Enable Mehrotra affine-probing predictor–corrector acceleration on sparse/exact-Hessian steps (default `true`).
    pub use_mehrotra: bool,
    /// Enable Second-Order Correction (SOC) against the Maratos effect (default `true`).
    pub use_soc: bool,
    /// Hessian approximation policy for dense [`ConstrainedProblem`]s (default `Auto`).
    pub hessian_approximation: HessianApproximation,
}

impl Default for InteriorPointOptions {
    fn default() -> Self {
        Self {
            kkt_tol: 1e-9,
            max_iterations: 300,
            initial_mu: 0.1,
            min_mu: 1e-12,
            mu_linear_decrease_factor: 0.2,
            mu_superlinear_decrease_power: 1.5,
            tau_min: 0.995,
            use_mehrotra: true,
            use_soc: true,
            hessian_approximation: HessianApproximation::Auto,
        }
    }
}

/// Pre-analyzed zero-allocation sparse symmetric KKT factorization workspace
/// backed by `gemmstone-sparse`'s [`SparseLdltWorkspace`].
///
/// Construct once for a fixed [`SparseConstrainedProblem`] sparsity pattern via
/// [`Self::analyze`], then call [`Self::factor_and_solve`] across warm IPOPT
/// iterations with **zero heap allocations**.
#[cfg(feature = "sparse")]
pub struct SparseKktWorkspace {
    n: usize,
    m_h: usize,
    m_g: usize,
    kkt_dim: usize,
    kkt_mat: CompressedMat<f64, usize>,
    diag_slots: Vec<usize>,
    hess_slots: Vec<usize>,
    jac_slots: Vec<usize>,
    ldlt: SparseLdltWorkspace<f64, usize>,
    scratch: MemBuffer,
    last_inertia: (usize, usize, usize),
}

#[cfg(feature = "sparse")]
impl SparseKktWorkspace {
    /// Analyze the combined lower-triangular KKT sparsity structure once and
    /// pre-allocate all numeric factorization and triangular-solve scratch buffers.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds sparsity indices or symbolic analysis failures.
    pub fn analyze(
        n: usize,
        m_h: usize,
        m_g: usize,
        hess_lower_pattern: &[SparseEntry],
        jac_pattern: &[SparseEntry],
    ) -> Result<Self> {
        let m = m_h + m_g;
        let kkt_dim = n + m;

        if n == 0 {
            return Err(Error::InvalidParameter("KKT primal dimension must be >= 1"));
        }

        let mut col_rows: Vec<Vec<usize>> = (0..kkt_dim).map(|c| vec![c]).collect();

        for &entry in hess_lower_pattern {
            if entry.row >= n || entry.col >= n {
                return Err(Error::InvalidParameter(
                    "Hessian sparsity index out of bounds",
                ));
            }

            let (r, c) = if entry.row >= entry.col {
                (entry.row, entry.col)
            } else {
                (entry.col, entry.row)
            };
            col_rows[c].push(r);
        }

        for &entry in jac_pattern {
            if entry.row >= m || entry.col >= n {
                return Err(Error::InvalidParameter(
                    "Jacobian sparsity index out of bounds",
                ));
            }

            col_rows[entry.col].push(n + entry.row);
        }

        let mut ptrs = Vec::with_capacity(kkt_dim + 1);
        ptrs.push(0_usize);
        let mut total_nnz = 0_usize;

        for rows in &mut col_rows {
            rows.sort_unstable();
            rows.dedup();
            total_nnz += rows.len();
            ptrs.push(total_nnz);
        }

        let mut indices = Vec::with_capacity(total_nnz);

        for rows in &col_rows {
            indices.extend_from_slice(rows);
        }

        let pattern = CompressedPattern::new(Major::Col, kkt_dim, kkt_dim, ptrs, indices)
            .map_err(|_| Error::LinearAlgebra("failed to build KKT CSC pattern"))?;
        let mut kkt_mat = CompressedMat::zeros_with_pattern(pattern);

        let mut diag_slots = Vec::with_capacity(kkt_dim);

        for i in 0..kkt_dim {
            let slot = kkt_mat
                .pattern()
                .find_offset(i, i)
                .ok_or(Error::LinearAlgebra("missing KKT diagonal slot"))?;
            diag_slots.push(slot);
        }

        let mut hess_slots = Vec::with_capacity(hess_lower_pattern.len());

        for &entry in hess_lower_pattern {
            let (r, c) = if entry.row >= entry.col {
                (entry.row, entry.col)
            } else {
                (entry.col, entry.row)
            };
            let slot = kkt_mat
                .pattern()
                .find_offset(c, r)
                .ok_or(Error::LinearAlgebra("missing KKT Hessian slot"))?;
            hess_slots.push(slot);
        }

        let mut jac_slots = Vec::with_capacity(jac_pattern.len());

        for &entry in jac_pattern {
            let slot = kkt_mat
                .pattern()
                .find_offset(entry.col, n + entry.row)
                .ok_or(Error::LinearAlgebra("missing KKT Jacobian slot"))?;
            jac_slots.push(slot);
        }

        // Use pure fill-reducing AMD on the full KKT graph so dual multipliers stay
        // interleaved right next to their coupled primal variables (zero Schur-complement
        // fill-in blowup!), relying on SparseLdlt's 1x1/2x2 Bunch-Kaufman pivoting!
        let mut ldlt = SparseLdltWorkspace::<f64, usize>::analyze_with_options(
            kkt_mat.pattern(),
            CholeskyOptions::default(),
        )
        .map_err(|_| Error::LinearAlgebra("SparseLdlt symbolic analysis failed"))?;
        let mut scratch = MemBuffer::new(ldlt.factor_scratch_req(Executor::Seq));

        // Seed nonsingular quasi-definite values to warm-allocate numeric factor buffers
        // once during setup so every warm `stamp_and_factor` performs ZERO heap allocations!
        {
            let vals = kkt_mat.values_mut();

            for &slot in &diag_slots[..n] {
                vals[slot] = 1.0;
            }

            for &slot in &diag_slots[n..kkt_dim] {
                vals[slot] = -1.0;
            }

            for &slot in &jac_slots {
                vals[slot] = 1.0;
            }
        }

        let _ = ldlt.factor(kkt_mat.as_view(), &mut scratch);

        Ok(Self {
            n,
            m_h,
            m_g,
            kkt_dim,
            kkt_mat,
            diag_slots,
            hess_slots,
            jac_slots,
            ldlt,
            scratch,
            last_inertia: (0, 0, 0),
        })
    }

    /// Total KKT matrix order $n + m_h + m_g$.
    #[inline]
    #[must_use]
    pub const fn kkt_dim(&self) -> usize {
        self.kkt_dim
    }

    /// Inertia `(positive, negative, zero)` reported by the most recent factorization.
    #[inline]
    #[must_use]
    pub const fn last_inertia(&self) -> (usize, usize, usize) {
        self.last_inertia
    }

    /// Stamp numeric values into the pattern-locked CSC KKT matrix and factor it
    /// in place with **zero heap allocations**, returning `(n_pos, n_neg, n_zero)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] if factorization fails or slices mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_and_factor(
        &mut self,
        hess_vals: &[f64],
        jac_vals: &[f64],
        primal_diag: &[f64],
        dual_diag: &[f64],
        delta_w: f64,
        delta_c: f64,
    ) -> Result<(usize, usize, usize)> {
        if hess_vals.len() != self.hess_slots.len()
            || jac_vals.len() != self.jac_slots.len()
            || primal_diag.len() != self.n
            || dual_diag.len() != self.m_h + self.m_g
        {
            return Err(Error::InvalidParameter("KKT stamp slice length mismatch"));
        }

        self.kkt_mat.fill_zero();
        let vals = self.kkt_mat.values_mut();

        for (&slot, &v) in self.hess_slots.iter().zip(hess_vals.iter()) {
            vals[slot] += v;
        }

        for (&slot, &v) in self.jac_slots.iter().zip(jac_vals.iter()) {
            vals[slot] += v;
        }

        for i in 0..self.n {
            vals[self.diag_slots[i]] += primal_diag[i] + delta_w;
        }

        for i in 0..(self.m_h + self.m_g) {
            vals[self.diag_slots[self.n + i]] -= dual_diag[i] + delta_c;
        }

        let factor = self
            .ldlt
            .factor(self.kkt_mat.as_view(), &mut self.scratch)
            .map_err(|_| Error::LinearAlgebra("SparseLdlt numeric factorization failed"))?;
        let inertia = factor.inertia();
        self.last_inertia = inertia;

        Ok(inertia)
    }

    /// Solve `K * sol = rhs` in place using the already-factored `SparseLdlt`
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] if no valid factor exists or solve fails.
    pub fn solve_in_place(&mut self, rhs: &mut [f64]) -> Result<()> {
        if rhs.len() != self.kkt_dim {
            return Err(Error::DimensionMismatch {
                expected: self.kkt_dim,
                actual: rhs.len(),
            });
        }

        let Some(factor) = self.ldlt.current() else {
            return Err(Error::LinearAlgebra("SparseLdlt factor not initialized"));
        };

        factor
            .solve_vec_in_place(
                VectorViewMut::from_slice(rhs),
                Executor::Seq,
                &mut self.scratch,
            )
            .map_err(|_| Error::LinearAlgebra("SparseLdlt triangular solve failed"))
    }

    /// Convenience zero-allocation combined stamp, factor, and in-place solve.
    ///
    /// # Errors
    ///
    /// Propagates stamping, factorization, or triangular solve errors.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve(
        &mut self,
        hess_vals: &[f64],
        jac_vals: &[f64],
        primal_diag: &[f64],
        dual_diag: &[f64],
        delta_w: f64,
        delta_c: f64,
        rhs: &mut [f64],
    ) -> Result<(usize, usize, usize)> {
        let inertia = self.stamp_and_factor(
            hess_vals,
            jac_vals,
            primal_diag,
            dual_diag,
            delta_w,
            delta_c,
        )?;
        self.solve_in_place(rhs)?;
        Ok(inertia)
    }
}

/// Placeholder for `#![no_std]` builds when `sparse` feature is disabled.
#[cfg(not(feature = "sparse"))]
#[derive(Clone, Debug, Default)]
pub struct SparseKktWorkspace;

/// Dense Bunch–Kaufman KKT backend (pure `#![no_std] + alloc`, used for small
/// problems and `wasm32` / non-`sparse` builds).
struct DenseKktBackend {
    n: usize,
    m_h: usize,
    m_g: usize,
    kkt_dim: usize,
    kkt: Mat<f64>,
    rhs_col: Col<f64>,
    ldlt: PivotedLdltWorkspace,
    scratch: MemBuffer,
    last_inertia: (usize, usize, usize),
}

impl DenseKktBackend {
    fn new(n: usize, m_h: usize, m_g: usize) -> Self {
        let kkt_dim = n + m_h + m_g;

        Self {
            n,
            m_h,
            m_g,
            kkt_dim,
            kkt: Mat::zeros(kkt_dim, kkt_dim),
            rhs_col: Col::zeros(kkt_dim),
            ldlt: PivotedLdltWorkspace::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
            last_inertia: (0, 0, 0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stamp_and_factor_sparse(
        &mut self,
        hess_pattern: &[SparseEntry],
        hess_vals: &[f64],
        jac_pattern: &[SparseEntry],
        jac_vals: &[f64],
        primal_diag: &[f64],
        dual_diag: &[f64],
        delta_w: f64,
        delta_c: f64,
    ) -> Result<(usize, usize, usize)> {
        let d = self.kkt_dim;

        for r in 0..d {
            for c in 0..d {
                self.kkt[(r, c)] = 0.0;
            }
        }

        for (e, &v) in hess_pattern.iter().zip(hess_vals.iter()) {
            self.kkt[(e.row, e.col)] += v;

            if e.row != e.col {
                self.kkt[(e.col, e.row)] += v;
            }
        }

        for (e, &v) in jac_pattern.iter().zip(jac_vals.iter()) {
            let kr = self.n + e.row;
            let kc = e.col;
            self.kkt[(kr, kc)] += v;
            self.kkt[(kc, kr)] += v;
        }

        for i in 0..self.n {
            self.kkt[(i, i)] += primal_diag[i] + delta_w;
        }

        for i in 0..(self.m_h + self.m_g) {
            self.kkt[(self.n + i, self.n + i)] -= dual_diag[i] + delta_c;
        }

        let factor = self
            .ldlt
            .factor(
                self.kkt.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut self.scratch)),
            )
            .map_err(|_| Error::LinearAlgebra("dense PivotedLdlt factorization failed"))?;
        let inrt = factor.inertia();
        let zero_cnt = d.saturating_sub(inrt.positive + inrt.negative);
        let tup = (inrt.positive, inrt.negative, zero_cnt);
        self.last_inertia = tup;
        Ok(tup)
    }

    fn solve_in_place(&mut self, rhs: &mut [f64]) -> Result<()> {
        let Some(factor) = self.ldlt.current() else {
            return Err(Error::LinearAlgebra("dense PivotedLdlt not initialized"));
        };

        for (i, &v) in rhs.iter().enumerate() {
            self.rhs_col[i] = v;
        }

        factor
            .solve_in_place(self.rhs_col.view_mut().into_matrix())
            .map_err(|_| Error::LinearAlgebra("dense PivotedLdlt solve failed"))?;

        for (i, slot) in rhs.iter_mut().enumerate() {
            *slot = self.rhs_col[i];
        }

        Ok(())
    }
}

enum KktEngine {
    Dense(Box<DenseKktBackend>),
    #[cfg(feature = "sparse")]
    Sparse(Box<SparseKktWorkspace>),
}

impl KktEngine {
    fn new(
        n: usize,
        m_h: usize,
        m_g: usize,
        hess_pattern: &[SparseEntry],
        jac_pattern: &[SparseEntry],
    ) -> Result<Self> {
        #[cfg(feature = "sparse")]
        {
            // Use sparse Bunch-Kaufman LDL^T for medium/large systems (or whenever sparse);
            // keep dense PivotedLdlt for tiny problems (kkt_dim <= 32) where L1-cache dense wins!
            if n + m_h + m_g > 32 {
                return Ok(Self::Sparse(Box::new(SparseKktWorkspace::analyze(
                    n,
                    m_h,
                    m_g,
                    hess_pattern,
                    jac_pattern,
                )?)));
            }
        }

        let _ = (hess_pattern, jac_pattern);
        Ok(Self::Dense(Box::new(DenseKktBackend::new(n, m_h, m_g))))
    }

    #[allow(clippy::too_many_arguments)]
    fn stamp_and_factor(
        &mut self,
        hess_pattern: &[SparseEntry],
        hess_vals: &[f64],
        jac_pattern: &[SparseEntry],
        jac_vals: &[f64],
        primal_diag: &[f64],
        dual_diag: &[f64],
        delta_w: f64,
        delta_c: f64,
    ) -> Result<(usize, usize, usize)> {
        match self {
            Self::Dense(d) => d.stamp_and_factor_sparse(
                hess_pattern,
                hess_vals,
                jac_pattern,
                jac_vals,
                primal_diag,
                dual_diag,
                delta_w,
                delta_c,
            ),
            #[cfg(feature = "sparse")]
            Self::Sparse(s) => {
                let _ = (hess_pattern, jac_pattern);
                s.stamp_and_factor(
                    hess_vals,
                    jac_vals,
                    primal_diag,
                    dual_diag,
                    delta_w,
                    delta_c,
                )
            }
        }
    }

    fn solve_in_place(&mut self, rhs: &mut [f64]) -> Result<()> {
        match self {
            Self::Dense(d) => d.solve_in_place(rhs),
            #[cfg(feature = "sparse")]
            Self::Sparse(s) => s.solve_in_place(rhs),
        }
    }
}

/// Filter entry `(theta, phi_mu)` for Wächter–Biegler filter line search.
#[derive(Clone, Copy, Debug)]
struct FilterEntry {
    theta: f64,
    phi: f64,
}

#[derive(Clone, Debug)]
struct IpoptFilter {
    entries: Vec<FilterEntry>,
    theta_max: f64,
    theta_min: f64,
}

impl IpoptFilter {
    fn new(theta_0: f64) -> Self {
        let theta_max = (1e4 * theta_0.max(1.0)).max(1e4);
        let theta_min = 1e-4 * theta_0.max(1.0);

        Self {
            entries: Vec::new(),
            theta_max,
            theta_min,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn is_acceptable(&self, theta: f64, phi: f64) -> bool {
        const GAMMA_THETA: f64 = 1e-5;
        const GAMMA_PHI: f64 = 1e-5;

        if !theta.is_finite() || !phi.is_finite() || theta > self.theta_max {
            return false;
        }

        for e in &self.entries {
            if theta > (1.0 - GAMMA_THETA) * e.theta && phi > e.phi - GAMMA_PHI * e.theta {
                return false;
            }
        }

        true
    }

    fn add(&mut self, theta: f64, phi: f64) {
        const GAMMA_THETA: f64 = 1e-5;
        const GAMMA_PHI: f64 = 1e-5;

        let new_t = (1.0 - GAMMA_THETA) * theta;
        let new_p = phi - GAMMA_PHI * theta;

        self.entries
            .retain(|e| !(e.theta >= new_t && e.phi >= new_p));
        self.entries.push(FilterEntry { theta, phi });
    }
}

/// `IPOPT`-class sparse & dense primal-dual interior-point nonlinear optimizer.
#[derive(Clone, Copy, Debug)]
pub struct InteriorPointSolver {
    options: InteriorPointOptions,
}

impl InteriorPointSolver {
    /// Create a new [`InteriorPointSolver`] with the given [`InteriorPointOptions`].
    #[inline]
    #[must_use]
    pub const fn new(options: InteriorPointOptions) -> Self {
        Self { options }
    }

    /// Solve a large-scale [`SparseConstrainedProblem`] with exact sparse
    /// Jacobian and Lagrangian Hessian patterns (using zero-allocation
    /// `gemmstone-sparse` `SparseLdlt` under the `sparse` feature!).
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, or numerical failures.
    pub fn solve_sparse<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: SparseConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        validate_x0(n, x0)?;

        let bounds = problem.bounds();
        let jac_pat = problem.jacobian_pattern();
        let hess_pat = problem.hessian_lower_pattern();

        let mut engine = KktEngine::new(n, m_h, m_g, hess_pat, jac_pat)?;

        self.run_interior_point_core(
            n,
            m_h,
            m_g,
            bounds,
            x0,
            stop,
            &mut engine,
            hess_pat,
            jac_pat,
            true,
            |x, grad| problem.eval_objective_and_grad(x, grad),
            |x, h, g| problem.eval_constraints(x, h, g),
            |x, jv| problem.eval_jacobian_values(x, jv),
            |x, obj_f, lh, lg, hv| problem.eval_hessian_values(x, obj_f, lh, lg, hv),
        )
    }

    /// Solve a dense [`ConstrainedProblem`] (automatically using analytical
    /// derivatives and exact Lagrangian Hessian when supplied, or central FD
    /// and Powell-damped BFGS / FD Hessian otherwise!).
    ///
    /// # Errors
    ///
    /// Rejects invalid starting points, dimension mismatches, or numerical failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<ConstrainedResult>
    where
        P: ConstrainedProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();
        let m_h = problem.num_equalities();
        let m_g = problem.num_inequalities();
        validate_x0(n, x0)?;

        let m = m_h + m_g;
        let bounds = problem.bounds();

        // Full lower-triangular dense Hessian pattern and full m x n Jacobian pattern.
        let mut hess_pat = Vec::with_capacity(n * (n + 1) / 2);

        for r in 0..n {
            for c in 0..=r {
                hess_pat.push(SparseEntry::new(r, c));
            }
        }

        let mut jac_pat = Vec::with_capacity(m * n);

        for r in 0..m {
            for c in 0..n {
                jac_pat.push(SparseEntry::new(r, c));
            }
        }

        let mut engine = KktEngine::new(n, m_h, m_g, &hess_pat, &jac_pat)?;

        let use_exact_hess = match self.options.hessian_approximation {
            HessianApproximation::Auto => problem.has_lagrangian_hessian(),
            HessianApproximation::Bfgs | HessianApproximation::FiniteDifference => false,
        };
        let use_fd_hess = !use_exact_hess
            && matches!(
                self.options.hessian_approximation,
                HessianApproximation::FiniteDifference
            );

        let eval_counter = Cell::new(0_usize);
        let grad_counter = Cell::new(0_usize);
        let mut full_hess = vec![0.0_f64; n * n];
        let mut jh_buf = vec![0.0_f64; m_h * n];
        let mut jg_buf = vec![0.0_f64; m_g * n];

        let mut res = self.run_interior_point_core(
            n,
            m_h,
            m_g,
            bounds,
            x0,
            stop,
            &mut engine,
            &hess_pat,
            &jac_pat,
            use_exact_hess || use_fd_hess,
            |x, grad| {
                let mut ec = eval_counter.get();
                let mut gc = grad_counter.get();
                let val = eval_obj_grad(problem, x, grad, &mut ec, &mut gc)?;
                eval_counter.set(ec);
                grad_counter.set(gc);
                Ok(val)
            },
            |x, h, g| {
                if m_h > 0 {
                    problem.eval_equalities(x, h)?;
                }

                if m_g > 0 {
                    problem.eval_inequalities(x, g)?;
                }

                eval_counter.set(eval_counter.get() + 1);
                Ok(())
            },
            |x, jv| {
                let mut ec = eval_counter.get();
                eval_eq_jac(problem, x, &mut jh_buf, &mut ec)?;
                eval_ineq_jac(problem, x, &mut jg_buf, &mut ec)?;
                eval_counter.set(ec);

                for i in 0..m_h {
                    let dst = &mut jv[i * n..(i + 1) * n];
                    dst.copy_from_slice(&jh_buf[i * n..(i + 1) * n]);
                }

                for i in 0..m_g {
                    let dst = &mut jv[(m_h + i) * n..(m_h + i + 1) * n];
                    dst.copy_from_slice(&jg_buf[i * n..(i + 1) * n]);
                }

                Ok(())
            },
            |x, obj_f, lh, lg, hv| {
                if use_exact_hess {
                    problem.eval_lagrangian_hessian(x, obj_f, lg, lh, &mut full_hess)?;
                } else if use_fd_hess {
                    let mut ec = eval_counter.get();
                    eval_fd_lagrangian_hessian(problem, x, obj_f, lh, lg, &mut full_hess, &mut ec)?;
                    eval_counter.set(ec);
                } else {
                    // Identity placeholder; BFGS Hessian is managed directly inside the core loop!
                    full_hess.fill(0.0);

                    for i in 0..n {
                        full_hess[i * n + i] = 1.0;
                    }
                }

                let mut k = 0_usize;

                for r in 0..n {
                    for c in 0..=r {
                        hv[k] = full_hess[r * n + c];
                        k += 1;
                    }
                }

                Ok(())
            },
        )?;

        // Recompute exact dense unscaled KKT residuals for the returned summary.
        let mut g_final = vec![0.0_f64; m_g];
        let mut h_final = vec![0.0_f64; m_h];
        let mut grad_final = vec![0.0_f64; n];
        let mut ec = eval_counter.get();
        let mut gc = grad_counter.get();
        let _ = eval_obj_grad(problem, &res.x, &mut grad_final, &mut ec, &mut gc);

        if m_h > 0 {
            let _ = problem.eval_equalities(&res.x, &mut h_final);
            let _ = eval_eq_jac(problem, &res.x, &mut jh_buf, &mut ec);
        }

        if m_g > 0 {
            let _ = problem.eval_inequalities(&res.x, &mut g_final);
            let _ = eval_ineq_jac(problem, &res.x, &mut jg_buf, &mut ec);
        }

        let (p_feas, d_feas, comp) = compute_dense_kkt(
            &res.x,
            &grad_final,
            &h_final,
            &g_final,
            &jh_buf,
            &jg_buf,
            &res.lambda_h,
            &res.lambda_g,
            &res.z_lower,
            &res.z_upper,
            bounds,
        );
        res.primal_feasibility = p_feas;
        res.dual_feasibility = d_feas;
        res.complementarity = comp;
        res.kkt_residual = p_feas.max(d_feas).max(comp);
        res.evaluations = res.evaluations.max(ec);
        res.gradient_evaluations = res.gradient_evaluations.max(gc);

        Ok(res)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_interior_point_core<S, FO, FC, FJ, FH>(
        &self,
        n: usize,
        m_h: usize,
        m_g: usize,
        bounds: Option<&Bounds>,
        x0: &[f64],
        stop: &S,
        engine: &mut KktEngine,
        hess_pat: &[SparseEntry],
        jac_pat: &[SparseEntry],
        exact_hessian: bool,
        mut eval_obj_grad: FO,
        mut eval_cons: FC,
        mut eval_jac: FJ,
        mut eval_hess: FH,
    ) -> Result<ConstrainedResult>
    where
        S: StopSignal + ?Sized,
        FO: FnMut(&[f64], &mut [f64]) -> Result<f64>,
        FC: FnMut(&[f64], &mut [f64], &mut [f64]) -> Result<()>,
        FJ: FnMut(&[f64], &mut [f64]) -> Result<()>,
        FH: FnMut(&[f64], f64, &[f64], &[f64], &mut [f64]) -> Result<()>,
    {
        let m = m_h + m_g;
        let kkt_dim = n + m;
        let kkt_tol = self.options.kkt_tol.max(1e-14);

        // Identify finite box bounds & fixed variables.
        let mut has_l = vec![false; n];
        let mut has_u = vec![false; n];
        let mut is_fixed = vec![false; n];
        let mut lower = vec![f64::NEG_INFINITY; n];
        let mut upper = vec![f64::INFINITY; n];

        if let Some(b) = bounds {
            let lo = b.lower();
            let hi = b.upper();

            for i in 0..n {
                lower[i] = lo[i];
                upper[i] = hi[i];

                if lo[i].is_finite() && hi[i].is_finite() && (hi[i] - lo[i]).abs() <= 1e-14 {
                    is_fixed[i] = true;
                } else {
                    has_l[i] = lo[i].is_finite();
                    has_u[i] = hi[i].is_finite();
                }
            }
        }

        // 1. Push initial x strictly inside finite box bounds (IPOPT Section 3.6).
        let mut x = x0.to_vec();

        for i in 0..n {
            if is_fixed[i] {
                x[i] = lower[i];
            } else if has_l[i] && has_u[i] {
                let width = upper[i] - lower[i];
                let margin = (0.01 * width)
                    .min(0.01 * lower[i].abs().max(1.0))
                    .min(0.01 * upper[i].abs().max(1.0))
                    .max(1e-8 * width);
                x[i] = x[i].clamp(lower[i] + margin, upper[i] - margin);
            } else if has_l[i] {
                let margin = (0.01 * lower[i].abs().max(1.0)).max(1e-4);

                if x[i] < lower[i] + margin {
                    x[i] = lower[i] + margin;
                }
            } else if has_u[i] {
                let margin = (0.01 * upper[i].abs().max(1.0)).max(1e-4);

                if x[i] > upper[i] - margin {
                    x[i] = upper[i] - margin;
                }
            }
        }

        // Reusable evaluation and KKT buffers (pre-allocated ONCE!).
        let mut grad = vec![0.0_f64; n];
        let mut h = vec![0.0_f64; m_h];
        let mut g = vec![0.0_f64; m_g];
        let mut jac_vals = vec![0.0_f64; jac_pat.len()];
        let mut hess_vals = vec![0.0_f64; hess_pat.len()];
        let mut primal_diag = vec![0.0_f64; n];
        let mut dual_diag = vec![0.0_f64; m];
        let mut rhs = vec![0.0_f64; kkt_dim];
        let mut rhs_work = vec![0.0_f64; kkt_dim];
        let mut jt_y = vec![0.0_f64; n];

        let mut x_trial = vec![0.0_f64; n];
        let mut s_trial = vec![0.0_f64; m_g];
        let mut h_trial = vec![0.0_f64; m_h];
        let mut g_trial = vec![0.0_f64; m_g];
        let mut grad_trial = vec![0.0_f64; n];

        let mut dx = vec![0.0_f64; n];
        let mut dy_h = vec![0.0_f64; m_h];
        let mut dy_g = vec![0.0_f64; m_g];
        let mut ds = vec![0.0_f64; m_g];
        let mut dz_l = vec![0.0_f64; n];
        let mut dz_u = vec![0.0_f64; n];

        let mut dx_c = vec![0.0_f64; n];
        let mut dy_h_c = vec![0.0_f64; m_h];
        let mut dy_g_c = vec![0.0_f64; m_g];
        let mut ds_c = vec![0.0_f64; m_g];
        let mut dz_l_c = vec![0.0_f64; n];
        let mut dz_u_c = vec![0.0_f64; n];
        let mut rhs_soc = vec![0.0_f64; kkt_dim];
        let mut dx_soc = vec![0.0_f64; n];
        let mut ds_soc = vec![0.0_f64; m_g];

        // Dense BFGS matrix (only populated when `!exact_hessian`).
        let mut bfgs_b: Vec<f64> = if exact_hessian {
            Vec::new()
        } else {
            let mut b = vec![0.0_f64; n * n];

            for i in 0..n {
                b[i * n + i] = 1.0;
            }

            b
        };
        let mut prev_x = vec![0.0_f64; n];
        let mut prev_grad = vec![0.0_f64; n];
        let mut prev_jac_vals = vec![0.0_f64; jac_pat.len()];
        let mut have_prev_bfgs = false;

        let mut f_val = eval_obj_grad(&x, &mut grad)?;
        eval_cons(&x, &mut h, &mut g)?;
        eval_jac(&x, &mut jac_vals)?;
        let mut evaluations = 1_usize;
        let mut grad_evaluations = 1_usize;

        // Initialize slacks s > 0 and dual multipliers.
        let mut s = vec![0.0_f64; m_g];

        for j in 0..m_g {
            s[j] = if g[j] < -1e-2 {
                -g[j]
            } else {
                1.0_f64.max(0.1 * g[j].abs())
            };
        }

        let mut y_h = vec![0.0_f64; m_h];
        let mut y_g = vec![1.0_f64; m_g];
        let mut z_l = vec![0.0_f64; n];
        let mut z_u = vec![0.0_f64; n];

        for i in 0..n {
            if has_l[i] {
                z_l[i] = 1.0;
            }

            if has_u[i] {
                z_u[i] = 1.0;
            }
        }

        let has_ineq_or_bounds = m_g > 0 || has_l.iter().any(|&b| b) || has_u.iter().any(|&b| b);
        let mut mu = if has_ineq_or_bounds {
            self.options.initial_mu.max(1e-6)
        } else {
            0.0
        };

        // Least-squares initialization for equality multipliers y_h when m_h > 0.
        if m_h > 0 {
            hess_vals.fill(0.0);
            primal_diag.fill(1.0);
            dual_diag.fill(0.0);

            if engine
                .stamp_and_factor(
                    hess_pat,
                    &hess_vals,
                    jac_pat,
                    &jac_vals,
                    &primal_diag,
                    &dual_diag,
                    0.0,
                    1e-8,
                )
                .is_ok()
            {
                for i in 0..n {
                    rhs[i] = -(grad[i] - z_l[i] + z_u[i]);
                }

                for i in 0..m {
                    rhs[n + i] = 0.0;
                }

                if engine.solve_in_place(&mut rhs).is_ok() {
                    let y_inf = rhs[n..(n + m_h)]
                        .iter()
                        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

                    if y_inf.is_finite() && y_inf <= 1e3 {
                        y_h.copy_from_slice(&rhs[n..(n + m_h)]);
                    }
                }
            }
        }

        let theta_0 = constraint_violation_l1(&h, &g, &s);
        let mut filter = IpoptFilter::new(theta_0);
        let mut last_delta_w = 0.0_f64;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut iterations = 0_usize;

        for iter in 0..self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            iterations = iter;

            // Compute J^T y into `jt_y` (0 allocs!).
            compute_jt_y(jac_pat, &jac_vals, m_h, &y_h, &y_g, &mut jt_y);

            // Evaluate unscaled NLP KKT residuals (E_0) and barrier KKT residuals (E_mu).
            let (p_feas, d_feas, comp_0, e_mu) = compute_ipopt_residuals(
                &x, &s, &grad, &jt_y, &h, &g, &y_g, &z_l, &z_u, &lower, &upper, &has_l, &has_u,
                &is_fixed, mu,
            );
            let kkt_0 = p_feas.max(d_feas).max(comp_0);

            if kkt_0 <= kkt_tol {
                termination = TerminationReason::Converged;
                break;
            }

            // Update barrier parameter mu whenever barrier subproblem is sufficiently solved!
            if has_ineq_or_bounds {
                let mut mu_updated = false;

                while mu > self.options.min_mu && e_mu <= 10.0 * mu {
                    let next_mu = (self.options.mu_linear_decrease_factor * mu)
                        .min(mu.powf(self.options.mu_superlinear_decrease_power))
                        .max(kkt_tol * 0.05)
                        .max(self.options.min_mu);

                    if (next_mu - mu).abs() <= 1e-18 {
                        break;
                    }

                    mu = next_mu;
                    mu_updated = true;

                    let (_, _, _, new_emu) = compute_ipopt_residuals(
                        &x, &s, &grad, &jt_y, &h, &g, &y_g, &z_l, &z_u, &lower, &upper, &has_l,
                        &has_u, &is_fixed, mu,
                    );

                    if new_emu > 10.0 * mu {
                        break;
                    }
                }

                if mu_updated {
                    filter.clear();
                }
            }

            // Evaluate (or stamp BFGS) Lagrangian Hessian.
            if exact_hessian {
                eval_hess(&x, 1.0, &y_h, &y_g, &mut hess_vals)?;
            } else {
                let mut k = 0_usize;

                for r in 0..n {
                    for c in 0..=r {
                        hess_vals[k] = bfgs_b[r * n + c];
                        k += 1;
                    }
                }
            }

            // Assemble barrier diagonal terms Sigma_x and Sigma_s^{-1}.
            for i in 0..n {
                if is_fixed[i] {
                    primal_diag[i] = 1e30;
                    continue;
                }

                let mut diag = 0.0_f64;

                if has_l[i] {
                    diag += z_l[i] / (x[i] - lower[i]).max(1e-16);
                }

                if has_u[i] {
                    diag += z_u[i] / (upper[i] - x[i]).max(1e-16);
                }

                primal_diag[i] = diag.min(1e20);
            }

            for slot in dual_diag.iter_mut().take(m_h) {
                *slot = 0.0;
            }

            for j in 0..m_g {
                dual_diag[m_h + j] = (s[j] / y_g[j].max(1e-16)).clamp(1e-16, 1e20);
            }

            // Factor KKT with Wächter–Biegler Algorithm IC inertia correction!
            let (delta_w_used, _delta_c_used) = factor_with_inertia_correction(
                engine,
                n,
                m,
                mu,
                last_delta_w,
                hess_pat,
                &hess_vals,
                jac_pat,
                &jac_vals,
                &primal_diag,
                &dual_diag,
            )?;

            if delta_w_used > 0.0 {
                last_delta_w = delta_w_used;
            }

            // Assemble condensed primal-dual barrier RHS.
            assemble_barrier_rhs(
                n, m_h, m_g, &x, &s, &grad, &jt_y, &h, &g, &y_g, &lower, &upper, &has_l, &has_u,
                &is_fixed, mu, &mut rhs,
            );

            // Optional Mehrotra predictor-corrector acceleration when exact Hessian
            // is available and barrier constraints exist!
            let mut used_mehrotra = false;

            if self.options.use_mehrotra && has_ineq_or_bounds && exact_hessian && p_feas < 1e-1 {
                // 1. Solve affine predictor (mu = 0) reusing the ALREADY-FACTORED KKT matrix!
                assemble_barrier_rhs(
                    n,
                    m_h,
                    m_g,
                    &x,
                    &s,
                    &grad,
                    &jt_y,
                    &h,
                    &g,
                    &y_g,
                    &lower,
                    &upper,
                    &has_l,
                    &has_u,
                    &is_fixed,
                    0.0,
                    &mut rhs_work,
                );

                if engine.solve_in_place(&mut rhs_work).is_ok() {
                    recover_primal_dual_steps(
                        n, m_h, m_g, &rhs_work, &x, &s, &y_g, &z_l, &z_u, &lower, &upper, &has_l,
                        &has_u, &is_fixed, 0.0, &mut dx, &mut dy_h, &mut dy_g, &mut ds, &mut dz_l,
                        &mut dz_u,
                    );

                    let ap_aff =
                        max_primal_step(&x, &dx, &s, &ds, &lower, &upper, &has_l, &has_u, 1.0);
                    let ad_aff =
                        max_dual_step(&y_g, &dy_g, &z_l, &dz_l, &z_u, &dz_u, &has_l, &has_u, 1.0);
                    let (mu_cur, mu_aff) = compute_complementarity_pair(
                        &x, &dx, &s, &ds, &y_g, &dy_g, &z_l, &dz_l, &z_u, &dz_u, &lower, &upper,
                        &has_l, &has_u, ap_aff, ad_aff,
                    );

                    if mu_cur > 1e-16 && mu_aff.is_finite() {
                        let sigma = (mu_aff / mu_cur).clamp(0.0, 1.0).powi(3).clamp(1e-4, 0.5);
                        let mu_meh = (sigma * mu_cur).min(mu).max(kkt_tol * 0.05);

                        // Assemble Mehrotra predictor-corrector RHS with 2nd-order cross terms.
                        assemble_barrier_rhs(
                            n,
                            m_h,
                            m_g,
                            &x,
                            &s,
                            &grad,
                            &jt_y,
                            &h,
                            &g,
                            &y_g,
                            &lower,
                            &upper,
                            &has_l,
                            &has_u,
                            &is_fixed,
                            mu_meh,
                            &mut rhs_work,
                        );

                        for i in 0..n {
                            if is_fixed[i] {
                                rhs_work[i] = 0.0;
                                continue;
                            }

                            if has_l[i] {
                                rhs_work[i] -= (dx[i] * dz_l[i]) / (x[i] - lower[i]).max(1e-16);
                            }

                            if has_u[i] {
                                rhs_work[i] -= (dx[i] * dz_u[i]) / (upper[i] - x[i]).max(1e-16);
                            }
                        }

                        for j in 0..m_g {
                            rhs_work[n + m_h + j] += (ds[j] * dy_g[j]) / y_g[j].max(1e-16);
                        }

                        if engine.solve_in_place(&mut rhs_work).is_ok() {
                            // Recover corrector steps including cross terms (zero heap allocs!).
                            dz_l_c.fill(0.0);
                            dz_u_c.fill(0.0);

                            for i in 0..n {
                                dx_c[i] = if is_fixed[i] { 0.0 } else { rhs_work[i] };

                                if has_l[i] {
                                    let xl = (x[i] - lower[i]).max(1e-16);
                                    dz_l_c[i] =
                                        (mu_meh - dx[i] * dz_l[i] - z_l[i] * dx_c[i]) / xl - z_l[i];
                                }

                                if has_u[i] {
                                    let ux = (upper[i] - x[i]).max(1e-16);
                                    dz_u_c[i] =
                                        (mu_meh + dx[i] * dz_u[i] + z_u[i] * dx_c[i]) / ux - z_u[i];
                                }
                            }

                            dy_h_c.copy_from_slice(&rhs_work[n..(n + m_h)]);

                            for j in 0..m_g {
                                dy_g_c[j] = rhs_work[n + m_h + j];
                                let yg = y_g[j].max(1e-16);
                                ds_c[j] = (mu_meh - ds[j] * dy_g[j] - s[j] * dy_g_c[j]) / yg - s[j];
                            }

                            if dx_c.iter().all(|v| v.is_finite())
                                && ds_c.iter().all(|v| v.is_finite())
                            {
                                dx.copy_from_slice(&dx_c);
                                dy_h.copy_from_slice(&dy_h_c);
                                dy_g.copy_from_slice(&dy_g_c);
                                ds.copy_from_slice(&ds_c);
                                dz_l.copy_from_slice(&dz_l_c);
                                dz_u.copy_from_slice(&dz_u_c);
                                used_mehrotra = true;
                            }
                        }
                    }
                }
            }

            // Standard monotone barrier step if Mehrotra was skipped or produced non-finite values.
            if !used_mehrotra {
                rhs_work.copy_from_slice(&rhs);
                engine.solve_in_place(&mut rhs_work)?;
                recover_primal_dual_steps(
                    n, m_h, m_g, &rhs_work, &x, &s, &y_g, &z_l, &z_u, &lower, &upper, &has_l,
                    &has_u, &is_fixed, mu, &mut dx, &mut dy_h, &mut dy_g, &mut ds, &mut dz_l,
                    &mut dz_u,
                );
            }

            // Fraction-to-the-boundary step lengths.
            let tau = self.options.tau_min.max(1.0 - mu);
            let mut alpha_p_max =
                max_primal_step(&x, &dx, &s, &ds, &lower, &upper, &has_l, &has_u, tau);
            let mut alpha_d =
                max_dual_step(&y_g, &dy_g, &z_l, &dz_l, &z_u, &dz_u, &has_l, &has_u, tau);

            // If Mehrotra step is very short, retry with pure monotone barrier step!
            if used_mehrotra && alpha_p_max < 0.1 {
                rhs_work.copy_from_slice(&rhs);
                engine.solve_in_place(&mut rhs_work)?;
                recover_primal_dual_steps(
                    n, m_h, m_g, &rhs_work, &x, &s, &y_g, &z_l, &z_u, &lower, &upper, &has_l,
                    &has_u, &is_fixed, mu, &mut dx, &mut dy_h, &mut dy_g, &mut ds, &mut dz_l,
                    &mut dz_u,
                );
                alpha_p_max =
                    max_primal_step(&x, &dx, &s, &ds, &lower, &upper, &has_l, &has_u, tau);
                alpha_d = max_dual_step(&y_g, &dy_g, &z_l, &dz_l, &z_u, &dz_u, &has_l, &has_u, tau);
            }

            let theta_cur = constraint_violation_l1(&h, &g, &s);
            let phi_cur = barrier_objective(f_val, &x, &s, &lower, &upper, &has_l, &has_u, mu);
            let d_phi = barrier_directional_deriv(
                &grad, &dx, &x, &s, &ds, &lower, &upper, &has_l, &has_u, mu,
            );

            // Filter backtracking line search (+ Second-Order Correction on curved constraints!).
            let mut alpha_p = alpha_p_max;
            let mut accepted = false;
            let mut f_new = f_val;
            let mut tried_soc = false;

            for _ls in 0..24 {
                for i in 0..n {
                    x_trial[i] = if is_fixed[i] {
                        lower[i]
                    } else {
                        x[i] + alpha_p * dx[i]
                    };
                }

                for j in 0..m_g {
                    s_trial[j] = s[j] + alpha_p * ds[j];
                }

                // Verify strict interiority before evaluating nonlinear objective/constraints.
                let interior = s_trial.iter().all(|&sv| sv > 0.0 && sv.is_finite())
                    && (0..n).all(|i| {
                        (!has_l[i] || x_trial[i] > lower[i]) && (!has_u[i] || x_trial[i] < upper[i])
                    });

                if !interior {
                    alpha_p *= 0.5;
                    continue;
                }

                let eval_ok = match eval_obj_grad(&x_trial, &mut grad_trial) {
                    Ok(fv) if fv.is_finite() => {
                        evaluations += 1;
                        grad_evaluations += 1;

                        if eval_cons(&x_trial, &mut h_trial, &mut g_trial).is_ok()
                            && h_trial.iter().all(|v| v.is_finite())
                            && g_trial.iter().all(|v| v.is_finite())
                        {
                            f_new = fv;
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                };

                if !eval_ok {
                    alpha_p *= 0.5;
                    continue;
                }

                let theta_new = constraint_violation_l1(&h_trial, &g_trial, &s_trial);
                let phi_new = barrier_objective(
                    f_new, &x_trial, &s_trial, &lower, &upper, &has_l, &has_u, mu,
                );

                // Check Wächter–Biegler filter + switching Armijo condition!
                let switching = theta_cur <= filter.theta_min
                    && d_phi < 0.0
                    && alpha_p * (-d_phi).powf(2.3) > 1e-4 * theta_cur.powf(1.1);

                let step_ok = if !filter.is_acceptable(theta_new, phi_new) {
                    false
                } else if switching {
                    phi_new <= phi_cur + 1e-4 * alpha_p * d_phi
                } else {
                    theta_new <= (1.0 - 1e-5) * theta_cur || phi_new <= phi_cur - 1e-5 * theta_cur
                };

                if step_ok {
                    if !switching {
                        filter.add(theta_cur, phi_cur);
                    }

                    accepted = true;
                    break;
                }

                // Second-Order Correction (SOC) on first rejected full step if infeasibility grew!
                if self.options.use_soc
                    && !tried_soc
                    && m > 0
                    && (alpha_p - alpha_p_max).abs() <= 1e-12
                    && theta_new > theta_cur
                {
                    tried_soc = true;
                    rhs_soc.copy_from_slice(&rhs);

                    for i in 0..m_h {
                        rhs_soc[n + i] = -(alpha_p * h[i] + h_trial[i]);
                    }

                    for j in 0..m_g {
                        let c_soc = alpha_p * (g[j] + s[j]) + (g_trial[j] + s_trial[j]);
                        rhs_soc[n + m_h + j] = -(c_soc - s[j] + mu / y_g[j].max(1e-16));
                    }

                    if engine.solve_in_place(&mut rhs_soc).is_ok() {
                        for i in 0..n {
                            dx_soc[i] = if is_fixed[i] { 0.0 } else { rhs_soc[i] };
                        }

                        for j in 0..m_g {
                            let yg = y_g[j].max(1e-16);
                            let dyg_s = rhs_soc[n + m_h + j];
                            ds_soc[j] = (mu - s[j] * dyg_s) / yg - s[j];
                        }

                        let a_soc = max_primal_step(
                            &x, &dx_soc, &s, &ds_soc, &lower, &upper, &has_l, &has_u, tau,
                        );

                        if a_soc > 0.25 {
                            for i in 0..n {
                                x_trial[i] = if is_fixed[i] {
                                    lower[i]
                                } else {
                                    x[i] + a_soc * dx_soc[i]
                                };
                            }

                            for j in 0..m_g {
                                s_trial[j] = s[j] + a_soc * ds_soc[j];
                            }

                            if let Ok(fv) = eval_obj_grad(&x_trial, &mut grad_trial)
                                && fv.is_finite()
                                && eval_cons(&x_trial, &mut h_trial, &mut g_trial).is_ok()
                            {
                                evaluations += 1;
                                grad_evaluations += 1;
                                let t_soc = constraint_violation_l1(&h_trial, &g_trial, &s_trial);
                                let p_soc = barrier_objective(
                                    fv, &x_trial, &s_trial, &lower, &upper, &has_l, &has_u, mu,
                                );

                                if filter.is_acceptable(t_soc, p_soc)
                                    && (t_soc <= (1.0 - 1e-5) * theta_cur
                                        || p_soc <= phi_cur - 1e-5 * theta_cur)
                                {
                                    f_new = fv;
                                    accepted = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                alpha_p *= 0.5;
            }

            if !accepted {
                // Fallback: clear filter once and take a small safeguarded step (or terminate if tiny).
                filter.clear();
                let step_norm = dx
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                    .max(ds.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())));

                if step_norm <= 1e-13 {
                    termination = TerminationReason::StepTolerance;
                    break;
                }

                let a_fb = (alpha_p_max * 0.25).min(0.25);

                for i in 0..n {
                    x_trial[i] = if is_fixed[i] {
                        lower[i]
                    } else {
                        x[i] + a_fb * dx[i]
                    };
                }

                for j in 0..m_g {
                    s_trial[j] = s[j] + a_fb * ds[j];
                }

                if let Ok(fv) = eval_obj_grad(&x_trial, &mut grad_trial)
                    && fv.is_finite()
                    && eval_cons(&x_trial, &mut h_trial, &mut g_trial).is_ok()
                {
                    f_new = fv;
                    evaluations += 1;
                    grad_evaluations += 1;
                } else {
                    termination = TerminationReason::Stalled;
                    break;
                }
            }

            // Save previous state for Powell-damped BFGS update if needed.
            if !exact_hessian {
                prev_x.copy_from_slice(&x);
                prev_grad.copy_from_slice(&grad);
                prev_jac_vals.copy_from_slice(&jac_vals);
                have_prev_bfgs = true;
            }

            // Commit primal, slack, and dual updates.
            x.copy_from_slice(&x_trial);
            s.copy_from_slice(&s_trial);
            f_val = f_new;
            grad.copy_from_slice(&grad_trial);
            h.copy_from_slice(&h_trial);
            g.copy_from_slice(&g_trial);

            for i in 0..m_h {
                y_h[i] += alpha_d * dy_h[i];
            }

            for j in 0..m_g {
                y_g[j] = (y_g[j] + alpha_d * dy_g[j]).max(1e-16);

                // IPOPT dual complementarity safeguard (Section 3.9).
                if mu > 0.0 {
                    let ratio = mu / s[j].max(1e-16);
                    y_g[j] = y_g[j].clamp(ratio * 1e-10, ratio * 1e10);
                }
            }

            for i in 0..n {
                if has_l[i] {
                    z_l[i] = (z_l[i] + alpha_d * dz_l[i]).max(1e-16);

                    if mu > 0.0 {
                        let ratio = mu / (x[i] - lower[i]).max(1e-16);
                        z_l[i] = z_l[i].clamp(ratio * 1e-10, ratio * 1e10);
                    }
                }

                if has_u[i] {
                    z_u[i] = (z_u[i] + alpha_d * dz_u[i]).max(1e-16);

                    if mu > 0.0 {
                        let ratio = mu / (upper[i] - x[i]).max(1e-16);
                        z_u[i] = z_u[i].clamp(ratio * 1e-10, ratio * 1e10);
                    }
                }
            }

            eval_jac(&x, &mut jac_vals)?;

            // Update Powell-damped BFGS Lagrangian Hessian when not using exact Hessian!
            if !exact_hessian && have_prev_bfgs {
                let mut s_step = vec![0.0_f64; n];
                let mut y_lag = vec![0.0_f64; n];
                let mut jt_y_old = vec![0.0_f64; n];
                let mut jt_y_new = vec![0.0_f64; n];
                compute_jt_y(jac_pat, &prev_jac_vals, m_h, &y_h, &y_g, &mut jt_y_old);
                compute_jt_y(jac_pat, &jac_vals, m_h, &y_h, &y_g, &mut jt_y_new);

                for i in 0..n {
                    s_step[i] = x[i] - prev_x[i];
                    y_lag[i] = (grad[i] + jt_y_new[i]) - (prev_grad[i] + jt_y_old[i]);
                }

                powell_bfgs_update(&mut bfgs_b, n, &s_step, &y_lag);
            }
        }

        // Compute final unscaled KKT summary.
        compute_jt_y(jac_pat, &jac_vals, m_h, &y_h, &y_g, &mut jt_y);
        let (p_feas, d_feas, comp_0, _) = compute_ipopt_residuals(
            &x, &s, &grad, &jt_y, &h, &g, &y_g, &z_l, &z_u, &lower, &upper, &has_l, &has_u,
            &is_fixed, 0.0,
        );

        Ok(ConstrainedResult {
            x,
            value: f_val,
            lambda_g: y_g,
            lambda_h: y_h,
            z_lower: z_l,
            z_upper: z_u,
            primal_feasibility: p_feas,
            dual_feasibility: d_feas,
            complementarity: comp_0,
            kkt_residual: p_feas.max(d_feas).max(comp_0),
            evaluations,
            gradient_evaluations: grad_evaluations,
            iterations,
            termination,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_with_inertia_correction(
    engine: &mut KktEngine,
    n: usize,
    m: usize,
    mu: f64,
    last_delta_w: f64,
    hess_pat: &[SparseEntry],
    hess_vals: &[f64],
    jac_pat: &[SparseEntry],
    jac_vals: &[f64],
    primal_diag: &[f64],
    dual_diag: &[f64],
) -> Result<(f64, f64)> {
    // 1. Try unregularized KKT first.
    if let Ok((n_pos, n_neg, n_zero)) = engine.stamp_and_factor(
        hess_pat,
        hess_vals,
        jac_pat,
        jac_vals,
        primal_diag,
        dual_diag,
        0.0,
        0.0,
    ) && n_pos == n
        && n_neg == m
        && n_zero == 0
    {
        return Ok((0.0, 0.0));
    }

    // 2. Apply Wächter–Biegler Algorithm IC primal/dual inertia shifts until inertia == (n, m, 0).
    let mut delta_c = 0.0_f64;
    let mut delta_w = if last_delta_w > 0.0 {
        (last_delta_w / 3.0).max(1e-8)
    } else {
        1e-4
    };

    for attempt in 0..24 {
        if let Ok((n_pos, n_neg, n_zero)) = engine.stamp_and_factor(
            hess_pat,
            hess_vals,
            jac_pat,
            jac_vals,
            primal_diag,
            dual_diag,
            delta_w,
            delta_c,
        ) {
            if n_pos == n && n_neg == m && n_zero == 0 {
                return Ok((delta_w, delta_c));
            }

            if (n_zero > 0 || n_neg < m) && delta_c == 0.0 {
                delta_c = 1e-8 * mu.max(1e-12).powf(0.25);
            }
        } else if delta_c == 0.0 {
            delta_c = 1e-8 * mu.max(1e-12).powf(0.25);
        }

        delta_w = if attempt < 4 {
            delta_w * 10.0
        } else {
            delta_w * 8.0
        };

        if delta_w > 1e14 {
            break;
        }
    }

    // Final strongly regularized fallback.
    let _ = engine.stamp_and_factor(
        hess_pat,
        hess_vals,
        jac_pat,
        jac_vals,
        primal_diag,
        dual_diag,
        1e6,
        1e-6,
    )?;

    Ok((1e6, 1e-6))
}

fn compute_jt_y(
    jac_pat: &[SparseEntry],
    jac_vals: &[f64],
    m_h: usize,
    y_h: &[f64],
    y_g: &[f64],
    out: &mut [f64],
) {
    out.fill(0.0);

    for (entry, &v) in jac_pat.iter().zip(jac_vals.iter()) {
        let y_row = if entry.row < m_h {
            y_h[entry.row]
        } else {
            y_g[entry.row - m_h]
        };
        out[entry.col] += v * y_row;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_ipopt_residuals(
    x: &[f64],
    s: &[f64],
    grad: &[f64],
    jt_y: &[f64],
    h: &[f64],
    g: &[f64],
    y_g: &[f64],
    z_l: &[f64],
    z_u: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    is_fixed: &[bool],
    mu: f64,
) -> (f64, f64, f64, f64) {
    let mut primal = 0.0_f64;

    for &hv in h {
        primal = primal.max(hv.abs());
    }

    for &gv in g {
        primal = primal.max(gv.max(0.0));
    }

    let mut primal_slack = primal;

    for j in 0..g.len() {
        primal_slack = primal_slack.max((g[j] + s[j]).abs());
    }

    let mut dual = 0.0_f64;

    for i in 0..x.len() {
        if is_fixed[i] {
            continue;
        }

        let r = grad[i] + jt_y[i] - z_l[i] + z_u[i];
        dual = dual.max(r.abs());
    }

    let mut comp_0 = 0.0_f64;
    let mut comp_mu = 0.0_f64;

    for j in 0..g.len() {
        comp_0 = comp_0.max((y_g[j] * g[j]).abs());
        comp_mu = comp_mu.max((s[j] * y_g[j] - mu).abs());
    }

    for i in 0..x.len() {
        if has_l[i] {
            let xl = x[i] - lower[i];
            comp_0 = comp_0.max((z_l[i] * xl).abs());
            comp_mu = comp_mu.max((z_l[i] * xl - mu).abs());
        }

        if has_u[i] {
            let ux = upper[i] - x[i];
            comp_0 = comp_0.max((z_u[i] * ux).abs());
            comp_mu = comp_mu.max((z_u[i] * ux - mu).abs());
        }
    }

    let e_mu = primal_slack.max(dual).max(comp_mu);
    (primal, dual, comp_0, e_mu)
}

#[allow(clippy::too_many_arguments)]
fn assemble_barrier_rhs(
    n: usize,
    m_h: usize,
    m_g: usize,
    x: &[f64],
    _s: &[f64],
    grad: &[f64],
    jt_y: &[f64],
    h: &[f64],
    g: &[f64],
    y_g: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    is_fixed: &[bool],
    mu: f64,
    rhs: &mut [f64],
) {
    for i in 0..n {
        if is_fixed[i] {
            rhs[i] = 0.0;
            continue;
        }

        let mut r = grad[i] + jt_y[i];

        if has_l[i] {
            r -= mu / (x[i] - lower[i]).max(1e-16);
        }

        if has_u[i] {
            r += mu / (upper[i] - x[i]).max(1e-16);
        }

        rhs[i] = -r;
    }

    for i in 0..m_h {
        rhs[n + i] = -h[i];
    }

    for j in 0..m_g {
        rhs[n + m_h + j] = -(g[j] + mu / y_g[j].max(1e-16));
    }
}

#[allow(clippy::too_many_arguments)]
fn recover_primal_dual_steps(
    n: usize,
    m_h: usize,
    m_g: usize,
    sol: &[f64],
    x: &[f64],
    s: &[f64],
    y_g: &[f64],
    z_l: &[f64],
    z_u: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    is_fixed: &[bool],
    mu: f64,
    dx: &mut [f64],
    dy_h: &mut [f64],
    dy_g: &mut [f64],
    ds: &mut [f64],
    dz_l: &mut [f64],
    dz_u: &mut [f64],
) {
    for i in 0..n {
        dx[i] = if is_fixed[i] { 0.0 } else { sol[i] };

        if has_l[i] {
            let xl = (x[i] - lower[i]).max(1e-16);
            dz_l[i] = (mu - z_l[i] * dx[i]) / xl - z_l[i];
        } else {
            dz_l[i] = 0.0;
        }

        if has_u[i] {
            let ux = (upper[i] - x[i]).max(1e-16);
            dz_u[i] = (mu + z_u[i] * dx[i]) / ux - z_u[i];
        } else {
            dz_u[i] = 0.0;
        }
    }

    dy_h.copy_from_slice(&sol[n..(n + m_h)]);

    for j in 0..m_g {
        dy_g[j] = sol[n + m_h + j];
        let yg = y_g[j].max(1e-16);
        ds[j] = (mu - s[j] * dy_g[j]) / yg - s[j];
    }
}

#[allow(clippy::too_many_arguments)]
fn max_primal_step(
    x: &[f64],
    dx: &[f64],
    s: &[f64],
    ds: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    tau: f64,
) -> f64 {
    let mut alpha = 1.0_f64;

    for i in 0..x.len() {
        if has_l[i] && dx[i] < 0.0 {
            let cand = -tau * (x[i] - lower[i]) / dx[i];
            alpha = alpha.min(cand);
        }

        if has_u[i] && dx[i] > 0.0 {
            let cand = tau * (upper[i] - x[i]) / dx[i];
            alpha = alpha.min(cand);
        }
    }

    for j in 0..s.len() {
        if ds[j] < 0.0 {
            let cand = -tau * s[j] / ds[j];
            alpha = alpha.min(cand);
        }
    }

    alpha.clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn max_dual_step(
    y_g: &[f64],
    dy_g: &[f64],
    z_l: &[f64],
    dz_l: &[f64],
    z_u: &[f64],
    dz_u: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    tau: f64,
) -> f64 {
    let mut alpha = 1.0_f64;

    for j in 0..y_g.len() {
        if dy_g[j] < 0.0 {
            let cand = -tau * y_g[j] / dy_g[j];
            alpha = alpha.min(cand);
        }
    }

    for i in 0..z_l.len() {
        if has_l[i] && dz_l[i] < 0.0 {
            let cand = -tau * z_l[i] / dz_l[i];
            alpha = alpha.min(cand);
        }

        if has_u[i] && dz_u[i] < 0.0 {
            let cand = -tau * z_u[i] / dz_u[i];
            alpha = alpha.min(cand);
        }
    }

    alpha.clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn compute_complementarity_pair(
    x: &[f64],
    dx: &[f64],
    s: &[f64],
    ds: &[f64],
    y_g: &[f64],
    dy_g: &[f64],
    z_l: &[f64],
    dz_l: &[f64],
    z_u: &[f64],
    dz_u: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    ap: f64,
    ad: f64,
) -> (f64, f64) {
    let mut cur = 0.0_f64;
    let mut aff = 0.0_f64;
    let mut count = 0_usize;

    for j in 0..s.len() {
        cur += s[j] * y_g[j];
        aff += (s[j] + ap * ds[j]).max(0.0) * (y_g[j] + ad * dy_g[j]).max(0.0);
        count += 1;
    }

    for i in 0..x.len() {
        if has_l[i] {
            let xl = x[i] - lower[i];
            cur += xl * z_l[i];
            aff += (xl + ap * dx[i]).max(0.0) * (z_l[i] + ad * dz_l[i]).max(0.0);
            count += 1;
        }

        if has_u[i] {
            let ux = upper[i] - x[i];
            cur += ux * z_u[i];
            aff += (ux - ap * dx[i]).max(0.0) * (z_u[i] + ad * dz_u[i]).max(0.0);
            count += 1;
        }
    }

    if count == 0 {
        (0.0, 0.0)
    } else {
        (cur / (count as f64), aff / (count as f64))
    }
}

fn constraint_violation_l1(h: &[f64], g: &[f64], s: &[f64]) -> f64 {
    let mut sum = 0.0_f64;

    for &hv in h {
        sum += hv.abs();
    }

    for j in 0..g.len() {
        sum += (g[j] + s[j]).abs();
    }

    sum
}

#[allow(clippy::too_many_arguments)]
fn barrier_objective(
    f_val: f64,
    x: &[f64],
    s: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    mu: f64,
) -> f64 {
    if mu <= 0.0 {
        return f_val;
    }

    let mut log_sum = 0.0_f64;

    for &sv in s {
        log_sum += sv.max(1e-300).ln();
    }

    for i in 0..x.len() {
        if has_l[i] {
            log_sum += (x[i] - lower[i]).max(1e-300).ln();
        }

        if has_u[i] {
            log_sum += (upper[i] - x[i]).max(1e-300).ln();
        }
    }

    f_val - mu * log_sum
}

#[allow(clippy::too_many_arguments)]
fn barrier_directional_deriv(
    grad: &[f64],
    dx: &[f64],
    x: &[f64],
    s: &[f64],
    ds: &[f64],
    lower: &[f64],
    upper: &[f64],
    has_l: &[bool],
    has_u: &[bool],
    mu: f64,
) -> f64 {
    let mut d = 0.0_f64;

    for i in 0..x.len() {
        d += grad[i] * dx[i];

        if mu > 0.0 {
            if has_l[i] {
                d -= mu * dx[i] / (x[i] - lower[i]).max(1e-16);
            }

            if has_u[i] {
                d += mu * dx[i] / (upper[i] - x[i]).max(1e-16);
            }
        }
    }

    if mu > 0.0 {
        for j in 0..s.len() {
            d -= mu * ds[j] / s[j].max(1e-16);
        }
    }

    d
}

fn eval_fd_lagrangian_hessian<P: ConstrainedProblem + ?Sized>(
    problem: &P,
    x: &[f64],
    obj_f: f64,
    lh: &[f64],
    lg: &[f64],
    hess_out: &mut [f64],
    eval_count: &mut usize,
) -> Result<()> {
    let n = problem.dim();
    let m_h = problem.num_equalities();
    let m_g = problem.num_inequalities();
    let mut work = x.to_vec();
    let mut gp = vec![0.0_f64; n];
    let mut gm = vec![0.0_f64; n];
    let mut jhp = vec![0.0_f64; m_h * n];
    let mut jhm = vec![0.0_f64; m_h * n];
    let mut jgp = vec![0.0_f64; m_g * n];
    let mut jgm = vec![0.0_f64; m_g * n];
    let mut dummy_g = 0_usize;

    for j in 0..n {
        let h_step = 1.0e-5_f64 * x[j].abs().max(1.0);
        let orig = work[j];

        work[j] = orig + h_step;
        let _ = eval_obj_grad(problem, &work, &mut gp, eval_count, &mut dummy_g)?;
        eval_eq_jac(problem, &work, &mut jhp, eval_count)?;
        eval_ineq_jac(problem, &work, &mut jgp, eval_count)?;

        work[j] = orig - h_step;
        let _ = eval_obj_grad(problem, &work, &mut gm, eval_count, &mut dummy_g)?;
        eval_eq_jac(problem, &work, &mut jhm, eval_count)?;
        eval_ineq_jac(problem, &work, &mut jgm, eval_count)?;

        work[j] = orig;
        let inv_2h = 0.5 / h_step;

        for i in 0..n {
            let mut l_p = obj_f * gp[i];
            let mut l_m = obj_f * gm[i];

            for r in 0..m_h {
                l_p += lh[r] * jhp[r * n + i];
                l_m += lh[r] * jhm[r * n + i];
            }

            for r in 0..m_g {
                l_p += lg[r] * jgp[r * n + i];
                l_m += lg[r] * jgm[r * n + i];
            }

            hess_out[i * n + j] = (l_p - l_m) * inv_2h;
        }
    }

    // Symmetrize finite-difference Hessian.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (hess_out[i * n + j] + hess_out[j * n + i]);
            hess_out[i * n + j] = avg;
            hess_out[j * n + i] = avg;
        }
    }

    Ok(())
}
