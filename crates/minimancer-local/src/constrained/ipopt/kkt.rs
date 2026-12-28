//! Sparse (`gemmstone-sparse` `SparseLdlt`) and dense (`PivotedLdlt`) symmetric
//! indefinite KKT factorization backends with Wächter–Biegler inertia correction.

use alloc::boxed::Box;
#[cfg(feature = "sparse")]
use alloc::vec;
#[cfg(feature = "sparse")]
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemBuffer, MemStack, Side, StackReq};
use gemmstone_dense::PivotedLdltWorkspace;
use gemmstone_matrix::{Col, Mat};
use minimancer_core::{Error, Result, SparseEntry};

#[cfg(feature = "sparse")]
use gemmstone_core::VectorViewMut;
#[cfg(feature = "sparse")]
use gemmstone_sparse::{
    CholeskyOptions, CompressedMat, CompressedPattern, Major, SparseLdltWorkspace,
};

/// Pre-analyzed zero-allocation sparse symmetric KKT factorization workspace
/// backed by `gemmstone-sparse`'s [`SparseLdltWorkspace`].
///
/// Construct once for a fixed [`minimancer_core::SparseConstrainedProblem`]
/// sparsity pattern via [`Self::analyze`], then call [`Self::factor_and_solve`]
/// across warm IPOPT iterations with **zero heap allocations**.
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

        // Seed a representative saddle-point KKT matrix (`H` diagonally dominant with every
        // structural Hessian off-diagonal active, equality dual diag = `0`, inequality dual
        // diag = `-1`) to warm-allocate numeric factor buffers (including `SparseLdlt`'s
        // Bunch-Kaufman fill structure when equality constraints are present) once during
        // setup so every warm `stamp_and_factor` performs ZERO heap allocations!
        {
            let vals = kkt_mat.values_mut();
            let off_scale = 1e-3 / (n.max(1) as f64);

            for (idx, &slot) in hess_slots.iter().enumerate() {
                vals[slot] += off_scale * (1.0 + 0.01 * ((idx % 11) as f64));
            }

            for &slot in &diag_slots[..n] {
                vals[slot] = 1.0;
            }

            for &slot in &diag_slots[n..(n + m_h)] {
                vals[slot] = 0.0;
            }

            for &slot in &diag_slots[(n + m_h)..kkt_dim] {
                vals[slot] = -1.0;
            }

            for (idx, &slot) in jac_slots.iter().enumerate() {
                vals[slot] = 1.0 + 0.01 * ((idx % 13) as f64);
            }
        }

        if ldlt.factor(kkt_mat.as_view(), &mut scratch).is_err() {
            let vals = kkt_mat.values_mut();
            for &slot in &diag_slots[n..(n + m_h)] {
                vals[slot] = -1.0;
            }
            let _ = ldlt.factor(kkt_mat.as_view(), &mut scratch);
        }

        // Run one fixed-pattern refactor pass during setup so internal BK scratch vectors
        // (`touched0`/`touched1`/`contrib_blocks`) are pre-sized before entering the warm loop.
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
pub(super) struct DenseKktBackend {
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
    pub(super) fn new(n: usize, m_h: usize, m_g: usize) -> Self {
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

pub(super) enum KktEngine {
    Dense(Box<DenseKktBackend>),
    #[cfg(feature = "sparse")]
    Sparse(Box<SparseKktWorkspace>),
}

impl KktEngine {
    pub(super) fn new(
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
    pub(super) fn stamp_and_factor(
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

    pub(super) fn solve_in_place(&mut self, rhs: &mut [f64]) -> Result<()> {
        match self {
            Self::Dense(d) => d.solve_in_place(rhs),
            #[cfg(feature = "sparse")]
            Self::Sparse(s) => s.solve_in_place(rhs),
        }
    }
}

/// Filter entry `(theta, phi_mu)` for Wächter–Biegler filter line search.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_with_inertia_correction(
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
