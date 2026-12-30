//! Sparse (`gemmstone-sparse` `SparseLdlt`) and dense (`PivotedLdlt`) symmetric
//! indefinite KKT factorization backends with Wächter–Biegler inertia correction
//! and zero-allocation compact L-BFGS / L-SR1 bordered augmentation.

use alloc::boxed::Box;
use alloc::vec;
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

use super::compact_qn::CompactBorderView;

/// Pre-allocated zero-allocation border Schur-complement buffers for solving
/// the bordered KKT system:
///
/// $$\begin{bmatrix} K_0 & \bar{W} \\ \bar{W}^\top & M \end{bmatrix}
///   \begin{bmatrix} z \\ u \end{bmatrix} = \begin{bmatrix} r \\ 0 \end{bmatrix}$$
///
/// where $K_0 \in \mathbb{R}^{(n+m) \times (n+m)}$ is sparse/block-structured,
/// $\bar{W} = \begin{bmatrix} W \\ 0 \end{bmatrix} \in \mathbb{R}^{(n+m) \times b}$,
/// and $M \in \mathbb{R}^{b \times b}$ ($b \le 2 m_{\text{mem}}$).
///
/// By Haynsworth's inertia additivity formula, whenever $K_0$ is nonsingular:
/// $$\mathrm{In}(K_{\text{bordered}}) = \mathrm{In}(K_0) + \mathrm{In}(M - \bar{W}^\top K_0^{-1} \bar{W}).$$
struct BorderSchurState {
    max_border: usize,
    active_border: usize,
    /// Column-major copy of $W \in \mathbb{R}^{n \times b}$ (`max_border * n`).
    w_copy: Vec<f64>,
    /// Column-major solution $Y = K_0^{-1} \bar{W} \in \mathbb{R}^{(n+m) \times b}$ (`max_border * kkt_dim`).
    y_cols: Vec<f64>,
    /// Dense $b \times b$ Schur complement $S = M - W^\top Y[0..n, :]$ (packed `b * b`).
    schur_mat: Mat<f64>,
    schur_rhs: Col<f64>,
    schur_ldlt: PivotedLdltWorkspace,
    schur_scratch: MemBuffer,
}

impl BorderSchurState {
    fn new(n: usize, kkt_dim: usize, max_border: usize) -> Self {
        let mut schur_mat = Mat::zeros(max_border, max_border);
        let mut schur_ldlt = PivotedLdltWorkspace::new();
        let mut schur_scratch = MemBuffer::new(StackReq::EMPTY);

        // Pre-warm PivotedLdltWorkspace internal buffers for all border sizes up to max_border
        // so warm bordered factorizations perform ZERO heap allocations!
        if max_border > 0 {
            for i in 0..max_border {
                schur_mat[(i, i)] = 1.0;
            }

            let _ = schur_ldlt.factor(
                schur_mat.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut schur_scratch)),
            );
        }

        Self {
            max_border,
            active_border: 0,
            w_copy: vec![0.0_f64; max_border * n],
            y_cols: vec![0.0_f64; max_border * kkt_dim],
            schur_mat,
            schur_rhs: Col::zeros(max_border),
            schur_ldlt,
            schur_scratch,
        }
    }

    fn factor_schur(
        &mut self,
        n: usize,
        kkt_dim: usize,
        b: usize,
        w_cols: &[f64],
        m_mat: &[f64],
    ) -> Result<(usize, usize, usize)> {
        if b == 0 {
            self.active_border = 0;
            return Ok((0, 0, 0));
        }

        if b > self.max_border {
            return Err(Error::InvalidParameter(
                "active compact QN border exceeds pre-allocated max_border",
            ));
        }

        self.active_border = b;
        self.w_copy[..b * n].copy_from_slice(&w_cols[..b * n]);

        // Assemble S = M - W^T Y[0..n, :] into the top-left b x b block of `schur_mat`.
        // Pad remaining (max_border - b) diagonal entries with +1.0 so we always factor
        // a fixed max_border x max_border matrix with ZERO reallocation inside PivotedLdlt!
        let mb = self.max_border;

        for r in 0..mb {
            for c in 0..mb {
                self.schur_mat[(r, c)] = 0.0;
            }
        }

        for r in b..mb {
            self.schur_mat[(r, r)] = 1.0;
        }

        for i in 0..b {
            let wi = &self.w_copy[i * n..(i + 1) * n];

            for j in 0..=i {
                let yj = &self.y_cols[j * kkt_dim..j * kkt_dim + n];
                let mut dot_wy = 0.0_f64;

                for k in 0..n {
                    dot_wy += wi[k] * yj[k];
                }

                let val = m_mat[i * b + j] - dot_wy;
                self.schur_mat[(i, j)] = val;
                self.schur_mat[(j, i)] = val;
            }
        }

        let factor = self
            .schur_ldlt
            .factor(
                self.schur_mat.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut self.schur_scratch)),
            )
            .map_err(|_| Error::LinearAlgebra("border Schur PivotedLdlt failed"))?;

        let inrt = factor.inertia();
        let pad_pos = mb - b;
        let s_pos = inrt.positive.saturating_sub(pad_pos);
        let s_neg = inrt.negative;
        let s_zero = b.saturating_sub(s_pos + s_neg);

        Ok((s_pos, s_neg, s_zero))
    }

    fn apply_schur_correction(&mut self, n: usize, kkt_dim: usize, z: &mut [f64]) -> Result<()> {
        let b = self.active_border;

        if b == 0 {
            return Ok(());
        }

        let Some(factor) = self.schur_ldlt.current() else {
            return Err(Error::LinearAlgebra("border Schur factor not initialized"));
        };

        // rhs_u[i] = -(W^T z_0)[i] for i < b, 0 for padded slots b..max_border.
        for i in 0..b {
            let wi = &self.w_copy[i * n..(i + 1) * n];
            let mut acc = 0.0_f64;

            for k in 0..n {
                acc += wi[k] * z[k];
            }

            self.schur_rhs[i] = -acc;
        }

        for i in b..self.max_border {
            self.schur_rhs[i] = 0.0;
        }

        factor
            .solve_in_place(self.schur_rhs.view_mut().into_matrix())
            .map_err(|_| Error::LinearAlgebra("border Schur solve failed"))?;

        // z <- z_0 - Y * u.
        for j in 0..b {
            let uj = self.schur_rhs[j];
            let yj = &self.y_cols[j * kkt_dim..(j + 1) * kkt_dim];

            for k in 0..kkt_dim {
                z[k] -= yj[k] * uj;
            }
        }

        Ok(())
    }
}

/// Pre-analyzed zero-allocation sparse symmetric KKT factorization workspace
/// backed by `gemmstone-sparse`'s [`SparseLdltWorkspace`], with optional
/// $2m$ bordered compact L-BFGS / L-SR1 augmentation in strictly $O(n \cdot m)$
/// memory.
///
/// Construct once for a fixed [`minimancer_core::SparseConstrainedProblem`]
/// sparsity pattern via [`Self::analyze`] or [`Self::analyze_bordered`], then
/// call [`Self::factor_and_solve`] (or [`Self::factor_and_solve_bordered`])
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
    border: BorderSchurState,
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
        Self::analyze_bordered(n, m_h, m_g, 0, hess_lower_pattern, jac_pattern)
    }

    /// Analyze the combined lower-triangular KKT sparsity structure once and
    /// pre-allocate all buffers for up to `max_border` compact L-BFGS / L-SR1
    /// bordered rows/columns (`2 * memory` for L-BFGS, `memory` for L-SR1),
    /// preserving $O(\text{nnz}(L) + \text{max\_border} \cdot (n + m))$ memory
    /// and **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds sparsity indices or symbolic analysis failures.
    pub fn analyze_bordered(
        n: usize,
        m_h: usize,
        m_g: usize,
        max_border: usize,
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

        let mut ldlt = SparseLdltWorkspace::<f64, usize>::analyze_with_options(
            kkt_mat.pattern(),
            CholeskyOptions::default(),
        )
        .map_err(|_| Error::LinearAlgebra("SparseLdlt symbolic analysis failed"))?;
        let mut scratch = MemBuffer::new(ldlt.factor_scratch_req(Executor::Seq));

        // Seed a representative saddle-point KKT matrix once during setup so all
        // numeric and Bunch-Kaufman scratch buffers are pre-allocated prior to warm loops.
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

        let _ = ldlt.factor(kkt_mat.as_view(), &mut scratch);

        let border = BorderSchurState::new(n, kkt_dim, max_border);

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
            border,
            last_inertia: (0, 0, 0),
        })
    }

    /// Total primal-dual KKT matrix order $n + m_h + m_g$.
    #[inline]
    #[must_use]
    pub const fn kkt_dim(&self) -> usize {
        self.kkt_dim
    }

    /// Maximum supported compact quasi-Newton border rows/columns.
    #[inline]
    #[must_use]
    pub const fn max_border(&self) -> usize {
        self.border.max_border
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
    pub fn stamp_and_factor(
        &mut self,
        hess_vals: &[f64],
        jac_vals: &[f64],
        primal_diag: &[f64],
        dual_diag: &[f64],
        delta_w: f64,
        delta_c: f64,
    ) -> Result<(usize, usize, usize)> {
        self.border.active_border = 0;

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

    /// Stamp and factor the compact L-BFGS / L-SR1 bordered sparse KKT matrix
    /// $\begin{bmatrix} K_0 & \bar{W} \\ \bar{W}^\top & M \end{bmatrix}$ with
    /// **zero heap allocations**, returning exact total Haynsworth inertia
    /// `(n_pos, n_neg, n_zero)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] or [`Error::InvalidParameter`] on
    /// dimension mismatch or factorization failure.
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_and_factor_bordered(
        &mut self,
        jac_vals: &[f64],
        primal_diag: &[f64],
        dual_diag: &[f64],
        sigma: f64,
        border_dim: usize,
        w_cols: &[f64],
        m_mat: &[f64],
        delta_w: f64,
        delta_c: f64,
    ) -> Result<(usize, usize, usize)> {
        if jac_vals.len() != self.jac_slots.len()
            || primal_diag.len() != self.n
            || dual_diag.len() != self.m_h + self.m_g
            || border_dim > self.border.max_border
        {
            return Err(Error::InvalidParameter(
                "bordered KKT stamp slice length mismatch",
            ));
        }

        // 1. Stamp and factor purely sparse base KKT K_0 (diagonal Hessian sigma + primal_diag + delta_w).
        self.kkt_mat.fill_zero();
        let vals = self.kkt_mat.values_mut();

        for (&slot, &v) in self.jac_slots.iter().zip(jac_vals.iter()) {
            vals[slot] += v;
        }

        for i in 0..self.n {
            vals[self.diag_slots[i]] += sigma + primal_diag[i] + delta_w;
        }

        for i in 0..(self.m_h + self.m_g) {
            vals[self.diag_slots[self.n + i]] -= dual_diag[i] + delta_c;
        }

        let (p0, q0, z0) = {
            let factor = self
                .ldlt
                .factor(self.kkt_mat.as_view(), &mut self.scratch)
                .map_err(|_| Error::LinearAlgebra("SparseLdlt base KKT factorization failed"))?;
            factor.inertia()
        };

        if border_dim == 0 {
            self.border.active_border = 0;
            self.last_inertia = (p0, q0, z0);
            return Ok((p0, q0, z0));
        }

        if z0 > 0 {
            self.border.active_border = 0;
            self.last_inertia = (p0, q0, z0 + border_dim);
            return Ok(self.last_inertia);
        }

        // 2. Solve K_0 * Y_j = [W_j; 0] for each border column j = 0..border_dim (zero alloc!).
        let Some(factor) = self.ldlt.current() else {
            return Err(Error::LinearAlgebra("SparseLdlt factor not initialized"));
        };

        for j in 0..border_dim {
            let y_col = &mut self.border.y_cols[j * self.kkt_dim..(j + 1) * self.kkt_dim];
            y_col[..self.n].copy_from_slice(&w_cols[j * self.n..(j + 1) * self.n]);
            y_col[self.n..].fill(0.0);

            factor
                .solve_vec_in_place(
                    VectorViewMut::from_slice(y_col),
                    Executor::Seq,
                    &mut self.scratch,
                )
                .map_err(|_| Error::LinearAlgebra("SparseLdlt border column solve failed"))?;
        }

        // 3. Factor tiny b x b Schur complement S = M - W^T Y[0..n, :] and sum inertias.
        let (ps, qs, zs) =
            self.border
                .factor_schur(self.n, self.kkt_dim, border_dim, w_cols, m_mat)?;
        let total = (p0 + ps, q0 + qs, z0 + zs);
        self.last_inertia = total;

        Ok(total)
    }

    /// Solve `K * sol = rhs` in place using the already-factored `SparseLdlt`
    /// (automatically applying the bordered Schur correction when active!)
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
            .map_err(|_| Error::LinearAlgebra("SparseLdlt triangular solve failed"))?;

        self.border
            .apply_schur_correction(self.n, self.kkt_dim, rhs)?;

        Ok(())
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

    /// Convenience zero-allocation combined bordered stamp, factor, and in-place solve.
    ///
    /// # Errors
    ///
    /// Propagates stamping, factorization, or triangular solve errors.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_bordered(
        &mut self,
        jac_vals: &[f64],
        primal_diag: &[f64],
        dual_diag: &[f64],
        sigma: f64,
        border_dim: usize,
        w_cols: &[f64],
        m_mat: &[f64],
        delta_w: f64,
        delta_c: f64,
        rhs: &mut [f64],
    ) -> Result<(usize, usize, usize)> {
        let inertia = self.stamp_and_factor_bordered(
            jac_vals,
            primal_diag,
            dual_diag,
            sigma,
            border_dim,
            w_cols,
            m_mat,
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

/// Borrowed sparse KKT matrix blocks and diagonal barrier shifts.
#[derive(Clone, Copy)]
pub(super) struct KktSystemData<'a> {
    pub(super) hess_pat: &'a [SparseEntry],
    pub(super) hess_vals: &'a [f64],
    pub(super) jac_pat: &'a [SparseEntry],
    pub(super) jac_vals: &'a [f64],
    pub(super) primal_diag: &'a [f64],
    pub(super) dual_diag: &'a [f64],
    pub(super) border: Option<CompactBorderView<'a>>,
}

/// Dense Bunch–Kaufman KKT backend (pure `#![no_std] + alloc`, used for small
/// problems and `wasm32` / non-`sparse` builds) with identical bordered compact
/// QN Schur-complement support and zero warm-loop heap allocations.
pub(super) struct DenseKktBackend {
    n: usize,
    m_h: usize,
    m_g: usize,
    kkt_dim: usize,
    kkt: Mat<f64>,
    rhs_col: Col<f64>,
    ldlt: PivotedLdltWorkspace,
    scratch: MemBuffer,
    border: BorderSchurState,
    last_inertia: (usize, usize, usize),
}

impl DenseKktBackend {
    pub(super) fn new(n: usize, m_h: usize, m_g: usize, max_border: usize) -> Self {
        let kkt_dim = n + m_h + m_g;
        let mut kkt = Mat::zeros(kkt_dim, kkt_dim);
        let mut ldlt = PivotedLdltWorkspace::new();
        let mut scratch = MemBuffer::new(StackReq::EMPTY);

        // Pre-warm PivotedLdltWorkspace buffers once during setup for 0 warm allocations.
        for i in 0..kkt_dim {
            kkt[(i, i)] = if i < n { 1.0 } else { -1.0 };
        }

        let _ = ldlt.factor(
            kkt.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut scratch)),
        );

        let border = BorderSchurState::new(n, kkt_dim, max_border);

        Self {
            n,
            m_h,
            m_g,
            kkt_dim,
            kkt,
            rhs_col: Col::zeros(kkt_dim),
            ldlt,
            scratch,
            border,
            last_inertia: (0, 0, 0),
        }
    }

    fn stamp_and_factor_sparse(
        &mut self,
        sys: KktSystemData<'_>,
        delta_w: f64,
        delta_c: f64,
    ) -> Result<(usize, usize, usize)> {
        let KktSystemData {
            hess_pat: hess_pattern,
            hess_vals,
            jac_pat: jac_pattern,
            jac_vals,
            primal_diag,
            dual_diag,
            border,
        } = sys;
        let d = self.kkt_dim;

        for r in 0..d {
            for c in 0..d {
                self.kkt[(r, c)] = 0.0;
            }
        }

        if let Some(bv) = border {
            for i in 0..self.n {
                self.kkt[(i, i)] += bv.sigma;
            }
        } else {
            for (e, &v) in hess_pattern.iter().zip(hess_vals.iter()) {
                self.kkt[(e.row, e.col)] += v;

                if e.row != e.col {
                    self.kkt[(e.col, e.row)] += v;
                }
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

        let (p0, q0, z0) = {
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
            (inrt.positive, inrt.negative, zero_cnt)
        };

        let Some(bv) = border else {
            self.border.active_border = 0;
            self.last_inertia = (p0, q0, z0);
            return Ok((p0, q0, z0));
        };

        if bv.border_dim == 0 {
            self.border.active_border = 0;
            self.last_inertia = (p0, q0, z0);
            return Ok((p0, q0, z0));
        }

        if z0 > 0 {
            self.border.active_border = 0;
            self.last_inertia = (p0, q0, z0 + bv.border_dim);
            return Ok(self.last_inertia);
        }

        let Some(factor) = self.ldlt.current() else {
            return Err(Error::LinearAlgebra("dense PivotedLdlt not initialized"));
        };

        for j in 0..bv.border_dim {
            for k in 0..self.n {
                self.rhs_col[k] = bv.w_cols[j * self.n + k];
            }

            for k in self.n..d {
                self.rhs_col[k] = 0.0;
            }

            factor
                .solve_in_place(self.rhs_col.view_mut().into_matrix())
                .map_err(|_| Error::LinearAlgebra("dense border column solve failed"))?;

            let y_col = &mut self.border.y_cols[j * d..(j + 1) * d];

            for k in 0..d {
                y_col[k] = self.rhs_col[k];
            }
        }

        let (ps, qs, zs) =
            self.border
                .factor_schur(self.n, d, bv.border_dim, bv.w_cols, bv.m_mat)?;
        let total = (p0 + ps, q0 + qs, z0 + zs);
        self.last_inertia = total;

        Ok(total)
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

        self.border
            .apply_schur_correction(self.n, self.kkt_dim, rhs)?;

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
        max_border: usize,
        hess_pattern: &[SparseEntry],
        jac_pattern: &[SparseEntry],
    ) -> Result<Self> {
        #[cfg(feature = "sparse")]
        {
            if n + m_h + m_g > 32 {
                return Ok(Self::Sparse(Box::new(
                    SparseKktWorkspace::analyze_bordered(
                        n,
                        m_h,
                        m_g,
                        max_border,
                        hess_pattern,
                        jac_pattern,
                    )?,
                )));
            }
        }

        let _ = (hess_pattern, jac_pattern);
        Ok(Self::Dense(Box::new(DenseKktBackend::new(
            n, m_h, m_g, max_border,
        ))))
    }

    pub(super) fn stamp_and_factor(
        &mut self,
        sys: KktSystemData<'_>,
        delta_w: f64,
        delta_c: f64,
    ) -> Result<(usize, usize, usize)> {
        match self {
            Self::Dense(d) => d.stamp_and_factor_sparse(sys, delta_w, delta_c),
            #[cfg(feature = "sparse")]
            Self::Sparse(s) => {
                if let Some(bv) = sys.border {
                    s.stamp_and_factor_bordered(
                        sys.jac_vals,
                        sys.primal_diag,
                        sys.dual_diag,
                        bv.sigma,
                        bv.border_dim,
                        bv.w_cols,
                        bv.m_mat,
                        delta_w,
                        delta_c,
                    )
                } else {
                    s.stamp_and_factor(
                        sys.hess_vals,
                        sys.jac_vals,
                        sys.primal_diag,
                        sys.dual_diag,
                        delta_w,
                        delta_c,
                    )
                }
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

/// Factor the KKT system with Wächter–Biegler Algorithm IC primal/dual inertia
/// correction targeting exact Haynsworth inertia `(target_pos, target_neg, 0)`.
pub(super) fn factor_with_inertia_correction(
    engine: &mut KktEngine,
    dims: (usize, usize),
    mu: f64,
    last_delta_w: f64,
    sys: KktSystemData<'_>,
) -> Result<(f64, f64)> {
    let (n, m) = dims;
    let (m_pos, m_neg) = match sys.border {
        Some(bv) if bv.border_dim > 0 => (bv.m_pos, bv.m_neg),
        _ => (0, 0),
    };
    let target_pos = n + m_pos;
    let target_neg = m + m_neg;

    // 1. Try unregularized KKT first.
    if let Ok((n_pos, n_neg, n_zero)) = engine.stamp_and_factor(sys, 0.0, 0.0)
        && n_pos == target_pos
        && n_neg == target_neg
        && n_zero == 0
    {
        return Ok((0.0, 0.0));
    }

    // 2. Apply Wächter–Biegler Algorithm IC primal/dual inertia shifts until exact target inertia.
    let mut delta_c = 0.0_f64;
    let mut delta_w = if last_delta_w > 0.0 {
        (last_delta_w / 3.0).max(1e-8)
    } else {
        1e-4
    };

    for attempt in 0..24 {
        if let Ok((n_pos, n_neg, n_zero)) = engine.stamp_and_factor(sys, delta_w, delta_c) {
            if n_pos == target_pos && n_neg == target_neg && n_zero == 0 {
                return Ok((delta_w, delta_c));
            }

            if (n_zero > 0 || n_neg < target_neg) && delta_c == 0.0 {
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
    let _ = engine.stamp_and_factor(sys, 1e6, 1e-6)?;

    Ok((1e6, 1e-6))
}
