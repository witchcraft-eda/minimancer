//! Zero-allocation sparse symmetric quasi-definite KKT factorization backends.
//!
//! - Under `feature = "sparse"` (default), wraps `gemmstone-sparse`'s
//!   [`gemmstone_sparse::SparseLdltWorkspace`] with AMD fill-reducing ordering
//!   and BLAS-3 supernodal/simplicial refactorization.
//! - Under `#![no_std] + alloc` (`not(feature = "sparse")`), provides a pure-Rust
//!   zero-allocation left-looking sparse quasi-definite `LDLᵀ` (`QDLDL`) solver
//!   in $O(\text{nnz}(L))$ memory.
//!
//! Both backends expose an identical slot-stamped lower-triangular interface,
//! optional symmetric diagonal equilibration $S_K K S_K$ (bounding every entry
//! to $O(1)$ while keeping quasi-definite pivots strictly bounded away from
//! zero), and **zero warm-loop heap allocations**.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

#[cfg(feature = "sparse")]
use gemmstone_core::{Executor, MemBuffer, VectorViewMut};
#[cfg(feature = "sparse")]
use gemmstone_sparse::{
    CholeskyOptions, CompressedMat, CompressedPattern, Major, SparseLdltWorkspace,
};

/// Lower-triangular CSC sparsity pattern + pattern-locked numeric sparse `LDLᵀ`
/// solver for quasi-definite KKT matrices of order `dim`.
pub(crate) struct QuasiDefiniteKktSolver {
    dim: usize,
    diag_slots: Vec<usize>,
    /// Row index per slot (used for optional symmetric diagonal equilibration `S_K K S_K`).
    slot_row: Vec<usize>,
    /// Column index per slot (`slot_row[k] >= slot_col[k]`).
    slot_col: Vec<usize>,
    /// Optional symmetric diagonal equilibration vector `s_k <= 1.0`.
    sym_scale: Vec<f64>,
    use_sym_scale: bool,
    /// Unscaled stamped lower-triangular KKT values when `use_sym_scale` is enabled.
    raw_values: Vec<f64>,
    #[cfg(feature = "sparse")]
    kkt_mat: CompressedMat<f64, usize>,
    #[cfg(feature = "sparse")]
    ldlt: SparseLdltWorkspace<f64, usize>,
    #[cfg(feature = "sparse")]
    scratch: MemBuffer,
    #[cfg(not(feature = "sparse"))]
    qdldl: QdldlWorkspace,
}

impl QuasiDefiniteKktSolver {
    /// Analyze a lower-triangular symmetric KKT sparsity pattern once.
    ///
    /// `col_rows[c]` contains sorted, unique row indices `r >= c` (including the
    /// diagonal `c`) for each column `c in 0..dim`.
    /// `pos_diag_mask[k]` is `true` for primal/positive-diagonal variables and
    /// `false` for dual/negative-diagonal variables (used only to construct a
    /// strictly quasi-definite warm-up seed so all internal buffers are allocated
    /// up front).
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] if pattern construction or symbolic analysis fails.
    pub(crate) fn analyze(
        dim: usize,
        col_rows: &[Vec<usize>],
        pos_diag_mask: &[bool],
    ) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter("KKT dimension must be >= 1"));
        }

        let mut ptrs = Vec::with_capacity(dim + 1);
        ptrs.push(0_usize);
        let mut total_nnz = 0_usize;

        for rows in col_rows {
            total_nnz += rows.len();
            ptrs.push(total_nnz);
        }

        let mut indices = Vec::with_capacity(total_nnz);
        let mut slot_row = Vec::with_capacity(total_nnz);
        let mut slot_col = Vec::with_capacity(total_nnz);
        let mut diag_slots = Vec::with_capacity(dim);

        for (c, rows) in col_rows.iter().enumerate() {
            let mut found_diag = None;

            for &r in rows {
                let slot = indices.len();

                if r == c {
                    found_diag = Some(slot);
                }

                indices.push(r);
                slot_row.push(r);
                slot_col.push(c);
            }

            let dslot = found_diag.ok_or(Error::LinearAlgebra("missing KKT diagonal slot"))?;
            diag_slots.push(dslot);
        }

        #[cfg(feature = "sparse")]
        {
            let pattern = CompressedPattern::new(Major::Col, dim, dim, ptrs, indices)
                .map_err(|_| Error::LinearAlgebra("failed to construct sparse KKT pattern"))?;
            let mut kkt_mat = CompressedMat::zeros_with_pattern(pattern);
            let mut ldlt = SparseLdltWorkspace::<f64, usize>::analyze_with_options(
                kkt_mat.pattern(),
                CholeskyOptions::default(),
            )
            .map_err(|_| Error::LinearAlgebra("SparseLdlt symbolic analysis failed"))?;
            let mut scratch = MemBuffer::new(ldlt.factor_scratch_req(Executor::Seq));

            // Pre-warm numeric factor buffers once on a strictly quasi-definite seed
            // so all subsequent factor/solve calls perform ZERO heap allocations.
            {
                let vals = kkt_mat.values_mut();

                for i in 0..dim {
                    vals[diag_slots[i]] = if pos_diag_mask[i] { 1.0 } else { -1.0 };
                }
            }

            let _ = ldlt.factor(kkt_mat.as_view(), &mut scratch);

            Ok(Self {
                dim,
                diag_slots,
                slot_row,
                slot_col,
                sym_scale: vec![1.0_f64; dim],
                use_sym_scale: false,
                raw_values: vec![0.0_f64; total_nnz],
                kkt_mat,
                ldlt,
                scratch,
            })
        }

        #[cfg(not(feature = "sparse"))]
        {
            let mut qdldl = QdldlWorkspace::analyze_from_lower(dim, &ptrs, &indices)?;

            // Warm-up numeric pass on strictly quasi-definite seed.
            let mut seed = vec![0.0_f64; total_nnz];

            for i in 0..dim {
                seed[diag_slots[i]] = if pos_diag_mask[i] { 1.0 } else { -1.0 };
            }

            let _ = qdldl.factor_lower(&seed);

            Ok(Self {
                dim,
                diag_slots,
                slot_row,
                slot_col,
                sym_scale: vec![1.0_f64; dim],
                use_sym_scale: false,
                raw_values: vec![0.0_f64; total_nnz],
                qdldl,
            })
        }
    }

    /// Look up the flat slot offset for lower-triangular entry `(row, col)` with `row >= col`.
    #[inline]
    pub(crate) fn find_slot(&self, row: usize, col: usize) -> Option<usize> {
        let (r, c) = if row >= col { (row, col) } else { (col, row) };

        #[cfg(feature = "sparse")]
        {
            self.kkt_mat.pattern().find_offset(c, r)
        }

        #[cfg(not(feature = "sparse"))]
        {
            self.qdldl.find_lower_slot(r, c)
        }
    }

    /// Diagonal slot indices (`len == dim`).
    #[inline]
    pub(crate) fn diag_slots(&self) -> &[usize] {
        &self.diag_slots
    }

    /// Zero all stamped lower-triangular values with zero allocations.
    #[inline]
    pub(crate) fn clear_values(&mut self) {
        self.raw_values.fill(0.0);
    }

    /// Mutable access to raw lower-triangular values prior to [`Self::factor`].
    #[inline]
    pub(crate) fn values_mut(&mut self) -> &mut [f64] {
        &mut self.raw_values
    }

    /// Factor the stamped lower-triangular KKT matrix in place with **zero heap allocations**.
    ///
    /// When `equilibrate_diags` is `true`, applies symmetric diagonal equilibration
    /// $\tilde{K} = S_K K S_K$ with $s_k = 1 / \sqrt{\max(|K_{kk}|, 1)}$ so all
    /// entries stay $O(1)$ and quasi-definite 1x1 pivots stay bounded away from zero
    /// without triggering dynamic pivoting allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] if numeric factorization fails.
    pub(crate) fn factor(&mut self, equilibrate_diags: bool) -> Result<()> {
        self.use_sym_scale = equilibrate_diags;

        if equilibrate_diags {
            for i in 0..self.dim {
                let d_abs = self.raw_values[self.diag_slots[i]].abs();
                self.sym_scale[i] = if d_abs > 1e-14 && d_abs.is_finite() {
                    (1.0 / d_abs.sqrt()).clamp(1e-7, 1e3)
                } else {
                    1.0
                };
            }
        }

        #[cfg(feature = "sparse")]
        {
            let dst = self.kkt_mat.values_mut();

            if equilibrate_diags {
                for k in 0..self.raw_values.len() {
                    let r = self.slot_row[k];
                    let c = self.slot_col[k];
                    dst[k] = self.raw_values[k] * self.sym_scale[r] * self.sym_scale[c];
                }
            } else {
                dst.copy_from_slice(&self.raw_values);
            }

            self.ldlt
                .factor(self.kkt_mat.as_view(), &mut self.scratch)
                .map_err(|_| Error::LinearAlgebra("SparseLdlt KKT factorization failed"))?;
            Ok(())
        }

        #[cfg(not(feature = "sparse"))]
        {
            if equilibrate_diags {
                self.qdldl.factor_lower_scaled(
                    &self.raw_values,
                    &self.slot_row,
                    &self.slot_col,
                    &self.sym_scale,
                )
            } else {
                self.qdldl.factor_lower(&self.raw_values)
            }
        }
    }

    /// Solve `K * x = rhs` in place using the cached factorization with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] or [`Error::DimensionMismatch`] on failure.
    pub(crate) fn solve_in_place(&mut self, rhs: &mut [f64]) -> Result<()> {
        if rhs.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: rhs.len(),
            });
        }

        if self.use_sym_scale {
            for (slot, &s) in rhs.iter_mut().zip(self.sym_scale.iter()) {
                *slot *= s;
            }
        }

        #[cfg(feature = "sparse")]
        {
            let Some(factor) = self.ldlt.current() else {
                return Err(Error::LinearAlgebra("SparseLdlt factor not initialized"));
            };

            factor
                .solve_vec_in_place(
                    VectorViewMut::from_slice(rhs),
                    Executor::Seq,
                    &mut self.scratch,
                )
                .map_err(|_| Error::LinearAlgebra("SparseLdlt KKT solve failed"))?;
        }

        #[cfg(not(feature = "sparse"))]
        {
            self.qdldl.solve_in_place(rhs)?;
        }

        if self.use_sym_scale {
            for (slot, &s) in rhs.iter_mut().zip(self.sym_scale.iter()) {
                *slot *= s;
            }
        }

        Ok(())
    }
}

/// Pure `#![no_std] + alloc` left-looking sparse quasi-definite `LDLᵀ` solver
/// (Davis's QDLDL algorithm) used when the `std`-backed `gemmstone-sparse`
/// feature is disabled.
///
/// Performs symbolic elimination tree and column-count analysis once during
/// setup and executes numeric refactorization and triangular solves with
/// **zero heap allocations**.
#[cfg(not(feature = "sparse"))]
struct QdldlWorkspace {
    n: usize,
    /// Lower-triangular CSC pointers/indices for `find_lower_slot` (in original ordering).
    lower_p: Vec<usize>,
    lower_i: Vec<usize>,
    /// Symmetric RCM fill-reducing permutation `perm[new] = old` and `inv_perm[old] = new`.
    perm: Vec<usize>,
    /// Upper-triangular CSC (strictly upper + diagonal) of permuted `P K P^T`.
    upper_p: Vec<usize>,
    upper_i: Vec<usize>,
    /// Map from each permuted upper-CSC slot to its source original lower-CSC slot.
    upper_from_lower: Vec<usize>,
    /// Elimination tree (`NONE = usize::MAX`).
    etree: Vec<usize>,
    /// Factor `L` in CSC (strictly lower unit-diagonal stored implicitly).
    l_p: Vec<usize>,
    l_i: Vec<usize>,
    l_x: Vec<f64>,
    d: Vec<f64>,
    d_inv: Vec<f64>,
    /// Pre-allocated numeric & solve scratch arrays (zero warm allocs).
    y_work: Vec<f64>,
    p_work: Vec<f64>,
    y_idx: Vec<usize>,
    elim_buf: Vec<usize>,
    l_next: Vec<usize>,
    b_work: Vec<bool>,
    upper_vals: Vec<f64>,
}

#[cfg(not(feature = "sparse"))]
impl QdldlWorkspace {
    const NONE: usize = usize::MAX;

    fn analyze_from_lower(n: usize, lower_p: &[usize], lower_i: &[usize]) -> Result<Self> {
        let nnz = lower_i.len();

        // Compute symmetric Reverse Cuthill-McKee (RCM) fill-reducing ordering in O(nnz).
        let perm = compute_rcm_ordering(n, lower_p, lower_i);
        let mut inv_perm = vec![0_usize; n];

        for (new_idx, &old_idx) in perm.iter().enumerate() {
            inv_perm[old_idx] = new_idx;
        }

        // Build permuted upper-triangular CSC of P K P^T with sorted rows per column.
        let mut col_entries: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];

        for (c, &pc) in inv_perm.iter().enumerate() {
            for (k, &r) in lower_i
                .iter()
                .enumerate()
                .take(lower_p[c + 1])
                .skip(lower_p[c])
            {
                let pr = inv_perm[r];
                let (ur, uc) = if pr <= pc { (pr, pc) } else { (pc, pr) };
                col_entries[uc].push((ur, k));
            }
        }

        let mut upper_p = Vec::with_capacity(n + 1);
        let mut upper_i = Vec::with_capacity(nnz);
        let mut upper_from_lower = Vec::with_capacity(nnz);
        upper_p.push(0);

        for entries in &mut col_entries {
            entries.sort_unstable_by_key(|&(row, _)| row);

            for &(row, src) in entries.iter() {
                upper_i.push(row);
                upper_from_lower.push(src);
            }

            upper_p.push(upper_i.len());
        }

        // Compute elimination tree and column nonzero counts of L (QDLDL_etree).
        let mut etree = vec![Self::NONE; n];
        let mut l_nz = vec![0_usize; n];
        let mut work = vec![0_usize; n];

        for i in 0..n {
            work[i] = i;

            for &row in &upper_i[upper_p[i]..upper_p[i + 1]] {
                if row >= i {
                    continue;
                }

                let mut j = row;

                while work[j] != i {
                    if etree[j] == Self::NONE {
                        etree[j] = i;
                    }

                    l_nz[j] += 1;
                    work[j] = i;
                    j = etree[j];
                }
            }
        }

        let mut l_p = vec![0_usize; n + 1];

        for i in 0..n {
            l_p[i + 1] = l_p[i] + l_nz[i];
        }

        let l_total = l_p[n];

        Ok(Self {
            n,
            lower_p: lower_p.to_vec(),
            lower_i: lower_i.to_vec(),
            perm,
            upper_p,
            upper_i,
            upper_from_lower,
            etree,
            l_p,
            l_i: vec![0_usize; l_total],
            l_x: vec![0.0_f64; l_total],
            d: vec![1.0_f64; n],
            d_inv: vec![1.0_f64; n],
            y_work: vec![0.0_f64; n],
            p_work: vec![0.0_f64; n],
            y_idx: vec![0_usize; n],
            elim_buf: vec![0_usize; n],
            l_next: vec![0_usize; n],
            b_work: vec![false; n],
            upper_vals: vec![0.0_f64; nnz],
        })
    }

    fn find_lower_slot(&self, r: usize, c: usize) -> Option<usize> {
        let start = self.lower_p[c];
        let end = self.lower_p[c + 1];
        self.lower_i[start..end]
            .binary_search(&r)
            .ok()
            .map(|off| start + off)
    }

    fn factor_lower(&mut self, lower_vals: &[f64]) -> Result<()> {
        for (dst, &src) in self.upper_vals.iter_mut().zip(self.upper_from_lower.iter()) {
            *dst = lower_vals[src];
        }

        self.factor_upper_inner()
    }

    fn factor_lower_scaled(
        &mut self,
        lower_vals: &[f64],
        slot_row: &[usize],
        slot_col: &[usize],
        sym_scale: &[f64],
    ) -> Result<()> {
        for (dst, &src) in self.upper_vals.iter_mut().zip(self.upper_from_lower.iter()) {
            *dst = lower_vals[src] * sym_scale[slot_row[src]] * sym_scale[slot_col[src]];
        }

        self.factor_upper_inner()
    }

    fn factor_upper_inner(&mut self) -> Result<()> {
        let n = self.n;
        self.y_work.fill(0.0);
        self.b_work.fill(false);

        for k in 0..n {
            self.l_next[k] = self.l_p[k];
            let mut nnz_y = 0_usize;

            // Scatter column k of upper A into y_work and compute reach.
            let mut d_k = 0.0_f64;

            for p in self.upper_p[k]..self.upper_p[k + 1] {
                let row = self.upper_i[p];
                let val = self.upper_vals[p];

                if row == k {
                    d_k = val;
                    continue;
                }

                self.y_work[row] = val;

                if !self.b_work[row] {
                    let mut cidx = row;
                    let mut len = 0_usize;

                    while cidx != Self::NONE && cidx < k && !self.b_work[cidx] {
                        self.elim_buf[len] = cidx;
                        len += 1;
                        self.b_work[cidx] = true;
                        cidx = self.etree[cidx];
                    }

                    for t in (0..len).rev() {
                        self.y_idx[nnz_y] = self.elim_buf[t];
                        nnz_y += 1;
                    }
                }
            }

            // Triangular solve for column k of L and update D[k].
            for idx_pos in (0..nnz_y).rev() {
                let cidx = self.y_idx[idx_pos];
                let y_val = self.y_work[cidx];
                self.y_work[cidx] = 0.0;
                self.b_work[cidx] = false;

                let l_start = self.l_p[cidx];
                let l_end = self.l_next[cidx];

                for p in l_start..l_end {
                    self.y_work[self.l_i[p]] -= self.l_x[p] * y_val;
                }

                let l_val = y_val * self.d_inv[cidx];
                d_k -= l_val * y_val;

                let dst = self.l_next[cidx];
                self.l_next[cidx] = dst + 1;
                self.l_i[dst] = k;
                self.l_x[dst] = l_val;
            }

            if !d_k.is_finite() || d_k.abs() <= 1e-30 {
                return Err(Error::LinearAlgebra("QDLDL encountered zero pivot"));
            }

            self.d[k] = d_k;
            self.d_inv[k] = 1.0 / d_k;
        }

        Ok(())
    }

    fn solve_in_place(&mut self, x: &mut [f64]) -> Result<()> {
        let n = self.n;

        // Permute RHS: p_work[new] = x[perm[new]].
        for new_i in 0..n {
            self.p_work[new_i] = x[self.perm[new_i]];
        }

        // Forward solve L y = P b.
        for j in 0..n {
            let xj = self.p_work[j];

            for p in self.l_p[j]..self.l_p[j + 1] {
                self.p_work[self.l_i[p]] -= self.l_x[p] * xj;
            }
        }

        // Diagonal solve D z = y.
        for j in 0..n {
            self.p_work[j] *= self.d_inv[j];
        }

        // Backward solve L^T w = z.
        for j in (0..n).rev() {
            let mut acc = self.p_work[j];

            for p in self.l_p[j]..self.l_p[j + 1] {
                acc -= self.l_x[p] * self.p_work[self.l_i[p]];
            }

            self.p_work[j] = acc;
        }

        // Unpermute solution: x[perm[new]] = p_work[new].
        for new_i in 0..n {
            x[self.perm[new_i]] = self.p_work[new_i];
        }

        Ok(())
    }
}

/// Pure `#![no_std] + alloc` Reverse Cuthill–McKee (RCM) bandwidth-reducing ordering
/// for symmetric sparse graphs.
#[cfg(not(feature = "sparse"))]
fn compute_rcm_ordering(n: usize, lower_p: &[usize], lower_i: &[usize]) -> Vec<usize> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for c in 0..n {
        for &r in &lower_i[lower_p[c]..lower_p[c + 1]] {
            if r != c {
                adj[c].push(r);
                adj[r].push(c);
            }
        }
    }

    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();

    for nbrs in &mut adj {
        nbrs.sort_unstable_by_key(|&v| deg[v]);
    }

    let mut visited = vec![false; n];
    let mut perm = Vec::with_capacity(n);
    let mut queue = Vec::with_capacity(n);

    for start in 0..n {
        if visited[start] {
            continue;
        }

        // Pick lowest-degree unvisited seed in remaining graph.
        let mut seed = start;
        let mut best_d = deg[start];

        for v in (start + 1)..n {
            if !visited[v] && deg[v] < best_d {
                best_d = deg[v];
                seed = v;
            }
        }

        let comp_start = perm.len();
        visited[seed] = true;
        queue.clear();
        queue.push(seed);
        let mut head = 0_usize;

        while head < queue.len() {
            let u = queue[head];
            head += 1;
            perm.push(u);

            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }

        perm[comp_start..].reverse();
    }

    perm
}
