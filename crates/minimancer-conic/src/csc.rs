//! Compact `#![no_std] + alloc` Compressed Sparse Column (`CscMatrix`) storage
//! and zero-allocation linear algebra primitives for conic and QP solvers.

use alloc::vec;
use alloc::vec::Vec;

use minimancer_core::{Error, Result};

/// Compressed Sparse Column (`CSC`) matrix with validated strictly sorted,
/// duplicate-free row indices within each column.
///
/// For symmetric quadratic Hessian matrices $P \in \mathbb{R}^{n \times n}$,
/// `minimancer-conic` uses the canonical **upper-triangular** convention
/// (`row <= col`) matching OSQP and Clarabel.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CscMatrix {
    nrows: usize,
    ncols: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CscMatrix {
    /// Construct a validated CSC matrix from raw arrays.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent pointer lengths, non-monotonic column pointers,
    /// unsorted or duplicate row indices, out-of-bounds indices, or non-finite values.
    pub fn new(
        nrows: usize,
        ncols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        if col_ptr.len() != ncols + 1 {
            return Err(Error::DimensionMismatch {
                expected: ncols + 1,
                actual: col_ptr.len(),
            });
        }

        if col_ptr[0] != 0 || col_ptr[ncols] != row_idx.len() || row_idx.len() != values.len() {
            return Err(Error::InvalidParameter(
                "CSC col_ptr, row_idx, and values lengths are inconsistent",
            ));
        }

        for &v in &values {
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        for c in 0..ncols {
            let start = col_ptr[c];
            let end = col_ptr[c + 1];

            if start > end || end > row_idx.len() {
                return Err(Error::InvalidParameter("CSC col_ptr is not monotonic"));
            }

            let mut prev: Option<usize> = None;

            for &r in &row_idx[start..end] {
                if r >= nrows {
                    return Err(Error::InvalidParameter("CSC row index out of bounds"));
                }

                if let Some(p) = prev
                    && r <= p
                {
                    return Err(Error::InvalidParameter(
                        "CSC row indices within each column must be strictly increasing",
                    ));
                }

                prev = Some(r);
            }
        }

        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Construct an all-zero sparse matrix with `0` stored nonzeros.
    #[must_use]
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            col_ptr: vec![0; ncols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Construct an `n × n` identity matrix.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);

        for i in 0..n {
            col_ptr.push(i);
            row_idx.push(i);
            values.push(1.0);
        }

        col_ptr.push(n);

        Self {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Construct an `n × n` diagonal matrix from `diag`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite diagonal entries.
    pub fn from_diag(diag: &[f64]) -> Result<Self> {
        let n = diag.len();

        for &v in diag {
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);

        for (i, &v) in diag.iter().enumerate() {
            col_ptr.push(i);
            row_idx.push(i);
            values.push(v);
        }

        col_ptr.push(n);

        Ok(Self {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Build a CSC matrix from `(row, col, value)` triplets, summing duplicate
    /// coordinates and preserving explicit structural entries.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds indices or non-finite values.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut sorted: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());

        for &(r, c, v) in triplets {
            if r >= nrows || c >= ncols {
                return Err(Error::InvalidParameter("triplet index out of bounds"));
            }

            if !v.is_finite() {
                return Err(Error::NonFinite);
            }

            sorted.push((c, r, v));
        }

        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut col_ptr = vec![0_usize; ncols + 1];
        let mut row_idx = Vec::with_capacity(sorted.len());
        let mut values = Vec::with_capacity(sorted.len());

        let mut idx = 0_usize;

        while idx < sorted.len() {
            let (c, r, mut sum) = sorted[idx];
            idx += 1;

            while idx < sorted.len() && sorted[idx].0 == c && sorted[idx].1 == r {
                sum += sorted[idx].2;
                idx += 1;
            }

            col_ptr[c + 1] += 1;
            row_idx.push(r);
            values.push(sum);
        }

        for c in 0..ncols {
            col_ptr[c + 1] += col_ptr[c];
        }

        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Build a canonical **upper-triangular** (`row <= col`) CSC matrix from
    /// symmetric `(row, col, value)` triplets.
    ///
    /// Off-diagonal entries with `row > col` are reflected to `(col, row)`.
    /// Supply each off-diagonal pair once (if both `(i, j)` and `(j, i)` are
    /// present, their values are summed — use [`Self::from_dense_upper`] for
    /// full dense symmetric matrices).
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds indices or non-finite values.
    pub fn from_upper_triplets(n: usize, triplets: &[(usize, usize, f64)]) -> Result<Self> {
        let mut folded = Vec::with_capacity(triplets.len());

        for &(r, c, v) in triplets {
            if r >= n || c >= n {
                return Err(Error::InvalidParameter("symmetric triplet out of bounds"));
            }

            let (ur, uc) = if r <= c { (r, c) } else { (c, r) };
            folded.push((ur, uc, v));
        }

        Self::from_triplets(n, n, &folded)
    }

    /// Build a CSC matrix from a dense row-major slice (`nrows * ncols`),
    /// skipping entries whose absolute value is `<= drop_tol`.
    ///
    /// # Errors
    ///
    /// Rejects length mismatches or non-finite entries.
    pub fn from_dense_row_major(
        nrows: usize,
        ncols: usize,
        dense: &[f64],
        drop_tol: f64,
    ) -> Result<Self> {
        if dense.len() != nrows.saturating_mul(ncols) {
            return Err(Error::DimensionMismatch {
                expected: nrows.saturating_mul(ncols),
                actual: dense.len(),
            });
        }

        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);

        for c in 0..ncols {
            for r in 0..nrows {
                let v = dense[r * ncols + c];

                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }

                if v.abs() > drop_tol {
                    row_idx.push(r);
                    values.push(v);
                }
            }

            col_ptr.push(row_idx.len());
        }

        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Build an **upper-triangular** (`row <= col`) CSC matrix from a dense
    /// symmetric row-major `n × n` matrix, skipping off-diagonal entries with
    /// `|v| <= drop_tol` (always keeping structural diagonal entries if `keep_diag`).
    ///
    /// # Errors
    ///
    /// Rejects length mismatches or non-finite entries.
    pub fn from_dense_upper(
        n: usize,
        dense: &[f64],
        drop_tol: f64,
        keep_diag: bool,
    ) -> Result<Self> {
        if dense.len() != n.saturating_mul(n) {
            return Err(Error::DimensionMismatch {
                expected: n.saturating_mul(n),
                actual: dense.len(),
            });
        }

        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);

        for c in 0..n {
            for r in 0..=c {
                let v = 0.5 * (dense[r * n + c] + dense[c * n + r]);

                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }

                if (r == c && keep_diag) || v.abs() > drop_tol {
                    row_idx.push(r);
                    values.push(v);
                }
            }

            col_ptr.push(row_idx.len());
        }

        Ok(Self {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored structural entries.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Column pointer array of length `ncols + 1`.
    #[inline]
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        &self.col_ptr
    }

    /// Row index array of length `nnz`.
    #[inline]
    #[must_use]
    pub fn row_idx(&self) -> &[usize] {
        &self.row_idx
    }

    /// Nonzero value array of length `nnz`.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Mutable nonzero value slice of length `nnz` for pattern-locked updates.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Validate that this matrix is square and upper triangular (`row <= col`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] if non-square or if any entry has `row > col`.
    pub fn validate_upper_triangular(&self) -> Result<()> {
        if self.nrows != self.ncols {
            return Err(Error::InvalidParameter("symmetric matrix P must be square"));
        }

        for c in 0..self.ncols {
            for &r in &self.row_idx[self.col_ptr[c]..self.col_ptr[c + 1]] {
                if r > c {
                    return Err(Error::InvalidParameter(
                        "symmetric matrix P must store only the upper triangle (row <= col)",
                    ));
                }
            }
        }

        Ok(())
    }

    /// Replace all nonzero values in place with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects length mismatches or non-finite values.
    pub fn update_values_in_place(&mut self, new_values: &[f64]) -> Result<()> {
        if new_values.len() != self.values.len() {
            return Err(Error::DimensionMismatch {
                expected: self.values.len(),
                actual: new_values.len(),
            });
        }

        for &v in new_values {
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        self.values.copy_from_slice(new_values);
        Ok(())
    }

    /// Compute `out = self * x` with zero allocations.
    #[inline]
    pub fn mul_vec(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        self.mul_vec_add(1.0, x, out);
    }

    /// Accumulate `out += alpha * self * x` with zero allocations.
    #[inline]
    pub fn mul_vec_add(&self, alpha: f64, x: &[f64], out: &mut [f64]) {
        for c in 0..self.ncols {
            let xc = alpha * x[c];

            if xc == 0.0 {
                continue;
            }

            let start = self.col_ptr[c];
            let end = self.col_ptr[c + 1];

            for k in start..end {
                out[self.row_idx[k]] += self.values[k] * xc;
            }
        }
    }

    /// Compute `out = self^T * y` with zero allocations.
    #[inline]
    pub fn mul_transpose_vec(&self, y: &[f64], out: &mut [f64]) {
        for (c, slot) in out.iter_mut().enumerate().take(self.ncols) {
            let start = self.col_ptr[c];
            let end = self.col_ptr[c + 1];
            let mut acc = 0.0_f64;

            for k in start..end {
                acc += self.values[k] * y[self.row_idx[k]];
            }

            *slot = acc;
        }
    }

    /// Accumulate `out += alpha * self^T * y` with zero allocations.
    #[inline]
    pub fn mul_transpose_vec_add(&self, alpha: f64, y: &[f64], out: &mut [f64]) {
        for (c, slot) in out.iter_mut().enumerate().take(self.ncols) {
            let start = self.col_ptr[c];
            let end = self.col_ptr[c + 1];
            let mut acc = 0.0_f64;

            for k in start..end {
                acc += self.values[k] * y[self.row_idx[k]];
            }

            *slot += alpha * acc;
        }
    }

    /// Compute `out = P * x` where `self` stores the **upper triangle** (`row <= col`)
    /// of symmetric matrix $P$, with zero allocations.
    #[inline]
    pub fn sym_upper_mul_vec(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        self.sym_upper_mul_vec_add(1.0, x, out);
    }

    /// Accumulate `out += alpha * P * x` where `self` stores the **upper triangle**
    /// (`row <= col`) of symmetric matrix $P$, with zero allocations.
    #[inline]
    pub fn sym_upper_mul_vec_add(&self, alpha: f64, x: &[f64], out: &mut [f64]) {
        for c in 0..self.ncols {
            let xc = alpha * x[c];
            let start = self.col_ptr[c];
            let end = self.col_ptr[c + 1];
            let mut col_acc = 0.0_f64;

            for k in start..end {
                let r = self.row_idx[k];
                let v = self.values[k];

                if r == c {
                    col_acc += v * xc;
                } else {
                    out[r] += v * xc;
                    col_acc += alpha * v * x[r];
                }
            }

            out[c] += col_acc;
        }
    }

    /// Evaluate the exact symmetric quadratic form $x^\top P x$ where `self`
    /// stores the **upper triangle** (`row <= col`) of $P$, with zero allocations.
    #[inline]
    #[must_use]
    pub fn sym_upper_quad_form(&self, x: &[f64]) -> f64 {
        let mut total = 0.0_f64;

        for c in 0..self.ncols {
            let xc = x[c];

            if xc == 0.0 {
                continue;
            }

            let start = self.col_ptr[c];
            let end = self.col_ptr[c + 1];
            let mut diag = 0.0_f64;
            let mut off = 0.0_f64;

            for k in start..end {
                let r = self.row_idx[k];
                let v = self.values[k];

                if r == c {
                    diag += v * xc;
                } else {
                    off += v * x[r];
                }
            }

            total += xc * (diag + 2.0 * off);
        }

        total
    }

    /// Compute the transposed CSC matrix $A^\top$.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut col_ptr = vec![0_usize; self.nrows + 1];

        for &r in &self.row_idx {
            col_ptr[r + 1] += 1;
        }

        for r in 0..self.nrows {
            col_ptr[r + 1] += col_ptr[r];
        }

        let mut next = col_ptr[..self.nrows].to_vec();
        let mut row_idx = vec![0_usize; self.nnz()];
        let mut values = vec![0.0_f64; self.nnz()];

        for c in 0..self.ncols {
            for k in self.col_ptr[c]..self.col_ptr[c + 1] {
                let r = self.row_idx[k];
                let dst = next[r];
                next[r] += 1;
                row_idx[dst] = c;
                values[dst] = self.values[k];
            }
        }

        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            col_ptr,
            row_idx,
            values,
        }
    }
}
