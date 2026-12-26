//! $O(N^2)$ incremental Cholesky factorization supporting rank-1 border append,
//! $O(1)$ rollback (for Kriging Believer fantasy conditioning), backward-stable
//! $O(N^2)$ Givens-rotation row/column downdate deletion, and 4-way ILP-unrolled
//! triangular solves with zero warm-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

/// 4-way ILP-unrolled dot product for short-to-medium dense rows.
#[inline]
fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let (a4, a_rem) = a.as_chunks::<4>();
    let (b4, b_rem) = b.as_chunks::<4>();

    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    for (ac, bc) in a4.iter().zip(b4) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }

    let mut acc = (s0 + s1) + (s2 + s3);

    for (&x, &y) in a_rem.iter().zip(b_rem) {
        acc += x * y;
    }

    acc
}

/// 4-way unrolled AXPY `out[j] -= a[j] * scale`.
#[inline]
fn sub_scaled_unrolled4(out: &mut [f64], a: &[f64], scale: f64) {
    let (o4, o_rem) = out.as_chunks_mut::<4>();
    let (a4, a_rem) = a.as_chunks::<4>();

    for (oc, ac) in o4.iter_mut().zip(a4) {
        oc[0] -= ac[0] * scale;
        oc[1] -= ac[1] * scale;
        oc[2] -= ac[2] * scale;
        oc[3] -= ac[3] * scale;
    }

    for (o, &x) in o_rem.iter_mut().zip(a_rem) {
        *o -= x * scale;
    }
}

/// Lower-triangular Cholesky factor $L$ ($L L^\top = K$) with pre-allocated
/// square capacity enabling $O(N^2)$ append, $O(N^2)$ row/column deletion, and
/// $O(1)$ fantasy truncation with zero warm-loop heap allocations.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IncrementalCholesky {
    /// Current logical order $n \le \text{capacity}$.
    n: usize,
    /// Allocated row stride (`>= n`).
    capacity: usize,
    /// Row-major `capacity × capacity` storage of the lower triangle (`r >= c`).
    lower: Vec<f64>,
    /// Precomputed reciprocals `1.0 / L[i, i]` for division-free triangular solves.
    inv_diag: Vec<f64>,
    /// Pre-allocated scratch buffer of length `capacity` for zero-alloc updates.
    work: Vec<f64>,
}

impl IncrementalCholesky {
    /// Allocate an empty incremental Cholesky factor with initial capacity `capacity`.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            n: 0,
            capacity,
            lower: vec![0.0_f64; capacity * capacity],
            inv_diag: vec![0.0_f64; capacity],
            work: vec![0.0_f64; capacity],
        }
    }

    /// Factor a dense symmetric row-major `n × n` positive-definite matrix `gram`
    /// from scratch, reserving at least `capacity.max(n)` stride.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-finite entries, or non-positive-definite matrices.
    pub fn from_dense(n: usize, gram: &[f64], capacity: usize) -> Result<Self> {
        if gram.len() != n * n {
            return Err(Error::DimensionMismatch {
                expected: n * n,
                actual: gram.len(),
            });
        }

        let cap = capacity.max(n);
        let mut chol = Self::with_capacity(cap);
        chol.factor_dense_in_place(n, gram)?;
        Ok(chol)
    }

    /// Factor a dense symmetric row-major `n × n` matrix `gram` directly into `self`,
    /// reusing existing storage whenever `self.capacity >= n`.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-finite entries, or non-positive-definite matrices.
    pub fn factor_dense_in_place(&mut self, n: usize, gram: &[f64]) -> Result<()> {
        if gram.len() != n * n {
            return Err(Error::DimensionMismatch {
                expected: n * n,
                actual: gram.len(),
            });
        }

        if n > self.capacity {
            self.reserve(n);
        }

        let cap = self.capacity;
        self.n = 0;

        for i in 0..n {
            let row_i = i * cap;
            let gram_row = &gram[i * n..(i + 1) * n];

            for j in 0..i {
                let row_j = j * cap;
                let aij = gram_row[j];

                if !aij.is_finite() {
                    return Err(Error::NonFinite);
                }

                let dot =
                    dot_unrolled4(&self.lower[row_i..row_i + j], &self.lower[row_j..row_j + j]);
                self.lower[row_i + j] = (aij - dot) * self.inv_diag[j];
            }

            let diag_a = gram_row[i];

            if !diag_a.is_finite() {
                return Err(Error::NonFinite);
            }

            let norm_sq =
                dot_unrolled4(&self.lower[row_i..row_i + i], &self.lower[row_i..row_i + i]);
            let schur = diag_a - norm_sq;

            if !schur.is_finite() || schur <= 1e-18 {
                return Err(Error::LinearAlgebra(
                    "dense Cholesky encountered non-positive pivot",
                ));
            }

            let l_ii = schur.sqrt();
            self.lower[row_i + i] = l_ii;
            self.inv_diag[i] = 1.0 / l_ii;
            self.n = i + 1;
        }

        Ok(())
    }

    /// Current matrix order $n$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Whether the factor is empty (`n == 0`).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Allocated maximum order before reallocation is required.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Reset logical order to `0` while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.n = 0;
    }

    /// Truncate the factor back to `new_n <= self.len()` in $O(1)$ time with zero
    /// allocations (ideal for rolling back Kriging Believer fantasy rows).
    ///
    /// # Errors
    ///
    /// Rejects `new_n > self.len()`.
    #[inline]
    pub fn truncate(&mut self, new_n: usize) -> Result<()> {
        if new_n > self.n {
            return Err(Error::InvalidParameter(
                "cannot truncate IncrementalCholesky to a larger order",
            ));
        }

        self.n = new_n;
        Ok(())
    }

    /// Read entry $L_{r, c}$ (`0.0` for strict upper triangle `c > r`).
    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        if c > r || r >= self.n {
            0.0
        } else {
            self.lower[r * self.capacity + c]
        }
    }

    /// Log-determinant $\log |K| = 2 \sum_{i=0}^{n-1} \ln L_{i, i}$.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let mut acc = 0.0_f64;

        for i in 0..self.n {
            acc += self.lower[i * self.capacity + i].ln();
        }

        2.0 * acc
    }

    /// Ensure backing storage has stride at least `min_cap`.
    pub fn reserve(&mut self, min_cap: usize) {
        if min_cap <= self.capacity {
            return;
        }

        let new_cap = min_cap.max(self.capacity * 2).max(16);
        let mut new_lower = vec![0.0_f64; new_cap * new_cap];

        for r in 0..self.n {
            let src = &self.lower[r * self.capacity..r * self.capacity + r + 1];
            let dst = &mut new_lower[r * new_cap..r * new_cap + r + 1];
            dst.copy_from_slice(src);
        }

        self.lower = new_lower;
        self.inv_diag.resize(new_cap, 0.0);
        self.work.resize(new_cap, 0.0);
        self.capacity = new_cap;
    }

    /// Append one bordered symmetric row/column `(cross_cov, diag_val)` in strictly
    /// $O(N^2)$ flops — performing **zero heap allocations** whenever `self.len() < self.capacity()`.
    ///
    /// Solves $L w = \text{cross\_cov}$ via 4-way unrolled forward substitution and sets
    /// $L_{n, 0..n} = w^\top$, $L_{n, n} = \sqrt{\text{diag\_val} - \|w\|_2^2}$.
    ///
    /// # Errors
    ///
    /// Rejects `cross_cov.len() != self.len()`, non-finite inputs, or a non-positive Schur pivot.
    pub fn append_row(&mut self, cross_cov: &[f64], diag_val: f64) -> Result<()> {
        let n = self.n;

        if cross_cov.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: cross_cov.len(),
            });
        }

        if !diag_val.is_finite() {
            return Err(Error::NonFinite);
        }

        if n == self.capacity {
            self.reserve(n + 1);
        }

        let cap = self.capacity;
        let row_off = n * cap;
        let mut norm_sq = 0.0_f64;

        // Forward solve L * w = cross_cov directly into row `n` of `self.lower`.
        for i in 0..n {
            let ci = cross_cov[i];

            if !ci.is_finite() {
                return Err(Error::NonFinite);
            }

            let li_off = i * cap;
            let dot = dot_unrolled4(
                &self.lower[li_off..li_off + i],
                &self.lower[row_off..row_off + i],
            );

            let wi = (ci - dot) * self.inv_diag[i];
            self.lower[row_off + i] = wi;
            norm_sq += wi * wi;
        }

        let schur = diag_val - norm_sq;

        if !schur.is_finite() || schur <= 1e-18 {
            return Err(Error::LinearAlgebra(
                "incremental Cholesky append encountered non-positive Schur complement",
            ));
        }

        let l_nn = schur.sqrt();
        self.lower[row_off + n] = l_nn;
        self.inv_diag[n] = 1.0 / l_nn;
        self.n = n + 1;

        Ok(())
    }

    /// Delete row and column `idx` from the factorized Gram matrix in strictly
    /// $O((N - \text{idx})^2)$ flops via backward-stable orthogonal Givens
    /// rotations (additive rank-1 Cholesky update on the trailing submatrix)
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects `idx >= self.len()`.
    pub fn remove_row(&mut self, idx: usize) -> Result<()> {
        let n = self.n;

        if idx >= n {
            return Err(Error::InvalidParameter("remove_row index out of bounds"));
        }

        if idx == n - 1 {
            self.n = n - 1;
            return Ok(());
        }

        let cap = self.capacity;
        let tail = n - 1 - idx;

        // Save the deleted column segment u = L[idx+1..n, idx] into pre-allocated scratch.
        for t in 0..tail {
            self.work[t] = self.lower[(idx + 1 + t) * cap + idx];
        }

        // Shift rows (idx + 1)..n up by 1 and drop column `idx`.
        for r in (idx + 1)..n {
            let src_off = r * cap;
            let dst_off = (r - 1) * cap;

            for c in 0..idx {
                self.lower[dst_off + c] = self.lower[src_off + c];
            }

            for c in (idx + 1)..=r {
                self.lower[dst_off + c - 1] = self.lower[src_off + c];
            }
        }

        // Apply exact rank-1 additive Cholesky update L_22 <- chol(L_22 L_22^T + u u^T)
        // using orthogonal Givens rotations (Gill–Golub–Murray–Saunders 1974).
        for k in 0..tail {
            let row = idx + k;
            let l_kk = self.lower[row * cap + row];
            let uk = self.work[k];
            let r_diag = hypot(l_kk, uk);
            let c = r_diag / l_kk;
            let s = uk / l_kk;

            self.lower[row * cap + row] = r_diag;
            self.inv_diag[row] = 1.0 / r_diag;

            let inv_c = 1.0 / c;

            for j in (k + 1)..tail {
                let rj = idx + j;
                let l_jk = self.lower[rj * cap + row];
                let uj = self.work[j];
                let new_l = (l_jk + s * uj) * inv_c;
                let new_u = c * uj - s * new_l;
                self.lower[rj * cap + row] = new_l;
                self.work[j] = new_u;
            }
        }

        self.n = n - 1;
        Ok(())
    }

    /// Solve $L y = b$ in $O(N^2)$ flops via 4-way unrolled forward substitution
    /// writing into `out` (`len == self.len()`) with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths.
    pub fn solve_lower(&self, b: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.n;

        if b.len() != n || out.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: b.len().min(out.len()),
            });
        }

        let cap = self.capacity;

        for i in 0..n {
            let row_off = i * cap;
            let dot = dot_unrolled4(&self.lower[row_off..row_off + i], &out[..i]);
            out[i] = (b[i] - dot) * self.inv_diag[i];
        }

        Ok(())
    }

    /// Solve $L v = b$ while tracking the monotonically decreasing exact GP
    /// posterior variance upper bound $\sigma_f^2 - \sum_{j \le i} v_j^2$,
    /// returning `Ok(None)` the instant the residual variance drops to or below
    /// `var_stop` (100% mathematically exact early exit, zero heap allocations!).
    ///
    /// Returns `Ok(Some(variance))` if the final posterior variance exceeds `var_stop`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths.
    pub fn solve_lower_variance_bounded(
        &self,
        b: &[f64],
        prior_var: f64,
        var_stop: f64,
        out: &mut [f64],
    ) -> Result<Option<f64>> {
        let n = self.n;

        if b.len() != n || out.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: b.len().min(out.len()),
            });
        }

        let mut rem_var = prior_var;

        if rem_var <= var_stop {
            return Ok(None);
        }

        let cap = self.capacity;

        for i in 0..n {
            let row_off = i * cap;
            let dot = dot_unrolled4(&self.lower[row_off..row_off + i], &out[..i]);
            let vi = (b[i] - dot) * self.inv_diag[i];
            out[i] = vi;
            rem_var -= vi * vi;

            if rem_var <= var_stop {
                return Ok(None);
            }
        }

        Ok(Some(rem_var.max(0.0)))
    }

    /// Solve $L^\top x = y$ in $O(N^2)$ flops via 4-way unrolled backward substitution
    /// writing into `out` (`len == self.len()`) with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths.
    pub fn solve_upper_t(&self, y: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.n;

        if y.len() != n || out.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: y.len().min(out.len()),
            });
        }

        let cap = self.capacity;
        out.copy_from_slice(y);

        for i in (0..n).rev() {
            let xi = out[i] * self.inv_diag[i];
            out[i] = xi;
            let row_off = i * cap;
            sub_scaled_unrolled4(&mut out[..i], &self.lower[row_off..row_off + i], xi);
        }

        Ok(())
    }

    /// Solve $K x = L L^\top x = b$ into `out` using caller scratch `tmp` (`len == self.len()`)
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths.
    pub fn solve_spd(&self, b: &[f64], tmp: &mut [f64], out: &mut [f64]) -> Result<()> {
        self.solve_lower(b, tmp)?;
        self.solve_upper_t(tmp, out)
    }

    /// Compute the full symmetric inverse $K^{-1} = L^{-\top} L^{-1}$ into row-major
    /// `k_inv_out` (`len >= n * n`) using scratch `l_inv_t_buf` (`len >= n * n`) in
    /// cache-contiguous 4-way unrolled $O(n^3 / 3)$ flops!
    pub(crate) fn compute_inverse_into(&self, l_inv_t_buf: &mut [f64], k_inv_out: &mut [f64]) {
        let n = self.n;
        let cap = self.capacity;

        // 1. Compute L^{-T} (transpose of L^{-1}) stored row-major so column j of L^{-1}
        //    is contiguous in row j of `l_inv_t_buf` (`l_inv_t[j * n + i] = L^{-1}_{i, j}` for i >= j)!
        for j in 0..n {
            let col_j = &mut l_inv_t_buf[j * n..(j + 1) * n];
            col_j[j] = self.inv_diag[j];

            for i in (j + 1)..n {
                let l_row = i * cap;
                let dot = dot_unrolled4(&self.lower[l_row + j..l_row + i], &col_j[j..i]);
                col_j[i] = -dot * self.inv_diag[i];
            }
        }

        // 2. Form symmetric K^{-1} = L^{-T} L^{-1} via contiguous 4-way unrolled dot products:
        //    K^{-1}_{i, j} = dot(col_i[i..n], col_j[i..n]) for j <= i!
        for i in 0..n {
            let row_i = &l_inv_t_buf[i * n + i..i * n + n];
            let diag = dot_unrolled4(row_i, row_i);
            k_inv_out[i * n + i] = diag;

            for j in 0..i {
                let row_j = &l_inv_t_buf[j * n + i..j * n + n];
                let val = dot_unrolled4(row_i, row_j);
                k_inv_out[i * n + j] = val;
                k_inv_out[j * n + i] = val;
            }
        }
    }
}

#[inline]
fn hypot(a: f64, b: f64) -> f64 {
    let aa = a.abs();
    let bb = b.abs();
    let max = aa.max(bb);

    if max == 0.0 {
        0.0
    } else {
        let ra = aa / max;
        let rb = bb / max;
        max * (ra * ra + rb * rb).sqrt()
    }
}
