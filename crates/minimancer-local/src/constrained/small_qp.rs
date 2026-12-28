//! Fixed-stack (`n <= 16`, `m_h + m_g <= 32`) warm-started Goldfarb–Idnani
//! dual active-set convex QP solver and stack dense Cholesky utilities for
//! [`super::SqpSolver`].
//!
//! Pure `#![no_std]` with zero heap allocations and `#![forbid(unsafe_code)]`.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

/// Maximum primal dimension supported by the fixed-stack SQP/QP fast path.
pub(super) const SMALL_N: usize = 16;

/// Maximum combined equality + inequality count (`m_h + m_g`) supported by the
/// fixed-stack SQP/QP fast path.
pub(super) const SMALL_M: usize = 32;

/// Outcome of a fixed-stack active-set QP solve attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SmallQpOutcome {
    /// Optimal primal-dual QP solution written to workspace output buffers.
    Optimal,
    /// Linearized constraints are infeasible inside the trust-region box
    /// (caller should invoke the elastic $L_1$ relaxation QP).
    Infeasible,
    /// Numerical degeneracy or iteration cap reached; caller should fall back
    /// to the general `gemmstone` interior-point QP solver.
    Fallback,
}

/// Tag identifying one constraint in the active working set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstraintKind {
    Eq(u8),
    Fixed(u8),
    Ineq(u8),
    Lower(u8),
    Upper(u8),
}

impl ConstraintKind {
    #[inline]
    const fn is_equality(self) -> bool {
        matches!(self, Self::Eq(_) | Self::Fixed(_))
    }
}

/// Dense symmetric matrix-vector inputs to [`SmallQpWorkspace::solve`].
#[derive(Clone, Copy)]
pub(super) struct SmallQpProblem<'a> {
    pub(super) n: usize,
    pub(super) m_h: usize,
    pub(super) m_g: usize,
    pub(super) b_mat: &'a [f64],
    pub(super) chol_l: Option<&'a [f64]>,
    pub(super) c_vec: &'a [f64],
    pub(super) jh: &'a [f64],
    pub(super) h: &'a [f64],
    pub(super) jg: &'a [f64],
    pub(super) g: &'a [f64],
    pub(super) d_lower: &'a [f64],
    pub(super) d_upper: &'a [f64],
}

/// Compute the dense lower-triangular Cholesky factor $A = L L^\top$ in place on
/// fixed-stack row-major buffers (`n <= SMALL_N`).
///
/// Returns `false` if any pivot is non-finite or $\le \text{min\_diag}$.
#[inline]
pub(super) fn cholesky_lower_small(n: usize, a: &[f64], l: &mut [f64], min_diag: f64) -> bool {
    for i in 0..n {
        let row_i = i * n;

        for j in 0..=i {
            let row_j = j * n;
            let mut sum = a[row_i + j];

            for k in 0..j {
                sum -= l[row_i + k] * l[row_j + k];
            }

            if i == j {
                if !sum.is_finite() || sum <= min_diag {
                    return false;
                }

                l[row_i + i] = sum.sqrt();
            } else {
                l[row_i + j] = sum / l[row_j + j];
            }
        }
    }

    true
}

/// Invert lower-triangular `n × n` Cholesky factor `L` into column-major
/// `J = L^{-\top}` (`j_col[col * n + row] = (L^{-1})_{col, row}` for `row <= col`).
#[inline]
fn invert_lower_to_j_col_major(n: usize, l: &[f64], j_col: &mut [f64]) -> bool {
    j_col[..n * n].fill(0.0);

    for i in 0..n {
        let diag = l[i * n + i];

        if !diag.is_finite() || diag <= 1e-15 {
            return false;
        }

        let inv_diag = 1.0 / diag;
        let col_i = i * n;
        j_col[col_i + i] = inv_diag;

        for j in 0..i {
            let mut sum = 0.0_f64;

            for k in j..i {
                sum += l[i * n + k] * j_col[k * n + j];
            }

            j_col[col_i + j] = -sum * inv_diag;
        }
    }

    true
}

/// Solve `L L^T d = -c` using row-major lower-triangular `L`.
#[inline]
fn cholesky_solve_neg_c(n: usize, l: &[f64], c: &[f64], d: &mut [f64]) {
    for i in 0..n {
        let mut sum = -c[i];
        let row_i = i * n;

        for k in 0..i {
            sum -= l[row_i + k] * d[k];
        }

        d[i] = sum / l[row_i + i];
    }

    for i in (0..n).rev() {
        let mut sum = d[i];

        for k in (i + 1)..n {
            sum -= l[k * n + i] * d[k];
        }

        d[i] = sum / l[i * n + i];
    }
}

/// Robust Givens rotation `(c, s, rho)` satisfying `c * a + s * b = rho` and
/// `-s * a + c * b = 0`.
#[inline]
fn givens(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        return (1.0, 0.0, a);
    }

    if a == 0.0 {
        return (0.0, b.signum(), b.abs());
    }

    let scale = a.abs().max(b.abs());
    let sa = a / scale;
    let sb = b / scale;
    let rho = scale * (sa * sa + sb * sb).sqrt();

    (a / rho, b / rho, rho)
}

/// Fixed-stack reusable workspace for small-`N` (`n <= 16, m_h + m_g <= 32`)
/// warm-started Goldfarb–Idnani active-set QP solves.
pub(super) struct SmallQpWorkspace {
    pub(super) d: [f64; SMALL_N],
    pub(super) y_h: [f64; SMALL_M],
    pub(super) y_g: [f64; SMALL_M],
    pub(super) z_l: [f64; SMALL_N],
    pub(super) z_u: [f64; SMALL_N],
    chol_l: [f64; SMALL_N * SMALL_N],
    j_init: [f64; SMALL_N * SMALL_N],
    j_mat: [f64; SMALL_N * SMALL_N],
    r_mat: [f64; SMALL_N * SMALL_N],
    d_unc: [f64; SMALL_N],
    active: [ConstraintKind; SMALL_N],
    u: [f64; SMALL_N],
    prev_ineq_active: [ConstraintKind; SMALL_N],
    prev_ineq_len: usize,
    is_fixed: [bool; SMALL_N],
    has_l: [bool; SMALL_N],
    has_u: [bool; SMALL_N],
    in_active_ineq: [bool; SMALL_M],
    in_active_lo: [bool; SMALL_N],
    in_active_hi: [bool; SMALL_N],
}

impl SmallQpWorkspace {
    /// Construct a zeroed fixed-stack workspace (performs zero heap allocations).
    pub(super) const fn new() -> Self {
        Self {
            d: [0.0; SMALL_N],
            y_h: [0.0; SMALL_M],
            y_g: [0.0; SMALL_M],
            z_l: [0.0; SMALL_N],
            z_u: [0.0; SMALL_N],
            chol_l: [0.0; SMALL_N * SMALL_N],
            j_init: [0.0; SMALL_N * SMALL_N],
            j_mat: [0.0; SMALL_N * SMALL_N],
            r_mat: [0.0; SMALL_N * SMALL_N],
            d_unc: [0.0; SMALL_N],
            active: [ConstraintKind::Eq(0); SMALL_N],
            u: [0.0; SMALL_N],
            prev_ineq_active: [ConstraintKind::Ineq(0); SMALL_N],
            prev_ineq_len: 0,
            is_fixed: [false; SMALL_N],
            has_l: [false; SMALL_N],
            has_u: [false; SMALL_N],
            in_active_ineq: [false; SMALL_M],
            in_active_lo: [false; SMALL_N],
            in_active_hi: [false; SMALL_N],
        }
    }

    /// Clear cached warm-start active set (e.g. after trust-region shrink or elastic step).
    #[inline]
    pub(super) fn clear_warm_start(&mut self) {
        self.prev_ineq_len = 0;
    }

    /// Solve $\min \frac{1}{2} d^\top B d + c^\top d$ s.t. $J_h d + h = 0$,
    /// $J_g d + g \le 0$, $d_L \le d \le d_U$ on the stack with zero heap allocations.
    pub(super) fn solve(
        &mut self,
        prob: SmallQpProblem<'_>,
        use_warm_start: bool,
    ) -> SmallQpOutcome {
        let n = prob.n;
        let m_h = prob.m_h;
        let m_g = prob.m_g;

        if n == 0 || n > SMALL_N || m_h + m_g > SMALL_M {
            return SmallQpOutcome::Fallback;
        }

        // 1. Classify box bounds and verify consistency.
        let mut any_fixed = false;

        for i in 0..n {
            let lo = prob.d_lower[i];
            let hi = prob.d_upper[i];

            if lo.is_finite() && hi.is_finite() && lo > hi + 1e-12 {
                return SmallQpOutcome::Infeasible;
            }

            if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-14 {
                self.is_fixed[i] = true;
                self.has_l[i] = false;
                self.has_u[i] = false;
                any_fixed = true;
            } else {
                self.is_fixed[i] = false;
                self.has_l[i] = lo.is_finite();
                self.has_u[i] = hi.is_finite();
            }
        }

        // 2. Factor strictly SPD Hessian B = L L^T (reusing caller's factor when provided).
        if let Some(l_given) = prob.chol_l {
            self.chol_l[..n * n].copy_from_slice(&l_given[..n * n]);
        } else {
            let mut scale = 1.0_f64;

            for i in 0..n {
                scale = scale.max(prob.b_mat[i * n + i].abs());
            }

            if !cholesky_lower_small(n, prob.b_mat, &mut self.chol_l, 1e-14 * scale) {
                return SmallQpOutcome::Fallback;
            }
        }

        if !invert_lower_to_j_col_major(n, &self.chol_l, &mut self.j_init) {
            return SmallQpOutcome::Fallback;
        }

        cholesky_solve_neg_c(n, &self.chol_l, prob.c_vec, &mut self.d_unc);

        if !self.d_unc[..n].iter().all(|v| v.is_finite()) {
            return SmallQpOutcome::Fallback;
        }

        // Fast exit when unconstrained minimizer already satisfies everything.
        if m_h == 0 && !any_fixed && self.is_primal_feasible(&prob, &self.d_unc) {
            self.d[..n].copy_from_slice(&self.d_unc[..n]);
            self.y_h[..m_h].fill(0.0);
            self.y_g[..m_g].fill(0.0);
            self.z_l[..n].fill(0.0);
            self.z_u[..n].fill(0.0);

            if use_warm_start {
                self.prev_ineq_len = 0;
            }

            return SmallQpOutcome::Optimal;
        }

        // 3. One-shot warm-start check using previous SQP iteration's active inequality set.
        if use_warm_start
            && (m_h > 0 || any_fixed || self.prev_ineq_len > 0)
            && self.try_warm_start(&prob)
        {
            return SmallQpOutcome::Optimal;
        }

        // 4. Full Goldfarb–Idnani dual active-set solve on fixed-stack (J, R).
        self.solve_goldfarb_idnani(&prob, use_warm_start)
    }

    #[inline]
    fn is_primal_feasible(&self, prob: &SmallQpProblem<'_>, d: &[f64]) -> bool {
        let n = prob.n;

        for i in 0..prob.m_g {
            let mut val = prob.g[i];
            let row = &prob.jg[i * n..(i + 1) * n];

            for j in 0..n {
                val += row[j] * d[j];
            }

            if val > 1e-11 * (1.0 + prob.g[i].abs()) {
                return false;
            }
        }

        for i in 0..n {
            if self.has_l[i] && d[i] < prob.d_lower[i] - 1e-11 * (1.0 + prob.d_lower[i].abs()) {
                return false;
            }

            if self.has_u[i] && d[i] > prob.d_upper[i] + 1e-11 * (1.0 + prob.d_upper[i].abs()) {
                return false;
            }
        }

        true
    }

    /// Evaluate constraint residual `a · d + b`, squared norm `||a||_2^2`, and
    /// `w = J^T a` for constraint `kind`.
    #[inline]
    fn eval_constraint_and_w(
        &self,
        prob: &SmallQpProblem<'_>,
        kind: ConstraintKind,
        d: &[f64],
        w_out: &mut [f64; SMALL_N],
    ) -> (f64, f64) {
        let n = prob.n;

        match kind {
            ConstraintKind::Eq(idx) => {
                let i = usize::from(idx);
                let row = &prob.jh[i * n..(i + 1) * n];
                let mut res = prob.h[i];
                let mut n2 = 0.0_f64;

                for j in 0..n {
                    let a_j = row[j];
                    res += a_j * d[j];
                    n2 += a_j * a_j;
                }

                for col in 0..n {
                    let j_col = &self.j_mat[col * n..(col + 1) * n];
                    let mut dot = 0.0_f64;

                    for r in 0..n {
                        dot += j_col[r] * row[r];
                    }

                    w_out[col] = dot;
                }

                (res, n2)
            }
            ConstraintKind::Ineq(idx) => {
                let i = usize::from(idx);
                let row = &prob.jg[i * n..(i + 1) * n];
                let mut res = prob.g[i];
                let mut n2 = 0.0_f64;

                for j in 0..n {
                    let a_j = row[j];
                    res += a_j * d[j];
                    n2 += a_j * a_j;
                }

                for col in 0..n {
                    let j_col = &self.j_mat[col * n..(col + 1) * n];
                    let mut dot = 0.0_f64;

                    for r in 0..n {
                        dot += j_col[r] * row[r];
                    }

                    w_out[col] = dot;
                }

                (res, n2)
            }
            ConstraintKind::Fixed(idx) => {
                let i = usize::from(idx);

                for col in 0..n {
                    w_out[col] = self.j_mat[col * n + i];
                }

                (d[i] - prob.d_lower[i], 1.0)
            }
            ConstraintKind::Lower(idx) => {
                let i = usize::from(idx);

                for col in 0..n {
                    w_out[col] = -self.j_mat[col * n + i];
                }

                (prob.d_lower[i] - d[i], 1.0)
            }
            ConstraintKind::Upper(idx) => {
                let i = usize::from(idx);

                for col in 0..n {
                    w_out[col] = self.j_mat[col * n + i];
                }

                (d[i] - prob.d_upper[i], 1.0)
            }
        }
    }

    /// Add column `q` to `(J, R)` using `w = J^T a_p`, annihilating `w[q+1..n]`
    /// via right-multiplied Givens rotations on `J`.
    #[inline]
    fn qr_add_column(&mut self, n: usize, q: usize, w: &mut [f64; SMALL_N]) {
        for j in (q + 1..n).rev() {
            let y = w[j];

            if y == 0.0 {
                continue;
            }

            let x = w[j - 1];
            let (c, s, rho) = givens(x, y);
            w[j - 1] = rho;
            w[j] = 0.0;

            let col_prev = (j - 1) * n;
            let col_cur = j * n;

            for row in 0..n {
                let j0 = self.j_mat[col_prev + row];
                let j1 = self.j_mat[col_cur + row];
                self.j_mat[col_prev + row] = c * j0 + s * j1;
                self.j_mat[col_cur + row] = -s * j0 + c * j1;
            }
        }

        let r_col = q * n;
        self.r_mat[r_col..=(r_col + q)].copy_from_slice(&w[..=q]);
    }

    /// Drop column `drop_k` from active set `0..q` and restore upper-triangular
    /// `R` via Givens rotations applied simultaneously to rows of `R` and columns of `J`.
    #[inline]
    fn qr_drop_column(&mut self, n: usize, q: usize, drop_k: usize) {
        for k in drop_k..(q - 1) {
            self.active[k] = self.active[k + 1];
            self.u[k] = self.u[k + 1];

            let dst = k * n;
            let src = (k + 1) * n;

            for row in 0..q {
                self.r_mat[dst + row] = self.r_mat[src + row];
            }
        }

        let new_q = q - 1;

        for j in drop_k..new_q {
            let y = self.r_mat[j * n + (j + 1)];

            if y == 0.0 {
                continue;
            }

            let x = self.r_mat[j * n + j];
            let (c, s, rho) = givens(x, y);
            self.r_mat[j * n + j] = rho;
            self.r_mat[j * n + (j + 1)] = 0.0;

            for col in (j + 1)..new_q {
                let base = col * n;
                let r0 = self.r_mat[base + j];
                let r1 = self.r_mat[base + (j + 1)];
                self.r_mat[base + j] = c * r0 + s * r1;
                self.r_mat[base + (j + 1)] = -s * r0 + c * r1;
            }

            let col0 = j * n;
            let col1 = (j + 1) * n;

            for row in 0..n {
                let j0 = self.j_mat[col0 + row];
                let j1 = self.j_mat[col1 + row];
                self.j_mat[col0 + row] = c * j0 + s * j1;
                self.j_mat[col1 + row] = -s * j0 + c * j1;
            }
        }
    }

    /// Solve `R r = -w[0..q]` (upper triangular `R` stored column-major with stride `n`).
    #[inline]
    fn solve_r_neg(
        &self,
        n: usize,
        q: usize,
        w: &[f64; SMALL_N],
        r_out: &mut [f64; SMALL_N],
    ) -> bool {
        for i in (0..q).rev() {
            let mut sum = -w[i];

            for k in (i + 1)..q {
                sum -= self.r_mat[k * n + i] * r_out[k];
            }

            let diag = self.r_mat[i * n + i];

            if !diag.is_finite() || diag.abs() <= 1e-13 {
                return false;
            }

            r_out[i] = sum / diag;
        }

        true
    }

    /// Attempt a single-shot KKT solve using the equalities + previous SQP active
    /// inequality set. Returns `true` iff the resulting `(d, u)` is both primal
    /// and dual optimal to tight tolerance.
    fn try_warm_start(&mut self, prob: &SmallQpProblem<'_>) -> bool {
        let n = prob.n;
        let m_h = prob.m_h;
        let m_g = prob.m_g;

        self.j_mat[..n * n].copy_from_slice(&self.j_init[..n * n]);

        let mut q = 0_usize;
        let mut res_vec = [0.0_f64; SMALL_N];
        let mut w = [0.0_f64; SMALL_N];

        // Queue all equalities, fixed bounds, and still-valid cached active inequalities.
        let mut candidates = [ConstraintKind::Eq(0); SMALL_N];
        let mut cand_len = 0_usize;

        for i in 0..m_h {
            if cand_len >= n {
                return false;
            }

            candidates[cand_len] = ConstraintKind::Eq(i as u8);
            cand_len += 1;
        }

        for (i, &fixed) in self.is_fixed.iter().enumerate().take(n) {
            if fixed {
                if cand_len >= n {
                    return false;
                }

                candidates[cand_len] = ConstraintKind::Fixed(i as u8);
                cand_len += 1;
            }
        }

        for k in 0..self.prev_ineq_len {
            if cand_len >= n {
                return false;
            }

            let c = self.prev_ineq_active[k];
            let valid = match c {
                ConstraintKind::Ineq(i) => usize::from(i) < m_g,
                ConstraintKind::Lower(i) => usize::from(i) < n && self.has_l[usize::from(i)],
                ConstraintKind::Upper(i) => usize::from(i) < n && self.has_u[usize::from(i)],
                ConstraintKind::Eq(_) | ConstraintKind::Fixed(_) => false,
            };

            if valid {
                candidates[cand_len] = c;
                cand_len += 1;
            }
        }

        for &kind in &candidates[..cand_len] {
            let (res, n2) = self.eval_constraint_and_w(prob, kind, &self.d_unc, &mut w);
            let w2_sq: f64 = w[q..n].iter().map(|&v| v * v).sum();

            if !w2_sq.is_finite() || w2_sq <= 1e-20 * n2.max(1.0) {
                return false;
            }

            self.qr_add_column(n, q, &mut w);
            self.active[q] = kind;
            res_vec[q] = res;
            q += 1;
        }

        // Solve R^T y = res_vec (forward substitution on R^T).
        let mut y = [0.0_f64; SMALL_N];

        for i in 0..q {
            let mut sum = res_vec[i];
            let r_col = i * n;

            for k in 0..i {
                sum -= self.r_mat[r_col + k] * y[k];
            }

            let diag = self.r_mat[r_col + i];

            if !diag.is_finite() || diag.abs() <= 1e-13 {
                return false;
            }

            y[i] = sum / diag;
        }

        // Solve R u = y (backward substitution on R).
        for i in (0..q).rev() {
            let mut sum = y[i];

            for k in (i + 1)..q {
                sum -= self.r_mat[k * n + i] * self.u[k];
            }

            let diag = self.r_mat[i * n + i];
            self.u[i] = sum / diag;

            if !self.u[i].is_finite() {
                return false;
            }

            if !self.active[i].is_equality() && self.u[i] < -1e-11 {
                return false;
            }
        }

        // Compute d = d_unc - J_1 y.
        self.d[..n].copy_from_slice(&self.d_unc[..n]);

        for col in 0..q {
            let y_c = y[col];
            let j_col = &self.j_mat[col * n..(col + 1) * n];

            for row in 0..n {
                self.d[row] -= y_c * j_col[row];
            }
        }

        if !self.d[..n].iter().all(|v| v.is_finite()) {
            return false;
        }

        // Verify all inequalities and box bounds are primal feasible.
        if !self.is_primal_feasible(prob, &self.d) {
            return false;
        }

        self.unpack_multipliers(prob, q, true);
        true
    }

    /// Full Goldfarb–Idnani dual active-set solve starting from the unconstrained
    /// minimizer `d_unc = -B^{-1} c`.
    #[allow(clippy::too_many_lines)]
    fn solve_goldfarb_idnani(
        &mut self,
        prob: &SmallQpProblem<'_>,
        save_warm_start: bool,
    ) -> SmallQpOutcome {
        let n = prob.n;
        let m_h = prob.m_h;
        let m_g = prob.m_g;

        self.j_mat[..n * n].copy_from_slice(&self.j_init[..n * n]);
        self.d[..n].copy_from_slice(&self.d_unc[..n]);
        self.u[..n].fill(0.0);
        self.in_active_ineq[..m_g].fill(false);
        self.in_active_lo[..n].fill(false);
        self.in_active_hi[..n].fill(false);

        let mut q = 0_usize;
        let mut w = [0.0_f64; SMALL_N];
        let mut r_dir = [0.0_f64; SMALL_N];

        // Phase 1: Insert all equality constraints and fixed bounds into the working set.
        for i in 0..m_h {
            let kind = ConstraintKind::Eq(i as u8);
            let (res, n2) = self.eval_constraint_and_w(prob, kind, &self.d, &mut w);
            let w2_sq: f64 = w[q..n].iter().map(|&v| v * v).sum();

            if !w2_sq.is_finite() {
                return SmallQpOutcome::Fallback;
            }

            if w2_sq <= 1e-22 * n2.max(1e-24) {
                if res.abs() <= 1e-8 * (1.0 + prob.h[i].abs()) {
                    continue;
                }

                return SmallQpOutcome::Infeasible;
            }

            if !self.solve_r_neg(n, q, &w, &mut r_dir) {
                return SmallQpOutcome::Fallback;
            }

            let t = res / w2_sq;

            for col in q..n {
                let scale = t * w[col];
                let j_col = &self.j_mat[col * n..(col + 1) * n];

                for row in 0..n {
                    self.d[row] -= scale * j_col[row];
                }
            }

            for k in 0..q {
                self.u[k] += t * r_dir[k];
            }

            self.u[q] = t;
            self.active[q] = kind;
            self.qr_add_column(n, q, &mut w);
            q += 1;
        }

        for i in 0..n {
            if !self.is_fixed[i] {
                continue;
            }

            let kind = ConstraintKind::Fixed(i as u8);
            let (res, n2) = self.eval_constraint_and_w(prob, kind, &self.d, &mut w);
            let w2_sq: f64 = w[q..n].iter().map(|&v| v * v).sum();

            if !w2_sq.is_finite() {
                return SmallQpOutcome::Fallback;
            }

            if w2_sq <= 1e-22 * n2 {
                if res.abs() <= 1e-8 * (1.0 + prob.d_lower[i].abs()) {
                    continue;
                }

                return SmallQpOutcome::Infeasible;
            }

            if !self.solve_r_neg(n, q, &w, &mut r_dir) {
                return SmallQpOutcome::Fallback;
            }

            let t = res / w2_sq;

            for col in q..n {
                let scale = t * w[col];
                let j_col = &self.j_mat[col * n..(col + 1) * n];

                for row in 0..n {
                    self.d[row] -= scale * j_col[row];
                }
            }

            for k in 0..q {
                self.u[k] += t * r_dir[k];
            }

            self.u[q] = t;
            self.active[q] = kind;
            self.qr_add_column(n, q, &mut w);
            q += 1;
        }

        let m_e = q;

        // Phase 2: Goldfarb–Idnani dual active-set loop over inequalities and box bounds.
        let mut z = [0.0_f64; SMALL_N];

        for _outer in 0..128_usize {
            // Find the most violated inactive inequality / box bound.
            let mut best_kind: Option<ConstraintKind> = None;
            let mut best_score = 0.0_f64;
            let d_inf = self.d[..n].iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            for i in 0..m_g {
                if self.in_active_ineq[i] {
                    continue;
                }

                let row = &prob.jg[i * n..(i + 1) * n];
                let mut viol = prob.g[i];
                let mut n2 = 0.0_f64;

                for j in 0..n {
                    let a_j = row[j];
                    viol += a_j * self.d[j];
                    n2 += a_j * a_j;
                }

                let a_norm = n2.sqrt();
                let tol = 1e-11 * (1.0 + prob.g[i].abs() + a_norm * d_inf);

                if viol > tol {
                    let score = viol / a_norm.max(1.0);

                    if score > best_score {
                        best_score = score;
                        best_kind = Some(ConstraintKind::Ineq(i as u8));
                    }
                }
            }

            for i in 0..n {
                if self.has_l[i] && !self.in_active_lo[i] {
                    let viol = prob.d_lower[i] - self.d[i];
                    let tol = 1e-11 * (1.0 + prob.d_lower[i].abs() + d_inf);

                    if viol > tol && viol > best_score {
                        best_score = viol;
                        best_kind = Some(ConstraintKind::Lower(i as u8));
                    }
                }

                if self.has_u[i] && !self.in_active_hi[i] {
                    let viol = self.d[i] - prob.d_upper[i];
                    let tol = 1e-11 * (1.0 + prob.d_upper[i].abs() + d_inf);

                    if viol > tol && viol > best_score {
                        best_score = viol;
                        best_kind = Some(ConstraintKind::Upper(i as u8));
                    }
                }
            }

            let Some(chosen) = best_kind else {
                // Verify finiteness and unpack exact primal-dual multipliers.
                if !self.d[..n].iter().all(|v| v.is_finite())
                    || !self.u[..q].iter().all(|v| v.is_finite())
                {
                    return SmallQpOutcome::Fallback;
                }

                self.unpack_multipliers(prob, q, save_warm_start);
                return SmallQpOutcome::Optimal;
            };

            // Inner partial/full step loop to insert `chosen` into the active set.
            let mut u_p = 0.0_f64;
            let mut inserted = false;

            for _inner in 0..(n + 8) {
                let (res, n2) = self.eval_constraint_and_w(prob, chosen, &self.d, &mut w);

                if res <= 1e-12 * (1.0 + n2.sqrt() * d_inf) {
                    inserted = true;
                    break;
                }

                if !self.solve_r_neg(n, q, &w, &mut r_dir) {
                    return SmallQpOutcome::Fallback;
                }

                let mut w2_sq = 0.0_f64;
                z[..n].fill(0.0);

                for col in q..n {
                    let wc = w[col];
                    w2_sq += wc * wc;
                    let j_col = &self.j_mat[col * n..(col + 1) * n];

                    for row in 0..n {
                        z[row] -= wc * j_col[row];
                    }
                }

                // Dual blocking step t1 across active inequalities k in m_e..q.
                let mut t1 = f64::INFINITY;
                let mut drop_k = usize::MAX;

                for k in m_e..q {
                    if r_dir[k] < -1e-14 {
                        let ratio = (-self.u[k] / r_dir[k]).max(0.0);

                        if ratio < t1 {
                            t1 = ratio;
                            drop_k = k;
                        }
                    }
                }

                // Primal full step t2 to reach exact satisfaction of `chosen`.
                let t2 = if w2_sq > 1e-22 * n2.max(1e-24) {
                    res / w2_sq
                } else {
                    f64::INFINITY
                };

                let t = t1.min(t2);

                if !t.is_finite() {
                    return SmallQpOutcome::Infeasible;
                }

                if !t2.is_finite() {
                    // Partial dual step only (z == 0); drop blocking inequality.
                    for k in 0..q {
                        self.u[k] += t1 * r_dir[k];
                    }

                    u_p += t1;

                    if drop_k == usize::MAX {
                        return SmallQpOutcome::Infeasible;
                    }

                    self.mark_inactive(self.active[drop_k]);
                    self.qr_drop_column(n, q, drop_k);
                    q -= 1;
                    continue;
                }

                // Advance primal and dual variables by step `t`.
                for row in 0..n {
                    self.d[row] += t * z[row];
                }

                for k in 0..q {
                    self.u[k] += t * r_dir[k];
                }

                u_p += t;

                if t2 <= t1 {
                    // Full step achieved: append `chosen` to the active set.
                    self.u[q] = u_p.max(0.0);
                    self.active[q] = chosen;
                    self.mark_active(chosen);
                    self.qr_add_column(n, q, &mut w);
                    q += 1;
                    inserted = true;
                    break;
                }

                // Partial primal+dual step: drop blocking inequality and continue.
                if drop_k == usize::MAX {
                    return SmallQpOutcome::Fallback;
                }

                self.mark_inactive(self.active[drop_k]);
                self.qr_drop_column(n, q, drop_k);
                q -= 1;
            }

            if !inserted {
                return SmallQpOutcome::Fallback;
            }
        }

        SmallQpOutcome::Fallback
    }

    #[inline]
    fn mark_active(&mut self, kind: ConstraintKind) {
        match kind {
            ConstraintKind::Ineq(i) => self.in_active_ineq[usize::from(i)] = true,
            ConstraintKind::Lower(i) => self.in_active_lo[usize::from(i)] = true,
            ConstraintKind::Upper(i) => self.in_active_hi[usize::from(i)] = true,
            ConstraintKind::Eq(_) | ConstraintKind::Fixed(_) => {}
        }
    }

    #[inline]
    fn mark_inactive(&mut self, kind: ConstraintKind) {
        match kind {
            ConstraintKind::Ineq(i) => self.in_active_ineq[usize::from(i)] = false,
            ConstraintKind::Lower(i) => self.in_active_lo[usize::from(i)] = false,
            ConstraintKind::Upper(i) => self.in_active_hi[usize::from(i)] = false,
            ConstraintKind::Eq(_) | ConstraintKind::Fixed(_) => {}
        }
    }

    #[inline]
    fn unpack_multipliers(&mut self, prob: &SmallQpProblem<'_>, q: usize, save_warm_start: bool) {
        let n = prob.n;
        let m_h = prob.m_h;
        let m_g = prob.m_g;

        self.y_h[..m_h].fill(0.0);
        self.y_g[..m_g].fill(0.0);
        self.z_l[..n].fill(0.0);
        self.z_u[..n].fill(0.0);

        let mut next_prev_len = 0_usize;

        for k in 0..q {
            let uk = self.u[k];

            match self.active[k] {
                ConstraintKind::Eq(i) => self.y_h[usize::from(i)] = uk,
                ConstraintKind::Fixed(i) => {
                    let idx = usize::from(i);

                    if uk >= 0.0 {
                        self.z_u[idx] = uk;
                    } else {
                        self.z_l[idx] = -uk;
                    }
                }
                ConstraintKind::Ineq(i) => {
                    self.y_g[usize::from(i)] = uk.max(0.0);

                    if save_warm_start && uk > 1e-12 && next_prev_len < SMALL_N {
                        self.prev_ineq_active[next_prev_len] = self.active[k];
                        next_prev_len += 1;
                    }
                }
                ConstraintKind::Lower(i) => {
                    self.z_l[usize::from(i)] = uk.max(0.0);

                    if save_warm_start && uk > 1e-12 && next_prev_len < SMALL_N {
                        self.prev_ineq_active[next_prev_len] = self.active[k];
                        next_prev_len += 1;
                    }
                }
                ConstraintKind::Upper(i) => {
                    self.z_u[usize::from(i)] = uk.max(0.0);

                    if save_warm_start && uk > 1e-12 && next_prev_len < SMALL_N {
                        self.prev_ineq_active[next_prev_len] = self.active[k];
                        next_prev_len += 1;
                    }
                }
            }
        }

        if save_warm_start {
            self.prev_ineq_len = next_prev_len;
        }
    }
}

/// Fixed-stack exact-Hessian SPD verifier and equality-manifold
/// augmented-Lagrangian convexifier for `n <= SMALL_N`, `m_h <= SMALL_M`.
pub(super) struct SmallHessianConvexifier {
    eq_inv_n2: [f64; SMALL_M],
    pub(super) h_aug: [f64; SMALL_N * SMALL_N],
    pub(super) c_aug: [f64; SMALL_N],
    pub(super) c_soc: [f64; SMALL_N],
    pub(super) chol_l: [f64; SMALL_N * SMALL_N],
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SmallHessianMode {
    ExactDirect,
    ExactAugmented { gamma: f64 },
    FallbackBfgs,
}

impl SmallHessianConvexifier {
    pub(super) const fn new() -> Self {
        Self {
            eq_inv_n2: [0.0; SMALL_M],
            h_aug: [0.0; SMALL_N * SMALL_N],
            c_aug: [0.0; SMALL_N],
            c_soc: [0.0; SMALL_N],
            chol_l: [0.0; SMALL_N * SMALL_N],
        }
    }

    pub(super) fn prepare(
        &mut self,
        n: usize,
        m_h: usize,
        h_exact: &mut [f64],
        grad: &[f64],
        jh: &[f64],
        h: &[f64],
    ) -> SmallHessianMode {
        const GAMMA_MULTS: [f64; 8] = [0.5, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0, 8192.0];

        let mut h_scale = 1.0_f64;

        for r in 0..n {
            for c in 0..=r {
                let v = 0.5 * (h_exact[r * n + c] + h_exact[c * n + r]);

                if !v.is_finite() {
                    return SmallHessianMode::FallbackBfgs;
                }

                h_exact[r * n + c] = v;
                h_exact[c * n + r] = v;
                h_scale = h_scale.max(v.abs());
            }
        }

        let min_diag = 1e-12 * h_scale;

        if cholesky_lower_small(n, h_exact, &mut self.chol_l, min_diag) {
            return SmallHessianMode::ExactDirect;
        }

        if m_h == 0 {
            return SmallHessianMode::FallbackBfgs;
        }

        let mut any_eq = false;

        for i in 0..m_h {
            let mut n2 = 0.0_f64;

            for j in 0..n {
                let v = jh[i * n + j];
                n2 += v * v;
            }

            if n2 > 1e-24 && n2.is_finite() {
                self.eq_inv_n2[i] = 1.0 / n2;
                any_eq = true;
            } else {
                self.eq_inv_n2[i] = 0.0;
            }
        }

        if !any_eq {
            return SmallHessianMode::FallbackBfgs;
        }

        for &mult in &GAMMA_MULTS {
            let gamma = mult * h_scale;

            for r in 0..n {
                for c in 0..=r {
                    let mut aug = h_exact[r * n + c];

                    for i in 0..m_h {
                        let w = self.eq_inv_n2[i];

                        if w > 0.0 {
                            aug += gamma * w * jh[i * n + r] * jh[i * n + c];
                        }
                    }

                    self.h_aug[r * n + c] = aug;
                    self.h_aug[c * n + r] = aug;
                }
            }

            if cholesky_lower_small(n, &self.h_aug, &mut self.chol_l, min_diag) {
                Self::build_aug_c(
                    &mut self.c_aug[..n],
                    grad,
                    jh,
                    h,
                    &self.eq_inv_n2[..m_h],
                    gamma,
                );
                return SmallHessianMode::ExactAugmented { gamma };
            }
        }

        SmallHessianMode::FallbackBfgs
    }

    fn build_aug_c(
        out: &mut [f64],
        grad: &[f64],
        jh: &[f64],
        h: &[f64],
        eq_inv_n2: &[f64],
        gamma: f64,
    ) {
        let n = grad.len();
        out.copy_from_slice(grad);

        for (i, (&hi, &w)) in h.iter().zip(eq_inv_n2.iter()).enumerate() {
            if w > 0.0 {
                let scale = gamma * w * hi;

                for j in 0..n {
                    out[j] += scale * jh[i * n + j];
                }
            }
        }
    }

    pub(super) fn build_soc_c(&mut self, grad: &[f64], jh: &[f64], h_soc: &[f64], gamma: f64) {
        let n = grad.len();
        let m_h = h_soc.len();
        Self::build_aug_c(
            &mut self.c_soc[..n],
            grad,
            jh,
            h_soc,
            &self.eq_inv_n2[..m_h],
            gamma,
        );
    }

    pub(super) fn unshift_lambda_h(
        &self,
        jh: &[f64],
        h: &[f64],
        d: &[f64],
        gamma: f64,
        lambda_h: &mut [f64],
    ) {
        let n = d.len();
        let m_h = h.len();

        for (i, (&hi, &w)) in h.iter().zip(self.eq_inv_n2[..m_h].iter()).enumerate() {
            if w > 0.0 {
                let mut res = hi;

                for j in 0..n {
                    res += jh[i * n + j] * d[j];
                }

                lambda_h[i] += gamma * w * res;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrained::sqp::ConvexQpWorkspace;

    #[test]
    fn small_qp_matches_general_solver_on_mixed_eq_ineq_box_and_warm_start() {
        // Minimize 0.5 d^T B d + c^T d subject to:
        //   h: d0 + d1 + d2 + d3 - 1.0 = 0
        //   g0: d0 + 2*d1 - 0.5 <= 0
        //   g1: -d2 + d3 - 0.2 <= 0
        //   box: -0.6 <= d_i <= 0.8 (with d3 fixed at 0.25 in second pass)
        let n = 4;
        let b_mat = [
            4.0, 1.0, 0.2, 0.0, //
            1.0, 3.0, 0.3, 0.1, //
            0.2, 0.3, 2.5, -0.2, //
            0.0, 0.1, -0.2, 2.0,
        ];
        let c_vec = [-1.5, -2.0, 0.5, -0.8];
        let jh = [1.0, 1.0, 1.0, 1.0];
        let h = [-1.0];
        let jg = [
            1.0, 2.0, 0.0, 0.0, //
            0.0, 0.0, -1.0, 1.0,
        ];
        let g = [-0.5, -0.2];
        let d_lower = [-0.6, -0.6, -0.6, -0.6];
        let d_upper = [0.8, 0.8, 0.8, 0.8];

        let mut small_ws = SmallQpWorkspace::new();
        let prob = SmallQpProblem {
            n,
            m_h: 1,
            m_g: 2,
            b_mat: &b_mat,
            chol_l: None,
            c_vec: &c_vec,
            jh: &jh,
            h: &h,
            jg: &jg,
            g: &g,
            d_lower: &d_lower,
            d_upper: &d_upper,
        };

        let out_cold = small_ws.solve(prob, true);
        assert_eq!(out_cold, SmallQpOutcome::Optimal);

        let d_cold = [small_ws.d[0], small_ws.d[1], small_ws.d[2], small_ws.d[3]];

        // Re-solve with warm-start active set active -> must hit identical solution.
        let out_warm = small_ws.solve(prob, true);
        assert_eq!(out_warm, SmallQpOutcome::Optimal);

        for i in 0..n {
            assert!((small_ws.d[i] - d_cold[i]).abs() < 1e-13);
        }

        // Cross-check against general gemmstone ConvexQpWorkspace to tight precision.
        let mut gen_ws = ConvexQpWorkspace::new(n, 1, 2);
        let gen_ok = gen_ws
            .solve_convex_qp(&b_mat, &c_vec, &jh, &h, &jg, &g, &d_lower, &d_upper)
            .unwrap();
        assert!(gen_ok);

        for i in 0..n {
            assert!(
                (small_ws.d[i] - gen_ws.d[i]).abs() < 1e-9,
                "primal mismatch at {i}: small={} vs gen={}",
                small_ws.d[i],
                gen_ws.d[i]
            );
        }

        assert!((small_ws.y_h[0] - gen_ws.y_h[0]).abs() < 1e-8);

        for i in 0..2 {
            assert!((small_ws.y_g[i] - gen_ws.y_g[i]).abs() < 1e-8);
        }

        // Now fix variable 3 (d_lower[3] == d_upper[3] == 0.25) and verify parity.
        let d_lower_fix = [-0.6, -0.6, -0.6, 0.25];
        let d_upper_fix = [0.8, 0.8, 0.8, 0.25];
        let prob_fix = SmallQpProblem {
            d_lower: &d_lower_fix,
            d_upper: &d_upper_fix,
            ..prob
        };

        assert_eq!(small_ws.solve(prob_fix, true), SmallQpOutcome::Optimal);
        assert!((small_ws.d[3] - 0.25).abs() < 1e-13);

        let gen_fix_ok = gen_ws
            .solve_convex_qp(&b_mat, &c_vec, &jh, &h, &jg, &g, &d_lower_fix, &d_upper_fix)
            .unwrap();
        assert!(gen_fix_ok);

        for i in 0..n {
            assert!((small_ws.d[i] - gen_ws.d[i]).abs() < 1e-8);
        }
    }

    #[test]
    fn small_qp_detects_infeasible_equalities_and_inequalities() {
        let b_mat = [2.0, 0.0, 0.0, 2.0];
        let c_vec = [0.0, 0.0];
        let d_lower = [-1.0, -1.0];
        let d_upper = [1.0, 1.0];
        let mut ws = SmallQpWorkspace::new();

        // Contradictory equalities: d0 + d1 = 1 and d0 + d1 = -1.
        let jh = [1.0, 1.0, 1.0, 1.0];
        let h = [-1.0, 1.0];
        let prob_eq = SmallQpProblem {
            n: 2,
            m_h: 2,
            m_g: 0,
            b_mat: &b_mat,
            chol_l: None,
            c_vec: &c_vec,
            jh: &jh,
            h: &h,
            jg: &[],
            g: &[],
            d_lower: &d_lower,
            d_upper: &d_upper,
        };

        assert_eq!(ws.solve(prob_eq, false), SmallQpOutcome::Infeasible);

        // Contradictory inequalities: d0 <= -0.5 and -d0 <= -0.5 (d0 >= 0.5).
        let jg = [1.0, 0.0, -1.0, 0.0];
        let g = [0.5, 0.5];
        let prob_ineq = SmallQpProblem {
            n: 2,
            m_h: 0,
            m_g: 2,
            b_mat: &b_mat,
            chol_l: None,
            c_vec: &c_vec,
            jh: &[],
            h: &[],
            jg: &jg,
            g: &g,
            d_lower: &d_lower,
            d_upper: &d_upper,
        };

        assert_eq!(ws.solve(prob_ineq, false), SmallQpOutcome::Infeasible);
    }
}
