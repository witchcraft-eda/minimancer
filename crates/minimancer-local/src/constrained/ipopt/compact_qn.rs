//! Zero-allocation Byrd–Nocedal–Schnabel compact Limited-Memory BFGS and
//! Limited-Memory SR1 Hessian representations for bordered sparse KKT solves.
//!
//! Represents the quasi-Newton Lagrangian Hessian approximation as:
//! $$B_k = \sigma_k I - W_k M_k^{-1} W_k^\top$$
//! where:
//! - **L-BFGS** (`border_dim = 2 * l`):
//!   $W_k = \begin{bmatrix} Y_k & \sigma_k S_k \end{bmatrix} \in \mathbb{R}^{n \times 2l}$,
//!   $M_k = \begin{bmatrix} -D_k & L_k^\top \\ L_k & \sigma_k S_k^\top S_k \end{bmatrix} \in \mathbb{R}^{2l \times 2l}$
//!   with exact inertia $(l, l, 0)$ whenever all stored pairs satisfy $s_i^\top y_i > 0$.
//! - **L-SR1** (`border_dim = l`):
//!   $W_k = Y_k - \sigma_k S_k \in \mathbb{R}^{n \times l}$,
//!   $M_k = -(D_k + L_k + L_k^\top - \sigma_k S_k^\top S_k) \in \mathbb{R}^{l \times l}$
//!   (symmetric indefinite, exact inertia $(p_M, q_M, 0)$ computed in $O(l^3)$).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::newton_cg::jacobi_symmetric_eigen_small;

/// Compact limited-memory quasi-Newton family embedded in the bordered KKT system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CompactQnKind {
    /// Positive-definite compact L-BFGS with $O(m \cdot n)$ Powell damping.
    Lbfgs,
    /// Indefinite compact L-SR1 capturing exact negative curvature.
    Lsr1,
}

/// Borrowed active compact representation $B_k = \sigma_k I - W_k M_k^{-1} W_k^\top$.
#[derive(Clone, Copy)]
pub(super) struct CompactBorderView<'a> {
    /// Diagonal shift $\sigma_k > 0$.
    pub(super) sigma: f64,
    /// Active border dimension `b` (`0..=max_border`).
    pub(super) border_dim: usize,
    /// Column-major border matrix $W_k \in \mathbb{R}^{n \times b}$ (`len >= b * n`).
    pub(super) w_cols: &'a [f64],
    /// Row-major symmetric matrix $M_k \in \mathbb{R}^{b \times b}$ (`len >= b * b`).
    pub(super) m_mat: &'a [f64],
    /// Exact positive eigenvalue count of $M_k$.
    pub(super) m_pos: usize,
    /// Exact negative eigenvalue count of $M_k$.
    pub(super) m_neg: usize,
}

/// Zero-allocation compact L-BFGS / L-SR1 state storing $O(m \cdot n)$ history
/// and bordered KKT matrices.
pub(super) struct CompactQuasiNewton {
    n: usize,
    memory: usize,
    kind: CompactQnKind,
    cur_m: usize,
    sigma: f64,
    // Packed O(m * n) history of curvature pairs.
    s_hist: Vec<f64>,
    y_hist: Vec<f64>,
    // Incrementally maintained m x m Gram matrices S^T S and S^T Y.
    ss_mat: Vec<f64>,
    sy_mat: Vec<f64>,
    // Pre-allocated assembled border buffers W (max_border * n) and M (max_border * max_border).
    max_border: usize,
    w_cols: Vec<f64>,
    m_mat: Vec<f64>,
    // Small O(max_border^2) eigen/inversion scratch for exact M inertia and B*s matvec.
    m_work: Vec<f64>,
    m_u: Vec<f64>,
    m_eigvals: Vec<f64>,
    m_inv: Vec<f64>,
    wt_v: Vec<f64>,
    m_inv_wt_v: Vec<f64>,
    // Scratch for Powell damping / SR1 safeguard (zero allocs in warm loop!).
    bs_scratch: Vec<f64>,
    y_damped: Vec<f64>,
    // Active assembled state.
    active_border: usize,
    m_pos: usize,
    m_neg: usize,
}

impl CompactQuasiNewton {
    pub(super) fn new(n: usize, memory: usize, kind: CompactQnKind) -> Self {
        let mem = memory.max(1);
        let max_border = match kind {
            CompactQnKind::Lbfgs => 2 * mem,
            CompactQnKind::Lsr1 => mem,
        };
        let b2 = max_border * max_border;

        Self {
            n,
            memory: mem,
            kind,
            cur_m: 0,
            sigma: 1.0,
            s_hist: vec![0.0_f64; mem * n],
            y_hist: vec![0.0_f64; mem * n],
            ss_mat: vec![0.0_f64; mem * mem],
            sy_mat: vec![0.0_f64; mem * mem],
            max_border,
            w_cols: vec![0.0_f64; max_border * n],
            m_mat: vec![0.0_f64; b2],
            m_work: vec![0.0_f64; b2],
            m_u: vec![0.0_f64; b2],
            m_eigvals: vec![0.0_f64; max_border],
            m_inv: vec![0.0_f64; b2],
            wt_v: vec![0.0_f64; max_border],
            m_inv_wt_v: vec![0.0_f64; max_border],
            bs_scratch: vec![0.0_f64; n],
            y_damped: vec![0.0_f64; n],
            active_border: 0,
            m_pos: 0,
            m_neg: 0,
        }
    }

    /// Maximum possible border dimension (`2 * memory` for L-BFGS, `memory` for L-SR1).
    #[inline]
    pub(super) const fn max_border(&self) -> usize {
        self.max_border
    }

    /// Reset all stored curvature pairs and restore $B_k = I$ with zero allocations.
    pub(super) fn reset(&mut self) {
        self.cur_m = 0;
        self.sigma = 1.0;
        self.active_border = 0;
        self.m_pos = 0;
        self.m_neg = 0;
    }

    /// Return the current assembled compact border representation $B_k = \sigma_k I - W_k M_k^{-1} W_k^\top$.
    #[inline]
    pub(super) fn border_view(&self) -> CompactBorderView<'_> {
        CompactBorderView {
            sigma: self.sigma,
            border_dim: self.active_border,
            w_cols: &self.w_cols,
            m_mat: &self.m_mat,
            m_pos: self.m_pos,
            m_neg: self.m_neg,
        }
    }

    /// Update the compact representation with a new secant pair `(s, y)` in
    /// $O(m \cdot n + m^3)$ flops and **zero heap allocations**.
    pub(super) fn update(&mut self, s: &[f64], y: &[f64]) {
        let n = self.n;
        let ss = dot(s, s);

        if !ss.is_finite() || ss <= 1e-24 {
            return;
        }

        // Compute B_k * s into `self.bs_scratch` in O(m * n).
        self.apply_matvec_into_bs_scratch(s);

        match self.kind {
            CompactQnKind::Lbfgs => {
                let s_bs = dot(s, &self.bs_scratch);
                let s_y = dot(s, y);

                if !s_bs.is_finite() || s_bs <= 1e-20 || !s_y.is_finite() {
                    return;
                }

                // Powell damping ensuring s^T y_hat >= 0.2 * s^T B s > 0!
                let theta = if s_y >= 0.2 * s_bs {
                    1.0
                } else {
                    let denom = s_bs - s_y;

                    if denom.abs() <= 1e-20 {
                        return;
                    }

                    (0.8 * s_bs / denom).clamp(0.0, 1.0)
                };

                let mut sy_hat = 0.0_f64;
                let mut yy_hat = 0.0_f64;

                for i in 0..n {
                    let yi = theta * y[i] + (1.0 - theta) * self.bs_scratch[i];
                    self.y_damped[i] = yi;
                    sy_hat += s[i] * yi;
                    yy_hat += yi * yi;
                }

                if !sy_hat.is_finite() || sy_hat <= 1e-18 * (ss * yy_hat).sqrt().max(1e-24) {
                    return;
                }

                self.push_pair(s, true, sy_hat, ss);
                self.sigma = (yy_hat / sy_hat).clamp(1e-6, 1e6);
                self.rebuild_border_lbfgs();
            }
            CompactQnKind::Lsr1 => {
                let mut resid_sq = 0.0_f64;
                let mut s_dot_r = 0.0_f64;
                let mut sy = 0.0_f64;
                let mut yy = 0.0_f64;

                for i in 0..n {
                    let ri = y[i] - self.bs_scratch[i];
                    resid_sq += ri * ri;
                    s_dot_r += s[i] * ri;
                    sy += s[i] * y[i];
                    yy += y[i] * y[i];
                }

                let lhs = s_dot_r.abs();
                let rhs = 1e-8 * ss.sqrt() * resid_sq.sqrt();

                if !lhs.is_finite() || lhs < rhs || lhs <= 1e-24 {
                    return;
                }

                self.push_pair(s, false, sy, ss);
                // Store raw `y` into the newly pushed slot.
                let last_off = (self.cur_m - 1) * n;
                self.y_hist[last_off..last_off + n].copy_from_slice(y);
                self.recompute_last_y_dots();

                if sy > 1e-12 * (ss * yy).sqrt().max(1e-30) {
                    self.sigma = (yy / sy).clamp(1e-4, 1e6);
                } else if sy < -1e-12 * (ss * yy).sqrt().max(1e-30) {
                    self.sigma = (yy / sy.abs()).clamp(1e-2, 1e5);
                }

                self.rebuild_border_lsr1();
            }
        }
    }

    fn apply_matvec_into_bs_scratch(&mut self, v: &[f64]) {
        let n = self.n;
        let b = self.active_border;

        for i in 0..n {
            self.bs_scratch[i] = self.sigma * v[i];
        }

        if b == 0 {
            return;
        }

        // wt_v = W^T v.
        for col in 0..b {
            let off = col * n;
            self.wt_v[col] = dot(&self.w_cols[off..off + n], v);
        }

        // m_inv_wt_v = M^{-1} (W^T v).
        for i in 0..b {
            let mut acc = 0.0_f64;

            for j in 0..b {
                acc += self.m_inv[i * b + j] * self.wt_v[j];
            }

            self.m_inv_wt_v[i] = acc;
        }

        // B v = sigma * v - W * (M^{-1} W^T v).
        for col in 0..b {
            let off = col * n;
            let c = self.m_inv_wt_v[col];

            for i in 0..n {
                self.bs_scratch[i] -= c * self.w_cols[off + i];
            }
        }
    }

    fn push_pair(&mut self, s: &[f64], copy_damped_y: bool, sy: f64, ss: f64) {
        let n = self.n;
        let cap = self.memory;

        if self.cur_m == cap {
            self.s_hist.copy_within(n..(cap * n), 0);
            self.y_hist.copy_within(n..(cap * n), 0);

            for i in 0..(cap - 1) {
                let src = (i + 1) * cap;
                let dst = i * cap;

                for j in 0..(cap - 1) {
                    self.ss_mat[dst + j] = self.ss_mat[src + j + 1];
                    self.sy_mat[dst + j] = self.sy_mat[src + j + 1];
                }
            }

            self.cur_m -= 1;
        }

        let slot = self.cur_m;
        let off = slot * n;
        self.s_hist[off..off + n].copy_from_slice(s);

        if copy_damped_y {
            self.y_hist[off..off + n].copy_from_slice(&self.y_damped[..n]);
        }

        self.cur_m += 1;

        let s_new = &self.s_hist[off..off + n];
        let y_new = &self.y_hist[off..off + n];

        for i in 0..slot {
            let si = &self.s_hist[i * n..(i + 1) * n];
            let yi = &self.y_hist[i * n..(i + 1) * n];
            let s_dot = dot(si, s_new);
            self.ss_mat[i * cap + slot] = s_dot;
            self.ss_mat[slot * cap + i] = s_dot;

            if copy_damped_y {
                self.sy_mat[i * cap + slot] = dot(si, y_new);
                self.sy_mat[slot * cap + i] = dot(s_new, yi);
            }
        }

        self.ss_mat[slot * cap + slot] = ss;
        self.sy_mat[slot * cap + slot] = sy;
    }

    fn recompute_last_y_dots(&mut self) {
        let n = self.n;
        let cap = self.memory;
        let slot = self.cur_m - 1;
        let off = slot * n;
        let s_new = &self.s_hist[off..off + n];
        let y_new = &self.y_hist[off..off + n];

        for i in 0..slot {
            let si = &self.s_hist[i * n..(i + 1) * n];
            let yi = &self.y_hist[i * n..(i + 1) * n];
            self.sy_mat[i * cap + slot] = dot(si, y_new);
            self.sy_mat[slot * cap + i] = dot(s_new, yi);
        }

        self.sy_mat[slot * cap + slot] = dot(s_new, y_new);
    }

    fn rebuild_border_lbfgs(&mut self) {
        let n = self.n;
        let l = self.cur_m;
        let cap = self.memory;

        if l == 0 {
            self.active_border = 0;
            self.m_pos = 0;
            self.m_neg = 0;
            return;
        }

        let b = 2 * l;

        // W = [Y_k, sigma * S_k] in column-major order (2l columns of length n).
        for col in 0..l {
            let src = col * n;
            let dst_y = col * n;
            let dst_s = (l + col) * n;

            self.w_cols[dst_y..dst_y + n].copy_from_slice(&self.y_hist[src..src + n]);

            for i in 0..n {
                self.w_cols[dst_s + i] = self.sigma * self.s_hist[src + i];
            }
        }

        // M = [ -D_k, L_k^T ; L_k, sigma * S_k^T S_k ] (symmetric 2l x 2l).
        self.m_mat[..b * b].fill(0.0);

        for i in 0..l {
            self.m_mat[i * b + i] = -self.sy_mat[i * cap + i];

            for j in 0..i {
                let lij = self.sy_mat[i * cap + j];
                // L_k sits in bottom-left block (l + i, j); L_k^T in top-right (j, l + i).
                self.m_mat[(l + i) * b + j] = lij;
                self.m_mat[j * b + (l + i)] = lij;
            }

            for j in 0..=i {
                let v = self.sigma * self.ss_mat[i * cap + j];
                self.m_mat[(l + i) * b + (l + j)] = v;
                self.m_mat[(l + j) * b + (l + i)] = v;
            }
        }

        // Compute M^{-1} and exact inertia via Jacobi eigendecomposition.
        if !self.factor_and_invert_m(b) {
            // Numerically singular history: reset cleanly to sigma * I.
            self.reset();
            return;
        }

        self.active_border = b;
    }

    fn rebuild_border_lsr1(&mut self) {
        let n = self.n;
        let cap = self.memory;

        while self.cur_m > 0 {
            let l = self.cur_m;
            let mut ok = false;

            for shift_try in 0..4 {
                if shift_try > 0 {
                    self.sigma = (self.sigma * 1.37).clamp(1e-4, 1e6);
                }

                // M_border = -(D_k + L_k + L_k^T - sigma * S_k^T S_k) so B_k = sigma I - W M_border^{-1} W^T.
                for i in 0..l {
                    for j in 0..=i {
                        let m_sr1 =
                            self.sy_mat[i * cap + j] - self.sigma * self.ss_mat[i * cap + j];
                        let val = -m_sr1;
                        self.m_mat[i * l + j] = val;
                        self.m_mat[j * l + i] = val;
                    }
                }

                if self.factor_and_invert_m(l) {
                    // Assemble W = Y_k - sigma * S_k (l columns of length n).
                    for col in 0..l {
                        let off = col * n;

                        for i in 0..n {
                            self.w_cols[off + i] =
                                self.y_hist[off + i] - self.sigma * self.s_hist[off + i];
                        }
                    }

                    self.active_border = l;
                    ok = true;
                    break;
                }
            }

            if ok {
                return;
            }

            // Drop oldest pair if M_k stays ill-conditioned.
            if self.cur_m > 1 {
                self.s_hist.copy_within(n..(self.cur_m * n), 0);
                self.y_hist.copy_within(n..(self.cur_m * n), 0);

                for i in 0..(self.cur_m - 1) {
                    let src = (i + 1) * cap;
                    let dst = i * cap;

                    for j in 0..(self.cur_m - 1) {
                        self.ss_mat[dst + j] = self.ss_mat[src + j + 1];
                        self.sy_mat[dst + j] = self.sy_mat[src + j + 1];
                    }
                }

                self.cur_m -= 1;
            } else {
                self.reset();
                return;
            }
        }

        self.active_border = 0;
        self.m_pos = 0;
        self.m_neg = 0;
    }

    fn factor_and_invert_m(&mut self, b: usize) -> bool {
        self.m_work[..b * b].copy_from_slice(&self.m_mat[..b * b]);
        jacobi_symmetric_eigen_small(
            b,
            &mut self.m_work[..b * b],
            &mut self.m_u[..b * b],
            &mut self.m_eigvals[..b],
        );

        let max_ev = self.m_eigvals[..b]
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if !max_ev.is_finite() || max_ev <= 1e-24 {
            return false;
        }

        let thresh = 1e-11 * max_ev;
        let mut pos = 0_usize;
        let mut neg = 0_usize;

        for &ev in &self.m_eigvals[..b] {
            if !ev.is_finite() || ev.abs() <= thresh {
                return false;
            }

            if ev > 0.0 {
                pos += 1;
            } else {
                neg += 1;
            }
        }

        for r in 0..b {
            for c in 0..=r {
                let mut acc = 0.0_f64;

                for k in 0..b {
                    acc += self.m_u[r * b + k] * self.m_u[c * b + k] / self.m_eigvals[k];
                }

                self.m_inv[r * b + c] = acc;
                self.m_inv[c * b + r] = acc;
            }
        }

        self.m_pos = pos;
        self.m_neg = neg;

        true
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;

    for (&ai, &bi) in a.iter().zip(b.iter()) {
        s += ai * bi;
    }

    s
}
