//! Modified Ruiz $\ell_\infty$ equilibration for sparse QPs (OSQP-style) and
//! cone-invariant Ruiz equilibration for sparse conic programs (Clarabel-style).
//!
//! All scaling updates operate in place on pre-allocated buffers once initialized.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::cones::ConeSpec;
use crate::csc::CscMatrix;

const MIN_SCALE: f64 = 1e-4;
const MAX_SCALE: f64 = 1e4;
const ZERO_NORM_TOL: f64 = 1e-12;
const ACCUM_MIN_SCALE: f64 = 1e-6;
const ACCUM_MAX_SCALE: f64 = 1e6;

/// Diagonal and objective scaling factors `(D, E, c)` produced by modified Ruiz
/// equilibration:
///
/// $$\bar{P} = c D P D, \qquad \bar{q} = c D q, \qquad \bar{A} = E A D.$$
#[derive(Clone, Debug)]
pub(crate) struct RuizScaling {
    /// Primal column scaling $D = \mathrm{diag}(d_0, \dots, d_{n-1})$.
    pub(crate) d: Vec<f64>,
    /// Inverse primal scaling $D^{-1}$.
    pub(crate) d_inv: Vec<f64>,
    /// Constraint row scaling $E = \mathrm{diag}(e_0, \dots, e_{m-1})$.
    pub(crate) e: Vec<f64>,
    /// Inverse constraint scaling $E^{-1}$.
    pub(crate) e_inv: Vec<f64>,
    /// Scalar objective scaling $c > 0$.
    pub(crate) c: f64,
    /// Inverse objective scaling $c^{-1}$.
    pub(crate) c_inv: f64,
    /// Reusable norm scratch buffers (zero alloc during re-scaling).
    norm_col: Vec<f64>,
    norm_row: Vec<f64>,
}

impl RuizScaling {
    /// Allocate identity scaling factors for a problem of size `(n, m)`.
    pub(crate) fn identity(n: usize, m: usize) -> Self {
        Self {
            d: vec![1.0; n],
            d_inv: vec![1.0; n],
            e: vec![1.0; m],
            e_inv: vec![1.0; m],
            c: 1.0,
            c_inv: 1.0,
            norm_col: vec![0.0; n],
            norm_row: vec![0.0; m],
        }
    }

    /// Reset to identity without allocating.
    pub(crate) fn reset_identity(&mut self) {
        self.d.fill(1.0);
        self.d_inv.fill(1.0);
        self.e.fill(1.0);
        self.e_inv.fill(1.0);
        self.c = 1.0;
        self.c_inv = 1.0;
    }

    /// Run modified Ruiz equilibration for an OSQP-form quadratic program
    /// $\min \frac{1}{2} x^\top P x + q^\top x$ s.t. $l \le A x \le u$.
    ///
    /// Scales `p_scaled`, `q_scaled`, `a_scaled`, `l_scaled`, `u_scaled` in place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn equilibrate_qp(
        &mut self,
        p_scaled: &mut CscMatrix,
        q_scaled: &mut [f64],
        a_scaled: &mut CscMatrix,
        l_scaled: &mut [f64],
        u_scaled: &mut [f64],
        iters: usize,
    ) {
        self.reset_identity();

        if iters == 0 {
            return;
        }

        let n = self.d.len();
        let m = self.e.len();

        // Pre-normalize constrained rows of A so arbitrary row scaling (e.g. 1e-4..1e4)
        // never distorts column scaling of P during the first symmetric Ruiz sweep.
        self.norm_row.fill(0.0);

        for c in 0..n {
            for k in a_scaled.col_ptr()[c]..a_scaled.col_ptr()[c + 1] {
                let r = a_scaled.row_idx()[k];

                if l_scaled[r].is_finite() || u_scaled[r].is_finite() {
                    let a = a_scaled.values()[k].abs();

                    if a > self.norm_row[r] {
                        self.norm_row[r] = a;
                    }
                }
            }
        }

        for i in 0..m {
            let nrm = self.norm_row[i];
            let step = if nrm < ZERO_NORM_TOL {
                1.0
            } else {
                (1.0 / nrm).clamp(ACCUM_MIN_SCALE, ACCUM_MAX_SCALE)
            };
            self.e[i] = step;
            self.norm_row[i] = step;
        }

        self.norm_col.fill(1.0);
        scale_rect_in_place(a_scaled, &self.norm_row, &self.norm_col);

        for _ in 0..iters {
            // 1. Compute infinity norms of columns/rows of [[P, A^T], [A, 0]].
            self.norm_col.fill(0.0);
            self.norm_row.fill(0.0);

            // Upper-triangular symmetric P contributes to both row and col norms.
            for c in 0..n {
                for k in p_scaled.col_ptr()[c]..p_scaled.col_ptr()[c + 1] {
                    let r = p_scaled.row_idx()[k];
                    let a = p_scaled.values()[k].abs();

                    if a > self.norm_col[c] {
                        self.norm_col[c] = a;
                    }

                    if a > self.norm_col[r] {
                        self.norm_col[r] = a;
                    }
                }
            }

            // Constrained rows of A contribute to column norms (0..n) and row norms (0..m).
            for c in 0..n {
                for k in a_scaled.col_ptr()[c]..a_scaled.col_ptr()[c + 1] {
                    let r = a_scaled.row_idx()[k];

                    if !l_scaled[r].is_finite() && !u_scaled[r].is_finite() {
                        continue;
                    }

                    let a = a_scaled.values()[k].abs();

                    if a > self.norm_col[c] {
                        self.norm_col[c] = a;
                    }

                    if a > self.norm_row[r] {
                        self.norm_row[r] = a;
                    }
                }
            }

            // 2. Compute step multipliers delta = 1 / sqrt(norm), clamped safely.
            let mut max_dev = 0.0_f64;

            for j in 0..n {
                let nrm = self.norm_col[j];
                let step = if nrm < ZERO_NORM_TOL {
                    1.0
                } else {
                    (1.0 / nrm.sqrt()).clamp(MIN_SCALE, MAX_SCALE)
                };
                let next_d = (self.d[j] * step).clamp(ACCUM_MIN_SCALE, ACCUM_MAX_SCALE);
                let eff_step = next_d / self.d[j];
                self.d[j] = next_d;
                self.norm_col[j] = eff_step;
                max_dev = max_dev.max((1.0 - eff_step).abs());
            }

            for i in 0..m {
                let nrm = self.norm_row[i];
                let step = if nrm < ZERO_NORM_TOL {
                    1.0
                } else {
                    (1.0 / nrm.sqrt()).clamp(MIN_SCALE, MAX_SCALE)
                };
                let next_e = (self.e[i] * step).clamp(ACCUM_MIN_SCALE, ACCUM_MAX_SCALE);
                let eff_step = next_e / self.e[i];
                self.e[i] = next_e;
                self.norm_row[i] = eff_step;
                max_dev = max_dev.max((1.0 - eff_step).abs());
            }

            // 3. Apply incremental diagonal scaling to P, A, q.
            scale_sym_upper_in_place(p_scaled, &self.norm_col, 1.0);
            scale_rect_in_place(a_scaled, &self.norm_row, &self.norm_col);

            for (qj, &sj) in q_scaled.iter_mut().zip(self.norm_col.iter()) {
                *qj *= sj;
            }

            // 4. Objective cost scaling c (OSQP Section 5.1).
            let c_step = compute_cost_step(p_scaled, q_scaled, &mut self.norm_col);
            let next_c = (self.c * c_step).clamp(ACCUM_MIN_SCALE, ACCUM_MAX_SCALE);
            let eff_c = next_c / self.c;
            self.c = next_c;

            if (eff_c - 1.0).abs() > 1e-12 {
                for v in p_scaled.values_mut() {
                    *v *= eff_c;
                }

                for qj in q_scaled.iter_mut() {
                    *qj *= eff_c;
                }

                max_dev = max_dev.max((1.0 - eff_c).abs());
            }

            if max_dev < 1e-3 {
                break;
            }
        }

        // Finalize inverses and scale bounds once.
        self.refresh_inverses();

        for i in 0..m {
            let ei = self.e[i];

            if l_scaled[i].is_finite() {
                l_scaled[i] *= ei;
            }

            if u_scaled[i].is_finite() {
                u_scaled[i] *= ei;
            }
        }
    }

    /// Run cone-invariant Ruiz equilibration for a conic program
    /// $\min \frac{1}{2} x^\top P x + q^\top x$ s.t. $A x + s = b$, $s \in \mathcal{K}$.
    ///
    /// Preserves cone invariance strictly by assigning a single uniform positive
    /// scalar to every `SecondOrder`, `PsdTriangle`, and `Exponential` cone block.
    pub(crate) fn equilibrate_conic(
        &mut self,
        p_scaled: &mut CscMatrix,
        q_scaled: &mut [f64],
        a_scaled: &mut CscMatrix,
        b_scaled: &mut [f64],
        cones: &[ConeSpec],
        iters: usize,
    ) {
        self.reset_identity();

        if iters == 0 {
            return;
        }

        let n = self.d.len();
        let m = self.e.len();

        for _ in 0..iters {
            self.norm_col.fill(0.0);
            self.norm_row.fill(0.0);

            for c in 0..n {
                for k in p_scaled.col_ptr()[c]..p_scaled.col_ptr()[c + 1] {
                    let r = p_scaled.row_idx()[k];
                    let a = p_scaled.values()[k].abs();

                    if a > self.norm_col[c] {
                        self.norm_col[c] = a;
                    }

                    if a > self.norm_col[r] {
                        self.norm_col[r] = a;
                    }
                }
            }

            for c in 0..n {
                for k in a_scaled.col_ptr()[c]..a_scaled.col_ptr()[c + 1] {
                    let r = a_scaled.row_idx()[k];
                    let a = a_scaled.values()[k].abs();

                    if a > self.norm_col[c] {
                        self.norm_col[c] = a;
                    }

                    if a > self.norm_row[r] {
                        self.norm_row[r] = a;
                    }
                }
            }

            // Enforce cone-invariant uniform row norm across non-separable cones.
            let mut row_off = 0_usize;

            for &cone in cones {
                let cdim = cone.dim();

                match cone {
                    ConeSpec::Zero(_) | ConeSpec::Nonnegative(_) => {}
                    ConeSpec::SecondOrder(_) | ConeSpec::PsdTriangle(_) | ConeSpec::Exponential => {
                        let mut sum = 0.0_f64;
                        let mut max_v = 0.0_f64;

                        for &v in &self.norm_row[row_off..(row_off + cdim)] {
                            sum += v;
                            max_v = max_v.max(v);
                        }

                        // Clarabel uses mean of row infinity norms across each symmetric/exp cone.
                        let avg = if cdim > 0 { sum / (cdim as f64) } else { 0.0 };
                        let cone_norm = if avg >= MIN_SCALE { avg } else { max_v };

                        self.norm_row[row_off..(row_off + cdim)].fill(cone_norm);
                    }
                }

                row_off += cdim;
            }

            let mut max_dev = 0.0_f64;

            for j in 0..n {
                let nrm = self.norm_col[j];
                let step = if nrm < ZERO_NORM_TOL {
                    1.0
                } else {
                    (1.0 / nrm.sqrt()).clamp(MIN_SCALE, MAX_SCALE)
                };
                let next_d = (self.d[j] * step).clamp(ACCUM_MIN_SCALE, ACCUM_MAX_SCALE);
                let eff_step = next_d / self.d[j];
                self.d[j] = next_d;
                self.norm_col[j] = eff_step;
                max_dev = max_dev.max((1.0 - eff_step).abs());
            }

            for i in 0..m {
                let nrm = self.norm_row[i];
                let step = if nrm < ZERO_NORM_TOL {
                    1.0
                } else {
                    (1.0 / nrm.sqrt()).clamp(MIN_SCALE, MAX_SCALE)
                };
                let next_e = (self.e[i] * step).clamp(ACCUM_MIN_SCALE, ACCUM_MAX_SCALE);
                let eff_step = next_e / self.e[i];
                self.e[i] = next_e;
                self.norm_row[i] = eff_step;
                max_dev = max_dev.max((1.0 - eff_step).abs());
            }

            scale_sym_upper_in_place(p_scaled, &self.norm_col, 1.0);
            scale_rect_in_place(a_scaled, &self.norm_row, &self.norm_col);

            for (qj, &sj) in q_scaled.iter_mut().zip(self.norm_col.iter()) {
                *qj *= sj;
            }

            for (bi, &si) in b_scaled.iter_mut().zip(self.norm_row.iter()) {
                *bi *= si;
            }

            // Objective cost scaling c (Clarabel: mean column norm of P combined with ||q||_inf).
            let c_step = compute_cost_step(p_scaled, q_scaled, &mut self.norm_col);
            let next_c = (self.c * c_step).clamp(ACCUM_MIN_SCALE, ACCUM_MAX_SCALE);
            let eff_c = next_c / self.c;
            self.c = next_c;

            if (eff_c - 1.0).abs() > 1e-12 {
                for v in p_scaled.values_mut() {
                    *v *= eff_c;
                }

                for qj in q_scaled.iter_mut() {
                    *qj *= eff_c;
                }

                max_dev = max_dev.max((1.0 - eff_c).abs());
            }

            if max_dev < 1e-3 {
                break;
            }
        }

        self.refresh_inverses();
    }

    /// Re-scale raw `p_raw` values into `p_scaled` using the cached `(D, c)` with
    /// zero allocations.
    pub(crate) fn apply_p_values(&self, p_raw: &[f64], p_scaled: &mut CscMatrix) {
        let n = p_scaled.ncols();
        let c_scale = self.c;
        let d = &self.d;

        for (c, &dc_base) in d.iter().enumerate().take(n) {
            let start = p_scaled.col_ptr()[c];
            let end = p_scaled.col_ptr()[c + 1];
            let dc = dc_base * c_scale;

            for (k, &raw) in p_raw.iter().enumerate().take(end).skip(start) {
                let r = p_scaled.row_idx()[k];
                p_scaled.values_mut()[k] = raw * d[r] * dc;
            }
        }
    }

    /// Re-scale raw `a_raw` values into `a_scaled` using the cached `(E, D)` with
    /// zero allocations.
    pub(crate) fn apply_a_values(&self, a_raw: &[f64], a_scaled: &mut CscMatrix) {
        let n = a_scaled.ncols();
        let d = &self.d;
        let e = &self.e;

        for (c, &dc) in d.iter().enumerate().take(n) {
            let start = a_scaled.col_ptr()[c];
            let end = a_scaled.col_ptr()[c + 1];

            for (k, &raw) in a_raw.iter().enumerate().take(end).skip(start) {
                let r = a_scaled.row_idx()[k];
                a_scaled.values_mut()[k] = raw * e[r] * dc;
            }
        }
    }

    fn refresh_inverses(&mut self) {
        for (inv, &v) in self.d_inv.iter_mut().zip(self.d.iter()) {
            *inv = 1.0 / v;
        }

        for (inv, &v) in self.e_inv.iter_mut().zip(self.e.iter()) {
            *inv = 1.0 / v;
        }

        self.c_inv = 1.0 / self.c;
    }
}

fn scale_sym_upper_in_place(p: &mut CscMatrix, col_scale: &[f64], c_scale: f64) {
    let n = p.ncols();

    for c in 0..n {
        let start = p.col_ptr()[c];
        let end = p.col_ptr()[c + 1];
        let dc = col_scale[c] * c_scale;

        for k in start..end {
            let r = p.row_idx()[k];
            p.values_mut()[k] *= col_scale[r] * dc;
        }
    }
}

fn scale_rect_in_place(a: &mut CscMatrix, row_scale: &[f64], col_scale: &[f64]) {
    let n = a.ncols();

    for (c, &dc) in col_scale.iter().enumerate().take(n) {
        let start = a.col_ptr()[c];
        let end = a.col_ptr()[c + 1];

        for k in start..end {
            let r = a.row_idx()[k];
            a.values_mut()[k] *= row_scale[r] * dc;
        }
    }
}

fn compute_cost_step(p: &CscMatrix, q: &[f64], col_norms: &mut [f64]) -> f64 {
    let n = p.ncols();
    col_norms.fill(0.0);

    for c in 0..n {
        for k in p.col_ptr()[c]..p.col_ptr()[c + 1] {
            let r = p.row_idx()[k];
            let a = p.values()[k].abs();

            if a > col_norms[c] {
                col_norms[c] = a;
            }

            if a > col_norms[r] {
                col_norms[r] = a;
            }
        }
    }

    let mut sum_p = 0.0_f64;
    let mut nz_cols = 0_usize;

    for &v in col_norms.iter() {
        if v >= ZERO_NORM_TOL {
            sum_p += v;
            nz_cols += 1;
        }
    }

    let mean_p = if nz_cols > 0 {
        sum_p / (nz_cols as f64)
    } else {
        0.0
    };
    let max_q = q.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    // Keep mean nonzero column norm of P at O(1) for QPs so large linear terms q never crush P
    // and zero columns of P never cause runaway cost scaling; fall back to ||q||_inf for LPs.
    let gamma = if nz_cols > 0 { mean_p } else { max_q };

    if gamma < ZERO_NORM_TOL {
        1.0
    } else {
        (1.0 / gamma).clamp(MIN_SCALE, MAX_SCALE)
    }
}
