//! Cached, warm-started sparse [`AdmmQpWorkspace`] integration for
//! [`super::SqpSolver`] — accelerating medium/large dense SQP subproblems
//! (both primary and elastic-mode fallback) and providing an $O(\text{nnz})$
//! sparse SQP entry point ([`super::SqpSolver::solve_sparse`]) for
//! [`SparseConstrainedProblem`].

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_conic::{AdmmQpOptions, AdmmQpProblem, AdmmQpStatus, AdmmQpWorkspace, CscMatrix};
use minimancer_core::{
    Bounds, Error, NoStop, Result, SparseConstrainedProblem, StopSignal, TerminationReason,
};

use super::sqp::{SqpOptions, sqp_violation_l1};
use super::{ConstrainedResult, validate_x0};

/// Threshold above which [`SqpQpBackend::Auto`] routes [`super::SqpSolver::solve`]
/// subproblems through the cached, warm-started sparse [`AdmmQpWorkspace`].
pub(super) const AUTO_ADMM_DIM_THRESHOLD: usize = 48;

/// QP subproblem solver backend selected by [`super::SqpSolver`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SqpQpBackend {
    /// Automatic selection: stack active-set for small problems (`n <= 16, m <= 32`),
    /// dense `PivotedLdlt` interior-point for small-medium problems (`<= 48`),
    /// and cached warm-started [`AdmmQpWorkspace`] for larger problems (`> 48`).
    #[default]
    Auto,
    /// Always use the dense `PivotedLdlt` Mehrotra interior-point QP solver
    /// (for problems outside the small-`N` stack fast path).
    DenseIp,
    /// Always use the cached, warm-started sparse [`AdmmQpWorkspace`] (OSQP-style
    /// ADMM with KKT active-set polish) for both primary and elastic QP subproblems.
    Admm,
}

fn sqp_admm_options(tight_tol: f64) -> AdmmQpOptions {
    let eps = tight_tol.clamp(1e-10, 1e-6);

    AdmmQpOptions {
        eps_abs: eps,
        eps_rel: eps,
        max_iterations: 2500,
        rho: 0.1,
        sigma: 1e-6,
        alpha: 1.6,
        adaptive_rho: true,
        adaptive_rho_interval: 25,
        adaptive_rho_tolerance: 5.0,
        check_termination: 25,
        scaling_iters: 10,
        polish: true,
        polish_refine_iters: 6,
        polish_delta: 1e-5,
        warm_start: true,
        ..AdmmQpOptions::default()
    }
}

/// Cached, warm-started [`AdmmQpWorkspace`] adapter for dense-interface
/// [`super::SqpSolver::solve`] subproblems.
///
/// Automatically extracts sparse structure when exact Hessians / Jacobians
/// contain structural zeros, reuses the symbolic factorization across SQP
/// iterations via `update_values` whenever the nonzero support stays within the
/// cached pattern, and performs zero-refactorization solves on SOC updates.
pub(super) struct AdmmDenseQpCache {
    n: usize,
    m_h: usize,
    m_g: usize,
    kkt_tol: f64,
    ws: Option<AdmmQpWorkspace>,
    /// Cached upper-triangular `(row, col)` pattern of `P` (exact CSC order).
    p_rc: Vec<(usize, usize)>,
    p_vals: Vec<f64>,
    /// Cached `(row, col)` pattern of `A` (`[J_h; J_g; I_n]`, exact CSC order).
    a_rc: Vec<(usize, usize)>,
    a_vals: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// Lazily-initialized cached elastic-mode ADMM QP workspace.
    elastic_ws: Option<AdmmQpWorkspace>,
    elastic_p_rc: Vec<(usize, usize)>,
    elastic_p_vals: Vec<f64>,
    elastic_a_rc: Vec<(usize, usize)>,
    elastic_a_vals: Vec<f64>,
    elastic_q: Vec<f64>,
    elastic_lower: Vec<f64>,
    elastic_upper: Vec<f64>,
    /// Output buffers matching `ConvexQpWorkspace` layout.
    pub(super) d: Vec<f64>,
    pub(super) y_h: Vec<f64>,
    pub(super) y_g: Vec<f64>,
    pub(super) z_l: Vec<f64>,
    pub(super) z_u: Vec<f64>,
}

impl AdmmDenseQpCache {
    pub(super) fn new(n: usize, m_h: usize, m_g: usize, kkt_tol: f64) -> Self {
        let m_tot = m_h + m_g + n;

        Self {
            n,
            m_h,
            m_g,
            kkt_tol,
            ws: None,
            p_rc: Vec::new(),
            p_vals: Vec::new(),
            a_rc: Vec::new(),
            a_vals: Vec::new(),
            lower: vec![0.0; m_tot],
            upper: vec![0.0; m_tot],
            elastic_ws: None,
            elastic_p_rc: Vec::new(),
            elastic_p_vals: Vec::new(),
            elastic_a_rc: Vec::new(),
            elastic_a_vals: Vec::new(),
            elastic_q: Vec::new(),
            elastic_lower: Vec::new(),
            elastic_upper: Vec::new(),
            d: vec![0.0; n],
            y_h: vec![0.0; m_h],
            y_g: vec![0.0; m_g],
            z_l: vec![0.0; n],
            z_u: vec![0.0; n],
        }
    }

    /// Solve the primary convex SQP subproblem via cached, warm-started ADMM.
    ///
    /// When `same_matrices` is `true` (e.g., Second-Order Correction step),
    /// skips `update_values` completely so zero KKT refactorizations occur!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_primary(
        &mut self,
        b_mat: &[f64],
        c_vec: &[f64],
        jh: &[f64],
        h: &[f64],
        jg: &[f64],
        g: &[f64],
        d_lower: &[f64],
        d_upper: &[f64],
        same_matrices: bool,
    ) -> Result<bool> {
        let n = self.n;
        let m_h = self.m_h;
        let m_g = self.m_g;
        let m_tot = m_h + m_g + n;

        for i in 0..m_h {
            self.lower[i] = -h[i];
            self.upper[i] = -h[i];
        }

        for i in 0..m_g {
            self.lower[m_h + i] = f64::NEG_INFINITY;
            self.upper[m_h + i] = -g[i];
        }

        for j in 0..n {
            self.lower[m_h + m_g + j] = d_lower[j];
            self.upper[m_h + m_g + j] = d_upper[j];
        }

        let need_rebuild = if same_matrices && self.ws.is_some() {
            false
        } else if self.ws.is_none() {
            true
        } else {
            !self.dense_fits_cached_pattern(b_mat, jh, jg)
        };

        if need_rebuild {
            self.rebuild_primary_workspace(b_mat, c_vec, jh, jg)?;
        } else {
            let ws = self
                .ws
                .as_mut()
                .ok_or(Error::LinearAlgebra("ADMM SQP workspace missing"))?;

            if !same_matrices {
                for (k, &(r, c)) in self.p_rc.iter().enumerate() {
                    self.p_vals[k] = 0.5 * (b_mat[r * n + c] + b_mat[c * n + r]);
                }

                for (k, &(r, c)) in self.a_rc.iter().enumerate() {
                    self.a_vals[k] = if r < m_h {
                        jh[r * n + c]
                    } else if r < m_h + m_g {
                        jg[(r - m_h) * n + c]
                    } else {
                        1.0
                    };
                }

                ws.update_values(Some(&self.p_vals), Some(&self.a_vals))?;
            }

            ws.update_q(c_vec)?;
            ws.update_bounds(&self.lower, &self.upper)?;
        }

        let ws = self
            .ws
            .as_mut()
            .ok_or(Error::LinearAlgebra("ADMM SQP workspace missing"))?;
        let status = ws.solve_in_place(&NoStop)?;

        if !matches!(
            status,
            AdmmQpStatus::Solved | AdmmQpStatus::SolvedInaccurate
        ) {
            return Ok(false);
        }

        let x = ws.x();
        let y = ws.y();

        if !x.iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }

        // Verify linearized feasibility on equality and inequality rows.
        let mut p_check = 0.0_f64;

        for (i, &hi) in h.iter().enumerate() {
            let mut v = hi;

            for j in 0..n {
                v += jh[i * n + j] * x[j];
            }

            p_check = p_check.max(v.abs());
        }

        for (i, &gi) in g.iter().enumerate() {
            let mut v = gi;

            for j in 0..n {
                v += jg[i * n + j] * x[j];
            }

            p_check = p_check.max(v.max(0.0));
        }

        if p_check
            > 1e-6
                * (1.0
                    + h.iter()
                        .chain(g.iter())
                        .fold(0.0_f64, |a, &v| a.max(v.abs())))
        {
            return Ok(false);
        }

        self.d.copy_from_slice(x);
        self.y_h.copy_from_slice(&y[..m_h]);

        for i in 0..m_g {
            self.y_g[i] = y[m_h + i].max(0.0);
        }

        for j in 0..n {
            let yb = y[m_h + m_g + j];
            self.z_l[j] = (-yb).max(0.0);
            self.z_u[j] = yb.max(0.0);
        }

        let _ = m_tot;
        Ok(true)
    }

    /// Solve the elastic $L_1$-relaxed feasibility QP via a lazily cached,
    /// warm-started sparse [`AdmmQpWorkspace`] (avoiding $O((n+m)^2)$ dense
    /// allocations).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_elastic(
        &mut self,
        b_mat: &[f64],
        c_vec: &[f64],
        jh: &[f64],
        h: &[f64],
        jg: &[f64],
        g: &[f64],
        d_lower: &[f64],
        d_upper: &[f64],
        rho: f64,
    ) -> Result<()> {
        let n = self.n;
        let m_h = self.m_h;
        let m_g = self.m_g;
        let n_slack = 2 * m_h + m_g;
        let n_aug = n + n_slack;
        let m_aug = m_h + m_g + n_aug;

        self.elastic_q.resize(n_aug, rho);
        self.elastic_q[..n].copy_from_slice(c_vec);
        self.elastic_q[n..n_aug].fill(rho);

        self.elastic_lower.resize(m_aug, 0.0);
        self.elastic_upper.resize(m_aug, f64::INFINITY);

        for i in 0..m_h {
            self.elastic_lower[i] = -h[i];
            self.elastic_upper[i] = -h[i];
        }

        for i in 0..m_g {
            self.elastic_lower[m_h + i] = f64::NEG_INFINITY;
            self.elastic_upper[m_h + i] = -g[i];
        }

        for j in 0..n {
            self.elastic_lower[m_h + m_g + j] = d_lower[j];
            self.elastic_upper[m_h + m_g + j] = d_upper[j];
        }

        for j in 0..n_slack {
            self.elastic_lower[m_h + m_g + n + j] = 0.0;
            self.elastic_upper[m_h + m_g + n + j] = f64::INFINITY;
        }

        let need_rebuild = if self.elastic_ws.is_none() {
            true
        } else {
            !self.dense_fits_elastic_pattern(b_mat, jh, jg)
        };

        if need_rebuild {
            self.rebuild_elastic_workspace(b_mat, jh, jg)?;
        } else {
            let ws = self
                .elastic_ws
                .as_mut()
                .ok_or(Error::LinearAlgebra("elastic ADMM workspace missing"))?;

            for (k, &(r, c)) in self.elastic_p_rc.iter().enumerate() {
                self.elastic_p_vals[k] = if r < n && c < n {
                    0.5 * (b_mat[r * n + c] + b_mat[c * n + r])
                } else {
                    1e-6
                };
            }

            for (k, &(r, c)) in self.elastic_a_rc.iter().enumerate() {
                self.elastic_a_vals[k] = if c < n {
                    if r < m_h {
                        jh[r * n + c]
                    } else if r < m_h + m_g {
                        jg[(r - m_h) * n + c]
                    } else {
                        1.0
                    }
                } else if r < m_h {
                    let s_idx = c - n;

                    if s_idx == 2 * r { -1.0 } else { 1.0 }
                } else if r < m_h + m_g {
                    -1.0
                } else {
                    1.0
                };
            }

            ws.update_values(Some(&self.elastic_p_vals), Some(&self.elastic_a_vals))?;
            ws.update_q(&self.elastic_q)?;
            ws.update_bounds(&self.elastic_lower, &self.elastic_upper)?;
        }

        let ws = self
            .elastic_ws
            .as_mut()
            .ok_or(Error::LinearAlgebra("elastic ADMM workspace missing"))?;
        let _ = ws.solve_in_place(&NoStop)?;

        let x = ws.x();
        let y = ws.y();

        if !x[..n].iter().all(|v| v.is_finite()) {
            return Err(Error::LinearAlgebra("elastic ADMM SQP subproblem failed"));
        }

        self.d.copy_from_slice(&x[..n]);
        self.y_h.copy_from_slice(&y[..m_h]);

        for i in 0..m_g {
            self.y_g[i] = y[m_h + i].max(0.0);
        }

        for j in 0..n {
            let yb = y[m_h + m_g + j];
            self.z_l[j] = (-yb).max(0.0);
            self.z_u[j] = yb.max(0.0);
        }

        Ok(())
    }

    fn dense_fits_cached_pattern(&self, b_mat: &[f64], jh: &[f64], jg: &[f64]) -> bool {
        let n = self.n;
        let m_h = self.m_h;
        let m_g = self.m_g;

        // If the full upper triangle is already stored, every dense symmetric Hessian fits.
        if self.p_rc.len() < n * (n + 1) / 2 {
            let mut cursor = 0_usize;

            for c in 0..n {
                for r in 0..=c {
                    let v = 0.5 * (b_mat[r * n + c] + b_mat[c * n + r]);

                    if cursor < self.p_rc.len() && self.p_rc[cursor] == (r, c) {
                        cursor += 1;
                    } else if v != 0.0 {
                        return false;
                    }
                }
            }
        }

        // Check Jacobian entries against cached A pattern.
        if self.a_rc.len() < (m_h + m_g) * n + n {
            let mut cursor = 0_usize;

            for c in 0..n {
                for r in 0..m_h {
                    if cursor < self.a_rc.len() && self.a_rc[cursor] == (r, c) {
                        cursor += 1;
                    } else if jh[r * n + c] != 0.0 {
                        return false;
                    }
                }

                for r in 0..m_g {
                    let gr = m_h + r;

                    if cursor < self.a_rc.len() && self.a_rc[cursor] == (gr, c) {
                        cursor += 1;
                    } else if jg[r * n + c] != 0.0 {
                        return false;
                    }
                }

                // Skip box identity entry (m_h + m_g + c, c).
                if cursor < self.a_rc.len() && self.a_rc[cursor] == (m_h + m_g + c, c) {
                    cursor += 1;
                }
            }
        }

        true
    }

    fn dense_fits_elastic_pattern(&self, b_mat: &[f64], jh: &[f64], jg: &[f64]) -> bool {
        let n = self.n;
        let m_h = self.m_h;
        let m_g = self.m_g;
        let n_slack = 2 * m_h + m_g;

        if self.elastic_p_rc.len() < n * (n + 1) / 2 + n_slack {
            let mut cursor = 0_usize;

            for c in 0..n {
                for r in 0..=c {
                    let v = 0.5 * (b_mat[r * n + c] + b_mat[c * n + r]);

                    if cursor < self.elastic_p_rc.len() && self.elastic_p_rc[cursor] == (r, c) {
                        cursor += 1;
                    } else if v != 0.0 {
                        return false;
                    }
                }
            }
        }

        if self.elastic_a_rc.len() < (m_h + m_g) * n + n + 2 * n_slack {
            let mut cursor = 0_usize;

            for c in 0..n {
                for r in 0..m_h {
                    if cursor < self.elastic_a_rc.len() && self.elastic_a_rc[cursor] == (r, c) {
                        cursor += 1;
                    } else if jh[r * n + c] != 0.0 {
                        return false;
                    }
                }

                for r in 0..m_g {
                    let gr = m_h + r;

                    if cursor < self.elastic_a_rc.len() && self.elastic_a_rc[cursor] == (gr, c) {
                        cursor += 1;
                    } else if jg[r * n + c] != 0.0 {
                        return false;
                    }
                }

                if cursor < self.elastic_a_rc.len()
                    && self.elastic_a_rc[cursor] == (m_h + m_g + c, c)
                {
                    cursor += 1;
                }
            }
        }

        true
    }

    fn rebuild_primary_workspace(
        &mut self,
        b_mat: &[f64],
        c_vec: &[f64],
        jh: &[f64],
        jg: &[f64],
    ) -> Result<()> {
        let n = self.n;
        let m_h = self.m_h;
        let m_g = self.m_g;
        let m_tot = m_h + m_g + n;

        // Union existing pattern with newly discovered nonzeros so we never thrash.
        let mut p_col_ptr = Vec::with_capacity(n + 1);
        let mut p_row_idx = Vec::new();
        let mut p_vals = Vec::new();
        let mut p_rc = Vec::new();
        p_col_ptr.push(0);

        let mut old_p_cur = 0_usize;

        for c in 0..n {
            for r in 0..=c {
                let in_old = old_p_cur < self.p_rc.len() && self.p_rc[old_p_cur] == (r, c);

                if in_old {
                    old_p_cur += 1;
                }

                let v = 0.5 * (b_mat[r * n + c] + b_mat[c * n + r]);

                if r == c || in_old || v != 0.0 {
                    p_row_idx.push(r);
                    p_vals.push(v);
                    p_rc.push((r, c));
                }
            }

            p_col_ptr.push(p_row_idx.len());
        }

        let mut a_col_ptr = Vec::with_capacity(n + 1);
        let mut a_row_idx = Vec::new();
        let mut a_vals = Vec::new();
        let mut a_rc = Vec::new();
        a_col_ptr.push(0);

        let mut old_a_cur = 0_usize;

        for c in 0..n {
            for r in 0..m_h {
                let in_old = old_a_cur < self.a_rc.len() && self.a_rc[old_a_cur] == (r, c);

                if in_old {
                    old_a_cur += 1;
                }

                let v = jh[r * n + c];

                if in_old || v != 0.0 {
                    a_row_idx.push(r);
                    a_vals.push(v);
                    a_rc.push((r, c));
                }
            }

            for r in 0..m_g {
                let gr = m_h + r;
                let in_old = old_a_cur < self.a_rc.len() && self.a_rc[old_a_cur] == (gr, c);

                if in_old {
                    old_a_cur += 1;
                }

                let v = jg[r * n + c];

                if in_old || v != 0.0 {
                    a_row_idx.push(gr);
                    a_vals.push(v);
                    a_rc.push((gr, c));
                }
            }

            let br = m_h + m_g + c;

            if old_a_cur < self.a_rc.len() && self.a_rc[old_a_cur] == (br, c) {
                old_a_cur += 1;
            }

            a_row_idx.push(br);
            a_vals.push(1.0);
            a_rc.push((br, c));

            a_col_ptr.push(a_row_idx.len());
        }

        let p_mat = CscMatrix::new(n, n, p_col_ptr, p_row_idx, p_vals.clone())?;
        let a_mat = CscMatrix::new(m_tot, n, a_col_ptr, a_row_idx, a_vals.clone())?;
        let prob = AdmmQpProblem::new(
            p_mat,
            c_vec.to_vec(),
            a_mat,
            self.lower.clone(),
            self.upper.clone(),
        )?;

        let prev_x = self.ws.as_ref().map(|w| w.x().to_vec());
        let prev_y = self.ws.as_ref().map(|w| w.y().to_vec());

        let mut ws = AdmmQpWorkspace::new(&prob, sqp_admm_options(self.kkt_tol.min(1e-8)))?;

        if let (Some(px), Some(py)) = (prev_x, prev_y) {
            let _ = ws.warm_start(Some(&px), Some(&py));
        }

        self.p_rc = p_rc;
        self.p_vals = p_vals;
        self.a_rc = a_rc;
        self.a_vals = a_vals;
        self.ws = Some(ws);

        Ok(())
    }

    fn rebuild_elastic_workspace(&mut self, b_mat: &[f64], jh: &[f64], jg: &[f64]) -> Result<()> {
        let n = self.n;
        let m_h = self.m_h;
        let m_g = self.m_g;
        let n_slack = 2 * m_h + m_g;
        let n_aug = n + n_slack;
        let m_aug = m_h + m_g + n_aug;

        let mut p_col_ptr = Vec::with_capacity(n_aug + 1);
        let mut p_row_idx = Vec::new();
        let mut p_vals = Vec::new();
        let mut p_rc = Vec::new();
        p_col_ptr.push(0);

        for c in 0..n {
            for r in 0..=c {
                let v = 0.5 * (b_mat[r * n + c] + b_mat[c * n + r]);

                if r == c || v != 0.0 {
                    p_row_idx.push(r);
                    p_vals.push(v);
                    p_rc.push((r, c));
                }
            }

            p_col_ptr.push(p_row_idx.len());
        }

        for c in n..n_aug {
            p_row_idx.push(c);
            p_vals.push(1e-6);
            p_rc.push((c, c));
            p_col_ptr.push(p_row_idx.len());
        }

        let mut a_col_ptr = Vec::with_capacity(n_aug + 1);
        let mut a_row_idx = Vec::new();
        let mut a_vals = Vec::new();
        let mut a_rc = Vec::new();
        a_col_ptr.push(0);

        for c in 0..n {
            for r in 0..m_h {
                let v = jh[r * n + c];

                if v != 0.0 {
                    a_row_idx.push(r);
                    a_vals.push(v);
                    a_rc.push((r, c));
                }
            }

            for r in 0..m_g {
                let v = jg[r * n + c];

                if v != 0.0 {
                    a_row_idx.push(m_h + r);
                    a_vals.push(v);
                    a_rc.push((m_h + r, c));
                }
            }

            a_row_idx.push(m_h + m_g + c);
            a_vals.push(1.0);
            a_rc.push((m_h + m_g + c, c));
            a_col_ptr.push(a_row_idx.len());
        }

        // Elastic slack columns: v_i^+ (-1 in row i), v_i^- (+1 in row i), w_j (-1 in row m_h + j).
        for i in 0..m_h {
            let col_p = n + 2 * i;
            a_row_idx.push(i);
            a_vals.push(-1.0);
            a_rc.push((i, col_p));
            a_row_idx.push(m_h + m_g + col_p);
            a_vals.push(1.0);
            a_rc.push((m_h + m_g + col_p, col_p));
            a_col_ptr.push(a_row_idx.len());

            let col_m = n + 2 * i + 1;
            a_row_idx.push(i);
            a_vals.push(1.0);
            a_rc.push((i, col_m));
            a_row_idx.push(m_h + m_g + col_m);
            a_vals.push(1.0);
            a_rc.push((m_h + m_g + col_m, col_m));
            a_col_ptr.push(a_row_idx.len());
        }

        for j in 0..m_g {
            let col_w = n + 2 * m_h + j;
            a_row_idx.push(m_h + j);
            a_vals.push(-1.0);
            a_rc.push((m_h + j, col_w));
            a_row_idx.push(m_h + m_g + col_w);
            a_vals.push(1.0);
            a_rc.push((m_h + m_g + col_w, col_w));
            a_col_ptr.push(a_row_idx.len());
        }

        let p_mat = CscMatrix::new(n_aug, n_aug, p_col_ptr, p_row_idx, p_vals.clone())?;
        let a_mat = CscMatrix::new(m_aug, n_aug, a_col_ptr, a_row_idx, a_vals.clone())?;
        let prob = AdmmQpProblem::new(
            p_mat,
            self.elastic_q.clone(),
            a_mat,
            self.elastic_lower.clone(),
            self.elastic_upper.clone(),
        )?;

        let ws = AdmmQpWorkspace::new(&prob, sqp_admm_options(1e-7))?;
        self.elastic_p_rc = p_rc;
        self.elastic_p_vals = p_vals;
        self.elastic_a_rc = a_rc;
        self.elastic_a_vals = a_vals;
        self.elastic_ws = Some(ws);

        Ok(())
    }
}

/// Pure $O(\text{nnz})$ sparse Trust-Region SQP solver powered by a single
/// cached, warm-started [`AdmmQpWorkspace`] — zero dense $n \times n$ matrices
/// and zero symbolic re-analysis across SQP iterations.
#[allow(clippy::too_many_lines)]
pub(super) fn solve_sparse_sqp<P, S>(
    options: &SqpOptions,
    problem: &P,
    x0: &[f64],
    stop: &S,
) -> Result<ConstrainedResult>
where
    P: SparseConstrainedProblem + ?Sized,
    S: StopSignal + ?Sized,
{
    let n = problem.dim();
    let m_h = problem.num_equalities();
    let m_g = problem.num_inequalities();
    let m = m_h + m_g;
    validate_x0(n, x0)?;

    let bounds = problem.bounds();
    let kkt_tol = options.kkt_tol.max(1e-14);
    let hess_pat = problem.hessian_lower_pattern();
    let jac_pat = problem.jacobian_pattern();

    // 1. Build fixed upper-triangular CSC sparsity pattern for P (always including diagonal
    //    so Levenberg-Marquardt convexification updates values in place without changing pattern).
    let mut p_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(hess_pat.len() + n);

    for i in 0..n {
        p_triplets.push((i, i, 1.0));
    }

    for &e in hess_pat {
        if e.row >= n || e.col >= n {
            return Err(Error::InvalidParameter(
                "sparse Hessian entry out of bounds",
            ));
        }

        let (ur, uc) = if e.row <= e.col {
            (e.row, e.col)
        } else {
            (e.col, e.row)
        };
        p_triplets.push((ur, uc, 0.0));
    }

    let p_template = CscMatrix::from_triplets(n, n, &p_triplets)?;

    // Map each user hessian_lower_pattern entry + each diagonal i to its flat CSC slot in P.
    let mut p_diag_slots = Vec::with_capacity(n);

    for i in 0..n {
        let start = p_template.col_ptr()[i];
        let end = p_template.col_ptr()[i + 1];
        let off = p_template.row_idx()[start..end]
            .binary_search(&i)
            .map_err(|_| Error::LinearAlgebra("missing diagonal slot in sparse SQP P"))?;
        p_diag_slots.push(start + off);
    }

    let mut hess_to_p_slot = Vec::with_capacity(hess_pat.len());

    for &e in hess_pat {
        let (ur, uc) = if e.row <= e.col {
            (e.row, e.col)
        } else {
            (e.col, e.row)
        };
        let start = p_template.col_ptr()[uc];
        let end = p_template.col_ptr()[uc + 1];
        let off = p_template.row_idx()[start..end]
            .binary_search(&ur)
            .map_err(|_| Error::LinearAlgebra("missing Hessian slot in sparse SQP P"))?;
        hess_to_p_slot.push(start + off);
    }

    // 2. Build fixed CSC sparsity pattern for A = [J_h; J_g; I_n] (m + n rows, n cols).
    let m_tot = m + n;
    let mut a_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(jac_pat.len() + n);

    for &e in jac_pat {
        if e.row >= m || e.col >= n {
            return Err(Error::InvalidParameter(
                "sparse Jacobian entry out of bounds",
            ));
        }

        a_triplets.push((e.row, e.col, 0.0));
    }

    for j in 0..n {
        a_triplets.push((m + j, j, 1.0));
    }

    let a_template = CscMatrix::from_triplets(m_tot, n, &a_triplets)?;

    let mut jac_to_a_slot = Vec::with_capacity(jac_pat.len());

    for &e in jac_pat {
        let start = a_template.col_ptr()[e.col];
        let end = a_template.col_ptr()[e.col + 1];
        let off = a_template.row_idx()[start..end]
            .binary_search(&e.row)
            .map_err(|_| Error::LinearAlgebra("missing Jacobian slot in sparse SQP A"))?;
        jac_to_a_slot.push(start + off);
    }

    let mut box_to_a_slot = Vec::with_capacity(n);

    for j in 0..n {
        let start = a_template.col_ptr()[j];
        let end = a_template.col_ptr()[j + 1];
        let off = a_template.row_idx()[start..end]
            .binary_search(&(m + j))
            .map_err(|_| Error::LinearAlgebra("missing box slot in sparse SQP A"))?;
        box_to_a_slot.push(start + off);
    }

    // 3. Allocate initial primal-dual state and evaluate at x0.
    let mut x = x0.to_vec();

    if let Some(b) = bounds {
        b.project_into(&mut x);
    }

    let mut grad = vec![0.0_f64; n];
    let mut h = vec![0.0_f64; m_h];
    let mut g = vec![0.0_f64; m_g];
    let mut hess_raw = vec![0.0_f64; hess_pat.len()];
    let mut jac_raw = vec![0.0_f64; jac_pat.len()];

    let mut eval_count = 1_usize;
    let mut grad_count = 1_usize;
    let mut f_val = problem.eval_objective_and_grad(&x, &mut grad)?;
    problem.eval_constraints(&x, &mut h, &mut g)?;
    problem.eval_jacobian_values(&x, &mut jac_raw)?;

    let mut lambda_h = vec![0.0_f64; m_h];
    let mut lambda_g = vec![0.0_f64; m_g];
    let mut z_l = vec![0.0_f64; n];
    let mut z_u = vec![0.0_f64; n];

    let mut p_vals = vec![0.0_f64; p_template.nnz()];
    let mut a_vals = vec![0.0_f64; a_template.nnz()];
    let mut qp_lower = vec![0.0_f64; m_tot];
    let mut qp_upper = vec![0.0_f64; m_tot];

    // Seed initial A values & initial P = I for symbolic analysis.
    for &slot in &p_diag_slots {
        p_vals[slot] = 1.0;
    }

    for (&slot, &v) in jac_to_a_slot.iter().zip(jac_raw.iter()) {
        a_vals[slot] += v;
    }

    for &slot in &box_to_a_slot {
        a_vals[slot] = 1.0;
    }

    let mut p_init = p_template.clone();
    p_init.update_values_in_place(&p_vals)?;
    let mut a_init = a_template.clone();
    a_init.update_values_in_place(&a_vals)?;

    for i in 0..m_h {
        qp_lower[i] = -h[i];
        qp_upper[i] = -h[i];
    }

    for i in 0..m_g {
        qp_lower[m_h + i] = f64::NEG_INFINITY;
        qp_upper[m_h + i] = -g[i];
    }

    let mut trust_radius = options.initial_trust_radius.max(1e-3);
    fill_step_bounds(
        &x,
        bounds,
        trust_radius,
        &mut qp_lower[m..],
        &mut qp_upper[m..],
    );

    let init_prob = AdmmQpProblem::new(
        p_init,
        grad.clone(),
        a_init,
        qp_lower.clone(),
        qp_upper.clone(),
    )?;
    let mut qp_ws = AdmmQpWorkspace::new(&init_prob, sqp_admm_options(kkt_tol.min(1e-8)))?;
    let mut elastic_ws: Option<SparseElasticAdmmCache> = None;

    let mut d_step = vec![0.0_f64; n];
    let mut qp_lh = vec![0.0_f64; m_h];
    let mut qp_lg = vec![0.0_f64; m_g];
    let mut qp_zl = vec![0.0_f64; n];
    let mut qp_zu = vec![0.0_f64; n];
    let mut x_trial = vec![0.0_f64; n];
    let mut h_trial = vec![0.0_f64; m_h];
    let mut g_trial = vec![0.0_f64; m_g];
    let mut grad_new = vec![0.0_f64; n];
    let mut jac_d = vec![0.0_f64; m];
    let mut jt_lam = vec![0.0_f64; n];

    let mut penalty = options.initial_penalty.max(1.0);
    let mut termination = TerminationReason::BudgetExhausted;
    let mut iterations = 0_usize;

    for iter in 0..options.max_iterations {
        stop.wait_if_paused();

        if stop.is_cancelled() {
            termination = TerminationReason::Cancelled;
            break;
        }

        iterations = iter;

        let (p_feas, d_feas, comp) = compute_sparse_kkt(
            &x,
            &grad,
            &h,
            &g,
            jac_pat,
            &jac_raw,
            &lambda_h,
            &lambda_g,
            &z_l,
            &z_u,
            bounds,
            &mut jt_lam,
        );

        if p_feas.max(d_feas).max(comp) <= kkt_tol {
            termination = TerminationReason::Converged;
            break;
        }

        // Update sparse A values from current Jacobian.
        a_vals.fill(0.0);

        for (&slot, &v) in jac_to_a_slot.iter().zip(jac_raw.iter()) {
            a_vals[slot] += v;
        }

        for &slot in &box_to_a_slot {
            a_vals[slot] = 1.0;
        }

        // Update constraint bounds.
        for i in 0..m_h {
            qp_lower[i] = -h[i];
            qp_upper[i] = -h[i];
        }

        for i in 0..m_g {
            qp_lower[m_h + i] = f64::NEG_INFINITY;
            qp_upper[m_h + i] = -g[i];
        }

        fill_step_bounds(
            &x,
            bounds,
            trust_radius,
            &mut qp_lower[m..],
            &mut qp_upper[m..],
        );

        // Evaluate exact sparse Lagrangian Hessian and ensure PSD convexification via diagonal shift.
        let have_hess = problem
            .eval_hessian_values(&x, 1.0, &lambda_h, &lambda_g, &mut hess_raw)
            .is_ok();

        let mut solved_primary = false;
        let reg_shifts = [0.0_f64, 1e-4, 1e-2, 1.0, 100.0];

        for &reg in &reg_shifts {
            p_vals.fill(0.0);

            if have_hess {
                for (&slot, &v) in hess_to_p_slot.iter().zip(hess_raw.iter()) {
                    p_vals[slot] += v;
                }

                // Ensure strictly non-negative diagonal floor + Levenberg-Marquardt shift.
                for &dslot in &p_diag_slots {
                    if p_vals[dslot] < 1e-6 {
                        p_vals[dslot] = 1e-6;
                    }

                    p_vals[dslot] += reg;
                }
            } else {
                for &dslot in &p_diag_slots {
                    p_vals[dslot] = 1.0 + reg;
                }
            }

            if qp_ws.update_values(Some(&p_vals), Some(&a_vals)).is_err() {
                continue;
            }

            qp_ws.update_q(&grad)?;
            qp_ws.update_bounds(&qp_lower, &qp_upper)?;

            let st = qp_ws.solve_in_place(&NoStop)?;

            if matches!(st, AdmmQpStatus::Solved | AdmmQpStatus::SolvedInaccurate)
                && qp_ws.x().iter().all(|v| v.is_finite())
            {
                let x_qp = qp_ws.x();

                // Verify linearized feasibility on equality & inequality rows.
                jac_d.fill(0.0);

                for (e, &v) in jac_pat.iter().zip(jac_raw.iter()) {
                    jac_d[e.row] += v * x_qp[e.col];
                }

                let mut lin_viol = 0.0_f64;

                for i in 0..m_h {
                    lin_viol = lin_viol.max((h[i] + jac_d[i]).abs());
                }

                for i in 0..m_g {
                    lin_viol = lin_viol.max((g[i] + jac_d[m_h + i]).max(0.0));
                }

                let c_scale = h
                    .iter()
                    .chain(g.iter())
                    .fold(1.0_f64, |acc, &v| acc.max(v.abs()));

                if lin_viol <= 1e-5 * c_scale {
                    d_step.copy_from_slice(x_qp);
                    let y = qp_ws.y();
                    qp_lh.copy_from_slice(&y[..m_h]);

                    for i in 0..m_g {
                        qp_lg[i] = y[m_h + i].max(0.0);
                    }

                    extract_box_duals(
                        &x,
                        bounds,
                        &qp_lower[m..],
                        &qp_upper[m..],
                        &y[m..],
                        &mut qp_zl,
                        &mut qp_zu,
                    );
                    solved_primary = true;
                    break;
                }
            } else if st == AdmmQpStatus::PrimalInfeasible {
                break;
            }
        }

        let mut used_elastic = false;

        if !solved_primary {
            used_elastic = true;
            let e_cache = elastic_ws.get_or_insert_with(|| {
                SparseElasticAdmmCache::new(n, m_h, m_g, &p_template, jac_pat)
            });
            e_cache.solve(
                &p_vals,
                &grad,
                &jac_raw,
                &h,
                &g,
                &qp_lower[m..],
                &qp_upper[m..],
                penalty.max(100.0),
                &mut d_step,
                &mut qp_lh,
                &mut qp_lg,
                &mut qp_zl,
                &mut qp_zu,
                &x,
                bounds,
            )?;
        }

        let d_inf = d_step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        let (p2, d2, c2) = compute_sparse_kkt(
            &x,
            &grad,
            &h,
            &g,
            jac_pat,
            &jac_raw,
            &qp_lh,
            &qp_lg,
            &qp_zl,
            &qp_zu,
            bounds,
            &mut jt_lam,
        );

        if p2.max(d2).max(c2) <= kkt_tol {
            lambda_h.copy_from_slice(&qp_lh);
            lambda_g.copy_from_slice(&qp_lg);
            z_l.copy_from_slice(&qp_zl);
            z_u.copy_from_slice(&qp_zu);
            termination = TerminationReason::Converged;
            break;
        }

        if d_inf <= 1e-14 {
            lambda_h.copy_from_slice(&qp_lh);
            lambda_g.copy_from_slice(&qp_lg);
            z_l.copy_from_slice(&qp_zl);
            z_u.copy_from_slice(&qp_zu);
            termination = TerminationReason::StepTolerance;
            break;
        }

        // Update L1 merit penalty weight.
        let lam_max = qp_lh
            .iter()
            .chain(qp_lg.iter())
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if penalty < lam_max + 1.0 {
            penalty = (1.5 * lam_max + 1.0).min(1e8);
        }

        let theta_cur = sqp_violation_l1(&h, &g);
        let merit_cur = f_val + penalty * theta_cur;
        let grad_d: f64 = grad.iter().zip(d_step.iter()).map(|(&a, &b)| a * b).sum();
        let theta_lin = if used_elastic {
            jac_d.fill(0.0);

            for (e, &v) in jac_pat.iter().zip(jac_raw.iter()) {
                jac_d[e.row] += v * d_step[e.col];
            }

            let mut v = 0.0_f64;

            for i in 0..m_h {
                v += (h[i] + jac_d[i]).abs();
            }

            for i in 0..m_g {
                v += (g[i] + jac_d[m_h + i]).max(0.0);
            }

            v
        } else {
            0.0
        };
        let d_merit = grad_d + penalty * (theta_lin - theta_cur);

        // Backtracking line search + zero-refactorization SOC.
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut f_new = f_val;
        let mut have_grad_new = false;
        let mut tried_soc = false;

        for ls in 0..20 {
            for i in 0..n {
                x_trial[i] = x[i] + alpha * d_step[i];
            }

            if let Some(b) = bounds {
                b.project_into(&mut x_trial);
            }

            eval_count += 1;
            let obj_res = if ls == 0 {
                grad_count += 1;
                problem.eval_objective_and_grad(&x_trial, &mut grad_new)
            } else {
                problem.eval_objective_and_grad(&x_trial, &mut grad_new)
            };

            let eval_ok = match obj_res {
                Ok(fv)
                    if fv.is_finite()
                        && grad_new.iter().all(|v| v.is_finite())
                        && problem
                            .eval_constraints(&x_trial, &mut h_trial, &mut g_trial)
                            .is_ok()
                        && h_trial.iter().all(|v| v.is_finite())
                        && g_trial.iter().all(|v| v.is_finite()) =>
                {
                    f_new = fv;
                    have_grad_new = true;
                    true
                }
                _ => false,
            };

            if !eval_ok {
                have_grad_new = false;
                alpha *= 0.5;
                continue;
            }

            let theta_new = sqp_violation_l1(&h_trial, &g_trial);
            let merit_new = f_new + penalty * theta_new;

            if merit_new <= merit_cur + 1e-4 * alpha * d_merit.min(-1e-14 * d_inf) {
                accepted = true;
                break;
            }

            // Second-Order Correction reusing the exact cached ADMM KKT factor (0 refactors!).
            if options.use_soc && !tried_soc && ls == 0 && m > 0 && theta_new > theta_cur {
                tried_soc = true;
                jac_d.fill(0.0);

                for (e, &v) in jac_pat.iter().zip(jac_raw.iter()) {
                    jac_d[e.row] += v * d_step[e.col];
                }

                for i in 0..m_h {
                    let h_soc = h_trial[i] - jac_d[i];
                    qp_lower[i] = -h_soc;
                    qp_upper[i] = -h_soc;
                }

                for i in 0..m_g {
                    let g_soc = g_trial[i] - jac_d[m_h + i];
                    qp_lower[m_h + i] = f64::NEG_INFINITY;
                    qp_upper[m_h + i] = -g_soc;
                }

                if qp_ws.update_bounds(&qp_lower, &qp_upper).is_ok()
                    && matches!(
                        qp_ws.solve_in_place(&NoStop),
                        Ok(AdmmQpStatus::Solved | AdmmQpStatus::SolvedInaccurate)
                    )
                {
                    let d_soc = qp_ws.x();

                    for i in 0..n {
                        x_trial[i] = x[i] + d_soc[i];
                    }

                    if let Some(b) = bounds {
                        b.project_into(&mut x_trial);
                    }

                    if let Ok(fv) = problem.eval_objective_and_grad(&x_trial, &mut grad_new)
                        && fv.is_finite()
                        && problem
                            .eval_constraints(&x_trial, &mut h_trial, &mut g_trial)
                            .is_ok()
                    {
                        eval_count += 1;
                        grad_count += 1;
                        let t_soc = sqp_violation_l1(&h_trial, &g_trial);
                        let m_soc = fv + penalty * t_soc;

                        if m_soc <= merit_cur + 1e-4 * d_merit.min(0.0) {
                            f_new = fv;
                            have_grad_new = true;
                            accepted = true;
                            break;
                        }
                    }
                }
            }

            have_grad_new = false;
            alpha *= 0.5;
        }

        if !accepted {
            trust_radius *= 0.25;

            if trust_radius < options.min_trust_radius {
                termination = TerminationReason::Stalled;
                break;
            }

            continue;
        }

        if (alpha - 1.0).abs() < 1e-12 && d_inf >= 0.8 * trust_radius {
            trust_radius = (trust_radius * 2.0).min(options.max_trust_radius);
        } else if alpha < 0.25 {
            trust_radius = (trust_radius * 0.5).max(options.min_trust_radius);
        }

        if !have_grad_new {
            f_new = problem.eval_objective_and_grad(&x_trial, &mut grad_new)?;
            eval_count += 1;
            grad_count += 1;
        }

        problem.eval_jacobian_values(&x_trial, &mut jac_raw)?;

        for i in 0..m_h {
            lambda_h[i] += alpha * (qp_lh[i] - lambda_h[i]);
        }

        for i in 0..m_g {
            lambda_g[i] = (lambda_g[i] + alpha * (qp_lg[i] - lambda_g[i])).max(0.0);
        }

        for i in 0..n {
            z_l[i] = (z_l[i] + alpha * (qp_zl[i] - z_l[i])).max(0.0);
            z_u[i] = (z_u[i] + alpha * (qp_zu[i] - z_u[i])).max(0.0);
        }

        x.copy_from_slice(&x_trial);
        f_val = f_new;
        grad.copy_from_slice(&grad_new);
        h.copy_from_slice(&h_trial);
        g.copy_from_slice(&g_trial);
    }

    let (p_feas, d_feas, comp) = compute_sparse_kkt(
        &x,
        &grad,
        &h,
        &g,
        jac_pat,
        &jac_raw,
        &lambda_h,
        &lambda_g,
        &z_l,
        &z_u,
        bounds,
        &mut jt_lam,
    );

    Ok(ConstrainedResult {
        x,
        value: f_val,
        lambda_g,
        lambda_h,
        z_lower: z_l,
        z_upper: z_u,
        primal_feasibility: p_feas,
        dual_feasibility: d_feas,
        complementarity: comp,
        kkt_residual: p_feas.max(d_feas).max(comp),
        evaluations: eval_count,
        gradient_evaluations: grad_count,
        iterations,
        termination,
    })
}

fn fill_step_bounds(
    x: &[f64],
    bounds: Option<&Bounds>,
    trust_radius: f64,
    d_lower: &mut [f64],
    d_upper: &mut [f64],
) {
    let n = x.len();
    d_lower.fill(-trust_radius);
    d_upper.fill(trust_radius);

    if let Some(b) = bounds {
        let lo = b.lower();
        let hi = b.upper();

        for i in 0..n {
            if lo[i].is_finite() {
                d_lower[i] = d_lower[i].max(lo[i] - x[i]);
            }

            if hi[i].is_finite() {
                d_upper[i] = d_upper[i].min(hi[i] - x[i]);
            }

            if d_lower[i] > d_upper[i] {
                let mid = 0.5 * (d_lower[i] + d_upper[i]);
                d_lower[i] = mid;
                d_upper[i] = mid;
            }
        }
    }
}

fn extract_box_duals(
    x: &[f64],
    bounds: Option<&Bounds>,
    d_lower: &[f64],
    d_upper: &[f64],
    y_box: &[f64],
    z_l: &mut [f64],
    z_u: &mut [f64],
) {
    z_l.fill(0.0);
    z_u.fill(0.0);

    if let Some(b) = bounds {
        let lo = b.lower();
        let hi = b.upper();

        for i in 0..x.len() {
            if lo[i].is_finite() && (d_lower[i] - (lo[i] - x[i])).abs() < 1e-10 {
                z_l[i] = (-y_box[i]).max(0.0);
            }

            if hi[i].is_finite() && (d_upper[i] - (hi[i] - x[i])).abs() < 1e-10 {
                z_u[i] = y_box[i].max(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_sparse_kkt(
    x: &[f64],
    grad: &[f64],
    h: &[f64],
    g: &[f64],
    jac_pat: &[minimancer_core::SparseEntry],
    jac_vals: &[f64],
    lambda_h: &[f64],
    lambda_g: &[f64],
    z_l: &[f64],
    z_u: &[f64],
    bounds: Option<&Bounds>,
    jt_lam: &mut [f64],
) -> (f64, f64, f64) {
    let n = x.len();
    let m_h = h.len();
    let mut primal = 0.0_f64;

    for &hv in h {
        primal = primal.max(hv.abs());
    }

    for &gv in g {
        primal = primal.max(gv.max(0.0));
    }

    if let Some(b) = bounds {
        let lo = b.lower();
        let hi = b.upper();

        for i in 0..n {
            if lo[i].is_finite() {
                primal = primal.max((lo[i] - x[i]).max(0.0));
            }

            if hi[i].is_finite() {
                primal = primal.max((x[i] - hi[i]).max(0.0));
            }
        }
    }

    jt_lam.fill(0.0);

    for (e, &v) in jac_pat.iter().zip(jac_vals.iter()) {
        let lam = if e.row < m_h {
            lambda_h[e.row]
        } else {
            lambda_g[e.row - m_h]
        };
        jt_lam[e.col] += v * lam;
    }

    let mut dual = 0.0_f64;

    for j in 0..n {
        dual = dual.max((grad[j] + jt_lam[j] - z_l[j] + z_u[j]).abs());
    }

    let mut comp = 0.0_f64;

    for (i, &gi) in g.iter().enumerate() {
        comp = comp.max((lambda_g[i] * gi).abs());
    }

    if let Some(b) = bounds {
        let lo = b.lower();
        let hi = b.upper();

        for i in 0..n {
            if lo[i].is_finite() {
                comp = comp.max((z_l[i] * (x[i] - lo[i])).abs());
            }

            if hi[i].is_finite() {
                comp = comp.max((z_u[i] * (hi[i] - x[i])).abs());
            }
        }
    }

    (primal, dual, comp)
}

/// Lazily-initialized $O(\text{nnz})$ elastic-mode sparse ADMM QP cache for `solve_sparse_sqp`.
struct SparseElasticAdmmCache {
    n: usize,
    m_h: usize,
    m_g: usize,
    p_nnz_orig: usize,
    ws: Option<AdmmQpWorkspace>,
    p_vals: Vec<f64>,
    a_vals: Vec<f64>,
    jac_to_a_slot: Vec<usize>,
    fixed_a_slots: Vec<(usize, f64)>,
    q_buf: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl SparseElasticAdmmCache {
    fn new(
        n: usize,
        m_h: usize,
        m_g: usize,
        p_template: &CscMatrix,
        jac_pat: &[minimancer_core::SparseEntry],
    ) -> Self {
        let n_slack = 2 * m_h + m_g;
        let n_aug = n + n_slack;
        let m_aug = m_h + m_g + n_aug;

        let mut p_col_ptr = p_template.col_ptr().to_vec();
        let mut p_row_idx = p_template.row_idx().to_vec();
        let mut p_vals = vec![0.0_f64; p_template.nnz() + n_slack];

        for c in n..n_aug {
            p_row_idx.push(c);
            p_vals[p_row_idx.len() - 1] = 1e-6;
            p_col_ptr.push(p_row_idx.len());
        }

        let mut a_triplets: Vec<(usize, usize, f64)> =
            Vec::with_capacity(jac_pat.len() + n + 2 * n_slack);

        for &e in jac_pat {
            a_triplets.push((e.row, e.col, 0.0));
        }

        for j in 0..n {
            a_triplets.push((m_h + m_g + j, j, 1.0));
        }

        for i in 0..m_h {
            let cp = n + 2 * i;
            let cm = n + 2 * i + 1;
            a_triplets.push((i, cp, -1.0));
            a_triplets.push((m_h + m_g + cp, cp, 1.0));
            a_triplets.push((i, cm, 1.0));
            a_triplets.push((m_h + m_g + cm, cm, 1.0));
        }

        for j in 0..m_g {
            let cw = n + 2 * m_h + j;
            a_triplets.push((m_h + j, cw, -1.0));
            a_triplets.push((m_h + m_g + cw, cw, 1.0));
        }

        let a_mat = CscMatrix::from_triplets(m_aug, n_aug, &a_triplets)
            .unwrap_or_else(|_| CscMatrix::zeros(m_aug, n_aug));
        let p_mat = CscMatrix::new(n_aug, n_aug, p_col_ptr, p_row_idx, p_vals.clone())
            .unwrap_or_else(|_| CscMatrix::identity(n_aug));

        let mut jac_to_a_slot = Vec::with_capacity(jac_pat.len());

        for &e in jac_pat {
            let start = a_mat.col_ptr()[e.col];
            let end = a_mat.col_ptr()[e.col + 1];

            if let Ok(off) = a_mat.row_idx()[start..end].binary_search(&e.row) {
                jac_to_a_slot.push(start + off);
            }
        }

        let mut fixed_a_slots = Vec::with_capacity(n + 2 * n_slack);

        for c in 0..n_aug {
            let start = a_mat.col_ptr()[c];
            let end = a_mat.col_ptr()[c + 1];

            for k in start..end {
                let v = a_mat.values()[k];

                if v != 0.0 {
                    fixed_a_slots.push((k, v));
                }
            }
        }

        let q_buf = vec![0.0_f64; n_aug];
        let lower = vec![0.0_f64; m_aug];
        let upper = vec![f64::INFINITY; m_aug];

        let ws = AdmmQpProblem::new(p_mat, q_buf.clone(), a_mat, lower.clone(), upper.clone())
            .ok()
            .and_then(|prob| AdmmQpWorkspace::new(&prob, sqp_admm_options(1e-7)).ok());

        Self {
            n,
            m_h,
            m_g,
            p_nnz_orig: p_template.nnz(),
            ws,
            p_vals,
            a_vals: vec![0.0_f64; fixed_a_slots.len() + jac_to_a_slot.len()],
            jac_to_a_slot,
            fixed_a_slots,
            q_buf,
            lower,
            upper,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        p_orig_vals: &[f64],
        grad: &[f64],
        jac_raw: &[f64],
        h: &[f64],
        g: &[f64],
        d_lower: &[f64],
        d_upper: &[f64],
        rho: f64,
        d_out: &mut [f64],
        lh_out: &mut [f64],
        lg_out: &mut [f64],
        zl_out: &mut [f64],
        zu_out: &mut [f64],
        x_cur: &[f64],
        bounds: Option<&Bounds>,
    ) -> Result<()> {
        let Some(ws) = self.ws.as_mut() else {
            return Err(Error::LinearAlgebra(
                "sparse elastic ADMM workspace unavailable",
            ));
        };

        let n = self.n;
        let m_h = self.m_h;
        let m_g = self.m_g;
        let m = m_h + m_g;
        let n_aug = self.q_buf.len();

        self.p_vals[..self.p_nnz_orig].copy_from_slice(p_orig_vals);
        self.p_vals[self.p_nnz_orig..].fill(1e-6);

        let a_nnz = self
            .jac_to_a_slot
            .iter()
            .copied()
            .chain(self.fixed_a_slots.iter().map(|&(s, _)| s))
            .max()
            .map_or(0, |k| k + 1);

        if self.a_vals.len() != a_nnz {
            self.a_vals.resize(a_nnz, 0.0);
        }

        self.a_vals.fill(0.0);

        for (&slot, &v) in self.jac_to_a_slot.iter().zip(jac_raw.iter()) {
            self.a_vals[slot] += v;
        }

        for &(slot, v) in &self.fixed_a_slots {
            self.a_vals[slot] = v;
        }

        self.q_buf[..n].copy_from_slice(grad);
        self.q_buf[n..n_aug].fill(rho);

        for i in 0..m_h {
            self.lower[i] = -h[i];
            self.upper[i] = -h[i];
        }

        for i in 0..m_g {
            self.lower[m_h + i] = f64::NEG_INFINITY;
            self.upper[m_h + i] = -g[i];
        }

        self.lower[m..(m + n)].copy_from_slice(&d_lower[..n]);
        self.upper[m..(m + n)].copy_from_slice(&d_upper[..n]);

        for j in n..n_aug {
            self.lower[m + j] = 0.0;
            self.upper[m + j] = f64::INFINITY;
        }

        ws.update_values(Some(&self.p_vals), Some(&self.a_vals))?;
        ws.update_q(&self.q_buf)?;
        ws.update_bounds(&self.lower, &self.upper)?;

        let _ = ws.solve_in_place(&NoStop)?;
        let x = ws.x();
        let y = ws.y();

        if !x[..n].iter().all(|v| v.is_finite()) {
            return Err(Error::LinearAlgebra("sparse elastic ADMM SQP solve failed"));
        }

        d_out.copy_from_slice(&x[..n]);
        lh_out.copy_from_slice(&y[..m_h]);

        for i in 0..m_g {
            lg_out[i] = y[m_h + i].max(0.0);
        }

        extract_box_duals(
            x_cur,
            bounds,
            d_lower,
            d_upper,
            &y[m..(m + n)],
            zl_out,
            zu_out,
        );
        Ok(())
    }
}
