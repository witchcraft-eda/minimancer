//! Symmetric Positive Semidefinite (`PsdTriangle`) cone operations in scaled
//! upper-triangular `svec` coordinates, with **zero warm-loop heap allocations**
//! backed by `gemmstone-dense` [`Cholesky`] and [`HermitianEigenWorkspace`].
//!
//! ## `svec` Storage Convention
//!
//! An $r \times r$ symmetric matrix $S = S^\top$ is stored in column-major upper
//! triangular order of length $m = r (r + 1) / 2$:
//!
//! $$\mathrm{svec}(S) = \bigl[S_{00},\; \sqrt{2} S_{01},\; S_{11},\;
//!   \sqrt{2} S_{02},\; \sqrt{2} S_{12},\; S_{22},\; \dots,\; S_{r-1, r-1}\bigr]^\top$$
//!
//! so that $\mathrm{svec}(A)^\top \mathrm{svec}(B) = \mathrm{tr}(A B)$ is an
//! exact isometry.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemBuffer, MemStack, Side};
use gemmstone_dense::{Cholesky, HermitianEigen, HermitianEigenWorkspace};
use gemmstone_matrix::Mat;
use minimancer_core::{Error, Result};

/// Number of `svec` scalar coordinates for an `r × r` symmetric matrix: `r * (r + 1) / 2`.
#[inline]
#[must_use]
pub const fn psd_triangle_dim(r: usize) -> usize {
    r * (r + 1) / 2
}

/// Column-major upper-triangular `svec` flat index for symmetric entry `(i, j)`.
///
/// Reflects `(i, j)` to `(min(i, j), max(i, j))` automatically.
#[inline]
#[must_use]
pub const fn psd_svec_index(i: usize, j: usize) -> usize {
    let (r, c) = if i <= j { (i, j) } else { (j, i) };
    c * (c + 1) / 2 + r
}

/// Pack a symmetric row-major `r × r` dense matrix into scaled `svec` format
/// (length `r * (r + 1) / 2`, off-diagonals multiplied by $\sqrt{2}$).
///
/// # Errors
///
/// Rejects slice length mismatches.
pub fn psd_svec(r: usize, dense_row_major: &[f64], out_svec: &mut [f64]) -> Result<()> {
    let m = psd_triangle_dim(r);

    if dense_row_major.len() != r.saturating_mul(r) {
        return Err(Error::DimensionMismatch {
            expected: r.saturating_mul(r),
            actual: dense_row_major.len(),
        });
    }

    if out_svec.len() != m {
        return Err(Error::DimensionMismatch {
            expected: m,
            actual: out_svec.len(),
        });
    }

    let mut idx = 0_usize;

    for c in 0..r {
        for row in 0..c {
            let avg = 0.5 * (dense_row_major[row * r + c] + dense_row_major[c * r + row]);
            out_svec[idx] = SQRT_2 * avg;
            idx += 1;
        }

        out_svec[idx] = dense_row_major[c * r + c];
        idx += 1;
    }

    Ok(())
}

/// Unpack a scaled `svec` vector (length `r * (r + 1) / 2`) into a full
/// symmetric row-major `r × r` dense matrix.
///
/// # Errors
///
/// Rejects slice length mismatches.
pub fn psd_smat(r: usize, svec: &[f64], out_dense_row_major: &mut [f64]) -> Result<()> {
    let m = psd_triangle_dim(r);

    if svec.len() != m {
        return Err(Error::DimensionMismatch {
            expected: m,
            actual: svec.len(),
        });
    }

    if out_dense_row_major.len() != r.saturating_mul(r) {
        return Err(Error::DimensionMismatch {
            expected: r.saturating_mul(r),
            actual: out_dense_row_major.len(),
        });
    }

    let mut idx = 0_usize;

    for c in 0..r {
        for row in 0..c {
            let v = svec[idx] * FRAC_1_SQRT_2;
            out_dense_row_major[row * r + c] = v;
            out_dense_row_major[c * r + row] = v;
            idx += 1;
        }

        out_dense_row_major[c * r + c] = svec[idx];
        idx += 1;
    }

    Ok(())
}

/// Zero-allocation workspace for Nesterov–Todd scaling, step-to-boundary,
/// and Mehrotra corrector updates on an `r × r` PSD triangle cone.
pub(crate) struct PsdConeWorkspace {
    r: usize,
    m: usize,
    /// Precomputed `(row, col)` upper-triangle pair per `svec` index (`len == m`).
    pairs: Vec<(usize, usize)>,
    /// Precomputed `svec` scaling (`1.0` on diag, `SQRT_2` off-diag).
    alpha: Vec<f64>,
    /// Cached lower-triangular Cholesky factors `L_s` ($S = L_s L_s^\top$) and `L_z` ($Z = L_z L_z^\top$).
    l_s: Mat<f64>,
    l_z: Mat<f64>,
    /// Eigenvectors `Q` and eigenvalues `lambda` of $M = L_s^\top Z L_s = Q \Lambda^2 Q^\top$.
    q_mat: Mat<f64>,
    lambda: Vec<f64>,
    /// NT transformation factor $R = L_s Q \Lambda^{-1/2}$ and symmetric scaling $W = R R^\top$ ($W Z W = S$).
    r_mat: Mat<f64>,
    w_mat: Mat<f64>,
    /// Pre-allocated dense scratch matrices (zero warm allocations).
    mat_a: Mat<f64>,
    mat_b: Mat<f64>,
    mat_c: Mat<f64>,
    ds_tilde: Mat<f64>,
    dz_tilde: Mat<f64>,
    /// Pre-warmed `gemmstone-dense` symmetric eigensolver and scratch buffer.
    eig_ws: HermitianEigenWorkspace<f64>,
    scratch: MemBuffer,
}

impl PsdConeWorkspace {
    /// Allocate and pre-warm all buffers for an `r × r` PSD cone so subsequent
    /// scaling, step-length, and corrector calls perform **zero heap allocations**.
    pub(crate) fn new(r: usize) -> Self {
        let m = psd_triangle_dim(r);
        let mut pairs = Vec::with_capacity(m);
        let mut alpha = Vec::with_capacity(m);

        for c in 0..r {
            for row in 0..=c {
                pairs.push((row, c));
                alpha.push(if row == c { 1.0 } else { SQRT_2 });
            }
        }

        let req = HermitianEigen::<f64>::compute_scratch_req(r, Executor::Seq)
            .or(Cholesky::<f64>::factor_scratch_req(r, Executor::Seq));
        let mut scratch = MemBuffer::new(req);
        let mut eig_ws = HermitianEigenWorkspace::<f64>::new();
        let mut mat_a = Mat::zeros(r, r);

        // Pre-warm `HermitianEigenWorkspace` internal buffers once during setup.
        for i in 0..r {
            mat_a[(i, i)] = (i + 1) as f64;
        }

        let _ = eig_ws.compute(
            mat_a.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut scratch)),
        );

        Self {
            r,
            m,
            pairs,
            alpha,
            l_s: Mat::zeros(r, r),
            l_z: Mat::zeros(r, r),
            q_mat: Mat::zeros(r, r),
            lambda: vec![1.0; r],
            r_mat: Mat::zeros(r, r),
            w_mat: Mat::zeros(r, r),
            mat_a,
            mat_b: Mat::zeros(r, r),
            mat_c: Mat::zeros(r, r),
            ds_tilde: Mat::zeros(r, r),
            dz_tilde: Mat::zeros(r, r),
            eig_ws,
            scratch,
        }
    }

    /// Shift `svec` into the strict PSD cone interior ($S \succeq I$) in place.
    pub(crate) fn shift_to_cone(&mut self, v: &mut [f64]) {
        unpack_svec_to_mat(self.r, v, &mut self.mat_a);

        let min_eig = match self.eig_ws.compute(
            self.mat_a.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut self.scratch)),
        ) {
            Ok(eig) => eig.eigenvalues()[0],
            Err(_) => -1.0,
        };

        if min_eig < 1.0 {
            let shift = 1.0 - min_eig;

            for i in 0..self.r {
                v[psd_svec_index(i, i)] += shift;
            }
        }
    }

    /// Update Nesterov–Todd scaling $W$ ($W Z W = S$) and Cholesky factors
    /// `(L_s, L_z)` from strictly interior `(s, z)` with **zero heap allocations**.
    pub(crate) fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> Result<()> {
        let r = self.r;

        // 1. Cholesky S = L_s L_s^T and Z = L_z L_z^T.
        unpack_svec_to_mat(r, s, &mut self.l_s);
        Cholesky::factor_in_place(
            self.l_s.view_mut(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut self.scratch),
        )
        .map_err(|_| Error::LinearAlgebra("PSD primal iterate not strictly positive definite"))?;
        zero_strict_upper(r, &mut self.l_s);

        unpack_svec_to_mat(r, z, &mut self.l_z);
        Cholesky::factor_in_place(
            self.l_z.view_mut(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut self.scratch),
        )
        .map_err(|_| Error::LinearAlgebra("PSD dual iterate not strictly positive definite"))?;
        zero_strict_upper(r, &mut self.l_z);

        // 2. Form M = L_s^T * Z * L_s = (L_z^T L_s)^T (L_z^T L_s) into mat_b.
        // First compute A = L_z^T * L_s (upper * lower).
        for i in 0..r {
            for j in 0..r {
                let mut acc = 0.0_f64;
                let k_start = i.max(j);

                for k in k_start..r {
                    acc += self.l_z[(k, i)] * self.l_s[(k, j)];
                }

                self.mat_a[(i, j)] = acc;
            }
        }

        // M = A^T * A (symmetric positive definite, store lower triangle).
        for i in 0..r {
            for j in 0..=i {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.mat_a[(k, i)] * self.mat_a[(k, j)];
                }

                self.mat_b[(i, j)] = acc;
                self.mat_b[(j, i)] = acc;
            }
        }

        // 3. Eigendecomposition M = Q diag(lambda^2) Q^T.
        let eig = self
            .eig_ws
            .compute(
                self.mat_b.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut self.scratch)),
            )
            .map_err(|_| Error::LinearAlgebra("PSD NT eigendecomposition failed"))?;
        let evs = eig.eigenvalues();
        let vecs = eig.eigenvectors();

        for i in 0..r {
            self.lambda[i] = evs[i].max(1e-30).sqrt();

            for row in 0..r {
                self.q_mat[(row, i)] = vecs[(row, i)];
            }
        }

        // 4. R = L_s * Q * diag(lambda^{-1/2}) and W = R * R^T.
        for j in 0..r {
            let inv_sqrt_lam = 1.0 / self.lambda[j].sqrt();

            for i in 0..r {
                let mut acc = 0.0_f64;

                for k in 0..=i {
                    acc += self.l_s[(i, k)] * self.q_mat[(k, j)];
                }

                self.r_mat[(i, j)] = acc * inv_sqrt_lam;
            }
        }

        for i in 0..r {
            for j in 0..=i {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.r_mat[(i, k)] * self.r_mat[(j, k)];
                }

                self.w_mat[(i, j)] = acc;
                self.w_mat[(j, i)] = acc;
            }
        }

        Ok(())
    }

    /// Lower-triangular entry `(row_k, col_k)` (`row_k >= col_k`) of the
    /// `m × m` PSD NT scaling matrix $H_{\text{psd}}$ in `svec` coordinates:
    /// $(H_{\text{psd}})_{(i,j),(p,q)} = \frac{1}{2} \alpha_{ij} \alpha_{pq} (W_{ip} W_{jq} + W_{iq} W_{jp})$.
    #[inline]
    pub(crate) fn h_entry(&self, row_k: usize, col_k: usize) -> f64 {
        let (i, j) = self.pairs[row_k];
        let (p, q) = self.pairs[col_k];
        let scale = 0.5 * self.alpha[row_k] * self.alpha[col_k];
        scale * (self.w_mat[(i, p)] * self.w_mat[(j, q)] + self.w_mat[(i, q)] * self.w_mat[(j, p)])
    }

    /// Compute exact matrix-vector action `out = H_psd * v = svec(W * smat(v) * W)`
    /// in $O(r^3)$ with **zero heap allocations**.
    pub(crate) fn apply_h(&mut self, v: &[f64], out: &mut [f64]) {
        let r = self.r;
        unpack_svec_to_mat(r, v, &mut self.mat_a);

        // mat_b = W * mat_a
        for i in 0..r {
            for j in 0..r {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.w_mat[(i, k)] * self.mat_a[(k, j)];
                }

                self.mat_b[(i, j)] = acc;
            }
        }

        // mat_c = mat_b * W (upper triangle needed for pack).
        for c in 0..r {
            for row in 0..=c {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.mat_b[(row, k)] * self.w_mat[(k, c)];
                }

                self.mat_c[(row, c)] = acc;
                self.mat_c[(c, row)] = acc;
            }
        }

        pack_mat_to_svec(r, &self.mat_c, out);
    }

    /// Exact step-to-boundary $\sup \{\alpha \in [0, \alpha_{\max}] : S + \alpha \Delta S \succ 0\}$
    /// using cached `L_s` (when `is_primal == true`) or `L_z` (when `is_primal == false`),
    /// with **zero heap allocations**.
    pub(crate) fn step_length(&mut self, delta: &[f64], is_primal: bool, alpha_max: f64) -> f64 {
        let r = self.r;
        unpack_svec_to_mat(r, delta, &mut self.mat_a);

        // Compute C = L^{-1} * Delta * L^{-T} via lower-triangular forward substitution.
        let l_factor = if is_primal { &self.l_s } else { &self.l_z };

        // Step 1: solve L * B = Delta column-by-column.
        for col in 0..r {
            for row in 0..r {
                let mut acc = self.mat_a[(row, col)];

                for k in 0..row {
                    acc -= l_factor[(row, k)] * self.mat_b[(k, col)];
                }

                self.mat_b[(row, col)] = acc / l_factor[(row, row)];
            }
        }

        // Step 2: solve L * C = B^T so C^T = L^{-1} Delta L^{-T}, symmetrize into mat_c.
        for col in 0..r {
            for row in 0..r {
                let mut acc = self.mat_b[(col, row)];

                for k in 0..row {
                    acc -= l_factor[(row, k)] * self.mat_c[(k, col)];
                }

                self.mat_c[(row, col)] = acc / l_factor[(row, row)];
            }
        }

        for i in 0..r {
            for j in 0..i {
                let avg = 0.5 * (self.mat_c[(i, j)] + self.mat_c[(j, i)]);
                self.mat_c[(i, j)] = avg;
                self.mat_c[(j, i)] = avg;
            }
        }

        let min_eig = match self.eig_ws.compute(
            self.mat_c.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut self.scratch)),
        ) {
            Ok(eig) => eig.eigenvalues()[0],
            Err(_) => return 0.0,
        };

        if min_eig < 0.0 {
            (-1.0 / min_eig).min(alpha_max).max(0.0)
        } else {
            alpha_max
        }
    }

    /// Compute combined Mehrotra RHS $d_s = -s + \mathrm{svec}(R \tilde{V} R^\top)$
    /// where $\frac{1}{2}(\Lambda \tilde{V} + \tilde{V} \Lambda) = \sigma \mu I - \mathrm{sym}(\Delta \tilde{S} \Delta \tilde{Z})$,
    /// with **zero heap allocations**.
    pub(crate) fn combined_ds(
        &mut self,
        s: &[f64],
        ds_aff: &[f64],
        dz_aff: &[f64],
        sigma_mu: f64,
        use_higher_order: bool,
        out: &mut [f64],
    ) {
        let r = self.r;

        if !use_higher_order {
            // Pure centering: V_tilde = diag(sigma_mu / lambda_i), D_s = -S + R V_tilde R^T.
            for i in 0..r {
                for j in 0..r {
                    self.mat_a[(i, j)] = if i == j {
                        sigma_mu / self.lambda[i].max(1e-30)
                    } else {
                        0.0
                    };
                }
            }

            for i in 0..r {
                for j in 0..r {
                    self.mat_b[(i, j)] = self.r_mat[(i, j)] * self.mat_a[(j, j)];
                }
            }

            for c in 0..r {
                for row in 0..=c {
                    let mut acc = 0.0_f64;

                    for k in 0..r {
                        acc += self.mat_b[(row, k)] * self.r_mat[(c, k)];
                    }

                    self.mat_c[(row, c)] = acc;
                    self.mat_c[(c, row)] = acc;
                }
            }

            pack_mat_to_svec(r, &self.mat_c, out);

            for k in 0..self.m {
                out[k] -= s[k];
            }

            return;
        }

        // 1. ds_tilde = R^{-1} dS R^{-T} = diag(lam^{1/2}) Q^T (L_s^{-1} dS L_s^{-T}) Q diag(lam^{1/2}).
        unpack_svec_to_mat(r, ds_aff, &mut self.mat_a);

        // Solve L_s * B = dS
        for col in 0..r {
            for row in 0..r {
                let mut acc = self.mat_a[(row, col)];

                for k in 0..row {
                    acc -= self.l_s[(row, k)] * self.mat_b[(k, col)];
                }

                self.mat_b[(row, col)] = acc / self.l_s[(row, row)];
            }
        }

        // Solve L_s * C = B^T -> symmetrize into mat_c = L_s^{-1} dS L_s^{-T}.
        for col in 0..r {
            for row in 0..r {
                let mut acc = self.mat_b[(col, row)];

                for k in 0..row {
                    acc -= self.l_s[(row, k)] * self.mat_c[(k, col)];
                }

                self.mat_c[(row, col)] = acc / self.l_s[(row, row)];
            }
        }

        for i in 0..r {
            for j in 0..i {
                let avg = 0.5 * (self.mat_c[(i, j)] + self.mat_c[(j, i)]);
                self.mat_c[(i, j)] = avg;
                self.mat_c[(j, i)] = avg;
            }
        }

        // mat_b = Q^T * mat_c
        for i in 0..r {
            for j in 0..r {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.q_mat[(k, i)] * self.mat_c[(k, j)];
                }

                self.mat_b[(i, j)] = acc;
            }
        }

        // ds_tilde[i, j] = sqrt(lam_i * lam_j) * (mat_b * Q)[i, j]
        for i in 0..r {
            let s_li = self.lambda[i].sqrt();

            for j in 0..=i {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.mat_b[(i, k)] * self.q_mat[(k, j)];
                }

                let v = acc * s_li * self.lambda[j].sqrt();
                self.ds_tilde[(i, j)] = v;
                self.ds_tilde[(j, i)] = v;
            }
        }

        // 2. dz_tilde = R^T * dZ * R.
        unpack_svec_to_mat(r, dz_aff, &mut self.mat_a);

        for i in 0..r {
            for j in 0..r {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.r_mat[(k, i)] * self.mat_a[(k, j)];
                }

                self.mat_b[(i, j)] = acc;
            }
        }

        for i in 0..r {
            for j in 0..=i {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.mat_b[(i, k)] * self.r_mat[(k, j)];
                }

                self.dz_tilde[(i, j)] = acc;
                self.dz_tilde[(j, i)] = acc;
            }
        }

        // 3. Diagonal Lyapunov solve: V_tilde[i, j] = 2 * (sigma_mu I - sym(ds_tilde * dz_tilde)) / (lam_i + lam_j).
        for i in 0..r {
            for j in 0..=i {
                let mut p_ij = 0.0_f64;
                let mut p_ji = 0.0_f64;

                for k in 0..r {
                    p_ij += self.ds_tilde[(i, k)] * self.dz_tilde[(k, j)];
                    p_ji += self.ds_tilde[(j, k)] * self.dz_tilde[(k, i)];
                }

                let diag_term = if i == j { sigma_mu } else { 0.0 };
                let rhs = diag_term - 0.5 * (p_ij + p_ji);
                let v = (2.0 * rhs) / (self.lambda[i] + self.lambda[j]).max(1e-30);
                self.mat_a[(i, j)] = v;
                self.mat_a[(j, i)] = v;
            }
        }

        // 4. Map back: mat_c = R * V_tilde * R^T, pack and subtract s.
        for i in 0..r {
            for j in 0..r {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.r_mat[(i, k)] * self.mat_a[(k, j)];
                }

                self.mat_b[(i, j)] = acc;
            }
        }

        for c in 0..r {
            for row in 0..=c {
                let mut acc = 0.0_f64;

                for k in 0..r {
                    acc += self.mat_b[(row, k)] * self.r_mat[(c, k)];
                }

                self.mat_c[(row, c)] = acc;
                self.mat_c[(c, row)] = acc;
            }
        }

        pack_mat_to_svec(r, &self.mat_c, out);

        for k in 0..self.m {
            out[k] -= s[k];
        }
    }
}

#[inline]
fn zero_strict_upper(r: usize, mat: &mut Mat<f64>) {
    for i in 0..r {
        for j in (i + 1)..r {
            mat[(i, j)] = 0.0;
        }
    }
}

#[inline]
fn unpack_svec_to_mat(r: usize, svec: &[f64], mat: &mut Mat<f64>) {
    let mut idx = 0_usize;

    for c in 0..r {
        for row in 0..c {
            let v = svec[idx] * FRAC_1_SQRT_2;
            mat[(row, c)] = v;
            mat[(c, row)] = v;
            idx += 1;
        }

        mat[(c, c)] = svec[idx];
        idx += 1;
    }
}

#[inline]
fn pack_mat_to_svec(r: usize, mat: &Mat<f64>, out: &mut [f64]) {
    let mut idx = 0_usize;

    for c in 0..r {
        for row in 0..c {
            out[idx] = SQRT_2 * mat[(row, c)];
            idx += 1;
        }

        out[idx] = mat[(c, c)];
        idx += 1;
    }
}
