//! 3-dimensional primal/dual Exponential Cone ($K_{\text{exp}}$) with exact
//! 3-logarithmically homogeneous self-concordant barriers, Dahl–Andersen
//! primal-dual SPD BFGS scaling, 3rd-order barrier tensor correction, and
//! safeguarded step-to-boundary search.
//!
//! ## Cone Definition
//!
//! - Primal exponential cone:
//!   $$K_{\text{exp}} = \mathrm{cl}\{(x, y, z) \in \mathbb{R}^3 : y > 0,\; y e^{x / y} \le z\}$$
//! - Dual exponential cone:
//!   $$K_{\text{exp}}^* = \mathrm{cl}\{(u, v, w) \in \mathbb{R}^3 : u < 0,\; -u e^{v / u - 1} \le w\}$$
//!
//! All computations operate purely on fixed stack scalars with **zero heap
//! allocations**.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

/// Runtime 3x3 primal-dual scaling state for a single [`super::ConeSpec::Exponential`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExpConeState {
    /// Cached 3x3 symmetric positive-definite scaling matrix $H$ satisfying $H z = s$.
    h: [[f64; 3]; 3],
    /// Cached 3x3 dual barrier Hessian $H^* = \nabla^2 \Phi^*(z)$.
    h_dual: [[f64; 3]; 3],
    /// Cached dual barrier gradient $g^* = \nabla \Phi^*(z)$.
    grad_dual: [f64; 3],
    /// Cached current dual point $z$ (needed for 3rd-order directional derivative).
    z_cur: [f64; 3],
}

impl ExpConeState {
    /// Create a zero-allocation exponential cone state initialized to identity.
    pub(crate) const fn new() -> Self {
        Self {
            h: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            h_dual: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            grad_dual: [-1.0, 0.0, -2.0],
            z_cur: [-1.0, 0.0, 2.0],
        }
    }

    /// Strict interior central point for primal `(s)` and dual `(z)` initialization
    /// satisfying $s^\top z = 3$ and $z = -\nabla \Phi(s)$.
    #[inline]
    pub(crate) fn unit_initialization(s: &mut [f64], z: &mut [f64]) {
        s[0] = -1.0;
        s[1] = 1.0;
        s[2] = 1.0;
        z[0] = -1.0;
        z[1] = 0.0;
        z[2] = 2.0;
    }

    /// Check strict membership in primal exponential cone interior.
    #[inline]
    pub(crate) fn is_primal_interior(s: &[f64]) -> bool {
        let (x, y, z) = (s[0], s[1], s[2]);

        if !(x.is_finite() && y.is_finite() && z.is_finite()) || y <= 0.0 || z <= 0.0 {
            return false;
        }

        let psi = y * (z / y).ln() - x;
        psi.is_finite() && psi > 0.0
    }

    /// Check strict membership in dual exponential cone interior.
    #[inline]
    pub(crate) fn is_dual_interior(z: &[f64]) -> bool {
        let (u, v, w) = (z[0], z[1], z[2]);

        if !(u.is_finite() && v.is_finite() && w.is_finite()) || u >= 0.0 || w <= 0.0 {
            return false;
        }

        let omega = (-w / u).ln();
        let psi = v - u * (omega + 1.0);
        psi.is_finite() && psi > 0.0
    }

    /// Update the 3x3 symmetric positive-definite Dahl–Andersen BFGS primal-dual
    /// scaling matrix $H$ from strictly interior `(s, z)` with zero allocations.
    ///
    /// Guarantees:
    /// - $H = H^\top \succ 0$
    /// - $H z = s$
    /// - $H (-\nabla \Phi(s)) = -\nabla \Phi^*(z)$ (when away from central path)
    /// - $H \to \mu_e \nabla^2 \Phi^*(z)$ smoothly on the central path.
    pub(crate) fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> Result<()> {
        if !Self::is_primal_interior(s) || !Self::is_dual_interior(z) {
            return Err(Error::LinearAlgebra(
                "exponential cone iterate outside strict interior",
            ));
        }

        let s3 = [s[0], s[1], s[2]];
        let z3 = [z[0], z[1], z[2]];
        self.z_cur = z3;

        let sz = dot3(s3, z3);

        if !sz.is_finite() || sz <= 0.0 {
            return Err(Error::LinearAlgebra(
                "non-positive exponential cone complementarity",
            ));
        }

        let mu_e = sz / 3.0;

        // 1. Primal barrier gradient g = grad Phi(s), shadow dual z_tilde = -g.
        let g_prim = primal_barrier_grad(s3);
        let z_tilde = [-g_prim[0], -g_prim[1], -g_prim[2]];

        // 2. Dual barrier gradient g* = grad Phi*(z) and exact 3x3 Hessian H* = grad^2 Phi*(z).
        let (g_dual, h_star) = dual_barrier_grad_hess(z3);
        self.grad_dual = g_dual;
        self.h_dual = h_star;

        let s_tilde = [-g_dual[0], -g_dual[1], -g_dual[2]];

        // Base scaled dual Hessian M = mu_e * H*.
        let mut m_base = [[0.0_f64; 3]; 3];

        for i in 0..3 {
            for j in 0..3 {
                m_base[i][j] = mu_e * h_star[i][j];
            }
        }

        // Check 2x2 Gram matrix V^T W = [[s^T z, 3], [3, s_tilde^T z_tilde]] where
        // V = [z, z_tilde], W = [s, s_tilde].
        // Only apply the 2-secant update when well away from the central path (cond(V^T W) < 100);
        // near the central path use the cancellation-free 1-secant BFGS matching mu_e H* smoothly.
        let tau_e = dot3(s_tilde, z_tilde);
        let det = sz * tau_e - 9.0;

        if det > 1e-2 * (sz * tau_e).max(1.0) && det.is_finite() {
            // 2-secant SPD BFGS scaling:
            // H = W (V^T W)^{-1} W^T + P_perp M P_perp^T
            // where P_perp = I - W (V^T W)^{-1} V^T.
            let inv_det = 1.0 / det;
            let g00 = tau_e * inv_det;
            let g01 = -3.0 * inv_det;
            let g11 = sz * inv_det;

            // Compute P_perp (3x3): P_perp[i][j] = delta_ij - (W G V^T)[i][j].
            let mut p_perp = [[0.0_f64; 3]; 3];

            for i in 0..3 {
                let w_g0 = s3[i] * g00 + s_tilde[i] * g01;
                let w_g1 = s3[i] * g01 + s_tilde[i] * g11;

                for j in 0..3 {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    p_perp[i][j] = delta - (w_g0 * z3[j] + w_g1 * z_tilde[j]);
                }
            }

            // tmp = P_perp * M, second = tmp * P_perp^T.
            let tmp = mat3_mul(p_perp, m_base);
            let mut h_new = [[0.0_f64; 3]; 3];

            for i in 0..3 {
                let w_g0 = s3[i] * g00 + s_tilde[i] * g01;
                let w_g1 = s3[i] * g01 + s_tilde[i] * g11;

                for j in 0..=i {
                    let rank2 = w_g0 * s3[j] + w_g1 * s_tilde[j];
                    let proj = tmp[i][0] * p_perp[j][0]
                        + tmp[i][1] * p_perp[j][1]
                        + tmp[i][2] * p_perp[j][2];
                    let v = rank2 + proj;
                    h_new[i][j] = v;
                    h_new[j][i] = v;
                }
            }

            if is_spd_3x3(h_new) {
                self.h = h_new;
                return Ok(());
            }
        }

        // Near central path (or fallback): 1-secant SPD BFGS matching H z = s and
        // smoothly matching mu_e H* identically on the central path.
        let inv_sz = 1.0 / sz;
        let mut p1 = [[0.0_f64; 3]; 3];

        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { 1.0 } else { 0.0 };
                p1[i][j] = delta - s3[i] * z3[j] * inv_sz;
            }
        }

        let tmp = mat3_mul(p1, m_base);
        let mut h_new = [[0.0_f64; 3]; 3];

        for i in 0..3 {
            for j in 0..=i {
                let rank1 = s3[i] * s3[j] * inv_sz;
                let proj = tmp[i][0] * p1[j][0] + tmp[i][1] * p1[j][1] + tmp[i][2] * p1[j][2];
                let v = rank1 + proj;
                h_new[i][j] = v;
                h_new[j][i] = v;
            }
        }

        if is_spd_3x3(h_new) {
            self.h = h_new;
        } else {
            self.h = m_base;
        }

        Ok(())
    }

    /// Lower-triangular entry `H[row][col]` of the 3x3 scaling matrix.
    #[inline]
    pub(crate) const fn h_entry(&self, row: usize, col: usize) -> f64 {
        self.h[row][col]
    }

    /// Compute `out = H * v` in 3D with zero allocations.
    #[inline]
    pub(crate) fn apply_h(&self, v: &[f64], out: &mut [f64]) {
        for i in 0..3 {
            out[i] = self.h[i][0] * v[0] + self.h[i][1] * v[1] + self.h[i][2] * v[2];
        }
    }

    /// Compute combined Mehrotra + 3rd-order Dahl–Andersen RHS for the
    /// exponential cone:
    ///
    /// $$d_s = -s + \sigma \mu (-\nabla \Phi^*(z))
    ///   + \frac{1}{2} \mu \nabla^3 \Phi^*(z)\bigl[H^{-1} \Delta s^{\text{aff}},\; \Delta z^{\text{aff}}\bigr]$$
    ///
    /// The cross-term vanishes identically along the central path (where
    /// $\Delta s^{\text{aff}} = 0$) and reduces identically to Mehrotra's
    /// $-\Delta s^{\text{aff}} \Delta z^{\text{aff}} / z$ on symmetric barriers.
    pub(crate) fn combined_ds(
        &self,
        s: &[f64],
        ds_aff: &[f64],
        dz_aff: &[f64],
        sigma_mu: f64,
        third_order_mu: Option<f64>,
        out: &mut [f64],
    ) {
        let mut eta = [0.0_f64; 3];

        if let Some(mu) = third_order_mu {
            let ds = [ds_aff[0], ds_aff[1], ds_aff[2]];
            let dz = [dz_aff[0], dz_aff[1], dz_aff[2]];

            // Solve 3x3 SPD system H * u = ds_aff with zero allocations.
            if let Some(u) = solve_spd_3x3(self.h, ds) {
                // Measure local Dikin norms ||u||_{H*} and ||dz||_{H*} to damp far from path.
                let nu2 = quad3(self.h_dual, u).max(0.0);
                let nz2 = quad3(self.h_dual, dz).max(0.0);
                let prod_norm = (nu2 * nz2).sqrt();

                // Direct bilinear contraction of grad^3 Phi*(z)[u, dz] (no polarization cancellation).
                let t_uv = dual_barrier_third_order_bilinear(self.z_cur, u, dz);

                let damp = if prod_norm <= 0.25 {
                    1.0
                } else {
                    0.25 / prod_norm
                };
                let coeff = 0.5 * mu * damp;

                for i in 0..3 {
                    let v = coeff * t_uv[i];
                    eta[i] = if v.is_finite() { v } else { 0.0 };
                }
            }
        }

        for i in 0..3 {
            out[i] = -s[i] - sigma_mu * self.grad_dual[i] + eta[i];
        }
    }

    /// Safeguarded step-to-boundary $\sup \{\alpha \in [0, \alpha_{\max}] : v + \alpha d \in \text{int}(K_{\text{exp}})\}$
    /// (primal when `is_primal == true`, dual $K_{\text{exp}}^*$ when `false`).
    pub(crate) fn step_length(v: &[f64], d: &[f64], is_primal: bool, alpha_max: f64) -> f64 {
        let check = if is_primal {
            Self::is_primal_interior
        } else {
            Self::is_dual_interior
        };

        let mut upper = alpha_max;

        // First cap by linear domain boundaries (y > 0, z > 0 for primal; u < 0, w > 0 for dual).
        if is_primal {
            if d[1] < 0.0 {
                upper = upper.min(-v[1] / d[1]);
            }

            if d[2] < 0.0 {
                upper = upper.min(-v[2] / d[2]);
            }
        } else {
            if d[0] > 0.0 {
                upper = upper.min(-v[0] / d[0]);
            }

            if d[2] < 0.0 {
                upper = upper.min(-v[2] / d[2]);
            }
        }

        if upper <= 0.0 {
            return 0.0;
        }

        let probe_hi = [
            v[0] + upper * d[0],
            v[1] + upper * d[1],
            v[2] + upper * d[2],
        ];

        if check(&probe_hi) {
            return upper;
        }

        // Exact bisection on strictly convex cone membership predicate (48 iterations -> < 1e-14).
        let mut lo = 0.0_f64;
        let mut hi = upper;

        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            let pt = [v[0] + mid * d[0], v[1] + mid * d[1], v[2] + mid * d[2]];

            if check(&pt) {
                lo = mid;
            } else {
                hi = mid;
            }

            if hi - lo <= 1e-13 * hi.max(1.0) {
                break;
            }
        }

        lo
    }
}

#[inline]
fn primal_barrier_grad(s: [f64; 3]) -> [f64; 3] {
    let (x, y, z) = (s[0], s[1], s[2]);
    let omega = (z / y).ln();
    let psi = y * omega - x;
    let inv_psi = 1.0 / psi;

    [
        inv_psi,
        -(omega - 1.0) * inv_psi - 1.0 / y,
        -y / (z * psi) - 1.0 / z,
    ]
}

#[inline]
fn dual_barrier_grad_hess(z: [f64; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let (u, v, w) = (z[0], z[1], z[2]);
    let omega = (-w / u).ln();
    let psi = v - u * (omega + 1.0);
    let inv_psi = 1.0 / psi;
    let inv_psi2 = inv_psi * inv_psi;
    let inv_u = 1.0 / u;
    let inv_w = 1.0 / w;

    let grad = [
        omega * inv_psi - inv_u,
        -inv_psi,
        u * inv_w * inv_psi - inv_w,
    ];

    let h00 = (omega * omega) * inv_psi2 - inv_u * inv_psi + inv_u * inv_u;
    let h01 = -omega * inv_psi2;
    let h02 = (u * omega * inv_w) * inv_psi2 + inv_w * inv_psi;
    let h11 = inv_psi2;
    let h12 = -(u * inv_w) * inv_psi2;
    let h22 = (u * u * inv_w * inv_w) * inv_psi2 - (u * inv_w * inv_w) * inv_psi + inv_w * inv_w;

    let hess = [[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]];

    (grad, hess)
}

#[inline]
fn dual_barrier_third_order_bilinear(z: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let (u, v, w) = (z[0], z[1], z[2]);
    let (au, av, aw) = (a[0], a[1], a[2]);
    let (bu, bv, bw) = (b[0], b[1], b[2]);
    let omega = (-w / u).ln();
    let psi = v - u * (omega + 1.0);
    let inv_psi = 1.0 / psi;
    let inv_psi2 = inv_psi * inv_psi;
    let inv_psi3 = inv_psi2 * inv_psi;

    let inv_u = 1.0 / u;
    let inv_w = 1.0 / w;
    let inv_u2 = inv_u * inv_u;
    let inv_w2 = inv_w * inv_w;

    let dp = [-omega, 1.0, -u * inv_w];
    let pa = dp[0] * au + dp[1] * av + dp[2] * aw;
    let pb = dp[0] * bu + dp[1] * bv + dp[2] * bw;

    let qau = au * inv_u - aw * inv_w;
    let qaw = -au * inv_w + u * aw * inv_w2;
    let qbu = bu * inv_u - bw * inv_w;
    let qbw = -bu * inv_w + u * bw * inv_w2;
    let pab = au * qbu + aw * qbw;

    let tu = -(au * bu) * inv_u2 + (aw * bw) * inv_w2;
    let tw = (au * bw + aw * bu) * inv_w2 - 2.0 * u * (aw * bw) * inv_w2 * inv_w;

    let c_dp = -2.0 * pa * pb * inv_psi3 + pab * inv_psi2;

    [
        c_dp * dp[0] + (pa * qbu + pb * qau) * inv_psi2
            - tu * inv_psi
            - 2.0 * (au * bu) * inv_u2 * inv_u,
        c_dp * dp[1],
        c_dp * dp[2] + (pa * qbw + pb * qaw) * inv_psi2
            - tw * inv_psi
            - 2.0 * (aw * bw) * inv_w2 * inv_w,
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];

    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }

    out
}

/// Cholesky check for strict positive definiteness of a symmetric 3x3 matrix
/// (avoids 3rd-order determinant overflow/cancellation at high condition numbers).
#[inline]
fn is_spd_3x3(m: [[f64; 3]; 3]) -> bool {
    if !m[0][0].is_finite() || m[0][0] <= 1e-30 {
        return false;
    }

    let l00 = m[0][0].sqrt();
    let l10 = m[1][0] / l00;
    let l20 = m[2][0] / l00;
    let d11 = m[1][1] - l10 * l10;

    if !d11.is_finite() || d11 <= 1e-30 {
        return false;
    }

    let l11 = d11.sqrt();
    let l21 = (m[2][1] - l20 * l10) / l11;
    let d22 = m[2][2] - l20 * l20 - l21 * l21;

    d22.is_finite() && d22 > 1e-30
}

#[inline]
fn quad3(m: [[f64; 3]; 3], v: [f64; 3]) -> f64 {
    let mv0 = m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2];
    let mv1 = m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2];
    let mv2 = m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2];
    v[0] * mv0 + v[1] * mv1 + v[2] * mv2
}

/// Zero-allocation Cholesky solve for a 3x3 symmetric positive definite system `M x = b`.
#[inline]
fn solve_spd_3x3(m: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    if m[0][0] <= 1e-30 {
        return None;
    }

    let l00 = m[0][0].sqrt();
    let l10 = m[1][0] / l00;
    let l20 = m[2][0] / l00;

    let d11 = m[1][1] - l10 * l10;

    if d11 <= 1e-30 {
        return None;
    }

    let l11 = d11.sqrt();
    let l21 = (m[2][1] - l20 * l10) / l11;

    let d22 = m[2][2] - l20 * l20 - l21 * l21;

    if d22 <= 1e-30 {
        return None;
    }

    let l22 = d22.sqrt();

    // Forward solve L y = b.
    let y0 = b[0] / l00;
    let y1 = (b[1] - l10 * y0) / l11;
    let y2 = (b[2] - l20 * y0 - l21 * y1) / l22;

    // Backward solve L^T x = y.
    let x2 = y2 / l22;
    let x1 = (y1 - l21 * x2) / l11;
    let x0 = (y0 - l10 * x1 - l20 * x2) / l00;

    if x0.is_finite() && x1.is_finite() && x2.is_finite() {
        Some([x0, x1, x2])
    } else {
        None
    }
}
