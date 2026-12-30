//! Conic sets and primal-dual scaling primitives for [`crate::ConicIpSolver`]:
//!
//! - [`ConeSpec::Zero`]: linear equalities $\{0\}^d$
//! - [`ConeSpec::Nonnegative`]: linear inequalities $\mathbb{R}_+^d$
//! - [`ConeSpec::SecondOrder`]: Lorentz / ice-cream cone $\{(t, u) : \|u\|_2 \le t\}$
//!   with Vandenberghe's sparse 2-variable quasi-definite KKT expansion
//! - [`ConeSpec::PsdTriangle`]: symmetric positive semidefinite cone $\mathbb{S}_+^r$
//!   in scaled upper-triangular `svec` coordinates with optional chordal clique
//!   decomposition
//! - [`ConeSpec::Exponential`]: 3D primal/dual exponential cone with Dahl–Andersen
//!   primal-dual BFGS scaling and 3rd-order correction

pub mod chordal;
pub mod exp;
pub mod psd;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

use self::exp::ExpConeState;
use self::psd::{PsdConeWorkspace, psd_triangle_dim};

/// Specification of a single cone block $\mathcal{K}_k$ in a Cartesian product
/// cone $\mathcal{K} = \mathcal{K}_1 \times \dots \times \mathcal{K}_p$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConeSpec {
    /// Zero cone $\{0\}^d$ representing $d$ linear equality constraints $A x = b$.
    Zero(usize),
    /// Nonnegative orthant $\mathbb{R}_+^d$ representing $d$ linear inequalities $A x \le b$.
    Nonnegative(usize),
    /// Second-order (Lorentz) cone of total vector dimension $d \ge 1$:
    /// $\{(t, u) \in \mathbb{R} \times \mathbb{R}^{d-1} : \|u\|_2 \le t\}$.
    SecondOrder(usize),
    /// Symmetric positive semidefinite cone $\mathbb{S}_+^r$ for an $r \times r$
    /// symmetric matrix stored in column-major scaled upper-triangular `svec`
    /// coordinates of length $r(r + 1) / 2$ (off-diagonals scaled by $\sqrt{2}$).
    ///
    /// The argument is the matrix side dimension $r \ge 1$ (use
    /// [`psd::psd_triangle_dim`] to obtain the corresponding row count $r(r+1)/2$,
    /// and [`psd::psd_svec`] / [`psd::psd_smat`] to pack and unpack matrices).
    PsdTriangle(usize),
    /// 3-dimensional primal exponential cone:
    /// $\mathrm{cl}\{(x, y, z) \in \mathbb{R}^3 : y > 0,\; y e^{x / y} \le z\}$.
    Exponential,
}

impl ConeSpec {
    /// Number of scalar rows occupied by this cone in $A, b, s, z$.
    #[inline]
    #[must_use]
    pub const fn dim(self) -> usize {
        match self {
            Self::Zero(d) | Self::Nonnegative(d) | Self::SecondOrder(d) => d,
            Self::PsdTriangle(r) => psd_triangle_dim(r),
            Self::Exponential => 3,
        }
    }

    /// Barrier degree $\nu_k$ of this cone in the self-concordant barrier.
    #[inline]
    #[must_use]
    pub const fn degree(self) -> usize {
        match self {
            Self::Zero(_) => 0,
            Self::Nonnegative(d) => d,
            Self::SecondOrder(_) => 1,
            Self::PsdTriangle(r) => r,
            Self::Exponential => 3,
        }
    }

    /// Validate that cone dimensions are well-formed.
    ///
    /// # Errors
    ///
    /// Rejects zero-sized `SecondOrder` or `PsdTriangle` cones.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::Zero(_) | Self::Nonnegative(_) | Self::Exponential => Ok(()),
            Self::SecondOrder(d) => {
                if d == 0 {
                    return Err(Error::InvalidParameter(
                        "SecondOrder cone dimension must be >= 1",
                    ));
                }

                Ok(())
            }
            Self::PsdTriangle(r) => {
                if r == 0 {
                    return Err(Error::InvalidParameter(
                        "PsdTriangle matrix dimension must be >= 1",
                    ));
                }

                Ok(())
            }
        }
    }
}

/// Runtime NT-scaling and Vandenberghe sparse KKT expansion state for a single
/// [`ConeSpec::SecondOrder`] block of dimension $d \ge 2$.
pub(crate) struct SocConeState {
    dim: usize,
    eta: f64,
    w0: f64,
    w1: Vec<f64>,
    lambda: Vec<f64>,
    /// Vandenberghe sparse decomposition vectors `u` (len `d`) and `v1` (len `d - 1`):
    /// $W^2 / \eta^2 = \mathrm{diag}(0.5, 1, \dots, 1) + u u^\top - v v^\top$.
    pub(crate) u_vec: Vec<f64>,
    pub(crate) v1_vec: Vec<f64>,
    /// Reusable scratch vectors for Mehrotra corrector (zero warm allocs).
    ds_tilde: Vec<f64>,
    dz_tilde: Vec<f64>,
    prod: Vec<f64>,
    div: Vec<f64>,
}

impl SocConeState {
    pub(crate) fn new(dim: usize) -> Self {
        let v_len = dim.saturating_sub(1);

        Self {
            dim,
            eta: 1.0,
            w0: 1.0,
            w1: vec![0.0; v_len],
            lambda: vec![0.0; dim],
            u_vec: vec![0.0; dim],
            v1_vec: vec![0.0; v_len],
            ds_tilde: vec![0.0; dim],
            dz_tilde: vec![0.0; dim],
            prod: vec![0.0; dim],
            div: vec![0.0; dim],
        }
    }

    #[inline]
    pub(crate) const fn eta(&self) -> f64 {
        self.eta
    }

    /// Update Nesterov–Todd scaling parameters `(eta, w, lambda, u, v1)` from
    /// strictly interior `(s, z)` with **zero heap allocations**.
    pub(crate) fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> Result<()> {
        let d = self.dim;
        let s_norm2 = soc_res(s);
        let z_norm2 = soc_res(z);

        if s[0] <= 0.0 || z[0] <= 0.0 || s_norm2 <= 0.0 || z_norm2 <= 0.0 {
            return Err(Error::LinearAlgebra("SOC iterate outside cone interior"));
        }

        let omega_s = s_norm2.sqrt();
        let omega_z = z_norm2.sqrt();
        self.eta = (omega_s / omega_z).sqrt();

        let inv_os = 1.0 / omega_s;
        let inv_oz = 1.0 / omega_z;

        let mut dot_bar = (s[0] * inv_os) * (z[0] * inv_oz);

        for i in 1..d {
            dot_bar += (s[i] * inv_os) * (z[i] * inv_oz);
        }

        let gamma = (0.5 * (1.0 + dot_bar)).max(1.0).sqrt();
        let inv_2g = 0.5 / gamma;

        // Normalized NT scaling point w = (s_bar + J z_bar) / (2 * gamma), w0^2 - ||w1||^2 = 1.
        self.w0 = (s[0] * inv_os + z[0] * inv_oz) * inv_2g;

        for i in 1..d {
            self.w1[i - 1] = (s[i] * inv_os - z[i] * inv_oz) * inv_2g;
        }

        // Compute scaled iterate lambda = W z = W^{-1} s.
        apply_soc_w(d, self.eta, self.w0, &self.w1, z, &mut self.lambda);

        // Compute Vandenberghe cancellation-free decomposition:
        // W^2 / eta^2 = diag(0.5, 1, ..., 1) + u u^T - v v^T with v_0 = 0.
        let denom = (2.0 * self.w0 * self.w0 - 1.5).max(0.5);
        let u0 = denom.sqrt();
        let cu = (2.0 * self.w0) / u0;
        let cv = (3.0 / denom).sqrt();

        self.u_vec[0] = u0;

        for i in 1..d {
            let wi = self.w1[i - 1];
            self.u_vec[i] = cu * wi;
            self.v1_vec[i - 1] = cv * wi;
        }

        Ok(())
    }

    /// Compute exact matrix-vector action `out = H * v = W^2 * v` in $O(d)$ with zero allocations.
    pub(crate) fn apply_h(&self, v: &[f64], out: &mut [f64]) {
        let d = self.dim;
        let eta2 = self.eta * self.eta;
        let mut w_dot_v = self.w0 * v[0];

        for i in 1..d {
            w_dot_v += self.w1[i - 1] * v[i];
        }

        let two_wv = 2.0 * w_dot_v;
        out[0] = eta2 * (two_wv * self.w0 - v[0]);

        for i in 1..d {
            out[i] = eta2 * (two_wv * self.w1[i - 1] + v[i]);
        }
    }

    /// Compute combined Mehrotra RHS:
    /// $d_s = -s + W (\lambda \backslash (\sigma \mu e - (W^{-1} \Delta s^{\text{aff}}) \circ (W \Delta z^{\text{aff}})))$.
    pub(crate) fn combined_ds(
        &mut self,
        s: &[f64],
        ds_aff: &[f64],
        dz_aff: &[f64],
        sigma_mu: f64,
        use_higher_order: bool,
        out: &mut [f64],
    ) {
        let d = self.dim;
        let eta = self.eta;
        let inv_eta = 1.0 / eta;
        let w0 = self.w0;

        if use_higher_order {
            // ds_tilde = W^{-1} ds_aff
            let mut w1_ds = 0.0_f64;

            for i in 1..d {
                w1_ds += self.w1[i - 1] * ds_aff[i];
            }

            let cs = -ds_aff[0] + w1_ds / (1.0 + w0);
            self.ds_tilde[0] = inv_eta * (w0 * ds_aff[0] - w1_ds);

            for i in 1..d {
                self.ds_tilde[i] = inv_eta * (ds_aff[i] + cs * self.w1[i - 1]);
            }

            // dz_tilde = W dz_aff
            let mut w1_dz = 0.0_f64;

            for i in 1..d {
                w1_dz += self.w1[i - 1] * dz_aff[i];
            }

            let cz = dz_aff[0] + w1_dz / (1.0 + w0);
            self.dz_tilde[0] = eta * (w0 * dz_aff[0] + w1_dz);

            for i in 1..d {
                self.dz_tilde[i] = eta * (dz_aff[i] + cz * self.w1[i - 1]);
            }

            // rhs_j = sigma_mu * e - ds_tilde o dz_tilde
            let mut dot_sd = self.ds_tilde[0] * self.dz_tilde[0];

            for i in 1..d {
                dot_sd += self.ds_tilde[i] * self.dz_tilde[i];
            }

            self.prod[0] = sigma_mu - dot_sd;

            for i in 1..d {
                self.prod[i] =
                    -(self.ds_tilde[0] * self.dz_tilde[i] + self.dz_tilde[0] * self.ds_tilde[i]);
            }
        } else {
            self.prod[0] = sigma_mu;
            self.prod[1..d].fill(0.0);
        }

        // Jordan division: div = lambda \ prod
        let l0 = self.lambda[0];
        let mut l1_dot_p1 = 0.0_f64;
        let mut l1_sq = 0.0_f64;

        for i in 1..d {
            l1_dot_p1 += self.lambda[i] * self.prod[i];
            l1_sq += self.lambda[i] * self.lambda[i];
        }

        let det = (l0 * l0 - l1_sq).max(1e-30);
        let div0 = (l0 * self.prod[0] - l1_dot_p1) / det;
        self.div[0] = div0;

        for i in 1..d {
            self.div[i] = (self.prod[i] - div0 * self.lambda[i]) / l0.max(1e-30);
        }

        // out = -s + W * div
        let mut w1_div = 0.0_f64;

        for i in 1..d {
            w1_div += self.w1[i - 1] * self.div[i];
        }

        let cd = self.div[0] + w1_div / (1.0 + w0);
        out[0] = -s[0] + eta * (w0 * self.div[0] + w1_div);

        for i in 1..d {
            out[i] = -s[i] + eta * (self.div[i] + cd * self.w1[i - 1]);
        }
    }
}

/// Compute `out = W * v` for an SOC NT scaling point `(eta, w0, w1)` in $O(d)$
/// with zero allocations.
fn apply_soc_w(d: usize, eta: f64, w0: f64, w1: &[f64], v: &[f64], out: &mut [f64]) {
    let mut w1_dot_v1 = 0.0_f64;

    for i in 1..d {
        w1_dot_v1 += w1[i - 1] * v[i];
    }

    let c = v[0] + w1_dot_v1 / (1.0 + w0);
    out[0] = eta * (w0 * v[0] + w1_dot_v1);

    for i in 1..d {
        out[i] = eta * (v[i] + c * w1[i - 1]);
    }
}

/// Lorentz quadratic form $v_0^2 - \|v_1\|_2^2$ for a second-order cone vector.
#[inline]
pub(crate) fn soc_res(v: &[f64]) -> f64 {
    let mut u2 = 0.0_f64;

    for &vi in &v[1..] {
        u2 += vi * vi;
    }

    v[0] * v[0] - u2
}

/// Exact step-to-boundary $\sup \{\alpha \in [0, \alpha_{\max}] : v + \alpha d \in \text{SOC}\}$
/// in $O(d)$ with zero allocations.
pub(crate) fn soc_step_length(v: &[f64], d: &[f64], alpha_max: f64) -> f64 {
    let n = v.len();

    if n == 1 {
        return if d[0] < 0.0 {
            (-v[0] / d[0]).min(alpha_max).max(0.0)
        } else {
            alpha_max
        };
    }

    // Check scalar head bound v0 + alpha * d0 >= 0 first.
    let mut a_cap = alpha_max;

    if d[0] < 0.0 {
        a_cap = a_cap.min(-v[0] / d[0]);
    }

    // Quadratic inequality: (v0 + a d0)^2 - ||v1 + a d1||^2 >= 0
    // => a^2 (d0^2 - ||d1||^2) + 2 a (v0 d0 - v1^T d1) + (v0^2 - ||v1||^2) >= 0.
    let c = soc_res(v);

    if c <= 0.0 {
        return 0.0;
    }

    let a_coef = soc_res(d);
    let mut v1_d1 = 0.0_f64;

    for i in 1..n {
        v1_d1 += v[i] * d[i];
    }

    let b_half = v[0] * d[0] - v1_d1;

    if a_coef >= 0.0 {
        // Convex-upward parabola or linear; boundary hit only if b_half < 0 and disc >= 0.
        if b_half >= 0.0 {
            return a_cap.max(0.0);
        }

        let disc = b_half * b_half - a_coef * c;

        if disc <= 0.0 {
            return a_cap.max(0.0);
        }

        let root = c / (-b_half + disc.sqrt());
        return root.min(a_cap).max(0.0);
    }

    // Concave-downward parabola (a_coef < 0): unique positive root.
    let disc = (b_half * b_half - a_coef * c).max(0.0);
    let sqrt_disc = disc.sqrt();
    let root = if b_half >= 0.0 {
        (-b_half - sqrt_disc) / a_coef
    } else {
        c / (-b_half + sqrt_disc)
    };

    root.min(a_cap).max(0.0)
}

/// Shift a SOC vector into the strict cone interior with margin >= 1.0.
pub(crate) fn soc_shift_to_cone(v: &mut [f64]) {
    let mut u2 = 0.0_f64;

    for &vi in &v[1..] {
        u2 += vi * vi;
    }

    let u_norm = u2.sqrt();
    let margin = v[0] - u_norm;

    if margin < 1.0 {
        v[0] = u_norm + 1.0;
    }
}

/// Runtime state for a single cone block inside [`crate::ConicIpWorkspace`].
pub(crate) enum ConeRuntime {
    Zero {
        offset: usize,
        dim: usize,
    },
    Nonnegative {
        offset: usize,
        dim: usize,
    },
    SecondOrder {
        offset: usize,
        dim: usize,
        /// Extra KKT row indices `(u_row, v_row)` when `dim >= 2`.
        extra_u_idx: Option<usize>,
        extra_v_idx: Option<usize>,
        state: SocConeState,
    },
    PsdTriangle {
        offset: usize,
        side: usize,
        dim: usize,
        ws: Box<PsdConeWorkspace>,
    },
    Exponential {
        offset: usize,
        state: ExpConeState,
    },
}

impl ConeRuntime {
    /// Construct pre-allocated runtime state for a cone block starting at `offset`.
    pub(crate) fn new(
        spec: ConeSpec,
        offset: usize,
        next_extra_kkt_idx: &mut usize,
    ) -> Result<Self> {
        spec.validate()?;

        match spec {
            ConeSpec::Zero(dim) => Ok(Self::Zero { offset, dim }),
            ConeSpec::Nonnegative(dim) => Ok(Self::Nonnegative { offset, dim }),
            ConeSpec::SecondOrder(dim) => {
                let (extra_u_idx, extra_v_idx) = if dim >= 2 {
                    let u_idx = *next_extra_kkt_idx;
                    let v_idx = u_idx + 1;
                    *next_extra_kkt_idx += 2;
                    (Some(u_idx), Some(v_idx))
                } else {
                    (None, None)
                };

                Ok(Self::SecondOrder {
                    offset,
                    dim,
                    extra_u_idx,
                    extra_v_idx,
                    state: SocConeState::new(dim),
                })
            }
            ConeSpec::PsdTriangle(side) => Ok(Self::PsdTriangle {
                offset,
                side,
                dim: psd_triangle_dim(side),
                ws: Box::new(PsdConeWorkspace::new(side)),
            }),
            ConeSpec::Exponential => Ok(Self::Exponential {
                offset,
                state: ExpConeState::new(),
            }),
        }
    }

    #[inline]
    pub(crate) const fn dim(&self) -> usize {
        match self {
            Self::Zero { dim, .. }
            | Self::Nonnegative { dim, .. }
            | Self::SecondOrder { dim, .. }
            | Self::PsdTriangle { dim, .. } => *dim,
            Self::Exponential { .. } => 3,
        }
    }

    #[inline]
    pub(crate) const fn degree(&self) -> usize {
        match self {
            Self::Zero { .. } => 0,
            Self::Nonnegative { dim, .. } => *dim,
            Self::SecondOrder { .. } => 1,
            Self::PsdTriangle { side, .. } => *side,
            Self::Exponential { .. } => 3,
        }
    }
}
