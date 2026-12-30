//! Lightweight online multi-output ridge / RBF warm-start predictor with
//! incremental Cholesky & Sherman–Morrison updates, confidence-gated fallback,
//! and zero warm-loop heap allocations.
//!
//! Designed to map design and PVT parameter vectors $\theta \in \mathbb{R}^d$
//! to high-dimensional initial guesses $x_0(\theta) \in \mathbb{R}^n$ (such as
//! DC operating points, Harmonic Balance Fourier spectra, or interior-point
//! primal/dual multipliers) so downstream exact Newton / GMRES solvers still
//! converge to `1e-12` exact residual while cutting iteration counts by
//! `>= 3×`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result};

use crate::cholesky_inc::IncrementalCholesky;

const SQRT_5: f64 = 2.236_067_977_499_79;

/// Kernel / parametric regression mode for [`WarmStartPredictor`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WarmStartMode {
    /// Matérn-5/2 kernel ridge regression with optional affine trend term
    /// $\text{linear\_trend} \cdot (1 + \langle \tilde{\theta}, \tilde{\theta}' \rangle)$
    /// maintained via $O(m^2 + m n)$ incremental Cholesky + exact rank-1 Schur
    /// weight updates.
    Matern52Rbf {
        /// Isotropic length scale in normalized parameter coordinates (`> 0.0`).
        length_scale: f64,
        /// Non-negative affine trend variance weight (`0.0` disables linear trend).
        linear_trend: f64,
    },
    /// Squared-exponential (Gaussian) RBF kernel ridge regression with optional
    /// affine trend term maintained via incremental Cholesky + exact rank-1
    /// Schur updates.
    GaussianRbf {
        /// Isotropic length scale in normalized parameter coordinates (`> 0.0`).
        length_scale: f64,
        /// Non-negative affine trend variance weight (`0.0` disables linear trend).
        linear_trend: f64,
    },
    /// Parametric multi-output ridge regression $\hat{x}_0(\theta) = W^\top [1, \tilde{\theta}]$
    /// updated online in $O((d + 1)^2 + (d + 1) n)$ flops via exact
    /// Sherman–Morrison recursive least squares (unlimited observation history).
    LinearRidge,
}

impl Default for WarmStartMode {
    fn default() -> Self {
        Self::Matern52Rbf {
            length_scale: 1.0,
            linear_trend: 0.1,
        }
    }
}

/// Fallback behavior when [`WarmStartPredictor`] rejects a surrogate warm start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WarmStartFallbackPolicy {
    /// Copy the caller-provided cold-start `fallback` vector directly.
    #[default]
    UseCallerFallback,
    /// Copy the nearest previously solved exact state vector (falling back to
    /// `fallback` if history is empty).
    NearestObserved,
    /// Blend the surrogate prediction with `fallback` using the confidence
    /// score whenever the prediction is finite and in bounds (`fallback`
    /// otherwise).
    BlendWithFallback,
}

/// Reason why a warm-start query fell back rather than accepting the raw
/// surrogate prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WarmStartFallbackReason {
    /// Fewer than `min_observations` solved states have been recorded.
    InsufficientHistory,
    /// Posterior predictive confidence fell below `min_confidence`.
    LowConfidence,
    /// Query parameter lies farther than `max_extrapolation_dist` from the
    /// nearest observed design/PVT point.
    ExtrapolationTooFar,
    /// Predicted initial guess violated configured `[output_lower, output_upper]`
    /// safety bounds.
    OutOfBounds,
    /// Surrogate produced a non-finite entry.
    NonFinitePrediction,
}

/// Configuration for [`WarmStartPredictor`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WarmStartOptions {
    /// Regression / kernel family (default `Matern52Rbf { length_scale: 1.0, linear_trend: 0.1 }`).
    pub mode: WarmStartMode,
    /// Positive ridge / nugget regularization $\lambda > 0$ (default `1e-6`).
    pub regularization: f64,
    /// Maximum stored basis / history capacity for RBF/Matérn sliding window
    /// and nearest-neighbor distance tracking (default `64`).
    pub max_basis: usize,
    /// Minimum observations required before surrogate predictions are trusted
    /// (default `2`).
    pub min_observations: usize,
    /// Minimum posterior confidence in `[0.0, 1.0]` required to accept the
    /// surrogate prediction (default `0.25`).
    pub min_confidence: f64,
    /// Maximum normalized Euclidean distance to the nearest observed parameter
    /// point allowed for surrogate acceptance (`f64::INFINITY` disables the
    /// distance gate; default `3.0`).
    pub max_extrapolation_dist: f64,
    /// Action taken when confidence, distance, or bounds gating rejects the
    /// surrogate prediction (default [`WarmStartFallbackPolicy::UseCallerFallback`]).
    pub fallback_policy: WarmStartFallbackPolicy,
    /// Minimum normalized Euclidean distance below which an incoming RBF
    /// observation refreshes the existing basis row in place rather than
    /// inserting a near-duplicate row (default `1e-7`).
    pub duplicate_tol: f64,
}

impl Default for WarmStartOptions {
    fn default() -> Self {
        Self {
            mode: WarmStartMode::default(),
            regularization: 1e-6,
            max_basis: 64,
            min_observations: 2,
            min_confidence: 0.25,
            max_extrapolation_dist: 3.0,
            fallback_policy: WarmStartFallbackPolicy::UseCallerFallback,
            duplicate_tol: 1e-7,
        }
    }
}

impl WarmStartOptions {
    fn validate(&self) -> Result<()> {
        if !self.regularization.is_finite() || self.regularization <= 0.0 {
            return Err(Error::InvalidParameter(
                "regularization must be finite and strictly positive",
            ));
        }

        if self.max_basis == 0 {
            return Err(Error::InvalidParameter("max_basis must be >= 1"));
        }

        if !self.min_confidence.is_finite()
            || self.min_confidence < 0.0
            || self.min_confidence > 1.0
        {
            return Err(Error::InvalidParameter(
                "min_confidence must lie in [0.0, 1.0]",
            ));
        }

        if self.max_extrapolation_dist.is_nan() || self.max_extrapolation_dist < 0.0 {
            return Err(Error::InvalidParameter(
                "max_extrapolation_dist must be non-negative (or +inf)",
            ));
        }

        if !self.duplicate_tol.is_finite() || self.duplicate_tol < 0.0 {
            return Err(Error::InvalidParameter(
                "duplicate_tol must be finite and non-negative",
            ));
        }

        match self.mode {
            WarmStartMode::Matern52Rbf {
                length_scale,
                linear_trend,
            }
            | WarmStartMode::GaussianRbf {
                length_scale,
                linear_trend,
            } => {
                if !length_scale.is_finite() || length_scale <= 0.0 {
                    return Err(Error::InvalidParameter(
                        "kernel length_scale must be finite and strictly positive",
                    ));
                }

                if !linear_trend.is_finite() || linear_trend < 0.0 {
                    return Err(Error::InvalidParameter(
                        "linear_trend must be finite and non-negative",
                    ));
                }
            }
            WarmStartMode::LinearRidge => {}
        }

        Ok(())
    }
}

/// Decision diagnostics returned by every [`WarmStartPredictor`] prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WarmStartDecision {
    /// `true` iff the surrogate prediction passed all confidence, distance,
    /// and bounds checks and was written directly into `out`.
    pub used_surrogate: bool,
    /// Posterior confidence score in `[0.0, 1.0]` (`1.0` = exact interpolation
    /// site; `0.0` = pure prior uncertainty).
    pub confidence: f64,
    /// Relative posterior predictive standard deviation in `[0.0, 1.0]`.
    pub relative_std: f64,
    /// Normalized Euclidean distance to the nearest observed parameter vector
    /// (`f64::INFINITY` if history is empty).
    pub min_scaled_distance: f64,
    /// Slot index of the nearest observed point in history, if any.
    pub nearest_index: Option<usize>,
    /// Reason fallback was triggered when `!used_surrogate`, else `None`.
    pub fallback_reason: Option<WarmStartFallbackReason>,
}

/// Cumulative usage telemetry recorded by [`WarmStartPredictor`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WarmStartTelemetry {
    /// Total exact solutions ingested via [`WarmStartPredictor::observe`].
    pub observations: usize,
    /// Total warm-start predictions queried.
    pub predictions_total: usize,
    /// Predictions where the surrogate guess passed confidence gating.
    pub surrogate_accepted: usize,
    /// Predictions where fallback policy was triggered.
    pub fallbacks_triggered: usize,
}

impl WarmStartTelemetry {
    /// Fraction of warm-start queries accepted by the surrogate gate.
    #[inline]
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.predictions_total == 0 {
            0.0
        } else {
            (self.surrogate_accepted as f64) / (self.predictions_total as f64)
        }
    }
}

/// Pre-allocated scratch buffers enabling zero-allocation shared-reference
/// prediction via [`WarmStartPredictor::predict_with_workspace`].
#[derive(Clone, Debug)]
pub struct WarmStartWorkspace {
    theta_buf: Vec<f64>,
    k_star: Vec<f64>,
    v_buf: Vec<f64>,
    phi_buf: Vec<f64>,
    p_phi_buf: Vec<f64>,
}

impl WarmStartWorkspace {
    /// Allocate scratch buffers sized for `input_dim` and `max_basis`.
    #[must_use]
    pub fn with_capacity(input_dim: usize, max_basis: usize) -> Self {
        let feat_dim = input_dim + 1;

        Self {
            theta_buf: vec![0.0_f64; input_dim],
            k_star: vec![0.0_f64; max_basis],
            v_buf: vec![0.0_f64; max_basis],
            phi_buf: vec![0.0_f64; feat_dim],
            p_phi_buf: vec![0.0_f64; feat_dim],
        }
    }

    fn ensure_dims(&mut self, input_dim: usize, max_basis: usize) {
        let feat_dim = input_dim + 1;

        if self.theta_buf.len() < input_dim {
            self.theta_buf.resize(input_dim, 0.0);
        }

        if self.k_star.len() < max_basis {
            self.k_star.resize(max_basis, 0.0);
        }

        if self.v_buf.len() < max_basis {
            self.v_buf.resize(max_basis, 0.0);
        }

        if self.phi_buf.len() < feat_dim {
            self.phi_buf.resize(feat_dim, 0.0);
        }

        if self.p_phi_buf.len() < feat_dim {
            self.p_phi_buf.resize(feat_dim, 0.0);
        }
    }
}

/// Online multi-output ridge / RBF warm-start predictor with incremental
/// Cholesky & Sherman–Morrison updates and confidence-gated fallback.
///
/// All observation updates (`observe`) and predictions (`predict_into`,
/// `predict_with_workspace`) perform **zero heap allocations** after
/// construction!
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WarmStartPredictor {
    input_dim: usize,
    output_dim: usize,
    options: WarmStartOptions,
    theta_offset: Vec<f64>,
    theta_inv_scale: Vec<f64>,
    output_lower: Option<Vec<f64>>,
    output_upper: Option<Vec<f64>>,
    // Ring / basis storage (size `max_basis * input_dim` and `max_basis * output_dim`).
    count: usize,
    total_observed: usize,
    ring_cursor: usize,
    thetas_scaled: Vec<f64>,
    solutions: Vec<f64>,
    // RBF / Matern52 incremental Cholesky state.
    chol: IncrementalCholesky,
    kernel_weights: Vec<f64>,
    // LinearRidge Sherman–Morrison state (order `feat_dim = input_dim + 1`).
    inv_gram: Vec<f64>,
    lin_weights: Vec<f64>,
    // Pre-allocated internal scratch buffers (zero warm-loop heap allocations).
    theta_buf: Vec<f64>,
    k_star: Vec<f64>,
    v_buf: Vec<f64>,
    u_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
    sol_col_buf: Vec<f64>,
    err_buf: Vec<f64>,
    phi_buf: Vec<f64>,
    p_phi_buf: Vec<f64>,
    telemetry: WarmStartTelemetry,
}

impl WarmStartPredictor {
    /// Construct a pre-allocated warm-start predictor mapping
    /// $\theta \in \mathbb{R}^{\text{input\_dim}}$ to
    /// $x_0(\theta) \in \mathbb{R}^{\text{output\_dim}}$.
    ///
    /// # Errors
    ///
    /// Rejects `input_dim == 0`, `output_dim == 0`, or invalid
    /// [`WarmStartOptions`].
    pub fn new(input_dim: usize, output_dim: usize, options: WarmStartOptions) -> Result<Self> {
        if input_dim == 0 {
            return Err(Error::InvalidParameter("input_dim must be >= 1"));
        }

        if output_dim == 0 {
            return Err(Error::InvalidParameter("output_dim must be >= 1"));
        }

        options.validate()?;

        let cap = options.max_basis;
        let feat_dim = input_dim + 1;
        let is_linear = matches!(options.mode, WarmStartMode::LinearRidge);

        let chol = if is_linear {
            IncrementalCholesky::with_capacity(0)
        } else {
            IncrementalCholesky::with_capacity(cap)
        };

        let kernel_weights = if is_linear {
            Vec::new()
        } else {
            vec![0.0_f64; cap * output_dim]
        };

        let mut inv_gram = if is_linear {
            vec![0.0_f64; feat_dim * feat_dim]
        } else {
            Vec::new()
        };

        if is_linear {
            let inv_reg = 1.0 / options.regularization;

            for i in 0..feat_dim {
                inv_gram[i * feat_dim + i] = inv_reg;
            }
        }

        let lin_weights = if is_linear {
            vec![0.0_f64; feat_dim * output_dim]
        } else {
            Vec::new()
        };

        Ok(Self {
            input_dim,
            output_dim,
            options,
            theta_offset: vec![0.0_f64; input_dim],
            theta_inv_scale: vec![1.0_f64; input_dim],
            output_lower: None,
            output_upper: None,
            count: 0,
            total_observed: 0,
            ring_cursor: 0,
            thetas_scaled: vec![0.0_f64; cap * input_dim],
            solutions: vec![0.0_f64; cap * output_dim],
            chol,
            kernel_weights,
            inv_gram,
            lin_weights,
            theta_buf: vec![0.0_f64; input_dim],
            k_star: vec![0.0_f64; cap],
            v_buf: vec![0.0_f64; cap],
            u_buf: vec![0.0_f64; cap],
            rhs_buf: vec![0.0_f64; cap],
            sol_col_buf: vec![0.0_f64; cap],
            err_buf: vec![0.0_f64; output_dim],
            phi_buf: vec![0.0_f64; feat_dim],
            p_phi_buf: vec![0.0_f64; feat_dim],
            telemetry: WarmStartTelemetry::default(),
        })
    }

    /// Configure per-axis input normalization $\tilde{\theta}_j = (\theta_j - \text{offset}_j) / \text{scale}_j$.
    ///
    /// Should be called prior to recording observations so all stored basis
    /// vectors share a consistent coordinate normalization.
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths or non-positive / non-finite scales.
    pub fn with_input_scales(mut self, offset: &[f64], scale: &[f64]) -> Result<Self> {
        if offset.len() != self.input_dim {
            return Err(Error::DimensionMismatch {
                expected: self.input_dim,
                actual: offset.len(),
            });
        }

        if scale.len() != self.input_dim {
            return Err(Error::DimensionMismatch {
                expected: self.input_dim,
                actual: scale.len(),
            });
        }

        for j in 0..self.input_dim {
            if !offset[j].is_finite() || !scale[j].is_finite() || scale[j] <= 0.0 {
                return Err(Error::InvalidParameter(
                    "input offset must be finite and scale must be finite and > 0.0",
                ));
            }

            self.theta_offset[j] = offset[j];
            self.theta_inv_scale[j] = 1.0 / scale[j];
        }

        Ok(self)
    }

    /// Configure optional component-wise safety bounds `[lower, upper]` on
    /// predicted initial guesses. Any prediction violating these bounds
    /// triggers [`WarmStartFallbackReason::OutOfBounds`].
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths, `NaN` values, or `lower[j] > upper[j]`.
    pub fn with_output_bounds(mut self, lower: Vec<f64>, upper: Vec<f64>) -> Result<Self> {
        if lower.len() != self.output_dim {
            return Err(Error::DimensionMismatch {
                expected: self.output_dim,
                actual: lower.len(),
            });
        }

        if upper.len() != self.output_dim {
            return Err(Error::DimensionMismatch {
                expected: self.output_dim,
                actual: upper.len(),
            });
        }

        for j in 0..self.output_dim {
            if lower[j].is_nan() || upper[j].is_nan() || lower[j] > upper[j] {
                return Err(Error::InvalidParameter(
                    "output bounds must be non-NaN with lower[j] <= upper[j]",
                ));
            }
        }

        self.output_lower = Some(lower);
        self.output_upper = Some(upper);

        Ok(self)
    }

    /// Input parameter dimension $d$.
    #[inline]
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Output state vector dimension $n$.
    #[inline]
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Active predictor options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> WarmStartOptions {
        self.options
    }

    /// Number of stored basis/history points (`<= max_basis`).
    #[inline]
    #[must_use]
    pub const fn basis_len(&self) -> usize {
        self.count
    }

    /// Total number of exact observations ingested.
    #[inline]
    #[must_use]
    pub const fn observations(&self) -> usize {
        self.total_observed
    }

    /// Cumulative warm-start telemetry.
    #[inline]
    #[must_use]
    pub const fn telemetry(&self) -> WarmStartTelemetry {
        self.telemetry
    }

    /// Reset all learned state and telemetry while retaining pre-allocated
    /// buffers (**zero heap allocations**).
    pub fn reset(&mut self) {
        self.count = 0;
        self.total_observed = 0;
        self.ring_cursor = 0;
        self.chol.clear();

        if matches!(self.options.mode, WarmStartMode::LinearRidge) {
            let feat_dim = self.input_dim + 1;
            let inv_reg = 1.0 / self.options.regularization;

            self.inv_gram.fill(0.0);

            for i in 0..feat_dim {
                self.inv_gram[i * feat_dim + i] = inv_reg;
            }

            self.lin_weights.fill(0.0);
        } else {
            self.kernel_weights.fill(0.0);
        }

        self.telemetry = WarmStartTelemetry::default();
    }

    /// Ingest one exact converged `(theta, solution)` pair, updating the
    /// multi-output predictor incrementally with **zero heap allocations**.
    ///
    /// - In `Matern52Rbf` / `GaussianRbf` modes: executes an $O(m^2 + m n)$
    ///   incremental Cholesky border append + exact rank-1 Schur multi-output
    ///   weight update (or backward-stable Givens eviction when full).
    /// - In `LinearRidge` mode: executes an exact $O((d + 1)^2 + (d + 1) n)$
    ///   Sherman–Morrison recursive least squares update.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-finite inputs.
    pub fn observe(&mut self, theta: &[f64], solution: &[f64]) -> Result<()> {
        if theta.len() != self.input_dim {
            return Err(Error::DimensionMismatch {
                expected: self.input_dim,
                actual: theta.len(),
            });
        }

        if solution.len() != self.output_dim {
            return Err(Error::DimensionMismatch {
                expected: self.output_dim,
                actual: solution.len(),
            });
        }

        for j in 0..self.input_dim {
            let val = theta[j];

            if !val.is_finite() {
                return Err(Error::NonFinite);
            }

            self.theta_buf[j] = (val - self.theta_offset[j]) * self.theta_inv_scale[j];
        }

        for &s in solution {
            if !s.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        match self.options.mode {
            WarmStartMode::LinearRidge => self.observe_linear_ridge(solution),
            WarmStartMode::Matern52Rbf { .. } | WarmStartMode::GaussianRbf { .. } => {
                self.observe_kernel_rbf(solution)?;
            }
        }

        self.total_observed = self.total_observed.saturating_add(1);
        self.telemetry.observations = self.telemetry.observations.saturating_add(1);

        Ok(())
    }

    /// Predict a confidence-gated initial guess for `theta` directly into
    /// `out` using internal pre-allocated scratch (**zero heap allocations**).
    ///
    /// Updates [`Self::telemetry`] with acceptance / fallback counts.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-finite `theta` / `fallback`.
    pub fn predict_into(
        &mut self,
        theta: &[f64],
        fallback: &[f64],
        out: &mut [f64],
    ) -> Result<WarmStartDecision> {
        self.validate_predict_slices(theta, fallback, out)?;

        for j in 0..self.input_dim {
            self.theta_buf[j] = (theta[j] - self.theta_offset[j]) * self.theta_inv_scale[j];
        }

        let decision = self.predict_normalized_core(fallback, out)?;

        self.telemetry.predictions_total = self.telemetry.predictions_total.saturating_add(1);

        if decision.used_surrogate {
            self.telemetry.surrogate_accepted = self.telemetry.surrogate_accepted.saturating_add(1);
        } else {
            self.telemetry.fallbacks_triggered =
                self.telemetry.fallbacks_triggered.saturating_add(1);
        }

        Ok(decision)
    }

    /// Immutable, zero-allocation prediction using caller-owned
    /// [`WarmStartWorkspace`] (ideal for concurrent shared-read evaluation
    /// across worker threads).
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or non-finite `theta` / `fallback`.
    pub fn predict_with_workspace(
        &self,
        theta: &[f64],
        fallback: &[f64],
        out: &mut [f64],
        ws: &mut WarmStartWorkspace,
    ) -> Result<WarmStartDecision> {
        self.validate_predict_slices(theta, fallback, out)?;

        ws.ensure_dims(self.input_dim, self.options.max_basis);

        for j in 0..self.input_dim {
            ws.theta_buf[j] = (theta[j] - self.theta_offset[j]) * self.theta_inv_scale[j];
        }

        predict_core_shared(
            self,
            &ws.theta_buf[..self.input_dim],
            &mut ws.k_star,
            &mut ws.v_buf,
            &mut ws.phi_buf,
            &mut ws.p_phi_buf,
            fallback,
            out,
        )
    }

    fn validate_predict_slices(&self, theta: &[f64], fallback: &[f64], out: &[f64]) -> Result<()> {
        if theta.len() != self.input_dim {
            return Err(Error::DimensionMismatch {
                expected: self.input_dim,
                actual: theta.len(),
            });
        }

        if fallback.len() != self.output_dim {
            return Err(Error::DimensionMismatch {
                expected: self.output_dim,
                actual: fallback.len(),
            });
        }

        if out.len() != self.output_dim {
            return Err(Error::DimensionMismatch {
                expected: self.output_dim,
                actual: out.len(),
            });
        }

        for &v in theta {
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        for &v in fallback {
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        Ok(())
    }

    fn observe_linear_ridge(&mut self, solution: &[f64]) {
        let d = self.input_dim;
        let n = self.output_dim;
        let p = d + 1;

        self.phi_buf[0] = 1.0;
        self.phi_buf[1..p].copy_from_slice(&self.theta_buf[..d]);

        // q = P * phi
        for r in 0..p {
            let row = &self.inv_gram[r * p..(r + 1) * p];
            let mut acc = 0.0_f64;

            for c in 0..p {
                acc += row[c] * self.phi_buf[c];
            }

            self.p_phi_buf[r] = acc;
        }

        let mut phi_p_phi = 0.0_f64;

        for r in 0..p {
            phi_p_phi += self.phi_buf[r] * self.p_phi_buf[r];
        }

        let inv_denom = 1.0 / (1.0 + phi_p_phi.max(0.0));

        // Residual error e = solution - W^T * phi
        for j in 0..n {
            let mut pred_j = 0.0_f64;

            for r in 0..p {
                pred_j += self.phi_buf[r] * self.lin_weights[r * n + j];
            }

            self.err_buf[j] = solution[j] - pred_j;
        }

        // Exact recursive ridge weight update: W <- W + (q / (1 + phi^T q)) * e^T
        for r in 0..p {
            let gain = self.p_phi_buf[r] * inv_denom;
            let row_off = r * n;

            for j in 0..n {
                self.lin_weights[row_off + j] += gain * self.err_buf[j];
            }
        }

        // Exact Sherman–Morrison covariance update: P <- P - (q q^T) / (1 + phi^T q)
        for r in 0..p {
            let gain_r = self.p_phi_buf[r] * inv_denom;

            for c in 0..=r {
                let updated = self.inv_gram[r * p + c] - gain_r * self.p_phi_buf[c];
                self.inv_gram[r * p + c] = updated;
                self.inv_gram[c * p + r] = updated;
            }
        }

        // Store recent normalized point and solution in ring buffer for distance / NearestObserved.
        let slot = if self.count < self.options.max_basis {
            let s = self.count;
            self.count += 1;
            s
        } else {
            let s = self.ring_cursor;
            self.ring_cursor = (self.ring_cursor + 1) % self.options.max_basis;
            s
        };

        self.thetas_scaled[slot * d..(slot + 1) * d].copy_from_slice(&self.theta_buf[..d]);
        self.solutions[slot * n..(slot + 1) * n].copy_from_slice(solution);
    }

    fn observe_kernel_rbf(&mut self, solution: &[f64]) -> Result<()> {
        let d = self.input_dim;
        let n = self.output_dim;
        let dup_tol_sq = self.options.duplicate_tol * self.options.duplicate_tol;

        // Check for near-duplicate basis point and update its target in place.
        if self.count > 0 && dup_tol_sq > 0.0 {
            for i in 0..self.count {
                let row = &self.thetas_scaled[i * d..(i + 1) * d];

                if sq_dist(&self.theta_buf[..d], row) <= dup_tol_sq {
                    self.solutions[i * n..(i + 1) * n].copy_from_slice(solution);
                    self.recompute_kernel_weights()?;

                    return Ok(());
                }
            }
        }

        let mut evicted = false;

        if self.count == self.options.max_basis {
            // Evict oldest basis point (slot 0) via backward-stable Givens downdate.
            self.chol.remove_row(0)?;

            let remaining = self.count - 1;

            if remaining > 0 {
                self.thetas_scaled.copy_within(d..(self.count * d), 0);
                self.solutions.copy_within(n..(self.count * n), 0);
            }

            self.count = remaining;
            evicted = true;
        }

        let m = self.count;

        for i in 0..m {
            let row = &self.thetas_scaled[i * d..(i + 1) * d];
            self.k_star[i] = eval_kernel(self.options.mode, &self.theta_buf[..d], row);
        }

        let diag = eval_kernel(
            self.options.mode,
            &self.theta_buf[..d],
            &self.theta_buf[..d],
        ) + self.options.regularization;

        // If not evicted, compute prediction residual BEFORE appending to Cholesky.
        if !evicted {
            for j in 0..n {
                let mut pred_j = 0.0_f64;

                for i in 0..m {
                    pred_j += self.k_star[i] * self.kernel_weights[i * n + j];
                }

                self.err_buf[j] = solution[j] - pred_j;
            }
        }

        // Attempt O(m^2) Cholesky border append; if nearly singular, refresh nearest point.
        if self.chol.append_row(&self.k_star[..m], diag).is_err() {
            if m > 0 {
                let mut best_idx = 0_usize;
                let mut best_d2 = f64::INFINITY;

                for i in 0..m {
                    let row = &self.thetas_scaled[i * d..(i + 1) * d];
                    let d2 = sq_dist(&self.theta_buf[..d], row);

                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = i;
                    }
                }

                self.solutions[best_idx * n..(best_idx + 1) * n].copy_from_slice(solution);
                self.recompute_kernel_weights()?;

                return Ok(());
            }

            return Err(Error::LinearAlgebra(
                "warm-start kernel Cholesky append failed on empty basis",
            ));
        }

        // Commit the new point and solution into slot `m`.
        self.thetas_scaled[m * d..(m + 1) * d].copy_from_slice(&self.theta_buf[..d]);
        self.solutions[m * n..(m + 1) * n].copy_from_slice(solution);
        self.count = m + 1;

        if evicted || m == 0 {
            self.recompute_kernel_weights()?;

            return Ok(());
        }

        // Exact O(m^2 + m * n) rank-1 Schur complement update for W_new = K_new^{-1} X_new:
        // L_{m, 0..m} = v = L_old^{-1} k_*, L_{m, m} = sqrt(diag - ||v||^2).
        for i in 0..m {
            self.v_buf[i] = self.chol.get(m, i);
        }

        self.v_buf[m] = 0.0;

        // Solve L_new^T * u = [v; 0] => u[0..m] = L_old^{-T} * v = K_old^{-1} * k_*!
        self.chol
            .solve_upper_t(&self.v_buf[..m + 1], &mut self.u_buf[..m + 1])?;

        let l_mm = self.chol.get(m, m);
        let inv_schur = 1.0 / (l_mm * l_mm);
        let new_row_off = m * n;

        for j in 0..n {
            self.kernel_weights[new_row_off + j] = self.err_buf[j] * inv_schur;
        }

        for i in 0..m {
            let ui = self.u_buf[i];
            let row_off = i * n;

            for j in 0..n {
                self.kernel_weights[row_off + j] -= ui * self.kernel_weights[new_row_off + j];
            }
        }

        Ok(())
    }

    fn recompute_kernel_weights(&mut self) -> Result<()> {
        let m = self.count;
        let n = self.output_dim;

        if m == 0 {
            return Ok(());
        }

        for j in 0..n {
            for i in 0..m {
                self.rhs_buf[i] = self.solutions[i * n + j];
            }

            self.chol.solve_spd(
                &self.rhs_buf[..m],
                &mut self.v_buf[..m],
                &mut self.sol_col_buf[..m],
            )?;

            for i in 0..m {
                self.kernel_weights[i * n + j] = self.sol_col_buf[i];
            }
        }

        Ok(())
    }

    fn predict_normalized_core(
        &mut self,
        fallback: &[f64],
        out: &mut [f64],
    ) -> Result<WarmStartDecision> {
        // Borrow disjoint scratch fields to share the exact same zero-alloc core as
        // `predict_with_workspace`.
        let d = self.input_dim;
        let n = self.output_dim;

        let (nearest_index, min_scaled_distance) =
            find_nearest(&self.thetas_scaled, self.count, d, &self.theta_buf[..d]);

        if self.total_observed < self.options.min_observations || self.count == 0 {
            apply_fallback(
                self.options.fallback_policy,
                &self.solutions,
                n,
                nearest_index,
                0.0,
                false,
                fallback,
                out,
            );

            return Ok(WarmStartDecision {
                used_surrogate: false,
                confidence: 0.0,
                relative_std: 1.0,
                min_scaled_distance,
                nearest_index,
                fallback_reason: Some(WarmStartFallbackReason::InsufficientHistory),
            });
        }

        let (relative_std, confidence) = match self.options.mode {
            WarmStartMode::LinearRidge => predict_linear_raw(
                d,
                n,
                self.options.regularization,
                &self.inv_gram,
                &self.lin_weights,
                &self.theta_buf[..d],
                &mut self.phi_buf,
                &mut self.p_phi_buf,
                out,
            ),
            WarmStartMode::Matern52Rbf { .. } | WarmStartMode::GaussianRbf { .. } => {
                predict_kernel_raw(
                    self.options.mode,
                    d,
                    n,
                    self.count,
                    &self.thetas_scaled,
                    &self.chol,
                    &self.kernel_weights,
                    &self.theta_buf[..d],
                    &mut self.k_star,
                    &mut self.v_buf,
                    out,
                )?
            }
        };

        let decision = finalize_prediction(
            &self.options,
            self.output_lower.as_deref(),
            self.output_upper.as_deref(),
            &self.solutions,
            n,
            nearest_index,
            min_scaled_distance,
            relative_std,
            confidence,
            fallback,
            out,
        );

        Ok(decision)
    }
}

#[allow(clippy::too_many_arguments)]
fn predict_core_shared(
    predictor: &WarmStartPredictor,
    theta_norm: &[f64],
    k_star: &mut [f64],
    v_buf: &mut [f64],
    phi_buf: &mut [f64],
    p_phi_buf: &mut [f64],
    fallback: &[f64],
    out: &mut [f64],
) -> Result<WarmStartDecision> {
    let d = predictor.input_dim;
    let n = predictor.output_dim;

    let (nearest_index, min_scaled_distance) =
        find_nearest(&predictor.thetas_scaled, predictor.count, d, theta_norm);

    if predictor.total_observed < predictor.options.min_observations || predictor.count == 0 {
        apply_fallback(
            predictor.options.fallback_policy,
            &predictor.solutions,
            n,
            nearest_index,
            0.0,
            false,
            fallback,
            out,
        );

        return Ok(WarmStartDecision {
            used_surrogate: false,
            confidence: 0.0,
            relative_std: 1.0,
            min_scaled_distance,
            nearest_index,
            fallback_reason: Some(WarmStartFallbackReason::InsufficientHistory),
        });
    }

    let (relative_std, confidence) = match predictor.options.mode {
        WarmStartMode::LinearRidge => predict_linear_raw(
            d,
            n,
            predictor.options.regularization,
            &predictor.inv_gram,
            &predictor.lin_weights,
            theta_norm,
            phi_buf,
            p_phi_buf,
            out,
        ),
        WarmStartMode::Matern52Rbf { .. } | WarmStartMode::GaussianRbf { .. } => {
            predict_kernel_raw(
                predictor.options.mode,
                d,
                n,
                predictor.count,
                &predictor.thetas_scaled,
                &predictor.chol,
                &predictor.kernel_weights,
                theta_norm,
                k_star,
                v_buf,
                out,
            )?
        }
    };

    Ok(finalize_prediction(
        &predictor.options,
        predictor.output_lower.as_deref(),
        predictor.output_upper.as_deref(),
        &predictor.solutions,
        n,
        nearest_index,
        min_scaled_distance,
        relative_std,
        confidence,
        fallback,
        out,
    ))
}

#[allow(clippy::too_many_arguments)]
fn predict_linear_raw(
    d: usize,
    n: usize,
    regularization: f64,
    inv_gram: &[f64],
    lin_weights: &[f64],
    theta_norm: &[f64],
    phi_buf: &mut [f64],
    p_phi_buf: &mut [f64],
    out: &mut [f64],
) -> (f64, f64) {
    let p = d + 1;
    phi_buf[0] = 1.0;
    phi_buf[1..p].copy_from_slice(&theta_norm[..d]);

    for j in 0..n {
        let mut acc = 0.0_f64;

        for r in 0..p {
            acc += phi_buf[r] * lin_weights[r * n + j];
        }

        out[j] = acc;
    }

    let mut phi_norm_sq = 0.0_f64;
    let mut phi_p_phi = 0.0_f64;

    for r in 0..p {
        let row = &inv_gram[r * p..(r + 1) * p];
        let mut acc = 0.0_f64;

        for c in 0..p {
            acc += row[c] * phi_buf[c];
        }

        p_phi_buf[r] = acc;
        phi_norm_sq += phi_buf[r] * phi_buf[r];
        phi_p_phi += phi_buf[r] * acc;
    }

    let rel_var = ((regularization * phi_p_phi) / phi_norm_sq.max(1.0)).clamp(0.0, 1.0);
    let rel_std = rel_var.sqrt();
    let confidence = (1.0 - rel_std).clamp(0.0, 1.0);

    (rel_std, confidence)
}

#[allow(clippy::too_many_arguments)]
fn predict_kernel_raw(
    mode: WarmStartMode,
    d: usize,
    n: usize,
    count: usize,
    thetas_scaled: &[f64],
    chol: &IncrementalCholesky,
    kernel_weights: &[f64],
    theta_norm: &[f64],
    k_star: &mut [f64],
    v_buf: &mut [f64],
    out: &mut [f64],
) -> Result<(f64, f64)> {
    for i in 0..count {
        let row = &thetas_scaled[i * d..(i + 1) * d];
        k_star[i] = eval_kernel(mode, theta_norm, row);
    }

    out.fill(0.0);

    for i in 0..count {
        let ki = k_star[i];
        let w_row = &kernel_weights[i * n..(i + 1) * n];

        for j in 0..n {
            out[j] += ki * w_row[j];
        }
    }

    chol.solve_lower(&k_star[..count], &mut v_buf[..count])?;

    let mut v_norm_sq = 0.0_f64;

    for &vi in &v_buf[..count] {
        v_norm_sq += vi * vi;
    }

    let k_self = eval_kernel(mode, theta_norm, theta_norm).max(1e-18);
    let rel_var = ((k_self - v_norm_sq) / k_self).clamp(0.0, 1.0);
    let rel_std = rel_var.sqrt();
    let confidence = (1.0 - rel_std).clamp(0.0, 1.0);

    Ok((rel_std, confidence))
}

#[allow(clippy::too_many_arguments)]
fn finalize_prediction(
    options: &WarmStartOptions,
    output_lower: Option<&[f64]>,
    output_upper: Option<&[f64]>,
    solutions: &[f64],
    output_dim: usize,
    nearest_index: Option<usize>,
    min_scaled_distance: f64,
    relative_std: f64,
    confidence: f64,
    fallback: &[f64],
    out: &mut [f64],
) -> WarmStartDecision {
    let mut all_finite = true;

    for &val in out.iter() {
        if !val.is_finite() {
            all_finite = false;
            break;
        }
    }

    if !all_finite {
        apply_fallback(
            options.fallback_policy,
            solutions,
            output_dim,
            nearest_index,
            0.0,
            false,
            fallback,
            out,
        );

        return WarmStartDecision {
            used_surrogate: false,
            confidence,
            relative_std,
            min_scaled_distance,
            nearest_index,
            fallback_reason: Some(WarmStartFallbackReason::NonFinitePrediction),
        };
    }

    if min_scaled_distance > options.max_extrapolation_dist {
        apply_fallback(
            options.fallback_policy,
            solutions,
            output_dim,
            nearest_index,
            confidence,
            true,
            fallback,
            out,
        );

        return WarmStartDecision {
            used_surrogate: false,
            confidence,
            relative_std,
            min_scaled_distance,
            nearest_index,
            fallback_reason: Some(WarmStartFallbackReason::ExtrapolationTooFar),
        };
    }

    if confidence < options.min_confidence {
        apply_fallback(
            options.fallback_policy,
            solutions,
            output_dim,
            nearest_index,
            confidence,
            true,
            fallback,
            out,
        );

        return WarmStartDecision {
            used_surrogate: false,
            confidence,
            relative_std,
            min_scaled_distance,
            nearest_index,
            fallback_reason: Some(WarmStartFallbackReason::LowConfidence),
        };
    }

    if let (Some(lo), Some(hi)) = (output_lower, output_upper) {
        let mut in_bounds = true;

        for j in 0..output_dim {
            if out[j] < lo[j] || out[j] > hi[j] {
                in_bounds = false;
                break;
            }
        }

        if !in_bounds {
            apply_fallback(
                options.fallback_policy,
                solutions,
                output_dim,
                nearest_index,
                0.0,
                false,
                fallback,
                out,
            );

            return WarmStartDecision {
                used_surrogate: false,
                confidence,
                relative_std,
                min_scaled_distance,
                nearest_index,
                fallback_reason: Some(WarmStartFallbackReason::OutOfBounds),
            };
        }
    }

    WarmStartDecision {
        used_surrogate: true,
        confidence,
        relative_std,
        min_scaled_distance,
        nearest_index,
        fallback_reason: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_fallback(
    policy: WarmStartFallbackPolicy,
    solutions: &[f64],
    output_dim: usize,
    nearest_index: Option<usize>,
    confidence: f64,
    pred_valid: bool,
    fallback: &[f64],
    out: &mut [f64],
) {
    match policy {
        WarmStartFallbackPolicy::UseCallerFallback => {
            out.copy_from_slice(fallback);
        }
        WarmStartFallbackPolicy::NearestObserved => {
            if let Some(idx) = nearest_index {
                out.copy_from_slice(&solutions[idx * output_dim..(idx + 1) * output_dim]);
            } else {
                out.copy_from_slice(fallback);
            }
        }
        WarmStartFallbackPolicy::BlendWithFallback => {
            if pred_valid {
                let w = confidence.clamp(0.0, 1.0);
                let one_minus_w = 1.0 - w;

                for j in 0..output_dim {
                    out[j] = w * out[j] + one_minus_w * fallback[j];
                }
            } else {
                out.copy_from_slice(fallback);
            }
        }
    }
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        acc += diff * diff;
    }

    acc
}

#[inline]
fn find_nearest(
    thetas_scaled: &[f64],
    count: usize,
    input_dim: usize,
    query: &[f64],
) -> (Option<usize>, f64) {
    if count == 0 {
        return (None, f64::INFINITY);
    }

    let mut best_idx = 0_usize;
    let mut best_d2 = f64::INFINITY;

    for i in 0..count {
        let row = &thetas_scaled[i * input_dim..(i + 1) * input_dim];
        let d2 = sq_dist(query, row);

        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = i;
        }
    }

    (Some(best_idx), best_d2.sqrt())
}

#[inline]
fn eval_kernel(mode: WarmStartMode, a: &[f64], b: &[f64]) -> f64 {
    match mode {
        WarmStartMode::Matern52Rbf {
            length_scale,
            linear_trend,
        } => {
            let inv_l = 1.0 / length_scale;
            let mut d2 = 0.0_f64;
            let mut dot = 0.0_f64;

            for (&x, &y) in a.iter().zip(b.iter()) {
                let diff = (x - y) * inv_l;
                d2 += diff * diff;
                dot += x * y;
            }

            let r = d2.sqrt();
            let s5r = SQRT_5 * r;
            let k_m52 = (1.0 + s5r + (5.0 / 3.0) * d2) * (-s5r).exp();

            k_m52 + linear_trend * (1.0 + dot)
        }
        WarmStartMode::GaussianRbf {
            length_scale,
            linear_trend,
        } => {
            let inv_l = 1.0 / length_scale;
            let mut d2 = 0.0_f64;
            let mut dot = 0.0_f64;

            for (&x, &y) in a.iter().zip(b.iter()) {
                let diff = (x - y) * inv_l;
                d2 += diff * diff;
                dot += x * y;
            }

            let k_rbf = (-0.5 * d2).exp();

            k_rbf + linear_trend * (1.0 + dot)
        }
        WarmStartMode::LinearRidge => 0.0,
    }
}
