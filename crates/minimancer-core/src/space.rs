//! Mixed-type variable domains (`DesignSpace`) with lossless `[0, 1]^d` normalization.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::{Error, Result};

/// Mathematical domain of a single design variable.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VariableKind {
    /// Continuous linear interval `[min, max]`.
    Continuous {
        /// Finite lower bound.
        min: f64,
        /// Finite upper bound (`max >= min`).
        max: f64,
    },

    /// Strictly positive log-scaled interval `[min, max]` (`0 < min <= max`),
    /// ideal for transistor widths/lengths, bias currents, and passives.
    LogScale {
        /// Strictly positive finite lower bound.
        min: f64,
        /// Strictly positive finite upper bound (`max >= min`).
        max: f64,
    },

    /// Snapped manufacturing or discrete grid inside `[min, max]` with positive
    /// spacing `step` (optionally searched in log-space before grid snapping).
    Grid {
        /// Finite lower bound.
        min: f64,
        /// Finite upper bound (`max >= min`).
        max: f64,
        /// Strictly positive grid pitch (for example `50e-9` for a 50 nm grid).
        step: f64,
        /// Whether internal `[0, 1]` normalization is logarithmic prior to snapping.
        log_scale: bool,
    },

    /// Bounded integer domain `[min, max]` (for example `nf`, `m`, `NFIN`).
    Integer {
        /// Inclusive lower integer bound.
        min: i64,
        /// Inclusive upper integer bound (`max >= min`).
        max: i64,
    },

    /// Unordered categorical choice indexed `0..count` (`count >= 1`).
    Categorical {
        /// Number of discrete categories.
        count: usize,
    },
}

/// One named (or anonymous) design variable in a [`DesignSpace`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VariableSpec {
    /// Optional human-readable identifier (e.g. `"m1,m2.w"`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub name: Option<String>,
    /// Variable domain specification.
    pub kind: VariableKind,
}

impl VariableSpec {
    /// Create a continuous linear variable on `[min, max]`.
    #[must_use]
    pub const fn continuous(min: f64, max: f64) -> Self {
        Self {
            name: None,
            kind: VariableKind::Continuous { min, max },
        }
    }

    /// Create a strictly positive log-scaled variable on `[min, max]`.
    #[must_use]
    pub const fn log_scale(min: f64, max: f64) -> Self {
        Self {
            name: None,
            kind: VariableKind::LogScale { min, max },
        }
    }

    /// Create a linearly spaced snapped-grid variable on `[min, max]` with spacing `step`.
    #[must_use]
    pub const fn grid(min: f64, max: f64, step: f64) -> Self {
        Self {
            name: None,
            kind: VariableKind::Grid {
                min,
                max,
                step,
                log_scale: false,
            },
        }
    }

    /// Create a log-scaled snapped-grid variable on `[min, max]` with spacing `step`.
    #[must_use]
    pub const fn log_grid(min: f64, max: f64, step: f64) -> Self {
        Self {
            name: None,
            kind: VariableKind::Grid {
                min,
                max,
                step,
                log_scale: true,
            },
        }
    }

    /// Create a bounded integer variable on `min..=max`.
    #[must_use]
    pub const fn integer(min: i64, max: i64) -> Self {
        Self {
            name: None,
            kind: VariableKind::Integer { min, max },
        }
    }

    /// Create a categorical variable with `count` discrete categories `0..count`.
    #[must_use]
    pub const fn categorical(count: usize) -> Self {
        Self {
            name: None,
            kind: VariableKind::Categorical { count },
        }
    }

    /// Attach a human-readable variable name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Validate this variable specification.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVariable`] if bounds are non-finite, inverted,
    /// non-positive for log scaling, or have a non-positive step/category count.
    pub fn validate(&self, index: usize) -> Result<()> {
        match self.kind {
            VariableKind::Continuous { min, max } => {
                if !min.is_finite() || !max.is_finite() {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "continuous bounds must be finite",
                    });
                }

                if max < min {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "upper bound is smaller than lower bound",
                    });
                }

                Ok(())
            }
            VariableKind::LogScale { min, max } => {
                if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= 0.0 {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "log-scale bounds must be finite and strictly positive",
                    });
                }

                if max < min {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "upper bound is smaller than lower bound",
                    });
                }

                Ok(())
            }
            VariableKind::Grid {
                min,
                max,
                step,
                log_scale,
            } => {
                if !min.is_finite() || !max.is_finite() || !step.is_finite() {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "grid bounds and step must be finite",
                    });
                }

                if max < min {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "upper bound is smaller than lower bound",
                    });
                }

                if step <= 0.0 {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "grid step must be strictly positive",
                    });
                }

                if log_scale && min <= 0.0 {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "log-scaled grid requires strictly positive lower bound",
                    });
                }

                Ok(())
            }
            VariableKind::Integer { min, max } => {
                if max < min {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "integer upper bound is smaller than lower bound",
                    });
                }

                Ok(())
            }
            VariableKind::Categorical { count } => {
                if count == 0 {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "categorical variable requires at least one category",
                    });
                }

                Ok(())
            }
        }
    }

    /// Whether this variable is purely continuous (no grid snapping, integer, or categorical rounding).
    #[inline]
    #[must_use]
    pub const fn is_continuous(&self) -> bool {
        matches!(
            self.kind,
            VariableKind::Continuous { .. } | VariableKind::LogScale { .. }
        )
    }

    /// Lower physical bound represented as `f64`.
    #[inline]
    #[must_use]
    pub fn lower_f64(&self) -> f64 {
        match self.kind {
            VariableKind::Continuous { min, .. }
            | VariableKind::LogScale { min, .. }
            | VariableKind::Grid { min, .. } => min,
            VariableKind::Integer { min, .. } => min as f64,
            VariableKind::Categorical { .. } => 0.0,
        }
    }

    /// Upper physical bound represented as `f64`.
    #[inline]
    #[must_use]
    pub fn upper_f64(&self) -> f64 {
        match self.kind {
            VariableKind::Continuous { max, .. }
            | VariableKind::LogScale { max, .. }
            | VariableKind::Grid { max, .. } => max,
            VariableKind::Integer { max, .. } => max as f64,
            VariableKind::Categorical { count } => count.saturating_sub(1) as f64,
        }
    }

    /// Decode a normalized coordinate `u` in `[0, 1]` into physical space.
    #[inline]
    #[must_use]
    pub fn decode(&self, u: f64) -> f64 {
        let uc = if u.is_nan() { 0.0 } else { u.clamp(0.0, 1.0) };

        match self.kind {
            VariableKind::Continuous { min, max } => lerp_finite(min, max, uc),
            VariableKind::LogScale { min, max } => decode_log(min, max, uc),
            VariableKind::Grid {
                min,
                max,
                step,
                log_scale,
            } => {
                if max <= min {
                    return min;
                }

                let raw = if log_scale {
                    decode_log(min, max, uc)
                } else {
                    lerp_finite(min, max, uc)
                };

                snap_to_grid(raw, min, max, step)
            }
            VariableKind::Integer { min, max } => {
                if max <= min {
                    return min as f64;
                }

                let count = (max as i128 - min as i128 + 1) as f64;
                let offset = (uc * count).floor().min(count - 1.0).max(0.0) as i128;
                (min as i128 + offset) as f64
            }
            VariableKind::Categorical { count } => {
                if count <= 1 {
                    return 0.0;
                }

                let c = count as f64;
                (uc * c).floor().min(c - 1.0).max(0.0)
            }
        }
    }

    /// Encode a physical value `x` into normalized `[0, 1]` coordinates.
    #[inline]
    #[must_use]
    pub fn encode(&self, x: f64) -> f64 {
        if x.is_nan() {
            return 0.5;
        }

        match self.kind {
            VariableKind::Continuous { min, max } => encode_linear(x, min, max),
            VariableKind::LogScale { min, max } => encode_log(x, min, max),
            VariableKind::Grid {
                min,
                max,
                step,
                log_scale,
            } => {
                let snapped = snap_to_grid(x, min, max, step);

                if max <= min {
                    return 0.5;
                }

                if log_scale {
                    encode_log(snapped, min, max)
                } else {
                    encode_linear(snapped, min, max)
                }
            }
            VariableKind::Integer { min, max } => {
                if max <= min {
                    return 0.5;
                }

                let rounded = x.round().clamp(min as f64, max as f64) as i128;
                let count = (max as i128 - min as i128 + 1) as f64;
                let offset = (rounded - min as i128) as f64;
                ((offset + 0.5) / count).clamp(0.0, 1.0)
            }
            VariableKind::Categorical { count } => {
                if count <= 1 {
                    return 0.5;
                }

                let idx = x.round().clamp(0.0, (count - 1) as f64);
                ((idx + 0.5) / (count as f64)).clamp(0.0, 1.0)
            }
        }
    }

    /// Snap a physical value onto its valid discrete/grid/clamped domain.
    #[inline]
    #[must_use]
    pub fn snap(&self, x: f64) -> f64 {
        match self.kind {
            VariableKind::Continuous { min, max } | VariableKind::LogScale { min, max } => {
                if x.is_nan() { min } else { x.clamp(min, max) }
            }
            VariableKind::Grid { min, max, step, .. } => snap_to_grid(x, min, max, step),
            VariableKind::Integer { min, max } => {
                if x.is_nan() {
                    min as f64
                } else {
                    x.round().clamp(min as f64, max as f64)
                }
            }
            VariableKind::Categorical { count } => {
                if x.is_nan() {
                    0.0
                } else {
                    x.round().clamp(0.0, count.saturating_sub(1) as f64)
                }
            }
        }
    }

    /// Derivative `dx / du` of the continuous relaxation at normalized coordinate `u`.
    #[inline]
    #[must_use]
    pub fn d_decode_du(&self, u: f64) -> f64 {
        let uc = if u.is_nan() { 0.0 } else { u.clamp(0.0, 1.0) };

        match self.kind {
            VariableKind::Continuous { min, max } => max - min,
            VariableKind::LogScale { min, max } => {
                if max <= min {
                    0.0
                } else {
                    let ln_min = min.ln();
                    let ln_span = max.ln() - ln_min;
                    ln_span * (ln_min + uc * ln_span).exp()
                }
            }
            VariableKind::Grid {
                min,
                max,
                log_scale,
                ..
            } => {
                if max <= min {
                    0.0
                } else if log_scale {
                    let ln_min = min.ln();
                    let ln_span = max.ln() - ln_min;
                    ln_span * (ln_min + uc * ln_span).exp()
                } else {
                    max - min
                }
            }
            VariableKind::Integer { min, max } => (max as i128 - min as i128) as f64,
            VariableKind::Categorical { count } => count.saturating_sub(1) as f64,
        }
    }
}

#[inline]
fn lerp_finite(min: f64, max: f64, uc: f64) -> f64 {
    if max <= min {
        return min;
    }

    let span = max - min;
    let val = if span.is_finite() {
        min + uc * span
    } else {
        (1.0 - uc) * min + uc * max
    };

    val.clamp(min, max)
}

#[inline]
fn decode_log(min: f64, max: f64, uc: f64) -> f64 {
    if max <= min {
        return min;
    }

    let ln_min = min.ln();
    let ln_max = max.ln();
    let ln_span = ln_max - ln_min;

    if !ln_span.is_finite() || ln_span <= 0.0 {
        return lerp_finite(min, max, uc);
    }

    (ln_min + uc * ln_span).exp().clamp(min, max)
}

#[inline]
fn encode_linear(x: f64, min: f64, max: f64) -> f64 {
    if max <= min {
        return 0.5;
    }

    let xc = x.clamp(min, max);
    let span = max - min;

    let u = if span.is_finite() {
        (xc - min) / span
    } else {
        let half_min = 0.5 * min;
        let half_max = 0.5 * max;
        let half_span = half_max - half_min;

        if !half_span.is_finite() || half_span <= 0.0 {
            0.5
        } else {
            (0.5 * xc - half_min) / half_span
        }
    };

    if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

#[inline]
fn encode_log(x: f64, min: f64, max: f64) -> f64 {
    if max <= min {
        return 0.5;
    }

    let xc = x.clamp(min, max);
    let ln_min = min.ln();
    let ln_max = max.ln();
    let ln_span = ln_max - ln_min;

    if !ln_span.is_finite() || ln_span <= 0.0 {
        return encode_linear(xc, min, max);
    }

    let u = (xc.ln() - ln_min) / ln_span;

    if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

#[inline]
fn add_scaled_step(min: f64, k: f64, step: f64) -> f64 {
    let prod = k * step;

    if prod.is_finite() {
        min + prod
    } else {
        let half = 0.5 * min + (0.5 * k) * step;
        half + half
    }
}

#[inline]
fn snap_to_grid(raw: f64, min: f64, max: f64, step: f64) -> f64 {
    if max <= min || raw.is_nan() {
        return min;
    }

    let clamped = raw.clamp(min, max);

    if !step.is_finite() || step <= 0.0 {
        return clamped;
    }

    let offset = clamped - min;
    let k = if offset.is_finite() {
        (offset / step).round()
    } else {
        let half_step = 0.5 * step;

        if half_step <= 0.0 {
            return clamped;
        }

        ((0.5 * clamped - 0.5 * min) / half_step).round()
    };

    if !k.is_finite() {
        return clamped;
    }

    let snapped = add_scaled_step(min, k, step);

    if !snapped.is_finite() || snapped > max {
        let span = max - min;
        let k_down = if span.is_finite() {
            (span / step).floor()
        } else {
            let half_step = 0.5 * step;

            if half_step <= 0.0 {
                return clamped;
            }

            ((0.5 * max - 0.5 * min) / half_step).floor()
        };

        if !k_down.is_finite() {
            return max;
        }

        let down = add_scaled_step(min, k_down, step);

        if down.is_finite() {
            down.clamp(min, max)
        } else {
            max
        }
    } else {
        snapped.clamp(min, max)
    }
}

/// Validated mixed-type optimization domain supporting lossless `[0, 1]^d` normalization.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DesignSpace {
    variables: Vec<VariableSpec>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DesignSpace {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawDesignSpace {
            variables: Vec<VariableSpec>,
        }

        let raw = RawDesignSpace::deserialize(deserializer)?;

        Self::new(raw.variables).map_err(serde::de::Error::custom)
    }
}

impl DesignSpace {
    /// Construct and validate a [`DesignSpace`] from one or more [`VariableSpec`]s.
    ///
    /// # Errors
    ///
    /// Rejects an empty variable list or any invalid variable bounds.
    pub fn new(variables: Vec<VariableSpec>) -> Result<Self> {
        if variables.is_empty() {
            return Err(Error::InvalidParameter(
                "design space must contain at least one variable",
            ));
        }

        for (index, var) in variables.iter().enumerate() {
            var.validate(index)?;
        }

        Ok(Self { variables })
    }

    /// Construct a purely continuous box domain `[lower[i], upper[i]]`.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched slices, non-finite bounds, or `upper[i] < lower[i]`.
    pub fn box_bounds(lower: &[f64], upper: &[f64]) -> Result<Self> {
        if lower.len() != upper.len() {
            return Err(Error::DimensionMismatch {
                expected: lower.len(),
                actual: upper.len(),
            });
        }

        let vars = lower
            .iter()
            .zip(upper.iter())
            .map(|(&lo, &hi)| VariableSpec::continuous(lo, hi))
            .collect();

        Self::new(vars)
    }

    /// Construct the unit hypercube `[0, 1]^dim`.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0`.
    pub fn unit_cube(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter(
                "unit cube dimension must be at least 1",
            ));
        }

        Self::new(vec![VariableSpec::continuous(0.0, 1.0); dim])
    }

    /// Dimensionality of the design space.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.variables.len()
    }

    /// Borrow all variable specifications.
    #[inline]
    #[must_use]
    pub fn variables(&self) -> &[VariableSpec] {
        &self.variables
    }

    /// Return `true` if every variable is strictly continuous (`Continuous` or `LogScale`).
    #[inline]
    #[must_use]
    pub fn is_all_continuous(&self) -> bool {
        self.variables.iter().all(VariableSpec::is_continuous)
    }

    /// Return `true` if any variable is snapped (`Grid`), `Integer`, or `Categorical`.
    #[inline]
    #[must_use]
    pub fn has_discrete(&self) -> bool {
        !self.is_all_continuous()
    }

    /// Decode a normalized `[0, 1]^d` point into physical space, writing into `x_out`
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths or non-finite inputs.
    pub fn decode_into(&self, u: &[f64], x_out: &mut [f64]) -> Result<()> {
        let d = self.variables.len();

        if u.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: u.len(),
            });
        }

        if x_out.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x_out.len(),
            });
        }

        for ((var, &ui), slot) in self.variables.iter().zip(u.iter()).zip(x_out.iter_mut()) {
            if !ui.is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = var.decode(ui);
        }

        Ok(())
    }

    /// Decode a normalized `[0, 1]^d` point into an owned physical vector.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths or non-finite inputs.
    pub fn decode(&self, u: &[f64]) -> Result<Vec<f64>> {
        let mut x = vec![0.0_f64; self.variables.len()];
        self.decode_into(u, &mut x)?;
        Ok(x)
    }

    /// Encode a physical point into `[0, 1]^d`, writing into `u_out` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths or non-finite inputs.
    pub fn encode_into(&self, x: &[f64], u_out: &mut [f64]) -> Result<()> {
        let d = self.variables.len();

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if u_out.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: u_out.len(),
            });
        }

        for ((var, &xi), slot) in self.variables.iter().zip(x.iter()).zip(u_out.iter_mut()) {
            if !xi.is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = var.encode(xi);
        }

        Ok(())
    }

    /// Encode a physical point into an owned `[0, 1]^d` vector.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths or non-finite inputs.
    pub fn encode(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut u = vec![0.0_f64; self.variables.len()];
        self.encode_into(x, &mut u)?;
        Ok(u)
    }

    /// Snap a physical point in-place onto valid domain values.
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths or non-finite coordinates.
    pub fn snap_into(&self, x: &mut [f64]) -> Result<()> {
        let d = self.variables.len();

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        for (var, slot) in self.variables.iter().zip(x.iter_mut()) {
            if !slot.is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = var.snap(*slot);
        }

        Ok(())
    }

    /// Transform a physical-space gradient `grad_x` into normalized `[0, 1]^d`
    /// coordinates at `u` via the chain rule $\partial f / \partial u_i = (\partial f / \partial x_i) \cdot (d x_i / d u_i)$.
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths or non-finite values.
    pub fn chain_gradient_into(
        &self,
        u: &[f64],
        grad_x: &[f64],
        grad_u_out: &mut [f64],
    ) -> Result<()> {
        let d = self.variables.len();

        if u.len() != d || grad_x.len() != d || grad_u_out.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: u.len().min(grad_x.len()).min(grad_u_out.len()),
            });
        }

        for (((var, &ui), &gxi), slot) in self
            .variables
            .iter()
            .zip(u.iter())
            .zip(grad_x.iter())
            .zip(grad_u_out.iter_mut())
        {
            if !ui.is_finite() || !gxi.is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = gxi * var.d_decode_du(ui);
        }

        Ok(())
    }

    /// Project a normalized coordinate slice onto `[0, 1]^d` in place.
    #[inline]
    pub fn project_unit_into(&self, u: &mut [f64]) {
        for slot in u.iter_mut().take(self.variables.len()) {
            *slot = if slot.is_nan() {
                0.0
            } else {
                slot.clamp(0.0, 1.0)
            };
        }
    }

    /// Extract lower physical bounds as a vector.
    #[must_use]
    pub fn lower_bounds(&self) -> Vec<f64> {
        self.variables.iter().map(VariableSpec::lower_f64).collect()
    }

    /// Extract upper physical bounds as a vector.
    #[must_use]
    pub fn upper_bounds(&self) -> Vec<f64> {
        self.variables.iter().map(VariableSpec::upper_f64).collect()
    }
}
