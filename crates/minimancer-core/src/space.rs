//! Mixed-type variable domains (`DesignSpace`) with lossless `[0, 1]^d` normalization.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::{Error, Result};

/// Standard IEC 60063 preferred value series for discrete passive components
/// (resistors, capacitors, and inductors in analog / mixed-signal EDA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ESeries {
    /// IEC 60063 E6 series (6 values per decade, ±20% tolerance).
    E6,
    /// IEC 60063 E12 series (12 values per decade, ±10% tolerance).
    E12,
    /// IEC 60063 E24 series (24 values per decade, ±5% tolerance).
    E24,
    /// IEC 60063 E48 series (48 values per decade, ±2% tolerance).
    E48,
    /// IEC 60063 E96 series (96 values per decade, ±1% tolerance).
    E96,
}

const E6_MANTISSAS: [f64; 6] = [1.0, 1.5, 2.2, 3.3, 4.7, 6.8];

const E12_MANTISSAS: [f64; 12] = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2];

const E24_MANTISSAS: [f64; 24] = [
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6,
    6.2, 6.8, 7.5, 8.2, 9.1,
];

const E48_MANTISSAS: [f64; 48] = [
    1.00, 1.05, 1.10, 1.15, 1.21, 1.27, 1.33, 1.40, 1.47, 1.54, 1.62, 1.69, 1.78, 1.87, 1.96, 2.05,
    2.15, 2.26, 2.37, 2.49, 2.61, 2.74, 2.87, 3.01, 3.16, 3.32, 3.48, 3.65, 3.83, 4.02, 4.22, 4.42,
    4.64, 4.87, 5.11, 5.36, 5.62, 5.90, 6.19, 6.49, 6.81, 7.15, 7.50, 7.87, 8.25, 8.66, 9.09, 9.53,
];

const E96_MANTISSAS: [f64; 96] = [
    1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43,
    1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74, 1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10,
    2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
    3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53,
    4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49, 5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65,
    6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76,
];

impl ESeries {
    /// Return the exact IEC 60063 mantissas on `[1.0, 10.0)` for this series.
    #[inline]
    #[must_use]
    pub const fn mantissas(self) -> &'static [f64] {
        match self {
            Self::E6 => &E6_MANTISSAS,
            Self::E12 => &E12_MANTISSAS,
            Self::E24 => &E24_MANTISSAS,
            Self::E48 => &E48_MANTISSAS,
            Self::E96 => &E96_MANTISSAS,
        }
    }

    /// Generate all strictly increasing standard values in `[min_val, max_val]`
    /// (inclusive within `1e-12` relative tolerance).
    ///
    /// # Errors
    ///
    /// Rejects non-finite, non-positive, or inverted bounds, or a range containing
    /// no member of this series.
    pub fn values_in_range(self, min_val: f64, max_val: f64) -> Result<Vec<f64>> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val <= 0.0 || max_val < min_val {
            return Err(Error::InvalidParameter(
                "E-series range requires finite 0 < min_val <= max_val",
            ));
        }

        let log10_min = min_val.ln() / core::f64::consts::LN_10;
        let log10_max = max_val.ln() / core::f64::consts::LN_10;
        let dec_lo = (log10_min.floor() as i32).saturating_sub(1);
        let dec_hi = (log10_max.ceil() as i32).saturating_add(1);

        let lo_guard = min_val * (1.0 - 1e-12);
        let hi_guard = max_val * (1.0 + 1e-12);
        let mantissas = self.mantissas();
        let mut values = Vec::new();

        for dec in dec_lo..=dec_hi {
            let scale = pow10_i32(dec);

            if !scale.is_finite() || scale <= 0.0 {
                continue;
            }

            for &m in mantissas {
                let v = m * scale;

                if v >= lo_guard && v <= hi_guard && v.is_finite() {
                    let is_dup = values
                        .last()
                        .is_some_and(|&prev: &f64| (v - prev).abs() <= 1e-12 * v.abs().max(1e-30));

                    if !is_dup {
                        values.push(v);
                    }
                }
            }
        }

        if values.is_empty() {
            return Err(Error::InvalidParameter(
                "E-series range contains no standard preferred values",
            ));
        }

        Ok(values)
    }
}

#[inline]
fn pow10_i32(exp: i32) -> f64 {
    let mut base = if exp >= 0 { 10.0_f64 } else { 0.1_f64 };
    let mut e = exp.unsigned_abs();
    let mut acc = 1.0_f64;

    while e > 0 {
        if (e & 1) == 1 {
            acc *= base;
        }

        e >>= 1;

        if e > 0 {
            base *= base;
        }
    }

    acc
}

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

    /// Ordered finite set of strictly increasing physical values (for example IEC
    /// `E24`/`E96` standard resistor/capacitor values, foundry standard gate lengths,
    /// or non-uniform discrete device libraries).
    DiscreteSet {
        /// Strictly increasing finite physical values (`len >= 1`).
        values: Vec<f64>,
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

    /// Create an ordered finite discrete-set variable from strictly increasing
    /// physical `values` (e.g. foundry gate lengths or custom passive tables).
    #[must_use]
    pub const fn discrete_set(values: Vec<f64>) -> Self {
        Self {
            name: None,
            kind: VariableKind::DiscreteSet { values },
        }
    }

    /// Create a discrete variable over standard IEC 60063 [`ESeries`] values
    /// (`E6`, `E12`, `E24`, `E48`, or `E96`) inside `[min_val, max_val]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid bounds or a range containing no standard value in `series`.
    pub fn e_series(series: ESeries, min_val: f64, max_val: f64) -> Result<Self> {
        let values = series.values_in_range(min_val, max_val)?;
        Ok(Self::discrete_set(values))
    }

    /// Create an EDA transistor finger-count (`nf`) integer variable on `min_nf..=max_nf`.
    #[must_use]
    pub const fn fingers(min_nf: i64, max_nf: i64) -> Self {
        Self::integer(min_nf, max_nf)
    }

    /// Create an EDA device multiplicity (`m`) integer variable on `min_m..=max_m`.
    #[must_use]
    pub const fn multiplicity(min_m: i64, max_m: i64) -> Self {
        Self::integer(min_m, max_m)
    }

    /// Create an EDA FinFET fin-count (`NFIN`) integer variable on `min_nfin..=max_nfin`.
    #[must_use]
    pub const fn finfet_nfin(min_nfin: i64, max_nfin: i64) -> Self {
        Self::integer(min_nfin, max_nfin)
    }

    /// Create an EDA capacitor-array unit-count integer variable on `min_units..=max_units`.
    #[must_use]
    pub const fn unit_cap_count(min_units: i64, max_units: i64) -> Self {
        Self::integer(min_units, max_units)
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
            VariableKind::DiscreteSet { ref values } => {
                if values.is_empty() {
                    return Err(Error::InvalidVariable {
                        index,
                        reason: "discrete set requires at least one value",
                    });
                }

                for (k, &v) in values.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(Error::InvalidVariable {
                            index,
                            reason: "discrete set values must be finite",
                        });
                    }

                    if k > 0 && v <= values[k - 1] {
                        return Err(Error::InvalidVariable {
                            index,
                            reason: "discrete set values must be strictly increasing",
                        });
                    }
                }

                Ok(())
            }
        }
    }

    /// Whether this variable is purely continuous (no grid snapping, integer,
    /// categorical, or discrete-set rounding).
    #[inline]
    #[must_use]
    pub const fn is_continuous(&self) -> bool {
        matches!(
            self.kind,
            VariableKind::Continuous { .. } | VariableKind::LogScale { .. }
        )
    }

    /// Number of discrete states for non-continuous variables (`None` for continuous axes).
    #[inline]
    #[must_use]
    pub fn discrete_count(&self) -> Option<usize> {
        match &self.kind {
            VariableKind::Continuous { .. } | VariableKind::LogScale { .. } => None,
            VariableKind::Grid { min, max, step, .. } => {
                if *max <= *min || *step <= 0.0 {
                    Some(1)
                } else {
                    let steps = grid_step_count(*max, *min, *step, false);

                    if !steps.is_finite() {
                        Some(usize::MAX)
                    } else {
                        Some((steps.max(0.0) as usize).saturating_add(1))
                    }
                }
            }
            VariableKind::Integer { min, max } => {
                let count = (*max as i128 - *min as i128 + 1).max(1);
                Some(count.min(usize::MAX as i128) as usize)
            }
            VariableKind::Categorical { count } => Some(*count),
            VariableKind::DiscreteSet { values } => Some(values.len()),
        }
    }

    /// Normalized `[0, 1]` width corresponding to one discrete quantum at `u`
    /// (`None` for continuous axes; `Some(0.0)` for degenerate single-value discrete axes).
    #[inline]
    #[must_use]
    pub fn unit_step_at(&self, u: f64) -> Option<f64> {
        match &self.kind {
            VariableKind::Continuous { .. } | VariableKind::LogScale { .. } => None,
            VariableKind::Grid {
                min,
                max,
                step,
                log_scale,
            } => {
                if *max <= *min || *step <= 0.0 {
                    return Some(0.0);
                }

                if !*log_scale {
                    let span = *max - *min;
                    let ratio = if span.is_finite() {
                        *step / span
                    } else {
                        let half_span = 0.5 * *max - 0.5 * *min;

                        if !half_span.is_finite() || half_span <= 0.0 {
                            0.0
                        } else {
                            (0.5 * *step) / half_span
                        }
                    };

                    Some(if ratio.is_finite() {
                        ratio.clamp(0.0, 1.0)
                    } else {
                        0.0
                    })
                } else {
                    let cur = self.decode(u);
                    let u_cur = self.encode(cur);
                    let adj = if *max - cur >= *step * (1.0 - 1e-12) {
                        snap_to_grid(cur + *step, *min, *max, *step)
                    } else {
                        snap_to_grid(cur - *step, *min, *max, *step)
                    };
                    let du = (self.encode(adj) - u_cur).abs();

                    Some(if du.is_finite() {
                        du.clamp(0.0, 1.0)
                    } else {
                        0.0
                    })
                }
            }
            VariableKind::Integer { min, max } => {
                if *max <= *min {
                    Some(0.0)
                } else {
                    let count = (*max as i128 - *min as i128 + 1) as f64;
                    Some((1.0 / count).clamp(0.0, 1.0))
                }
            }
            VariableKind::Categorical { count } => {
                if *count <= 1 {
                    Some(0.0)
                } else {
                    Some((1.0 / (*count as f64)).clamp(0.0, 1.0))
                }
            }
            VariableKind::DiscreteSet { values } => {
                if values.len() <= 1 {
                    Some(0.0)
                } else {
                    Some((1.0 / (values.len() as f64)).clamp(0.0, 1.0))
                }
            }
        }
    }

    /// Step normalized coordinate `u` by an exact integer number of discrete
    /// quanta `delta_steps` (e.g. `nf ± 1`, adjacent `E96` resistor, `W ± grid_step`),
    /// returning the canonical `[0, 1]` cell center clamped to valid bounds.
    ///
    /// For continuous variables, returns `u.clamp(0.0, 1.0)` unchanged.
    #[inline]
    #[must_use]
    pub fn step_discrete(&self, u: f64, delta_steps: i64) -> f64 {
        let uc = if u.is_nan() { 0.0 } else { u.clamp(0.0, 1.0) };

        match &self.kind {
            VariableKind::Continuous { .. } | VariableKind::LogScale { .. } => uc,
            VariableKind::Grid { min, max, step, .. } => {
                if *max <= *min || *step <= 0.0 {
                    return 0.5;
                }

                let cur_x = self.decode(uc);
                let cur_k_f = grid_step_count(cur_x, *min, *step, true);
                let max_k_f = grid_step_count(*max, *min, *step, false);

                if !cur_k_f.is_finite() || !max_k_f.is_finite() {
                    return self.encode(cur_x);
                }

                let cur_k = cur_k_f as i128;
                let max_k = max_k_f.max(0.0) as i128;
                let target_k = cur_k.saturating_add(delta_steps as i128).clamp(0, max_k);
                let target_x = add_scaled_step(*min, target_k as f64, *step);
                let clamped_x = if target_x.is_finite() {
                    target_x.clamp(*min, *max)
                } else {
                    *max
                };

                self.encode(clamped_x)
            }
            VariableKind::Integer { min, max } => {
                if *max <= *min {
                    return 0.5;
                }

                let cur = self.decode(uc).round() as i128;
                let target = (cur + delta_steps as i128).clamp(*min as i128, *max as i128);
                self.encode(target as f64)
            }
            VariableKind::Categorical { count } => {
                if *count <= 1 {
                    return 0.5;
                }

                let cur = self.decode(uc).round() as i128;
                let max_idx = (*count - 1) as i128;
                let target = (cur + delta_steps as i128).clamp(0, max_idx);
                self.encode(target as f64)
            }
            VariableKind::DiscreteSet { values } => {
                let m = values.len();

                if m <= 1 {
                    return 0.5;
                }

                let cur_idx = ((uc * (m as f64)).floor() as i128).clamp(0, (m - 1) as i128);
                let target = (cur_idx + delta_steps as i128).clamp(0, (m - 1) as i128) as usize;
                (((target as f64) + 0.5) / (m as f64)).clamp(0.0, 1.0)
            }
        }
    }

    /// Lower physical bound represented as `f64`.
    #[inline]
    #[must_use]
    pub fn lower_f64(&self) -> f64 {
        match &self.kind {
            VariableKind::Continuous { min, .. }
            | VariableKind::LogScale { min, .. }
            | VariableKind::Grid { min, .. } => *min,
            VariableKind::Integer { min, .. } => *min as f64,
            VariableKind::Categorical { .. } => 0.0,
            VariableKind::DiscreteSet { values } => values.first().copied().unwrap_or(0.0),
        }
    }

    /// Upper physical bound represented as `f64`.
    #[inline]
    #[must_use]
    pub fn upper_f64(&self) -> f64 {
        match &self.kind {
            VariableKind::Continuous { max, .. }
            | VariableKind::LogScale { max, .. }
            | VariableKind::Grid { max, .. } => *max,
            VariableKind::Integer { max, .. } => *max as f64,
            VariableKind::Categorical { count } => count.saturating_sub(1) as f64,
            VariableKind::DiscreteSet { values } => values.last().copied().unwrap_or(0.0),
        }
    }

    /// Decode a normalized coordinate `u` in `[0, 1]` into physical space.
    #[inline]
    #[must_use]
    pub fn decode(&self, u: f64) -> f64 {
        let uc = if u.is_nan() { 0.0 } else { u.clamp(0.0, 1.0) };

        match &self.kind {
            VariableKind::Continuous { min, max } => lerp_finite(*min, *max, uc),
            VariableKind::LogScale { min, max } => decode_log(*min, *max, uc),
            VariableKind::Grid {
                min,
                max,
                step,
                log_scale,
            } => {
                if *max <= *min {
                    return *min;
                }

                let raw = if *log_scale {
                    decode_log(*min, *max, uc)
                } else {
                    lerp_finite(*min, *max, uc)
                };

                snap_to_grid(raw, *min, *max, *step)
            }
            VariableKind::Integer { min, max } => {
                if *max <= *min {
                    return *min as f64;
                }

                let count = (*max as i128 - *min as i128 + 1) as f64;
                let offset = (uc * count).floor().min(count - 1.0).max(0.0) as i128;
                (*min as i128 + offset) as f64
            }
            VariableKind::Categorical { count } => {
                if *count <= 1 {
                    return 0.0;
                }

                let c = *count as f64;
                (uc * c).floor().min(c - 1.0).max(0.0)
            }
            VariableKind::DiscreteSet { values } => {
                let m = values.len();

                if m <= 1 {
                    return values.first().copied().unwrap_or(0.0);
                }

                let c = m as f64;
                let idx = (uc * c).floor().min(c - 1.0).max(0.0) as usize;
                values[idx]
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

        match &self.kind {
            VariableKind::Continuous { min, max } => encode_linear(x, *min, *max),
            VariableKind::LogScale { min, max } => encode_log(x, *min, *max),
            VariableKind::Grid {
                min,
                max,
                step,
                log_scale,
            } => {
                let snapped = snap_to_grid(x, *min, *max, *step);

                if *max <= *min {
                    return 0.5;
                }

                if *log_scale {
                    encode_log(snapped, *min, *max)
                } else {
                    encode_linear(snapped, *min, *max)
                }
            }
            VariableKind::Integer { min, max } => {
                if *max <= *min {
                    return 0.5;
                }

                let rounded = x.round().clamp(*min as f64, *max as f64) as i128;
                let count = (*max as i128 - *min as i128 + 1) as f64;
                let offset = (rounded - *min as i128) as f64;
                ((offset + 0.5) / count).clamp(0.0, 1.0)
            }
            VariableKind::Categorical { count } => {
                if *count <= 1 {
                    return 0.5;
                }

                let idx = x.round().clamp(0.0, (*count - 1) as f64);
                ((idx + 0.5) / (*count as f64)).clamp(0.0, 1.0)
            }
            VariableKind::DiscreteSet { values } => {
                let m = values.len();

                if m <= 1 {
                    return 0.5;
                }

                let idx = nearest_discrete_index(values, x);
                (((idx as f64) + 0.5) / (m as f64)).clamp(0.0, 1.0)
            }
        }
    }

    /// Snap a physical value onto its valid discrete/grid/clamped domain.
    #[inline]
    #[must_use]
    pub fn snap(&self, x: f64) -> f64 {
        match &self.kind {
            VariableKind::Continuous { min, max } | VariableKind::LogScale { min, max } => {
                if x.is_nan() {
                    *min
                } else {
                    x.clamp(*min, *max)
                }
            }
            VariableKind::Grid { min, max, step, .. } => snap_to_grid(x, *min, *max, *step),
            VariableKind::Integer { min, max } => {
                if x.is_nan() {
                    *min as f64
                } else {
                    x.round().clamp(*min as f64, *max as f64)
                }
            }
            VariableKind::Categorical { count } => {
                if x.is_nan() {
                    0.0
                } else {
                    x.round().clamp(0.0, count.saturating_sub(1) as f64)
                }
            }
            VariableKind::DiscreteSet { values } => {
                if values.is_empty() {
                    if x.is_nan() { 0.0 } else { x }
                } else {
                    values[nearest_discrete_index(values, x)]
                }
            }
        }
    }

    /// Derivative `dx / du` of the continuous relaxation at normalized coordinate `u`.
    #[inline]
    #[must_use]
    pub fn d_decode_du(&self, u: f64) -> f64 {
        let uc = if u.is_nan() { 0.0 } else { u.clamp(0.0, 1.0) };

        match &self.kind {
            VariableKind::Continuous { min, max } => *max - *min,
            VariableKind::LogScale { min, max } => {
                if *max <= *min {
                    0.0
                } else {
                    let ln_min = min.ln();
                    let ln_span = max.ln() - ln_min;

                    if !ln_span.is_finite() || ln_span <= 0.0 {
                        0.0
                    } else {
                        ln_span * (ln_min + uc * ln_span).exp()
                    }
                }
            }
            VariableKind::Grid {
                min,
                max,
                log_scale,
                ..
            } => {
                if *max <= *min {
                    0.0
                } else if *log_scale {
                    let ln_min = min.ln();
                    let ln_span = max.ln() - ln_min;

                    if !ln_span.is_finite() || ln_span <= 0.0 {
                        0.0
                    } else {
                        ln_span * (ln_min + uc * ln_span).exp()
                    }
                } else {
                    *max - *min
                }
            }
            VariableKind::Integer { min, max } => (*max as i128 - *min as i128) as f64,
            VariableKind::Categorical { count } => count.saturating_sub(1) as f64,
            VariableKind::DiscreteSet { values } => {
                let m = values.len();

                if m <= 1 {
                    return 0.0;
                }

                let idx = ((uc * (m as f64)).floor() as usize).min(m - 1);
                let left = idx.saturating_sub(1);
                let right = (idx + 1).min(m - 1);
                let span = (right - left) as f64;
                ((values[right] - values[left]) / span) * (m as f64)
            }
        }
    }
}

#[inline]
fn nearest_discrete_index(values: &[f64], x: f64) -> usize {
    let m = values.len();

    if m <= 1 || x.is_nan() || x <= values[0] {
        return 0;
    }

    if x >= values[m - 1] {
        return m - 1;
    }

    let pos = values.partition_point(|&v| v < x);

    if pos == 0 {
        return 0;
    }

    if pos >= m {
        return m - 1;
    }

    let lo = values[pos - 1];
    let hi = values[pos];

    // Prefer geometric (log-space) midpoint when adjacent values are strictly positive,
    // matching IEC E-series passive tolerance bands cleanly.
    if lo > 0.0 && hi > 0.0 && x > 0.0 {
        let log_mid = 0.5 * (lo.ln() + hi.ln());

        if x.ln() < log_mid { pos - 1 } else { pos }
    } else {
        let d_lo = x - lo;
        let d_hi = hi - x;

        if d_lo.is_finite() && d_hi.is_finite() {
            if d_lo <= d_hi { pos - 1 } else { pos }
        } else if 0.5 * x - 0.5 * lo <= 0.5 * hi - 0.5 * x {
            pos - 1
        } else {
            pos
        }
    }
}

#[inline]
fn grid_step_count(val: f64, min: f64, step: f64, round: bool) -> f64 {
    let offset = val - min;
    let ratio = if offset.is_finite() {
        offset / step
    } else {
        let half_step = 0.5 * step;

        if half_step <= 0.0 {
            return f64::INFINITY;
        }

        (0.5 * val - 0.5 * min) / half_step
    };

    if round { ratio.round() } else { ratio.floor() }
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

    /// Snap a normalized `[0, 1]^d` point onto canonical discrete/grid cells with
    /// **zero heap allocations**, writing both the canonical unit coordinates into
    /// `snapped_unit_out` and decoded physical coordinates into `phys_out`.
    ///
    /// Continuous coordinates are clamped into `[0, 1]` without loss of precision.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths or non-finite inputs.
    pub fn snap_unit_into(
        &self,
        unit: &[f64],
        snapped_unit_out: &mut [f64],
        phys_out: &mut [f64],
    ) -> Result<()> {
        let d = self.variables.len();

        if unit.len() != d || snapped_unit_out.len() != d || phys_out.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: unit.len().min(snapped_unit_out.len()).min(phys_out.len()),
            });
        }

        for (j, var) in self.variables.iter().enumerate() {
            let uj = unit[j];

            if !uj.is_finite() {
                return Err(Error::NonFinite);
            }

            let clamped = uj.clamp(0.0, 1.0);
            let phys = var.decode(clamped);
            phys_out[j] = phys;
            snapped_unit_out[j] = if var.is_continuous() {
                clamped
            } else {
                var.encode(phys)
            };
        }

        Ok(())
    }

    /// Convenience allocating wrapper around [`Self::snap_unit_into`], returning
    /// `(canonical_unit, snapped_physical)`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths or non-finite inputs.
    pub fn snap_unit(&self, unit: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let d = self.variables.len();
        let mut snapped_u = vec![0.0_f64; d];
        let mut phys = vec![0.0_f64; d];
        self.snap_unit_into(unit, &mut snapped_u, &mut phys)?;
        Ok((snapped_u, phys))
    }

    /// Construct a **rounding-aware trust-region box** `(lo, hi)` inside `[0, 1]^d`
    /// around `center_unit` with target per-axis `half_widths`.
    ///
    /// For every non-continuous variable (`Grid`, `Integer`, `Categorical`, or
    /// `DiscreteSet`), guarantees the box half-width stays at least `1.05 * unit_step_at(j)`
    /// (and reaches at least one adjacent discrete slot even at boundary values),
    /// ensuring trust regions never freeze inside a single rounding cell!
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths or non-finite coordinates / half-widths.
    pub fn rounding_aware_box(
        &self,
        center_unit: &[f64],
        half_widths: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let d = self.variables.len();

        if center_unit.len() != d || half_widths.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: center_unit.len().min(half_widths.len()),
            });
        }

        let mut lo = vec![0.0_f64; d];
        let mut hi = vec![1.0_f64; d];

        for (j, var) in self.variables.iter().enumerate() {
            let cj_raw = center_unit[j];
            let hw_raw = half_widths[j];

            if !cj_raw.is_finite() || !hw_raw.is_finite() {
                return Err(Error::NonFinite);
            }

            let cj = if var.is_continuous() {
                cj_raw.clamp(0.0, 1.0)
            } else {
                var.encode(var.decode(cj_raw))
            };
            let mut half = hw_raw.abs().min(1.0);

            if let Some(step) = var.unit_step_at(cj)
                && step > 0.0
            {
                half = half.max(1.05 * step);
            }

            let mut lj = (cj - half).clamp(0.0, 1.0);
            let mut hj = (cj + half).clamp(0.0, 1.0);

            if let Some(step) = var.unit_step_at(cj)
                && step > 0.0
            {
                let min_span = (1.55 * step).min(1.0);

                if lj <= 0.0 && hj < min_span {
                    hj = min_span;
                } else if hj >= 1.0 && lj > 1.0 - min_span {
                    lj = (1.0 - min_span).max(0.0);
                }
            } else if hj - lj < 1e-6 {
                lj = (cj - 0.05).max(0.0);
                hj = (cj + 0.05).min(1.0);
            }

            lo[j] = lj;
            hi[j] = hj;
        }

        Ok((lo, hi))
    }
}
