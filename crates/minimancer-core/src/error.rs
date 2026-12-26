//! Error types shared across all `minimancer` crates.

use alloc::string::String;

/// Errors produced by variable domains, problem evaluations, linear algebra
/// backends, checkpoints, and solver execution.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum Error {
    /// Expected and supplied vector or matrix dimensions disagree.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length or dimension.
        expected: usize,
        /// Actual length or dimension supplied.
        actual: usize,
    },

    /// A design space or variable domain specification is invalid.
    #[error("invalid variable domain at index {index}: {reason}")]
    InvalidVariable {
        /// Zero-based variable index in the design space.
        index: usize,
        /// Human-readable reason for rejection.
        reason: &'static str,
    },

    /// A solver configuration option or numeric parameter is invalid.
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),

    /// A candidate coordinate, objective, gradient, or constraint was NaN or infinite.
    #[error("non-finite numeric value encountered")]
    NonFinite,

    /// The user-supplied objective, residual, or constraint callback failed.
    #[error("evaluation failed: {message}")]
    EvaluationFailed {
        /// Diagnostic message supplied by the callback.
        message: String,
    },

    /// A candidate evaluation was rejected or missing during `AskTell` reporting.
    #[error("unknown or duplicate candidate id {0}")]
    UnknownCandidate(u64),

    /// An internal linear algebra factorization or solve failed.
    #[error("linear algebra failure: {0}")]
    LinearAlgebra(&'static str),

    /// Execution was cancelled via a [`crate::StopSignal`] or `CancelToken`.
    #[error("optimization cancelled")]
    Cancelled,

    /// A serialized solver checkpoint failed structural validation.
    #[error("corrupt or incompatible checkpoint: {0}")]
    InvalidCheckpoint(&'static str),

    /// A problem does not provide an optional derivative or structure hook.
    #[error("operation not supported: {0}")]
    NotSupported(&'static str),
}

/// Convenience result alias for `minimancer`.
pub type Result<T> = core::result::Result<T, Error>;
