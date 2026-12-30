#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod bobyqa;
pub mod coloring;
pub mod constrained;
pub mod deriv;
pub mod gauss_newton;
pub mod lbfgsb;
pub mod lm;
pub mod lsr1;
pub mod nelder_mead;
pub mod newton_cg;

pub use bobyqa::{Bobyqa, BobyqaOptions, BobyqaWorkspace};
pub use coloring::{
    ColoringKind, SparseCompressedPattern, SparseHessianColoring, SparseHessianRecoveryWorkspace,
    VertexOrdering,
};
pub use constrained::{
    ConstrainedResult, HessianApproximation, InteriorPointOptions, InteriorPointSolver,
    InteriorPointWorkspace, IpoptStepSummary, SparseKktWorkspace, SqpOptions, SqpQpBackend,
    SqpSolver, TruncatedNewtonSqp, TruncatedNewtonSqpOptions, TruncatedNewtonSqpStepSummary,
    TruncatedNewtonSqpWorkspace,
};
pub use deriv::{DerivativeCheckOptions, DerivativeCheckReport, DerivativeChecker};
pub use gauss_newton::{
    GaussNewtonOptions, GaussNewtonSolver, GaussNewtonWorkspace, SvdStepInfo,
    compute_svd_regularized_step, compute_svd_regularized_step_slice,
    compute_svd_regularized_step_with_workspace,
};
pub use lbfgsb::{LbfgsB, LbfgsBOptions, LbfgsBStepSummary, LbfgsBWorkspace};
pub use lm::{LmOptions, LmSolver, LmStepSummary, LmWorkspace};
pub use lsr1::{
    LimitedMemorySr1Options, LimitedMemorySr1StepSummary, LimitedMemorySr1TrustRegion,
    LimitedMemorySr1Workspace,
};
pub use minimancer_core as core;
pub use nelder_mead::{NelderMead, NelderMeadOptions, NelderMeadStepSummary, NelderMeadWorkspace};
pub use newton_cg::{
    TrustRegionNewtonCg, TrustRegionNewtonCgOptions, TrustRegionNewtonCgStepSummary,
    TrustRegionNewtonCgWorkspace,
};
