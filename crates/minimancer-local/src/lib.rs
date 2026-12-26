#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod bobyqa;
pub mod constrained;
pub mod deriv;
pub mod gauss_newton;
pub mod lbfgsb;
pub mod lm;
pub mod nelder_mead;

pub use bobyqa::{Bobyqa, BobyqaOptions, BobyqaWorkspace};
pub use constrained::{
    ConstrainedResult, HessianApproximation, InteriorPointOptions, InteriorPointSolver,
    SparseKktWorkspace, SqpOptions, SqpSolver,
};
pub use deriv::{DerivativeCheckOptions, DerivativeCheckReport, DerivativeChecker};
pub use gauss_newton::{
    GaussNewtonOptions, GaussNewtonSolver, GaussNewtonWorkspace, SvdStepInfo,
    compute_svd_regularized_step, compute_svd_regularized_step_slice,
    compute_svd_regularized_step_with_workspace,
};
pub use lbfgsb::{LbfgsB, LbfgsBOptions, LbfgsBStepSummary, LbfgsBWorkspace};
pub use lm::{LmOptions, LmSolver, LmStepSummary, LmWorkspace};
pub use minimancer_core as core;
pub use nelder_mead::{NelderMead, NelderMeadOptions, NelderMeadStepSummary, NelderMeadWorkspace};
