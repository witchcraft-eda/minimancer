#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod acquisition;
pub mod bo;
pub mod cholesky_inc;
pub mod high_sigma;
pub mod mobo;
mod mobo_boxes;
pub mod multifidelity;
pub mod nystrom;
pub mod surrogate;

pub use acquisition::{
    AcquisitionKind, AcquisitionOptOptions, AcquisitionWorkspace, maximize_acquisition,
    maximize_acquisition_with_workspace,
};
pub use bo::{BayesianOptimizer, BoCheckpoint, BoOptions, TurboOptions};
pub use broomstick_interpolation::{
    GpFitOptions, GpKernel, GpPrediction, MultiFidelityFitOptions, MultiFidelityGek,
};
pub use cholesky_inc::IncrementalCholesky;
pub use high_sigma::{
    ActiveHighSigmaEstimator, FailureSample, HighSigmaCheckpoint, HighSigmaMethod,
    HighSigmaOptions, HighSigmaReport, HighSigmaScreenWorkspace, OffenderRank,
    StreamingScreenSummary, screen_gp_pool_with_workspace,
};
pub use minimancer_core as core;
pub use mobo::{MoboCheckpoint, MoboOptions, MultiObjectiveBayesianOptimizer};
pub use multifidelity::{
    MfBoCheckpoint, MultiFidelityBayesianOptimizer, MultiFidelityBoOptions,
    MultiFidelityGekAdjointOptions, fit_multi_fidelity_gek_adjoint,
};
pub use nystrom::{
    NystromFitReport, NystromGp, NystromGpOptions, NystromPcgWorkspace, NystromSketchKind,
    NystromSolveMode,
};
pub use surrogate::{
    GpGradPrediction, IncrementalGek, IncrementalGp, SurrogateModel, SurrogateWorkspace,
};
