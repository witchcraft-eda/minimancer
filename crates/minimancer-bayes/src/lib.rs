#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod acquisition;
pub mod active_subspace;
pub mod bo;
pub mod cholesky_inc;
pub mod high_sigma;
pub mod mfmc;
pub mod mobo;
mod mobo_boxes;
pub mod multifidelity;
pub mod nystrom;
pub mod pathwise;
pub mod qlog_acq;
pub mod qlog_nehvi;
pub mod robust_gp;
pub mod saasbo;
pub mod screening;
pub mod surrogate;
pub mod svgp;
pub mod turbo_m;
pub mod warm_start;

pub use acquisition::{
    AcquisitionKind, AcquisitionOptOptions, AcquisitionWorkspace, maximize_acquisition,
    maximize_acquisition_with_workspace,
};
pub use active_subspace::{ActiveSubspaceGek, ActiveSubspaceOptions, SubspaceMethod};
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
pub use mfmc::{
    MfmcAllocation, MfmcEstimate, MfmcEstimator, MfmcPilotStats, MfmcQuantileEstimate,
    MfmcTailEstimate, MlmcEstimate, MlmcEstimator, MlmcLevelStats, MlmcOptions, MlmcSummary,
    TailControlVariateKind, estimate_pilot_statistics,
};
pub use minimancer_core as core;
pub use mobo::{MoboCheckpoint, MoboOptions, MultiObjectiveBayesianOptimizer};
pub use multifidelity::{
    MfBoCheckpoint, MultiFidelityBayesianOptimizer, MultiFidelityBoOptions,
    MultiFidelityGekAdjointOptions, fit_multi_fidelity_gek_adjoint,
};
pub use nystrom::{
    NystromFitReport, NystromGp, NystromGpOptions, NystromPcgWorkspace, NystromSketchKind,
    NystromSlqOptions, NystromSolveMode,
};
pub use pathwise::{PathwiseGpSampler, PathwisePosteriorSample, PathwiseSampleOptions};
pub use qlog_acq::{
    QLogEiOptions, eval_qlog_ei, eval_qlog_ei_with_grad, eval_qlog_noisy_ei,
    eval_qlog_noisy_ei_with_grad, log_h_and_deriv, log_softplus_and_deriv, log_sum_exp,
    maximize_qlog_ei_candidate,
};
pub use qlog_nehvi::{
    Hyperbox, NdBoxDecomposition, QLogNehviOptions, eval_qlog_ehvi_marginal, eval_qlog_nehvi,
};
pub use robust_gp::{
    HeteroscedasticGp, HeteroscedasticGpOptions, HeteroscedasticPrediction, StudentTGp,
    StudentTGpOptions,
};
pub use saasbo::{SaasBoCheckpoint, SaasBoOptimizer, SaasBoOptions};
pub use screening::{
    CornerStats, FailFastCandidateOutcome, MultiStageScreeningPipeline, RankerTelemetry,
    ScreeningBatchResult, ScreeningTelemetry, StageEval, StageSpec, StageTelemetry,
    SuccessiveHalvingGate, WorstCornerRanker, WorstCornerRankerOptions,
};
pub use surrogate::{
    GpGradPrediction, IncrementalGek, IncrementalGp, JointPosteriorWithGrad, SurrogateModel,
    SurrogateWorkspace,
};
pub use svgp::{VariationalGp, VariationalGpOptions};
pub use turbo_m::{TurboMCheckpoint, TurboMOptimizer, TurboMOptions};
pub use warm_start::{
    WarmStartDecision, WarmStartFallbackPolicy, WarmStartFallbackReason, WarmStartMode,
    WarmStartOptions, WarmStartPredictor, WarmStartTelemetry, WarmStartWorkspace,
};
