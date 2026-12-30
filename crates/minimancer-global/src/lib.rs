#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod backfit;
pub mod certified;
pub mod cmaes;
pub mod de;
mod de_polish;
pub mod large_cmaes;
pub mod minimax;
pub mod nsga2;
pub mod pipeline;
pub mod sampling;

pub use backfit::{
    BackfitOptions, BackfitResult, BackfitSampler, BayesianBackfitter, ChainDraws,
    GaussianBackfitProblem, HmcConfig, LogPosterior, MassMatrix, MassMatrixAdaptation, NutsConfig,
    effective_sample_size, split_rhat,
};
pub use certified::{
    CertifiedExtrema, CertifiedGlobalMinimizer, CertifiedGlobalOptions, CertifiedOptimum,
    EnclosureError, Interval, MultiTaylorModel,
};
pub use cmaes::{CmaEs, CmaEsCheckpoint, CmaEsOptions};
pub use de::{DeCheckpoint, DeOptions, DeStrategy, DifferentialEvolution};
pub use large_cmaes::{
    LmCmaEs, LmCmaEsCheckpoint, LmCmaEsOptions, SepCmaEs, SepCmaEsCheckpoint, SepCmaEsOptions,
};
pub use minimancer_core as core;
pub use minimax::{
    FnRobustObjective, InnerMaximizerKind, RobustMinimaxOptions, RobustMinimaxResult,
    RobustMinimaxSolver, RobustObjective, WorstCaseCorner,
};
pub use nsga2::{
    Nsga2, Nsga2Checkpoint, Nsga2Options, ParetoIndividual, constrained_dominates,
    hypervolume_indicator, non_dominated_indices, r2_indicator,
};
pub use pipeline::{GlobalLocalPipeline, LocalPolish, PipelineResult};
pub use sampling::{InitSampling, generate_unit_samples};
