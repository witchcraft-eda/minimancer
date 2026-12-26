#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod cmaes;
pub mod de;
pub mod nsga2;
pub mod pipeline;
pub mod sampling;

pub use cmaes::{CmaEs, CmaEsCheckpoint, CmaEsOptions};
pub use de::{DeCheckpoint, DeOptions, DeStrategy, DifferentialEvolution};
pub use minimancer_core as core;
pub use nsga2::{
    Nsga2, Nsga2Checkpoint, Nsga2Options, ParetoIndividual, constrained_dominates,
    hypervolume_indicator, non_dominated_indices, r2_indicator,
};
pub use pipeline::{GlobalLocalPipeline, LocalPolish, PipelineResult};
pub use sampling::{InitSampling, generate_unit_samples};
