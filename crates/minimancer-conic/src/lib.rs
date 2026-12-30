#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod admm;
pub mod cones;
pub mod csc;
pub mod ipm;
mod kkt;
mod ruiz;

pub use admm::{
    AdmmQpOptions, AdmmQpProblem, AdmmQpResult, AdmmQpSolver, AdmmQpStatus, AdmmQpWorkspace,
};
pub use cones::ConeSpec;
pub use cones::psd::{psd_smat, psd_svec, psd_svec_index, psd_triangle_dim};
pub use csc::CscMatrix;
pub use ipm::{
    ConicIpOptions, ConicIpProblem, ConicIpResult, ConicIpSolver, ConicIpStatus,
    ConicIpStepSummary, ConicIpWorkspace,
};
pub use minimancer_core as core;
