#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use minimancer::{
    ActiveHighSigmaEstimator, AskTellSolver, BayesianOptimizer, BoCheckpoint, CmaEs,
    CmaEsCheckpoint, DeCheckpoint, DifferentialEvolution, HighSigmaCheckpoint, MfBoCheckpoint,
    MoboCheckpoint, MultiFidelityBayesianOptimizer, MultiObjectiveBayesianOptimizer, Nsga2,
    Nsga2Checkpoint,
};

fuzz_target!(|data: &[u8]| {
    if let Ok(cp) = serde_json::from_slice::<BoCheckpoint>(data) {
        let _ = BayesianOptimizer::from_checkpoint(cp);
    }

    if let Ok(cp) = serde_json::from_slice::<MfBoCheckpoint>(data) {
        let _ = MultiFidelityBayesianOptimizer::from_checkpoint(cp);
    }

    if let Ok(cp) = serde_json::from_slice::<MoboCheckpoint>(data) {
        let _ = MultiObjectiveBayesianOptimizer::from_checkpoint(cp);
    }

    if let Ok(cp) = serde_json::from_slice::<HighSigmaCheckpoint>(data) {
        let _ = ActiveHighSigmaEstimator::from_checkpoint(cp);
    }

    if let Ok(cp) = serde_json::from_slice::<DeCheckpoint>(data) {
        let _ = DifferentialEvolution::from_checkpoint(cp);
    }

    if let Ok(cp) = serde_json::from_slice::<CmaEsCheckpoint>(data) {
        let _ = CmaEs::from_checkpoint(cp);
    }

    if let Ok(cp) = serde_json::from_slice::<Nsga2Checkpoint>(data) {
        let _ = Nsga2::from_checkpoint(cp);
    }
});
