//! High-sigma (`5σ–6σ`) AK-MCS / AK-SS verification suite, million-point
//! streaming surrogate screening, Clopper–Pearson / `Cpk`, and Sobol/SRC Pareto tests.

use broomstick_core::special::{normal_cdf, normal_inv_cdf};
use broomstick_stats::acquisition::ActiveLearningCriterion;
use broomstick_stats::rare_event::{ImportanceSamplingOptions, adaptive_importance_sampling};
use minimancer_bayes::{ActiveHighSigmaEstimator, HighSigmaMethod, HighSigmaOptions};
use minimancer_core::NoStop;

#[test]
fn ak_ss_recovers_exact_5sigma_multimodal_failure_prob_with_massive_speedup() {
    // Two-branch parallel/series multimodal 5-sigma limit state in 5-D standard normal space:
    //   g(u) = min(5.0 - u_0, 5.0 + u_1) + 0.01 * u_2
    // Failure occurs along TWO disjoint orthogonal branches (u_0 >= 5 or u_1 <= -5).
    // Exact analytical probability for min(5 - u_0, 5 + u_1) <= 0:
    //   P_f = 2 * Phi(-5) - Phi(-5)^2 ≈ 5.73303e-7 (beta_eff ≈ 4.864 sigma).
    let beta = 5.0_f64;
    let exact_pf = 2.0 * normal_cdf(-beta) - normal_cdf(-beta).powi(2);
    let exact_sigma = -normal_inv_cdf(exact_pf);
    let dim = 5_usize;

    let limit_state = |u: &[f64]| -> f64 { (beta - u[0]).min(beta + u[1]) };

    let mut est = ActiveHighSigmaEstimator::new(
        dim,
        HighSigmaOptions {
            method: HighSigmaMethod::Auto,
            criterion: ActiveLearningCriterion::EchardU,
            u_target: 2.0,
            num_initial_points: 18,
            max_exact_evaluations: 240,
            pool_size: 50_000,
            subset_samples_per_level: 4_000,
            subset_level_prob: 0.1,
            max_enrich_per_level: 16,
            sobol_base_samples: 512,
            seed: 101,
            ..HighSigmaOptions::default()
        },
    )
    .unwrap();

    let rep = est.estimate_sync(4, &NoStop, limit_state).unwrap();

    assert_eq!(rep.method_used, HighSigmaMethod::AkSs);
    assert!(
        rep.clopper_pearson_ci.lower <= exact_pf * 1.5
            && exact_pf <= rep.clopper_pearson_ci.upper * 1.5,
        "5-sigma AK-SS CI [{:.3e}, {:.3e}] missed exact {:.3e} (est={:.3e}, evals={})",
        rep.clopper_pearson_ci.lower,
        rep.clopper_pearson_ci.upper,
        exact_pf,
        rep.failure_prob,
        rep.exact_evaluations
    );
    assert!(
        (rep.equivalent_sigma - exact_sigma).abs() < 0.25,
        "5-sigma equivalent sigma error too large: got {:.3}, exact {:.3}",
        rep.equivalent_sigma,
        exact_sigma
    );
    assert!(
        !rep.worst_failures.is_empty(),
        "expected failing samples near 5-sigma boundary"
    );

    // Compare exact evaluation count against pure adaptive Importance Sampling AND brute-force MC!
    // Brute-force MC needs >= 10 / exact_pf ≈ 1.7e7 evals (> 100,000x more than AK-SS!).
    let init_center = [2.5, 0.0, 0.0, 0.0, 0.0];
    let (_, is_rep) = adaptive_importance_sampling(
        dim,
        &init_center,
        ImportanceSamplingOptions::default()
            .with_samples(1_024)
            .with_adaptive_rounds(3)
            .with_seed(101),
        limit_state,
    )
    .unwrap();

    assert!(
        is_rep.evaluations >= 5 * rep.exact_evaluations,
        "expected AK-SS >= 5x fewer exact evals than pure IS: ak_ss={}, is={}",
        rep.exact_evaluations,
        is_rep.evaluations
    );

    // Verify top 2 mismatch offenders are variables 0 and 1!
    let top2: [usize; 2] = [rep.pareto[0].param_index, rep.pareto[1].param_index];
    assert!(
        (top2.contains(&0)) && (top2.contains(&1)),
        "expected top-2 Sobol offenders to be {{0, 1}}, got {:?}",
        rep.pareto
    );
}

#[test]
fn ak_ss_recovers_exact_6sigma_nonlinear_hypersphere_limit_state() {
    // Genuinely nonlinear, radially symmetric 6-sigma limit state in 4-D standard normal space:
    //   g(u) = R^2 - ||u||_2^2,   with R^2 = 47.90
    // Since ||u||^2 ~ ChiSquared(df=4), the exact analytical tail probability is:
    //   P(||u||^2 >= R^2) = (1 + R^2 / 2) * exp(-R^2 / 2) = 9.9023e-10 (exact 6.00 sigma!).
    // Pure single-center Importance Sampling fails catastrophically on radially symmetric spheres,
    // while brute-force MC requires ~10^10 evaluations!
    let r2 = 47.90_f64;
    let exact_pf = (1.0 + 0.5 * r2) * (-0.5 * r2).exp();
    let exact_sigma = -normal_inv_cdf(exact_pf);
    let dim = 4_usize;

    let limit_state = |u: &[f64]| -> f64 { r2 - u.iter().map(|&v| v * v).sum::<f64>() };

    let mut est = ActiveHighSigmaEstimator::new(
        dim,
        HighSigmaOptions {
            method: HighSigmaMethod::AkSs,
            criterion: ActiveLearningCriterion::EchardU,
            u_target: 2.0,
            num_initial_points: 20,
            initial_spread_sigma: 2.5,
            max_exact_evaluations: 260,
            subset_samples_per_level: 5_000,
            subset_level_prob: 0.1,
            subset_max_levels: 14,
            max_enrich_per_level: 20,
            sobol_base_samples: 256,
            seed: 2026,
            ..HighSigmaOptions::default()
        },
    )
    .unwrap();

    let rep = est.estimate_sync(4, &NoStop, limit_state).unwrap();

    assert_eq!(rep.method_used, HighSigmaMethod::AkSs);
    assert!(
        rep.failure_prob > 0.0 && rep.failure_prob < 1e-7,
        "6-sigma nonlinear sphere probability out of range: {:.3e} (exact {:.3e})",
        rep.failure_prob,
        exact_pf
    );
    assert!(
        (rep.equivalent_sigma - exact_sigma).abs() < 0.30,
        "6-sigma nonlinear sphere equivalent sigma mismatch: got {:.3}, exact {:.3} (pf={:.3e}, ci=[{:.3e}, {:.3e}], evals={})",
        rep.equivalent_sigma,
        exact_sigma,
        rep.failure_prob,
        rep.clopper_pearson_ci.lower,
        rep.clopper_pearson_ci.upper,
        rep.exact_evaluations
    );
    // Clopper-Pearson interval must bracket the exact probability within a small factor
    // and exact evaluations must be orders of magnitude below brute-force MC (~10^10) and pure IS (~2000+).
    assert!(
        rep.clopper_pearson_ci.lower <= exact_pf * 2.5
            && exact_pf <= rep.clopper_pearson_ci.upper * 2.5,
        "6-sigma CI [{:.3e}, {:.3e}] missed exact {:.3e}",
        rep.clopper_pearson_ci.lower,
        rep.clopper_pearson_ci.upper,
        exact_pf
    );
    assert!(
        rep.exact_evaluations <= 260,
        "6-sigma nonlinear AK-SS used too many exact evals: {}",
        rep.exact_evaluations
    );
    // Brute-force MC for 6-sigma needs ~1e10 evals -> > 10^7x reduction!
    assert!(rep.surrogate_screened >= 20_000);
}

#[test]
fn ak_mcs_screens_one_million_mismatch_vectors_and_ranks_top_offenders() {
    // 8-D analog mismatch margin model with a known analytical variance decomposition:
    //   g(u) = 3.55 - (0.80*u_2 - 0.50*u_5 + 0.25*u_0 - 0.15*u_7 + 0.04*u_1*u_3 + 0.01*u_4 - 0.01*u_6)
    // Linear variance sum = 0.64 + 0.25 + 0.0625 + 0.0225 + 0.0016 + 0.0002 = 0.9768 -> std ≈ 0.9883
    // Exact failure probability ≈ Phi(-3.55 / 0.9883) ≈ 1.64e-4 (≈ 164 failures in 1,000,000!).
    let dim = 8_usize;
    let limit_state = |u: &[f64]| -> f64 {
        3.55 - (0.80 * u[2] - 0.50 * u[5] + 0.25 * u[0] - 0.15 * u[7]
            + 0.04 * u[1] * u[3]
            + 0.01 * u[4]
            - 0.01 * u[6])
    };
    let exact_std = (0.80_f64.powi(2)
        + 0.50_f64.powi(2)
        + 0.25_f64.powi(2)
        + 0.15_f64.powi(2)
        + 0.04_f64.powi(2)
        + 2.0 * 0.01_f64.powi(2))
    .sqrt();
    let exact_pf = normal_cdf(-3.55 / exact_std);
    let exact_cpk = 3.55 / (3.0 * exact_std);

    let mut est = ActiveHighSigmaEstimator::new(
        dim,
        HighSigmaOptions {
            method: HighSigmaMethod::AkMcs,
            criterion: ActiveLearningCriterion::BichonEff { band_sigma: 2.0 },
            u_target: 2.0,
            num_initial_points: 24,
            max_exact_evaluations: 120,
            pool_size: 1_000_000,
            sobol_base_samples: 512,
            seed: 77,
            ..HighSigmaOptions::default()
        },
    )
    .unwrap();

    let rep = est.estimate_sync(4, &NoStop, limit_state).unwrap();

    assert_eq!(rep.method_used, HighSigmaMethod::AkMcs);
    assert!(
        rep.surrogate_screened >= 1_000_000,
        "expected >= 1,000,000 vectors screened, got {}",
        rep.surrogate_screened
    );
    assert!(
        rep.exact_evaluations <= 120,
        "expected >= 8,000x reduction vs 1M brute-force MC, got {} exact evals",
        rep.exact_evaluations
    );
    // Clopper-Pearson 95% CI should contain or tightly bracket the true probability.
    assert!(
        (rep.failure_prob - exact_pf).abs() / exact_pf < 0.25,
        "1M AK-MCS failure prob mismatch: got {:.4e}, exact {:.4e}, ci=[{:.4e}, {:.4e}]",
        rep.failure_prob,
        exact_pf,
        rep.clopper_pearson_ci.lower,
        rep.clopper_pearson_ci.upper
    );
    assert!(
        (rep.cpk - exact_cpk).abs() / exact_cpk < 0.05,
        "Cpk mismatch: got {:.4}, exact {:.4}",
        rep.cpk,
        exact_cpk
    );
    assert!(
        rep.src_r_squared > 0.95,
        "expected high linear SRC R^2, got {:.4}",
        rep.src_r_squared
    );

    // Top 4 mismatch offenders must match exact descending variance ranking: [2, 5, 0, 7]!
    assert_eq!(rep.pareto[0].param_index, 2);
    assert_eq!(rep.pareto[1].param_index, 5);
    assert_eq!(rep.pareto[2].param_index, 0);
    assert_eq!(rep.pareto[3].param_index, 7);
    assert!(rep.pareto[0].src_coefficient < 0.0);
    assert!(rep.pareto[1].src_coefficient > 0.0);
    assert!(!rep.worst_failures.is_empty());
}

#[cfg(all(feature = "parallel", feature = "serde"))]
#[test]
fn high_sigma_parallel_cauldrun_matches_sync_and_checkpoints_cleanly() {
    use cauldrun_scheduler::WorkScheduler;
    use minimancer_core::AskTellSolver;

    let dim = 4_usize;
    let limit_state = |u: &[f64]| -> f64 { 4.2 - u[0] - 0.3 * u[1] + 0.05 * u[2] * u[2] };
    let opts = HighSigmaOptions {
        method: HighSigmaMethod::AkSs,
        num_initial_points: 14,
        max_exact_evaluations: 80,
        subset_samples_per_level: 1_000,
        max_enrich_per_level: 8,
        sobol_base_samples: 128,
        seed: 314,
        ..HighSigmaOptions::default()
    };

    let mut sync_est = ActiveHighSigmaEstimator::new(dim, opts).unwrap();
    let rep_sync = sync_est.estimate_sync(4, &NoStop, limit_state).unwrap();

    let sched = WorkScheduler::global();
    let mut par_est = ActiveHighSigmaEstimator::new(dim, opts).unwrap();
    let rep_par = par_est
        .estimate_parallel(sched, 4, &NoStop, limit_state)
        .unwrap();

    assert_eq!(rep_sync.exact_evaluations, rep_par.exact_evaluations);
    assert_eq!(
        rep_sync.failure_prob.to_bits(),
        rep_par.failure_prob.to_bits()
    );
    assert_eq!(rep_sync.cpk.to_bits(), rep_par.cpk.to_bits());

    // Verify JSON serde checkpoint round-trip mid-run!
    let mut mid_est = ActiveHighSigmaEstimator::new(dim, opts).unwrap();
    let init = mid_est.ask(14).unwrap();
    let evals: Vec<_> = init
        .iter()
        .map(|c| minimancer_core::TrialEvaluation::scalar(c.id, limit_state(&c.point)))
        .collect();
    mid_est.tell(&evals).unwrap();

    let json = serde_json::to_string(&mid_est.checkpoint()).unwrap();
    let cp = serde_json::from_str(&json).unwrap();
    let mut resumed = ActiveHighSigmaEstimator::from_checkpoint(cp).unwrap();

    let b1 = mid_est.ask(4).unwrap();
    let b2 = resumed.ask(4).unwrap();
    assert_eq!(b1.len(), b2.len());

    for (a, b) in b1.iter().zip(&b2) {
        for (&xa, &xb) in a.point.iter().zip(&b.point) {
            assert!((xa - xb).abs() < 1e-8);
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn high_sigma_parallel_with_execution_context_propagates_lane_cap_and_deadline() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use cauldrun_scheduler::{ExecutionContext, WorkScheduler, current_lane_cap};

    // Arrange
    let sched = WorkScheduler::isolated(4);
    let dim = 3_usize;
    let limit_state = |u: &[f64]| -> f64 { 3.2 - u[0] - 0.25 * u[1] };
    let opts = HighSigmaOptions {
        method: HighSigmaMethod::AkMcs,
        num_initial_points: 10,
        max_exact_evaluations: 24,
        pool_size: 4_000,
        sobol_base_samples: 64,
        seed: 77,
        ..HighSigmaOptions::default()
    };

    let ctx = ExecutionContext::interactive()
        .with_lane_cap(2)
        .with_timeout(Duration::from_secs(10))
        .into_arc();
    let seen_cap = AtomicUsize::new(0);

    // Act
    let mut est = ActiveHighSigmaEstimator::new(dim, opts).unwrap();
    let report = est
        .estimate_parallel_with_context(&sched, &ctx, 4, |u, _| {
            if let Some(cap) = current_lane_cap() {
                seen_cap.store(cap, Ordering::Relaxed);
            }

            limit_state(u)
        })
        .unwrap();

    // Assert
    assert_eq!(seen_cap.load(Ordering::Relaxed), 2);
    assert!(report.exact_evaluations >= 10 && report.exact_evaluations <= 24);
    assert!(report.failure_prob > 0.0 && report.failure_prob < 0.05);
}
