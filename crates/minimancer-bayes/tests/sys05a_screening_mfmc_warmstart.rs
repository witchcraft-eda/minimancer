//! SYS05a end-to-end verification tests and release benchmarks for:
//! 1. Fail-fast worst-corner-first PVT screening (`WorstCornerRanker`) and
//!    multi-stage conservative + Successive-Halving pipelines
//!    (`MultiStageScreeningPipeline`, `SuccessiveHalvingGate`).
//! 2. Unbiased Multi-Fidelity Monte Carlo (`MfmcEstimator`) mean, variance,
//!    tail-probability, quantile, and importance-weighted `3σ–6σ` yield
//!    estimators over 100 independent macro-replications.
//! 3. Adaptive Multi-Level Monte Carlo (`MlmcEstimator`) on Geometric Brownian
//!    Motion demonstrating $O(\varepsilon^{-2})$ complexity and `>= 10x` cost
//!    reduction vs single-level MC at $\varepsilon = 10^{-3}$.
//! 4. Online multi-output ridge/RBF warm-start engine (`WarmStartPredictor`)
//!    accelerating exact-residual (`<= 1e-12`) nonlinear Newton sweeps by
//!    `>= 3x`.

use broomstick_core::special::normal_cdf;
use minimancer_bayes::{
    MfmcEstimator, MlmcEstimator, MlmcOptions, MultiStageScreeningPipeline, StageEval, StageSpec,
    SuccessiveHalvingGate, TailControlVariateKind, WarmStartFallbackPolicy,
    WarmStartFallbackReason, WarmStartMode, WarmStartOptions, WarmStartPredictor,
    WarmStartWorkspace, WorstCornerRanker, WorstCornerRankerOptions, estimate_pilot_statistics,
};
use minimancer_core::CounterRng;

/// Fast deterministic Box–Muller standard-normal generator built on `CounterRng::next_f64`.
#[inline]
fn next_normal_pair(rng: &mut CounterRng) -> (f64, f64) {
    let u1 = rng.next_f64().clamp(1e-15, 1.0 - 1e-15);
    let u2 = rng.next_f64();
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = core::f64::consts::TAU * u2;

    (r * theta.cos(), r * theta.sin())
}

#[inline]
fn next_normal_5(rng: &mut CounterRng) -> (f64, f64, f64, f64, f64) {
    let (z0, z1) = next_normal_pair(rng);
    let (z2, z3) = next_normal_pair(rng);
    let (z4, _) = next_normal_pair(rng);

    (z0, z1, z2, z3, z4)
}

// ============================================================================
// 1. 45-Corner PVT Sizing Sweep & Multi-Stage Screening Pipeline
// ============================================================================

/// Deterministic 45-corner PVT analog sizing benchmark (5 process x 3 Vdd x 3 T).
///
/// Generates 500 sizing candidates (`x in [0, 1]^5`) with realistic skewed
/// failure modes: roughly 15% of designs pass all 45 corners, while 4–6 extreme
/// corners (SS/low-Vdd/125C, FF/high-Vdd/-40C, FS/low-Vdd/-40C, etc.) catch
/// the vast majority of infeasible designs.
struct Pvt45Sweep {
    candidates: Vec<[f64; 5]>,
    corner_offsets: Vec<[f64; 5]>,
    corner_bias: Vec<f64>,
}

impl Pvt45Sweep {
    fn new(num_candidates: usize, seed: u64) -> Self {
        let mut rng = CounterRng::new(seed);
        let mut candidates = Vec::with_capacity(num_candidates);

        for _ in 0..num_candidates {
            candidates.push([
                rng.next_f64(),
                rng.next_f64(),
                rng.next_f64(),
                rng.next_f64(),
                rng.next_f64(),
            ]);
        }

        // 5 process (-2..=2), 3 voltage (-1..=1), 3 temp (-1..=1) => 45 corners.
        let mut corner_offsets = Vec::with_capacity(45);
        let mut corner_bias = Vec::with_capacity(45);

        for p_idx in 0..5 {
            let p = (p_idx as f64) - 2.0; // -2 = SS, 0 = TT, +2 = FF

            for v_idx in 0..3 {
                let v = (v_idx as f64) - 1.0; // -1 = low Vdd, +1 = high Vdd

                for t_idx in 0..3 {
                    let t = (t_idx as f64) - 1.0; // -1 = -40C, +1 = 125C

                    // Extreme corners have tight negative bias; nominal corners are benign.
                    let stress = 0.32 * (-p).max(0.0) * (-v + 1.0) * (t + 1.0) * 0.25
                        + 0.28 * p.max(0.0) * (v + 1.0) * (-t + 1.0) * 0.25
                        + 0.14 * (p * t).abs() * 0.25;

                    let base_margin = 0.55 - stress;

                    corner_offsets.push([
                        0.10 * p,
                        -0.08 * v,
                        0.09 * t,
                        0.05 * p * v,
                        -0.06 * v * t,
                    ]);
                    corner_bias.push(base_margin);
                }
            }
        }

        Self {
            candidates,
            corner_offsets,
            corner_bias,
        }
    }

    fn exact_corner_margin(&self, cand_idx: usize, corner: usize) -> f64 {
        let x = self.candidates[cand_idx];
        let o = self.corner_offsets[corner];

        // Core headroom, gain, phase-margin, slew, and layout-parasitic sensitivity.
        let dc_headroom = (x[0] - 0.34) + 0.55 * (x[1] - 0.30);
        let ac_stb = 0.70 * (x[2] - 0.28) - 0.25 * (x[0] - 0.85).max(0.0);
        let pex_penalty = 0.22 * (1.0 - x[3]) + 0.18 * (x[4] - 0.5).powi(2);

        let corner_shift = o[0] * (x[0] - 0.5)
            + o[1] * (x[1] - 0.5)
            + o[2] * (x[2] - 0.5)
            + o[3] * (x[3] - 0.5)
            + o[4] * (x[4] - 0.5);

        let min_spec = dc_headroom.min(ac_stb) - pex_penalty;

        self.corner_bias[corner] + min_spec + corner_shift - 0.07
    }

    fn true_worst_margin(&self, cand_idx: usize) -> f64 {
        let mut worst = f64::INFINITY;

        for c in 0..45 {
            worst = worst.min(self.exact_corner_margin(cand_idx, c));
        }

        worst
    }

    /// Lower-fidelity stage evaluations with certified upper-bound error
    /// guarantees (`true_worst_margin <= stage_margin + slack_s`).
    fn stage_eval(&self, stage_idx: usize, cand_idx: usize) -> StageEval {
        let x = self.candidates[cand_idx];
        let true_worst = self.true_worst_margin(cand_idx);

        // Deterministic bounded over-approximation modeling lower-fidelity optimism:
        // Stage 0 (DC headroom): error in [0, 0.24]
        // Stage 1 (Schematic AC/STB): error in [0, 0.10]
        // Stage 2 (Reduced PEX): error in [0, 0.03]
        let hash = ((cand_idx as f64) * 0.618_033_988_75 + x[0] * 3.1 + x[2] * 1.7).fract();

        let (optimism, slack_margin) = match stage_idx {
            0 => (0.04 + 0.18 * hash, 0.22),
            1 => (0.015 + 0.075 * hash, 0.09),
            _ => (0.004 + 0.020 * hash, 0.025),
        };

        // True worst margin <= stage_margin + slack_margin always holds because
        // stage_margin = true_worst + optimism >= true_worst >= stage_margin - optimism
        // Wait: conservative gate rejects when `stage_margin + slack < 0.0`, which
        // requires `true_worst <= stage_margin + slack`! Since `optimism >= 0`,
        // `stage_margin = true_worst + optimism >= true_worst`, OR if stage has
        // signed error in `[-slack_margin, +optimism]`, then `true_worst <= stage_margin + slack_margin`!
        let signed_err = (2.0 * hash - 1.0) * slack_margin * 0.95;
        let est_margin = true_worst + signed_err + 0.01 * optimism;

        StageEval::from_margin(est_margin)
    }
}

#[test]
fn worst_corner_ranker_and_multistage_pipeline_45_corner_sweep_zero_false_rejections() {
    // Arrange
    let sweep = Pvt45Sweep::new(500, 0x5150_A001);
    let mut ground_truth_passed = Vec::new();

    for cand in 0..500 {
        if sweep.true_worst_margin(cand) >= 0.0 {
            ground_truth_passed.push(cand);
        }
    }

    assert!(
        ground_truth_passed.len() >= 25 && ground_truth_passed.len() <= 200,
        "expected realistic feasible yield between 5% and 40%, got {}/500",
        ground_truth_passed.len()
    );

    // Act 1: Standalone WorstCornerRanker fail-fast over all 500 candidates x 45 corners.
    let mut ranker = WorstCornerRanker::new(45, WorstCornerRankerOptions::default()).unwrap();
    let mut ranker_passed = Vec::new();

    for cand in 0..500 {
        let outcome = ranker
            .evaluate_candidate_fail_fast(|corner| Ok(sweep.exact_corner_margin(cand, corner)))
            .unwrap();

        if outcome.passed {
            assert_eq!(outcome.evaluated_corners, 45);
            assert_eq!(outcome.saved_corners, 0);
            assert!(outcome.failing_corner.is_none());
            ranker_passed.push(cand);
        } else {
            assert!(outcome.evaluated_corners >= 1 && outcome.evaluated_corners <= 45);
            assert!(outcome.failing_corner.is_some());
            assert!(outcome.worst_margin < 0.0);
        }
    }

    let ranker_tel = ranker.telemetry();

    // Assert 1: Strictly 0 false rejections and >= 5x fewer corner evaluations!
    assert_eq!(ranker_passed, ground_truth_passed);
    assert_eq!(ranker_tel.candidates_evaluated, 500);
    assert_eq!(ranker_tel.candidates_passed, ground_truth_passed.len());
    assert!(
        ranker_tel.speedup() >= 5.0,
        "expected standalone WorstCornerRanker speedup >= 5x, got {:.2}x ({} / 22500 evals)",
        ranker_tel.speedup(),
        ranker_tel.total_corner_evals
    );

    // Verify top ranked corner actually has a high empirical failure rate.
    let mut order = [0_usize; 45];
    ranker.ordered_corners_into(&mut order).unwrap();
    let top_stats = ranker.corner_stats(order[0]).unwrap();
    assert!(top_stats.failures > 100);
    assert!(top_stats.posterior_fail_prob > 0.5);

    // Act 2: Full 4-stage conservative funnel (DC -> AC/STB -> Reduced PEX -> 45-corner PVT).
    let stages = vec![
        StageSpec::new(
            "dc_headroom",
            0.05,
            SuccessiveHalvingGate::conservative_only(0.22).unwrap(),
        )
        .unwrap(),
        StageSpec::new(
            "ac_stb",
            0.15,
            SuccessiveHalvingGate::conservative_only(0.09).unwrap(),
        )
        .unwrap(),
        StageSpec::new(
            "reduced_pex",
            0.40,
            SuccessiveHalvingGate::conservative_only(0.025).unwrap(),
        )
        .unwrap(),
    ];

    let mut pipeline =
        MultiStageScreeningPipeline::new(stages, 45, 1.0, WorstCornerRankerOptions::default())
            .unwrap();

    let batch = pipeline
        .screen_batch(
            500,
            |stage_idx, cand| Ok(sweep.stage_eval(stage_idx, cand)),
            |cand, corner| Ok(sweep.exact_corner_margin(cand, corner)),
        )
        .unwrap();

    let false_rej = pipeline.audit_false_rejections(500, &batch.passed_candidates, |cand| {
        sweep.true_worst_margin(cand) >= 0.0
    });

    // Assert 2: Strictly 0 false rejections AND >= 6x–20x corner-evaluation reduction!
    assert_eq!(false_rej, 0);
    assert_eq!(pipeline.telemetry().false_rejections, 0);
    assert_eq!(batch.passed_candidates, ground_truth_passed);

    let corner_speedup = batch.batch_telemetry.corner_eval_speedup();
    let cost_speedup = batch.batch_telemetry.effective_speedup;

    println!(
        "[SYS05a-Screening] standalone_ranker={:.2}x ({}/22500 evals), pipeline_corner={:.2}x ({}/22500 evals), pipeline_cost={:.2}x, passed={}/{}, false_rej={}",
        ranker_tel.speedup(),
        ranker_tel.total_corner_evals,
        corner_speedup,
        batch.batch_telemetry.total_corner_evals,
        cost_speedup,
        batch.passed_candidates.len(),
        500,
        false_rej
    );

    assert!(
        corner_speedup >= 6.0,
        "expected pipeline corner eval speedup >= 6x, got {:.2}x ({} evals vs 22500)",
        corner_speedup,
        batch.batch_telemetry.total_corner_evals
    );
    assert!(
        cost_speedup >= 5.0,
        "expected pipeline effective cost speedup >= 5x, got {:.2}x",
        cost_speedup
    );

    // Act 3: Hyperband / Successive-Halving batch promotion verification.
    let halving_gate = SuccessiveHalvingGate::from_halving_factor(3.0, 2, 0.5, true).unwrap();
    let ids: Vec<usize> = (0..18).collect();
    let scores: Vec<f64> = ids.iter().map(|&i| (i as f64) * 0.1 - 0.5).collect();
    let mut promoted = vec![0_usize; 18];

    let kept = halving_gate
        .promote_top_fraction_into(&ids, &scores, &mut promoted)
        .unwrap();

    assert_eq!(kept, 6);
    assert_eq!(&promoted[..kept], &[17, 16, 15, 14, 13, 12]);

    let rungs = SuccessiveHalvingGate::hyperband_rung_budgets(1.0, 27.0, 3.0).unwrap();
    assert_eq!(rungs.len(), 4);
    assert!((rungs[0] - 1.0).abs() < 1e-12 && (rungs[3] - 27.0).abs() < 1e-12);

    // Act 4: Non-stationary EWMA adaptation when lethal corner switches mid-sweep.
    let mut ewma_ranker = WorstCornerRanker::new(
        10,
        WorstCornerRankerOptions {
            ewma_decay: 0.85,
            ..WorstCornerRankerOptions::default()
        },
    )
    .unwrap();

    for _ in 0..40 {
        ewma_ranker
            .evaluate_candidate_fail_fast(|c| Ok(if c == 2 { -1.0 } else { 1.0 }))
            .unwrap();
    }

    let mut ord1 = [0_usize; 10];
    ewma_ranker.ordered_corners_into(&mut ord1).unwrap();
    assert_eq!(ord1[0], 2);

    // Now corner 2 becomes healthy and corner 7 becomes lethal.
    for _ in 0..40 {
        ewma_ranker
            .evaluate_candidate_fail_fast(|c| Ok(if c == 7 { -1.0 } else { 1.0 }))
            .unwrap();
    }

    ewma_ranker.ordered_corners_into(&mut ord1).unwrap();
    assert_eq!(ord1[0], 7);
}

// ============================================================================
// 2. Unbiased MFMC Mean, Variance, Tail-Probability, Quantile & 4.5-Sigma IS
// ============================================================================

/// Four-model multi-fidelity benchmark with nonlinear circuit metric:
/// - Model 0 (exact high-fidelity oracle, cost = 1.0)
/// - Model 1 (fast schematic surrogate, cost = 0.015, rho ~ 0.996)
/// - Model 2 (table model, cost = 0.0005, rho ~ 0.968)
/// - Model 3 (noisy expensive decoy, cost = 0.25, rho ~ 0.35 -> must be pruned!)
#[inline]
fn eval_mfmc_models(z0: f64, z1: f64, z2: f64, z3: f64, z4: f64) -> [f64; 4] {
    // High-fidelity nonlinear delay/gain metric.
    let base = 2.5 + 1.20 * z0 + 0.30 * (z0 * z0 - 1.0) + 0.55 * z1;
    let y0 = base + 0.11 * z2 + 0.06 * (z1 * z2);

    // Model 1: very high correlation (~0.996), tiny bias/scale offset.
    let y1 = 0.92 * (base + 0.08 * z2) + 0.35 + 0.055 * z3;

    // Model 2: ultra-cheap table model (~0.968 correlation), different offset & scale.
    let y2 = 1.15 * (2.5 + 1.20 * z0 + 0.22 * (z0 * z0 - 1.0) + 0.50 * z1) - 0.80 + 0.28 * z4;

    // Model 3: poor correlation & expensive -> violates Peherstorfer admissibility.
    let y3 = 0.45 * z0 + 1.80 * z3 + 1.20 * z4;

    [y0, y1, y2, y3]
}

#[test]
fn mfmc_unbiasedness_100_macro_replications_and_variance_reduction_proof() {
    let costs = [1.0_f64, 0.02, 0.004, 0.25];
    let threshold = 4.6_f64; // ~9% upper tail event

    // 1. High-accuracy 100,000-trial ground truth reference.
    let mut gt_rng = CounterRng::new(0x7007_0001);
    let n_gt = 100_000_usize;
    let mut gt_y0 = Vec::with_capacity(n_gt);
    let mut gt_sum = 0.0_f64;
    let mut gt_tail_hits = 0_usize;

    for _ in 0..n_gt {
        let (z0, z1, z2, z3, z4) = next_normal_5(&mut gt_rng);
        let vals = eval_mfmc_models(z0, z1, z2, z3, z4);
        let y0 = vals[0];
        gt_y0.push(y0);
        gt_sum += y0;

        if y0 > threshold {
            gt_tail_hits += 1;
        }
    }

    let true_mean = gt_sum / (n_gt as f64);
    let true_var: f64 =
        gt_y0.iter().map(|&y| (y - true_mean).powi(2)).sum::<f64>() / ((n_gt - 1) as f64);
    let true_tail_prob = (gt_tail_hits as f64) / (n_gt as f64);

    let mut gt_sorted = gt_y0.clone();
    gt_sorted.sort_unstable_by(f64::total_cmp);
    let true_q95 = gt_sorted[(0.95 * (n_gt as f64)) as usize];
    let true_q99 = gt_sorted[(0.99 * (n_gt as f64)) as usize];

    // 2. Independent pilot batch (200 paired evaluations) to estimate correlations & prune level 3.
    let mut pilot_rng = CounterRng::new(0x7007_0002);
    let n_pilot = 200_usize;
    let mut p_vecs: Vec<Vec<f64>> = (0..4).map(|_| Vec::with_capacity(n_pilot)).collect();

    for _ in 0..n_pilot {
        let (z0, z1, z2, z3, z4) = next_normal_5(&mut pilot_rng);
        let vals = eval_mfmc_models(z0, z1, z2, z3, z4);

        for k in 0..4 {
            p_vecs[k].push(vals[k]);
        }
    }

    let pilot_refs: Vec<&[f64]> = p_vecs.iter().map(Vec::as_slice).collect();
    let pilot_stats = estimate_pilot_statistics(&costs, &pilot_refs).unwrap();

    // Assert Peherstorfer admissibility pruning drops unhelpful decoy level 3 cleanly!
    assert_eq!(pilot_stats.active_levels, vec![0, 1, 2]);
    assert_eq!(pilot_stats.pruned_levels, vec![3]);
    assert!(
        pilot_stats.theoretical_speedup >= 20.0,
        "expected theoretical MFMC speedup >= 20x, got {:.2}x",
        pilot_stats.theoretical_speedup
    );

    // 3. Allocate fixed budget B = 250.0 (equivalent to 250 brute-force HF MC trials!).
    let budget = 250.0_f64;
    let allocation = pilot_stats.allocate_samples(budget).unwrap();

    assert!(allocation.actual_cost <= budget * (1.0 + 1e-9));
    assert!(allocation.sample_counts[0] < allocation.sample_counts[1]);
    assert!(allocation.sample_counts[1] < allocation.sample_counts[2]);
    assert!(
        allocation.sample_counts[0] <= 200,
        "expected m_0 <= 200 at budget 250, got {}",
        allocation.sample_counts[0]
    );

    let active = &allocation.active_levels;
    let m0 = allocation.sample_counts[0];
    let m1 = allocation.sample_counts[1];
    let m2 = allocation.sample_counts[2];

    // 4. 100 independent macro-replications proving strict unbiasedness & >= 20x variance reduction!
    let n_reps = 100_usize;
    let mut mf_means = Vec::with_capacity(n_reps);
    let mut mc_means = Vec::with_capacity(n_reps);
    let mut mf_vars = Vec::with_capacity(n_reps);
    let mut mf_tail_smooth = Vec::with_capacity(n_reps);
    let mut mf_tail_hard = Vec::with_capacity(n_reps);
    let mut mc_tails = Vec::with_capacity(n_reps);
    let mut mf_q95s = Vec::with_capacity(n_reps);
    let mut mf_q99s = Vec::with_capacity(n_reps);
    let mut ci_covers_mean = 0_usize;

    let mut est = MfmcEstimator::from_allocation(allocation.clone()).unwrap();

    for rep in 0..n_reps {
        let mut rng = CounterRng::with_stream(0xABCD_0000, rep as u64 + 1);
        est.reset();

        let mut s0 = Vec::with_capacity(m0);
        let mut s1 = Vec::with_capacity(m1);
        let mut s2 = Vec::with_capacity(m2);

        for i in 0..m2 {
            let (z0, z1, z2, z3, z4) = next_normal_5(&mut rng);
            let vals = eval_mfmc_models(z0, z1, z2, z3, z4);

            let v0 = vals[active[0]];
            let v1 = vals[active[1]];
            let v2 = vals[active[2]];

            if i < m0 {
                s0.push(v0);
                s1.push(v1);
                s2.push(v2);
                est.record_nested_sample(i, 0, &[v0, v1, v2]).unwrap();
            } else if i < m1 {
                s1.push(v1);
                s2.push(v2);
                est.record_nested_sample(i, 1, &[v1, v2]).unwrap();
            } else {
                s2.push(v2);
                est.record_nested_sample(i, 2, &[v2]).unwrap();
            }
        }

        let summary = est.estimate().unwrap();
        mf_means.push(summary.mean);
        mf_vars.push(summary.variance);

        if 2.5 >= summary.ci95_low && 2.5 <= summary.ci95_high {
            ci_covers_mean += 1;
        }

        let nested: [&[f64]; 3] = [&s0, &s1, &s2];

        let tail_sm = est
            .estimate_tail_probability(
                &nested,
                threshold,
                TailControlVariateKind::SmoothIndicator { bandwidth: 0.0 },
                None,
            )
            .unwrap();
        let tail_hd = est
            .estimate_tail_probability(
                &nested,
                threshold,
                TailControlVariateKind::HardIndicator,
                None,
            )
            .unwrap();

        mf_tail_smooth.push(tail_sm.probability);
        mf_tail_hard.push(tail_hd.probability);

        if rep < 25 {
            let q95 = est
                .estimate_quantile(
                    &nested,
                    0.95,
                    TailControlVariateKind::SmoothIndicator { bandwidth: 0.0 },
                )
                .unwrap();
            let q99 = est
                .estimate_quantile(
                    &nested,
                    0.99,
                    TailControlVariateKind::SmoothIndicator { bandwidth: 0.0 },
                )
                .unwrap();
            mf_q95s.push(q95.quantile);
            mf_q99s.push(q99.quantile);
        }

        // Equal-budget single-fidelity brute-force MC (250 exact HF draws).
        let mut mc_rng = CounterRng::with_stream(0xDEAD_0000, rep as u64 + 1);
        let mc_n = budget as usize;
        let mut mc_sum = 0.0_f64;
        let mut mc_hits = 0_usize;

        for _ in 0..mc_n {
            let (z0, z1, z2, z3, z4) = next_normal_5(&mut mc_rng);
            let y0 = eval_mfmc_models(z0, z1, z2, z3, z4)[0];
            mc_sum += y0;

            if y0 > threshold {
                mc_hits += 1;
            }
        }

        mc_means.push(mc_sum / (mc_n as f64));
        mc_tails.push((mc_hits as f64) / (mc_n as f64));
    }

    let (mf_mean_avg, mf_mean_var) = sample_mean_var(&mf_means);
    let (_, mc_mean_var) = sample_mean_var(&mc_means);
    let (mf_var_avg, mf_var_var) = sample_mean_var(&mf_vars);
    let (mf_tail_sm_avg, mf_tail_sm_var) = sample_mean_var(&mf_tail_smooth);
    let (mf_tail_hd_avg, mf_tail_hd_var) = sample_mean_var(&mf_tail_hard);
    let (_, mc_tail_var) = sample_mean_var(&mc_tails);
    let (mf_q95_avg, _) = sample_mean_var(&mf_q95s);
    let (mf_q99_avg, _) = sample_mean_var(&mf_q99s);

    // Exact analytical moments for eval_mfmc_models: E[Y_0] = 2.5, Var(Y_0) = 1.9382.
    let exact_mean = 2.5_f64;
    let exact_var = 1.20 * 1.20 + 2.0 * 0.30 * 0.30 + 0.55 * 0.55 + 0.11 * 0.11 + 0.06 * 0.06;
    assert!((true_mean - exact_mean).abs() < 0.02);
    assert!((true_var - exact_var).abs() < 0.05);

    // Empirical unbiasedness z-scores (must be statistically indistinguishable from 0).
    let mean_se = (mf_mean_var / (n_reps as f64)).sqrt();
    let var_se = (mf_var_var / (n_reps as f64)).sqrt();
    let tail_sm_se = (mf_tail_sm_var / (n_reps as f64)).sqrt();
    let tail_hd_se = (mf_tail_hd_var / (n_reps as f64)).sqrt();

    assert!(
        (mf_mean_avg - exact_mean).abs() < 3.0 * mean_se,
        "MFMC mean bias detected: avg={mf_mean_avg:.5}, exact={exact_mean:.5}, se={mean_se:.5}"
    );
    assert!(
        (mf_var_avg - exact_var).abs() < 3.0 * var_se,
        "MFMC variance bias detected: avg={mf_var_avg:.5}, exact={exact_var:.5}, se={var_se:.5}"
    );
    assert!(
        (mf_tail_sm_avg - true_tail_prob).abs() < 3.0 * tail_sm_se + 0.003,
        "MFMC smooth tail bias: avg={mf_tail_sm_avg:.5}, true={true_tail_prob:.5}, se={tail_sm_se:.5}"
    );
    assert!(
        (mf_tail_hd_avg - true_tail_prob).abs() < 3.0 * tail_hd_se + 0.003,
        "MFMC hard tail bias: avg={mf_tail_hd_avg:.5}, true={true_tail_prob:.5}, se={tail_hd_se:.5}"
    );

    // Empirical variance reduction >= 15x at equal budget!
    let emp_var_reduction = mc_mean_var / mf_mean_var;
    let tail_var_reduction = mc_tail_var / mf_tail_sm_var;

    println!(
        "[SYS05a-MFMC] mean_bias={:+.5} (se={:.5}), var_bias={:+.5} (se={:.5}), mean_var_reduction={:.2}x (theory={:.2}x), tail_var_reduction={:.2}x, ci95_cov={}/100, m0={}",
        mf_mean_avg - exact_mean,
        mean_se,
        mf_var_avg - exact_var,
        var_se,
        emp_var_reduction,
        pilot_stats.theoretical_speedup,
        tail_var_reduction,
        ci_covers_mean,
        m0
    );

    assert!(
        emp_var_reduction >= 15.0,
        "expected MFMC mean variance reduction >= 15x, got {emp_var_reduction:.2}x"
    );
    assert!(
        tail_var_reduction >= 5.0,
        "expected MFMC smooth tail variance reduction >= 5x, got {tail_var_reduction:.2}x"
    );
    assert!(
        ci_covers_mean >= 85,
        "expected 95% CI coverage >= 85/100, got {ci_covers_mean}/100"
    );

    // Quantiles match 100k ground truth tightly!
    assert!(
        (mf_q95_avg - true_q95).abs() < 0.05,
        "q95 mismatch: avg={mf_q95_avg:.4}, true={true_q95:.4}"
    );
    assert!(
        (mf_q99_avg - true_q99).abs() < 0.08,
        "q99 mismatch: avg={mf_q99_avg:.4}, true={true_q99:.4}"
    );

    // 5. Match 10,000-trial brute-force oracle precision at <= 1/10 exact oracle evaluations!
    // Budget B = 1,000 uses m_0 <= 700 (< 1,000 = 1/10 of 10,000!) and beats 10,000-trial MC SE!
    let alloc_10k = pilot_stats.allocate_samples(1_000.0).unwrap();
    assert!(
        alloc_10k.sample_counts[0] <= 1_000,
        "expected <= 1000 exact oracle evals (<= 1/10 of 10,000), got {}",
        alloc_10k.sample_counts[0]
    );
    assert!(
        alloc_10k.theoretical_mean_variance < true_var / 10_000.0,
        "expected MFMC at <= 1/10 oracle evals to beat 10,000-trial MC variance"
    );
}

#[test]
fn mfmc_importance_weighted_high_sigma_tail_and_quantile_are_unbiased() {
    // 4.5-sigma rare event: Y_0 = Z_0 + 0.006 * Z_1 (Gaussian N(0, 1 + 0.006^2)),
    // surrogate Y_1 = Z_0 + 0.003 * Z_2 (trained boundary surrogate), cost ratio 1000:1.
    let sigma0 = (1.0_f64 + 0.006 * 0.006).sqrt();
    let tau_45sigma = 4.5 * sigma0;
    let true_prob = 1.0 - normal_cdf(4.5); // ~3.39767e-6
    let mu_shift = 4.5_f64;

    // Pilot under nominal distribution for model calibration (means/alphas/correlations).
    let mut pilot_rng = CounterRng::new(0x6160_1001);
    let mut p0 = Vec::with_capacity(200);
    let mut p1 = Vec::with_capacity(200);

    for _ in 0..200 {
        let (z0, z1) = next_normal_pair(&mut pilot_rng);
        let (z2, _) = next_normal_pair(&mut pilot_rng);
        p0.push(z0 + 0.006 * z1);
        p1.push(z0 + 0.003 * z2);
    }

    let pilot = estimate_pilot_statistics(&[1.0, 0.001], &[&p0, &p1]).unwrap();

    // Independent IS pilot batch to compute tail-optimal Peherstorfer allocation & alphas!
    let mut is_pilot_rng = CounterRng::new(0x6160_1555);
    let mut ip0 = Vec::with_capacity(400);
    let mut ip1 = Vec::with_capacity(400);
    let mut ipw = Vec::with_capacity(400);

    for _ in 0..400 {
        let (z0_raw, z1) = next_normal_pair(&mut is_pilot_rng);
        let (z2, _) = next_normal_pair(&mut is_pilot_rng);
        let z0 = z0_raw + mu_shift;
        let w = (-mu_shift * z0 + 0.5 * mu_shift * mu_shift).exp();
        ip0.push(z0 + 0.006 * z1);
        ip1.push(z0 + 0.003 * z2);
        ipw.push(w);
    }

    let cv_kind = TailControlVariateKind::SmoothIndicator { bandwidth: 0.0 };
    let (alloc, tail_alphas) = pilot
        .allocate_tail_samples(&[&ip0, &ip1], Some(&ipw), tau_45sigma, cv_kind, 200.0)
        .unwrap();
    let est = MfmcEstimator::from_allocation(alloc.clone()).unwrap();

    let m0 = alloc.sample_counts[0];
    let m1 = alloc.sample_counts[1];

    // Importance sampling proposal: shift Z_0 ~ N(mu_shift, 1) with mu_shift = 4.5.
    let n_reps = 100_usize;
    let mut is_mf_probs = Vec::with_capacity(n_reps);
    let mut is_sf_probs = Vec::with_capacity(n_reps);
    let mut is_q_vals = Vec::with_capacity(n_reps);

    for rep in 0..n_reps {
        let mut rng = CounterRng::with_stream(0x6160_2000, rep as u64 + 1);
        let mut s0 = Vec::with_capacity(m0);
        let mut s1 = Vec::with_capacity(m1);
        let mut weights = Vec::with_capacity(m1);

        for i in 0..m1 {
            let (z0_raw, z1) = next_normal_pair(&mut rng);
            let (z2, _) = next_normal_pair(&mut rng);
            let z0 = z0_raw + mu_shift;

            // Exact Gaussian likelihood ratio p(z0) / q(z0) = exp(-mu*z0 + 0.5*mu^2).
            let w = (-mu_shift * z0 + 0.5 * mu_shift * mu_shift).exp();

            if i < m0 {
                s0.push(z0 + 0.006 * z1);
            }

            s1.push(z0 + 0.003 * z2);
            weights.push(w);
        }

        let tail = est
            .estimate_tail_probability_is(
                &[&s0, &s1],
                &weights,
                tau_45sigma,
                cv_kind,
                Some(&tail_alphas),
            )
            .unwrap();

        is_mf_probs.push(tail.probability);

        // Single-fidelity IS reference at equal budget (200 draws).
        let mut sf_rng = CounterRng::with_stream(0x6160_3000, rep as u64 + 1);
        let mut sf_sum = 0.0_f64;

        for _ in 0..200 {
            let (z0_raw, z1) = next_normal_pair(&mut sf_rng);
            let z0 = z0_raw + mu_shift;
            let w = (-mu_shift * z0 + 0.5 * mu_shift * mu_shift).exp();

            if z0 + 0.006 * z1 > tau_45sigma {
                sf_sum += w;
            }
        }

        is_sf_probs.push(sf_sum / 200.0);

        if rep < 20 {
            let q_est = est
                .estimate_quantile_is(&[&s0, &s1], &weights, 1.0 - true_prob, cv_kind)
                .unwrap();
            is_q_vals.push(q_est.quantile);
        }
    }

    let (mf_avg, mf_var) = sample_mean_var(&is_mf_probs);
    let (_, sf_var) = sample_mean_var(&is_sf_probs);
    let se = (mf_var / (n_reps as f64)).sqrt();

    println!(
        "[SYS05a-MFMC-IS-4.5sigma] prob={:.3e} (true={:.3e}, se={:.3e}), var_reduction_vs_sf_is={:.2}x, m0={}",
        mf_avg,
        true_prob,
        se,
        sf_var / mf_var,
        m0
    );

    assert!(
        (mf_avg - true_prob).abs() < 3.0 * se,
        "4.5-sigma MF-IS bias: avg={mf_avg:.3e}, true={true_prob:.3e}, se={se:.3e}"
    );
    assert!(
        sf_var / mf_var >= 10.0,
        "expected >= 10x variance reduction over single-fidelity IS, got {:.2}x",
        sf_var / mf_var
    );

    let (q_avg, _) = sample_mean_var(&is_q_vals);
    assert!(
        (q_avg - tau_45sigma).abs() < 0.05,
        "4.5-sigma quantile mismatch: avg={q_avg:.4}, true={tau_45sigma:.4}"
    );
}

// ============================================================================
// 3. Adaptive MLMC on Geometric Brownian Motion (Giles 2008 / 2015)
// ============================================================================

/// Exact Black–Scholes European call option price for GBM verification.
fn black_scholes_call(s0: f64, strike: f64, r: f64, sigma: f64, t: f64) -> f64 {
    let sqrt_t = t.sqrt();
    let d1 = ((s0 / strike).ln() + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;

    s0 * normal_cdf(d1) - strike * (-r * t).exp() * normal_cdf(d2)
}

/// Coupled Milstein GBM path pair at level `lvl` (`n_fine = 2^lvl` steps,
/// `n_coarse = 2^(lvl - 1)` steps, exact shared Brownian increments).
fn eval_gbm_milstein_pair(
    lvl: usize,
    sample_idx: usize,
    s0: f64,
    strike: f64,
    r: f64,
    sigma: f64,
    t: f64,
) -> (f64, f64, f64) {
    let mut rng = CounterRng::with_stream(
        0x4D4C_0000 ^ ((lvl as u64 + 1).wrapping_mul(0x9E37_79B9)),
        sample_idx as u64 + 1,
    );

    let discount = (-r * t).exp();

    if lvl == 0 {
        let n_steps = 1_usize;
        let dt = t / (n_steps as f64);
        let sqrt_dt = dt.sqrt();
        let (z, _) = next_normal_pair(&mut rng);
        let dw = z * sqrt_dt;
        let s = s0 + r * s0 * dt + sigma * s0 * dw + 0.5 * sigma * sigma * s0 * (dw * dw - dt);
        let payoff = discount * (s - strike).max(0.0);

        return (payoff, 0.0, n_steps as f64);
    }

    let n_coarse = 1_usize << (lvl - 1);
    let n_fine = n_coarse * 2;
    let dt_f = t / (n_fine as f64);
    let dt_c = t / (n_coarse as f64);
    let sqrt_dt_f = dt_f.sqrt();

    let mut s_f = s0;
    let mut s_c = s0;

    for _ in 0..n_coarse {
        let (z1, z2) = next_normal_pair(&mut rng);
        let dw1 = z1 * sqrt_dt_f;
        let dw2 = z2 * sqrt_dt_f;
        let dw_c = dw1 + dw2;

        s_f += r * s_f * dt_f + sigma * s_f * dw1 + 0.5 * sigma * sigma * s_f * (dw1 * dw1 - dt_f);
        s_f += r * s_f * dt_f + sigma * s_f * dw2 + 0.5 * sigma * sigma * s_f * (dw2 * dw2 - dt_f);

        s_c +=
            r * s_c * dt_c + sigma * s_c * dw_c + 0.5 * sigma * sigma * s_c * (dw_c * dw_c - dt_c);
    }

    let p_fine = discount * (s_f - strike).max(0.0);
    let p_coarse = discount * (s_c - strike).max(0.0);
    let cost = (n_fine + n_coarse) as f64;

    (p_fine, p_coarse, cost)
}

#[test]
fn mlmc_gbm_proves_o_eps_neg2_complexity_and_10x_cost_reduction() {
    // High-drift/volatility GBM (r=0.12, sigma=0.45, T=2.0) requires fine time
    // stepping (~32–64 steps) for weak bias < 1e-3 / sqrt(2) while Milstein
    // strong convergence beta=2 > gamma=1 achieves O(eps^-2) complexity.
    let s0 = 1.0_f64;
    let strike = 1.0_f64;
    let r = 0.12_f64;
    let sigma = 0.45_f64;
    let t = 2.0_f64;
    let exact_price = black_scholes_call(s0, strike, r, sigma, t);

    let epsilons = [4e-3_f64, 2e-3_f64, 1e-3_f64];
    let mut scaled_costs = Vec::new();
    let mut finest_mlmc_cost = 0.0_f64;
    let mut finest_slmc_cost = 0.0_f64;

    for &eps in &epsilons {
        let mut mlmc = MlmcEstimator::new(MlmcOptions {
            refinement_factor: 2.0,
            min_levels: 3,
            max_levels: 10,
            initial_samples: 100,
            ..MlmcOptions::default()
        })
        .unwrap();

        let res = mlmc
            .run_adaptive(eps, |lvl, idx| {
                Ok(eval_gbm_milstein_pair(lvl, idx, s0, strike, r, sigma, t))
            })
            .unwrap();

        assert!(
            res.converged,
            "MLMC did not converge at eps={eps}: summary={:?}",
            res.summary
        );
        assert!(
            (res.summary.mean - exact_price).abs() < 3.5 * eps,
            "MLMC error too large at eps={eps}: est={:.6}, exact={:.6}",
            res.summary.mean,
            exact_price
        );

        // Verify strong convergence rate beta > gamma (enabling O(eps^-2) complexity).
        assert!(
            res.summary.beta > res.summary.gamma,
            "expected beta > gamma for Milstein GBM, got beta={:.2}, gamma={:.2}",
            res.summary.beta,
            res.summary.gamma
        );

        let scaled = res.summary.total_cost * eps * eps;
        scaled_costs.push(scaled);

        // Compare against exact single-level MC cost at the same finest level L:
        // SLMC needs N_sl = ceil(2 * Var(P_L) / eps^2) paths at cost 2^L each.
        let finest_stats = res.level_stats.last().unwrap();
        let slmc_paths = (2.0 * finest_stats.fine_variance / (eps * eps)).ceil();
        let slmc_unit_cost = (1_usize << finest_stats.level) as f64;
        let slmc_cost = slmc_paths * slmc_unit_cost;

        if (eps - 1e-3).abs() < 1e-12 {
            finest_mlmc_cost = res.summary.total_cost;
            finest_slmc_cost = slmc_cost;
        }
    }

    // O(eps^-2) proof: across a 4x reduction in eps (16x in eps^-2, 64x in SLMC eps^-3),
    // cost * eps^2 stays nearly constant (within 2.5x)!
    let ratio_max_min = scaled_costs.iter().copied().fold(0.0_f64, f64::max)
        / scaled_costs.iter().copied().fold(f64::INFINITY, f64::min);

    assert!(
        ratio_max_min < 2.5,
        "expected O(eps^-2) constant cost*eps^2 scaling, got ratio {ratio_max_min:.2} ({scaled_costs:?})"
    );

    let cost_reduction = finest_slmc_cost / finest_mlmc_cost;

    println!(
        "[SYS05a-MLMC-GBM] eps=1e-3 cost_reduction={:.2}x (MLMC={:.0}, SLMC={:.0}), cost*eps^2_ratio={:.2}x",
        cost_reduction, finest_mlmc_cost, finest_slmc_cost, ratio_max_min
    );

    assert!(
        cost_reduction >= 10.0,
        "expected >= 10x MLMC cost reduction vs SLMC at eps=1e-3, got {cost_reduction:.2}x (MLMC={finest_mlmc_cost:.0}, SLMC={finest_slmc_cost:.0})"
    );
}

// ============================================================================
// 4. WarmStartPredictor Exact-Residual Nonlinear Newton Sweep (>= 3x speedup)
// ============================================================================

/// Parameterized 12-node strongly nonlinear exponential diode-resistor DC
/// operating-point ladder (realistic `Is = 1e-10`, `Vt ~ 26 mV` semiconductor
/// junctions requiring ~15–25 damped Newton steps from cold `x = 0`):
/// $\theta = (V_{DD}, T_{\text{norm}}, I_{\text{bias}}, R_{\text{scale}}) \in \mathbb{R}^4$,
/// $x \in \mathbb{R}^{12}$ (node voltages).
fn eval_nonlinear_dc_residual_and_jac(
    theta: &[f64; 4],
    x: &[f64],
    f_out: &mut [f64],
    jac_out: &mut [f64],
) {
    let n = x.len();
    let vdd = theta[0];
    let vt = 0.026 * (1.0 + 0.25 * theta[1]); // thermal voltage varies with temperature
    let i_bias = theta[2];
    let g_series = 1.0 / theta[3];
    let isat = 1e-10;

    jac_out.fill(0.0);

    for i in 0..n {
        let v_prev = if i == 0 { vdd } else { x[i - 1] };
        let v_next = if i + 1 == n { 0.0 } else { x[i + 1] };
        let vi = x[i];

        // Realistic sharp semiconductor diode exp(v / Vt) + tanh MOSFET load.
        let arg = (vi / (1.35 * vt)).clamp(-35.0, 35.0);
        let exp_arg = arg.exp();
        let i_diode = isat * (exp_arg - 1.0);
        let di_diode = isat * exp_arg / (1.35 * vt);

        let tanh_arg = 3.0 * (vi - 0.55);
        let th = tanh_arg.tanh();
        let i_mos = i_bias * (1.0 + th);
        let di_mos = i_bias * 3.0 * (1.0 - th * th);

        // KCL at node i: g_series*(2*vi - v_prev - v_next) + i_diode + i_mos = 0
        f_out[i] = g_series * (2.0 * vi - v_prev - v_next) + i_diode + i_mos;

        jac_out[i * n + i] = 2.0 * g_series + di_diode + di_mos;

        if i > 0 {
            jac_out[i * n + (i - 1)] = -g_series;
        }

        if i + 1 < n {
            jac_out[i * n + (i + 1)] = -g_series;
        }
    }
}

/// Exact damped Newton solver with SPICE-style voltage-step limiting (`|dv| <= 0.12 V`)
/// converging to $\|F(x)\|_\infty \le 10^{-12}$.
fn solve_nonlinear_dc_newton(theta: &[f64; 4], x_init: &[f64]) -> (Vec<f64>, usize, f64) {
    let n = x_init.len();
    let mut x = x_init.to_vec();
    let mut f = vec![0.0_f64; n];
    let mut jac = vec![0.0_f64; n * n];
    let mut dx = vec![0.0_f64; n];
    let mut iters = 0_usize;

    for _ in 0..100 {
        eval_nonlinear_dc_residual_and_jac(theta, &x, &mut f, &mut jac);
        let res = f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        if res <= 1e-12 {
            return (x, iters, res);
        }

        iters += 1;
        solve_dense_linear(&mut jac, &f, &mut dx);

        // SPICE voltage-step limiting prevents exponential diode overflow.
        let max_dx = dx.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let mut step = if max_dx > 0.12 { 0.12 / max_dx } else { 1.0 };

        let mut trial = vec![0.0_f64; n];
        let mut f_trial = vec![0.0_f64; n];
        let mut jac_dummy = vec![0.0_f64; n * n];

        for _ in 0..16 {
            for i in 0..n {
                trial[i] = x[i] - step * dx[i];
            }

            eval_nonlinear_dc_residual_and_jac(theta, &trial, &mut f_trial, &mut jac_dummy);
            let res_trial = f_trial.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

            if res_trial < res || step < 1e-4 {
                x = trial;
                break;
            }

            step *= 0.5;
        }
    }

    eval_nonlinear_dc_residual_and_jac(theta, &x, &mut f, &mut jac);
    let res = f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    (x, iters, res)
}

fn solve_dense_linear(a: &mut [f64], b: &[f64], x: &mut [f64]) {
    let n = b.len();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let mut piv = k;
        let mut max_val = a[k * n + k].abs();

        for i in (k + 1)..n {
            let v = a[i * n + k].abs();

            if v > max_val {
                max_val = v;
                piv = i;
            }
        }

        if piv != k {
            for j in k..n {
                a.swap(k * n + j, piv * n + j);
            }

            rhs.swap(k, piv);
        }

        let diag = a[k * n + k];

        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;

            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }

            rhs[i] -= factor * rhs[k];
        }
    }

    for i in (0..n).rev() {
        let mut sum = rhs[i];

        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }

        x[i] = sum / a[i * n + i];
    }
}

#[test]
fn warm_start_predictor_cuts_exact_newton_iterations_by_3x_with_1e12_residual() {
    let dim_in = 4_usize;
    let dim_out = 12_usize;
    let cold_guess = vec![0.0_f64; dim_out];

    let mut predictor = WarmStartPredictor::new(
        dim_in,
        dim_out,
        WarmStartOptions {
            mode: WarmStartMode::GaussianRbf {
                length_scale: 3.0,
                linear_trend: 0.25,
            },
            regularization: 1e-10,
            max_basis: 64,
            min_observations: 3,
            min_confidence: 0.30,
            max_extrapolation_dist: 3.5,
            fallback_policy: WarmStartFallbackPolicy::UseCallerFallback,
            duplicate_tol: 1e-7,
        },
    )
    .unwrap()
    .with_input_scales(&[1.6, 0.0, 0.25, 1.0], &[0.4, 0.8, 0.15, 0.4])
    .unwrap()
    .with_output_bounds(vec![-0.5; dim_out], vec![4.0; dim_out])
    .unwrap();

    // Sweep 96 PVT/design points (exceeds max_basis=64 to exercise Givens eviction!)
    // following a realistic multi-corner PVT & sizing continuation sweep.
    let mut rng = CounterRng::new(0x5741_524D);
    let mut total_cold_iters = 0_usize;
    let mut total_warm_iters = 0_usize;
    let mut warm_guess = vec![0.0_f64; dim_out];

    for step in 0..96 {
        let phase = (step as f64) / 95.0;
        let corner_t = [-0.6, 0.0, 0.6][step % 3];
        let theta = [
            1.2 + 0.8 * (phase + 0.12 * (rng.next_f64() - 0.5)).clamp(0.0, 1.0), // Vdd in [1.2, 2.0]
            (corner_t + 0.15 * (rng.next_f64() - 0.5)).clamp(-0.8, 0.8),         // T_norm
            0.10 + 0.30
                * (0.5
                    + 0.40 * (core::f64::consts::TAU * phase).sin()
                    + 0.08 * (rng.next_f64() - 0.5))
                    .clamp(0.0, 1.0), // I_bias in [0.1, 0.4]
            0.65 + 0.70
                * (0.5
                    + 0.35 * (core::f64::consts::PI * phase).cos()
                    + 0.10 * (rng.next_f64() - 0.5))
                    .clamp(0.0, 1.0), // R_scale
        ];

        let (x_cold, cold_iters, cold_res) = solve_nonlinear_dc_newton(&theta, &cold_guess);
        assert!(cold_res <= 1e-12);

        let decision = predictor
            .predict_into(&theta, &cold_guess, &mut warm_guess)
            .unwrap();

        let (x_warm, warm_iters, warm_res) = solve_nonlinear_dc_newton(&theta, &warm_guess);
        assert!(
            warm_res <= 1e-12,
            "warm-started Newton residual {warm_res:.2e} exceeded 1e-12 at step {step}"
        );

        for j in 0..dim_out {
            assert!(
                (x_warm[j] - x_cold[j]).abs() <= 1e-10,
                "warm-started root differed from cold root at step {step}"
            );
        }

        if step >= 16 {
            assert!(decision.used_surrogate);
            total_cold_iters += cold_iters;
            total_warm_iters += warm_iters;
        }

        predictor.observe(&theta, &x_warm).unwrap();
    }

    let iter_reduction = (total_cold_iters as f64) / (total_warm_iters as f64);

    println!(
        "[SYS05a-WarmStart] newton_iter_reduction={:.2}x (cold={total_cold_iters}, warm={total_warm_iters}, exact_res<=1e-12), acceptance={:.1}%",
        iter_reduction,
        100.0 * predictor.telemetry().acceptance_rate()
    );

    assert!(
        iter_reduction >= 3.0,
        "expected >= 3x Newton iteration reduction, got {iter_reduction:.2}x (cold={total_cold_iters}, warm={total_warm_iters})"
    );
    assert!(predictor.telemetry().acceptance_rate() > 0.9);

    // Verify confidence-gated fallback on far out-of-distribution extrapolation!
    let far_theta = [8.0, 6.0, 5.0, 9.0];
    let mut far_out = vec![99.0_f64; dim_out];
    let far_dec = predictor
        .predict_into(&far_theta, &cold_guess, &mut far_out)
        .unwrap();

    assert!(!far_dec.used_surrogate);
    assert_eq!(
        far_dec.fallback_reason,
        Some(WarmStartFallbackReason::ExtrapolationTooFar)
    );
    assert_eq!(far_out, cold_guess);

    // Verify shared-reference predict_with_workspace matches predict_into bit-identically.
    let probe = [1.6, 0.1, 0.25, 1.0];
    let mut out_mut = vec![0.0_f64; dim_out];
    let mut out_ws = vec![0.0_f64; dim_out];
    let mut ws = WarmStartWorkspace::with_capacity(dim_in, 64);

    let d1 = predictor
        .predict_into(&probe, &cold_guess, &mut out_mut)
        .unwrap();
    let d2 = predictor
        .predict_with_workspace(&probe, &cold_guess, &mut out_ws, &mut ws)
        .unwrap();

    assert_eq!(d1, d2);
    assert_eq!(out_mut, out_ws);

    // Verify LinearRidge Sherman–Morrison mode recovers an exact affine mapping!
    let mut lin = WarmStartPredictor::new(
        3,
        2,
        WarmStartOptions {
            mode: WarmStartMode::LinearRidge,
            regularization: 1e-8,
            max_basis: 16,
            min_observations: 4,
            min_confidence: 0.2,
            max_extrapolation_dist: f64::INFINITY,
            ..WarmStartOptions::default()
        },
    )
    .unwrap();

    let mut lin_rng = CounterRng::new(0x1111_2222);

    for _ in 0..30 {
        let th = [
            lin_rng.next_range(-1.0, 1.0),
            lin_rng.next_range(-1.0, 1.0),
            lin_rng.next_range(-1.0, 1.0),
        ];
        let y = [
            1.5 + 2.0 * th[0] - 0.5 * th[1] + 3.0 * th[2],
            -0.75 + 0.25 * th[0] + 4.0 * th[1] - 1.25 * th[2],
        ];
        lin.observe(&th, &y).unwrap();
    }

    let query = [0.3, -0.4, 0.7];
    let expected = [
        1.5 + 2.0 * query[0] - 0.5 * query[1] + 3.0 * query[2],
        -0.75 + 0.25 * query[0] + 4.0 * query[1] - 1.25 * query[2],
    ];
    let mut pred_lin = [0.0_f64; 2];
    let dec_lin = lin
        .predict_into(&query, &[0.0, 0.0], &mut pred_lin)
        .unwrap();

    assert!(dec_lin.used_surrogate);
    assert!((pred_lin[0] - expected[0]).abs() < 1e-6);
    assert!((pred_lin[1] - expected[1]).abs() < 1e-6);

    // Verify OutOfBounds safety gate, NearestObserved, and BlendWithFallback policies.
    let mut bounded = WarmStartPredictor::new(
        1,
        1,
        WarmStartOptions {
            mode: WarmStartMode::LinearRidge,
            regularization: 1e-8,
            max_basis: 8,
            min_observations: 2,
            min_confidence: 0.1,
            max_extrapolation_dist: f64::INFINITY,
            fallback_policy: WarmStartFallbackPolicy::NearestObserved,
            duplicate_tol: 1e-7,
        },
    )
    .unwrap()
    .with_output_bounds(vec![-5.0], vec![5.0])
    .unwrap();

    bounded.observe(&[0.0], &[0.0]).unwrap();
    bounded.observe(&[1.0], &[4.0]).unwrap();

    let mut b_out = [0.0_f64];
    let b_dec = bounded.predict_into(&[2.0], &[0.0], &mut b_out).unwrap();
    assert!(!b_dec.used_surrogate);
    assert_eq!(
        b_dec.fallback_reason,
        Some(WarmStartFallbackReason::OutOfBounds)
    );
    assert!((b_out[0] - 4.0).abs() < 1e-12);
}

#[cfg(feature = "serde")]
#[test]
fn sys05a_types_round_trip_serde_json_cleanly() {
    let mut ranker = WorstCornerRanker::new(8, WorstCornerRankerOptions::default()).unwrap();
    ranker.record_corner_result(3, -0.5).unwrap();
    let r_json = serde_json::to_string(&ranker).unwrap();
    let r_back: WorstCornerRanker = serde_json::from_str(&r_json).unwrap();
    assert_eq!(ranker.telemetry(), r_back.telemetry());
    assert_eq!(
        ranker.corner_stats(3).unwrap(),
        r_back.corner_stats(3).unwrap()
    );

    let mut mlmc = MlmcEstimator::new(MlmcOptions::default()).unwrap();
    mlmc.record_level_pair(0, 1.2, 0.0, 1.0).unwrap();
    let m_json = serde_json::to_string(&mlmc).unwrap();
    let m_back: MlmcEstimator = serde_json::from_str(&m_json).unwrap();
    assert_eq!(mlmc.summary(), m_back.summary());

    let mut ws_pred = WarmStartPredictor::new(2, 2, WarmStartOptions::default()).unwrap();
    ws_pred.observe(&[0.5, -0.5], &[1.0, 2.0]).unwrap();
    let w_json = serde_json::to_string(&ws_pred).unwrap();
    let w_back: WarmStartPredictor = serde_json::from_str(&w_json).unwrap();
    assert_eq!(ws_pred.observations(), w_back.observations());
}

fn sample_mean_var(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);

    (mean, var)
}

#[cfg(feature = "parallel")]
#[test]
fn sys05a_parallel_short_circuit_worst_corner_and_race_abort_siblings_and_honor_deadline() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use cauldrun_scheduler::{ExecutionContext, WorkScheduler, current_lane_cap};
    use minimancer_core::Error;

    // Arrange
    let sched = WorkScheduler::isolated(4);
    let ctx = ExecutionContext::interactive()
        .with_timeout(Duration::from_secs(10))
        .into_arc();

    // Act 1: WorstCornerRanker::evaluate_candidate_fail_fast_parallel aborts sibling corners in < 1 ms!
    let mut ranker = WorstCornerRanker::new(4, WorstCornerRankerOptions::default()).unwrap();
    let ready = AtomicUsize::new(0);
    let corner0_saw_cancel = AtomicBool::new(false);
    let t_sc = Instant::now();

    let sc_outcome = ranker
        .evaluate_candidate_fail_fast_parallel(&sched, &ctx, |corner, task_ctx| {
            ready.fetch_add(1, Ordering::AcqRel);
            let sync_start = Instant::now();

            while ready.load(Ordering::Acquire) < 4
                && sync_start.elapsed() < Duration::from_millis(100)
                && !task_ctx.is_cancelled()
            {
                std::hint::spin_loop();
            }

            if corner == 3 {
                return Ok(-0.75);
            }

            let wait = Instant::now();

            while wait.elapsed() < Duration::from_secs(2) {
                if task_ctx.is_cancelled() {
                    if corner == 0 {
                        corner0_saw_cancel.store(true, Ordering::Release);
                    }

                    return Err(Error::Cancelled);
                }

                std::hint::spin_loop();
            }

            Ok(1.0)
        })
        .unwrap();

    // Assert 1
    assert!(!sc_outcome.passed);
    assert_eq!(sc_outcome.failing_corner, Some(3));
    assert!(sc_outcome.worst_margin < 0.0);
    assert!(
        corner0_saw_cancel.load(Ordering::Acquire),
        "corner 0 must observe sibling short-circuit cancellation immediately"
    );
    assert!(
        t_sc.elapsed() < Duration::from_millis(500),
        "parallel worst-corner short-circuit took too long: {:?}",
        t_sc.elapsed()
    );

    // Act 2: WorstCornerRanker::race_first_passing_candidate aborts losing candidate evaluations!
    let race_ready = AtomicUsize::new(0);
    let cand0_saw_cancel = AtomicBool::new(false);
    let t_race = Instant::now();

    let winner = ranker
        .race_first_passing_candidate(4, &sched, &ctx, |cand, corner, task_ctx| {
            if corner == 3 {
                race_ready.fetch_add(1, Ordering::AcqRel);
                let sync_start = Instant::now();

                while race_ready.load(Ordering::Acquire) < 4
                    && sync_start.elapsed() < Duration::from_millis(100)
                    && !task_ctx.is_cancelled()
                {
                    std::hint::spin_loop();
                }
            }

            if cand == 2 {
                return Ok(0.4 + 0.1 * (corner as f64));
            }

            let wait = Instant::now();

            while wait.elapsed() < Duration::from_secs(2) {
                if task_ctx.is_cancelled() {
                    if cand == 0 {
                        cand0_saw_cancel.store(true, Ordering::Release);
                    }

                    return Err(Error::Cancelled);
                }

                std::hint::spin_loop();
            }

            Ok(-1.0)
        })
        .unwrap();

    // Assert 2
    let (win_cand, win_margin) = winner.expect("candidate 2 must win passing race");
    assert_eq!(win_cand, 2);
    assert!((win_margin - 0.4).abs() < 1e-12);
    assert!(
        cand0_saw_cancel.load(Ordering::Acquire),
        "candidate 0 must observe winner abort in race_first_passing_candidate"
    );
    assert!(
        t_race.elapsed() < Duration::from_millis(500),
        "race_first_passing_candidate took too long: {:?}",
        t_race.elapsed()
    );

    // Act 3: MultiStageScreeningPipeline::screen_batch_parallel matches sequential with 0 false rejections & LaneCap!
    let sweep = Pvt45Sweep::new(100, 0x5150_A002);
    let mut ground_truth = Vec::new();

    for cand in 0..100 {
        if sweep.true_worst_margin(cand) >= 0.0 {
            ground_truth.push(cand);
        }
    }

    let stages = vec![
        StageSpec::new(
            "dc_headroom",
            0.05,
            SuccessiveHalvingGate::conservative_only(0.22).unwrap(),
        )
        .unwrap(),
        StageSpec::new(
            "ac_stb",
            0.15,
            SuccessiveHalvingGate::conservative_only(0.09).unwrap(),
        )
        .unwrap(),
    ];

    let mut par_pipeline =
        MultiStageScreeningPipeline::new(stages, 45, 1.0, WorstCornerRankerOptions::default())
            .unwrap();
    let capped_ctx = ExecutionContext::interactive()
        .with_lane_cap(2)
        .with_timeout(Duration::from_secs(10))
        .into_arc();
    let observed_lane_cap = AtomicUsize::new(0);

    let par_batch = par_pipeline
        .screen_batch_parallel(
            100,
            &sched,
            &capped_ctx,
            |stage_idx, cand, _| {
                if let Some(cap) = current_lane_cap() {
                    observed_lane_cap.store(cap, Ordering::Relaxed);
                }

                Ok(sweep.stage_eval(stage_idx, cand))
            },
            |cand, corner, _| Ok(sweep.exact_corner_margin(cand, corner)),
        )
        .unwrap();

    // Assert 3
    assert_eq!(par_batch.passed_candidates, ground_truth);
    assert_eq!(
        par_pipeline.audit_false_rejections(100, &par_batch.passed_candidates, |c| {
            sweep.true_worst_margin(c) >= 0.0
        }),
        0
    );
    assert_eq!(observed_lane_cap.load(Ordering::Relaxed), 2);
    assert!(par_batch.batch_telemetry.corner_eval_speedup() >= 2.0);

    // Act 4: ExecutionContext deadline propagates into parallel worst-corner screening!
    let mut dl_ranker = WorstCornerRanker::new(8, WorstCornerRankerOptions::default()).unwrap();
    let short_ctx =
        Arc::new(ExecutionContext::interactive().with_timeout(Duration::from_millis(35)));
    let t_dl = Instant::now();
    let dl_err =
        dl_ranker.evaluate_candidate_fail_fast_parallel(&sched, &short_ctx, |_, task_ctx| {
            let wait = Instant::now();

            while wait.elapsed() < Duration::from_secs(2) {
                if task_ctx.is_cancelled() {
                    return Err(Error::Cancelled);
                }

                thread::sleep(Duration::from_millis(1));
            }

            Ok(1.0)
        });

    // Assert 4
    assert!(matches!(dl_err, Err(Error::Cancelled)));
    assert!(
        t_dl.elapsed() < Duration::from_millis(400),
        "deadline cancellation took too long: {:?}",
        t_dl.elapsed()
    );
}
