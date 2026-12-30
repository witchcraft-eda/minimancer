//! Counting-allocator verification guaranteeing `alloc_count == 0` in all
//! warm-loop update and decision paths of SYS05a:
//! - `WorstCornerRanker` (`record_corner_result`, `ordered_corners_into`,
//!   `evaluate_candidate_fail_fast`)
//! - `SuccessiveHalvingGate` (`is_conservatively_infeasible`,
//!   `promote_top_fraction_into`, `promote_feasible_top_fraction_into`)
//! - `MfmcEstimator` (`record_nested_sample`, `record_level_sample`,
//!   `estimate`, `reset`)
//! - `MlmcEstimator` (`record_level_pair`, `estimate_rates`, `remaining_bias`,
//!   `needs_extra_level`, `optimal_samples_into`, `additional_samples_into`,
//!   `summary`, `add_level`)
//! - `WarmStartPredictor` (`observe`, `predict_into`, `predict_with_workspace`
//!   in both `Matern52Rbf` — including full-window Givens eviction — and
//!   `LinearRidge` Sherman–Morrison modes).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use minimancer_bayes::{
    MfmcEstimator, MlmcEstimator, MlmcOptions, SuccessiveHalvingGate, WarmStartMode,
    WarmStartOptions, WarmStartPredictor, WarmStartWorkspace, WorstCornerRanker,
    WorstCornerRankerOptions, estimate_pilot_statistics,
};
use minimancer_core::CounterRng;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` and increments a thread-local
// allocation counter only when tracking is active on the current test thread.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarding directly to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding directly to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarding directly to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_allocs<T>(label: &str, f: impl FnOnce() -> T) -> T {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));

    let out = f();

    TRACKING.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);

    assert_eq!(
        count, 0,
        "expected 0 warm-loop heap allocations in '{label}', observed {count}"
    );

    out
}

#[test]
fn sys05a_hot_update_and_decision_paths_perform_zero_heap_allocations() {
    // 1. WorstCornerRanker warm loop (45 corners)
    let mut ranker = WorstCornerRanker::new(45, WorstCornerRankerOptions::default()).unwrap();
    let mut order_out = [0_usize; 45];

    assert_zero_allocs(
        "WorstCornerRanker record + ordered_corners_into + fail_fast",
        || {
            for cand in 0..32 {
                let outcome = ranker
                    .evaluate_candidate_fail_fast(|corner| {
                        let margin = if corner == 17 && cand % 3 != 0 {
                            -0.25
                        } else {
                            0.4
                        };
                        Ok(margin)
                    })
                    .unwrap();

                assert!(outcome.evaluated_corners >= 1);
                ranker.ordered_corners_into(&mut order_out).unwrap();
            }

            ranker.record_corner_result(0, 0.1).unwrap();
        },
    );

    // 2. SuccessiveHalvingGate warm promotion loop
    let gate = SuccessiveHalvingGate::from_halving_factor(3.0, 2, 0.15, true).unwrap();
    let candidates: Vec<usize> = (0..64).collect();
    let scores: Vec<f64> = (0..64).map(|i| (i as f64) * 0.05 - 1.0).collect();
    let margins: Vec<f64> = (0..64).map(|i| (i as f64) * 0.02 - 0.5).collect();
    let mut promoted_out = vec![0_usize; 64];

    let (kept_simple, (kept_feas, rej_feas)) = assert_zero_allocs(
        "SuccessiveHalvingGate promote_top_fraction_into + conservative gate",
        || {
            let k1 = gate
                .promote_top_fraction_into(&candidates, &scores, &mut promoted_out)
                .unwrap();
            let k2 = gate
                .promote_feasible_top_fraction_into(
                    &candidates,
                    &scores,
                    &margins,
                    &mut promoted_out,
                )
                .unwrap();
            let _ = gate.is_conservatively_infeasible(-0.2).unwrap();

            (k1, k2)
        },
    );

    assert!(kept_simple > 0 && kept_feas > 0 && rej_feas > 0);

    // 3. MfmcEstimator warm streaming ingestion & estimate loop
    let mut rng = CounterRng::new(0x5050_0001);
    let mut p0 = Vec::with_capacity(64);
    let mut p1 = Vec::with_capacity(64);
    let mut p2 = Vec::with_capacity(64);

    for _ in 0..64 {
        let z = rng.next_normal();
        let e1 = rng.next_normal();
        let e2 = rng.next_normal();
        p0.push(2.0 + z + 0.05 * e1);
        p1.push(2.0 + z + 0.10 * e2);
        p2.push(2.0 + 0.9 * z + 0.25 * e2);
    }

    let pilot = estimate_pilot_statistics(&[1.0, 0.05, 0.002], &[&p0, &p1, &p2]).unwrap();
    let alloc = pilot.allocate_samples(100.0).unwrap();
    let m0 = alloc.sample_counts[0];
    let m1 = alloc.sample_counts[1];
    let m2 = alloc.sample_counts[2];
    let mut mfmc = MfmcEstimator::from_allocation(alloc).unwrap();

    let mfmc_est = assert_zero_allocs("MfmcEstimator streaming ingest + estimate + reset", || {
        mfmc.reset();

        for i in 0..m2 {
            let z = rng.next_normal();
            let y0 = 2.0 + z + 0.05 * rng.next_normal();
            let y1 = 2.0 + z + 0.10 * rng.next_normal();
            let y2 = 2.0 + 0.9 * z + 0.25 * rng.next_normal();

            if i < m0 {
                mfmc.record_nested_sample(i, 0, &[y0, y1, y2]).unwrap();
            } else if i < m1 {
                mfmc.record_nested_sample(i, 1, &[y1, y2]).unwrap();
            } else {
                mfmc.record_level_sample(2, i, y2).unwrap();
            }
        }

        mfmc.estimate().unwrap()
    });

    assert!(mfmc_est.mean.is_finite() && mfmc_est.variance.is_finite());

    // 4. MlmcEstimator warm pair recording, rate estimation, optimal allocation & level add
    let mut mlmc = MlmcEstimator::new(MlmcOptions {
        min_levels: 3,
        max_levels: 8,
        initial_samples: 10,
        ..MlmcOptions::default()
    })
    .unwrap();
    let mut opt_samples = [0_usize; 8];
    let mut extra_samples = [0_usize; 8];

    let mlmc_summary = assert_zero_allocs(
        "MlmcEstimator record_level_pair + rates + optimal_samples + add_level + summary",
        || {
            for lvl in 0..3 {
                let scale = 0.5_f64.powi(lvl as i32);
                let cost = 2.0_f64.powi(lvl as i32 + 1);

                for _ in 0..20 {
                    let z = rng.next_normal();
                    let fine = 1.0 + 0.05 * scale + scale * 0.2 * z;
                    let coarse = 1.0 + 0.10 * scale + scale * 0.2 * z * 0.5;
                    mlmc.record_level_pair(lvl, fine, coarse, cost).unwrap();
                }
            }

            let _ = mlmc.estimate_rates();
            let _ = mlmc.remaining_bias();
            let _ = mlmc.needs_extra_level(1e-3).unwrap();
            let active = mlmc.active_levels();
            mlmc.optimal_samples_into(1e-3, &mut opt_samples[..active])
                .unwrap();
            let _ = mlmc
                .additional_samples_into(1e-3, &mut extra_samples[..active])
                .unwrap();
            let new_lvl = mlmc.add_level().unwrap();
            mlmc.record_level_pair(new_lvl, 1.002, 1.001, 16.0).unwrap();

            mlmc.summary()
        },
    );

    assert!(mlmc_summary.mean.is_finite() && mlmc_summary.num_levels == 4);

    // 5. WarmStartPredictor zero-alloc hot loops (both Matern52Rbf with eviction & LinearRidge!)
    let mut rbf = WarmStartPredictor::new(
        4,
        8,
        WarmStartOptions {
            mode: WarmStartMode::Matern52Rbf {
                length_scale: 1.0,
                linear_trend: 0.1,
            },
            max_basis: 12,
            min_observations: 2,
            ..WarmStartOptions::default()
        },
    )
    .unwrap();
    let mut ws = WarmStartWorkspace::with_capacity(4, 12);
    let fallback = [0.0_f64; 8];
    let mut out = [0.0_f64; 8];

    assert_zero_allocs(
        "WarmStartPredictor Matern52Rbf observe (append + Givens eviction) + predict",
        || {
            for step in 0..20 {
                let s = (step as f64) * 0.15;
                let theta = [s, s * 0.5, -s * 0.3, 0.2 * s];
                let sol = [
                    s,
                    2.0 * s,
                    s * s * 0.1,
                    1.0 - s * 0.2,
                    0.5 + s,
                    -s,
                    0.3 * s,
                    0.7 * s,
                ];

                let _ = rbf.predict_into(&theta, &fallback, &mut out).unwrap();
                let _ = rbf
                    .predict_with_workspace(&theta, &fallback, &mut out, &mut ws)
                    .unwrap();
                rbf.observe(&theta, &sol).unwrap();
            }
        },
    );

    let mut lin = WarmStartPredictor::new(
        4,
        8,
        WarmStartOptions {
            mode: WarmStartMode::LinearRidge,
            max_basis: 12,
            min_observations: 2,
            ..WarmStartOptions::default()
        },
    )
    .unwrap();

    assert_zero_allocs(
        "WarmStartPredictor LinearRidge Sherman-Morrison observe + predict",
        || {
            for step in 0..20 {
                let s = (step as f64) * 0.15;
                let theta = [s, s * 0.5, -s * 0.3, 0.2 * s];
                let sol = [
                    s,
                    2.0 * s,
                    s * 0.1,
                    1.0 - s * 0.2,
                    0.5 + s,
                    -s,
                    0.3 * s,
                    0.7 * s,
                ];

                let _ = lin.predict_into(&theta, &fallback, &mut out).unwrap();
                let _ = lin
                    .predict_with_workspace(&theta, &fallback, &mut out, &mut ws)
                    .unwrap();
                lin.observe(&theta, &sol).unwrap();
            }
        },
    );
}
