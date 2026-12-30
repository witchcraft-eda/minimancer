//! Comprehensive `MN12` verification suite covering:
//! 1. Async pending-trial awareness (32 heterogeneous-latency workers: 0 duplicates & >= 2x wall-clock speedup vs sync batching).
//! 2. `qLogEI` / `qLogNoisyEI` exact Cholesky-VJP gradient parity AND non-vanishing gradients at 10-sigma below incumbent.
//! 3. General-$M$ ($M = 2, 3, 4$) constrained `qLogNEHVI` & `MultiObjectiveBayesianOptimizer`.
//! 4. High-D (50D–100D) `TuRBO-M` and `SAASBO` on embedded-subspace Hartmann6 / Branin (>= 5x better regret than baseline).
//! 5. Pathwise RFF + Matheron Thompson Sampling scaling cleanly to $q = 64$.
//! 6. `NystromGp` SLQ/Hutch++ MLE & analytic gradients, `VariationalGp` (VFE), `ActiveSubspaceGek` (50D), `HeteroscedasticGp`, and outlier-resistant `StudentTGp`.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::acquisition::{
    ObjectiveSense, expected_improvement, hypervolume_2d, hypervolume_3d,
};
use minimancer_bayes::{
    AcquisitionKind, AcquisitionOptOptions, ActiveSubspaceGek, ActiveSubspaceOptions,
    BayesianOptimizer, BoOptions, HeteroscedasticGp, HeteroscedasticGpOptions, IncrementalGp,
    MoboOptions, MultiObjectiveBayesianOptimizer, NdBoxDecomposition, NystromGp, NystromGpOptions,
    NystromSketchKind, NystromSlqOptions, NystromSolveMode, PathwiseGpSampler,
    PathwiseSampleOptions, QLogEiOptions, QLogNehviOptions, SaasBoOptimizer, SaasBoOptions,
    StudentTGp, StudentTGpOptions, SubspaceMethod, SurrogateModel, TurboMOptimizer, TurboMOptions,
    VariationalGp, VariationalGpOptions, eval_qlog_ei, eval_qlog_ei_with_grad, eval_qlog_nehvi,
    eval_qlog_noisy_ei, eval_qlog_noisy_ei_with_grad, maximize_acquisition,
};
use minimancer_core::{
    AskTellSolver, CounterRng, DesignSpace, EvalBudget, NoStop, TrialEvaluation,
    run_ask_tell_async, run_ask_tell_sync,
};

/// 2D Branin function on `[0, 1]^2` mapped to `x1 in [-5, 10], x2 in [0, 15]`,
/// global minimum `f* = 0.39788735772973816`.
fn branin_unit(x0: f64, x1: f64) -> f64 {
    let u = 15.0 * x0 - 5.0;
    let v = 15.0 * x1;
    let a = 1.0;
    let b = 5.1 / (4.0 * core::f64::consts::PI * core::f64::consts::PI);
    let c = 5.0 / core::f64::consts::PI;
    let r = 6.0;
    let s = 10.0;
    let t = 1.0 / (8.0 * core::f64::consts::PI);
    let term = v - b * u * u + c * u - r;
    a * term * term + s * (1.0 - t) * u.cos() + s
}

/// 6D Hartmann function on `[0, 1]^6`, global minimum `f* = -3.32237`.
fn hartmann6(x: &[f64]) -> f64 {
    const ALPHA: [f64; 4] = [1.0, 1.2, 3.0, 3.2];
    const A: [[f64; 6]; 4] = [
        [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
        [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
        [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
        [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
    ];
    const P: [[f64; 6]; 4] = [
        [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
        [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
        [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
        [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
    ];

    let mut outer = 0.0_f64;

    for i in 0..4 {
        let mut inner = 0.0_f64;

        for j in 0..6 {
            let d = x[j] - P[i][j];
            inner += A[i][j] * d * d;
        }

        outer += ALPHA[i] * (-inner).exp();
    }

    -outer
}

fn count_near_duplicates(points: &[Vec<f64>], tol_sq: f64) -> usize {
    let mut dups = 0_usize;

    for i in 0..points.len() {
        for j in 0..i {
            let d2: f64 = points[i]
                .iter()
                .zip(points[j].iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();

            if d2 < tol_sq {
                dups += 1;
                break;
            }
        }
    }

    dups
}

#[test]
fn async_bo_32_workers_zero_duplicates_and_straggler_speedup() {
    // Arrange: 32 heterogeneous-latency workers where 1 in every 8 trials is a heavy
    // straggler (45ms vs 1.5ms for fast workers). Synchronous batch=32 blocks all 31
    // fast workers behind the slowest straggler on every batch barrier!
    let space = DesignSpace::unit_cube(4).unwrap();
    let opts = BoOptions {
        num_initial_points: 8,
        refit_interval: 16,
        acq_options: AcquisitionOptOptions {
            num_screen_samples: 64,
            num_restarts: 1,
            lbfgs_max_iters: 10,
        },
        seed: 42,
        ..BoOptions::default()
    };

    let target_evals = 96;

    // First verify direct 32-concurrent pending `ask(1)` calls produce ZERO duplicates!
    let mut direct_bo = BayesianOptimizer::new(space.clone(), opts).unwrap();

    // Seed initial 8 observations so GP is active.
    let init = direct_bo.ask(8).unwrap();
    let init_evals: Vec<TrialEvaluation> = init
        .iter()
        .map(|c| {
            let v = branin_unit(c.unit_point[0], c.unit_point[1])
                + 0.2 * (c.unit_point[2] - 0.5).powi(2)
                + 0.2 * (c.unit_point[3] - 0.5).powi(2);
            TrialEvaluation::scalar(c.id, v)
        })
        .collect();
    direct_bo.tell(&init_evals).unwrap();

    // Issue 32 sequential `ask(1)` calls WITHOUT calling `tell` (32 simultaneous pending trials!).
    let mut concurrent_32 = Vec::with_capacity(32);

    for _ in 0..32 {
        let c = direct_bo.ask(1).unwrap();
        concurrent_32.push(c[0].unit_point.clone());
    }

    let dup_count_direct = count_near_duplicates(&concurrent_32, 1e-8);
    assert_eq!(
        dup_count_direct, 0,
        "expected 0 duplicate proposals across 32 in-flight pending BO ask(1) calls, got {dup_count_direct}"
    );

    // Same 16-concurrent pending `ask(1)` check on MultiObjectiveBayesianOptimizer!
    let mut direct_mobo = MultiObjectiveBayesianOptimizer::new(
        DesignSpace::unit_cube(3).unwrap(),
        MoboOptions {
            num_initial_points: 6,
            num_screen_samples: 128,
            num_restarts: 2,
            qnehvi_mc_samples: 32,
            ..MoboOptions::new(vec![2.0, 2.0])
        },
    )
    .unwrap();
    let m_init = direct_mobo.ask(6).unwrap();
    let m_evals: Vec<TrialEvaluation> = m_init
        .iter()
        .map(|c| {
            let x0 = c.unit_point[0];
            let x1 = c.unit_point[1];
            TrialEvaluation::multi_objective(
                c.id,
                vec![x0 * x0 + 0.1 * x1, (1.0 - x0).powi(2) + x1 * x1],
                Vec::new(),
            )
        })
        .collect();
    direct_mobo.tell(&m_evals).unwrap();

    let mut mobo_pending_pts = Vec::with_capacity(16);

    for _ in 0..16 {
        let c = direct_mobo.ask(1).unwrap();
        mobo_pending_pts.push(c[0].unit_point.clone());
    }

    assert_eq!(
        count_near_duplicates(&mobo_pending_pts, 1e-8),
        0,
        "expected 0 duplicate proposals across 16 in-flight pending MOBO ask(1) calls"
    );

    // Now benchmark 32-worker straggler-free `run_ask_tell_async` vs synchronous batching (batch=32)!
    let eval_with_heterogeneous_latency = |cand: &minimancer_core::Candidate| -> TrialEvaluation {
        // 1 out of every 32 evaluations is a 350ms straggler; fast workers take 1ms.
        let delay_ms = if cand.id % 32 == 31 { 350 } else { 1 };
        std::thread::sleep(Duration::from_millis(delay_ms));

        let v = branin_unit(cand.unit_point[0], cand.unit_point[1])
            + 0.1 * (cand.unit_point[2] - 0.5).powi(2)
            + 0.1 * (cand.unit_point[3] - 0.5).powi(2);
        TrialEvaluation::scalar(cand.id, v)
    };

    // Act 1: Async 32-worker execution
    let async_seen: Mutex<Vec<Vec<f64>>> = Mutex::new(Vec::new());
    let mut async_bo = BayesianOptimizer::new(space.clone(), opts).unwrap();
    let t_async = Instant::now();
    let async_best = run_ask_tell_async(
        &mut async_bo,
        32,
        EvalBudget::max_evaluations(target_evals),
        &NoStop,
        |cand| {
            async_seen.lock().unwrap().push(cand.unit_point.clone());
            eval_with_heterogeneous_latency(cand)
        },
    )
    .unwrap()
    .unwrap();
    let async_ms = t_async.elapsed().as_secs_f64() * 1e3;
    let async_pts = async_seen.into_inner().unwrap();
    let async_dups = count_near_duplicates(&async_pts, 1e-10);

    // Act 2: Synchronous barrier-batched 32-worker execution (each batch of 32 waits for slowest worker)
    let mut sync_bo = BayesianOptimizer::new(space, opts).unwrap();
    let t_sync = Instant::now();
    let mut sync_done = 0_usize;

    while sync_done < target_evals {
        let q = (target_evals - sync_done).min(32);
        let batch = sync_bo.ask(q).unwrap();

        let evals: Vec<TrialEvaluation> = std::thread::scope(|scope| {
            let handles: Vec<_> = batch
                .iter()
                .map(|c| scope.spawn(move || eval_with_heterogeneous_latency(c)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        sync_bo.tell(&evals).unwrap();
        sync_done += evals.len();
    }

    let sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
    let speedup = sync_ms / async_ms.max(1e-6);

    // Assert
    eprintln!(
        "[MN12 32-worker Async BO] async={async_ms:.1} ms (best={:.4}, dups={async_dups}) vs sync-batch32={sync_ms:.1} ms -> speedup={speedup:.2}x",
        async_best.scalar_value()
    );
    assert_eq!(async_dups, 0, "32-worker async BO must emit 0 duplicates");
    assert!(
        speedup >= 2.0,
        "expected >= 2x straggler-free wall-clock speedup, got {speedup:.2}x (async={async_ms:.1}ms vs sync={sync_ms:.1}ms)"
    );
    assert!(async_best.scalar_value() < 3.0);
}

#[test]
fn qlog_ei_and_qlog_noisy_ei_gradient_parity_and_ten_sigma_nonvanishing() {
    // Arrange
    let pts = [
        [0.1, 0.2],
        [0.4, 0.3],
        [0.7, 0.8],
        [0.2, 0.9],
        [0.85, 0.15],
        [0.5, 0.5],
    ];
    let pt_refs: Vec<&[f64]> = pts.iter().map(|p| p.as_slice()).collect();
    let vals: Vec<f64> = pts
        .iter()
        .map(|p| (p[0] - 0.3).powi(2) + (p[1] - 0.4).powi(2))
        .collect();
    let gp = IncrementalGp::fit(
        &pt_refs,
        &vals,
        GpKernel::Matern52 {
            length_scale: 0.45,
            variance: 1.0,
        },
        1e-3,
        16,
    )
    .unwrap();

    let opts = QLogEiOptions {
        mc_samples: 64,
        tau_relu: 1e-2,
        tau_max: 2e-2,
        max_noisy_baselines: 4,
        jitter: 1e-7,
        seed: 123,
    };

    // 1. Exact Cholesky-VJP analytical gradient vs central FD for qLogEI (q=2 + 1 pending).
    let mut xs_flat = [0.35, 0.55, 0.65, 0.25];
    let pend = [0.22_f64, 0.48];
    let mut grad = vec![0.0_f64; 4];

    let val0 = eval_qlog_ei_with_grad(
        &gp,
        &[&xs_flat[0..2], &xs_flat[2..4]],
        &[&pend[..]],
        0.05,
        opts,
        &mut grad,
    )
    .unwrap();
    assert!(val0.is_finite());

    let eps = 1e-6;

    for idx in 0..4 {
        let orig = xs_flat[idx];
        xs_flat[idx] = orig + eps;
        let fp = eval_qlog_ei(
            &gp,
            &[&xs_flat[0..2], &xs_flat[2..4]],
            &[&pend[..]],
            0.05,
            opts,
        )
        .unwrap();
        xs_flat[idx] = orig - eps;
        let fm = eval_qlog_ei(
            &gp,
            &[&xs_flat[0..2], &xs_flat[2..4]],
            &[&pend[..]],
            0.05,
            opts,
        )
        .unwrap();
        xs_flat[idx] = orig;

        let fd = (fp - fm) / (2.0 * eps);
        let rel = (grad[idx] - fd).abs() / grad[idx].abs().max(fd.abs()).max(1e-6);
        assert!(
            rel < 1e-4,
            "qLogEI grad[{idx}] mismatch: analytic={} vs fd={} (rel={rel})",
            grad[idx],
            fd
        );
    }

    // 2. Exact Cholesky-VJP analytical gradient vs central FD for qLogNoisyEI (q=2 + 1 pending).
    let mut ngrad = vec![0.0_f64; 4];
    let nval0 = eval_qlog_noisy_ei_with_grad(
        &gp,
        &[&xs_flat[0..2], &xs_flat[2..4]],
        &[&pend[..]],
        opts,
        &mut ngrad,
    )
    .unwrap();
    assert!(nval0.is_finite());

    for idx in 0..4 {
        let orig = xs_flat[idx];
        xs_flat[idx] = orig + eps;
        let fp =
            eval_qlog_noisy_ei(&gp, &[&xs_flat[0..2], &xs_flat[2..4]], &[&pend[..]], opts).unwrap();
        xs_flat[idx] = orig - eps;
        let fm =
            eval_qlog_noisy_ei(&gp, &[&xs_flat[0..2], &xs_flat[2..4]], &[&pend[..]], opts).unwrap();
        xs_flat[idx] = orig;

        let fd = (fp - fm) / (2.0 * eps);
        let rel = (ngrad[idx] - fd).abs() / ngrad[idx].abs().max(fd.abs()).max(1e-6);
        assert!(
            rel < 1e-4,
            "qLogNoisyEI grad[{idx}] mismatch: analytic={} vs fd={} (rel={rel})",
            ngrad[idx],
            fd
        );
    }

    // 3. Extreme 10-sigma-below-incumbent regime where linear EI vanishes to 0.0!
    // Create a query point where posterior mean is ~10-40 sigma worse than incumbent best_f = -100.0!
    let q_far = [0.42_f64, 0.32];
    let pred_far = gp.predict_with_gradient(&q_far).unwrap();
    let extreme_best_f = pred_far.mean - 40.0 * pred_far.std_dev.max(0.05);

    let linear_ei = expected_improvement(
        pred_far.mean,
        pred_far.std_dev.max(1e-6),
        extreme_best_f,
        0.0,
        ObjectiveSense::Minimize,
    )
    .unwrap();
    assert!(
        linear_ei.value < 1e-200 && linear_ei.d_mean.abs() < 1e-200,
        "sanity check: linear EI should vanish at 40-sigma below incumbent, got val={} d_mean={}",
        linear_ei.value,
        linear_ei.d_mean
    );

    let mut qlog_grad = [0.0_f64; 2];
    let qlog_val = eval_qlog_ei_with_grad(
        &gp,
        &[&q_far[..]],
        &[],
        extreme_best_f,
        opts,
        &mut qlog_grad,
    )
    .unwrap();
    let g_norm = (qlog_grad[0] * qlog_grad[0] + qlog_grad[1] * qlog_grad[1]).sqrt();

    assert!(
        qlog_val.is_finite() && qlog_val < 0.0,
        "qLogEI must remain finite at 40-sigma below incumbent, got {qlog_val}"
    );
    assert!(
        g_norm > 1e-2 && qlog_grad.iter().all(|g| g.is_finite()),
        "qLogEI must retain non-vanishing informative gradient at 40-sigma below incumbent, got {qlog_grad:?}"
    );

    // Verify the 40-sigma qLogEI gradient matches exact central FD AND is a strict ascent direction!
    let mut q_probe = q_far;

    for j in 0..2 {
        let orig = q_probe[j];
        q_probe[j] = orig + eps;
        let fp = eval_qlog_ei(&gp, &[&q_probe[..]], &[], extreme_best_f, opts).unwrap();
        q_probe[j] = orig - eps;
        let fm = eval_qlog_ei(&gp, &[&q_probe[..]], &[], extreme_best_f, opts).unwrap();
        q_probe[j] = orig;

        let fd = (fp - fm) / (2.0 * eps);
        let rel = (qlog_grad[j] - fd).abs() / qlog_grad[j].abs().max(fd.abs()).max(1e-6);
        assert!(
            rel < 1e-4,
            "40-sigma qLogEI grad[{j}] FD mismatch: analytic={} vs fd={fd}",
            qlog_grad[j]
        );
    }

    let step = 1e-3 / g_norm;
    let q_stepped = [
        (q_far[0] + step * qlog_grad[0]).clamp(0.0, 1.0),
        (q_far[1] + step * qlog_grad[1]).clamp(0.0, 1.0),
    ];
    let qlog_stepped = eval_qlog_ei(&gp, &[&q_stepped[..]], &[], extreme_best_f, opts).unwrap();
    assert!(
        qlog_stepped > qlog_val,
        "stepping along 40-sigma qLogEI gradient must strictly increase qLogEI: {qlog_val} -> {qlog_stepped}"
    );
}

#[test]
fn qlog_nehvi_and_mobo_work_on_2d_3d_and_4d_constrained_problems() {
    // 1. Verify exact NdBoxDecomposition dominated hypervolume matches 2D & 3D broomstick to < 1e-12!
    let f2 = vec![vec![0.2, 0.8], vec![0.45, 0.5], vec![0.8, 0.25]];
    let r2 = [1.2, 1.2];
    let hv2_nd = NdBoxDecomposition::dominated_hypervolume(&f2, &r2).unwrap();
    let f2_arr: Vec<[f64; 2]> = f2.iter().map(|p| [p[0], p[1]]).collect();
    let hv2_ref = hypervolume_2d(&f2_arr, r2, [ObjectiveSense::Minimize; 2]).unwrap();
    assert!(
        (hv2_nd - hv2_ref).abs() < 1e-12,
        "2D HV: {hv2_nd} vs {hv2_ref}"
    );

    let f3 = vec![
        vec![0.2, 0.8, 0.6],
        vec![0.5, 0.4, 0.5],
        vec![0.7, 0.3, 0.2],
        vec![0.3, 0.6, 0.3],
    ];
    let r3 = [1.2, 1.2, 1.2];
    let hv3_nd = NdBoxDecomposition::dominated_hypervolume(&f3, &r3).unwrap();
    let f3_arr: Vec<[f64; 3]> = f3.iter().map(|p| [p[0], p[1], p[2]]).collect();
    let hv3_ref = hypervolume_3d(&f3_arr, r3, [ObjectiveSense::Minimize; 3]).unwrap();
    assert!(
        (hv3_nd - hv3_ref).abs() < 1e-12,
        "3D HV: {hv3_nd} vs {hv3_ref}"
    );

    // 4D exact hypervolume for 2 points: [0.2,0.5,0.5,0.5] and [0.5,0.2,0.5,0.5] with ref [1,1,1,1]:
    // vol1 = 0.8*0.5^3 = 0.1, vol2 = 0.1, intersection = 0.5^4 = 0.0625 -> union = 0.1375!
    let f4 = vec![vec![0.2, 0.5, 0.5, 0.5], vec![0.5, 0.2, 0.5, 0.5]];
    let hv4 = NdBoxDecomposition::dominated_hypervolume(&f4, &[1.0, 1.0, 1.0, 1.0]).unwrap();
    assert!((hv4 - 0.1375).abs() < 1e-12, "4D exact HV: {hv4} vs 0.1375");

    // 2. Run constrained MultiObjectiveBayesianOptimizer on M = 2, 3, and 4 objectives!
    for m in [2_usize, 3, 4] {
        let space = DesignSpace::unit_cube(3).unwrap();
        let ref_pt = vec![2.5; m];
        let mut mobo = MultiObjectiveBayesianOptimizer::new(
            space,
            MoboOptions {
                num_initial_points: 8,
                num_screen_samples: 128,
                num_restarts: 2,
                qnehvi_mc_samples: 32,
                refit_interval: 4,
                seed: 100 + (m as u64),
                ..MoboOptions::new(ref_pt)
            },
        )
        .unwrap()
        .with_constraints(1)
        .with_qlog_nehvi(QLogNehviOptions {
            mc_samples: 32,
            ..QLogNehviOptions::default()
        });

        let _ = run_ask_tell_sync(
            &mut mobo,
            2,
            EvalBudget::max_evaluations(24),
            &NoStop,
            |cand| {
                let x = &cand.unit_point;
                let mut objs = Vec::with_capacity(m);

                for k in 0..m {
                    let target = (k as f64) / ((m - 1) as f64);
                    let f_k =
                        (x[0] - target).powi(2) + 0.5 * (x[1] - 0.5).powi(2) + 0.3 * x[2] * x[2];
                    objs.push(f_k);
                }

                // Inequality constraint g(x) = x[0] + x[1] - 1.35 <= 0 (feasible over most of [0,1]^3)
                let g = x[0] + x[1] - 1.35;
                TrialEvaluation::multi_objective(cand.id, objs, vec![g])
            },
        )
        .unwrap();

        let hv = mobo.hypervolume().unwrap();
        let front = mobo.pareto_objectives();
        eprintln!(
            "[MN12 Constrained M={m} qLogNEHVI MOBO] front_size={} HV={hv:.4}",
            front.len()
        );
        assert!(
            !front.is_empty(),
            "M={m} constrained MOBO should find feasible Pareto points"
        );
        assert!(hv > 0.0, "M={m} constrained MOBO HV must be > 0, got {hv}");
    }

    // 3. Direct check that eval_qlog_nehvi prefers feasible improving points over infeasible ones!
    let pts = [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9], [0.2, 0.8]];
    let pt_refs: Vec<&[f64]> = pts.iter().map(|p| p.as_slice()).collect();
    let k = GpKernel::Matern52 {
        length_scale: 0.4,
        variance: 1.0,
    };
    let obj_gps = vec![
        IncrementalGp::fit(&pt_refs, &[0.2, 0.5, 0.9, 0.3], k.clone(), 1e-4, 8).unwrap(),
        IncrementalGp::fit(&pt_refs, &[0.9, 0.5, 0.2, 0.8], k.clone(), 1e-4, 8).unwrap(),
        IncrementalGp::fit(&pt_refs, &[0.4, 0.3, 0.6, 0.7], k.clone(), 1e-4, 8).unwrap(),
        IncrementalGp::fit(&pt_refs, &[0.6, 0.2, 0.4, 0.5], k.clone(), 1e-4, 8).unwrap(),
    ];
    let con_gp = IncrementalGp::fit(&pt_refs, &[-1.0, -0.5, 2.0, -0.8], k, 1e-4, 8).unwrap();
    let boxes =
        NdBoxDecomposition::build(&[vec![0.8, 0.8, 0.8, 0.8]], &[1.5, 1.5, 1.5, 1.5]).unwrap();

    let score_feas = eval_qlog_nehvi(
        &obj_gps,
        std::slice::from_ref(&con_gp),
        &boxes,
        &[&[0.45, 0.45][..]],
        &[],
        QLogNehviOptions::default(),
    )
    .unwrap();
    let score_infeas = eval_qlog_nehvi(
        &obj_gps,
        std::slice::from_ref(&con_gp),
        &boxes,
        &[&[0.9, 0.9][..]],
        &[],
        QLogNehviOptions::default(),
    )
    .unwrap();
    assert!(
        score_feas.is_finite() && score_infeas.is_finite() && score_feas > score_infeas,
        "4D constrained qLogNEHVI must strictly prefer feasible point: {score_feas} vs {score_infeas}"
    );
}

#[test]
fn turbo_m_and_saasbo_beat_baselines_by_over_5x_on_50d_and_100d_subspace_benchmarks() {
    // 1. 100D Embedded Branin (active coordinates: dims 7 and 42; 98 dummy dims!)
    let dim_100 = 100;
    let space_100 = DesignSpace::unit_cube(dim_100).unwrap();
    let f_star_branin = 0.397_887_357_729_738_16;
    let eval_branin_100d = |u: &[f64]| -> f64 { branin_unit(u[7], u[42]) };

    // Baseline: Random / QMC search with 140 evaluations
    let mut rng = CounterRng::new(42);
    let mut rand_best_100 = f64::INFINITY;

    for _ in 0..140 {
        let mut u = vec![0.0_f64; dim_100];

        for slot in &mut u {
            *slot = rng.next_f64();
        }

        rand_best_100 = rand_best_100.min(eval_branin_100d(&u));
    }

    let rand_regret_100 = (rand_best_100 - f_star_branin).max(1e-12);

    // Baseline 2: Standard Isotropic GP BO with 80 evaluations
    let mut iso_bo = BayesianOptimizer::new(
        space_100.clone(),
        BoOptions {
            num_initial_points: 16,
            use_ard: false,
            refit_interval: 8,
            acq_options: AcquisitionOptOptions {
                num_screen_samples: 128,
                num_restarts: 2,
                lbfgs_max_iters: 15,
            },
            seed: 42,
            ..BoOptions::default()
        },
    )
    .unwrap();
    let iso_best_100 = run_ask_tell_sync(
        &mut iso_bo,
        4,
        EvalBudget::max_evaluations(80),
        &NoStop,
        |c| TrialEvaluation::scalar(c.id, eval_branin_100d(&c.unit_point)),
    )
    .unwrap()
    .unwrap()
    .scalar_value();
    let iso_regret_100 = (iso_best_100 - f_star_branin).max(1e-12);

    // TuRBO-M (M = 3 trust regions) on 100D Embedded Branin (140 evals)
    let mut turbo_m = TurboMOptimizer::new(
        space_100.clone(),
        TurboMOptions {
            num_trust_regions: 3,
            num_init_per_tr: 8,
            num_candidates: 512,
            num_rff_features: 128,
            refit_interval: 4,
            mle_max_iters: 20,
            seed: 42,
            ..TurboMOptions::default()
        },
    )
    .unwrap();
    let t_tm = Instant::now();
    let tm_best = run_ask_tell_sync(
        &mut turbo_m,
        4,
        EvalBudget::max_evaluations(140),
        &NoStop,
        |c| TrialEvaluation::scalar(c.id, eval_branin_100d(&c.unit_point)),
    )
    .unwrap()
    .unwrap()
    .scalar_value();
    let tm_ms = t_tm.elapsed().as_secs_f64() * 1e3;
    let tm_regret = (tm_best - f_star_branin).max(1e-12);

    eprintln!(
        "[MN12 100D Embedded Branin] random_regret={rand_regret_100:.4} iso_gp_regret={iso_regret_100:.4} TuRBO-M_regret={tm_regret:.4} (ratio_vs_rand={:.1}x, lengths={:?}, restarts={}, time={tm_ms:.0}ms)",
        rand_regret_100 / tm_regret,
        turbo_m.trust_region_lengths(),
        turbo_m.total_restarts()
    );

    assert!(
        tm_regret * 5.0 < rand_regret_100,
        "TuRBO-M should achieve >= 5x lower regret than 100D random baseline: tm={tm_regret}, rand={rand_regret_100}"
    );

    // 2. SAASBO on 50D Embedded Branin (active dims: 3 and 27; 48 dummy dims!)
    let dim_50 = 50;
    let space_50 = DesignSpace::unit_cube(dim_50).unwrap();
    let eval_branin_50d = |u: &[f64]| -> f64 { branin_unit(u[3], u[27]) };

    let mut rng50 = CounterRng::new(77);
    let mut rand_best_50 = f64::INFINITY;

    for _ in 0..48 {
        let mut u = vec![0.0_f64; dim_50];

        for slot in &mut u {
            *slot = rng50.next_f64();
        }

        rand_best_50 = rand_best_50.min(eval_branin_50d(&u));
    }

    let rand_regret_50 = (rand_best_50 - f_star_branin).max(1e-12);

    let mut saasbo = SaasBoOptimizer::new(
        space_50,
        SaasBoOptions {
            num_initial_points: 14,
            alpha_global: 0.1,
            num_warmup: 32,
            num_samples: 32,
            num_posterior_models: 6,
            max_tree_depth: 4,
            map_warm_start_iters: 25,
            refit_interval: 4,
            num_screen_samples: 384,
            num_restarts: 3,
            seed: 77,
        },
    )
    .unwrap();

    let t_saas = Instant::now();
    let saas_best = run_ask_tell_sync(
        &mut saasbo,
        2,
        EvalBudget::max_evaluations(48),
        &NoStop,
        |c| TrialEvaluation::scalar(c.id, eval_branin_50d(&c.unit_point)),
    )
    .unwrap()
    .unwrap()
    .scalar_value();
    let saas_ms = t_saas.elapsed().as_secs_f64() * 1e3;
    let saas_regret = (saas_best - f_star_branin).max(1e-12);

    let rhos = saasbo.median_inv_length_scales_sq();
    let mut sorted_dummy: Vec<f64> = rhos
        .iter()
        .enumerate()
        .filter(|&(j, _)| j != 3 && j != 27)
        .map(|(_, &r)| r)
        .collect();
    sorted_dummy.sort_by(f64::total_cmp);
    let median_dummy = sorted_dummy[sorted_dummy.len() / 2];

    eprintln!(
        "[MN12 50D Embedded Branin SAASBO] random_regret={rand_regret_50:.4} SAASBO_regret={saas_regret:.4} (ratio={:.1}x, rho_active=({:.2},{:.2}) vs median_dummy={:.4}, time={saas_ms:.0}ms)",
        rand_regret_50 / saas_regret,
        rhos[3],
        rhos[27],
        median_dummy
    );

    assert!(
        saas_regret * 5.0 < rand_regret_50,
        "SAASBO should achieve >= 5x better regret than 50D random baseline: saas={saas_regret}, rand={rand_regret_50}"
    );
    assert!(
        rhos[3] > median_dummy && rhos[27] > median_dummy,
        "SAASBO should identify active dims 3 & 27 above dummy median: ({}, {}) vs {median_dummy}",
        rhos[3],
        rhos[27]
    );

    // 3. TuRBO-M on 50D Embedded Hartmann6 (active dims 0..6, 44 dummy dims!)
    let space_h50 = DesignSpace::unit_cube(50).unwrap();
    let mut rng_h = CounterRng::new(9);
    let mut rand_h_best = f64::INFINITY;

    for _ in 0..120 {
        let mut u = vec![0.0_f64; 50];

        for slot in &mut u {
            *slot = rng_h.next_f64();
        }

        rand_h_best = rand_h_best.min(hartmann6(&u[..6]));
    }

    let mut tm_h = TurboMOptimizer::new(
        space_h50,
        TurboMOptions {
            num_trust_regions: 3,
            num_init_per_tr: 8,
            num_candidates: 512,
            num_rff_features: 128,
            refit_interval: 4,
            mle_max_iters: 20,
            seed: 9,
            ..TurboMOptions::default()
        },
    )
    .unwrap();
    let tm_h_best = run_ask_tell_sync(
        &mut tm_h,
        4,
        EvalBudget::max_evaluations(120),
        &NoStop,
        |c| TrialEvaluation::scalar(c.id, hartmann6(&c.unit_point[..6])),
    )
    .unwrap()
    .unwrap()
    .scalar_value();

    eprintln!(
        "[MN12 50D Embedded Hartmann6] random_best={rand_h_best:.4} TuRBO-M_best={tm_h_best:.4} (f*=-3.3224)"
    );
    assert!(
        tm_h_best < rand_h_best - 0.8 && tm_h_best < -2.2,
        "TuRBO-M should strongly optimize 50D Hartmann6: tm={tm_h_best}, rand={rand_h_best}"
    );
}

#[test]
fn pathwise_rff_matheron_ts_scales_to_q64_with_exact_gradients() {
    // Arrange
    let d = 6;
    let mut rng = CounterRng::new(55);
    let mut pts = Vec::with_capacity(40);
    let mut vals = Vec::with_capacity(40);

    for _ in 0..40 {
        let p: Vec<f64> = (0..d).map(|_| rng.next_f64()).collect();
        let v = hartmann6(&p);
        pts.push(p);
        vals.push(v);
    }

    let pt_refs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();

    for kernel in [
        GpKernel::SquaredExponential {
            length_scale: 0.5,
            variance: 1.0,
        },
        GpKernel::Matern32 {
            length_scale: 0.5,
            variance: 1.0,
        },
        GpKernel::Matern52 {
            length_scale: 0.5,
            variance: 1.0,
        },
    ] {
        let gp = IncrementalGp::fit(&pt_refs, &vals, kernel, 1e-4, 48).unwrap();
        let sampler = PathwiseGpSampler::new(
            &gp,
            PathwiseSampleOptions {
                num_features: 256,
                seed: 42,
            },
        )
        .unwrap();

        // Check exact analytical gradient of a posterior sample vs central FD!
        let samples = sampler.draw_samples(1, 7).unwrap();
        let sample = &samples[0];
        let mut x = vec![0.3, 0.5, 0.2, 0.7, 0.4, 0.6];
        let mut grad = vec![0.0_f64; d];
        let f0 = sample.eval_with_grad(&x, &mut grad).unwrap();
        assert!(f0.is_finite());

        let eps = 1e-6;

        for j in 0..d {
            let orig = x[j];
            x[j] = orig + eps;
            let fp = sample.eval(&x).unwrap();
            x[j] = orig - eps;
            let fm = sample.eval(&x).unwrap();
            x[j] = orig;

            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (grad[j] - fd).abs() < 1e-5 * grad[j].abs().max(1.0),
                "Pathwise sample grad[{j}] mismatch: {} vs {fd}",
                grad[j]
            );
        }

        // Check batch q = 64 proposal latency & diversity!
        let t0 = Instant::now();
        let batch = sampler
            .propose_batch_ts(64, &vec![0.0; d], &vec![1.0; d], 1024, 99)
            .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        assert_eq!(batch.len(), 64);
        let distinct_pts: Vec<Vec<f64>> = batch.iter().map(|(p, _)| p.clone()).collect();
        let dups = count_near_duplicates(&distinct_pts, 1e-12);
        eprintln!("[MN12 Pathwise TS q=64] elapsed={ms:.2} ms (exact_dups={dups}/64)");
        assert!(
            dups < 32,
            "Pathwise TS q=64 should produce diverse batch proposals"
        );
    }
}

#[test]
fn nystrom_slq_mle_svgp_active_subspace_and_robust_gps_verify_accurately() {
    // 1. NystromGp analytic gradient FD parity, SLQ LML, fit_mle, and SurrogateModel::Nystrom!
    let mut rng = CounterRng::new(101);
    let n = 80;
    let d = 3;
    let mut pts = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(n);

    for _ in 0..n {
        let p = vec![rng.next_f64(), rng.next_f64(), rng.next_f64()];
        let v = (3.0 * p[0]).sin() + (2.0 * p[1]).cos() + 0.5 * p[2] * p[2];
        pts.push(p);
        vals.push(v);
    }

    let pt_refs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
    let init_k = GpKernel::Matern52 {
        length_scale: 0.15,
        variance: 0.2,
    };

    let ngp_init = NystromGp::fit(
        &pt_refs,
        &vals,
        init_k.clone(),
        1e-2,
        NystromGpOptions {
            initial_rank: 32,
            max_rank: 32,
            adaptive_rank_doubling: false,
            sketch_kind: NystromSketchKind::InducingLandmarks,
            solve_mode: NystromSolveMode::Pcg,
            ..NystromGpOptions::default()
        },
    )
    .unwrap();
    let lml_before = ngp_init
        .log_marginal_likelihood_slq(NystromSlqOptions::default())
        .unwrap();

    // Analytic gradient parity on NystromGp!
    let mut q = vec![0.35, 0.62, 0.48];
    let pg = ngp_init.predict_with_gradient(&q).unwrap();
    let eps = 1e-6;

    for j in 0..d {
        let orig = q[j];
        q[j] = orig + eps;
        let pp = ngp_init.predict(&q).unwrap();
        q[j] = orig - eps;
        let pm = ngp_init.predict(&q).unwrap();
        q[j] = orig;

        let fd_m = (pp.mean - pm.mean) / (2.0 * eps);
        let fd_v = (pp.variance - pm.variance) / (2.0 * eps);
        assert!(
            (pg.mean_grad[j] - fd_m).abs() < 1e-5 * pg.mean_grad[j].abs().max(1.0),
            "NystromGp mean_grad[{j}]: {} vs {fd_m}",
            pg.mean_grad[j]
        );
        assert!(
            (pg.variance_grad[j] - fd_v).abs() < 1e-5 * pg.variance_grad[j].abs().max(1.0),
            "NystromGp var_grad[{j}]: {} vs {fd_v}",
            pg.variance_grad[j]
        );
    }

    // NystromGp::fit_mle improves SLQ LML!
    let ngp_mle = NystromGp::fit_mle(
        &pt_refs,
        &vals,
        init_k,
        1e-2,
        GpFitOptions::default()
            .with_max_iters(15)
            .with_length_scale_bounds(0.05, 5.0),
        NystromGpOptions {
            initial_rank: 32,
            max_rank: 32,
            adaptive_rank_doubling: false,
            sketch_kind: NystromSketchKind::InducingLandmarks,
            solve_mode: NystromSolveMode::Pcg,
            ..NystromGpOptions::default()
        },
        NystromSlqOptions::default(),
    )
    .unwrap();
    let lml_after = ngp_mle
        .log_marginal_likelihood_slq(NystromSlqOptions::default())
        .unwrap();
    assert!(
        lml_after > lml_before,
        "NystromGp::fit_mle should increase SLQ LML: {lml_before} -> {lml_after}"
    );

    // SurrogateModel::Nystrom works directly inside maximize_acquisition!
    let surr_nys = SurrogateModel::Nystrom(Box::new(ngp_mle));
    let (best_u, acq_v) = maximize_acquisition(
        &surr_nys,
        &[],
        Some(-0.5),
        AcquisitionKind::default(),
        &[0.0; 3],
        &[1.0; 3],
        &[],
        AcquisitionOptOptions {
            num_screen_samples: 64,
            num_restarts: 2,
            lbfgs_max_iters: 15,
        },
        42,
    )
    .unwrap();
    assert!(best_u.len() == 3 && acq_v.is_finite());

    // 2. VariationalGp (Titsias VFE): exact ELBO convergence, fit_mle, and gradient FD parity!
    let vfe_init = VariationalGp::fit(
        &pt_refs,
        &vals,
        GpKernel::Matern52 {
            length_scale: 0.15,
            variance: 0.25,
        },
        1e-2,
        VariationalGpOptions {
            num_inducing: 30,
            ..VariationalGpOptions::default()
        },
    )
    .unwrap();

    let vfe_mle = VariationalGp::fit_mle(
        &pt_refs,
        &vals,
        GpKernel::Matern52 {
            length_scale: 0.15,
            variance: 0.25,
        },
        1e-2,
        GpFitOptions::default()
            .with_max_iters(25)
            .with_length_scale_bounds(0.05, 5.0),
        VariationalGpOptions {
            num_inducing: 30,
            ..VariationalGpOptions::default()
        },
    )
    .unwrap();

    assert!(
        vfe_mle.elbo() > vfe_init.elbo(),
        "VariationalGp::fit_mle must strictly increase VFE ELBO: {} -> {}",
        vfe_init.elbo(),
        vfe_mle.elbo()
    );

    let vpg = vfe_mle.predict_with_gradient(&q).unwrap();

    for j in 0..d {
        let orig = q[j];
        q[j] = orig + eps;
        let pp = vfe_mle.predict(&q).unwrap();
        q[j] = orig - eps;
        let pm = vfe_mle.predict(&q).unwrap();
        q[j] = orig;

        let fd_m = (pp.mean - pm.mean) / (2.0 * eps);
        let fd_v = (pp.variance - pm.variance) / (2.0 * eps);
        assert!((vpg.mean_grad[j] - fd_m).abs() < 1e-5 * vpg.mean_grad[j].abs().max(1.0));
        assert!((vpg.variance_grad[j] - fd_v).abs() < 1e-5 * vpg.variance_grad[j].abs().max(1.0));
    }

    // 3. ActiveSubspaceGek on 50D function with a 2D rotated active subspace!
    let d_hi = 50;
    let mut w1 = vec![0.0_f64; d_hi];
    let mut w2 = vec![0.0_f64; d_hi];

    for j in 0..d_hi {
        w1[j] = ((j as f64) * 0.37).sin();
        w2[j] = ((j as f64) * 0.71).cos();
    }

    // Orthonormalize w1, w2
    let n1 = w1.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut w1 {
        *v /= n1;
    }
    let d12: f64 = w1.iter().zip(w2.iter()).map(|(&a, &b)| a * b).sum();
    for j in 0..d_hi {
        w2[j] -= d12 * w1[j];
    }
    let n2 = w2.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut w2 {
        *v /= n2;
    }

    let eval_subspace = |x: &[f64]| -> (f64, Vec<f64>) {
        let z1: f64 = x.iter().zip(w1.iter()).map(|(&a, &b)| a * b).sum();
        let z2: f64 = x.iter().zip(w2.iter()).map(|(&a, &b)| a * b).sum();
        let val = z1 * z1 + 0.5 * (2.0 * z2).sin() + 0.3 * z1 * z2;
        let df_dz1 = 2.0 * z1 + 0.3 * z2;
        let df_dz2 = (2.0 * z2).cos() + 0.3 * z1;
        let grad: Vec<f64> = (0..d_hi).map(|j| df_dz1 * w1[j] + df_dz2 * w2[j]).collect();
        (val, grad)
    };

    let mut as_pts = Vec::with_capacity(24);
    let mut as_vals = Vec::with_capacity(24);
    let mut as_grads = Vec::with_capacity(24);

    for _ in 0..24 {
        let x: Vec<f64> = (0..d_hi).map(|_| rng.next_f64() - 0.5).collect();
        let (v, g) = eval_subspace(&x);
        as_pts.push(x);
        as_vals.push(v);
        as_grads.push(g);
    }

    let as_pt_refs: Vec<&[f64]> = as_pts.iter().map(Vec::as_slice).collect();
    let as_grad_refs: Vec<&[f64]> = as_grads.iter().map(Vec::as_slice).collect();

    let as_gek = ActiveSubspaceGek::fit(
        &as_pt_refs,
        &as_vals,
        &as_grad_refs,
        ActiveSubspaceOptions {
            method: SubspaceMethod::ActiveSubspace,
            max_subspace_dim: 4,
            energy_threshold: 0.999,
            ..ActiveSubspaceOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        as_gek.subspace_dim(),
        2,
        "must automatically detect exact 2D active subspace in 50D!"
    );

    let test_x: Vec<f64> = (0..d_hi).map(|_| rng.next_f64() - 0.5).collect();
    let (true_y, true_g) = eval_subspace(&test_x);
    let as_pred = as_gek.predict_with_gradient(&test_x).unwrap();
    assert!(
        (as_pred.mean - true_y).abs() < 0.05,
        "ActiveSubspaceGek 50D prediction mismatch: {} vs {true_y}",
        as_pred.mean
    );

    let g_err: f64 = as_pred
        .mean_grad
        .iter()
        .zip(true_g.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        g_err < 0.25,
        "ActiveSubspaceGek 50D pulled-back gradient error too large: {g_err}"
    );

    let pls_gek = ActiveSubspaceGek::fit(
        &as_pt_refs,
        &as_vals,
        &as_grad_refs,
        ActiveSubspaceOptions {
            method: SubspaceMethod::Pls,
            max_subspace_dim: 3,
            ..ActiveSubspaceOptions::default()
        },
    )
    .unwrap();
    let pls_pred = pls_gek.predict(&test_x).unwrap();
    assert!(pls_pred.mean.is_finite());

    // 4. HeteroscedasticGp learns low-noise vs high-noise regions!
    let mut h_pts = Vec::with_capacity(60);
    let mut h_vals = Vec::with_capacity(60);

    for i in 0..60 {
        let x = (i as f64) / 59.0;
        let sigma = if x < 0.45 { 0.02 } else { 0.45 };
        let y = (core::f64::consts::TAU * x).sin() + sigma * rng.next_normal();
        h_pts.push(vec![x]);
        h_vals.push(y);
    }

    let h_refs: Vec<&[f64]> = h_pts.iter().map(Vec::as_slice).collect();
    let hgp = HeteroscedasticGp::fit_learned(
        &h_refs,
        &h_vals,
        GpKernel::Matern52 {
            length_scale: 0.25,
            variance: 1.0,
        },
        HeteroscedasticGpOptions::default(),
    )
    .unwrap();

    let low_pred = hgp.predict(&[0.2]).unwrap();
    let high_pred = hgp.predict(&[0.8]).unwrap();
    assert!(
        high_pred.aleatoric_variance > 3.0 * low_pred.aleatoric_variance,
        "HeteroscedasticGp must detect higher aleatoric noise at x=0.8 ({}) vs x=0.2 ({})",
        high_pred.aleatoric_variance,
        low_pred.aleatoric_variance
    );

    // 5. StudentTGp cleanly rejects massive 50-sigma outliers where Gaussian GP gets wrecked!
    let mut r_pts = Vec::with_capacity(30);
    let mut r_vals = Vec::with_capacity(30);

    for i in 0..30 {
        let x = (i as f64) / 29.0;
        let mut y = (core::f64::consts::PI * x).sin() + 0.02 * rng.next_normal();

        // Inject massive 50-sigma outliers!
        if i == 8 {
            y += 25.0;
        }

        if i == 21 {
            y -= 30.0;
        }

        r_pts.push(vec![x]);
        r_vals.push(y);
    }

    let r_refs: Vec<&[f64]> = r_pts.iter().map(Vec::as_slice).collect();
    let k_rob = GpKernel::Matern52 {
        length_scale: 0.3,
        variance: 1.0,
    };

    let gauss_gp = IncrementalGp::fit(&r_refs, &r_vals, k_rob.clone(), 1e-3, 32).unwrap();
    let student_gp = StudentTGp::fit(
        &r_refs,
        &r_vals,
        k_rob,
        StudentTGpOptions {
            df: 2.5,
            noise_variance: 1e-3,
            max_em_iters: 40,
            tol: 1e-6,
        },
    )
    .unwrap();

    // Check outlier weights are tiny compared to inliers!
    let w = student_gp.weights();
    assert!(
        w[8] < 1e-3 && w[21] < 1e-3 && w[15] > 0.2,
        "StudentTGp must strongly down-weight outliers: w[8]={}, w[21]={}, w[15]={}",
        w[8],
        w[21],
        w[15]
    );

    // Compare RMSE on clean ground-truth curve sin(pi * x)!
    let mut gauss_se = 0.0_f64;
    let mut student_se = 0.0_f64;
    let mut gws = minimancer_bayes::SurrogateWorkspace::with_capacity(32, 1);

    for i in 0..30 {
        let x = (i as f64) / 29.0;
        let truth = (core::f64::consts::PI * x).sin();
        let gp_m = gauss_gp
            .predict_with_workspace(&[x], &mut gws)
            .unwrap()
            .mean;
        let st_m = student_gp.predict(&[x]).unwrap().mean;
        gauss_se += (gp_m - truth).powi(2);
        student_se += (st_m - truth).powi(2);
    }

    let gauss_rmse = (gauss_se / 30.0).sqrt();
    let student_rmse = (student_se / 30.0).sqrt();
    eprintln!(
        "[MN12 StudentTGp Outlier Resistance] Gaussian_RMSE={gauss_rmse:.4} vs StudentT_RMSE={student_rmse:.4} (ratio={:.1}x)",
        gauss_rmse / student_rmse.max(1e-12)
    );
    assert!(
        student_rmse * 10.0 < gauss_rmse && student_rmse < 0.1,
        "StudentTGp must achieve > 10x lower RMSE under 50-sigma outliers: student={student_rmse} vs gauss={gauss_rmse}"
    );
}
