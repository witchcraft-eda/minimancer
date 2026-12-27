//! MN07 Large-$N$ Randomized Nyström Preconditioned CG GP verification:
//! - Exact agreement against dense `IncrementalGp` on $N = 200$ (`Pcg` residual `< 1e-6`),
//! - Incremental rank-doubling sketch retention (`16 -> 32 -> 64+`),
//! - Scaling smoothly to $N = 10{,}000$ without $O(N^3)$ dense Cholesky blowup!

use std::time::Instant;

use broomstick_interpolation::GpKernel;
use broomstick_stats::qmc::OwenSobol;
use minimancer_bayes::{
    IncrementalGp, NystromGp, NystromGpOptions, NystromPcgWorkspace, NystromSketchKind,
    NystromSolveMode, SurrogateWorkspace,
};

fn smooth_target(x: &[f64]) -> f64 {
    let mut s = 0.0;

    for (i, &xi) in x.iter().enumerate() {
        let w = (i + 1) as f64;
        s += (0.5 * w * xi).sin() + 0.35 * (xi - 0.5).powi(2);
    }

    s
}

#[test]
fn nystrom_pcg_matches_dense_gp_and_triggers_incremental_rank_doubling() {
    let n = 200_usize;
    let d = 4_usize;
    let mut qmc = OwenSobol::new(d, 77).unwrap();
    let mut pts: Vec<Vec<f64>> = Vec::with_capacity(n);

    for _ in 0..n {
        let mut p = vec![0.0_f64; d];
        qmc.next_into(&mut p).unwrap();
        pts.push(p);
    }

    let pt_refs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
    let vals: Vec<f64> = pts.iter().map(|p| smooth_target(p)).collect();
    let kernel = GpKernel::Matern52 {
        length_scale: 0.55,
        variance: 1.0,
    };
    let noise = 1e-3;

    let dense = IncrementalGp::fit(&pt_refs, &vals, kernel.clone(), noise, n).unwrap();

    // Start at tiny initial_rank = 16 so adaptive incremental rank doubling triggers cleanly!
    let nystrom_pcg = NystromGp::fit(
        &pt_refs,
        &vals,
        kernel.clone(),
        noise,
        NystromGpOptions {
            initial_rank: 16,
            max_rank: 128,
            rank_tol: 0.5,
            adaptive_rank_doubling: true,
            sketch_kind: NystromSketchKind::Randomized,
            solve_mode: NystromSolveMode::Pcg,
            pcg_tol: 1e-7,
            pcg_max_iters: 80,
            seed: 42,
        },
    )
    .unwrap();

    let rep = nystrom_pcg.fit_report();
    assert!(
        nystrom_pcg.gemmstone_pcg().is_some(),
        "Randomized NystromGp must expose its underlying gemmstone-lowrank NystromPcg"
    );
    assert!(
        rep.rank_doublings >= 1,
        "expected incremental rank doubling from 16, got report={rep:?}"
    );
    assert!(
        rep.pcg_relative_residual <= 1e-6,
        "PCG failed to converge: report={rep:?}"
    );
    assert!(
        rep.pcg_iterations <= 40,
        "expected well-conditioned PCG convergence in <= 40 iters, got {}",
        rep.pcg_iterations
    );

    // Compare predictions on 25 held-out test queries against exact dense Cholesky GP.
    let mut qmc_test = OwenSobol::new(d, 999).unwrap();
    let mut dense_ws = SurrogateWorkspace::with_capacity(n, d);
    let mut ws = NystromPcgWorkspace::with_capacity(0, nystrom_pcg.rank());
    let mut max_mean_err = 0.0_f64;

    for _ in 0..25 {
        let mut q = vec![0.0_f64; d];
        qmc_test.next_into(&mut q).unwrap();
        let p_dense = dense.predict_with_workspace(&q, &mut dense_ws).unwrap();
        let p_nys = nystrom_pcg.predict_with_workspace(&q, &mut ws).unwrap();

        max_mean_err = max_mean_err.max((p_dense.mean - p_nys.mean).abs());
        assert!(p_nys.variance >= 0.0 && p_nys.variance <= kernel.variance() + 1e-12);
        assert!(
            (p_nys.variance - p_dense.variance).abs() < 0.02,
            "Nyström variance drifted from dense GP: nys={} dense={}",
            p_nys.variance,
            p_dense.variance
        );
    }

    assert!(
        max_mean_err < 1e-4,
        "Nyström PCG mean error vs dense GP too large: {max_mean_err}"
    );

    // Verify parallel executor bridging straight into gemmstone-lowrank's NystromPcg!
    #[cfg(feature = "parallel")]
    {
        let sched = cauldrun_scheduler::WorkScheduler::global();
        let par_nys = NystromGp::fit_parallel(
            &pt_refs,
            &vals,
            kernel.clone(),
            noise,
            NystromGpOptions {
                initial_rank: 16,
                max_rank: 128,
                rank_tol: 0.5,
                adaptive_rank_doubling: true,
                sketch_kind: NystromSketchKind::Randomized,
                solve_mode: NystromSolveMode::Pcg,
                pcg_tol: 1e-7,
                pcg_max_iters: 80,
                seed: 42,
            },
            sched,
            cauldrun_core::JobPriority::Interactive,
        )
        .unwrap();

        assert!(par_nys.gemmstone_pcg().is_some());
        assert!(par_nys.fit_report().pcg_relative_residual <= 1e-6);

        let p_seq = nystrom_pcg.predict(&[0.3, 0.4, 0.5, 0.6]).unwrap();
        let p_par = par_nys.predict(&[0.3, 0.4, 0.5, 0.6]).unwrap();
        assert!((p_seq.mean - p_par.mean).abs() < 1e-5);
    }

    // Verify serde round-trip (gemmstone_pcg is skipped and fallback PCG/predict stays exact).
    #[cfg(feature = "serde")]
    {
        let bytes = serde_json::to_vec(&nystrom_pcg).unwrap();
        let restored: NystromGp = serde_json::from_slice(&bytes).unwrap();
        assert!(restored.gemmstone_pcg().is_none());

        let q = [0.25, 0.5, 0.75, 0.1];
        let p_orig = nystrom_pcg.predict(&q).unwrap();
        let p_rest = restored.predict(&q).unwrap();
        assert!((p_orig.mean - p_rest.mean).abs() < 1e-12);
        assert!((p_orig.variance - p_rest.variance).abs() < 1e-12);

        let mut ws_rest = NystromPcgWorkspace::with_capacity(restored.len(), restored.rank());
        let mut x_out = vec![0.0_f64; restored.len()];
        let (_, rr) = restored
            .solve_pcg_with_workspace(&vals, &mut x_out, 1e-6, 80, &mut ws_rest)
            .unwrap();
        assert!(rr <= 1e-6);
    }
}

#[test]
fn nystrom_gp_scales_cleanly_to_10000_points() {
    let n = 10_000_usize;
    let d = 4_usize;
    let mut qmc = OwenSobol::new(d, 1234).unwrap();
    let mut pts: Vec<Vec<f64>> = Vec::with_capacity(n);

    for _ in 0..n {
        let mut p = vec![0.0_f64; d];
        qmc.next_into(&mut p).unwrap();
        pts.push(p);
    }

    let pt_refs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
    let vals: Vec<f64> = pts.iter().map(|p| smooth_target(p)).collect();
    let kernel = GpKernel::Matern52 {
        length_scale: 0.6,
        variance: 1.0,
    };
    let noise = 1e-2;

    // 1. Fast O(N m d + N m^2) landmark Nyström Woodbury solve at N = 10,000!
    let t0 = Instant::now();
    let gp_woodbury = NystromGp::fit(
        &pt_refs,
        &vals,
        kernel.clone(),
        noise,
        NystromGpOptions {
            initial_rank: 96,
            max_rank: 96,
            adaptive_rank_doubling: false,
            sketch_kind: NystromSketchKind::InducingLandmarks,
            solve_mode: NystromSolveMode::Woodbury,
            seed: 7,
            ..NystromGpOptions::default()
        },
    )
    .unwrap();
    let woodbury_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut qmc_test = OwenSobol::new(d, 4321).unwrap();
    let mut ws = NystromPcgWorkspace::with_capacity(0, gp_woodbury.rank());
    let mut sq_err = 0.0_f64;
    let n_test = 50_usize;

    for _ in 0..n_test {
        let mut q = vec![0.0_f64; d];
        qmc_test.next_into(&mut q).unwrap();
        let pred = gp_woodbury.predict_with_workspace(&q, &mut ws).unwrap();
        let truth = smooth_target(&q);
        sq_err += (pred.mean - truth).powi(2);
        assert!(pred.variance >= 0.0 && pred.std_dev.is_finite());
    }

    let rmse = (sq_err / (n_test as f64)).sqrt();
    assert!(
        rmse < 0.03,
        "N=10,000 Nyström Woodbury RMSE too high: {rmse:.4} (fit took {woodbury_ms:.1} ms)"
    );

    // 2. Exact matrix-free Nyström PCG at N = 10,000 under parallel cauldrun scheduler!
    #[cfg(feature = "parallel")]
    {
        let sched = cauldrun_scheduler::WorkScheduler::global();
        let gp_pcg = NystromGp::fit_parallel(
            &pt_refs,
            &vals,
            kernel,
            noise,
            NystromGpOptions {
                initial_rank: 64,
                max_rank: 192,
                rank_tol: 20.0,
                adaptive_rank_doubling: true,
                sketch_kind: NystromSketchKind::InducingLandmarks,
                solve_mode: NystromSolveMode::Pcg,
                pcg_tol: 1e-4,
                pcg_max_iters: 40,
                seed: 7,
            },
            sched,
            cauldrun_core::JobPriority::Batch,
        )
        .unwrap();

        let rep = gp_pcg.fit_report();
        assert!(
            rep.pcg_relative_residual <= 1e-4,
            "N=10,000 parallel Nyström PCG residual too high: {rep:?}"
        );
        let p = gp_pcg.predict(&[0.5, 0.5, 0.5, 0.5]).unwrap();
        assert!((p.mean - smooth_target(&[0.5, 0.5, 0.5, 0.5])).abs() < 0.02);
    }
}
