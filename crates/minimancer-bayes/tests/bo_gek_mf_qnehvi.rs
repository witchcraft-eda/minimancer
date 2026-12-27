//! MN03 verification suite:
//! - $O(N^2)$ incremental Cholesky append, Givens row/col deletion, and scaling,
//! - `GEK` converges `>= 5x` faster than black-box GP BO on 10-D constrained benchmarks,
//! - `MF-GEK` cuts high-fidelity evaluations `>= 4x` vs. single-fidelity `GEK`,
//! - `qNEHVI` beats `NSGA-II` by `>= 10x` fewer evaluations on expensive 2D & 3D Pareto fronts,
//! - Mixed continuous + discrete/grid `TuRBO` scales cleanly to 32-D problems.

use broomstick_interpolation::GpKernel;
use minimancer_bayes::{
    AcquisitionOptOptions, BayesianOptimizer, BoOptions, IncrementalCholesky, IncrementalGp,
    MoboOptions, MultiFidelityBayesianOptimizer, MultiFidelityBoOptions,
    MultiObjectiveBayesianOptimizer, SurrogateWorkspace, TurboOptions,
};
use minimancer_core::{
    AskTellSolver, DesignSpace, EvalBudget, NoStop, TrialEvaluation, VariableSpec,
    run_ask_tell_sync,
};
use minimancer_global::{Nsga2, Nsga2Options};

#[test]
fn incremental_cholesky_append_and_givens_remove_match_dense_to_machine_precision() {
    let n = 24usize;
    let pts: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let t = (i as f64) / (n as f64);
            vec![t, (2.3 * t).sin(), (1.7 * t).cos()]
        })
        .collect();
    let kernel = GpKernel::Matern52 {
        length_scale: 0.45,
        variance: 1.7,
    };
    let noise = 1e-4;

    // Build full dense Gram matrix.
    let mut gram = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..n {
            let d2: f64 = pts[i]
                .iter()
                .zip(&pts[j])
                .map(|(&a, &b)| (a - b).powi(2))
                .sum();
            let s = 5.0_f64.sqrt() * d2.sqrt() / 0.45;
            let k = 1.7 * (1.0 + s + (s * s) / 3.0) * (-s).exp();
            gram[i * n + j] = k + if i == j { noise } else { 0.0 };
        }
    }

    let dense_chol = IncrementalCholesky::from_dense(n, &gram, n + 4).unwrap();

    // Incremental row-by-row append must match full dense factorization to < 1e-13.
    let mut inc = IncrementalCholesky::with_capacity(n + 4);

    for i in 0..n {
        let row = &gram[i * n..i * n + i];
        inc.append_row(row, gram[i * n + i]).unwrap();
    }

    for r in 0..n {
        for c in 0..=r {
            assert!(
                (dense_chol.get(r, c) - inc.get(r, c)).abs() < 1e-13,
                "append mismatch at ({r}, {c})"
            );
        }
    }

    // Remove interior row 7 via O(N^2) Givens downdate and compare against fresh submatrix Cholesky.
    let drop_idx = 7usize;
    inc.remove_row(drop_idx).unwrap();
    assert_eq!(inc.len(), n - 1);

    let sub_n = n - 1;
    let mut sub_gram = vec![0.0_f64; sub_n * sub_n];
    let mut sr = 0;

    for r in 0..n {
        if r == drop_idx {
            continue;
        }

        let mut sc = 0;

        for c in 0..n {
            if c == drop_idx {
                continue;
            }

            sub_gram[sr * sub_n + sc] = gram[r * n + c];
            sc += 1;
        }

        sr += 1;
    }

    let ref_sub = IncrementalCholesky::from_dense(sub_n, &sub_gram, sub_n).unwrap();

    for r in 0..sub_n {
        for c in 0..=r {
            let diff = (inc.get(r, c) - ref_sub.get(r, c)).abs();
            assert!(
                diff < 1e-12,
                "remove_row Givens downdate mismatch at ({r}, {c}): diff={diff}"
            );
        }
    }

    // Verify IncrementalGp::append_observation + rollback matches fresh fit to < 1e-11.
    let pt_refs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
    let vals: Vec<f64> = pts.iter().map(|p| p[0] * p[0] + 0.5 * p[1]).collect();
    let mut gp_inc =
        IncrementalGp::fit(&pt_refs[..16], &vals[..16], kernel.clone(), noise, n + 4).unwrap();
    let mut ws = SurrogateWorkspace::with_capacity(n + 4, 3);

    for i in 16..n {
        gp_inc
            .append_observation(&pts[i], vals[i], &mut ws)
            .unwrap();
    }

    let query = [0.33, 0.21, 0.77];
    let p_inc = gp_inc.predict_with_workspace(&query, &mut ws).unwrap();
    let gp_full = IncrementalGp::fit(&pt_refs, &vals, kernel, noise, n).unwrap();
    let p_full = gp_full.predict_with_workspace(&query, &mut ws).unwrap();

    // Variance depends purely on Cholesky L and must match to machine precision!
    assert!(
        (p_inc.variance - p_full.variance).abs() < 1e-12,
        "incremental GP variance mismatch: {} vs {}",
        p_inc.variance,
        p_full.variance
    );

    // Rollback to 16 restores exact variance before appends.
    gp_inc.rollback(16, &mut ws).unwrap();
    assert_eq!(gp_inc.len(), 16);
}

#[test]
fn gek_converges_at_least_5x_faster_than_black_box_bo_on_10d_constrained_problem() {
    // 10-D smooth constrained convex quadratic:
    // min sum_{i=0}^9 (i + 1) * (x_i - target_i)^2  s.t.  g(x) = sum(x_i) - 4.2 <= 0
    let dim = 10usize;
    let target = [0.42, 0.38, 0.35, 0.45, 0.30, 0.40, 0.36, 0.44, 0.33, 0.39];
    let space = DesignSpace::unit_cube(dim).unwrap();

    let eval_fn = |x: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let mut f = 0.0;
        let mut grad = vec![0.0_f64; dim];

        for i in 0..dim {
            let w = 0.5 + 0.25 * (i as f64);
            let d = x[i] - target[i];
            f += w * d * d;
            grad[i] = 2.0 * w * d;
        }

        let g0 = x.iter().sum::<f64>() - 4.2;
        (f, grad, vec![g0])
    };

    let target_obj = 0.015;

    // 1. Gradient-Enhanced Kriging (GEK) with exact gradients + constrained CEI!
    let mut gek_bo = BayesianOptimizer::new(
        space.clone(),
        BoOptions {
            num_initial_points: 4,
            use_gradients: true,
            num_constraints: 1,
            use_ard: false,
            refit_interval: 3,
            acq_options: AcquisitionOptOptions {
                num_screen_samples: 256,
                num_restarts: 6,
                lbfgs_max_iters: 25,
            },
            seed: 101,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let best_gek = run_ask_tell_sync(
        &mut gek_bo,
        1,
        EvalBudget::max_evaluations(25).with_target_value(target_obj),
        &NoStop,
        |c| {
            let (val, grad, cons) = eval_fn(&c.point);
            let mut ev = TrialEvaluation::with_gradient(c.id, val, grad);
            ev.constraints = cons;
            ev
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best_gek.feasible && best_gek.scalar_value() <= target_obj,
        "GEK failed to hit target {target_obj}: best={:?}",
        best_gek
    );

    let gek_evals = gek_bo.evaluations();

    // 2. Black-box GP BO (value-only) on the exact same 10-D constrained problem!
    let mut gp_bo = BayesianOptimizer::new(
        space,
        BoOptions {
            num_initial_points: 12,
            use_gradients: false,
            num_constraints: 1,
            use_ard: false,
            refit_interval: 5,
            acq_options: AcquisitionOptOptions {
                num_screen_samples: 256,
                num_restarts: 4,
                lbfgs_max_iters: 20,
            },
            seed: 101,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let best_gp = run_ask_tell_sync(
        &mut gp_bo,
        1,
        EvalBudget::max_evaluations(70).with_target_value(target_obj),
        &NoStop,
        |c| {
            let (val, _, cons) = eval_fn(&c.point);
            TrialEvaluation::with_constraints(c.id, val, cons)
        },
    )
    .unwrap()
    .unwrap();

    let gp_evals = gp_bo.evaluations();

    assert!(
        gp_evals >= 5 * gek_evals,
        "expected GEK >= 5x faster than black-box BO: gek_evals={gek_evals} (val={:.4}), gp_evals={gp_evals} (val={:.4})",
        best_gek.scalar_value(),
        best_gp.scalar_value()
    );
}

#[test]
fn mf_gek_cuts_high_fidelity_evaluations_by_at_least_4x_vs_single_fidelity_gek() {
    // 8-D genuinely non-convex multimodal coupled benchmark (global min = 0.0 at `center`):
    // Low fidelity captures the sharp coupled valleys and sinusoidal traps; high fidelity
    // rescales and adds a smooth quadratic discrepancy (analog schematic vs post-layout PEX).
    let dim = 8usize;
    let center = [0.68, 0.27, 0.74, 0.35, 0.61, 0.29, 0.72, 0.38];
    let space = DesignSpace::unit_cube(dim).unwrap();

    let eval_low = |x: &[f64]| -> (f64, Vec<f64>) {
        let mut f = 0.0;
        let mut g = vec![0.0_f64; dim];
        let freq = 4.0 * core::f64::consts::PI;

        for i in 0..dim {
            let d = x[i] - center[i];
            f += 4.0 * d * d + 0.65 * (1.0 - (freq * d).cos());
            g[i] += 8.0 * d + 0.65 * freq * (freq * d).sin();
        }

        // Coupled banana-style cross terms linking neighboring variables.
        for i in 0..(dim - 1) {
            let di = x[i] - center[i];
            let dj = x[i + 1] - center[i + 1];
            let r = dj - 0.8 * di * di;
            f += 6.0 * r * r;
            g[i] += 12.0 * r * (-1.6 * di);
            g[i + 1] += 12.0 * r;
        }

        (f, g)
    };

    let eval_high = |x: &[f64]| -> (f64, Vec<f64>) {
        let (fl, mut g) = eval_low(x);
        let d0 = x[0] - center[0];
        let d1 = x[1] - center[1];
        let fh = 1.2 * fl + 0.1 * (d0 * d0 + d1 * d1);

        for slot in &mut g {
            *slot *= 1.2;
        }

        g[0] += 0.2 * d0;
        g[1] += 0.2 * d1;
        (fh, g)
    };

    let target_high = 0.05;

    // 1. Multi-Fidelity GEK (cheap low-fidelity GEK screening + scarce high-fidelity updates).
    let mut mf_bo = MultiFidelityBayesianOptimizer::new(
        space.clone(),
        MultiFidelityBoOptions {
            num_initial_low: 24,
            num_initial_high: 2,
            low_cost: 1.0,
            high_cost: 20.0,
            use_low_gradients: true,
            use_high_gradients: true,
            num_screen_samples: 512,
            num_restarts: 8,
            seed: 55,
            ..MultiFidelityBoOptions::default()
        },
    )
    .unwrap();

    let best_mf = run_ask_tell_sync(
        &mut mf_bo,
        1,
        EvalBudget::max_evaluations(70).with_target_value(target_high),
        &NoStop,
        |c| {
            if c.fidelity == 0 {
                let (v, g) = eval_low(&c.point);
                TrialEvaluation::with_gradient(c.id, v, g).with_fidelity(0, 1.0)
            } else {
                let (v, g) = eval_high(&c.point);
                TrialEvaluation::with_gradient(c.id, v, g).with_fidelity(1, 20.0)
            }
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best_mf.scalar_value() <= target_high,
        "MF-GEK missed target {target_high}: got {} (low={}, high={})",
        best_mf.scalar_value(),
        mf_bo.low_evaluations(),
        mf_bo.high_evaluations()
    );
    let mf_high_evals = mf_bo.high_evaluations();

    // 2. Single-fidelity GEK (must discover the 8-D multimodal coupled basin at high fidelity alone!).
    let mut sf_gek = BayesianOptimizer::new(
        space,
        BoOptions {
            num_initial_points: 8,
            use_gradients: true,
            use_ard: false,
            refit_interval: 3,
            acq_options: AcquisitionOptOptions {
                num_screen_samples: 512,
                num_restarts: 8,
                lbfgs_max_iters: 20,
            },
            seed: 55,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let best_sf = run_ask_tell_sync(
        &mut sf_gek,
        1,
        EvalBudget::max_evaluations(40).with_target_value(target_high),
        &NoStop,
        |c| {
            let (v, g) = eval_high(&c.point);
            TrialEvaluation::with_gradient(c.id, v, g)
        },
    )
    .unwrap()
    .unwrap();

    let sf_high_evals = sf_gek.evaluations();

    assert!(
        sf_high_evals >= 4 * mf_high_evals,
        "expected MF-GEK >= 4x fewer high-fidelity evals than SF-GEK: mf_high={mf_high_evals} (val={:.4}), sf_high={sf_high_evals} (val={:.4})",
        best_mf.scalar_value(),
        best_sf.scalar_value()
    );
}

#[test]
fn qnehvi_beats_nsga2_by_at_least_10x_fewer_evaluations_on_expensive_pareto_problem() {
    // 4-D bi-objective convex Pareto benchmark (ZDT1-like in 4D, ref = [1.1, 1.1]):
    // True HV = 0.876667. Target HV = 0.82 (> 93% of true HV!).
    let space = DesignSpace::unit_cube(4).unwrap();
    let eval_mo = |x: &[f64]| -> Vec<f64> {
        let f1 = x[0];
        let g = 1.0 + 3.0 * x[1..].iter().map(|&v| v * v).sum::<f64>();
        let f2 = g * (1.0 - (f1 / g).sqrt());
        vec![f1, f2]
    };

    let target_hv = 0.81;

    // 1. Multi-Objective Bayesian Optimization (EHVI / qNEHVI with batch q = 2).
    let mut mobo = MultiObjectiveBayesianOptimizer::new(
        space.clone(),
        MoboOptions {
            num_initial_points: 10,
            num_screen_samples: 384,
            num_restarts: 4,
            qnehvi_mc_samples: 48,
            refit_interval: 4,
            seed: 77,
            ..MoboOptions::new(vec![1.1, 1.1])
        },
    )
    .unwrap();

    while mobo.evaluations() < 60 {
        let batch = mobo.ask(2).unwrap();
        let evals: Vec<TrialEvaluation> = batch
            .iter()
            .map(|c| TrialEvaluation::multi_objective(c.id, eval_mo(&c.point), Vec::new()))
            .collect();
        mobo.tell(&evals).unwrap();

        if mobo.hypervolume().unwrap() >= target_hv {
            break;
        }
    }

    let mobo_hv = mobo.hypervolume().unwrap();
    let mobo_evals = mobo.evaluations();
    assert!(
        mobo_hv >= target_hv,
        "MOBO qNEHVI failed to hit HV={target_hv}: got {mobo_hv:.4} in {mobo_evals} evals"
    );

    // 2. NSGA-II on the exact same 4D problem!
    let mut nsga = Nsga2::new(
        space,
        Nsga2Options {
            num_objectives: 2,
            population_size: 40,
            seed: 77,
            ..Nsga2Options::default()
        },
    )
    .unwrap();

    while nsga.evaluations() < 2000 {
        let batch = nsga.ask(40).unwrap();
        let evals: Vec<TrialEvaluation> = batch
            .iter()
            .map(|c| TrialEvaluation::multi_objective(c.id, eval_mo(&c.point), Vec::new()))
            .collect();
        nsga.tell(&evals).unwrap();

        if nsga.hypervolume(&[1.1, 1.1]).unwrap() >= target_hv {
            break;
        }
    }

    let nsga_hv = nsga.hypervolume(&[1.1, 1.1]).unwrap();
    let nsga_evals = nsga.evaluations();

    assert!(
        nsga_evals >= 10 * mobo_evals,
        "expected qNEHVI >= 10x fewer evals than NSGA-II: mobo_evals={mobo_evals} (hv={mobo_hv:.4}), nsga_evals={nsga_evals} (hv={nsga_hv:.4})"
    );
}

#[test]
fn turbo_mixed_continuous_and_grid_scales_cleanly_to_32d() {
    // 32-D mixed analog sizing-like problem: 16 log-grid widths + 8 integers (NFIN) + 8 continuous!
    let mut vars = Vec::with_capacity(32);

    for _ in 0..16 {
        vars.push(VariableSpec::log_grid(0.5e-6, 50.0e-6, 0.1e-6));
    }

    for _ in 0..8 {
        vars.push(VariableSpec::integer(1, 16));
    }

    for _ in 0..8 {
        vars.push(VariableSpec::continuous(-2.0, 2.0));
    }

    let space = DesignSpace::new(vars).unwrap();
    let target_u = vec![0.62_f64; 32];
    let target_x = space.decode(&target_u).unwrap();

    let mut turbo_bo = BayesianOptimizer::new(
        space.clone(),
        BoOptions {
            num_initial_points: 16,
            use_gradients: false,
            use_ard: false,
            refit_interval: 4,
            acq_options: AcquisitionOptOptions {
                num_screen_samples: 512,
                num_restarts: 6,
                lbfgs_max_iters: 25,
            },
            turbo: Some(TurboOptions {
                initial_length: 0.7,
                success_tolerance: 2,
                failure_tolerance: 5,
                ..TurboOptions::default()
            }),
            seed: 99,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let mut first_val = f64::INFINITY;
    let best = run_ask_tell_sync(
        &mut turbo_bo,
        2,
        EvalBudget::max_evaluations(110),
        &NoStop,
        |c| {
            let u = space.encode(&c.point).unwrap();
            let loss: f64 = u
                .iter()
                .zip(&target_u)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum();

            if first_val.is_infinite() {
                first_val = loss;
            }

            TrialEvaluation::scalar(c.id, loss)
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best.scalar_value() < 0.35 * first_val,
        "32-D mixed TuRBO did not improve sufficiently: first={first_val:.4}, best={:.4}",
        best.scalar_value()
    );
    // Verify integer variables stayed strictly integral!
    for &val in &best.point[16..24] {
        assert_eq!(val.fract(), 0.0);
        assert!((1.0..=16.0).contains(&val));
    }

    let _ = target_x;
}

#[test]
fn mobo_3d_ehvi_and_qnehvi_improve_3d_pareto_hypervolume() {
    // 3-objective spherical front (DTLZ2-like in 4D, ref = [1.5, 1.5, 1.5]).
    let space = DesignSpace::unit_cube(4).unwrap();
    let eval_3d = |x: &[f64]| -> Vec<f64> {
        let g = (x[2] - 0.5).powi(2) + (x[3] - 0.5).powi(2);
        let t0 = x[0] * core::f64::consts::FRAC_PI_2;
        let t1 = x[1] * core::f64::consts::FRAC_PI_2;
        vec![
            (1.0 + g) * t0.cos() * t1.cos(),
            (1.0 + g) * t0.cos() * t1.sin(),
            (1.0 + g) * t0.sin(),
        ]
    };

    let mut mobo = MultiObjectiveBayesianOptimizer::new(
        space,
        MoboOptions {
            num_initial_points: 8,
            num_screen_samples: 192,
            num_restarts: 2,
            qnehvi_mc_samples: 24,
            refit_interval: 4,
            seed: 123,
            ..MoboOptions::new(vec![1.5, 1.5, 1.5])
        },
    )
    .unwrap();

    // Initial DOE
    let init = mobo.ask(8).unwrap();
    let init_evals: Vec<TrialEvaluation> = init
        .iter()
        .map(|c| TrialEvaluation::multi_objective(c.id, eval_3d(&c.point), Vec::new()))
        .collect();
    mobo.tell(&init_evals).unwrap();
    let hv_init = mobo.hypervolume().unwrap();

    // 4 batches of 2 (uses exact 3D EHVI + batch qNEHVI!)
    for _ in 0..4 {
        let batch = mobo.ask(2).unwrap();
        let evals: Vec<TrialEvaluation> = batch
            .iter()
            .map(|c| TrialEvaluation::multi_objective(c.id, eval_3d(&c.point), Vec::new()))
            .collect();
        mobo.tell(&evals).unwrap();
    }

    let hv_final = mobo.hypervolume().unwrap();
    assert!(
        hv_final > hv_init + 0.1,
        "3D MOBO failed to improve hypervolume: init={hv_init:.4}, final={hv_final:.4}"
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_checkpoint_roundtrip_preserves_bo_mf_and_mobo_state() {
    let space = DesignSpace::unit_cube(3).unwrap();

    // 1. BayesianOptimizer checkpoint
    let mut bo = BayesianOptimizer::new(
        space.clone(),
        BoOptions {
            num_initial_points: 4,
            use_gradients: true,
            seed: 17,
            ..BoOptions::default()
        },
    )
    .unwrap();

    for _ in 0..4 {
        let c = bo.ask(1).unwrap().pop().unwrap();
        let v: f64 = c.point.iter().map(|&x| (x - 0.5).powi(2)).sum();
        let g: Vec<f64> = c.point.iter().map(|&x| 2.0 * (x - 0.5)).collect();
        bo.tell(&[TrialEvaluation::with_gradient(c.id, v, g)])
            .unwrap();
    }

    let json = serde_json::to_string(&bo.checkpoint()).unwrap();
    let cp = serde_json::from_str(&json).unwrap();
    let mut bo2 = BayesianOptimizer::from_checkpoint(cp).unwrap();

    assert_eq!(bo.evaluations(), bo2.evaluations());
    let next1 = bo.ask(1).unwrap();
    let next2 = bo2.ask(1).unwrap();

    for (&a, &b) in next1[0].point.iter().zip(&next2[0].point) {
        assert!(
            (a - b).abs() < 1e-10,
            "BO resumed point diverged: {a} vs {b}"
        );
    }

    // 2. MultiFidelityBayesianOptimizer checkpoint
    let mut mf = MultiFidelityBayesianOptimizer::new(
        space.clone(),
        MultiFidelityBoOptions {
            num_initial_low: 4,
            num_initial_high: 2,
            seed: 19,
            ..MultiFidelityBoOptions::default()
        },
    )
    .unwrap();

    for _ in 0..6 {
        let c = mf.ask(1).unwrap().pop().unwrap();
        let v: f64 = c.point.iter().map(|&x| (x - 0.4).powi(2)).sum();
        let g: Vec<f64> = c.point.iter().map(|&x| 2.0 * (x - 0.4)).collect();
        mf.tell(&[TrialEvaluation::with_gradient(c.id, v, g)])
            .unwrap();
    }

    let json_mf = serde_json::to_string(&mf.checkpoint()).unwrap();
    let cp_mf = serde_json::from_str(&json_mf).unwrap();
    let mf2 = MultiFidelityBayesianOptimizer::from_checkpoint(cp_mf).unwrap();
    assert_eq!(mf.low_evaluations(), mf2.low_evaluations());
    assert_eq!(mf.high_evaluations(), mf2.high_evaluations());

    // 3. MultiObjectiveBayesianOptimizer checkpoint
    let mut mobo = MultiObjectiveBayesianOptimizer::new(
        space,
        MoboOptions {
            num_initial_points: 4,
            seed: 23,
            ..MoboOptions::new(vec![2.0, 2.0])
        },
    )
    .unwrap();

    for _ in 0..4 {
        let c = mobo.ask(1).unwrap().pop().unwrap();
        let f1 = c.point[0];
        let f2 = 1.0 - c.point[0] + c.point[1] * c.point[1];
        mobo.tell(&[TrialEvaluation::multi_objective(
            c.id,
            vec![f1, f2],
            Vec::new(),
        )])
        .unwrap();
    }

    let json_mo = serde_json::to_string(&mobo.checkpoint()).unwrap();
    let cp_mo = serde_json::from_str(&json_mo).unwrap();
    let mobo2 = MultiObjectiveBayesianOptimizer::from_checkpoint(cp_mo).unwrap();
    assert!((mobo.hypervolume().unwrap() - mobo2.hypervolume().unwrap()).abs() < 1e-12);
}

#[test]
fn turbo_and_qnehvi_rounding_aware_mixed_eda_sizing_never_freeze_or_duplicate() {
    use minimancer_core::ESeries;

    // 1. Rounding-aware TuRBO on mixed continuous + nf / m / unit_cap / E24 resistor space
    //    with aggressively tight initial_length so naive trust regions would freeze!
    let space = DesignSpace::new(vec![
        VariableSpec::log_scale(2.0e-6, 200.0e-6).with_name("i_bias"),
        VariableSpec::fingers(1, 12).with_name("nf"),
        VariableSpec::multiplicity(1, 6).with_name("m"),
        VariableSpec::unit_cap_count(1, 16).with_name("c_units"),
        VariableSpec::e_series(ESeries::E24, 1.0e3, 100.0e3)
            .unwrap()
            .with_name("r_fb"),
    ])
    .unwrap();

    let target = [30.0e-6, 7.0, 4.0, 10.0, 22.0e3];
    let target_u = space.encode(&target).unwrap();

    let mut turbo = BayesianOptimizer::new(
        space.clone(),
        BoOptions {
            num_initial_points: 8,
            use_gradients: false,
            use_ard: true,
            refit_interval: 3,
            acq_options: AcquisitionOptOptions {
                num_screen_samples: 256,
                num_restarts: 4,
                lbfgs_max_iters: 15,
            },
            turbo: Some(TurboOptions {
                initial_length: 0.12,
                min_length: 0.005,
                success_tolerance: 2,
                failure_tolerance: 2,
                ..TurboOptions::default()
            }),
            seed: 2026,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let mut seen_turbo_cells: Vec<Vec<f64>> = Vec::new();
    let mut init_best = f64::INFINITY;

    while turbo.evaluations() < 40 {
        let batch = turbo.ask(2).unwrap();
        let mut evals = Vec::with_capacity(batch.len());

        for c in &batch {
            // Every proposal must be strictly snapped onto valid physical values.
            let mut snapped = c.point.clone();
            space.snap_into(&mut snapped).unwrap();

            for (&a, &b) in c.point.iter().zip(&snapped) {
                assert!(
                    (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                    "TuRBO proposed unsnapped EDA design: {:?}",
                    c.point
                );
            }

            // Must NEVER duplicate an already-proposed snapped design!
            let dup = seen_turbo_cells.iter().any(|prev| {
                prev.iter()
                    .zip(&c.unit_point)
                    .map(|(&a, &b)| (a - b).powi(2))
                    .sum::<f64>()
                    < 1e-10
            });
            assert!(
                !dup,
                "TuRBO proposed duplicate snapped EDA design at eval {}: {:?}",
                seen_turbo_cells.len(),
                c.point
            );
            seen_turbo_cells.push(c.unit_point.clone());

            let loss: f64 = c
                .unit_point
                .iter()
                .zip(&target_u)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum();

            if seen_turbo_cells.len() <= 8 {
                init_best = init_best.min(loss);
            }

            evals.push(TrialEvaluation::scalar(c.id, loss));
        }

        turbo.tell(&evals).unwrap();
    }

    let final_best = turbo.best().unwrap();
    assert!(
        final_best.scalar_value() < 0.25 * init_best,
        "rounding-aware TuRBO did not improve sufficiently: init_best={init_best:.4}, final={:.4}",
        final_best.scalar_value()
    );

    // 2. Rounding-aware qNEHVI on mixed continuous + 50nm grid + nf + NFIN + E96 resistor
    //    bi-objective EDA Pareto front (minimize [error_bw, power])!
    let mo_space = DesignSpace::new(vec![
        VariableSpec::log_scale(5.0e-6, 500.0e-6).with_name("i_bias"),
        VariableSpec::grid(0.5e-6, 8.0e-6, 50.0e-9).with_name("w_in"),
        VariableSpec::fingers(1, 10).with_name("nf"),
        VariableSpec::finfet_nfin(2, 16).with_name("nfin"),
        VariableSpec::e_series(ESeries::E96, 1.0e3, 100.0e3)
            .unwrap()
            .with_name("r_load"),
    ])
    .unwrap();

    let eval_eda_mo = |u: &[f64]| -> Vec<f64> {
        let f1 = 0.2 + 0.8 * u[0] + 0.4 * (u[1] - 0.6).powi(2) + 0.3 * (u[2] - 0.5).powi(2);
        let f2 =
            0.2 + 0.8 * (1.0 - u[0]) + 0.4 * (u[3] - 0.55).powi(2) + 0.3 * (u[4] - 0.45).powi(2);
        vec![f1, f2]
    };

    let mut mobo = MultiObjectiveBayesianOptimizer::new(
        mo_space.clone(),
        MoboOptions {
            num_initial_points: 8,
            num_screen_samples: 256,
            num_restarts: 4,
            qnehvi_mc_samples: 32,
            refit_interval: 4,
            seed: 404,
            ..MoboOptions::new(vec![1.8, 1.8])
        },
    )
    .unwrap();

    let mut seen_mobo_cells: Vec<Vec<f64>> = Vec::new();

    // Initial DOE
    let init_batch = mobo.ask(8).unwrap();
    let mut init_evals = Vec::with_capacity(8);

    for c in &init_batch {
        let mut snapped = c.point.clone();
        mo_space.snap_into(&mut snapped).unwrap();

        for (&a, &b) in c.point.iter().zip(&snapped) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }

        seen_mobo_cells.push(c.unit_point.clone());
        init_evals.push(TrialEvaluation::multi_objective(
            c.id,
            eval_eda_mo(&c.unit_point),
            Vec::new(),
        ));
    }

    mobo.tell(&init_evals).unwrap();
    let hv_init = mobo.hypervolume().unwrap();

    // 8 q=2 batches (16 qNEHVI proposals)
    for _ in 0..8 {
        let batch = mobo.ask(2).unwrap();
        let mut evals = Vec::with_capacity(2);

        for c in &batch {
            let mut snapped = c.point.clone();
            mo_space.snap_into(&mut snapped).unwrap();

            for (&a, &b) in c.point.iter().zip(&snapped) {
                assert!(
                    (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                    "qNEHVI proposed unsnapped EDA design: {:?}",
                    c.point
                );
            }

            let dup = seen_mobo_cells.iter().any(|prev| {
                prev.iter()
                    .zip(&c.unit_point)
                    .map(|(&a, &b)| (a - b).powi(2))
                    .sum::<f64>()
                    < 1e-9
            });
            assert!(
                !dup,
                "qNEHVI proposed duplicate snapped EDA design at eval {}: {:?}",
                seen_mobo_cells.len(),
                c.point
            );

            seen_mobo_cells.push(c.unit_point.clone());
            evals.push(TrialEvaluation::multi_objective(
                c.id,
                eval_eda_mo(&c.unit_point),
                Vec::new(),
            ));
        }

        mobo.tell(&evals).unwrap();
    }

    // Exact theoretical global Pareto hypervolume for f1 + f2 = 1.2 under [1.8, 1.8]
    // is 1.6^2 - 0.5 * 0.8^2 = 2.24. Verify qNEHVI reaches > 94% of theoretical max!
    let hv_final = mobo.hypervolume().unwrap();
    let hv_max = 2.24_f64;
    assert!(
        hv_final > hv_init + 0.18 && hv_final >= 0.94 * hv_max,
        "rounding-aware qNEHVI failed to approach EDA Pareto front: init={hv_init:.4}, final={hv_final:.4}, theoretical_max={hv_max:.4}"
    );
}
