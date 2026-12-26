//! MN02 verification suite:
//! - `SHADE`/`L-SHADE` and active IPOP `CMA-ES` on multimodal BBOB benchmarks (Rastrigin, Ackley, Schwefel),
//! - `NSGA-II` recovering true ZDT1–ZDT4 and 3D DTLZ2 Pareto fronts within `< 1%` hypervolume error,
//! - Feasibility-first constrained `NSGA-II`,
//! - `GlobalLocalPipeline` and bit-identical seeded replay across 1 vs. 8 `cauldrun` threads.

#[cfg(feature = "serde")]
use minimancer_core::AskTellSolver;
#[cfg(feature = "parallel")]
use minimancer_core::FnObjective;
use minimancer_core::{
    DesignSpace, EvalBudget, NoStop, TrialEvaluation, VariableSpec, run_ask_tell_sync,
};
use minimancer_global::{
    CmaEs, CmaEsOptions, DeOptions, DeStrategy, DifferentialEvolution, Nsga2, Nsga2Options,
    hypervolume_indicator, r2_indicator,
};
#[cfg(feature = "parallel")]
use minimancer_global::{GlobalLocalPipeline, LocalPolish};
#[cfg(feature = "parallel")]
use minimancer_local::LbfgsBOptions;

fn rastrigin(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    10.0 * n
        + x.iter()
            .map(|&xi| xi * xi - 10.0 * (core::f64::consts::TAU * xi).cos())
            .sum::<f64>()
}

fn ackley(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let sum_sq: f64 = x.iter().map(|&xi| xi * xi).sum();
    let sum_cos: f64 = x
        .iter()
        .map(|&xi| (core::f64::consts::TAU * xi).cos())
        .sum();

    -20.0 * (-0.2 * (sum_sq / n).sqrt()).exp() - (sum_cos / n).exp() + 20.0 + core::f64::consts::E
}

fn schwefel(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    418.982_887_272_433_8 * n - x.iter().map(|&xi| xi * xi.abs().sqrt().sin()).sum::<f64>()
}

#[test]
fn shade_and_lshade_solve_multimodal_rastrigin_ackley_and_schwefel() {
    // 1. Shifted 5D Rastrigin (shift = 0.73 so center is NOT the optimum).
    let shift = 0.73;
    let space_r = DesignSpace::box_bounds(&[-5.12; 5], &[5.12; 5]).unwrap();
    let mut shade_r = DifferentialEvolution::new(
        space_r,
        DeOptions {
            strategy: DeStrategy::Shade,
            population_size: 40,
            seed: 101,
            ..DeOptions::default()
        },
    )
    .unwrap();
    let best_r = run_ask_tell_sync(
        &mut shade_r,
        40,
        EvalBudget::max_evaluations(12_000),
        &NoStop,
        |c| {
            let shifted: Vec<f64> = c.point.iter().map(|&v| v - shift).collect();
            TrialEvaluation::scalar(c.id, rastrigin(&shifted))
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best_r.scalar_value() < 1e-4,
        "SHADE shifted 5D Rastrigin failed: {}",
        best_r.scalar_value()
    );

    // 2. 10D Ackley via L-SHADE (shifted by -1.35).
    let space_a = DesignSpace::box_bounds(&[-15.0; 10], &[15.0; 10]).unwrap();
    let mut lshade_a = DifferentialEvolution::new(
        space_a,
        DeOptions {
            strategy: DeStrategy::LShade,
            population_size: 60,
            min_population_size: 10,
            lshade_max_evals: 15_000,
            seed: 202,
            ..DeOptions::default()
        },
    )
    .unwrap();
    let best_a = run_ask_tell_sync(
        &mut lshade_a,
        20,
        EvalBudget::max_evaluations(15_000),
        &NoStop,
        |c| {
            let shifted: Vec<f64> = c.point.iter().map(|&v| v + 1.35).collect();
            TrialEvaluation::scalar(c.id, ackley(&shifted))
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best_a.scalar_value() < 1e-4,
        "L-SHADE 10D Ackley failed: {}",
        best_a.scalar_value()
    );
    assert!(lshade_a.current_population_size() < 60);

    // 3. 5D Schwefel (notoriously deceptive global minimum at x_i = 420.968746).
    let space_s = DesignSpace::box_bounds(&[-500.0; 5], &[500.0; 5]).unwrap();
    let mut shade_s = DifferentialEvolution::new(
        space_s,
        DeOptions {
            strategy: DeStrategy::Shade,
            population_size: 50,
            seed: 303,
            ..DeOptions::default()
        },
    )
    .unwrap();
    let best_s = run_ask_tell_sync(
        &mut shade_s,
        50,
        EvalBudget::max_evaluations(15_000),
        &NoStop,
        |c| TrialEvaluation::scalar(c.id, schwefel(&c.point)),
    )
    .unwrap()
    .unwrap();

    assert!(
        best_s.scalar_value() < 1e-3,
        "SHADE 5D Schwefel failed: {}",
        best_s.scalar_value()
    );
}

#[test]
fn cmaes_ipop_solves_multimodal_rastrigin_ackley_and_ill_conditioned_ellipsoid() {
    // 1. 5D Shifted Rastrigin with active CMA-ES + IPOP restarts.
    let space_r = DesignSpace::box_bounds(&[-5.12; 5], &[5.12; 5]).unwrap();
    let mut cma_r = CmaEs::new(
        space_r,
        CmaEsOptions {
            initial_sigma: 0.3,
            population_size: 20,
            active_update: true,
            max_restarts: 6,
            seed: 77,
            ..CmaEsOptions::default()
        },
    )
    .unwrap();
    let best_r = run_ask_tell_sync(
        &mut cma_r,
        20,
        EvalBudget::max_evaluations(25_000),
        &NoStop,
        |c| {
            let shifted: Vec<f64> = c.point.iter().map(|&v| v - 0.65).collect();
            TrialEvaluation::scalar(c.id, rastrigin(&shifted))
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best_r.scalar_value() < 1e-3,
        "CMA-ES 5D Rastrigin failed: val={}",
        best_r.scalar_value()
    );

    // 2. 10D Shifted Ackley.
    let space_a = DesignSpace::box_bounds(&[-10.0; 10], &[10.0; 10]).unwrap();
    let mut cma_a = CmaEs::new(
        space_a,
        CmaEsOptions {
            initial_sigma: 0.28,
            population_size: 24,
            active_update: true,
            max_restarts: 3,
            seed: 88,
            ..CmaEsOptions::default()
        },
    )
    .unwrap();
    let best_a = run_ask_tell_sync(
        &mut cma_a,
        24,
        EvalBudget::max_evaluations(12_000),
        &NoStop,
        |c| {
            let shifted: Vec<f64> = c.point.iter().map(|&v| v + 1.1).collect();
            TrialEvaluation::scalar(c.id, ackley(&shifted))
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best_a.scalar_value() < 1e-5,
        "CMA-ES 10D Ackley failed: val={}",
        best_a.scalar_value()
    );

    // 3. 6D Ellipsoid with 10^6 condition number (tests covariance matrix learning!).
    let space_e = DesignSpace::box_bounds(&[-5.0; 6], &[5.0; 6]).unwrap();
    let mut cma_e = CmaEs::new(
        space_e,
        CmaEsOptions {
            initial_sigma: 0.25,
            active_update: true,
            seed: 99,
            ..CmaEsOptions::default()
        },
    )
    .unwrap();
    let best_e = run_ask_tell_sync(
        &mut cma_e,
        12,
        EvalBudget::max_evaluations(6_000),
        &NoStop,
        |c| {
            let val: f64 = c
                .point
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let w = 10.0_f64.powf(6.0 * (i as f64) / 5.0);
                    w * (x - 0.5).powi(2)
                })
                .sum();
            TrialEvaluation::scalar(c.id, val)
        },
    )
    .unwrap()
    .unwrap();

    assert!(
        best_e.scalar_value() < 1e-10,
        "CMA-ES 6D Ellipsoid failed: val={}",
        best_e.scalar_value()
    );
}

#[test]
fn nsga2_recovers_zdt1_to_zdt4_and_dtlz2_within_1_percent_hypervolume_error() {
    let ref_2d = [1.1_f64, 1.1];

    // Analytical hypervolumes above [1.1, 1.1]:
    // ZDT1: integral_0^1 (1.1 - (1 - sqrt(x))) dx + 0.1 * 1.1 = 0.1 + 2/3 + 0.11 = 0.8766666667.
    let hv_zdt1_true = 0.1 * 1.1 + (0.1 + 2.0 / 3.0);
    // ZDT2: integral_0^1 (1.1 - (1 - x^2)) dx + 0.1 * 1.1 = 0.1 + 1/3 + 0.11 = 0.5433333333.
    let hv_zdt2_true = 0.1 * 1.1 + (0.1 + 1.0 / 3.0);
    // ZDT3: high-resolution exact dense reference of the 5 disconnected Pareto segments.
    let zdt3_ref_pts: Vec<Vec<f64>> = (0..=4000)
        .map(|k| {
            let x = (k as f64) / 4000.0;
            let f1 = x;
            let f2 = 1.0 - x.sqrt() - x * (10.0 * core::f64::consts::PI * x).sin();
            vec![f1, f2]
        })
        .collect();
    let hv_zdt3_true = hypervolume_indicator(&zdt3_ref_pts, &[1.1, 1.1]).unwrap();

    // ZDT1 (n = 30)
    let space_30 = DesignSpace::unit_cube(30).unwrap();
    let mut nsga_zdt1 = Nsga2::new(
        space_30.clone(),
        Nsga2Options {
            num_objectives: 2,
            population_size: 100,
            seed: 11,
            ..Nsga2Options::default()
        },
    )
    .unwrap();
    let _ = run_ask_tell_sync(
        &mut nsga_zdt1,
        100,
        EvalBudget::max_iterations(250),
        &NoStop,
        |c| {
            let f1 = c.point[0];
            let g = 1.0 + 9.0 * c.point[1..].iter().sum::<f64>() / 29.0;
            let f2 = g * (1.0 - (f1 / g).sqrt());
            TrialEvaluation::multi_objective(c.id, vec![f1, f2], Vec::new())
        },
    )
    .unwrap();
    let hv_zdt1 = nsga_zdt1.hypervolume(&ref_2d).unwrap();
    let err_zdt1 = (hv_zdt1_true - hv_zdt1).abs() / hv_zdt1_true;
    assert!(
        err_zdt1 < 0.01,
        "ZDT1 HV error {:.4}% (got {hv_zdt1:.6}, true {hv_zdt1_true:.6})",
        err_zdt1 * 100.0
    );

    // ZDT2 (n = 30)
    let mut nsga_zdt2 = Nsga2::new(
        space_30.clone(),
        Nsga2Options {
            num_objectives: 2,
            population_size: 120,
            crossover_eta: 20.0,
            seed: 22,
            ..Nsga2Options::default()
        },
    )
    .unwrap();
    let _ = run_ask_tell_sync(
        &mut nsga_zdt2,
        120,
        EvalBudget::max_iterations(300),
        &NoStop,
        |c| {
            let f1 = c.point[0];
            let g = 1.0 + 9.0 * c.point[1..].iter().sum::<f64>() / 29.0;
            let f2 = g * (1.0 - (f1 / g).powi(2));
            TrialEvaluation::multi_objective(c.id, vec![f1, f2], Vec::new())
        },
    )
    .unwrap();
    let hv_zdt2 = nsga_zdt2.hypervolume(&ref_2d).unwrap();
    let err_zdt2 = (hv_zdt2_true - hv_zdt2).abs() / hv_zdt2_true;
    assert!(
        err_zdt2 < 0.01,
        "ZDT2 HV error {:.4}% (got {hv_zdt2:.6}, true {hv_zdt2_true:.6})",
        err_zdt2 * 100.0
    );

    // ZDT3 (n = 30, 5 disconnected Pareto segments)
    let mut nsga_zdt3 = Nsga2::new(
        space_30,
        Nsga2Options {
            num_objectives: 2,
            population_size: 120,
            seed: 33,
            ..Nsga2Options::default()
        },
    )
    .unwrap();
    let _ = run_ask_tell_sync(
        &mut nsga_zdt3,
        120,
        EvalBudget::max_iterations(260),
        &NoStop,
        |c| {
            let f1 = c.point[0];
            let g = 1.0 + 9.0 * c.point[1..].iter().sum::<f64>() / 29.0;
            let ratio = f1 / g;
            let f2 = g * (1.0 - ratio.sqrt() - ratio * (10.0 * core::f64::consts::PI * f1).sin());
            TrialEvaluation::multi_objective(c.id, vec![f1, f2], Vec::new())
        },
    )
    .unwrap();
    let hv_zdt3 = nsga_zdt3.hypervolume(&ref_2d).unwrap();
    let err_zdt3 = (hv_zdt3_true - hv_zdt3).abs() / hv_zdt3_true;
    assert!(
        err_zdt3 < 0.01,
        "ZDT3 HV error {:.4}% (got {hv_zdt3:.6}, true {hv_zdt3_true:.6})",
        err_zdt3 * 100.0
    );

    // ZDT4 (n = 10, x_0 in [0,1], x_1..9 in [-5,5], 21^9 local fronts!)
    let mut zdt4_vars = vec![VariableSpec::continuous(0.0, 1.0)];
    zdt4_vars.extend(std::iter::repeat_n(VariableSpec::continuous(-5.0, 5.0), 9));
    let space_zdt4 = DesignSpace::new(zdt4_vars).unwrap();
    let mut nsga_zdt4 = Nsga2::new(
        space_zdt4,
        Nsga2Options {
            num_objectives: 2,
            population_size: 120,
            crossover_eta: 15.0,
            mutation_eta: 20.0,
            seed: 44,
            ..Nsga2Options::default()
        },
    )
    .unwrap();
    let _ = run_ask_tell_sync(
        &mut nsga_zdt4,
        120,
        EvalBudget::max_iterations(450),
        &NoStop,
        |c| {
            let f1 = c.point[0];
            let sum: f64 = c.point[1..]
                .iter()
                .map(|&xi| xi * xi - 10.0 * (4.0 * core::f64::consts::PI * xi).cos())
                .sum();
            let g = 1.0 + 90.0 + sum;
            let f2 = g * (1.0 - (f1 / g).sqrt());
            TrialEvaluation::multi_objective(c.id, vec![f1, f2], Vec::new())
        },
    )
    .unwrap();
    let hv_zdt4 = nsga_zdt4.hypervolume(&ref_2d).unwrap();
    let err_zdt4 = (hv_zdt1_true - hv_zdt4).abs() / hv_zdt1_true;
    assert!(
        err_zdt4 < 0.01,
        "ZDT4 HV error {:.4}% (got {hv_zdt4:.6}, true {hv_zdt1_true:.6})",
        err_zdt4 * 100.0
    );

    // DTLZ2 (M = 3, n = 12, unit sphere octant; exact 3D HV above [2.0, 2.0, 2.0] = 2.0^3 - pi/6).
    let hv_dtlz2_true = 2.0_f64.powi(3) - core::f64::consts::PI / 6.0;
    let space_dtlz2 = DesignSpace::unit_cube(12).unwrap();
    let mut nsga_dtlz2 = Nsga2::new(
        space_dtlz2,
        Nsga2Options {
            num_objectives: 3,
            population_size: 160,
            max_archive_size: 1200,
            seed: 55,
            ..Nsga2Options::default()
        },
    )
    .unwrap();
    let _ = run_ask_tell_sync(
        &mut nsga_dtlz2,
        160,
        EvalBudget::max_iterations(250),
        &NoStop,
        |c| {
            let g: f64 = c.point[2..].iter().map(|&xi| (xi - 0.5).powi(2)).sum();
            let t0 = 0.5 * core::f64::consts::PI * c.point[0];
            let t1 = 0.5 * core::f64::consts::PI * c.point[1];
            let f1 = (1.0 + g) * t0.cos() * t1.cos();
            let f2 = (1.0 + g) * t0.cos() * t1.sin();
            let f3 = (1.0 + g) * t0.sin();
            TrialEvaluation::multi_objective(c.id, vec![f1, f2, f3], Vec::new())
        },
    )
    .unwrap();
    let hv_dtlz2 = nsga_dtlz2.hypervolume(&[2.0, 2.0, 2.0]).unwrap();
    let err_dtlz2 = (hv_dtlz2_true - hv_dtlz2).abs() / hv_dtlz2_true;
    assert!(
        err_dtlz2 < 0.01,
        "DTLZ2 3D HV error {:.4}% (got {hv_dtlz2:.6}, true {hv_dtlz2_true:.6})",
        err_dtlz2 * 100.0
    );

    // R2 indicator check on ZDT1 front (close to theoretical optimum).
    let r2_val = nsga_zdt1.r2(&[0.0, 0.0], 51).unwrap();
    assert!(r2_val < 0.25, "unexpected ZDT1 R2={r2_val}");

    // Direct standalone r2_indicator sanity check.
    let single_utopia = vec![vec![0.0, 0.0]];
    assert!(r2_indicator(&single_utopia, &[0.0, 0.0], 11).unwrap() == 0.0);
}

#[test]
fn nsga2_enforces_hard_constraint_feasibility_first_sorting() {
    // Minimize f1 = x0, f2 = x1 subject to hard constraint g(x) = 1.0 - (x0 + x1) <= 0 (x0 + x1 >= 1).
    let space = DesignSpace::unit_cube(2).unwrap();
    let mut nsga = Nsga2::new(
        space,
        Nsga2Options {
            num_objectives: 2,
            population_size: 48,
            seed: 123,
            ..Nsga2Options::default()
        },
    )
    .unwrap();

    let _ = run_ask_tell_sync(
        &mut nsga,
        48,
        EvalBudget::max_iterations(80),
        &NoStop,
        |c| {
            let g = 1.0 - (c.point[0] + c.point[1]);
            TrialEvaluation::multi_objective(c.id, vec![c.point[0], c.point[1]], vec![g])
        },
    )
    .unwrap();

    let front = nsga.pareto_front();
    assert!(front.len() >= 10);

    for ind in &front {
        assert!(ind.feasible, "infeasible point leaked into Pareto front");
        assert!(ind.point[0] + ind.point[1] >= 1.0 - 1e-12);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn global_local_pipeline_has_bit_identical_seeded_replay_across_1_vs_8_threads() {
    let space = DesignSpace::box_bounds(&[-5.12; 5], &[5.12; 5]).unwrap();
    let problem = FnObjective::new(5, |x| {
        let shifted: Vec<f64> = x.iter().map(|&v| v - 0.37).collect();
        Ok(rastrigin(&shifted))
    });
    let pipeline = GlobalLocalPipeline::new(
        40,
        EvalBudget::max_evaluations(8000),
        LocalPolish::LbfgsB(LbfgsBOptions {
            max_iterations: 100,
            grad_tol: 1e-10,
            ..LbfgsBOptions::default()
        }),
    );

    let mut de_sync = DifferentialEvolution::new(
        space.clone(),
        DeOptions {
            strategy: DeStrategy::Shade,
            population_size: 40,
            seed: 0xFACE_B00C,
            ..DeOptions::default()
        },
    )
    .unwrap();
    let res_sync = pipeline
        .run_sync(&mut de_sync, &space, &problem, &NoStop)
        .unwrap();

    let sched = cauldrun_scheduler::WorkScheduler::global();

    let res_1t = cauldrun_scheduler::with_lane_cap(1, || {
        let mut de_1 = DifferentialEvolution::new(
            space.clone(),
            DeOptions {
                strategy: DeStrategy::Shade,
                population_size: 40,
                seed: 0xFACE_B00C,
                ..DeOptions::default()
            },
        )
        .unwrap();
        pipeline
            .run_parallel(
                &mut de_1,
                sched,
                cauldrun_core::JobPriority::Batch,
                &space,
                &problem,
                &NoStop,
            )
            .unwrap()
    });

    let res_8t = cauldrun_scheduler::with_lane_cap(8, || {
        let mut de_8 = DifferentialEvolution::new(
            space.clone(),
            DeOptions {
                strategy: DeStrategy::Shade,
                population_size: 40,
                seed: 0xFACE_B00C,
                ..DeOptions::default()
            },
        )
        .unwrap();
        pipeline
            .run_parallel(
                &mut de_8,
                sched,
                cauldrun_core::JobPriority::Batch,
                &space,
                &problem,
                &NoStop,
            )
            .unwrap()
    });

    assert_eq!(res_sync.x, res_1t.x);
    assert_eq!(res_1t.x, res_8t.x);
    assert_eq!(res_1t.value.to_bits(), res_8t.value.to_bits());
    assert_eq!(res_1t.global_value.to_bits(), res_8t.global_value.to_bits());
    assert!(
        res_8t.value < 1e-10,
        "hybrid global-local polish failed to reach machine precision: val={}",
        res_8t.value
    );
}

#[cfg(feature = "serde")]
#[test]
fn global_solvers_checkpoint_roundtrip_cleanly() {
    let space = DesignSpace::unit_cube(4).unwrap();

    // DE checkpoint resume
    let mut de = DifferentialEvolution::new(space.clone(), DeOptions::default()).unwrap();
    let _ = run_ask_tell_sync(&mut de, 16, EvalBudget::max_evaluations(48), &NoStop, |c| {
        let v: f64 = c.point.iter().map(|&x| (x - 0.5).powi(2)).sum();
        TrialEvaluation::scalar(c.id, v)
    })
    .unwrap();
    let de_json = serde_json::to_string(&de.checkpoint()).unwrap();
    let mut de_resumed =
        DifferentialEvolution::from_checkpoint(serde_json::from_str(&de_json).unwrap()).unwrap();
    let de_b1 = de.ask(8).unwrap();
    let de_b2 = de_resumed.ask(8).unwrap();
    assert_eq!(de_b1.len(), de_b2.len());

    for (a, b) in de_b1.iter().zip(de_b2.iter()) {
        assert_eq!(a.id, b.id);

        for (&x, &y) in a.point.iter().zip(b.point.iter()) {
            assert!((x - y).abs() <= 4.0 * f64::EPSILON);
        }
    }

    // CMA-ES checkpoint resume
    let mut cma = CmaEs::new(space.clone(), CmaEsOptions::default()).unwrap();
    let _ = run_ask_tell_sync(&mut cma, 8, EvalBudget::max_evaluations(32), &NoStop, |c| {
        let v: f64 = c.point.iter().map(|&x| (x - 0.5).powi(2)).sum();
        TrialEvaluation::scalar(c.id, v)
    })
    .unwrap();
    let cma_json = serde_json::to_string(&cma.checkpoint()).unwrap();
    let mut cma_resumed = CmaEs::from_checkpoint(serde_json::from_str(&cma_json).unwrap()).unwrap();
    let b1 = cma.ask(4).unwrap();
    let b2 = cma_resumed.ask(4).unwrap();
    assert_eq!(b1.len(), b2.len());

    for (a, b) in b1.iter().zip(b2.iter()) {
        assert_eq!(a.id, b.id);

        for (&x, &y) in a.point.iter().zip(b.point.iter()) {
            assert!((x - y).abs() < 1e-14);
        }
    }

    // NSGA-II checkpoint resume
    let mut nsga = Nsga2::new(
        space,
        Nsga2Options {
            num_objectives: 2,
            population_size: 16,
            ..Nsga2Options::default()
        },
    )
    .unwrap();
    let _ = run_ask_tell_sync(&mut nsga, 16, EvalBudget::max_iterations(2), &NoStop, |c| {
        TrialEvaluation::multi_objective(c.id, vec![c.point[0], 1.0 - c.point[0]], Vec::new())
    })
    .unwrap();
    let nsga_json = serde_json::to_string(&nsga.checkpoint()).unwrap();
    let mut nsga_resumed =
        Nsga2::from_checkpoint(serde_json::from_str(&nsga_json).unwrap()).unwrap();
    let n_b1 = nsga.ask(6).unwrap();
    let n_b2 = nsga_resumed.ask(6).unwrap();
    assert_eq!(n_b1.len(), n_b2.len());

    for (a, b) in n_b1.iter().zip(n_b2.iter()) {
        assert_eq!(a.id, b.id);

        for (&x, &y) in a.point.iter().zip(b.point.iter()) {
            assert!((x - y).abs() <= 4.0 * f64::EPSILON);
        }
    }
}
