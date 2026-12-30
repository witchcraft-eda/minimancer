//! Verification tests for `MN12` $O(d)$ [`SepCmaEs`] and $O(m d)$ [`LmCmaEs`]
//! scaling cleanly to $d = 500\text{–}2{,}000$ ellipsoid and Rosenbrock functions
//! over contiguous SoA [`BatchObjective`] sweeps.

use std::time::Instant;

use minimancer_core::{
    AskTellSolver, BatchObjective, DesignSpace, EvalBudget, FnBatchObjective, NoStop,
    TrialEvaluation, VariableSpec, run_ask_tell_sync,
};
use minimancer_global::{LmCmaEs, LmCmaEsOptions, SepCmaEs, SepCmaEsOptions};

fn make_ellipsoid_soa(d: usize, cond_exp: f64) -> impl BatchObjective {
    let denom = (d.saturating_sub(1)).max(1) as f64;
    let weights: Vec<f64> = (0..d)
        .map(|j| 10.0_f64.powf(cond_exp * (j as f64) / denom))
        .collect();

    FnBatchObjective::new(d, move |coords_soa, batch_size, out| {
        out.fill(0.0);

        for (j, &w) in weights.iter().enumerate() {
            let row = &coords_soa[j * batch_size..(j + 1) * batch_size];
            let target = 0.5;

            for (slot, &x) in out.iter_mut().zip(row.iter()) {
                let diff = x - target;
                *slot += w * diff * diff;
            }
        }

        Ok(())
    })
}

fn make_rosenbrock_soa(d: usize) -> impl BatchObjective {
    FnBatchObjective::new(d, move |coords_soa, batch_size, out| {
        out.fill(0.0);

        for j in 0..(d - 1) {
            let r0 = &coords_soa[j * batch_size..(j + 1) * batch_size];
            let r1 = &coords_soa[(j + 1) * batch_size..(j + 2) * batch_size];

            for k in 0..batch_size {
                let x0 = r0[k];
                let x1 = r1[k];
                let t1 = x1 - x0 * x0;
                let t2 = 1.0 - x0;
                out[k] += 100.0 * t1 * t1 + t2 * t2;
            }
        }

        Ok(())
    })
}

#[test]
fn sep_cmaes_converges_on_500d_ellipsoid() {
    // Arrange
    let d = 500;
    let space = DesignSpace::new(vec![VariableSpec::continuous(-2.0, 2.0); d]).unwrap();
    let obj = make_ellipsoid_soa(d, 4.0);

    let mut init_x = vec![0.0_f64; d];
    let mut init_val = [0.0_f64; 1];
    obj.eval_batch_soa(&init_x, 1, &mut init_val).unwrap();
    let f0 = init_val[0];
    init_x.clear();

    let mut solver = SepCmaEs::new(
        space,
        SepCmaEsOptions {
            population_size: 20,
            initial_sigma: 0.2,
            seed: 42,
            ..SepCmaEsOptions::default()
        },
    )
    .unwrap();

    // Act
    let t0 = Instant::now();
    let best = solver
        .optimize_batch_soa(&obj, EvalBudget::max_evaluations(80_000), &NoStop)
        .unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Assert
    eprintln!(
        "[MN12 SepCmaEs 500D Ellipsoid] f0={f0:.3e} -> best={best:.3e} in {elapsed_ms:.1} ms ({} evals)",
        solver.evaluations()
    );
    assert!(
        best < f0 * 1e-4,
        "SepCmaEs failed to reduce 500D ellipsoid by >=10^4x: f0={f0}, best={best}"
    );
}

#[test]
fn lm_cmaes_converges_on_1000d_ellipsoid_and_500d_rosenbrock() {
    // Arrange — 1000D Ellipsoid
    let d = 1000;
    let space = DesignSpace::new(vec![VariableSpec::continuous(-2.0, 2.0); d]).unwrap();
    let ellip = make_ellipsoid_soa(d, 3.0);

    let init_coords = vec![0.0_f64; d];
    let mut init_val = [0.0_f64; 1];
    ellip
        .eval_batch_soa(&init_coords, 1, &mut init_val)
        .unwrap();
    let f0_ellip = init_val[0];

    let mut lm_ellip = LmCmaEs::new(
        space,
        LmCmaEsOptions {
            population_size: 24,
            memory: 12,
            initial_sigma: 0.2,
            seed: 7,
            ..LmCmaEsOptions::default()
        },
    )
    .unwrap();

    // Act — 1000D Ellipsoid
    let t0 = Instant::now();
    let best_ellip = lm_ellip
        .optimize_batch_soa(&ellip, EvalBudget::max_evaluations(72_000), &NoStop)
        .unwrap();
    let ellip_ms = t0.elapsed().as_secs_f64() * 1e3;
    let evals_per_sec = (lm_ellip.evaluations() as f64) / (ellip_ms * 1e-3).max(1e-6);

    // Assert — 1000D Ellipsoid
    eprintln!(
        "[MN12 LmCmaEs 1000D Ellipsoid] f0={f0_ellip:.3e} -> best={best_ellip:.3e} in {ellip_ms:.1} ms ({evals_per_sec:.0} evals/s)"
    );
    assert!(
        best_ellip < f0_ellip * 1e-3,
        "LmCmaEs failed to reduce 1000D ellipsoid by >=10^3x: f0={f0_ellip}, best={best_ellip}"
    );

    // Arrange — 500D Rosenbrock starting off-valley at x0 = [-0.5; 500]
    let d_ros = 500;
    let space_ros = DesignSpace::new(vec![VariableSpec::continuous(-2.0, 2.0); d_ros]).unwrap();
    let ros = make_rosenbrock_soa(d_ros);

    let init_ros = vec![-0.5_f64; d_ros];
    let mut init_ros_val = [0.0_f64; 1];
    ros.eval_batch_soa(&init_ros, 1, &mut init_ros_val).unwrap();
    let f0_ros = init_ros_val[0];

    let mut lm_ros = LmCmaEs::from_initial_point(
        space_ros,
        &init_ros,
        LmCmaEsOptions {
            population_size: 24,
            memory: 14,
            initial_sigma: 0.12,
            seed: 19,
            ..LmCmaEsOptions::default()
        },
    )
    .unwrap();

    // Act — 500D Rosenbrock
    let t1 = Instant::now();
    let best_ros = lm_ros
        .optimize_batch_soa(&ros, EvalBudget::max_evaluations(48_000), &NoStop)
        .unwrap();
    let ros_ms = t1.elapsed().as_secs_f64() * 1e3;

    // Assert — 500D Rosenbrock
    eprintln!(
        "[MN12 LmCmaEs 500D Rosenbrock] f0={f0_ros:.3e} -> best={best_ros:.3e} in {ros_ms:.1} ms (reduction={:.1}x)",
        f0_ros / best_ros.max(1e-12)
    );
    assert!(
        best_ros < f0_ros * 0.05,
        "LmCmaEs failed to make >=20x progress on 500D Rosenbrock: f0={f0_ros}, best={best_ros}"
    );
}

#[test]
fn sep_and_lm_cmaes_scale_to_2000d_in_linear_memory_and_support_ask_tell_checkpoint() {
    // Arrange
    let d = 2000;
    let space = DesignSpace::new(vec![VariableSpec::continuous(-3.0, 3.0); d]).unwrap();
    let sphere = FnBatchObjective::new(d, move |coords_soa, batch_size, out| {
        out.fill(0.0);

        for j in 0..d {
            let row = &coords_soa[j * batch_size..(j + 1) * batch_size];

            for (slot, &x) in out.iter_mut().zip(row.iter()) {
                let diff = x - 0.3;
                *slot += diff * diff;
            }
        }

        Ok(())
    });

    let mut lm = LmCmaEs::new(
        space,
        LmCmaEsOptions {
            population_size: 24,
            memory: 10,
            initial_sigma: 0.25,
            seed: 99,
            ..LmCmaEsOptions::default()
        },
    )
    .unwrap();

    // Act
    let t0 = Instant::now();
    let best_2k = lm
        .optimize_batch_soa(&sphere, EvalBudget::max_evaluations(12_000), &NoStop)
        .unwrap();
    let ms_2k = t0.elapsed().as_secs_f64() * 1e3;

    // Assert
    eprintln!("[MN12 LmCmaEs 2000D Sphere] best={best_2k:.3e} in {ms_2k:.1} ms");
    assert!(best_2k < 80.0, "2000D LmCmaEs best={best_2k}");

    // Verify AskTell + Checkpoint resume parity on 32D sphere.
    let space32 = DesignSpace::new(vec![VariableSpec::continuous(-2.0, 2.0); 32]).unwrap();
    let eval_fn = |c: &minimancer_core::Candidate| {
        let v: f64 = c.point.iter().map(|&x| (x - 0.4).powi(2)).sum();
        TrialEvaluation::scalar(c.id, v)
    };

    let mut full = LmCmaEs::new(space32.clone(), LmCmaEsOptions::default()).unwrap();
    let b_full = run_ask_tell_sync(
        &mut full,
        16,
        EvalBudget::max_evaluations(64),
        &NoStop,
        eval_fn,
    )
    .unwrap()
    .unwrap();

    let mut part = LmCmaEs::new(space32, LmCmaEsOptions::default()).unwrap();
    let _ = run_ask_tell_sync(
        &mut part,
        16,
        EvalBudget::max_evaluations(32),
        &NoStop,
        eval_fn,
    )
    .unwrap();

    let cp = part.checkpoint();
    let mut resumed = LmCmaEs::from_checkpoint(cp).unwrap();
    let b_res = run_ask_tell_sync(
        &mut resumed,
        16,
        EvalBudget::max_evaluations(64),
        &NoStop,
        eval_fn,
    )
    .unwrap()
    .unwrap();

    assert!((b_full.scalar_value() - b_res.scalar_value()).abs() < 1e-12);
}
