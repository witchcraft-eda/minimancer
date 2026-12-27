//! Verification of L-BFGS-B vs. Nelder–Mead scaling (`>= 10x` on 20-D smooth problems),
//! box-constrained active sets, SVD Gauss–Newton truncation, BOBYQA quadratic trust-region
//! interpolation, and central/complex-step derivative checking.

use broomstick_complex::Complex64;
use gemmstone_dense::Mat;
use minimancer_core::{Bounds, FnObjective, LeastSquaresResidual, NoStop, Objective, Result};
use minimancer_local::{
    Bobyqa, BobyqaOptions, DerivativeCheckOptions, DerivativeChecker, GaussNewtonOptions,
    GaussNewtonSolver, LbfgsB, LbfgsBOptions, NelderMead, NelderMeadOptions,
    compute_svd_regularized_step,
};

struct Smooth20D {
    n: usize,
    bounds: Option<Bounds>,
}

impl Objective for Smooth20D {
    fn dim(&self) -> usize {
        self.n
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut s = 0.0;

        for i in 0..self.n {
            let target = 0.5 + 0.05 * (i as f64);
            let w = 1.0 + 0.5 * (i as f64);
            let d = x[i] - target;
            s += w * d * d;

            if i + 1 < self.n {
                let c = x[i + 1] - x[i] - 0.05;
                s += 0.25 * c * c;
            }
        }

        Ok(s)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        g.fill(0.0);
        let mut s = 0.0;

        for i in 0..self.n {
            let target = 0.5 + 0.05 * (i as f64);
            let w = 1.0 + 0.5 * (i as f64);
            let d = x[i] - target;
            s += w * d * d;
            g[i] += 2.0 * w * d;

            if i + 1 < self.n {
                let c = x[i + 1] - x[i] - 0.05;
                s += 0.25 * c * c;
                g[i] -= 0.5 * c;
                g[i + 1] += 0.5 * c;
            }
        }

        Ok(s)
    }

    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

#[test]
fn lbfgsb_beats_nelder_mead_by_at_least_10x_evals_on_20d_smooth_problem() {
    let prob = Smooth20D {
        n: 20,
        bounds: None,
    };
    let x0 = vec![-2.0_f64; 20];

    let lbfgs = LbfgsB::new(LbfgsBOptions {
        memory: 10,
        max_iterations: 300,
        grad_tol: 1e-8,
        ..LbfgsBOptions::default()
    });
    let res_lbfgs = lbfgs.solve(&prob, &x0, &NoStop).unwrap();

    let nm = NelderMead::new(NelderMeadOptions {
        max_iterations: 15_000,
        max_evaluations: 20_000,
        x_tol: 1e-6,
        f_tol: 1e-8,
        adaptive: true,
        ..NelderMeadOptions::default()
    });
    let res_nm = nm.solve(&prob, &x0, &NoStop).unwrap();

    assert!(res_lbfgs.value < 1e-12, "lbfgs val={}", res_lbfgs.value);
    assert!(res_nm.value < 1e-4, "nm val={}", res_nm.value);
    assert!(
        res_nm.evaluations >= 10 * res_lbfgs.evaluations,
        "expected >= 10x speedup: lbfgs evals={}, nm evals={}",
        res_lbfgs.evaluations,
        res_nm.evaluations
    );
}

struct BoxQuad {
    target: [f64; 4],
    bounds: Bounds,
}

impl Objective for BoxQuad {
    fn dim(&self) -> usize {
        4
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        Ok((0..4)
            .map(|i| (i as f64 + 1.0) * (x[i] - self.target[i]).powi(2))
            .sum())
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        for i in 0..4 {
            g[i] = 2.0 * (i as f64 + 1.0) * (x[i] - self.target[i]);
        }

        self.eval(x)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

struct RosenRes;

impl LeastSquaresResidual for RosenRes {
    fn dim(&self) -> usize {
        2
    }
    fn num_residuals(&self) -> usize {
        2
    }
    fn eval_residuals(&self, x: &[f64], r: &mut [f64]) -> Result<()> {
        r[0] = 10.0 * (x[1] - x[0] * x[0]);
        r[1] = 1.0 - x[0];
        Ok(())
    }
}

struct RosenJac;

impl LeastSquaresResidual for RosenJac {
    fn dim(&self) -> usize {
        2
    }
    fn num_residuals(&self) -> usize {
        2
    }
    fn eval_residuals(&self, x: &[f64], r: &mut [f64]) -> Result<()> {
        r[0] = 10.0 * (x[1] - x[0] * x[0]);
        r[1] = 1.0 - x[0];
        Ok(())
    }
    fn has_jacobian(&self) -> bool {
        true
    }
    fn eval_jacobian(&self, x: &[f64], j: &mut [f64]) -> Result<()> {
        j[0] = -20.0 * x[0];
        j[1] = 10.0;
        j[2] = -1.0;
        j[3] = 0.0;
        Ok(())
    }
}

#[test]
fn lbfgsb_identifies_exact_active_box_bounds() {
    let bounds = Bounds::new(vec![0.2, -1.0, 0.5, -2.0], vec![0.4, 0.3, 2.0, 0.1]).unwrap();
    // Unconstrained minimizer would be [0.0, 1.0, 1.0, -5.0]; active bounds clip coords 0, 1, 3!
    let target = [0.0, 1.0, 1.0, -5.0];
    let expected = [0.2, 0.3, 1.0, -2.0];

    let prob = BoxQuad { target, bounds };
    let solver = LbfgsB::new(LbfgsBOptions::default());
    let res = solver.solve(&prob, &[0.3, 0.0, 1.8, 0.0], &NoStop).unwrap();

    assert!(res.grad_norm < 1e-8);

    for (a, b) in res.x.iter().zip(expected.iter()) {
        assert!(
            (a - b).abs() < 1e-8,
            "got {:?}, expected {:?}",
            res.x,
            expected
        );
    }
}

#[test]
fn svd_regularized_step_and_gauss_newton_handle_collinear_jacobians() {
    let j = Mat::<f64>::from_fn(3, 4, |r, c| match (r, c) {
        (0, 0) => 2.0,
        (0, 1) => 2.0,
        (1, 0) => 0.5,
        (1, 1) => 0.5,
        (1, 2) => 3.0,
        (2, 3) => 1.0e-9,
        _ => 0.0,
    });
    let rhs = [0.16_f64, -0.12, 1.0];

    let (step, info) = compute_svd_regularized_step(j.view(), &rhs, 1e-3, 0.08)
        .unwrap()
        .expect("valid SVD step");

    assert_eq!(info.rank, 2);
    assert!((step[0] - step[1]).abs() < 1e-12);
    assert!(step[3].abs() < 1e-12);

    for &s in &step {
        assert!(s.abs() <= 0.08 + 1e-12);
    }

    let r0 = 2.0 * step[0] + 2.0 * step[1];
    let r1 = 0.5 * step[0] + 0.5 * step[1] + 3.0 * step[2];
    assert!((r0 - rhs[0]).abs() < 1e-10);
    assert!((r1 - rhs[1]).abs() < 1e-10);

    // Solve Rosenbrock via GaussNewtonSolver.
    let gn = GaussNewtonSolver::new(GaussNewtonOptions::default());
    let res = gn.solve(&RosenRes, &[-1.2, 1.0], &NoStop).unwrap();

    assert!(res.value < 1e-20, "gn value={}", res.value);
    assert!((res.x[0] - 1.0).abs() < 1e-9);
    assert!((res.x[1] - 1.0).abs() < 1e-9);
}

#[test]
fn bobyqa_solves_smooth_and_box_constrained_derivative_free_problems() {
    let rosen = FnObjective::new(2, |x| {
        let a = x[1] - x[0] * x[0];
        let b = 1.0 - x[0];
        Ok(100.0 * a * a + b * b)
    });

    let bobyqa = Bobyqa::new(BobyqaOptions {
        rho_beg: 0.5,
        rho_end: 1e-7,
        max_evaluations: 1500,
        max_iterations: 1000,
        ..BobyqaOptions::default()
    });
    let res_rosen = bobyqa.solve(&rosen, &[-1.2, 1.0], &NoStop).unwrap();

    assert!(
        res_rosen.value < 1e-6,
        "bobyqa rosenbrock value={}, x={:?}, evals={}",
        res_rosen.value,
        res_rosen.x,
        res_rosen.evaluations
    );

    // Box-constrained 4D rotated quadratic where solution lies on boundary.
    let bounds = Bounds::new(vec![0.0, -1.0, 0.25, -2.0], vec![0.5, 2.0, 2.0, 0.0]).unwrap();
    let box_quad = FnObjective::new(4, |x| {
        let d0 = x[0] - 1.2;
        let d1 = x[1] - 0.5;
        let d2 = x[2] - 0.75;
        let d3 = x[3] - 0.4;
        Ok(2.0 * d0 * d0 + d1 * d1 + 3.0 * d2 * d2 + d3 * d3 + 0.2 * d1 * d2)
    })
    .with_bounds(bounds);

    let res_box = bobyqa
        .solve(&box_quad, &[0.2, 0.0, 1.0, -0.5], &NoStop)
        .unwrap();

    assert!((res_box.x[0] - 0.5).abs() < 1e-4, "x={:?}", res_box.x);
    assert!((res_box.x[3] - 0.0).abs() < 1e-4, "x={:?}", res_box.x);
    assert!(
        res_box.x[1] > 0.3 && res_box.x[1] < 0.7,
        "x={:?}",
        res_box.x
    );
    assert!(
        res_box.x[2] > 0.65 && res_box.x[2] < 0.85,
        "x={:?}",
        res_box.x
    );
}

#[test]
fn derivative_checker_verifies_central_fd_complex_step_and_jacobians() {
    let prob = Smooth20D { n: 5, bounds: None };
    let x = [0.3, -0.7, 1.2, 0.1, -0.4];

    let checker = DerivativeChecker::new(DerivativeCheckOptions::default());
    let rep_fd = checker.check_objective_gradient(&prob, &x).unwrap();
    assert!(rep_fd.passed, "FD check failed: {rep_fd:?}");
    assert!(rep_fd.max_abs_error < 1e-8);

    // Complex-step check against analytic gradient of f(x) = exp(x0 * x1) + sin(x2).
    let pt = [0.7_f64, -0.4, 1.1];
    let analytic = [
        pt[1] * (pt[0] * pt[1]).exp(),
        pt[0] * (pt[0] * pt[1]).exp(),
        pt[2].cos(),
    ];
    let rep_cs = checker
        .check_complex_step_gradient(
            |z: &[Complex64]| (z[0] * z[1]).exp() + z[2].sin(),
            &pt,
            &analytic,
        )
        .unwrap();

    assert!(rep_cs.passed, "complex-step failed: {rep_cs:?}");
    assert!(rep_cs.max_abs_error < 1e-14);

    // Deliberate gradient error must be flagged as failed.
    let bad_grad = [analytic[0] + 1e-2, analytic[1], analytic[2]];
    let rep_bad = checker
        .check_complex_step_gradient(
            |z: &[Complex64]| (z[0] * z[1]).exp() + z[2].sin(),
            &pt,
            &bad_grad,
        )
        .unwrap();
    assert!(!rep_bad.passed);
    assert_eq!(rep_bad.worst_entry, (0, 0));

    // Jacobian check on Rosenbrock residual.
    let rep_jac = checker.check_jacobian(&RosenJac, &[-0.8, 1.3]).unwrap();
    assert!(rep_jac.passed, "Jacobian check failed: {rep_jac:?}");
}

#[test]
fn bobyqa_solve_in_space_optimizes_mixed_integer_and_e96_eda_sizing() {
    use minimancer_core::{DesignSpace, ESeries, VariableSpec};
    use std::cell::RefCell;

    // 5-var mixed analog OTA sizing domain:
    //   x[0] = I_bias (LogScale continuous, 1 uA .. 1 mA)
    //   x[1] = W_in   (50 nm manufacturing grid, 0.5 um .. 10 um)
    //   x[2] = nf     (transistor finger count, 1..=16)
    //   x[3] = NFIN   (FinFET fin count, 2..=24)
    //   x[4] = R_load (IEC E96 1% resistor, 1 kOhm .. 100 kOhm)
    let space = DesignSpace::new(vec![
        VariableSpec::log_scale(1.0e-6, 1.0e-3).with_name("i_bias"),
        VariableSpec::grid(0.5e-6, 10.0e-6, 50.0e-9).with_name("w_in"),
        VariableSpec::fingers(1, 16).with_name("nf"),
        VariableSpec::finfet_nfin(2, 24).with_name("nfin"),
        VariableSpec::e_series(ESeries::E96, 1.0e3, 100.0e3)
            .unwrap()
            .with_name("r_load"),
    ])
    .unwrap();

    let target = [25.0e-6, 4.25e-6, 8.0, 11.0, 14.7e3];
    let target_u = space.encode(&target).unwrap();
    let seen_invalid = RefCell::new(false);

    // Coupled mixed-integer quadratic-like OTA FoM loss minimized uniquely at `target`.
    let problem = FnObjective::new(5, |x: &[f64]| {
        // Verify every single trial evaluation handed to the simulator is 100% snapped!
        let mut snapped = x.to_vec();
        space.snap_into(&mut snapped).unwrap();

        for (&a, &b) in x.iter().zip(&snapped) {
            if (a - b).abs() > 1e-12 * b.abs().max(1.0) {
                *seen_invalid.borrow_mut() = true;
            }
        }

        let u = space.encode(x).unwrap();
        let d0 = u[0] - target_u[0];
        let d1 = u[1] - target_u[1];
        let d2 = u[2] - target_u[2];
        let d3 = u[3] - target_u[3];
        let d4 = u[4] - target_u[4];

        // Include cross-coupling between I_bias, nf, NFIN, and R_load.
        Ok(4.0 * d0 * d0
            + 3.0 * d1 * d1
            + 5.0 * d2 * d2
            + 4.5 * d3 * d3
            + 3.5 * d4 * d4
            + 1.2 * d0 * d2
            - 0.8 * d1 * d4
            + 0.6 * d2 * d3)
    });

    let x0 = [180.0e-6, 1.2e-6, 2.0, 4.0, 3.01e3];
    let bobyqa = Bobyqa::new(BobyqaOptions {
        rho_beg: 0.25,
        rho_end: 1e-5,
        max_evaluations: 400,
        ..BobyqaOptions::default()
    });

    let res = bobyqa
        .solve_in_space(&space, &problem, &x0, &NoStop)
        .unwrap();

    assert!(
        !*seen_invalid.borrow(),
        "Bobyqa::solve_in_space passed an unsnapped/off-grid point to the simulator!"
    );
    assert!(
        res.value < 1e-4,
        "Bobyqa::solve_in_space failed to converge on mixed EDA sizing: val={}, x={:?}",
        res.value,
        res.x
    );
    assert!(
        (res.x[0] - target[0]).abs() / target[0] < 0.02,
        "I_bias={:?}",
        res.x
    );
    assert!((res.x[1] - target[1]).abs() <= 50.1e-9, "W_in={:?}", res.x);
    assert_eq!(res.x[2], 8.0, "nf={:?}", res.x);
    assert_eq!(res.x[3], 11.0, "NFIN={:?}", res.x);
    assert!(
        (res.x[4] - 14.7e3).abs() < 1e-6,
        "R_load should snap to exact E96 14.7k: got {}",
        res.x[4]
    );
}
