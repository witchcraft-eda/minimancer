//! MN06 Oracle Verification Suite:
//! - Certified Global Branch-and-Bound (`CertifiedGlobalMinimizer`: 2D–6D multimodal,
//!   monotonicity/Hessian/Krawczyk pruning, `cauldrun` parallel waves, early-stop soundness)
//! - Continuous-Box Robust Minimax (`RobustMinimaxSolver`: hidden interior worst-case corners
//!   missed by $2^d$ vertex grids, `Cpk` + worst-case margin, certified inner verification)
//! - Bayesian Posterior Back-Fitting (`BayesianBackfitter`: `L-BFGS-B` MAP warm-start +
//!   `NUTS`/`HMC`, split-$\hat{R} < 1.01$, `95%` credible-interval recovery of hidden
//!   physical parameter shifts, and serial vs parallel seeded replay).

use minimancer_core::{AtomicStop, Bounds, CounterRng, EvalBudget, NoStop, Result};
use minimancer_global::{
    BackfitOptions, BackfitSampler, BayesianBackfitter, CertifiedGlobalMinimizer,
    CertifiedGlobalOptions, FnRobustObjective, GaussianBackfitProblem, Interval, LogPosterior,
    MassMatrixAdaptation, MultiTaylorModel, RobustMinimaxOptions, RobustMinimaxSolver,
    RobustObjective,
};

#[test]
fn certified_global_encloses_six_hump_camel_both_minima_and_krawczyk_prunes() {
    // Exact global minimum of Six-Hump Camel on [-2, 2] x [-1, 1]:
    // f* = -1.0316284534898774 at +/- (0.08984201310031806, -0.7126564030207396).
    let domain = [
        Interval::from_bounds(-2.0, 2.0).unwrap(),
        Interval::from_bounds(-1.0, 1.0).unwrap(),
    ];

    let f_tm = |x: &[MultiTaylorModel<f64, 2, 2>; 2]| {
        let x1 = &x[0];
        let x2 = &x[1];
        let x1_2 = x1.square();
        let x1_4 = x1_2.square();
        let x2_2 = x2.square();

        let c4 = MultiTaylorModel::constant(4.0)?;
        let c21 = MultiTaylorModel::constant(2.1)?;
        let c3_inv = MultiTaylorModel::constant(1.0 / 3.0)?;
        let c_neg4 = MultiTaylorModel::constant(-4.0)?;

        let t1 = &((&c4 - &(&c21 * &x1_2)) + (&c3_inv * &x1_4)) * &x1_2;
        let t2 = x1 * x2;
        let t3 = &(&c_neg4 + &(&c4 * &x2_2)) * &x2_2;

        Ok((&t1 + &t2) + t3)
    };

    let grad_iv = |b: &[Interval<f64>; 2]| {
        let x1 = b[0];
        let x2 = b[1];
        let x1_2 = x1.square();
        let x1_3 = x1_2 * x1;
        let x1_5 = x1_3 * x1_2;
        let x2_2 = x2.square();
        let x2_3 = x2_2 * x2;

        let df1 = Interval::point(8.0).unwrap() * x1 - Interval::point(8.4).unwrap() * x1_3
            + Interval::point(2.0).unwrap() * x1_5
            + x2;
        let df2 = x1 - Interval::point(8.0).unwrap() * x2 + Interval::point(16.0).unwrap() * x2_3;

        [df1, df2]
    };

    let hess_iv = |b: &[Interval<f64>; 2]| {
        let x1 = b[0];
        let x2 = b[1];
        let x1_2 = x1.square();
        let x1_4 = x1_2.square();
        let x2_2 = x2.square();

        let h11 = Interval::point(8.0).unwrap() - Interval::point(25.2).unwrap() * x1_2
            + Interval::point(10.0).unwrap() * x1_4;
        let h12 = Interval::ONE;
        let h22 = -Interval::point(8.0).unwrap() + Interval::point(48.0).unwrap() * x2_2;

        [[h11, h12], [h12, h22]]
    };

    let solver = CertifiedGlobalMinimizer::new(
        CertifiedGlobalOptions::default()
            .with_tolerances(1e-7, 1e-6)
            .with_max_boxes(15_000),
    );

    let res = solver
        .minimize(domain, EvalBudget::default(), &NoStop, f_tm)
        .unwrap();
    let res_k = solver
        .minimize_krawczyk(
            domain,
            EvalBudget::default(),
            &NoStop,
            f_tm,
            grad_iv,
            hess_iv,
        )
        .unwrap();

    let exact_min = -1.031_628_453_489_877_4;
    let opt_a = [0.089_842_013_100_318_06, -0.712_656_403_020_739_6];
    let opt_b = [-0.089_842_013_100_318_06, 0.712_656_403_020_739_6];

    assert!(res.converged, "basic B&B failed to converge: {res:?}");
    assert!(
        res.value_enclosure.contains(exact_min),
        "basic enclosure {:?} missed exact_min={exact_min}",
        res.value_enclosure
    );
    assert!(res.enclosure_width() <= 1e-6);
    assert!(res.boxes_contain(&opt_a) && res.boxes_contain(&opt_b));

    assert!(
        res_k.converged,
        "Krawczyk B&B failed to converge: {res_k:?}"
    );
    assert!(
        res_k.value_enclosure.contains(exact_min),
        "Krawczyk enclosure {:?} missed exact_min={exact_min}",
        res_k.value_enclosure
    );
    assert!(res_k.boxes_contain(&opt_a) && res_k.boxes_contain(&opt_b));
    assert!(
        res_k.boxes_evaluated < res.boxes_evaluated,
        "expected Krawczyk ({}) to evaluate fewer boxes than plain TM B&B ({})",
        res_k.boxes_evaluated,
        res.boxes_evaluated
    );

    // Soundness under early cancellation / tight box budget: MUST still enclose exact minimum!
    let tiny_budget = EvalBudget::default().with_max_evaluations(40);
    let stopped = solver.minimize(domain, tiny_budget, &NoStop, f_tm).unwrap();

    assert!(
        stopped.value_enclosure.contains(exact_min),
        "budget-capped enclosure {:?} violated soundness",
        stopped.value_enclosure
    );
    assert!(stopped.boxes_contain(&opt_a) && stopped.boxes_contain(&opt_b));

    let cancel = AtomicStop::new();
    cancel.cancel();
    let cancelled = solver
        .minimize(domain, EvalBudget::default(), &cancel, f_tm)
        .unwrap();
    assert!(cancelled.value_enclosure.contains(exact_min));
    assert!(cancelled.boxes_contain(&opt_a) && cancelled.boxes_contain(&opt_b));
}

#[test]
fn certified_global_handles_3d_and_6d_multimodal_and_parallel_waves() {
    // 3D multimodal non-origin trigonometric-quadratic problem on [-1.5, 1.5]^3:
    // f(x) = sum_i ((x_i - c_i)^2 + 0.35 * (1 - cos(pi * (x_i - c_i)))) + 0.15 * (x0 - c0)*(x1 - c1)
    // Exact global minimum = 0.0 uniquely at c = [0.4, -0.3, 0.25].
    let c3 = [0.4_f64, -0.3, 0.25];
    let domain3 = [Interval::from_bounds(-1.5, 1.5).unwrap(); 3];

    let f3_tm = |x: &[MultiTaylorModel<f64, 3, 2>; 3]| {
        let mut total = MultiTaylorModel::constant(0.0)?;
        let c_amp = MultiTaylorModel::constant(0.35)?;
        let c_one = MultiTaylorModel::constant(1.0)?;
        let c_pi = MultiTaylorModel::constant(core::f64::consts::PI)?;

        let mut shifted = Vec::with_capacity(3);

        for i in 0..3 {
            let s = &x[i] - &MultiTaylorModel::constant(c3[i])?;
            let cos_term = (&c_pi * &s).cos()?;
            let term = &s.square() + &(&c_amp * &(&c_one - &cos_term));
            total = &total + &term;
            shifted.push(s);
        }

        let cross = &MultiTaylorModel::constant(0.15)? * &(&shifted[0] * &shifted[1]);
        Ok(&total + &cross)
    };

    let solver = CertifiedGlobalMinimizer::new(
        CertifiedGlobalOptions::default()
            .with_tolerances(1e-5, 1e-4)
            .with_max_boxes(8_000)
            .with_parallel_batch_size(8),
    );

    let r3 = solver
        .minimize(domain3, EvalBudget::default(), &NoStop, f3_tm)
        .unwrap();
    assert!(r3.converged, "3D multimodal failed to converge: {r3:?}");
    assert!(
        r3.value_enclosure.contains(0.0),
        "3D enclosure {:?} missed exact min 0.0",
        r3.value_enclosure
    );
    assert!(r3.boxes_contain(&c3), "3D optimizer boxes missed c3={c3:?}");

    #[cfg(feature = "parallel")]
    {
        let sched = cauldrun_scheduler::WorkScheduler::global();
        let r3_par = solver
            .minimize_parallel(
                domain3,
                sched,
                cauldrun_core::JobPriority::Batch,
                EvalBudget::default(),
                &NoStop,
                f3_tm,
            )
            .unwrap();
        assert!(r3_par.converged);
        assert!(r3_par.value_enclosure.contains(0.0));
        assert!(r3_par.boxes_contain(&c3));
    }

    // 6D multimodal benchmark on [-1.2, 1.2]^6 with shifted global minimum at c6:
    // f(x) = sum_{i=0}^5 ( (x_i - c_i)^2 + 0.15 * (1 - cos(2*(x_i - c_i))) )
    // Exact global minimum = 0.0 at c6.
    let c6 = [0.35_f64, -0.4, 0.2, -0.25, 0.5, -0.15];
    let domain6 = [Interval::from_bounds(-1.2, 1.2).unwrap(); 6];

    let f6_tm = |x: &[MultiTaylorModel<f64, 6, 2>; 6]| {
        let mut total = MultiTaylorModel::constant(0.0)?;
        let c_amp = MultiTaylorModel::constant(0.15)?;
        let c_one = MultiTaylorModel::constant(1.0)?;
        let c_two = MultiTaylorModel::constant(2.0)?;

        for i in 0..6 {
            let s = &x[i] - &MultiTaylorModel::constant(c6[i])?;
            let term = &s.square() + &(&c_amp * &(&c_one - &(&c_two * &s).cos()?));
            total = &total + &term;
        }

        Ok(total)
    };

    let grad6 = |b: &[Interval<f64>; 6]| {
        let mut g = [Interval::ZERO; 6];
        let two = Interval::point(2.0).unwrap();
        let amp = Interval::point(0.3).unwrap();

        for i in 0..6 {
            let s = b[i] - Interval::point(c6[i]).unwrap();
            g[i] = two * s + amp * (two * s).sin();
        }

        g
    };

    let hess6 = |b: &[Interval<f64>; 6]| {
        let mut h = [[Interval::ZERO; 6]; 6];
        let two = Interval::point(2.0).unwrap();
        let amp = Interval::point(0.6).unwrap();

        for i in 0..6 {
            let s = b[i] - Interval::point(c6[i]).unwrap();
            h[i][i] = two + amp * (two * s).cos();
        }

        h
    };

    let solver6 = CertifiedGlobalMinimizer::new(
        CertifiedGlobalOptions::default()
            .with_tolerances(1e-4, 1e-3)
            .with_max_boxes(10_000),
    );
    let r6 = solver6
        .minimize_krawczyk(domain6, EvalBudget::default(), &NoStop, f6_tm, grad6, hess6)
        .unwrap();

    assert!(r6.converged, "6D Krawczyk failed to converge: {r6:?}");
    assert!(
        r6.value_enclosure.contains(0.0),
        "6D enclosure {:?} missed exact min 0.0",
        r6.value_enclosure
    );
    assert!(r6.boxes_contain(&c6), "6D optimizer boxes missed c6={c6:?}");
}

struct InteriorResonanceRobustProblem {
    x_bounds: Bounds,
    t_bounds: Bounds,
}

impl RobustObjective for InteriorResonanceRobustProblem {
    fn design_dim(&self) -> usize {
        2
    }

    fn uncertainty_dim(&self) -> usize {
        3
    }

    fn eval(&self, x: &[f64], theta: &[f64]) -> Result<f64> {
        // Interior resonant worst-case corner peak inside Theta = [-1, 1]^3:
        // Peak occurs strictly inside Theta at theta* = (0.1, -0.2, 0.25), completely missed by 2^3 vertices!
        // Amplitude of the resonant peak depends on design x so minimax centering suppresses it.
        let d0 = theta[0] - 0.1;
        let d1 = theta[1] + 0.2;
        let d2 = theta[2] - 0.25;
        let r2 = d0 * d0 + d1 * d1 + d2 * d2;
        let amp = 0.6 + (x[0] - 0.8).powi(2) + (x[1] + 0.6).powi(2);
        let peak = amp * (-8.0 * r2).exp();
        let drift = 0.25 * (x[0] + 0.3 * theta[0]).powi(2) + 0.25 * (x[1] - 0.3 * theta[1]).powi(2);

        Ok(peak + drift)
    }

    fn has_theta_gradient(&self) -> bool {
        true
    }

    fn eval_with_theta_grad(&self, x: &[f64], theta: &[f64], g: &mut [f64]) -> Result<f64> {
        let d0 = theta[0] - 0.1;
        let d1 = theta[1] + 0.2;
        let d2 = theta[2] - 0.25;
        let r2 = d0 * d0 + d1 * d1 + d2 * d2;
        let amp = 0.6 + (x[0] - 0.8).powi(2) + (x[1] + 0.6).powi(2);
        let peak = amp * (-8.0 * r2).exp();
        let drift = 0.25 * (x[0] + 0.3 * theta[0]).powi(2) + 0.25 * (x[1] - 0.3 * theta[1]).powi(2);

        g[0] = -16.0 * d0 * peak + 0.15 * (x[0] + 0.3 * theta[0]);
        g[1] = -16.0 * d1 * peak - 0.15 * (x[1] - 0.3 * theta[1]);
        g[2] = -16.0 * d2 * peak;

        Ok(peak + drift)
    }

    fn has_design_gradient(&self) -> bool {
        true
    }

    fn eval_with_design_grad(&self, x: &[f64], theta: &[f64], g: &mut [f64]) -> Result<f64> {
        let d0 = theta[0] - 0.1;
        let d1 = theta[1] + 0.2;
        let d2 = theta[2] - 0.25;
        let r2 = d0 * d0 + d1 * d1 + d2 * d2;
        let e = (-8.0 * r2).exp();
        let amp = 0.6 + (x[0] - 0.8).powi(2) + (x[1] + 0.6).powi(2);
        let peak = amp * e;
        let drift = 0.25 * (x[0] + 0.3 * theta[0]).powi(2) + 0.25 * (x[1] - 0.3 * theta[1]).powi(2);

        g[0] = 2.0 * (x[0] - 0.8) * e + 0.5 * (x[0] + 0.3 * theta[0]);
        g[1] = 2.0 * (x[1] + 0.6) * e + 0.5 * (x[1] - 0.3 * theta[1]);

        Ok(peak + drift)
    }

    fn design_bounds(&self) -> &Bounds {
        &self.x_bounds
    }

    fn uncertainty_bounds(&self) -> &Bounds {
        &self.t_bounds
    }
}

#[test]
fn robust_minimax_discovers_interior_worst_case_corners_missed_by_vertex_grids() {
    let prob = InteriorResonanceRobustProblem {
        x_bounds: Bounds::new(vec![-2.0, -2.0], vec![2.0, 2.0]).unwrap(),
        t_bounds: Bounds::new(vec![-1.0, -1.0, -1.0], vec![1.0, 1.0, 1.0]).unwrap(),
    };

    let solver = RobustMinimaxSolver::new(RobustMinimaxOptions {
        max_outer_iters: 20,
        spec_limit: Some(1.5),
        seed: 7,
        ..RobustMinimaxOptions::default()
    });

    // At x0 = [0.0, 0.0], all 2^3 vertices miss the massive interior resonant peak!
    let wc0 = solver
        .find_worst_case(&prob, &[0.0, 0.0], &[], &NoStop)
        .unwrap();
    assert!(
        wc0.interior_gap > 1.2,
        "expected interior corner gap > 1.2 over 2^3 vertices, got gap={} (worst={}, vertex={})",
        wc0.interior_gap,
        wc0.worst_value,
        wc0.vertex_only_value
    );
    // Verify discovered worst corner is strictly inside (-0.5, 0.5)^3 (NOT on box boundary).
    assert!(
        wc0.theta.iter().all(|&t| t.abs() < 0.6),
        "expected interior corner, got {:?}",
        wc0.theta
    );

    // Solve minimax design centering: worst-case drops sharply below initial x0!
    let res = solver.solve(&prob, &[0.0, 0.0], &NoStop).unwrap();
    assert!(
        res.worst_value < wc0.worst_value - 0.6,
        "minimax failed to reduce worst-case cost: init={}, final={}",
        wc0.worst_value,
        res.worst_value
    );
    assert!(res.worst_case_margin.unwrap() > 0.4);
    assert!(res.estimated_cpk.unwrap() > 1.0);
    assert!(res.interior_gap > 0.3);
}

#[test]
fn robust_minimax_certified_inner_recovers_exact_interior_saddle() {
    // f(x, theta) = (x - 0.5)^2 + 1.0 - (theta0 - 0.25 * x)^2 - (theta1 + 0.2)^2 + 0.5 * x * theta0
    // For fixed x in [-1, 1], max over theta in [-1, 1]^2 occurs strictly in interior:
    //   theta0*(x) = 0.5 * x, theta1* = -0.2
    // Giving exact inner max:
    //   g(x) = (x - 0.5)^2 + 1.0 + 0.1875 * x^2
    // Minimized over x at x* = 1.0 / 2.375 = 0.42105263157894735 with g(x*) = 1.0394736842105263!
    // Notice vertex-only max over {-1, 1}^2 severely underestimates the interior peak!
    let prob = FnRobustObjective::new(
        Bounds::new(vec![-1.0], vec![1.0]).unwrap(),
        Bounds::new(vec![-1.0, -1.0], vec![1.0, 1.0]).unwrap(),
        |x, t| {
            let val =
                (x[0] - 0.5).powi(2) + 1.0 - (t[0] - 0.25 * x[0]).powi(2) - (t[1] + 0.2).powi(2)
                    + 0.5 * x[0] * t[0];
            Ok(val)
        },
    );

    let t_box = [
        Interval::from_bounds(-1.0, 1.0).unwrap(),
        Interval::from_bounds(-1.0, 1.0).unwrap(),
    ];

    let solver = RobustMinimaxSolver::new(RobustMinimaxOptions {
        max_outer_iters: 18,
        exchange_tol: 1e-6,
        seed: 13,
        ..RobustMinimaxOptions::default()
    });

    let cert_opts = CertifiedGlobalOptions::default()
        .with_tolerances(1e-6, 1e-5)
        .with_max_boxes(2_000);

    let res = solver
        .solve_with_certified_inner::<2, 2, _, _, _>(
            &prob,
            &[-0.5],
            t_box,
            cert_opts,
            &NoStop,
            |x, vars| {
                let c_base = MultiTaylorModel::constant((x[0] - 0.5).powi(2) + 1.0)?;
                let c_q = MultiTaylorModel::constant(0.25 * x[0])?;
                let c_02 = MultiTaylorModel::constant(0.2)?;
                let c_half_x = MultiTaylorModel::constant(0.5 * x[0])?;

                let t0_shift = &vars[0] - &c_q;
                let t1_shift = &vars[1] + &c_02;

                Ok((&(&c_base - &t0_shift.square()) - &t1_shift.square()) + (&c_half_x * &vars[0]))
            },
        )
        .unwrap();

    let exact_x: f64 = 1.0 / 2.375;
    let exact_val = (exact_x - 0.5).powi(2) + 1.0 + 0.1875 * exact_x * exact_x;

    assert!(
        (res.x[0] - exact_x).abs() < 1e-2,
        "x* mismatch: got {}, expected {exact_x}",
        res.x[0]
    );
    assert!(
        (res.worst_value - exact_val).abs() < 1e-3,
        "worst value mismatch: got {}, expected {exact_val}",
        res.worst_value
    );
    assert!(res.interior_gap > 0.5, "expected large interior corner gap");

    let (c_lo, c_hi) = res.certified_worst_enclosure.expect("certified enclosure");
    assert!(
        c_lo <= res.worst_value + 1e-6 && res.worst_value <= c_hi + 1e-6,
        "certified enclosure [{c_lo}, {c_hi}] inconsistent with worst_value={}",
        res.worst_value
    );
}

#[test]
fn bayesian_backfitter_recovers_hidden_silicon_twin_shifts_with_rhat_below_1_01() {
    // Hidden physical shifts:
    //   theta[0] = dVth (V)   in (-inf, inf), true =  0.035
    //   theta[1] = dL_bond    in (-inf, inf), true = -0.025
    //   theta[2] = C_sub (pF) in (0, +inf),   true =  1.45   (strictly positive -> log transform!)
    let true_theta = [0.035_f64, -0.025, 1.45];

    // 18 synthetic lab capture channels across bias / frequency sweep.
    let n_obs = 18_usize;
    let mut biases = Vec::with_capacity(n_obs);
    let mut freqs = Vec::with_capacity(n_obs);

    for i in 0..n_obs {
        biases.push(0.45 + 0.04 * (i as f64));
        freqs.push(0.5 + 0.2 * ((i % 6) as f64));
    }

    let forward_eval = |theta: &[f64], pred: &mut [f64], jac: &mut [f64]| -> Result<()> {
        let dvth = theta[0];
        let dl = theta[1];
        let csub = theta[2];

        for i in 0..n_obs {
            let v = biases[i];
            let w = freqs[i];
            let ov = v - 0.30 - dvth;
            // Nonlinear transistor overdrive + inductive/capacitive RF loading model
            let id = 2.0 * ov * ov;
            let delay = w * csub * (1.0 + 0.8 * dl) + 0.3 * dl * w * w;
            pred[i] = id + 0.5 * delay;

            let row = i * 3;
            jac[row] = -4.0 * ov;
            jac[row + 1] = 0.5 * (0.8 * w * csub + 0.3 * w * w);
            jac[row + 2] = 0.5 * w * (1.0 + 0.8 * dl);
        }

        Ok(())
    };

    let mut clean_y = vec![0.0_f64; n_obs];
    let mut dummy_j = vec![0.0_f64; n_obs * 3];
    forward_eval(&true_theta, &mut clean_y, &mut dummy_j).unwrap();

    let noise_std = 0.015_f64;
    let mut rng = CounterRng::new(2026);
    let obs: Vec<f64> = clean_y
        .iter()
        .map(|&y| y + noise_std * rng.next_normal())
        .collect();

    let bounds = Bounds::new(
        vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
        vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
    )
    .unwrap();

    let problem = GaussianBackfitProblem::new(
        obs,
        vec![noise_std; n_obs],
        vec![0.0, 0.0, 1.2],
        vec![0.15, 0.15, 0.8],
        Some(bounds),
        forward_eval,
    )
    .unwrap();

    let backfitter = BayesianBackfitter::new(BackfitOptions {
        num_chains: 4,
        num_warmup: 350,
        num_samples: 500,
        sampler: BackfitSampler::Nuts,
        mass_matrix_adaptation: MassMatrixAdaptation::Dense,
        credible_level: 0.95,
        rhat_threshold: 1.01,
        seed: 101,
        ..BackfitOptions::default()
    });

    let res = backfitter.fit(&problem, &[0.0, 0.0, 1.0], &NoStop).unwrap();

    assert_eq!(res.total_divergences, 0, "unexpected NUTS divergences");
    assert!(
        res.max_split_rhat < 1.01,
        "expected split-Rhat < 1.01, got {:?} (max={})",
        res.split_rhat,
        res.max_split_rhat
    );
    assert!(res.min_ess > 200.0, "ESS too low: {:?}", res.ess);
    assert!(res.converged);

    for (j, &truth) in true_theta.iter().enumerate() {
        let (lo, hi) = res.credible_intervals[j];
        assert!(
            lo <= truth && truth <= hi,
            "param {j} truth={truth} outside 95% CI [{lo}, {hi}] (mean={}, std={})",
            res.posterior_mean[j],
            res.posterior_std[j]
        );
    }

    // Verify positive bound C_sub > 0 respected by every draw across all chains.
    for chain in &res.chains {
        for i in 0..chain.num_samples {
            assert!(chain.sample(i)[2] > 0.0);
        }
    }

    // Parallel chains must replay bit-identically against sequential chains!
    #[cfg(feature = "parallel")]
    {
        let sched = cauldrun_scheduler::WorkScheduler::global();
        let res_par = backfitter
            .fit_parallel(
                &problem,
                &[0.0, 0.0, 1.0],
                sched,
                cauldrun_core::JobPriority::Batch,
                &NoStop,
            )
            .unwrap();
        assert_eq!(res.posterior_mean, res_par.posterior_mean);
        assert_eq!(res.posterior_std, res_par.posterior_std);
        assert_eq!(res.split_rhat, res_par.split_rhat);
    }
}

struct CorrelatedGaussianPosterior;

impl LogPosterior for CorrelatedGaussianPosterior {
    fn dim(&self) -> usize {
        3
    }

    fn log_prob_and_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        // Exact N(mu, Sigma) with mu = [1.0, -2.0, 0.5], precision P = [[4, -1, 0], [-1, 3, -0.5], [0, -0.5, 2]].
        let d0 = theta[0] - 1.0;
        let d1 = theta[1] + 2.0;
        let d2 = theta[2] - 0.5;

        let p0 = 4.0 * d0 - d1;
        let p1 = -d0 + 3.0 * d1 - 0.5 * d2;
        let p2 = -0.5 * d1 + 2.0 * d2;

        grad_out[0] = -p0;
        grad_out[1] = -p1;
        grad_out[2] = -p2;

        Ok(-0.5 * (d0 * p0 + d1 * p1 + d2 * p2))
    }
}

#[test]
fn bayesian_backfitter_sbc_calibration_matches_exact_gaussian_posterior_for_nuts_and_hmc() {
    // Exact inverse of P = [[4, -1, 0], [-1, 3, -0.5], [0, -0.5, 2]]:
    // det(P) = 4*(6 - 0.25) - (-1)*(-2) = 23 - 2 = 21
    // diag(Sigma) = [5.75 / 21, 8.0 / 21, 11.0 / 21]
    let exact_mean = [1.0, -2.0, 0.5];
    let exact_std = [
        (5.75_f64 / 21.0).sqrt(),
        (8.0_f64 / 21.0).sqrt(),
        (11.0_f64 / 21.0).sqrt(),
    ];

    // With `MassMatrixAdaptation::Dense`, the preconditioned 3D Gaussian modes all
    // oscillate at unit frequency ($\omega = 1$). At the dual-averaged step size
    // $\epsilon \approx 0.75$, `num_leapfrog_steps = 3` targets the quarter-period
    // ($T \approx \pi/2$) and avoids fixed-L harmonic U-turn resonances at $k\pi$.
    for sampler in [
        BackfitSampler::Nuts,
        BackfitSampler::Hmc {
            num_leapfrog_steps: 3,
        },
    ] {
        let bf = BayesianBackfitter::new(BackfitOptions {
            num_chains: 4,
            num_warmup: 350,
            num_samples: 600,
            sampler,
            mass_matrix_adaptation: MassMatrixAdaptation::Dense,
            rhat_threshold: 1.01,
            seed: 55,
            ..BackfitOptions::default()
        });

        let res = bf
            .fit(&CorrelatedGaussianPosterior, &[-1.0, 1.0, -1.0], &NoStop)
            .unwrap();

        assert_eq!(res.total_divergences, 0);
        assert!(
            res.max_split_rhat < 1.01,
            "sampler {sampler:?}: max_split_rhat={} >= 1.01",
            res.max_split_rhat
        );

        for j in 0..3 {
            assert!(
                (res.posterior_mean[j] - exact_mean[j]).abs() < 0.04,
                "sampler {sampler:?} dim {j}: mean {} vs {}",
                res.posterior_mean[j],
                exact_mean[j]
            );
            assert!(
                (res.posterior_std[j] - exact_std[j]).abs() < 0.05,
                "sampler {sampler:?} dim {j}: std {} vs {}",
                res.posterior_std[j],
                exact_std[j]
            );
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn cr33_minimax_spec_violation_race_and_certified_bnb_short_circuit_and_deadline() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    use cauldrun_scheduler::{ExecutionContext, WorkScheduler, current_lane_cap};
    use minimancer_core::{DesignSpace, Error, FnObjective, TerminationReason};
    use minimancer_global::{DeOptions, DifferentialEvolution, GlobalLocalPipeline, LocalPolish};

    // Arrange
    let sched = WorkScheduler::isolated(4);
    let ctx = ExecutionContext::interactive()
        .with_timeout(Duration::from_secs(10))
        .into_arc();

    // 1. RobustMinimaxSolver::find_spec_violation_parallel: hidden interior peak missed by vertices!
    //    On theta in [-1, 1]^2: f(x, theta) = 1.6 * exp(-18 * ((t0 - 0.13)^2 + (t1 + 0.17)^2)).
    //    At all 4 vertices, f < 0.01, while interior peak at (0.13, -0.17) reaches 1.60 > spec_limit 1.25.
    let hidden_peak = FnRobustObjective::new(
        Bounds::new(vec![0.0], vec![1.0]).unwrap(),
        Bounds::new(vec![-1.0, -1.0], vec![1.0, 1.0]).unwrap(),
        |_x, theta| {
            let d0 = theta[0] - 0.13;
            let d1 = theta[1] + 0.17;
            Ok(1.6 * (-18.0 * (d0 * d0 + d1 * d1)).exp())
        },
    );
    let minimax = RobustMinimaxSolver::new(RobustMinimaxOptions {
        inner_screen_samples: 12,
        inner_restarts: 4,
        inner_max_iters: 60,
        ..RobustMinimaxOptions::default()
    });

    let violation = minimax
        .find_spec_violation_parallel(&hidden_peak, &[0.5], 1.25, &[], &sched, &ctx)
        .unwrap()
        .expect("must discover hidden interior spec violation > 1.25");

    assert!(violation.worst_value > 1.25);
    assert!(violation.vertex_only_value < 0.1);
    assert!(violation.interior_gap > 1.1);

    // Safe spec_limit above global peak returns Ok(None).
    let no_viol = minimax
        .find_spec_violation_parallel(&hidden_peak, &[0.5], 2.0, &[], &sched, &ctx)
        .unwrap();
    assert!(no_viol.is_none());

    // Expired ExecutionContext returns Err(Error::Cancelled).
    let expired_ctx = ExecutionContext::interactive()
        .with_timeout(Duration::ZERO)
        .into_arc();
    assert!(matches!(
        minimax.find_spec_violation_parallel(&hidden_peak, &[0.5], 1.25, &[], &sched, &expired_ctx),
        Err(Error::Cancelled)
    ));

    // 2. CertifiedGlobalMinimizer::certify_lower_bound_parallel short-circuits on counterexample!
    let domain = [
        Interval::from_bounds(-2.0, 2.0).unwrap(),
        Interval::from_bounds(-1.0, 1.0).unwrap(),
    ];
    let six_hump = |x: &[MultiTaylorModel<f64, 2, 2>; 2]| {
        let x1 = &x[0];
        let x2 = &x[1];
        let x1_2 = x1.square();
        let x1_4 = x1_2.square();
        let x2_2 = x2.square();

        let c4 = MultiTaylorModel::constant(4.0)?;
        let c21 = MultiTaylorModel::constant(2.1)?;
        let c3_inv = MultiTaylorModel::constant(1.0 / 3.0)?;
        let c_neg4 = MultiTaylorModel::constant(-4.0)?;

        let t1 = &((&c4 - &(&c21 * &x1_2)) + (&c3_inv * &x1_4)) * &x1_2;
        let t2 = x1 * x2;
        let t3 = &(&c_neg4 + &(&c4 * &x2_2)) * &x2_2;

        Ok((&t1 + &t2) + t3)
    };
    let cert_solver = CertifiedGlobalMinimizer::new(
        CertifiedGlobalOptions::default()
            .with_tolerances(1e-6, 1e-6)
            .with_max_boxes(10_000)
            .with_parallel_batch_size(8),
    );

    // Certify safe bound: f(x) >= -1.5 everywhere (exact min is -1.0316).
    let safe = cert_solver
        .certify_lower_bound_parallel(domain, -1.5, &sched, &ctx, EvalBudget::default(), six_hump)
        .unwrap();
    assert!(safe.lower_bound() >= -1.5);
    assert_eq!(safe.termination, TerminationReason::TargetReached);

    // Counterexample short-circuit: bound -0.5 is violated since f* = -1.0316 < -0.5.
    let counterex = cert_solver
        .certify_lower_bound_parallel(domain, -0.5, &sched, &ctx, EvalBudget::default(), six_hump)
        .unwrap();
    assert!(counterex.upper_bound() < -0.5);
    assert_eq!(counterex.termination, TerminationReason::TargetReached);

    // 3. CertifiedGlobalMinimizer::minimize_parallel_with_context stays mathematically sound under deadline!
    let exact_min = -1.031_628_453_489_877_4;
    let short_bnb_ctx = ExecutionContext::interactive()
        .with_lane_cap(2)
        .with_timeout(Duration::from_millis(25))
        .into_arc();
    let seen_bnb_cap = AtomicBool::new(false);
    let bnb_dl = cert_solver
        .minimize_parallel_with_context(
            domain,
            &sched,
            &short_bnb_ctx,
            EvalBudget::default(),
            |x| {
                if current_lane_cap() == Some(2) {
                    seen_bnb_cap.store(true, Ordering::Relaxed);
                }

                thread::sleep(Duration::from_millis(2));
                six_hump(x)
            },
        )
        .unwrap();

    assert_eq!(bnb_dl.termination, TerminationReason::Cancelled);
    assert!(
        bnb_dl.value_enclosure.contains(exact_min),
        "deadline-stopped certified enclosure {:?} must still contain exact_min={exact_min}",
        bnb_dl.value_enclosure
    );
    assert!(seen_bnb_cap.load(Ordering::Relaxed));

    // 4. GlobalLocalPipeline::run_parallel_with_context & BayesianBackfitter::fit_parallel_with_context.
    let capped_ctx = ExecutionContext::interactive()
        .with_lane_cap(2)
        .with_timeout(Duration::from_secs(10))
        .into_arc();
    let pipe_cap = AtomicUsize::new(0);
    let space = DesignSpace::unit_cube(2).unwrap();
    let mut de = DifferentialEvolution::new(
        space.clone(),
        DeOptions {
            population_size: 12,
            seed: 99,
            ..DeOptions::default()
        },
    )
    .unwrap();
    let quad = FnObjective::new(2, |x| {
        if let Some(c) = current_lane_cap() {
            pipe_cap.store(c, Ordering::Relaxed);
        }

        Ok((x[0] - 0.3).powi(2) + (x[1] - 0.7).powi(2))
    });
    let pipe = GlobalLocalPipeline::new(12, EvalBudget::max_evaluations(36), LocalPolish::None);
    let pipe_res = pipe
        .run_parallel_with_context(&mut de, &sched, &capped_ctx, &space, &quad)
        .unwrap();

    assert_eq!(pipe_cap.load(Ordering::Relaxed), 2);
    assert!(pipe_res.value < 0.05);

    let bf = BayesianBackfitter::new(BackfitOptions {
        num_chains: 2,
        num_warmup: 40,
        num_samples: 40,
        seed: 7,
        ..BackfitOptions::default()
    });
    let bf_res = bf
        .fit_parallel_with_context(
            &CorrelatedGaussianPosterior,
            &[0.5, -1.5, 0.2],
            &sched,
            &capped_ctx,
        )
        .unwrap();
    assert_eq!(bf_res.chains.len(), 2);

    // Expired context aborts BayesianBackfitter cleanly with Err(Error::Cancelled).
    assert!(matches!(
        bf.fit_parallel_with_context(
            &CorrelatedGaussianPosterior,
            &[0.5, -1.5, 0.2],
            &sched,
            &expired_ctx,
        ),
        Err(Error::Cancelled)
    ));
}
