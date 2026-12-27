//! Canonical JSON performance scorecard generator for `minimancer` tier-1
//! solver workloads (Phase 1 & Phase 2).
//!
//! Run with:
//! `cargo run --release --example scorecard`

use std::time::Instant;

use minimancer::{
    ActiveHighSigmaEstimator, AskTellSolver, BackfitOptions, BackfitSampler, BayesianBackfitter,
    Bobyqa, BobyqaOptions, Bounds, CertifiedGlobalMinimizer, CertifiedGlobalOptions,
    ConstrainedProblem, CounterRng, DeOptions, DeStrategy, DesignSpace, DifferentialEvolution,
    ESeries, EvalBudget, FnObjective, FnRobustObjective, GpKernel, HighSigmaMethod,
    HighSigmaOptions, InteriorPointOptions, InteriorPointSolver, Interval, LbfgsB, LbfgsBOptions,
    LmOptions, LmSolver, LogPosterior, MassMatrixAdaptation, MultiTaylorModel, NoStop, NystromGp,
    NystromGpOptions, NystromSketchKind, NystromSolveMode, Objective, Result, RobustMinimaxOptions,
    RobustMinimaxSolver, SparseConstrainedProblem, SparseEntry, TrialEvaluation, VariableSpec,
    run_ask_tell_sync,
};

struct Rosenbrock20;

impl Objective for Rosenbrock20 {
    fn dim(&self) -> usize {
        20
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut s = 0.0;

        for i in 0..19 {
            let a = x[i + 1] - x[i] * x[i];
            let b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
        }

        Ok(s)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        g.fill(0.0);
        let mut s = 0.0;

        for i in 0..19 {
            let a = x[i + 1] - x[i] * x[i];
            let b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
            g[i] += -400.0 * x[i] * a - 2.0 * b;
            g[i + 1] += 200.0 * a;
        }

        Ok(s)
    }
}

struct Sparse5000 {
    n: usize,
    m_h: usize,
    m_g: usize,
    targets: Vec<f64>,
    eq_rhs: Vec<f64>,
    bounds: Bounds,
    jac_pat: Vec<SparseEntry>,
    hess_pat: Vec<SparseEntry>,
}

impl Sparse5000 {
    fn new(n: usize) -> Self {
        let m_h = n / 2;
        let m_g = n / 5;
        let targets = (0..n)
            .map(|i| {
                let w = 0.2 * ((i as f64) * 0.013).sin();
                if i % 2 == 0 { 0.95 + w } else { 0.05 + w }
            })
            .collect();
        let eq_rhs = (0..m_h)
            .map(|k| 1.0 + 0.2 * ((k as f64) * 0.021).cos())
            .collect();
        let bounds = Bounds::new(vec![0.15; n], vec![0.80; n]).unwrap();
        let mut jac_pat = Vec::with_capacity(2 * (m_h + m_g));

        for k in 0..m_h {
            jac_pat.push(SparseEntry::new(k, 2 * k));
            jac_pat.push(SparseEntry::new(k, 2 * k + 1));
        }

        for j in 0..m_g {
            jac_pat.push(SparseEntry::new(m_h + j, 5 * j));
            jac_pat.push(SparseEntry::new(m_h + j, 5 * j + 1));
        }

        let mut hess_pat = Vec::with_capacity(2 * n - 1);

        for i in 0..n {
            hess_pat.push(SparseEntry::new(i, i));

            if i > 0 {
                hess_pat.push(SparseEntry::new(i, i - 1));
            }
        }

        Self {
            n,
            m_h,
            m_g,
            targets,
            eq_rhs,
            bounds,
            jac_pat,
            hess_pat,
        }
    }
}

impl SparseConstrainedProblem for Sparse5000 {
    fn dim(&self) -> usize {
        self.n
    }

    fn num_inequalities(&self) -> usize {
        self.m_g
    }

    fn num_equalities(&self) -> usize {
        self.m_h
    }

    fn jacobian_pattern(&self) -> &[SparseEntry] {
        &self.jac_pat
    }

    fn hessian_lower_pattern(&self) -> &[SparseEntry] {
        &self.hess_pat
    }

    fn eval_objective_and_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        let mut f = 0.0;

        for i in 0..self.n {
            let d = x[i] - self.targets[i];
            let x2 = x[i] * x[i];
            f += 0.5 * d * d + 0.01 * x2 * x2;
            g[i] = d + 0.04 * x[i] * x2;
        }

        for i in 1..self.n {
            let diff = x[i] - x[i - 1];
            f += 0.05 * diff * diff;
            g[i] += 0.1 * diff;
            g[i - 1] -= 0.1 * diff;
        }

        Ok(f)
    }

    fn eval_constraints(&self, x: &[f64], h: &mut [f64], g: &mut [f64]) -> Result<()> {
        for k in 0..self.m_h {
            let x0 = x[2 * k];
            h[k] = x0 + x[2 * k + 1] + 0.05 * x0 * x0 - self.eq_rhs[k];
        }

        for j in 0..self.m_g {
            g[j] = x[5 * j] - 0.5 * x[5 * j + 1] - 0.15;
        }

        Ok(())
    }

    fn eval_jacobian_values(&self, x: &[f64], v: &mut [f64]) -> Result<()> {
        let mut idx = 0;

        for k in 0..self.m_h {
            v[idx] = 1.0 + 0.1 * x[2 * k];
            v[idx + 1] = 1.0;
            idx += 2;
        }

        for _ in 0..self.m_g {
            v[idx] = 1.0;
            v[idx + 1] = -0.5;
            idx += 2;
        }

        Ok(())
    }

    fn eval_hessian_values(
        &self,
        x: &[f64],
        obj_f: f64,
        lh: &[f64],
        _lg: &[f64],
        v: &mut [f64],
    ) -> Result<()> {
        let mut idx = 0;

        for (i, &xi) in x.iter().enumerate().take(self.n) {
            let mut diag = obj_f * (1.0 + 0.12 * xi * xi);

            if i > 0 {
                diag += 0.1 * obj_f;
            }

            if i + 1 < self.n {
                diag += 0.1 * obj_f;
            }

            if i % 2 == 0 && i / 2 < self.m_h {
                diag += 0.1 * lh[i / 2];
            }

            v[idx] = diag;
            idx += 1;

            if i > 0 {
                v[idx] = -0.1 * obj_f;
                idx += 1;
            }
        }

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

struct Hs71;

impl ConstrainedProblem for Hs71 {
    fn dim(&self) -> usize {
        4
    }

    fn num_inequalities(&self) -> usize {
        1
    }

    fn num_equalities(&self) -> usize {
        1
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    }

    fn eval_inequalities(&self, x: &[f64], g: &mut [f64]) -> Result<()> {
        g[0] = 25.0 - x[0] * x[1] * x[2] * x[3];
        Ok(())
    }

    fn eval_equalities(&self, x: &[f64], h: &mut [f64]) -> Result<()> {
        h[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.0;
        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        None
    }
}

struct Correlated3dPosterior;

impl LogPosterior for Correlated3dPosterior {
    fn dim(&self) -> usize {
        3
    }

    fn log_prob_and_grad(&self, theta: &[f64], g: &mut [f64]) -> Result<f64> {
        let d0 = theta[0] - 1.0;
        let d1 = theta[1] + 2.0;
        let d2 = theta[2] - 0.5;

        let p0 = 4.0 * d0 - d1;
        let p1 = -d0 + 3.0 * d1 - 0.5 * d2;
        let p2 = -0.5 * d1 + 2.0 * d2;

        g[0] = -p0;
        g[1] = -p1;
        g[2] = -p2;

        Ok(-0.5 * (d0 * p0 + d1 * p1 + d2 * p2))
    }
}

fn main() {
    // 1. L-BFGS-B 20-D Rosenbrock
    let lbfgs = LbfgsB::new(LbfgsBOptions::default());
    let x0_20 = [-1.2, 1.0].repeat(10);
    let t0 = Instant::now();
    let r_lbfgs = lbfgs.solve(&Rosenbrock20, &x0_20, &NoStop).unwrap();
    let lbfgs_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 2. LM solver check
    let _lm = LmSolver::new(LmOptions::default());

    // 3. SHADE 10-D sphere
    let space10 = DesignSpace::unit_cube(10).unwrap();
    let mut de = DifferentialEvolution::new(
        space10,
        DeOptions {
            strategy: DeStrategy::Shade,
            population_size: 40,
            seed: 42,
            ..DeOptions::default()
        },
    )
    .unwrap();
    let t1 = Instant::now();
    let r_de = run_ask_tell_sync(
        &mut de,
        40,
        EvalBudget::max_evaluations(4_000),
        &NoStop,
        |c| {
            let v: f64 = c.point.iter().map(|&x| (x - 0.5).powi(2)).sum();
            TrialEvaluation::scalar(c.id, v)
        },
    )
    .unwrap()
    .unwrap();
    let de_ms = t1.elapsed().as_secs_f64() * 1e3;

    // 4. Sparse 5,000-var IPOPT
    let prob5k = Sparse5000::new(5_000);
    let x0_5k = vec![0.25_f64; 5_000];
    let ipopt = InteriorPointSolver::new(InteriorPointOptions::default());
    let t2 = Instant::now();
    let r_ipopt = ipopt.solve_sparse(&prob5k, &x0_5k, &NoStop).unwrap();
    let ipopt_5k_ms = t2.elapsed().as_secs_f64() * 1e3;

    // 5. High-sigma 5-sigma AK-SS
    let mut hs_est = ActiveHighSigmaEstimator::new(
        5,
        HighSigmaOptions {
            method: HighSigmaMethod::AkSs,
            num_initial_points: 18,
            max_exact_evaluations: 180,
            subset_samples_per_level: 4_000,
            sobol_base_samples: 256,
            seed: 101,
            ..HighSigmaOptions::default()
        },
    )
    .unwrap();
    let t3 = Instant::now();
    let r_hs = hs_est
        .estimate_sync(4, &NoStop, |u| (5.0 - u[0]).min(5.0 + u[1]))
        .unwrap();
    let ak_ss_5sigma_ms = t3.elapsed().as_secs_f64() * 1e3;

    // 6. Certified Global Branch-and-Bound (Six-Hump Camel, Krawczyk)
    let cert = CertifiedGlobalMinimizer::new(
        CertifiedGlobalOptions::default().with_tolerances(1e-7, 1e-6),
    );
    let camel_dom = [
        Interval::from_bounds(-2.0, 2.0).unwrap(),
        Interval::from_bounds(-1.0, 1.0).unwrap(),
    ];
    let t4 = Instant::now();
    let r_cert = cert
        .minimize_krawczyk(
            camel_dom,
            EvalBudget::default(),
            &NoStop,
            |x: &[MultiTaylorModel<f64, 2, 2>; 2]| {
                let x1_2 = x[0].square();
                let x1_4 = x1_2.square();
                let x2_2 = x[1].square();
                let c4 = MultiTaylorModel::constant(4.0)?;
                let c21 = MultiTaylorModel::constant(2.1)?;
                let c3_inv = MultiTaylorModel::constant(1.0 / 3.0)?;
                let c_neg4 = MultiTaylorModel::constant(-4.0)?;
                let t1 = &((&c4 - &(&c21 * &x1_2)) + (&c3_inv * &x1_4)) * &x1_2;
                let t2 = &x[0] * &x[1];
                let t3 = &(&c_neg4 + &(&c4 * &x2_2)) * &x2_2;
                Ok((&t1 + &t2) + t3)
            },
            |b| {
                let x1 = b[0];
                let x2 = b[1];
                let x1_2 = x1.square();
                let x1_3 = x1_2 * x1;
                let x1_5 = x1_3 * x1_2;
                let x2_3 = x2.square() * x2;
                [
                    Interval::point(8.0).unwrap() * x1 - Interval::point(8.4).unwrap() * x1_3
                        + Interval::point(2.0).unwrap() * x1_5
                        + x2,
                    x1 - Interval::point(8.0).unwrap() * x2 + Interval::point(16.0).unwrap() * x2_3,
                ]
            },
            |b| {
                let x1_2 = b[0].square();
                let x1_4 = x1_2.square();
                let x2_2 = b[1].square();
                [
                    [
                        Interval::point(8.0).unwrap() - Interval::point(25.2).unwrap() * x1_2
                            + Interval::point(10.0).unwrap() * x1_4,
                        Interval::ONE,
                    ],
                    [
                        Interval::ONE,
                        -Interval::point(8.0).unwrap() + Interval::point(48.0).unwrap() * x2_2,
                    ],
                ]
            },
        )
        .unwrap();
    let cert_ms = t4.elapsed().as_secs_f64() * 1e3;

    // 7. Continuous-Box Robust Minimax (hidden interior worst-case corner)
    let minimax_prob = FnRobustObjective::new(
        Bounds::new(vec![-2.0, -2.0], vec![2.0, 2.0]).unwrap(),
        Bounds::new(vec![-1.0, -1.0, -1.0], vec![1.0, 1.0, 1.0]).unwrap(),
        |x, t| {
            let r2 = (t[0] - 0.1).powi(2) + (t[1] + 0.2).powi(2) + (t[2] - 0.25).powi(2);
            let amp = 0.6 + (x[0] - 0.8).powi(2) + (x[1] + 0.6).powi(2);
            Ok(amp * (-8.0 * r2).exp()
                + 0.25 * (x[0] + 0.3 * t[0]).powi(2)
                + 0.25 * (x[1] - 0.3 * t[1]).powi(2))
        },
    );
    let minimax = RobustMinimaxSolver::new(RobustMinimaxOptions {
        max_outer_iters: 15,
        spec_limit: Some(1.5),
        seed: 7,
        ..RobustMinimaxOptions::default()
    });
    let t5 = Instant::now();
    let r_mm = minimax.solve(&minimax_prob, &[0.0, 0.0], &NoStop).unwrap();
    let minimax_ms = t5.elapsed().as_secs_f64() * 1e3;

    // 8. Bayesian NUTS Back-Fitting (4 chains x 500 draws, 3-D correlated posterior)
    let bf = BayesianBackfitter::new(BackfitOptions {
        num_chains: 4,
        num_warmup: 300,
        num_samples: 500,
        sampler: BackfitSampler::Nuts,
        mass_matrix_adaptation: MassMatrixAdaptation::Dense,
        seed: 55,
        ..BackfitOptions::default()
    });
    let t6 = Instant::now();
    let r_bf = bf
        .fit(&Correlated3dPosterior, &[-1.0, 1.0, -1.0], &NoStop)
        .unwrap();
    let nuts_ms = t6.elapsed().as_secs_f64() * 1e3;

    // 9. Large-N Nyström GP (N = 10,000, d = 4)
    let mut rng = CounterRng::new(1234);
    let pts_10k: Vec<[f64; 4]> = (0..10_000)
        .map(|_| {
            [
                rng.next_f64(),
                rng.next_f64(),
                rng.next_f64(),
                rng.next_f64(),
            ]
        })
        .collect();
    let pt_refs_10k: Vec<&[f64]> = pts_10k.iter().map(<[f64; 4]>::as_slice).collect();
    let vals_10k: Vec<f64> = pts_10k
        .iter()
        .map(|p| {
            (0.5 * p[0]).sin()
                + (1.0 * p[1]).sin()
                + 0.35 * (p[2] - 0.5).powi(2)
                + 0.35 * (p[3] - 0.5).powi(2)
        })
        .collect();
    let t7 = Instant::now();
    let nys = NystromGp::fit(
        &pt_refs_10k,
        &vals_10k,
        GpKernel::Matern52 {
            length_scale: 0.6,
            variance: 1.0,
        },
        1e-2,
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
    let nys_10k_ms = t7.elapsed().as_secs_f64() * 1e3;

    // 10. Randomized Nyström PCG via published `gemmstone-lowrank 0.5.0::NystromPcg` (N = 500, d = 4)
    let pt_refs_500 = &pt_refs_10k[..500];
    let vals_500 = &vals_10k[..500];
    let t8 = Instant::now();
    let nys_pcg = NystromGp::fit(
        pt_refs_500,
        vals_500,
        GpKernel::Matern52 {
            length_scale: 0.6,
            variance: 1.0,
        },
        1e-3,
        NystromGpOptions {
            initial_rank: 32,
            max_rank: 128,
            rank_tol: 1.0,
            adaptive_rank_doubling: true,
            sketch_kind: NystromSketchKind::Randomized,
            solve_mode: NystromSolveMode::Pcg,
            pcg_tol: 1e-7,
            pcg_max_iters: 80,
            seed: 42,
        },
    )
    .unwrap();
    let nys_pcg_ms = t8.elapsed().as_secs_f64() * 1e3;
    let nys_pcg_rep = nys_pcg.fit_report();

    // 11. Rounding-aware mixed-integer / E96 EDA sizing via Bobyqa::solve_in_space
    let eda_space = DesignSpace::new(vec![
        VariableSpec::log_scale(1.0e-6, 1.0e-3).with_name("i_bias"),
        VariableSpec::grid(0.5e-6, 10.0e-6, 50.0e-9).with_name("w_in"),
        VariableSpec::fingers(1, 16).with_name("nf"),
        VariableSpec::finfet_nfin(2, 24).with_name("nfin"),
        VariableSpec::e_series(ESeries::E96, 1.0e3, 100.0e3)
            .unwrap()
            .with_name("r_load"),
    ])
    .unwrap();
    let eda_target = [25.0e-6, 4.25e-6, 8.0, 11.0, 14.7e3];
    let eda_target_u = eda_space.encode(&eda_target).unwrap();
    let eda_prob = FnObjective::new(5, |x: &[f64]| {
        let u = eda_space.encode(x).unwrap();
        let d0 = u[0] - eda_target_u[0];
        let d1 = u[1] - eda_target_u[1];
        let d2 = u[2] - eda_target_u[2];
        let d3 = u[3] - eda_target_u[3];
        let d4 = u[4] - eda_target_u[4];
        Ok(4.0 * d0 * d0
            + 3.0 * d1 * d1
            + 5.0 * d2 * d2
            + 4.5 * d3 * d3
            + 3.5 * d4 * d4
            + 1.2 * d0 * d2
            - 0.8 * d1 * d4
            + 0.6 * d2 * d3)
    });
    let eda_bobyqa = Bobyqa::new(BobyqaOptions {
        rho_beg: 0.25,
        rho_end: 1e-5,
        max_evaluations: 400,
        ..BobyqaOptions::default()
    });
    let t9 = Instant::now();
    let r_eda = eda_bobyqa
        .solve_in_space(
            &eda_space,
            &eda_prob,
            &[180.0e-6, 1.2e-6, 2.0, 4.0, 3.01e3],
            &NoStop,
        )
        .unwrap();
    let eda_ms = t9.elapsed().as_secs_f64() * 1e3;

    let _ = Hs71;

    println!(
        "{{\n  \"crate\": \"minimancer\",\n  \"version\": \"{}\",\n  \"cpu_arch\": \"{}\",\n  \"os\": \"{}\",\n  \"workloads\": {{\n    \"lbfgsb_rosenbrock_20d\": {{ \"wall_ms\": {:.3}, \"value\": {:.3e}, \"iters\": {} }},\n    \"shade_sphere_10d\": {{ \"wall_ms\": {:.3}, \"value\": {:.3e}, \"evals\": {} }},\n    \"sparse_ipopt_5000v\": {{ \"wall_ms\": {:.3}, \"kkt\": {:.3e}, \"iters\": {} }},\n    \"ak_ss_5sigma_multimodal\": {{ \"wall_ms\": {:.3}, \"pf\": {:.3e}, \"sigma\": {:.3}, \"exact_evals\": {} }},\n    \"certified_six_hump_camel\": {{ \"wall_ms\": {:.3}, \"enclosure_width\": {:.3e}, \"boxes\": {} }},\n    \"robust_minimax_interior_3d\": {{ \"wall_ms\": {:.3}, \"worst_value\": {:.3}, \"interior_gap\": {:.3}, \"cpk\": {:.2} }},\n    \"nuts_backfit_4x500_3d\": {{ \"wall_ms\": {:.3}, \"max_split_rhat\": {:.4}, \"min_ess\": {:.0}, \"divergences\": {} }},\n    \"nystrom_gp_10000x4\": {{ \"wall_ms\": {:.3}, \"rank\": {} }},\n    \"nystrom_pcg_gemmstone_500x4\": {{ \"wall_ms\": {:.3}, \"rank\": {}, \"pcg_iters\": {}, \"rel_res\": {:.3e} }},\n    \"bobyqa_eda_mixed_e96_5d\": {{ \"wall_ms\": {:.3}, \"value\": {:.3e}, \"evals\": {} }}\n  }}\n}}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::ARCH,
        std::env::consts::OS,
        lbfgs_ms,
        r_lbfgs.value,
        r_lbfgs.iterations,
        de_ms,
        r_de.scalar_value(),
        de.evaluations(),
        ipopt_5k_ms,
        r_ipopt.kkt_residual,
        r_ipopt.iterations,
        ak_ss_5sigma_ms,
        r_hs.failure_prob,
        r_hs.equivalent_sigma,
        r_hs.exact_evaluations,
        cert_ms,
        r_cert.enclosure_width(),
        r_cert.boxes_evaluated,
        minimax_ms,
        r_mm.worst_value,
        r_mm.interior_gap,
        r_mm.estimated_cpk.unwrap_or(0.0),
        nuts_ms,
        r_bf.max_split_rhat,
        r_bf.min_ess,
        r_bf.total_divergences,
        nys_10k_ms,
        nys.rank(),
        nys_pcg_ms,
        nys_pcg.rank(),
        nys_pcg_rep.pcg_iterations,
        nys_pcg_rep.pcg_relative_residual,
        eda_ms,
        r_eda.value,
        r_eda.evaluations,
    );
}
