//! Canonical JSON performance scorecard generator for `minimancer` tier-1
//! solver workloads (matching `witchcraft_performance_optimization_plan.md`).
//!
//! Run with:
//! `cargo run --release --all-features --example scorecard`

use std::time::Instant;

use minimancer::{
    ActiveHighSigmaEstimator, AskTellSolver, Bounds, ConstrainedProblem, DeOptions, DeStrategy,
    DesignSpace, DifferentialEvolution, EvalBudget, HighSigmaMethod, HighSigmaOptions,
    InteriorPointOptions, InteriorPointSolver, LbfgsB, LbfgsBOptions, LmOptions, LmSolver, NoStop,
    Objective, Result, SparseConstrainedProblem, SparseEntry, TrialEvaluation, run_ask_tell_sync,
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

    let _ = Hs71;

    println!(
        "{{\n  \"crate\": \"minimancer\",\n  \"version\": \"0.1.0\",\n  \"cpu_arch\": \"{}\",\n  \"os\": \"{}\",\n  \"workloads\": {{\n    \"lbfgsb_rosenbrock_20d\": {{ \"wall_ms\": {:.3}, \"value\": {:.3e}, \"iters\": {} }},\n    \"shade_sphere_10d\": {{ \"wall_ms\": {:.3}, \"value\": {:.3e}, \"evals\": {} }},\n    \"sparse_ipopt_5000v\": {{ \"wall_ms\": {:.3}, \"kkt\": {:.3e}, \"iters\": {} }},\n    \"ak_ss_5sigma_multimodal\": {{ \"wall_ms\": {:.3}, \"pf\": {:.3e}, \"sigma\": {:.3}, \"exact_evals\": {} }}\n  }}\n}}",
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
    );
}
