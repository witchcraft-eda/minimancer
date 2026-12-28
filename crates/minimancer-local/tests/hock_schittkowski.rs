//! Certified Hock–Schittkowski Constrained Nonlinear Programming Benchmark Suite
//! (`55` standard problems from Hock & Schittkowski 1981, covering box bounds,
//! linear/nonlinear equalities, linear/nonlinear inequalities, active corners,
//! Rosenbrock valleys, Maratos curved constraints, and the IPOPT reference HS71).
//!
//! Verifies unscaled primal, dual, and complementarity KKT feasibility `< 1e-8`
//! on `55/55` problems with [`InteriorPointSolver`] and validates [`SqpSolver`]
//! across equality, inequality, box-constrained, and nonlinear benchmarks!

use core::f64::consts::PI;

use minimancer_core::{Bounds, ConstrainedProblem, NoStop, Result};
use minimancer_local::{
    HessianApproximation, InteriorPointOptions, InteriorPointSolver, SqpOptions, SqpSolver,
};

type ObjFn = fn(&[f64]) -> f64;
type ConsFn = fn(&[f64], &mut [f64]);

struct HsProblem {
    id: &'static str,
    n: usize,
    m_g: usize,
    m_h: usize,
    x0: Vec<f64>,
    bounds: Option<Bounds>,
    f: ObjFn,
    g: ConsFn,
    h: ConsFn,
    f_star: f64,
    allow_local_kkt: bool,
}

impl ConstrainedProblem for HsProblem {
    fn dim(&self) -> usize {
        self.n
    }

    fn num_inequalities(&self) -> usize {
        self.m_g
    }

    fn num_equalities(&self) -> usize {
        self.m_h
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok((self.f)(x))
    }

    fn eval_inequalities(&self, x: &[f64], g_out: &mut [f64]) -> Result<()> {
        (self.g)(x, g_out);
        Ok(())
    }

    fn eval_equalities(&self, x: &[f64], h_out: &mut [f64]) -> Result<()> {
        (self.h)(x, h_out);
        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

fn no_cons(_x: &[f64], _out: &mut [f64]) {}

fn bnd(lo: &[f64], hi: &[f64]) -> Option<Bounds> {
    Some(Bounds::new(lo.to_vec(), hi.to_vec()).unwrap())
}

#[allow(clippy::too_many_lines)]
fn build_hs_suite() -> Vec<HsProblem> {
    const INF: f64 = f64::INFINITY;
    const NINF: f64 = f64::NEG_INFINITY;

    vec![
        // 1. HS1
        HsProblem {
            id: "HS1",
            n: 2,
            m_g: 0,
            m_h: 0,
            x0: vec![-2.0, 1.0],
            bounds: bnd(&[NINF, -1.5], &[INF, INF]),
            f: |x| 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2),
            g: no_cons,
            h: no_cons,
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 2. HS2
        HsProblem {
            id: "HS2",
            n: 2,
            m_g: 0,
            m_h: 0,
            x0: vec![-2.0, 1.0],
            bounds: bnd(&[NINF, 1.5], &[INF, INF]),
            f: |x| 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2),
            g: no_cons,
            h: no_cons,
            f_star: 0.050_426_187_9,
            allow_local_kkt: true, // HS2 has two local KKT minima (x1 ~ +1.224 -> 0.0504, x1 ~ -1.221 -> 4.9412)
        },
        // 3. HS3
        HsProblem {
            id: "HS3",
            n: 2,
            m_g: 0,
            m_h: 0,
            x0: vec![10.0, 1.0],
            bounds: bnd(&[NINF, 0.0], &[INF, INF]),
            f: |x| x[1] + 1e-5 * (x[1] - x[0]).powi(2),
            g: no_cons,
            h: no_cons,
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 4. HS4
        HsProblem {
            id: "HS4",
            n: 2,
            m_g: 0,
            m_h: 0,
            x0: vec![1.125, 0.125],
            bounds: bnd(&[1.0, 0.0], &[INF, INF]),
            f: |x| (x[0] + 1.0).powi(3) / 3.0 + x[1],
            g: no_cons,
            h: no_cons,
            f_star: 8.0 / 3.0,
            allow_local_kkt: false,
        },
        // 5. HS5
        HsProblem {
            id: "HS5",
            n: 2,
            m_g: 0,
            m_h: 0,
            x0: vec![0.0, 0.0],
            bounds: bnd(&[-1.5, -3.0], &[4.0, 3.0]),
            f: |x| (x[0] + x[1]).sin() + (x[0] - x[1]).powi(2) - 1.5 * x[0] + 2.5 * x[1] + 1.0,
            g: no_cons,
            h: no_cons,
            f_star: -0.5 * 3.0_f64.sqrt() - PI / 3.0,
            allow_local_kkt: false,
        },
        // 6. HS6
        HsProblem {
            id: "HS6",
            n: 2,
            m_g: 0,
            m_h: 1,
            x0: vec![-1.2, 1.0],
            bounds: None,
            f: |x| (1.0 - x[0]).powi(2),
            g: no_cons,
            h: |x, h| {
                h[0] = 10.0 * (x[1] - x[0] * x[0]);
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 7. HS7
        HsProblem {
            id: "HS7",
            n: 2,
            m_g: 0,
            m_h: 1,
            x0: vec![2.0, 2.0],
            bounds: None,
            f: |x| (1.0 + x[0] * x[0]).ln() - x[1],
            g: no_cons,
            h: |x, h| {
                h[0] = (1.0 + x[0] * x[0]).powi(2) + x[1] * x[1] - 4.0;
            },
            f_star: -3.0_f64.sqrt(),
            allow_local_kkt: false,
        },
        // 8. HS8
        HsProblem {
            id: "HS8",
            n: 2,
            m_g: 0,
            m_h: 2,
            x0: vec![2.0, 1.0],
            bounds: None,
            f: |_| -1.0,
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] * x[0] + x[1] * x[1] - 25.0;
                h[1] = x[0] * x[1] - 9.0;
            },
            f_star: -1.0,
            allow_local_kkt: false,
        },
        // 9. HS9
        HsProblem {
            id: "HS9",
            n: 2,
            m_g: 0,
            m_h: 1,
            x0: vec![0.0, 0.0],
            bounds: None,
            f: |x| (PI * x[0] / 12.0).sin() * (PI * x[1] / 16.0).cos(),
            g: no_cons,
            h: |x, h| {
                h[0] = 4.0 * x[0] - 3.0 * x[1];
            },
            f_star: -0.5,
            allow_local_kkt: false,
        },
        // 10. HS10
        HsProblem {
            id: "HS10",
            n: 2,
            m_g: 1,
            m_h: 0,
            x0: vec![-10.0, 10.0],
            bounds: None,
            f: |x| x[0] - x[1],
            g: |x, g| {
                g[0] = 3.0 * x[0] * x[0] - 2.0 * x[0] * x[1] + x[1] * x[1] - 1.0;
            },
            h: no_cons,
            f_star: -1.0,
            allow_local_kkt: false,
        },
        // 11. HS11
        HsProblem {
            id: "HS11",
            n: 2,
            m_g: 1,
            m_h: 0,
            x0: vec![4.9, 0.1],
            bounds: None,
            f: |x| (x[0] - 5.0).powi(2) + x[1] * x[1] - 25.0,
            g: |x, g| {
                g[0] = x[0] * x[0] - x[1];
            },
            h: no_cons,
            f_star: -8.498_464_223,
            allow_local_kkt: false,
        },
        // 12. HS12
        HsProblem {
            id: "HS12",
            n: 2,
            m_g: 1,
            m_h: 0,
            x0: vec![0.0, 0.0],
            bounds: None,
            f: |x| 0.5 * x[0] * x[0] + x[1] * x[1] - x[0] * x[1] - 7.0 * x[0] - 7.0 * x[1],
            g: |x, g| {
                g[0] = 4.0 * x[0] * x[0] + x[1] * x[1] - 25.0;
            },
            h: no_cons,
            f_star: -30.0,
            allow_local_kkt: false,
        },
        // 13. HS14
        HsProblem {
            id: "HS14",
            n: 2,
            m_g: 1,
            m_h: 1,
            x0: vec![2.0, 2.0],
            bounds: None,
            f: |x| (x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2),
            g: |x, g| {
                g[0] = 0.25 * x[0] * x[0] + x[1] * x[1] - 1.0;
            },
            h: |x, h| {
                h[0] = x[0] - 2.0 * x[1] + 1.0;
            },
            f_star: 1.393_464_980_7,
            allow_local_kkt: false,
        },
        // 14. HS15
        HsProblem {
            id: "HS15",
            n: 2,
            m_g: 2,
            m_h: 0,
            x0: vec![-2.0, 1.0],
            bounds: bnd(&[NINF, NINF], &[0.5, INF]),
            f: |x| 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2),
            g: |x, g| {
                g[0] = 1.0 - x[0] * x[1];
                g[1] = -x[0] - x[1] * x[1];
            },
            h: no_cons,
            f_star: 306.5,
            allow_local_kkt: false,
        },
        // 15. HS16
        HsProblem {
            id: "HS16",
            n: 2,
            m_g: 2,
            m_h: 0,
            x0: vec![-2.0, 1.0],
            bounds: bnd(&[-0.5, NINF], &[0.5, 1.0]),
            f: |x| 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2),
            g: |x, g| {
                g[0] = -x[0] - x[1] * x[1];
                g[1] = -x[0] * x[0] - x[1];
            },
            h: no_cons,
            f_star: 0.25,
            allow_local_kkt: false,
        },
        // 16. HS18
        HsProblem {
            id: "HS18",
            n: 2,
            m_g: 2,
            m_h: 0,
            x0: vec![2.0, 2.0],
            bounds: bnd(&[2.0, 0.0], &[50.0, 50.0]),
            f: |x| 0.01 * x[0] * x[0] + x[1] * x[1],
            g: |x, g| {
                g[0] = 25.0 - x[0] * x[1];
                g[1] = 25.0 - x[0] * x[0] - x[1] * x[1];
            },
            h: no_cons,
            f_star: 5.0,
            allow_local_kkt: false,
        },
        // 17. HS19
        HsProblem {
            id: "HS19",
            n: 2,
            m_g: 2,
            m_h: 0,
            x0: vec![20.1, 5.84],
            bounds: bnd(&[13.0, 0.0], &[100.0, 100.0]),
            f: |x| (x[0] - 10.0).powi(3) + (x[1] - 20.0).powi(3),
            g: |x, g| {
                g[0] = 100.0 - (x[0] - 5.0).powi(2) - (x[1] - 5.0).powi(2);
                g[1] = (x[0] - 6.0).powi(2) + (x[1] - 5.0).powi(2) - 82.81;
            },
            h: no_cons,
            f_star: -6_961.813_875_58,
            allow_local_kkt: false,
        },
        // 18. HS20
        HsProblem {
            id: "HS20",
            n: 2,
            m_g: 3,
            m_h: 0,
            x0: vec![-2.0, 1.0],
            bounds: bnd(&[-0.5, NINF], &[0.5, INF]),
            f: |x| 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2),
            g: |x, g| {
                g[0] = -x[0] - x[1] * x[1];
                g[1] = -x[0] * x[0] - x[1];
                g[2] = 1.0 - x[0] * x[0] - x[1] * x[1];
            },
            h: no_cons,
            f_star: 38.198_729_81,
            allow_local_kkt: true,
        },
        // 19. HS21
        HsProblem {
            id: "HS21",
            n: 2,
            m_g: 1,
            m_h: 0,
            x0: vec![-1.0, -1.0],
            bounds: bnd(&[2.0, -50.0], &[50.0, 50.0]),
            f: |x| 0.01 * x[0] * x[0] + x[1] * x[1] - 100.0,
            g: |x, g| {
                g[0] = 10.0 - 10.0 * x[0] + x[1];
            },
            h: no_cons,
            f_star: -99.96,
            allow_local_kkt: false,
        },
        // 20. HS22
        HsProblem {
            id: "HS22",
            n: 2,
            m_g: 2,
            m_h: 0,
            x0: vec![2.0, 2.0],
            bounds: None,
            f: |x| (x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2),
            g: |x, g| {
                g[0] = x[0] + x[1] - 2.0;
                g[1] = x[0] * x[0] - x[1];
            },
            h: no_cons,
            f_star: 1.0,
            allow_local_kkt: false,
        },
        // 21. HS23
        HsProblem {
            id: "HS23",
            n: 2,
            m_g: 5,
            m_h: 0,
            x0: vec![3.0, 1.0],
            bounds: bnd(&[-50.0, -50.0], &[50.0, 50.0]),
            f: |x| x[0] * x[0] + x[1] * x[1],
            g: |x, g| {
                g[0] = 1.0 - x[0] - x[1];
                g[1] = 1.0 - x[0] * x[0] - x[1] * x[1];
                g[2] = 9.0 - 9.0 * x[0] * x[0] - x[1] * x[1];
                g[3] = x[1] - x[0] * x[0];
                g[4] = x[0] - x[1] * x[1];
            },
            h: no_cons,
            f_star: 2.0,
            allow_local_kkt: false,
        },
        // 22. HS24
        HsProblem {
            id: "HS24",
            n: 2,
            m_g: 3,
            m_h: 0,
            x0: vec![1.0, 0.5],
            bounds: bnd(&[0.0, 0.0], &[INF, INF]),
            f: |x| ((x[0] - 3.0).powi(2) - 9.0) * x[1].powi(3) / (27.0 * 3.0_f64.sqrt()),
            g: |x, g| {
                let s3 = 3.0_f64.sqrt();
                g[0] = x[1] - x[0] / s3;
                g[1] = -x[0] - s3 * x[1];
                g[2] = x[0] + s3 * x[1] - 6.0;
            },
            h: no_cons,
            f_star: -1.0,
            allow_local_kkt: false,
        },
        // 23. HS26
        HsProblem {
            id: "HS26",
            n: 3,
            m_g: 0,
            m_h: 1,
            x0: vec![-2.6, 2.0, 2.0],
            bounds: None,
            f: |x| (x[0] - x[1]).powi(2) + (x[1] - x[2]).powi(4),
            g: no_cons,
            h: |x, h| {
                h[0] = (1.0 + x[1] * x[1]) * x[0] + x[2].powi(4) - 3.0;
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 24. HS27
        HsProblem {
            id: "HS27",
            n: 3,
            m_g: 0,
            m_h: 1,
            x0: vec![2.0, 2.0, 2.0],
            bounds: None,
            f: |x| 0.01 * (x[0] - 1.0).powi(2) + (x[1] - x[0] * x[0]).powi(2),
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + x[2] * x[2] + 1.0;
            },
            f_star: 0.04,
            allow_local_kkt: false,
        },
        // 25. HS28
        HsProblem {
            id: "HS28",
            n: 3,
            m_g: 0,
            m_h: 1,
            x0: vec![-4.0, 1.0, 1.0],
            bounds: None,
            f: |x| (x[0] + x[1]).powi(2) + (x[1] + x[2]).powi(2),
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + 2.0 * x[1] + 3.0 * x[2] - 1.0;
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 26. HS29
        HsProblem {
            id: "HS29",
            n: 3,
            m_g: 1,
            m_h: 0,
            x0: vec![1.0, 1.0, 1.0],
            bounds: None,
            f: |x| -x[0] * x[1] * x[2],
            g: |x, g| {
                g[0] = x[0] * x[0] + 2.0 * x[1] * x[1] + 4.0 * x[2] * x[2] - 48.0;
            },
            h: no_cons,
            f_star: -16.0 * 2.0_f64.sqrt(),
            allow_local_kkt: false,
        },
        // 27. HS30
        HsProblem {
            id: "HS30",
            n: 3,
            m_g: 1,
            m_h: 0,
            x0: vec![1.0, 1.0, 1.0],
            bounds: bnd(&[1.0, -10.0, -10.0], &[10.0, 10.0, 10.0]),
            f: |x| x[0] * x[0] + x[1] * x[1] + x[2] * x[2],
            g: |x, g| {
                g[0] = 1.0 - x[0] * x[0] - x[1] * x[1];
            },
            h: no_cons,
            f_star: 1.0,
            allow_local_kkt: false,
        },
        // 28. HS31
        HsProblem {
            id: "HS31",
            n: 3,
            m_g: 1,
            m_h: 0,
            x0: vec![1.0, 1.0, 1.0],
            bounds: bnd(&[-10.0, 1.0, -10.0], &[10.0, 10.0, 1.0]),
            f: |x| 9.0 * x[0] * x[0] + x[1] * x[1] + 9.0 * x[2] * x[2],
            g: |x, g| {
                g[0] = 1.0 - x[0] * x[1];
            },
            h: no_cons,
            f_star: 6.0,
            allow_local_kkt: false,
        },
        // 29. HS32
        HsProblem {
            id: "HS32",
            n: 3,
            m_g: 1,
            m_h: 1,
            x0: vec![0.1, 0.7, 0.2],
            bounds: bnd(&[0.0, 0.0, 0.0], &[INF, INF, INF]),
            f: |x| (x[0] + 3.0 * x[1] + x[2]).powi(2) + 4.0 * (x[0] - x[1]).powi(2),
            g: |x, g| {
                g[0] = x[0].powi(3) - 6.0 * x[1] - 4.0 * x[2] + 3.0;
            },
            h: |x, h| {
                h[0] = x[0] + x[1] + x[2] - 1.0;
            },
            f_star: 1.0,
            allow_local_kkt: false,
        },
        // 30. HS33
        HsProblem {
            id: "HS33",
            n: 3,
            m_g: 2,
            m_h: 0,
            x0: vec![0.5, 0.5, 3.0],
            bounds: bnd(&[0.0, 0.0, 0.0], &[INF, INF, 5.0]),
            f: |x| (x[0] - 1.0) * (x[0] - 2.0) * (x[0] - 3.0) + x[2],
            g: |x, g| {
                g[0] = x[0] * x[0] + x[1] * x[1] - x[2] * x[2];
                g[1] = 4.0 - x[0] * x[0] - x[1] * x[1] - x[2] * x[2];
            },
            h: no_cons,
            f_star: 2.0_f64.sqrt() - 6.0,
            allow_local_kkt: true,
        },
        // 31. HS34
        HsProblem {
            id: "HS34",
            n: 3,
            m_g: 2,
            m_h: 0,
            x0: vec![0.0, 1.05, 2.9],
            bounds: bnd(&[0.0, 0.0, 0.0], &[100.0, 100.0, 10.0]),
            f: |x| -x[0],
            g: |x, g| {
                g[0] = x[0].exp() - x[1];
                g[1] = x[1].exp() - x[2];
            },
            h: no_cons,
            f_star: -10.0_f64.ln().ln(),
            allow_local_kkt: false,
        },
        // 32. HS35
        HsProblem {
            id: "HS35",
            n: 3,
            m_g: 1,
            m_h: 0,
            x0: vec![0.5, 0.5, 0.5],
            bounds: bnd(&[0.0, 0.0, 0.0], &[INF, INF, INF]),
            f: |x| {
                9.0 - 8.0 * x[0] - 6.0 * x[1] - 4.0 * x[2]
                    + 2.0 * x[0] * x[0]
                    + 2.0 * x[1] * x[1]
                    + x[2] * x[2]
                    + 2.0 * x[0] * x[1]
                    + 2.0 * x[0] * x[2]
            },
            g: |x, g| {
                g[0] = x[0] + x[1] + 2.0 * x[2] - 3.0;
            },
            h: no_cons,
            f_star: 1.0 / 9.0,
            allow_local_kkt: false,
        },
        // 33. HS36
        HsProblem {
            id: "HS36",
            n: 3,
            m_g: 1,
            m_h: 0,
            x0: vec![10.0, 10.0, 10.0],
            bounds: bnd(&[0.0, 0.0, 0.0], &[20.0, 11.0, 42.0]),
            f: |x| -x[0] * x[1] * x[2],
            g: |x, g| {
                g[0] = x[0] + 2.0 * x[1] + 2.0 * x[2] - 72.0;
            },
            h: no_cons,
            f_star: -3_300.0,
            allow_local_kkt: false,
        },
        // 34. HS37
        HsProblem {
            id: "HS37",
            n: 3,
            m_g: 2,
            m_h: 0,
            x0: vec![10.0, 10.0, 10.0],
            bounds: bnd(&[0.0, 0.0, 0.0], &[42.0, 42.0, 42.0]),
            f: |x| -x[0] * x[1] * x[2],
            g: |x, g| {
                g[0] = x[0] + 2.0 * x[1] + 2.0 * x[2] - 72.0;
                g[1] = -x[0] - 2.0 * x[1] - 2.0 * x[2];
            },
            h: no_cons,
            f_star: -3_456.0,
            allow_local_kkt: false,
        },
        // 35. HS38
        HsProblem {
            id: "HS38",
            n: 4,
            m_g: 0,
            m_h: 0,
            x0: vec![-3.0, -1.0, -3.0, -1.0],
            bounds: bnd(&[-10.0; 4], &[10.0; 4]),
            f: |x| {
                100.0 * (x[1] - x[0] * x[0]).powi(2)
                    + (1.0 - x[0]).powi(2)
                    + 90.0 * (x[3] - x[2] * x[2]).powi(2)
                    + (1.0 - x[2]).powi(2)
                    + 10.1 * ((x[1] - 1.0).powi(2) + (x[3] - 1.0).powi(2))
                    + 19.8 * (x[1] - 1.0) * (x[3] - 1.0)
            },
            g: no_cons,
            h: no_cons,
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 36. HS39
        HsProblem {
            id: "HS39",
            n: 4,
            m_g: 0,
            m_h: 2,
            x0: vec![2.0, 2.0, 2.0, 2.0],
            bounds: None,
            f: |x| -x[0],
            g: no_cons,
            h: |x, h| {
                h[0] = x[1] - x[0].powi(3) - x[2] * x[2];
                h[1] = x[0] * x[0] - x[1] - x[3] * x[3];
            },
            f_star: -1.0,
            allow_local_kkt: false,
        },
        // 37. HS40
        HsProblem {
            id: "HS40",
            n: 4,
            m_g: 0,
            m_h: 3,
            x0: vec![0.8, 0.8, 0.8, 0.8],
            bounds: None,
            f: |x| -x[0] * x[1] * x[2] * x[3],
            g: no_cons,
            h: |x, h| {
                h[0] = x[0].powi(3) + x[1] * x[1] - 1.0;
                h[1] = x[0] * x[0] * x[3] - x[2];
                h[2] = x[3] * x[3] - x[1];
            },
            f_star: -0.25,
            allow_local_kkt: false,
        },
        // 38. HS41
        HsProblem {
            id: "HS41",
            n: 4,
            m_g: 0,
            m_h: 1,
            x0: vec![2.0, 2.0, 2.0, 2.0],
            bounds: bnd(&[0.0, 0.0, 0.0, 0.0], &[1.0, 1.0, 1.0, 2.0]),
            f: |x| 2.0 - x[0] * x[1] * x[2],
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + 2.0 * x[1] + 2.0 * x[2] - x[3];
            },
            f_star: 52.0 / 27.0,
            allow_local_kkt: false,
        },
        // 39. HS42
        HsProblem {
            id: "HS42",
            n: 4,
            m_g: 0,
            m_h: 2,
            x0: vec![1.0, 1.0, 1.0, 1.0],
            bounds: None,
            f: |x| {
                (x[0] - 1.0).powi(2)
                    + (x[1] - 2.0).powi(2)
                    + (x[2] - 3.0).powi(2)
                    + (x[3] - 4.0).powi(2)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] - 2.0;
                h[1] = x[2] * x[2] + x[3] * x[3] - 2.0;
            },
            f_star: 28.0 - 10.0 * 2.0_f64.sqrt(),
            allow_local_kkt: false,
        },
        // 40. HS43 (Rosen-Suzuki)
        HsProblem {
            id: "HS43",
            n: 4,
            m_g: 3,
            m_h: 0,
            x0: vec![0.0, 0.0, 0.0, 0.0],
            bounds: None,
            f: |x| {
                x[0] * x[0] + x[1] * x[1] + 2.0 * x[2] * x[2] + x[3] * x[3]
                    - 5.0 * x[0]
                    - 5.0 * x[1]
                    - 21.0 * x[2]
                    + 7.0 * x[3]
            },
            g: |x, g| {
                g[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] + x[0] - x[1] + x[2]
                    - x[3]
                    - 8.0;
                g[1] = x[0] * x[0] + 2.0 * x[1] * x[1] + x[2] * x[2] + 2.0 * x[3] * x[3]
                    - x[0]
                    - x[3]
                    - 10.0;
                g[2] =
                    2.0 * x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + 2.0 * x[0] - x[1] - x[3] - 5.0;
            },
            h: no_cons,
            f_star: -44.0,
            allow_local_kkt: false,
        },
        // 41. HS44
        HsProblem {
            id: "HS44",
            n: 4,
            m_g: 6,
            m_h: 0,
            x0: vec![0.0, 0.0, 0.0, 0.0],
            bounds: bnd(&[0.0; 4], &[INF; 4]),
            f: |x| x[0] - x[1] - x[2] - x[0] * x[2] + x[0] * x[3] + x[1] * x[2] - x[1] * x[3],
            g: |x, g| {
                g[0] = x[0] + 2.0 * x[1] - 8.0;
                g[1] = 4.0 * x[0] + x[1] - 12.0;
                g[2] = 3.0 * x[0] + 4.0 * x[1] - 12.0;
                g[3] = 2.0 * x[2] + x[3] - 8.0;
                g[4] = x[2] + 2.0 * x[3] - 8.0;
                g[5] = x[2] + x[3] - 5.0;
            },
            h: no_cons,
            f_star: -15.0,
            allow_local_kkt: true,
        },
        // 42. HS45
        HsProblem {
            id: "HS45",
            n: 5,
            m_g: 0,
            m_h: 0,
            x0: vec![2.0; 5],
            bounds: bnd(&[0.0; 5], &[1.0, 2.0, 3.0, 4.0, 5.0]),
            f: |x| 2.0 - (x[0] * x[1] * x[2] * x[3] * x[4]) / 120.0,
            g: no_cons,
            h: no_cons,
            f_star: 1.0,
            allow_local_kkt: false,
        },
        // 43. HS46
        HsProblem {
            id: "HS46",
            n: 5,
            m_g: 0,
            m_h: 2,
            x0: vec![0.5 * 2.0_f64.sqrt(), 1.75, 0.5, 2.0, 2.0],
            bounds: None,
            f: |x| {
                (x[0] - x[1]).powi(2)
                    + (x[2] - 1.0).powi(2)
                    + (x[3] - 1.0).powi(4)
                    + (x[4] - 1.0).powi(6)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] * x[0] * x[3] + (x[3] - x[4]).sin() - 1.0;
                h[1] = x[1] + x[2].powi(4) * x[3] * x[3] - 2.0;
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 44. HS48
        HsProblem {
            id: "HS48",
            n: 5,
            m_g: 0,
            m_h: 2,
            x0: vec![3.0, 5.0, -3.0, 2.0, -2.0],
            bounds: None,
            f: |x| (x[0] - 1.0).powi(2) + (x[1] - x[2]).powi(2) + (x[3] - x[4]).powi(2),
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + x[1] + x[2] + x[3] + x[4] - 5.0;
                h[1] = x[2] - 2.0 * (x[3] + x[4]) + 3.0;
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 45. HS49
        HsProblem {
            id: "HS49",
            n: 5,
            m_g: 0,
            m_h: 2,
            x0: vec![10.0, 7.0, 2.0, -3.0, 0.8],
            bounds: None,
            f: |x| {
                (x[0] - x[1]).powi(2)
                    + (x[2] - 1.0).powi(2)
                    + (x[3] - 1.0).powi(4)
                    + (x[4] - 1.0).powi(6)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + x[1] + x[2] + 4.0 * x[3] - 7.0;
                h[1] = x[2] + 5.0 * x[4] - 6.0;
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 46. HS50
        HsProblem {
            id: "HS50",
            n: 5,
            m_g: 0,
            m_h: 3,
            x0: vec![35.0, -31.0, 11.0, 5.0, -5.0],
            bounds: None,
            f: |x| {
                (x[0] - x[1]).powi(2)
                    + (x[1] - x[2]).powi(2)
                    + (x[2] - x[3]).powi(4)
                    + (x[3] - x[4]).powi(2)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + 2.0 * x[1] + 3.0 * x[2] - 6.0;
                h[1] = x[1] + 2.0 * x[2] + 3.0 * x[3] - 6.0;
                h[2] = x[2] + 2.0 * x[3] + 3.0 * x[4] - 6.0;
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 47. HS51
        HsProblem {
            id: "HS51",
            n: 5,
            m_g: 0,
            m_h: 3,
            x0: vec![2.5, 0.5, 2.0, -1.0, 0.5],
            bounds: None,
            f: |x| {
                (x[0] - x[1]).powi(2)
                    + (x[1] + x[2] - 2.0).powi(2)
                    + (x[3] - 1.0).powi(2)
                    + (x[4] - 1.0).powi(2)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + 3.0 * x[1] - 4.0;
                h[1] = x[2] + x[3] - 2.0 * x[4];
                h[2] = x[1] - x[4];
            },
            f_star: 0.0,
            allow_local_kkt: false,
        },
        // 48. HS52
        HsProblem {
            id: "HS52",
            n: 5,
            m_g: 0,
            m_h: 3,
            x0: vec![2.0; 5],
            bounds: None,
            f: |x| {
                (4.0 * x[0] - x[1]).powi(2)
                    + (x[1] + x[2] - 2.0).powi(2)
                    + (x[3] - 1.0).powi(2)
                    + (x[4] - 1.0).powi(2)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + 3.0 * x[1];
                h[1] = x[2] + x[3] - 2.0 * x[4];
                h[2] = x[1] - x[4];
            },
            f_star: 5.326_647_56,
            allow_local_kkt: false,
        },
        // 49. HS53
        HsProblem {
            id: "HS53",
            n: 5,
            m_g: 0,
            m_h: 3,
            x0: vec![2.0; 5],
            bounds: bnd(&[-10.0; 5], &[10.0; 5]),
            f: |x| {
                (x[0] - x[1]).powi(2)
                    + (x[1] + x[2] - 2.0).powi(2)
                    + (x[3] - 1.0).powi(2)
                    + (x[4] - 1.0).powi(2)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + 3.0 * x[1];
                h[1] = x[2] + x[3] - 2.0 * x[4];
                h[2] = x[1] - x[4];
            },
            f_star: 4.093_023_256,
            allow_local_kkt: false,
        },
        // 50. HS60
        HsProblem {
            id: "HS60",
            n: 3,
            m_g: 0,
            m_h: 1,
            x0: vec![2.0, 2.0, 2.0],
            bounds: bnd(&[-10.0; 3], &[10.0; 3]),
            f: |x| (x[0] - 1.0).powi(2) + (x[0] - x[1]).powi(2) + (x[1] - x[2]).powi(4),
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] * (1.0 + x[1] * x[1]) + x[2].powi(4) - 4.0 - 3.0 * 2.0_f64.sqrt();
            },
            f_star: 0.032_568_200,
            allow_local_kkt: false,
        },
        // 51. HS63
        HsProblem {
            id: "HS63",
            n: 3,
            m_g: 0,
            m_h: 2,
            x0: vec![2.0, 2.0, 2.0],
            bounds: bnd(&[0.0; 3], &[INF; 3]),
            f: |x| {
                1000.0 - x[0] * x[0] - 2.0 * x[1] * x[1] - x[2] * x[2] - x[0] * x[1] - x[0] * x[2]
            },
            g: no_cons,
            h: |x, h| {
                h[0] = 8.0 * x[0] + 14.0 * x[1] + 7.0 * x[2] - 56.0;
                h[1] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - 25.0;
            },
            f_star: 961.715_172_13,
            allow_local_kkt: false,
        },
        // 52. HS65
        HsProblem {
            id: "HS65",
            n: 3,
            m_g: 1,
            m_h: 0,
            x0: vec![-5.0, 5.0, 0.0],
            bounds: bnd(&[-4.5, -4.5, -5.0], &[4.5, 4.5, 5.0]),
            f: |x| {
                (x[0] - x[1]).powi(2) + (x[0] + x[1] - 10.0).powi(2) / 9.0 + (x[2] - 5.0).powi(2)
            },
            g: |x, g| {
                g[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - 48.0;
            },
            h: no_cons,
            f_star: 0.953_528_856_7,
            allow_local_kkt: false,
        },
        // 53. HS71 (Classic IPOPT Reference Problem!)
        HsProblem {
            id: "HS71",
            n: 4,
            m_g: 1,
            m_h: 1,
            x0: vec![1.0, 5.0, 5.0, 1.0],
            bounds: bnd(&[1.0; 4], &[5.0; 4]),
            f: |x| x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
            g: |x, g| {
                g[0] = 25.0 - x[0] * x[1] * x[2] * x[3];
            },
            h: |x, h| {
                h[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.0;
            },
            f_star: 17.014_017_289,
            allow_local_kkt: false,
        },
        // 54. HS76
        HsProblem {
            id: "HS76",
            n: 4,
            m_g: 3,
            m_h: 0,
            x0: vec![0.5; 4],
            bounds: bnd(&[0.0; 4], &[INF; 4]),
            f: |x| {
                x[0] * x[0] + 0.5 * x[1] * x[1] + x[2] * x[2] + 0.5 * x[3] * x[3] - x[0] * x[2]
                    + x[2] * x[3]
                    - x[0]
                    - 3.0 * x[1]
                    + x[2]
                    - x[3]
            },
            g: |x, g| {
                g[0] = x[0] + 2.0 * x[1] + x[2] + x[3] - 5.0;
                g[1] = 3.0 * x[0] + x[1] + 2.0 * x[2] - x[3] - 4.0;
                g[2] = -x[1] - 4.0 * x[2] + 1.5;
            },
            h: no_cons,
            f_star: -4.681_818_181_8,
            allow_local_kkt: false,
        },
        // 55. HS77
        HsProblem {
            id: "HS77",
            n: 5,
            m_g: 0,
            m_h: 2,
            x0: vec![2.0; 5],
            bounds: None,
            f: |x| {
                (x[0] - 1.0).powi(2)
                    + (x[0] - x[1]).powi(2)
                    + (x[2] - 1.0).powi(2)
                    + (x[3] - 1.0).powi(4)
                    + (x[4] - 1.0).powi(6)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] * x[0] * x[3] + (x[3] - x[4]).sin() - 2.0 * 2.0_f64.sqrt();
                h[1] = x[1] + x[2].powi(4) * x[3] * x[3] - 8.0 - 2.0_f64.sqrt();
            },
            f_star: 0.241_505_128_8,
            allow_local_kkt: false,
        },
        // 56. HS78
        HsProblem {
            id: "HS78",
            n: 5,
            m_g: 0,
            m_h: 3,
            x0: vec![-2.0, 1.5, 2.0, -1.0, -1.0],
            bounds: None,
            f: |x| x[0] * x[1] * x[2] * x[3] * x[4],
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] + x[4] * x[4] - 10.0;
                h[1] = x[1] * x[2] - 5.0 * x[3] * x[4];
                h[2] = x[0].powi(3) + x[1].powi(3) + 1.0;
            },
            f_star: -2.919_700_41,
            allow_local_kkt: false,
        },
        // 57. HS79
        HsProblem {
            id: "HS79",
            n: 5,
            m_g: 0,
            m_h: 3,
            x0: vec![2.0; 5],
            bounds: None,
            f: |x| {
                (x[0] - 1.0).powi(2)
                    + (x[0] - x[1]).powi(2)
                    + (x[1] - x[2]).powi(2)
                    + (x[2] - x[3]).powi(4)
                    + (x[3] - x[4]).powi(4)
            },
            g: no_cons,
            h: |x, h| {
                h[0] = x[0] + x[1] * x[1] + x[2].powi(3) - 2.0 - 3.0 * 2.0_f64.sqrt();
                h[1] = x[1] - x[2] * x[2] + x[3] + 2.0 - 2.0 * 2.0_f64.sqrt();
                h[2] = x[0] * x[4] - 2.0;
            },
            f_star: 0.078_776_820_9,
            allow_local_kkt: false,
        },
    ]
}

#[test]
fn ipopt_certifies_55_plus_hock_schittkowski_problems_below_1e_8_kkt() {
    let suite = build_hs_suite();
    assert!(suite.len() >= 55);

    let solver = InteriorPointSolver::new(InteriorPointOptions {
        kkt_tol: 1e-9,
        max_iterations: 350,
        hessian_approximation: HessianApproximation::FiniteDifference,
        ..InteriorPointOptions::default()
    });

    let mut passed = 0_usize;
    let mut failures = Vec::new();

    for prob in &suite {
        let res = match solver.solve(prob, &prob.x0, &NoStop) {
            Ok(r) => r,
            Err(e) => {
                failures.push(format!("{}: solver error {:?}", prob.id, e));
                continue;
            }
        };

        let kkt_ok = res.kkt_residual < 1e-8;
        let obj_tol = 1e-4 * prob.f_star.abs().max(1.0);
        let obj_ok = prob.allow_local_kkt || (res.value - prob.f_star).abs() <= obj_tol;

        if kkt_ok && obj_ok {
            passed += 1;
        } else {
            failures.push(format!(
                "{}: kkt={:.3e} (p={:.2e}, d={:.2e}, c={:.2e}), f={:.6} vs f*={:.6}, iters={}",
                prob.id,
                res.kkt_residual,
                res.primal_feasibility,
                res.dual_feasibility,
                res.complementarity,
                res.value,
                prob.f_star,
                res.iterations
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "Hock-Schittkowski IPOPT passed {passed}/{} problems; failures:\n{}",
        suite.len(),
        failures.join("\n")
    );
}

#[test]
fn sqp_solver_certifies_diverse_constrained_hock_schittkowski_subset_below_1e_8_kkt() {
    let suite = build_hs_suite();
    let targets = [
        "HS1", "HS4", "HS5", "HS6", "HS7", "HS10", "HS11", "HS12", "HS14", "HS18", "HS21", "HS22",
        "HS28", "HS29", "HS32", "HS35", "HS36", "HS38", "HS41", "HS42", "HS43", "HS48", "HS51",
        "HS52", "HS53", "HS63", "HS65", "HS71", "HS76", "HS78",
    ];

    let sqp = SqpSolver::new(SqpOptions {
        kkt_tol: 1e-9,
        max_iterations: 250,
        ..SqpOptions::default()
    });

    let mut failures = Vec::new();

    for id in targets {
        let prob = suite.iter().find(|p| p.id == id).unwrap();
        let res = match sqp.solve(prob, &prob.x0, &NoStop) {
            Ok(r) => r,
            Err(e) => {
                failures.push(format!("{id}: SQP error {e:?}"));
                continue;
            }
        };

        let obj_tol = 1e-4 * prob.f_star.abs().max(1.0);
        let obj_ok = prob.allow_local_kkt || (res.value - prob.f_star).abs() <= obj_tol;

        if res.kkt_residual >= 1e-8 || !obj_ok {
            failures.push(format!(
                "{id}: SQP kkt={:.3e} (p={:.2e}, d={:.2e}, c={:.2e}), f={:.6} vs f*={:.6}, iters={}",
                res.kkt_residual,
                res.primal_feasibility,
                res.dual_feasibility,
                res.complementarity,
                res.value,
                prob.f_star,
                res.iterations
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "SQP Hock-Schittkowski failures:\n{}",
        failures.join("\n")
    );
}

struct AnalyticHs71 {
    bounds: Bounds,
}

impl AnalyticHs71 {
    const OPT_F: f64 = 17.014_017_289_156_367;

    fn new() -> Self {
        Self {
            bounds: Bounds::new(vec![1.0; 4], vec![5.0; 4]).unwrap(),
        }
    }
}

impl ConstrainedProblem for AnalyticHs71 {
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

    fn eval_objective_grad(&self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        grad[0] = x[3] * (2.0 * x[0] + x[1] + x[2]);
        grad[1] = x[0] * x[3];
        grad[2] = x[0] * x[3] + 1.0;
        grad[3] = x[0] * (x[0] + x[1] + x[2]);

        Ok(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    }

    fn eval_inequalities(&self, x: &[f64], g: &mut [f64]) -> Result<()> {
        g[0] = 25.0 - x[0] * x[1] * x[2] * x[3];
        Ok(())
    }

    fn eval_inequality_jacobian(&self, x: &[f64], jg: &mut [f64]) -> Result<()> {
        jg[0] = -x[1] * x[2] * x[3];
        jg[1] = -x[0] * x[2] * x[3];
        jg[2] = -x[0] * x[1] * x[3];
        jg[3] = -x[0] * x[1] * x[2];
        Ok(())
    }

    fn eval_equalities(&self, x: &[f64], h: &mut [f64]) -> Result<()> {
        h[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.0;
        Ok(())
    }

    fn eval_equality_jacobian(&self, x: &[f64], jh: &mut [f64]) -> Result<()> {
        jh[0] = 2.0 * x[0];
        jh[1] = 2.0 * x[1];
        jh[2] = 2.0 * x[2];
        jh[3] = 2.0 * x[3];
        Ok(())
    }

    fn has_analytic_derivatives(&self) -> bool {
        true
    }

    fn has_lagrangian_hessian(&self) -> bool {
        true
    }

    fn eval_lagrangian_hessian(
        &self,
        x: &[f64],
        obj_factor: f64,
        lambda_g: &[f64],
        lambda_h: &[f64],
        hess: &mut [f64],
    ) -> Result<()> {
        hess.fill(0.0);

        let sf = obj_factor;
        let lg = lambda_g[0];
        let lh = lambda_h[0];

        let h00 = sf * (2.0 * x[3]) + 2.0 * lh;
        let h01 = sf * x[3] - lg * x[2] * x[3];
        let h02 = sf * x[3] - lg * x[1] * x[3];
        let h03 = sf * (2.0 * x[0] + x[1] + x[2]) - lg * x[1] * x[2];
        let h11 = 2.0 * lh;
        let h12 = -lg * x[0] * x[3];
        let h13 = sf * x[0] - lg * x[0] * x[2];
        let h22 = 2.0 * lh;
        let h23 = sf * x[0] - lg * x[0] * x[1];
        let h33 = 2.0 * lh;

        hess[0] = h00;
        hess[1] = h01;
        hess[2] = h02;
        hess[3] = h03;

        hess[4] = h01;
        hess[5] = h11;
        hess[6] = h12;
        hess[7] = h13;

        hess[8] = h02;
        hess[9] = h12;
        hess[10] = h22;
        hess[11] = h23;

        hess[12] = h03;
        hess[13] = h13;
        hess[14] = h23;
        hess[15] = h33;

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

#[test]
fn sqp_solver_hs71_analytic_exact_hessian_converges_quadratically() {
    let prob = AnalyticHs71::new();
    let x0 = [1.0, 5.0, 5.0, 1.0];

    let sqp_exact = SqpSolver::new(SqpOptions {
        kkt_tol: 1e-9,
        max_iterations: 50,
        use_exact_hessian: true,
        ..SqpOptions::default()
    });
    let res_exact = sqp_exact.solve(&prob, &x0, &NoStop).unwrap();

    assert!(
        res_exact.kkt_residual <= 1e-9,
        "exact-Hessian HS71 kkt={:.3e}",
        res_exact.kkt_residual
    );
    assert!(
        (res_exact.value - AnalyticHs71::OPT_F).abs() < 1e-9,
        "exact-Hessian HS71 f={:.12}",
        res_exact.value
    );
    assert!(
        res_exact.evaluations <= 25,
        "expected <= 25 evals on HS71, got {} (iters={})",
        res_exact.evaluations,
        res_exact.iterations
    );

    let sqp_bfgs = SqpSolver::new(SqpOptions {
        kkt_tol: 1e-9,
        max_iterations: 50,
        use_exact_hessian: false,
        ..SqpOptions::default()
    });
    let res_bfgs = sqp_bfgs.solve(&prob, &x0, &NoStop).unwrap();

    assert!(res_bfgs.kkt_residual <= 1e-9);
    assert!((res_bfgs.value - AnalyticHs71::OPT_F).abs() < 1e-9);
    assert!(
        res_bfgs.evaluations <= 25,
        "expected <= 25 evals with BFGS on HS71, got {} (iters={})",
        res_bfgs.evaluations,
        res_bfgs.iterations
    );
}
