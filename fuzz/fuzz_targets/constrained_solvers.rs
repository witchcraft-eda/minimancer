#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use minimancer::{
    Bounds, ConstrainedProblem, InteriorPointOptions, InteriorPointSolver, NoStop, Result,
    SqpOptions, SqpSolver,
};

struct FuzzQp {
    q0: f64,
    q1: f64,
    t0: f64,
    t1: f64,
    c_rhs: f64,
    bounds: Bounds,
}

impl ConstrainedProblem for FuzzQp {
    fn dim(&self) -> usize {
        2
    }

    fn num_inequalities(&self) -> usize {
        1
    }

    fn num_equalities(&self) -> usize {
        0
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok(self.q0 * (x[0] - self.t0).powi(2) + self.q1 * (x[1] - self.t1).powi(2))
    }

    fn eval_inequalities(&self, x: &[f64], g: &mut [f64]) -> Result<()> {
        g[0] = x[0] + x[1] - self.c_rhs;
        Ok(())
    }

    fn eval_equalities(&self, _x: &[f64], _h: &mut [f64]) -> Result<()> {
        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

fn read_finite(data: &[u8], off: &mut usize) -> f64 {
    if *off + 8 > data.len() {
        return 0.0;
    }

    let mut arr = [0u8; 8];
    arr.copy_from_slice(&data[*off..*off + 8]);
    *off += 8;
    let v = f64::from_le_bytes(arr);

    if v.is_finite() {
        v.clamp(-20.0, 20.0)
    } else {
        0.0
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 56 {
        return;
    }

    let mut off = 0_usize;
    let q0 = read_finite(data, &mut off).abs().max(0.05);
    let q1 = read_finite(data, &mut off).abs().max(0.05);
    let t0 = read_finite(data, &mut off);
    let t1 = read_finite(data, &mut off);
    let c_rhs = read_finite(data, &mut off);
    let x0_0 = read_finite(data, &mut off);
    let x0_1 = read_finite(data, &mut off);

    let Ok(bounds) = Bounds::new(vec![-10.0, -10.0], vec![10.0, 10.0]) else {
        return;
    };

    let prob = FuzzQp {
        q0,
        q1,
        t0,
        t1,
        c_rhs,
        bounds,
    };
    let x0 = [x0_0.clamp(-9.0, 9.0), x0_1.clamp(-9.0, 9.0)];

    let sqp = SqpSolver::new(SqpOptions {
        max_iterations: 25,
        ..SqpOptions::default()
    });
    let _ = sqp.solve(&prob, &x0, &NoStop);

    let ipopt = InteriorPointSolver::new(InteriorPointOptions {
        max_iterations: 25,
        ..InteriorPointOptions::default()
    });
    let _ = ipopt.solve(&prob, &x0, &NoStop);
});
