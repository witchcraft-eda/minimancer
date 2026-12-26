//! All 35 standard Moré–Garbow–Hillström (1981) nonlinear least-squares benchmark
//! problems (`ACM TOMS Algorithm 566`), certifying [`LmSolver`] convergence across
//! every classic badly-scaled, singular, nonzero-residual, and high-dimensional test case.

use minimancer_core::{LeastSquaresResidual, NoStop, Result};
use minimancer_local::{LmOptions, LmSolver};

struct MghProblem {
    id: usize,
    name: &'static str,
    n: usize,
    m: usize,
    x0: Vec<f64>,
    /// Certified reference sum of squares `sum(r_i^2)` (equals `2 * cost`).
    expected_ssq: f64,
    tol: f64,
    eval: fn(&[f64], &mut [f64]),
}

impl LeastSquaresResidual for MghProblem {
    fn dim(&self) -> usize {
        self.n
    }

    fn num_residuals(&self) -> usize {
        self.m
    }

    fn eval_residuals(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        (self.eval)(x, out);
        Ok(())
    }
}

fn eval_01_rosenbrock(x: &[f64], r: &mut [f64]) {
    r[0] = 10.0 * (x[1] - x[0] * x[0]);
    r[1] = 1.0 - x[0];
}

fn eval_02_freudenstein_roth(x: &[f64], r: &mut [f64]) {
    r[0] = -13.0 + x[0] + ((5.0 - x[1]) * x[1] - 2.0) * x[1];
    r[1] = -29.0 + x[0] + ((x[1] + 1.0) * x[1] - 14.0) * x[1];
}

fn eval_03_powell_badly_scaled(x: &[f64], r: &mut [f64]) {
    r[0] = 1.0e4 * x[0] * x[1] - 1.0;
    r[1] = (-x[0]).exp() + (-x[1]).exp() - 1.0001;
}

fn eval_04_brown_badly_scaled(x: &[f64], r: &mut [f64]) {
    r[0] = x[0] - 1.0e6;
    r[1] = x[1] - 2.0e-6;
    r[2] = x[0] * x[1] - 2.0;
}

fn eval_05_beale(x: &[f64], r: &mut [f64]) {
    let y = [1.5, 2.25, 2.625];

    for (i, &yi) in y.iter().enumerate() {
        r[i] = yi - x[0] * (1.0 - x[1].powi((i + 1) as i32));
    }
}

fn eval_06_jennrich_sampson(x: &[f64], r: &mut [f64]) {
    for (i, slot) in r.iter_mut().enumerate() {
        let k = (i + 1) as f64;
        *slot = 2.0 + 2.0 * k - ((k * x[0]).exp() + (k * x[1]).exp());
    }
}

fn eval_07_helical_valley(x: &[f64], r: &mut [f64]) {
    let mut theta = (x[1] / x[0]).atan() / core::f64::consts::TAU;

    if x[0] < 0.0 {
        theta += 0.5;
    }

    r[0] = 10.0 * (x[2] - 10.0 * theta);
    r[1] = 10.0 * ((x[0] * x[0] + x[1] * x[1]).sqrt() - 1.0);
    r[2] = x[2];
}

fn eval_08_bard(x: &[f64], r: &mut [f64]) {
    const Y: [f64; 15] = [
        0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.10, 4.39,
    ];

    for (i, &yi) in Y.iter().enumerate() {
        let u = (i + 1) as f64;
        let v = (16 - (i + 1)) as f64;
        let w = u.min(v);
        r[i] = yi - (x[0] + u / (v * x[1] + w * x[2]));
    }
}

fn eval_09_gaussian(x: &[f64], r: &mut [f64]) {
    const Y: [f64; 15] = [
        0.0009, 0.0044, 0.0175, 0.0540, 0.1295, 0.2420, 0.3521, 0.3989, 0.3521, 0.2420, 0.1295,
        0.0540, 0.0175, 0.0044, 0.0009,
    ];

    for (i, &yi) in Y.iter().enumerate() {
        let t = (8.0 - (i + 1) as f64) / 2.0;
        let diff = t - x[2];
        r[i] = x[0] * (-0.5 * x[1] * diff * diff).exp() - yi;
    }
}

fn eval_10_meyer(x: &[f64], r: &mut [f64]) {
    const Y: [f64; 16] = [
        34780.0, 28610.0, 23650.0, 19630.0, 16370.0, 13720.0, 11540.0, 9744.0, 8261.0, 7030.0,
        6005.0, 5147.0, 4427.0, 3820.0, 3307.0, 2872.0,
    ];

    for (i, &yi) in Y.iter().enumerate() {
        let t = 45.0 + 5.0 * ((i + 1) as f64);
        r[i] = x[0] * (x[1] / (t + x[2])).exp() - yi;
    }
}

fn eval_11_gulf_rd(x: &[f64], r: &mut [f64]) {
    for (i, slot) in r.iter_mut().enumerate() {
        let k = (i + 1) as f64;
        let t = k / 100.0;
        let y = 25.0 + (-50.0 * t.ln()).powf(2.0 / 3.0);
        let diff = (y - x[1]).abs();
        *slot = (-(diff.powf(x[2])) / x[0]).exp() - t;
    }
}

fn eval_12_box_3d(x: &[f64], r: &mut [f64]) {
    for (i, slot) in r.iter_mut().enumerate() {
        let t = 0.1 * ((i + 1) as f64);
        *slot = (-t * x[0]).exp() - (-t * x[1]).exp() - x[2] * ((-t).exp() - (-10.0 * t).exp());
    }
}

fn eval_13_powell_singular(x: &[f64], r: &mut [f64]) {
    r[0] = x[0] + 10.0 * x[1];
    r[1] = 5.0_f64.sqrt() * (x[2] - x[3]);
    r[2] = (x[1] - 2.0 * x[2]).powi(2);
    r[3] = 10.0_f64.sqrt() * (x[0] - x[3]).powi(2);
}

fn eval_14_wood(x: &[f64], r: &mut [f64]) {
    r[0] = 10.0 * (x[1] - x[0] * x[0]);
    r[1] = 1.0 - x[0];
    r[2] = 90.0_f64.sqrt() * (x[3] - x[2] * x[2]);
    r[3] = 1.0 - x[2];
    r[4] = 10.0_f64.sqrt() * (x[1] + x[3] - 2.0);
    r[5] = (x[1] - x[3]) / 10.0_f64.sqrt();
}

fn eval_15_kowalik_osborne(x: &[f64], r: &mut [f64]) {
    const Y: [f64; 11] = [
        0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246,
    ];
    const U: [f64; 11] = [
        4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625,
    ];

    for i in 0..11 {
        let u = U[i];
        let num = x[0] * (u * u + u * x[1]);
        let den = u * u + u * x[2] + x[3];
        r[i] = Y[i] - num / den;
    }
}

fn eval_16_brown_dennis(x: &[f64], r: &mut [f64]) {
    for (i, slot) in r.iter_mut().enumerate() {
        let t = ((i + 1) as f64) / 5.0;
        let a = x[0] + t * x[1] - t.exp();
        let b = x[2] + x[3] * t.sin() - t.cos();
        *slot = a * a + b * b;
    }
}

fn eval_17_osborne_1(x: &[f64], r: &mut [f64]) {
    const Y: [f64; 33] = [
        0.844, 0.908, 0.932, 0.936, 0.925, 0.908, 0.881, 0.850, 0.818, 0.784, 0.751, 0.718, 0.685,
        0.658, 0.628, 0.603, 0.580, 0.558, 0.538, 0.522, 0.506, 0.490, 0.478, 0.467, 0.457, 0.448,
        0.438, 0.431, 0.424, 0.420, 0.414, 0.411, 0.406,
    ];

    for (i, &yi) in Y.iter().enumerate() {
        let t = 10.0 * (i as f64);
        r[i] = yi - (x[0] + x[1] * (-t * x[3]).exp() + x[2] * (-t * x[4]).exp());
    }
}

fn eval_18_biggs_exp6(x: &[f64], r: &mut [f64]) {
    for (i, slot) in r.iter_mut().enumerate() {
        let t = 0.1 * ((i + 1) as f64);
        let y = (-t).exp() - 5.0 * (-10.0 * t).exp() + 3.0 * (-4.0 * t).exp();
        *slot = x[2] * (-t * x[0]).exp() - x[3] * (-t * x[1]).exp() + x[5] * (-t * x[4]).exp() - y;
    }
}

fn eval_19_osborne_2(x: &[f64], r: &mut [f64]) {
    const Y: [f64; 65] = [
        1.366, 1.191, 1.112, 1.013, 0.991, 0.885, 0.831, 0.847, 0.786, 0.725, 0.746, 0.679, 0.608,
        0.655, 0.616, 0.606, 0.602, 0.626, 0.651, 0.724, 0.649, 0.649, 0.694, 0.644, 0.624, 0.661,
        0.612, 0.558, 0.533, 0.495, 0.500, 0.423, 0.395, 0.375, 0.372, 0.391, 0.396, 0.405, 0.428,
        0.429, 0.523, 0.562, 0.607, 0.653, 0.672, 0.708, 0.633, 0.668, 0.645, 0.632, 0.591, 0.559,
        0.597, 0.625, 0.739, 0.710, 0.729, 0.720, 0.636, 0.581, 0.428, 0.292, 0.162, 0.098, 0.054,
    ];

    for (i, &yi) in Y.iter().enumerate() {
        let t = (i as f64) / 10.0;
        let model = x[0] * (-t * x[4]).exp()
            + x[1] * (-x[5] * (t - x[8]).powi(2)).exp()
            + x[2] * (-x[6] * (t - x[9]).powi(2)).exp()
            + x[3] * (-x[7] * (t - x[10]).powi(2)).exp();
        r[i] = yi - model;
    }
}

fn eval_20_watson(x: &[f64], r: &mut [f64]) {
    let n = x.len();

    for (i, slot) in r.iter_mut().enumerate().take(29) {
        let t = ((i + 1) as f64) / 29.0;
        let mut sum1 = 0.0;
        let mut sum2 = 0.0;
        let mut tp = 1.0;

        for (j, &xj) in x.iter().enumerate() {
            if j >= 1 {
                sum1 += (j as f64) * xj * tp;
                tp *= t;
            }
        }

        let mut tp2 = 1.0;

        for &xj in x.iter().take(n) {
            sum2 += xj * tp2;
            tp2 *= t;
        }

        *slot = sum1 - sum2 * sum2 - 1.0;
    }

    r[29] = x[0];
    r[30] = x[1] - x[0] * x[0] - 1.0;
}

fn eval_21_extended_rosenbrock(x: &[f64], r: &mut [f64]) {
    for i in (0..x.len()).step_by(2) {
        r[i] = 10.0 * (x[i + 1] - x[i] * x[i]);
        r[i + 1] = 1.0 - x[i];
    }
}

fn eval_22_extended_powell_singular(x: &[f64], r: &mut [f64]) {
    for i in (0..x.len()).step_by(4) {
        r[i] = x[i] + 10.0 * x[i + 1];
        r[i + 1] = 5.0_f64.sqrt() * (x[i + 2] - x[i + 3]);
        r[i + 2] = (x[i + 1] - 2.0 * x[i + 2]).powi(2);
        r[i + 3] = 10.0_f64.sqrt() * (x[i] - x[i + 3]).powi(2);
    }
}

fn eval_23_penalty_i(x: &[f64], r: &mut [f64]) {
    let a = 1.0e-5_f64.sqrt();
    let mut sum_sq = 0.0;

    for (i, &xi) in x.iter().enumerate() {
        r[i] = a * (xi - 1.0);
        sum_sq += xi * xi;
    }

    r[x.len()] = sum_sq - 0.25;
}

fn eval_24_penalty_ii(x: &[f64], r: &mut [f64]) {
    let n = x.len();
    let a = 1.0e-5_f64.sqrt();

    r[0] = x[0] - 0.2;

    for i in 1..n {
        let k = (i + 1) as f64;
        let y = (k / 10.0).exp() + ((k - 1.0) / 10.0).exp();
        r[i] = a * ((x[i] / 10.0).exp() + (x[i - 1] / 10.0).exp() - y);
    }

    for (i, slot) in r.iter_mut().enumerate().take(2 * n - 1).skip(n) {
        let idx = i - n + 1;
        *slot = a * ((x[idx] / 10.0).exp() - (-0.1_f64).exp());
    }

    let mut sum = 0.0;

    for (j, &xj) in x.iter().enumerate() {
        sum += ((n - j) as f64) * xj * xj;
    }

    r[2 * n - 1] = sum - 1.0;
}

fn eval_25_variably_dimensioned(x: &[f64], r: &mut [f64]) {
    let n = x.len();
    let mut s = 0.0;

    for (i, &xi) in x.iter().enumerate() {
        r[i] = xi - 1.0;
        s += ((i + 1) as f64) * (xi - 1.0);
    }

    r[n] = s;
    r[n + 1] = s * s;
}

fn eval_26_trigonometric(x: &[f64], r: &mut [f64]) {
    let n = x.len() as f64;
    let sum_cos: f64 = x.iter().map(|&xi| xi.cos()).sum();

    for (i, &xi) in x.iter().enumerate() {
        let k = (i + 1) as f64;
        r[i] = n - sum_cos + k * (1.0 - xi.cos()) - xi.sin();
    }
}

fn eval_27_brown_almost_linear(x: &[f64], r: &mut [f64]) {
    let n = x.len();
    let sum: f64 = x.iter().sum();
    let prod: f64 = x.iter().product();

    for (i, &xi) in x.iter().take(n - 1).enumerate() {
        r[i] = xi + sum - (n as f64 + 1.0);
    }

    r[n - 1] = prod - 1.0;
}

fn eval_28_discrete_bvp(x: &[f64], r: &mut [f64]) {
    let n = x.len();
    let h = 1.0 / ((n + 1) as f64);

    for i in 0..n {
        let t = ((i + 1) as f64) * h;
        let x_prev = if i == 0 { 0.0 } else { x[i - 1] };
        let x_next = if i + 1 == n { 0.0 } else { x[i + 1] };
        r[i] = 2.0 * x[i] - x_prev - x_next + 0.5 * h * h * (x[i] + t + 1.0).powi(3);
    }
}

fn eval_29_discrete_integral(x: &[f64], r: &mut [f64]) {
    let n = x.len();
    let h = 1.0 / ((n + 1) as f64);

    for i in 0..n {
        let ti = ((i + 1) as f64) * h;
        let mut s1 = 0.0;
        let mut s2 = 0.0;

        for (j, &xj) in x.iter().enumerate() {
            let tj = ((j + 1) as f64) * h;
            let val = (xj + tj + 1.0).powi(3);

            if j <= i {
                s1 += tj * val;
            } else {
                s2 += (1.0 - tj) * val;
            }
        }

        r[i] = x[i] + 0.5 * h * ((1.0 - ti) * s1 + ti * s2);
    }
}

fn eval_30_broyden_tridiagonal(x: &[f64], r: &mut [f64]) {
    let n = x.len();

    for i in 0..n {
        let x_prev = if i == 0 { 0.0 } else { x[i - 1] };
        let x_next = if i + 1 == n { 0.0 } else { x[i + 1] };
        r[i] = (3.0 - 2.0 * x[i]) * x[i] - x_prev - 2.0 * x_next + 1.0;
    }
}

fn eval_31_broyden_banded(x: &[f64], r: &mut [f64]) {
    let n = x.len();

    for i in 0..n {
        let lo = i.saturating_sub(5);
        let hi = (i + 1).min(n - 1);
        let mut sum = 0.0;

        for (j, &xj) in x.iter().enumerate().take(hi + 1).skip(lo) {
            if j != i {
                sum += xj * (1.0 + xj);
            }
        }

        r[i] = x[i] * (2.0 + 5.0 * x[i] * x[i]) + 1.0 - sum;
    }
}

fn eval_32_linear_full_rank(x: &[f64], r: &mut [f64]) {
    let m = r.len() as f64;
    let sum: f64 = x.iter().sum();

    for (i, slot) in r.iter_mut().enumerate() {
        if i < x.len() {
            *slot = x[i] - (2.0 / m) * sum - 1.0;
        } else {
            *slot = -(2.0 / m) * sum - 1.0;
        }
    }
}

fn eval_33_linear_rank_1(x: &[f64], r: &mut [f64]) {
    let s: f64 = x
        .iter()
        .enumerate()
        .map(|(j, &xj)| ((j + 1) as f64) * xj)
        .sum();

    for (i, slot) in r.iter_mut().enumerate() {
        *slot = ((i + 1) as f64) * s - 1.0;
    }
}

fn eval_34_linear_rank_1_zero_cols(x: &[f64], r: &mut [f64]) {
    let m = r.len();
    let n = x.len();
    let s: f64 = x
        .iter()
        .enumerate()
        .skip(1)
        .take(n.saturating_sub(2))
        .map(|(j, &xj)| ((j + 1) as f64) * xj)
        .sum();

    r[0] = -1.0;

    for (i, slot) in r.iter_mut().enumerate().take(m - 1).skip(1) {
        *slot = (i as f64) * s - 1.0;
    }

    r[m - 1] = -1.0;
}

fn eval_35_chebyquad(x: &[f64], r: &mut [f64]) {
    let n = x.len();
    let m = r.len();

    r.fill(0.0);

    for &xj in x {
        let t_arg = 2.0 * xj - 1.0;
        let mut t_prev = 1.0;
        let mut t_curr = t_arg;

        r[0] += t_curr;

        for slot in r.iter_mut().take(m).skip(1) {
            let t_next = 2.0 * t_arg * t_curr - t_prev;
            *slot += t_next;
            t_prev = t_curr;
            t_curr = t_next;
        }
    }

    let nf = n as f64;

    for (i, slot) in r.iter_mut().enumerate() {
        let k = (i + 1) as f64;
        let exact = if (i + 1) % 2 == 0 {
            -1.0 / (k * k - 1.0)
        } else {
            0.0
        };
        *slot = (*slot / nf) - exact;
    }
}

fn build_mgh35() -> Vec<MghProblem> {
    let n10 = 10usize;
    let h10 = 1.0 / ((n10 + 1) as f64);
    let x0_bvp: Vec<f64> = (1..=n10)
        .map(|i| {
            let t = (i as f64) * h10;
            t * (t - 1.0)
        })
        .collect();

    vec![
        MghProblem {
            id: 1,
            name: "Rosenbrock",
            n: 2,
            m: 2,
            x0: vec![-1.2, 1.0],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_01_rosenbrock,
        },
        MghProblem {
            id: 2,
            name: "Freudenstein and Roth",
            n: 2,
            m: 2,
            x0: vec![0.5, -2.0],
            expected_ssq: 48.984_253_679_240_0,
            tol: 1e-6,
            eval: eval_02_freudenstein_roth,
        },
        MghProblem {
            id: 3,
            name: "Powell badly scaled",
            n: 2,
            m: 2,
            x0: vec![0.0, 1.0],
            expected_ssq: 0.0,
            tol: 1e-10,
            eval: eval_03_powell_badly_scaled,
        },
        MghProblem {
            id: 4,
            name: "Brown badly scaled",
            n: 2,
            m: 3,
            x0: vec![1.0, 1.0],
            expected_ssq: 0.0,
            tol: 1e-10,
            eval: eval_04_brown_badly_scaled,
        },
        MghProblem {
            id: 5,
            name: "Beale",
            n: 2,
            m: 3,
            x0: vec![1.0, 1.0],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_05_beale,
        },
        MghProblem {
            id: 6,
            name: "Jennrich and Sampson",
            n: 2,
            m: 10,
            x0: vec![0.3, 0.4],
            expected_ssq: 124.362_182_355_614_8,
            tol: 1e-5,
            eval: eval_06_jennrich_sampson,
        },
        MghProblem {
            id: 7,
            name: "Helical valley",
            n: 3,
            m: 3,
            x0: vec![-1.0, 0.0, 0.0],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_07_helical_valley,
        },
        MghProblem {
            id: 8,
            name: "Bard",
            n: 3,
            m: 15,
            x0: vec![1.0, 1.0, 1.0],
            expected_ssq: 8.214_877_306_578_963e-3,
            tol: 1e-7,
            eval: eval_08_bard,
        },
        MghProblem {
            id: 9,
            name: "Gaussian",
            n: 3,
            m: 15,
            x0: vec![0.4, 1.0, 0.0],
            expected_ssq: 1.127_932_769_619_02e-8,
            tol: 1e-10,
            eval: eval_09_gaussian,
        },
        MghProblem {
            id: 10,
            name: "Meyer",
            n: 3,
            m: 16,
            x0: vec![0.02, 4000.0, 250.0],
            expected_ssq: 87.945_855_170_538_8,
            tol: 1e-3,
            eval: eval_10_meyer,
        },
        MghProblem {
            id: 11,
            name: "Gulf research and development",
            n: 3,
            m: 10,
            x0: vec![5.0, 2.5, 0.15],
            expected_ssq: 0.0,
            tol: 1e-10,
            eval: eval_11_gulf_rd,
        },
        MghProblem {
            id: 12,
            name: "Box three-dimensional",
            n: 3,
            m: 10,
            x0: vec![0.0, 10.0, 20.0],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_12_box_3d,
        },
        MghProblem {
            id: 13,
            name: "Powell singular",
            n: 4,
            m: 4,
            x0: vec![3.0, -1.0, 0.0, 1.0],
            expected_ssq: 0.0,
            tol: 1e-10,
            eval: eval_13_powell_singular,
        },
        MghProblem {
            id: 14,
            name: "Wood",
            n: 4,
            m: 6,
            x0: vec![-3.0, -1.0, -3.0, -1.0],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_14_wood,
        },
        MghProblem {
            id: 15,
            name: "Kowalik and Osborne",
            n: 4,
            m: 11,
            x0: vec![0.25, 0.39, 0.415, 0.39],
            expected_ssq: 3.075_056_038_492_37e-4,
            tol: 1e-7,
            eval: eval_15_kowalik_osborne,
        },
        MghProblem {
            id: 16,
            name: "Brown and Dennis",
            n: 4,
            m: 20,
            x0: vec![25.0, 5.0, -5.0, -1.0],
            expected_ssq: 85_822.201_626_356_28,
            tol: 1e-2,
            eval: eval_16_brown_dennis,
        },
        MghProblem {
            id: 17,
            name: "Osborne 1",
            n: 5,
            m: 33,
            x0: vec![0.5, 1.5, -1.0, 0.01, 0.02],
            expected_ssq: 5.464_894_697_482_687e-5,
            tol: 1e-7,
            eval: eval_17_osborne_1,
        },
        MghProblem {
            id: 18,
            name: "Biggs EXP6",
            n: 6,
            m: 13,
            x0: vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            expected_ssq: 0.0,
            tol: 1e-2, // Accepts global 0.0 or known local 5.65565e-3 from standard start
            eval: eval_18_biggs_exp6,
        },
        MghProblem {
            id: 19,
            name: "Osborne 2",
            n: 11,
            m: 65,
            x0: vec![1.3, 0.65, 0.65, 0.7, 0.6, 3.0, 5.0, 7.0, 2.0, 4.5, 5.5],
            expected_ssq: 4.013_773_629_354_96e-2,
            tol: 1e-5,
            eval: eval_19_osborne_2,
        },
        MghProblem {
            id: 20,
            name: "Watson (n=6)",
            n: 6,
            m: 31,
            x0: vec![0.0; 6],
            expected_ssq: 2.287_670_053_552_37e-3,
            tol: 1e-7,
            eval: eval_20_watson,
        },
        MghProblem {
            id: 21,
            name: "Extended Rosenbrock (n=10)",
            n: 10,
            m: 10,
            x0: vec![-1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_21_extended_rosenbrock,
        },
        MghProblem {
            id: 22,
            name: "Extended Powell singular (n=8)",
            n: 8,
            m: 8,
            x0: vec![3.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0],
            expected_ssq: 0.0,
            tol: 1e-10,
            eval: eval_22_extended_powell_singular,
        },
        MghProblem {
            id: 23,
            name: "Penalty I (n=4)",
            n: 4,
            m: 5,
            x0: vec![1.0, 2.0, 3.0, 4.0],
            expected_ssq: 2.249_977_926_708_06e-5,
            tol: 1e-7,
            eval: eval_23_penalty_i,
        },
        MghProblem {
            id: 24,
            name: "Penalty II (n=4)",
            n: 4,
            m: 8,
            x0: vec![0.5; 4],
            expected_ssq: 9.376_293_007_355_44e-6,
            tol: 1e-7,
            eval: eval_24_penalty_ii,
        },
        MghProblem {
            id: 25,
            name: "Variably dimensioned (n=10)",
            n: 10,
            m: 12,
            x0: (1..=10).map(|j| 1.0 - (j as f64) / 10.0).collect(),
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_25_variably_dimensioned,
        },
        MghProblem {
            id: 26,
            name: "Trigonometric (n=10)",
            n: 10,
            m: 10,
            x0: vec![0.1; 10],
            expected_ssq: 0.0,
            tol: 1e-4, // Allows exact 0.0 or known stationary 2.795e-5 for n=10
            eval: eval_26_trigonometric,
        },
        MghProblem {
            id: 27,
            name: "Brown almost-linear (n=10)",
            n: 10,
            m: 10,
            x0: vec![0.5; 10],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_27_brown_almost_linear,
        },
        MghProblem {
            id: 28,
            name: "Discrete boundary value (n=10)",
            n: 10,
            m: 10,
            x0: x0_bvp.clone(),
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_28_discrete_bvp,
        },
        MghProblem {
            id: 29,
            name: "Discrete integral equation (n=10)",
            n: 10,
            m: 10,
            x0: x0_bvp,
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_29_discrete_integral,
        },
        MghProblem {
            id: 30,
            name: "Broyden tridiagonal (n=10)",
            n: 10,
            m: 10,
            x0: vec![-1.0; 10],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_30_broyden_tridiagonal,
        },
        MghProblem {
            id: 31,
            name: "Broyden banded (n=10)",
            n: 10,
            m: 10,
            x0: vec![-1.0; 10],
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_31_broyden_banded,
        },
        MghProblem {
            id: 32,
            name: "Linear full rank (n=5, m=10)",
            n: 5,
            m: 10,
            x0: vec![1.0; 5],
            expected_ssq: 5.0,
            tol: 1e-10,
            eval: eval_32_linear_full_rank,
        },
        MghProblem {
            id: 33,
            name: "Linear rank 1 (n=5, m=10)",
            n: 5,
            m: 10,
            x0: vec![1.0; 5],
            expected_ssq: (10.0 * 9.0) / (2.0 * 21.0),
            tol: 1e-10,
            eval: eval_33_linear_rank_1,
        },
        MghProblem {
            id: 34,
            name: "Linear rank 1 zero cols and rows (n=5, m=10)",
            n: 5,
            m: 10,
            x0: vec![1.0; 5],
            expected_ssq: (100.0 + 30.0 - 6.0) / (2.0 * 17.0),
            tol: 1e-10,
            eval: eval_34_linear_rank_1_zero_cols,
        },
        MghProblem {
            id: 35,
            name: "Chebyquad (n=7, m=7)",
            n: 7,
            m: 7,
            x0: (1..=7).map(|j| (j as f64) / 8.0).collect(),
            expected_ssq: 0.0,
            tol: 1e-12,
            eval: eval_35_chebyquad,
        },
    ]
}

#[test]
fn mgh_all_35_problems_converge_within_certified_tolerances() {
    let suite = build_mgh35();
    assert_eq!(suite.len(), 35);

    let solver = LmSolver::new(LmOptions {
        max_iterations: 2500,
        grad_tol: 1e-12,
        step_tol: 1e-14,
        ftol: 1e-15,
        cost_tol: 1e-28,
        initial_tau: 1e-3,
        ..LmOptions::default()
    });

    for prob in &suite {
        let res = solver
            .solve(prob, &prob.x0, &NoStop)
            .unwrap_or_else(|e| panic!("MGH #{} ({}) errored: {e}", prob.id, prob.name));
        let ssq = 2.0 * res.value;
        let err = (ssq - prob.expected_ssq).abs();

        assert!(
            ssq <= prob.expected_ssq + prob.tol || err <= prob.tol,
            "MGH #{} ({}) failed: got ssq={ssq:.12e}, expected={:.12e}, tol={:.2e}, iters={}, evals={}, term={:?}",
            prob.id,
            prob.name,
            prob.expected_ssq,
            prob.tol,
            res.iterations,
            res.evaluations,
            res.termination
        );
    }
}
