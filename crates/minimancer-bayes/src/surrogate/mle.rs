//! Direct warm-started analytical Log-Marginal-Likelihood (`fit_mle`) optimizer
//! for [`IncrementalGp`] and [`IncrementalGek`].
//!
//! Splits value-only Armijo line-search trials (Cholesky + `alpha` ONLY) from
//! accepted gradient steps (`K^{-1}` + analytical `dNLL/dtheta` ONCE per accepted
//! iterate) and returns the already-factored `(IncrementalCholesky, alpha)`
//! directly — eliminating every discarded $O(M^3)$ double-factorization!

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use minimancer_core::{Error, Result};

use crate::cholesky_inc::IncrementalCholesky;

use super::{
    FactoredGpParts, IncrementalGek, IncrementalGp, KernelFamily, SQRT_3, SQRT_5,
    eval_gek_block_fast, eval_kernel_from_r2, gek::FactoredGekParts,
};

pub(super) struct GekMleInput<'a> {
    pub(super) points: &'a [&'a [f64]],
    pub(super) values: &'a [f64],
    pub(super) gradients: &'a [&'a [f64]],
    pub(super) initial_kernel: GpKernel,
    pub(super) value_noise: f64,
    pub(super) grad_noise: f64,
    pub(super) options: GpFitOptions,
    pub(super) reserve_sites: usize,
}

#[derive(Clone, Copy)]
struct GpMleView<'a> {
    n: usize,
    dim: usize,
    flat: &'a [f64],
    centered_y: &'a [f64],
    spec: HyperSpec,
    fixed_noise: f64,
}

struct GpNllWork<'a> {
    inv_l2: &'a mut [f64],
    gram: &'a mut [f64],
    chol: &'a mut IncrementalCholesky,
    tmp: &'a mut [f64],
    alpha: &'a mut [f64],
}

#[derive(Clone, Copy)]
struct GpFactoredView<'a> {
    inv_l2: &'a [f64],
    gram: &'a [f64],
    chol: &'a IncrementalCholesky,
    alpha: &'a [f64],
}

#[derive(Clone, Copy)]
struct GekMleView<'a> {
    n: usize,
    dim: usize,
    flat: &'a [f64],
    observations: &'a [f64],
    spec: HyperSpec,
    fixed_vn: f64,
    fixed_gn: f64,
}

struct GekNllWork<'a> {
    inv_l2: &'a mut [f64],
    g_buf: &'a mut [f64],
    block: &'a mut [f64],
    gram: &'a mut [f64],
    chol: &'a mut IncrementalCholesky,
    tmp: &'a mut [f64],
    alpha: &'a mut [f64],
}

struct GekGradWork<'a> {
    g_buf: &'a mut [f64],
    l_inv: &'a mut [f64],
    w_mat: &'a mut [f64],
    grad_out: &'a mut [f64],
}

#[derive(Clone, Copy, Debug)]
struct HyperSpec {
    family: KernelFamily,
    is_ard: bool,
    dim: usize,
    n_ls: usize,
    optimize_noise: bool,
    has_grad_noise: bool,
}

impl HyperSpec {
    fn from_kernel(
        kernel: &GpKernel,
        dim: usize,
        optimize_noise: bool,
        has_grad_noise: bool,
    ) -> Self {
        let is_ard = matches!(
            kernel,
            GpKernel::ArdSquaredExponential { .. }
                | GpKernel::ArdMatern32 { .. }
                | GpKernel::ArdMatern52 { .. }
        );

        Self {
            family: KernelFamily::from_kernel(kernel),
            is_ard,
            dim,
            n_ls: if is_ard { dim } else { 1 },
            optimize_noise,
            has_grad_noise,
        }
    }

    fn num_params(&self) -> usize {
        self.n_ls + 1 + usize::from(self.optimize_noise) * (1 + usize::from(self.has_grad_noise))
    }

    fn pack_theta(&self, kernel: &GpKernel, v_noise: f64, g_noise: f64) -> Vec<f64> {
        let mut theta = Vec::with_capacity(self.num_params());

        match kernel {
            GpKernel::SquaredExponential { length_scale, .. }
            | GpKernel::Matern32 { length_scale, .. }
            | GpKernel::Matern52 { length_scale, .. } => {
                theta.push(length_scale.max(1e-12).ln());
            }
            GpKernel::ArdSquaredExponential { length_scales, .. }
            | GpKernel::ArdMatern32 { length_scales, .. }
            | GpKernel::ArdMatern52 { length_scales, .. } => {
                for &ls in length_scales {
                    theta.push(ls.max(1e-12).ln());
                }
            }
        }

        theta.push(kernel.variance().max(1e-12).ln());

        if self.optimize_noise {
            theta.push(v_noise.max(1e-12).ln());

            if self.has_grad_noise {
                theta.push(g_noise.max(1e-12).ln());
            }
        }

        theta
    }

    fn bounds(&self, opts: GpFitOptions) -> (Vec<f64>, Vec<f64>) {
        let p = self.num_params();
        let mut lo = Vec::with_capacity(p);
        let mut hi = Vec::with_capacity(p);

        let ls_lo = opts.min_length_scale.max(1e-8).ln();
        let ls_hi = opts.max_length_scale.max(opts.min_length_scale).ln();

        for _ in 0..self.n_ls {
            lo.push(ls_lo);
            hi.push(ls_hi);
        }

        lo.push(opts.min_variance.max(1e-12).ln());
        hi.push(opts.max_variance.max(opts.min_variance).ln());

        if self.optimize_noise {
            let n_lo = opts.min_noise.max(1e-12).ln();
            let n_hi = opts.max_noise.max(opts.min_noise).ln();
            lo.push(n_lo);
            hi.push(n_hi);

            if self.has_grad_noise {
                lo.push(n_lo);
                hi.push(n_hi);
            }
        }

        (lo, hi)
    }

    fn unpack(
        &self,
        theta: &[f64],
        fixed_v_noise: f64,
        fixed_g_noise: f64,
    ) -> (GpKernel, f64, f64) {
        let var = theta[self.n_ls].exp();

        let kernel = if self.is_ard {
            let ls: Vec<f64> = theta[..self.n_ls].iter().map(|&t| t.exp()).collect();

            match self.family {
                KernelFamily::SquaredExponential => GpKernel::ArdSquaredExponential {
                    length_scales: ls,
                    variance: var,
                },
                KernelFamily::Matern32 => GpKernel::ArdMatern32 {
                    length_scales: ls,
                    variance: var,
                },
                KernelFamily::Matern52 => GpKernel::ArdMatern52 {
                    length_scales: ls,
                    variance: var,
                },
            }
        } else {
            let ls = theta[0].exp();

            match self.family {
                KernelFamily::SquaredExponential => GpKernel::SquaredExponential {
                    length_scale: ls,
                    variance: var,
                },
                KernelFamily::Matern32 => GpKernel::Matern32 {
                    length_scale: ls,
                    variance: var,
                },
                KernelFamily::Matern52 => GpKernel::Matern52 {
                    length_scale: ls,
                    variance: var,
                },
            }
        };

        let v_noise = if self.optimize_noise {
            theta[self.n_ls + 1].exp()
        } else {
            fixed_v_noise
        };
        let g_noise = if self.optimize_noise && self.has_grad_noise {
            theta[self.n_ls + 2].exp()
        } else {
            fixed_g_noise
        };

        (kernel, v_noise, g_noise)
    }
}

/// Compact projected L-BFGS state in log-hyperparameter space (typically `p <= 25`),
/// separating value-only Armijo trials from accepted analytical gradient evaluations!
struct ProjectedLbfgs {
    m: usize,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
}

impl ProjectedLbfgs {
    fn new(m: usize) -> Self {
        Self {
            m,
            s_hist: Vec::with_capacity(m),
            y_hist: Vec::with_capacity(m),
            rho_hist: Vec::with_capacity(m),
        }
    }

    fn reset(&mut self) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.rho_hist.clear();
    }

    fn push(&mut self, s: Vec<f64>, y: Vec<f64>) {
        let sy: f64 = s.iter().zip(&y).map(|(&a, &b)| a * b).sum();
        let ss: f64 = s.iter().map(|&a| a * a).sum();
        let yy: f64 = y.iter().map(|&b| b * b).sum();

        if sy <= 1e-14 * (ss * yy).sqrt().max(1e-30) {
            return;
        }

        if self.s_hist.len() == self.m {
            self.s_hist.remove(0);
            self.y_hist.remove(0);
            self.rho_hist.remove(0);
        }

        self.s_hist.push(s);
        self.y_hist.push(y);
        self.rho_hist.push(1.0 / sy);
    }

    fn direction(&self, x: &[f64], g: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f64> {
        let p = x.len();
        let mut active = vec![false; p];

        for i in 0..p {
            active[i] =
                (x[i] <= lo[i] + 1e-12 && g[i] > 0.0) || (x[i] >= hi[i] - 1e-12 && g[i] < 0.0);
        }

        let mut q = vec![0.0_f64; p];

        for i in 0..p {
            q[i] = if active[i] { 0.0 } else { g[i] };
        }

        let k = self.s_hist.len();
        let mut alphas = vec![0.0_f64; k];

        for idx in (0..k).rev() {
            let mut dot = 0.0_f64;

            for i in 0..p {
                if !active[i] {
                    dot += self.s_hist[idx][i] * q[i];
                }
            }

            let a = self.rho_hist[idx] * dot;
            alphas[idx] = a;

            for i in 0..p {
                if !active[i] {
                    q[i] -= a * self.y_hist[idx][i];
                }
            }
        }

        let gamma = if let (Some(s_last), Some(y_last)) = (self.s_hist.last(), self.y_hist.last()) {
            let mut sy = 0.0_f64;
            let mut yy = 0.0_f64;

            for i in 0..p {
                if !active[i] {
                    sy += s_last[i] * y_last[i];
                    yy += y_last[i] * y_last[i];
                }
            }

            if sy > 0.0 && yy > 0.0 {
                (sy / yy).clamp(1e-4, 1e4)
            } else {
                1.0
            }
        } else {
            let g_norm = q.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if g_norm > 1.0 { 1.0 / g_norm } else { 1.0 }
        };

        let mut r = vec![0.0_f64; p];

        for i in 0..p {
            r[i] = if active[i] { 0.0 } else { gamma * q[i] };
        }

        for idx in 0..k {
            let mut dot = 0.0_f64;

            for i in 0..p {
                if !active[i] {
                    dot += self.y_hist[idx][i] * r[i];
                }
            }

            let beta = self.rho_hist[idx] * dot;
            let diff = alphas[idx] - beta;

            for i in 0..p {
                if !active[i] {
                    r[i] += self.s_hist[idx][i] * diff;
                }
            }
        }

        let mut d = vec![0.0_f64; p];
        let mut dg = 0.0_f64;

        for i in 0..p {
            d[i] = if active[i] { 0.0 } else { -r[i] };
            dg += d[i] * g[i];
        }

        if !dg.is_finite() || dg >= 0.0 {
            let g_norm = g
                .iter()
                .enumerate()
                .filter(|&(i, _)| !active[i])
                .map(|(_, &v)| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1.0);

            for i in 0..p {
                d[i] = if active[i] { 0.0 } else { -g[i] / g_norm };
            }
        }

        d
    }
}

#[inline]
fn projected_grad_inf(x: &[f64], g: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    let mut norm = 0.0_f64;

    for i in 0..x.len() {
        let proj = (x[i] - g[i]).clamp(lo[i], hi[i]);
        norm = norm.max((x[i] - proj).abs());
    }

    norm
}

/// Direct warm-started analytical-LML fit for [`IncrementalGp`] returning the
/// factored `(IncrementalCholesky, alpha)` directly with ZERO double factorization!
pub(super) fn fit_gp_mle_direct(
    points: &[&[f64]],
    values: &[f64],
    initial_kernel: GpKernel,
    initial_noise: f64,
    options: GpFitOptions,
    reserve_capacity: usize,
) -> Result<IncrementalGp> {
    let n = points.len();

    if n == 0 || values.len() != n {
        return Err(Error::DimensionMismatch {
            expected: n.max(1),
            actual: values.len(),
        });
    }

    let dim = points[0].len();

    if dim == 0 {
        return Err(Error::InvalidParameter("GP dimension must be >= 1"));
    }

    let cap = reserve_capacity.max(n);
    let prior_mean = values.iter().sum::<f64>() / (n as f64);
    let mut flat = Vec::with_capacity(cap * dim);
    let mut centered_y = Vec::with_capacity(cap);

    for (pt, &y) in points.iter().zip(values.iter()) {
        if pt.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                actual: pt.len(),
            });
        }

        flat.extend_from_slice(pt);
        centered_y.push(y - prior_mean);
    }

    let spec = HyperSpec::from_kernel(&initial_kernel, dim, options.optimize_noise, false);
    let (lo, hi) = spec.bounds(options);
    let fixed_noise = initial_noise.max(1e-10);
    let mut theta = spec.pack_theta(&initial_kernel, fixed_noise, 0.0);

    for i in 0..theta.len() {
        theta[i] = theta[i].clamp(lo[i], hi[i]);
    }

    // Reusable work buffers (allocated ONCE for the entire MLE optimization!).
    let mut gram = vec![0.0_f64; n * n];
    let mut chol_cur = IncrementalCholesky::with_capacity(cap);
    let mut chol_trial = IncrementalCholesky::with_capacity(cap);
    let mut tmp = vec![0.0_f64; n];
    let mut alpha_cur = Vec::with_capacity(cap);
    alpha_cur.resize(n, 0.0);
    let mut alpha_trial = Vec::with_capacity(cap);
    alpha_trial.resize(n, 0.0);
    let mut l_inv = vec![0.0_f64; n * n];
    let mut w_mat = vec![0.0_f64; n * n];
    let mut inv_l2 = vec![0.0_f64; dim];
    let mut grad = vec![0.0_f64; theta.len()];

    let gp_view = GpMleView {
        n,
        dim,
        flat: &flat,
        centered_y: &centered_y,
        spec,
        fixed_noise,
    };

    let Some(mut nll) = eval_gp_nll_only(
        gp_view,
        &theta,
        GpNllWork {
            inv_l2: &mut inv_l2,
            gram: &mut gram,
            chol: &mut chol_cur,
            tmp: &mut tmp,
            alpha: &mut alpha_cur,
        },
    ) else {
        return IncrementalGp::fit(
            points,
            values,
            initial_kernel,
            fixed_noise,
            reserve_capacity,
        );
    };

    compute_gp_nll_grad(
        gp_view,
        &theta,
        GpFactoredView {
            inv_l2: &inv_l2,
            gram: &gram,
            chol: &chol_cur,
            alpha: &alpha_cur,
        },
        &mut l_inv,
        &mut w_mat,
        &mut grad,
    );

    let mut lbfgs = ProjectedLbfgs::new(6);
    let mut trial_theta = vec![0.0_f64; theta.len()];
    let mut prev_grad = vec![0.0_f64; theta.len()];
    let mut s_step = vec![0.0_f64; theta.len()];
    let mut y_step = vec![0.0_f64; theta.len()];
    let mut gram_trial = vec![0.0_f64; n * n];

    for _ in 0..options.max_iters {
        let pgn = projected_grad_inf(&theta, &grad, &lo, &hi);

        if pgn <= options.grad_tol {
            break;
        }

        let mut dir = lbfgs.direction(&theta, &grad, &lo, &hi);
        let max_dir = dir.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));

        if max_dir > 2.5 {
            let shrink = 2.5 / max_dir;

            for d in &mut dir {
                *d *= shrink;
            }
        }

        // Value-only Armijo backtracking (NO K^{-1} and NO dK/dtheta on rejected steps!).
        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut trial_nll = f64::INFINITY;

        for _ in 0..18 {
            let mut dg_proj = 0.0_f64;
            let mut moved = false;

            for i in 0..theta.len() {
                let cand = (theta[i] + step * dir[i]).clamp(lo[i], hi[i]);
                let delta = cand - theta[i];
                trial_theta[i] = cand;
                dg_proj += grad[i] * delta;

                if delta.abs() > 1e-14 {
                    moved = true;
                }
            }

            if !moved || dg_proj >= 0.0 {
                step *= 0.5;
                continue;
            }

            if let Some(val) = eval_gp_nll_only(
                gp_view,
                &trial_theta,
                GpNllWork {
                    inv_l2: &mut inv_l2,
                    gram: &mut gram_trial,
                    chol: &mut chol_trial,
                    tmp: &mut tmp,
                    alpha: &mut alpha_trial,
                },
            ) && val <= nll + 1e-4 * dg_proj
            {
                trial_nll = val;
                accepted = true;
                break;
            }

            step *= 0.5;
        }

        if !accepted {
            if !lbfgs.s_hist.is_empty() {
                lbfgs.reset();
                continue;
            }

            break;
        }

        let rel_imp = (nll - trial_nll).abs() / nll.abs().max(1.0);

        for i in 0..theta.len() {
            s_step[i] = trial_theta[i] - theta[i];
            theta[i] = trial_theta[i];
        }

        prev_grad.copy_from_slice(&grad);
        nll = trial_nll;
        core::mem::swap(&mut chol_cur, &mut chol_trial);
        core::mem::swap(&mut alpha_cur, &mut alpha_trial);
        core::mem::swap(&mut gram, &mut gram_trial);

        if rel_imp <= 1e-12 {
            break;
        }

        // Compute exact analytical gradient ONLY at the accepted iterate!
        fill_inv_l2(spec, &theta, &mut inv_l2);
        compute_gp_nll_grad(
            gp_view,
            &theta,
            GpFactoredView {
                inv_l2: &inv_l2,
                gram: &gram,
                chol: &chol_cur,
                alpha: &alpha_cur,
            },
            &mut l_inv,
            &mut w_mat,
            &mut grad,
        );

        for i in 0..theta.len() {
            y_step[i] = grad[i] - prev_grad[i];
        }

        lbfgs.push(s_step.clone(), y_step.clone());
    }

    let (final_kernel, final_noise, _) = spec.unpack(&theta, fixed_noise, 0.0);

    // Return the ALREADY-FACTORED (chol_cur, alpha_cur) directly — ZERO double Cholesky!
    Ok(IncrementalGp::from_factored(FactoredGpParts {
        dim,
        kernel: final_kernel,
        noise_variance: final_noise,
        prior_mean,
        points: flat,
        centered_y,
        alpha: alpha_cur,
        chol: chol_cur,
    }))
}

#[inline]
fn fill_inv_l2(spec: HyperSpec, theta: &[f64], inv_l2: &mut [f64]) {
    if spec.is_ard {
        for a in 0..spec.dim {
            let il = 1.0 / theta[a].exp();
            inv_l2[a] = il * il;
        }
    } else {
        let il = 1.0 / theta[0].exp();
        let il2 = il * il;
        inv_l2[..spec.dim].fill(il2);
    }
}

fn eval_gp_nll_only(view: GpMleView<'_>, theta: &[f64], work: GpNllWork<'_>) -> Option<f64> {
    let GpMleView {
        n,
        dim,
        flat,
        centered_y,
        spec,
        fixed_noise,
    } = view;
    let GpNllWork {
        inv_l2,
        gram,
        chol,
        tmp,
        alpha,
    } = work;

    fill_inv_l2(spec, theta, inv_l2);
    let var = theta[spec.n_ls].exp();
    let noise = if spec.optimize_noise {
        theta[spec.n_ls + 1].exp()
    } else {
        fixed_noise
    };

    if !var.is_finite() || !noise.is_finite() {
        return None;
    }

    for i in 0..n {
        let pi = &flat[i * dim..(i + 1) * dim];
        gram[i * n + i] = var + noise;

        for j in 0..i {
            let pj = &flat[j * dim..(j + 1) * dim];
            let mut r2 = 0.0_f64;

            for a in 0..dim {
                let d = pi[a] - pj[a];
                r2 += d * d * inv_l2[a];
            }

            let k = eval_kernel_from_r2(spec.family, var, r2);
            gram[i * n + j] = k;
            gram[j * n + i] = k;
        }
    }

    if chol.factor_dense_in_place(n, gram).is_err() {
        return None;
    }

    if chol.solve_spd(centered_y, tmp, &mut alpha[..n]).is_err() {
        return None;
    }

    let mut quad = 0.0_f64;

    for i in 0..n {
        quad += centered_y[i] * alpha[i];
    }

    let nll = 0.5 * (quad + chol.log_det());

    if nll.is_finite() { Some(nll) } else { None }
}

fn compute_gp_nll_grad(
    view: GpMleView<'_>,
    theta: &[f64],
    factored: GpFactoredView<'_>,
    l_inv: &mut [f64],
    w_mat: &mut [f64],
    grad_out: &mut [f64],
) {
    let GpMleView {
        n,
        dim,
        flat,
        spec,
        fixed_noise,
        ..
    } = view;
    let GpFactoredView {
        inv_l2,
        gram,
        chol,
        alpha,
    } = factored;

    grad_out.fill(0.0);
    chol.compute_inverse_into(l_inv, w_mat);

    // W = K^{-1} - alpha * alpha^T (symmetric).
    for i in 0..n {
        let ai = alpha[i];

        for j in 0..=i {
            let w = w_mat[i * n + j] - ai * alpha[j];
            w_mat[i * n + j] = w;
            w_mat[j * n + i] = w;
        }
    }

    let var = theta[spec.n_ls].exp();
    let noise = if spec.optimize_noise {
        theta[spec.n_ls + 1].exp()
    } else {
        fixed_noise
    };

    let mut d_var = 0.0_f64;
    let mut d_noise = 0.0_f64;

    for i in 0..n {
        let w_ii = w_mat[i * n + i];
        d_var += 0.5 * w_ii * var;
        d_noise += 0.5 * w_ii * noise;

        let pi = &flat[i * dim..(i + 1) * dim];

        for j in 0..i {
            let w_ij = w_mat[i * n + j];
            let k_ij = gram[i * n + j];
            // Off-diagonal symmetric pairs contribute 2 * 0.5 = 1.0 * w_ij * dK_ij!
            d_var += w_ij * k_ij;

            let pj = &flat[j * dim..(j + 1) * dim];
            let mut r2 = 0.0_f64;

            for a in 0..dim {
                let d = pi[a] - pj[a];
                r2 += d * d * inv_l2[a];
            }

            let dk_dr2_coeff = match spec.family {
                KernelFamily::SquaredExponential => k_ij,
                KernelFamily::Matern32 => 3.0 * var * (-SQRT_3 * r2.sqrt()).exp(),
                KernelFamily::Matern52 => {
                    let s = SQRT_5 * r2.sqrt();
                    (5.0 / 3.0) * var * (1.0 + s) * (-s).exp()
                }
            };

            let w_coeff = w_ij * dk_dr2_coeff;

            if spec.is_ard {
                for a in 0..dim {
                    let d = pi[a] - pj[a];
                    grad_out[a] += w_coeff * (d * d * inv_l2[a]);
                }
            } else {
                grad_out[0] += w_coeff * r2;
            }
        }
    }

    grad_out[spec.n_ls] = d_var;

    if spec.optimize_noise {
        grad_out[spec.n_ls + 1] = d_noise;
    }
}

/// Direct warm-started analytical-LML fit for [`IncrementalGek`] with single-block
/// `(d+1) × (d+1)` assembly and zero discarded Cholesky factorizations!
pub(super) fn fit_gek_mle_direct(input: GekMleInput<'_>) -> Result<IncrementalGek> {
    let GekMleInput {
        points,
        values,
        gradients,
        initial_kernel,
        value_noise,
        grad_noise,
        options,
        reserve_sites,
    } = input;

    let n = points.len();

    if n == 0 || values.len() != n || gradients.len() != n {
        return Err(Error::DimensionMismatch {
            expected: n.max(1),
            actual: values.len().min(gradients.len()),
        });
    }

    let dim = points[0].len();

    if dim == 0 {
        return Err(Error::InvalidParameter("GEK dimension must be >= 1"));
    }

    let stride = dim + 1;
    let m = n * stride;
    let cap_sites = reserve_sites.max(n);
    let cap_m = cap_sites * stride;
    let prior_mean = values.iter().sum::<f64>() / (n as f64);

    let mut flat = Vec::with_capacity(cap_sites * dim);
    let mut observations = Vec::with_capacity(cap_m);

    for ((pt, &val), grad) in points.iter().zip(values.iter()).zip(gradients.iter()) {
        if pt.len() != dim || grad.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                actual: pt.len().min(grad.len()),
            });
        }

        flat.extend_from_slice(pt);
        observations.push(val - prior_mean);
        observations.extend_from_slice(grad);
    }

    let spec = HyperSpec::from_kernel(&initial_kernel, dim, options.optimize_noise, true);
    let (lo, hi) = spec.bounds(options);
    let fixed_vn = value_noise.max(1e-9);
    let fixed_gn = grad_noise.max(1e-8);
    let mut theta = spec.pack_theta(&initial_kernel, fixed_vn, fixed_gn);

    for i in 0..theta.len() {
        theta[i] = theta[i].clamp(lo[i], hi[i]);
    }

    let mut gram = vec![0.0_f64; m * m];
    let mut gram_trial = vec![0.0_f64; m * m];
    let mut chol_cur = IncrementalCholesky::with_capacity(cap_m);
    let mut chol_trial = IncrementalCholesky::with_capacity(cap_m);
    let mut tmp = vec![0.0_f64; m];
    let mut alpha_cur = Vec::with_capacity(cap_m);
    alpha_cur.resize(m, 0.0);
    let mut alpha_trial = Vec::with_capacity(cap_m);
    alpha_trial.resize(m, 0.0);
    let mut l_inv = vec![0.0_f64; m * m];
    let mut w_mat = vec![0.0_f64; m * m];
    let mut inv_l2 = vec![0.0_f64; dim];
    let mut g_buf = vec![0.0_f64; dim];
    let mut block = vec![0.0_f64; stride * stride];
    let mut grad = vec![0.0_f64; theta.len()];

    let gek_view = GekMleView {
        n,
        dim,
        flat: &flat,
        observations: &observations,
        spec,
        fixed_vn,
        fixed_gn,
    };

    let Some(mut nll) = eval_gek_nll_only(
        gek_view,
        &theta,
        GekNllWork {
            inv_l2: &mut inv_l2,
            g_buf: &mut g_buf,
            block: &mut block,
            gram: &mut gram,
            chol: &mut chol_cur,
            tmp: &mut tmp,
            alpha: &mut alpha_cur,
        },
    ) else {
        return IncrementalGek::fit(
            points,
            values,
            gradients,
            initial_kernel,
            fixed_vn,
            fixed_gn,
            reserve_sites,
        );
    };

    compute_gek_nll_grad(
        gek_view,
        &theta,
        GpFactoredView {
            inv_l2: &inv_l2,
            gram: &gram,
            chol: &chol_cur,
            alpha: &alpha_cur,
        },
        GekGradWork {
            g_buf: &mut g_buf,
            l_inv: &mut l_inv,
            w_mat: &mut w_mat,
            grad_out: &mut grad,
        },
    );

    let mut lbfgs = ProjectedLbfgs::new(6);
    let mut trial_theta = vec![0.0_f64; theta.len()];
    let mut prev_grad = vec![0.0_f64; theta.len()];
    let mut s_step = vec![0.0_f64; theta.len()];
    let mut y_step = vec![0.0_f64; theta.len()];

    for _ in 0..options.max_iters {
        let pgn = projected_grad_inf(&theta, &grad, &lo, &hi);

        if pgn <= options.grad_tol {
            break;
        }

        let mut dir = lbfgs.direction(&theta, &grad, &lo, &hi);
        let max_dir = dir.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));

        if max_dir > 2.5 {
            let shrink = 2.5 / max_dir;

            for d in &mut dir {
                *d *= shrink;
            }
        }

        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut trial_nll = f64::INFINITY;

        for _ in 0..18 {
            let mut dg_proj = 0.0_f64;
            let mut moved = false;

            for i in 0..theta.len() {
                let cand = (theta[i] + step * dir[i]).clamp(lo[i], hi[i]);
                let delta = cand - theta[i];
                trial_theta[i] = cand;
                dg_proj += grad[i] * delta;

                if delta.abs() > 1e-14 {
                    moved = true;
                }
            }

            if !moved || dg_proj >= 0.0 {
                step *= 0.5;
                continue;
            }

            if let Some(val) = eval_gek_nll_only(
                gek_view,
                &trial_theta,
                GekNllWork {
                    inv_l2: &mut inv_l2,
                    g_buf: &mut g_buf,
                    block: &mut block,
                    gram: &mut gram_trial,
                    chol: &mut chol_trial,
                    tmp: &mut tmp,
                    alpha: &mut alpha_trial,
                },
            ) && val <= nll + 1e-4 * dg_proj
            {
                trial_nll = val;
                accepted = true;
                break;
            }

            step *= 0.5;
        }

        if !accepted {
            if !lbfgs.s_hist.is_empty() {
                lbfgs.reset();
                continue;
            }

            break;
        }

        let rel_imp = (nll - trial_nll).abs() / nll.abs().max(1.0);

        for i in 0..theta.len() {
            s_step[i] = trial_theta[i] - theta[i];
            theta[i] = trial_theta[i];
        }

        prev_grad.copy_from_slice(&grad);
        nll = trial_nll;
        core::mem::swap(&mut chol_cur, &mut chol_trial);
        core::mem::swap(&mut alpha_cur, &mut alpha_trial);
        core::mem::swap(&mut gram, &mut gram_trial);

        if rel_imp <= 1e-12 {
            break;
        }

        fill_inv_l2(spec, &theta, &mut inv_l2);
        compute_gek_nll_grad(
            gek_view,
            &theta,
            GpFactoredView {
                inv_l2: &inv_l2,
                gram: &gram,
                chol: &chol_cur,
                alpha: &alpha_cur,
            },
            GekGradWork {
                g_buf: &mut g_buf,
                l_inv: &mut l_inv,
                w_mat: &mut w_mat,
                grad_out: &mut grad,
            },
        );

        for i in 0..theta.len() {
            y_step[i] = grad[i] - prev_grad[i];
        }

        lbfgs.push(s_step.clone(), y_step.clone());
    }

    let (final_kernel, final_vn, final_gn) = spec.unpack(&theta, fixed_vn, fixed_gn);

    Ok(IncrementalGek::from_factored(FactoredGekParts {
        dim,
        n_sites: n,
        kernel: final_kernel,
        value_noise: final_vn,
        grad_noise: final_gn,
        prior_mean,
        points: flat,
        observations,
        alpha: alpha_cur,
        chol: chol_cur,
    }))
}

fn eval_gek_nll_only(view: GekMleView<'_>, theta: &[f64], work: GekNllWork<'_>) -> Option<f64> {
    let GekMleView {
        n,
        dim,
        flat,
        observations,
        spec,
        fixed_vn,
        fixed_gn,
    } = view;
    let GekNllWork {
        inv_l2,
        g_buf,
        block,
        gram,
        chol,
        tmp,
        alpha,
    } = work;

    fill_inv_l2(spec, theta, inv_l2);
    let var = theta[spec.n_ls].exp();
    let (v_noise, g_noise) = if spec.optimize_noise {
        (theta[spec.n_ls + 1].exp(), theta[spec.n_ls + 2].exp())
    } else {
        (fixed_vn, fixed_gn)
    };

    if !var.is_finite() || !v_noise.is_finite() || !g_noise.is_finite() {
        return None;
    }

    let stride = dim + 1;
    let m = n * stride;

    for i in 0..n {
        let pi = &flat[i * dim..(i + 1) * dim];
        let row_base = i * stride;

        for j in 0..=i {
            let pj = &flat[j * dim..(j + 1) * dim];
            let col_base = j * stride;

            eval_gek_block_fast(spec.family, var, inv_l2, pi, pj, block, g_buf);

            for r in 0..stride {
                let gr = (row_base + r) * m + col_base;
                let br = r * stride;

                for c in 0..stride {
                    let mut val = block[br + c];

                    if i == j && r == c {
                        val += if r == 0 { v_noise } else { g_noise };
                    }

                    gram[gr + c] = val;

                    if i != j {
                        gram[(col_base + c) * m + (row_base + r)] = val;
                    }
                }
            }
        }
    }

    if chol.factor_dense_in_place(m, gram).is_err() {
        return None;
    }

    if chol.solve_spd(observations, tmp, &mut alpha[..m]).is_err() {
        return None;
    }

    let mut quad = 0.0_f64;

    for i in 0..m {
        quad += observations[i] * alpha[i];
    }

    let nll = 0.5 * (quad + chol.log_det());

    if nll.is_finite() { Some(nll) } else { None }
}

/// Exact analytical GEK NLL gradient with respect to log length scales, log signal
/// variance, and (optionally) log value/gradient noises!
fn compute_gek_nll_grad(
    view: GekMleView<'_>,
    theta: &[f64],
    factored: GpFactoredView<'_>,
    work: GekGradWork<'_>,
) {
    let GekMleView {
        n,
        dim,
        flat,
        spec,
        fixed_vn,
        fixed_gn,
        ..
    } = view;
    let GpFactoredView {
        inv_l2,
        gram,
        chol,
        alpha,
    } = factored;
    let GekGradWork {
        g_buf,
        l_inv,
        w_mat,
        grad_out,
    } = work;

    let stride = dim + 1;
    let m = n * stride;

    grad_out.fill(0.0);
    chol.compute_inverse_into(l_inv, w_mat);

    for i in 0..m {
        let ai = alpha[i];

        for j in 0..=i {
            let w = w_mat[i * m + j] - ai * alpha[j];
            w_mat[i * m + j] = w;
            w_mat[j * m + i] = w;
        }
    }

    let var = theta[spec.n_ls].exp();
    let (v_noise, g_noise) = if spec.optimize_noise {
        (theta[spec.n_ls + 1].exp(), theta[spec.n_ls + 2].exp())
    } else {
        (fixed_vn, fixed_gn)
    };

    let mut d_var = 0.0_f64;
    let mut d_vn = 0.0_f64;
    let mut d_gn = 0.0_f64;

    for i in 0..n {
        let pi = &flat[i * dim..(i + 1) * dim];
        let rb = i * stride;

        // Diagonal noise contributions for site i.
        d_vn += 0.5 * w_mat[rb * m + rb] * v_noise;

        for p in 0..dim {
            d_gn += 0.5 * w_mat[(rb + 1 + p) * m + (rb + 1 + p)] * g_noise;
        }

        for j in 0..=i {
            let pj = &flat[j * dim..(j + 1) * dim];
            let cb = j * stride;
            let mult = if i == j { 0.5 } else { 1.0 };

            // Signal variance derivative: dK_signal / d(ln var) = K_signal.
            for r in 0..stride {
                let wr = (rb + r) * m + cb;

                for c in 0..stride {
                    let mut k_sig = gram[wr + c];

                    if i == j && r == c {
                        k_sig -= if r == 0 { v_noise } else { g_noise };
                    }

                    d_var += mult * w_mat[wr + c] * k_sig;
                }
            }

            // Length-scale derivatives for pair (i, j): compute r^2 and g_p = (pi[p]-pj[p]) * inv_l2[p] once!
            let mut r2 = 0.0_f64;

            for p in 0..dim {
                let diff = pi[p] - pj[p];
                let gp = diff * inv_l2[p];
                r2 += diff * gp;
                g_buf[p] = gp;
            }

            let r = r2.sqrt();

            // Pre-accumulate pair-level contractions against W block:
            //   w00 = W[rb, cb]
            //   s_gp_w = sum_p g_p * (W[rb+1+p, cb] - W[rb, cb+1+p])
            //   s_diag_il2 = sum_p inv_l2[p] * W[rb+1+p, cb+1+p]
            //   s_gg_w = sum_{p,q} g_p g_q W[rb+1+p, cb+1+q]
            let w00 = w_mat[rb * m + cb];

            let mut s_gp_w = 0.0_f64;
            let mut s_diag_il2 = 0.0_f64;
            let mut s_gg_w = 0.0_f64;

            for p in 0..dim {
                let gp = g_buf[p];
                s_gp_w += gp * (w_mat[(rb + 1 + p) * m + cb] - w_mat[rb * m + (cb + 1 + p)]);
                s_diag_il2 += inv_l2[p] * w_mat[(rb + 1 + p) * m + (cb + 1 + p)];

                let mut inner = 0.0_f64;
                let w_row = (rb + 1 + p) * m + (cb + 1);

                for q in 0..dim {
                    inner += g_buf[q] * w_mat[w_row + q];
                }

                s_gg_w += gp * inner;
            }

            // Per-axis contraction:
            //   grad_u2_coeff * u_a^2  (from d(r^2)/d(ln l_a) = -2 u_a^2)
            //   + direct axis terms    (from delta_{pa} / delta_{qa} differentiating g_p and inv_l2[p]).
            match spec.family {
                KernelFamily::SquaredExponential => {
                    let k = var * (-0.5 * r2).exp();
                    let u2_coeff = k * (w00 - s_gp_w + s_diag_il2 - s_gg_w);

                    for a in 0..dim {
                        let diff = pi[a] - pj[a];
                        let ua2 = diff * diff * inv_l2[a];
                        let ga = g_buf[a];

                        // Direct delta_{pa}/delta_{qa} terms:
                        //   k_{a,0}: +2 g_a k * W[rb+1+a, cb]
                        //   k_{0,a}: -2 g_a k * W[rb, cb+1+a]
                        //   k_{a,a} diag: -2 inv_l2[a] k * W[rb+1+a, cb+1+a]
                        //   k_{p,q} off: +2 k * g_a * sum_q g_q (W[rb+1+a, cb+1+q] + W[rb+1+q, cb+1+a])
                        let mut ga_gg_w = 0.0_f64;

                        for q in 0..dim {
                            ga_gg_w += g_buf[q]
                                * (w_mat[(rb + 1 + a) * m + (cb + 1 + q)]
                                    + w_mat[(rb + 1 + q) * m + (cb + 1 + a)]);
                        }

                        let direct = 2.0
                            * k
                            * (ga * (w_mat[(rb + 1 + a) * m + cb] - w_mat[rb * m + (cb + 1 + a)])
                                - inv_l2[a] * w_mat[(rb + 1 + a) * m + (cb + 1 + a)]
                                + ga * ga_gg_w);
                        let contrib = mult * (u2_coeff * ua2 + direct);

                        if spec.is_ard {
                            grad_out[a] += contrib;
                        } else {
                            grad_out[0] += contrib;
                        }
                    }
                }
                KernelFamily::Matern52 => {
                    let s = SQRT_5 * r;
                    let e = var * (-s).exp();
                    let one_p_s = 1.0 + s;
                    let c = (5.0 / 3.0) * e;
                    let c_aps = c * one_p_s;
                    let inv_r_sqrt5 = if r > 1e-14 { SQRT_5 / r } else { 0.0 };

                    let u2_coeff = c_aps * w00 - 5.0 * c * s_gp_w + 5.0 * c * s_diag_il2
                        - 5.0 * c * inv_r_sqrt5 * s_gg_w;

                    for a in 0..dim {
                        let diff = pi[a] - pj[a];
                        let ua2 = diff * diff * inv_l2[a];
                        let ga = g_buf[a];

                        let mut ga_gg_w = 0.0_f64;

                        for q in 0..dim {
                            ga_gg_w += g_buf[q]
                                * (w_mat[(rb + 1 + a) * m + (cb + 1 + q)]
                                    + w_mat[(rb + 1 + q) * m + (cb + 1 + a)]);
                        }

                        let direct = 2.0
                            * c_aps
                            * (ga * (w_mat[(rb + 1 + a) * m + cb] - w_mat[rb * m + (cb + 1 + a)])
                                - inv_l2[a] * w_mat[(rb + 1 + a) * m + (cb + 1 + a)])
                            + 10.0 * c * ga * ga_gg_w;
                        let contrib = mult * (u2_coeff * ua2 + direct);

                        if spec.is_ard {
                            grad_out[a] += contrib;
                        } else {
                            grad_out[0] += contrib;
                        }
                    }
                }
                KernelFamily::Matern32 => {
                    let s = SQRT_3 * r;
                    let e = var * (-s).exp();
                    let e3 = 3.0 * e;
                    let inv_r_sqrt3 = if r > 1e-14 { SQRT_3 / r } else { 0.0 };
                    let t2_u2 = if r > 1e-12 {
                        -e3 * (SQRT_3 / r) * (SQRT_3 / r + 1.0 / r2)
                    } else {
                        0.0
                    };

                    let u2_coeff = e3 * w00 - e3 * inv_r_sqrt3 * s_gp_w
                        + e3 * inv_r_sqrt3 * s_diag_il2
                        + t2_u2 * s_gg_w;
                    let off_scale = if r > 1e-14 { SQRT_3 / r } else { 0.0 };

                    for a in 0..dim {
                        let diff = pi[a] - pj[a];
                        let ua2 = diff * diff * inv_l2[a];
                        let ga = g_buf[a];

                        let mut ga_gg_w = 0.0_f64;

                        for q in 0..dim {
                            ga_gg_w += g_buf[q]
                                * (w_mat[(rb + 1 + a) * m + (cb + 1 + q)]
                                    + w_mat[(rb + 1 + q) * m + (cb + 1 + a)]);
                        }

                        let direct = 2.0
                            * e3
                            * (ga * (w_mat[(rb + 1 + a) * m + cb] - w_mat[rb * m + (cb + 1 + a)])
                                - inv_l2[a] * w_mat[(rb + 1 + a) * m + (cb + 1 + a)]
                                + off_scale * ga * ga_gg_w);
                        let contrib = mult * (u2_coeff * ua2 + direct);

                        if spec.is_ard {
                            grad_out[a] += contrib;
                        } else {
                            grad_out[0] += contrib;
                        }
                    }
                }
            }
        }
    }

    grad_out[spec.n_ls] = d_var;

    if spec.optimize_noise {
        grad_out[spec.n_ls + 1] = d_vn;
        grad_out[spec.n_ls + 2] = d_gn;
    }
}

#[cfg(test)]
#[path = "mle_tests.rs"]
mod tests;
