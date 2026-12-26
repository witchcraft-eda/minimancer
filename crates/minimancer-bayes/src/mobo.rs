//! Multi-Objective Bayesian Optimization (`qNEHVI` & exact 2D/3D `EHVI`)
//! with cached $O(P \log P)$ disjoint Pareto box decompositions, exact analytical
//! `L-BFGS-B` acquisition refinement reusing a single workspace, warm-started
//! MLE refits, and Kriging Believer parallel batching without fantasy double-counting.

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel};
use broomstick_stats::OwenSobol;
use broomstick_stats::acquisition::{ObjectiveSense, hypervolume_2d, hypervolume_3d};
use minimancer_core::{
    AskTellSolver, BestSolution, Bounds, Candidate, CounterRng, DesignSpace, Error, NoStop,
    Objective, Result, TerminationReason, TrialEvaluation, TrialStatus,
};
use minimancer_local::{LbfgsB, LbfgsBOptions, LbfgsBWorkspace};

use crate::bo::{l2_dist_sq, sample_qmc_unit};
use crate::high_sigma::fast_normal_inv_cdf;
use crate::surrogate::{IncrementalGp, SurrogateWorkspace};

const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;

/// Configuration for [`MultiObjectiveBayesianOptimizer`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MoboOptions {
    /// Reference point for dominated hypervolume computation (`len == 2` or `3`, all minimized).
    pub reference_point: Vec<f64>,
    /// Number of initial Owen-Sobol points (`0` uses `max(6, 2 * dim + 2)`).
    pub num_initial_points: usize,
    /// Number of QMC screening points evaluated per acquisition step (default `512`).
    pub num_screen_samples: usize,
    /// Number of `L-BFGS-B` local restarts per batch candidate (default `6`).
    pub num_restarts: usize,
    /// Number of QMC reparameterization samples used by `qnehvi` scoring (default `64`).
    pub qnehvi_mc_samples: usize,
    /// Observation noise variance per objective GP (default `1e-6`).
    pub noise_variance: f64,
    /// Refit objective GP hyperparameters via MLE every `refit_interval` observations (default `4`).
    pub refit_interval: usize,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl MoboOptions {
    /// Construct default options for a 2D or 3D hypervolume `reference_point`.
    #[must_use]
    pub fn new(reference_point: Vec<f64>) -> Self {
        Self {
            reference_point,
            num_initial_points: 0,
            num_screen_samples: 512,
            num_restarts: 6,
            qnehvi_mc_samples: 64,
            noise_variance: 1e-6,
            refit_interval: 4,
            seed: 42,
        }
    }
}

/// One disjoint axis-aligned non-dominated box `[lo, hi]` for cached 2D/3D EHVI
/// and box-clipped QMC `qNEHVI` (with `lo[j] = f64::NEG_INFINITY` when unbounded below).
#[derive(Clone, Copy, Debug)]
struct NondomBox3 {
    lo: [f64; 3],
    hi: [f64; 3],
}

/// Cached exact disjoint box partitioning of the non-dominated region below a
/// 2D or 3D reference point, built ONCE per Pareto front in $O(P \log P)$ (2D)
/// or top-down descending-$z$ incremental 2D staircase sweep (3D)!
#[derive(Clone, Debug)]
pub(crate) struct ParetoBoxCache {
    dim: usize,
    boxes: Vec<NondomBox3>,
}

impl ParetoBoxCache {
    /// Build the exact disjoint non-dominated box decomposition for a 2D or 3D front.
    pub(crate) fn build(front: &[Vec<f64>], reference: &[f64]) -> Self {
        let m = reference.len();

        if m == 2 {
            Self::build_2d(front, [reference[0], reference[1]])
        } else {
            Self::build_3d(front, [reference[0], reference[1], reference[2]])
        }
    }

    fn build_2d(front: &[Vec<f64>], r: [f64; 2]) -> Self {
        let mut pts: Vec<[f64; 2]> = front
            .iter()
            .filter(|p| p.len() >= 2 && p[0] < r[0] && p[1] < r[1])
            .map(|p| [p[0], p[1]])
            .collect();

        // Sort ascending in x, tie-breaking ascending in y, then prune dominated points in O(P).
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));

        let mut nd: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
        let mut min_y = f64::INFINITY;

        for p in pts {
            if p[1] < min_y {
                nd.push(p);
                min_y = p[1];
            }
        }

        let mut boxes = Vec::with_capacity(nd.len() + 1);

        if nd.is_empty() {
            boxes.push(NondomBox3 {
                lo: [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
                hi: [r[0], r[1], 1.0],
            });
            return Self { dim: 2, boxes };
        }

        boxes.push(NondomBox3 {
            lo: [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
            hi: [nd[0][0], r[1], 1.0],
        });

        for k in 1..nd.len() {
            if nd[k][0] > nd[k - 1][0] {
                boxes.push(NondomBox3 {
                    lo: [nd[k - 1][0], f64::NEG_INFINITY, 0.0],
                    hi: [nd[k][0], nd[k - 1][1], 1.0],
                });
            }
        }

        let last = nd[nd.len() - 1];

        if r[0] > last[0] {
            boxes.push(NondomBox3 {
                lo: [last[0], f64::NEG_INFINITY, 0.0],
                hi: [r[0], last[1], 1.0],
            });
        }

        Self { dim: 2, boxes }
    }

    fn build_3d(front: &[Vec<f64>], r: [f64; 3]) -> Self {
        let mut pts: Vec<[f64; 3]> = front
            .iter()
            .filter(|p| p.len() >= 3 && p[0] < r[0] && p[1] < r[1] && p[2] < r[2])
            .map(|p| [p[0], p[1], p[2]])
            .collect();

        // Sort ascending in z = p[2] for top-down slab sweep!
        pts.sort_by(|a, b| {
            a[2].total_cmp(&b[2])
                .then_with(|| a[0].total_cmp(&b[0]))
                .then_with(|| a[1].total_cmp(&b[1]))
        });

        let mut boxes = Vec::new();

        if pts.is_empty() {
            boxes.push(NondomBox3 {
                lo: [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
                hi: r,
            });
            return Self { dim: 3, boxes };
        }

        // First z-slab (-inf, pts[0][2]]: no points dominate yet.
        boxes.push(NondomBox3 {
            lo: [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
            hi: [r[0], r[1], pts[0][2]],
        });

        // Incremental 2D Pareto staircase (sorted ascending x, strictly descending y).
        let mut staircase: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
        let mut idx = 0_usize;

        while idx < pts.len() {
            let z_lo = pts[idx][2];

            // Insert all points sharing this exact z-level into the 2D staircase.
            while idx < pts.len() && pts[idx][2] == z_lo {
                insert_into_2d_staircase(&mut staircase, [pts[idx][0], pts[idx][1]]);
                idx += 1;
            }

            let z_hi = if idx < pts.len() { pts[idx][2] } else { r[2] };

            if z_hi <= z_lo {
                continue;
            }

            if staircase.is_empty() {
                boxes.push(NondomBox3 {
                    lo: [f64::NEG_INFINITY, f64::NEG_INFINITY, z_lo],
                    hi: [r[0], r[1], z_hi],
                });
            } else {
                boxes.push(NondomBox3 {
                    lo: [f64::NEG_INFINITY, f64::NEG_INFINITY, z_lo],
                    hi: [staircase[0][0], r[1], z_hi],
                });

                for k in 1..staircase.len() {
                    if staircase[k][0] > staircase[k - 1][0] {
                        boxes.push(NondomBox3 {
                            lo: [staircase[k - 1][0], f64::NEG_INFINITY, z_lo],
                            hi: [staircase[k][0], staircase[k - 1][1], z_hi],
                        });
                    }
                }

                let last = staircase[staircase.len() - 1];

                if r[0] > last[0] {
                    boxes.push(NondomBox3 {
                        lo: [last[0], f64::NEG_INFINITY, z_lo],
                        hi: [r[0], last[1], z_hi],
                    });
                }
            }
        }

        Self { dim: 3, boxes }
    }

    /// Zero-allocation exact EHVI value in $O(\text{cells})$ flops!
    #[inline]
    pub(crate) fn eval_ehvi(&self, means: [f64; 3], stds: [f64; 3]) -> f64 {
        let mut total = 0.0_f64;

        if self.dim == 2 {
            for b in &self.boxes {
                let p0 = psi_interval(b.lo[0], b.hi[0], means[0], stds[0]).0;

                if p0 <= 0.0 {
                    continue;
                }

                let p1 = psi_interval(b.lo[1], b.hi[1], means[1], stds[1]).0;
                total += p0 * p1;
            }
        } else {
            for b in &self.boxes {
                let p2 = psi_interval(b.lo[2], b.hi[2], means[2], stds[2]).0;

                if p2 <= 0.0 {
                    continue;
                }

                let p0 = psi_interval(b.lo[0], b.hi[0], means[0], stds[0]).0;

                if p0 <= 0.0 {
                    continue;
                }

                let p1 = psi_interval(b.lo[1], b.hi[1], means[1], stds[1]).0;
                total += p0 * p1 * p2;
            }
        }

        total
    }

    /// Zero-allocation exact EHVI value and analytical derivatives
    /// `([d_mean; 3], [d_std; 3])` in $O(\text{cells})$ flops!
    #[inline]
    pub(crate) fn eval_ehvi_with_grad(
        &self,
        means: [f64; 3],
        stds: [f64; 3],
    ) -> (f64, [f64; 3], [f64; 3]) {
        let mut total = 0.0_f64;
        let mut dm = [0.0_f64; 3];
        let mut ds = [0.0_f64; 3];

        if self.dim == 2 {
            for b in &self.boxes {
                let (p0, dm0, ds0) = psi_interval(b.lo[0], b.hi[0], means[0], stds[0]);

                if p0 == 0.0 && dm0 == 0.0 && ds0 == 0.0 {
                    continue;
                }

                let (p1, dm1, ds1) = psi_interval(b.lo[1], b.hi[1], means[1], stds[1]);

                if p1 == 0.0 && dm1 == 0.0 && ds1 == 0.0 {
                    continue;
                }

                total += p0 * p1;
                dm[0] += dm0 * p1;
                ds[0] += ds0 * p1;
                dm[1] += p0 * dm1;
                ds[1] += p0 * ds1;
            }
        } else {
            for b in &self.boxes {
                let (p2, dm2, ds2) = psi_interval(b.lo[2], b.hi[2], means[2], stds[2]);

                if p2 == 0.0 && dm2 == 0.0 && ds2 == 0.0 {
                    continue;
                }

                let (p0, dm0, ds0) = psi_interval(b.lo[0], b.hi[0], means[0], stds[0]);

                if p0 == 0.0 && dm0 == 0.0 && ds0 == 0.0 {
                    continue;
                }

                let (p1, dm1, ds1) = psi_interval(b.lo[1], b.hi[1], means[1], stds[1]);

                if p1 == 0.0 && dm1 == 0.0 && ds1 == 0.0 {
                    continue;
                }

                let p01 = p0 * p1;
                let p02 = p0 * p2;
                let p12 = p1 * p2;

                total += p01 * p2;
                dm[0] += dm0 * p12;
                ds[0] += ds0 * p12;
                dm[1] += dm1 * p02;
                ds[1] += ds1 * p02;
                dm[2] += dm2 * p01;
                ds[2] += ds2 * p01;
            }
        }

        (total, dm, ds)
    }

    /// Fast box-clipped QMC `qNEHVI` over `S` reparameterized normal samples for a
    /// batch of `q` candidates (`means[c]`, `stds[c]`), reusing the cached disjoint
    /// Pareto boxes directly (zero per-sample front reconstruction!).
    pub(crate) fn eval_qnehvi_qmc(
        &self,
        means: &[&[f64]],
        stds: &[&[f64]],
        mc_samples: usize,
        seed: u64,
    ) -> f64 {
        let q = means.len();
        let m = self.dim;

        if q == 0 || mc_samples == 0 || self.boxes.is_empty() {
            return 0.0;
        }

        let total_dim = q * m;
        let mut qmc = if total_dim <= 1024 {
            OwenSobol::new(total_dim, seed).ok()
        } else {
            None
        };
        let mut rng = CounterRng::new(seed ^ 0x9E37_79B9);
        let mut u_draw = vec![0.0_f64; total_dim];
        let mut samples = vec![[0.0_f64; 3]; q];
        let mut active = Vec::with_capacity(q);
        let mut pruned = Vec::with_capacity(q);
        let mut sum_hvi = 0.0_f64;

        for _ in 0..mc_samples {
            if let Some(ref mut seq) = qmc {
                let _ = seq.next_into(&mut u_draw);

                for c in 0..q {
                    for j in 0..m {
                        let z = fast_normal_inv_cdf(u_draw[c * m + j].clamp(1e-12, 1.0 - 1e-12));
                        samples[c][j] = means[c][j] + stds[c][j] * z;
                    }
                }
            } else {
                for c in 0..q {
                    for j in 0..m {
                        samples[c][j] = means[c][j] + stds[c][j] * rng.next_normal();
                    }
                }
            }

            let mut sample_hvi = 0.0_f64;

            for b in &self.boxes {
                active.clear();

                for pt in &samples {
                    if m == 2 {
                        if pt[0] < b.hi[0] && pt[1] < b.hi[1] {
                            active.push([pt[0].max(b.lo[0]), pt[1].max(b.lo[1]), 0.0]);
                        }
                    } else if pt[0] < b.hi[0] && pt[1] < b.hi[1] && pt[2] < b.hi[2] {
                        active.push([pt[0].max(b.lo[0]), pt[1].max(b.lo[1]), pt[2].max(b.lo[2])]);
                    }
                }

                match active.len() {
                    0 => {}
                    1 => {
                        let p = active[0];
                        sample_hvi += if m == 2 {
                            (b.hi[0] - p[0]) * (b.hi[1] - p[1])
                        } else {
                            (b.hi[0] - p[0]) * (b.hi[1] - p[1]) * (b.hi[2] - p[2])
                        };
                    }
                    _ => {
                        // Prune dominated points inside cell B, then evaluate exact union volume!
                        pruned.clear();

                        'outer: for (i, &pi) in active.iter().enumerate() {
                            for (j, &pj) in active.iter().enumerate() {
                                if i == j {
                                    continue;
                                }

                                let dom = if m == 2 {
                                    pj[0] <= pi[0]
                                        && pj[1] <= pi[1]
                                        && (pj[0] < pi[0] || pj[1] < pi[1] || j < i)
                                } else {
                                    pj[0] <= pi[0]
                                        && pj[1] <= pi[1]
                                        && pj[2] <= pi[2]
                                        && (pj[0] < pi[0]
                                            || pj[1] < pi[1]
                                            || pj[2] < pi[2]
                                            || j < i)
                                };

                                if dom {
                                    continue 'outer;
                                }
                            }

                            pruned.push(pi);
                        }

                        sample_hvi += cell_union_volume(&pruned, b.hi, m);
                    }
                }
            }

            sum_hvi += sample_hvi;
        }

        sum_hvi / (mc_samples as f64)
    }
}

/// Exact union volume of `pts` (all strictly below `hi`) inside `(-inf, hi]`.
fn cell_union_volume(pts: &[[f64; 3]], hi: [f64; 3], m: usize) -> f64 {
    let r = pts.len();

    if r == 0 {
        return 0.0;
    }

    if r == 1 {
        let p = pts[0];
        return if m == 2 {
            (hi[0] - p[0]) * (hi[1] - p[1])
        } else {
            (hi[0] - p[0]) * (hi[1] - p[1]) * (hi[2] - p[2])
        };
    }

    if r == 2 {
        let p0 = pts[0];
        let p1 = pts[1];

        return if m == 2 {
            let v0 = (hi[0] - p0[0]) * (hi[1] - p0[1]);
            let v1 = (hi[0] - p1[0]) * (hi[1] - p1[1]);
            let v01 = (hi[0] - p0[0].max(p1[0])) * (hi[1] - p0[1].max(p1[1]));
            (v0 + v1 - v01).max(0.0)
        } else {
            let v0 = (hi[0] - p0[0]) * (hi[1] - p0[1]) * (hi[2] - p0[2]);
            let v1 = (hi[0] - p1[0]) * (hi[1] - p1[1]) * (hi[2] - p1[2]);
            let v01 = (hi[0] - p0[0].max(p1[0]))
                * (hi[1] - p0[1].max(p1[1]))
                * (hi[2] - p0[2].max(p1[2]));
            (v0 + v1 - v01).max(0.0)
        };
    }

    if r <= 6 {
        // Exact inclusion-exclusion over 2^r - 1 subsets (zero heap allocations!).
        let subsets = 1_usize << r;
        let mut vol = 0.0_f64;

        for mask in 1..subsets {
            let mut mx = [f64::NEG_INFINITY; 3];
            let mut bits = 0_u32;

            for (i, &p) in pts.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    bits += 1;
                    mx[0] = mx[0].max(p[0]);
                    mx[1] = mx[1].max(p[1]);

                    if m == 3 {
                        mx[2] = mx[2].max(p[2]);
                    }
                }
            }

            let box_v = if m == 2 {
                (hi[0] - mx[0]) * (hi[1] - mx[1])
            } else {
                (hi[0] - mx[0]) * (hi[1] - mx[1]) * (hi[2] - mx[2])
            };

            if bits % 2 == 1 {
                vol += box_v;
            } else {
                vol -= box_v;
            }
        }

        return vol.max(0.0);
    }

    if m == 2 {
        let p2: Vec<[f64; 2]> = pts.iter().map(|p| [p[0], p[1]]).collect();
        hypervolume_2d(&p2, [hi[0], hi[1]], [ObjectiveSense::Minimize; 2]).unwrap_or(0.0)
    } else {
        hypervolume_3d(pts, hi, [ObjectiveSense::Minimize; 3]).unwrap_or(0.0)
    }
}

fn insert_into_2d_staircase(staircase: &mut Vec<[f64; 2]>, pt: [f64; 2]) {
    // Reject if dominated by any existing point in staircase.
    for s in staircase.iter() {
        if s[0] <= pt[0] && s[1] <= pt[1] {
            return;
        }
    }

    // Remove existing points dominated by pt, then insert keeping x ascending.
    staircase.retain(|s| !(pt[0] <= s[0] && pt[1] <= s[1]));
    let pos = staircase.partition_point(|s| s[0] < pt[0]);
    staircase.insert(pos, pt);
}

/// Exact 1D Gaussian expected truncated improvement $\Psi(a, b; \mu, \sigma) =
/// \mathbb{E}[\max(0, b - \max(Y, a))]$ and its analytical derivatives
/// $(\partial \Psi / \partial \mu, \partial \Psi / \partial \sigma)$.
#[inline]
fn psi_interval(a: f64, b: f64, mu: f64, sd: f64) -> (f64, f64, f64) {
    if sd <= 1e-15 {
        let val_b = (b - mu).max(0.0);
        let dm_b = if mu < b { -1.0 } else { 0.0 };

        if !a.is_finite() {
            return (val_b, dm_b, 0.0);
        }

        let val_a = (a - mu).max(0.0);
        let dm_a = if mu < a { -1.0 } else { 0.0 };
        return ((val_b - val_a).max(0.0), dm_b - dm_a, 0.0);
    }

    let inv_sd = 1.0 / sd;
    let zb = (b - mu) * inv_sd;

    // Fast exact tail short-circuiting avoiding expensive erfc/exp when zb < -8.5.
    if zb < -8.5 {
        return (0.0, 0.0, 0.0);
    }

    if !a.is_finite() {
        if zb > 8.5 {
            return ((b - mu).max(0.0), -1.0, 0.0);
        }

        let cdf_b = normal_cdf(zb);
        let pdf_b = INV_SQRT_TAU * (-0.5 * zb * zb).exp();
        let val = ((b - mu) * cdf_b + sd * pdf_b).max(0.0);
        return (val, -cdf_b, pdf_b);
    }

    let za = (a - mu) * inv_sd;

    if za > 8.5 {
        return ((b - a).max(0.0), 0.0, 0.0);
    }

    // Cancellation-free evaluation for deep positive tails (mu << a < b).
    if za > 6.0 {
        let tail_b = normal_cdf(-zb);
        let tail_a = normal_cdf(-za);
        let pdf_b = INV_SQRT_TAU * (-0.5 * zb * zb).exp();
        let pdf_a = INV_SQRT_TAU * (-0.5 * za * za).exp();
        let val = ((b - a) - (b - mu) * tail_b + (a - mu) * tail_a + sd * (pdf_b - pdf_a)).max(0.0);
        let dm = tail_b - tail_a;
        let ds = pdf_b - pdf_a;
        return (val, dm, ds);
    }

    let cdf_b = normal_cdf(zb);
    let cdf_a = normal_cdf(za);
    let pdf_b = INV_SQRT_TAU * (-0.5 * zb * zb).exp();
    let pdf_a = INV_SQRT_TAU * (-0.5 * za * za).exp();

    let psi_b = (b - mu) * cdf_b + sd * pdf_b;
    let psi_a = (a - mu) * cdf_a + sd * pdf_a;
    ((psi_b - psi_a).max(0.0), cdf_a - cdf_b, pdf_b - pdf_a)
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MoboObs {
    unit: Vec<f64>,
    point: Vec<f64>,
    objectives: Vec<f64>,
    feasible: bool,
}

/// Complete serializable checkpoint of [`MultiObjectiveBayesianOptimizer`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MoboCheckpoint {
    space: DesignSpace,
    options: MoboOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<MoboObs>,
    pending: Vec<Candidate>,
    obs_since_refit: usize,
}

/// Multi-Objective Bayesian Optimizer using independent ARD GP surrogates per
/// objective with cached disjoint-box exact analytical `EHVI` (`L-BFGS-B`) and
/// batched `qNEHVI` (Kriging Believer + Owen-Sobol QMC reparameterization).
#[derive(Clone, Debug)]
pub struct MultiObjectiveBayesianOptimizer {
    space: DesignSpace,
    options: MoboOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    init_queue: Vec<Vec<f64>>,
    observations: Vec<MoboObs>,
    pending: Vec<Candidate>,
    surrogates: Vec<IncrementalGp>,
    obs_since_refit: usize,
}

impl MultiObjectiveBayesianOptimizer {
    /// Construct a new [`MultiObjectiveBayesianOptimizer`] for 2D or 3D Pareto fronts.
    ///
    /// # Errors
    ///
    /// Rejects `reference_point.len() ∉ {2, 3}` or non-finite reference coordinates.
    pub fn new(space: DesignSpace, options: MoboOptions) -> Result<Self> {
        let m = options.reference_point.len();

        if m != 2 && m != 3 {
            return Err(Error::InvalidParameter(
                "MOBO currently supports 2 or 3 objectives (reference_point.len() in {2, 3})",
            ));
        }

        if !options.reference_point.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let dim = space.dim();
        let n_init = if options.num_initial_points == 0 {
            (2 * dim + 2).clamp(6, 20)
        } else {
            options.num_initial_points.max(3)
        };
        let seed = options.seed;
        let init_queue = sample_qmc_unit(dim, n_init, seed.wrapping_add(1))?;

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            init_queue,
            observations: Vec::new(),
            pending: Vec::new(),
            surrogates: Vec::new(),
            obs_since_refit: 0,
        })
    }

    /// Extract all non-dominated feasible objective vectors observed so far.
    #[must_use]
    pub fn pareto_objectives(&self) -> Vec<Vec<f64>> {
        let feasible: Vec<&Vec<f64>> = self
            .observations
            .iter()
            .filter(|o| o.feasible)
            .map(|o| &o.objectives)
            .collect();

        let n = feasible.len();
        let mut front = Vec::new();

        'outer: for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }

                let mut all_le = true;
                let mut any_lt = false;

                for (&fj, &fi) in feasible[j].iter().zip(feasible[i].iter()) {
                    if fj > fi {
                        all_le = false;
                        break;
                    }

                    if fj < fi {
                        any_lt = true;
                    }
                }

                if all_le && any_lt {
                    continue 'outer;
                }
            }

            front.push(feasible[i].clone());
        }

        front.sort_by(|a, b| a[0].total_cmp(&b[0]));
        front
    }

    /// Compute the exact current dominated hypervolume above `options.reference_point`.
    ///
    /// # Errors
    ///
    /// Propagates hypervolume evaluation errors.
    pub fn hypervolume(&self) -> Result<f64> {
        let front = self.pareto_objectives();

        if self.options.reference_point.len() == 2 {
            let pts: Vec<[f64; 2]> = front.iter().map(|p| [p[0], p[1]]).collect();
            hypervolume_2d(
                &pts,
                [
                    self.options.reference_point[0],
                    self.options.reference_point[1],
                ],
                [ObjectiveSense::Minimize; 2],
            )
            .map_err(|_| Error::NonFinite)
        } else {
            let pts: Vec<[f64; 3]> = front.iter().map(|p| [p[0], p[1], p[2]]).collect();
            hypervolume_3d(
                &pts,
                [
                    self.options.reference_point[0],
                    self.options.reference_point[1],
                    self.options.reference_point[2],
                ],
                [ObjectiveSense::Minimize; 3],
            )
            .map_err(|_| Error::NonFinite)
        }
    }

    fn fit_surrogates(&mut self) -> Result<()> {
        let n = self.observations.len();

        if n < 2 {
            return Ok(());
        }

        let dim = self.space.dim();
        let m = self.options.reference_point.len();
        let pts: Vec<&[f64]> = self
            .observations
            .iter()
            .map(|o| o.unit.as_slice())
            .collect();
        let fit_opts = GpFitOptions::default()
            .with_max_iters(35)
            .with_length_scale_bounds(0.03, 5.0);
        let reserve = n + 32;

        // Warm-start MLE refits from previous fitted objective kernels!
        let prev_kernels: Vec<GpKernel> = self
            .surrogates
            .iter()
            .map(|gp| gp.kernel().clone())
            .collect();
        self.surrogates.clear();

        for k in 0..m {
            let vals: Vec<f64> = self.observations.iter().map(|o| o.objectives[k]).collect();
            let init_k = prev_kernels.get(k).cloned().unwrap_or_else(|| {
                let mean = vals.iter().sum::<f64>() / (n as f64);
                let var = (vals.iter().map(|&y| (y - mean).powi(2)).sum::<f64>() / (n as f64))
                    .clamp(1e-4, 1e6);

                if dim <= 12 {
                    GpKernel::ArdMatern52 {
                        length_scales: vec![0.4; dim],
                        variance: var,
                    }
                } else {
                    GpKernel::Matern52 {
                        length_scale: 0.5,
                        variance: var,
                    }
                }
            });

            let gp = IncrementalGp::fit_mle(
                &pts,
                &vals,
                init_k,
                self.options.noise_variance.max(1e-6),
                fit_opts,
                reserve,
            )?;
            self.surrogates.push(gp);
        }

        self.obs_since_refit = 0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn select_ehvi_candidate(
        &mut self,
        fantasy_surrogates: &[IncrementalGp],
        fantasy_box_cache: &ParetoBoxCache,
        base_box_cache: &ParetoBoxCache,
        pending_means: &[Vec<f64>],
        pending_stds: &[Vec<f64>],
        avoid: &[Vec<f64>],
    ) -> Result<Vec<f64>> {
        let dim = self.space.dim();
        let m = self.options.reference_point.len();
        let n_screen = self.options.num_screen_samples.max(64);
        let k_restarts = self.options.num_restarts.max(1);
        let mut ws = SurrogateWorkspace::with_capacity(self.observations.len() + 16, dim);
        let mut scored: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_screen);
        let seed = self.rng.next_u64();
        let mut pt = vec![0.0_f64; dim];
        let mut qmc = if dim <= 1024 {
            OwenSobol::new(dim, seed).ok()
        } else {
            None
        };

        for idx in 0..n_screen {
            if let Some(ref mut seq) = qmc {
                let _ = seq.next_into(&mut pt);
            } else {
                for (j, slot) in pt.iter_mut().enumerate().take(dim) {
                    *slot = self.rng.uniform_at(idx as u64, j as u64);
                }
            }

            let mut means = [0.0_f64; 3];
            let mut stds = [0.0_f64; 3];
            let mut ok = true;

            for k in 0..m {
                if let Ok(p) = fantasy_surrogates[k].predict_with_workspace(&pt, &mut ws) {
                    means[k] = p.mean;
                    stds[k] = p.std_dev;
                } else {
                    ok = false;
                    break;
                }
            }

            if !ok {
                continue;
            }

            let score = fantasy_box_cache.eval_ehvi(means, stds);
            scored.push((pt.clone(), score));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let bounds = Bounds::new(vec![0.0; dim], vec![1.0; dim])?;
        let lbfgs = LbfgsB::new(LbfgsBOptions {
            memory: 8,
            max_iterations: 25,
            grad_tol: 1e-6,
            ..LbfgsBOptions::default()
        });
        let mut lbfgs_ws = LbfgsBWorkspace::new(dim, 8)?;
        let ws_cell = RefCell::new(EhviScratch {
            surr_ws: SurrogateWorkspace::with_capacity(self.observations.len() + 16, dim),
            m_grads: [vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]],
            s_grads: [vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]],
        });

        let neg_ehvi = NegEhviObjective {
            dim,
            m,
            surrogates: fantasy_surrogates,
            box_cache: fantasy_box_cache,
            bounds: &bounds,
            scratch: &ws_cell,
        };

        let mut refined: Vec<(Vec<f64>, f64)> = Vec::with_capacity(k_restarts);

        for (start, base_score) in scored.iter().take(k_restarts) {
            if let Ok(summary) =
                lbfgs.solve_in_place(&neg_ehvi, start, Some(&bounds), &NoStop, &mut lbfgs_ws)
            {
                let s = -summary.value;

                if s.is_finite() && s >= *base_score {
                    refined.push((lbfgs_ws.current_x().to_vec(), s));
                } else {
                    refined.push((start.clone(), *base_score));
                }
            } else {
                refined.push((start.clone(), *base_score));
            }
        }

        // For batch q > 1, re-rank refined candidates using joint box-clipped QMC qNEHVI
        // evaluated against the TRUE observed base front AND TRUE base surrogates (no
        // Kriging Believer fantasy double-counting!).
        let mut best_u = refined
            .first()
            .map_or_else(|| vec![0.5; dim], |(u, _)| u.clone());

        if !pending_means.is_empty() && !refined.is_empty() {
            let mut best_q = f64::NEG_INFINITY;
            let mut c_mean = vec![0.0_f64; m];
            let mut c_std = vec![0.0_f64; m];

            for (cand_u, _) in &refined {
                for k in 0..m {
                    if let Ok(p) = self.surrogates[k].predict_with_workspace(cand_u, &mut ws) {
                        c_mean[k] = p.mean;
                        c_std[k] = p.std_dev;
                    }
                }

                let mut all_means: Vec<&[f64]> = pending_means.iter().map(Vec::as_slice).collect();
                let mut all_stds: Vec<&[f64]> = pending_stds.iter().map(Vec::as_slice).collect();
                all_means.push(&c_mean);
                all_stds.push(&c_std);

                let qval = base_box_cache.eval_qnehvi_qmc(
                    &all_means,
                    &all_stds,
                    self.options.qnehvi_mc_samples.max(16),
                    seed,
                );

                if qval > best_q {
                    best_q = qval;
                    best_u = cand_u.clone();
                }
            }
        } else if let Some((u, _)) = refined.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            best_u = u.clone();
        }

        if self
            .observations
            .iter()
            .map(|o| o.unit.as_slice())
            .chain(avoid.iter().map(Vec::as_slice))
            .any(|existing| l2_dist_sq(existing, &best_u) < 1e-9)
        {
            for slot in &mut best_u {
                *slot = (*slot + 0.04 * self.rng.next_normal()).clamp(0.0, 1.0);
            }
        }

        Ok(best_u)
    }
}

impl AskTellSolver for MultiObjectiveBayesianOptimizer {
    type Checkpoint = MoboCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let mut out = Vec::with_capacity(batch_size);

        while out.len() < batch_size && !self.init_queue.is_empty() {
            let unit = self.init_queue.remove(0);
            let point = self.space.decode(&unit)?;
            let id = self.next_id;
            self.next_id += 1;

            let cand = Candidate {
                id,
                unit_point: unit,
                point,
                fidelity: 0,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        if out.len() == batch_size {
            return Ok(out);
        }

        if self.surrogates.is_empty() {
            self.fit_surrogates()?;
        }

        let m = self.options.reference_point.len();
        let mut fantasy_surrogates = self.surrogates.clone();
        // Keep base_front (true observed front) strictly separate from fantasy_front!
        let base_front = self.pareto_objectives();
        let base_box_cache = ParetoBoxCache::build(&base_front, &self.options.reference_point);
        let mut fantasy_front = base_front;
        let mut pending_means: Vec<Vec<f64>> = Vec::new();
        let mut pending_stds: Vec<Vec<f64>> = Vec::new();
        let mut avoid: Vec<Vec<f64>> = out.iter().map(|c| c.unit_point.clone()).collect();
        let mut ws = SurrogateWorkspace::with_capacity(
            self.observations.len() + batch_size + 8,
            self.space.dim(),
        );

        while out.len() < batch_size {
            let cand_u = if !fantasy_surrogates.is_empty() {
                let fantasy_box_cache = if pending_means.is_empty() {
                    base_box_cache.clone()
                } else {
                    ParetoBoxCache::build(&fantasy_front, &self.options.reference_point)
                };

                self.select_ehvi_candidate(
                    &fantasy_surrogates,
                    &fantasy_box_cache,
                    &base_box_cache,
                    &pending_means,
                    &pending_stds,
                    &avoid,
                )?
            } else {
                let mut u = vec![0.0_f64; self.space.dim()];

                for slot in &mut u {
                    *slot = self.rng.next_f64();
                }

                u
            };

            if out.len() + 1 < batch_size && !fantasy_surrogates.is_empty() {
                // Record true-surrogate marginal (mean, std) for joint qNEHVI re-ranking,
                // while updating fantasy_surrogates + fantasy_front for diverse sequential proposals!
                let mut base_mean = vec![0.0_f64; m];
                let mut base_std = vec![0.0_f64; m];
                let mut f_mean = vec![0.0_f64; m];

                for k in 0..m {
                    if let Ok(bp) = self.surrogates[k].predict_with_workspace(&cand_u, &mut ws) {
                        base_mean[k] = bp.mean;
                        base_std[k] = bp.std_dev;
                    }

                    if let Ok(fp) = fantasy_surrogates[k].predict_with_workspace(&cand_u, &mut ws) {
                        f_mean[k] = fp.mean;
                        let _ = fantasy_surrogates[k].append_observation(&cand_u, fp.mean, &mut ws);
                    }
                }

                fantasy_front.push(f_mean);
                pending_means.push(base_mean);
                pending_stds.push(base_std);
            }

            let point = self.space.decode(&cand_u)?;
            let id = self.next_id;
            self.next_id += 1;
            avoid.push(cand_u.clone());

            let cand = Candidate {
                id,
                unit_point: cand_u,
                point,
                fidelity: 0,
            };
            self.pending.push(cand.clone());
            out.push(cand);
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        let m = self.options.reference_point.len();
        let mut need_refit = false;
        let mut ws = SurrogateWorkspace::with_capacity(
            self.observations.len() + evaluations.len() + 8,
            self.space.dim(),
        );

        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|c| c.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let cand = self.pending.swap_remove(pos);

            self.evaluations += 1;

            if ev.status != TrialStatus::Ok || ev.objectives.len() != m {
                continue;
            }

            if !ev.objectives.iter().all(|v| v.is_finite()) {
                continue;
            }

            let obs = MoboObs {
                unit: cand.unit_point,
                point: cand.point,
                objectives: ev.objectives.clone(),
                feasible: ev.is_feasible(),
            };

            if !self.surrogates.is_empty()
                && self.obs_since_refit + 1 < self.options.refit_interval.max(1)
            {
                let mut ok = true;

                for k in 0..m {
                    if self.surrogates[k]
                        .append_observation(&obs.unit, obs.objectives[k], &mut ws)
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                }

                if !ok {
                    need_refit = true;
                }
            } else {
                need_refit = true;
            }

            self.observations.push(obs);
            self.obs_since_refit += 1;
        }

        if need_refit && self.observations.len() >= 2 && self.init_queue.is_empty() {
            self.fit_surrogates()?;
        }

        self.iterations += 1;
        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        let front = self.pareto_objectives();
        let lead = front.first()?;
        let obs = self
            .observations
            .iter()
            .find(|o| o.feasible && o.objectives == *lead)?;

        Some(BestSolution {
            point: obs.point.clone(),
            unit_point: obs.unit.clone(),
            objectives: obs.objectives.clone(),
            constraint_violation: 0.0,
            feasible: true,
            evaluations: self.evaluations,
            iterations: self.iterations,
            total_cost: self.evaluations as f64,
            termination: TerminationReason::BudgetExhausted,
        })
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }

    fn iterations(&self) -> usize {
        self.iterations
    }

    fn is_finished(&self) -> bool {
        false
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        None
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        MoboCheckpoint {
            space: self.space.clone(),
            options: self.options.clone(),
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            init_queue: self.init_queue.clone(),
            observations: self.observations.clone(),
            pending: self.pending.clone(),
            obs_since_refit: self.obs_since_refit,
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        let mut solver = Self {
            space: cp.space,
            options: cp.options,
            rng: cp.rng,
            next_id: cp.next_id,
            evaluations: cp.evaluations,
            iterations: cp.iterations,
            init_queue: cp.init_queue,
            observations: cp.observations,
            pending: cp.pending,
            surrogates: Vec::new(),
            obs_since_refit: cp.obs_since_refit,
        };

        if solver.observations.len() >= 2 && solver.init_queue.is_empty() {
            solver.fit_surrogates()?;
        }

        Ok(solver)
    }
}

struct EhviScratch {
    surr_ws: SurrogateWorkspace,
    m_grads: [Vec<f64>; 3],
    s_grads: [Vec<f64>; 3],
}

struct NegEhviObjective<'a, 'b> {
    dim: usize,
    m: usize,
    surrogates: &'a [IncrementalGp],
    box_cache: &'a ParetoBoxCache,
    bounds: &'a Bounds,
    scratch: &'b RefCell<EhviScratch>,
}

impl Objective for NegEhviObjective<'_, '_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut sc = self.scratch.borrow_mut();
        let mut means = [0.0_f64; 3];
        let mut stds = [0.0_f64; 3];

        for k in 0..self.m {
            let p = self.surrogates[k].predict_with_workspace(x, &mut sc.surr_ws)?;
            means[k] = p.mean;
            stds[k] = p.std_dev;
        }

        Ok(-self.box_cache.eval_ehvi(means, stds))
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let d = self.dim;
        let mut guard = self.scratch.borrow_mut();
        let sc = &mut *guard;
        let mut means = [0.0_f64; 3];
        let mut stds = [0.0_f64; 3];

        for k in 0..self.m {
            let p = self.surrogates[k].predict_with_gradient_with_workspace(x, &mut sc.surr_ws)?;
            means[k] = p.mean;
            stds[k] = p.std_dev;
            sc.m_grads[k][..d].copy_from_slice(sc.surr_ws.mean_grad(d));
            sc.s_grads[k][..d].copy_from_slice(sc.surr_ws.std_dev_grad(d));
        }

        let (val, dm, ds) = self.box_cache.eval_ehvi_with_grad(means, stds);

        for i in 0..d {
            let mut acc = 0.0_f64;

            for k in 0..self.m {
                acc += dm[k] * sc.m_grads[k][i] + ds[k] * sc.s_grads[k][i];
            }

            grad_out[i] = -acc;
        }

        Ok(-val)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use broomstick_stats::acquisition::{ehvi_2d, ehvi_3d};

    #[test]
    fn cached_pareto_boxes_match_broomstick_ehvi_2d_and_3d_to_machine_precision() {
        let f2 = vec![vec![0.2, 0.8], vec![0.5, 0.45], vec![0.75, 0.25]];
        let r2 = [1.2, 1.2];
        let cache2 = ParetoBoxCache::build(&f2, &r2);
        let f2_arr: Vec<[f64; 2]> = f2.iter().map(|p| [p[0], p[1]]).collect();

        let (v, dm, ds) = cache2.eval_ehvi_with_grad([0.4, 0.5, 0.0], [0.25, 0.3, 0.0]);
        let ref2 = ehvi_2d(
            [0.4, 0.5],
            [0.25, 0.3],
            &f2_arr,
            r2,
            [ObjectiveSense::Minimize; 2],
        )
        .unwrap();

        assert!(
            (v - ref2.value).abs() < 1e-11,
            "2D val: {v} vs {}",
            ref2.value
        );
        assert!((dm[0] - ref2.d_mean[0]).abs() < 1e-11);
        assert!((dm[1] - ref2.d_mean[1]).abs() < 1e-11);
        assert!((ds[0] - ref2.d_std[0]).abs() < 1e-11);
        assert!((ds[1] - ref2.d_std[1]).abs() < 1e-11);

        let f3 = vec![
            vec![0.2, 0.8, 0.7],
            vec![0.5, 0.4, 0.6],
            vec![0.8, 0.2, 0.5],
            vec![0.3, 0.6, 0.3],
            vec![0.6, 0.7, 0.2],
        ];
        let r3 = [1.5, 1.5, 1.5];
        let cache3 = ParetoBoxCache::build(&f3, &r3);
        let f3_arr: Vec<[f64; 3]> = f3.iter().map(|p| [p[0], p[1], p[2]]).collect();

        let (v3, dm3, ds3) = cache3.eval_ehvi_with_grad([0.45, 0.5, 0.45], [0.2, 0.25, 0.18]);
        let ref3 = ehvi_3d(
            [0.45, 0.5, 0.45],
            [0.2, 0.25, 0.18],
            &f3_arr,
            r3,
            [ObjectiveSense::Minimize; 3],
        )
        .unwrap();

        assert!(
            (v3 - ref3.value).abs() < 1e-11,
            "3D val: {v3} vs {}",
            ref3.value
        );

        for k in 0..3 {
            assert!((dm3[k] - ref3.d_mean[k]).abs() < 1e-11);
            assert!((ds3[k] - ref3.d_std[k]).abs() < 1e-11);
        }
    }
}
