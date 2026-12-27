//! Cached disjoint Pareto box decompositions for exact 2D/3D `EHVI`
//! (with analytical derivatives) and box-clipped Owen-Sobol QMC `qNEHVI`.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::OwenSobol;
use broomstick_stats::acquisition::{ObjectiveSense, hypervolume_2d, hypervolume_3d};
use minimancer_core::CounterRng;

use crate::high_sigma::fast_normal_inv_cdf;

const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;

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
    for s in staircase.iter() {
        if s[0] <= pt[0] && s[1] <= pt[1] {
            return;
        }
    }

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
