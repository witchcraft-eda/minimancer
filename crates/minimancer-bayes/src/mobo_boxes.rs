//! Cached disjoint Pareto box decompositions for exact 2D/3D `EHVI`
//! (with analytical derivatives) and box-clipped Owen-Sobol QMC `qNEHVI`,
//! delegating directly to `broomstick-stats`'s zero-allocation
//! [`Ehvi2dCache`] and [`Ehvi3dCache`].

use alloc::vec::Vec;

use broomstick_stats::acquisition::{Ehvi2dCache, Ehvi3dCache, ObjectiveSense, QnehviWorkspace};

/// Cached exact disjoint box partitioning of the non-dominated region below a
/// 2D or 3D reference point, backed by [`Ehvi2dCache`] / [`Ehvi3dCache`].
#[derive(Clone, Debug)]
pub(crate) enum ParetoBoxCache {
    Two(Option<Ehvi2dCache>),
    Three(Option<Ehvi3dCache>),
}

impl ParetoBoxCache {
    /// Build the exact disjoint non-dominated box decomposition for a 2D or 3D front.
    pub(crate) fn build(front: &[Vec<f64>], reference: &[f64]) -> Self {
        if reference.len() == 2 {
            let r = [reference[0], reference[1]];
            let pts: Vec<[f64; 2]> = front
                .iter()
                .filter(|p| p.len() >= 2 && p[0].is_finite() && p[1].is_finite())
                .map(|p| [p[0], p[1]])
                .collect();

            Self::Two(Ehvi2dCache::new(&pts, r, [ObjectiveSense::Minimize; 2]).ok())
        } else {
            let r = [reference[0], reference[1], reference[2]];
            let pts: Vec<[f64; 3]> = front
                .iter()
                .filter(|p| {
                    p.len() >= 3 && p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
                })
                .map(|p| [p[0], p[1], p[2]])
                .collect();

            Self::Three(Ehvi3dCache::new(&pts, r, [ObjectiveSense::Minimize; 3]).ok())
        }
    }

    /// Zero-allocation exact EHVI value in $O(\text{cells})$ flops.
    #[inline]
    pub(crate) fn eval_ehvi(&self, means: [f64; 3], stds: [f64; 3]) -> f64 {
        match self {
            Self::Two(Some(cache)) => cache
                .evaluate([means[0], means[1]], [stds[0].max(0.0), stds[1].max(0.0)])
                .unwrap_or(0.0),
            Self::Three(Some(cache)) => cache
                .evaluate(
                    means,
                    [stds[0].max(0.0), stds[1].max(0.0), stds[2].max(0.0)],
                )
                .unwrap_or(0.0),
            Self::Two(None) | Self::Three(None) => 0.0,
        }
    }

    /// Zero-allocation exact EHVI value and analytical derivatives
    /// `([d_mean; 3], [d_std; 3])` in $O(\text{cells})$ flops.
    #[inline]
    pub(crate) fn eval_ehvi_with_grad(
        &self,
        means: [f64; 3],
        stds: [f64; 3],
    ) -> (f64, [f64; 3], [f64; 3]) {
        match self {
            Self::Two(Some(cache)) => {
                match cache.evaluate_with_gradient(
                    [means[0], means[1]],
                    [stds[0].max(0.0), stds[1].max(0.0)],
                ) {
                    Ok(ev) => (
                        ev.value,
                        [ev.d_mean[0], ev.d_mean[1], 0.0],
                        [ev.d_std[0], ev.d_std[1], 0.0],
                    ),
                    Err(_) => (0.0, [0.0; 3], [0.0; 3]),
                }
            }
            Self::Three(Some(cache)) => {
                match cache.evaluate_with_gradient(
                    means,
                    [stds[0].max(0.0), stds[1].max(0.0), stds[2].max(0.0)],
                ) {
                    Ok(ev) => (ev.value, ev.d_mean, ev.d_std),
                    Err(_) => (0.0, [0.0; 3], [0.0; 3]),
                }
            }
            Self::Two(None) | Self::Three(None) => (0.0, [0.0; 3], [0.0; 3]),
        }
    }

    /// Zero-allocation box-clipped QMC `qNEHVI` for a batch of 2D candidates
    /// reusing a pre-allocated [`QnehviWorkspace`].
    #[inline]
    pub(crate) fn eval_qnehvi_2d_with_workspace(
        &self,
        means: &[[f64; 2]],
        stds: &[[f64; 2]],
        workspace: &mut QnehviWorkspace,
    ) -> f64 {
        match self {
            Self::Two(Some(cache)) => cache
                .qnehvi_with_workspace(means, stds, workspace)
                .unwrap_or(0.0),
            _ => 0.0,
        }
    }

    /// Zero-allocation box-clipped QMC `qNEHVI` for a batch of 3D candidates
    /// reusing a pre-allocated [`QnehviWorkspace`].
    #[inline]
    pub(crate) fn eval_qnehvi_3d_with_workspace(
        &self,
        means: &[[f64; 3]],
        stds: &[[f64; 3]],
        workspace: &mut QnehviWorkspace,
    ) -> f64 {
        match self {
            Self::Three(Some(cache)) => cache
                .qnehvi_with_workspace(means, stds, workspace)
                .unwrap_or(0.0),
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use broomstick_stats::acquisition::{ehvi_2d, ehvi_3d};

    use super::*;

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
