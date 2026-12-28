use super::*;

#[test]
fn analytical_gp_and_gek_nll_gradients_match_central_fd() {
    let dim = 3_usize;
    let n = 5_usize;
    let pts: [[f64; 3]; 5] = [
        [0.10, 0.25, 0.70],
        [0.40, 0.80, 0.20],
        [0.75, 0.15, 0.55],
        [0.90, 0.60, 0.85],
        [0.25, 0.50, 0.10],
    ];
    let mut flat = Vec::with_capacity(n * dim);
    let mut vals = Vec::with_capacity(n);
    let mut obs = Vec::with_capacity(n * (dim + 1));

    for p in &pts {
        flat.extend_from_slice(p);
        let y = p[0] * p[0] + 0.5 * (2.0 * p[1]).sin() - 0.3 * p[2];
        vals.push(y);
        obs.push(y);
        obs.push(2.0 * p[0]);
        obs.push((2.0 * p[1]).cos());
        obs.push(-0.3);
    }

    let kernels = [
        GpKernel::SquaredExponential {
            length_scale: 0.7,
            variance: 1.4,
        },
        GpKernel::Matern32 {
            length_scale: 0.65,
            variance: 1.2,
        },
        GpKernel::Matern52 {
            length_scale: 0.8,
            variance: 1.5,
        },
        GpKernel::ArdSquaredExponential {
            length_scales: vec![0.5, 0.9, 1.3],
            variance: 1.4,
        },
        GpKernel::ArdMatern32 {
            length_scales: vec![0.6, 0.8, 1.2],
            variance: 1.1,
        },
        GpKernel::ArdMatern52 {
            length_scales: vec![0.45, 0.85, 1.4],
            variance: 1.6,
        },
    ];

    let h = 1e-6_f64;

    for k in &kernels {
        // 1. GP NLL gradient check
        let spec_gp = HyperSpec::from_kernel(k, dim, true, false);
        let theta_gp = spec_gp.pack_theta(k, 1e-3, 0.0);
        let mut inv_l2 = vec![0.0; dim];
        let mut gram = vec![0.0; n * n];
        let mut chol = IncrementalCholesky::with_capacity(n);
        let mut tmp = vec![0.0; n];
        let mut alpha = vec![0.0; n];
        let mut l_inv = vec![0.0; n * n];
        let mut w_mat = vec![0.0; n * n];
        let mut grad = vec![0.0; theta_gp.len()];

        let gp_view = GpMleView {
            n,
            dim,
            flat: &flat,
            centered_y: &vals,
            spec: spec_gp,
            fixed_noise: 1e-3,
        };

        let _ = eval_gp_nll_only(
            gp_view,
            &theta_gp,
            GpNllWork {
                inv_l2: &mut inv_l2,
                gram: &mut gram,
                chol: &mut chol,
                tmp: &mut tmp,
                alpha: &mut alpha,
            },
        )
        .unwrap();
        compute_gp_nll_grad(
            gp_view,
            &theta_gp,
            GpFactoredView {
                inv_l2: &inv_l2,
                gram: &gram,
                chol: &chol,
                alpha: &alpha,
            },
            &mut l_inv,
            &mut w_mat,
            &mut grad,
        );

        for p in 0..theta_gp.len() {
            let mut tp = theta_gp.clone();
            let mut tm = theta_gp.clone();
            tp[p] += h;
            tm[p] -= h;
            let fp = eval_gp_nll_only(
                gp_view,
                &tp,
                GpNllWork {
                    inv_l2: &mut inv_l2,
                    gram: &mut gram,
                    chol: &mut chol,
                    tmp: &mut tmp,
                    alpha: &mut alpha,
                },
            )
            .unwrap();
            let fm = eval_gp_nll_only(
                gp_view,
                &tm,
                GpNllWork {
                    inv_l2: &mut inv_l2,
                    gram: &mut gram,
                    chol: &mut chol,
                    tmp: &mut tmp,
                    alpha: &mut alpha,
                },
            )
            .unwrap();
            let fd = (fp - fm) / (2.0 * h);
            let err = (grad[p] - fd).abs();

            assert!(
                err < 1e-5 * (1.0 + fd.abs()),
                "GP grad mismatch for {k:?} param {p}: analytic={} fd={} err={err}",
                grad[p],
                fd
            );
        }

        // 2. GEK NLL gradient check
        let m = n * (dim + 1);
        let spec_gek = HyperSpec::from_kernel(k, dim, true, true);
        let theta_gek = spec_gek.pack_theta(k, 1e-3, 5e-3);
        let mut g_buf = vec![0.0; dim];
        let mut block = vec![0.0; (dim + 1) * (dim + 1)];
        let mut gram_g = vec![0.0; m * m];
        let mut chol_g = IncrementalCholesky::with_capacity(m);
        let mut tmp_g = vec![0.0; m];
        let mut alpha_g = vec![0.0; m];
        let mut l_inv_g = vec![0.0; m * m];
        let mut w_mat_g = vec![0.0; m * m];
        let mut grad_g = vec![0.0; theta_gek.len()];

        let gek_view = GekMleView {
            n,
            dim,
            flat: &flat,
            observations: &obs,
            spec: spec_gek,
            fixed_vn: 1e-3,
            fixed_gn: 5e-3,
        };

        let _ = eval_gek_nll_only(
            gek_view,
            &theta_gek,
            GekNllWork {
                inv_l2: &mut inv_l2,
                g_buf: &mut g_buf,
                block: &mut block,
                gram: &mut gram_g,
                chol: &mut chol_g,
                tmp: &mut tmp_g,
                alpha: &mut alpha_g,
            },
        )
        .unwrap();
        compute_gek_nll_grad(
            gek_view,
            &theta_gek,
            GpFactoredView {
                inv_l2: &inv_l2,
                gram: &gram_g,
                chol: &chol_g,
                alpha: &alpha_g,
            },
            GekGradWork {
                g_buf: &mut g_buf,
                l_inv: &mut l_inv_g,
                w_mat: &mut w_mat_g,
                grad_out: &mut grad_g,
            },
        );

        for p in 0..theta_gek.len() {
            let mut tp = theta_gek.clone();
            let mut tm = theta_gek.clone();
            tp[p] += h;
            tm[p] -= h;
            let fp = eval_gek_nll_only(
                gek_view,
                &tp,
                GekNllWork {
                    inv_l2: &mut inv_l2,
                    g_buf: &mut g_buf,
                    block: &mut block,
                    gram: &mut gram_g,
                    chol: &mut chol_g,
                    tmp: &mut tmp_g,
                    alpha: &mut alpha_g,
                },
            )
            .unwrap();
            let fm = eval_gek_nll_only(
                gek_view,
                &tm,
                GekNllWork {
                    inv_l2: &mut inv_l2,
                    g_buf: &mut g_buf,
                    block: &mut block,
                    gram: &mut gram_g,
                    chol: &mut chol_g,
                    tmp: &mut tmp_g,
                    alpha: &mut alpha_g,
                },
            )
            .unwrap();
            let fd = (fp - fm) / (2.0 * h);
            let err = (grad_g[p] - fd).abs();

            assert!(
                err < 1e-5 * (1.0 + fd.abs()),
                "GEK grad mismatch for {k:?} param {p}: analytic={} fd={} err={err}",
                grad_g[p],
                fd
            );
        }
    }
}

#[test]
fn gek_fit_mle_matches_fresh_fit_with_same_kernel_to_machine_precision() {
    let pts: [[f64; 3]; 4] = [
        [0.1, 0.2, 0.3],
        [0.6, 0.7, 0.8],
        [0.3, 0.8, 0.2],
        [0.8, 0.1, 0.6],
    ];
    let pt_refs: Vec<&[f64]> = pts.iter().map(<[f64; 3]>::as_slice).collect();
    let vals: Vec<f64> = pts
        .iter()
        .map(|p| p.iter().map(|&x| (x - 0.5).powi(2)).sum())
        .collect();
    let grads: Vec<Vec<f64>> = pts
        .iter()
        .map(|p| p.iter().map(|&x| 2.0 * (x - 0.5)).collect())
        .collect();
    let grad_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();

    let init_k = GpKernel::ArdMatern52 {
        length_scales: vec![0.4; 3],
        variance: 0.1,
    };
    let opts = GpFitOptions::default()
        .with_max_iters(40)
        .with_length_scale_bounds(0.02, 5.0);

    let g1 =
        IncrementalGek::fit_mle(&pt_refs, &vals, &grad_refs, init_k, 1e-6, 1e-5, opts, 36).unwrap();
    let g2 = IncrementalGek::fit(
        &pt_refs,
        &vals,
        &grad_refs,
        g1.kernel().clone(),
        g1.value_noise(),
        g1.grad_noise(),
        36,
    )
    .unwrap();

    let p1 = g1.predict_with_gradient(&[0.5, 0.5, 0.5]).unwrap();
    let p2 = g2.predict_with_gradient(&[0.5, 0.5, 0.5]).unwrap();

    assert!(
        (p1.mean - p2.mean).abs() < 1e-14 && (p1.variance - p2.variance).abs() < 1e-14,
        "mismatch: p1={p1:?}, p2={p2:?}, vn1={} vn2={}",
        g1.value_noise(),
        g2.value_noise()
    );
}
