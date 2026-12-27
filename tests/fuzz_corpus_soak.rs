//! Deterministic high-iteration adversarial corpus soak test exercising the exact
//! harnesses of all 4 `fuzz/fuzz_targets/*.rs` targets (`design_space`,
//! `checkpoint_deser`, `certified_global`, and `constrained_solvers`) across
//! thousands of arbitrary & pathological byte streams (`NaN`, `±inf`, subnormals,
//! malformed JSON, degenerate bounds, and ill-conditioned QPs) — verifying zero
//! panics and strict soundness invariants.

use minimancer::{
    Bounds, CertifiedGlobalMinimizer, CertifiedGlobalOptions, ConstrainedProblem, CounterRng,
    DesignSpace, ESeries, EvalBudget, InteriorPointOptions, InteriorPointSolver, Interval,
    MultiTaylorModel, NoStop, Result, SqpOptions, SqpSolver, VariableSpec,
};

fn fill_random_bytes(rng: &mut CounterRng, buf: &mut [u8]) {
    let mut i = 0_usize;

    while i < buf.len() {
        let w = rng.next_u64().to_le_bytes();
        let take = (buf.len() - i).min(8);
        buf[i..i + take].copy_from_slice(&w[..take]);
        i += take;
    }
}

fn read_f64(data: &[u8], off: &mut usize) -> f64 {
    if *off + 8 > data.len() {
        return 0.0;
    }

    let mut arr = [0u8; 8];
    arr.copy_from_slice(&data[*off..*off + 8]);
    *off += 8;
    f64::from_le_bytes(arr)
}

fn read_clamped_f64(data: &[u8], off: &mut usize, lim: f64) -> f64 {
    let v = read_f64(data, off);

    if v.is_finite() {
        v.clamp(-lim, lim)
    } else {
        0.0
    }
}

#[test]
fn fuzz_corpus_design_space_never_panics_over_4000_adversarial_inputs() {
    let mut rng = CounterRng::new(0xD5_0001);
    let mut data = [0_u8; 256];

    for iter in 0..4_000_usize {
        fill_random_bytes(&mut rng, &mut data);

        // Inject special IEEE-754 bit patterns on every 8th iteration.
        if iter % 8 == 0 {
            let specials = [
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                0.0,
                -0.0,
                f64::MIN_POSITIVE,
                1.0e-308,
                1.0e308,
            ];
            let s = specials[(iter / 8) % specials.len()].to_le_bytes();
            data[2..10].copy_from_slice(&s);
        }

        let n_vars = ((data[0] as usize) % 8).max(1);
        let mut off = 1_usize;
        let mut specs = Vec::with_capacity(n_vars);

        for i in 0..n_vars {
            let kind = data.get(off).copied().unwrap_or(0) % 8;
            off += 1;

            let lo = read_f64(&data, &mut off);
            let hi = read_f64(&data, &mut off);
            let name = format!("v{i}");

            let spec = match kind {
                0 => VariableSpec::continuous(lo, hi).with_name(name),
                1 => {
                    VariableSpec::log_scale(lo.abs().max(1e-6), hi.abs().max(1e-6)).with_name(name)
                }
                2 => VariableSpec::grid(lo, hi, read_f64(&data, &mut off).abs()).with_name(name),
                3 => VariableSpec::integer((lo as i64).clamp(-50, 50), (hi as i64).clamp(-50, 50))
                    .with_name(name),
                4 => VariableSpec::log_grid(
                    lo.abs().max(1e-6),
                    hi.abs().max(1e-6),
                    read_f64(&data, &mut off).abs(),
                )
                .with_name(name),
                5 => VariableSpec::categorical(
                    ((data.get(off).copied().unwrap_or(2) as usize) % 6).max(1),
                )
                .with_name(name),
                6 => {
                    let series = match data.get(off).copied().unwrap_or(0) % 5 {
                        0 => ESeries::E6,
                        1 => ESeries::E12,
                        2 => ESeries::E24,
                        3 => ESeries::E48,
                        _ => ESeries::E96,
                    };
                    let a = lo.abs().clamp(1.0, 1.0e5);
                    let b = (a * (1.0 + hi.abs().clamp(0.1, 100.0))).min(1.0e7);

                    match VariableSpec::e_series(series, a, b) {
                        Ok(v) => v.with_name(name),
                        Err(_) => VariableSpec::continuous(0.0, 1.0).with_name(name),
                    }
                }
                _ => {
                    let mut vals = vec![lo, hi, read_f64(&data, &mut off)];
                    vals.retain(|v| v.is_finite());
                    vals.sort_by(f64::total_cmp);
                    vals.dedup();
                    VariableSpec::discrete_set(vals).with_name(name)
                }
            };

            specs.push(spec);
        }

        let Ok(space) = DesignSpace::new(specs) else {
            continue;
        };

        let mut unit = Vec::with_capacity(space.dim());
        let mut hw = Vec::with_capacity(space.dim());

        for _ in 0..space.dim() {
            unit.push(read_f64(&data, &mut off));
            hw.push(read_f64(&data, &mut off).abs());
        }

        if let Ok((su, phys)) = space.snap_unit(&unit) {
            assert_eq!(su.len(), space.dim());
            assert_eq!(phys.len(), space.dim());
            assert!(su.iter().all(|v| v.is_finite()));
            assert!(phys.iter().all(|v| v.is_finite()));

            if let Ok(re_unit) = space.encode(&phys) {
                assert!(re_unit.iter().all(|v| v.is_finite()));
            }

            if let Ok((lo_b, hi_b)) = space.rounding_aware_box(&su, &hw) {
                for j in 0..space.dim() {
                    assert!(lo_b[j] >= 0.0 && hi_b[j] <= 1.0 && lo_b[j] <= hi_b[j] + 1e-12);
                }
            }
        }
    }
}

#[test]
fn fuzz_corpus_certified_global_preserves_soundness_over_500_random_boxes() {
    let mut rng = CounterRng::new(0xCE_0002);
    let mut data = [0_u8; 64];

    for _ in 0..500_usize {
        fill_random_bytes(&mut rng, &mut data);
        let mut off = 0_usize;

        let a0 = read_clamped_f64(&data, &mut off, 10.0);
        let b0 = read_clamped_f64(&data, &mut off, 10.0);
        let a1 = read_clamped_f64(&data, &mut off, 10.0);
        let b1 = read_clamped_f64(&data, &mut off, 10.0);
        let c0 = read_clamped_f64(&data, &mut off, 10.0);
        let c1 = read_clamped_f64(&data, &mut off, 10.0);

        let (lo0, hi0) = if a0 <= b0 { (a0, b0) } else { (b0, a0) };
        let (lo1, hi1) = if a1 <= b1 { (a1, b1) } else { (b1, a1) };

        let Ok(iv0) = Interval::from_bounds(lo0, hi0) else {
            continue;
        };
        let Ok(iv1) = Interval::from_bounds(lo1, hi1) else {
            continue;
        };

        let solver = CertifiedGlobalMinimizer::new(
            CertifiedGlobalOptions::default()
                .with_tolerances(1e-3, 1e-3)
                .with_max_boxes(64),
        );

        if let Ok(opt) = solver.minimize(
            [iv0, iv1],
            EvalBudget::default(),
            &NoStop,
            |x: &[MultiTaylorModel<f64, 2, 2>; 2]| {
                let t0 = &x[0] - &MultiTaylorModel::constant(c0)?;
                let t1 = &x[1] - &MultiTaylorModel::constant(c1)?;
                Ok(&t0.square() + &t1.square())
            },
        ) {
            let w = opt.witness_point;
            let f_w = (w[0] - c0).powi(2) + (w[1] - c1).powi(2);

            if f_w.is_finite() {
                assert!(opt.lower_bound() <= f_w + 1e-9);
                assert!(opt.lower_bound() <= opt.upper_bound() + 1e-12);
            }
        }
    }
}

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

#[test]
fn fuzz_corpus_sqp_and_ipopt_never_panic_over_400_random_qps() {
    let mut rng = CounterRng::new(0x50_0003);
    let mut data = [0_u8; 64];

    for _ in 0..400_usize {
        fill_random_bytes(&mut rng, &mut data);
        let mut off = 0_usize;

        let q0 = read_clamped_f64(&data, &mut off, 20.0).abs().max(0.05);
        let q1 = read_clamped_f64(&data, &mut off, 20.0).abs().max(0.05);
        let t0 = read_clamped_f64(&data, &mut off, 20.0);
        let t1 = read_clamped_f64(&data, &mut off, 20.0);
        let c_rhs = read_clamped_f64(&data, &mut off, 20.0);
        let x0_0 = read_clamped_f64(&data, &mut off, 20.0);
        let x0_1 = read_clamped_f64(&data, &mut off, 20.0);

        let bounds = Bounds::new(vec![-10.0, -10.0], vec![10.0, 10.0]).unwrap();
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
            max_iterations: 20,
            ..SqpOptions::default()
        });
        let _ = sqp.solve(&prob, &x0, &NoStop);

        let ipopt = InteriorPointSolver::new(InteriorPointOptions {
            max_iterations: 20,
            ..InteriorPointOptions::default()
        });
        let _ = ipopt.solve(&prob, &x0, &NoStop);
    }
}

#[cfg(feature = "serde")]
#[test]
fn fuzz_corpus_checkpoint_deser_rejects_malformed_json_without_panics() {
    use minimancer::{
        ActiveHighSigmaEstimator, AskTellSolver, BayesianOptimizer, BoCheckpoint, CmaEs,
        CmaEsCheckpoint, DeCheckpoint, DifferentialEvolution, HighSigmaCheckpoint, MfBoCheckpoint,
        MoboCheckpoint, MultiFidelityBayesianOptimizer, MultiObjectiveBayesianOptimizer, Nsga2,
        Nsga2Checkpoint, NystromGp,
    };

    let adversarial_payloads: &[&[u8]] = &[
        b"",
        b"{}",
        b"null",
        b"[]",
        b"{\"variables\":[]}",
        b"{\"variables\":[{\"kind\":{\"DiscreteSet\":{\"values\":[1.0,1.0]}}}]}",
        b"{\"variables\":[{\"kind\":{\"LogScale\":{\"min\":-1.0,\"max\":2.0}}}]}",
        b"{\"variables\":[{\"kind\":{\"Grid\":{\"min\":0.0,\"max\":1.0,\"step\":0.0,\"log_scale\":false}}}]}",
        b"{\"n\":1000000000,\"dim\":0}",
    ];

    let mut rng = CounterRng::new(0xC0_0004);
    let mut rand_buf = [0_u8; 128];

    for payload in adversarial_payloads {
        if let Ok(space) = serde_json::from_slice::<DesignSpace>(payload) {
            let _ = space.lower_bounds();
        }

        if let Ok(gp) = serde_json::from_slice::<NystromGp>(payload) {
            let q = vec![0.5_f64; gp.dim().min(32)];
            let _ = gp.predict(&q);
        }

        if let Ok(cp) = serde_json::from_slice::<BoCheckpoint>(payload) {
            let _ = BayesianOptimizer::from_checkpoint(cp);
        }

        if let Ok(cp) = serde_json::from_slice::<MfBoCheckpoint>(payload) {
            let _ = MultiFidelityBayesianOptimizer::from_checkpoint(cp);
        }

        if let Ok(cp) = serde_json::from_slice::<MoboCheckpoint>(payload) {
            let _ = MultiObjectiveBayesianOptimizer::from_checkpoint(cp);
        }

        if let Ok(cp) = serde_json::from_slice::<HighSigmaCheckpoint>(payload) {
            let _ = ActiveHighSigmaEstimator::from_checkpoint(cp);
        }

        if let Ok(cp) = serde_json::from_slice::<DeCheckpoint>(payload) {
            let _ = DifferentialEvolution::from_checkpoint(cp);
        }

        if let Ok(cp) = serde_json::from_slice::<CmaEsCheckpoint>(payload) {
            let _ = CmaEs::from_checkpoint(cp);
        }

        if let Ok(cp) = serde_json::from_slice::<Nsga2Checkpoint>(payload) {
            let _ = Nsga2::from_checkpoint(cp);
        }
    }

    for _ in 0..1_000_usize {
        fill_random_bytes(&mut rng, &mut rand_buf);
        let _ = serde_json::from_slice::<DesignSpace>(&rand_buf);
        let _ = serde_json::from_slice::<BoCheckpoint>(&rand_buf);
        let _ = serde_json::from_slice::<MoboCheckpoint>(&rand_buf);
        let _ = serde_json::from_slice::<NystromGp>(&rand_buf);
    }
}
