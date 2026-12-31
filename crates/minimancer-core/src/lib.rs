#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod adjoint;
pub mod ask_tell;
pub mod control;
pub mod error;
pub mod hvp;
pub mod problem;
pub mod rng;
pub mod space;

pub use adjoint::{
    AdjointEvalStats, AdjointEvalTracker, AdjointObjective, AdjointToConstrainedProblem,
    AdjointToLeastSquares, AdjointToScalarProblem, FnAdjointObjective, FnMultiOutputAdjoint,
    LeastSquaresAdjointObjective, MultiOutputAdjointProblem, WeightedAdjointObjective,
};

#[cfg(feature = "std")]
pub use ask_tell::run_ask_tell_async;
pub use ask_tell::{
    AskTellSolver, BestSolution, Candidate, OptimizationResult, TrialEvaluation, TrialStatus,
    run_ask_tell_sync,
};
#[cfg(feature = "parallel")]
pub use ask_tell::{
    race_candidates_with_context, run_ask_tell_parallel, run_ask_tell_parallel_with_context,
};
pub use control::{AtomicStop, EvalBudget, NoStop, StopSignal, TerminationReason};
#[cfg(feature = "parallel")]
pub use control::{CauldrunControl, CauldrunTaskStop};
pub use error::{Error, Result};
pub use hvp::{
    ConstrainedHvp, DiagonalPreconditioner, FdHvpMode, FdHvpObjective, FnHvpObjective,
    HessianVectorProduct, IdentityPreconditioner, Preconditioner, SparseToConstrainedHvp,
    eval_fd_hvp_into,
};
#[cfg(feature = "parallel")]
pub use problem::CauldrunBatchObjective;
pub use problem::{
    BatchObjective, Bounds, ConstrainedProblem, FnBatchObjective, FnGradObjective, FnObjective,
    LeastSquaresResidual, MultiFidelityObjective, MultiObjective, Objective, SoaBatchAdapter,
    SparseConstrainedProblem, SparseEntry, transpose_aos_to_soa,
};
pub use rng::CounterRng;
pub use space::{DesignSpace, ESeries, VariableKind, VariableSpec};

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;

    #[derive(Clone, Debug)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    struct RandomSearchCheckpoint {
        space: DesignSpace,
        rng: CounterRng,
        next_id: u64,
        evaluations: usize,
        iterations: usize,
        pending: Vec<Candidate>,
        best: Option<BestSolution>,
    }

    struct RandomSearchSolver {
        space: DesignSpace,
        rng: CounterRng,
        next_id: u64,
        evaluations: usize,
        iterations: usize,
        pending: Vec<Candidate>,
        best: Option<BestSolution>,
    }

    impl RandomSearchSolver {
        fn new(space: DesignSpace, seed: u64) -> Self {
            Self {
                space,
                rng: CounterRng::new(seed),
                next_id: 0,
                evaluations: 0,
                iterations: 0,
                pending: Vec::new(),
                best: None,
            }
        }
    }

    impl AskTellSolver for RandomSearchSolver {
        type Checkpoint = RandomSearchCheckpoint;

        fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
            if batch_size == 0 {
                return Err(Error::InvalidParameter("batch_size must be >= 1"));
            }

            let d = self.space.dim();
            let mut out = Vec::with_capacity(batch_size);

            for _ in 0..batch_size {
                let mut u = vec![0.0_f64; d];

                for slot in &mut u {
                    *slot = self.rng.next_f64();
                }

                let point = self.space.decode(&u)?;
                let id = self.next_id;
                self.next_id += 1;

                let cand = Candidate {
                    id,
                    unit_point: u,
                    point,
                    fidelity: 0,
                };

                self.pending.push(cand.clone());
                out.push(cand);
            }

            Ok(out)
        }

        fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
            for ev in evaluations {
                let pos = self
                    .pending
                    .iter()
                    .position(|c| c.id == ev.id)
                    .ok_or(Error::UnknownCandidate(ev.id))?;
                let cand = self.pending.swap_remove(pos);

                self.evaluations += 1;

                if ev.status != TrialStatus::Ok || ev.objectives.is_empty() {
                    continue;
                }

                let viol = ev.total_constraint_violation();
                let feas = ev.is_feasible();
                let val = ev.objectives[0];

                let replace = match &self.best {
                    None => true,
                    Some(cur) => {
                        if feas && !cur.feasible {
                            true
                        } else if !feas && cur.feasible {
                            false
                        } else if !feas {
                            viol < cur.constraint_violation
                        } else {
                            val < cur.scalar_value()
                        }
                    }
                };

                if replace {
                    self.best = Some(BestSolution {
                        point: cand.point,
                        unit_point: cand.unit_point,
                        objectives: ev.objectives.clone(),
                        constraint_violation: viol,
                        feasible: feas,
                        evaluations: self.evaluations,
                        iterations: self.iterations + 1,
                        total_cost: self.evaluations as f64,
                        termination: TerminationReason::BudgetExhausted,
                    });
                }
            }

            self.iterations += 1;
            Ok(())
        }

        fn best(&self) -> Option<BestSolution> {
            self.best.clone()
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
            RandomSearchCheckpoint {
                space: self.space.clone(),
                rng: self.rng,
                next_id: self.next_id,
                evaluations: self.evaluations,
                iterations: self.iterations,
                pending: self.pending.clone(),
                best: self.best.clone(),
            }
        }

        fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
            Ok(Self {
                space: cp.space,
                rng: cp.rng,
                next_id: cp.next_id,
                evaluations: cp.evaluations,
                iterations: cp.iterations,
                pending: cp.pending,
                best: cp.best,
            })
        }
    }

    #[test]
    fn design_space_round_trips_all_variable_types_deterministically() {
        let space = DesignSpace::new(vec![
            VariableSpec::continuous(-2.5, 7.5).with_name("v_lin"),
            VariableSpec::log_scale(1e-6, 1e-3).with_name("ibias"),
            VariableSpec::grid(0.5e-6, 20.0e-6, 50e-9).with_name("w_lin_grid"),
            VariableSpec::log_grid(0.5e-6, 50.0e-6, 50e-9).with_name("w_log_grid"),
            VariableSpec::integer(1, 16).with_name("nfin"),
            VariableSpec::categorical(4).with_name("topology"),
        ])
        .unwrap();

        assert_eq!(space.dim(), 6);
        assert!(space.has_discrete());

        let x_in = [1.25, 42.0e-6, 5.15e-6, 12.35e-6, 7.0, 2.0];
        let u = space.encode(&x_in).unwrap();
        let x_out = space.decode(&u).unwrap();

        assert!((x_out[0] - 1.25).abs() < 1e-12);
        assert!((x_out[1] - 42.0e-6).abs() < 1e-18);
        assert!((x_out[2] - 5.15e-6).abs() < 1e-15);
        assert!((x_out[3] - 12.35e-6).abs() < 1e-15);
        assert_eq!(x_out[4], 7.0);
        assert_eq!(x_out[5], 2.0);

        // Verify gradient chain rule for log-scaled variable: dx/du = x * ln(max/min).
        let mut grad_u = [0.0_f64; 6];
        let grad_x = [1.0; 6];
        space.chain_gradient_into(&u, &grad_x, &mut grad_u).unwrap();

        let expected_d_log = x_out[1] * (1e-3_f64 / 1e-6_f64).ln();
        assert!((grad_u[0] - 10.0).abs() < 1e-12);
        assert!((grad_u[1] - expected_d_log).abs() < 1e-14);
    }

    #[test]
    fn design_space_handles_extreme_ieee754_spans_and_ulp_tight_log_bounds_without_nan() {
        // Fuzz regression: when `min < max` differ by only a few ULPs at large magnitude,
        // `min.ln() == max.ln()` in IEEE-754 f64; and when `max - min` overflows `f64::MAX`,
        // naive linear/grid encode/decode produced `NaN`.
        let lo_ulp = f64::from_bits(0x7f06_ffff_ffff_ffef);
        let hi_ulp = f64::from_bits(0x7f06_ffff_ffff_ffff);
        assert!(lo_ulp < hi_ulp && lo_ulp.ln() == hi_ulp.ln());

        let space = DesignSpace::new(vec![
            VariableSpec::continuous(-1.0e308, 1.0e308),
            VariableSpec::log_scale(lo_ulp, hi_ulp),
            VariableSpec::log_grid(lo_ulp, hi_ulp, 1.0e-300),
            VariableSpec::grid(-1.0e308, 1.0e308, 1.0e-300),
            VariableSpec::grid(-1.0e308, 1.0e308, 1.0e308),
            VariableSpec::discrete_set(vec![-1.0e308, 0.0, 1.0e308]),
        ])
        .unwrap();

        for u_val in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            let u = [u_val; 6];
            let phys = space.decode(&u).unwrap();
            assert!(
                phys.iter().all(|v| v.is_finite()),
                "non-finite decode at u={u_val}: {phys:?}"
            );

            let re_u = space.encode(&phys).unwrap();
            assert!(
                re_u.iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "non-finite encode at u={u_val}: {re_u:?}"
            );

            let (su, snapped_phys) = space.snap_unit(&u).unwrap();
            assert!(su.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            assert!(snapped_phys.iter().all(|v| v.is_finite()));

            let (lo_b, hi_b) = space.rounding_aware_box(&su, &[1e-4; 6]).unwrap();

            for j in 0..6 {
                assert!(lo_b[j].is_finite() && hi_b[j].is_finite());
                assert!(lo_b[j] >= 0.0 && hi_b[j] <= 1.0 && lo_b[j] <= hi_b[j] + 1e-12);
            }

            for var in space.variables() {
                let stepped = var.step_discrete(u_val, 1);
                assert!(stepped.is_finite() && (0.0..=1.0).contains(&stepped));
            }
        }
    }

    #[test]
    fn ask_tell_respects_cancel_token_and_budget() {
        let space = DesignSpace::unit_cube(3).unwrap();
        let mut solver = RandomSearchSolver::new(space, 7);
        let stop = AtomicStop::new();
        let mut seen = 0usize;

        let best = run_ask_tell_sync(
            &mut solver,
            4,
            EvalBudget::max_evaluations(100),
            &stop,
            |cand| {
                seen += 1;

                if seen >= 6 {
                    stop.cancel();
                }

                let val: f64 = cand.point.iter().map(|v| (v - 0.5).powi(2)).sum();
                TrialEvaluation::scalar(cand.id, val)
            },
        )
        .unwrap()
        .expect("best solution");

        assert_eq!(seen, 6);
        assert_eq!(best.termination, TerminationReason::Cancelled);
        assert_eq!(solver.evaluations(), 6);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn ask_tell_serde_checkpoint_resumes_bit_identically() {
        let space = DesignSpace::new(vec![
            VariableSpec::continuous(-5.0, 5.0),
            VariableSpec::log_scale(1e-3, 1e2),
            VariableSpec::integer(1, 10),
        ])
        .unwrap();

        let eval_fn = |cand: &Candidate| {
            let v = cand.point[0] * cand.point[0]
                + (cand.point[1].ln()).powi(2)
                + (cand.point[2] - 4.0).powi(2);
            TrialEvaluation::scalar(cand.id, v)
        };

        let mut uninterrupted = RandomSearchSolver::new(space.clone(), 0x1234_5678);
        let full_best = run_ask_tell_sync(
            &mut uninterrupted,
            4,
            EvalBudget::max_evaluations(20),
            &NoStop,
            eval_fn,
        )
        .unwrap()
        .unwrap();

        let mut first_half = RandomSearchSolver::new(space, 0x1234_5678);
        let _ = run_ask_tell_sync(
            &mut first_half,
            4,
            EvalBudget::max_evaluations(8),
            &NoStop,
            eval_fn,
        )
        .unwrap();

        let json = serde_json::to_string(&first_half.checkpoint()).unwrap();
        let restored_cp: RandomSearchCheckpoint = serde_json::from_str(&json).unwrap();
        let mut resumed = RandomSearchSolver::from_checkpoint(restored_cp).unwrap();

        let resumed_best = run_ask_tell_sync(
            &mut resumed,
            4,
            EvalBudget::max_evaluations(20),
            &NoStop,
            eval_fn,
        )
        .unwrap()
        .unwrap();

        assert_eq!(full_best.evaluations, resumed_best.evaluations);
        assert_eq!(uninterrupted.rng, resumed.rng);

        for (&a, &b) in full_best.point.iter().zip(resumed_best.point.iter()) {
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * a.abs().max(1.0));
        }

        for (&a, &b) in full_best
            .objectives
            .iter()
            .zip(resumed_best.objectives.iter())
        {
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * a.abs().max(1.0));
        }

        // Next batch after resume must be bit-identical because CounterRng state is lossless.
        let next_full = uninterrupted.ask(4).unwrap();
        let next_resumed = resumed.ask(4).unwrap();
        assert_eq!(next_full, next_resumed);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_ask_tell_matches_sync_and_honors_cauldrun_cancel_token() {
        let space = DesignSpace::unit_cube(4).unwrap();
        let eval_fn = |cand: &Candidate| {
            let v: f64 = cand
                .point
                .iter()
                .enumerate()
                .map(|(i, &x)| (x - 0.2 * (i as f64 + 1.0)).powi(2))
                .sum();
            TrialEvaluation::scalar(cand.id, v)
        };

        let mut sync_solver = RandomSearchSolver::new(space.clone(), 999);
        let sync_best = run_ask_tell_sync(
            &mut sync_solver,
            8,
            EvalBudget::max_evaluations(32),
            &NoStop,
            eval_fn,
        )
        .unwrap()
        .unwrap();

        let sched = cauldrun_scheduler::WorkScheduler::global();
        let cancel = cauldrun_scheduler::CancelToken::new();
        let control = CauldrunControl::new(&cancel);
        let mut par_solver = RandomSearchSolver::new(space.clone(), 999);
        let par_best = run_ask_tell_parallel(
            &mut par_solver,
            sched,
            cauldrun_core::JobPriority::Batch,
            8,
            EvalBudget::max_evaluations(32),
            &control,
            eval_fn,
        )
        .unwrap()
        .unwrap();

        assert_eq!(sync_best.point, par_best.point);
        assert_eq!(sync_best.objectives, par_best.objectives);

        // Pre-cancelled CauldrunControl stops immediately with 0 evaluations.
        cancel.cancel();
        let mut cancelled_solver = RandomSearchSolver::new(space, 999);
        let cancelled_res = run_ask_tell_parallel(
            &mut cancelled_solver,
            sched,
            cauldrun_core::JobPriority::Batch,
            8,
            EvalBudget::max_evaluations(32),
            &control,
            eval_fn,
        )
        .unwrap();

        assert!(cancelled_res.is_none());
        assert_eq!(cancelled_solver.evaluations(), 0);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn execution_context_ask_tell_deadline_lane_cap_pause_and_race_early_exit() {
        use alloc::sync::Arc;
        use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::thread;
        use std::time::{Duration, Instant};

        // Arrange
        let sched = cauldrun_scheduler::WorkScheduler::isolated(4);
        let space = DesignSpace::unit_cube(3).unwrap();
        let eval_fn = |cand: &Candidate| {
            let v: f64 = cand
                .point
                .iter()
                .enumerate()
                .map(|(i, &x)| (x - 0.25 * (i as f64 + 1.0)).powi(2))
                .sum();
            TrialEvaluation::scalar(cand.id, v)
        };

        let mut sync_solver = RandomSearchSolver::new(space.clone(), 0xC33_0001);
        let sync_best = run_ask_tell_sync(
            &mut sync_solver,
            8,
            EvalBudget::max_evaluations(24),
            &NoStop,
            eval_fn,
        )
        .unwrap()
        .unwrap();

        let pause = Arc::new(cauldrun_scheduler::PauseBarrier::new());
        let observed_cap = AtomicUsize::new(0);
        let ctx = cauldrun_scheduler::ExecutionContext::interactive()
            .with_pause(Arc::clone(&pause))
            .with_lane_cap(2)
            .with_timeout(Duration::from_secs(10))
            .into_arc();

        // Act 1: Deterministic Ask/Tell parity + LaneCap propagation under ExecutionContext.
        let mut ctx_solver = RandomSearchSolver::new(space.clone(), 0xC33_0001);
        let ctx_best = run_ask_tell_parallel_with_context(
            &mut ctx_solver,
            &sched,
            &ctx,
            8,
            EvalBudget::max_evaluations(24),
            |cand, _| {
                if let Some(cap) = cauldrun_scheduler::current_lane_cap() {
                    observed_cap.store(cap, Ordering::Relaxed);
                }

                eval_fn(cand)
            },
        )
        .unwrap()
        .unwrap();

        // Assert 1
        assert_eq!(sync_best.point, ctx_best.point);
        assert_eq!(sync_best.objectives, ctx_best.objectives);
        assert_eq!(observed_cap.load(Ordering::Relaxed), 2);

        // Act 2: ExecutionContext deadline expiration halts Ask/Tell promptly!
        let short_ctx = cauldrun_scheduler::ExecutionContext::interactive()
            .with_timeout(Duration::from_millis(45))
            .into_arc();
        let mut slow_solver = RandomSearchSolver::new(space.clone(), 0xC33_0002);
        let t0 = Instant::now();
        let dl_res = run_ask_tell_parallel_with_context(
            &mut slow_solver,
            &sched,
            &short_ctx,
            4,
            EvalBudget::max_evaluations(200),
            |cand, task_ctx| {
                let wait = Instant::now();

                while wait.elapsed() < Duration::from_millis(20) {
                    if task_ctx.is_cancelled() {
                        return TrialEvaluation::failed(cand.id);
                    }

                    thread::sleep(Duration::from_millis(1));
                }

                eval_fn(cand)
            },
        )
        .unwrap();

        // Assert 2
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "deadline-bounded Ask/Tell took too long: {:?}",
            t0.elapsed()
        );
        assert!(slow_solver.evaluations() < 200);

        if let Some(best) = dl_res {
            assert_eq!(best.termination, TerminationReason::Cancelled);
        }

        // Act 3: race_candidates_with_context aborts sibling candidates in < 1 ms on target hit!
        let mut race_solver = RandomSearchSolver::new(space, 0xC33_0003);
        let candidates = race_solver.ask(4).unwrap();
        let ready = AtomicUsize::new(0);
        let sibling_saw_cancel = AtomicBool::new(false);
        let race_ctx = cauldrun_scheduler::ExecutionContext::interactive()
            .with_timeout(Duration::from_secs(5))
            .into_arc();
        let t_race = Instant::now();

        let win = race_candidates_with_context(
            &candidates,
            &sched,
            &race_ctx,
            |cand, task_ctx| {
                ready.fetch_add(1, Ordering::AcqRel);
                let sync_start = Instant::now();

                while ready.load(Ordering::Acquire) < 4
                    && sync_start.elapsed() < Duration::from_millis(100)
                    && !task_ctx.is_cancelled()
                {
                    core::hint::spin_loop();
                }

                if cand.id == candidates[2].id {
                    return TrialEvaluation::scalar(cand.id, 0.01);
                }

                let spin_start = Instant::now();

                while spin_start.elapsed() < Duration::from_secs(2) {
                    if task_ctx.is_cancelled() {
                        sibling_saw_cancel.store(true, Ordering::Release);
                        return TrialEvaluation::failed(cand.id);
                    }

                    core::hint::spin_loop();
                }

                TrialEvaluation::scalar(cand.id, 10.0)
            },
            |ev| ev.is_feasible() && ev.objectives[0] <= 0.05,
        );

        // Assert 3
        let (win_idx, win_eval) = win.expect("candidate 2 must win the speculative race");
        assert_eq!(win_idx, 2);
        assert_eq!(win_eval.id, candidates[2].id);
        assert!(sibling_saw_cancel.load(Ordering::Acquire));
        assert!(
            t_race.elapsed() < Duration::from_millis(500),
            "speculative race took too long: {:?}",
            t_race.elapsed()
        );

        // Act 4: CauldrunBatchObjective::with_context honors expired ExecutionContext.
        let obj = FnObjective::new(2, |x| Ok(x[0] * x[0] + x[1] * x[1]));
        let expired_ctx = cauldrun_scheduler::ExecutionContext::interactive()
            .with_timeout(Duration::ZERO)
            .into_arc();
        let batch_obj = CauldrunBatchObjective::with_context(&obj, &sched, expired_ctx);
        let coords_soa = [1.0, 2.0, 3.0, 4.0];
        let mut vals = [0.0_f64; 2];

        // Assert 4
        assert!(matches!(
            batch_obj.eval_batch_soa(&coords_soa, 2, &mut vals),
            Err(Error::Cancelled)
        ));
    }

    #[test]
    fn e_series_discrete_set_and_rounding_aware_eda_geometry() {
        assert_eq!(ESeries::E6.mantissas().len(), 6);
        assert_eq!(ESeries::E12.mantissas().len(), 12);
        assert_eq!(ESeries::E24.mantissas().len(), 24);
        assert_eq!(ESeries::E48.mantissas().len(), 48);
        assert_eq!(ESeries::E96.mantissas().len(), 96);

        for series in [
            ESeries::E6,
            ESeries::E12,
            ESeries::E24,
            ESeries::E48,
            ESeries::E96,
        ] {
            let m = series.mantissas();

            for w in m.windows(2) {
                assert!(
                    w[1] > w[0],
                    "E-series mantissas must be strictly increasing"
                );
            }
        }

        let r_e96 = VariableSpec::e_series(ESeries::E96, 1.0e3, 100.0e3)
            .unwrap()
            .with_name("r_load");

        // 2 decades of E96 + endpoint 100k = 193 standard values.
        assert_eq!(r_e96.discrete_count(), Some(193));
        assert!((r_e96.snap(4_995.0) - 4_990.0).abs() < 1e-6);
        assert!((r_e96.snap(10_150.0) - 10_200.0).abs() < 1e-6);

        let u_10k = r_e96.encode(10_000.0);
        let u_next = r_e96.step_discrete(u_10k, 1);
        let u_prev = r_e96.step_discrete(u_10k, -1);
        assert!((r_e96.decode(u_10k) - 10_000.0).abs() < 1e-6);
        assert!((r_e96.decode(u_next) - 10_200.0).abs() < 1e-6);
        assert!((r_e96.decode(u_prev) - 9_760.0).abs() < 1e-6);

        // Mixed analog/FinFET EDA DesignSpace.
        let space = DesignSpace::new(vec![
            VariableSpec::log_scale(1e-6, 1e-3).with_name("i_bias"),
            VariableSpec::grid(0.5e-6, 10.0e-6, 50e-9).with_name("w_in"),
            VariableSpec::fingers(1, 16).with_name("nf"),
            VariableSpec::multiplicity(1, 8).with_name("m"),
            VariableSpec::finfet_nfin(2, 24).with_name("nfin"),
            VariableSpec::unit_cap_count(1, 32).with_name("c_units"),
            r_e96,
        ])
        .unwrap();

        assert!(space.has_discrete());

        // Even at tiny trust-region half-widths (1e-4) AND at lower boundary (nf = 1),
        // rounding_aware_box must guarantee every discrete axis reaches >= 1 adjacent slot!
        let center_phys = [20e-6, 0.5e-6, 1.0, 4.0, 24.0, 10.0, 10_000.0];
        let center_u = space.encode(&center_phys).unwrap();
        let tiny_hw = [1e-4_f64; 7];
        let (lo, hi) = space.rounding_aware_box(&center_u, &tiny_hw).unwrap();

        // Continuous log_scale axis stays tight.
        assert!(hi[0] - lo[0] < 1e-2);

        // Boundary discrete axes (w_in at min, nf = 1 at min, nfin = 24 at max) can all step!
        assert!(space.variables()[1].decode(hi[1]) > 0.5e-6 + 1e-9);
        assert_eq!(space.variables()[2].decode(hi[2]), 2.0);
        assert_eq!(space.variables()[3].decode(lo[3]), 3.0);
        assert_eq!(space.variables()[3].decode(hi[3]), 5.0);
        assert_eq!(space.variables()[4].decode(lo[4]), 23.0);
        assert_eq!(space.variables()[5].decode(lo[5]), 9.0);
        assert_eq!(space.variables()[5].decode(hi[5]), 11.0);
        assert!((space.variables()[6].decode(lo[6]) - 9_760.0).abs() < 1e-6);
        assert!((space.variables()[6].decode(hi[6]) - 10_200.0).abs() < 1e-6);

        // Zero-alloc snap_unit_into produces canonical unit coordinates and exact physical decode.
        let mut snapped_u = [0.0_f64; 7];
        let mut phys_out = [0.0_f64; 7];
        space
            .snap_unit_into(&center_u, &mut snapped_u, &mut phys_out)
            .unwrap();
        assert_eq!(phys_out[2], 1.0);
        assert_eq!(phys_out[4], 24.0);
        assert!((phys_out[6] - 10_000.0).abs() < 1e-6);
    }

    #[test]
    fn adjoint_traits_adapters_and_eval_stats_work_end_to_end() {
        // Arrange
        let obj = FnAdjointObjective::new(
            3,
            |x| Ok(x[0] * x[0] + 2.0 * x[1] * x[1] + 3.0 * x[2] * x[2]),
            |x, g| {
                g[0] = 2.0 * x[0];
                g[1] = 4.0 * x[1];
                g[2] = 6.0 * x[2];
                Ok(x[0] * x[0] + 2.0 * x[1] * x[1] + 3.0 * x[2] * x[2])
            },
        )
        .with_bounds(Bounds::new(vec![-2.0; 3], vec![2.0; 3]).unwrap());

        let scalar = AdjointToScalarProblem::new(&obj);
        let x = [1.0, -0.5, 0.25];
        let mut grad = [0.0_f64; 3];

        // Act
        let v0 = scalar.eval(&x).unwrap();
        let v1 = scalar.eval_with_grad(&x, &mut grad).unwrap();

        // Assert
        assert!(scalar.has_gradient());
        assert!((v0 - v1).abs() < 1e-14);
        assert!((grad[0] - 2.0).abs() < 1e-14);
        assert!((grad[1] + 2.0).abs() < 1e-14);
        assert!((grad[2] - 1.5).abs() < 1e-14);
        assert_eq!(scalar.stats(), AdjointEvalStats::new(2, 1));
        assert_eq!(scalar.stats().total_solves(), 3);
        assert!((scalar.stats().forward_speedup_vs(20) - 10.0).abs() < 1e-12);

        // Multi-output adjoint problem (M = 3: 1 obj + 1 eq + 1 ineq, P = 2).
        let multi = FnMultiOutputAdjoint::new(
            2,
            3,
            |x, out| {
                out[0] = x[0] * x[0] + x[1] * x[1];
                out[1] = x[0] + x[1] - 1.0;
                out[2] = 0.2 - x[0];
                Ok(())
            },
            |x, w, g| {
                g[0] = w[0] * (2.0 * x[0]) + w[1] - w[2];
                g[1] = w[0] * (2.0 * x[1]) + w[1];
                Ok(())
            },
        );

        let ls = AdjointToLeastSquares::new(&multi);
        let mut r = [0.0_f64; 3];
        let mut j = [0.0_f64; 6];
        ls.eval_residuals(&[0.5, 0.5], &mut r).unwrap();
        ls.eval_jacobian(&[0.5, 0.5], &mut j).unwrap();

        assert!(ls.has_jacobian());
        assert!((r[0] - 0.5).abs() < 1e-14);
        assert!(r[1].abs() < 1e-14);
        assert!((r[2] + 0.3).abs() < 1e-14);
        assert!((j[0] - 1.0).abs() < 1e-14 && (j[1] - 1.0).abs() < 1e-14);
        assert!((j[2] - 1.0).abs() < 1e-14 && (j[3] - 1.0).abs() < 1e-14);
        assert!((j[4] + 1.0).abs() < 1e-14 && j[5].abs() < 1e-14);
        assert_eq!(ls.stats(), AdjointEvalStats::new(1, 3));

        // Constrained adapter fused + error validation.
        assert!(AdjointToConstrainedProblem::new(&multi, 2, 1).is_err());

        let nlp = AdjointToConstrainedProblem::new(&multi, 1, 1).unwrap();
        let mut g_obj = [0.0_f64; 2];
        let mut h = [0.0_f64; 1];
        let mut g = [0.0_f64; 1];
        let mut jh = [0.0_f64; 2];
        let mut jg = [0.0_f64; 2];

        let f_fused = nlp
            .eval_all_values_and_obj_grad(&[0.5, 0.5], &mut g_obj, &mut h, &mut g)
            .unwrap();
        nlp.eval_constraint_jacobians(&[0.5, 0.5], &mut jh, &mut jg)
            .unwrap();

        assert!((f_fused - 0.5).abs() < 1e-14);
        assert!(h[0].abs() < 1e-14);
        assert!((g[0] + 0.3).abs() < 1e-14);
        assert!((g_obj[0] - 1.0).abs() < 1e-14 && (g_obj[1] - 1.0).abs() < 1e-14);
        assert!((jh[0] - 1.0).abs() < 1e-14 && (jh[1] - 1.0).abs() < 1e-14);
        assert!((jg[0] + 1.0).abs() < 1e-14 && jg[1].abs() < 1e-14);
        assert_eq!(nlp.stats(), AdjointEvalStats::new(1, 3));

        // Verify heap fallback path when M > 64 (M = 70, P = 2).
        let large_m = FnMultiOutputAdjoint::new(
            2,
            70,
            |x, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = ((i + 1) as f64) * x[0] - 0.5 * x[1];
                }
                Ok(())
            },
            |_x, w, g| {
                let mut g0 = 0.0_f64;
                let mut g1 = 0.0_f64;

                for (i, &wi) in w.iter().enumerate() {
                    g0 += wi * ((i + 1) as f64);
                    g1 -= 0.5 * wi;
                }

                g[0] = g0;
                g[1] = g1;
                Ok(())
            },
        );
        let mut large_jac = vec![0.0_f64; 140];
        large_m.jacobian_rows(&[1.0, 2.0], &mut large_jac).unwrap();
        assert!((large_jac[138] - 70.0).abs() < 1e-12);
        assert!((large_jac[139] + 0.5).abs() < 1e-12);
    }
}
