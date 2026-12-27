#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod ask_tell;
pub mod control;
pub mod error;
pub mod problem;
pub mod rng;
pub mod space;

#[cfg(feature = "parallel")]
pub use ask_tell::run_ask_tell_parallel;
pub use ask_tell::{
    AskTellSolver, BestSolution, Candidate, OptimizationResult, TrialEvaluation, TrialStatus,
    run_ask_tell_sync,
};
#[cfg(feature = "parallel")]
pub use control::CauldrunControl;
pub use control::{AtomicStop, EvalBudget, NoStop, StopSignal, TerminationReason};
pub use error::{Error, Result};
pub use problem::{
    Bounds, ConstrainedProblem, FnGradObjective, FnObjective, LeastSquaresResidual,
    MultiFidelityObjective, MultiObjective, Objective, SparseConstrainedProblem, SparseEntry,
};
pub use rng::CounterRng;
pub use space::{DesignSpace, VariableKind, VariableSpec};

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
        ])
        .unwrap();

        for u_val in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            let u = [u_val; 5];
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
}
