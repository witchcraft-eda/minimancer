//! MN07 Distributed Async Ask/Tell Worker-Pool Integration Suite (`feature = "cluster"`):
//! - Multi-worker TCP `ClusterWorker` fleet running async `BayesianOptimizer` (`GEK`),
//! - Simulated mid-run worker drop proving `0` lost evaluations via automatic retry,
//! - Crash-safe `serde` checkpoint resume + SHA-256 `LocalCas` memoization hits,
//! - Cooperative `CancelToken` remote cancellation.

#![cfg(all(feature = "cluster", feature = "bayes"))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use cauldrun_cluster::{
    BlobStore, ClusterClient, ClusterWorker, JobLimits, LocalCas, WorkerCapabilities,
};
use minimancer::{
    AskTellSolver, AtomicStop, BayesianOptimizer, BoOptions, Candidate, CasMemoCache,
    ClusterBackend, DesignSpace, DistributedAskTellDriver, DistributedOptions, EvalBudget, NoStop,
    TerminationReason, TrialEvaluation, make_candidate_worker_handler,
};

fn sphere_3d_eval(cand: &Candidate) -> TrialEvaluation {
    let v: f64 = cand
        .point
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let t = 0.25 + 0.2 * (i as f64);
            (x - t).powi(2)
        })
        .sum();
    let g: Vec<f64> = cand
        .point
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let t = 0.25 + 0.2 * (i as f64);
            2.0 * (x - t)
        })
        .collect();

    TrialEvaluation::with_gradient(cand.id, v, g)
}

#[test]
fn distributed_async_bo_survives_simulated_worker_drop_with_zero_lost_evals_and_cas_resume() {
    let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);

    // Spawn 3 local TCP cluster workers; worker 0 simulates a slow/flaky worker that will drop mid-run!
    let w0_calls = Arc::new(AtomicUsize::new(0));
    let w0_calls_h = Arc::clone(&w0_calls);

    let worker0 = ClusterWorker::bind(
        loopback,
        WorkerCapabilities::detect_local("worker-flaky-0"),
        Arc::new(BlobStore::in_memory()),
        make_candidate_worker_handler(move |cand, _| {
            let c = w0_calls_h.fetch_add(1, Ordering::AcqRel);
            // Briefly delay so worker 0 is actively busy when dropped.
            thread::sleep(Duration::from_millis(if c >= 1 { 40 } else { 5 }));
            sphere_3d_eval(cand)
        }),
    )
    .expect("bind worker0");

    let worker1 = ClusterWorker::bind(
        loopback,
        WorkerCapabilities::detect_local("worker-steady-1"),
        Arc::new(BlobStore::in_memory()),
        make_candidate_worker_handler(|cand, _| {
            thread::sleep(Duration::from_millis(3));
            sphere_3d_eval(cand)
        }),
    )
    .expect("bind worker1");

    let worker2 = ClusterWorker::bind(
        loopback,
        WorkerCapabilities::detect_local("worker-steady-2"),
        Arc::new(BlobStore::in_memory()),
        make_candidate_worker_handler(|cand, _| {
            thread::sleep(Duration::from_millis(3));
            sphere_3d_eval(cand)
        }),
    )
    .expect("bind worker2");

    let addrs = [
        worker0.local_addr(),
        worker1.local_addr(),
        worker2.local_addr(),
    ];
    let client = ClusterClient::connect(&addrs).expect("connect cluster client");
    assert_eq!(client.live_worker_count(), 3);

    // Persistent LocalCas inside a unique temp dir (cleaned up at end of test).
    let cas_dir = std::env::temp_dir().join(format!(
        "minimancer_mn07_cas_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let cas = LocalCas::with_disk_dir_and_quota(cas_dir.clone(), 32 * 1024 * 1024);
    let memo = CasMemoCache::new();

    let space = DesignSpace::unit_cube(3).unwrap();
    let mut bo = BayesianOptimizer::new(
        space,
        BoOptions {
            num_initial_points: 5,
            use_gradients: true,
            seed: 42,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let mut driver = DistributedAskTellDriver::new(DistributedOptions {
        max_in_flight: 3,
        min_tell_batch: 1,
        limits: JobLimits {
            max_memory_bytes: 0,
            chunk_timeout: Duration::from_secs(5),
            max_retries: 4,
        },
        checkpoint_interval: 2,
        problem_tag: String::from("mn07-sphere-3d"),
        ..DistributedOptions::default()
    });
    let _blob_digest = driver.add_shared_blob(b"silicon-twin-pdk-v1".to_vec());

    // Drop worker 0 mid-flight on a background timer to verify 0 lost evaluations!
    let drop_handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(25));
        worker0.shutdown();
    });

    let mut last_bundle_json: Option<String> = None;
    let target_evals = 12_usize;

    let report = driver
        .run_with_checkpoint(
            &mut bo,
            ClusterBackend::Client(&client),
            &cas,
            &memo,
            EvalBudget::default().with_max_evaluations(target_evals),
            &NoStop,
            |bundle| {
                last_bundle_json = Some(serde_json::to_string(&bundle).unwrap());
            },
        )
        .expect("distributed BO run succeeds despite worker drop");

    drop_handle.join().unwrap();

    // 1. Verify ZERO lost evaluations and strong optimization progress!
    assert_eq!(bo.evaluations(), target_evals);
    assert_eq!(report.stats.evaluations_completed, target_evals);
    assert!(report.stats.checkpoints_emitted >= 1);
    let best = report.best.expect("best solution");
    assert!(
        best.scalar_value() < 0.05,
        "distributed GEK BO failed to optimize 3D sphere: best={}",
        best.scalar_value()
    );

    // 2. Verify crash-safe serde checkpoint resume + verified SHA-256 CAS memoization hits!
    let saved_json = last_bundle_json.expect("checkpoint bundle emitted");
    let restored_bundle: minimancer::DistributedCheckpointBundle<minimancer::BoCheckpoint> =
        serde_json::from_str(&saved_json).unwrap();
    let restored_memo = CasMemoCache::from_json(&restored_bundle.cas_memo_json).unwrap();

    // Re-running a fresh BO with the SAME seed against the SAME LocalCas + restored_memo
    // MUST serve initial DOE points straight from verified SHA-256 CAS with ZERO cluster calls!
    let mut bo_replay = BayesianOptimizer::new(
        DesignSpace::unit_cube(3).unwrap(),
        BoOptions {
            num_initial_points: 5,
            use_gradients: true,
            seed: 42,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let replay_report = driver
        .run(
            &mut bo_replay,
            ClusterBackend::Client(&client),
            &cas,
            &restored_memo,
            EvalBudget::default().with_max_evaluations(5),
            &NoStop,
        )
        .expect("CAS replay run");

    assert_eq!(replay_report.stats.cas_cache_hits, 5);
    assert_eq!(replay_report.stats.cluster_dispatches, 0);

    // Also continue the restored checkpoint cleanly for 3 more evaluations!
    let mut bo_resumed =
        BayesianOptimizer::from_checkpoint(restored_bundle.solver_checkpoint).unwrap();
    let resumed_report = driver
        .run(
            &mut bo_resumed,
            ClusterBackend::Client(&client),
            &cas,
            &restored_memo,
            EvalBudget::default().with_max_evaluations(target_evals + 3),
            &NoStop,
        )
        .expect("resumed distributed run");
    assert_eq!(bo_resumed.evaluations(), target_evals + 3);
    assert!(resumed_report.best.unwrap().scalar_value() <= best.scalar_value() + 1e-12);

    // 3. Verify cooperative cancellation exits promptly with TerminationReason::Cancelled.
    let stop = AtomicStop::new();
    stop.cancel();
    let cancelled_report = driver
        .run(
            &mut bo_resumed,
            ClusterBackend::Client(&client),
            &cas,
            &restored_memo,
            EvalBudget::default().with_max_evaluations(target_evals + 10),
            &stop,
        )
        .expect("cancelled run returns clean report");
    assert_eq!(cancelled_report.termination, TerminationReason::Cancelled);

    worker1.shutdown();
    worker2.shutdown();
    let _ = std::fs::remove_dir_all(&cas_dir);
}

#[test]
fn cr34_adaptive_ask_tell_bo_and_high_sigma_dag_mtls_workload_affinity_and_streaming() {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use cauldrun_cluster::{
        AttestedClaims, ChunkProgress, DagExecutor, PeerHardwareSummary, PoliteWorkstationConfig,
        PullCoordinator, PullWorker, TaskReceiptCache, TrustRoot, WorkloadAffinity,
    };
    use cauldrun_core::MemoryBudget;
    use cauldrun_scheduler::ExecutionContext;
    use minimancer::{ActiveHighSigmaEstimator, HighSigmaMethod, HighSigmaOptions};

    struct SlowProbeSolver {
        emitted: bool,
    }

    impl AskTellSolver for SlowProbeSolver {
        type Checkpoint = bool;

        fn ask(&mut self, _batch_size: usize) -> minimancer::Result<Vec<Candidate>> {
            if self.emitted {
                return Ok(Vec::new());
            }

            self.emitted = true;
            Ok(vec![Candidate {
                id: 777,
                unit_point: vec![0.5, 0.5, 0.5],
                point: vec![0.5, 0.5, 0.5],
                fidelity: 99,
            }])
        }

        fn tell(&mut self, _evaluations: &[TrialEvaluation]) -> minimancer::Result<()> {
            Ok(())
        }

        fn best(&self) -> Option<minimancer::BestSolution> {
            None
        }

        fn evaluations(&self) -> usize {
            0
        }

        fn iterations(&self) -> usize {
            0
        }

        fn is_finished(&self) -> bool {
            false
        }

        fn termination_reason(&self) -> Option<TerminationReason> {
            None
        }

        fn checkpoint(&self) -> Self::Checkpoint {
            self.emitted
        }

        fn from_checkpoint(cp: Self::Checkpoint) -> minimancer::Result<Self> {
            Ok(Self { emitted: cp })
        }
    }

    let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let root = TrustRoot::derive(b"minimancer-cr34-mtls-root");
    let coord = PullCoordinator::bind(loopback, root.clone()).expect("bind mTLS PullCoordinator");

    // 1. Spawn two heterogeneous mTLS pull workers advertising calibrated PeerHardwareSummary:
    //    - `zen5-rx9070xt-hip`: AMD HIP GPU + AVX-512 (preferred for WorkloadAffinity::HipGpu)
    //    - `mac-m6-sme2-uma`: Apple Silicon SME2 + Metal UMA (preferred for Sme2Matrix / InteractiveLowLatency)
    let hip_calls = Arc::new(AtomicUsize::new(0));
    let mac_calls = Arc::new(AtomicUsize::new(0));
    let observed_mem_limit = Arc::new(AtomicUsize::new(0));
    let slow_worker_cancelled = Arc::new(AtomicBool::new(false));

    let hip_calls_cb = Arc::clone(&hip_calls);
    let mem_limit_cb = Arc::clone(&observed_mem_limit);
    let slow_cancel_cb = Arc::clone(&slow_worker_cancelled);

    let hip_summary = PeerHardwareSummary {
        simd_peak_gflops: 920.0,
        matrix_peak_gflops: 460.0,
        stream_triad_gbps: 110.0,
        gpu_is_uma: false,
        has_sme2: false,
        has_avx512: true,
        has_metal: false,
        has_hip: true,
        gpu_name: String::from("AMD Radeon RX 9070 XT"),
    };
    let hip_caps = WorkerCapabilities::detect_local("zen5-rx9070xt-hip")
        .with_vram_bytes(16 * 1024 * 1024 * 1024)
        .with_hardware_summary(&hip_summary);

    let hip_worker = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("zen5-rx9070xt-hip"))
            .expect("issue hip worker cert"),
        hip_caps,
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        make_candidate_worker_handler(move |cand, ctx| {
            hip_calls_cb.fetch_add(1, Ordering::AcqRel);

            if ctx.max_memory_bytes() > 0 {
                mem_limit_cb.store(ctx.max_memory_bytes() as usize, Ordering::Release);
            }

            // Fidelity == 99 triggers a slow cancellation test path.
            if cand.fidelity == 99 {
                let deadline = Instant::now() + Duration::from_secs(5);

                while Instant::now() < deadline {
                    if ctx.is_cancelled() {
                        slow_cancel_cb.store(true, Ordering::Release);
                        return TrialEvaluation::failed(cand.id);
                    }

                    thread::sleep(Duration::from_millis(1));
                }

                return TrialEvaluation::scalar(cand.id, 1.0);
            }

            // Emit 3 ordered thin-client streaming ChunkProgress frames!
            for seq in 0..3_u64 {
                let frac = (seq + 1) as f32 / 3.0;
                let mut frame = Vec::with_capacity(16);
                frame.extend_from_slice(b"MPRO");
                frame.extend_from_slice(&cand.id.to_le_bytes());
                frame.extend_from_slice(&(seq as u32).to_le_bytes());
                let _ = ctx.report_stream_frame(frac, seq, frame, seq == 2);
            }

            sphere_3d_eval(cand)
        }),
    )
    .expect("connect hip worker");

    let mac_calls_cb = Arc::clone(&mac_calls);
    let mac_summary = PeerHardwareSummary {
        simd_peak_gflops: 260.0,
        matrix_peak_gflops: 1_400.0,
        stream_triad_gbps: 540.0,
        gpu_is_uma: true,
        has_sme2: true,
        has_avx512: false,
        has_metal: true,
        has_hip: false,
        gpu_name: String::from("Apple M6 Max"),
    };
    let mac_caps = WorkerCapabilities::detect_local("mac-m6-sme2-uma")
        .with_vram_bytes(64 * 1024 * 1024 * 1024)
        .with_hardware_summary(&mac_summary);

    let mac_worker = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("mac-m6-sme2-uma"))
            .expect("issue mac worker cert"),
        mac_caps,
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        make_candidate_worker_handler(move |cand, _| {
            mac_calls_cb.fetch_add(1, Ordering::AcqRel);
            sphere_3d_eval(cand)
        }),
    )
    .expect("connect mac worker");

    assert!(coord.wait_for_workers(2, Duration::from_secs(2)));

    // 2. Verify WorkloadAffinity::HipGpu + ExecutionContext (MemoryBudget + Priority) +
    //    streaming thin-client ChunkProgress frames via `run_with_context_and_callbacks`!
    let cas = LocalCas::in_memory();
    let memo = CasMemoCache::new();
    let budget_bytes = 64 * 1024 * 1024;
    let exec_ctx = ExecutionContext::interactive()
        .with_memory_budget(Arc::new(MemoryBudget::new(budget_bytes)))
        .with_timeout(Duration::from_secs(10));

    let driver_hip = DistributedAskTellDriver::new(
        DistributedOptions::default()
            .with_workload_affinity(WorkloadAffinity::HipGpu)
            .with_execution_context(&exec_ctx),
    );

    let mut bo_stream = BayesianOptimizer::new(
        DesignSpace::unit_cube(3).unwrap(),
        BoOptions {
            num_initial_points: 4,
            use_gradients: true,
            seed: 101,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let streamed_frames: Mutex<Vec<ChunkProgress>> = Mutex::new(Vec::new());
    let stream_rep = driver_hip
        .run_with_context_and_callbacks(
            &mut bo_stream,
            ClusterBackend::Pull {
                coordinator: &coord,
                policies: &[],
            },
            &cas,
            &memo,
            EvalBudget::max_evaluations(4),
            &exec_ctx,
            |_| {},
            |progress| {
                if !progress.payload.is_empty() {
                    streamed_frames.lock().unwrap().push(progress);
                }
            },
        )
        .expect("mTLS run_with_context_and_callbacks succeeds");

    assert_eq!(stream_rep.stats.evaluations_completed, 4);
    assert_eq!(
        hip_calls.load(Ordering::Acquire),
        4,
        "WorkloadAffinity::HipGpu must route all 4 chunks to the HIP GPU peer (mac_calls={})",
        mac_calls.load(Ordering::Acquire)
    );
    assert_eq!(mac_calls.load(Ordering::Acquire), 0);
    assert_eq!(
        observed_mem_limit.load(Ordering::Acquire),
        budget_bytes as usize
    );

    let frames = streamed_frames.into_inner().unwrap();
    assert_eq!(
        frames.len(),
        12,
        "expected 4 candidates x 3 streaming ChunkProgress frames = 12 frames"
    );
    assert!(frames.iter().all(|f| f.payload.starts_with(b"MPRO")));

    // 3. Verify ExecutionContext short timeout cancels slow remote mTLS chunk cleanly!
    let timeout = Duration::from_millis(80);
    let short_ctx = ExecutionContext::interactive().with_timeout(timeout);
    let mut slow_solver = SlowProbeSolver { emitted: false };
    let t_cancel = Instant::now();

    let cancel_rep = driver_hip
        .run_with_context(
            &mut slow_solver,
            ClusterBackend::Pull {
                coordinator: &coord,
                policies: &[],
            },
            &cas,
            &CasMemoCache::new(),
            EvalBudget::max_evaluations(4),
            &short_ctx,
        )
        .expect("deadline cancellation returns clean report");

    assert_eq!(cancel_rep.termination, TerminationReason::Cancelled);
    let overshoot = t_cancel.elapsed().saturating_sub(timeout);
    assert!(
        overshoot < Duration::from_millis(200),
        "ExecutionContext deadline overshoot too large: {overshoot:?}"
    );

    let wait_worker = Instant::now() + Duration::from_millis(100);

    while !slow_worker_cancelled.load(Ordering::Acquire) && Instant::now() < wait_worker {
        thread::sleep(Duration::from_millis(1));
    }

    assert!(slow_worker_cancelled.load(Ordering::Acquire));

    // 4. Verify CR34 Dynamic Ask/Tell Adaptive DAG via `DagExecutor::execute_adaptive_pull`
    //    for Bayesian Optimization (multi-round AppendNodes + WorkloadAffinity::Sme2Matrix + 100% CAS replay)!
    let dag_cas = Arc::new(LocalCas::in_memory());
    let dag_cache = Arc::new(TaskReceiptCache::new());
    let dag_exec = DagExecutor::new(dag_cas, dag_cache);

    let mut bo_dag_driver = DistributedAskTellDriver::new(
        DistributedOptions {
            max_in_flight: 3,
            min_tell_batch: 1,
            problem_tag: String::from("cr34-adaptive-bo-dag"),
            ..DistributedOptions::default()
        }
        .with_workload_affinity(WorkloadAffinity::Sme2Matrix),
    );
    let _ = bo_dag_driver.add_shared_blob(b"cr34-netlist-pdk-v2".to_vec());

    let bo_opts = BoOptions {
        num_initial_points: 3,
        use_gradients: true,
        seed: 2026,
        ..BoOptions::default()
    };
    let mut bo_dag = BayesianOptimizer::new(DesignSpace::unit_cube(3).unwrap(), bo_opts).unwrap();
    let dag_ctx = ExecutionContext::batch().with_timeout(Duration::from_secs(15));

    let bo_dag_rep = bo_dag_driver
        .run_adaptive_dag_pull(
            &mut bo_dag,
            &dag_exec,
            &coord,
            &[],
            EvalBudget::max_evaluations(9),
            4,
            &dag_ctx,
        )
        .expect("live mTLS adaptive BO DAG succeeds");

    assert_eq!(bo_dag_rep.evaluations_completed, 9);
    assert_eq!(bo_dag_rep.dag_report.rounds_executed, 3);
    assert_eq!(bo_dag_rep.dag_report.appended_nodes, 6);
    assert_eq!(bo_dag_rep.dag_report.executed_nodes, 9);
    assert_eq!(bo_dag_rep.dag_report.cache_hits, 0);
    assert!(
        mac_calls.load(Ordering::Acquire) == 9,
        "WorkloadAffinity::Sme2Matrix must route adaptive BO DAG waves to Apple SME2 peer"
    );
    assert!(bo_dag_rep.best.as_ref().unwrap().scalar_value() < 0.15);

    // Warm replay hits 9/9 TaskReceiptCache skips with ZERO remote peer dispatches!
    let mac_before_replay = mac_calls.load(Ordering::Acquire);
    let mut bo_dag_replay =
        BayesianOptimizer::new(DesignSpace::unit_cube(3).unwrap(), bo_opts).unwrap();
    let replay_rep = bo_dag_driver
        .run_adaptive_dag_pull(
            &mut bo_dag_replay,
            &dag_exec,
            &coord,
            &[],
            EvalBudget::max_evaluations(9),
            4,
            &dag_ctx,
        )
        .expect("cached adaptive BO DAG replay succeeds");

    assert_eq!(replay_rep.dag_report.cache_hits, 9);
    assert_eq!(replay_rep.dag_report.executed_nodes, 0);
    assert_eq!(mac_calls.load(Ordering::Acquire), mac_before_replay);
    assert_eq!(
        replay_rep.best.unwrap().scalar_value().to_bits(),
        bo_dag_rep.best.unwrap().scalar_value().to_bits()
    );

    // 5. Verify CR34 Dynamic Ask/Tell Adaptive DAG for 6-sigma ActiveHighSigmaEstimator
    //    AND AdaptiveDagAction::EarlyExit on EvalBudget::with_target_value!
    let hs_cas = Arc::new(LocalCas::in_memory());
    let hs_exec = DagExecutor::new(hs_cas, Arc::new(TaskReceiptCache::new()));
    let hs_driver = DistributedAskTellDriver::new(
        DistributedOptions {
            max_in_flight: 4,
            min_tell_batch: 1,
            problem_tag: String::from("cr34-adaptive-high-sigma-dag"),
            ..DistributedOptions::default()
        }
        .with_workload_affinity(WorkloadAffinity::HipGpu),
    );
    let mut hs_est = ActiveHighSigmaEstimator::new(
        3,
        HighSigmaOptions {
            method: HighSigmaMethod::AkMcs,
            num_initial_points: 8,
            max_exact_evaluations: 16,
            pool_size: 2_000,
            sobol_base_samples: 64,
            seed: 42,
            ..HighSigmaOptions::default()
        },
    )
    .unwrap();

    let hs_dag_rep = hs_driver
        .run_adaptive_dag_local(
            &mut hs_est,
            &hs_exec,
            &[],
            EvalBudget::max_evaluations(16),
            6,
            &dag_ctx,
            |cand| {
                let g = 3.0 - cand.point[0] - 0.3 * cand.point[1];
                TrialEvaluation::scalar(cand.id, g)
            },
        )
        .expect("adaptive 6-sigma DAG succeeds");

    assert!(hs_dag_rep.dag_report.rounds_executed >= 2);
    assert!(hs_dag_rep.dag_report.appended_nodes >= 4);
    assert!(hs_dag_rep.evaluations_completed >= 8);
    let hs_summary = hs_est.report().unwrap();
    assert!(hs_summary.failure_prob > 0.0 && hs_summary.failure_prob < 0.05);

    // Target-reached EarlyExit verification on adaptive BO DAG.
    let mut bo_early = BayesianOptimizer::new(DesignSpace::unit_cube(3).unwrap(), bo_opts).unwrap();
    let early_rep = bo_dag_driver
        .run_adaptive_dag_pull(
            &mut bo_early,
            &dag_exec,
            &coord,
            &[],
            EvalBudget::max_evaluations(12).with_target_value(10.0),
            6,
            &dag_ctx,
        )
        .expect("early-exit adaptive BO DAG succeeds");

    assert_eq!(early_rep.termination, TerminationReason::TargetReached);
    assert_eq!(early_rep.dag_report.rounds_executed, 1);
    assert!(early_rep.dag_report.early_exit_reason.is_some());

    hip_worker.shutdown();
    mac_worker.shutdown();
    coord.shutdown();
}
