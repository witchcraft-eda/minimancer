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
