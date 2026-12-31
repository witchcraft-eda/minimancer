//! Non-blocking distributed `AskTellSolver` coordinator over `cauldrun-cluster`
//! (`feature = "cluster"`).
//!
//! Dispatches candidate evaluation waves across local + LAN peer worker pools
//! (`ClusterClient` TCP workers or TLS 1.3 mTLS `PullCoordinator` pull peers)
//! with:
//! - **Multi-worker parallel execution & straggler tolerance:** dispatches
//!   un-memoized candidate batches across all live peers with `cauldrun-cluster`'s
//!   [`StragglerPolicy::adaptive`] speculative backup execution on `PullCoordinator`
//!   and streaming [`ChunkProgress`] telemetry.
//! - **Automatic worker-drop retry:** dead or timed-out peer workers are
//!   transparently retried on surviving peers by `cauldrun-cluster` with `0`
//!   lost evaluations.
//! - **SHA-256 CAS memoization ([`CasMemoCache`]):** content-addressed result
//!   caching over any [`BlobStoreBackend`] (`BlobStore` / `LocalCas`) eliminates
//!   redundant simulations across retries or crash-resumed runs.
//! - **Cooperative `PauseBarrier` / `CancelToken` bridging:** forwards
//!   [`StopSignal`] cancellations into `< 50 ms` out-of-band remote
//!   [`ClusterCancelToken`] broadcasts.
//! - **Heterogeneous peer routing (`WorkloadAffinity`) & `ExecutionContext` bridge:**
//!   forwards `ClusterRoutingOptions` (`WorkloadAffinity`, cost-tier policy,
//!   adaptive straggler speculation), `JobLimits::from_execution_context`,
//!   `ClusterCancelToken::from_execution_context` (`< 50 ms` out-of-band cancel),
//!   and streaming [`ChunkProgress`] frames.
//! - **Dynamic `Ask/Tell` adaptive DAGs (`DagExecutor::execute_adaptive_pull`):**
//!   runs Bayesian optimization, `6σ` active learning, and evolutionary rounds
//!   as content-addressed memoized DAG waves with [`AdaptiveDagAction`] branching.
//! - **Crash-safe `serde` checkpoints ([`DistributedCheckpointBundle`]):**
//!   snapshots solver state + CAS memoization index after every configured wave
//!   for zero-loss resume.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

use cauldrun_cluster::{
    AdaptiveDagAction, AdaptiveDagReport, AdaptiveWaveSnapshot, ArtifactPolicy, BlobDigest,
    BlobStoreBackend, ChunkProgress, ChunkSpec, ClusterCancelToken, ClusterClient, ClusterError,
    ClusterJob, ClusterRoutingOptions, DagExecutor, DagNode, DagNodeOutput, DagSpec, JobLimits,
    PullCoordinator, RemoteChunkContext, StragglerPolicy, WorkloadAffinity,
};
use cauldrun_core::JobPriority;
use cauldrun_scheduler::ExecutionContext;
use minimancer_core::{
    AskTellSolver, BestSolution, Candidate, Error, EvalBudget, Result, StopSignal,
    TerminationReason, TrialEvaluation,
};
use serde::{Deserialize, Serialize};

/// Wire-serialized candidate request sent to remote `cauldrun-cluster` workers.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CandidateWireRequest {
    candidate: Candidate,
}

/// Wire-serialized evaluation payload returned by remote `cauldrun-cluster` workers
/// and persisted content-addressed inside CAS.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct EvalWireResponse {
    evaluation: TrialEvaluation,
}

/// Deterministic SHA-256 CAS memoization key binding `(problem_digest, fidelity, exact IEEE-754 bits of point)`.
#[must_use]
pub fn compute_candidate_cas_key(problem_digest: &BlobDigest, cand: &Candidate) -> BlobDigest {
    let mut buf = Vec::with_capacity(48 + 8 * cand.point.len());
    buf.extend_from_slice(b"minimancer-eval-v1:");
    buf.extend_from_slice(problem_digest.as_bytes());
    buf.extend_from_slice(&(cand.fidelity as u64).to_le_bytes());
    buf.extend_from_slice(&(cand.point.len() as u64).to_le_bytes());

    for &coord in &cand.point {
        let canonical = if coord == 0.0 { 0.0_f64 } else { coord };
        buf.extend_from_slice(&canonical.to_bits().to_le_bytes());
    }

    BlobDigest::compute(&buf)
}

/// Content-addressed memoization index mapping candidate action digests to
/// verified [`BlobStoreBackend`] (`BlobStore` / `LocalCas`) evaluation blobs.
///
/// Serializable via [`Self::to_json`] / [`Self::from_json`] so memoization
/// survives coordinator restarts alongside solver checkpoints.
#[derive(Debug, Default)]
pub struct CasMemoCache {
    index: RwLock<HashMap<BlobDigest, BlobDigest>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CasMemoSnapshot {
    entries: Vec<(String, String)>,
}

impl CasMemoCache {
    /// Create an empty [`CasMemoCache`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of indexed candidate memo entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Return `true` if no memo entries are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Look up a cached [`TrialEvaluation`] for `action_key`, verifying its SHA-256
    /// blob digest in `cas` and rebinding `id` to `target_candidate_id`.
    #[must_use]
    pub fn get_verified(
        &self,
        action_key: &BlobDigest,
        target_candidate_id: u64,
        cas: &dyn BlobStoreBackend,
    ) -> Option<TrialEvaluation> {
        let blob_digest = {
            let guard = self.index.read().unwrap_or_else(|e| e.into_inner());
            *guard.get(action_key)?
        };

        let Ok(Some(bytes)) = cas.get(&blob_digest) else {
            let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
            guard.remove(action_key);
            return None;
        };

        if BlobDigest::compute(&bytes) != blob_digest {
            let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
            guard.remove(action_key);
            return None;
        }

        let Ok(wire) = serde_json::from_slice::<EvalWireResponse>(&bytes) else {
            return None;
        };

        let mut eval = wire.evaluation;
        eval.id = target_candidate_id;
        Some(eval)
    }

    /// Persist a completed [`TrialEvaluation`] into `cas` under its verified SHA-256
    /// digest and bind `action_key -> result_digest`.
    ///
    /// # Errors
    ///
    /// Propagates serialization or CAS persistence failures.
    pub fn insert_verified(
        &self,
        action_key: BlobDigest,
        eval: &TrialEvaluation,
        cas: &dyn BlobStoreBackend,
    ) -> Result<BlobDigest> {
        let mut canonical = eval.clone();
        canonical.id = 0;
        let bytes = serde_json::to_vec(&EvalWireResponse {
            evaluation: canonical,
        })
        .map_err(|_| Error::InvalidCheckpoint("failed to serialize TrialEvaluation for CAS"))?;
        let digest = BlobDigest::compute(&bytes);
        cas.put_verified(digest, bytes)
            .map_err(|err| Error::EvaluationFailed {
                message: format!("CAS put_verified failed: {err}"),
            })?;

        let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(action_key, digest);
        Ok(digest)
    }

    /// Export a compact serializable JSON snapshot of the memo index.
    ///
    /// # Errors
    ///
    /// Propagates JSON serialization errors.
    pub fn to_json(&self) -> Result<String> {
        let guard = self.index.read().unwrap_or_else(|e| e.into_inner());
        let mut entries: Vec<(String, String)> = guard
            .iter()
            .map(|(k, v)| (k.to_hex(), v.to_hex()))
            .collect();
        entries.sort();

        serde_json::to_string(&CasMemoSnapshot { entries })
            .map_err(|_| Error::InvalidCheckpoint("failed to serialize CasMemoCache"))
    }

    /// Restore a [`CasMemoCache`] from a JSON snapshot exported by [`Self::to_json`].
    ///
    /// # Errors
    ///
    /// Rejects malformed JSON or invalid SHA-256 hex digests.
    pub fn from_json(json: &str) -> Result<Self> {
        let snap: CasMemoSnapshot = serde_json::from_str(json)
            .map_err(|_| Error::InvalidCheckpoint("corrupt CasMemoCache JSON"))?;
        let mut map = HashMap::with_capacity(snap.entries.len());

        for (k_hex, v_hex) in snap.entries {
            let k = BlobDigest::from_hex(&k_hex)
                .map_err(|_| Error::InvalidCheckpoint("invalid action digest hex"))?;
            let v = BlobDigest::from_hex(&v_hex)
                .map_err(|_| Error::InvalidCheckpoint("invalid blob digest hex"))?;
            map.insert(k, v);
        }

        Ok(Self {
            index: RwLock::new(map),
        })
    }
}

/// Convert a domain candidate evaluator `Fn(&Candidate, &RemoteChunkContext) -> TrialEvaluation`
/// into a `cauldrun-cluster` worker chunk handler compatible with both `ClusterWorker::bind`
/// and `PullWorker::connect`.
pub fn make_candidate_worker_handler<F>(
    evaluate: F,
) -> impl Fn(&RemoteChunkContext<'_>, &[u8]) -> core::result::Result<Vec<u8>, String>
+ Send
+ Sync
+ 'static
where
    F: Fn(&Candidate, &RemoteChunkContext<'_>) -> TrialEvaluation + Send + Sync + 'static,
{
    move |ctx: &RemoteChunkContext<'_>, payload: &[u8]| {
        let req: CandidateWireRequest = serde_json::from_slice(payload)
            .map_err(|err| format!("failed to decode CandidateWireRequest: {err}"))?;
        let eval = evaluate(&req.candidate, ctx);

        serde_json::to_vec(&EvalWireResponse { evaluation: eval })
            .map_err(|err| format!("failed to encode EvalWireResponse: {err}"))
    }
}

/// Target `cauldrun-cluster` peer backend used by [`DistributedAskTellDriver`].
pub enum ClusterBackend<'a> {
    /// Connected TCP peer worker fleet via [`ClusterClient`].
    Client(&'a ClusterClient),
    /// TLS 1.3 mTLS pull-based peer worker pool via [`PullCoordinator`] with
    /// trust-zone [`ArtifactPolicy`] and adaptive straggler speculation.
    Pull {
        /// Coordinator managing pull-connected peers.
        coordinator: &'a PullCoordinator,
        /// Input artifact trust-zone policies enforced across peers.
        policies: &'a [ArtifactPolicy],
    },
}

/// Configuration for [`DistributedAskTellDriver`].
#[derive(Clone, Debug)]
pub struct DistributedOptions {
    /// Maximum concurrent candidates dispatched per cluster wave (default `4`).
    pub max_in_flight: usize,
    /// Minimum batch granularity for tell/replenish waves (default `1`).
    pub min_tell_batch: usize,
    /// Deterministic base job seed combined with chunk IDs by `cauldrun-cluster` (default `42`).
    pub job_seed: u64,
    /// Scheduling priority lane (`Interactive` vs `Batch`, default `JobPriority::Batch`).
    pub priority: JobPriority,
    /// Per-chunk timeout, memory ceiling, and automatic worker-drop retry budget.
    pub limits: JobLimits,
    /// Cost-tier, GPU capability, and adaptive straggler speculation policy (for `PullCoordinator`).
    pub routing: ClusterRoutingOptions,
    /// Emit crash-safe checkpoint callbacks every `checkpoint_interval` waves (`0` = disabled, default `1`).
    pub checkpoint_interval: usize,
    /// Domain tag mixed into SHA-256 CAS memoization keys to isolate distinct objective versions.
    pub problem_tag: String,
}

impl Default for DistributedOptions {
    fn default() -> Self {
        Self {
            max_in_flight: 4,
            min_tell_batch: 1,
            job_seed: 42,
            priority: JobPriority::Batch,
            limits: JobLimits::default(),
            routing: ClusterRoutingOptions::new()
                .with_straggler_policy(StragglerPolicy::adaptive()),
            checkpoint_interval: 1,
            problem_tag: String::from("minimancer-distributed-v1"),
        }
    }
}

impl DistributedOptions {
    /// Override heterogeneous peer [`WorkloadAffinity`] inside [`Self::routing`]
    /// (e.g. [`WorkloadAffinity::HipGpu`] for massive `6σ` sweeps or
    /// [`WorkloadAffinity::Sme2Matrix`] / [`WorkloadAffinity::InteractiveLowLatency`]
    /// for dense BO / interactive surrogate updates).
    #[inline]
    #[must_use]
    pub const fn with_workload_affinity(mut self, affinity: WorkloadAffinity) -> Self {
        self.routing = self.routing.with_affinity(affinity);
        self
    }

    /// Replace the full [`ClusterRoutingOptions`] configuration.
    #[inline]
    #[must_use]
    pub const fn with_routing(mut self, routing: ClusterRoutingOptions) -> Self {
        self.routing = routing;
        self
    }

    /// Derive scheduling priority and [`JobLimits`] from a `cauldrun`
    /// [`ExecutionContext`] (`JobPriority`, remaining `Deadline`, and `MemoryBudget`).
    #[must_use]
    pub fn with_execution_context(mut self, ctx: &ExecutionContext) -> Self {
        self.priority = ctx.priority();
        self.limits = resolve_context_limits(ctx, self.limits);
        self
    }
}

fn resolve_context_limits(ctx: &ExecutionContext, base: JobLimits) -> JobLimits {
    let mut derived = JobLimits::from_execution_context(ctx, base.chunk_timeout, base.max_retries);

    if base.max_memory_bytes > 0 {
        derived.max_memory_bytes = if derived.max_memory_bytes == 0 {
            base.max_memory_bytes
        } else {
            derived.max_memory_bytes.min(base.max_memory_bytes)
        };
    }

    derived
}

/// Live progress and fault-tolerance counters emitted alongside checkpoints and final reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistributedStats {
    /// Total evaluations delivered to `solver.tell(...)`.
    pub evaluations_completed: usize,
    /// Evaluations served instantaneously from verified SHA-256 CAS memoization.
    pub cas_cache_hits: usize,
    /// Remote evaluations dispatched to `cauldrun-cluster` workers.
    pub cluster_dispatches: usize,
    /// Automatic chunk retries triggered by worker drops or timeouts.
    pub cluster_retries: usize,
    /// Adaptive straggler speculative backup executions triggered.
    pub cluster_speculations: usize,
    /// Number of crash-safe checkpoint snapshots emitted.
    pub checkpoints_emitted: usize,
}

/// Crash-safe bundle pairing a solver checkpoint with its CAS memoization index JSON.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedCheckpointBundle<C> {
    /// Solver-specific serializable checkpoint (`S::Checkpoint`).
    pub solver_checkpoint: C,
    /// Serialized [`CasMemoCache`] index JSON pointing to verified CAS blobs.
    pub cas_memo_json: String,
    /// Counters at snapshot time.
    pub stats: DistributedStats,
}

/// Final summary returned by [`DistributedAskTellDriver`].
#[derive(Clone, Debug)]
pub struct DistributedRunReport {
    /// Best solution reported by the solver upon completion.
    pub best: Option<BestSolution>,
    /// Execution, CAS dedup, retry, and checkpoint telemetry.
    pub stats: DistributedStats,
    /// Reason the distributed optimization loop terminated.
    pub termination: TerminationReason,
}

/// Summary returned by adaptive `Ask/Tell` DAG runs via
/// [`DistributedAskTellDriver::run_adaptive_dag_pull`] or
/// [`DistributedAskTellDriver::run_adaptive_dag_local`].
#[derive(Clone, Debug)]
pub struct DistributedAdaptiveDagReport {
    /// Best incumbent solution reported by the solver upon completion.
    pub best: Option<BestSolution>,
    /// Underlying `cauldrun-cluster` adaptive DAG execution report
    /// (content-addressed receipts, cache hits, rounds, appended nodes,
    /// skipped nodes, and optional early-exit reason).
    pub dag_report: AdaptiveDagReport,
    /// Total candidate evaluations delivered to `solver.tell(...)`.
    pub evaluations_completed: usize,
    /// Reason the adaptive optimization loop terminated.
    pub termination: TerminationReason,
}

/// Distributed `AskTellSolver` coordinator over `cauldrun-cluster`.
#[derive(Clone, Debug)]
pub struct DistributedAskTellDriver {
    options: DistributedOptions,
    shared_blobs: HashMap<BlobDigest, Arc<[u8]>>,
}

impl Default for DistributedAskTellDriver {
    fn default() -> Self {
        Self::new(DistributedOptions::default())
    }
}

impl DistributedAskTellDriver {
    /// Construct a new [`DistributedAskTellDriver`] with explicit [`DistributedOptions`].
    #[must_use]
    pub fn new(options: DistributedOptions) -> Self {
        Self {
            options,
            shared_blobs: HashMap::new(),
        }
    }

    /// Attach a shared read-only content-addressed blob (e.g., PDK model, netlist,
    /// or mesh) automatically deduplicated across peer workers by `cauldrun-cluster`.
    pub fn add_shared_blob(&mut self, data: impl Into<Vec<u8>>) -> BlobDigest {
        let bytes = data.into();
        let digest = BlobDigest::compute(&bytes);
        self.shared_blobs
            .entry(digest)
            .or_insert_with(|| Arc::from(bytes));
        digest
    }

    /// Run `solver` across `backend` without checkpoint or progress callbacks.
    ///
    /// # Errors
    ///
    /// Propagates solver, validation, CAS, or fatal cluster errors.
    pub fn run<S, E>(
        &self,
        solver: &mut S,
        backend: ClusterBackend<'_>,
        cas: &dyn BlobStoreBackend,
        memo: &CasMemoCache,
        budget: EvalBudget,
        stop: &E,
    ) -> Result<DistributedRunReport>
    where
        S: AskTellSolver,
        S::Checkpoint: Serialize,
        E: StopSignal + Sync + ?Sized,
    {
        self.run_with_callbacks(solver, backend, cas, memo, budget, stop, |_| {}, |_| {})
    }

    /// Run `solver` across `backend`, invoking `on_checkpoint` with a crash-safe
    /// [`DistributedCheckpointBundle`] every `options.checkpoint_interval` waves
    /// (and upon completion or cancellation).
    ///
    /// # Errors
    ///
    /// Propagates solver, validation, CAS, or fatal cluster errors.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_checkpoint<S, E, C>(
        &self,
        solver: &mut S,
        backend: ClusterBackend<'_>,
        cas: &dyn BlobStoreBackend,
        memo: &CasMemoCache,
        budget: EvalBudget,
        stop: &E,
        on_checkpoint: C,
    ) -> Result<DistributedRunReport>
    where
        S: AskTellSolver,
        S::Checkpoint: Serialize,
        E: StopSignal + Sync + ?Sized,
        C: FnMut(DistributedCheckpointBundle<S::Checkpoint>),
    {
        self.run_with_callbacks(
            solver,
            backend,
            cas,
            memo,
            budget,
            stop,
            on_checkpoint,
            |_| {},
        )
    }

    /// Run `solver` across `backend` with both crash-safe checkpoint snapshots
    /// and streaming per-chunk [`ChunkProgress`] callbacks.
    ///
    /// # Errors
    ///
    /// Propagates solver, validation, CAS, or fatal cluster errors.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_callbacks<S, E, C, P>(
        &self,
        solver: &mut S,
        backend: ClusterBackend<'_>,
        cas: &dyn BlobStoreBackend,
        memo: &CasMemoCache,
        budget: EvalBudget,
        stop: &E,
        mut on_checkpoint: C,
        on_progress: P,
    ) -> Result<DistributedRunReport>
    where
        S: AskTellSolver,
        S::Checkpoint: Serialize,
        E: StopSignal + Sync + ?Sized,
        C: FnMut(DistributedCheckpointBundle<S::Checkpoint>),
        P: Fn(ChunkProgress) + Sync,
    {
        if self.options.max_in_flight == 0 || self.options.min_tell_batch == 0 {
            return Err(Error::InvalidParameter(
                "max_in_flight and min_tell_batch must be >= 1",
            ));
        }

        let problem_digest = self.compute_problem_digest();
        let batch_width = self.options.max_in_flight.max(self.options.min_tell_batch);

        let mut shared_digests: Vec<BlobDigest> = self.shared_blobs.keys().copied().collect();
        shared_digests.sort();

        let mut stats = DistributedStats::default();
        let mut waves = 0_usize;
        let mut generation = 1_u64;
        let mut termination = TerminationReason::BudgetExhausted;

        while !solver.is_finished() {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            if budget.is_exhausted(
                solver.evaluations(),
                solver.iterations(),
                solver.total_cost(),
            ) {
                termination = TerminationReason::BudgetExhausted;
                break;
            }

            if let Some(best) = solver.best()
                && budget.target_reached(best.feasible, best.scalar_value())
            {
                termination = TerminationReason::TargetReached;
                break;
            }

            let remaining_evals = budget
                .max_evaluations
                .map(|lim| lim.saturating_sub(solver.evaluations()));
            let ask_count = remaining_evals.map_or(batch_width, |rem| batch_width.min(rem));

            if ask_count == 0 {
                termination = TerminationReason::BudgetExhausted;
                break;
            }

            let candidates = solver.ask(ask_count)?;

            if candidates.is_empty() {
                break;
            }

            // 1. Partition batch into instant SHA-256 CAS hits vs remote cluster chunks.
            let mut wave_evals: Vec<Option<TrialEvaluation>> = vec![None; candidates.len()];
            let mut chunks: Vec<ChunkSpec> = Vec::new();
            let mut remote_slots: Vec<(usize, u64, BlobDigest)> = Vec::new();

            for (slot_idx, cand) in candidates.iter().enumerate() {
                let action_key = compute_candidate_cas_key(&problem_digest, cand);

                if let Some(cached) = memo.get_verified(&action_key, cand.id, cas) {
                    stats.cas_cache_hits += 1;
                    wave_evals[slot_idx] = Some(cached);
                    continue;
                }

                let payload = serde_json::to_vec(&CandidateWireRequest {
                    candidate: cand.clone(),
                })
                .map_err(|_| Error::InvalidCheckpoint("failed to serialize candidate request"))?;

                chunks.push(ChunkSpec::with_blobs(
                    cand.id,
                    shared_digests.clone(),
                    payload,
                ));
                remote_slots.push((slot_idx, cand.id, action_key));
            }

            // 2. Dispatch all un-memoized candidates together as ONE multi-chunk ClusterJob
            //    so cauldrun-cluster parallelizes across all live workers, handles worker-drop
            //    retries, applies StragglerPolicy::adaptive(), and supports < 50 ms cancel!
            if !chunks.is_empty() {
                let mut job = ClusterJob::new(self.options.job_seed, chunks)
                    .with_priority(self.options.priority)
                    .with_generation(generation)
                    .with_limits(self.options.limits);
                generation += 1;

                for (&d, blob) in &self.shared_blobs {
                    job.blobs.insert(d, Arc::clone(blob));
                }

                stats.cluster_dispatches += remote_slots.len();

                let mut attempt = 0_u32;
                let max_wave_retries = self.options.limits.max_retries.max(1);

                let submit_res = loop {
                    let cluster_cancel = ClusterCancelToken::new();
                    let stop_watcher = AtomicBool::new(false);

                    let attempt_res = thread::scope(|scope| {
                        let cancel_ref = cluster_cancel.clone();
                        let stop_ref = &stop_watcher;
                        scope.spawn(move || {
                            while !stop_ref.load(Ordering::Acquire) {
                                if stop.is_cancelled() {
                                    cancel_ref.cancel();
                                    break;
                                }

                                thread::sleep(Duration::from_millis(5));
                            }
                        });

                        let res = match backend {
                            ClusterBackend::Client(client) => {
                                client.submit_job_with_progress(&job, &cluster_cancel, &on_progress)
                            }
                            ClusterBackend::Pull {
                                coordinator,
                                policies,
                            } => coordinator.submit_job_with_routing(
                                &job,
                                policies,
                                &self.options.routing,
                                &cluster_cancel,
                                &on_progress,
                            ),
                        };

                        stop_watcher.store(true, Ordering::Release);
                        res
                    });

                    match attempt_res {
                        Err(ClusterError::Cancelled)
                            if !stop.is_cancelled() && attempt < max_wave_retries =>
                        {
                            // A peer gracefully shut down (`worker.shutdown()`), not user cancel;
                            // retry this exact wave on surviving workers with 0 lost evaluations!
                            attempt += 1;
                            stats.cluster_retries += 1;
                            thread::sleep(Duration::from_millis(15));
                        }
                        other => break other,
                    }
                };

                match submit_res {
                    Ok(report) => {
                        stats.cluster_retries += report.retries as usize;
                        stats.cluster_speculations += report.speculations as usize;

                        if report.results.len() != remote_slots.len() {
                            return Err(Error::EvaluationFailed {
                                message: format!(
                                    "cluster returned {} results for {} dispatched chunks",
                                    report.results.len(),
                                    remote_slots.len()
                                ),
                            });
                        }

                        for (chunk_res, (slot_idx, cand_id, action_key)) in
                            report.results.into_iter().zip(remote_slots)
                        {
                            let mut wire: EvalWireResponse =
                                serde_json::from_slice(&chunk_res.payload).map_err(|err| {
                                    Error::EvaluationFailed {
                                        message: format!(
                                            "failed to decode EvalWireResponse: {err}"
                                        ),
                                    }
                                })?;
                            wire.evaluation.id = cand_id;
                            let _ = memo.insert_verified(action_key, &wire.evaluation, cas);
                            wave_evals[slot_idx] = Some(wire.evaluation);
                        }
                    }
                    Err(ClusterError::Cancelled) => {
                        termination = TerminationReason::Cancelled;
                        break;
                    }
                    Err(err) => {
                        return Err(Error::EvaluationFailed {
                            message: format!("cluster job failed: {err}"),
                        });
                    }
                }
            }

            // 3. Deliver ordered wave evaluations to solver.tell() and snapshot checkpoint!
            let ordered_evals: Vec<TrialEvaluation> = wave_evals.into_iter().flatten().collect();
            let count = ordered_evals.len();
            solver.tell(&ordered_evals)?;
            stats.evaluations_completed += count;
            waves += 1;

            if self.options.checkpoint_interval > 0
                && waves.is_multiple_of(self.options.checkpoint_interval)
                && let Ok(memo_json) = memo.to_json()
            {
                stats.checkpoints_emitted += 1;
                on_checkpoint(DistributedCheckpointBundle {
                    solver_checkpoint: solver.checkpoint(),
                    cas_memo_json: memo_json,
                    stats,
                });
            }
        }

        if solver.is_finished()
            && let Some(r) = solver.termination_reason()
        {
            termination = r;
        }

        if self.options.checkpoint_interval > 0
            && let Ok(memo_json) = memo.to_json()
        {
            stats.checkpoints_emitted += 1;
            on_checkpoint(DistributedCheckpointBundle {
                solver_checkpoint: solver.checkpoint(),
                cas_memo_json: memo_json,
                stats,
            });
        }

        Ok(DistributedRunReport {
            best: solver.best(),
            stats,
            termination,
        })
    }

    /// Run `solver` across `backend` governed directly by a `cauldrun`
    /// [`ExecutionContext`] without checkpoint or progress callbacks.
    ///
    /// Bridges `ctx.priority()`, `ctx.memory_budget()`, remaining `Deadline`
    /// via [`JobLimits::from_execution_context`], `PauseBarrier` quiescing, and
    /// `< 50 ms` out-of-band cancellation via
    /// [`ClusterCancelToken::from_execution_context`].
    ///
    /// # Errors
    ///
    /// Propagates solver, validation, CAS, or fatal cluster errors.
    pub fn run_with_context<S>(
        &self,
        solver: &mut S,
        backend: ClusterBackend<'_>,
        cas: &dyn BlobStoreBackend,
        memo: &CasMemoCache,
        budget: EvalBudget,
        ctx: &ExecutionContext,
    ) -> Result<DistributedRunReport>
    where
        S: AskTellSolver,
        S::Checkpoint: Serialize,
    {
        self.run_with_context_and_callbacks(solver, backend, cas, memo, budget, ctx, |_| {}, |_| {})
    }

    /// Run `solver` across `backend` governed directly by a `cauldrun`
    /// [`ExecutionContext`] with crash-safe checkpoint snapshots and streaming
    /// thin-client [`ChunkProgress`] callbacks.
    ///
    /// Unlike [`Self::run_with_callbacks`], this attaches
    /// [`ClusterCancelToken::from_execution_context`] and per-wave
    /// [`JobLimits::from_execution_context`] directly (zero polling thread) so
    /// remaining deadlines, memory budgets, priority lanes, and cooperative
    /// cancellation propagate natively to remote workers.
    ///
    /// # Errors
    ///
    /// Propagates solver, validation, CAS, or fatal cluster errors.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_context_and_callbacks<S, C, P>(
        &self,
        solver: &mut S,
        backend: ClusterBackend<'_>,
        cas: &dyn BlobStoreBackend,
        memo: &CasMemoCache,
        budget: EvalBudget,
        ctx: &ExecutionContext,
        mut on_checkpoint: C,
        on_progress: P,
    ) -> Result<DistributedRunReport>
    where
        S: AskTellSolver,
        S::Checkpoint: Serialize,
        C: FnMut(DistributedCheckpointBundle<S::Checkpoint>),
        P: Fn(ChunkProgress) + Sync,
    {
        if self.options.max_in_flight == 0 || self.options.min_tell_batch == 0 {
            return Err(Error::InvalidParameter(
                "max_in_flight and min_tell_batch must be >= 1",
            ));
        }

        let problem_digest = self.compute_problem_digest();
        let batch_width = self.options.max_in_flight.max(self.options.min_tell_batch);

        let mut shared_digests: Vec<BlobDigest> = self.shared_blobs.keys().copied().collect();
        shared_digests.sort();

        let mut stats = DistributedStats::default();
        let mut waves = 0_usize;
        let mut generation = 1_u64;
        let mut termination = TerminationReason::BudgetExhausted;

        while !solver.is_finished() {
            if ctx.check_checkpoint().is_err() {
                termination = TerminationReason::Cancelled;
                break;
            }

            if budget.is_exhausted(
                solver.evaluations(),
                solver.iterations(),
                solver.total_cost(),
            ) {
                termination = TerminationReason::BudgetExhausted;
                break;
            }

            if let Some(best) = solver.best()
                && budget.target_reached(best.feasible, best.scalar_value())
            {
                termination = TerminationReason::TargetReached;
                break;
            }

            let remaining_evals = budget
                .max_evaluations
                .map(|lim| lim.saturating_sub(solver.evaluations()));
            let ask_count = remaining_evals.map_or(batch_width, |rem| batch_width.min(rem));

            if ask_count == 0 {
                termination = TerminationReason::BudgetExhausted;
                break;
            }

            let candidates = solver.ask(ask_count)?;

            if candidates.is_empty() {
                break;
            }

            let mut wave_evals: Vec<Option<TrialEvaluation>> = vec![None; candidates.len()];
            let mut chunks: Vec<ChunkSpec> = Vec::new();
            let mut remote_slots: Vec<(usize, u64, BlobDigest)> = Vec::new();

            for (slot_idx, cand) in candidates.iter().enumerate() {
                let action_key = compute_candidate_cas_key(&problem_digest, cand);

                if let Some(cached) = memo.get_verified(&action_key, cand.id, cas) {
                    stats.cas_cache_hits += 1;
                    wave_evals[slot_idx] = Some(cached);
                    continue;
                }

                let payload = serde_json::to_vec(&CandidateWireRequest {
                    candidate: cand.clone(),
                })
                .map_err(|_| Error::InvalidCheckpoint("failed to serialize candidate request"))?;

                chunks.push(ChunkSpec::with_blobs(
                    cand.id,
                    shared_digests.clone(),
                    payload,
                ));
                remote_slots.push((slot_idx, cand.id, action_key));
            }

            if !chunks.is_empty() {
                let wave_limits = resolve_context_limits(ctx, self.options.limits);
                let mut job = ClusterJob::new(self.options.job_seed, chunks)
                    .with_priority(ctx.priority())
                    .with_generation(generation)
                    .with_limits(wave_limits);
                generation += 1;

                for (&d, blob) in &self.shared_blobs {
                    job.blobs.insert(d, Arc::clone(blob));
                }

                stats.cluster_dispatches += remote_slots.len();

                let mut attempt = 0_u32;
                let max_wave_retries = wave_limits.max_retries.max(1);

                let submit_res = loop {
                    let cluster_cancel = ClusterCancelToken::from_execution_context(ctx);

                    let attempt_res = match backend {
                        ClusterBackend::Client(client) => {
                            client.submit_job_with_progress(&job, &cluster_cancel, &on_progress)
                        }
                        ClusterBackend::Pull {
                            coordinator,
                            policies,
                        } => coordinator.submit_job_with_routing(
                            &job,
                            policies,
                            &self.options.routing,
                            &cluster_cancel,
                            &on_progress,
                        ),
                    };

                    match attempt_res {
                        Err(ClusterError::Cancelled)
                            if !ctx.is_cancelled() && attempt < max_wave_retries =>
                        {
                            attempt += 1;
                            stats.cluster_retries += 1;
                            thread::sleep(Duration::from_millis(15));
                        }
                        other => break other,
                    }
                };

                match submit_res {
                    Ok(report) => {
                        stats.cluster_retries += report.retries as usize;
                        stats.cluster_speculations += report.speculations as usize;

                        if report.results.len() != remote_slots.len() {
                            return Err(Error::EvaluationFailed {
                                message: format!(
                                    "cluster returned {} results for {} dispatched chunks",
                                    report.results.len(),
                                    remote_slots.len()
                                ),
                            });
                        }

                        for (chunk_res, (slot_idx, cand_id, action_key)) in
                            report.results.into_iter().zip(remote_slots)
                        {
                            let mut wire: EvalWireResponse =
                                serde_json::from_slice(&chunk_res.payload).map_err(|err| {
                                    Error::EvaluationFailed {
                                        message: format!(
                                            "failed to decode EvalWireResponse: {err}"
                                        ),
                                    }
                                })?;
                            wire.evaluation.id = cand_id;
                            let _ = memo.insert_verified(action_key, &wire.evaluation, cas);
                            wave_evals[slot_idx] = Some(wire.evaluation);
                        }
                    }
                    Err(ClusterError::Cancelled) => {
                        termination = TerminationReason::Cancelled;
                        break;
                    }
                    Err(err) => {
                        return Err(Error::EvaluationFailed {
                            message: format!("cluster job failed: {err}"),
                        });
                    }
                }
            }

            let ordered_evals: Vec<TrialEvaluation> = wave_evals.into_iter().flatten().collect();
            let count = ordered_evals.len();
            solver.tell(&ordered_evals)?;
            stats.evaluations_completed += count;
            waves += 1;

            if self.options.checkpoint_interval > 0
                && waves.is_multiple_of(self.options.checkpoint_interval)
                && let Ok(memo_json) = memo.to_json()
            {
                stats.checkpoints_emitted += 1;
                on_checkpoint(DistributedCheckpointBundle {
                    solver_checkpoint: solver.checkpoint(),
                    cas_memo_json: memo_json,
                    stats,
                });
            }
        }

        if solver.is_finished()
            && let Some(r) = solver.termination_reason()
        {
            termination = r;
        }

        if self.options.checkpoint_interval > 0
            && let Ok(memo_json) = memo.to_json()
        {
            stats.checkpoints_emitted += 1;
            on_checkpoint(DistributedCheckpointBundle {
                solver_checkpoint: solver.checkpoint(),
                cas_memo_json: memo_json,
                stats,
            });
        }

        Ok(DistributedRunReport {
            best: solver.best(),
            stats,
            termination,
        })
    }

    /// Drive any [`AskTellSolver`] (Bayesian optimization, `ActiveHighSigmaEstimator`
    /// `6σ` active learning, DE, CMA-ES) as a dynamic content-addressed adaptive
    /// DAG across TLS 1.3 mTLS [`PullCoordinator`] workers via
    /// [`DagExecutor::execute_adaptive_pull`].
    ///
    /// Each candidate wave is encoded as [`DagNode`]s compatible with
    /// [`make_candidate_worker_handler`], content-addressed and memoized in
    /// `executor`'s [`cauldrun_cluster::TaskReceiptCache`], routed with
    /// `options.routing` (including [`WorkloadAffinity`], cost-tier policy, and
    /// straggler speculation), and governed by `ctx` via
    /// [`ClusterCancelToken::from_execution_context`]. After every completed
    /// wave, the controller feeds canonical evaluations back via `solver.tell`,
    /// dynamically appends the next round via [`AdaptiveDagAction::AppendNodes`],
    /// and terminates cleanly via [`AdaptiveDagAction::Complete`] or
    /// [`AdaptiveDagAction::EarlyExit`].
    ///
    /// # Errors
    ///
    /// Rejects invalid batch sizes or `max_rounds == 0`, and propagates solver,
    /// CAS, or fatal cluster DAG errors.
    #[allow(clippy::too_many_arguments)]
    pub fn run_adaptive_dag_pull<S>(
        &self,
        solver: &mut S,
        executor: &DagExecutor,
        coordinator: &PullCoordinator,
        policies: &[ArtifactPolicy],
        budget: EvalBudget,
        max_rounds: usize,
        ctx: &ExecutionContext,
    ) -> Result<DistributedAdaptiveDagReport>
    where
        S: AskTellSolver,
    {
        self.run_adaptive_dag_inner(
            solver,
            executor,
            policies,
            budget,
            max_rounds,
            ctx,
            |initial_dag, cancel, controller| {
                executor.execute_adaptive_pull(
                    initial_dag,
                    coordinator,
                    &self.options.routing,
                    max_rounds,
                    cancel,
                    controller,
                )
            },
        )
    }

    /// Drive any [`AskTellSolver`] as a dynamic content-addressed adaptive DAG
    /// locally over [`DagExecutor::execute_adaptive_local`], sharing the exact
    /// same `DagNode` action keys and CAS memoization layout as
    /// [`Self::run_adaptive_dag_pull`].
    ///
    /// # Errors
    ///
    /// Rejects invalid batch sizes or `max_rounds == 0`, and propagates solver,
    /// CAS, or DAG execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn run_adaptive_dag_local<S, F>(
        &self,
        solver: &mut S,
        executor: &DagExecutor,
        policies: &[ArtifactPolicy],
        budget: EvalBudget,
        max_rounds: usize,
        ctx: &ExecutionContext,
        evaluate: F,
    ) -> Result<DistributedAdaptiveDagReport>
    where
        S: AskTellSolver,
        F: Fn(&Candidate) -> TrialEvaluation + Sync,
    {
        let runner = |node: &DagNode,
                      _inputs: &[BlobDigest],
                      store: &dyn BlobStoreBackend|
         -> core::result::Result<DagNodeOutput, ClusterError> {
            let req: CandidateWireRequest =
                serde_json::from_slice(&node.params).map_err(|err| ClusterError::Protocol {
                    message: format!("failed to decode CandidateWireRequest: {err}"),
                })?;
            let eval = evaluate(&req.candidate);
            let bytes =
                serde_json::to_vec(&EvalWireResponse { evaluation: eval }).map_err(|err| {
                    ClusterError::Protocol {
                        message: format!("failed to encode EvalWireResponse: {err}"),
                    }
                })?;
            let digest = BlobDigest::compute(&bytes);
            store.put_verified(digest, bytes)?;

            Ok(DagNodeOutput {
                output_blobs: vec![digest],
                metadata: Vec::new(),
            })
        };

        self.run_adaptive_dag_inner(
            solver,
            executor,
            policies,
            budget,
            max_rounds,
            ctx,
            |initial_dag, cancel, controller| {
                executor.execute_adaptive_local(initial_dag, max_rounds, cancel, runner, controller)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_adaptive_dag_inner<S, RunDag>(
        &self,
        solver: &mut S,
        executor: &DagExecutor,
        policies: &[ArtifactPolicy],
        budget: EvalBudget,
        max_rounds: usize,
        ctx: &ExecutionContext,
        run_dag: RunDag,
    ) -> Result<DistributedAdaptiveDagReport>
    where
        S: AskTellSolver,
        RunDag: FnOnce(
            &DagSpec,
            &ClusterCancelToken,
            &mut dyn FnMut(
                &AdaptiveWaveSnapshot<'_>,
            ) -> core::result::Result<AdaptiveDagAction, ClusterError>,
        ) -> core::result::Result<AdaptiveDagReport, ClusterError>,
    {
        if self.options.max_in_flight == 0 || self.options.min_tell_batch == 0 {
            return Err(Error::InvalidParameter(
                "max_in_flight and min_tell_batch must be >= 1",
            ));
        }

        if max_rounds == 0 {
            return Err(Error::InvalidParameter(
                "adaptive DAG max_rounds must be >= 1",
            ));
        }

        let empty_report = || AdaptiveDagReport {
            receipts: std::collections::BTreeMap::new(),
            cache_hits: 0,
            executed_nodes: 0,
            skipped_nodes: Vec::new(),
            early_exit_reason: None,
            rounds_executed: 0,
            appended_nodes: 0,
        };

        if ctx.check_checkpoint().is_err() {
            return Ok(DistributedAdaptiveDagReport {
                best: solver.best(),
                dag_report: empty_report(),
                evaluations_completed: 0,
                termination: TerminationReason::Cancelled,
            });
        }

        if solver.is_finished() {
            return Ok(DistributedAdaptiveDagReport {
                best: solver.best(),
                dag_report: empty_report(),
                evaluations_completed: 0,
                termination: solver
                    .termination_reason()
                    .unwrap_or(TerminationReason::Converged),
            });
        }

        if budget.is_exhausted(
            solver.evaluations(),
            solver.iterations(),
            solver.total_cost(),
        ) {
            return Ok(DistributedAdaptiveDagReport {
                best: solver.best(),
                dag_report: empty_report(),
                evaluations_completed: 0,
                termination: TerminationReason::BudgetExhausted,
            });
        }

        if let Some(best) = solver.best()
            && budget.target_reached(best.feasible, best.scalar_value())
        {
            return Ok(DistributedAdaptiveDagReport {
                best: Some(best),
                dag_report: empty_report(),
                evaluations_completed: 0,
                termination: TerminationReason::TargetReached,
            });
        }

        for (&digest, bytes) in &self.shared_blobs {
            executor
                .cas()
                .put_verified(digest, bytes.to_vec())
                .map_err(|err| Error::EvaluationFailed {
                    message: format!("failed to persist shared blob into DAG CAS: {err}"),
                })?;
        }

        let tool_digest = self.compute_problem_digest();
        let batch_width = self.options.max_in_flight.max(self.options.min_tell_batch);

        let mut shared_digests: Vec<BlobDigest> = self.shared_blobs.keys().copied().collect();
        shared_digests.sort();

        let next_ask_count = |solver: &S| -> usize {
            let remaining = budget
                .max_evaluations
                .map(|lim| lim.saturating_sub(solver.evaluations()));
            remaining.map_or(batch_width, |rem| batch_width.min(rem))
        };

        let init_ask = next_ask_count(solver);

        if init_ask == 0 {
            return Ok(DistributedAdaptiveDagReport {
                best: solver.best(),
                dag_report: empty_report(),
                evaluations_completed: 0,
                termination: TerminationReason::BudgetExhausted,
            });
        }

        let init_cands = solver.ask(init_ask)?;

        if init_cands.is_empty() {
            return Ok(DistributedAdaptiveDagReport {
                best: solver.best(),
                dag_report: empty_report(),
                evaluations_completed: 0,
                termination: solver
                    .termination_reason()
                    .unwrap_or(TerminationReason::Converged),
            });
        }

        let (init_nodes, mut current_wave_order) =
            build_adaptive_wave_nodes(0, &init_cands, tool_digest, &shared_digests, policies)?;
        let initial_dag = DagSpec::new(init_nodes);
        let cancel = ClusterCancelToken::from_execution_context(ctx);

        let mut evaluations_completed = 0_usize;
        let mut termination = TerminationReason::BudgetExhausted;
        let mut solver_error: Option<Error> = None;

        let mut controller = |snap: &AdaptiveWaveSnapshot<'_>|
         -> core::result::Result<AdaptiveDagAction, ClusterError> {
            let mut ordered_evals = Vec::with_capacity(current_wave_order.len());

            for (node_id, cand_id) in &current_wave_order {
                let raw = snap.read_node_output(node_id, 0)?.ok_or_else(|| {
                    ClusterError::Protocol {
                        message: format!("missing CAS output for adaptive wave node `{node_id}`"),
                    }
                })?;

                let mut wire: EvalWireResponse =
                    serde_json::from_slice(&raw).map_err(|err| ClusterError::Protocol {
                        message: format!(
                            "failed to decode EvalWireResponse for `{node_id}`: {err}"
                        ),
                    })?;
                wire.evaluation.id = *cand_id;
                ordered_evals.push(wire.evaluation);
            }

            if let Err(err) = solver.tell(&ordered_evals) {
                solver_error = Some(err);
                return Err(ClusterError::Protocol {
                    message: "solver.tell failed during adaptive DAG round".into(),
                });
            }

            evaluations_completed += ordered_evals.len();

            if solver.is_finished() {
                termination = solver
                    .termination_reason()
                    .unwrap_or(TerminationReason::Converged);
                return Ok(AdaptiveDagAction::Complete);
            }

            if ctx.check_checkpoint().is_err() {
                termination = TerminationReason::Cancelled;
                return Ok(AdaptiveDagAction::EarlyExit {
                    reason: String::from("execution context cancelled or deadline expired"),
                });
            }

            if let Some(best) = solver.best()
                && budget.target_reached(best.feasible, best.scalar_value())
            {
                termination = TerminationReason::TargetReached;
                return Ok(AdaptiveDagAction::EarlyExit {
                    reason: format!(
                        "target objective reached (best = {:.6e})",
                        best.scalar_value()
                    ),
                });
            }

            if budget.is_exhausted(
                solver.evaluations(),
                solver.iterations(),
                solver.total_cost(),
            ) || snap.round + 1 >= max_rounds
            {
                termination = TerminationReason::BudgetExhausted;
                return Ok(AdaptiveDagAction::Complete);
            }

            let ask_count = next_ask_count(solver);

            if ask_count == 0 {
                termination = TerminationReason::BudgetExhausted;
                return Ok(AdaptiveDagAction::Complete);
            }

            let next_cands = match solver.ask(ask_count) {
                Ok(cands) => cands,
                Err(err) => {
                    solver_error = Some(err);
                    return Err(ClusterError::Protocol {
                        message: "solver.ask failed during adaptive DAG round".into(),
                    });
                }
            };

            if next_cands.is_empty() {
                termination = solver
                    .termination_reason()
                    .unwrap_or(TerminationReason::Converged);
                return Ok(AdaptiveDagAction::Complete);
            }

            let (next_nodes, next_order) = match build_adaptive_wave_nodes(
                snap.round + 1,
                &next_cands,
                tool_digest,
                &shared_digests,
                policies,
            ) {
                Ok(built) => built,
                Err(err) => {
                    solver_error = Some(err);
                    return Err(ClusterError::Protocol {
                        message: "failed to encode adaptive DAG candidate wave".into(),
                    });
                }
            };

            current_wave_order = next_order;
            Ok(AdaptiveDagAction::AppendNodes(next_nodes))
        };

        let dag_res = run_dag(&initial_dag, &cancel, &mut controller);

        if let Some(err) = solver_error {
            return Err(err);
        }

        match dag_res {
            Ok(dag_report) => {
                if solver.is_finished()
                    && let Some(r) = solver.termination_reason()
                {
                    termination = r;
                }

                Ok(DistributedAdaptiveDagReport {
                    best: solver.best(),
                    dag_report,
                    evaluations_completed,
                    termination,
                })
            }
            Err(ClusterError::Cancelled) => Ok(DistributedAdaptiveDagReport {
                best: solver.best(),
                dag_report: empty_report(),
                evaluations_completed,
                termination: TerminationReason::Cancelled,
            }),
            Err(err) => Err(Error::EvaluationFailed {
                message: format!("adaptive cluster DAG failed: {err}"),
            }),
        }
    }

    fn compute_problem_digest(&self) -> BlobDigest {
        let mut buf = Vec::with_capacity(64 + self.options.problem_tag.len());
        buf.extend_from_slice(self.options.problem_tag.as_bytes());
        let mut keys: Vec<BlobDigest> = self.shared_blobs.keys().copied().collect();
        keys.sort();

        for k in keys {
            buf.extend_from_slice(k.as_bytes());
        }

        BlobDigest::compute(&buf)
    }
}

type AdaptiveWaveNodes = (Vec<DagNode>, Vec<(String, u64)>);

fn build_adaptive_wave_nodes(
    round_idx: usize,
    candidates: &[Candidate],
    tool_digest: BlobDigest,
    shared_digests: &[BlobDigest],
    policies: &[ArtifactPolicy],
) -> Result<AdaptiveWaveNodes> {
    let mut nodes = Vec::with_capacity(candidates.len());
    let mut order = Vec::with_capacity(candidates.len());

    for cand in candidates {
        let node_id = format!("r{round_idx}_c{}", cand.id);
        let payload = serde_json::to_vec(&CandidateWireRequest {
            candidate: cand.clone(),
        })
        .map_err(|_| Error::InvalidCheckpoint("failed to serialize adaptive DAG candidate"))?;

        let node = DagNode::new(node_id.clone(), tool_digest)
            .with_inputs(shared_digests.to_vec())
            .with_params(payload)
            .with_policies(policies.to_vec());

        nodes.push(node);
        order.push((node_id, cand.id));
    }

    Ok((nodes, order))
}
