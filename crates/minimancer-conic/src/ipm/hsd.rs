//! Homogeneous Self-Dual (HSD) Mehrotra predictor–corrector interior-point
//! workspace with zero warm-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{Error, Result, StopSignal};

use super::{
    ConicIpOptions, ConicIpProblem, ConicIpResult, ConicIpStatus, ConicIpStepSummary,
    validate_options,
};
use crate::cones::chordal::ChordalDecomposition;
use crate::cones::exp::ExpConeState;
use crate::cones::{ConeRuntime, soc_shift_to_cone, soc_step_length};
use crate::csc::CscMatrix;
use crate::kkt::QuasiDefiniteKktSolver;
use crate::ruiz::RuizScaling;

/// Pre-computed KKT slot indices for a single cone block's `-H` stamping.
enum ConeKktSlots {
    Zero,
    Nonnegative,
    SecondOrder {
        /// Slots at `(u_row, n + off + i)` for `i in 0..dim`.
        u_slots: Vec<usize>,
        /// Slots at `(v_row, n + off + i)` for `i in 1..dim`.
        v_slots: Vec<usize>,
        u_diag_slot: Option<usize>,
        v_diag_slot: Option<usize>,
    },
    PsdTriangle {
        /// Lower-triangular slots `(row_k, col_k, slot)` for `0 <= col_k <= row_k < dim`.
        slots: Vec<(usize, usize, usize)>,
    },
    Exponential {
        /// Fixed 6 lower-triangular slots for the 3x3 block:
        /// `(0,0), (1,0), (1,1), (2,0), (2,1), (2,2)`.
        slots: [usize; 6],
    },
}

/// Reusable, pre-analyzed Clarabel-class Homogeneous Self-Dual conic
/// interior-point workspace executing all inner IPM iterations with
/// **zero heap allocations**.
pub struct ConicIpWorkspace {
    /// Original primal dimension (may differ from internal `n` when chordal decomposition is active).
    orig_n: usize,
    /// Active internal problem dimensions (after optional chordal decomposition).
    n: usize,
    m: usize,
    degree: usize,
    options: ConicIpOptions,
    chordal: Option<ChordalDecomposition>,
    /// Cone-invariant Ruiz equilibration.
    scaling: RuizScaling,
    p_scaled: CscMatrix,
    q_scaled: Vec<f64>,
    a_scaled: CscMatrix,
    b_scaled: Vec<f64>,
    /// Cone runtime workspaces (including pre-warmed PSD eigensolvers & SOC/Exp state).
    cones: Vec<ConeRuntime>,
    cone_kkt_slots: Vec<ConeKktSlots>,
    /// Single cached quasi-definite sparse KKT solver.
    kkt: QuasiDefiniteKktSolver,
    p_kkt_slots: Vec<usize>,
    a_kkt_slots: Vec<usize>,
    kkt_diag_slots: Vec<usize>,
    /// Homogeneous primal-dual iterate `(x, s, z, tau, kappa)` in scaled coordinates.
    x_bar: Vec<f64>,
    s_bar: Vec<f64>,
    z_bar: Vec<f64>,
    tau: f64,
    kappa: f64,
    /// Unscaled active-problem solution buffers (zero alloc).
    x_int_out: Vec<f64>,
    s_int_out: Vec<f64>,
    z_int_out: Vec<f64>,
    /// Unscaled original-problem solution buffers (only distinct when chordal active).
    x_orig_out: Vec<f64>,
    s_orig_out: Vec<f64>,
    z_orig_out: Vec<f64>,
    /// Pre-allocated per-iteration residual and Newton step buffers (0 warm allocs!).
    rx: Vec<f64>,
    rz: Vec<f64>,
    r_tau: f64,
    px: Vec<f64>,
    ax: Vec<f64>,
    atz: Vec<f64>,
    xi: Vec<f64>,
    p_xi: Vec<f64>,
    gx: Vec<f64>,
    /// 2-RHS KKT buffers: `(dx2, dz2)` solved once per iteration; `(dx1, dz1)` per predictor/corrector.
    dx2: Vec<f64>,
    dz2: Vec<f64>,
    dx1: Vec<f64>,
    dz1: Vec<f64>,
    /// Affine predictor direction.
    dx_aff: Vec<f64>,
    ds_aff: Vec<f64>,
    dz_aff: Vec<f64>,
    dtau_aff: f64,
    dkappa_aff: f64,
    /// Combined corrector direction.
    dx_comb: Vec<f64>,
    ds_comb: Vec<f64>,
    dz_comb: Vec<f64>,
    dtau_comb: f64,
    dkappa_comb: f64,
    /// RHS & iterative refinement scratch buffers.
    ds_rhs: Vec<f64>,
    kkt_rhs: Vec<f64>,
    ir_sol_x: Vec<f64>,
    ir_sol_z: Vec<f64>,
    ir_prev_x: Vec<f64>,
    ir_prev_z: Vec<f64>,
    ir_res_x: Vec<f64>,
    ir_res_z: Vec<f64>,
    ir_hz: Vec<f64>,
    ir_px: Vec<f64>,
    ir_ax: Vec<f64>,
    ir_atz: Vec<f64>,
    /// Current diagnostics.
    primal_objective: f64,
    dual_objective: f64,
    primal_residual: f64,
    dual_residual: f64,
    gap_abs: f64,
    gap_rel: f64,
    iterations: usize,
    status: ConicIpStatus,
    initialized: bool,
}

impl ConicIpWorkspace {
    /// Analyze the conic structure, optionally apply chordal clique
    /// decomposition on sparse PSD cones, run cone-invariant Ruiz equilibration,
    /// analyze and pre-warm the sparse KKT factorization, and initialize an
    /// interior starting point.
    ///
    /// After construction, [`Self::step`] and [`Self::solve_in_place`] execute
    /// with **zero heap allocations** (unless chordal reconstruction allocates
    /// on final exit in [`Self::solve`]).
    ///
    /// # Errors
    ///
    /// Rejects invalid options or KKT symbolic analysis / factorization failures.
    #[allow(clippy::too_many_lines)]
    pub fn new(problem: &ConicIpProblem, options: ConicIpOptions) -> Result<Self> {
        validate_options(&options)?;

        let orig_n = problem.q.len();
        let orig_m = problem.b.len();

        // Optional automatic chordal clique decomposition for sparse SDPs.
        let chordal = if options.chordal_decomposition {
            ChordalDecomposition::try_decompose(problem, options.chordal_min_dim)?
        } else {
            None
        };

        let active = match &chordal {
            Some(cd) => &cd.decomposed_problem,
            None => problem,
        };

        let n = active.q.len();
        let m = active.b.len();

        let mut p_scaled = active.p.clone();
        let mut q_scaled = active.q.clone();
        let mut a_scaled = active.a.clone();
        let mut b_scaled = active.b.clone();

        let mut scaling = RuizScaling::identity(n, m);
        scaling.equilibrate_conic(
            &mut p_scaled,
            &mut q_scaled,
            &mut a_scaled,
            &mut b_scaled,
            &active.cones,
            options.scaling_iters,
        );

        // Construct cone runtime states and assign extra KKT rows for SOC Vandenberghe expansions.
        let mut next_extra = n + m;
        let mut cones = Vec::with_capacity(active.cones.len());
        let mut row_off = 0_usize;
        let mut degree = 0_usize;

        for &spec in &active.cones {
            let rt = ConeRuntime::new(spec, row_off, &mut next_extra)?;
            degree += rt.degree();
            row_off += rt.dim();
            cones.push(rt);
        }

        let kkt_dim = next_extra;

        // Build lower-triangular KKT column sparsity lists.
        let mut col_rows: Vec<Vec<usize>> = (0..kkt_dim).map(|c| vec![c]).collect();

        // Upper-triangular P (r <= c) -> lower-triangular KKT (row = c, col = r).
        for c in 0..n {
            for &r in &p_scaled.row_idx()[p_scaled.col_ptr()[c]..p_scaled.col_ptr()[c + 1]] {
                col_rows[r].push(c);
            }
        }

        // A (row = i, col = j) -> lower-triangular KKT (row = n + i, col = j).
        for (j, col) in col_rows.iter_mut().enumerate().take(n) {
            for &i in &a_scaled.row_idx()[a_scaled.col_ptr()[j]..a_scaled.col_ptr()[j + 1]] {
                col.push(n + i);
            }
        }

        // Cone -H blocks and SOC Vandenberghe coupling columns.
        let mut pos_diag_mask = vec![false; kkt_dim];

        for flag in pos_diag_mask.iter_mut().take(n) {
            *flag = true;
        }

        for cone in &cones {
            match cone {
                ConeRuntime::Zero { .. } | ConeRuntime::Nonnegative { .. } => {}
                ConeRuntime::SecondOrder {
                    offset,
                    dim,
                    extra_u_idx,
                    extra_v_idx,
                    ..
                } => {
                    if let (Some(u_row), Some(v_row)) = (*extra_u_idx, *extra_v_idx) {
                        pos_diag_mask[u_row] = true;
                        pos_diag_mask[v_row] = false;

                        for i in 0..*dim {
                            col_rows[n + *offset + i].push(u_row);
                        }

                        for i in 1..*dim {
                            col_rows[n + *offset + i].push(v_row);
                        }
                    }
                }
                ConeRuntime::PsdTriangle { offset, dim, .. } => {
                    for c in 0..*dim {
                        for r in (c + 1)..*dim {
                            col_rows[n + *offset + c].push(n + *offset + r);
                        }
                    }
                }
                ConeRuntime::Exponential { offset, .. } => {
                    col_rows[n + *offset].push(n + *offset + 1);
                    col_rows[n + *offset].push(n + *offset + 2);
                    col_rows[n + *offset + 1].push(n + *offset + 2);
                }
            }
        }

        for rows in &mut col_rows {
            rows.sort_unstable();
            rows.dedup();
        }

        let kkt = QuasiDefiniteKktSolver::analyze(kkt_dim, &col_rows, &pos_diag_mask)?;
        let kkt_diag_slots = kkt.diag_slots().to_vec();

        // Pre-compute flat KKT slots for P, A, and cone blocks.
        let mut p_kkt_slots = Vec::with_capacity(p_scaled.nnz());

        for c in 0..n {
            for &r in &p_scaled.row_idx()[p_scaled.col_ptr()[c]..p_scaled.col_ptr()[c + 1]] {
                let slot = kkt
                    .find_slot(c, r)
                    .ok_or(Error::LinearAlgebra("missing P slot in conic KKT"))?;
                p_kkt_slots.push(slot);
            }
        }

        let mut a_kkt_slots = Vec::with_capacity(a_scaled.nnz());

        for j in 0..n {
            for &i in &a_scaled.row_idx()[a_scaled.col_ptr()[j]..a_scaled.col_ptr()[j + 1]] {
                let slot = kkt
                    .find_slot(n + i, j)
                    .ok_or(Error::LinearAlgebra("missing A slot in conic KKT"))?;
                a_kkt_slots.push(slot);
            }
        }

        let mut cone_kkt_slots = Vec::with_capacity(cones.len());

        for cone in &cones {
            let cs = match cone {
                ConeRuntime::Zero { .. } => ConeKktSlots::Zero,
                ConeRuntime::Nonnegative { .. } => ConeKktSlots::Nonnegative,
                ConeRuntime::SecondOrder {
                    offset,
                    dim,
                    extra_u_idx,
                    extra_v_idx,
                    ..
                } => {
                    if let (Some(u_row), Some(v_row)) = (*extra_u_idx, *extra_v_idx) {
                        let mut u_slots = Vec::with_capacity(*dim);
                        let mut v_slots = Vec::with_capacity(dim.saturating_sub(1));

                        for i in 0..*dim {
                            let s = kkt
                                .find_slot(u_row, n + *offset + i)
                                .ok_or(Error::LinearAlgebra("missing SOC u slot"))?;
                            u_slots.push(s);
                        }

                        for i in 1..*dim {
                            let s = kkt
                                .find_slot(v_row, n + *offset + i)
                                .ok_or(Error::LinearAlgebra("missing SOC v slot"))?;
                            v_slots.push(s);
                        }

                        ConeKktSlots::SecondOrder {
                            u_slots,
                            v_slots,
                            u_diag_slot: Some(kkt_diag_slots[u_row]),
                            v_diag_slot: Some(kkt_diag_slots[v_row]),
                        }
                    } else {
                        ConeKktSlots::SecondOrder {
                            u_slots: Vec::new(),
                            v_slots: Vec::new(),
                            u_diag_slot: None,
                            v_diag_slot: None,
                        }
                    }
                }
                ConeRuntime::PsdTriangle { offset, dim, .. } => {
                    let mut slots = Vec::with_capacity((*dim * (*dim + 1)) / 2);

                    for c in 0..*dim {
                        for r in c..*dim {
                            let s = kkt
                                .find_slot(n + *offset + r, n + *offset + c)
                                .ok_or(Error::LinearAlgebra("missing PSD KKT slot"))?;
                            slots.push((r, c, s));
                        }
                    }

                    ConeKktSlots::PsdTriangle { slots }
                }
                ConeRuntime::Exponential { offset, .. } => {
                    let b = n + *offset;
                    let s00 = kkt
                        .find_slot(b, b)
                        .ok_or(Error::LinearAlgebra("missing Exp KKT slot"))?;
                    let s10 = kkt
                        .find_slot(b + 1, b)
                        .ok_or(Error::LinearAlgebra("missing Exp KKT slot"))?;
                    let s11 = kkt
                        .find_slot(b + 1, b + 1)
                        .ok_or(Error::LinearAlgebra("missing Exp KKT slot"))?;
                    let s20 = kkt
                        .find_slot(b + 2, b)
                        .ok_or(Error::LinearAlgebra("missing Exp KKT slot"))?;
                    let s21 = kkt
                        .find_slot(b + 2, b + 1)
                        .ok_or(Error::LinearAlgebra("missing Exp KKT slot"))?;
                    let s22 = kkt
                        .find_slot(b + 2, b + 2)
                        .ok_or(Error::LinearAlgebra("missing Exp KKT slot"))?;

                    ConeKktSlots::Exponential {
                        slots: [s00, s10, s11, s20, s21, s22],
                    }
                }
            };
            cone_kkt_slots.push(cs);
        }

        let mut ws = Self {
            orig_n,
            n,
            m,
            degree,
            options,
            chordal,
            scaling,
            p_scaled,
            q_scaled,
            a_scaled,
            b_scaled,
            cones,
            cone_kkt_slots,
            kkt,
            p_kkt_slots,
            a_kkt_slots,
            kkt_diag_slots,
            x_bar: vec![0.0; n],
            s_bar: vec![0.0; m],
            z_bar: vec![0.0; m],
            tau: 1.0,
            kappa: 1.0,
            x_int_out: vec![0.0; n],
            s_int_out: vec![0.0; m],
            z_int_out: vec![0.0; m],
            x_orig_out: vec![0.0; orig_n],
            s_orig_out: vec![0.0; orig_m],
            z_orig_out: vec![0.0; orig_m],
            rx: vec![0.0; n],
            rz: vec![0.0; m],
            r_tau: 0.0,
            px: vec![0.0; n],
            ax: vec![0.0; m],
            atz: vec![0.0; n],
            xi: vec![0.0; n],
            p_xi: vec![0.0; n],
            gx: vec![0.0; n],
            dx2: vec![0.0; n],
            dz2: vec![0.0; m],
            dx1: vec![0.0; n],
            dz1: vec![0.0; m],
            dx_aff: vec![0.0; n],
            ds_aff: vec![0.0; m],
            dz_aff: vec![0.0; m],
            dtau_aff: 0.0,
            dkappa_aff: 0.0,
            dx_comb: vec![0.0; n],
            ds_comb: vec![0.0; m],
            dz_comb: vec![0.0; m],
            dtau_comb: 0.0,
            dkappa_comb: 0.0,
            ds_rhs: vec![0.0; m],
            kkt_rhs: vec![0.0; kkt_dim],
            ir_sol_x: vec![0.0; n],
            ir_sol_z: vec![0.0; m],
            ir_prev_x: vec![0.0; n],
            ir_prev_z: vec![0.0; m],
            ir_res_x: vec![0.0; n],
            ir_res_z: vec![0.0; m],
            ir_hz: vec![0.0; m],
            ir_px: vec![0.0; n],
            ir_ax: vec![0.0; m],
            ir_atz: vec![0.0; n],
            primal_objective: 0.0,
            dual_objective: 0.0,
            primal_residual: f64::INFINITY,
            dual_residual: f64::INFINITY,
            gap_abs: f64::INFINITY,
            gap_rel: f64::INFINITY,
            iterations: 0,
            status: ConicIpStatus::MaxIterations,
            initialized: false,
        };

        ws.initialize_interior()?;

        // Pre-warm cone scaling and KKT numeric factor buffers once on the actual
        // unregularized saddle-point structure (0.0 on Zero-cone rows, real -H on all
        // other cones) so any Bunch-Kaufman pivot storage needed near convergence is
        // allocated once during setup and warm inner iterations perform ZERO heap allocs.
        let _ = ws.update_cone_scalings();
        let _ = ws.prewarm_kkt_saddle();

        Ok(ws)
    }

    /// Update linear objective vector `q` in place with **zero heap allocations**
    /// and reset to a fresh interior starting point (only supported when chordal
    /// decomposition did not augment `n`, or updates original `q[..orig_n]` cleanly).
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-finite values, or initialization failure.
    pub fn update_q(&mut self, q: &[f64]) -> Result<()> {
        if q.len() != self.orig_n {
            return Err(Error::DimensionMismatch {
                expected: self.orig_n,
                actual: q.len(),
            });
        }

        let c_scale = self.scaling.c;
        self.q_scaled.fill(0.0);

        for (j, &qj) in q.iter().enumerate() {
            if !qj.is_finite() {
                return Err(Error::NonFinite);
            }

            self.q_scaled[j] = c_scale * self.scaling.d[j] * qj;
        }

        self.initialized = false;
        self.initialize_interior()
    }

    /// Update right-hand side vector `b` in place with **zero heap allocations**
    /// and reset to a fresh interior starting point.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches, non-finite values, chordal-decomposed problems,
    /// or initialization failure.
    pub fn update_b(&mut self, b: &[f64]) -> Result<()> {
        if self.chordal.is_some() {
            return Err(Error::NotSupported(
                "update_b is not supported when chordal decomposition is active",
            ));
        }

        if b.len() != self.m {
            return Err(Error::DimensionMismatch {
                expected: self.m,
                actual: b.len(),
            });
        }

        for (i, &bi) in b.iter().enumerate() {
            if !bi.is_finite() {
                return Err(Error::NonFinite);
            }

            self.b_scaled[i] = self.scaling.e[i] * bi;
        }

        self.initialized = false;
        self.initialize_interior()
    }

    /// Reset to the canonical strictly-interior starting point with **zero heap
    /// allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] if the initial identity-scaled KKT solve fails.
    pub fn initialize_interior(&mut self) -> Result<()> {
        let n = self.n;
        let m = self.m;
        let reg = self.options.static_reg_constant.max(1e-8);

        // Stamp identity scaling (H = I on non-zero cones, 0 on Zero cones).
        self.kkt.clear_values();
        let vals = self.kkt.values_mut();

        for (k, &slot) in self.p_kkt_slots.iter().enumerate() {
            vals[slot] += self.p_scaled.values()[k];
        }

        for i in 0..n {
            vals[self.kkt_diag_slots[i]] += reg;
        }

        for (k, &slot) in self.a_kkt_slots.iter().enumerate() {
            vals[slot] += self.a_scaled.values()[k];
        }

        for (cone, cs) in self.cones.iter().zip(self.cone_kkt_slots.iter()) {
            match (cone, cs) {
                (ConeRuntime::Zero { offset, dim }, _) => {
                    for i in 0..*dim {
                        vals[self.kkt_diag_slots[n + *offset + i]] = -reg;
                    }
                }
                (ConeRuntime::Nonnegative { offset, dim }, _) => {
                    for i in 0..*dim {
                        vals[self.kkt_diag_slots[n + *offset + i]] = -(1.0 + reg);
                    }
                }
                (
                    ConeRuntime::SecondOrder { offset, dim, .. },
                    ConeKktSlots::SecondOrder {
                        u_diag_slot,
                        v_diag_slot,
                        ..
                    },
                ) => {
                    for i in 0..*dim {
                        vals[self.kkt_diag_slots[n + *offset + i]] = -(1.0 + reg);
                    }

                    if let Some(u_d) = *u_diag_slot {
                        vals[u_d] = 1.0;
                    }

                    if let Some(v_d) = *v_diag_slot {
                        vals[v_d] = -1.0;
                    }
                }
                (ConeRuntime::PsdTriangle { offset, dim, .. }, _) => {
                    for i in 0..*dim {
                        vals[self.kkt_diag_slots[n + *offset + i]] = -(1.0 + reg);
                    }
                }
                (ConeRuntime::Exponential { offset, .. }, _) => {
                    for i in 0..3 {
                        vals[self.kkt_diag_slots[n + *offset + i]] = -(1.0 + reg);
                    }
                }
                _ => {}
            }
        }

        let init_solve_ok = if self.kkt.factor(true).is_ok() {
            self.kkt_rhs.fill(0.0);

            for j in 0..n {
                self.kkt_rhs[j] = -self.q_scaled[j];
            }

            for i in 0..m {
                self.kkt_rhs[n + i] = self.b_scaled[i];
            }

            self.kkt.solve_in_place(&mut self.kkt_rhs).is_ok()
                && self.kkt_rhs.iter().all(|v| v.is_finite())
        } else {
            false
        };

        if init_solve_ok {
            self.x_bar.copy_from_slice(&self.kkt_rhs[..n]);
            self.z_bar.copy_from_slice(&self.kkt_rhs[n..(n + m)]);

            for i in 0..m {
                self.s_bar[i] = -self.z_bar[i];
            }
        } else {
            self.x_bar.fill(0.0);
            self.s_bar.fill(0.0);
            self.z_bar.fill(0.0);
        }

        // Shift (s_bar, z_bar) strictly into the interiors of K and K*.
        for cone in &mut self.cones {
            match cone {
                ConeRuntime::Zero { offset, dim } => {
                    self.s_bar[*offset..(*offset + *dim)].fill(0.0);
                }
                ConeRuntime::Nonnegative { offset, dim } => {
                    let s_sl = &mut self.s_bar[*offset..(*offset + *dim)];
                    let z_sl = &mut self.z_bar[*offset..(*offset + *dim)];
                    let min_s = s_sl.iter().fold(f64::INFINITY, |a, &v| a.min(v));
                    let min_z = z_sl.iter().fold(f64::INFINITY, |a, &v| a.min(v));

                    if min_s < 1.0 {
                        let shift = 1.0 - min_s;

                        for v in s_sl.iter_mut() {
                            *v += shift;
                        }
                    }

                    if min_z < 1.0 {
                        let shift = 1.0 - min_z;

                        for v in z_sl.iter_mut() {
                            *v += shift;
                        }
                    }
                }
                ConeRuntime::SecondOrder { offset, dim, .. } => {
                    soc_shift_to_cone(&mut self.s_bar[*offset..(*offset + *dim)]);
                    soc_shift_to_cone(&mut self.z_bar[*offset..(*offset + *dim)]);
                }
                ConeRuntime::PsdTriangle {
                    offset, dim, ws, ..
                } => {
                    ws.shift_to_cone(&mut self.s_bar[*offset..(*offset + *dim)]);
                    ws.shift_to_cone(&mut self.z_bar[*offset..(*offset + *dim)]);
                }
                ConeRuntime::Exponential { offset, .. } => {
                    ExpConeState::unit_initialization(
                        &mut self.s_bar[*offset..(*offset + 3)],
                        &mut self.z_bar[*offset..(*offset + 3)],
                    );
                }
            }
        }

        self.tau = 1.0;
        self.kappa = 1.0;
        self.iterations = 0;
        self.status = ConicIpStatus::MaxIterations;
        self.initialized = true;

        Ok(())
    }

    /// Execute a single Homogeneous Self-Dual Mehrotra predictor–corrector
    /// iteration with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LinearAlgebra`] if cone scaling or sparse KKT solve fails.
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self) -> Result<ConicIpStepSummary> {
        if !self.initialized {
            self.initialize_interior()?;
        }

        // 1. Evaluate residuals and check convergence / infeasibility certificates.
        let status_before = self.evaluate_residuals_and_status();
        let mu = self.compute_mu();

        if status_before != ConicIpStatus::MaxIterations {
            self.status = status_before;
            self.unscale_internal_solution(status_before);

            return Ok(ConicIpStepSummary {
                iteration: self.iterations,
                primal_residual: self.primal_residual,
                dual_residual: self.dual_residual,
                gap_abs: self.gap_abs,
                mu,
                step_length: 0.0,
                tau: self.tau,
                kappa: self.kappa,
                status: status_before,
            });
        }

        // 2. Update cone scalings (NT for Nonneg/SOC/PSD, Dahl-Andersen BFGS for Exp)
        //    and factor the single cached quasi-definite sparse KKT matrix.
        if self.update_cone_scalings().is_err() || self.stamp_and_factor_kkt(mu).is_err() {
            self.status = ConicIpStatus::NumericalError;
            self.unscale_internal_solution(self.status);

            return Ok(ConicIpStepSummary {
                iteration: self.iterations,
                primal_residual: self.primal_residual,
                dual_residual: self.dual_residual,
                gap_abs: self.gap_abs,
                mu,
                step_length: 0.0,
                tau: self.tau,
                kappa: self.kappa,
                status: ConicIpStatus::NumericalError,
            });
        }

        // 3. Precompute 2nd RHS solve K * [dx2; dz2] = [-q_bar; b_bar] ONCE per iteration.
        let n = self.n;
        let m = self.m;

        for j in 0..n {
            self.ir_res_x[j] = -self.q_scaled[j];
        }

        for i in 0..m {
            self.ir_res_z[i] = self.b_scaled[i];
        }

        self.solve_kkt_refined_from_ir_res()?;
        self.dx2.copy_from_slice(&self.ir_sol_x);
        self.dz2.copy_from_slice(&self.ir_sol_z);

        // Precompute xi = x / tau, P * xi, gx = 2 P xi + q, and positive tau denominator.
        let inv_tau = 1.0 / self.tau.max(1e-30);

        for j in 0..n {
            self.xi[j] = self.x_bar[j] * inv_tau;
        }

        self.p_scaled.sym_upper_mul_vec(&self.xi, &mut self.p_xi);
        let mut xi_p_xi = 0.0_f64;
        let mut gx_dx2 = 0.0_f64;

        for j in 0..n {
            xi_p_xi += self.xi[j] * self.p_xi[j];
            let gxj = 2.0 * self.p_xi[j] + self.q_scaled[j];
            self.gx[j] = gxj;
            gx_dx2 += gxj * self.dx2[j];
        }

        let mut b_dz2 = 0.0_f64;

        for i in 0..m {
            b_dz2 += self.b_scaled[i] * self.dz2[i];
        }

        let tau_denom = ((self.kappa * inv_tau) + xi_p_xi - gx_dx2 - b_dz2).max(1e-14);

        // 4. Affine (predictor) step: d_s = -s on non-zero cones, 0 on Zero cones.
        for j in 0..n {
            self.ir_res_x[j] = -self.rx[j];
        }

        for i in 0..m {
            self.ds_rhs[i] = -self.s_bar[i];
        }

        for cone in &self.cones {
            if let ConeRuntime::Zero { offset, dim } = *cone {
                self.ds_rhs[offset..(offset + dim)].fill(0.0);
            }
        }

        for i in 0..m {
            self.ir_res_z[i] = -self.rz[i] - self.ds_rhs[i];
        }

        self.solve_kkt_refined_from_ir_res()?;
        self.dx1.copy_from_slice(&self.ir_sol_x);
        self.dz1.copy_from_slice(&self.ir_sol_z);

        let d_tau_aff_rhs = -self.r_tau;
        let d_kappa_aff_rhs = -self.tau * self.kappa;
        let mut gx_dx1 = 0.0_f64;

        for j in 0..n {
            gx_dx1 += self.gx[j] * self.dx1[j];
        }

        let mut b_dz1 = 0.0_f64;

        for i in 0..m {
            b_dz1 += self.b_scaled[i] * self.dz1[i];
        }

        self.dtau_aff = (d_kappa_aff_rhs * inv_tau - d_tau_aff_rhs + gx_dx1 + b_dz1) / tau_denom;
        self.dkappa_aff = (d_kappa_aff_rhs - self.kappa * self.dtau_aff) * inv_tau;

        for j in 0..n {
            self.dx_aff[j] = self.dx1[j] + self.dtau_aff * self.dx2[j];
        }

        for i in 0..m {
            self.dz_aff[i] = self.dz1[i] + self.dtau_aff * self.dz2[i];
        }

        // ds_aff = ds_rhs - H * dz_aff (exact 0 on Zero cones).
        apply_h_cones(
            &mut self.cones,
            &self.s_bar,
            &self.z_bar,
            &self.dz_aff,
            &mut self.ir_hz,
        );

        for i in 0..m {
            self.ds_aff[i] = self.ds_rhs[i] - self.ir_hz[i];
        }

        for cone in &self.cones {
            if let ConeRuntime::Zero { offset, dim } = *cone {
                self.ds_aff[offset..(offset + dim)].fill(0.0);
            }
        }

        // 5. Affine step length and Mehrotra centering parameter sigma = (1 - alpha_aff)^3.
        let alpha_aff = self.compute_step_length(true);
        let sigma = (1.0 - alpha_aff).clamp(0.0, 1.0).powi(3).clamp(0.0, 0.999);
        let sigma_mu = sigma * mu;

        // 6. Combined (corrector) step reusing the SAME KKT factorization and (dx2, dz2).
        let one_minus_sigma = 1.0 - sigma;

        for j in 0..n {
            self.ir_res_x[j] = -one_minus_sigma * self.rx[j];
        }

        self.build_combined_ds_rhs(mu, sigma_mu, true);

        for i in 0..m {
            self.ir_res_z[i] = -one_minus_sigma * self.rz[i] - self.ds_rhs[i];
        }

        self.solve_kkt_refined_from_ir_res()?;
        self.dx1.copy_from_slice(&self.ir_sol_x);
        self.dz1.copy_from_slice(&self.ir_sol_z);

        // Quadratic HSD 2nd-order Mehrotra correction in d_tau (Clarabel Eq. 24).
        let mut quad_corr = 0.0_f64;

        if self.p_scaled.nnz() > 0 {
            for j in 0..n {
                self.ir_px[j] = self.dx_aff[j] - self.xi[j] * self.dtau_aff;
            }

            let raw_q = self.p_scaled.sym_upper_quad_form(&self.ir_px) * inv_tau;

            if raw_q.is_finite() {
                quad_corr = (one_minus_sigma * raw_q).clamp(-1e6, 1e6);
            }
        }

        let d_tau_comb_rhs = -one_minus_sigma * self.r_tau - quad_corr;
        let d_kappa_comb_rhs = -self.tau * self.kappa - self.dtau_aff * self.dkappa_aff + sigma_mu;

        let mut gx_dx1_c = 0.0_f64;

        for j in 0..n {
            gx_dx1_c += self.gx[j] * self.dx1[j];
        }

        let mut b_dz1_c = 0.0_f64;

        for i in 0..m {
            b_dz1_c += self.b_scaled[i] * self.dz1[i];
        }

        self.dtau_comb =
            (d_kappa_comb_rhs * inv_tau - d_tau_comb_rhs + gx_dx1_c + b_dz1_c) / tau_denom;
        self.dkappa_comb = (d_kappa_comb_rhs - self.kappa * self.dtau_comb) * inv_tau;

        for j in 0..n {
            self.dx_comb[j] = self.dx1[j] + self.dtau_comb * self.dx2[j];
        }

        for i in 0..m {
            self.dz_comb[i] = self.dz1[i] + self.dtau_comb * self.dz2[i];
        }

        apply_h_cones(
            &mut self.cones,
            &self.s_bar,
            &self.z_bar,
            &self.dz_comb,
            &mut self.ir_hz,
        );

        for i in 0..m {
            self.ds_comb[i] = self.ds_rhs[i] - self.ir_hz[i];
        }

        for cone in &self.cones {
            if let ConeRuntime::Zero { offset, dim } = *cone {
                self.ds_comb[offset..(offset + dim)].fill(0.0);
            }
        }

        // 7. Compute damped combined step length; if higher-order correction stalls near a
        //    curved cone boundary (e.g. Exponential cone), fall back cleanly to a pure
        //    centered Newton step reusing the exact same cached KKT factorization (0 allocs).
        let raw_alpha = self.compute_step_length(false);
        let mut alpha = (self.options.max_step_fraction * raw_alpha).clamp(0.0, 1.0);

        if alpha < 1e-4 {
            // Try pure centered step (sigma = 0.25, no higher-order terms) and keep whichever
            // direction yields a larger valid step length.
            let prev_alpha = alpha;
            let sigma_fb = 0.25_f64;
            let one_minus_fb = 1.0 - sigma_fb;
            let sigma_mu_fb = sigma_fb * mu;

            for j in 0..n {
                self.ir_res_x[j] = -one_minus_fb * self.rx[j];
            }

            self.build_combined_ds_rhs(mu, sigma_mu_fb, false);

            for i in 0..m {
                self.ir_res_z[i] = -one_minus_fb * self.rz[i] - self.ds_rhs[i];
            }

            if self.solve_kkt_refined_from_ir_res().is_ok() {
                self.dx1.copy_from_slice(&self.ir_sol_x);
                self.dz1.copy_from_slice(&self.ir_sol_z);

                let d_tau_fb = -one_minus_fb * self.r_tau;
                let d_kappa_fb = -self.tau * self.kappa + sigma_mu_fb;
                let mut gx_fb = 0.0_f64;

                for j in 0..n {
                    gx_fb += self.gx[j] * self.dx1[j];
                }

                let mut bz_fb = 0.0_f64;

                for i in 0..m {
                    bz_fb += self.b_scaled[i] * self.dz1[i];
                }

                let dtau_fb = (d_kappa_fb * inv_tau - d_tau_fb + gx_fb + bz_fb) / tau_denom;
                let dkappa_fb = (d_kappa_fb - self.kappa * dtau_fb) * inv_tau;

                // Evaluate candidate step length into ir_sol_x / ir_sol_z / ir_hz first?
                // Even simpler: compute directly into comb buffers; if worse than affine, use affine!
                self.dtau_comb = dtau_fb;
                self.dkappa_comb = dkappa_fb;

                for j in 0..n {
                    self.dx_comb[j] = self.dx1[j] + dtau_fb * self.dx2[j];
                }

                for i in 0..m {
                    self.dz_comb[i] = self.dz1[i] + dtau_fb * self.dz2[i];
                }

                apply_h_cones(
                    &mut self.cones,
                    &self.s_bar,
                    &self.z_bar,
                    &self.dz_comb,
                    &mut self.ir_hz,
                );

                for i in 0..m {
                    self.ds_comb[i] = self.ds_rhs[i] - self.ir_hz[i];
                }

                for cone in &self.cones {
                    if let ConeRuntime::Zero { offset, dim } = *cone {
                        self.ds_comb[offset..(offset + dim)].fill(0.0);
                    }
                }

                let fb_raw = self.compute_step_length(false);
                alpha = (self.options.max_step_fraction * fb_raw).clamp(0.0, 1.0);
            }

            // If pure centering also gave a tiny step while the affine step made progress, take damped affine step.
            let aff_damped = (self.options.max_step_fraction * alpha_aff).clamp(0.0, 1.0);

            if alpha < 1e-4 && aff_damped > alpha.max(prev_alpha) {
                self.dx_comb.copy_from_slice(&self.dx_aff);
                self.ds_comb.copy_from_slice(&self.ds_aff);
                self.dz_comb.copy_from_slice(&self.dz_aff);
                self.dtau_comb = self.dtau_aff;
                self.dkappa_comb = self.dkappa_aff;
                alpha = aff_damped;
            }
        }

        // Guard strict interior membership on nonlinear cones (Exp/PSD) against roundoff.
        for _ in 0..10 {
            if alpha <= 1e-14 {
                break;
            }

            if self.trial_step_is_interior(alpha) {
                break;
            }

            alpha *= 0.5;
        }

        if alpha <= 1e-14 || !alpha.is_finite() {
            let final_status = self.classify_inaccurate_or_error();
            self.status = final_status;
            self.unscale_internal_solution(final_status);

            return Ok(ConicIpStepSummary {
                iteration: self.iterations,
                primal_residual: self.primal_residual,
                dual_residual: self.dual_residual,
                gap_abs: self.gap_abs,
                mu,
                step_length: alpha,
                tau: self.tau,
                kappa: self.kappa,
                status: final_status,
            });
        }

        for j in 0..n {
            self.x_bar[j] += alpha * self.dx_comb[j];
        }

        for i in 0..m {
            self.s_bar[i] += alpha * self.ds_comb[i];
            self.z_bar[i] += alpha * self.dz_comb[i];
        }

        self.tau += alpha * self.dtau_comb;
        self.kappa += alpha * self.dkappa_comb;

        // 8. Homogeneous rescaling so (tau + kappa) stays O(1) (prevents overflow/underflow).
        let tk_sum = self.tau + self.kappa;

        if tk_sum.is_finite() && tk_sum > 0.0 && !(0.5..=2.0).contains(&tk_sum) {
            let scale = 2.0 / tk_sum;

            for v in &mut self.x_bar {
                *v *= scale;
            }

            for v in &mut self.s_bar {
                *v *= scale;
            }

            for v in &mut self.z_bar {
                *v *= scale;
            }

            self.tau *= scale;
            self.kappa *= scale;
        }

        self.iterations += 1;

        let status_after = self.evaluate_residuals_and_status();
        let mu_after = self.compute_mu();
        self.status = status_after;

        if status_after != ConicIpStatus::MaxIterations {
            self.unscale_internal_solution(status_after);
        }

        Ok(ConicIpStepSummary {
            iteration: self.iterations,
            primal_residual: self.primal_residual,
            dual_residual: self.dual_residual,
            gap_abs: self.gap_abs,
            mu: mu_after,
            step_length: alpha,
            tau: self.tau,
            kappa: self.kappa,
            status: status_after,
        })
    }

    /// Run interior-point iterations completely in place until convergence,
    /// infeasibility certification, cancellation, or `max_iterations`, with
    /// **zero heap allocations** on non-chordal problems.
    ///
    /// # Errors
    ///
    /// Propagates linear algebra failures from [`Self::step`].
    pub fn solve_in_place<S: StopSignal + ?Sized>(&mut self, stop: &S) -> Result<ConicIpStatus> {
        if !self.initialized {
            self.initialize_interior()?;
        }

        for _ in 0..self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                self.status = ConicIpStatus::Cancelled;
                self.unscale_internal_solution(self.status);
                return Ok(self.status);
            }

            let summary = self.step()?;

            if summary.status != ConicIpStatus::MaxIterations {
                if let Some(cd) = &self.chordal {
                    cd.reconstruct(
                        &self.x_int_out,
                        &self.s_int_out,
                        &self.z_int_out,
                        &mut self.x_orig_out,
                        &mut self.s_orig_out,
                        &mut self.z_orig_out,
                    );
                }

                return Ok(summary.status);
            }
        }

        let final_status = self.classify_inaccurate_or_max_iter();
        self.status = final_status;
        self.unscale_internal_solution(final_status);

        if let Some(cd) = &self.chordal {
            cd.reconstruct(
                &self.x_int_out,
                &self.s_int_out,
                &self.z_int_out,
                &mut self.x_orig_out,
                &mut self.s_orig_out,
                &mut self.z_orig_out,
            );
        }

        Ok(final_status)
    }

    /// Solve the conic program and return an owned [`ConicIpResult`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::solve_in_place`].
    pub fn solve<S: StopSignal + ?Sized>(&mut self, stop: &S) -> Result<ConicIpResult> {
        let status = self.solve_in_place(stop)?;
        let (decomposed_cones, total_cliques) = match &self.chordal {
            Some(cd) => (cd.num_decomposed_cones, cd.total_cliques),
            None => (0, 0),
        };

        Ok(ConicIpResult {
            x: self.x().to_vec(),
            s: self.s().to_vec(),
            z: self.z().to_vec(),
            primal_objective: self.primal_objective,
            dual_objective: self.dual_objective,
            primal_residual: self.primal_residual,
            dual_residual: self.dual_residual,
            gap_abs: self.gap_abs,
            gap_rel: self.gap_rel,
            iterations: self.iterations,
            chordal_decomposed_cones: decomposed_cones,
            chordal_total_cliques: total_cliques,
            status,
        })
    }

    /// Optimal primal variable slice `x` (original coordinates, zero copy).
    #[inline]
    #[must_use]
    pub fn x(&self) -> &[f64] {
        if self.chordal.is_some() {
            &self.x_orig_out
        } else {
            &self.x_int_out
        }
    }

    /// Optimal primal slack slice `s` (original coordinates, zero copy).
    #[inline]
    #[must_use]
    pub fn s(&self) -> &[f64] {
        if self.chordal.is_some() {
            &self.s_orig_out
        } else {
            &self.s_int_out
        }
    }

    /// Optimal dual multiplier slice `z` (original coordinates, zero copy).
    #[inline]
    #[must_use]
    pub fn z(&self) -> &[f64] {
        if self.chordal.is_some() {
            &self.z_orig_out
        } else {
            &self.z_int_out
        }
    }

    /// Unscaled primal objective value.
    #[inline]
    #[must_use]
    pub const fn primal_objective(&self) -> f64 {
        self.primal_objective
    }

    /// Unscaled dual objective value.
    #[inline]
    #[must_use]
    pub const fn dual_objective(&self) -> f64 {
        self.dual_objective
    }

    /// Unscaled primal feasibility residual $\|A x + s - b\|_\infty$.
    #[inline]
    #[must_use]
    pub const fn primal_residual(&self) -> f64 {
        self.primal_residual
    }

    /// Unscaled dual feasibility residual $\|P x + A^\top z + q\|_\infty$.
    #[inline]
    #[must_use]
    pub const fn dual_residual(&self) -> f64 {
        self.dual_residual
    }

    /// Absolute duality gap $|p_{\text{obj}} - d_{\text{obj}}|$.
    #[inline]
    #[must_use]
    pub const fn gap_abs(&self) -> f64 {
        self.gap_abs
    }

    /// Relative duality gap.
    #[inline]
    #[must_use]
    pub const fn gap_rel(&self) -> f64 {
        self.gap_rel
    }

    /// Number of interior-point iterations completed.
    #[inline]
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Last termination status.
    #[inline]
    #[must_use]
    pub const fn status(&self) -> ConicIpStatus {
        self.status
    }

    #[inline]
    fn compute_mu(&self) -> f64 {
        let mut sz = 0.0_f64;

        for i in 0..self.m {
            sz += self.s_bar[i] * self.z_bar[i];
        }

        (sz + self.tau * self.kappa) / ((self.degree + 1) as f64)
    }

    fn evaluate_residuals_and_status(&mut self) -> ConicIpStatus {
        let n = self.n;
        let m = self.m;
        let inv_tau = 1.0 / self.tau.max(1e-30);
        let c_inv = self.scaling.c_inv;

        self.p_scaled.sym_upper_mul_vec(&self.x_bar, &mut self.px);
        self.a_scaled.mul_vec(&self.x_bar, &mut self.ax);
        self.a_scaled.mul_transpose_vec(&self.z_bar, &mut self.atz);

        // Scaled HSD residuals.
        let mut x_px = 0.0_f64;
        let mut q_x = 0.0_f64;

        for j in 0..n {
            self.rx[j] = self.px[j] + self.atz[j] + self.tau * self.q_scaled[j];
            x_px += self.x_bar[j] * self.px[j];
            q_x += self.q_scaled[j] * self.x_bar[j];
        }

        let mut b_z = 0.0_f64;

        for i in 0..m {
            self.rz[i] = self.ax[i] + self.s_bar[i] - self.tau * self.b_scaled[i];
            b_z += self.b_scaled[i] * self.z_bar[i];
        }

        self.r_tau = x_px * inv_tau + q_x + b_z + self.kappa;

        // Unscaled optimality metrics (divided by tau).
        let mut prim_res = 0.0_f64;
        let mut prim_scale = 1.0_f64;

        for i in 0..m {
            let e_inv = self.scaling.e_inv[i];
            let ax_u = self.ax[i] * e_inv * inv_tau;
            let s_u = self.s_bar[i] * e_inv * inv_tau;
            let b_u = self.b_scaled[i] * e_inv;
            prim_res = prim_res.max((ax_u + s_u - b_u).abs());
            prim_scale = prim_scale.max(ax_u.abs()).max(s_u.abs()).max(b_u.abs());
        }

        let mut dual_res = 0.0_f64;
        let mut dual_scale = 1.0_f64;

        for j in 0..n {
            let sc = c_inv * self.scaling.d_inv[j];
            let px_u = self.px[j] * sc * inv_tau;
            let atz_u = self.atz[j] * sc * inv_tau;
            let q_u = self.q_scaled[j] * sc;
            dual_res = dual_res.max((px_u + atz_u + q_u).abs());
            dual_scale = dual_scale.max(px_u.abs()).max(atz_u.abs()).max(q_u.abs());
        }

        let p_obj = c_inv * (0.5 * x_px * inv_tau * inv_tau + q_x * inv_tau);
        let d_obj = c_inv * (-0.5 * x_px * inv_tau * inv_tau - b_z * inv_tau);
        let gap_abs = (p_obj - d_obj).abs();
        let gap_denom = 1.0_f64.max(p_obj.abs()).max(d_obj.abs());
        let gap_rel = gap_abs / gap_denom;

        self.primal_objective = p_obj;
        self.dual_objective = d_obj;
        self.primal_residual = prim_res;
        self.dual_residual = dual_res;
        self.gap_abs = gap_abs;
        self.gap_rel = gap_rel;

        // 1. Optimal check.
        if self.tau > 1e-12
            && prim_res <= self.options.tol_feas * prim_scale
            && dual_res <= self.options.tol_feas * dual_scale
            && (gap_abs <= self.options.tol_gap_abs || gap_rel <= self.options.tol_gap_rel)
        {
            return ConicIpStatus::Solved;
        }

        // 2. Primal infeasibility certificate check: z in K*, b^T z < 0, ||A^T z||_inf / (-b^T z) <= tol_infeas.
        let neg_bz = -c_inv * b_z;

        if neg_bz > 1e-12 && self.tau <= 1e-3 * self.kappa.max(1e-12) {
            let mut atz_inf = 0.0_f64;

            for j in 0..n {
                let v = (c_inv * self.scaling.d_inv[j] * self.atz[j]).abs();
                atz_inf = atz_inf.max(v);
            }

            if atz_inf <= self.options.tol_infeas * neg_bz {
                return ConicIpStatus::PrimalInfeasible;
            }
        }

        // 3. Dual infeasibility (unboundedness) certificate check:
        //    q^T x < 0, ||A x + s||_inf / (-q^T x) <= tol_infeas, ||P x||_inf / (-q^T x) <= tol_infeas.
        let neg_qx = -c_inv * q_x;

        if neg_qx > 1e-12 && self.tau <= 1e-3 * self.kappa.max(1e-12) {
            let mut axs_inf = 0.0_f64;

            for i in 0..m {
                let v = (self.scaling.e_inv[i] * (self.ax[i] + self.s_bar[i])).abs();
                axs_inf = axs_inf.max(v);
            }

            let mut px_inf = 0.0_f64;

            for j in 0..n {
                let v = (c_inv * self.scaling.d_inv[j] * self.px[j]).abs();
                px_inf = px_inf.max(v);
            }

            let tol_bound = self.options.tol_infeas * neg_qx;

            if axs_inf <= tol_bound && px_inf <= tol_bound {
                return ConicIpStatus::DualInfeasible;
            }
        }

        ConicIpStatus::MaxIterations
    }

    fn classify_inaccurate_or_max_iter(&self) -> ConicIpStatus {
        let relax = 100.0;

        if self.primal_residual <= relax * self.options.tol_feas * 10.0
            && self.dual_residual <= relax * self.options.tol_feas * 10.0
            && (self.gap_abs <= relax * self.options.tol_gap_abs
                || self.gap_rel <= relax * self.options.tol_gap_rel)
        {
            ConicIpStatus::SolvedInaccurate
        } else {
            ConicIpStatus::MaxIterations
        }
    }

    fn classify_inaccurate_or_error(&self) -> ConicIpStatus {
        let relax = 100.0;

        if self.primal_residual <= relax * self.options.tol_feas * 10.0
            && self.dual_residual <= relax * self.options.tol_feas * 10.0
            && (self.gap_abs <= relax * self.options.tol_gap_abs
                || self.gap_rel <= relax * self.options.tol_gap_rel)
        {
            ConicIpStatus::SolvedInaccurate
        } else {
            ConicIpStatus::NumericalError
        }
    }

    fn update_cone_scalings(&mut self) -> Result<()> {
        for cone in &mut self.cones {
            match cone {
                ConeRuntime::Zero { .. } | ConeRuntime::Nonnegative { .. } => {}
                ConeRuntime::SecondOrder {
                    offset, dim, state, ..
                } => {
                    if *dim >= 2 {
                        state.update_scaling(
                            &self.s_bar[*offset..(*offset + *dim)],
                            &self.z_bar[*offset..(*offset + *dim)],
                        )?;
                    }
                }
                ConeRuntime::PsdTriangle {
                    offset, dim, ws, ..
                } => {
                    ws.update_scaling(
                        &self.s_bar[*offset..(*offset + *dim)],
                        &self.z_bar[*offset..(*offset + *dim)],
                    )?;
                }
                ConeRuntime::Exponential { offset, state } => {
                    state.update_scaling(
                        &self.s_bar[*offset..(*offset + 3)],
                        &self.z_bar[*offset..(*offset + 3)],
                    )?;
                }
            }
        }

        Ok(())
    }

    /// Pre-warm KKT factorization once during `new()` with exact `0.0` on Zero-cone
    /// diagonals (and `1e-15` on primal zero-`P` diagonals when no Zero cones exist)
    /// so `SparseLdlt` pre-allocates its Bunch-Kaufman buffers on the real KKT
    /// structure before entering the zero-allocation inner loop.
    fn prewarm_kkt_saddle(&mut self) -> Result<()> {
        let n = self.n;
        let reg = self.options.static_reg_constant.max(1e-8);

        self.kkt.clear_values();
        let vals = self.kkt.values_mut();

        for (k, &slot) in self.p_kkt_slots.iter().enumerate() {
            vals[slot] += self.p_scaled.values()[k];
        }

        // Preserve exact zero diagonals on primal variables where P has no diagonal entry
        // (and on Zero cones) so SparseLdlt's Bunch-Kaufman pivot pattern matches the true
        // saddle-point block structure from setup through convergence (0 warm allocations!).
        for (k, &slot) in self.a_kkt_slots.iter().enumerate() {
            vals[slot] += self.a_scaled.values()[k];
        }

        let mut has_zero = (0..n).any(|i| vals[self.kkt_diag_slots[i]] == 0.0);

        for (cone, cs) in self.cones.iter().zip(self.cone_kkt_slots.iter()) {
            match (cone, cs) {
                (ConeRuntime::Zero { offset, dim }, _) => {
                    has_zero = true;

                    for i in 0..*dim {
                        vals[self.kkt_diag_slots[n + *offset + i]] = 0.0;
                    }
                }
                (ConeRuntime::Nonnegative { offset, dim }, _) => {
                    for i in 0..*dim {
                        let idx = *offset + i;
                        let h_i = (self.s_bar[idx] / self.z_bar[idx].max(1e-30)).min(1e14);
                        vals[self.kkt_diag_slots[n + idx]] = -(h_i + reg);
                    }
                }
                (
                    ConeRuntime::SecondOrder {
                        offset, dim, state, ..
                    },
                    ConeKktSlots::SecondOrder {
                        u_slots,
                        v_slots,
                        u_diag_slot,
                        v_diag_slot,
                    },
                ) => {
                    if *dim == 1 {
                        let idx = *offset;
                        let h_i = (self.s_bar[idx] / self.z_bar[idx].max(1e-30)).min(1e14);
                        vals[self.kkt_diag_slots[n + idx]] = -(h_i + reg);
                    } else {
                        let eta = state.eta();
                        let eta2 = eta * eta;
                        vals[self.kkt_diag_slots[n + *offset]] = -(0.5 * eta2 + reg);

                        for i in 1..*dim {
                            vals[self.kkt_diag_slots[n + *offset + i]] = -(eta2 + reg);
                        }

                        for i in 0..*dim {
                            vals[u_slots[i]] = -eta * state.u_vec[i];
                        }

                        for i in 1..*dim {
                            vals[v_slots[i - 1]] = -eta * state.v1_vec[i - 1];
                        }

                        if let Some(u_d) = *u_diag_slot {
                            vals[u_d] = 1.0 + reg;
                        }

                        if let Some(v_d) = *v_diag_slot {
                            vals[v_d] = -(1.0 + reg);
                        }
                    }
                }
                (ConeRuntime::PsdTriangle { ws, .. }, ConeKktSlots::PsdTriangle { slots }) => {
                    for &(r, c, slot) in slots {
                        let v = -ws.h_entry(r, c);
                        vals[slot] = if r == c { v - reg } else { v };
                    }
                }
                (ConeRuntime::Exponential { state, .. }, ConeKktSlots::Exponential { slots }) => {
                    vals[slots[0]] = -state.h_entry(0, 0) - reg;
                    vals[slots[1]] = -state.h_entry(1, 0);
                    vals[slots[2]] = -state.h_entry(1, 1) - reg;
                    vals[slots[3]] = -state.h_entry(2, 0);
                    vals[slots[4]] = -state.h_entry(2, 1);
                    vals[slots[5]] = -state.h_entry(2, 2) - reg;
                }
                _ => {}
            }
        }

        if !has_zero {
            return self.stamp_and_factor_kkt(1.0);
        }

        let _ = self.kkt.factor(true);
        self.stamp_and_factor_kkt(1.0)
    }

    fn stamp_and_factor_kkt(&mut self, _mu: f64) -> Result<()> {
        let n = self.n;
        let base_reg = self.options.static_reg_constant.max(1e-10);

        // Retry with bumped static regularization up to 3 times if factorization hits singularity.
        let mut reg = base_reg;

        for attempt in 0..4 {
            self.kkt.clear_values();
            let vals = self.kkt.values_mut();

            for (k, &slot) in self.p_kkt_slots.iter().enumerate() {
                vals[slot] += self.p_scaled.values()[k];
            }

            for i in 0..n {
                vals[self.kkt_diag_slots[i]] += reg;
            }

            for (k, &slot) in self.a_kkt_slots.iter().enumerate() {
                vals[slot] += self.a_scaled.values()[k];
            }

            for (cone, cs) in self.cones.iter().zip(self.cone_kkt_slots.iter()) {
                match (cone, cs) {
                    (ConeRuntime::Zero { offset, dim }, _) => {
                        for i in 0..*dim {
                            vals[self.kkt_diag_slots[n + *offset + i]] = -reg;
                        }
                    }
                    (ConeRuntime::Nonnegative { offset, dim }, _) => {
                        for i in 0..*dim {
                            let idx = *offset + i;
                            let h_i = (self.s_bar[idx] / self.z_bar[idx].max(1e-30)).min(1e14);
                            vals[self.kkt_diag_slots[n + idx]] = -(h_i + reg);
                        }
                    }
                    (
                        ConeRuntime::SecondOrder {
                            offset, dim, state, ..
                        },
                        ConeKktSlots::SecondOrder {
                            u_slots,
                            v_slots,
                            u_diag_slot,
                            v_diag_slot,
                        },
                    ) => {
                        if *dim == 1 {
                            let idx = *offset;
                            let h_i = (self.s_bar[idx] / self.z_bar[idx].max(1e-30)).min(1e14);
                            vals[self.kkt_diag_slots[n + idx]] = -(h_i + reg);
                        } else {
                            let eta = state.eta();
                            let eta2 = eta * eta;
                            vals[self.kkt_diag_slots[n + *offset]] = -(0.5 * eta2 + reg);

                            for i in 1..*dim {
                                vals[self.kkt_diag_slots[n + *offset + i]] = -(eta2 + reg);
                            }

                            for i in 0..*dim {
                                vals[u_slots[i]] = -eta * state.u_vec[i];
                            }

                            for i in 1..*dim {
                                vals[v_slots[i - 1]] = -eta * state.v1_vec[i - 1];
                            }

                            if let Some(u_d) = *u_diag_slot {
                                vals[u_d] = 1.0 + reg;
                            }

                            if let Some(v_d) = *v_diag_slot {
                                vals[v_d] = -(1.0 + reg);
                            }
                        }
                    }
                    (ConeRuntime::PsdTriangle { ws, .. }, ConeKktSlots::PsdTriangle { slots }) => {
                        for &(r, c, slot) in slots {
                            let v = -ws.h_entry(r, c);
                            vals[slot] = if r == c { v - reg } else { v };
                        }
                    }
                    (
                        ConeRuntime::Exponential { state, .. },
                        ConeKktSlots::Exponential { slots },
                    ) => {
                        vals[slots[0]] = -state.h_entry(0, 0) - reg;
                        vals[slots[1]] = -state.h_entry(1, 0);
                        vals[slots[2]] = -state.h_entry(1, 1) - reg;
                        vals[slots[3]] = -state.h_entry(2, 0);
                        vals[slots[4]] = -state.h_entry(2, 1);
                        vals[slots[5]] = -state.h_entry(2, 2) - reg;
                    }
                    _ => {}
                }
            }

            if self.kkt.factor(true).is_ok() {
                return Ok(());
            }

            if attempt == 3 {
                return Err(Error::LinearAlgebra("conic KKT factorization failed"));
            }

            reg *= 100.0;
        }

        Err(Error::LinearAlgebra("conic KKT factorization failed"))
    }

    /// Solve `K_unreg [x; z] = [ir_res_x; ir_res_z]` into `(ir_sol_x, ir_sol_z)`
    /// using the cached regularized factorization plus iterative refinement
    /// with **zero heap allocations**.
    fn solve_kkt_refined_from_ir_res(&mut self) -> Result<()> {
        let n = self.n;
        let m = self.m;

        // 1. Initial solve.
        self.kkt_rhs.fill(0.0);
        self.kkt_rhs[..n].copy_from_slice(&self.ir_res_x);
        self.kkt_rhs[n..(n + m)].copy_from_slice(&self.ir_res_z);

        self.kkt.solve_in_place(&mut self.kkt_rhs)?;
        self.ir_sol_x.copy_from_slice(&self.kkt_rhs[..n]);
        self.ir_sol_z.copy_from_slice(&self.kkt_rhs[n..(n + m)]);

        if self.options.iterative_refinement_steps == 0 {
            return Ok(());
        }

        let mut rhs_norm = 0.0_f64;

        for &v in &self.ir_res_x {
            rhs_norm = rhs_norm.max(v.abs());
        }

        for &v in &self.ir_res_z {
            rhs_norm = rhs_norm.max(v.abs());
        }

        let target_tol = 1e-13 * (1.0 + rhs_norm);
        let mut cur_err = self.compute_unreg_kkt_residual_into_kkt_rhs();

        for _ in 0..self.options.iterative_refinement_steps {
            if cur_err <= target_tol || !cur_err.is_finite() {
                break;
            }

            if self.kkt.solve_in_place(&mut self.kkt_rhs).is_err() {
                break;
            }

            if !self.kkt_rhs[..(n + m)].iter().all(|v| v.is_finite()) {
                break;
            }

            self.ir_prev_x.copy_from_slice(&self.ir_sol_x);
            self.ir_prev_z.copy_from_slice(&self.ir_sol_z);

            for j in 0..n {
                self.ir_sol_x[j] += self.kkt_rhs[j];
            }

            for i in 0..m {
                self.ir_sol_z[i] += self.kkt_rhs[n + i];
            }

            let next_err = self.compute_unreg_kkt_residual_into_kkt_rhs();

            if next_err < cur_err {
                cur_err = next_err;
            } else {
                // Exact zero-allocation rollback when IR stops improving.
                self.ir_sol_x.copy_from_slice(&self.ir_prev_x);
                self.ir_sol_z.copy_from_slice(&self.ir_prev_z);
                break;
            }
        }

        Ok(())
    }

    /// Compute exact unregularized KKT residual
    /// `[ir_res_x - (P x + A^T z); ir_res_z - (A x - H z); 0]` into `self.kkt_rhs`
    /// and return its infinity norm.
    fn compute_unreg_kkt_residual_into_kkt_rhs(&mut self) -> f64 {
        let n = self.n;
        let m = self.m;

        self.p_scaled
            .sym_upper_mul_vec(&self.ir_sol_x, &mut self.ir_px);
        self.a_scaled
            .mul_transpose_vec(&self.ir_sol_z, &mut self.ir_atz);
        self.a_scaled.mul_vec(&self.ir_sol_x, &mut self.ir_ax);
        apply_h_cones(
            &mut self.cones,
            &self.s_bar,
            &self.z_bar,
            &self.ir_sol_z,
            &mut self.ir_hz,
        );

        self.kkt_rhs.fill(0.0);
        let mut max_err = 0.0_f64;

        for j in 0..n {
            let e = self.ir_res_x[j] - (self.ir_px[j] + self.ir_atz[j]);
            self.kkt_rhs[j] = e;
            max_err = max_err.max(e.abs());
        }

        for i in 0..m {
            let e = self.ir_res_z[i] - (self.ir_ax[i] - self.ir_hz[i]);
            self.kkt_rhs[n + i] = e;
            max_err = max_err.max(e.abs());
        }

        max_err
    }

    fn build_combined_ds_rhs(&mut self, mu: f64, sigma_mu: f64, use_higher_order: bool) {
        let ho = if use_higher_order { 1.0 } else { 0.0 };

        for cone in &mut self.cones {
            match cone {
                ConeRuntime::Zero { offset, dim } => {
                    self.ds_rhs[*offset..(*offset + *dim)].fill(0.0);
                }
                ConeRuntime::Nonnegative { offset, dim } => {
                    for i in *offset..(*offset + *dim) {
                        self.ds_rhs[i] = -self.s_bar[i]
                            + (sigma_mu - ho * self.ds_aff[i] * self.dz_aff[i])
                                / self.z_bar[i].max(1e-30);
                    }
                }
                ConeRuntime::SecondOrder {
                    offset, dim, state, ..
                } => {
                    if *dim == 1 {
                        let i = *offset;
                        self.ds_rhs[i] = -self.s_bar[i]
                            + (sigma_mu - ho * self.ds_aff[i] * self.dz_aff[i])
                                / self.z_bar[i].max(1e-30);
                    } else {
                        let r = *offset..(*offset + *dim);
                        state.combined_ds(
                            &self.s_bar[r.clone()],
                            &self.ds_aff[r.clone()],
                            &self.dz_aff[r.clone()],
                            sigma_mu,
                            use_higher_order,
                            &mut self.ds_rhs[r],
                        );
                    }
                }
                ConeRuntime::PsdTriangle {
                    offset, dim, ws, ..
                } => {
                    let r = *offset..(*offset + *dim);
                    ws.combined_ds(
                        &self.s_bar[r.clone()],
                        &self.ds_aff[r.clone()],
                        &self.dz_aff[r.clone()],
                        sigma_mu,
                        use_higher_order,
                        &mut self.ds_rhs[r],
                    );
                }
                ConeRuntime::Exponential { offset, state } => {
                    let r = *offset..(*offset + 3);
                    state.combined_ds(
                        &self.s_bar[r.clone()],
                        &self.ds_aff[r.clone()],
                        &self.dz_aff[r.clone()],
                        sigma_mu,
                        use_higher_order.then_some(mu),
                        &mut self.ds_rhs[r],
                    );
                }
            }
        }
    }

    fn compute_step_length(&mut self, affine: bool) -> f64 {
        let mut alpha = 1.0_f64;

        let (dtau, dkappa) = if affine {
            (self.dtau_aff, self.dkappa_aff)
        } else {
            (self.dtau_comb, self.dkappa_comb)
        };

        if dtau < 0.0 {
            alpha = alpha.min(-self.tau / dtau);
        }

        if dkappa < 0.0 {
            alpha = alpha.min(-self.kappa / dkappa);
        }

        let ds = if affine { &self.ds_aff } else { &self.ds_comb };
        let dz = if affine { &self.dz_aff } else { &self.dz_comb };

        for cone in &mut self.cones {
            match cone {
                ConeRuntime::Zero { .. } => {}
                ConeRuntime::Nonnegative { offset, dim } => {
                    for i in *offset..(*offset + *dim) {
                        if ds[i] < 0.0 {
                            alpha = alpha.min(-self.s_bar[i] / ds[i]);
                        }

                        if dz[i] < 0.0 {
                            alpha = alpha.min(-self.z_bar[i] / dz[i]);
                        }
                    }
                }
                ConeRuntime::SecondOrder { offset, dim, .. } => {
                    let r = *offset..(*offset + *dim);
                    alpha = soc_step_length(&self.s_bar[r.clone()], &ds[r.clone()], alpha);
                    alpha = soc_step_length(&self.z_bar[r.clone()], &dz[r], alpha);
                }
                ConeRuntime::PsdTriangle {
                    offset, dim, ws, ..
                } => {
                    let r = *offset..(*offset + *dim);
                    alpha = ws.step_length(&ds[r.clone()], true, alpha);
                    alpha = ws.step_length(&dz[r], false, alpha);
                }
                ConeRuntime::Exponential { offset, .. } => {
                    let r = *offset..(*offset + 3);
                    alpha = ExpConeState::step_length(
                        &self.s_bar[r.clone()],
                        &ds[r.clone()],
                        true,
                        alpha,
                    );
                    alpha = ExpConeState::step_length(&self.z_bar[r.clone()], &dz[r], false, alpha);
                }
            }

            if alpha <= 0.0 {
                return 0.0;
            }
        }

        alpha.clamp(0.0, 1.0)
    }

    fn trial_step_is_interior(&self, alpha: f64) -> bool {
        if self.tau + alpha * self.dtau_comb <= 0.0 || self.kappa + alpha * self.dkappa_comb <= 0.0
        {
            return false;
        }

        for cone in &self.cones {
            match cone {
                ConeRuntime::Zero { .. } | ConeRuntime::PsdTriangle { .. } => {}
                ConeRuntime::Nonnegative { offset, dim } => {
                    for i in *offset..(*offset + *dim) {
                        if self.s_bar[i] + alpha * self.ds_comb[i] <= 0.0
                            || self.z_bar[i] + alpha * self.dz_comb[i] <= 0.0
                        {
                            return false;
                        }
                    }
                }
                ConeRuntime::SecondOrder { offset, dim, .. } => {
                    let s0 = self.s_bar[*offset] + alpha * self.ds_comb[*offset];
                    let z0 = self.z_bar[*offset] + alpha * self.dz_comb[*offset];

                    if s0 <= 0.0 || z0 <= 0.0 {
                        return false;
                    }

                    let mut su2 = 0.0_f64;
                    let mut zu2 = 0.0_f64;

                    for i in 1..*dim {
                        let sv = self.s_bar[*offset + i] + alpha * self.ds_comb[*offset + i];
                        let zv = self.z_bar[*offset + i] + alpha * self.dz_comb[*offset + i];
                        su2 += sv * sv;
                        zu2 += zv * zv;
                    }

                    if s0 * s0 <= su2 || z0 * z0 <= zu2 {
                        return false;
                    }
                }
                ConeRuntime::Exponential { offset, .. } => {
                    let s_pt = [
                        self.s_bar[*offset] + alpha * self.ds_comb[*offset],
                        self.s_bar[*offset + 1] + alpha * self.ds_comb[*offset + 1],
                        self.s_bar[*offset + 2] + alpha * self.ds_comb[*offset + 2],
                    ];
                    let z_pt = [
                        self.z_bar[*offset] + alpha * self.dz_comb[*offset],
                        self.z_bar[*offset + 1] + alpha * self.dz_comb[*offset + 1],
                        self.z_bar[*offset + 2] + alpha * self.dz_comb[*offset + 2],
                    ];

                    if !ExpConeState::is_primal_interior(&s_pt)
                        || !ExpConeState::is_dual_interior(&z_pt)
                    {
                        return false;
                    }
                }
            }
        }

        true
    }

    fn unscale_internal_solution(&mut self, status: ConicIpStatus) {
        let n = self.n;
        let m = self.m;
        let c_inv = self.scaling.c_inv;

        match status {
            ConicIpStatus::PrimalInfeasible => {
                // Normalize Farkas certificate z so b^T z = -1.
                let mut b_z = 0.0_f64;

                for i in 0..m {
                    b_z += self.b_scaled[i] * self.z_bar[i];
                }

                let denom = (-c_inv * b_z).max(1e-30);
                let scale = c_inv / denom;

                self.x_int_out.fill(0.0);
                self.s_int_out.fill(0.0);

                for i in 0..m {
                    self.z_int_out[i] = self.scaling.e[i] * self.z_bar[i] * scale;
                }
            }
            ConicIpStatus::DualInfeasible => {
                // Normalize recession ray (x, s) so q^T x = -1.
                let mut q_x = 0.0_f64;

                for j in 0..n {
                    q_x += self.q_scaled[j] * self.x_bar[j];
                }

                let denom = (-c_inv * q_x).max(1e-30);
                let inv_d = 1.0 / denom;

                for j in 0..n {
                    self.x_int_out[j] = self.scaling.d[j] * self.x_bar[j] * inv_d;
                }

                for i in 0..m {
                    self.s_int_out[i] = self.scaling.e_inv[i] * self.s_bar[i] * inv_d;
                    self.z_int_out[i] = 0.0;
                }
            }
            _ => {
                let inv_tau = 1.0 / self.tau.max(1e-30);

                for j in 0..n {
                    self.x_int_out[j] = self.scaling.d[j] * self.x_bar[j] * inv_tau;
                }

                for i in 0..m {
                    self.s_int_out[i] = self.scaling.e_inv[i] * self.s_bar[i] * inv_tau;
                    self.z_int_out[i] = c_inv * self.scaling.e[i] * self.z_bar[i] * inv_tau;
                }
            }
        }
    }
}

/// Apply block-diagonal cone scaling `out = H * z_in` across all cones with zero allocations.
fn apply_h_cones(
    cones: &mut [ConeRuntime],
    s_bar: &[f64],
    z_bar: &[f64],
    z_in: &[f64],
    out: &mut [f64],
) {
    for cone in cones {
        match cone {
            ConeRuntime::Zero { offset, dim } => {
                out[*offset..(*offset + *dim)].fill(0.0);
            }
            ConeRuntime::Nonnegative { offset, dim } => {
                for i in *offset..(*offset + *dim) {
                    let h_i = s_bar[i] / z_bar[i].max(1e-30);
                    out[i] = h_i * z_in[i];
                }
            }
            ConeRuntime::SecondOrder {
                offset, dim, state, ..
            } => {
                if *dim == 1 {
                    let h_i = s_bar[*offset] / z_bar[*offset].max(1e-30);
                    out[*offset] = h_i * z_in[*offset];
                } else {
                    state.apply_h(
                        &z_in[*offset..(*offset + *dim)],
                        &mut out[*offset..(*offset + *dim)],
                    );
                }
            }
            ConeRuntime::PsdTriangle {
                offset, dim, ws, ..
            } => {
                ws.apply_h(
                    &z_in[*offset..(*offset + *dim)],
                    &mut out[*offset..(*offset + *dim)],
                );
            }
            ConeRuntime::Exponential { offset, state } => {
                state.apply_h(
                    &z_in[*offset..(*offset + 3)],
                    &mut out[*offset..(*offset + 3)],
                );
            }
        }
    }
}
