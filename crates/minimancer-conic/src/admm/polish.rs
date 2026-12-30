//! Zero-allocation active-set KKT polish for [`super::AdmmQpWorkspace`].
//!
//! Identifies the active constraint set from the converged ADMM iterate,
//! reuses the **same** pre-analyzed sparse KKT factorization workspace
//! (zero symbolic re-analysis and zero heap allocations!), applies iterative
//! refinement against the unregularized active KKT system, and accepts the
//! polished primal-dual pair only if primal/dual feasibility and KKT residuals
//! strictly improve.

use super::AdmmQpWorkspace;

impl AdmmQpWorkspace {
    /// Attempt zero-allocation active-set KKT polish on the current ADMM iterate.
    ///
    /// Returns `true` if the polished solution was accepted (strictly improving
    /// the KKT residual while preserving primal and dual feasibility).
    pub(super) fn try_polish(&mut self, cur_prim_res: f64, cur_dual_res: f64) -> bool {
        let n = self.n;
        let m = self.m;
        let delta = self.options.polish_delta.max(1e-12);

        // 1. Classify active rows in scaled coordinates.
        // active_kind[i]: 0 = inactive, 1 = equality, 2 = upper active, -1 = lower active.
        let mut num_active = 0_usize;

        for i in 0..m {
            let li = self.l_scaled[i];
            let ui = self.u_scaled[i];
            let yi = self.y_bar[i];

            if li.is_finite() && ui.is_finite() && (ui - li).abs() <= 1e-10 {
                self.polish_active[i] = 1;
                self.polish_rhs_b[i] = 0.5 * (li + ui);
                num_active += 1;
            } else if ui.is_finite() && yi > 1e-12 {
                self.polish_active[i] = 2;
                self.polish_rhs_b[i] = ui;
                num_active += 1;
            } else if li.is_finite() && yi < -1e-12 {
                self.polish_active[i] = -1;
                self.polish_rhs_b[i] = li;
                num_active += 1;
            } else {
                self.polish_active[i] = 0;
                self.polish_rhs_b[i] = 0.0;
            }
        }

        // If the active set has more rows than variables and P is zero/degenerate,
        // the regularized KKT system can still solve cleanly via static delta.
        let _ = num_active;

        // 2. Stamp active KKT matrix into the existing pattern-locked KKT solver.
        // Inactive rows have their A-entries zeroed and diagonal = -1.0 (forcing y_i = 0).
        self.kkt.clear_values();
        let vals = self.kkt.values_mut();

        for (k, &slot) in self.p_kkt_slots.iter().enumerate() {
            vals[slot] += self.p_scaled.values()[k];
        }

        for i in 0..n {
            vals[self.kkt_diag_slots[i]] += delta;
        }

        for c in 0..n {
            let start = self.a_scaled.col_ptr()[c];
            let end = self.a_scaled.col_ptr()[c + 1];

            for k in start..end {
                let row = self.a_scaled.row_idx()[k];

                if self.polish_active[row] != 0 {
                    vals[self.a_kkt_slots[k]] += self.a_scaled.values()[k];
                }
            }
        }

        for i in 0..m {
            vals[self.kkt_diag_slots[n + i]] = if self.polish_active[i] != 0 {
                -delta
            } else {
                -1.0
            };
        }

        self.kkt_is_admm_factor = false;

        if self.kkt.factor(true).is_err() {
            return false;
        }

        // 3. Initial direct solve: K_pol * [x_pol; y_pol] = [-q_bar; b_active].
        for i in 0..n {
            self.polish_sol[i] = -self.q_scaled[i];
        }

        for i in 0..m {
            self.polish_sol[n + i] = if self.polish_active[i] != 0 {
                self.polish_rhs_b[i]
            } else {
                0.0
            };
        }

        if self.kkt.solve_in_place(&mut self.polish_sol).is_err() {
            return false;
        }

        if !self.polish_sol.iter().all(|v| v.is_finite()) {
            return false;
        }

        // 4. Iterative refinement against the exact UNREGULARIZED active KKT system.
        let mut best_ir_norm = self.eval_polish_active_residual();

        for _ in 0..self.options.polish_refine_iters {
            if best_ir_norm <= 1e-14 {
                break;
            }

            self.kkt_rhs.copy_from_slice(&self.polish_ir_res);

            if self.kkt.solve_in_place(&mut self.kkt_rhs).is_err() {
                break;
            }

            if !self.kkt_rhs.iter().all(|v| v.is_finite()) {
                break;
            }

            for k in 0..(n + m) {
                self.polish_sol[k] += self.kkt_rhs[k];
            }

            let next_norm = self.eval_polish_active_residual();

            if next_norm < best_ir_norm {
                best_ir_norm = next_norm;
            } else {
                // Revert non-improving IR step.
                for k in 0..(n + m) {
                    self.polish_sol[k] -= self.kkt_rhs[k];
                }

                break;
            }
        }

        // Force exact zero multipliers on inactive rows.
        for i in 0..m {
            if self.polish_active[i] == 0 {
                self.polish_sol[n + i] = 0.0;
            }
        }

        // 5. Validate primal feasibility and dual sign consistency on the full QP.
        let x_pol_bar = &self.polish_sol[..n];
        let y_pol_bar = &self.polish_sol[n..(n + m)];

        // Compute ax_bar = A_scaled * x_pol_bar into self.ax_bar.
        self.a_scaled.mul_vec(x_pol_bar, &mut self.ax_bar);

        // Dual sign check on inequality rows.
        let dual_sign_tol = 1e-9_f64.max(cur_dual_res);

        for i in 0..m {
            let yi_unscaled = self.scaling.c_inv * self.scaling.e[i] * y_pol_bar[i];

            match self.polish_active[i] {
                2 if yi_unscaled < -dual_sign_tol => return false,
                -1 if yi_unscaled > dual_sign_tol => return false,
                _ => {}
            }
        }

        // Project z_pol_bar = clamp(ax_bar, l_scaled, u_scaled) and compute unscaled primal residual.
        let mut pol_prim_res = 0.0_f64;

        for i in 0..m {
            let axi = self.ax_bar[i];
            let zi = axi.clamp(self.l_scaled[i], self.u_scaled[i]);
            let r_unscaled = (axi - zi).abs() * self.scaling.e_inv[i];
            pol_prim_res = pol_prim_res.max(r_unscaled);
        }

        // Compute unscaled dual residual r_dual = c^-1 D^-1 (P_bar x_bar + q_bar + A_bar^T y_bar).
        self.p_scaled.sym_upper_mul_vec(x_pol_bar, &mut self.px_bar);
        self.a_scaled
            .mul_transpose_vec(y_pol_bar, &mut self.aty_bar);

        let mut pol_dual_res = 0.0_f64;

        for j in 0..n {
            let r_bar = self.px_bar[j] + self.q_scaled[j] + self.aty_bar[j];
            let r_unscaled = r_bar.abs() * self.scaling.c_inv * self.scaling.d_inv[j];
            pol_dual_res = pol_dual_res.max(r_unscaled);
        }

        let cur_max = cur_prim_res.max(cur_dual_res);
        let pol_max = pol_prim_res.max(pol_dual_res);

        if !pol_max.is_finite() || pol_max >= cur_max {
            return false;
        }

        // Accept polished solution into scaled state and unscale cleanly.
        self.x_bar.copy_from_slice(&self.polish_sol[..n]);
        self.y_bar.copy_from_slice(&self.polish_sol[n..(n + m)]);

        for i in 0..m {
            self.z_bar[i] = self.ax_bar[i].clamp(self.l_scaled[i], self.u_scaled[i]);
        }

        self.primal_residual = pol_prim_res;
        self.dual_residual = pol_dual_res;

        true
    }

    /// Compute the unregularized active KKT residual into `self.polish_ir_res`
    /// and return its infinity norm.
    fn eval_polish_active_residual(&mut self) -> f64 {
        let n = self.n;
        let m = self.m;

        // Zero inactive duals in polish_sol before multiplying.
        for i in 0..m {
            if self.polish_active[i] == 0 {
                self.polish_sol[n + i] = 0.0;
            }
        }

        let x_pol = &self.polish_sol[..n];
        let y_pol = &self.polish_sol[n..(n + m)];

        self.p_scaled.sym_upper_mul_vec(x_pol, &mut self.px_bar);
        self.a_scaled.mul_transpose_vec(y_pol, &mut self.aty_bar);
        self.a_scaled.mul_vec(x_pol, &mut self.ax_bar);

        let mut max_res = 0.0_f64;

        for j in 0..n {
            let r = -(self.px_bar[j] + self.q_scaled[j] + self.aty_bar[j]);
            self.polish_ir_res[j] = r;
            max_res = max_res.max(r.abs());
        }

        for i in 0..m {
            if self.polish_active[i] != 0 {
                let r = self.polish_rhs_b[i] - self.ax_bar[i];
                self.polish_ir_res[n + i] = r;
                max_res = max_res.max(r.abs());
            } else {
                self.polish_ir_res[n + i] = 0.0;
            }
        }

        max_res
    }
}
