//! Gebremedhin–Manne–Pothen symmetric sparse Hessian graph coloring
//! (`SparseHessianColoring`) for recovering exact sparse Hessians in $O(\chi)$
//! Hessian-vector products with zero dense matrix allocation and zero warm-loop
//! heap allocations.
//!
//! Supports both:
//! - **Star coloring** ([`ColoringKind::Star`]): direct symmetric recovery with
//!   zero back-substitution and zero rounding-error accumulation; achieves
//!   $\chi = 2$ on star/bus graphs (vs. $n$ for distance-2 coloring).
//! - **Acyclic coloring** ([`ColoringKind::Acyclic`]): minimum-color symmetric
//!   coloring with an offline-compiled leaf-peeling tree substitution schedule.

use alloc::vec;
use alloc::vec::Vec;

use minimancer_core::{Error, HessianVectorProduct, Result, SparseEntry};

/// Symmetric graph coloring strategy for sparse Hessian compression.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ColoringKind {
    /// Star coloring (direct $O(1)$ spoke lookup per off-diagonal entry, zero substitution).
    #[default]
    Star,
    /// Acyclic coloring (offline-compiled leaf-peeling tree substitution, minimal colors).
    Acyclic,
}

/// Vertex ordering heuristic applied prior to greedy coloring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VertexOrdering {
    /// Smallest-Last (SL) bucket-queue ordering ($O(|V| + |E|)$, default).
    #[default]
    SmallestLast,
    /// Largest-First (LF) descending-degree ordering ($O(|V| + |E|)$).
    LargestFirst,
    /// Natural vertex index order `0..n`.
    Natural,
}

/// Compressed sparse matrix pattern (`CSR` or `CSC`) paired with a
/// [`SparseHessianColoring`] recovery map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseCompressedPattern {
    /// Matrix dimension $n$.
    pub dim: usize,
    /// Major-axis pointers (`len == dim + 1`).
    pub ptrs: Vec<usize>,
    /// Minor-axis indices (`len == nnz`).
    pub indices: Vec<usize>,
    /// Mapping from each compressed slot to the canonical lower-triangular
    /// pattern index (`len == nnz`).
    pub slot_to_lower: Vec<usize>,
}

/// One step in the compiled zero-allocation recovery schedule for an undirected edge.
#[derive(Clone, Debug)]
struct RecoveryStep {
    /// Index of the undirected edge (`0..num_edges`) whose value is being recovered.
    edge_id: usize,
    /// Color whose HVP vector is read (`hv[seed_color][eval_row]`).
    seed_color: usize,
    /// Row index in `hv[seed_color]` to read.
    eval_row: usize,
    /// Range in `sub_edge_ids` of already-recovered edges to subtract (empty for Star coloring!).
    sub_start: usize,
    /// Number of already-recovered edges to subtract.
    sub_len: usize,
}

/// Pre-allocated scratch workspace guaranteeing **zero heap allocations** during
/// sparse Hessian recovery via [`SparseHessianColoring`].
pub struct SparseHessianRecoveryWorkspace {
    dim: usize,
    num_colors: usize,
    num_edges: usize,
    seed: Vec<f64>,
    hv_mat: Vec<f64>,
    edge_vals: Vec<f64>,
}

impl SparseHessianRecoveryWorkspace {
    /// Pre-allocate all recovery buffers for a compiled [`SparseHessianColoring`].
    #[must_use]
    pub fn new(coloring: &SparseHessianColoring) -> Self {
        let dim = coloring.dim();
        let num_colors = coloring.num_colors();
        let num_edges = coloring.num_off_diag_edges();

        Self {
            dim,
            num_colors,
            num_edges,
            seed: vec![0.0_f64; dim],
            hv_mat: vec![0.0_f64; num_colors * dim],
            edge_vals: vec![0.0_f64; num_edges],
        }
    }
}

/// Compiled symmetric sparse Hessian coloring and zero-allocation HVP recovery plan.
#[derive(Clone, Debug)]
pub struct SparseHessianColoring {
    dim: usize,
    kind: ColoringKind,
    ordering: VertexOrdering,
    num_colors: usize,
    colors: Vec<usize>,
    /// Grouped vertices per color for $O(n)$ total seed construction.
    color_ptrs: Vec<usize>,
    color_verts: Vec<usize>,
    /// Canonical deduplicated lower-triangular pattern (`row >= col`).
    lower_pattern: Vec<SparseEntry>,
    /// Mapping from caller's input pattern index -> `Option<edge_id>` (`None` for diagonals)
    /// and diagonal vertex index.
    input_is_diag: Vec<bool>,
    input_target_id: Vec<usize>,
    /// Compiled recovery steps in exact topological evaluation order.
    steps: Vec<RecoveryStep>,
    /// Flat list of previously recovered `edge_id`s subtracted in Acyclic steps.
    sub_edge_ids: Vec<usize>,
}

impl SparseHessianColoring {
    /// Analyze a symmetric Hessian sparsity pattern (lower triangle or full
    /// symmetric entries), compute a [`ColoringKind`] symmetric coloring, and
    /// compile a zero-allocation recovery schedule.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or out-of-bounds sparsity indices.
    pub fn analyze(
        dim: usize,
        pattern: &[SparseEntry],
        kind: ColoringKind,
        ordering: VertexOrdering,
    ) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter(
                "SparseHessianColoring requires dim >= 1",
            ));
        }

        // Canonicalize every pattern entry to lower triangle (row >= col) and extract
        // unique undirected off-diagonal edges.
        let mut canon_edges: Vec<(usize, usize, usize)> = Vec::new();
        let mut input_is_diag = Vec::with_capacity(pattern.len());
        let mut input_target_id = vec![0_usize; pattern.len()];

        for (idx, &e) in pattern.iter().enumerate() {
            if e.row >= dim || e.col >= dim {
                return Err(Error::InvalidParameter(
                    "Hessian sparsity index out of bounds",
                ));
            }

            if e.row == e.col {
                input_is_diag.push(true);
                input_target_id[idx] = e.row;
            } else {
                let (r, c) = if e.row > e.col {
                    (e.row, e.col)
                } else {
                    (e.col, e.row)
                };
                input_is_diag.push(false);
                canon_edges.push((r, c, idx));
            }
        }

        canon_edges.sort_unstable();

        // Deduplicate undirected edges and build adjacency list with edge IDs.
        let mut unique_edges: Vec<(usize, usize)> = Vec::new();
        let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); dim];

        for &(r, c, orig_idx) in &canon_edges {
            let edge_id = match unique_edges.last() {
                Some(&(pr, pc)) if pr == r && pc == c => unique_edges.len() - 1,
                _ => {
                    let id = unique_edges.len();
                    unique_edges.push((r, c));
                    adj[r].push((c, id));
                    adj[c].push((r, id));
                    id
                }
            };
            input_target_id[orig_idx] = edge_id;
        }

        // Build canonical deduplicated lower-triangular pattern for CSR/CSC builders.
        let mut lower_pattern: Vec<SparseEntry> = pattern
            .iter()
            .map(|&e| {
                if e.row >= e.col {
                    e
                } else {
                    SparseEntry::new(e.col, e.row)
                }
            })
            .collect();
        lower_pattern.sort_unstable();
        lower_pattern.dedup();

        // Order vertices.
        let order = compute_vertex_ordering(dim, &adj, ordering);

        // Compute symmetric coloring + recovery plan.
        let (colors, num_colors, steps, sub_edge_ids) = match kind {
            ColoringKind::Star => {
                let (colors, num_colors, edge_hubs) =
                    star_coloring_gmp(dim, &adj, &unique_edges, &order);
                let steps = compile_star_recovery(&colors, &unique_edges, &edge_hubs);
                (colors, num_colors, steps, Vec::new())
            }
            ColoringKind::Acyclic => {
                let (colors, num_colors) = acyclic_coloring_gmp(dim, &adj, &unique_edges, &order);
                let (steps, sub_edge_ids) =
                    compile_acyclic_recovery(dim, &colors, &adj, &unique_edges)?;
                (colors, num_colors, steps, sub_edge_ids)
            }
        };

        // Group vertices by color for fast O(n) seed construction.
        let mut color_counts = vec![0_usize; num_colors];

        for &c in &colors {
            color_counts[c] += 1;
        }

        let mut color_ptrs = Vec::with_capacity(num_colors + 1);
        color_ptrs.push(0);
        let mut sum = 0_usize;

        for &cnt in &color_counts {
            sum += cnt;
            color_ptrs.push(sum);
        }

        let mut color_verts = vec![0_usize; dim];
        let mut cursors = color_ptrs[..num_colors].to_vec();

        for (v, &c) in colors.iter().enumerate() {
            color_verts[cursors[c]] = v;
            cursors[c] += 1;
        }

        Ok(Self {
            dim,
            kind,
            ordering,
            num_colors,
            colors,
            color_ptrs,
            color_verts,
            lower_pattern,
            input_is_diag,
            input_target_id,
            steps,
            sub_edge_ids,
        })
    }

    /// Matrix dimension $n$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Coloring algorithm used.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> ColoringKind {
        self.kind
    }

    /// Vertex ordering heuristic used.
    #[inline]
    #[must_use]
    pub const fn ordering(&self) -> VertexOrdering {
        self.ordering
    }

    /// Number of colors $\chi$ (equal to the exact number of HVP calls required!).
    #[inline]
    #[must_use]
    pub const fn num_colors(&self) -> usize {
        self.num_colors
    }

    /// HVP compression ratio `dim / num_colors`.
    #[inline]
    #[must_use]
    pub fn compression_factor(&self) -> f64 {
        (self.dim as f64) / (self.num_colors.max(1) as f64)
    }

    /// Color assigned to each vertex `0..dim`.
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[usize] {
        &self.colors
    }

    /// Number of unique off-diagonal undirected edges in the pattern.
    #[inline]
    #[must_use]
    pub fn num_off_diag_edges(&self) -> usize {
        self.steps.len()
    }

    /// Build a symmetric full CSR pattern `(row_ptrs, col_indices)` mapped to
    /// the original input pattern indices so [`Self::recover_compressed_in_place`]
    /// writes directly into a CSR value slice with zero allocations.
    #[must_use]
    pub fn build_symmetric_csr_pattern(
        &self,
        input_pattern: &[SparseEntry],
    ) -> SparseCompressedPattern {
        build_compressed_pattern(self.dim, input_pattern, true, false)
    }

    /// Build a lower-triangular CSC pattern `(col_ptrs, row_indices)` mapped to
    /// the original input pattern indices (matching `SparseLdlt` / `SparseKktWorkspace`
    /// CSC layout) with zero-allocation recovery via [`Self::recover_compressed_in_place`].
    #[must_use]
    pub fn build_lower_csc_pattern(
        &self,
        input_pattern: &[SparseEntry],
    ) -> SparseCompressedPattern {
        build_compressed_pattern(self.dim, input_pattern, false, true)
    }

    /// Build a full symmetric CSC pattern `(col_ptrs, row_indices)` mapped to
    /// the original input pattern indices.
    #[must_use]
    pub fn build_symmetric_csc_pattern(
        &self,
        input_pattern: &[SparseEntry],
    ) -> SparseCompressedPattern {
        build_compressed_pattern(self.dim, input_pattern, true, true)
    }

    /// Recover exact sparse Hessian values into `values_out` (aligned 1-to-1
    /// with the `pattern` passed to [`Self::analyze`]) using strictly
    /// [`Self::num_colors`] HVP evaluations and **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects slice or workspace dimension mismatches or propagates HVP errors.
    pub fn recover_lower_values_in_place<F>(
        &self,
        mut eval_hvp: F,
        ws: &mut SparseHessianRecoveryWorkspace,
        values_out: &mut [f64],
    ) -> Result<()>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    {
        if values_out.len() != self.input_is_diag.len() {
            return Err(Error::DimensionMismatch {
                expected: self.input_is_diag.len(),
                actual: values_out.len(),
            });
        }

        self.run_hvp_and_peel(&mut eval_hvp, ws)?;

        for (idx, slot) in values_out.iter_mut().enumerate() {
            if self.input_is_diag[idx] {
                let v = self.input_target_id[idx];
                let c = self.colors[v];
                *slot = ws.hv_mat[c * self.dim + v];
            } else {
                let eid = self.input_target_id[idx];
                *slot = ws.edge_vals[eid];
            }
        }

        Ok(())
    }

    /// Convenience wrapper recovering the sparse Hessian of any
    /// [`HessianVectorProduct`] objective at point `x` into `values_out`
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Propagates dimension mismatches or [`HessianVectorProduct::eval_hvp`] errors.
    pub fn recover_objective_hessian_in_place<P: HessianVectorProduct + ?Sized>(
        &self,
        problem: &P,
        x: &[f64],
        ws: &mut SparseHessianRecoveryWorkspace,
        values_out: &mut [f64],
    ) -> Result<()> {
        if problem.dim() != self.dim || x.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }

        self.recover_lower_values_in_place(|v, hv| problem.eval_hvp(x, v, hv), ws, values_out)
    }

    /// Recover exact sparse Hessian values directly into a CSR or CSC value
    /// buffer described by `compressed` (built via
    /// [`Self::build_symmetric_csr_pattern`], [`Self::build_lower_csc_pattern`],
    /// or [`Self::build_symmetric_csc_pattern`]) with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects slice or workspace mismatches or propagates HVP errors.
    pub fn recover_compressed_in_place<F>(
        &self,
        mut eval_hvp: F,
        compressed: &SparseCompressedPattern,
        ws: &mut SparseHessianRecoveryWorkspace,
        values_out: &mut [f64],
    ) -> Result<()>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    {
        if compressed.dim != self.dim || values_out.len() != compressed.slot_to_lower.len() {
            return Err(Error::DimensionMismatch {
                expected: compressed.slot_to_lower.len(),
                actual: values_out.len(),
            });
        }

        self.run_hvp_and_peel(&mut eval_hvp, ws)?;

        for (slot, &orig_idx) in values_out.iter_mut().zip(compressed.slot_to_lower.iter()) {
            if self.input_is_diag[orig_idx] {
                let v = self.input_target_id[orig_idx];
                let c = self.colors[v];
                *slot = ws.hv_mat[c * self.dim + v];
            } else {
                let eid = self.input_target_id[orig_idx];
                *slot = ws.edge_vals[eid];
            }
        }

        Ok(())
    }

    /// Canonical deduplicated lower-triangular sparsity pattern.
    #[inline]
    #[must_use]
    pub fn canonical_lower_pattern(&self) -> &[SparseEntry] {
        &self.lower_pattern
    }

    fn run_hvp_and_peel<F>(
        &self,
        eval_hvp: &mut F,
        ws: &mut SparseHessianRecoveryWorkspace,
    ) -> Result<()>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    {
        if ws.dim != self.dim
            || ws.num_colors != self.num_colors
            || ws.num_edges != self.steps.len()
        {
            return Err(Error::InvalidParameter(
                "SparseHessianRecoveryWorkspace does not match coloring dimensions",
            ));
        }

        // Execute exactly `num_colors` HVP evaluations (zero allocations!).
        ws.seed.fill(0.0);

        for c in 0..self.num_colors {
            let start = self.color_ptrs[c];
            let end = self.color_ptrs[c + 1];

            for &v in &self.color_verts[start..end] {
                ws.seed[v] = 1.0;
            }

            let hv_slice = &mut ws.hv_mat[c * self.dim..(c + 1) * self.dim];
            eval_hvp(&ws.seed, hv_slice)?;

            for &v in &self.color_verts[start..end] {
                ws.seed[v] = 0.0;
            }
        }

        // Execute compiled direct (Star) or leaf-peeling substitution (Acyclic) schedule.
        for step in &self.steps {
            let mut val = ws.hv_mat[step.seed_color * self.dim + step.eval_row];
            let sub_end = step.sub_start + step.sub_len;

            for &sub_eid in &self.sub_edge_ids[step.sub_start..sub_end] {
                val -= ws.edge_vals[sub_eid];
            }

            ws.edge_vals[step.edge_id] = val;
        }

        Ok(())
    }
}

fn build_compressed_pattern(
    dim: usize,
    input_pattern: &[SparseEntry],
    full_symmetric: bool,
    col_major: bool,
) -> SparseCompressedPattern {
    let mut triplets: Vec<(usize, usize, usize)> = Vec::new();

    for (orig_idx, &e) in input_pattern.iter().enumerate() {
        let (r, c) = if e.row >= e.col {
            (e.row, e.col)
        } else {
            (e.col, e.row)
        };

        if col_major {
            triplets.push((c, r, orig_idx));

            if full_symmetric && r != c {
                triplets.push((r, c, orig_idx));
            }
        } else {
            triplets.push((r, c, orig_idx));

            if full_symmetric && r != c {
                triplets.push((c, r, orig_idx));
            }
        }
    }

    triplets.sort_unstable_by_key(|&(maj, min, _)| (maj, min));
    triplets.dedup_by_key(|t| (t.0, t.1));

    let mut ptrs = vec![0_usize; dim + 1];
    let mut indices = Vec::with_capacity(triplets.len());
    let mut slot_to_lower = Vec::with_capacity(triplets.len());

    for &(maj, min, orig_idx) in &triplets {
        ptrs[maj + 1] += 1;
        indices.push(min);
        slot_to_lower.push(orig_idx);
    }

    for i in 0..dim {
        ptrs[i + 1] += ptrs[i];
    }

    SparseCompressedPattern {
        dim,
        ptrs,
        indices,
        slot_to_lower,
    }
}

/// $O(|V| + |E|)$ vertex ordering (Smallest-Last, Largest-First, or Natural).
fn compute_vertex_ordering(
    dim: usize,
    adj: &[Vec<(usize, usize)>],
    ordering: VertexOrdering,
) -> Vec<usize> {
    match ordering {
        VertexOrdering::Natural => (0..dim).collect(),
        VertexOrdering::LargestFirst => {
            let max_deg = adj.iter().map(Vec::len).max().unwrap_or(0);
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_deg + 1];

            for (v, nbrs) in adj.iter().enumerate() {
                buckets[nbrs.len()].push(v);
            }

            let mut order = Vec::with_capacity(dim);

            for bucket in buckets.iter().rev() {
                order.extend_from_slice(bucket);
            }

            order
        }
        VertexOrdering::SmallestLast => {
            let max_deg = adj.iter().map(Vec::len).max().unwrap_or(0);
            let mut deg: Vec<usize> = adj.iter().map(Vec::len).collect();
            let mut removed = vec![false; dim];
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_deg + 1];

            for (v, &d) in deg.iter().enumerate() {
                buckets[d].push(v);
            }

            let mut reverse_order = Vec::with_capacity(dim);
            let mut min_deg = 0_usize;

            while reverse_order.len() < dim {
                while min_deg <= max_deg && buckets[min_deg].is_empty() {
                    min_deg += 1;
                }

                if min_deg > max_deg {
                    break;
                }

                let Some(v) = buckets[min_deg].pop() else {
                    continue;
                };

                if removed[v] || deg[v] != min_deg {
                    continue;
                }

                removed[v] = true;
                reverse_order.push(v);

                for &(u, _) in &adj[v] {
                    if !removed[u] && deg[u] > 0 {
                        deg[u] -= 1;
                        let du = deg[u];
                        buckets[du].push(u);

                        if du < min_deg {
                            min_deg = du;
                        }
                    }
                }
            }

            reverse_order.reverse();
            reverse_order
        }
    }
}

/// Union-Find with path compression for edge star/tree tracking.
struct EdgeDsu {
    parent: Vec<usize>,
    hub: Vec<Option<usize>>,
}

impl EdgeDsu {
    fn new(num_edges: usize) -> Self {
        Self {
            parent: (0..num_edges).collect(),
            hub: vec![None; num_edges],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }

        x
    }

    fn union_with_hub(&mut self, a: usize, b: usize, hub_vertex: Option<usize>) {
        let ra = self.find(a);
        let rb = self.find(b);

        if ra != rb {
            self.parent[rb] = ra;
        }

        if hub_vertex.is_some() {
            self.hub[ra] = hub_vertex;
        }
    }
}

/// Gebremedhin–Manne–Pothen Algorithm 4.1: exact Star Coloring with 2-colored
/// star hub tracking (`O(|E| * avg_deg)`).
fn star_coloring_gmp(
    dim: usize,
    adj: &[Vec<(usize, usize)>],
    unique_edges: &[(usize, usize)],
    order: &[usize],
) -> (Vec<usize>, usize, Vec<Option<usize>>) {
    let mut colors = vec![usize::MAX; dim];
    let mut dsu = EdgeDsu::new(unique_edges.len());

    // Timestamped marker arrays for O(1) clearing per vertex.
    let mut forbidden = vec![usize::MAX; dim + 1];
    let mut seen_nbr_color = vec![usize::MAX; dim + 1];
    let mut first_nbr_vertex = vec![0_usize; dim + 1];
    let mut first_nbr_edge = vec![0_usize; dim + 1];
    let mut multi_nbr_color = vec![usize::MAX; dim + 1];

    let mut num_colors = 0_usize;

    for (stamp, &v) in order.iter().enumerate() {
        // 1. Mark distance-1 neighbor colors forbidden and detect repeated neighbor colors.
        for &(w, eid_vw) in &adj[v] {
            let cw = colors[w];

            if cw == usize::MAX {
                continue;
            }

            forbidden[cw] = stamp;

            if seen_nbr_color[cw] == stamp {
                multi_nbr_color[cw] = stamp;
            } else {
                seen_nbr_color[cw] = stamp;
                first_nbr_vertex[cw] = w;
                first_nbr_edge[cw] = eid_vw;
            }
        }

        // 2. Prevent any 2-colored P_4 path containing `v`.
        for &(w, _) in &adj[v] {
            let cw = colors[w];

            if cw == usize::MAX {
                continue;
            }

            let v_has_multi_cw = multi_nbr_color[cw] == stamp;

            for &(x, eid_wx) in &adj[w] {
                if x == v {
                    continue;
                }

                let cx = colors[x];

                if cx == usize::MAX {
                    continue;
                }

                if v_has_multi_cw {
                    // Case B: x(cx) - w(cw) - v(cx) - w2(cw) would be a 2-colored P_4!
                    forbidden[cx] = stamp;
                } else {
                    // Case A: v(cx) - w(cw) - x(cx) - y(cw) is a 2-colored P_4 iff
                    // `x` is already the hub of the (cw, cx)-star containing (w, x)!
                    let root = dsu.find(eid_wx);

                    if dsu.hub[root] == Some(x) {
                        forbidden[cx] = stamp;
                    }
                }
            }
        }

        // 3. Assign smallest permissible color to `v`.
        let mut chosen = 0_usize;

        while forbidden[chosen] == stamp {
            chosen += 1;
        }

        colors[v] = chosen;

        if chosen + 1 > num_colors {
            num_colors = chosen + 1;
        }

        // 4. Update 2-colored star DSU and hubs for all incident edges (v, w).
        for &(w, eid_vw) in &adj[v] {
            let cw = colors[w];

            if cw == usize::MAX {
                continue;
            }

            if multi_nbr_color[cw] == stamp {
                // `v` has >= 2 neighbors of color `cw` -> `v` is the hub of this (chosen, cw) star!
                let first_e = first_nbr_edge[cw];
                dsu.union_with_hub(first_e, eid_vw, Some(v));
            } else {
                // Check if `w` already has a neighbor `x != v` with color `chosen` -> `w` becomes hub!
                for &(x, eid_wx) in &adj[w] {
                    if x != v && colors[x] == chosen {
                        dsu.union_with_hub(eid_wx, eid_vw, Some(w));
                    }
                }
            }
        }
    }

    // Resolve final hub per edge.
    let mut edge_hubs = Vec::with_capacity(unique_edges.len());

    for eid in 0..unique_edges.len() {
        let root = dsu.find(eid);
        edge_hubs.push(dsu.hub[root]);
    }

    (colors, num_colors.max(1), edge_hubs)
}

/// Compile zero-substitution Star recovery schedule (`sub_len == 0` for every edge!).
fn compile_star_recovery(
    colors: &[usize],
    unique_edges: &[(usize, usize)],
    edge_hubs: &[Option<usize>],
) -> Vec<RecoveryStep> {
    let mut steps = Vec::with_capacity(unique_edges.len());

    for (edge_id, &(u, v)) in unique_edges.iter().enumerate() {
        let (seed_color, eval_row) = match edge_hubs[edge_id] {
            Some(hub) if hub == v => (colors[v], u),
            _ => (colors[u], v),
        };

        steps.push(RecoveryStep {
            edge_id,
            seed_color,
            eval_row,
            sub_start: 0,
            sub_len: 0,
        });
    }

    steps
}

/// Gebremedhin–Manne–Pothen Algorithm 4.2: exact Acyclic Coloring preventing
/// every 2-colored cycle via DSU tree tracking.
fn acyclic_coloring_gmp(
    dim: usize,
    adj: &[Vec<(usize, usize)>],
    unique_edges: &[(usize, usize)],
    order: &[usize],
) -> (Vec<usize>, usize) {
    let mut colors = vec![usize::MAX; dim];
    let mut dsu = EdgeDsu::new(unique_edges.len());

    let mut forbidden = vec![usize::MAX; dim + 1];
    let mut visited_tree_stamp = vec![usize::MAX; unique_edges.len()];
    let mut visited_tree_via_w = vec![usize::MAX; unique_edges.len()];
    let mut nbr_color_stamp = vec![usize::MAX; dim + 1];
    let mut nbr_color_edge = vec![0_usize; dim + 1];

    let mut num_colors = 0_usize;

    for (stamp, &v) in order.iter().enumerate() {
        // 1. Proper coloring: forbid colors of already-colored neighbors.
        for &(w, _) in &adj[v] {
            let cw = colors[w];

            if cw != usize::MAX {
                forbidden[cw] = stamp;
            }
        }

        // 2. Cycle prevention: if two DISTINCT colored neighbors `w1 != w2` of `v`
        //    both touch the SAME 2-colored tree of colors `(cw, cx)`, then giving `v`
        //    color `cx` would close a 2-colored cycle!
        for &(w, _) in &adj[v] {
            let cw = colors[w];

            if cw == usize::MAX {
                continue;
            }

            for &(x, eid_wx) in &adj[w] {
                if x == v {
                    continue;
                }

                let cx = colors[x];

                if cx == usize::MAX || forbidden[cx] == stamp {
                    continue;
                }

                let root = dsu.find(eid_wx);

                if visited_tree_stamp[root] == stamp {
                    if visited_tree_via_w[root] != w {
                        forbidden[cx] = stamp;
                    }
                } else {
                    visited_tree_stamp[root] = stamp;
                    visited_tree_via_w[root] = w;
                }
            }
        }

        // 3. Assign smallest permissible color to `v`.
        let mut chosen = 0_usize;

        while forbidden[chosen] == stamp {
            chosen += 1;
        }

        colors[v] = chosen;

        if chosen + 1 > num_colors {
            num_colors = chosen + 1;
        }

        // 4. Union newly colored edges into their 2-colored trees.
        for &(w, eid_vw) in &adj[v] {
            let cw = colors[w];

            if cw == usize::MAX {
                continue;
            }

            // Union (v, w) with any prior incident edge (v, w2) of the same color cw.
            if nbr_color_stamp[cw] == stamp {
                dsu.union_with_hub(nbr_color_edge[cw], eid_vw, None);
            } else {
                nbr_color_stamp[cw] = stamp;
                nbr_color_edge[cw] = eid_vw;
            }

            // Union (v, w) with any existing (w, x) where color[x] == chosen.
            for &(x, eid_wx) in &adj[w] {
                if x != v && colors[x] == chosen {
                    dsu.union_with_hub(eid_wx, eid_vw, None);
                }
            }
        }
    }

    (colors, num_colors.max(1))
}

/// Compile exact leaf-peeling substitution schedule for an Acyclic coloring.
fn compile_acyclic_recovery(
    dim: usize,
    colors: &[usize],
    adj: &[Vec<(usize, usize)>],
    unique_edges: &[(usize, usize)],
) -> Result<(Vec<RecoveryStep>, Vec<usize>)> {
    let m = unique_edges.len();

    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    // Group edges by unordered color pair (c_lo, c_hi).
    let mut pair_edges: Vec<(usize, usize, usize)> = Vec::with_capacity(m);

    for (eid, &(u, v)) in unique_edges.iter().enumerate() {
        let cu = colors[u];
        let cv = colors[v];
        let (c_lo, c_hi) = if cu < cv { (cu, cv) } else { (cv, cu) };
        pair_edges.push((c_lo, c_hi, eid));
    }

    pair_edges.sort_unstable();

    let mut steps = Vec::with_capacity(m);
    let mut sub_edge_ids = Vec::new();
    let mut deg = vec![0_usize; dim];
    let mut edge_done = vec![false; m];
    let mut active_verts = Vec::new();
    let mut queue = Vec::new();

    // Process each 2-colored forest independently.
    let mut idx = 0_usize;

    while idx < m {
        let c_lo = pair_edges[idx].0;
        let c_hi = pair_edges[idx].1;
        let mut end = idx + 1;

        while end < m && pair_edges[end].0 == c_lo && pair_edges[end].1 == c_hi {
            end += 1;
        }

        active_verts.clear();
        queue.clear();

        for &(_, _, eid) in &pair_edges[idx..end] {
            let (u, v) = unique_edges[eid];

            if deg[u] == 0 {
                active_verts.push(u);
            }

            if deg[v] == 0 {
                active_verts.push(v);
            }

            deg[u] += 1;
            deg[v] += 1;
        }

        for &v in &active_verts {
            if deg[v] == 1 {
                queue.push(v);
            }
        }

        let mut peeled_here = 0_usize;
        let mut q_head = 0_usize;

        while q_head < queue.len() {
            let leaf = queue[q_head];
            q_head += 1;

            if deg[leaf] != 1 {
                continue;
            }

            let leaf_color = colors[leaf];
            let other_color = if leaf_color == c_lo { c_hi } else { c_lo };

            // Find the unique unpeeled edge incident to `leaf` in this 2-colored forest,
            // and record all already-peeled edges at `leaf` touching `other_color` to subtract!
            let mut target_edge: Option<(usize, usize)> = None;
            let sub_start = sub_edge_ids.len();

            for &(nbr, eid) in &adj[leaf] {
                if colors[nbr] != other_color {
                    continue;
                }

                if edge_done[eid] {
                    sub_edge_ids.push(eid);
                } else {
                    target_edge = Some((nbr, eid));
                }
            }

            let sub_len = sub_edge_ids.len() - sub_start;

            if let Some((nbr, eid)) = target_edge {
                edge_done[eid] = true;
                deg[leaf] -= 1;
                deg[nbr] -= 1;
                peeled_here += 1;

                steps.push(RecoveryStep {
                    edge_id: eid,
                    seed_color: other_color,
                    eval_row: leaf,
                    sub_start,
                    sub_len,
                });

                if deg[nbr] == 1 {
                    queue.push(nbr);
                }
            }
        }

        for &v in &active_verts {
            deg[v] = 0;
        }

        if peeled_here != end - idx {
            return Err(Error::LinearAlgebra(
                "acyclic coloring invariant violated: detected 2-colored cycle",
            ));
        }

        idx = end;
    }

    Ok((steps, sub_edge_ids))
}
