//! Chordal clique decomposition for large sparse semidefinite programs (SDPs).
//!
//! Analyzes the aggregate sparsity graph of `(A, b)` on every
//! [`ConeSpec::PsdTriangle`] block, computes a minimum-degree chordal extension,
//! extracts maximal cliques, merges closely overlapping cliques along a
//! maximum-weight clique tree (preserving the Running Intersection Property),
//! reformulates the PSD constraint via Agler's exact clique-sum decomposition,
//! and reconstructs full original primal (`S`) and Grone maximum-determinant
//! PSD-completed dual (`Z`) matrices on exit.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::SQRT_2;

use gemmstone_core::{Executor, MemBuffer, MemStack, Side, StackReq};
use gemmstone_dense::PivotedLdltWorkspace;
use gemmstone_matrix::{Col, Mat};
use minimancer_core::Result;

use super::ConeSpec;
use super::psd::{psd_svec_index, psd_triangle_dim};
use crate::csc::CscMatrix;
use crate::ipm::ConicIpProblem;

/// Minimum matrix side dimension `r` required before attempting chordal
/// clique decomposition on a `PsdTriangle(r)` cone.
pub(crate) const DEFAULT_CHORDAL_MIN_DIM: usize = 6;

/// Summary of chordal decomposition applied to one original `PsdTriangle(r)` block.
#[derive(Clone, Debug)]
struct DecomposedPsdBlock {
    /// Original cone starting row in `s`/`z`.
    orig_row_start: usize,
    /// Original PSD side dimension `r`.
    orig_side: usize,
    /// Perfect elimination order (used for Grone dual completion when unmerged,
    /// or clique-tree completion order).
    cliques: Vec<Vec<usize>>,
    /// Starting row in the decomposed `s`/`z` vector for each clique PSD cone.
    clique_row_starts: Vec<usize>,
    /// BFS order of cliques from root `0` for Grone PSD completion.
    clique_bfs_order: Vec<usize>,
}

/// Mapping from a non-decomposed cone block in original problem to decomposed problem.
#[derive(Clone, Copy, Debug)]
struct PassthroughBlock {
    orig_row_start: usize,
    decomp_row_start: usize,
    dim: usize,
}

/// Complete chordal reformulation state enabling transparent solve and exact
/// primal/dual reconstruction back to the original problem coordinates.
#[derive(Clone, Debug)]
pub(crate) struct ChordalDecomposition {
    orig_n: usize,
    orig_m: usize,
    /// Number of decomposed cones that replaced original PSD blocks.
    pub(crate) num_decomposed_cones: usize,
    /// Total cliques generated across all decomposed PSD blocks.
    pub(crate) total_cliques: usize,
    passthrough: Vec<PassthroughBlock>,
    decomposed_psds: Vec<DecomposedPsdBlock>,
    /// Decomposed conic problem ready for [`crate::ConicIpWorkspace`].
    pub(crate) decomposed_problem: ConicIpProblem,
}

type CliqueTreeEntry = (Vec<Vec<usize>>, Vec<Option<usize>>, Vec<usize>);

impl ChordalDecomposition {
    /// Attempt chordal clique decomposition on `problem`.
    ///
    /// Returns `Ok(None)` if no `PsdTriangle` cone benefits from chordal
    /// decomposition (e.g., all PSD cones are small or dense).
    ///
    /// # Errors
    ///
    /// Propagates sparse matrix construction errors.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn try_decompose(problem: &ConicIpProblem, min_side: usize) -> Result<Option<Self>> {
        let orig_n = problem.q.len();
        let orig_m = problem.b.len();

        // Precompute which rows of A have any structural nonzeros.
        let mut row_has_a_nnz = vec![false; orig_m];

        for &r in problem.a.row_idx() {
            row_has_a_nnz[r] = true;
        }

        // Inspect each cone to decide whether any PSD cone decomposes cleanly.
        let mut per_cone_cliques: Vec<Option<CliqueTreeEntry>> =
            Vec::with_capacity(problem.cones.len());
        let mut any_decomposed = false;
        let mut row_off = 0_usize;

        for &cone in &problem.cones {
            let cdim = cone.dim();

            if let ConeSpec::PsdTriangle(r) = cone
                && r >= min_side
            {
                let mut adj = build_aggregate_graph(r, row_off, &row_has_a_nnz, &problem.b);
                let raw_cliques = extract_chordal_maximal_cliques(r, &mut adj);

                if raw_cliques.len() >= 2 {
                    let (merged, parents, bfs) = build_and_merge_clique_tree(raw_cliques);

                    // Accept decomposition only if it actually splits into >= 2 smaller cliques
                    // whose combined svec work is smaller than the monolithic cone.
                    let orig_work = r * r * r;
                    let decomp_work: usize = merged.iter().map(|c| c.len().pow(3)).sum();

                    if merged.len() >= 2 && decomp_work < orig_work {
                        any_decomposed = true;
                        per_cone_cliques.push(Some((merged, parents, bfs)));
                        row_off += cdim;
                        continue;
                    }
                }
            }

            per_cone_cliques.push(None);
            row_off += cdim;
        }

        if !any_decomposed {
            return Ok(None);
        }

        // Build row-major lookup of original A rows for fast row copying into decomposed A.
        let mut a_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); orig_m];

        for c in 0..orig_n {
            for k in problem.a.col_ptr()[c]..problem.a.col_ptr()[c + 1] {
                let r = problem.a.row_idx()[k];
                let v = problem.a.values()[k];

                if v != 0.0 {
                    a_rows[r].push((c, v));
                }
            }
        }

        // Assemble decomposed cones, rows of A_tilde, b_tilde, and auxiliary overlap primal vars.
        let mut new_cones: Vec<ConeSpec> = Vec::new();
        let mut a_triplets: Vec<(usize, usize, f64)> = Vec::new();
        let mut b_new: Vec<f64> = Vec::new();
        let mut next_aux_var = orig_n;

        let mut passthrough = Vec::new();
        let mut decomposed_psds = Vec::new();
        let mut num_decomposed_cones = 0_usize;
        let mut total_cliques = 0_usize;

        let mut orig_row_off = 0_usize;

        for (cone_idx, &cone) in problem.cones.iter().enumerate() {
            let cdim = cone.dim();

            if let Some((cliques, _parents, bfs)) = per_cone_cliques[cone_idx].take() {
                let ConeSpec::PsdTriangle(r) = cone else {
                    unreachable!()
                };

                num_decomposed_cones += 1;
                total_cliques += cliques.len();

                let mut clique_row_starts = Vec::with_capacity(cliques.len());

                // Map each global upper-triangular entry (i <= j) to all `(clique_idx, local_svec_idx)`.
                let mut entry_owners: Vec<Vec<(usize, usize)>> = vec![Vec::new(); cdim];

                for (cl_idx, clique) in cliques.iter().enumerate() {
                    let k_side = clique.len();
                    let start = b_new.len();
                    clique_row_starts.push(start);
                    new_cones.push(ConeSpec::PsdTriangle(k_side));
                    b_new.resize(start + psd_triangle_dim(k_side), 0.0);

                    for (local_j, &gj) in clique.iter().enumerate() {
                        for (local_i, &gi) in clique.iter().enumerate().take(local_j + 1) {
                            let global_idx = psd_svec_index(gi, gj);
                            let local_idx = psd_svec_index(local_i, local_j);
                            entry_owners[global_idx].push((cl_idx, local_idx));
                        }
                    }
                }

                // Agler exact clique-sum reformulation:
                // For every entry (i, j) belonging to cliques l_1, ..., l_k:
                //   - First clique row:  A_{(i,j)} x + sum_{m=2..k} t_m + S^{(l_1)}_{ij} = b_{(i,j)}
                //   - Other clique rows: -t_m + S^{(l_m)}_{ij} = 0
                for (global_idx, owners) in entry_owners.iter().enumerate() {
                    if owners.is_empty() {
                        continue;
                    }

                    let orig_row = orig_row_off + global_idx;
                    let (first_cl, first_local) = owners[0];
                    let first_new_row = clique_row_starts[first_cl] + first_local;

                    b_new[first_new_row] = problem.b[orig_row];

                    for &(col, val) in &a_rows[orig_row] {
                        a_triplets.push((first_new_row, col, val));
                    }

                    for &(other_cl, other_local) in &owners[1..] {
                        let aux_col = next_aux_var;
                        next_aux_var += 1;
                        let other_new_row = clique_row_starts[other_cl] + other_local;

                        a_triplets.push((first_new_row, aux_col, 1.0));
                        a_triplets.push((other_new_row, aux_col, -1.0));
                    }
                }

                decomposed_psds.push(DecomposedPsdBlock {
                    orig_row_start: orig_row_off,
                    orig_side: r,
                    cliques,
                    clique_row_starts,
                    clique_bfs_order: bfs,
                });
            } else {
                let decomp_start = b_new.len();
                new_cones.push(cone);

                for k in 0..cdim {
                    let orig_row = orig_row_off + k;
                    let new_row = decomp_start + k;
                    b_new.push(problem.b[orig_row]);

                    for &(col, val) in &a_rows[orig_row] {
                        a_triplets.push((new_row, col, val));
                    }
                }

                passthrough.push(PassthroughBlock {
                    orig_row_start: orig_row_off,
                    decomp_row_start: decomp_start,
                    dim: cdim,
                });
            }

            orig_row_off += cdim;
        }

        let new_n = next_aux_var;
        let new_m = b_new.len();

        // Pad P (upper triangular) with zero columns for auxiliary overlap variables.
        let mut p_col_ptr = problem.p.col_ptr().to_vec();
        let p_nnz = problem.p.nnz();
        p_col_ptr.resize(new_n + 1, p_nnz);
        let p_new = CscMatrix::new(
            new_n,
            new_n,
            p_col_ptr,
            problem.p.row_idx().to_vec(),
            problem.p.values().to_vec(),
        )?;

        let mut q_new = problem.q.clone();
        q_new.resize(new_n, 0.0);

        let a_new = CscMatrix::from_triplets(new_m, new_n, &a_triplets)?;
        let decomposed_problem = ConicIpProblem::new(p_new, q_new, a_new, b_new, new_cones)?;

        Ok(Some(Self {
            orig_n,
            orig_m,
            num_decomposed_cones,
            total_cliques,
            passthrough,
            decomposed_psds,
            decomposed_problem,
        }))
    }

    /// Reconstruct full original `(x, s, z)` from decomposed `(x_d, s_d, z_d)`.
    ///
    /// Primal PSD blocks are summed directly via Agler's exact sum; dual PSD
    /// blocks are completed to full positive semidefinite matrices via Grone's
    /// maximum-determinant Schur-complement completion along the clique tree!
    pub(crate) fn reconstruct(
        &self,
        x_d: &[f64],
        s_d: &[f64],
        z_d: &[f64],
        x_out: &mut [f64],
        s_out: &mut [f64],
        z_out: &mut [f64],
    ) {
        x_out[..self.orig_n].copy_from_slice(&x_d[..self.orig_n]);
        s_out[..self.orig_m].fill(0.0);
        z_out[..self.orig_m].fill(0.0);

        for pb in &self.passthrough {
            s_out[pb.orig_row_start..(pb.orig_row_start + pb.dim)]
                .copy_from_slice(&s_d[pb.decomp_row_start..(pb.decomp_row_start + pb.dim)]);
            z_out[pb.orig_row_start..(pb.orig_row_start + pb.dim)]
                .copy_from_slice(&z_d[pb.decomp_row_start..(pb.decomp_row_start + pb.dim)]);
        }

        for blk in &self.decomposed_psds {
            reconstruct_psd_block(blk, s_d, z_d, s_out, z_out);
        }
    }
}

/// Build undirected adjacency list of off-diagonal entries `(i, j)` (`i < j`)
/// present in `(A, b)` for the PSD block starting at `row_off`.
fn build_aggregate_graph(
    r: usize,
    row_off: usize,
    row_has_a_nnz: &[bool],
    b: &[f64],
) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); r];

    for j in 0..r {
        for i in 0..j {
            let row = row_off + psd_svec_index(i, j);

            if row_has_a_nnz[row] || b[row] != 0.0 {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }

    adj
}

/// Minimum-Degree chordal extension and exact maximal clique extraction.
fn extract_chordal_maximal_cliques(r: usize, adj: &mut [Vec<usize>]) -> Vec<Vec<usize>> {
    let mut eliminated = vec![false; r];
    let mut raw_cliques: Vec<Vec<usize>> = Vec::with_capacity(r);

    for _ in 0..r {
        // Pick uneliminated vertex with smallest current degree.
        let mut best_v = 0_usize;
        let mut best_deg = usize::MAX;

        for v in 0..r {
            if !eliminated[v] {
                let deg = adj[v].iter().filter(|&&u| !eliminated[u]).count();

                if deg < best_deg {
                    best_deg = deg;
                    best_v = v;
                }
            }
        }

        eliminated[best_v] = true;

        let mut neighbors: Vec<usize> = adj[best_v]
            .iter()
            .copied()
            .filter(|&u| !eliminated[u])
            .collect();
        neighbors.sort_unstable();
        neighbors.dedup();

        // Add fill-in edges making `neighbors` a clique.
        for idx_a in 0..neighbors.len() {
            let u = neighbors[idx_a];

            for &w in &neighbors[(idx_a + 1)..] {
                if !adj[u].contains(&w) {
                    adj[u].push(w);
                }

                if !adj[w].contains(&u) {
                    adj[w].push(u);
                }
            }
        }

        let mut clique = Vec::with_capacity(neighbors.len() + 1);
        clique.push(best_v);
        clique.extend_from_slice(&neighbors);
        clique.sort_unstable();
        raw_cliques.push(clique);
    }

    // Filter out non-maximal cliques (any clique that is a subset of another).
    raw_cliques.sort_by_key(|c| core::cmp::Reverse(c.len()));
    let mut maximal: Vec<Vec<usize>> = Vec::new();

    for cand in raw_cliques {
        let is_subset = maximal
            .iter()
            .any(|existing| is_sorted_subset(&cand, existing));

        if !is_subset {
            maximal.push(cand);
        }
    }

    maximal
}

#[inline]
fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    if sub.len() > sup.len() {
        return false;
    }

    let mut j = 0_usize;

    for &x in sub {
        while j < sup.len() && sup[j] < x {
            j += 1;
        }

        if j >= sup.len() || sup[j] != x {
            return false;
        }

        j += 1;
    }

    true
}

#[inline]
fn sorted_intersection_len(a: &[usize], b: &[usize]) -> usize {
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut count = 0_usize;

    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
            core::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }

    count
}

fn sorted_union(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut i = 0_usize;
    let mut j = 0_usize;

    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            core::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            core::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }

    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Build a maximum-weight spanning tree over maximal cliques (guaranteed Running
/// Intersection Property by Blair–Peyton) and merge tightly overlapping small
/// cliques to minimize total factorization + overlap cost.
fn build_and_merge_clique_tree(
    mut cliques: Vec<Vec<usize>>,
) -> (Vec<Vec<usize>>, Vec<Option<usize>>, Vec<usize>) {
    // Greedy merge pass: merge parent/child cliques in the max-weight spanning tree
    // when merging adds little fill (Clarabel / COSMO heuristic: merged^3 <= a^3 + b^3 + 16).
    loop {
        let k = cliques.len();

        if k <= 1 {
            break;
        }

        let (parents, _) = build_max_weight_clique_tree(&cliques);
        let mut best_pair: Option<(usize, usize, isize)> = None;

        for (child, parent_opt) in parents.iter().enumerate() {
            let Some(parent) = *parent_opt else {
                continue;
            };

            let na = cliques[parent].len();
            let nb = cliques[child].len();
            let inter = sorted_intersection_len(&cliques[parent], &cliques[child]);

            if inter == 0 {
                continue;
            }

            let n_union = na + nb - inter;
            let fill_cost =
                (n_union * n_union * n_union) as isize - (na * na * na + nb * nb * nb) as isize;

            if fill_cost <= 24 && n_union <= 12 {
                let replace = match best_pair {
                    None => true,
                    Some((_, _, best_cost)) => fill_cost < best_cost,
                };

                if replace {
                    best_pair = Some((parent, child, fill_cost));
                }
            }
        }

        let Some((p, c, _)) = best_pair else {
            break;
        };

        let merged = sorted_union(&cliques[p], &cliques[c]);
        cliques[p] = merged;
        cliques.swap_remove(c);
    }

    let (parents, bfs) = build_max_weight_clique_tree(&cliques);
    (cliques, parents, bfs)
}

/// Prim's maximum-weight spanning tree over the clique intersection graph.
fn build_max_weight_clique_tree(cliques: &[Vec<usize>]) -> (Vec<Option<usize>>, Vec<usize>) {
    let k = cliques.len();
    let mut in_tree = vec![false; k];
    let mut best_w = vec![0_usize; k];
    let mut best_parent = vec![0_usize; k];
    let mut parents: Vec<Option<usize>> = vec![None; k];
    let mut order = Vec::with_capacity(k);

    if k == 0 {
        return (parents, order);
    }

    in_tree[0] = true;
    order.push(0);

    for v in 1..k {
        best_w[v] = sorted_intersection_len(&cliques[0], &cliques[v]);
        best_parent[v] = 0;
    }

    for _ in 1..k {
        let mut next = None;
        let mut max_w = 0_usize;

        for v in 0..k {
            if !in_tree[v] && (next.is_none() || best_w[v] > max_w) {
                next = Some(v);
                max_w = best_w[v];
            }
        }

        let Some(u) = next else {
            break;
        };

        in_tree[u] = true;
        parents[u] = if max_w > 0 {
            Some(best_parent[u])
        } else {
            None
        };
        order.push(u);

        for v in 0..k {
            if !in_tree[v] {
                let w = sorted_intersection_len(&cliques[u], &cliques[v]);

                if w > best_w[v] {
                    best_w[v] = w;
                    best_parent[v] = u;
                }
            }
        }
    }

    (parents, order)
}

/// Reconstruct full primal PSD matrix `S = sum_l E_l^T S^(l) E_l` and full dual
/// PSD matrix `Z` (completed via Grone's exact Schur-complement PSD completion
/// along the clique tree!).
fn reconstruct_psd_block(
    blk: &DecomposedPsdBlock,
    s_d: &[f64],
    z_d: &[f64],
    s_out: &mut [f64],
    z_out: &mut [f64],
) {
    let r = blk.orig_side;
    let orig_start = blk.orig_row_start;

    // 1. Primal reconstruction: exact sum of clique PSD matrices.
    for (cl_idx, clique) in blk.cliques.iter().enumerate() {
        let start = blk.clique_row_starts[cl_idx];

        for (lj, &gj) in clique.iter().enumerate() {
            for (li, &gi) in clique.iter().enumerate().take(lj + 1) {
                let local_idx = psd_svec_index(li, lj);
                let global_idx = psd_svec_index(gi, gj);
                s_out[orig_start + global_idx] += s_d[start + local_idx];
            }
        }
    }

    // 2. Dual reconstruction: scatter clique entries into dense r x r Z, then
    //    complete missing off-clique entries via Grone's maximum-determinant
    //    PSD completion along the RIP clique tree!
    let mut z_full = Mat::<f64>::zeros(r, r);
    let mut known_verts: Vec<bool> = vec![false; r];
    let mut ldlt = PivotedLdltWorkspace::new();
    let mut scratch = MemBuffer::new(StackReq::EMPTY);

    for &cl_idx in &blk.clique_bfs_order {
        let clique = &blk.cliques[cl_idx];
        let start = blk.clique_row_starts[cl_idx];

        // Stamp this clique's exact dual submatrix into z_full.
        for (lj, &gj) in clique.iter().enumerate() {
            for (li, &gi) in clique.iter().enumerate().take(lj + 1) {
                let raw = z_d[start + psd_svec_index(li, lj)];
                let val = if gi == gj { raw } else { raw / SQRT_2 };
                z_full[(gi, gj)] = val;
                z_full[(gj, gi)] = val;
            }
        }

        // Partition vertices into separator S = clique ∩ known, new N = clique \ known,
        // and external E = known \ clique.
        let mut sep: Vec<usize> = Vec::new();
        let mut new_v: Vec<usize> = Vec::new();

        for &v in clique {
            if known_verts[v] {
                sep.push(v);
            } else {
                new_v.push(v);
            }
        }

        let mut ext: Vec<usize> = Vec::new();

        for (v, &is_known) in known_verts.iter().enumerate() {
            if is_known && !clique.contains(&v) {
                ext.push(v);
            }
        }

        // Complete Z[new_v, ext] = Z[new_v, sep] * (Z[sep, sep] + eps I)^{-1} * Z[sep, ext].
        if !sep.is_empty() && !new_v.is_empty() && !ext.is_empty() {
            let ns = sep.len();
            let mut z_ss = Mat::<f64>::zeros(ns, ns);
            let mut max_diag = 1.0_f64;

            for a in 0..ns {
                max_diag = max_diag.max(z_full[(sep[a], sep[a])].abs());

                for b in 0..=a {
                    let v = z_full[(sep[a], sep[b])];
                    z_ss[(a, b)] = v;
                    z_ss[(b, a)] = v;
                }
            }

            let reg = 1e-12 * max_diag;

            for a in 0..ns {
                z_ss[(a, a)] += reg;
            }

            if let Ok(fac) = ldlt.factor(
                z_ss.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut scratch)),
            ) {
                let mut rhs = Col::<f64>::zeros(ns);

                for &nv in &new_v {
                    for a in 0..ns {
                        rhs[a] = z_full[(nv, sep[a])];
                    }

                    if fac.solve_in_place(rhs.view_mut().into_matrix()).is_ok() {
                        for &ev in &ext {
                            let mut acc = 0.0_f64;

                            for a in 0..ns {
                                acc += rhs[a] * z_full[(sep[a], ev)];
                            }

                            z_full[(nv, ev)] = acc;
                            z_full[(ev, nv)] = acc;
                        }
                    }
                }
            }
        }

        for &v in &new_v {
            known_verts[v] = true;
        }
    }

    // Pack completed full symmetric dual matrix Z back to svec.
    for j in 0..r {
        for i in 0..j {
            z_out[orig_start + psd_svec_index(i, j)] = SQRT_2 * z_full[(i, j)];
        }

        z_out[orig_start + psd_svec_index(j, j)] = z_full[(j, j)];
    }
}
