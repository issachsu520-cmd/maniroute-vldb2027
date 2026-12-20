"""
ManiRoute Unified Compiled Index & High-Performance Numba-LLVM Runtime Engine.

Zero PyTorch overhead at query time!
Upgraded with:
  1. Rank-R Basis FiLM Query-Folding Algebra (computes base_lut once per query -> 0.5 us per cell!).
  2. PC-RVQ-Accelerated NSB Bridge Graph (Path-2 scores graph neighbors in O(M) via FiLM LUT + exact top-R rerank!).
  3. Path-0 (Exact SIMD Scan for ultra-low selectivity),
     Path-1 (Pruned-Cell Rank-R FiLM PC-RVQ Scan + Exact Rerank),
     Path-2 (PC-RVQ NSB Bridge-Graph Filtered Beam Search + Conformal Early Stopping + Exact Rerank).
"""

from __future__ import annotations
import copy
import math
import time
from pathlib import Path

import numpy as np
import numba
from numba import njit
import torch
import torch.nn.functional as F

from .encoders import ProductManifoldEncoder
from .partitioner import DifferentiableSinkhornPartitioner, compile_cell_metadata
from .quantizer import PredicateConditionedRVQ
from .bridge_graph import build_candidate_graph_and_train_nsb, DistilledConformalRouter


@njit(fastmath=True, cache=True)
def _check_point_pred(
    lon: float, lat: float, ts: float, l1: int, l2: int, l3: int,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
) -> bool:
    if use_box:
        if lon < lon_min or lon > lon_max or lat < lat_min or lat > lat_max:
            return False
    if use_time:
        if ts < t_min or ts > t_max:
            return False
    if tax_level == 1:
        return l1 == q_l1
    elif tax_level == 2:
        return l2 == q_l2
    elif tax_level == 3:
        return l3 == q_l3
    return True


@njit(fastmath=True, cache=True)
def _prune_cells(
    cell_mbr: np.ndarray,
    cell_l1: np.ndarray,
    cell_l2: np.ndarray,
    cell_l3: np.ndarray,
    cell_counts: np.ndarray,
    proto_vec: np.ndarray,
    q_vec: np.ndarray,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
    cand_cells_out: np.ndarray,
    cand_scores_out: np.ndarray,
) -> tuple[int, int]:
    k_cells = cell_mbr.shape[0]
    w2_bits = cell_l2.shape[1] * 64
    w3_bits = cell_l3.shape[1] * 64
    b1_idx = q_l1 >> 6 if q_l1 >= 0 else 0
    b1_bit = np.uint64(1) << np.uint64(q_l1 & 63) if q_l1 >= 0 else np.uint64(0)

    b2 = (q_l2 & (w2_bits - 1)) if q_l2 >= 0 else 0
    b2_idx = b2 >> 6
    b2_bit = np.uint64(1) << np.uint64(b2 & 63)

    b3_a = ((q_l3 * 2654435761) & (w3_bits - 1)) if q_l3 >= 0 else 0
    b3_b = ((q_l3 * 2246822519 + 17) & (w3_bits - 1)) if q_l3 >= 0 else 0

    n_surv = 0
    est_pts = 0
    d = q_vec.shape[0]

    for c in range(k_cells):
        cnt = cell_counts[c]
        if cnt <= 0:
            continue
        if use_box:
            if cell_mbr[c, 1] < lon_min or cell_mbr[c, 0] > lon_max or cell_mbr[c, 3] < lat_min or cell_mbr[c, 2] > lat_max:
                continue
        if use_time:
            if cell_mbr[c, 5] < t_min or cell_mbr[c, 4] > t_max:
                continue
        if tax_level == 1 and q_l1 >= 0:
            if b1_idx >= cell_l1.shape[1] or (cell_l1[c, b1_idx] & b1_bit) == 0:
                continue
        elif tax_level == 2 and q_l2 >= 0:
            if (cell_l2[c, b2_idx] & b2_bit) == 0:
                continue
        elif tax_level == 3 and q_l3 >= 0:
            if ((cell_l3[c, b3_a >> 6] & (np.uint64(1) << np.uint64(b3_a & 63))) == 0) or (
                (cell_l3[c, b3_b >> 6] & (np.uint64(1) << np.uint64(b3_b & 63))) == 0
            ):
                continue

        # Also compute cell-level soft spatial-semantic affinity so we don't miss nearby cells with tight boxes
        dot = 0.0
        for j in range(d):
            dot += q_vec[j] * proto_vec[c, j]
        ov = 1.0
        if use_box:
            cw = max(cell_mbr[c, 1] - cell_mbr[c, 0], 1e-5)
            ch = max(cell_mbr[c, 3] - cell_mbr[c, 2], 1e-5)
            iw = max(0.0, min(cell_mbr[c, 1], lon_max) - max(cell_mbr[c, 0], lon_min))
            ih = max(0.0, min(cell_mbr[c, 3], lat_max) - max(cell_mbr[c, 2], lat_min))
            ov *= min(1.0, (iw * ih) / (cw * ch))
        if use_time:
            ct = max(cell_mbr[c, 5] - cell_mbr[c, 4], 1e-5)
            it = max(0.0, min(cell_mbr[c, 5], t_max) - max(cell_mbr[c, 4], t_min))
            ov *= min(1.0, it / ct)
        est_pts += int(max(1.0, cnt * ov * (0.25 if tax_level == 1 else (0.08 if tax_level == 2 else (0.02 if tax_level == 3 else 1.0)))))

        cand_cells_out[n_surv] = c
        cand_scores_out[n_surv] = dot + 0.001 * ov
        n_surv += 1

    return n_surv, est_pts


@njit(fastmath=True, cache=True)
def _heap_push_min(heap_scores: np.ndarray, heap_ids: np.ndarray, size: int, cap: int, score: float, idx: int) -> int:
    if size < cap:
        pos = size
        size += 1
        heap_scores[pos] = score
        heap_ids[pos] = idx
        while pos > 0:
            par = (pos - 1) >> 1
            if heap_scores[par] > heap_scores[pos]:
                heap_scores[par], heap_scores[pos] = heap_scores[pos], heap_scores[par]
                heap_ids[par], heap_ids[pos] = heap_ids[pos], heap_ids[par]
                pos = par
            else:
                break
        return size
    if score <= heap_scores[0]:
        return size
    heap_scores[0] = score
    heap_ids[0] = idx
    pos = 0
    while True:
        l = (pos << 1) + 1
        r = l + 1
        smallest = pos
        if l < cap and heap_scores[l] < heap_scores[smallest]:
            smallest = l
        if r < cap and heap_scores[r] < heap_scores[smallest]:
            smallest = r
        if smallest != pos:
            heap_scores[pos], heap_scores[smallest] = heap_scores[smallest], heap_scores[pos]
            heap_ids[pos], heap_ids[smallest] = heap_ids[smallest], heap_ids[pos]
            pos = smallest
        else:
            break
    return size


@njit(fastmath=True, cache=True)
def _dot_f32(a: np.ndarray, b_row: np.ndarray) -> float:
    s = 0.0
    for i in range(a.shape[0]):
        s += a[i] * b_row[i]
    return s


@njit(fastmath=True, cache=True)
def _build_base_query_luts(
    q_vec: np.ndarray,
    phi_basis: np.ndarray,
    codebooks: np.ndarray,
    n_subspaces: int,
    stages_per_sub: int,
    base_luts: np.ndarray,
):
    """
    Compute ONCE per query (subspace-structured, 100% L2-cache resident):
      base_luts[0, m, c]   = <q[b], codebooks[m, c]>
      base_luts[r+1, m, c] = <(q * phi_r)[b], codebooks[m, c]>
    """
    R = phi_basis.shape[0]
    C = codebooks.shape[1]
    d_sub = codebooks.shape[2]
    q_mod = np.empty(d_sub, dtype=np.float32)

    for b in range(n_subspaces):
        off = b * d_sub
        for s in range(stages_per_sub):
            m = b * stages_per_sub + s
            for c in range(C):
                acc = 0.0
                for j in range(d_sub):
                    acc += q_vec[off + j] * codebooks[m, c, j]
                base_luts[0, m, c] = acc

        for r in range(R):
            for j in range(d_sub):
                q_mod[j] = q_vec[off + j] * phi_basis[r, off + j]
            for s in range(stages_per_sub):
                m = b * stages_per_sub + s
                for c in range(C):
                    acc = 0.0
                    for j in range(d_sub):
                        acc += q_mod[j] * codebooks[m, c, j]
                    base_luts[r + 1, m, c] = acc


@njit(fastmath=True, cache=True)
def _specialize_cell_lut(
    w_row: np.ndarray,
    base_luts: np.ndarray,
    lut_out: np.ndarray,
):
    """O(M * C * R) fast specialization for cell c from precomputed base_luts (~0.5 us!)."""
    R = w_row.shape[0]
    M = lut_out.shape[0]
    C = lut_out.shape[1]
    for m in range(M):
        for c in range(C):
            val = base_luts[0, m, c]
            for r in range(R):
                val += w_row[r] * base_luts[r + 1, m, c]
            lut_out[m, c] = val


@njit(fastmath=True, cache=True)
def _eval_point_adc_rank_r(
    code_row: np.ndarray,
    w_row: np.ndarray,
    bias: float,
    base_luts: np.ndarray,
) -> float:
    """
    Evaluate single point <q, x_hat> directly from base_luts without building a full (M, C) cell LUT!
    Cost: O(M * (R + 1)) ~ 32 FLOPs! Ideal for Path-2 random-cell NSB graph traversal!
    """
    M = code_row.shape[0]
    R = w_row.shape[0]
    acc0 = bias
    for m in range(M):
        k_m = code_row[m]
        v = base_luts[0, m, k_m]
        for r in range(R):
            v += w_row[r] * base_luts[r + 1, m, k_m]
        acc0 += v
    return acc0


@njit(fastmath=True, cache=True)
def _router_mlp_infer(
    feat: np.ndarray,
    w1: np.ndarray, b1: np.ndarray,
    w2: np.ndarray, b2: np.ndarray,
    w3: np.ndarray, b3: np.ndarray,
) -> tuple[float, float, float]:
    h1 = np.empty(b1.shape[0], dtype=np.float32)
    for j in range(b1.shape[0]):
        s = b1[j]
        for i in range(feat.shape[0]):
            s += feat[i] * w1[i, j]
        h1[j] = s if s > 0.0 else 0.0
    h2 = np.empty(b2.shape[0], dtype=np.float32)
    for j in range(b2.shape[0]):
        s = b2[j]
        for i in range(b1.shape[0]):
            s += h1[i] * w2[i, j]
        h2[j] = s if s > 0.0 else 0.0
    out0 = b3[0]
    out1 = b3[1]
    out2 = b3[2]
    for i in range(b2.shape[0]):
        out0 += h2[i] * w3[i, 0]
        out1 += h2[i] * w3[i, 1]
        out2 += h2[i] * w3[i, 2]
    return out0, out1, out2


@njit(fastmath=True, cache=True)
def _search_single_query(
    q_vec: np.ndarray,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
    k_top: int,
    probe_budget: int,
    rerank_k: int,
    beam_ef: int,
    force_mode: int,  # -1=auto, 0=exact pruned scan, 1=FiLM PC-RVQ pruned scan, 2=PC-RVQ NSB Bridge Graph
    V_ord: np.ndarray,
    C_ord: np.ndarray,
    T_ord: np.ndarray,
    H_ord: np.ndarray,
    alive_mask: np.ndarray,
    orig_ids: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
    mbr: np.ndarray,
    l1_mask: np.ndarray,
    l2_mask: np.ndarray,
    l3_mask: np.ndarray,
    proto_vec: np.ndarray,
    codes: np.ndarray,
    codebooks: np.ndarray,
    rot_mat: np.ndarray,
    n_subspaces: int,
    stages_per_sub: int,
    phi_basis: np.ndarray,
    w_film: np.ndarray,
    beta_all: np.ndarray,
    cell_of_point: np.ndarray,
    nsb_indptr: np.ndarray,
    nsb_indices: np.ndarray,
    rw1: np.ndarray, rb1: np.ndarray, rw2: np.ndarray, rb2: np.ndarray, rw3: np.ndarray, rb3: np.ndarray,
    conformal_thresh: float,
    cand_cells: np.ndarray,
    cand_scores: np.ndarray,
    base_luts: np.ndarray,
    lut_buf: np.ndarray,
    cell_bias_cache: np.ndarray,
    cell_bias_stamp: np.ndarray,
    heap_scores: np.ndarray,
    heap_ids: np.ndarray,
    visited_stamp: np.ndarray,
    stamp_val: int,
    beam_scores: np.ndarray,
    beam_ids: np.ndarray,
    out_ids: np.ndarray,
    out_scores: np.ndarray,
) -> int:
    n_surv, est_pts = _prune_cells(
        mbr, l1_mask, l2_mask, l3_mask, counts, proto_vec,
        q_vec, lon_min, lon_max, lat_min, lat_max, t_min, t_max,
        q_l1, q_l2, q_l3, use_box, use_time, tax_level,
        cand_cells, cand_scores,
    )
    if n_surv == 0:
        return 0

    # Sort surviving cells by descending prototype+overlap score
    n_probe = min(n_surv, probe_budget)
    for i in range(n_surv - 1):
        if i >= max(n_probe * 2, 32):
            break
        best_j = i
        best_s = cand_scores[i]
        for j in range(i + 1, n_surv):
            if cand_scores[j] > best_s:
                best_s = cand_scores[j]
                best_j = j
        if best_j != i:
            cand_scores[i], cand_scores[best_j] = cand_scores[best_j], cand_scores[i]
            cand_cells[i], cand_cells[best_j] = cand_cells[best_j], cand_cells[i]

    total_surv_pts = 0
    for i in range(n_surv):
        total_surv_pts += counts[cand_cells[i]]

    mode = force_mode
    if mode < 0:
        n_total = V_ord.shape[0]
        feat = np.empty(10, dtype=np.float32)
        feat[0] = float(n_surv) / max(1.0, float(mbr.shape[0]))
        feat[1] = math.log1p(float(est_pts)) / 14.0
        feat[2] = float(est_pts) / max(1.0, float(n_total))
        feat[3] = 1.0 if use_box else 0.0
        feat[4] = 1.0 if use_time else 0.0
        feat[5] = float(tax_level) / 3.0
        feat[6] = cand_scores[0]
        feat[7] = cand_scores[min(n_surv - 1, 7)]
        feat[8] = math.log1p(float(k_top)) / 5.0
        feat[9] = float(lon_max - lon_min) * float(lat_max - lat_min) / 1000.0 if use_box else 1.0
        logit_scan_vs_graph, _, conf_diff = _router_mlp_infer(feat, rw1, rb1, rw2, rb2, rw3, rb3)

        # Cost-aware router over compact L2-resident rotated subspace LUTs:
        if total_surv_pts <= 4000 or est_pts <= 2500:
            mode = 0
        elif est_pts <= 60000 or n_surv <= int(n_probe * 1.4) or logit_scan_vs_graph >= 0.0:
            mode = 1
        else:
            mode = 2
        if conf_diff > conformal_thresh:
            n_probe = min(n_surv, int(n_probe * 1.35) + 4)
            rerank_k = int(rerank_k * 1.3) + 16
            beam_ef = int(beam_ef * 1.3) + 16

    D_dim = q_vec.shape[0]
    q_rot = q_vec
    if mode != 0:
        q_rot = np.empty(D_dim, dtype=np.float32)
        for i in range(D_dim):
            s = 0.0
            for j in range(D_dim):
                s += rot_mat[i, j] * q_vec[j]
            q_rot[i] = s
        _build_base_query_luts(q_rot, phi_basis, codebooks, n_subspaces, stages_per_sub, base_luts)

    heap_sz = 0
    M = codes.shape[1]

    if mode == 0:
        for ci in range(n_surv):
            c = cand_cells[ci]
            s_off = offsets[c]
            e_off = offsets[c + 1]
            box_in = (not use_box) or (mbr[c, 0] >= lon_min and mbr[c, 1] <= lon_max and mbr[c, 2] >= lat_min and mbr[c, 3] <= lat_max)
            time_in = (not use_time) or (mbr[c, 4] >= t_min and mbr[c, 5] <= t_max)
            no_check = box_in and time_in and (tax_level == 0)
            for p in range(s_off, e_off):
                if alive_mask[p] == 0:
                    continue
                if no_check or _check_point_pred(
                    C_ord[p, 0], C_ord[p, 1], T_ord[p], H_ord[p, 0], H_ord[p, 1], H_ord[p, 2],
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max,
                    q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                ):
                    sc = _dot_f32(q_vec, V_ord[p])
                    heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, p)

    elif mode == 1:
        cand_cap = min(max(k_top, rerank_k), heap_scores.shape[0])
        min_valid_needed = max(k_top * 4, rerank_k // 3)
        n_valid_found = 0
        for ci in range(n_surv):
            if ci >= n_probe and n_valid_found >= min_valid_needed:
                break
            c = cand_cells[ci]
            s_off = offsets[c]
            e_off = offsets[c + 1]
            box_in = (not use_box) or (mbr[c, 0] >= lon_min and mbr[c, 1] <= lon_max and mbr[c, 2] >= lat_min and mbr[c, 3] <= lat_max)
            time_in = (not use_time) or (mbr[c, 4] >= t_min and mbr[c, 5] <= t_max)
            no_check = box_in and time_in and (tax_level == 0)
            n_cell_hits = 0
            lut_built = False
            bias_computed = False
            bias = 0.0
            for p in range(s_off, e_off):
                if alive_mask[p] == 0:
                    continue
                if no_check or _check_point_pred(
                    C_ord[p, 0], C_ord[p, 1], T_ord[p], H_ord[p, 0], H_ord[p, 1], H_ord[p, 2],
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max,
                    q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                ):
                    n_valid_found += 1
                    n_cell_hits += 1
                    if not bias_computed:
                        bias = _dot_f32(q_rot, beta_all[c])
                        bias_computed = True
                    # Lazy cell LUT specialization: skip building (M, C) table on cells with <= 3 matches!
                    if n_cell_hits <= 3:
                        approx = _eval_point_adc_rank_r(codes[p], w_film[c], bias, base_luts)
                    else:
                        if not lut_built:
                            _specialize_cell_lut(w_film[c], base_luts, lut_buf)
                            lut_built = True
                        approx = bias
                        for m in range(M):
                            approx += lut_buf[m, codes[p, m]]
                    heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, cand_cap, approx, p)

        n_cand = heap_sz
        if n_cand == 0 and n_probe < n_surv:
            for ci in range(n_probe, n_surv):
                c = cand_cells[ci]
                for p in range(offsets[c], offsets[c + 1]):
                    if alive_mask[p] == 1 and _check_point_pred(
                        C_ord[p, 0], C_ord[p, 1], T_ord[p], H_ord[p, 0], H_ord[p, 1], H_ord[p, 2],
                        lon_min, lon_max, lat_min, lat_max, t_min, t_max,
                        q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                    ):
                        sc = _dot_f32(q_vec, V_ord[p])
                        heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, p)
        else:
            exact_sz = 0
            for i in range(n_cand):
                beam_ids[i] = heap_ids[i]
            for i in range(n_cand):
                pid = beam_ids[i]
                sc = _dot_f32(q_vec, V_ord[pid])
                exact_sz = _heap_push_min(heap_scores, heap_ids, exact_sz, k_top, sc, pid)
            heap_sz = exact_sz

    else:
        # Path-2: Subspace PC-RVQ NSB Bridge-Graph Traversal + Top-R Exact Rerank!
        beam_sz = 0
        max_beam = min(beam_ef, beam_scores.shape[0])
        cand_cap = min(max(k_top, rerank_k), heap_scores.shape[0])
        seed_target = min(max_beam, max(24, k_top * 3))
        for ci in range(min(n_surv, max(n_probe, 48))):
            c = cand_cells[ci]
            s_off = offsets[c]
            e_off = offsets[c + 1]
            step = max(1, (e_off - s_off) // 24)
            found_in_cell = 0
            for p in range(s_off, e_off, step):
                if alive_mask[p] == 0:
                    continue
                if _check_point_pred(
                    C_ord[p, 0], C_ord[p, 1], T_ord[p], H_ord[p, 0], H_ord[p, 1], H_ord[p, 2],
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max,
                    q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                ):
                    if visited_stamp[p] != stamp_val:
                        visited_stamp[p] = stamp_val
                        cp = cell_of_point[p]
                        if cell_bias_stamp[cp] != stamp_val:
                            cell_bias_cache[cp] = _dot_f32(q_rot, beta_all[cp])
                            cell_bias_stamp[cp] = stamp_val
                        sc = _eval_point_adc_rank_r(codes[p], w_film[cp], cell_bias_cache[cp], base_luts)
                        pos = beam_sz
                        if beam_sz < max_beam:
                            beam_sz += 1
                        elif sc <= beam_scores[beam_sz - 1]:
                            continue
                        else:
                            pos = beam_sz - 1
                        while pos > 0 and beam_scores[pos - 1] < sc:
                            beam_scores[pos] = beam_scores[pos - 1]
                            beam_ids[pos] = beam_ids[pos - 1]
                            pos -= 1
                        beam_scores[pos] = sc
                        beam_ids[pos] = p
                        heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, cand_cap, sc, p)
                        found_in_cell += 1
                        if found_in_cell >= 3:
                            break
            if beam_sz >= seed_target:
                break

        # Fallback dense seeding with strict sorted beam insertion!
        if beam_sz < max(4, k_top):
            for ci in range(n_surv):
                c = cand_cells[ci]
                for p in range(offsets[c], offsets[c + 1]):
                    if alive_mask[p] == 1 and visited_stamp[p] != stamp_val and _check_point_pred(
                        C_ord[p, 0], C_ord[p, 1], T_ord[p], H_ord[p, 0], H_ord[p, 1], H_ord[p, 2],
                        lon_min, lon_max, lat_min, lat_max, t_min, t_max,
                        q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                    ):
                        visited_stamp[p] = stamp_val
                        cp = cell_of_point[p]
                        if cell_bias_stamp[cp] != stamp_val:
                            cell_bias_cache[cp] = _dot_f32(q_rot, beta_all[cp])
                            cell_bias_stamp[cp] = stamp_val
                        sc = _eval_point_adc_rank_r(codes[p], w_film[cp], cell_bias_cache[cp], base_luts)
                        pos = beam_sz
                        if beam_sz < max_beam:
                            beam_sz += 1
                        elif sc <= beam_scores[beam_sz - 1]:
                            continue
                        else:
                            pos = beam_sz - 1
                        while pos > 0 and beam_scores[pos - 1] < sc:
                            beam_scores[pos] = beam_scores[pos - 1]
                            beam_ids[pos] = beam_ids[pos - 1]
                            pos -= 1
                        beam_scores[pos] = sc
                        beam_ids[pos] = p
                        heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, cand_cap, sc, p)
                        if beam_sz >= seed_target:
                            break
                if beam_sz >= seed_target:
                    break

        exp_stamp = stamp_val + 1
        expansions = 0
        max_expansions = max(beam_ef * 3, 96)

        while expansions < max_expansions:
            best_u = -1
            for bi in range(beam_sz):
                cand_u = beam_ids[bi]
                if visited_stamp[cand_u] == stamp_val:
                    best_u = cand_u
                    visited_stamp[cand_u] = exp_stamp
                    break
            if best_u < 0:
                break
            expansions += 1

            s_e = nsb_indptr[best_u]
            e_e = nsb_indptr[best_u + 1]
            for ei in range(s_e, e_e):
                nb = nsb_indices[ei]
                if nb < 0 or visited_stamp[nb] >= stamp_val:
                    continue
                visited_stamp[nb] = stamp_val
                if alive_mask[nb] == 1 and _check_point_pred(
                    C_ord[nb, 0], C_ord[nb, 1], T_ord[nb], H_ord[nb, 0], H_ord[nb, 1], H_ord[nb, 2],
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max,
                    q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                ):
                    cp = cell_of_point[nb]
                    if cell_bias_stamp[cp] != stamp_val:
                        cell_bias_cache[cp] = _dot_f32(q_rot, beta_all[cp])
                        cell_bias_stamp[cp] = stamp_val
                    sc = _eval_point_adc_rank_r(codes[nb], w_film[cp], cell_bias_cache[cp], base_luts)
                    heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, cand_cap, sc, nb)
                    if beam_sz < max_beam or sc > beam_scores[beam_sz - 1]:
                        pos = beam_sz
                        if beam_sz < max_beam:
                            beam_sz += 1
                        else:
                            pos = beam_sz - 1
                        while pos > 0 and beam_scores[pos - 1] < sc:
                            beam_scores[pos] = beam_scores[pos - 1]
                            beam_ids[pos] = beam_ids[pos - 1]
                            pos -= 1
                        beam_scores[pos] = sc
                        beam_ids[pos] = nb
                else:
                    s2 = nsb_indptr[nb]
                    e2 = min(nsb_indptr[nb + 1], s2 + 12)
                    for ei2 in range(s2, e2):
                        nb2 = nsb_indices[ei2]
                        if nb2 < 0 or visited_stamp[nb2] >= stamp_val:
                            continue
                        if alive_mask[nb2] == 1 and _check_point_pred(
                            C_ord[nb2, 0], C_ord[nb2, 1], T_ord[nb2], H_ord[nb2, 0], H_ord[nb2, 1], H_ord[nb2, 2],
                            lon_min, lon_max, lat_min, lat_max, t_min, t_max,
                            q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                        ):
                            visited_stamp[nb2] = stamp_val
                            cp2 = cell_of_point[nb2]
                            if cell_bias_stamp[cp2] != stamp_val:
                                cell_bias_cache[cp2] = _dot_f32(q_rot, beta_all[cp2])
                                cell_bias_stamp[cp2] = stamp_val
                            sc2 = _eval_point_adc_rank_r(codes[nb2], w_film[cp2], cell_bias_cache[cp2], base_luts)
                            heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, cand_cap, sc2, nb2)
                            if beam_sz < max_beam or sc2 > beam_scores[beam_sz - 1]:
                                pos = beam_sz
                                if beam_sz < max_beam:
                                    beam_sz += 1
                                else:
                                    pos = beam_sz - 1
                                while pos > 0 and beam_scores[pos - 1] < sc2:
                                    beam_scores[pos] = beam_scores[pos - 1]
                                    beam_ids[pos] = beam_ids[pos - 1]
                                    pos -= 1
                                beam_scores[pos] = sc2
                                beam_ids[pos] = nb2

        # Exact float32 reranking over top-cand_cap Path-2 ADC survivors!
        n_cand = heap_sz
        if n_cand > 0:
            exact_sz = 0
            for i in range(n_cand):
                beam_ids[i] = heap_ids[i]
            for i in range(n_cand):
                pid = beam_ids[i]
                sc = _dot_f32(q_vec, V_ord[pid])
                exact_sz = _heap_push_min(heap_scores, heap_ids, exact_sz, k_top, sc, pid)
            heap_sz = exact_sz

    # Final descending sort
    for i in range(heap_sz):
        out_ids[i] = orig_ids[heap_ids[i]]
        out_scores[i] = heap_scores[i]
    for i in range(heap_sz):
        for j in range(i + 1, heap_sz):
            if out_scores[j] > out_scores[i]:
                out_scores[i], out_scores[j] = out_scores[j], out_scores[i]
                out_ids[i], out_ids[j] = out_ids[j], out_ids[i]
    return heap_sz


class ManiRouteIndex:
    # Monotonic effort ladder: (probe_budget, rerank_k, beam_ef, force_mode)
    # Final rung (-1 -> mode 0) falls back to exact pruned SIMD scan (Recall@k = 1.0).
    CONFORMAL_LADDER = (
        (8, 60, 32, -1),
        (16, 120, 56, -1),
        (28, 180, 96, -1),
        (48, 280, 144, -1),
        (80, 450, 224, -1),
        (144, 750, 320, -1),
        (256, 1200, 480, -1),
        (100000, 0, 0, 0),
    )

    def __init__(
        self,
        d_vec: int,
        n_l1: int,
        n_l2: int,
        n_l3: int,
        k1: int = 32,
        k2: int = 16,
        m_stages: int = 8,
        m_intra: int = 16,
        m_bridge: int = 12,
        rank_r: int = 3,
        curvature: float = 1.0,
        ablation: str | None = None,
    ):
        self.d_vec = d_vec
        self.n_l1 = n_l1
        self.n_l2 = n_l2
        self.n_l3 = n_l3
        self.k1 = k1
        self.k2 = k2
        self.k_cells = k1 * k2
        self.m_stages = m_stages
        self.m_intra = m_intra
        self.m_bridge = m_bridge
        self.rank_r = rank_r
        self.curvature = curvature
        self.ablation = ablation

        self.encoder = ProductManifoldEncoder(d_vec=d_vec, n_l1=n_l1, n_l2=n_l2, n_l3=n_l3, curvature=curvature)
        w_hyp = 0.0 if ablation == "no_poincare" else 0.25
        w_sph = 0.0 if ablation == "no_sph" else 0.15
        self.partitioner = DifferentiableSinkhornPartitioner(
            k1=k1, k2=k2, d_vec=d_vec, curvature=curvature, w_sph=w_sph, w_hyp=w_hyp
        )
        self.k1 = self.partitioner.k1
        self.k_cells = self.partitioner.k_total
        self.quantizer = PredicateConditionedRVQ(
            d_vec=d_vec, k_cells=self.k_cells, m_stages=m_stages, rank_r=rank_r,
            film_scale_cap=0.0 if ablation == "no_film" else 0.35,
        )
        self.router = DistilledConformalRouter()
        self.conformal_thresh = 0.5
        self.conformal_q_hat = 0.0
        self.conformal_target = 0.95
        self.conformal_delta = 0.10
        self._cal_ladder_cache = None

        self.c_min = np.zeros(2, dtype=np.float32)
        self.c_scale = np.ones(2, dtype=np.float32)
        self.t_min = 0.0
        self.t_scale = 1.0

        self.compiled = {}
        self.train_history = {}
        self.build_stats = {}

    def _norm_st(self, coords: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cn = (2.0 * (coords - self.c_min) / self.c_scale - 1.0).astype(np.float32)
        tn = (2.0 * (ts - self.t_min) / self.t_scale - 1.0).astype(np.float32)
        return cn, tn

    def fit(
        self,
        vectors: np.ndarray,
        coords: np.ndarray,
        timestamps: np.ndarray,
        tax_paths: np.ndarray,
        epochs_part: int = 12,
        epochs_rvq: int = 12,
        batch_size: int = 4096,
        train_cap: int = 160_000,
        device: str = "cuda",
    ) -> dict:
        t0 = time.time()
        n = len(vectors)
        self.c_min = coords.min(axis=0).astype(np.float32)
        self.c_scale = np.maximum(coords.max(axis=0) - self.c_min, 1e-4).astype(np.float32)
        self.t_min = float(timestamps.min())
        self.t_scale = max(float(timestamps.max() - self.t_min), 1e-4)

        rng = np.random.default_rng(42)
        tr_idx = rng.choice(n, size=min(n, train_cap), replace=False) if n > train_cap else np.arange(n)
        V_tr = vectors[tr_idx]
        C_tr, T_tr = self._norm_st(coords[tr_idx], timestamps[tr_idx])
        H_tr = tax_paths[tr_idx]

        self.encoder.to(device)
        self.partitioner.to(device)
        self.quantizer.to(device)

        # Phase 1: Train ProductManifoldEncoder (Spherical ST + Poincare Taxonomy + SwiGLU Fusion)
        opt1 = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.partitioner.recon_head.parameters()),
            lr=3e-3, weight_decay=1e-4,
        )
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, epochs_part))
        part_losses = []
        n_tr = len(V_tr)
        for ep in range(epochs_part):
            perm = rng.permutation(n_tr)
            ep_loss = 0.0
            steps = 0
            for s in range(0, n_tr, batch_size):
                bi = perm[s:s + batch_size]
                if len(bi) < 64:
                    continue
                vb = torch.from_numpy(np.ascontiguousarray(V_tr[bi])).to(device)
                cb = torch.from_numpy(C_tr[bi]).to(device)
                tb = torch.from_numpy(T_tr[bi]).to(device)
                hb = torch.from_numpy(np.ascontiguousarray(H_tr[bi])).to(device, dtype=torch.long)

                enc = self.encoder(vb, cb, tb, hb)
                rec_loss = self.partitioner.encoder_training_loss(vb, enc["z_sph"], enc["z_hyp"], enc["z_euc"])
                h_loss = 0.0 if self.ablation == "no_poincare" else 0.15 * self.encoder.tax_encoder.hierarchy_loss(hb)
                loss = rec_loss + h_loss
                opt1.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 2.0)
                opt1.step()
                ep_loss += float(loss.item())
                steps += 1
            sched1.step()
            part_losses.append(ep_loss / max(1, steps))

        # Encode training slice -> Fit 2-Level Disjoint SpatialKD + GPU Sinkhorn Sub-Cells (DOT-HP)
        self.encoder.eval()
        self.partitioner.eval()
        with torch.inference_mode():
            z_s_list, z_h_list, z_e_list = [], [], []
            for s in range(0, n_tr, batch_size * 2):
                e = min(s + batch_size * 2, n_tr)
                vb = torch.from_numpy(np.ascontiguousarray(V_tr[s:e])).to(device)
                cb = torch.from_numpy(C_tr[s:e]).to(device)
                tb = torch.from_numpy(T_tr[s:e]).to(device)
                hb = torch.from_numpy(np.ascontiguousarray(H_tr[s:e])).to(device, dtype=torch.long)
                enc = self.encoder(vb, cb, tb, hb)
                z_s_list.append(enc["z_sph"])
                z_h_list.append(enc["z_hyp"])
                z_e_list.append(enc["z_euc"])
            z_sph_tr = torch.cat(z_s_list, dim=0)
            z_hyp_tr = torch.cat(z_h_list, dim=0)
            z_euc_tr = torch.cat(z_e_list, dim=0)
            V_tr_gpu = torch.from_numpy(np.ascontiguousarray(V_tr)).to(device)
            use_ot = (self.ablation != "no_ot")
            tr_cids = self.partitioner.fit_hierarchy_gpu(
                V_tr_gpu, coords[tr_idx], z_sph_tr, z_hyp_tr, z_euc_tr, use_ot=use_ot, n_iters=12
            )
            cell_ctx = self.partitioner.get_cell_ctx()

            tr_cids_t = torch.from_numpy(tr_cids).to(device, dtype=torch.long)
            self.quantizer.fit_conditional_rotation(V_tr_gpu, tr_cids_t)
            init_sub = min(n_tr, 65536)
            self.quantizer.init_codebooks_kmeans(
                V_tr_gpu[:init_sub],
                tr_cids_t[:init_sub],
                cell_ctx,
                set_means=False,
            )

        # Phase 2: Validation-Gated PC-RVQ Fine-Tuning (conservative LR, guaranteed <= epoch-0 MSE)
        cell_ctx_det = cell_ctx.detach().clone()
        val_n = min(4096, n_tr)
        V_val = torch.from_numpy(np.ascontiguousarray(V_tr[:val_n])).to(device)
        C_val = torch.from_numpy(tr_cids[:val_n]).to(device, dtype=torch.long)
        with torch.inference_mode():
            self.quantizer.eval()
            best_val_mse = float(self.quantizer(V_val, C_val, cell_ctx_det, hard_eval=True)["mse_loss"].item())
        best_state = copy.deepcopy(self.quantizer.state_dict())

        opt2 = torch.optim.AdamW([
            {"params": [self.quantizer.codebooks], "lr": 1e-4, "weight_decay": 1e-6},
            {"params": [self.quantizer.phi_basis] + list(self.quantizer.w_net.parameters()) + list(self.quantizer.beta_net.parameters()), "lr": 5e-4, "weight_decay": 1e-5},
        ])
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, epochs_rvq))
        rvq_losses = []
        rvq_bs = min(2048, batch_size)

        for ep in range(epochs_rvq):
            self.quantizer.train()
            perm = rng.permutation(n_tr)
            ep_l = 0.0
            steps = 0
            for s in range(0, n_tr, rvq_bs):
                bi = perm[s:s + rvq_bs]
                vb = torch.from_numpy(np.ascontiguousarray(V_tr[bi])).to(device)
                cid = torch.from_numpy(tr_cids[bi]).to(device, dtype=torch.long)
                qout = self.quantizer(vb, cid, cell_ctx_det)
                loss = self.d_vec * qout["mse_loss"] + 0.05 * qout["commit_loss"] + 0.05 * qout["ip_loss"]
                opt2.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.quantizer.parameters(), 1.5)
                opt2.step()
                ep_l += float(loss.item())
                steps += 1
            sched2.step()
            with torch.inference_mode():
                self.quantizer.eval()
                val_mse = float(self.quantizer(V_val, C_val, cell_ctx_det, hard_eval=True)["mse_loss"].item())
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_state = copy.deepcopy(self.quantizer.state_dict())
            rvq_losses.append(ep_l / max(1, steps))
        self.quantizer.load_state_dict(best_state)

        train_sec = time.time() - t0
        self.train_history = {
            "part_losses": part_losses,
            "rvq_losses": rvq_losses,
            "train_sec": train_sec,
        }
        print(f"[ManiRoute.fit] Encoder loss {part_losses[0]:.4f}->{part_losses[-1]:.4f}, "
              f"PC-RVQ loss {rvq_losses[0]:.4f}->{rvq_losses[-1]:.4f} in {train_sec:.1f}s")
        return self.train_history

    @torch.inference_mode()
    def assign_cells(
        self,
        vectors: np.ndarray,
        coords: np.ndarray,
        timestamps: np.ndarray,
        tax_paths: np.ndarray,
        batch_size: int = 16384,
        device: str = "cuda",
    ) -> np.ndarray:
        self.encoder.eval()
        self.partitioner.eval()
        n = len(vectors)
        cn, tn = self._norm_st(coords, timestamps)
        cids = np.empty(n, dtype=np.int32)
        use_ot = (self.ablation != "no_ot")
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            vb = torch.from_numpy(np.ascontiguousarray(vectors[s:e])).to(device)
            cb = torch.from_numpy(cn[s:e]).to(device)
            tb = torch.from_numpy(tn[s:e]).to(device)
            hb = torch.from_numpy(np.ascontiguousarray(tax_paths[s:e])).to(device, dtype=torch.long)
            enc = self.encoder(vb, cb, tb, hb)
            cids[s:e] = self.partitioner.assign_batch_gpu(vb, coords[s:e], enc["z_sph"], enc["z_hyp"], use_ot=use_ot)
        return cids

    def build(
        self,
        vectors: np.ndarray,
        coords: np.ndarray,
        timestamps: np.ndarray,
        tax_paths: np.ndarray,
        device: str = "cuda",
    ) -> dict:
        t0 = time.time()
        n = len(vectors)
        cids = self.assign_cells(vectors, coords, timestamps, tax_paths, device=device)

        with torch.no_grad():
            cell_ctx = self.partitioner.get_cell_ctx()
        proto_vec_np = np.zeros((self.k_cells, self.d_vec), dtype=np.float32)

        meta = compile_cell_metadata(cids, coords, timestamps, tax_paths, self.k_cells)
        order = meta["order"]

        V_ord = np.ascontiguousarray(vectors[order], dtype=np.float32)
        C_ord = np.ascontiguousarray(coords[order], dtype=np.float32)
        T_ord = np.ascontiguousarray(timestamps[order], dtype=np.float32)
        H_ord = np.ascontiguousarray(tax_paths[order], dtype=np.int32)
        cids_ord = np.ascontiguousarray(cids[order], dtype=np.int32)

        # Store exact empirical cell means E[x | x in c] so <q, mu_c> is Bayes-optimal for cell pruning!
        for k in range(self.k_cells):
            s_o, e_o = int(meta["offsets"][k]), int(meta["offsets"][k + 1])
            if e_o > s_o:
                proto_vec_np[k] = V_ord[s_o:e_o].mean(axis=0).astype(np.float32)

        rot_np = np.ascontiguousarray(self.quantizer.rot_mat.detach().cpu().numpy(), dtype=np.float32)

        codes_ord, cb_np, phi_np, w_film_np, gamma_np, beta_np = self.quantizer.encode_all(
            V_ord, cids_ord, cell_ctx, device=device
        )

        if self.ablation == "no_nsb":
            m_b = 0
            m_i = self.m_intra + self.m_bridge
        else:
            m_b = self.m_bridge
            m_i = self.m_intra

        nsb_indptr, nsb_indices, nsb_stats = build_candidate_graph_and_train_nsb(
            vectors, coords, timestamps, tax_paths, cids, cell_ctx, proto_vec_np, order, meta["offsets"], meta["mbr"],
            k1=self.k1, k2=self.k2, m_intra=m_i, m_bridge=m_b, device=device,
        )

        rw = self.router.export_numpy_weights()
        alive_mask = np.ones(n, dtype=np.uint8)
        orig_ids = order.astype(np.int32)

        self.compiled = {
            "V_ord": V_ord,
            "C_ord": C_ord,
            "T_ord": T_ord,
            "H_ord": H_ord,
            "alive_mask": alive_mask,
            "orig_ids": orig_ids,
            "offsets": meta["offsets"],
            "counts": meta["counts"],
            "mbr": meta["mbr"],
            "l1_mask": meta["l1_mask"],
            "l2_mask": meta["l2_mask"],
            "l3_mask": meta["l3_mask"],
            "proto_vec": proto_vec_np,
            "codes": codes_ord,
            "codebooks": cb_np,
            "rot_mat": rot_np,
            "n_subspaces": self.quantizer.n_subspaces,
            "stages_per_sub": self.quantizer.stages_per_sub,
            "phi_basis": phi_np,
            "w_film": w_film_np,
            "gamma_all": gamma_np,
            "beta_all": beta_np,
            "cell_of_point": cids_ord,
            "nsb_indptr": nsb_indptr,
            "nsb_indices": nsb_indices,
            "rw": rw,
        }
        self._init_scratch(n, self.k_cells, self.m_stages, cb_np.shape[1], phi_np.shape[0])

        build_sec = time.time() - t0
        self.build_stats = {
            "build_sec": build_sec,
            "nsb": nsb_stats,
            "cell_min": int(meta["counts"].min()),
            "cell_max": int(meta["counts"].max()),
            "cell_mean": float(meta["counts"].mean()),
            "cell_cv": float(meta["counts"].std() / max(meta["counts"].mean(), 1e-6)),
            "index_ram_mb": self.memory_bytes()["total_mb"],
            "codes_ram_mb": self.memory_bytes()["compressed_index_mb"],
        }
        print(f"[ManiRoute.build] Built N={n:,}, cells={self.k_cells} (CV={self.build_stats['cell_cv']:.2f}), "
              f"compressed={self.build_stats['codes_ram_mb']:.1f}MB in {build_sec:.1f}s")
        return self.build_stats

    def _init_scratch(self, n: int, k_cells: int, m_stages: int, c_size: int, rank_r: int):
        self._scratch = {
            "cand_cells": np.empty(k_cells, dtype=np.int32),
            "cand_scores": np.empty(k_cells, dtype=np.float32),
            "base_luts": np.empty((rank_r + 1, m_stages, c_size), dtype=np.float32),
            "lut_buf": np.empty((m_stages, c_size), dtype=np.float32),
            "cell_bias_cache": np.zeros(k_cells, dtype=np.float32),
            "cell_bias_stamp": np.zeros(k_cells, dtype=np.int32),
            "heap_scores": np.empty(4096, dtype=np.float32),
            "heap_ids": np.empty(4096, dtype=np.int32),
            "visited_stamp": np.zeros(n + 100000, dtype=np.int32),
            "stamp_val": 1,
            "beam_scores": np.empty(2048, dtype=np.float32),
            "beam_ids": np.empty(2048, dtype=np.int32),
            "out_ids": np.empty(512, dtype=np.int32),
            "out_scores": np.empty(512, dtype=np.float32),
        }

    def memory_bytes(self) -> dict[str, float]:
        if not self.compiled:
            return {"total_mb": 0.0, "compressed_index_mb": 0.0}
        c = self.compiled
        compressed = (
            c["codes"].nbytes + c["codebooks"].nbytes + c["phi_basis"].nbytes + c["w_film"].nbytes + c["beta_all"].nbytes
            + c["mbr"].nbytes + c["l1_mask"].nbytes + c["l2_mask"].nbytes + c["l3_mask"].nbytes
            + c["proto_vec"].nbytes + c["offsets"].nbytes + c["counts"].nbytes
            + c["C_ord"].nbytes + c["T_ord"].nbytes + c["H_ord"].nbytes
            + c["nsb_indptr"].nbytes + c["nsb_indices"].nbytes
        )
        raw_vecs = c["V_ord"].nbytes
        return {
            "compressed_index_mb": compressed / (1024 * 1024),
            "raw_vectors_mb": raw_vecs / (1024 * 1024),
            "total_mb": (compressed + raw_vecs) / (1024 * 1024),
        }

    def _extract_query_feature(self, q: dict, k_top: int = 10) -> list[float] | None:
        c = self.compiled
        sc = self._scratch
        n_surv, est_pts = _prune_cells(
            c["mbr"], c["l1_mask"], c["l2_mask"], c["l3_mask"], c["counts"], c["proto_vec"],
            q["vec"], float(q["lon_min"]), float(q["lon_max"]), float(q["lat_min"]), float(q["lat_max"]),
            float(q["t_min"]), float(q["t_max"]),
            int(q["l1"]), int(q["l2"]), int(q["l3"]), bool(q["use_box"]), bool(q["use_time"]), int(q["tax_level"]),
            sc["cand_cells"], sc["cand_scores"],
        )
        if n_surv == 0:
            return None
        s_top = float(sc["cand_scores"][:n_surv].max())
        s_med = float(np.median(sc["cand_scores"][:n_surv]))
        return [
            n_surv / max(1.0, float(self.k_cells)),
            math.log1p(est_pts) / 14.0,
            est_pts / max(1.0, float(len(c["V_ord"]))),
            1.0 if q["use_box"] else 0.0,
            1.0 if q["use_time"] else 0.0,
            q["tax_level"] / 3.0,
            s_top,
            s_med,
            math.log1p(float(k_top)) / 5.0,
            (q["lon_max"] - q["lon_min"]) * (q["lat_max"] - q["lat_min"]) / 1000.0 if q["use_box"] else 1.0,
        ]

    @staticmethod
    def _single_query_recall(
        pred: np.ndarray,
        gt_row: np.ndarray,
        q_vec: np.ndarray,
        v_ord: np.ndarray,
        inv_orig: np.ndarray,
        k_top: int = 10,
        tie_eps: float = 1e-5,
    ) -> float:
        g_list = [int(x) for x in gt_row[:k_top].tolist() if x >= 0]
        if not g_list:
            return 1.0
        g_k = set(g_list)
        p_k = {int(x) for x in pred[:k_top].tolist() if x >= 0}
        hits = len(g_k.intersection(p_k))
        extra = p_k - g_k
        if hits < len(g_k) and extra:
            kth_sc = float(v_ord[inv_orig[g_list[-1]]] @ q_vec)
            for pid in extra:
                if pid < len(inv_orig) and float(v_ord[inv_orig[pid]] @ q_vec) >= kth_sc - tie_eps:
                    hits += 1
        return min(1.0, hits / len(g_k))

    def train_router_and_calibrate(
        self,
        cal_queries: list[dict],
        cal_gt: np.ndarray,
        target_recall: float = 0.95,
        delta: float = 0.10,
    ):
        if not cal_queries or len(cal_queries) < 20:
            return {"cal_thresh": 0.5, "q_hat": 0.0, "n_cal": 0, "target_recall": target_recall, "delta": delta}
        c = self.compiled
        n_cal_all = min(250, len(cal_queries))
        cache_key = (id(cal_queries), n_cal_all, len(c["orig_ids"]))

        if self._cal_ladder_cache is not None and self._cal_ladder_cache[0] == cache_key:
            entries = self._cal_ladder_cache[1]
        else:
            inv_orig = np.empty(len(c["orig_ids"]), dtype=np.int32)
            inv_orig[c["orig_ids"]] = np.arange(len(c["orig_ids"]), dtype=np.int32)
            v_ord = c["V_ord"]
            entries = []
            for qi in range(n_cal_all):
                q = cal_queries[qi]
                feat = self._extract_query_feature(q, k_top=10)
                if feat is None:
                    continue
                t_a = time.perf_counter()
                r1 = self.search_one(q, k=10, probe_budget=32, rerank_k=220, beam_ef=128, force_mode=1)
                dt1 = time.perf_counter() - t_a
                rec1 = self._single_query_recall(r1, cal_gt[qi], q["vec"], v_ord, inv_orig, k_top=10)

                t_b = time.perf_counter()
                r2 = self.search_one(q, k=10, probe_budget=32, rerank_k=220, beam_ef=128, force_mode=2)
                dt2 = time.perf_counter() - t_b
                rec2 = self._single_query_recall(r2, cal_gt[qi], q["vec"], v_ord, inv_orig, k_top=10)

                ladder_recs = []
                for pb, rk, ef, fm in self.CONFORMAL_LADDER:
                    rl = self.search_one(
                        q, k=10, probe_budget=min(pb, self.k_cells), rerank_k=rk, beam_ef=ef, force_mode=fm
                    )
                    ladder_recs.append(self._single_query_recall(rl, cal_gt[qi], q["vec"], v_ord, inv_orig, k_top=10))
                entries.append({
                    "feat": feat,
                    "rec1": rec1, "dt1": dt1,
                    "rec2": rec2, "dt2": dt2,
                    "ladder_recs": ladder_recs,
                })
            self._cal_ladder_cache = (cache_key, entries)

        n_entries = len(entries)
        if n_entries < 16:
            return {"cal_thresh": self.conformal_thresh, "q_hat": self.conformal_q_hat, "n_cal": 0, "target_recall": target_recall, "delta": delta}

        # Monotone-envelope minimal sufficient ladder level l*(tau): smallest l where all l' >= l achieve rec >= tau
        n_rungs = len(self.CONFORMAL_LADDER)
        lvl_stars = []
        prefer_scans = []
        conf_scores = []
        for ent in entries:
            recs = ent["ladder_recs"]
            req_lvl = 0
            for idx_l in range(n_rungs - 1, -1, -1):
                if recs[idx_l] < target_recall - 1e-9:
                    req_lvl = min(n_rungs - 1, idx_l + 1)
                    break
            lvl_stars.append(float(req_lvl))
            ps = 1.0 if (ent["rec1"] >= ent["rec2"] - 0.03 and ent["dt1"] <= ent["dt2"] * 1.15) or ent["rec1"] >= target_recall else -1.0
            prefer_scans.append(ps)
            conf_scores.append(1.0 - max(ent["rec1"], ent["rec2"]))

        # Disjoint split: first 40% fits router difficulty estimator, last 60% calibrates finite-sample quantile
        split_idx = max(10, min(n_entries - 10, int(0.4 * n_entries)))
        X_all = torch.tensor([e["feat"] for e in entries], dtype=torch.float32)
        Y_all = torch.tensor([[prefer_scans[i], 0.0, lvl_stars[i]] for i in range(n_entries)], dtype=torch.float32)

        self.router = DistilledConformalRouter()
        opt = torch.optim.Adam(self.router.parameters(), lr=1e-2)
        X_tr, Y_tr = X_all[:split_idx], Y_all[:split_idx]
        for _ in range(250):
            pred = self.router(X_tr)
            loss = F.mse_loss(pred, Y_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        c["rw"] = self.router.export_numpy_weights()

        with torch.no_grad():
            pred_cal_lvls = self.router(X_all[split_idx:])[:, 2].numpy()
        true_cal_lvls = np.asarray(lvl_stars[split_idx:], dtype=np.float32)
        residuals = np.sort(true_cal_lvls - pred_cal_lvls)
        n_cal_hold = len(residuals)
        q_idx = min(n_cal_hold - 1, max(0, int(math.ceil((1.0 - delta) * (n_cal_hold + 1))) - 1))
        self.conformal_q_hat = float(residuals[q_idx])
        self.conformal_target = float(target_recall)
        self.conformal_delta = float(delta)

        cs = np.sort(np.asarray(conf_scores[split_idx:], dtype=np.float32))
        q_idx_legacy = min(len(cs) - 1, max(0, int(math.ceil((1.0 - delta) * (len(cs) + 1))) - 1))
        self.conformal_thresh = float(cs[q_idx_legacy])

        return {
            "cal_thresh": self.conformal_thresh,
            "q_hat": self.conformal_q_hat,
            "n_cal": n_cal_hold,
            "target_recall": float(target_recall),
            "delta": float(delta),
        }

    def search_batch_conformal(
        self,
        queries: list[dict],
        k: int = 10,
    ) -> tuple[np.ndarray, dict]:
        """Execute queries with distribution-free split-conformal effort escalation per query."""
        c = self.compiled
        rw = c["rw"]
        nq = len(queries)
        res = np.full((nq, k), -1, dtype=np.int32)
        lats = np.empty(nq, dtype=np.float64)
        chosen_levels = np.empty(nq, dtype=np.int32)
        max_lvl = len(self.CONFORMAL_LADDER) - 1
        q_hat = self.conformal_q_hat
        w1, b1, w2, b2, w3, b3 = rw["w1"], rw["b1"], rw["w2"], rw["b2"], rw["w3"], rw["b3"]

        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            feat = self._extract_query_feature(q, k_top=k)
            if feat is None:
                lats[i] = (time.perf_counter() - t0) * 1000.0
                chosen_levels[i] = 0
                continue
            _, _, pred_lvl = _router_mlp_infer(
                np.asarray(feat, dtype=np.float32), w1, b1, w2, b2, w3, b3
            )
            lvl = int(min(max_lvl, max(0, math.ceil(float(pred_lvl) + q_hat))))
            pb, rk, ef, fm = self.CONFORMAL_LADDER[lvl]
            out = self.search_one(
                q, k=k, probe_budget=min(pb, self.k_cells), rerank_k=rk, beam_ef=ef, force_mode=fm
            )
            lats[i] = (time.perf_counter() - t0) * 1000.0
            chosen_levels[i] = lvl
            m = min(k, len(out))
            if m > 0:
                res[i, :m] = out[:m]

        tot_s = float(lats.sum() / 1000.0)
        stats = {
            "qps": nq / max(tot_s, 1e-9),
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
            "p99_ms": float(np.percentile(lats, 99)),
            "mean_ms": float(np.mean(lats)),
            "mean_level": float(np.mean(chosen_levels)),
        }
        return res, stats

    def warmup(self):
        if not self.compiled:
            return
        q = {
            "vec": np.ones(self.d_vec, dtype=np.float32) / math.sqrt(self.d_vec),
            "lon_min": -180.0, "lon_max": 180.0, "lat_min": -90.0, "lat_max": 90.0,
            "t_min": -1e6, "t_max": 1e6,
            "l1": -1, "l2": -1, "l3": -1,
            "use_box": True, "use_time": False, "tax_level": 0,
        }
        for fm in [0, 1, 2, -1]:
            self.search_one(q, k=10, probe_budget=16, rerank_k=64, beam_ef=32, force_mode=fm)

    def search_one(
        self,
        q: dict,
        k: int = 10,
        probe_budget: int = 32,
        rerank_k: int = 200,
        beam_ef: int = 128,
        force_mode: int = -1,
    ) -> np.ndarray:
        c = self.compiled
        sc = self._scratch
        sc["stamp_val"] += 3
        if sc["stamp_val"] > 2_000_000_000:
            sc["visited_stamp"].fill(0)
            sc["cell_bias_stamp"].fill(0)
            sc["stamp_val"] = 3

        rw = c["rw"]
        mode = 1 if (self.ablation == "no_router" and force_mode < 0) else force_mode

        cnt = _search_single_query(
            q["vec"],
            float(q["lon_min"]), float(q["lon_max"]), float(q["lat_min"]), float(q["lat_max"]),
            float(q["t_min"]), float(q["t_max"]),
            int(q["l1"]), int(q["l2"]), int(q["l3"]),
            bool(q["use_box"]), bool(q["use_time"]), int(q["tax_level"]),
            k, probe_budget, rerank_k, beam_ef, mode,
            c["V_ord"], c["C_ord"], c["T_ord"], c["H_ord"], c["alive_mask"], c["orig_ids"],
            c["offsets"], c["counts"], c["mbr"], c["l1_mask"], c["l2_mask"], c["l3_mask"],
            c["proto_vec"], c["codes"], c["codebooks"], c["rot_mat"], c["n_subspaces"], c["stages_per_sub"], c["phi_basis"], c["w_film"], c["beta_all"],
            c["cell_of_point"], c["nsb_indptr"], c["nsb_indices"],
            rw["w1"], rw["b1"], rw["w2"], rw["b2"], rw["w3"], rw["b3"],
            float(self.conformal_thresh),
            sc["cand_cells"], sc["cand_scores"], sc["base_luts"], sc["lut_buf"],
            sc["cell_bias_cache"], sc["cell_bias_stamp"],
            sc["heap_scores"], sc["heap_ids"], sc["visited_stamp"], sc["stamp_val"],
            sc["beam_scores"], sc["beam_ids"], sc["out_ids"], sc["out_scores"],
        )
        return sc["out_ids"][:cnt].copy()

    def search_batch(
        self,
        queries: list[dict],
        k: int = 10,
        probe_budget: int = 32,
        rerank_k: int = 200,
        beam_ef: int = 128,
        force_mode: int = -1,
    ) -> tuple[np.ndarray, dict]:
        nq = len(queries)
        res = np.full((nq, k), -1, dtype=np.int32)
        lats = np.empty(nq, dtype=np.float64)
        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            out = self.search_one(q, k=k, probe_budget=probe_budget, rerank_k=rerank_k, beam_ef=beam_ef, force_mode=force_mode)
            lats[i] = (time.perf_counter() - t0) * 1000.0
            m = min(k, len(out))
            if m > 0:
                res[i, :m] = out[:m]
        tot_s = float(lats.sum() / 1000.0)
        stats = {
            "qps": nq / max(tot_s, 1e-9),
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
            "p99_ms": float(np.percentile(lats, 99)),
            "mean_ms": float(np.mean(lats)),
        }
        return res, stats

    def dynamic_insert_delete(
        self,
        new_vectors: np.ndarray,
        new_coords: np.ndarray,
        new_ts: np.ndarray,
        new_tax: np.ndarray,
        delete_orig_ids: np.ndarray | None = None,
        device: str = "cuda",
    ) -> dict:
        t0 = time.time()
        c = self.compiled
        if delete_orig_ids is not None and len(delete_orig_ids) > 0:
            del_set = set(delete_orig_ids.tolist())
            orig = c["orig_ids"]
            for i in range(len(orig)):
                if orig[i] in del_set:
                    c["alive_mask"][i] = 0

        m_new = len(new_vectors)
        if m_new > 0:
            new_cids = self.assign_cells(new_vectors, new_coords, new_ts, new_tax, device=device)
            with torch.no_grad():
                cell_ctx = self.partitioner.get_cell_ctx()
            new_codes, _, _, _, _, _ = self.quantizer.encode_all(new_vectors, new_cids, cell_ctx, device=device)

            n_old = len(c["V_ord"])
            all_V = np.vstack([c["V_ord"], new_vectors.astype(np.float32)])
            all_C = np.vstack([c["C_ord"], new_coords.astype(np.float32)])
            all_T = np.concatenate([c["T_ord"], new_ts.astype(np.float32)])
            all_H = np.vstack([c["H_ord"], new_tax.astype(np.int32)])
            all_alive = np.concatenate([c["alive_mask"], np.ones(m_new, dtype=np.uint8)])
            all_orig = np.concatenate([c["orig_ids"], np.arange(n_old, n_old + m_new, dtype=np.int32)])
            all_cids = np.concatenate([c["cell_of_point"], new_cids])
            all_codes = np.vstack([c["codes"], new_codes])

            deg = self.m_intra + self.m_bridge
            new_edges = np.full((m_new, deg), -1, dtype=np.int32)
            for idx_i in range(m_new):
                cid = int(new_cids[idx_i])
                s_o, e_o = int(c["offsets"][cid]), int(c["offsets"][cid + 1])
                if e_o > s_o:
                    take = min(deg, e_o - s_o)
                    picks = np.linspace(s_o, e_o - 1, take, dtype=np.int32)
                    new_edges[idx_i, :take] = picks
                    anchor = int(picks[0])
                    c["nsb_indices"][c["nsb_indptr"][anchor + 1] - 1] = n_old + idx_i

            w2_bits = c["l2_mask"].shape[1] * 64
            w3_bits = c["l3_mask"].shape[1] * 64
            for i in range(m_new):
                cid = int(new_cids[i])
                x, y = float(new_coords[i, 0]), float(new_coords[i, 1])
                ts = float(new_ts[i])
                c["mbr"][cid, 0] = min(c["mbr"][cid, 0], x)
                c["mbr"][cid, 1] = max(c["mbr"][cid, 1], x)
                c["mbr"][cid, 2] = min(c["mbr"][cid, 2], y)
                c["mbr"][cid, 3] = max(c["mbr"][cid, 3], y)
                c["mbr"][cid, 4] = min(c["mbr"][cid, 4], ts)
                c["mbr"][cid, 5] = max(c["mbr"][cid, 5], ts)
                l1, l2, l3 = int(new_tax[i, 0]), int(new_tax[i, 1]), int(new_tax[i, 2])
                if l1 >= 0 and (l1 >> 6) < c["l1_mask"].shape[1]:
                    c["l1_mask"][cid, l1 >> 6] |= np.uint64(1 << (l1 & 63))
                if l2 >= 0:
                    b2 = l2 & (w2_bits - 1)
                    c["l2_mask"][cid, b2 >> 6] |= np.uint64(1 << (b2 & 63))
                if l3 >= 0:
                    b3a = (l3 * 2654435761) & (w3_bits - 1)
                    b3b = (l3 * 2246822519 + 17) & (w3_bits - 1)
                    c["l3_mask"][cid, b3a >> 6] |= np.uint64(1 << (b3a & 63))
                    c["l3_mask"][cid, b3b >> 6] |= np.uint64(1 << (b3b & 63))

            extra_indptr = np.arange(c["nsb_indptr"][-1] + deg, c["nsb_indptr"][-1] + (m_new + 1) * deg, deg, dtype=np.int64)
            c["nsb_indptr"] = np.concatenate([c["nsb_indptr"], extra_indptr])
            c["nsb_indices"] = np.concatenate([c["nsb_indices"], new_edges.ravel()])

            meta = compile_cell_metadata(all_cids, all_C, all_T, all_H, self.k_cells)
            ord2 = meta["order"]
            c["V_ord"] = np.ascontiguousarray(all_V[ord2])
            c["C_ord"] = np.ascontiguousarray(all_C[ord2])
            c["T_ord"] = np.ascontiguousarray(all_T[ord2])
            c["H_ord"] = np.ascontiguousarray(all_H[ord2])
            c["alive_mask"] = np.ascontiguousarray(all_alive[ord2])
            c["orig_ids"] = np.ascontiguousarray(all_orig[ord2])
            c["codes"] = np.ascontiguousarray(all_codes[ord2])
            c["cell_of_point"] = np.ascontiguousarray(all_cids[ord2])
            c["offsets"] = meta["offsets"]
            c["counts"] = meta["counts"]
            inv = np.empty(len(ord2), dtype=np.int32)
            inv[ord2] = np.arange(len(ord2), dtype=np.int32)
            deg_mat = c["nsb_indices"].reshape(-1, deg)[ord2]
            valid_e = deg_mat >= 0
            deg_mat[valid_e] = inv[deg_mat[valid_e]]
            c["nsb_indices"] = np.ascontiguousarray(deg_mat.ravel())
            self._init_scratch(len(ord2), self.k_cells, self.m_stages, c["codebooks"].shape[1], c["phi_basis"].shape[0])

        elapsed = time.time() - t0
        return {"inserted": m_new, "update_sec": elapsed, "insert_throughput": m_new / max(elapsed, 1e-6)}
