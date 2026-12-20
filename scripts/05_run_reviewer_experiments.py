r"""
E8 Reviewer-Driven Deep Systems, Stress-Ablation, Statistical Stability, and Profiling Studies
for VLDB 2027 Strong-Accept Revision:
  E8a: Storage-Tiered Reranking & Total Resident RAM (Hot-FP32, Tiered-FP16, Tiered-SQ8, Cold-MMap, Pure-PC-RVQ-ADC)
  E8b: Broad-Selectivity Path-2, OOD Uncorrelated, and Deep-L3 Stress Ablations
  E8c: 3-Seed Reproducibility (mean +/- std) & Paired Wilcoxon Significance + 95% Bootstrap CI
  E8d: Microsecond Execution Pipeline Stage Breakdown & Path-0/1/2 Dispatch Mix

Writes verified JSON output to:
  results\e8_reviewer_revision.json
"""

from __future__ import annotations
import os
import sys
import gc
import json
import time
import math
from pathlib import Path
import numpy as np
import torch
import faiss
from numba import njit
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
from maniroute.engine import (
    ManiRouteIndex,
    _prune_cells,
    _check_point_pred,
    _heap_push_min,
    _dot_f32,
    _eval_point_adc_rank_r,
    _specialize_cell_lut,
    _build_base_query_luts,
    _router_mlp_infer,
)
from maniroute.workloads import generate_workload, evaluate_recall
from maniroute.baselines import BaselineRunner, _grid_prefilter_scan


# Build 256 KB exact IEEE-754 float16 -> float32 lookup table for Numba-LLVM kernels
_U16_ALL = np.arange(65536, dtype=np.uint16)
_F16_RAW = np.frombuffer(_U16_ALL.tobytes(), dtype=np.float16).astype(np.float32)
FP16_LUT = np.where(np.isfinite(_F16_RAW), _F16_RAW, 0.0).astype(np.float32)


def load_ds(name: str, max_n: int | None = None) -> dict:
    d = config.DATASETS_ROOT / name
    V = np.load(d / "vectors.npy", mmap_mode="r")
    n = len(V) if max_n is None else min(len(V), max_n)
    V = np.ascontiguousarray(V[:n], dtype=np.float32)
    C = np.ascontiguousarray(np.load(d / "coords.npy")[:n], dtype=np.float32)
    T = np.ascontiguousarray(np.load(d / "timestamps.npy")[:n], dtype=np.float32)
    H = np.ascontiguousarray(np.load(d / "tax_paths.npy")[:n], dtype=np.int32)

    QV = np.ascontiguousarray(np.load(d / "query_vectors.npy"), dtype=np.float32)
    QC = np.ascontiguousarray(np.load(d / "query_coords.npy"), dtype=np.float32)
    QT = np.ascontiguousarray(np.load(d / "query_timestamps.npy"), dtype=np.float32)
    QH = np.ascontiguousarray(np.load(d / "query_tax_paths.npy"), dtype=np.int32)
    meta = json.loads((d / "tax_tree.json").read_text(encoding="utf-8"))
    return {
        "name": name, "V": V, "C": C, "T": T, "H": H,
        "QV": QV, "QC": QC, "QT": QT, "QH": QH,
        "n_l1": int(max(H[:, 0].max() + 1, 1)),
        "n_l2": int(max(H[:, 1].max() + 1, 1)),
        "n_l3": int(max(H[:, 2].max() + 1, 1)),
        "meta": meta,
    }


def interp_qps_at_recall(pareto: list[dict], target_r: float = 0.95) -> float | None:
    pts = sorted([(pt["recall10"], pt["qps"]) for pt in pareto], key=lambda x: x[0])
    if not pts or max(p[0] for p in pts) < target_r:
        return None
    for i in range(len(pts) - 1):
        r0, q0 = pts[i]
        r1, q1 = pts[i + 1]
        if r0 <= target_r <= r1:
            if abs(r1 - r0) < 1e-9:
                return max(q0, q1)
            return q0 + ((target_r - r0) / (r1 - r0)) * (q1 - q0)
    best = min(pts, key=lambda p: abs(p[0] - target_r))
    return best[1] if best[0] >= target_r else None


@njit(fastmath=True, cache=True)
def _dot_fp16_lut(q: np.ndarray, row_u16: np.ndarray, lut: np.ndarray) -> float:
    s = np.float32(0.0)
    for j in range(q.shape[0]):
        s += q[j] * lut[row_u16[j]]
    return float(s)


@njit(fastmath=True, cache=True)
def _dot_sq8(q: np.ndarray, q_sum: float, row_u8: np.ndarray, vmin: float, vscale: float) -> float:
    s = np.float32(0.0)
    for j in range(q.shape[0]):
        s += q[j] * np.float32(row_u8[j])
    return float(vmin * q_sum + vscale * s)


@njit(fastmath=True, cache=True)
def _search_tiered_query(
    q_vec: np.ndarray,
    q_sum: float,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
    k_top: int, probe_budget: int, rerank_k: int, beam_ef: int,
    tier_mode: int,  # 1=Tiered-FP16, 2=Tiered-SQ8, 3=Pure-PC-RVQ-ADC (zero raw vector access)
    V_f16_u16: np.ndarray,
    fp16_lut: np.ndarray,
    V_sq8: np.ndarray,
    sq8_min: np.ndarray,
    sq8_scale: np.ndarray,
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

    n_total = C_ord.shape[0]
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
    if mode != 0 or tier_mode == 3:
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
            lut_built = False
            bias_computed = False
            bias = 0.0
            n_hits = 0
            for p in range(s_off, e_off):
                if alive_mask[p] == 0:
                    continue
                if no_check or _check_point_pred(
                    C_ord[p, 0], C_ord[p, 1], T_ord[p], H_ord[p, 0], H_ord[p, 1], H_ord[p, 2],
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                ):
                    if tier_mode == 1:
                        sc = _dot_fp16_lut(q_vec, V_f16_u16[p], fp16_lut)
                    elif tier_mode == 2:
                        sc = _dot_sq8(q_vec, q_sum, V_sq8[p], sq8_min[p], sq8_scale[p])
                    else:
                        n_hits += 1
                        if not bias_computed:
                            bias = _dot_f32(q_rot, beta_all[c])
                            bias_computed = True
                        if n_hits <= 3:
                            sc = _eval_point_adc_rank_r(codes[p], w_film[c], bias, base_luts)
                        else:
                            if not lut_built:
                                _specialize_cell_lut(w_film[c], base_luts, lut_buf)
                                lut_built = True
                            sc = bias
                            for m in range(M):
                                sc += lut_buf[m, codes[p, m]]
                    heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, p)

    elif mode == 1:
        cand_cap = k_top if tier_mode == 3 else min(max(k_top, rerank_k), heap_scores.shape[0])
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
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level,
                ):
                    n_valid_found += 1
                    n_cell_hits += 1
                    if not bias_computed:
                        bias = _dot_f32(q_rot, beta_all[c])
                        bias_computed = True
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
        if tier_mode != 3 and n_cand > 0:
            exact_sz = 0
            for i in range(n_cand):
                beam_ids[i] = heap_ids[i]
            for i in range(n_cand):
                pid = beam_ids[i]
                if tier_mode == 1:
                    sc = _dot_fp16_lut(q_vec, V_f16_u16[pid], fp16_lut)
                else:
                    sc = _dot_sq8(q_vec, q_sum, V_sq8[pid], sq8_min[pid], sq8_scale[pid])
                exact_sz = _heap_push_min(heap_scores, heap_ids, exact_sz, k_top, sc, pid)
            heap_sz = exact_sz

    else:
        beam_sz = 0
        max_beam = min(beam_ef, beam_scores.shape[0])
        cand_cap = k_top if tier_mode == 3 else min(max(k_top, rerank_k), heap_scores.shape[0])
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
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level,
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
            for ei in range(nsb_indptr[best_u], nsb_indptr[best_u + 1]):
                nb = nsb_indices[ei]
                if nb < 0 or visited_stamp[nb] >= stamp_val:
                    continue
                visited_stamp[nb] = stamp_val
                if alive_mask[nb] == 1 and _check_point_pred(
                    C_ord[nb, 0], C_ord[nb, 1], T_ord[nb], H_ord[nb, 0], H_ord[nb, 1], H_ord[nb, 2],
                    lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level,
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
                            lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level,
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

        n_cand = heap_sz
        if tier_mode != 3 and n_cand > 0:
            exact_sz = 0
            for i in range(n_cand):
                beam_ids[i] = heap_ids[i]
            for i in range(n_cand):
                pid = beam_ids[i]
                if tier_mode == 1:
                    sc = _dot_fp16_lut(q_vec, V_f16_u16[pid], fp16_lut)
                else:
                    sc = _dot_sq8(q_vec, q_sum, V_sq8[pid], sq8_min[pid], sq8_scale[pid])
                exact_sz = _heap_push_min(heap_scores, heap_ids, exact_sz, k_top, sc, pid)
            heap_sz = exact_sz

    for i in range(heap_sz):
        out_ids[i] = orig_ids[heap_ids[i]]
        out_scores[i] = heap_scores[i]
    for i in range(heap_sz):
        for j in range(i + 1, heap_sz):
            if out_scores[j] > out_scores[i]:
                out_scores[i], out_scores[j] = out_scores[j], out_scores[i]
                out_ids[i], out_ids[j] = out_ids[j], out_ids[i]
    return heap_sz


def eval_tiered_search(
    mr: ManiRouteIndex,
    test_q: list[dict],
    test_gt: np.ndarray,
    ds: dict,
    tier_mode: int,
    V_f16_u16: np.ndarray,
    V_sq8: np.ndarray,
    sq8_min: np.ndarray,
    sq8_scale: np.ndarray,
    pb: int = 48,
    rk: int = 280,
    ef: int = 128,
) -> dict:
    c = mr.compiled
    sc = mr._scratch
    rw = c["rw"]
    nq = len(test_q)
    preds = np.full((nq, 10), -1, dtype=np.int32)
    lats = np.empty(nq, dtype=np.float64)

    # Warmup tier_mode
    q0 = test_q[0]
    _search_tiered_query(
        q0["vec"], float(q0["vec"].sum()),
        float(q0["lon_min"]), float(q0["lon_max"]), float(q0["lat_min"]), float(q0["lat_max"]),
        float(q0["t_min"]), float(q0["t_max"]), int(q0["l1"]), int(q0["l2"]), int(q0["l3"]),
        bool(q0["use_box"]), bool(q0["use_time"]), int(q0["tax_level"]),
        10, pb, rk, ef, tier_mode,
        V_f16_u16, FP16_LUT, V_sq8, sq8_min, sq8_scale,
        c["C_ord"], c["T_ord"], c["H_ord"], c["alive_mask"], c["orig_ids"],
        c["offsets"], c["counts"], c["mbr"], c["l1_mask"], c["l2_mask"], c["l3_mask"],
        c["proto_vec"], c["codes"], c["codebooks"], c["rot_mat"], c["n_subspaces"], c["stages_per_sub"],
        c["phi_basis"], c["w_film"], c["beta_all"],
        c["cell_of_point"], c["nsb_indptr"], c["nsb_indices"],
        rw["w1"], rw["b1"], rw["w2"], rw["b2"], rw["w3"], rw["b3"], float(mr.conformal_thresh),
        sc["cand_cells"], sc["cand_scores"], sc["base_luts"], sc["lut_buf"],
        sc["cell_bias_cache"], sc["cell_bias_stamp"],
        sc["heap_scores"], sc["heap_ids"], sc["visited_stamp"], sc["stamp_val"] + 5,
        sc["beam_scores"], sc["beam_ids"], sc["out_ids"], sc["out_scores"],
    )
    sc["stamp_val"] += 10

    for i, q in enumerate(test_q):
        sc["stamp_val"] += 3
        if sc["stamp_val"] > 2_000_000_000:
            sc["visited_stamp"].fill(0)
            sc["cell_bias_stamp"].fill(0)
            sc["stamp_val"] = 3
        q_s = float(q["vec"].sum())
        t0 = time.perf_counter()
        cnt = _search_tiered_query(
            q["vec"], q_s,
            float(q["lon_min"]), float(q["lon_max"]), float(q["lat_min"]), float(q["lat_max"]),
            float(q["t_min"]), float(q["t_max"]), int(q["l1"]), int(q["l2"]), int(q["l3"]),
            bool(q["use_box"]), bool(q["use_time"]), int(q["tax_level"]),
            10, pb, rk, ef, tier_mode,
            V_f16_u16, FP16_LUT, V_sq8, sq8_min, sq8_scale,
            c["C_ord"], c["T_ord"], c["H_ord"], c["alive_mask"], c["orig_ids"],
            c["offsets"], c["counts"], c["mbr"], c["l1_mask"], c["l2_mask"], c["l3_mask"],
            c["proto_vec"], c["codes"], c["codebooks"], c["rot_mat"], c["n_subspaces"], c["stages_per_sub"],
            c["phi_basis"], c["w_film"], c["beta_all"],
            c["cell_of_point"], c["nsb_indptr"], c["nsb_indices"],
            rw["w1"], rw["b1"], rw["w2"], rw["b2"], rw["w3"], rw["b3"], float(mr.conformal_thresh),
            sc["cand_cells"], sc["cand_scores"], sc["base_luts"], sc["lut_buf"],
            sc["cell_bias_cache"], sc["cell_bias_stamp"],
            sc["heap_scores"], sc["heap_ids"], sc["visited_stamp"], sc["stamp_val"],
            sc["beam_scores"], sc["beam_ids"], sc["out_ids"], sc["out_scores"],
        )
        lats[i] = (time.perf_counter() - t0) * 1000.0
        if cnt > 0:
            m = min(10, cnt)
            preds[i, :m] = sc["out_ids"][:m]

    r10 = evaluate_recall(
        preds, test_gt, k=10, vectors=ds["V"], queries=test_q,
        coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"],
    )
    tot_s = float(lats.sum() / 1000.0)
    return {
        "recall10": r10,
        "qps": nq / max(tot_s, 1e-9),
        "p50_ms": float(np.percentile(lats, 50)),
        "p99_ms": float(np.percentile(lats, 99)),
    }


def run_e8a_tiered_storage(device: str = "cuda") -> dict:
    print("\n================ E8a Storage-Tiered Reranking & Total Resident RAM ================")
    out = {}
    for ds_name in ["Overture-Places-2026-1M", "ChinaJobs-2026-1M"]:
        ds = load_ds(ds_name)
        n, d = ds["V"].shape
        queries, gt = generate_workload(
            ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
            n_queries=450, selectivities=[0.0005, 0.002, 0.01, 0.05, 0.15],
            mode="mixed", seed=config.DEFAULT_SEED,
        )
        cal_q, test_q = queries[:150], queries[150:]
        cal_gt, test_gt = gt[:150], gt[150:]

        mr = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=64, k2=32, m_stages=16)
        mr.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=10, epochs_rvq=12, device=device)
        mr.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
        mr.warmup()
        mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.95)

        idx_mb = mr.memory_bytes()["compressed_index_mb"]
        fp32_mb = mr.memory_bytes()["raw_vectors_mb"]
        # 1. Hot-FP32
        pred_h, st_h = mr.search_batch(test_q, k=10, probe_budget=48, rerank_k=280, beam_ef=128)
        r_h = evaluate_recall(pred_h, test_gt, k=10, vectors=ds["V"], queries=test_q, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"])

        # Prepare compact rerank arrays
        V_ord = mr.compiled["V_ord"]
        V_f16_u16 = np.ascontiguousarray(V_ord.astype(np.float16).view(np.uint16))
        vmin = V_ord.min(axis=1).astype(np.float32)
        vmax = V_ord.max(axis=1).astype(np.float32)
        vscale = np.maximum((vmax - vmin) / 255.0, 1e-8).astype(np.float32)
        V_sq8 = np.ascontiguousarray(np.clip(np.round((V_ord - vmin[:, None]) / vscale[:, None]), 0, 255).astype(np.uint8))

        res_fp16 = eval_tiered_search(mr, test_q, test_gt, ds, 1, V_f16_u16, V_sq8, vmin, vscale)
        res_sq8 = eval_tiered_search(mr, test_q, test_gt, ds, 2, V_f16_u16, V_sq8, vmin, vscale)
        res_adc16 = eval_tiered_search(mr, test_q, test_gt, ds, 3, V_f16_u16, V_sq8, vmin, vscale)

        # Cold-MMap: save V_ord to NVMe/cache memmap and measure runtime without resident float32 RAM
        tmp_mm_path = config.CACHE_ROOT / f"tmp_vord_{ds_name}.dat"
        mm_w = np.memmap(tmp_mm_path, dtype=np.float32, mode="w+", shape=V_ord.shape)
        mm_w[:] = V_ord
        mm_w.flush()
        del mm_w
        mr.compiled["V_ord"] = np.memmap(tmp_mm_path, dtype=np.float32, mode="r", shape=V_ord.shape)
        mr.search_batch(test_q[:5], k=10, probe_budget=48, rerank_k=280, beam_ef=128)
        pred_mm, st_mm = mr.search_batch(test_q, k=10, probe_budget=48, rerank_k=280, beam_ef=128)
        r_mm = evaluate_recall(pred_mm, test_gt, k=10, vectors=ds["V"], queries=test_q, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"])
        mr.compiled["V_ord"] = V_ord
        try:
            tmp_mm_path.unlink(missing_ok=True)
        except Exception:
            pass

        # Release before fitting Pure-ADC M=32
        del mr, V_f16_u16, V_sq8, vmin, vscale
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        mr32 = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=64, k2=32, m_stages=32)
        mr32.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=10, epochs_rvq=12, device=device)
        mr32.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
        mr32.warmup()
        mr32.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.95)
        idx32_mb = mr32.memory_bytes()["compressed_index_mb"]
        dummy_u16 = np.zeros((1, 1), dtype=np.uint16)
        dummy_u8 = np.zeros((1, 1), dtype=np.uint8)
        dummy_f32 = np.zeros(1, dtype=np.float32)
        res_adc32 = eval_tiered_search(mr32, test_q, test_gt, ds, 3, dummy_u16, dummy_u8, dummy_f32, dummy_f32)
        del mr32
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        out[ds_name] = {
            "Hot-FP32": {"recall10": r_h, "qps": st_h["qps"], "p99_ms": st_h["p99_ms"], "hot_ram_mb": idx_mb, "total_ram_mb": idx_mb + fp32_mb},
            "Tiered-FP16": {**res_fp16, "hot_ram_mb": idx_mb, "total_ram_mb": idx_mb + fp32_mb * 0.5},
            "Tiered-SQ8": {**res_sq8, "hot_ram_mb": idx_mb, "total_ram_mb": idx_mb + fp32_mb * 0.25 + (8.0 * n) / (1024 * 1024)},
            "Cold-MMap": {"recall10": r_mm, "qps": st_mm["qps"], "p99_ms": st_mm["p99_ms"], "hot_ram_mb": idx_mb, "total_ram_mb": idx_mb},
            "Pure-ADC-16B": {**res_adc16, "hot_ram_mb": idx_mb, "total_ram_mb": idx_mb},
            "Pure-ADC-32B": {**res_adc32, "hot_ram_mb": idx32_mb, "total_ram_mb": idx32_mb},
        }
        for k_t, v_t in out[ds_name].items():
            print(f"  {ds_name:24s} | {k_t:13s}: R@10={v_t['recall10']:.4f}, QPS={v_t['qps']:7.1f}, p99={v_t['p99_ms']:5.2f}ms, TotalRAM={v_t['total_ram_mb']:6.1f}MB")
    return out


def run_e8b_stress_ablations(device: str = "cuda") -> dict:
    print("\n================ E8b Stress-Regime Ablations (Path-2 Broad, OOD, Deep-L3) ================")
    ds = load_ds("Overture-Places-2026-1M")
    n, d = ds["V"].shape
    cal_q, cal_gt = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=250, selectivities=[0.0005, 0.002, 0.01, 0.05, 0.15], mode="mixed", seed=123,
    )
    tq_broad, tgt_broad = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=150, selectivities=[0.05, 0.15, 0.25], mode="mixed", seed=777,
    )
    tq_ood, tgt_ood = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=120, selectivities=[0.005, 0.02, 0.05], mode="joint4", correlated=False, seed=888,
    )
    tq_l3, tgt_l3 = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=120, selectivities=[0.005, 0.02, 0.05], mode="box_tax3", correlated=True, seed=999,
    )

    variants = [None, "no_poincare", "no_sph", "no_ot", "no_film", "no_nsb", "no_router"]
    res = {}
    for var in variants:
        vname = "Full_ManiRoute" if var is None else var
        mr = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=64, k2=32, m_stages=16, ablation=var)
        mr.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=9, epochs_rvq=10, device=device)
        mr.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
        mr.warmup()
        mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.95)

        fm_broad = 1 if var == "no_router" else 2
        pb_l3, rk_l3, ef_l3 = 56, 320, 160
        p_b, s_b = mr.search_batch(tq_broad, k=10, probe_budget=16, rerank_k=360, beam_ef=192, force_mode=fm_broad)
        r_b = evaluate_recall(p_b, tgt_broad, k=10, vectors=ds["V"], queries=tq_broad, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"])

        p_o, s_o = mr.search_batch(tq_ood, k=10, probe_budget=56, rerank_k=320, beam_ef=160)
        r_o = evaluate_recall(p_o, tgt_ood, k=10, vectors=ds["V"], queries=tq_ood, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"])

        p_l, s_l = mr.search_batch(tq_l3, k=10, probe_budget=pb_l3, rerank_k=rk_l3, beam_ef=ef_l3)
        r_l = evaluate_recall(p_l, tgt_l3, k=10, vectors=ds["V"], queries=tq_l3, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"])

        res[vname] = {
            "broad_path2": {"recall10": r_b, **s_b},
            "ood_joint4": {"recall10": r_o, **s_o},
            "deep_l3": {"recall10": r_l, **s_l},
            "cell_cv": mr.build_stats["cell_cv"],
        }
        print(f"  {vname:16s} | Broad-Path2 R={r_b:.4f} ({s_b['qps']:.0f} QPS) | OOD R={r_o:.4f} ({s_o['qps']:.0f} QPS) | L3 R={r_l:.4f} ({s_l['qps']:.0f} QPS) | CV={mr.build_stats['cell_cv']:.3f}")
        del mr
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return res


def _time_per_query_baseline(runner: BaselineRunner, name: str, test_q: list[dict], param: int = 0) -> tuple[np.ndarray, np.ndarray]:
    nq = len(test_q)
    lats = np.empty(nq, dtype=np.float64)
    preds = np.full((nq, 10), -1, dtype=np.int32)
    if name == "HNSW-PreFilter":
        g = runner.indexes["grid"]
        for i, q in enumerate(test_q):
            t0 = time.perf_counter()
            cnt = _grid_prefilter_scan(
                q["vec"], 10, g["V"], g["C"], g["T"], g["H"], g["orig"], g["offsets"], g["mbr"], g["nx"], g["ny"],
                q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                runner.heap_scores, runner.heap_ids, runner.out_ids,
            )
            lats[i] = (time.perf_counter() - t0) * 1000.0
            if cnt > 0:
                preds[i, :min(10, cnt)] = runner.out_ids[:min(10, cnt)]
    elif name == "FAISS-IVF-PreFilter":
        ivf = runner.indexes["ivf"]
        ivf.nprobe = param
        for i, q in enumerate(test_q):
            t0 = time.perf_counter()
            mask = np.ones(runner.n, dtype=bool)
            if q["use_box"]:
                mask &= (runner.C[:, 0] >= q["lon_min"]) & (runner.C[:, 0] <= q["lon_max"]) & (runner.C[:, 1] >= q["lat_min"]) & (runner.C[:, 1] <= q["lat_max"])
            if q["use_time"]:
                mask &= (runner.T >= q["t_min"]) & (runner.T <= q["t_max"])
            if q["tax_level"] == 1:
                mask &= (runner.H[:, 0] == q["l1"])
            elif q["tax_level"] == 2:
                mask &= (runner.H[:, 1] == q["l2"])
            elif q["tax_level"] == 3:
                mask &= (runner.H[:, 2] == q["l3"])
            cids = np.flatnonzero(mask).astype(np.int64)
            if len(cids) > 0:
                sp = faiss.SearchParametersIVF(sel=faiss.IDSelectorBatch(cids), nprobe=param)
                _, I_b = ivf.search(q["vec"][None, :], 10, params=sp)
                v = I_b[0][I_b[0] >= 0]
                if len(v) > 0:
                    preds[i, :len(v)] = v[:10]
            lats[i] = (time.perf_counter() - t0) * 1000.0
    return preds, lats


def run_e8c_multiseed_and_sig(device: str = "cuda") -> dict:
    print("\n================ E8c 3-Seed Stability & Paired Wilcoxon Statistical Significance ================")
    out = {}
    for ds_name in ["Overture-Places-2026-1M", "ChinaJobs-2026-1M"]:
        ds = load_ds(ds_name)
        n, d = ds["V"].shape
        queries, gt = generate_workload(
            ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
            n_queries=450, selectivities=[0.0005, 0.002, 0.01, 0.05, 0.15],
            mode="mixed", seed=config.DEFAULT_SEED,
        )
        cal_q, test_q = queries[:150], queries[150:]
        cal_gt, test_gt = gt[:150], gt[150:]

        seed_runs = []
        lat_mr_ref = None
        for seed in [42, 1024, 2027]:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(seed)
            mr = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=64, k2=32, m_stages=16)
            mr.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=10, epochs_rvq=12, device=device)
            mr.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
            mr.warmup()
            mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.95)

            pts = []
            for (pb, rk, bef) in [(16, 120, 48), (28, 180, 80), (48, 280, 128), (72, 420, 192), (120, 650, 280)]:
                pred, st = mr.search_batch(test_q, k=10, probe_budget=pb, rerank_k=rk, beam_ef=bef)
                r10 = evaluate_recall(pred, test_gt, k=10, vectors=ds["V"], queries=test_q, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"])
                pts.append({"param": (pb, rk, bef), "recall10": r10, **st})
            q95 = interp_qps_at_recall(pts, 0.95)
            p_mid = pts[2]  # (48, 280, 128)
            seed_runs.append({
                "seed": seed,
                "qps_at_95": q95,
                "mid_recall10": p_mid["recall10"],
                "mid_qps": p_mid["qps"],
                "mid_p99_ms": p_mid["p99_ms"],
                "max_recall10": max(p["recall10"] for p in pts),
                "cell_cv": mr.build_stats["cell_cv"],
            })

            if seed == 42:
                lat_mr_ref = np.empty(len(test_q), dtype=np.float64)
                for qi, q in enumerate(test_q):
                    t0 = time.perf_counter()
                    mr.search_one(q, k=10, probe_budget=48, rerank_k=280, beam_ef=128)
                    lat_mr_ref[qi] = (time.perf_counter() - t0) * 1000.0

            del mr
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        # Paired per-query latencies vs HNSW-PreFilter & FAISS-IVF-PreFilter (p=32)
        runner = BaselineRunner(ds["V"], ds["C"], ds["T"], ds["H"])
        runner.build_all(only={"ivf", "grid"})
        faiss.omp_set_num_threads(1)
        _, lat_hnsw = _time_per_query_baseline(runner, "HNSW-PreFilter", test_q, param=0)
        _, lat_ivf = _time_per_query_baseline(runner, "FAISS-IVF-PreFilter", test_q, param=32)

        w_hnsw = wilcoxon(lat_hnsw, lat_mr_ref, alternative="greater")
        w_ivf = wilcoxon(lat_ivf, lat_mr_ref, alternative="greater")
        rng_b = np.random.default_rng(42)
        boot_hnsw, boot_ivf = [], []
        n_q = len(lat_mr_ref)
        for _ in range(2000):
            idx_b = rng_b.integers(0, n_q, size=n_q)
            m_mr = float(np.mean(lat_mr_ref[idx_b]))
            boot_hnsw.append(float(np.mean(lat_hnsw[idx_b])) / m_mr)
            boot_ivf.append(float(np.mean(lat_ivf[idx_b])) / m_mr)

        q95_vals = [s["qps_at_95"] for s in seed_runs if s["qps_at_95"] is not None]
        cv_vals = [s["cell_cv"] for s in seed_runs]
        max_r_vals = [s["max_recall10"] for s in seed_runs]
        out[ds_name] = {
            "seeds": seed_runs,
            "qps95_mean": float(np.mean(q95_vals)) if q95_vals else None,
            "qps95_std": float(np.std(q95_vals, ddof=1)) if len(q95_vals) > 1 else 0.0,
            "max_r10_mean": float(np.mean(max_r_vals)),
            "max_r10_std": float(np.std(max_r_vals, ddof=1)),
            "cv_mean": float(np.mean(cv_vals)),
            "cv_std": float(np.std(cv_vals, ddof=1)),
            "paired_wilcoxon_vs_HNSW_Pre": {
                "p_value": float(w_hnsw.pvalue),
                "mean_speedup": float(np.mean(lat_hnsw) / np.mean(lat_mr_ref)),
                "ci95": [float(np.percentile(boot_hnsw, 2.5)), float(np.percentile(boot_hnsw, 97.5))],
            },
            "paired_wilcoxon_vs_IVF_Pre32": {
                "p_value": float(w_ivf.pvalue),
                "mean_speedup": float(np.mean(lat_ivf) / np.mean(lat_mr_ref)),
                "ci95": [float(np.percentile(boot_ivf, 2.5)), float(np.percentile(boot_ivf, 97.5))],
            },
        }
        print(f"  {ds_name}: QPS@95={out[ds_name]['qps95_mean']:.1f}+/-{out[ds_name]['qps95_std']:.1f}, "
              f"CV={out[ds_name]['cv_mean']:.3f}+/-{out[ds_name]['cv_std']:.3f}, "
              f"Wilcoxon vs HNSW-Pre p={w_hnsw.pvalue:.2e} (speedup={out[ds_name]['paired_wilcoxon_vs_HNSW_Pre']['mean_speedup']:.2f}x, "
              f"CI95={out[ds_name]['paired_wilcoxon_vs_HNSW_Pre']['ci95'][0]:.2f}-{out[ds_name]['paired_wilcoxon_vs_HNSW_Pre']['ci95'][1]:.2f}x)")
        del runner
        gc.collect()
    return out


@njit(fastmath=True, cache=True)
def _rerank_bench(
    q_vec: np.ndarray,
    V_ord: np.ndarray,
    cand_ids: np.ndarray,
    n_cands: int,
    k_top: int,
    heap_scores: np.ndarray,
    heap_ids: np.ndarray,
) -> float:
    exact_sz = 0
    for i in range(n_cands):
        pid = cand_ids[i]
        sc = _dot_f32(q_vec, V_ord[pid])
        exact_sz = _heap_push_min(heap_scores, heap_ids, exact_sz, k_top, sc, pid)
    return float(heap_scores[0]) if exact_sz > 0 else 0.0


def run_e8d_stage_profiling(device: str = "cuda") -> dict:
    print("\n================ E8d Microsecond Execution Pipeline & Path Dispatch Mix ================")
    ds = load_ds("Overture-Places-2026-1M")
    n, d = ds["V"].shape
    cal_q, cal_gt = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=150, selectivities=[0.0005, 0.002, 0.01, 0.05, 0.15], mode="mixed", seed=config.DEFAULT_SEED,
    )
    mr = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=64, k2=32, m_stages=16)
    mr.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=10, epochs_rvq=12, device=device)
    mr.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
    mr.warmup()
    mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.95)

    c = mr.compiled
    sc = mr._scratch
    rw = c["rw"]

    # Warmup stage helpers
    _prune_cells(
        c["mbr"], c["l1_mask"], c["l2_mask"], c["l3_mask"], c["counts"], c["proto_vec"],
        cal_q[0]["vec"], -10.0, 10.0, -10.0, 10.0, 2020.0, 2026.0, 0, 0, 0, True, True, 1,
        sc["cand_cells"], sc["cand_scores"],
    )
    _router_mlp_infer(np.zeros(10, dtype=np.float32), rw["w1"], rw["b1"], rw["w2"], rw["b2"], rw["w3"], rw["b3"])
    _build_base_query_luts(cal_q[0]["vec"], c["phi_basis"], c["codebooks"], c["n_subspaces"], c["stages_per_sub"], sc["base_luts"])

    profile = {}
    for sig in [0.0001, 0.001, 0.01, 0.10, 0.50]:
        tq, _ = generate_workload(
            ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
            n_queries=80, selectivities=[sig], mode="joint4", seed=int(sig * 1e6) + 17,
        )
        t_prune, t_route, t_lut, t_rerank, t_total = [], [], [], [], []
        paths = [0, 0, 0]
        pb, rk, ef = 64, 320, 160
        sample_ids = np.arange(0, len(c["V_ord"]), max(1, len(c["V_ord"]) // rk), dtype=np.int32)[:rk]
        _rerank_bench(cal_q[0]["vec"], c["V_ord"], sample_ids, len(sample_ids), 10, sc["heap_scores"], sc["heap_ids"])
        for q in tq:
            tp0 = time.perf_counter_ns()
            n_surv, est_pts = _prune_cells(
                c["mbr"], c["l1_mask"], c["l2_mask"], c["l3_mask"], c["counts"], c["proto_vec"],
                q["vec"], float(q["lon_min"]), float(q["lon_max"]), float(q["lat_min"]), float(q["lat_max"]),
                float(q["t_min"]), float(q["t_max"]), int(q["l1"]), int(q["l2"]), int(q["l3"]),
                bool(q["use_box"]), bool(q["use_time"]), int(q["tax_level"]),
                sc["cand_cells"], sc["cand_scores"],
            )
            tp1 = time.perf_counter_ns()

            if n_surv > 0:
                total_surv_pts = int(c["counts"][sc["cand_cells"][:n_surv]].sum())
                feat = mr._extract_query_feature(q, k_top=10)
                tr0 = time.perf_counter_ns()
                logit, _, _ = _router_mlp_infer(
                    np.asarray(feat, dtype=np.float32), rw["w1"], rw["b1"], rw["w2"], rw["b2"], rw["w3"], rw["b3"]
                )
                tr1 = time.perf_counter_ns()
                if total_surv_pts <= 4000 or est_pts <= 2500:
                    chosen = 0
                elif est_pts <= 60000 or n_surv <= int(min(n_surv, pb) * 1.4) or logit >= 0.0:
                    chosen = 1
                else:
                    chosen = 2
                paths[chosen] += 1
                tl0 = time.perf_counter_ns()
                if chosen != 0:
                    q_rot = c["rot_mat"] @ q["vec"]
                    _build_base_query_luts(q_rot, c["phi_basis"], c["codebooks"], c["n_subspaces"], c["stages_per_sub"], sc["base_luts"])
                tl1 = time.perf_counter_ns()
                tk0 = time.perf_counter_ns()
                if chosen != 0:
                    nc_rr = min(rk, total_surv_pts)
                    _rerank_bench(q["vec"], c["V_ord"], sample_ids, nc_rr, 10, sc["heap_scores"], sc["heap_ids"])
                tk1 = time.perf_counter_ns()
                t_route.append((tr1 - tr0) / 1e3)
                t_lut.append((tl1 - tl0) / 1e3)
                t_rerank.append((tk1 - tk0) / 1e3)
            t_prune.append((tp1 - tp0) / 1e3)

            tt0 = time.perf_counter_ns()
            mr.search_one(q, k=10, probe_budget=pb, rerank_k=rk, beam_ef=ef)
            tt1 = time.perf_counter_ns()
            t_total.append((tt1 - tt0) / 1e3)

        tot_m = float(np.mean(t_total))
        pr_m = float(np.mean(t_prune))
        rt_m = float(np.mean(t_route)) if t_route else 0.0
        lu_m = float(np.mean(t_lut)) if t_lut else 0.0
        rr_m = float(np.mean(t_rerank)) if t_rerank else 0.0
        cand_m = max(0.0, tot_m - pr_m - rt_m - lu_m - rr_m)
        nq_p = max(1, sum(paths))
        profile[str(sig)] = {
            "prune_us": pr_m,
            "router_us": rt_m,
            "lut_build_us": lu_m,
            "cand_search_us": cand_m,
            "rerank_us": rr_m,
            "total_us": tot_m,
            "path_mix_pct": [100.0 * p / nq_p for p in paths],
        }
        pm = profile[str(sig)]["path_mix_pct"]
        print(f"  sigma={sig:6.4f}: total={tot_m:6.1f}us (prune={pr_m:4.1f}, router={rt_m:3.1f}, LUT={lu_m:4.1f}, cand={cand_m:6.1f}, rerank={rr_m:4.1f}) | Path0/1/2={pm[0]:.0f}%/{pm[1]:.0f}%/{pm[2]:.0f}%")
    return profile


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_all = {
        "e8a_tiered_storage": run_e8a_tiered_storage(device=device),
        "e8b_stress_ablations": run_e8b_stress_ablations(device=device),
        "e8c_multiseed_sig": run_e8c_multiseed_and_sig(device=device),
        "e8d_stage_profiling": run_e8d_stage_profiling(device=device),
    }
    out_path = config.RESULTS_ROOT / "e8_reviewer_revision.json"
    out_path.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved all E8 reviewer experiments to {out_path}")
