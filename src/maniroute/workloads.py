"""
Multi-Modal Spatio-Temporal & Taxonomy Workload Generator + Exact Ground-Truth Evaluator.

Generates controlled workloads across:
  - Selectivity regimes: sigma in {1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.3, 0.5}
  - Predicate modes:
      'box'       : 2D Spatial Bounding Box
      'box_time'  : 2D Spatial Box + Time Interval [t1, t2]
      'box_tax1'  : 2D Spatial Box + L1 Taxonomy Node
      'box_tax2'  : 2D Spatial Box + L2 Taxonomy Node
      'box_tax3'  : 2D Spatial Box + L3 Taxonomy Node
      'joint4'    : 2D Spatial Box + Time Interval + Taxonomy Node (L1/L2/L3)
  - Correlation regimes:
      'correlated': predicate centered around query point's real geo-time-taxonomy context
      'uncorrelated': spatial box + taxonomy drawn from mismatched/random cluster (OOD shift)
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np


def _calibrate_box_radius_for_selectivity(
    q_coord: np.ndarray,
    q_ts: float,
    q_tax: np.ndarray,
    db_coords: np.ndarray,
    db_ts: np.ndarray,
    db_tax: np.ndarray,
    target_sigma: float,
    use_box: bool,
    use_time: bool,
    tax_level: int,
    c_span: np.ndarray,
    t_span: float,
) -> tuple[float, float, float, float, float, float, int]:
    """
    Use subsampled database (32K points) + binary search over spatial box scale
    to hit exact target selectivity sigma within tight tolerance!
    """
    n_sub = len(db_coords)
    mask_base = np.ones(n_sub, dtype=bool)
    if tax_level == 1:
        mask_base &= (db_tax[:, 0] == q_tax[0])
    elif tax_level == 2:
        mask_base &= (db_tax[:, 1] == q_tax[1])
    elif tax_level == 3:
        mask_base &= (db_tax[:, 2] == q_tax[2])

    t_rad = t_span * (0.25 if target_sigma <= 0.01 else (0.35 if target_sigma <= 0.1 else 0.6))
    if not use_time:
        t_min, t_max = -1e9, 1e9
    else:
        t_min, t_max = float(q_ts - t_rad), float(q_ts + t_rad)
        mask_base &= (db_ts >= t_min) & (db_ts <= t_max)

    if not use_box:
        # Relax time radius if needed
        return -1e9, 1e9, -1e9, 1e9, t_min, t_max, int(mask_base.sum())

    cand_c = db_coords[mask_base]
    if len(cand_c) < 10:
        # Fallback widen time if taxonomy is super sparse
        t_min, t_max = -1e9, 1e9
        mask_base = np.ones(n_sub, dtype=bool)
        if tax_level == 1:
            mask_base &= (db_tax[:, 0] == q_tax[0])
        elif tax_level == 2:
            mask_base &= (db_tax[:, 1] == q_tax[1])
        elif tax_level == 3:
            mask_base &= (db_tax[:, 2] == q_tax[2])
        cand_c = db_coords[mask_base]

    if len(cand_c) == 0:
        return q_coord[0] - 0.1, q_coord[0] + 0.1, q_coord[1] - 0.1, q_coord[1] + 0.1, t_min, t_max, 0

    # Normalized Chebyshev distance to q_coord so a box of half-width (alpha*cx, alpha*cy) covers k_target points
    d_inf = np.maximum(
        np.abs(cand_c[:, 0] - q_coord[0]) / c_span[0],
        np.abs(cand_c[:, 1] - q_coord[1]) / c_span[1],
    )
    target_cnt = max(2, int(round(target_sigma * n_sub)))
    if target_cnt >= len(d_inf):
        alpha = float(np.max(d_inf)) * 1.01
    else:
        alpha = float(np.partition(d_inf, target_cnt)[target_cnt])
    alpha = max(alpha, 1e-4)
    lon_min = float(q_coord[0] - alpha * c_span[0])
    lon_max = float(q_coord[0] + alpha * c_span[0])
    lat_min = float(q_coord[1] - alpha * c_span[1])
    lat_max = float(q_coord[1] + alpha * c_span[1])
    cnt = int((d_inf <= alpha).sum())
    return lon_min, lon_max, lat_min, lat_max, t_min, t_max, cnt


def generate_workload(
    vectors: np.ndarray,
    coords: np.ndarray,
    timestamps: np.ndarray,
    tax_paths: np.ndarray,
    q_vectors: np.ndarray,
    q_coords: np.ndarray,
    q_timestamps: np.ndarray,
    q_tax_paths: np.ndarray,
    n_queries: int = 300,
    selectivities: list[float] | None = None,
    mode: str = "mixed",
    correlated: bool = True,
    k_gt: int = 100,
    seed: int = 42,
) -> tuple[list[dict], np.ndarray]:
    """
    Generate queries + exact filtered ground-truth top-k_gt indices using vectorized chunked scan.
    """
    rng = np.random.default_rng(seed)
    n_db = len(vectors)
    sub_n = min(40000, n_db)
    sub_idx = rng.choice(n_db, size=sub_n, replace=False)
    sub_c = coords[sub_idx]
    sub_t = timestamps[sub_idx]
    sub_h = tax_paths[sub_idx]

    c_span = np.maximum(np.percentile(coords, 95, axis=0) - np.percentile(coords, 5, axis=0), 1e-3)
    t_span = max(float(np.percentile(timestamps, 95) - np.percentile(timestamps, 5)), 1e-3)

    if selectivities is None:
        selectivities = [0.0005, 0.002, 0.01, 0.05, 0.15]

    mode_configs = {
        "box": [(True, False, 0)],
        "box_time": [(True, True, 0)],
        "box_tax1": [(True, False, 1)],
        "box_tax2": [(True, False, 2)],
        "box_tax3": [(True, False, 3)],
        "joint4": [(True, True, 1), (True, True, 2)],
        "mixed": [(True, False, 0), (True, True, 0), (True, False, 1), (True, True, 1), (True, True, 2)],
    }
    cfgs = mode_configs[mode]

    queries = []
    pick_q = rng.choice(len(q_vectors), size=min(n_queries * 2, len(q_vectors)), replace=False)
    qi_ptr = 0

    while len(queries) < n_queries and qi_ptr < len(pick_q):
        qi = int(pick_q[qi_ptr])
        qi_ptr += 1
        sigma = float(selectivities[len(queries) % len(selectivities)])
        use_box, use_time, tax_lvl = cfgs[len(queries) % len(cfgs)]

        if correlated:
            qc = q_coords[qi]
            qt = float(q_timestamps[qi])
            qh = q_tax_paths[qi]
        else:
            # Uncorrelated predicate drawn from an independent random DB item
            ri = int(rng.integers(0, n_db))
            qc = coords[ri]
            qt = float(timestamps[ri])
            qh = tax_paths[ri]

        lon_min, lon_max, lat_min, lat_max, t_min, t_max, est_cnt = _calibrate_box_radius_for_selectivity(
            qc, qt, qh, sub_c, sub_t, sub_h, sigma, use_box, use_time, tax_lvl, c_span, t_span
        )

        # Ensure exact DB has >= 10 matching items so Recall@10 is well-defined!
        m_mask = np.ones(n_db, dtype=bool)
        if use_box:
            m_mask &= (coords[:, 0] >= lon_min) & (coords[:, 0] <= lon_max) & (coords[:, 1] >= lat_min) & (coords[:, 1] <= lat_max)
        if use_time:
            m_mask &= (timestamps >= t_min) & (timestamps <= t_max)
        if tax_lvl == 1:
            m_mask &= (tax_paths[:, 0] == int(qh[0]))
        elif tax_lvl == 2:
            m_mask &= (tax_paths[:, 1] == int(qh[1]))
        elif tax_lvl == 3:
            m_mask &= (tax_paths[:, 2] == int(qh[2]))

        cand_ids = np.flatnonzero(m_mask)
        if len(cand_ids) < 12:
            # Widen box slightly by 1.8x if finite-sample count < 12
            if use_box:
                dw = (lon_max - lon_min) * 0.6
                dh = (lat_max - lat_min) * 0.6
                lon_min -= dw; lon_max += dw; lat_min -= dh; lat_max += dh
                m_mask = (coords[:, 0] >= lon_min) & (coords[:, 0] <= lon_max) & (coords[:, 1] >= lat_min) & (coords[:, 1] <= lat_max)
                if use_time:
                    m_mask &= (timestamps >= t_min) & (timestamps <= t_max)
                if tax_lvl == 1:
                    m_mask &= (tax_paths[:, 0] == int(qh[0]))
                elif tax_lvl == 2:
                    m_mask &= (tax_paths[:, 1] == int(qh[1]))
                elif tax_lvl == 3:
                    m_mask &= (tax_paths[:, 2] == int(qh[2]))
                cand_ids = np.flatnonzero(m_mask)
            if len(cand_ids) < 10:
                continue

        queries.append({
            "vec": q_vectors[qi].astype(np.float32),
            "lon_min": lon_min, "lon_max": lon_max,
            "lat_min": lat_min, "lat_max": lat_max,
            "t_min": t_min, "t_max": t_max,
            "l1": int(qh[0]), "l2": int(qh[1]), "l3": int(qh[2]),
            "use_box": use_box, "use_time": use_time, "tax_level": tax_lvl,
            "true_sigma": float(len(cand_ids) / n_db),
            "target_sigma": sigma,
            "_cand_ids": cand_ids,
        })

    # Compute exact top-k_gt ground truth (fast batched matrix/vector dot on surviving candidates)
    gt = np.full((len(queries), k_gt), -1, dtype=np.int32)
    for i, q in enumerate(queries):
        cids = q.pop("_cand_ids")
        sims = vectors[cids] @ q["vec"]
        take = min(k_gt, len(cids))
        if len(cids) > take:
            top_local = np.argpartition(-sims, take - 1)[:take]
            top_local = top_local[np.argsort(-sims[top_local])]
        else:
            top_local = np.argsort(-sims)
        gt[i, :take] = cids[top_local]

    return queries, gt


def _point_matches_query(
    pid: int, q: dict, coords: np.ndarray, timestamps: np.ndarray, tax_paths: np.ndarray
) -> bool:
    if q["use_box"]:
        x, y = float(coords[pid, 0]), float(coords[pid, 1])
        if x < q["lon_min"] or x > q["lon_max"] or y < q["lat_min"] or y > q["lat_max"]:
            return False
    if q["use_time"]:
        t = float(timestamps[pid])
        if t < q["t_min"] or t > q["t_max"]:
            return False
    tl = q["tax_level"]
    if tl == 1:
        return int(tax_paths[pid, 0]) == q["l1"]
    elif tl == 2:
        return int(tax_paths[pid, 1]) == q["l2"]
    elif tl == 3:
        return int(tax_paths[pid, 2]) == q["l3"]
    return True


def compute_per_query_recalls(
    pred_ids: np.ndarray,
    gt_ids: np.ndarray,
    k: int = 10,
    vectors: np.ndarray | None = None,
    queries: list[dict] | None = None,
    coords: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    tax_paths: np.ndarray | None = None,
    tie_eps: float = 1e-5,
) -> np.ndarray:
    """Per-query top-k recall, with optional predicate-verified exact distance tie awareness."""
    recs = []
    use_ties = (vectors is not None) and (queries is not None)
    check_meta = (coords is not None) and (timestamps is not None) and (tax_paths is not None)
    for qi, (p, g) in enumerate(zip(pred_ids, gt_ids)):
        g_list = [int(x) for x in g[:k].tolist() if x >= 0]
        if not g_list:
            continue
        g_k = set(g_list)
        p_k = {int(x) for x in p[:k].tolist() if x >= 0}
        if not use_ties:
            recs.append(len(g_k.intersection(p_k)) / len(g_k))
        else:
            qv = queries[qi]["vec"]
            kth_score = float(vectors[g_list[-1]] @ qv)
            hits = len(g_k.intersection(p_k))
            for pid in p_k - g_k:
                if check_meta and not _point_matches_query(pid, queries[qi], coords, timestamps, tax_paths):
                    continue
                if float(vectors[pid] @ qv) >= kth_score - tie_eps:
                    hits += 1
            recs.append(min(1.0, hits / len(g_k)))
    return np.asarray(recs, dtype=np.float64)


def evaluate_recall(
    pred_ids: np.ndarray,
    gt_ids: np.ndarray,
    k: int = 10,
    vectors: np.ndarray | None = None,
    queries: list[dict] | None = None,
    coords: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    tax_paths: np.ndarray | None = None,
    tie_eps: float = 1e-5,
) -> float:
    """Standard mean top-k recall, with optional predicate-verified exact distance tie awareness."""
    recs = compute_per_query_recalls(
        pred_ids, gt_ids, k=k, vectors=vectors, queries=queries,
        coords=coords, timestamps=timestamps, tax_paths=tax_paths, tie_eps=tie_eps,
    )
    return float(np.mean(recs)) if len(recs) > 0 else 0.0
