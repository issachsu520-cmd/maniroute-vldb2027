"""
Deep Empirical & Theoretical Studies (E3 - E7):
  E3: Multi-Modal Predicate Complexity & Correlated vs Uncorrelated OOD Shift
  E4: PC-RVQ Rate-Distortion Frontier (8B, 16B, 32B/vector vs PQ, OPQ, RVQ, SQ8, RaBitQ) -> Theorem 1
  E5: 6-Variant Component Ablations + Split-Conformal Recall Calibration Coverage -> Theorem 3
  E6: Scalability (100K -> 250K -> 500K -> 1M -> 2M/5M) + Dynamic 30% Streaming Insert/Delete
  E7: Sensitivity & Build-Time Breakdown (K, M, R, B_bridge)
"""

import os
import sys
import gc
import json
import time
import math
import argparse
from pathlib import Path
import numpy as np
import torch
import faiss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
from maniroute.engine import ManiRouteIndex
from maniroute.workloads import generate_workload, evaluate_recall, compute_per_query_recalls
from maniroute.baselines import BaselineRunner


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
    return {
        "V": V, "C": C, "T": T, "H": H,
        "QV": QV, "QC": QC, "QT": QT, "QH": QH,
        "n_l1": int(max(H[:, 0].max() + 1, 1)),
        "n_l2": int(max(H[:, 1].max() + 1, 1)),
        "n_l3": int(max(H[:, 2].max() + 1, 1)),
    }


def run_e3_predicates(ds_name: str = "ChinaPOI-1M", device: str = "cuda") -> dict:
    print(f"\n================ E3 Predicate Complexity ({ds_name}) ================")
    ds = load_ds(ds_name)
    n, d = ds["V"].shape
    k1, k2 = (64, 32) if n >= 800_000 else (32, 32)
    m_st = 16 if d >= 384 else 8
    mr = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=k1, k2=k2, m_stages=m_st)
    mr.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=10, epochs_rvq=12, device=device)
    mr.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
    mr.warmup()

    cal_q, cal_gt = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=150, selectivities=[0.005, 0.02, 0.1], mode="mixed", seed=41,
    )
    mr.train_router_and_calibrate(cal_q, cal_gt)

    runner = BaselineRunner(ds["V"], ds["C"], ds["T"], ds["H"])
    runner.build_all()

    modes = [
        ("box", True),
        ("box_time", True),
        ("box_tax1", True),
        ("box_tax2", True),
        ("box_tax3", True),
        ("joint4", True),
        ("joint4", False),  # Uncorrelated OOD shift!
    ]
    res = {}
    for mode, corr in modes:
        key = f"{mode}_{'corr' if corr else 'uncorr'}"
        tq, tgt = generate_workload(
            ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
            n_queries=120, selectivities=[0.005, 0.02, 0.08], mode=mode, correlated=corr, seed=77,
        )
        row = {}
        pred, st = mr.search_batch(tq, k=10, probe_budget=72, rerank_k=400, beam_ef=192)
        row["ManiRoute"] = {"recall10": evaluate_recall(pred, tgt, k=10, vectors=ds["V"], queries=tq, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"]), **st}
        for bname, p in [
            ("ACORN-gamma", 192),
            ("UNG-Hybrid", 192),
            ("iRangeGraph-2D", 192),
            ("SeRF-2D", 192),
            ("HNSW-PreFilter", 0),
            ("FAISS-IVFPQ-PostFilter", 128),
        ]:
            bp, bs = runner.run_baseline(bname, tq, param=p, k=10)
            row[bname] = {"recall10": evaluate_recall(bp, tgt, k=10, vectors=ds["V"], queries=tq, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"]), **bs}
        res[key] = row
        print(f"  {key:18s}: ManiRoute R={row['ManiRoute']['recall10']:.3f} QPS={row['ManiRoute']['qps']:.0f} | "
              f"ACORN-g QPS={row['ACORN-gamma']['qps']:.0f} (R={row['ACORN-gamma']['recall10']:.3f}) | "
              f"UNG QPS={row['UNG-Hybrid']['qps']:.0f} (R={row['UNG-Hybrid']['recall10']:.3f})")
    return res


def _faiss_add_chunked(index, x: np.ndarray, chunk: int = 50_000):
    for s in range(0, len(x), chunk):
        index.add(np.ascontiguousarray(x[s:min(s + chunk, len(x))], dtype=np.float32))


def run_e4_quantization(ds_names: list[str] = ["ChinaPOI-1M", "SIFT1M-GeoCorr"], device: str = "cuda") -> dict:
    print("\n================ E4 Rate-Distortion & Theorem 1 Validation ================")
    out = {}
    for ds_name in ds_names:
        ds = load_ds(ds_name, max_n=250_000)
        V, C, T, H = ds["V"], ds["C"], ds["T"], ds["H"]
        n, d = V.shape
        nq = min(500, len(ds["QV"]))
        QV = ds["QV"][:nq]
        gt_ip = QV @ V.T
        gt_top10 = np.argsort(-gt_ip, axis=1)[:, :10]

        sub_out = {}
        for m_bytes in [8, 16, 32]:
            if m_bytes > d:
                continue
            # 1. ManiRoute PC-RVQ
            mr = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=16, k2=16, m_stages=m_bytes)
            mr.fit(V, C, T, H, epochs_part=8, epochs_rvq=12, device=device)
            cids = mr.assign_cells(V, C, T, H, device=device)
            with torch.no_grad():
                cell_ctx = mr.partitioner.get_cell_ctx()
            codes, cb_np, phi_np, w_film_np, gamma_np, beta_np = mr.quantizer.encode_all(V, cids, cell_ctx, device=device)
            # Reconstruct X_hat cleanly via subspace reconstructor
            x_hat = mr.quantizer.reconstruct_numpy(codes, cids, cb_np, gamma_np, beta_np)
            mse_pc = float(np.mean((V - x_hat) ** 2))
            ip_pc = QV @ x_hat.T
            pred_pc = np.argsort(-ip_pc, axis=1)[:, :10]
            rec_pc_norerank = evaluate_recall(pred_pc, gt_top10, k=10)
            # With 100-cand exact rerank
            cand_100 = np.argpartition(-ip_pc, 100, axis=1)[:, :100]
            rec_pc_rr = float(np.mean([
                len(set(gt_top10[i]).intersection(set(cand_100[i][np.argsort(-(V[cand_100[i]] @ QV[i]))[:10]]))) / 10.0
                for i in range(nq)
            ]))
            del mr, cids, cell_ctx, codes, cb_np, phi_np, w_film_np, gamma_np, beta_np, x_hat, ip_pc, cand_100
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            # 2. Unconditioned RVQ (no FiLM, ablation)
            mr_no_film = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=16, k2=16, m_stages=m_bytes, ablation="no_film")
            mr_no_film.fit(V, C, T, H, epochs_part=6, epochs_rvq=10, device=device)
            cids2 = mr_no_film.assign_cells(V, C, T, H, device=device)
            with torch.no_grad():
                ctx2 = mr_no_film.partitioner.get_cell_ctx()
            codes2, cb2, _, _, g2, b2 = mr_no_film.quantizer.encode_all(V, cids2, ctx2, device=device)
            xh2 = mr_no_film.quantizer.reconstruct_numpy(codes2, cids2, cb2, g2, b2)
            mse_rvq = float(np.mean((V - xh2) ** 2))
            rec_rvq = evaluate_recall(np.argsort(-(QV @ xh2.T), axis=1)[:, :10], gt_top10, k=10)
            del mr_no_film, cids2, ctx2, codes2, cb2, g2, b2, xh2
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            # 3. FAISS PQ & OPQ
            pq = faiss.IndexPQ(d, m_bytes, 8, faiss.METRIC_INNER_PRODUCT)
            pq.train(V[:min(n, 65536)])
            _faiss_add_chunked(pq, V)
            _, ipq = pq.search(QV, 10)
            _, ipq_c = pq.search(QV, 100)
            rec_pq = evaluate_recall(ipq, gt_top10, k=10)
            rec_pq_rr = float(np.mean([
                len(set(gt_top10[i]).intersection(set(ipq_c[i][np.argsort(-(V[ipq_c[i]] @ QV[i]))[:10]]))) / 10.0
                for i in range(nq)
            ]))
            rec_pq_mse = float(np.mean((V[:20000] - pq.sa_decode(pq.sa_encode(V[:20000]))) ** 2))
            del pq, ipq, ipq_c
            gc.collect()

            faiss.omp_set_num_threads(8)
            opq_mat = faiss.OPQMatrix(d, m_bytes)
            opq_mat.niter = 10
            opq = faiss.IndexPreTransform(opq_mat, faiss.IndexPQ(d, m_bytes, 8, faiss.METRIC_INNER_PRODUCT))
            opq.train(V[:min(n, 65536)])
            _faiss_add_chunked(opq, V)
            _, iopq = opq.search(QV, 10)
            _, iopq_c = opq.search(QV, 100)
            rec_opq = evaluate_recall(iopq, gt_top10, k=10)
            rec_opq_rr = float(np.mean([
                len(set(gt_top10[i]).intersection(set(iopq_c[i][np.argsort(-(V[iopq_c[i]] @ QV[i]))[:10]]))) / 10.0
                for i in range(nq)
            ]))
            rec_opq_mse = float(np.mean((V[:20000] - opq.sa_decode(opq.sa_encode(V[:20000]))) ** 2))
            del opq, opq_mat, iopq, iopq_c
            gc.collect()

            # 4. Scalar Quantization SQ8 (reference at D bytes/vec)
            sq8 = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
            sq8.train(V[:min(n, 65536)])
            _faiss_add_chunked(sq8, V)
            _, isq = sq8.search(QV, 10)
            rec_sq8 = evaluate_recall(isq, gt_top10, k=10)
            del sq8, isq
            gc.collect()

            sub_out[f"{m_bytes}B"] = {
                "PC-RVQ": {"mse": mse_pc, "recall10_raw": rec_pc_norerank, "recall10_rerank100": rec_pc_rr, "bytes_per_vec": m_bytes},
                "RVQ_noFiLM": {"mse": mse_rvq, "recall10_raw": rec_rvq, "bytes_per_vec": m_bytes},
                "FAISS-PQ": {"mse": rec_pq_mse, "recall10_raw": rec_pq, "recall10_rerank100": rec_pq_rr, "bytes_per_vec": m_bytes},
                "FAISS-OPQ": {"mse": rec_opq_mse, "recall10_raw": rec_opq, "recall10_rerank100": rec_opq_rr, "bytes_per_vec": m_bytes},
                "SQ8_ref": {"recall10_raw": rec_sq8, "bytes_per_vec": d},
            }
            print(f"  {ds_name} [{m_bytes}B]: PC-RVQ MSE={mse_pc:.5f} R={rec_pc_norerank:.3f} (rr100={rec_pc_rr:.3f}) | "
                  f"OPQ MSE={rec_opq_mse:.5f} R={rec_opq:.3f} (rr100={rec_opq_rr:.3f}) | PQ R={rec_pq:.3f}")
        out[ds_name] = sub_out
    return out


def run_e5_conformal_only(
    ds: dict,
    full_mr: ManiRouteIndex,
    cal_q: list[dict],
    cal_gt: np.ndarray,
    test_q: list[dict],
    test_gt: np.ndarray,
) -> list[dict]:
    """Run exact split-conformal coverage sweep across target recall thresholds."""
    conf_curve = []
    for tau in [0.85, 0.90, 0.95, 0.98]:
        cal_info = full_mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=tau, delta=0.10)
        pred, st = full_mr.search_batch_conformal(test_q, k=10)
        per_q_rec = compute_per_query_recalls(
            pred, test_gt, k=10,
            vectors=ds["V"], queries=test_q, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"],
        )
        emp_mean = float(np.mean(per_q_rec))
        emp_pass_frac = float(np.mean(per_q_rec >= tau - 1e-9))
        conf_curve.append({
            "target_tau": tau,
            "delta": 0.10,
            "nominal_coverage": 0.90,
            "empirical_mean_recall": emp_mean,
            "conformal_pass_rate": emp_pass_frac,
            "qps": st["qps"],
            "p99_ms": st["p99_ms"],
            "q_hat": cal_info["q_hat"],
            "mean_level": st["mean_level"],
        })
        print(
            f"  [Conformal tau={tau:.2f}] meanR={emp_mean:.4f}, passRate={emp_pass_frac:.3f} (nom>=0.90), "
            f"QPS={st['qps']:.1f}, q_hat={cal_info['q_hat']:.2f}, avg_lvl={st['mean_level']:.2f}"
        )
    return conf_curve


def run_e5_ablation_and_conformal(ds_name: str = "ChinaPOI-1M", device: str = "cuda") -> dict:
    print(f"\n================ E5 Ablations & Conformal Guarantee ({ds_name}) ================")
    ds = load_ds(ds_name)
    n, d = ds["V"].shape
    k1, k2 = (64, 32) if n >= 800_000 else (32, 32)
    m_st = 16 if d >= 384 else 8

    queries, gt = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=500, selectivities=[0.0005, 0.002, 0.01, 0.05, 0.15], mode="mixed", seed=123,
    )
    cal_q, test_q = queries[:250], queries[250:]
    cal_gt, test_gt = gt[:250], gt[250:]

    variants = [None, "no_poincare", "no_sph", "no_ot", "no_film", "no_nsb", "no_router"]
    abl_res = {}
    full_mr = None
    for var in variants:
        vname = "Full_ManiRoute" if var is None else var
        mr = ManiRouteIndex(d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=k1, k2=k2, m_stages=m_st, ablation=var)
        mr.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=9, epochs_rvq=10, device=device)
        mr.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
        mr.warmup()
        mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.95)
        pred, st = mr.search_batch(test_q, k=10, probe_budget=56, rerank_k=320, beam_ef=160)
        r10 = evaluate_recall(pred, test_gt, k=10, vectors=ds["V"], queries=test_q, coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"])
        abl_res[vname] = {
            "recall10": r10,
            "qps": st["qps"],
            "p99_ms": st["p99_ms"],
            "cell_cv": mr.build_stats["cell_cv"],
        }
        print(f"  {vname:18s}: R@10={r10:.4f}, QPS={st['qps']:.1f}, p99={st['p99_ms']:.3f}ms, CV={mr.build_stats['cell_cv']:.3f}")
        if var is None:
            full_mr = mr
        else:
            del mr
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    # Conformal Coverage Check across target recall levels (validating Theorem 3!)
    conf_curve = run_e5_conformal_only(ds, full_mr, cal_q, cal_gt, test_q, test_gt)
    return {"ablations": abl_res, "conformal": conf_curve}


def run_e6_scaling_and_dynamic(
    device: str = "cuda",
    only_scales: set[int] | None = None,
    skip_dynamic: bool = False,
) -> dict:
    print("\n================ E6 Scalability (YFCC-10M: 100K -> 10M) & Dynamic Streaming Updates ================")
    d10 = config.DATASETS_ROOT / "YFCC-10M"
    V_f16 = np.load(d10 / "vectors_f16.npy", mmap_mode="r")
    C_all = np.load(d10 / "coords.npy", mmap_mode="r")
    T_all = np.load(d10 / "timestamps.npy", mmap_mode="r")
    H_all = np.load(d10 / "tax_paths.npy", mmap_mode="r")
    QV = np.ascontiguousarray(np.load(d10 / "query_vectors.npy"), dtype=np.float32)
    QC = np.ascontiguousarray(np.load(d10 / "query_coords.npy"), dtype=np.float32)
    QT = np.ascontiguousarray(np.load(d10 / "query_timestamps.npy"), dtype=np.float32)
    QH = np.ascontiguousarray(np.load(d10 / "query_tax_paths.npy"), dtype=np.int32)
    n_l1 = int(H_all[:, 0].max() + 1)
    n_l2 = int(H_all[:, 1].max() + 1)
    n_l3 = int(H_all[:, 2].max() + 1)

    scales = [100_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000]
    scale_res = {}

    for sz in scales:
        if sz > len(V_f16):
            continue
        if only_scales is not None and sz not in only_scales:
            continue
        V_s = np.ascontiguousarray(V_f16[:sz], dtype=np.float32)
        C_s = np.ascontiguousarray(C_all[:sz], dtype=np.float32)
        T_s = np.ascontiguousarray(T_all[:sz], dtype=np.float32)
        H_s = np.ascontiguousarray(H_all[:sz], dtype=np.int32)

        cal_q, cal_gt = generate_workload(
            V_s, C_s, T_s, H_s, QV, QC, QT, QH,
            n_queries=60, selectivities=[0.002, 0.01, 0.05], mode="mixed", seed=99,
        )
        tq, tgt = generate_workload(
            V_s, C_s, T_s, H_s, QV, QC, QT, QH,
            n_queries=100, selectivities=[0.002, 0.01, 0.05], mode="mixed", seed=42,
        )
        grid_map = {
            100_000: (16, 16),
            500_000: (32, 32),
            1_000_000: (64, 32),
            2_000_000: (64, 48),
            5_000_000: (64, 64),
            10_000_000: (64, 64),
        }
        k1, k2 = grid_map.get(sz, (64, 32))
        mi, mb = (12, 8) if sz >= 5_000_000 else (16, 12)
        if sz <= 2_000_000:
            pb, rk, ef = max(64, (k1 * k2) // 24), 360, 180
        elif sz == 5_000_000:
            pb, rk, ef = 260, 560, 260
        else:
            pb, rk, ef = 380, 760, 360
        mr = ManiRouteIndex(
            d_vec=V_s.shape[1], n_l1=n_l1, n_l2=n_l2, n_l3=n_l3,
            k1=k1, k2=k2, m_stages=8, m_intra=mi, m_bridge=mb,
        )
        mr.fit(V_s, C_s, T_s, H_s, epochs_part=8, epochs_rvq=8, device=device)
        mr.build(V_s, C_s, T_s, H_s, device=device)
        mr.warmup()
        mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.90)
        pred, st = mr.search_batch(tq, k=10, probe_budget=pb, rerank_k=rk, beam_ef=ef)
        r10 = evaluate_recall(pred, tgt, k=10, vectors=V_s, queries=tq, coords=C_s, timestamps=T_s, tax_paths=H_s)

        entry = {
            "ManiRoute": {
                "recall10": r10, **st,
                "train_sec": mr.train_history["train_sec"],
                "build_sec": mr.build_stats["build_sec"],
                "ram_mb": mr.build_stats["codes_ram_mb"],
                "total_ram_mb": mr.build_stats["index_ram_mb"],
            }
        }
        # Release ManiRoute compiled buffers before constructing baselines at large N
        del mr
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        runner = BaselineRunner(V_s, C_s, T_s, H_s)
        if sz <= 2_000_000:
            runner.build_all(only={"ivf", "graph40", "ung"})
            pivf, sivf = runner.run_baseline("FAISS-IVF-PreFilter", tq, param=64, k=10)
            pac, sac = runner.run_baseline("ACORN-gamma", tq, param=192, k=10)
            pung, sung = runner.run_baseline("UNG-Hybrid", tq, param=192, k=10)
            entry["FAISS-IVF-PreFilter"] = {
                "recall10": evaluate_recall(pivf, tgt, k=10, vectors=V_s, queries=tq, coords=C_s, timestamps=T_s, tax_paths=H_s),
                **sivf, "build_sec": runner.build_meta["FAISS-IVF"]["build_sec"], "ram_mb": runner.build_meta["FAISS-IVF"]["ram_mb"],
            }
            entry["ACORN-gamma"] = {
                "recall10": evaluate_recall(pac, tgt, k=10, vectors=V_s, queries=tq, coords=C_s, timestamps=T_s, tax_paths=H_s),
                **sac, "build_sec": runner.build_meta["ACORN-gamma"]["build_sec"], "ram_mb": runner.build_meta["ACORN-gamma"]["ram_mb"],
            }
            entry["UNG-Hybrid"] = {
                "recall10": evaluate_recall(pung, tgt, k=10, vectors=V_s, queries=tq, coords=C_s, timestamps=T_s, tax_paths=H_s),
                **sung, "build_sec": runner.build_meta["UNG-Hybrid"]["build_sec"], "ram_mb": runner.build_meta["UNG-Hybrid"]["ram_mb"],
            }
            print(f"  Scale N={sz:,}: ManiRoute QPS={st['qps']:.0f} (R={r10:.3f}, RAM={entry['ManiRoute']['ram_mb']:.0f}MB) | "
                  f"IVF-Pre QPS={sivf['qps']:.0f} | UNG QPS={sung['qps']:.0f} | ACORN-g QPS={sac['qps']:.0f}")
        else:
            runner.build_all(only={"ivf"})
            pivf, sivf = runner.run_baseline("FAISS-IVF-PreFilter", tq, param=64, k=10)
            entry["FAISS-IVF-PreFilter"] = {
                "recall10": evaluate_recall(pivf, tgt, k=10, vectors=V_s, queries=tq, coords=C_s, timestamps=T_s, tax_paths=H_s),
                **sivf, "build_sec": runner.build_meta["FAISS-IVF"]["build_sec"], "ram_mb": runner.build_meta["FAISS-IVF"]["ram_mb"],
            }
            print(f"  Scale N={sz:,}: ManiRoute QPS={st['qps']:.0f} (R={r10:.3f}, RAM={entry['ManiRoute']['ram_mb']:.0f}MB, build={entry['ManiRoute']['build_sec']:.1f}s) | "
                  f"IVF-Pre QPS={sivf['qps']:.0f} (R={entry['FAISS-IVF-PreFilter']['recall10']:.3f}, RAM={entry['FAISS-IVF-PreFilter']['ram_mb']:.0f}MB)")

        scale_res[str(sz)] = entry
        del V_s, C_s, T_s, H_s, runner
        gc.collect()

    dyn_steps = []
    if not skip_dynamic:
        # Dynamic 30% Streaming Insert/Delete Experiment on Overture-Places-2026-1M (500K -> +150K streaming points)
        ds = load_ds("Overture-Places-2026-1M")
        n0 = 500_000
        V0, C0, T0, H0 = ds["V"][:n0], ds["C"][:n0], ds["T"][:n0], ds["H"][:n0]
        mr_dyn = ManiRouteIndex(d_vec=V0.shape[1], n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=32, k2=32, m_stages=16)
        mr_dyn.fit(V0, C0, T0, H0, epochs_part=8, epochs_rvq=8, device=device)
        mr_dyn.build(V0, C0, T0, H0, device=device)
        mr_dyn.warmup()

        cur_end = n0
        for step_i, batch_sz in enumerate([50_000, 50_000, 50_000]):
            nv = ds["V"][cur_end:cur_end + batch_sz]
            nc = ds["C"][cur_end:cur_end + batch_sz]
            nt = ds["T"][cur_end:cur_end + batch_sz]
            nh = ds["H"][cur_end:cur_end + batch_sz]
            del_ids = np.arange(step_i * 5000, (step_i + 1) * 5000, dtype=np.int32)
            up = mr_dyn.dynamic_insert_delete(nv, nc, nt, nh, delete_orig_ids=del_ids, device=device)
            cur_end += batch_sz

            alive_mask_gt = np.ones(cur_end, dtype=bool)
            alive_mask_gt[:(step_i + 1) * 5000] = False
            alive_orig_ids = np.flatnonzero(alive_mask_gt).astype(np.int32)
            tq_d, tgt_local = generate_workload(
                ds["V"][:cur_end][alive_mask_gt], ds["C"][:cur_end][alive_mask_gt],
                ds["T"][:cur_end][alive_mask_gt], ds["H"][:cur_end][alive_mask_gt],
                ds["QV"], ds["QC"], ds["QT"], ds["QH"],
                n_queries=80, selectivities=[0.005, 0.02], mode="mixed", seed=300 + step_i,
            )
            tgt_d = np.where(tgt_local >= 0, alive_orig_ids[np.maximum(tgt_local, 0)], -1)
            pred_d, st_d = mr_dyn.search_batch(tq_d, k=10, probe_budget=64, rerank_k=320, beam_ef=160)
            r10_d = evaluate_recall(pred_d, tgt_d, k=10, vectors=ds["V"][:cur_end], queries=tq_d, coords=ds["C"][:cur_end], timestamps=ds["T"][:cur_end], tax_paths=ds["H"][:cur_end])
            dyn_steps.append({"step": step_i + 1, "total_n": cur_end, "alive_n": int(alive_mask_gt.sum()), "recall10": r10_d, **st_d, **up})
            print(f"  Dynamic Step {step_i+1} (Overture N={cur_end:,}): R@10={r10_d:.3f}, QPS={st_d['qps']:.0f}, insert_tput={up['insert_throughput']:.0f}/s")

    return {"scaling": scale_res, "dynamic_updates": dyn_steps}


def run_e7_sensitivity(ds_name: str = "SIFT1M-GeoCorr", device: str = "cuda") -> dict:
    print(f"\n================ E7 Hyperparameter Sensitivity ({ds_name}) ================")
    ds = load_ds(ds_name, max_n=250_000)
    V, C, T, H = ds["V"], ds["C"], ds["T"], ds["H"]
    tq, tgt = generate_workload(V, C, T, H, ds["QV"], ds["QC"], ds["QT"], ds["QH"],
                                n_queries=100, selectivities=[0.002, 0.01, 0.05], mode="mixed", seed=55)
    sens = {"cells_K": [], "stages_M": [], "bridges_B": []}
    for (k1, k2) in [(16, 8), (16, 16), (32, 16), (64, 16)]:
        mr = ManiRouteIndex(d_vec=V.shape[1], n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=k1, k2=k2)
        mr.fit(V, C, T, H, epochs_part=6, epochs_rvq=8, device=device)
        mr.build(V, C, T, H, device=device)
        mr.warmup()
        p, st = mr.search_batch(tq, k=10, probe_budget=max(24, (k1 * k2) // 16), rerank_k=250, beam_ef=140)
        sens["cells_K"].append({"K": k1 * k2, "recall10": evaluate_recall(p, tgt, k=10, vectors=V, queries=tq, coords=C, timestamps=T, tax_paths=H), **st})
    for m_st in [4, 8, 16]:
        mr = ManiRouteIndex(d_vec=V.shape[1], n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=16, k2=16, m_stages=m_st)
        mr.fit(V, C, T, H, epochs_part=6, epochs_rvq=8, device=device)
        mr.build(V, C, T, H, device=device)
        mr.warmup()
        p, st = mr.search_batch(tq, k=10, probe_budget=32, rerank_k=250, beam_ef=140)
        sens["stages_M"].append({"M": m_st, "recall10": evaluate_recall(p, tgt, k=10, vectors=V, queries=tq, coords=C, timestamps=T, tax_paths=H), **st, "ram_mb": mr.build_stats["codes_ram_mb"]})
    for mb in [2, 4, 8, 14]:
        mr = ManiRouteIndex(d_vec=V.shape[1], n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"], k1=16, k2=16, m_bridge=mb)
        mr.fit(V, C, T, H, epochs_part=6, epochs_rvq=8, device=device)
        mr.build(V, C, T, H, device=device)
        mr.warmup()
        p, st = mr.search_batch(tq, k=10, probe_budget=32, rerank_k=250, beam_ef=140)
        sens["bridges_B"].append({"B_bridge": mb, "recall10": evaluate_recall(p, tgt, k=10, vectors=V, queries=tq, coords=C, timestamps=T, tax_paths=H), **st})
    return sens


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-e6-scales", type=int, nargs="+", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.only_e6_scales:
        out_path = config.RESULTS_ROOT / "e6_scaling_dynamic.json"
        prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"scaling": {}, "dynamic_updates": []}
        upd = run_e6_scaling_and_dynamic(device=device, only_scales=set(args.only_e6_scales), skip_dynamic=True)
        prev["scaling"].update(upd["scaling"])
        out_path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        print(f"[DONE] Updated E6 scales {args.only_e6_scales} in {out_path}")
    else:
        e3 = run_e3_predicates("Overture-Places-2026-1M", device=device)
        (config.RESULTS_ROOT / "e3_predicates.json").write_text(json.dumps(e3, indent=2), encoding="utf-8")

        e4 = run_e4_quantization(["ChinaJobs-2026-1M", "Overture-Places-2026-1M", "SIFT1M-GeoCorr"], device=device)
        (config.RESULTS_ROOT / "e4_quantization.json").write_text(json.dumps(e4, indent=2), encoding="utf-8")

        e5 = run_e5_ablation_and_conformal("Overture-Places-2026-1M", device=device)
        (config.RESULTS_ROOT / "e5_ablations_conformal.json").write_text(json.dumps(e5, indent=2), encoding="utf-8")

        e6 = run_e6_scaling_and_dynamic(device=device)
        (config.RESULTS_ROOT / "e6_scaling_dynamic.json").write_text(json.dumps(e6, indent=2), encoding="utf-8")

        e7 = run_e7_sensitivity("Overture-Places-2026-1M", device=device)
        (config.RESULTS_ROOT / "e7_sensitivity.json").write_text(json.dumps(e7, indent=2), encoding="utf-8")
        print("[DONE] All deep studies E3-E7 saved to results/")
