r"""
E1 (6-Dataset Pareto Benchmark) & E2 (Selectivity Spectrum 1e-4 .. 0.5)
for ManiRoute vs 11 Baselines.

Saves verified outputs to:
  results\dataset_stats.json
  results\e1_main_pareto.json
  results\e2_selectivity.json
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
from maniroute.engine import ManiRouteIndex
from maniroute.workloads import generate_workload, evaluate_recall
from maniroute.baselines import BaselineRunner


ALL_DATASETS = [
    "Overture-Places-2026-1M",
    "ChinaJobs-2026-1M",
    "ChinaPatents-2025-1M",
    "ChinaCMAB-2025-1M",
    "GlobalCities-2026-1M",
    "GeoNames-2026-1M",
    "YFCC-Filtered-1M",
    "SIFT1M-GeoCorr",
]


def load_dataset(name: str, max_n: int | None = None) -> dict:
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


def eval_selectivity_on_loaded(
    ds_name: str, ds: dict, mr: ManiRouteIndex, runner: BaselineRunner
) -> dict:
    sigmas = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.10, 0.30, 0.50]
    print(f"\n================ E2 Selectivity Spectrum (Shared Index): {ds_name} ================")
    sigma_results = {}
    for sig in sigmas:
        tq, tgt = generate_workload(
            ds["V"], ds["C"], ds["T"], ds["H"], ds["QV"], ds["QC"], ds["QT"], ds["QH"],
            n_queries=80, selectivities=[sig], mode="joint4", seed=int(sig * 1e6) + 7,
        )
        if len(tq) < 15:
            continue
        row = {"actual_mean_sigma": float(np.mean([q["true_sigma"] for q in tq]))}
        for (pb, rk, bef) in [(64, 320, 160), (140, 600, 260)]:
            pred, st = mr.search_batch(tq, k=10, probe_budget=pb, rerank_k=rk, beam_ef=bef)
            r10 = evaluate_recall(
                pred, tgt, k=10, vectors=ds["V"], queries=tq,
                coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"],
            )
            if r10 >= 0.93 or pb == 140:
                row["ManiRoute"] = {"recall10": r10, **st}
                break
        for bname, p in [
            ("Exact-SIMD", 0),
            ("FAISS-IVF-PreFilter", 64),
            ("FAISS-IVFPQ-PostFilter", 128),
            ("HNSW-PreFilter", 0),
            ("HNSW-PostFilter", 192),
            ("ACORN-1", 192),
            ("ACORN-gamma", 192),
            ("SeRF-2D", 192),
            ("iRangeGraph-2D", 192),
            ("UNG-Hybrid", 192),
        ]:
            bp, bs = runner.run_baseline(bname, tq, param=p, k=10)
            row[bname] = {
                "recall10": evaluate_recall(
                    bp, tgt, k=10, vectors=ds["V"], queries=tq,
                    coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"],
                ),
                **bs,
            }
        sigma_results[str(sig)] = row
        print(f"  sigma={sig:6.4f} (true={row['actual_mean_sigma']:.4f}) -> "
              f"ManiRoute R={row['ManiRoute']['recall10']:.3f} QPS={row['ManiRoute']['qps']:.0f} | "
              f"ACORN-g R={row['ACORN-gamma']['recall10']:.3f} QPS={row['ACORN-gamma']['qps']:.0f} | "
              f"UNG R={row['UNG-Hybrid']['recall10']:.3f} QPS={row['UNG-Hybrid']['qps']:.0f}")
    return sigma_results


def eval_dataset_e1(
    ds_name: str, n_queries: int = 300, device: str = "cuda", run_e2: bool = False
) -> tuple[dict, dict | None, dict]:
    print(f"\n================ E1 Benchmark: {ds_name} ================")
    ds = load_dataset(ds_name)
    n, d = ds["V"].shape

    # Generate calibration (150) + test (n_queries) mixed spatio-temporal & taxonomy queries
    queries, gt = generate_workload(
        ds["V"], ds["C"], ds["T"], ds["H"],
        ds["QV"], ds["QC"], ds["QT"], ds["QH"],
        n_queries=n_queries + 150,
        selectivities=[0.0005, 0.002, 0.01, 0.05, 0.15],
        mode="mixed",
        seed=config.DEFAULT_SEED,
    )
    cal_q, test_q = queries[:150], queries[150:]
    cal_gt, test_gt = gt[:150], gt[150:]

    # Choose dimension-adaptive PC-RVQ stages (16B for D>=384, 8B for D<=192) & sharp cell granularity
    if n >= 800_000:
        k1, k2 = (64, 32)  # 2048 cells
    elif n >= 400_000:
        k1, k2 = (32, 32)  # 1024 cells
    else:
        k1, k2 = (32, 16)  # 512 cells
    m_st = 16 if d >= 384 else 8
    mr = ManiRouteIndex(
        d_vec=d, n_l1=ds["n_l1"], n_l2=ds["n_l2"], n_l3=ds["n_l3"],
        k1=k1, k2=k2, m_stages=m_st, m_intra=16, m_bridge=12, rank_r=3,
    )
    mr.fit(ds["V"], ds["C"], ds["T"], ds["H"], epochs_part=10, epochs_rvq=12, device=device)
    mr.build(ds["V"], ds["C"], ds["T"], ds["H"], device=device)
    mr.warmup()
    cal_info = mr.train_router_and_calibrate(cal_q, cal_gt, target_recall=0.95)

    # Save trained checkpoint summary to G:
    ckpt_dir = config.CHECKPOINTS_ROOT / ds_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "encoder": mr.encoder.state_dict(),
        "partitioner": mr.partitioner.state_dict(),
        "quantizer": mr.quantizer.state_dict(),
        "router": mr.router.state_dict(),
        "conformal_thresh": mr.conformal_thresh,
    }, ckpt_dir / "maniroute_ckpt.pt")

    methods = {}
    mr_points = []
    for (pb, rk, bef) in [(16, 120, 48), (28, 180, 80), (48, 280, 128), (72, 420, 192), (120, 650, 280), (192, 950, 384)]:
        pred, st = mr.search_batch(test_q, k=10, probe_budget=pb, rerank_k=rk, beam_ef=bef)
        r10 = evaluate_recall(
            pred, test_gt, k=10, vectors=ds["V"], queries=test_q,
            coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"],
        )
        mr_points.append({"param": f"pb={pb},rk={rk},ef={bef}", "recall10": r10, **st})
        print(f"  ManiRoute ({pb},{rk},{bef}): R@10={r10:.4f}, QPS={st['qps']:.1f}, p50={st['p50_ms']:.3f}ms, p99={st['p99_ms']:.3f}ms")

    pred100, st100 = mr.search_batch(test_q, k=100, probe_budget=140, rerank_k=900, beam_ef=320)
    r100_mr = evaluate_recall(
        pred100, test_gt, k=100, vectors=ds["V"], queries=test_q,
        coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"],
    )
    methods["ManiRoute"] = {
        "pareto": mr_points,
        "recall100": r100_mr,
        "recall100_qps": st100["qps"],
        "build_sec": mr.build_stats["build_sec"],
        "train_sec": mr.train_history["train_sec"],
        "ram_mb": mr.build_stats["codes_ram_mb"],
        "total_ram_mb": mr.build_stats["index_ram_mb"],
        "cell_cv": mr.build_stats["cell_cv"],
        "cal_info": cal_info,
    }

    runner = BaselineRunner(ds["V"], ds["C"], ds["T"], ds["H"])
    runner.build_all()

    sweep_grid = {
        "Exact-SIMD": [0],
        "HNSW-PreFilter": [0],
        "FAISS-IVF-PreFilter": [16, 32, 64, 128, 256],
        "FAISS-IVF-PostFilter": [32, 64, 128, 256, 512],
        "FAISS-IVFPQ-PostFilter": [32, 64, 128, 256, 512],
        "HNSW-PostFilter": [32, 64, 128, 256, 512],
        "ACORN-1": [32, 64, 128, 256, 512],
        "ACORN-gamma": [32, 64, 128, 256, 512],
        "SeRF-2D": [32, 64, 128, 256, 512],
        "iRangeGraph-2D": [32, 64, 128, 256, 512],
        "UNG-Hybrid": [32, 64, 128, 256, 512],
    }

    for bname, params in sweep_grid.items():
        pts = []
        for p in params:
            pred, st = runner.run_baseline(bname, test_q, param=p, k=10)
            r10 = evaluate_recall(
                pred, test_gt, k=10, vectors=ds["V"], queries=test_q,
                coords=ds["C"], timestamps=ds["T"], tax_paths=ds["H"],
            )
            pts.append({"param": p, "recall10": r10, **st})
            print(f"  {bname:24s} (p={p:3d}): R@10={r10:.4f}, QPS={st['qps']:.1f}, p99={st['p99_ms']:.3f}ms")
            if r10 >= 0.988:
                break
        meta_key = bname.replace("-PreFilter", "").replace("-PostFilter", "") if "FAISS-IVF-" in bname else bname
        binfo = runner.build_meta.get(meta_key, {"build_sec": 0.0, "ram_mb": 0.0})
        methods[bname] = {
            "pareto": pts,
            "build_sec": binfo["build_sec"],
            "ram_mb": binfo["ram_mb"],
        }

    e2_sub = eval_selectivity_on_loaded(ds_name, ds, mr, runner) if run_e2 else None
    ds_stat = {
        "n": int(n), "d": int(d),
        "n_l1": ds["n_l1"], "n_l2": ds["n_l2"], "n_l3": ds["n_l3"],
        "mi": ds["meta"].get("mi", {}),
        "cell_cv": mr.build_stats["cell_cv"],
    }
    e1_sub = {
        "dataset": ds_name,
        "n": int(n),
        "d": int(d),
        "n_test_queries": len(test_q),
        "mi": ds["meta"].get("mi", {}),
        "methods": methods,
    }
    return e1_sub, e2_sub, ds_stat


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=ALL_DATASETS)
    ap.add_argument("--skip-e2", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    e1_path = config.RESULTS_ROOT / "e1_main_pareto.json"
    ds_path = config.RESULTS_ROOT / "dataset_stats.json"
    e2_path = config.RESULTS_ROOT / "e2_selectivity.json"
    e1_all = json.loads(e1_path.read_text(encoding="utf-8")) if (args.resume and e1_path.exists()) else {}
    ds_stats_all = json.loads(ds_path.read_text(encoding="utf-8")) if (args.resume and ds_path.exists()) else {}
    e2_all = json.loads(e2_path.read_text(encoding="utf-8")) if (args.resume and e2_path.exists()) else {}
    # Keep verified unchanged datasets only if resuming; otherwise re-evaluate requested list
    e2_targets = {"Overture-Places-2026-1M", "ChinaJobs-2026-1M", "SIFT1M-GeoCorr"}
    for name in args.datasets:
        if args.resume and name in e1_all and (not ((not args.skip_e2) and name in e2_targets) or name in e2_all):
            print(f"[resume skip] {name} already in results/")
            continue
        dpath = config.DATASETS_ROOT / name / "vectors.npy"
        if not dpath.exists():
            print(f"[warn] Missing {dpath}, skipping {name}")
            continue
        do_e2 = (not args.skip_e2) and (name in e2_targets)
        e1_sub, e2_sub, ds_stat = eval_dataset_e1(name, device=device, run_e2=do_e2)
        e1_all[name] = e1_sub
        ds_stats_all[name] = ds_stat
        e1_path.write_text(json.dumps(e1_all, indent=2), encoding="utf-8")
        ds_path.write_text(json.dumps(ds_stats_all, indent=2), encoding="utf-8")
        if e2_sub is not None:
            e2_all[name] = e2_sub
            e2_path.write_text(json.dumps(e2_all, indent=2), encoding="utf-8")
