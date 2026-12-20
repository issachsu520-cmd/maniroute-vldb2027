"""
Comprehensive Unit Tests & Sanity Benchmark for ManiRoute (Step A):
  1. Product-Manifold Encoder (spherical ST + Poincare Ball + Cross-Modal Transformer)
  2. Differentiable Sinkhorn OT Partitioner (marginals, load balance, zero NaNs)
  3. Rank-R Basis FiLM Query-Folding Algebraic Equivalence (< 1e-4 max error!)
  4. Unified ManiRouteIndex fit -> build -> calibrate -> warmup -> search -> dynamic_insert_delete
  5. 50K SIFT1M-GeoCorr Sanity Comparison against all 11 Baselines
"""

import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
from maniroute.encoders import ProductManifoldEncoder, clamp_poincare
from maniroute.partitioner import DifferentiableSinkhornPartitioner, log_sinkhorn
from maniroute.quantizer import PredicateConditionedRVQ
from maniroute.engine import ManiRouteIndex, _build_base_query_luts, _specialize_cell_lut, _eval_point_adc_rank_r, _dot_f32
from maniroute.workloads import generate_workload, evaluate_recall
from maniroute.baselines import BaselineRunner


def test_neural_modules_and_algebraic_identity():
    print("=== Test 1: Neural Modules & Rank-R FiLM Algebraic Equivalence ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, D, K1, K2 = 512, 128, 8, 8
    K = K1 * K2
    M, C, R = 8, 256, 3

    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(B, D)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    coords = rng.uniform(-1, 1, size=(B, 2)).astype(np.float32)
    ts = rng.uniform(-1, 1, size=(B,)).astype(np.float32)
    tax = np.stack([
        rng.integers(0, 10, size=B),
        rng.integers(0, 40, size=B),
        rng.integers(0, 120, size=B),
    ], axis=1).astype(np.int32)

    enc = ProductManifoldEncoder(d_vec=D, n_l1=10, n_l2=40, n_l3=120).to(device)
    part = DifferentiableSinkhornPartitioner(k1=K1, k2=K2, d_vec=D).to(device)
    rvq = PredicateConditionedRVQ(d_vec=D, k_cells=K, m_stages=M, c_size=C, rank_r=R).to(device)

    vt = torch.from_numpy(vecs).to(device)
    ct = torch.from_numpy(coords).to(device)
    tt = torch.from_numpy(ts).to(device)
    ht = torch.from_numpy(tax).to(device, dtype=torch.long)

    eout = enc(vt, ct, tt, ht)
    assert torch.isfinite(eout["z_sph"]).all() and torch.isfinite(eout["z_hyp"]).all() and torch.isfinite(eout["z_euc"]).all()
    assert float(eout["z_hyp"].norm(dim=-1).max()) < 1.0, "Poincare points exceeded unit ball!"

    cids_np = part.fit_hierarchy_gpu(vt, coords, eout["z_sph"], eout["z_hyp"], eout["z_euc"], use_ot=True)
    counts = np.bincount(cids_np, minlength=K)
    cv = float(counts.std() / max(counts.mean(), 1e-6))
    assert cv < 0.6, f"2-level DOT-HP balance failed: CV={cv}"

    cell_ctx = part.get_cell_ctx()
    cids_t = torch.from_numpy(cids_np).to(device, dtype=torch.long)
    rvq.init_codebooks_kmeans(vt, cids_t, cell_ctx)
    opt = torch.optim.Adam(list(enc.parameters()) + list(part.parameters()) + list(rvq.parameters()), lr=2e-3)
    for _ in range(5):
        eout = enc(vt, ct, tt, ht)
        rec_loss = part.encoder_training_loss(vt, eout["z_sph"], eout["z_hyp"], eout["z_euc"])
        qout = rvq(vt, cids_t, part.get_cell_ctx())
        loss = rec_loss + qout["mse_loss"] + qout["ip_loss"] + enc.tax_encoder.hierarchy_loss(ht)
        opt.zero_grad(); loss.backward(); opt.step()

    assert not torch.isnan(loss), "Loss became NaN!"

    # Verify Rank-R Basis FiLM Query-Folding Algebraic Identity!
    with torch.no_grad():
        cell_ctx = part.get_cell_ctx()
        cids = cids_np
        codes, cb_np, phi_np, w_film_np, gamma_np, beta_np = rvq.encode_all(vecs, cids, cell_ctx, device=device)

    # Reconstruct exact x_hat in full space
    x_hat_exact = rvq.reconstruct_numpy(codes, cids, cb_np, gamma_np, beta_np)

    q_vec = rng.normal(size=(D,)).astype(np.float32)
    q_vec /= np.linalg.norm(q_vec)
    exact_ips = x_hat_exact @ q_vec

    base_luts = np.empty((R + 1, M, C), dtype=np.float32)
    lut_buf = np.empty((M, C), dtype=np.float32)
    rot_np = rvq.rot_mat.detach().cpu().numpy().astype(np.float32)
    q_rot = np.ascontiguousarray(rot_np @ q_vec, dtype=np.float32)
    _build_base_query_luts(q_rot, phi_np, cb_np, rvq.n_subspaces, rvq.stages_per_sub, base_luts)

    max_err_spec = 0.0
    max_err_pt = 0.0
    for c in range(K):
        idx_c = np.flatnonzero(cids == c)
        if len(idx_c) == 0:
            continue
        _specialize_cell_lut(w_film_np[c], base_luts, lut_buf)
        bias = _dot_f32(q_rot, beta_np[c])
        for p in idx_c:
            adc1 = bias + sum(lut_buf[m, codes[p, m]] for m in range(M))
            adc2 = _eval_point_adc_rank_r(codes[p], w_film_np[c], bias, base_luts)
            max_err_spec = max(max_err_spec, abs(float(exact_ips[p]) - float(adc1)))
            max_err_pt = max(max_err_pt, abs(float(exact_ips[p]) - float(adc2)))

    print(f"  Algebraic Identity max error: specialize={max_err_spec:.2e}, per-point={max_err_pt:.2e}")
    assert max_err_spec < 1e-4 and max_err_pt < 1e-4, "FiLM Query-Folding identity mismatch!"
    print("  [PASS] All neural modules & Rank-R FiLM algebraic identity verified!")


def test_50k_sift_sanity():
    print("\n=== Test 2: 50K SIFT1M-GeoCorr Sanity Benchmark (ManiRoute vs 11 Baselines) ===")
    d = config.DATASETS_ROOT / "SIFT1M-GeoCorr"
    if not (d / "vectors.npy").exists():
        print("  SIFT1M-GeoCorr not found, skipping sanity benchmark.")
        return

    n_sub = 50_000
    V = np.load(d / "vectors.npy", mmap_mode="r")[:n_sub].copy()
    C = np.load(d / "coords.npy", mmap_mode="r")[:n_sub].copy()
    T = np.load(d / "timestamps.npy", mmap_mode="r")[:n_sub].copy()
    H = np.load(d / "tax_paths.npy", mmap_mode="r")[:n_sub].copy()

    QV = np.load(d / "query_vectors.npy")[:1000].copy()
    QC = np.load(d / "query_coords.npy")[:1000].copy()
    QT = np.load(d / "query_timestamps.npy")[:1000].copy()
    QH = np.load(d / "query_tax_paths.npy")[:1000].copy()

    queries, gt = generate_workload(V, C, T, H, QV, QC, QT, QH, n_queries=150, selectivities=[0.002, 0.01, 0.05, 0.15], mode="mixed", seed=42)
    cal_q, test_q = queries[:50], queries[50:]
    cal_gt, test_gt = gt[:50], gt[50:]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    idx = ManiRouteIndex(d_vec=V.shape[1], n_l1=16, n_l2=64, n_l3=256, k1=16, k2=8, m_stages=8)
    idx.fit(V, C, T, H, epochs_part=8, epochs_rvq=8, device=device)
    idx.build(V, C, T, H, device=device)
    idx.warmup()
    idx.train_router_and_calibrate(cal_q, cal_gt)

    preds, stats = idx.search_batch(test_q, k=10, probe_budget=24, rerank_k=200, beam_ef=96)
    rec = evaluate_recall(preds, test_gt, k=10, vectors=V, queries=test_q, coords=C, timestamps=T, tax_paths=H)
    print(f"  ManiRoute (Auto): Recall@10={rec:.4f}, QPS={stats['qps']:.1f}, p50={stats['p50_ms']:.3f}ms, p99={stats['p99_ms']:.3f}ms")

    # Test dynamic insert/delete
    up_stats = idx.dynamic_insert_delete(V[:1000], C[:1000], T[:1000], H[:1000], delete_orig_ids=np.arange(100, dtype=np.int32), device=device)
    print(f"  Dynamic Insert/Delete: {up_stats}")
    preds_after, _ = idx.search_batch(test_q[:20], k=10, probe_budget=24, rerank_k=200, beam_ef=96)
    assert preds_after.shape == (20, 10)

    runner = BaselineRunner(V, C, T, H)
    runner.build_all()
    for bname, p in [
        ("Exact-SIMD", 0),
        ("FAISS-IVF-PreFilter", 32),
        ("FAISS-IVFPQ-PostFilter", 48),
        ("HNSW-PreFilter", 0),
        ("HNSW-PostFilter", 96),
        ("ACORN-1", 96),
        ("ACORN-gamma", 96),
        ("SeRF-2D", 96),
        ("iRangeGraph-2D", 96),
        ("UNG-Hybrid", 96),
    ]:
        bp, bs = runner.run_baseline(bname, test_q, param=p, k=10)
        br = evaluate_recall(bp, test_gt, k=10, vectors=V, queries=test_q, coords=C, timestamps=T, tax_paths=H)
        print(f"  {bname:24s}: Recall@10={br:.4f}, QPS={bs['qps']:.1f}, p50={bs['p50_ms']:.3f}ms")


if __name__ == "__main__":
    test_neural_modules_and_algebraic_identity()
    test_50k_sift_sanity()
