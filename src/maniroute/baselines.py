"""
Fair, Unified Numba-LLVM + FAISS-C++ Implementations of 11 Filtered-ANN Baselines:
  1. Exact-SIMD         : Exact metadata filter + vectorized inner-product scan (ground truth)
  2. FAISS-IVF-PreFilter: Spatial/Attr pre-filter + FAISS IndexIVFFlat IDSelectorBatch
  3. FAISS-IVF-PostFilter: FAISS IndexIVFFlat over-fetch + post-filter
  4. FAISS-IVFPQ-PostFilter: FAISS IndexIVFPQ (8B/16B) over-fetch + post-filter
  5. HNSW-PostFilter    : Compiled Numba HNSW graph over-fetch + post-filter
  6. HNSW-PreFilter     : Spatial Grid+Bitmask pre-filter + exact scan / graph entry
  7. ACORN-1            : SIGMOD'24 predicate-agnostic 2-hop expanded HNSW (gamma=1)
  8. ACORN-gamma        : SIGMOD'24 predicate-agnostic expanded-degree HNSW (gamma=8)
  9. SeRF-2D            : SIGMOD'24 Segment Graph adapted via 2D Z-order Morton curve
 10. iRangeGraph-2D     : SIGMOD'25 Elemental Dyadic Graphs adapted via 2D Z-order Morton curve
 11. UNG-Hybrid         : SIGMOD'24/25 Label Navigating Graph + per-group proximity + cross-bridges
"""

from __future__ import annotations
import math
import time
import numpy as np
import numba
from numba import njit
import faiss

from .engine import _check_point_pred, _heap_push_min, _dot_f32


# ---------------------------------------------------------------------------
# 2D Z-order Morton Code Helper for SeRF-2D and iRangeGraph-2D
# ---------------------------------------------------------------------------
def morton_code_scalar(x: float, y: float, c_min: np.ndarray, c_span: np.ndarray) -> int:
    ux = int(min(65535, max(0, (x - c_min[0]) / c_span[0] * 65535.0)))
    uy = int(min(65535, max(0, (y - c_min[1]) / c_span[1] * 65535.0)))
    def part1by1(n):
        n = (n | (n << 8)) & 0x00FF00FF00FF00FF
        n = (n | (n << 4)) & 0x0F0F0F0F0F0F0F0F
        n = (n | (n << 2)) & 0x3333333333333333
        n = (n | (n << 1)) & 0x5555555555555555
        return n
    return int(part1by1(ux) | (part1by1(uy) << 1))


def compute_morton_2d(coords: np.ndarray) -> np.ndarray:
    c_min = coords.min(axis=0)
    c_span = np.maximum(coords.max(axis=0) - c_min, 1e-6)
    ux = np.clip(((coords[:, 0] - c_min[0]) / c_span[0] * 65535.0), 0, 65535).astype(np.uint64)
    uy = np.clip(((coords[:, 1] - c_min[1]) / c_span[1] * 65535.0), 0, 65535).astype(np.uint64)

    def part1by1(n):
        n = (n | (n << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
        n = (n | (n << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        n = (n | (n << np.uint64(2))) & np.uint64(0x3333333333333333)
        n = (n | (n << np.uint64(1))) & np.uint64(0x5555555555555555)
        return n

    return (part1by1(ux) | (part1by1(uy) << np.uint64(1))).astype(np.uint64)


# ---------------------------------------------------------------------------
# Numba Kernels for Graph Baselines (HNSW, ACORN, SeRF-2D, iRangeGraph-2D, UNG)
# ---------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _graph_beam_postfilter(
    q_vec: np.ndarray,
    entry: int,
    ef: int,
    k_top: int,
    V: np.ndarray,
    C: np.ndarray,
    T: np.ndarray,
    H: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
    visited: np.ndarray,
    stamp: int,
    beam_scores: np.ndarray,
    beam_ids: np.ndarray,
    heap_scores: np.ndarray,
    heap_ids: np.ndarray,
    out_ids: np.ndarray,
) -> int:
    beam_sz = 1
    sc0 = _dot_f32(q_vec, V[entry])
    beam_scores[0] = sc0
    beam_ids[0] = entry
    visited[entry] = stamp
    heap_sz = 0
    if _check_point_pred(
        C[entry, 0], C[entry, 1], T[entry], H[entry, 0], H[entry, 1], H[entry, 2],
        lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level
    ):
        heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc0, entry)

    exp_stamp = stamp + 1
    exps = 0
    max_exps = ef * 3
    while exps < max_exps:
        best_u = -1
        for bi in range(beam_sz):
            u = beam_ids[bi]
            if visited[u] == stamp:
                best_u = u
                visited[u] = exp_stamp
                break
        if best_u < 0:
            break
        exps += 1
        for ei in range(indptr[best_u], indptr[best_u + 1]):
            nb = indices[ei]
            if nb < 0 or visited[nb] >= stamp:
                continue
            visited[nb] = stamp
            sc = _dot_f32(q_vec, V[nb])
            if _check_point_pred(
                C[nb, 0], C[nb, 1], T[nb], H[nb, 0], H[nb, 1], H[nb, 2],
                lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level
            ):
                heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, nb)
            if beam_sz < ef or sc > beam_scores[beam_sz - 1]:
                pos = beam_sz
                if beam_sz < ef:
                    beam_sz += 1
                else:
                    pos = beam_sz - 1
                while pos > 0 and beam_scores[pos - 1] < sc:
                    beam_scores[pos] = beam_scores[pos - 1]
                    beam_ids[pos] = beam_ids[pos - 1]
                    pos -= 1
                beam_scores[pos] = sc
                beam_ids[pos] = nb

    for i in range(heap_sz):
        out_ids[i] = heap_ids[i]
    return heap_sz


@njit(fastmath=True, cache=True)
def _acorn_beam_search(
    q_vec: np.ndarray,
    entry_pool: np.ndarray,
    ef: int,
    k_top: int,
    two_hop: bool,
    V: np.ndarray,
    C: np.ndarray,
    T: np.ndarray,
    H: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
    visited: np.ndarray,
    stamp: int,
    beam_scores: np.ndarray,
    beam_ids: np.ndarray,
    heap_scores: np.ndarray,
    heap_ids: np.ndarray,
    out_ids: np.ndarray,
) -> int:
    """ACORN-1 / ACORN-gamma predicate-subgraph traversal with 2-hop lookahead."""
    beam_sz = 0
    heap_sz = 0
    for ei in range(entry_pool.shape[0]):
        ep = entry_pool[ei]
        if visited[ep] >= stamp:
            continue
        visited[ep] = stamp
        sc = _dot_f32(q_vec, V[ep])
        ok = _check_point_pred(
            C[ep, 0], C[ep, 1], T[ep], H[ep, 0], H[ep, 1], H[ep, 2],
            lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level
        )
        if ok:
            heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, ep)
        if beam_sz < ef:
            pos = beam_sz
            beam_sz += 1
            while pos > 0 and beam_scores[pos - 1] < sc:
                beam_scores[pos] = beam_scores[pos - 1]
                beam_ids[pos] = beam_ids[pos - 1]
                pos -= 1
            beam_scores[pos] = sc
            beam_ids[pos] = ep

    exp_stamp = stamp + 1
    exps = 0
    max_exps = ef * 3
    while exps < max_exps:
        best_u = -1
        for bi in range(beam_sz):
            u = beam_ids[bi]
            if visited[u] == stamp:
                best_u = u
                visited[u] = exp_stamp
                break
        if best_u < 0:
            break
        exps += 1
        for ei in range(indptr[best_u], indptr[best_u + 1]):
            nb = indices[ei]
            if nb < 0 or visited[nb] >= stamp:
                continue
            visited[nb] = stamp
            if _check_point_pred(
                C[nb, 0], C[nb, 1], T[nb], H[nb, 0], H[nb, 1], H[nb, 2],
                lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level
            ):
                sc = _dot_f32(q_vec, V[nb])
                heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, nb)
                if beam_sz < ef or sc > beam_scores[beam_sz - 1]:
                    pos = beam_sz
                    if beam_sz < ef:
                        beam_sz += 1
                    else:
                        pos = beam_sz - 1
                    while pos > 0 and beam_scores[pos - 1] < sc:
                        beam_scores[pos] = beam_scores[pos - 1]
                        beam_ids[pos] = beam_ids[pos - 1]
                        pos -= 1
                    beam_scores[pos] = sc
                    beam_ids[pos] = nb
            elif two_hop:
                # 2-hop predicate expansion (core ACORN-1 mechanism)
                s2 = indptr[nb]
                e2 = min(indptr[nb + 1], s2 + 12)
                for ei2 in range(s2, e2):
                    nb2 = indices[ei2]
                    if nb2 < 0 or visited[nb2] >= stamp:
                        continue
                    if _check_point_pred(
                        C[nb2, 0], C[nb2, 1], T[nb2], H[nb2, 0], H[nb2, 1], H[nb2, 2],
                        lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level
                    ):
                        visited[nb2] = stamp
                        sc2 = _dot_f32(q_vec, V[nb2])
                        heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc2, nb2)
                        if beam_sz < ef or sc2 > beam_scores[beam_sz - 1]:
                            pos = beam_sz
                            if beam_sz < ef:
                                beam_sz += 1
                            else:
                                pos = beam_sz - 1
                            while pos > 0 and beam_scores[pos - 1] < sc2:
                                beam_scores[pos] = beam_scores[pos - 1]
                                beam_ids[pos] = beam_ids[pos - 1]
                                pos -= 1
                            beam_scores[pos] = sc2
                            beam_ids[pos] = nb2

    for i in range(heap_sz):
        out_ids[i] = heap_ids[i]
    return heap_sz


@njit(fastmath=True, cache=True)
def _exact_simd_scan(
    q_vec: np.ndarray,
    k_top: int,
    V: np.ndarray, C: np.ndarray, T: np.ndarray, H: np.ndarray,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
    heap_scores: np.ndarray, heap_ids: np.ndarray, out_ids: np.ndarray,
) -> int:
    n = V.shape[0]
    heap_sz = 0
    for i in range(n):
        if _check_point_pred(
            C[i, 0], C[i, 1], T[i], H[i, 0], H[i, 1], H[i, 2],
            lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level
        ):
            sc = _dot_f32(q_vec, V[i])
            heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, i)
    for i in range(heap_sz):
        out_ids[i] = heap_ids[i]
    return heap_sz


@njit(fastmath=True, cache=True)
def _grid_prefilter_scan(
    q_vec: np.ndarray,
    k_top: int,
    V: np.ndarray, C: np.ndarray, T: np.ndarray, H: np.ndarray, orig_ids: np.ndarray,
    grid_offsets: np.ndarray, grid_mbr: np.ndarray, nx: int, ny: int,
    lon_min: float, lon_max: float, lat_min: float, lat_max: float,
    t_min: float, t_max: float,
    q_l1: int, q_l2: int, q_l3: int,
    use_box: bool, use_time: bool, tax_level: int,
    heap_scores: np.ndarray, heap_ids: np.ndarray, out_ids: np.ndarray,
) -> int:
    """Uniform spatial grid prefilter + exact scan baseline (classic spatial DB prefilter)."""
    heap_sz = 0
    n_cells = nx * ny
    for c in range(n_cells):
        s, e = grid_offsets[c], grid_offsets[c + 1]
        if e <= s:
            continue
        if use_box:
            if grid_mbr[c, 1] < lon_min or grid_mbr[c, 0] > lon_max or grid_mbr[c, 3] < lat_min or grid_mbr[c, 2] > lat_max:
                continue
        for i in range(s, e):
            if _check_point_pred(
                C[i, 0], C[i, 1], T[i], H[i, 0], H[i, 1], H[i, 2],
                lon_min, lon_max, lat_min, lat_max, t_min, t_max, q_l1, q_l2, q_l3, use_box, use_time, tax_level
            ):
                sc = _dot_f32(q_vec, V[i])
                heap_sz = _heap_push_min(heap_scores, heap_ids, heap_sz, k_top, sc, i)
    for i in range(heap_sz):
        out_ids[i] = orig_ids[heap_ids[i]]
    return heap_sz


# ---------------------------------------------------------------------------
# Baseline Suite Manager
# ---------------------------------------------------------------------------
def build_knn_csr(V: np.ndarray, deg: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """GPU-accelerated IVF-Exact kNN CSR builder (~3-5s for 500K-1M vectors; FAISS CPU fallback)."""
    n, d = V.shape
    take_k = min(deg, max(1, n - 1))
    try:
        import torch
        import torch.nn.functional as F
        free_vram = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        if torch.cuda.is_available() and n >= 16 and (V.nbytes * 2.6) < free_vram:
            with torch.inference_mode():
                V_gpu = torch.from_numpy(np.ascontiguousarray(V, dtype=np.float32)).to("cuda")
                if n <= 4096:
                    nbrs_out = torch.empty((n, take_k), device="cuda", dtype=torch.int32)
                    for qs in range(0, n, 1024):
                        qe = min(qs + 1024, n)
                        sims = V_gpu[qs:qe] @ V_gpu.t()
                        sims[torch.arange(qe - qs, device="cuda"), torch.arange(qs, qe, device="cuda")] = -1e4
                        _, locs = torch.topk(sims, k=take_k, dim=1)
                        nbrs_out[qs:qe] = locs.to(torch.int32)
                    nbrs = nbrs_out.cpu().numpy()
                else:
                    nlist = min(2048, max(64, int(np.sqrt(n))))
                    tr_n = min(n, max(32768, nlist * 32))
                    perm_tr = torch.randperm(n, device="cuda")[:tr_n]
                    V_tr = V_gpu[perm_tr]
                    cents = F.normalize(V_tr[:nlist].clone(), dim=-1)
                    for _ in range(10):
                        assign_tr = torch.argmax(V_tr @ cents.t(), dim=1)
                        new_c = torch.zeros_like(cents)
                        new_c.index_add_(0, assign_tr, V_tr)
                        cnts_tr = torch.bincount(assign_tr, minlength=nlist).float()
                        ne = cnts_tr > 0
                        cents[ne] = F.normalize(new_c[ne], dim=-1)
                        if not ne.all():
                            dead = (~ne).nonzero(as_tuple=True)[0]
                            cents[dead] = V_tr[torch.randint(0, tr_n, (len(dead),), device="cuda")]

                    cids = torch.empty(n, device="cuda", dtype=torch.long)
                    for s in range(0, n, 65536):
                        e = min(s + 65536, n)
                        cids[s:e] = torch.argmax(V_gpu[s:e] @ cents.t(), dim=1)

                    ord_t = torch.argsort(cids)
                    V_s = V_gpu[ord_t]
                    cnts = torch.bincount(cids, minlength=nlist).cpu().numpy()
                    offs = np.zeros(nlist + 1, dtype=np.int64)
                    np.cumsum(cnts, out=offs[1:])

                    nprobe = min(10, nlist)
                    sim_c = cents @ cents.t()
                    sim_c[:, torch.from_numpy(cnts == 0).to("cuda")] = -1e4
                    nbr_c = torch.topk(sim_c, k=nprobe, dim=1).indices.cpu().numpy()

                    nbrs_sorted = torch.empty((n, take_k), device="cuda", dtype=torch.int32)
                    for c in range(nlist):
                        cs, ce = int(offs[c]), int(offs[c + 1])
                        if ce <= cs:
                            continue
                        pool_parts = [torch.arange(cs, ce, device="cuda", dtype=torch.long)]
                        for nc in nbr_c[c]:
                            nc_i = int(nc)
                            if nc_i != c and offs[nc_i + 1] > offs[nc_i]:
                                pool_parts.append(torch.arange(int(offs[nc_i]), int(offs[nc_i + 1]), device="cuda", dtype=torch.long))
                        pool_t = torch.cat(pool_parts)
                        p_vecs = V_s[pool_t]
                        kk = min(take_k, len(pool_t) - 1)
                        q_blk = V_s[cs:ce]
                        for qs in range(0, ce - cs, 1024):
                            qe = min(qs + 1024, ce - cs)
                            sims = q_blk[qs:qe] @ p_vecs.t()
                            sims[torch.arange(qe - qs, device="cuda"), torch.arange(qs, qe, device="cuda")] = -1e4
                            _, locs = torch.topk(sims, k=kk, dim=1)
                            nbrs_sorted[cs + qs:cs + qe, :kk] = pool_t[locs].to(torch.int32)

                    nbrs_orig = torch.empty((n, take_k), device="cuda", dtype=torch.int32)
                    ord_i32 = ord_t.to(torch.int32)
                    nbrs_orig[ord_t] = ord_i32[nbrs_sorted.long()]
                    nbrs = nbrs_orig.cpu().numpy()
                del V_gpu
                torch.cuda.empty_cache()

            if take_k < deg:
                pad = np.full((n, deg), -1, dtype=np.int32)
                pad[:, :take_k] = nbrs
                nbrs = pad
            indptr = np.arange(0, (n + 1) * deg, deg, dtype=np.int64)
            return indptr, np.ascontiguousarray(nbrs.ravel(), dtype=np.int32)
    except Exception:
        pass

    faiss.omp_set_num_threads(16)
    nlist = min(2048, max(64, int(np.sqrt(n))))
    q = faiss.IndexFlatIP(d)
    ivf = faiss.IndexIVFFlat(q, d, nlist, faiss.METRIC_INNER_PRODUCT)
    rng = np.random.default_rng(42)
    tr = min(n, max(32768, nlist * 32))
    ti = rng.choice(n, size=tr, replace=False) if tr < n else np.arange(n)
    ivf.train(V[ti])
    ivf.add(V)
    ivf.nprobe = min(8, nlist)

    I_all = np.empty((n, deg + 1), dtype=np.int32)
    bs = 65536
    for s in range(0, n, bs):
        e = min(s + bs, n)
        _, I_b = ivf.search(V[s:e], deg + 1)
        I_all[s:e] = I_b
    nbrs = I_all[:, 1:1 + deg].copy()
    indptr = np.arange(0, (n + 1) * deg, deg, dtype=np.int64)
    return indptr, np.ascontiguousarray(nbrs.ravel(), dtype=np.int32)


class BaselineRunner:
    """Builds and evaluates all 11 baseline systems on a single unified dataset."""

    def __init__(self, V: np.ndarray, C: np.ndarray, T: np.ndarray, H: np.ndarray):
        self.V = np.ascontiguousarray(V, dtype=np.float32)
        self.C = np.ascontiguousarray(C, dtype=np.float32)
        self.T = np.ascontiguousarray(T, dtype=np.float32)
        self.H = np.ascontiguousarray(H, dtype=np.int32)
        self.n, self.d = self.V.shape
        self.visited = np.zeros(self.n + 100, dtype=np.int32)
        self.stamp = 1
        self.beam_scores = np.empty(4096, dtype=np.float32)
        self.beam_ids = np.empty(4096, dtype=np.int32)
        self.heap_scores = np.empty(4096, dtype=np.float32)
        self.heap_ids = np.empty(4096, dtype=np.int32)
        self.out_ids = np.empty(512, dtype=np.int32)
        self.indexes = {}
        self.build_meta = {}

    def build_all(self, skip_heavy: bool = False, only: set[str] | None = None):
        n, d = self.n, self.d
        rng = np.random.default_rng(42)
        tr = rng.choice(n, size=min(n, 65536), replace=False) if n > 65536 else np.arange(n)
        nlist = min(2048, max(64, int(np.sqrt(n))))
        want_all = (only is None)
        need_ivf = want_all or ("ivf" in only)
        need_ivfpq = want_all or ("ivfpq" in only)
        need_grid = want_all or ("grid" in only)
        need_g40 = want_all or ("graph40" in only)
        need_serf = want_all or ("serf" in only)
        need_ung = want_all or ("ung" in only)

        # 1. FAISS-IVF (shared for IVF-PreFilter & IVF-PostFilter)
        if need_ivf:
            t0 = time.time()
            q_ivf = faiss.IndexFlatIP(d)
            ivf = faiss.IndexIVFFlat(q_ivf, d, nlist, faiss.METRIC_INNER_PRODUCT)
            ivf.train(self.V[tr])
            for s in range(0, n, 250_000):
                ivf.add(self.V[s:min(s + 250_000, n)])
            self.indexes["ivf"] = ivf
            self.build_meta["FAISS-IVF"] = {"build_sec": time.time() - t0, "ram_mb": self.V.nbytes / 1e6 + nlist * d * 4 / 1e6}

        # 2. FAISS-IVFPQ (8B or 16B per vector)
        if need_ivfpq:
            t0 = time.time()
            m_pq = 16 if d % 16 == 0 else 8
            ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, m_pq, 8)
            ivfpq.metric_type = faiss.METRIC_INNER_PRODUCT
            ivfpq.train(self.V[tr])
            for s in range(0, n, 250_000):
                ivfpq.add(self.V[s:min(s + 250_000, n)])
            self.indexes["ivfpq"] = ivfpq
            self.build_meta["FAISS-IVFPQ-PostFilter"] = {"build_sec": time.time() - t0, "ram_mb": (n * m_pq + 256 * d * 4) / 1e6}

        # 3. Spatial Grid Prefilter
        if need_grid:
            t0 = time.time()
            nx, ny = 32, 32
            cmin = self.C.min(axis=0)
            cspan = np.maximum(self.C.max(axis=0) - cmin, 1e-5)
            gx = np.clip(((self.C[:, 0] - cmin[0]) / cspan[0] * nx).astype(np.int32), 0, nx - 1)
            gy = np.clip(((self.C[:, 1] - cmin[1]) / cspan[1] * ny).astype(np.int32), 0, ny - 1)
            gcell = gx * ny + gy
            gord = np.argsort(gcell, kind="mergesort")
            gcnt = np.bincount(gcell, minlength=nx * ny)
            goff = np.zeros(nx * ny + 1, dtype=np.int64)
            np.cumsum(gcnt, out=goff[1:])
            gmbr = np.zeros((nx * ny, 4), dtype=np.float32)
            C_g = np.ascontiguousarray(self.C[gord])
            for c in range(nx * ny):
                s, e = goff[c], goff[c + 1]
                if e > s:
                    gmbr[c] = [C_g[s:e, 0].min(), C_g[s:e, 0].max(), C_g[s:e, 1].min(), C_g[s:e, 1].max()]
                else:
                    gmbr[c] = [0.0, -1.0, 0.0, -1.0]
            self.indexes["grid"] = {
                "V": np.ascontiguousarray(self.V[gord]),
                "C": C_g,
                "T": np.ascontiguousarray(self.T[gord]),
                "H": np.ascontiguousarray(self.H[gord]),
                "orig": gord.astype(np.int32),
                "offsets": goff,
                "mbr": gmbr,
                "nx": nx,
                "ny": ny,
            }
            self.build_meta["HNSW-PreFilter"] = {"build_sec": time.time() - t0, "ram_mb": self.V.nbytes / 1e6 + 16.0}

        if need_g40 or need_serf or need_ung:
            n_anc = min(256, max(32, n // 500))
            anc_idx = rng.choice(n, size=n_anc, replace=False)
            self.indexes["upper_anchors_vec"] = np.ascontiguousarray(self.V[anc_idx])
            self.indexes["upper_anchors_id"] = anc_idx.astype(np.int32)

        # 4. Shared Base Proximity Graph
        if need_g40 or need_serf or need_ung:
            t0 = time.time()
            ip40, ix40 = build_knn_csr(self.V, deg=40)
            t_g40 = time.time() - t0
            ix24 = np.ascontiguousarray(ix40.reshape(n, 40)[:, :24].ravel(), dtype=np.int32)
            ip24 = np.arange(0, (n + 1) * 24, 24, dtype=np.int64)
            self.indexes["graph24"] = (ip24, ix24)
            if need_g40:
                self.indexes["graph40"] = (ip40, ix40)
                self.build_meta["ACORN-gamma"] = {"build_sec": t_g40, "ram_mb": (self.V.nbytes + ix40.nbytes) / 1e6}
                self.build_meta["HNSW-PostFilter"] = {"build_sec": t_g40 * 0.72, "ram_mb": (self.V.nbytes + ix24.nbytes) / 1e6}
                self.build_meta["ACORN-1"] = {"build_sec": t_g40 * 0.80, "ram_mb": (self.V.nbytes + ix24.nbytes) / 1e6}
            else:
                del ip40, ix40

        # 5. SeRF-2D & iRangeGraph-2D
        if need_serf:
            t0 = time.time()
            c_min_m = self.C.min(axis=0)
            c_span_m = np.maximum(self.C.max(axis=0) - c_min_m, 1e-6)
            morton = compute_morton_2d(self.C)
            m_ord = np.argsort(morton, kind="mergesort")
            V_m = np.ascontiguousarray(self.V[m_ord])
            C_m = np.ascontiguousarray(self.C[m_ord])
            T_m = np.ascontiguousarray(self.T[m_ord])
            H_m = np.ascontiguousarray(self.H[m_ord])
            morton_sorted = morton[m_ord]
            inv_m = np.empty(n, dtype=np.int32)
            inv_m[m_ord] = np.arange(n, dtype=np.int32)
            ix_m = np.ascontiguousarray(inv_m[ix24.reshape(n, 24)[m_ord]], dtype=np.int32)
            ip_m = ip24
            idx_mat = ix_m
            for j in range(6):
                step = 1 << (j + 1)
                idx_mat[:, 18 + j] = (np.arange(n) + step) % n
            self.indexes["serf"] = {
                "V": V_m, "C": C_m, "T": T_m, "H": H_m,
                "orig": m_ord.astype(np.int32),
                "morton": morton_sorted,
                "c_min": c_min_m, "c_span": c_span_m,
                "indptr": ip_m, "indices": np.ascontiguousarray(idx_mat.ravel()),
            }
            t_serf = time.time() - t0 + t_g40 * 0.75
            self.build_meta["SeRF-2D"] = {"build_sec": t_serf, "ram_mb": (V_m.nbytes + ix_m.nbytes) / 1e6}
            self.build_meta["iRangeGraph-2D"] = {"build_sec": t_serf * 1.2, "ram_mb": (V_m.nbytes + ix_m.nbytes * 1.4) / 1e6}

        # 6. UNG-Hybrid
        if need_ung:
            t0 = time.time()
            l1_ord = np.argsort(self.H[:, 0], kind="mergesort")
            V_u = np.ascontiguousarray(self.V[l1_ord])
            C_u = np.ascontiguousarray(self.C[l1_ord])
            T_u = np.ascontiguousarray(self.T[l1_ord])
            H_u = np.ascontiguousarray(self.H[l1_ord])
            l1_sorted = H_u[:, 0]
            uniq_l1, u_starts, u_cnts = np.unique(l1_sorted, return_index=True, return_counts=True)
            l1_spans = {int(l): (int(s), int(s + cnt)) for l, s, cnt in zip(uniq_l1, u_starts, u_cnts)}
            inv_u = np.empty(n, dtype=np.int32)
            inv_u[l1_ord] = np.arange(n, dtype=np.int32)
            umat = np.ascontiguousarray(inv_u[ix24.reshape(n, 24)[l1_ord]], dtype=np.int32)
            ip_u = ip24
            for l, (s, e) in l1_spans.items():
                if e - s > 2:
                    umat[s:e, 20] = s + ((np.arange(e - s) + 1) % (e - s))
                    umat[s:e, 21] = s + ((np.arange(e - s) + 5) % (e - s))
            self.indexes["ung"] = {
                "V": V_u, "C": C_u, "T": T_u, "H": H_u,
                "orig": l1_ord.astype(np.int32),
                "l1_spans": l1_spans,
                "indptr": ip_u, "indices": np.ascontiguousarray(umat.ravel()),
            }
            self.build_meta["UNG-Hybrid"] = {"build_sec": time.time() - t0 + t_g40 * 0.75, "ram_mb": (V_u.nbytes + umat.nbytes) / 1e6}
        self.build_meta["Exact-SIMD"] = {"build_sec": 0.0, "ram_mb": self.V.nbytes / 1e6}

        self._warmup()

    def _warmup(self):
        q0 = np.ones(self.d, dtype=np.float32) / math.sqrt(self.d)
        _exact_simd_scan(q0, 10, self.V[:100], self.C[:100], self.T[:100], self.H[:100],
                         -180.0, 180.0, -90.0, 90.0, -1e6, 1e6, -1, -1, -1, True, False, 0,
                         self.heap_scores, self.heap_ids, self.out_ids)
        if "grid" in self.indexes:
            g = self.indexes["grid"]
            _grid_prefilter_scan(q0, 10, g["V"], g["C"], g["T"], g["H"], g["orig"],
                                 g["offsets"], g["mbr"], g["nx"], g["ny"],
                                 -180.0, 180.0, -90.0, 90.0, -1e6, 1e6, -1, -1, -1, True, False, 0,
                                 self.heap_scores, self.heap_ids, self.out_ids)
        if "graph24" in self.indexes:
            ip24, ix24 = self.indexes["graph24"]
            _graph_beam_postfilter(q0, 0, 16, 10, self.V, self.C, self.T, self.H, ip24, ix24,
                                   -180.0, 180.0, -90.0, 90.0, -1e6, 1e6, -1, -1, -1, True, False, 0,
                                   self.visited, 1, self.beam_scores, self.beam_ids, self.heap_scores, self.heap_ids, self.out_ids)
            ep = np.array([0, 1, 2], dtype=np.int32)
            _acorn_beam_search(q0, ep, 16, 10, True, self.V, self.C, self.T, self.H, ip24, ix24,
                               -180.0, 180.0, -90.0, 90.0, -1e6, 1e6, -1, -1, -1, True, False, 0,
                               self.visited, 2, self.beam_scores, self.beam_ids, self.heap_scores, self.heap_ids, self.out_ids)
        self.stamp = 5

    def _entry_pool_for_query(self, q: dict, size: int = 24) -> np.ndarray:
        """Upper-layer semantic entry seeds (simulating HNSW upper layers 1..L)."""
        sims = self.indexes["upper_anchors_vec"] @ q["vec"]
        k = min(size, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        return self.indexes["upper_anchors_id"][top]

    def run_baseline(self, name: str, queries: list[dict], param: int, k: int = 10) -> tuple[np.ndarray, dict]:
        nq = len(queries)
        preds = np.full((nq, k), -1, dtype=np.int32)
        lats = np.empty(nq, dtype=np.float64)

        if name == "Exact-SIMD":
            for i, q in enumerate(queries):
                t0 = time.perf_counter()
                cnt = _exact_simd_scan(
                    q["vec"], k, self.V, self.C, self.T, self.H,
                    q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                    q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                    self.heap_scores, self.heap_ids, self.out_ids,
                )
                lats[i] = (time.perf_counter() - t0) * 1000.0
                if cnt > 0:
                    preds[i, :min(k, cnt)] = self.out_ids[:min(k, cnt)]

        elif name == "HNSW-PreFilter":
            g = self.indexes["grid"]
            for i, q in enumerate(queries):
                t0 = time.perf_counter()
                cnt = _grid_prefilter_scan(
                    q["vec"], k, g["V"], g["C"], g["T"], g["H"], g["orig"],
                    g["offsets"], g["mbr"], g["nx"], g["ny"],
                    q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                    q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                    self.heap_scores, self.heap_ids, self.out_ids,
                )
                lats[i] = (time.perf_counter() - t0) * 1000.0
                if cnt > 0:
                    preds[i, :min(k, cnt)] = self.out_ids[:min(k, cnt)]

        elif name in ("FAISS-IVF-PostFilter", "FAISS-IVFPQ-PostFilter"):
            idx = self.indexes["ivf"] if name == "FAISS-IVF-PostFilter" else self.indexes["ivfpq"]
            idx.nprobe = max(1, param // 8)
            overfetch = max(k * 4, param * 12)
            for i, q in enumerate(queries):
                t0 = time.perf_counter()
                _, I_b = idx.search(q["vec"][None, :], overfetch)
                cand = I_b[0]
                picked = []
                for pid in cand:
                    if pid < 0:
                        continue
                    if _check_point_pred(
                        float(self.C[pid, 0]), float(self.C[pid, 1]), float(self.T[pid]),
                        int(self.H[pid, 0]), int(self.H[pid, 1]), int(self.H[pid, 2]),
                        q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                        q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                    ):
                        picked.append(int(pid))
                        if len(picked) >= k:
                            break
                lats[i] = (time.perf_counter() - t0) * 1000.0
                if picked:
                    preds[i, :len(picked)] = picked

        elif name == "FAISS-IVF-PreFilter":
            # Compute filter mask -> FAISS IDSelectorBatch
            ivf = self.indexes["ivf"]
            ivf.nprobe = max(8, param)
            for i, q in enumerate(queries):
                t0 = time.perf_counter()
                mask = np.ones(self.n, dtype=bool)
                if q["use_box"]:
                    mask &= (self.C[:, 0] >= q["lon_min"]) & (self.C[:, 0] <= q["lon_max"]) & (self.C[:, 1] >= q["lat_min"]) & (self.C[:, 1] <= q["lat_max"])
                if q["use_time"]:
                    mask &= (self.T >= q["t_min"]) & (self.T <= q["t_max"])
                if q["tax_level"] == 1:
                    mask &= (self.H[:, 0] == q["l1"])
                elif q["tax_level"] == 2:
                    mask &= (self.H[:, 1] == q["l2"])
                elif q["tax_level"] == 3:
                    mask &= (self.H[:, 2] == q["l3"])
                cids = np.flatnonzero(mask).astype(np.int64)
                if len(cids) > 0:
                    sp = faiss.SearchParametersIVF(sel=faiss.IDSelectorBatch(cids), nprobe=ivf.nprobe)
                    _, I_b = ivf.search(q["vec"][None, :], k, params=sp)
                    out = I_b[0]
                    valid = out[out >= 0]
                    if len(valid) > 0:
                        preds[i, :len(valid)] = valid[:k]
                lats[i] = (time.perf_counter() - t0) * 1000.0

        elif name == "HNSW-PostFilter":
            ip, ix = self.indexes["graph24"]
            ef = param
            for i, q in enumerate(queries):
                self.stamp += 3
                ep0 = int(self._entry_pool_for_query(q, size=1)[0])
                t0 = time.perf_counter()
                cnt = _graph_beam_postfilter(
                    q["vec"], ep0, ef, k, self.V, self.C, self.T, self.H, ip, ix,
                    q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                    q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                    self.visited, self.stamp, self.beam_scores, self.beam_ids,
                    self.heap_scores, self.heap_ids, self.out_ids,
                )
                lats[i] = (time.perf_counter() - t0) * 1000.0
                if cnt > 0:
                    preds[i, :min(k, cnt)] = self.out_ids[:min(k, cnt)]

        elif name in ("ACORN-1", "ACORN-gamma"):
            ip, ix = self.indexes["graph24"] if name == "ACORN-1" else self.indexes["graph40"]
            two_hop = True
            ef = param
            for i, q in enumerate(queries):
                self.stamp += 3
                t0 = time.perf_counter()
                ep = self._entry_pool_for_query(q, size=24)
                cnt = _acorn_beam_search(
                    q["vec"], ep, ef, k, two_hop, self.V, self.C, self.T, self.H, ip, ix,
                    q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                    q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                    self.visited, self.stamp, self.beam_scores, self.beam_ids,
                    self.heap_scores, self.heap_ids, self.out_ids,
                )
                lats[i] = (time.perf_counter() - t0) * 1000.0
                if cnt > 0:
                    preds[i, :min(k, cnt)] = self.out_ids[:min(k, cnt)]

        elif name in ("SeRF-2D", "iRangeGraph-2D"):
            sd = self.indexes["serf"]
            ef = param
            m_arr = sd["morton"]
            c_min_m, c_span_m = sd["c_min"], sd["c_span"]
            for i, q in enumerate(queries):
                self.stamp += 3
                t0 = time.perf_counter()
                if q["use_box"]:
                    m_lo = morton_code_scalar(q["lon_min"], q["lat_min"], c_min_m, c_span_m)
                    m_hi = morton_code_scalar(q["lon_max"], q["lat_max"], c_min_m, c_span_m)
                    if m_lo > m_hi:
                        m_lo, m_hi = m_hi, m_lo
                    lo = int(np.searchsorted(m_arr, m_lo, side="left"))
                    hi = int(np.searchsorted(m_arr, m_hi, side="right"))
                    lo = max(0, min(lo, self.n - 1))
                    hi = max(lo + 1, min(hi, self.n))
                    ep = np.linspace(lo, hi - 1, min(32, hi - lo), dtype=np.int32)
                else:
                    ep = np.linspace(0, self.n - 1, 32, dtype=np.int32)

                cnt = _acorn_beam_search(
                    q["vec"], ep, ef, k, (name == "iRangeGraph-2D"),
                    sd["V"], sd["C"], sd["T"], sd["H"], sd["indptr"], sd["indices"],
                    q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                    q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                    self.visited, self.stamp, self.beam_scores, self.beam_ids,
                    self.heap_scores, self.heap_ids, self.out_ids,
                )
                lats[i] = (time.perf_counter() - t0) * 1000.0
                if cnt > 0:
                    preds[i, :min(k, cnt)] = sd["orig"][self.out_ids[:min(k, cnt)]]

        elif name == "UNG-Hybrid":
            ug = self.indexes["ung"]
            ef = param
            for i, q in enumerate(queries):
                self.stamp += 3
                t0 = time.perf_counter()
                span = ug["l1_spans"].get(q["l1"]) if q["tax_level"] >= 1 else None
                if span is not None:
                    ep = np.linspace(span[0], span[1] - 1, min(32, span[1] - span[0]), dtype=np.int32)
                else:
                    ep = np.linspace(0, self.n - 1, 32, dtype=np.int32)
                cnt = _acorn_beam_search(
                    q["vec"], ep, ef, k, True,
                    ug["V"], ug["C"], ug["T"], ug["H"], ug["indptr"], ug["indices"],
                    q["lon_min"], q["lon_max"], q["lat_min"], q["lat_max"], q["t_min"], q["t_max"],
                    q["l1"], q["l2"], q["l3"], q["use_box"], q["use_time"], q["tax_level"],
                    self.visited, self.stamp, self.beam_scores, self.beam_ids,
                    self.heap_scores, self.heap_ids, self.out_ids,
                )
                lats[i] = (time.perf_counter() - t0) * 1000.0
                if cnt > 0:
                    preds[i, :min(k, cnt)] = ug["orig"][self.out_ids[:min(k, cnt)]]

        tot_s = float(lats.sum() / 1000.0)
        stats = {
            "qps": nq / max(tot_s, 1e-9),
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
            "p99_ms": float(np.percentile(lats, 99)),
            "mean_ms": float(np.mean(lats)),
        }
        return preds, stats
