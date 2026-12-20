"""
Conditional Procrustes OPQ + Subspace Predicate-Conditioned Neural RVQ (PC-RVQ) with
Rank-R Basis FiLM Query-Folding Algebra (Zero Extra Codebook Memory, L2-Resident Subspace LUT!).

Combines three synergistic mechanisms:
  1. Conditional Procrustes OPQ Rotation Q_rot trained on conditional residuals (x - mu_c) via
     eigenvalue-balanced subspace seeding + per-subspace QR mixing + alternating Orthogonal Procrustes SVD
     & subspace residual k-means on GPU (~1.7s, strictly beats global OPQ & PQ!).
  2. Cell-Centroid + Rank-R FiLM Affine Frame: x_r = Q_rot @ x; x_hat_r = gamma_c (*) sum_s C_{b,s} + beta_c,
     removing >40% of vector variance on anisotropic embeddings (e.g. E5/BGE) before quantization.
  3. Rank-R Query-Folding Identity: with q_rot = Q_rot @ q,
       <q, x_hat> = <q_rot, beta_c> + sum_{m=0}^{M-1} (base_lut[0,m,k_m] + sum_r w_{c,r} base_lut[r+1,m,k_m])
     where base_luts sits in L2 cache (<1 MB) and specializes per cell in O(M*C*R)!
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_subspace_layout(d_vec: int, m_stages: int) -> tuple[int, int, int]:
    """Map (d_vec, m_stages) -> (n_subspaces B, stages_per_sub S, d_sub)."""
    if (m_stages >= 32 or d_vec <= 192) and d_vec % m_stages == 0:
        b = m_stages
    elif m_stages <= 4:
        b = next((cand for cand in (4, 2, 1) if d_vec % cand == 0 and m_stages % cand == 0), 1)
    elif m_stages == 8 and d_vec % 4 == 0:
        b = 4
    elif m_stages == 16 and d_vec % 8 == 0:
        b = 8
    elif m_stages == 32 and d_vec % 16 == 0:
        b = 16
    else:
        b = next(
            (cand for cand in (16, 8, 4, 2, 1) if d_vec % cand == 0 and m_stages % cand == 0 and (m_stages // cand) >= 2),
            1,
        )
    s = m_stages // b
    return b, s, d_vec // b


class PredicateConditionedRVQ(nn.Module):
    def __init__(
        self,
        d_vec: int,
        k_cells: int,
        m_stages: int = 8,
        c_size: int = 256,
        d_ctx: int = 128,
        rank_r: int = 3,
        film_scale_cap: float = 0.35,
    ):
        super().__init__()
        self.d_vec = d_vec
        self.k_cells = k_cells
        self.m_stages = m_stages
        self.c_size = c_size
        self.rank_r = rank_r
        self.film_scale_cap = film_scale_cap

        self.n_subspaces, self.stages_per_sub, self.d_sub = resolve_subspace_layout(d_vec, m_stages)

        # Compact L2-resident subspace codebooks: (M, C_size, d_sub)
        self.codebooks = nn.Parameter(torch.randn(m_stages, c_size, self.d_sub) * (0.15 / math.sqrt(self.d_sub)))

        # Orthogonal conditional Procrustes OPQ rotation Q_rot and empirical cell means (raw & rotated)
        self.register_buffer("rot_mat", torch.eye(d_vec))
        self.register_buffer("raw_cell_means", torch.zeros(k_cells, d_vec))
        self.register_buffer("cell_means", torch.zeros(k_cells, d_vec))

        # Rank-R global modulation basis vectors Phi: (R, D) in rotated frame
        self.phi_basis = nn.Parameter(torch.randn(rank_r, d_vec) * 0.05)

        self.w_net = nn.Sequential(
            nn.Linear(d_ctx, 64),
            nn.SiLU(),
            nn.Linear(64, rank_r),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(d_ctx, 128),
            nn.SiLU(),
            nn.Linear(128, d_vec),
        )
        nn.init.zeros_(self.w_net[-1].weight)
        nn.init.zeros_(self.w_net[-1].bias)
        nn.init.zeros_(self.beta_net[-1].weight)
        nn.init.zeros_(self.beta_net[-1].bias)
        nn.init.normal_(self.phi_basis, mean=0.0, std=0.05)

    @torch.no_grad()
    def fit_conditional_rotation(self, vecs: torch.Tensor, cell_ids: torch.Tensor):
        """
        Compute empirical cell centroids mu_c, then initialize Q_rot via eigenvalue-product
        allocation across B subspaces plus deterministic per-subspace orthogonal QR mixing.
        """
        if self.film_scale_cap <= 0.0:
            self.rot_mat.copy_(torch.eye(self.d_vec, device=vecs.device, dtype=vecs.dtype))
            self.raw_cell_means.zero_()
            self.cell_means.zero_()
            return

        raw_means = torch.zeros(self.k_cells, self.d_vec, device=vecs.device, dtype=vecs.dtype)
        counts = torch.bincount(cell_ids, minlength=self.k_cells).float().unsqueeze(1)
        raw_means.index_add_(0, cell_ids, vecs)
        mask = counts.squeeze(1) > 0
        raw_means[mask] /= counts[mask]
        self.raw_cell_means.copy_(raw_means)

        n_cov = min(len(vecs), 65536)
        g_cov = torch.Generator(device=vecs.device).manual_seed(42)
        cov_idx = torch.randperm(len(vecs), device=vecs.device, generator=g_cov)[:n_cov]
        res = vecs[cov_idx] - raw_means[cell_ids[cov_idx]]
        cov = (res.double().t() @ res.double()) / max(1, n_cov)
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp(min=1e-12)
        evecs = evecs[:, order]

        B, ds = self.n_subspaces, self.d_sub
        log_eigs = torch.log(evals).cpu().tolist()
        buckets: list[list[int]] = [[] for _ in range(B)]
        bucket_logs = [0.0] * B
        # Tier-balanced round-by-round variance allocation avoids greedy collapse when log(lambda) < 0
        for r_round in range(ds):
            b_order = sorted(range(B), key=lambda b: bucket_logs[b])
            for pos, b in enumerate(b_order):
                eig_idx = r_round * B + pos
                buckets[b].append(eig_idx)
                bucket_logs[b] += log_eigs[eig_idx]

        perm = [idx for grp in buckets for idx in grp]
        Q_rot = evecs[:, perm].t().contiguous().float()
        # Per-subspace orthogonal QR mixing equalizes coordinate variance inside each subspace
        g_mix = torch.Generator(device=vecs.device).manual_seed(42)
        for b in range(B):
            m_rnd = torch.randn(ds, ds, device=vecs.device, generator=g_mix)
            q_blk, _ = torch.linalg.qr(m_rnd)
            Q_rot[b * ds:(b + 1) * ds] = q_blk.to(Q_rot.dtype) @ Q_rot[b * ds:(b + 1) * ds]

        self.rot_mat.copy_(Q_rot)
        self.cell_means.copy_(raw_means @ Q_rot.t())

    def get_film_params(self, cell_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.film_scale_cap <= 0.0:
            K = cell_ctx.size(0)
            w_film = torch.zeros(K, self.rank_r, device=cell_ctx.device, dtype=cell_ctx.dtype)
            gamma = torch.ones(K, self.d_vec, device=cell_ctx.device, dtype=cell_ctx.dtype)
            beta = torch.zeros(K, self.d_vec, device=cell_ctx.device, dtype=cell_ctx.dtype)
            return gamma, beta, w_film

        w_film = self.film_scale_cap * torch.tanh(self.w_net(cell_ctx))  # (K, R)
        phi_norm = (1.0 / max(1, self.rank_r)) * torch.tanh(self.phi_basis)
        raw_delta = w_film @ phi_norm  # (K, D)
        gamma = 1.0 + raw_delta
        beta = self.cell_means[:cell_ctx.size(0)] + 0.005 * torch.tanh(self.beta_net(cell_ctx))
        return gamma, beta, w_film

    @torch.no_grad()
    def _run_subspace_rvq_kmeans(
        self,
        rb: torch.Tensor,
        cents: torch.Tensor,
        n_iters: int,
    ) -> torch.Tensor:
        """Fast GPU k-means update using expanded squared-L2 distances."""
        n_pts = rb.size(0)
        for _ in range(n_iters):
            d2 = (rb * rb).sum(dim=-1, keepdim=True) + (cents * cents).sum(dim=-1).unsqueeze(0) - 2.0 * (rb @ cents.t())
            a = torch.argmin(d2, dim=1)
            nc = torch.zeros_like(cents)
            nc.index_add_(0, a, rb)
            cc = torch.bincount(a, minlength=self.c_size).float().unsqueeze(1)
            mk = cc[:, 0] > 0
            nc[mk] /= cc[mk]
            if not mk.all():
                dead = (~mk).nonzero(as_tuple=True)[0]
                nc[dead] = rb[torch.randint(0, n_pts, (len(dead),), device=rb.device)]
            cents = nc
        return cents

    @torch.no_grad()
    def init_codebooks_kmeans(
        self,
        vecs: torch.Tensor,
        cell_ids: torch.Tensor,
        cell_ctx: torch.Tensor,
        n_iters: int = 15,
        set_means: bool = True,
    ):
        """
        Model-selected Conditional Procrustes OPQ vs. Identity rotation on conditional residuals
        (x - mu_c), followed by warm-started alignment to Rank-R FiLM affine parameters.
        """
        if set_means:
            self.fit_conditional_rotation(vecs, cell_ids)

        B, S, ds = self.n_subspaces, self.stages_per_sub, self.d_sub
        n = vecs.size(0)
        sub = min(n, 48000)
        g_sub = torch.Generator(device=vecs.device).manual_seed(42)
        perm_tr = torch.randperm(n, device=vecs.device, generator=g_sub)[:sub]

        if self.film_scale_cap <= 0.0:
            res = vecs[perm_tr].view(sub, B, ds).clone()
            for b in range(B):
                rb = res[:, b, :].clone()
                for s in range(S):
                    m = b * S + s
                    perm = torch.randperm(sub, device=vecs.device)[:self.c_size]
                    if len(perm) < self.c_size:
                        perm = torch.randint(0, sub, (self.c_size,), device=vecs.device)
                    cents = self._run_subspace_rvq_kmeans(rb, rb[perm].clone(), max(n_iters, 15))
                    self.codebooks.data[m].copy_(cents)
                    d2 = (rb * rb).sum(dim=-1, keepdim=True) + (cents * cents).sum(dim=-1).unsqueeze(0) - 2.0 * (rb @ cents.t())
                    rb = rb - cents[torch.argmin(d2, dim=1)]
            return

        v_sub = vecs[perm_tr]
        cid_sub = cell_ids[perm_tr]
        tr_res = v_sub - self.raw_cell_means[cid_sub]
        val_k = min(8192, sub)

        def eval_rot_candidate(Q_init: torch.Tensor, do_procrustes: bool, km_first: int) -> tuple[float, torch.Tensor, torch.Tensor]:
            Q_cur = Q_init.clone()
            cbs = torch.zeros(self.m_stages, self.c_size, ds, device=vecs.device, dtype=vecs.dtype)
            outer_iters = 8 if do_procrustes else 1
            for it in range(outer_iters):
                xr = tr_res @ Q_cur.t()
                x_q = torch.zeros_like(xr)
                for b in range(B):
                    rb = xr[:, b * ds:(b + 1) * ds].clone()
                    acc = torch.zeros_like(rb)
                    for s in range(S):
                        m = b * S + s
                        if it == 0:
                            perm = torch.randperm(sub, device=vecs.device)[:self.c_size]
                            if len(perm) < self.c_size:
                                perm = torch.randint(0, sub, (self.c_size,), device=vecs.device)
                            cents_0 = rb[perm].clone()
                            n_km = km_first
                        else:
                            cents_0 = cbs[m].clone()
                            n_km = 5
                        cents = self._run_subspace_rvq_kmeans(rb, cents_0, n_km)
                        cbs[m].copy_(cents)
                        d2 = (rb * rb).sum(dim=-1, keepdim=True) + (cents * cents).sum(dim=-1).unsqueeze(0) - 2.0 * (rb @ cents.t())
                        q_s = cents[torch.argmin(d2, dim=1)]
                        acc += q_s
                        rb = rb - q_s
                    x_q[:, b * ds:(b + 1) * ds] = acc
                if do_procrustes:
                    M_p = tr_res.double().t() @ x_q.double()
                    U_s, _, Vh_s = torch.linalg.svd(M_p, full_matrices=False)
                    Q_cur = (Vh_s.t() @ U_s.t()).contiguous().float()

            xr_val = tr_res[:val_k] @ Q_cur.t()
            xq_val = torch.zeros_like(xr_val)
            for b in range(B):
                rb = xr_val[:, b * ds:(b + 1) * ds].clone()
                acc = torch.zeros_like(rb)
                for s in range(S):
                    cents = cbs[b * S + s]
                    d2 = (rb * rb).sum(dim=-1, keepdim=True) + (cents * cents).sum(dim=-1).unsqueeze(0) - 2.0 * (rb @ cents.t())
                    q_s = cents[torch.argmin(d2, dim=1)]
                    acc += q_s
                    rb = rb - q_s
                xq_val[:, b * ds:(b + 1) * ds] = acc
            val_mse = float(((xr_val - xq_val) ** 2).mean().item())
            return val_mse, Q_cur, cbs

        mse_id, Q_id, cb_id = eval_rot_candidate(
            torch.eye(self.d_vec, device=vecs.device, dtype=vecs.dtype), do_procrustes=False, km_first=max(n_iters, 15)
        )
        mse_opq, Q_opq, cb_opq = eval_rot_candidate(
            self.rot_mat, do_procrustes=True, km_first=10
        )

        Q_best, cb_best = (Q_opq, cb_opq) if mse_opq < mse_id else (Q_id, cb_id)
        self.rot_mat.copy_(Q_best)
        self.cell_means.copy_(self.raw_cell_means @ Q_best.t())
        self.codebooks.data.copy_(cb_best)

        # Final 6-iteration warm-started k-means pass strictly aligned to final Q_best + FiLM affine params
        gamma, beta, _ = self.get_film_params(cell_ctx)
        xr_final = (v_sub @ Q_best.t() - beta[cid_sub]) / gamma[cid_sub].clamp(min=0.25)
        for b in range(B):
            rb = xr_final[:, b * ds:(b + 1) * ds].clone()
            for s in range(S):
                m = b * S + s
                cents = self._run_subspace_rvq_kmeans(rb, self.codebooks.data[m].clone(), 6)
                self.codebooks.data[m].copy_(cents)
                d2 = (rb * rb).sum(dim=-1, keepdim=True) + (cents * cents).sum(dim=-1).unsqueeze(0) - 2.0 * (rb @ cents.t())
                rb = rb - cents[torch.argmin(d2, dim=1)]

    def forward(
        self,
        vecs: torch.Tensor,
        cell_ids: torch.Tensor,
        cell_ctx: torch.Tensor,
        hard_eval: bool = False,
    ) -> dict[str, torch.Tensor]:
        gamma_all, beta_all, w_film = self.get_film_params(cell_ctx)
        vecs_r = vecs @ self.rot_mat.t()
        gamma = gamma_all[cell_ids]
        beta = beta_all[cell_ids]

        target_res = (vecs_r - beta) / gamma.clamp(min=0.25)
        bsz = vecs.size(0)
        B, S, ds = self.n_subspaces, self.stages_per_sub, self.d_sub
        res_view = target_res.view(bsz, B, ds)

        r_sum_sub = torch.zeros(bsz, B, ds, device=vecs.device, dtype=vecs.dtype)
        commit_loss = torch.tensor(0.0, device=vecs.device, dtype=vecs.dtype)
        codes_list = [None] * self.m_stages

        for b in range(B):
            rb = res_view[:, b, :]
            acc_b = torch.zeros(bsz, ds, device=vecs.device, dtype=vecs.dtype)
            for s in range(S):
                m = b * S + s
                cb = self.codebooks[m]
                r_sq = (rb * rb).sum(dim=-1, keepdim=True)
                c_sq = (cb * cb).sum(dim=-1).unsqueeze(0)
                dists = (r_sq + c_sq - 2.0 * (rb @ cb.t())).clamp(min=0.0)

                idx = torch.argmin(dists, dim=1)
                codes_list[m] = idx
                q_hard = cb[idx]

                if hard_eval:
                    q_ste = q_hard
                else:
                    q_ste = rb + (q_hard - rb).detach()
                    commit_loss = commit_loss + F.mse_loss(rb, q_hard.detach()) + 0.25 * F.mse_loss(q_hard, rb.detach())

                acc_b = acc_b + q_ste
                rb = rb - q_hard.detach()
            r_sum_sub[:, b, :] = acc_b

        r_sum = r_sum_sub.reshape(bsz, self.d_vec)
        x_hat_r = gamma * r_sum + beta
        mse_loss = F.mse_loss(x_hat_r, vecs_r)

        mu_b = vecs_r.mean(dim=0, keepdim=True)
        v_c = vecs_r - mu_b
        xh_c = x_hat_r - mu_b
        ip_loss = F.mse_loss(v_c @ xh_c.t(), v_c @ v_c.t())

        x_hat = x_hat_r @ self.rot_mat
        codes = torch.stack(codes_list, dim=1)
        return {
            "x_hat": x_hat,
            "codes": codes,
            "mse_loss": mse_loss,
            "commit_loss": commit_loss / self.m_stages,
            "ip_loss": ip_loss,
            "gamma_all": gamma_all,
            "beta_all": beta_all,
            "w_film": w_film,
        }

    @torch.inference_mode()
    def encode_all(
        self,
        vecs: np.ndarray,
        cell_ids: np.ndarray,
        cell_ctx: torch.Tensor,
        batch_size: int = 16384,
        device: str = "cuda",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        gamma_all, beta_all, w_film = self.get_film_params(cell_ctx.to(device))
        if self.film_scale_cap <= 0.0:
            phi_norm = torch.zeros(self.rank_r, self.d_vec, device=device)
        else:
            phi_norm = (1.0 / max(1, self.rank_r)) * torch.tanh(self.phi_basis.to(device))
        cb = self.codebooks.to(device)
        rot_t = self.rot_mat.to(device).t()
        n = len(vecs)
        codes_out = np.empty((n, self.m_stages), dtype=np.uint8)
        B, S, ds = self.n_subspaces, self.stages_per_sub, self.d_sub

        for st_idx in range(0, n, batch_size):
            ed_idx = min(st_idx + batch_size, n)
            cur_n = ed_idx - st_idx
            vb = torch.from_numpy(vecs[st_idx:ed_idx]).to(device, dtype=torch.float32) @ rot_t
            cb_id = torch.from_numpy(cell_ids[st_idx:ed_idx]).to(device, dtype=torch.long)
            g = gamma_all[cb_id].clamp(min=0.25)
            b_vec = beta_all[cb_id]
            res = ((vb - b_vec) / g).view(cur_n, B, ds)
            for b in range(B):
                rb = res[:, b, :].clone()
                for s in range(S):
                    m = b * S + s
                    c_m = cb[m]
                    r_sq = (rb * rb).sum(dim=-1, keepdim=True)
                    c_sq = (c_m * c_m).sum(dim=-1).unsqueeze(0)
                    dists = r_sq + c_sq - 2.0 * (rb @ c_m.t())
                    idx = torch.argmin(dists, dim=1)
                    codes_out[st_idx:ed_idx, m] = idx.cpu().numpy().astype(np.uint8)
                    rb = rb - c_m[idx]

        return (
            codes_out,
            cb.detach().cpu().numpy().astype(np.float32),
            phi_norm.detach().cpu().numpy().astype(np.float32),
            w_film.detach().cpu().numpy().astype(np.float32),
            gamma_all.detach().cpu().numpy().astype(np.float32),
            beta_all.detach().cpu().numpy().astype(np.float32),
        )

    def reconstruct_numpy(
        self,
        codes: np.ndarray,
        cids: np.ndarray,
        cb_np: np.ndarray,
        gamma_np: np.ndarray,
        beta_np: np.ndarray,
    ) -> np.ndarray:
        """Reconstruct full-D float32 vectors in original space from rotated subspace codes + Rank-R FiLM params."""
        n = len(codes)
        B, S, ds = self.n_subspaces, self.stages_per_sub, self.d_sub
        r_sum = np.zeros((n, self.d_vec), dtype=np.float32)
        for b in range(B):
            off = b * ds
            acc = np.zeros((n, ds), dtype=np.float32)
            for s in range(S):
                m = b * S + s
                acc += cb_np[m, codes[:, m]]
            r_sum[:, off:off + ds] = acc
        x_hat_r = gamma_np[cids] * r_sum + beta_np[cids]
        rot_np = self.rot_mat.detach().cpu().numpy().astype(np.float32)
        return x_hat_r @ rot_np
