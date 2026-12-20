"""
Product-Manifold Cross-Modal Encoders for ManiRoute.

Combines:
  1. Multi-Scale Spherical Harmonic + Random Fourier Spatio-Temporal Encoder -> S^{d_s}
  2. Poincare Ball Hyperbolic Taxonomy Encoder -> B_c^{d_h}
  3. Cross-Modal Gated Transformer -> product manifold Z in S^{d_1} x B_c^{d_2} x R^{d_3}
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Hyperbolic (Poincare Ball) Riemannian Primitives
# ---------------------------------------------------------------------------
def clamp_poincare(x: torch.Tensor, c: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    max_norm = (1.0 - eps) / math.sqrt(max(c, 1e-6))
    norm = torch.norm(x, dim=-1, keepdim=True).clamp(min=1e-9)
    cond = norm > max_norm
    projected = x / norm * max_norm
    return torch.where(cond, projected, x)


def expmap0(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    sqrt_c = math.sqrt(max(c, 1e-6))
    v_norm = torch.norm(v, dim=-1, keepdim=True).clamp(min=1e-9)
    res = torch.tanh(sqrt_c * v_norm) * v / (sqrt_c * v_norm)
    return clamp_poincare(res, c=c)


def logmap0(y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    sqrt_c = math.sqrt(max(c, 1e-6))
    y_norm = torch.norm(y, dim=-1, keepdim=True).clamp(min=1e-9, max=(1.0 - 1e-4) / sqrt_c)
    return torch.atanh((sqrt_c * y_norm).clamp(max=1.0 - 1e-5)) * y / (sqrt_c * y_norm)


def poincare_dist_sq(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Pairwise or elementwise squared Poincare geodesic distance."""
    # x: (B, d), y: (B, d) or (K, d) via broadcasting when shapes match or expanded
    diff_sq = torch.sum((x - y) ** 2, dim=-1)
    x_sq = torch.sum(x ** 2, dim=-1).clamp(max=(1.0 - 1e-4) / max(c, 1e-6))
    y_sq = torch.sum(y ** 2, dim=-1).clamp(max=(1.0 - 1e-4) / max(c, 1e-6))
    denom = ((1.0 - c * x_sq) * (1.0 - c * y_sq)).clamp(min=1e-6)
    arg = (1.0 + 2.0 * c * diff_sq / denom).clamp(min=1.0 + 1e-7)
    d = torch.acosh(arg) / math.sqrt(max(c, 1e-6))
    return d * d


def poincare_pairwise_dist_sq(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Compute exact (B, K) squared Poincare distance between x (B, d) and y (K, d)."""
    x_sq = torch.sum(x * x, dim=-1, keepdim=True)  # (B, 1)
    y_sq = torch.sum(y * y, dim=-1, keepdim=True).t()  # (1, K)
    diff_sq = (x_sq + y_sq - 2.0 * (x @ y.t())).clamp(min=0.0)
    denom = ((1.0 - c * x_sq) * (1.0 - c * y_sq)).clamp(min=1e-6)
    arg = (1.0 + 2.0 * c * diff_sq / denom).clamp(min=1.0 + 1e-6)
    d = torch.acosh(arg) / math.sqrt(max(c, 1e-6))
    return d * d


# ---------------------------------------------------------------------------
# 1. Multi-Scale Spherical-Harmonic & Fourier Spatio-Temporal Encoder
# ---------------------------------------------------------------------------
class SphericalSpatioTemporalEncoder(nn.Module):
    """Encodes geographic coordinates (lon, lat in deg) + scalar timestamp t into S^{d_out}."""

    def __init__(self, d_out: int = 48, n_scales: int = 12):
        super().__init__()
        self.d_out = d_out
        # Log-spaced spatial frequencies covering global (~10,000km) to neighborhood (~500m) scales
        freqs = torch.pow(2.0, torch.linspace(0.0, 11.0, n_scales))
        self.register_buffer("spatial_freqs", freqs)  # (S,)
        # 3D unit-sphere coordinates (cos lat cos lon, cos lat sin lon, sin lat) -> 3 * 2 * S = 6*S features
        # Plus multi-scale time features (2 * 8 = 16 features) + normalized raw scalars (3)
        t_freqs = torch.pow(2.0, torch.linspace(-2.0, 5.0, 8))
        self.register_buffer("time_freqs", t_freqs)

        in_dim = 3 + 6 * n_scales + 2 * 8
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_out * 2),
            nn.LayerNorm(d_out * 2),
            nn.SiLU(),
            nn.Linear(d_out * 2, d_out),
        )

    def forward(self, coords_norm: torch.Tensor, time_norm: torch.Tensor) -> torch.Tensor:
        """
        coords_norm: (B, 2) normalized lon/lat in [-1, 1] (or deg converted via scale; we pass raw deg OR normalized)
        To preserve true spherical earth topology, pass lon_rad, lat_rad in coords_norm[:, 0]*pi, coords_norm[:, 1]*pi/2
        when normalized to [-1,1].
        """
        lon_r = coords_norm[:, 0] * math.pi
        lat_r = coords_norm[:, 1] * (0.5 * math.pi)
        ux = torch.cos(lat_r) * torch.cos(lon_r)
        uy = torch.cos(lat_r) * torch.sin(lon_r)
        uz = torch.sin(lat_r)
        unit3 = torch.stack([ux, uy, uz], dim=-1)  # (B, 3)

        # Multi-scale sinusoidal embeddings on S^2 Cartesian coordinates
        angles_s = unit3.unsqueeze(-1) * self.spatial_freqs.view(1, 1, -1) * math.pi  # (B, 3, S)
        s_feat = torch.cat([torch.sin(angles_s), torch.cos(angles_s)], dim=-1).flatten(1)  # (B, 6*S)

        t_val = time_norm.unsqueeze(-1)
        angles_t = t_val * self.time_freqs.view(1, -1) * math.pi  # (B, 8)
        t_feat = torch.cat([torch.sin(angles_t), torch.cos(angles_t)], dim=-1)

        raw = torch.cat([coords_norm, t_val], dim=-1)
        feat = torch.cat([raw, s_feat, t_feat], dim=-1)
        out = self.net(feat)
        return F.normalize(out, p=2, dim=-1)


# ---------------------------------------------------------------------------
# 2. Poincare Ball Hyperbolic Taxonomy Encoder
# ---------------------------------------------------------------------------
class HyperbolicTaxonomyEncoder(nn.Module):
    """
    Embeds 3-level taxonomy paths (L1, L2, L3) onto a Poincare ball B_c^{d_h}.
    Includes hierarchical cone regularization so children lie strictly outward from parents.
    """

    def __init__(self, n_l1: int, n_l2: int, n_l3: int, d_h: int = 32, c: float = 1.0):
        super().__init__()
        self.d_h = d_h
        self.c = c
        self.emb_l1 = nn.Embedding(max(n_l1 + 2, 4), d_h)
        self.emb_l2 = nn.Embedding(max(n_l2 + 2, 4), d_h)
        self.emb_l3 = nn.Embedding(max(n_l3 + 2, 4), d_h)
        for e, sc in [(self.emb_l1, 0.15), (self.emb_l2, 0.08), (self.emb_l3, 0.05)]:
            nn.init.normal_(e.weight, mean=0.0, std=sc)

        self.level_gate = nn.Sequential(
            nn.Linear(d_h * 3, d_h),
            nn.SiLU(),
            nn.Linear(d_h, d_h),
        )

    def forward(self, tax_paths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          h_ball: (B, d_h) point on Poincare ball B_c^{d_h}
          h_euc:  (B, d_h) tangent-space projection at origin for cross-modal attention
        """
        l1 = tax_paths[:, 0].clamp(min=0, max=self.emb_l1.num_embeddings - 1)
        l2 = tax_paths[:, 1].clamp(min=0, max=self.emb_l2.num_embeddings - 1)
        l3 = tax_paths[:, 2].clamp(min=0, max=self.emb_l3.num_embeddings - 1)

        v1 = self.emb_l1(l1)
        v2 = v1 + self.emb_l2(l2)
        v3 = v2 + self.emb_l3(l3)
        tangent = self.level_gate(torch.cat([v1, v2, v3], dim=-1))
        h_ball = expmap0(tangent, c=self.c)
        return h_ball, tangent

    def hierarchy_loss(self, tax_paths: torch.Tensor) -> torch.Tensor:
        """Enforces radial ordering ||L1|| < ||L2|| < ||L3|| and parent-child proximity in B_c."""
        l1 = tax_paths[:, 0].clamp(min=0, max=self.emb_l1.num_embeddings - 1)
        l2 = tax_paths[:, 1].clamp(min=0, max=self.emb_l2.num_embeddings - 1)
        l3 = tax_paths[:, 2].clamp(min=0, max=self.emb_l3.num_embeddings - 1)

        p1 = expmap0(self.emb_l1(l1), c=self.c)
        p2 = expmap0(self.emb_l1(l1) + self.emb_l2(l2), c=self.c)
        p3 = expmap0(self.emb_l1(l1) + self.emb_l2(l2) + self.emb_l3(l3), c=self.c)

        r1 = torch.norm(p1, dim=-1)
        r2 = torch.norm(p2, dim=-1)
        r3 = torch.norm(p3, dim=-1)
        # Encourage outward hierarchy growth with margin 0.05
        radial_loss = F.relu(r1 - r2 + 0.05).mean() + F.relu(r2 - r3 + 0.05).mean()
        # Keep parent-child close in geodesic distance
        cone_loss = 0.1 * (poincare_dist_sq(p1, p2, self.c).mean() + poincare_dist_sq(p2, p3, self.c).mean())
        return radial_loss + cone_loss


# ---------------------------------------------------------------------------
# 3. Cross-Modal Gated SwiGLU Transformer -> Product Manifold Z
# ---------------------------------------------------------------------------
class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, ff_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        d_ff = d_model * ff_mult
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.ln2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class ProductManifoldEncoder(nn.Module):
    """
    Fuses semantic vector x_v in R^D, spatio-temporal s in S^{d_s}, and taxonomy h in B_c^{d_h}
    into a product-manifold latent z = (z_sph, z_hyp, z_euc) in S^{d_s} x B_c^{d_h} x R^{d_v}.
    """

    def __init__(
        self,
        d_vec: int,
        n_l1: int,
        n_l2: int,
        n_l3: int,
        d_token: int = 64,
        d_sph: int = 48,
        d_hyp: int = 32,
        d_euc: int = 64,
        n_layers: int = 3,
        curvature: float = 1.0,
    ):
        super().__init__()
        self.d_vec = d_vec
        self.d_sph = d_sph
        self.d_hyp = d_hyp
        self.d_euc = d_euc
        self.curvature = curvature

        self.st_encoder = SphericalSpatioTemporalEncoder(d_out=d_sph)
        self.tax_encoder = HyperbolicTaxonomyEncoder(n_l1, n_l2, n_l3, d_h=d_hyp, c=curvature)

        self.proj_v = nn.Sequential(nn.Linear(d_vec, d_token), nn.LayerNorm(d_token))
        self.proj_s = nn.Sequential(nn.Linear(d_sph, d_token), nn.LayerNorm(d_token))
        self.proj_h = nn.Sequential(nn.Linear(d_hyp, d_token), nn.LayerNorm(d_token))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.mod_emb = nn.Parameter(torch.randn(1, 4, d_token) * 0.02)

        self.blocks = nn.ModuleList([SwiGLUBlock(d_token, n_heads=4, ff_mult=2) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_token)

        self.head_sph = nn.Linear(d_token, d_sph)
        self.head_hyp = nn.Linear(d_token, d_hyp)
        self.head_euc = nn.Linear(d_token, d_euc)

    def forward(
        self,
        vecs: torch.Tensor,
        coords_norm: torch.Tensor,
        time_norm: torch.Tensor,
        tax_paths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        s_feat = self.st_encoder(coords_norm, time_norm)  # (B, d_sph)
        h_ball, h_tan = self.tax_encoder(tax_paths)       # (B, d_hyp)

        tv = self.proj_v(vecs).unsqueeze(1)
        ts = self.proj_s(s_feat).unsqueeze(1)
        th = self.proj_h(h_tan).unsqueeze(1)
        cls = self.cls_token.expand(vecs.size(0), -1, -1)

        tokens = torch.cat([cls, tv, ts, th], dim=1) + self.mod_emb
        for blk in self.blocks:
            tokens = blk(tokens)
        pooled = self.norm_out(tokens[:, 0])

        # Product-manifold output components with residual anchor to geometry/taxonomy
        z_sph = F.normalize(s_feat + 0.5 * self.head_sph(pooled), p=2, dim=-1)
        z_hyp = expmap0(h_tan + 0.5 * self.head_hyp(pooled), c=self.curvature)
        z_euc = F.normalize(self.head_euc(pooled) + 0.5 * tv.squeeze(1)[:, :self.d_euc] if self.d_euc <= tv.size(-1) else self.head_euc(pooled), p=2, dim=-1)
        return {
            "z_sph": z_sph,
            "z_hyp": z_hyp,
            "z_euc": z_euc,
            "s_feat": s_feat,
            "h_ball": h_ball,
            "pooled": pooled,
        }
