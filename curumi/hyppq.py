"""Smooth Hyperbolic Disk Product Quantization (HypPQ-16) for large embeddings & memory tables."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import hyperbolic_exp0, hyperbolic_log0


@torch.no_grad()
def fit_hyppq(
    table: torch.Tensor,
    n_subspaces: int = 16,
    n_centroids: int = 256,
    n_iter: int = 12,
    curvature: float = 1.0,
    max_fit_rows: int = 65536,
    chunk_rows: int = 65536,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compress an (N, D) embedding/memory table on the Poincaré disk B_c^D via Product Quantization.

    Preserves 100% of all N rows individually addressable (zero rows deleted!).
    Returns:
        codes:     (N, n_subspaces) uint8
        codebook:  (n_subspaces, n_centroids, D // n_subspaces) bfloat16
        row_scale: (N, 1) float16
        cosine:    mean reconstruction cosine similarity on up to 4,096 rows
    """
    if table.ndim != 2:
        raise ValueError(f"fit_hyppq expects 2D tensor, got {tuple(table.shape)}")
    N, D = table.shape
    if D % n_subspaces != 0:
        raise ValueError(f"Embedding dim ({D}) must be divisible by n_subspaces ({n_subspaces})")
    if n_centroids > 256:
        raise ValueError("n_centroids must be <= 256 for uint8 code packing")

    device = table.device
    sub_d = D // n_subspaces
    k = min(n_centroids, N)

    # Per-row scale so typical vectors map cleanly into the smooth interior of B_c^D (||u|| ~ 0.9)
    norms = torch.linalg.vector_norm(table.float(), dim=-1, keepdim=True).clamp(min=1e-6)
    row_scale = (norms / 1.5).clamp(min=1e-5)

    codes = torch.empty((N, n_subspaces), dtype=torch.uint8, device=device)
    codebook = torch.zeros((n_subspaces, n_centroids, sub_d), dtype=torch.float32, device=device)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_fit = min(N, max_fit_rows)
    fit_idx = torch.randperm(N, generator=gen)[:n_fit].to(device)
    x_fit = table[fit_idx].float() / row_scale[fit_idx]
    u_fit = hyperbolic_exp0(x_fit, c=curvature).view(n_fit, n_subspaces, sub_d)

    for s in range(n_subspaces):
        pts = u_fit[:, s, :]
        init_idx = torch.randperm(n_fit, generator=gen)[:k].to(device)
        cent = pts[init_idx].clone()
        for _ in range(n_iter):
            assign = torch.cdist(pts, cent).argmin(dim=1)
            new_cent = torch.zeros_like(cent)
            counts = torch.zeros(k, device=device)
            new_cent.index_add_(0, assign, pts)
            counts.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))
            alive = counts > 0
            cent[alive] = new_cent[alive] / counts[alive].unsqueeze(-1)
        codebook[s, :k] = cent

    cos_val = 0.0
    sub_ids = torch.arange(n_subspaces, device=device)
    for st in range(0, N, chunk_rows):
        ed = min(N, st + chunk_rows)
        xc = table[st:ed].float() / row_scale[st:ed]
        uc = hyperbolic_exp0(xc, c=curvature).view(ed - st, n_subspaces, sub_d)
        c_chunk = torch.empty((ed - st, n_subspaces), dtype=torch.uint8, device=device)
        for s in range(n_subspaces):
            c_chunk[:, s] = torch.cdist(uc[:, s, :], codebook[s, :k]).argmin(dim=1).to(torch.uint8)
        codes[st:ed] = c_chunk
        if st == 0:
            n_eval = min(4096, ed)
            u_hat = codebook[sub_ids, c_chunk[:n_eval].long()].reshape(n_eval, D)
            v_hat = hyperbolic_log0(u_hat, c=curvature) * row_scale[:n_eval]
            cos_val = float(F.cosine_similarity(table[:n_eval].float(), v_hat, dim=-1).mean().item())

    return codes.contiguous(), codebook.to(torch.bfloat16).contiguous(), row_scale.to(torch.float16).contiguous(), cos_val


class CurumiHypPQEmbedding(nn.Module):
    """Drop-in compressed embedding/memory table storing ALL N rows on a Smooth Hyperbolic Disk (PQ-M)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        n_subspaces: int = 16,
        n_centroids: int = 256,
        curvature: float = 1.0,
    ):
        super().__init__()
        if embedding_dim % n_subspaces != 0:
            raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by n_subspaces ({n_subspaces})")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.n_subspaces = n_subspaces
        self.n_centroids = n_centroids
        self.sub_dim = embedding_dim // n_subspaces
        self.curvature = float(curvature)

        self.register_buffer("codes", torch.zeros(num_embeddings, n_subspaces, dtype=torch.uint8))
        self.register_buffer("codebook", torch.zeros(n_subspaces, n_centroids, self.sub_dim, dtype=torch.bfloat16))
        self.register_buffer("row_scale", torch.ones(num_embeddings, 1, dtype=torch.float16))

    @classmethod
    @torch.no_grad()
    def from_embedding(
        cls,
        emb: nn.Embedding,
        n_subspaces: int = 16,
        n_centroids: int = 256,
        n_iter: int = 12,
        curvature: float = 1.0,
    ) -> tuple["CurumiHypPQEmbedding", float]:
        mod = cls(
            emb.num_embeddings,
            emb.embedding_dim,
            n_subspaces=n_subspaces,
            n_centroids=n_centroids,
            curvature=curvature,
        ).to(emb.weight.device)
        codes, cb, rs, cos = fit_hyppq(
            emb.weight.data,
            n_subspaces=n_subspaces,
            n_centroids=n_centroids,
            n_iter=n_iter,
            curvature=curvature,
        )
        mod.codes.copy_(codes)
        mod.codebook.copy_(cb)
        mod.row_scale.copy_(rs)
        return mod, cos

    def forward(self, idx: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        c = self.codes[idx].long()
        sub_ids = torch.arange(self.n_subspaces, device=idx.device)
        u = self.codebook[sub_ids, c].reshape(*idx.shape, self.embedding_dim).to(dtype)
        return hyperbolic_log0(u, c=self.curvature) * self.row_scale[idx].to(dtype)

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"n_subspaces={self.n_subspaces}, n_centroids={self.n_centroids}, curvature={self.curvature}"
        )
