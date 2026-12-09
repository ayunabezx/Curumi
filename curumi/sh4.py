"""Smooth Hyperbolic 4-Bit (SH4) full-rank weight packing for nn.Linear and nn.Embedding."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import make_sh4_lut


@torch.no_grad()
def pack_sh4(
    weight: torch.Tensor,
    group_size: int = 64,
    beta: float = 1.85,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Encode a 2D full-rank weight matrix (out_features, in_features) into SH4 packed format.

    Packs two 4-bit Smooth Hyperbolic geodesic codes per uint8 byte with per-group BF16 scales.
    Returns:
        qweight: (out_features, in_features // 2) uint8
        scales:  (out_features, in_features // group_size) bfloat16
        cosine:  global reconstruction cosine similarity
    """
    if weight.ndim != 2:
        raise ValueError(f"pack_sh4 expects a 2D weight tensor, got shape {tuple(weight.shape)}")
    out_f, in_f = weight.shape
    if in_f % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by even group_size ({group_size})")

    device = weight.device
    n_groups = in_f // group_size
    lut = make_sh4_lut(beta=beta, device=device, dtype=torch.float32)

    qweight = torch.empty((out_f, in_f // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((out_f, n_groups), dtype=torch.bfloat16, device=device)
    cos_num = cos_d1 = cos_d2 = 0.0

    for st in range(0, out_f, chunk_rows):
        ed = min(out_f, st + chunk_rows)
        wg = weight[st:ed].float().view(ed - st, n_groups, group_size)
        sc = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        wn = (wg / sc).clamp(-1.0, 1.0)
        idx = (wn.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
        w_hat = lut[idx.long()] * sc

        cos_num += float((wg * w_hat).sum().item())
        cos_d1 += float((wg * wg).sum().item())
        cos_d2 += float((w_hat * w_hat).sum().item())

        idx_pairs = idx.view(ed - st, in_f // 2, 2)
        qweight[st:ed] = idx_pairs[..., 0] | (idx_pairs[..., 1] << 4)
        scales[st:ed] = sc.squeeze(-1).to(torch.bfloat16)

    cosine = cos_num / (math.sqrt(max(cos_d1, 1e-12)) * math.sqrt(max(cos_d2, 1e-12)))
    return qweight.contiguous(), scales.contiguous(), cosine


def unpack_sh4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 64,
    beta: float = 1.85,
    dtype: torch.dtype = torch.float32,
    lut: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reconstruct full-rank weight tensor (out_features, in_features) from SH4 packed buffers."""
    out_f, half_in = qweight.shape
    in_f = half_in * 2
    n_groups = in_f // group_size
    if lut is None or lut.device != qweight.device or lut.dtype != dtype:
        lut = make_sh4_lut(beta=beta, device=qweight.device, dtype=dtype)
    lo = (qweight & 0x0F).long()
    hi = (qweight >> 4).long()
    idx = torch.stack([lo, hi], dim=-1).view(out_f, n_groups, group_size)
    return (lut[idx] * scales.to(dtype).unsqueeze(-1)).view(out_f, in_f)


class CurumiSH4Linear(nn.Module):
    """Drop-in replacement for nn.Linear using Smooth Hyperbolic 4-Bit (SH4) full-rank packing."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 64,
        beta: float = 1.85,
    ):
        super().__init__()
        if in_features % group_size != 0 or group_size % 2 != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by even group_size ({group_size})")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.n_groups = in_features // group_size
        self.beta = float(beta)

        self.register_buffer("qweight", torch.zeros(out_features, in_features // 2, dtype=torch.uint8))
        self.register_buffer("scales", torch.ones(out_features, self.n_groups, dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self._lut_cache: Optional[torch.Tensor] = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, group_size: int = 64, beta: float = 1.85) -> tuple["CurumiSH4Linear", float]:
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=(linear.bias is not None),
            group_size=group_size,
            beta=beta,
        ).to(linear.weight.device)
        qw, sc, cos = pack_sh4(linear.weight.data, group_size=group_size, beta=beta)
        mod.qweight.copy_(qw)
        mod.scales.copy_(sc)
        if linear.bias is not None:
            mod.bias.data.copy_(linear.bias.data)
        return mod, cos

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        if self._lut_cache is None or self._lut_cache.device != self.qweight.device or self._lut_cache.dtype != dtype:
            self._lut_cache = make_sh4_lut(self.beta, device=self.qweight.device, dtype=dtype)
        return unpack_sh4(self.qweight, self.scales, self.group_size, self.beta, dtype, lut=self._lut_cache)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, group_size={self.group_size}, beta={self.beta}"
        )


class CurumiSH4Embedding(nn.Module):
    """Drop-in replacement for nn.Embedding using Smooth Hyperbolic 4-Bit (SH4) packing."""

    def __init__(self, num_embeddings: int, embedding_dim: int, group_size: int = 64, beta: float = 1.85):
        super().__init__()
        if embedding_dim % group_size != 0 or group_size % 2 != 0:
            raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by even group_size ({group_size})")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.group_size = group_size
        self.n_groups = embedding_dim // group_size
        self.beta = float(beta)

        self.register_buffer("qweight", torch.zeros(num_embeddings, embedding_dim // 2, dtype=torch.uint8))
        self.register_buffer("scales", torch.ones(num_embeddings, self.n_groups, dtype=torch.bfloat16))
        self._lut_cache: Optional[torch.Tensor] = None

    @classmethod
    @torch.no_grad()
    def from_embedding(cls, emb: nn.Embedding, group_size: int = 64, beta: float = 1.85) -> tuple["CurumiSH4Embedding", float]:
        mod = cls(emb.num_embeddings, emb.embedding_dim, group_size=group_size, beta=beta).to(emb.weight.device)
        qw, sc, cos = pack_sh4(emb.weight.data, group_size=group_size, beta=beta)
        mod.qweight.copy_(qw)
        mod.scales.copy_(sc)
        return mod, cos

    def forward(self, ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self._lut_cache is None or self._lut_cache.device != self.qweight.device or self._lut_cache.dtype != dtype:
            self._lut_cache = make_sh4_lut(self.beta, device=self.qweight.device, dtype=dtype)
        qw = self.qweight[ids]
        sc = self.scales[ids].to(dtype)
        lo = (qw & 0x0F).long()
        hi = (qw >> 4).long()
        idx = torch.stack([lo, hi], dim=-1).view(*ids.shape, self.n_groups, self.group_size)
        return (self._lut_cache[idx] * sc.unsqueeze(-1)).view(*ids.shape, self.embedding_dim)
