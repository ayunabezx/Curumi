"""Model-agnostic recursive packer, safetensors serializer, and footprint inspector for Curumi."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from .hyppq import CurumiHypPQEmbedding
from .sh4 import CurumiSH4Embedding, CurumiSH4Linear


@dataclass
class CurumiConfig:
    """Configuration for model-agnostic Curumi Smooth Hyperbolic Disk packing."""

    sh4_beta: float = 1.85
    sh4_group_size: int = 64
    hyppq_subspaces: int = 16
    hyppq_centroids: int = 256
    hyppq_iters: int = 12
    hyppq_curvature: float = 1.0
    pack_linear: bool = True
    pack_embeddings: str = "keep"  # "keep" | "sh4" | "hyppq"
    min_linear_in_features: int = 64
    exclude_patterns: tuple[str, ...] = field(default_factory=tuple)


def _is_excluded(name: str, patterns: tuple[str, ...]) -> bool:
    return any(p in name for p in patterns)


def model_footprint_stats(model: nn.Module) -> dict[str, Any]:
    """Compute exact apparent stored element count and byte footprint of all parameters & buffers."""
    total_elems = 0
    total_bytes = 0
    by_dtype: dict[str, int] = {}
    for _, t in model.state_dict().items():
        n = t.numel()
        total_elems += n
        total_bytes += n * t.element_size()
        dt = str(t.dtype)
        by_dtype[dt] = by_dtype.get(dt, 0) + n
    return {
        "apparent_elements": total_elems,
        "apparent_millions": round(total_elems / 1e6, 3),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 ** 2), 2),
        "by_dtype": by_dtype,
    }


@torch.no_grad()
def pack_model(model: nn.Module, config: CurumiConfig | None = None) -> dict[str, Any]:
    """Recursively pack any PyTorch nn.Module in-place using Curumi (SH4 + HypPQ-16).

    Returns a detailed packing report with per-module cosine similarity and compression ratios.
    """
    cfg = config or CurumiConfig()
    before = model_footprint_stats(model)
    packed_linear: list[tuple[str, float]] = []
    packed_emb: list[tuple[str, float]] = []

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if _is_excluded(full_name, cfg.exclude_patterns):
                continue

            if cfg.pack_linear and isinstance(child, nn.Linear):
                if child.in_features >= cfg.min_linear_in_features and child.in_features % cfg.sh4_group_size == 0:
                    new_mod, cos = CurumiSH4Linear.from_linear(child, group_size=cfg.sh4_group_size, beta=cfg.sh4_beta)
                    setattr(parent, child_name, new_mod)
                    packed_linear.append((full_name, cos))
                    continue

            if cfg.pack_embeddings != "keep" and isinstance(child, nn.Embedding):
                if cfg.pack_embeddings == "sh4" and child.embedding_dim % cfg.sh4_group_size == 0:
                    new_mod, cos = CurumiSH4Embedding.from_embedding(child, group_size=cfg.sh4_group_size, beta=cfg.sh4_beta)
                    setattr(parent, child_name, new_mod)
                    packed_emb.append((full_name, cos))
                    continue
                if cfg.pack_embeddings == "hyppq" and child.embedding_dim % cfg.hyppq_subspaces == 0:
                    new_mod, cos = CurumiHypPQEmbedding.from_embedding(
                        child,
                        n_subspaces=cfg.hyppq_subspaces,
                        n_centroids=cfg.hyppq_centroids,
                        n_iter=cfg.hyppq_iters,
                        curvature=cfg.hyppq_curvature,
                    )
                    setattr(parent, child_name, new_mod)
                    packed_emb.append((full_name, cos))
                    continue

            _recurse(child, full_name)

    _recurse(model)
    after = model_footprint_stats(model)
    return {
        "before": before,
        "after": after,
        "element_compression_ratio": round(before["apparent_elements"] / max(1, after["apparent_elements"]), 3),
        "byte_compression_ratio": round(before["total_bytes"] / max(1, after["total_bytes"]), 3),
        "packed_linear_count": len(packed_linear),
        "packed_linear_mean_cos": round(sum(c for _, c in packed_linear) / max(1, len(packed_linear)), 5) if packed_linear else None,
        "packed_embedding_count": len(packed_emb),
        "packed_embedding_mean_cos": round(sum(c for _, c in packed_emb) / max(1, len(packed_emb)), 5) if packed_emb else None,
    }


def save_curumi_state(model: nn.Module, path: str | Path) -> Path:
    """Save packed Curumi model state_dict cleanly as a single contiguous .safetensors file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(out))
    return out


def load_curumi_state(model: nn.Module, path: str | Path, strict: bool = True) -> None:
    """Load a Curumi .safetensors checkpoint into an already-packed model architecture."""
    sd = load_file(str(path))
    model.load_state_dict(sd, strict=strict)
