"""Curumi: Zero-training, zero-rank-loss Smooth Hyperbolic Disk Packing (SH4 + HypPQ-16)."""
from __future__ import annotations

from .geometry import hyperbolic_exp0, hyperbolic_log0, make_sh4_lut
from .hyppq import CurumiHypPQEmbedding, fit_hyppq
from .packer import CurumiConfig, load_curumi_state, model_footprint_stats, pack_model, save_curumi_state
from .sh4 import CurumiSH4Embedding, CurumiSH4Linear, pack_sh4, unpack_sh4

__all__ = [
    "__version__",
    "CurumiConfig",
    "CurumiSH4Linear",
    "CurumiSH4Embedding",
    "CurumiHypPQEmbedding",
    "make_sh4_lut",
    "hyperbolic_exp0",
    "hyperbolic_log0",
    "pack_sh4",
    "unpack_sh4",
    "fit_hyppq",
    "pack_model",
    "save_curumi_state",
    "load_curumi_state",
    "model_footprint_stats",
]
__version__ = "0.1.0"
