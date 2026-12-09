"""Smooth Hyperbolic Disk (Poincaré Ball) geometric primitives for Curumi."""
from __future__ import annotations

import math
from typing import Optional

import torch


def make_sh4_lut(
    beta: float = 1.85,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the 16-level Smooth Hyperbolic Disk inverse lookup table in [-1, +1].

    Maps uniform geodesic coordinates u in linspace(-1, 1, 16) back to normalized
    weight coordinates via:
        w / s = arctanh(u * tanh(beta)) / (beta * c_norm)
    where beta > 0 controls radial curvature (beta -> 0 recovers uniform Euclidean INT4;
    larger beta concentrates precision densely near 0 while smoothly spanning outliers).
    """
    if beta <= 0.0:
        raise ValueError(f"Curvature beta must be strictly positive, got {beta}")
    u = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    tb = math.tanh(beta)
    levels = torch.atanh((u * tb).clamp(-0.99999, 0.99999)) / beta
    levels = levels / levels[-1].abs().clamp(min=1e-6)
    return levels.to(device=device, dtype=dtype)


def hyperbolic_exp0(v: torch.Tensor, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Exponential map at origin from Euclidean tangent space R^d to Poincaré ball B_c^d."""
    if c <= 0.0:
        raise ValueError(f"Curvature c must be strictly positive, got {c}")
    vf = v.float()
    sc = c ** 0.5
    norm = torch.linalg.vector_norm(vf, dim=-1, keepdim=True).clamp(min=eps)
    arg = (sc * norm).clamp(max=15.0)
    return (vf * (torch.tanh(arg) / arg)).to(v.dtype)


def hyperbolic_log0(u: torch.Tensor, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Logarithmic map at origin from Poincaré ball B_c^d back to Euclidean tangent space R^d."""
    if c <= 0.0:
        raise ValueError(f"Curvature c must be strictly positive, got {c}")
    uf = u.float()
    sc = c ** 0.5
    norm = torch.linalg.vector_norm(uf, dim=-1, keepdim=True).clamp(min=eps)
    arg = (sc * norm).clamp(max=1.0 - 1e-4)
    return (uf * (torch.atanh(arg) / arg)).to(u.dtype)
