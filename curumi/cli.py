"""Command-line interface for Curumi (`curumi bench`, `curumi inspect`)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from .packer import CurumiConfig, model_footprint_stats, pack_model


def _cmd_inspect(args: argparse.Namespace) -> None:
    p = Path(args.path)
    tot_elems = tot_bytes = 0
    by_dtype: dict[str, int] = {}
    with safe_open(str(p), framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            n = t.numel()
            tot_elems += n
            tot_bytes += n * t.element_size()
            dt = str(t.dtype)
            by_dtype[dt] = by_dtype.get(dt, 0) + n
    print(json.dumps({
        "file": str(p),
        "apparent_elements": tot_elems,
        "apparent_millions": round(tot_elems / 1e6, 3),
        "total_mb": round(tot_bytes / (1024 ** 2), 2),
        "by_dtype": by_dtype,
    }, indent=2))


def _cmd_bench(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(42)

    class DemoTransformerBlock(nn.Module):
        def __init__(self, d: int = 1024, d_ff: int = 4096):
            super().__init__()
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d // 4, bias=False)
            self.v = nn.Linear(d, d // 4, bias=False)
            self.o = nn.Linear(d, d, bias=False)
            self.fc = nn.Linear(d, d_ff, bias=False)
            self.proj = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.proj(torch.relu(self.fc(x))) + self.o(self.q(x))

    class DemoModel(nn.Module):
        def __init__(self, n_layers: int = 6):
            super().__init__()
            self.emb = nn.Embedding(32768, 1024)
            self.mem = nn.Embedding(65536, 256)
            self.blocks = nn.ModuleList([DemoTransformerBlock() for _ in range(n_layers)])

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.emb(ids)
            for b in self.blocks:
                x = b(x)
            return x

    model = DemoModel(n_layers=args.layers).to(device).eval()
    ids = torch.randint(0, 32768, (2, 32), device=device)
    with torch.no_grad():
        ref_out = model(ids).clone()

    t0 = time.perf_counter()
    cfg = CurumiConfig(
        sh4_beta=args.beta,
        sh4_group_size=args.group_size,
        pack_embeddings="hyppq",
        exclude_patterns=("emb",),
    )
    rep = pack_model(model, cfg)
    dt = time.perf_counter() - t0

    with torch.no_grad():
        new_out = model(ids)
        out_cos = float(torch.nn.functional.cosine_similarity(ref_out.flatten(1), new_out.flatten(1), dim=-1).mean().item())

    rep["device"] = str(device)
    rep["pack_time_sec"] = round(dt, 3)
    rep["forward_output_cosine"] = round(out_cos, 5)
    print(json.dumps(rep, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="curumi", description="Curumi Smooth Hyperbolic Disk Packing CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect apparent parameter count and byte footprint of a .safetensors file")
    p_ins.add_argument("path", type=str)
    p_ins.set_defaults(func=_cmd_inspect)

    p_b = sub.add_parser("bench", help="Run a standalone zero-training SH4 + HypPQ-16 benchmark")
    p_b.add_argument("--layers", type=int, default=6)
    p_b.add_argument("--beta", type=float, default=1.85)
    p_b.add_argument("--group-size", type=int, default=64)
    p_b.add_argument("--cpu", action="store_true")
    p_b.set_defaults(func=_cmd_bench)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
