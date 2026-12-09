"""Minimal PyTorch quickstart for Curumi (SH4 + HypPQ-16) zero-training packing."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from curumi import CurumiConfig, load_curumi_state, pack_model, save_curumi_state


class SimpleTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 512, d_ff: int = 2048) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.o_proj(self.q_proj(x) + self.v_proj(x))
        return x + h + self.down_proj(F.silu(self.up_proj(x)))


class SimpleModel(nn.Module):
    def __init__(self, n_layers: int = 4) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(16384, 512)
        self.aux_table = nn.Embedding(32768, 128)
        self.layers = nn.ModuleList([SimpleTransformerBlock() for _ in range(n_layers)])
        self.lm_head = nn.Linear(512, 16384, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    model = SimpleModel(n_layers=4).to(device).eval()
    ids = torch.randint(0, 16384, (2, 16), device=device)

    with torch.no_grad():
        ref_logits = model(ids).clone()

    # Keep token_emb and lm_head in full precision; pack Transformer linears (SH4) and aux_table (HypPQ-16)
    cfg = CurumiConfig(
        sh4_beta=1.85,
        sh4_group_size=64,
        hyppq_subspaces=16,
        hyppq_centroids=256,
        hyppq_iters=12,
        pack_linear=True,
        pack_embeddings="hyppq",
        exclude_patterns=("token_emb", "lm_head"),
    )
    report = pack_model(model, cfg)

    with torch.no_grad():
        packed_logits = model(ids)
        cos = float(F.cosine_similarity(ref_logits.flatten(), packed_logits.flatten(), dim=0).item())

    print("=== Curumi Packing Report ===")
    print(json.dumps(report, indent=2))
    print(f"Forward logits cosine similarity: {cos:.5f}")

    # Verify lossless .safetensors checkpoint round-trip
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "simple_model_curumi.safetensors"
        save_curumi_state(model, ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024 ** 2)
        print(f"Saved packed safetensors checkpoint: {size_mb:.2f} MB")

        restored = SimpleModel(n_layers=4).to(device).eval()
        pack_model(restored, cfg)
        load_curumi_state(restored, ckpt_path)
        with torch.no_grad():
            restored_logits = restored(ids)
        assert torch.equal(packed_logits, restored_logits), "Round-trip mismatch!"
        print("Bit-exact safetensors round-trip verified.")


if __name__ == "__main__":
    main()
