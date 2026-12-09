"""Comprehensive unit tests for Curumi (SH4 + HypPQ-16)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from curumi import (
    CurumiConfig,
    CurumiHypPQEmbedding,
    CurumiSH4Embedding,
    CurumiSH4Linear,
    fit_hyppq,
    hyperbolic_exp0,
    hyperbolic_log0,
    load_curumi_state,
    make_sh4_lut,
    model_footprint_stats,
    pack_model,
    pack_sh4,
    save_curumi_state,
    unpack_sh4,
)


class TestCurumiGeometry(unittest.TestCase):
    def test_sh4_lut_properties(self) -> None:
        lut = make_sh4_lut(beta=1.85)
        self.assertEqual(lut.shape, (16,))
        self.assertEqual(lut.dtype, torch.float32)
        self.assertAlmostEqual(float(lut[0]), -1.0, places=5)
        self.assertAlmostEqual(float(lut[-1]), 1.0, places=5)
        # Strictly increasing and symmetric around 0
        diffs = lut[1:] - lut[:-1]
        self.assertTrue(bool((diffs > 0).all()))
        self.assertTrue(torch.allclose(lut, -torch.flip(lut, dims=[0]), atol=1e-5))
        # Denser near 0 than at boundaries (hyperbolic curvature)
        center_gap = float(lut[8] - lut[7])
        edge_gap = float(lut[15] - lut[14])
        self.assertLess(center_gap, edge_gap)

    def test_sh4_lut_invalid_beta(self) -> None:
        with self.assertRaises(ValueError):
            make_sh4_lut(beta=0.0)
        with self.assertRaises(ValueError):
            make_sh4_lut(beta=-1.0)

    def test_poincare_exp0_log0_roundtrip(self) -> None:
        torch.manual_seed(0)
        # Unit-scale tangent vectors (||v|| ~ 1.0, as produced after row-scale normalization)
        v = F.normalize(torch.randn(64, 128), dim=-1) * torch.rand(64, 1) * 2.0
        u = hyperbolic_exp0(v, c=1.0)
        # Must remain strictly inside the unit Poincare ball
        norms = torch.linalg.vector_norm(u, dim=-1)
        self.assertTrue(bool((norms < 1.0).all()))
        v_rec = hyperbolic_log0(u, c=1.0)
        max_err = float((v - v_rec).abs().max().item())
        self.assertLess(max_err, 1e-4)


class TestCurumiSH4(unittest.TestCase):
    def test_pack_unpack_accuracy(self) -> None:
        torch.manual_seed(1)
        w = torch.randn(128, 256) * 0.05
        packed, scales, cos_packed = pack_sh4(w, group_size=64, beta=1.85)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape, (128, 128))
        self.assertEqual(scales.dtype, torch.bfloat16)
        self.assertEqual(scales.shape, (128, 4))
        self.assertGreater(cos_packed, 0.992)

        w_rec = unpack_sh4(packed, scales, group_size=64, beta=1.85)
        self.assertEqual(w_rec.shape, w.shape)
        cos = float(F.cosine_similarity(w.flatten(), w_rec.flatten(), dim=0).item())
        self.assertGreater(cos, 0.992)

    def test_sh4_linear_dropin(self) -> None:
        torch.manual_seed(2)
        lin = nn.Linear(256, 128, bias=True)
        sh4_lin, cos = CurumiSH4Linear.from_linear(lin, group_size=64, beta=1.85)
        self.assertGreater(cos, 0.992)

        x = torch.randn(4, 16, 256)
        y_ref = lin(x)
        y_new = sh4_lin(x)
        self.assertEqual(y_new.shape, y_ref.shape)
        out_cos = float(F.cosine_similarity(y_ref.flatten(), y_new.flatten(), dim=0).item())
        self.assertGreater(out_cos, 0.99)

        # Element count shrinks by nearly 2x (2 weights per uint8 + 1 scale per 64 weights)
        orig_elems = sum(t.numel() for t in lin.state_dict().values())
        pack_elems = sum(t.numel() for t in sh4_lin.state_dict().values())
        self.assertLess(pack_elems, orig_elems * 0.55)

    def test_sh4_embedding_dropin(self) -> None:
        torch.manual_seed(3)
        emb = nn.Embedding(512, 128)
        sh4_emb, cos = CurumiSH4Embedding.from_embedding(emb, group_size=64, beta=1.85)
        self.assertGreater(cos, 0.992)

        idx = torch.randint(0, 512, (2, 10))
        y_ref = emb(idx)
        y_new = sh4_emb(idx)
        self.assertEqual(y_new.shape, y_ref.shape)
        out_cos = float(F.cosine_similarity(y_ref.flatten(), y_new.flatten(), dim=0).item())
        self.assertGreater(out_cos, 0.99)


class TestCurumiHypPQ(unittest.TestCase):
    def test_hyppq_embedding_zero_row_loss(self) -> None:
        torch.manual_seed(4)
        # Low-entropy structured embedding table to reflect real semantic tables
        basis = torch.randn(32, 64)
        coeffs = torch.randn(1024, 32)
        emb = nn.Embedding(1024, 64)
        with torch.no_grad():
            emb.weight.copy_(coeffs @ basis * 0.1)

        pq_emb, cos = CurumiHypPQEmbedding.from_embedding(
            emb, n_subspaces=16, n_centroids=256, n_iter=12, curvature=1.0
        )
        # Zero rows dropped
        self.assertEqual(pq_emb.num_embeddings, 1024)
        self.assertEqual(pq_emb.embedding_dim, 64)
        self.assertEqual(pq_emb.codes.shape, (1024, 16))
        self.assertEqual(pq_emb.codes.dtype, torch.uint8)
        self.assertGreater(cos, 0.95)

        idx = torch.randint(0, 1024, (4, 8))
        y_ref = emb(idx)
        y_new = pq_emb(idx)
        self.assertEqual(y_new.shape, y_ref.shape)
        out_cos = float(F.cosine_similarity(y_ref.flatten(), y_new.flatten(), dim=0).item())
        self.assertGreater(out_cos, 0.95)


class TestCurumiPackerAndSerialization(unittest.TestCase):
    def test_pack_model_and_safetensors_roundtrip(self) -> None:
        torch.manual_seed(5)

        class TinyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tok_emb = nn.Embedding(256, 128)
                self.mem_emb = nn.Embedding(512, 64)
                self.fc1 = nn.Linear(128, 256, bias=False)
                self.fc2 = nn.Linear(256, 128, bias=True)
                self.head = nn.Linear(128, 256, bias=False)

            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                x = self.tok_emb(ids)
                x = self.fc2(F.gelu(self.fc1(x)))
                return self.head(x)

        model = TinyNet().eval()
        ids = torch.randint(0, 256, (2, 8))
        with torch.no_grad():
            ref_out = model(ids).clone()

        cfg = CurumiConfig(
            sh4_beta=1.85,
            sh4_group_size=64,
            hyppq_subspaces=16,
            hyppq_centroids=64,
            hyppq_iters=8,
            pack_linear=True,
            pack_embeddings="hyppq",
            exclude_patterns=("tok_emb", "head"),
        )
        report = pack_model(model, cfg)

        # Excluded layers remain untouched
        self.assertIsInstance(model.tok_emb, nn.Embedding)
        self.assertIsInstance(model.head, nn.Linear)
        # Included layers are packed
        self.assertIsInstance(model.fc1, CurumiSH4Linear)
        self.assertIsInstance(model.fc2, CurumiSH4Linear)
        self.assertIsInstance(model.mem_emb, CurumiHypPQEmbedding)
        self.assertEqual(report["packed_linear_count"], 2)
        self.assertEqual(report["packed_embedding_count"], 1)
        self.assertGreater(report["byte_compression_ratio"], 1.3)

        with torch.no_grad():
            packed_out = model(ids)
            cos = float(F.cosine_similarity(ref_out.flatten(), packed_out.flatten(), dim=0).item())
            self.assertGreater(cos, 0.98)

        # Round-trip save/load via safetensors
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "packed.safetensors"
            save_curumi_state(model, ckpt)
            self.assertTrue(ckpt.exists())

            model2 = TinyNet().eval()
            pack_model(model2, cfg)
            load_curumi_state(model2, ckpt, strict=True)
            with torch.no_grad():
                reloaded_out = model2(ids)
            self.assertTrue(torch.equal(packed_out, reloaded_out))

            stats = model_footprint_stats(model2)
            self.assertEqual(stats["apparent_elements"], report["after"]["apparent_elements"])


if __name__ == "__main__":
    unittest.main()
