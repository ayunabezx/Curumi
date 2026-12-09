# Curumi

**Zero-training, zero-rank-loss Smooth Hyperbolic Disk Packing (`SH4` + `HypPQ-16`) for PyTorch models.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](pyproject.toml)

`Curumi` is a standalone, model-agnostic PyTorch library that compresses dense linear weights and large embedding/lookup tables **without retraining, without calibration datasets, and without low-rank SVD truncation**.

Instead of quantizing weights on a flat Euclidean grid ("uniform circle") or truncating singular values, `Curumi` maps parameters onto a **Smooth Hyperbolic Disk (Poincaré Ball $\mathbb{B}_c^d$)** where precision concentrates naturally near the origin while smoothly spanning heavy-tailed outliers.

---

## Key Features

- **Zero Training / Zero Calibration**: Deterministic, closed-form packing in ~1 second on a single GPU.
- **Zero Rank Loss (`SH4`)**: Preserves full matrix rank (`out_features × in_features`) by packing two 4-bit Smooth Hyperbolic geodesic indices per `uint8` byte with per-group BF16 scales (`group_size=64`).
- **Zero Row Loss (`HypPQ-16`)**: Compresses massive embedding or memory tables in the unit Poincaré ball $\mathbb{B}_1^D$ using subspace Product Quantization (`M=16, K=256`), achieving **25.6× byte compression** (vs BF16) while retaining 100% of rows.
- **Model-Agnostic Drop-In API**: Recursively converts any `torch.nn.Module` (`nn.Linear`, `nn.Embedding`) in-place via `pack_model(model, config)` with flexible `exclude_patterns`.
- **Safe Serialization**: Contiguous `.safetensors` export/load (`save_curumi_state`, `load_curumi_state`) with meta-device-safe lazy LUT caching.

---

## Installation

```bash
git clone https://github.com/<your-org>/curumi.git
cd curumi
pip install -e .
```

Requirements: Python 3.10+, `torch>=2.1.0`, `safetensors>=0.4.0`.

---

## Quickstart

### Python API

```python
import torch
from curumi import CurumiConfig, pack_model, save_curumi_state

# Any PyTorch nn.Module (Transformer, MLP, Vision, Audio, etc.)
model = build_your_model().eval()

cfg = CurumiConfig(
    sh4_beta=1.85,            # Curvature (1.0 for Gaussian, 1.85 for heavy-tailed weights)
    sh4_group_size=64,        # Per-group BF16 scale granularity
    pack_linear=True,         # Replace nn.Linear -> CurumiSH4Linear
    pack_embeddings="hyppq",  # "keep" | "sh4" | "hyppq"
    exclude_patterns=("token_emb", "lm_head"),
)

report = pack_model(model, cfg)
print(report)

# Save packed checkpoint as a single contiguous .safetensors file
save_curumi_state(model, "model_curumi.safetensors")
```

Run the included runnable example:

```bash
python examples/quickstart_pytorch.py
```

### CLI

```bash
# Run built-in zero-training SH4 + HypPQ-16 benchmark on a 12-layer Transformer
curumi bench --layers 12 --beta 1.85 --group-size 64

# Inspect apparent element count and byte footprint of any .safetensors file
curumi inspect model_curumi.safetensors
```

---

## Measured Benchmarks

Measured on a single **NVIDIA GeForce GTX 1080 (8 GB)** (`PyTorch 2.6.0+cu124`, zero training, zero calibration data).

### 1. SH4 Curvature $\beta$ Ablation ($4096 \times 4096$, `group_size=64`)

$\beta \to 0$ recovers standard uniform Euclidean INT4. Increasing $\beta$ bends quantization levels along the Smooth Hyperbolic Disk geodesic:

| Distribution | $\beta$ | Mode | Cosine Similarity | SQNR (dB) | RMSE | Pack + Unpack Time |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Heavy-Tail Student-$t$ ($\nu=4$)** | `0.01` | Uniform INT4 (baseline) | 0.988427 | 16.27 dB | 0.004344 | 51.6 ms |
| **Heavy-Tail Student-$t$ ($\nu=4$)** | `1.00` | Curumi SH4 | 0.992455 | 18.17 dB | 0.003491 | 51.4 ms |
| **Heavy-Tail Student-$t$ ($\nu=4$)** | **`1.85`** | **Curumi SH4 (default)** | **0.994107** | **19.29 dB (+3.02 dB)** | **0.003071 (-29.3%)** | **51.4 ms** |
| **Gaussian $\mathcal{N}(0, 1)$** | `0.01` | Uniform INT4 (baseline) | 0.994992 | 19.96 dB | 0.002010 | 171.5 ms |
| **Gaussian $\mathcal{N}(0, 1)$** | **`1.00`** | **Curumi SH4 (Gaussian opt.)** | **0.996010** | **20.97 dB (+1.01 dB)** | **0.001789 (-11.0%)** | **51.5 ms** |
| **Gaussian $\mathcal{N}(0, 1)$** | `1.85` | Curumi SH4 (default) | 0.994425 | 19.54 dB | 0.002109 | 51.5 ms |

### 2. End-to-End 12-Layer Transformer (`curumi bench --layers 12`)

- **Apparent Elements**: `182.452M` → `102.859M` (**1.774× reduction**)
- **Total Memory Footprint**: `696.00 MB` (FP32) → `196.19 MB` (**3.548× reduction**)
- **72 Linear Layers Mean Weight Cosine**: **`0.99330`**
- **End-to-End 12-Layer Forward Output Cosine**: **`0.97670`**
- **Total Packing Time**: **`1.346 sec`**

### 3. HypPQ-16 Table Compression (`65,536 × 256` BF16 Table)

- **Apparent Elements**: `16.78M` → `1.18M` (**14.22× reduction**, **0 rows deleted**)
- **Byte Footprint (vs BF16)**: `32.00 MB` → `1.25 MB` (**25.60× reduction**)
- **Fit Time**: **`0.77 sec`**

---

## Documentation

- **Detailed Technical Article (Japanese)**: [docs/CURUMI_TECHNICAL_ARTICLE.md](docs/CURUMI_TECHNICAL_ARTICLE.md)
- **Unit Tests**: `python -m unittest discover -s tests -v`

---

## License

Licensed under the [Apache License 2.0](LICENSE).
