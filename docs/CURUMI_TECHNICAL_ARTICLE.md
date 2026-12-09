# Curumi：再学習ゼロ・ランク削減ゼロの「平滑双曲円パッキング（SH4 ＋ HypPQ-16）」設計と実装

## 要旨

大規模ニューラルネットワークの軽量化手法は、大きく「低ランク分解（SVD・構造化枝刈り）」と「低ビット量子化（INT4・FP4・VQ）」に大別される。しかし、再学習（Fine-tuning / QAT）を伴わない完全な **Zero-Training（再学習ゼロ）** 環境では、低ランク分解は行列の特異値スペクトルを不可逆的に切断し、従来のユークリッド空間における一様量子化（「真円」グリッド）は重み分布の裾（外れ値）と原点付近の高密度領域を同時に高精度表現できないという根本的なジレンマを抱える。

本稿では、この課題を幾何学的アプローチによって解決する汎用・モデル非依存の OSS パッキング機構 **`Curumi`** を提案・解説する。`Curumi` は以下の 2 つの独立した双曲幾何プリミティブを組み合わせることで、**再学習ゼロ・キャリブレーションデータゼロ・ランク削減ゼロ** で重み行列および大規模埋め込みテーブルを高密度パッキングする。

1. **`SH4`（Smooth Hyperbolic 4-Bit Packing）**：重み行列を行列ランクを一切削らずに平滑双曲円（1 次元ポアンカレ測地線）へ写像し、16 段階の測地線コードを 2 個ずつ `uint8`（1 バイト）へ格納する。
2. **`HypPQ-16`（Hyperbolic Product Quantization）**：大規模埋め込みテーブルの行ベクトルを単位ポアンカレ球 $\mathbb{B}_1^D$ へ指数写像（$\exp_0^1$）した上で部分空間直積量子化（$M=16, K=256$）を行い、**行（エントリ）を 1 行も削除せずに** BF16 比で **25.6 倍** のバイト圧縮を達成する。

単一 GPU（NVIDIA GeForce GTX 1080）上での実測ベンチマークでは、学習済み重みに見られる裾の重い分布（Student-$t$, $\nu=4$）に対して、`SH4`（$\beta=1.85$）は一様 INT4 と比較して **SQNR +3.02 dB・RMSE -29.3%** の復元精度向上を達成し、12 層 Transformer（182.45M 要素）全体のゼロ学習パッキングを **1.35 秒** で完了した。

---

## 1. 背景：なぜ「再学習ゼロ」の軽量化は破綻しやすいのか

### 1.1 低ランク分解（ランク削減）の限界

重み行列 $W \in \mathbb{R}^{m \times n}$ を特異値分解 $W = U \Sigma V^\top$ によりランク $r < \min(m, n)$ に近似する手法は、見かけのパラメータ数を容易に削減できる。しかし、学習済みモデルの重み行列（特に Attention 射影や FFN 層）は高い有効ランク（Effective Rank）を持つことが多く、下位特異値を切り捨てると、再学習なしでは推論精度が急激に劣化する。すなわち「情報容量そのものを削る」アプローチは、再学習ゼロの要件と構造的に相性が悪い。

### 1.2 「真円（一様ユークリッド）」量子化の限界

一方、行列ランクを維持する量子化（INT4 等）において、区間 $[-1, 1]$ を等間隔に 16 分割する **一様量子化（Uniform Quantization）** には深刻な弱点がある。学習済みニューラルネットワークの重みは原点 $0$ 付近に極めて高密度に集中する一方、少数の重要な外れ値（Outlier）が裾に広く分布する（正規分布より尖度の高い、Student-$t$ 的・ラプラス的な分布）。

一様グリッドで最大絶対値 $s = \max |w|$ に合わせて正規化すると：
- 外れ値に合わせてダイナミックレンジを広げるため、**重みの大半が集中する原点付近の量子化ステップが粗くなる**。
- 逆にクリッピングで外れ値を切り落とすと、**活性化やアテンションの重要チャネルが破壊される**。

### 1.3 発想の転換：真円から「平滑双曲円」へ

`Curumi` の核心は、重み空間の計量（メトリック）を平坦なユークリッド空間から、負の定曲率を持つ **平滑双曲円（ポアンカレ円板 $\mathbb{B}_c^d$）** へ移す点にある。

ポアンカレ円板では、原点から境界 $\|u\| \to 1$ に近づくにつれて計量テンソル

$$g_u = \left(\frac{2}{1 - c\|u\|^2}\right)^2 I$$

が滑らかに発散する。したがって、双曲円板上で **測地線に沿って等間隔** に代表点を配置し、それをユークリッド空間へ逆写像すると：
- **原点付近（重みの大半が密集する領域）**：代表点が極めて密に配置され、微細な重み構造を高精度に保持する。
- **境界付近（外れ値領域）**：ステップ幅が滑らかに広がり、クリッピングによる情報切断なしに端点 $\pm 1$ までカバーする。
- **全空間で $C^\infty$ 級に滑らか**：区分線形量子化のような不連続点を持たず、解析的な閉形式（$\tanh$ / $\operatorname{arctanh}$）で高速に計算できる。

---

## 2. 数理設計

### 2.1 `SH4`（Smooth Hyperbolic 4-Bit Packing）

重み行列 $W \in \mathbb{R}^{O \times I}$ を入力次元方向にサイズ $G$（デフォルト $G=64$）のグループへ分割する。各グループ $g$ の最大絶対値スケールを

$$s_g = \max\left(\max_{j \in g} |W_{i,j}|,\; \varepsilon\right) \quad (\varepsilon = 10^{-6})$$

と定義し、正規化重み $\tilde{w} = \operatorname{clip}(W_{i,j} / s_g,\; -1,\; 1)$ を得る。

曲率パラメータ $\beta > 0$（デフォルト $\beta = 1.85$）に対し、平滑双曲円の 1 次元測地線座標 $u \in [-1, 1]$ を 16 等分した格子

$$u_k = -1 + \frac{2k}{15} \quad (k = 0, 1, \dots, 15)$$

から、逆写像（ルックアップテーブル $\text{LUT}_\beta \in \mathbb{R}^{16}$）を以下の閉形式で構築する：

$$\ell_k = \frac{\operatorname{arctanh}\!\big(u_k \tanh(\beta)\big)}{\beta}, \qquad \text{LUT}_\beta[k] = \frac{\ell_k}{|\ell_{15}|}$$

#### 重要な極限特性
- **$\beta \to 0^+$ の極限**：$\tanh(\beta) \approx \beta$ かつ $\operatorname{arctanh}(\beta u_k) \approx \beta u_k$ となるため、$\text{LUT}_\beta[k] \to u_k$ となり、**標準的な一様 INT4 量子化を厳密な特殊ケースとして内包する**。
- **$\beta > 0$ の増加**：原点付近の代表点密度が連続的に高まり、尖度の高い（重尾な）重み分布に対する量子化誤差（RMSE）と SQNR が劇的に改善する。

#### ビットパッキングとメモリ効率
各要素 $\tilde{w}$ に対し、最近傍の 4-bit コード $k^* = \arg\min_{k \in \{0,\dots,15\}} |\tilde{w} - \text{LUT}_\beta[k]|$ を割り当て、隣接する 2 要素 $(k_{2t}, k_{2t+1})$ を 1 バイトの `uint8` へパックする：

$$q_{i, t} = (k_{2t} \ \& \ \text{0x0F}) \;|\; (k_{2t+1} \ll 4)$$

スケール $s_g$ は `bfloat16` で保持するため、元行列 $O \times I$ に対する保存要素数・バイト数は以下の通りとなる（$G = 64$ の場合）：
- **見かけの保存要素数**：$O \times (I/2 + I/64) = 0.515625 \cdot OI$（約 **1.94 倍** の要素数削減）
- **バイト数（BF16 比）**：$O \times (I/2 \cdot 1 + I/64 \cdot 2) = 0.53125 \cdot OI$ バイト $\approx 4.25\text{ bit/weight}$（**3.76 倍** のメモリ削減、FP32 比で **7.53 倍**）
- **行列ランク**：復元後の重み $\hat{W}_{i,j} = \text{LUT}_\beta[k^*] \cdot s_g$ は完全なフルランク $O \times I$ を維持（**ランク削減ゼロ**）。

---

### 2.2 `HypPQ-16`（Hyperbolic Product Quantization）

語彙数やエントリ数が数万〜数百万に及ぶ埋め込みテーブル $E \in \mathbb{R}^{N \times D}$ では、4-bit 化（約 4 倍圧縮）でもなおメモリ支配的になるケースがある。`HypPQ-16` は、各行 $v_i \in \mathbb{R}^D$ を **1 行も削除せずに** 極限圧縮するための双曲直積量子化である。

#### Step 1：行スケール正規化と原点指数写像（$\exp_0^c$）
各行ベクトル $v_i \in \mathbb{R}^D$ を行単位の L2 ノルムスケール $r_i = \max(\|v_i\|_2, \varepsilon)$ で正規化し、曲率 $c > 0$（デフォルト $c=1.0$）のポアンカレ球 $\mathbb{B}_c^D$ へ指数写像する：

$$\tilde{v}_i = \frac{v_i}{r_i}, \qquad u_i = \exp_0^c(\tilde{v}_i) = \tanh\!\big(\sqrt{c}\|\tilde{v}_i\|_2\big)\frac{\tilde{v}_i}{\sqrt{c}\|\tilde{v}_i\|_2}$$

これにより全行ベクトルが単位ポアンカレ球の内部（$\|u_i\|_2 < 1/\sqrt{c}$）へ滑らかに写像される。

#### Step 2：部分空間直積量子化（$M=16, K=256$）
$u_i \in \mathbb{B}_c^D$ を $M$ 個の等幅部分空間（各次元 $d_s = D / M$、デフォルト $M=16$）に分割し、各部分空間 $m \in \{1, \dots, M\}$ 独立に $K=256$ 個の重心（`codebook` $\in \mathbb{R}^{M \times K \times d_s}$、BF16 保存）を K-Means で学習する。各行は $M$ 個の `uint8` インデックス $c_{i,m} \in \{0, \dots, 255\}$（計 16 バイト/行）と FP16 の行スケール $r_i$（2 バイト/行）のみを保持する。

#### Step 3：推論時のオンザフライ復元（対数写像 $\log_0^c$）
参照されたトークン／エントリ ID のみを取り出し、コードブックから $\hat{u}_i = \bigoplus_{m=1}^M \text{codebook}[m, c_{i,m}]$ を組み立て、対数写像でユークリッド空間へ戻して行スケールを乗じる：

$$\hat{v}_i = r_i \cdot \log_0^c(\hat{u}_i) = r_i \cdot \operatorname{arctanh}\!\big(\sqrt{c}\|\hat{u}_i\|_2\big)\frac{\hat{u}_i}{\sqrt{c}\|\hat{u}_i\|_2}$$

テーブル全体を展開する必要がなく、参照されたバッチ要素 $B \times L$ 行だけを $O(B \cdot L \cdot D)$ でオンザフライ復元できる。

---

## 3. `Curumi` システムアーキテクチャ

`Curumi` は特定のモデルアーキテクチャや学習フレームワークに一切依存しない独立した PyTorch パッケージとして設計されている。

```text
curumi/
├── curumi/
│   ├── __init__.py    # 公開 API の集約
│   ├── geometry.py    # make_sh4_lut / hyperbolic_exp0 / hyperbolic_log0
│   ├── sh4.py         # pack_sh4 / unpack_sh4 / CurumiSH4Linear / CurumiSH4Embedding
│   ├── hyppq.py       # fit_hyppq / CurumiHypPQEmbedding
│   ├── packer.py      # CurumiConfig / pack_model / save_curumi_state / load_curumi_state
│   └── cli.py         # CLI (`curumi bench`, `curumi inspect`)
├── examples/
│   └── quickstart_pytorch.py
├── tests/
│   └── test_curumi.py
└── docs/
    └── CURUMI_TECHNICAL_ARTICLE.md
```

### 3.1 設計上の実装工夫

1. **Meta-Device 安全な遅延 LUT キャッシュ**
   近年の分散ロードや `init_empty_weights()`（meta device 初期化）環境では、`register_buffer(..., persistent=False)` で登録した非永続バッファが実デバイス移行時にゼロ初期化されてしまう落とし穴がある。`CurumiSH4Linear` および `CurumiSH4Embedding` は LUT をバッファとして登録せず、通常の Python 属性 `self._lut_cache` として初回 `forward` 時に `(device, dtype)` に応じて解析的に遅延生成・キャッシュすることで、meta device 初期化下でも 100% 安全に動作する。
2. **チャンク化パッキングによる低ピーク VRAM**
   `pack_sh4` は出力行を `chunk_rows=4096` 単位で処理するため、大規模な射影層をパッキングする際も中間テンソルによる OOM（Out-Of-Memory）を回避する。
3. **`.safetensors` 連続メモリ保証とビット完全再現**
   `save_curumi_state` はすべてのパラメータ・バッファを `.detach().cpu().contiguous()` に正規化して単一 `.safetensors` ファイルへ書き出す。`load_curumi_state` による再読込後の出力は、単体テストにおいてビット完全一致（`torch.equal`）が検証されている。
4. **柔軟な除外制御（`exclude_patterns`）**
   言語モデルの入力埋め込み（`token_emb`）や最終出力ヘッド（`lm_head`）など、高精度を維持したいモジュールを部分文字列パターンで簡潔に除外でき、残りの全層を再帰的に一括置換できる。

---

## 4. 実測ベンチマーク

すべてのベンチマークは **NVIDIA GeForce GTX 1080 (8 GB)**（Python 3.12 / PyTorch 2.6.0+cu124）上で、再学習ゼロ・キャリブレーションデータゼロの条件で実測した。

### 4.1 曲率 $\beta$ アブレーション（$4096 \times 4096$ 行列、`group_size=64`）

標準正規分布 $\mathcal{N}(0, 1)$ および学習済みモデルの重みに見られる外れ値を含む重尾分布 Student-$t$（自由度 $\nu=4$）に対し、曲率 $\beta \in \{0.01, 0.50, 1.00, 1.50, 1.85, 2.20, 2.60\}$ を掃引した結果を以下に示す（$\beta = 0.01$ が一様 INT4 に相当）。

#### (A) 重尾分布 Student-$t$（$\nu = 4$：学習済み Transformer 重みモデル）

| 曲率 $\beta$ | 相当手法 | Cosine 類似度 | SQNR (dB) | RMSE | Pack + Unpack 時間 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0.01` | 一様 INT4（ベースライン） | 0.988427 | 16.27 dB | 0.004344 | 51.6 ms |
| `0.50` | Curumi SH4 | 0.989866 | 16.86 dB | 0.004058 | 51.5 ms |
| `1.00` | Curumi SH4 | 0.992455 | 18.17 dB | 0.003491 | 51.4 ms |
| `1.50` | Curumi SH4 | 0.994052 | 19.23 dB | 0.003090 | 55.0 ms |
| **`1.85`** | **Curumi SH4（デフォルト）** | **0.994107** | **19.29 dB (+3.02 dB)** | **0.003071 (-29.3%)** | **51.4 ms** |
| `2.20` | Curumi SH4 | 0.993133 | 18.63 dB | 0.003310 | 51.5 ms |
| `2.60` | Curumi SH4 | 0.990698 | 17.32 dB | 0.003849 | 51.6 ms |

#### (B) ガウス分布 $\mathcal{N}(0, 1)$

| 曲率 $\beta$ | 相当手法 | Cosine 類似度 | SQNR (dB) | RMSE | Pack + Unpack 時間 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0.01` | 一様 INT4（ベースライン） | 0.994992 | 19.96 dB | 0.002010 | 171.5 ms |
| `0.50` | Curumi SH4 | 0.995409 | 20.34 dB | 0.001923 | 81.8 ms |
| **`1.00`** | **Curumi SH4（ガウス最適）** | **0.996010** | **20.97 dB (+1.01 dB)** | **0.001789 (-11.0%)** | **51.5 ms** |
| `1.50` | Curumi SH4 | 0.995725 | 20.68 dB | 0.001849 | 55.0 ms |
| `1.85` | Curumi SH4（デフォルト） | 0.994425 | 19.54 dB | 0.002109 | 51.5 ms |
| `2.20` | Curumi SH4 | 0.991743 | 17.84 dB | 0.002565 | 51.6 ms |
| `2.60` | Curumi SH4 | 0.986746 | 15.79 dB | 0.003245 | 51.6 ms |

#### 考察：曲率 $\beta$ の選定指針
- **重尾分布（学習済みモデルの実運用重み）** では $\beta = 1.85$ で SQNR が最大化し、一様 INT4 比 **+3.02 dB（RMSE 29.3% 削減）** という明確な優位性を示した。
- **ガウス分布に近い重み**（初期化直後や強い Weight Decay をかけた層など）では $\beta = 1.00$ が最適（一様 INT4 比 **+1.01 dB**）となる。
- `Curumi` は曲率 $\beta$ をハイパーパラメータとして単一スカラーで連続制御できるため、対象モデルの尖度に応じて最適な幾何へ即座に合わせ込むことができる。

### 4.2 12 層 Transformer エンドツーエンド評価（`curumi bench --layers 12`）

| 指標 | パッキング前（FP32） | Curumi パッキング後 | 変化・圧縮率 |
| :--- | :---: | :---: | :---: |
| 見かけの保存要素数 | 182.452M | **102.859M** | **1.774× 削減** |
| 合計メモリフットプリント | 696.00 MB | **196.19 MB** | **3.548× 削減** |
| 置換済み Linear 層数 | — | 72 層（平均 cos `0.99330`） | ランク削減ゼロ |
| 12 層順伝播出力 Cosine 類似度 | 1.00000 | **`0.97670`** | 再学習ゼロ |
| パッキング所要時間 | — | **`1.346 秒`** | GTX 1080 単機 |

### 4.3 `HypPQ-16` 大規模テーブル圧縮（$65,536 \times 256$ BF16 テーブル）

| 指標 | 元テーブル（BF16） | `CurumiHypPQEmbedding` | 圧縮率 |
| :--- | :---: | :---: | :---: |
| 行数（エントリ数） | 65,536 行 | **65,536 行（削除 0 行）** | **100% 保持** |
| 見かけの保存要素数 | 16.78M | **1.18M** | **14.22× 削減** |
| バイト数 | 32.00 MB | **1.25 MB** | **25.60× 削減** |
| K-Means フィット時間 | — | **`0.77 秒`** | GTX 1080 単機 |

---

## 5. 導入ガイド

### 5.1 インストールと最小コード

```bash
pip install -e .
```

```python
from curumi import CurumiConfig, pack_model, save_curumi_state, load_curumi_state

cfg = CurumiConfig(
    sh4_beta=1.85,
    sh4_group_size=64,
    hyppq_subspaces=16,
    hyppq_centroids=256,
    hyppq_iters=12,
    pack_linear=True,
    pack_embeddings="hyppq",          # "keep" | "sh4" | "hyppq"
    exclude_patterns=("embed_tokens", "lm_head"),
)

report = pack_model(model, cfg)
save_curumi_state(model, "packed.safetensors")
```

### 5.2 CLI による検査とベンチマーク

```bash
# 汎用 Transformer でのパッキング性能を即時計測
curumi bench --layers 12 --beta 1.85

# 任意の .safetensors ファイルの見かけ要素数・dtype 内訳・容量を検査
curumi inspect packed.safetensors
```

---

## 6. トレードオフと今後の展望

### 現在のトレードオフ
1. **オンザフライ復元コスト**：現在の参照実装は純粋な PyTorch 演算（ビットシフト＋LUT 参照）で重みを復元してから `F.linear` を実行する。メモリ帯域幅が律速となるバッチサイズ小の推論では有利だが、大バッチ行列積では復元テンソルの一時確保がオーバーヘッドになり得る。
2. **次元の割り切り制約**：`SH4` は `in_features % group_size == 0`、`HypPQ-16` は `embedding_dim % n_subspaces == 0` を要求する（該当しない小規模層は `pack_model` が自動的にスキップして安全に元の層を維持する）。

### 今後のロードマップ
- **Fused Triton / CUDA カーネル**：`uint8` 荷解きと LUT 参照を GEMM レジスタ内で融合（Fused Dequant-MatMul）し、推論スループットをさらに高速化。
- **層別自動曲率推定（Auto-$\beta$）**：各重み行列の超過尖度（Excess Kurtosis）から最適な曲率 $\beta^*$ を閉形式で自動決定する機能の追加。
- **勾配透過（STE）サポート**：必要に応じた軽量ファインチューニング（QAT / LoRA 併用）への拡張。

---

## 7. まとめ

`Curumi` は、「再学習コストを払わずに、かつ行列のランクや埋め込みテーブルの行を一切切り捨てずにモデルを軽量化する」という実務上の難題に対し、**平滑双曲円（ポアンカレ円板）** という統一的な幾何学基盤から明快な解答を与える OSS ライブラリである。既存の任意の PyTorch モデルに対して数行のコードで導入でき、単一 GPU・数秒の計算でフルランク 4-bit パッキング（`SH4`）と 25 倍超のテーブル圧縮（`HypPQ-16`）を両立できる。
