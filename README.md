# l4-llm-serving-cost-bench

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/Target-NVIDIA%20L4%20%7C%20T4%20%7C%20A100-76b900.svg)](https://www.nvidia.com/)
[![Model](https://img.shields.io/badge/Model-Qwen2.5--7B--Instruct-58a6ff.svg)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

Practical **LLM serving cost & throughput benchmark** on cloud **NVIDIA L4** GPUs using **`Qwen/Qwen2.5-7B-Instruct`** (Apache-2.0, ungated). Quantifies the real dollar-per-million-token (`$/1M`) impact of moving from naive HuggingFace FP16 inference to **SDPA FlashAttention**, **dynamic batching**, optional **`torch.compile`**, and **4-bit NF4 quantization**.

![Qwen2.5-7B-Instruct Serving Cost & Throughput — NVIDIA L4](assets/cost_bench_l4.jpg)

---

## Highlights (`NVIDIA L4`, `22.0 GB VRAM`, `$0.70/hr`)

- **`33.16×` higher system throughput:** `16.4 tok/s` (Naive Eager FP16 `B=1`) → **`544.2 tok/s`** (`NF4 4-bit + SDPA, B=64`).
- **`97.0%` cloud serving cost reduction:** **`$11.85 → $0.36` per 1M output tokens** (`$1,185/mo → $36/mo` at `100M tokens/month`).
- **Interactive Pareto Sweet Spot (`NF4 4-bit, B=16`):** **`235.0 tok/s` (`14.32×`)**, **`$0.83 / 1M tok` (`93.0%` cheaper)**, **`5.98 GB` VRAM** (`58%` less than FP16 `B=1`), **AND faster per-user decode (`17.6 tok/s/user`) than FP16 `B=1` (`16.5 tok/s/user`)**.
- **Pure FP16 Option (`SDPA FP16, B=16`):** **`211.6 tok/s` (`12.89×`)** and **`$0.92 / 1M tok` (`92.2%` cheaper)** with zero quantization.
- **Coherent side-by-side quality** verified between `FP16 SDPA` and `4-bit NF4 SDPA`.

---

## Verified Benchmark Results (`NVIDIA L4`, `256→128` tokens, `$0.70/hr`)

| Configuration | Batch | TTFT (ms) | User Decode (tok/s) | System (tok/s) | Speedup | Peak VRAM (GB) | $/1M Tok | $/100M Tok/mo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Eager FP16 (B=1) | 1 | 99.0 | 16.5 | **16.4** | **1.00×** | 14.29 | **$11.85** | $1185 |
| SDPA FP16 (B=1) | 1 | 105.9 | 16.8 | **16.7** | **1.02×** | 14.29 | **$11.64** | $1164 |
| SDPA FP16 (B=4) | 4 | 297.8 | 15.9 | **61.7** | **3.76×** | 14.43 | **$3.15** | $315 |
| SDPA FP16 (B=8) | 8 | 609.7 | 15.6 | **117.0** | **7.13×** | 14.62 | **$1.66** | $166 |
| SDPA FP16 (B=16) | 16 | 1241.0 | 15.0 | **211.6** | **12.89×** | 15.00 | **$0.92** | $92 |
| NF4 4-bit (B=1) | 1 | 145.7 | 17.7 | **17.5** | **1.07×** | 5.36 | **$11.09** | $1109 |
| NF4 4-bit (B=8) | 8 | 755.1 | 17.5 | **127.5** | **7.77×** | 5.65 | **$1.52** | $152 |
| NF4 4-bit (B=16) | 16 | 1481.2 | 17.6 | **235.0** | **14.32×** | 5.98 | **$0.83** | $83 |
| NF4 4-bit (B=32) | 32 | 2876.0 | 15.6 | **371.8** | **22.66×** | 6.77 | **$0.52** | $52 |
| NF4 4-bit (B=64) | 64 | 5806.9 | 13.7 | **544.2** | **33.16×** | 8.35 | **$0.36** | $36 |

### Quality Sanity Check (Greedy Decode, 48 Tokens)

- **FP16 SDPA:** GPU kernel fusion combines multiple operations into a single kernel, reducing memory access overhead and increasing parallelism, which speeds up Large Language Model (LLM) inference on GPUs by optimizing the use of hardware resources. By minimizing the number of kernel launches
- **4-bit NF4 SDPA:** GPU kernel fusion combines multiple operations into a single kernel, reducing memory access overhead and improving utilization of the GPU's parallel processing capabilities, which accelerates LLM inference by minimizing data movement and maximizing computational efficiency. By fusing kernels, the GPU

---

## Engineering Takeaways

1. **Interactive Serving (`NF4 4-bit, B=16`):** Hits **`235.0 tok/s` (`$0.83/1M`)** using only **`5.98 GB` VRAM** while keeping per-user decode speed at **`17.6 tok/s/user`** — faster than unbatched FP16 (`16.5 tok/s/user`)!
2. **Offline / Async Batch Processing (`NF4 4-bit, B=64`):** Pushes throughput to **`544.2 tok/s` (`33.16×`)** at **`$0.36 / 1M` output tokens** (`8.35 GB` VRAM, leaving >13 GB free on a single L4 for larger KV caches or concurrent adapters).
3. **Why Static-Cache `torch.compile` Was Skipped:** On `PyTorch 2.14.1` + `transformers` static KV cache, `inductor` reports mutated KV-cache inputs (`84` instances) and requires `torch.compiler.cudagraph_mark_step_begin()` between `generate()` calls to avoid CUDAGraph output overwrites.

---

## Quickstart

### Option 1: 1-Click Google Colab (Recommended)
1. Upload [`l4_llm_cost_bench.ipynb`](l4_llm_cost_bench.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → L4 GPU**.
3. Click **Runtime → Run all** (~3–5 minutes including model download).

### Option 2: CLI (Linux / CUDA)
```bash
git clone https://github.com/coder12145/l4-llm-serving-cost-bench.git
cd l4-llm-serving-cost-bench
pip install -r requirements.txt
python bench_serving.py --model Qwen/Qwen2.5-7B-Instruct --prompt-tokens 256 --gen-tokens 128 --gpu-hourly-usd 0.70
```

Optional flags:
- `--gpu-hourly-usd` — Match your cloud provider's exact hourly rate (default: `0.70`).
- `--skip-compile` — Skip the `torch.compile` static-cache test for faster runs.
- `--skip-4bit` — Benchmark FP16 tiers only.

---

## Repository Layout

```text
l4-llm-serving-cost-bench/
├── assets/
│   └── cost_bench_l4.jpg
├── bench_serving.py
├── l4_llm_cost_bench.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

---

## License

Released under the [MIT License](LICENSE).
