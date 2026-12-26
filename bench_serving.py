"""Real-world LLM serving throughput, TTFT, VRAM, and $/1M-token cost benchmark on NVIDIA GPUs.

Default target: Qwen/Qwen2.5-7B-Instruct (Apache-2.0, ungated — no HuggingFace token required).
Compares:
  1. Naive HF Eager FP16 (B=1) baseline
  2. HF SDPA (FlashAttention) FP16 across batch sizes (B=1, 4, 8, 16) + optional torch.compile
  3. 4-bit NF4 Quantization (bitsandbytes) + SDPA across batch sizes (B=1, 8, 16, 32)
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ServingResult:
    label: str
    family: str  # "eager", "fp16_sdpa", "nf4_sdpa"
    batch_size: int
    ttft_ms: float
    total_ms: float
    peak_vram_gb: float
    sys_tok_s: float
    user_tok_s: float
    usd_per_1m: float
    monthly_100m_usd: float


def _build_fixed_inputs(
    tokenizer: AutoTokenizer,
    prompt_tokens: int,
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    seed_text = (
        "Explain how memory-bandwidth bottlenecks, L2 cache residency, kernel fusion, "
        "and weight quantization reduce cloud GPU inference costs for transformer language models. "
    )
    ids = tokenizer.encode(seed_text, add_special_tokens=False)
    if not ids:
        ids = [tokenizer.eos_token_id or 1]
    reps = (prompt_tokens // len(ids)) + 1
    row = (ids * reps)[:prompt_tokens]
    input_ids = torch.tensor([row] * batch_size, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


def _cuda_time_ms(fn) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end))


def _quality_sample(model, tokenizer: AutoTokenizer, device: str) -> str:
    prompt = "Explain why GPU kernel fusion improves LLM inference speed in 2 concise sentences."
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=48,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip().replace("\n", " ")


def _bench_config(
    model,
    tokenizer: AutoTokenizer,
    label: str,
    family: str,
    batch_size: int,
    prompt_tokens: int,
    gen_tokens: int,
    gpu_hourly_usd: float,
    device: str,
    extra_gen_kwargs: dict | None = None,
) -> ServingResult:
    input_ids, attention_mask = _build_fixed_inputs(tokenizer, prompt_tokens, batch_size, device)
    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if extra_gen_kwargs:
        gen_kwargs.update(extra_gen_kwargs)

    # Warmup
    with torch.inference_mode():
        model.generate(**gen_kwargs, max_new_tokens=24, min_new_tokens=24)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # TTFT (median of 3 runs)
    ttft_runs = []
    with torch.inference_mode():
        for _ in range(3):
            ttft_runs.append(
                _cuda_time_ms(lambda: model.generate(**gen_kwargs, max_new_tokens=1, min_new_tokens=1))
            )
    ttft_ms = statistics.median(ttft_runs)

    # Full generation (median of 3 runs)
    total_runs = []
    with torch.inference_mode():
        for _ in range(3):
            total_runs.append(
                _cuda_time_ms(
                    lambda: model.generate(**gen_kwargs, max_new_tokens=gen_tokens, min_new_tokens=gen_tokens)
                )
            )
    total_ms = statistics.median(total_runs)
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    sys_tok_s = (batch_size * gen_tokens) / (total_ms / 1000.0)
    decode_ms = max(total_ms - ttft_ms, 1e-3)
    user_tok_s = max(gen_tokens - 1, 1) / (decode_ms / 1000.0)
    usd_per_1m = (gpu_hourly_usd / 3600.0) * (1_000_000.0 / sys_tok_s)
    monthly_100m_usd = usd_per_1m * 100.0

    del input_ids, attention_mask
    torch.cuda.empty_cache()

    return ServingResult(
        label=label,
        family=family,
        batch_size=batch_size,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        peak_vram_gb=peak_vram_gb,
        sys_tok_s=sys_tok_s,
        user_tok_s=user_tok_s,
        usd_per_1m=usd_per_1m,
        monthly_100m_usd=monthly_100m_usd,
    )


def _cleanup_gpu() -> None:
    if hasattr(torch, "_dynamo"):
        try:
            torch._dynamo.reset()
        except Exception:
            pass
    gc.collect()
    torch.cuda.empty_cache()


def print_markdown_table(
    gpu_name: str,
    gpu_vram_gb: float,
    model_id: str,
    prompt_tokens: int,
    gen_tokens: int,
    gpu_hourly_usd: float,
    results: list[ServingResult],
    samples: dict[str, str],
) -> None:
    print("\n" + "=" * 100)
    print("READY-TO-PASTE GITHUB MARKDOWN TABLE")
    print("=" * 100)
    print(
        f"\n### `{model_id}` on `{gpu_name}` (`{gpu_vram_gb:.1f} GB VRAM`, "
        f"`{prompt_tokens}→{gen_tokens}` tokens, `${gpu_hourly_usd:.2f}/hr`)\n"
    )
    print(
        "| Configuration | Batch | TTFT (ms) | User Decode (tok/s) | System (tok/s) "
        "| Speedup | Peak VRAM (GB) | $/1M Tok | $/100M Tok/mo |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    base_tok_s = results[0].sys_tok_s if results else 1.0
    for r in results:
        spd = r.sys_tok_s / base_tok_s
        print(
            f"| {r.label} | {r.batch_size} | {r.ttft_ms:.1f} | {r.user_tok_s:.1f} "
            f"| **{r.sys_tok_s:.1f}** | **{spd:.2f}×** | {r.peak_vram_gb:.2f} "
            f"| **${r.usd_per_1m:.2f}** | ${r.monthly_100m_usd:.0f} |"
        )

    if samples:
        print("\n### Quality Sanity Check (Greedy Decode, 48 Tokens)\n")
        for tag, txt in samples.items():
            print(f"- **{tag}:** {txt}")
    print()


def plot_results(
    save_path: str,
    gpu_name: str,
    gpu_vram_gb: float,
    model_id: str,
    gpu_hourly_usd: float,
    results: list[ServingResult],
) -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    bg = "#0d1117"
    panel = "#161b22"
    fg = "#e6edf3"
    muted = "#8b949e"
    grid_c = "#21262d"
    color_map = {
        "eager": "#f85149",
        "fp16_sdpa": "#58a6ff",
        "nf4_sdpa": "#3fb950",
    }
    colors = [color_map.get(r.family, "#58a6ff") for r in results]
    labels = [r.label for r in results]
    x = np.arange(len(results))
    base_tok_s = results[0].sys_tok_s if results else 1.0

    plt.rcParams.update({
        "figure.facecolor": bg,
        "axes.facecolor": panel,
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": fg,
        "text.color": fg,
        "xtick.color": muted,
        "ytick.color": muted,
        "grid.color": grid_c,
        "font.size": 8.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=180)
    short_model = model_id.split("/")[-1]
    fig.suptitle(
        f"{short_model} Serving Cost & Throughput — {gpu_name} (${gpu_hourly_usd:.2f}/hr)",
        fontsize=14,
        fontweight="bold",
        color=fg,
        y=0.98,
    )

    # Panel 1: System Throughput (tok/s)
    ax = axes[0, 0]
    vals = [r.sys_tok_s for r in results]
    bars = ax.bar(x, vals, color=colors, width=0.62, zorder=3)
    for bar, val in zip(bars, vals):
        spd = val / base_tok_s
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(vals) * 0.02,
            f"{val:.0f}\n({spd:.1f}×)",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=fg,
            fontweight="bold",
        )
    ax.set_title("System Output Throughput (Higher is Better)", fontweight="bold", pad=10)
    ax.set_ylabel("Tokens / sec")
    ax.set_ylim(0, max(vals) * 1.24)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    ax.grid(axis="y", zorder=0)

    # Panel 2: Cost per 1M Output Tokens ($)
    ax = axes[0, 1]
    costs = [r.usd_per_1m for r in results]
    bars = ax.bar(x, costs, color=colors, width=0.62, zorder=3)
    for bar, c in zip(bars, costs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            c + max(costs) * 0.02,
            f"${c:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=fg,
            fontweight="bold",
        )
    ax.set_title("Serving Cost per 1M Output Tokens (Lower is Better)", fontweight="bold", pad=10)
    ax.set_ylabel("USD / 1M Output Tokens")
    ax.set_ylim(0, max(costs) * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    ax.grid(axis="y", zorder=0)

    # Panel 3: Peak VRAM vs GPU Ceiling
    ax = axes[1, 0]
    vrams = [r.peak_vram_gb for r in results]
    bars = ax.bar(x, vrams, color=colors, width=0.62, zorder=3)
    ax.axhline(gpu_vram_gb, color="#d29922", linestyle="--", linewidth=1.4, label=f"GPU Limit ({gpu_vram_gb:.1f} GB)", zorder=4)
    for bar, v in zip(bars, vrams):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.3,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=fg,
        )
    ax.set_title("Peak Allocated VRAM (GB)", fontweight="bold", pad=10)
    ax.set_ylabel("VRAM (GB)")
    ax.set_ylim(0, max(max(vrams) * 1.18, gpu_vram_gb * 1.08))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    ax.grid(axis="y", zorder=0)
    ax.legend(facecolor=panel, edgecolor="#30363d", fontsize=7.8)

    # Panel 4: Latency vs Throughput Pareto
    ax = axes[1, 1]
    for r, col in zip(results, colors):
        ax.scatter(r.sys_tok_s, r.user_tok_s, s=110, color=col, edgecolors=fg, linewidths=0.7, zorder=4)
        ax.annotate(
            f"{r.label}\n(${r.usd_per_1m:.2f}/1M)",
            (r.sys_tok_s, r.user_tok_s),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=6.6,
            color=fg,
        )
    ax.set_title("Throughput vs Per-User Decode Speed (Pareto)", fontweight="bold", pad=10)
    ax.set_xlabel("System Throughput (tok/s)")
    ax.set_ylabel("Per-User Decode Speed (tok/s)")
    ax.grid(True, zorder=0)

    # Legend patches
    from matplotlib.patches import Patch
    legend_items = [
        Patch(facecolor="#f85149", label="HF Eager FP16"),
        Patch(facecolor="#58a6ff", label="HF SDPA FP16"),
        Patch(facecolor="#3fb950", label="4-bit NF4 SDPA"),
    ]
    fig.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=3, facecolor=panel, edgecolor="#30363d", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(save_path, facecolor=bg)
    plt.close(fig)
    print(f"[PLOT] Saved 2x2 serving cost chart to {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Serving Cost & Throughput Benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.70)
    parser.add_argument("--save-plot", default="assets/cost_bench_l4.png")
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--skip-4bit", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this benchmark.")

    device = "cuda"
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    gpu_vram_gb = props.total_memory / (1024**3)
    print("=" * 92)
    print(f"GPU: {gpu_name} | VRAM: {gpu_vram_gb:.1f} GB | Model: {args.model} | Cost: ${args.gpu_hourly_usd:.2f}/hr")
    print("=" * 92)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results: list[ServingResult] = []
    samples: dict[str, str] = {}

    # Phase 1: Naive HF Eager FP16 Baseline (B=1)
    print("\n[1/3] Loading Naive HF Eager FP16 baseline...")
    model = None
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float16,
            attn_implementation="eager",
        ).to(device).eval()
        r = _bench_config(
            model, tokenizer, "Eager FP16 (B=1)", "eager", 1,
            args.prompt_tokens, args.gen_tokens, args.gpu_hourly_usd, device
        )
        results.append(r)
        print(f"  {r.label:<22} | {r.sys_tok_s:7.1f} tok/s | TTFT={r.ttft_ms:6.1f} ms | VRAM={r.peak_vram_gb:5.2f} GB | ${r.usd_per_1m:.2f}/1M")
    except torch.cuda.OutOfMemoryError:
        print("  [SKIP] Eager FP16 OOM on this GPU.")
    finally:
        if "model" in locals():
            del model
        _cleanup_gpu()

    # Phase 2: HF SDPA FP16 (B=1, 4, 8, 16) + optional torch.compile
    print("\n[2/3] Loading HF SDPA (FlashAttention) FP16...")
    model = None
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float16,
            attn_implementation="sdpa",
        ).to(device).eval()
        samples["FP16 SDPA"] = _quality_sample(model, tokenizer, device)

        for bs in [1, 4, 8, 16]:
            try:
                r = _bench_config(
                    model, tokenizer, f"SDPA FP16 (B={bs})", "fp16_sdpa", bs,
                    args.prompt_tokens, args.gen_tokens, args.gpu_hourly_usd, device
                )
                results.append(r)
                print(f"  {r.label:<22} | {r.sys_tok_s:7.1f} tok/s | TTFT={r.ttft_ms:6.1f} ms | VRAM={r.peak_vram_gb:5.2f} GB | ${r.usd_per_1m:.2f}/1M")
            except torch.cuda.OutOfMemoryError:
                print(f"  [OOM] SDPA FP16 (B={bs}) skipped.")
                _cleanup_gpu()

        if not args.skip_compile:
            try:
                print("  Testing SDPA FP16 + torch.compile (static cache, B=1)...")
                model.forward = torch.compile(model.forward, mode="reduce-overhead")
                r = _bench_config(
                    model, tokenizer, "SDPA+Compile (B=1)", "fp16_sdpa", 1,
                    args.prompt_tokens, args.gen_tokens, args.gpu_hourly_usd, device,
                    extra_gen_kwargs={"cache_implementation": "static"},
                )
                results.append(r)
                print(f"  {r.label:<22} | {r.sys_tok_s:7.1f} tok/s | TTFT={r.ttft_ms:6.1f} ms | VRAM={r.peak_vram_gb:5.2f} GB | ${r.usd_per_1m:.2f}/1M")
            except Exception as exc:
                print(f"  [SKIP] torch.compile static cache ({type(exc).__name__}: {exc})")
    except torch.cuda.OutOfMemoryError:
        print("  [SKIP] SDPA FP16 OOM on this GPU.")
    finally:
        if "model" in locals():
            del model
        _cleanup_gpu()

    # Phase 3: 4-bit NF4 Quantization (bitsandbytes) + SDPA
    if not args.skip_4bit:
        print("\n[3/3] Loading 4-bit NF4 (bitsandbytes) + SDPA...")
        model = None
        try:
            from transformers import BitsAndBytesConfig
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                quantization_config=bnb_cfg,
                device_map="auto",
                attn_implementation="sdpa",
            ).eval()
            samples["4-bit NF4 SDPA"] = _quality_sample(model, tokenizer, device)

            for bs in [1, 8, 16, 32, 64]:
                try:
                    r = _bench_config(
                        model, tokenizer, f"NF4 4-bit (B={bs})", "nf4_sdpa", bs,
                        args.prompt_tokens, args.gen_tokens, args.gpu_hourly_usd, device
                    )
                    results.append(r)
                    print(f"  {r.label:<22} | {r.sys_tok_s:7.1f} tok/s | TTFT={r.ttft_ms:6.1f} ms | VRAM={r.peak_vram_gb:5.2f} GB | ${r.usd_per_1m:.2f}/1M")
                except torch.cuda.OutOfMemoryError:
                    print(f"  [OOM] NF4 4-bit (B={bs}) skipped.")
                    _cleanup_gpu()
        except Exception as exc:
            print(f"  [SKIP] 4-bit NF4 unavailable ({type(exc).__name__}: {exc})")
        finally:
            if "model" in locals():
                del model
            _cleanup_gpu()

    if not results:
        raise RuntimeError("No benchmark configurations succeeded.")

    print_markdown_table(
        gpu_name, gpu_vram_gb, args.model,
        args.prompt_tokens, args.gen_tokens, args.gpu_hourly_usd,
        results, samples,
    )
    plot_results(args.save_plot, gpu_name, gpu_vram_gb, args.model, args.gpu_hourly_usd, results)


if __name__ == "__main__":
    main()
