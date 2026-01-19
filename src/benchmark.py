#!/usr/bin/env python3
"""
Benchmark script for measuring inference performance and GPU efficiency.

Usage:
    python benchmark.py
    python benchmark.py --prompts "What is AI?" "Explain GPUs"
    python benchmark.py --max-tokens 200 --output results.csv
"""

import argparse
from monitor import GpuMonitor
from inference import InferenceRunner

DEFAULT_PROMPTS = [
    "Write a short paragraph about artificial intelligence.",
    "What is machine learning?",
    "Explain quantum computing briefly.",
]

def run_benchmark(model_name: str, prompts: list, max_tokens: int, output_csv: str):
    runner = InferenceRunner(model_name=model_name)
    runner.load()

    print("\nStarting benchmark...")
    print("=" * 60)

    with GpuMonitor() as monitor:
        results = []
        for i, prompt in enumerate(prompts):
            print(f"\n[{i+1}/{len(prompts)}] {prompt[:50]}...")
            result = runner.generate(prompt, max_new_tokens=max_tokens)
            results.append(result)
            print(f"    Output tokens: {result.output_tokens}")
            print(f"    Tokens/sec: {result.tokens_per_sec}")

    summary = monitor.summary()
    total_tokens = sum(r.output_tokens for r in results)
    total_time = summary["duration_sec"]

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    print("\n-- Inference Metrics --")
    print(f"Total prompts: {len(prompts)}")
    print(f"Total output tokens: {total_tokens}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Throughput: {total_tokens / total_time:.1f} tokens/sec")

    print("\n-- GPU Metrics --")
    print(f"Avg utilization: {summary['avg_gpu_util']}%")
    print(f"Peak memory: {summary['peak_memory_gb']} GB")
    print(f"Temp range: {summary['temp_min_c']}-{summary['temp_max_c']}C")
    print(f"Avg estimated power: {summary['avg_power_w']}W")

    print("\n-- Efficiency --")
    tokens_per_watt = total_tokens / (summary['avg_power_w'] * total_time / 3600)
    print(f"Tokens per Watt-hour: {tokens_per_watt:.1f}")

    if output_csv:
        monitor.to_csv(output_csv)
        print(f"\nDetailed metrics saved to {output_csv}")

    return results, summary

def main():
    parser = argparse.ArgumentParser(description="Benchmark inference performance")
    parser.add_argument("--model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2", help="Model name")
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS, help="Prompts to run")
    parser.add_argument("--max-tokens", type=int, default=100, help="Max tokens per response")
    parser.add_argument("--output", type=str, default="gpu_metrics.csv", help="Output CSV path")
    args = parser.parse_args()

    run_benchmark(args.model, args.prompts, args.max_tokens, args.output)

if __name__ == "__main__":
    main()
