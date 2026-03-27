"""Latency benchmarking for LSD-Detector ONNX model.

Measures p50, p95, p99 inference latency at various sequence lengths.
Target: p95 < 100ms, p99 < 160ms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def benchmark_latency(
    model_path: str,
    num_warmup: int = 10,
    num_iterations: int = 200,
    seq_lengths: list[int] | None = None,
) -> dict[int, dict[str, float]]:
    """Benchmark inference latency at various sequence lengths.

    Args:
        model_path: Path to ONNX model file.
        num_warmup: Number of warmup iterations.
        num_iterations: Number of timed iterations.
        seq_lengths: Sequence lengths to test.

    Returns:
        {seq_len: {"p50_ms": ..., "p95_ms": ..., "p99_ms": ..., "mean_ms": ..., "min_ms": ..., "max_ms": ...}}
    """
    import onnxruntime as ort

    if seq_lengths is None:
        seq_lengths = [32, 64, 96, 128]

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    results = {}

    for seq_len in seq_lengths:
        # Generate random input
        input_ids = np.random.randint(1, 49000, size=(1, seq_len)).astype(np.int64)

        # Warmup
        for _ in range(num_warmup):
            session.run(None, {"input_ids": input_ids})

        # Timed runs
        latencies = []
        for _ in range(num_iterations):
            start = time.perf_counter()
            session.run(None, {"input_ids": input_ids})
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)

        latencies = np.array(latencies)
        results[seq_len] = {
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "mean_ms": float(np.mean(latencies)),
            "min_ms": float(np.min(latencies)),
            "max_ms": float(np.max(latencies)),
            "std_ms": float(np.std(latencies)),
        }

    return results


def benchmark_throughput(
    model_path: str,
    seq_length: int = 128,
    duration_seconds: float = 10.0,
) -> dict[str, float]:
    """Measure sustained throughput (requests per second).

    Args:
        model_path: Path to ONNX model file.
        seq_length: Sequence length for test.
        duration_seconds: How long to run the test.

    Returns:
        {"requests_per_second": ..., "total_requests": ..., "duration_s": ...}
    """
    import onnxruntime as ort

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_ids = np.random.randint(1, 49000, size=(1, seq_length)).astype(np.int64)

    # Warmup
    for _ in range(10):
        session.run(None, {"input_ids": input_ids})

    count = 0
    start = time.perf_counter()
    while time.perf_counter() - start < duration_seconds:
        session.run(None, {"input_ids": input_ids})
        count += 1
    elapsed = time.perf_counter() - start

    return {
        "requests_per_second": count / elapsed,
        "total_requests": count,
        "duration_s": elapsed,
    }


def benchmark_memory(model_path: str) -> dict[str, float]:
    """Measure peak memory usage during inference.

    Returns:
        {"model_size_mb": ..., "peak_rss_mb": ..., "session_memory_mb": ...}
    """
    import os
    import psutil

    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss / (1024 * 1024)

    import onnxruntime as ort
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    rss_after_load = process.memory_info().rss / (1024 * 1024)

    # Run a few inferences
    input_ids = np.random.randint(1, 49000, size=(1, 128)).astype(np.int64)
    for _ in range(10):
        session.run(None, {"input_ids": input_ids})

    rss_after_inference = process.memory_info().rss / (1024 * 1024)
    model_size = Path(model_path).stat().st_size / (1024 * 1024)

    return {
        "model_size_mb": model_size,
        "session_memory_mb": rss_after_load - rss_before,
        "peak_rss_mb": rss_after_inference,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark LSD-Detector latency")
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", default=None, help="Save results to JSON")
    args = parser.parse_args()

    print("=" * 60)
    print("LSD-Detector Latency Benchmark")
    print("=" * 60)

    # Latency
    print("\n--- Latency (ms) ---")
    latency_results = benchmark_latency(
        args.model, args.warmup, args.iterations
    )
    for seq_len, metrics in latency_results.items():
        status = "PASS" if metrics["p99_ms"] < 160 else "FAIL"
        print(f"  seq_len={seq_len:3d}: "
              f"p50={metrics['p50_ms']:6.1f}  "
              f"p95={metrics['p95_ms']:6.1f}  "
              f"p99={metrics['p99_ms']:6.1f}  "
              f"mean={metrics['mean_ms']:6.1f}  [{status}]")

    # Throughput
    print("\n--- Throughput ---")
    throughput = benchmark_throughput(args.model)
    print(f"  {throughput['requests_per_second']:.1f} requests/second "
          f"({throughput['total_requests']} in {throughput['duration_s']:.1f}s)")

    # Memory
    print("\n--- Memory ---")
    memory = benchmark_memory(args.model)
    print(f"  Model size: {memory['model_size_mb']:.1f} MB")
    print(f"  Session memory: {memory['session_memory_mb']:.1f} MB")
    print(f"  Peak RSS: {memory['peak_rss_mb']:.1f} MB")

    # Save results
    all_results = {
        "latency": {str(k): v for k, v in latency_results.items()},
        "throughput": throughput,
        "memory": memory,
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {args.output}")

    # Pass/fail summary
    print("\n--- Summary ---")
    max_p99 = max(m["p99_ms"] for m in latency_results.values())
    if max_p99 < 160:
        print(f"  PASS: All p99 latencies under 160ms (max: {max_p99:.1f}ms)")
    else:
        print(f"  FAIL: p99 latency exceeds 160ms (max: {max_p99:.1f}ms)")


if __name__ == "__main__":
    main()
