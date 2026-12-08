"""GPU-accelerated frequent-pattern matching and FPOF evaluation PoC (v4)."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from data import encode_bitsets, generate_transactions, mine_frequent_patterns
from evaluation import evaluate_fpof
from scoring.fpof import fpof_cpu, fpof_gpu


def cpu_match(tx_bits: np.ndarray, pattern_bits: np.ndarray, *, chunk_size: int = 256) -> np.ndarray:
    """Return a Boolean N x M matrix indicating pattern containment."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    result = np.empty((len(tx_bits), len(pattern_bits)), dtype=bool)
    for start in range(0, len(pattern_bits), chunk_size):
        end = min(start + chunk_size, len(pattern_bits))
        tx = tx_bits[:, None, :]
        pat = pattern_bits[None, start:end, :]
        result[:, start:end] = np.all(np.bitwise_and(tx, pat) == pat, axis=2)
    return result


def gpu_match(tx_bits: torch.Tensor, pattern_bits: torch.Tensor, *, chunk_size: int = 256) -> torch.Tensor:
    """CUDA equivalent of cpu_match; the full result matrix is retained for validation."""
    if tx_bits.device.type != "cuda" or pattern_bits.device.type != "cuda":
        raise ValueError("Both input tensors must reside on CUDA")
    result = torch.empty((tx_bits.shape[0], pattern_bits.shape[0]), dtype=torch.bool, device=tx_bits.device)
    for start in range(0, pattern_bits.shape[0], chunk_size):
        end = min(start + chunk_size, pattern_bits.shape[0])
        tx = tx_bits[:, None, :]
        pat = pattern_bits[None, start:end, :]
        result[:, start:end] = torch.all(torch.bitwise_and(tx, pat) == pat, dim=2)
    return result


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def benchmark(tx_np: np.ndarray, patterns_np: np.ndarray, supports_np: np.ndarray, *,
              chunk_size: int, repeats: int, warmup: int) -> tuple[dict[str, float], np.ndarray]:
    """Measure matching and complete FPOF scoring separately on CPU and CUDA."""
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup must be >= 0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the installed CUDA-enabled PyTorch build.")

    n_tx, n_patterns = tx_np.shape[0], patterns_np.shape[0]
    device = torch.device("cuda")

    # CPU matching baseline.
    cpu_match_times: list[float] = []
    cpu_matches = None
    for _ in range(repeats):
        start = time.perf_counter()
        cpu_matches = cpu_match(tx_np, patterns_np, chunk_size=chunk_size)
        cpu_match_times.append(time.perf_counter() - start)

    # CPU end-to-end FPOF: matching and support-weighted aggregation.
    cpu_fpof_times: list[float] = []
    cpu_scores = None
    for _ in range(repeats):
        start = time.perf_counter()
        cpu_scores = fpof_cpu(tx_np, patterns_np, supports_np, pattern_chunk_size=chunk_size)
        cpu_fpof_times.append(time.perf_counter() - start)

    def transfer() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tx = torch.as_tensor(tx_np, dtype=torch.int64, device=device)
        pats = torch.as_tensor(patterns_np, dtype=torch.int64, device=device)
        supports = torch.as_tensor(supports_np, dtype=torch.float32, device=device)
        torch.cuda.synchronize()
        return tx, pats, supports

    tx_gpu, patterns_gpu, supports_gpu = transfer()
    for _ in range(warmup):
        _ = gpu_match(tx_gpu, patterns_gpu, chunk_size=chunk_size)
        _ = fpof_gpu(tx_gpu, patterns_gpu, supports_gpu, pattern_chunk_size=chunk_size)
    torch.cuda.synchronize()

    # GPU matching compute-only, with inputs already resident.
    match_compute_ms: list[float] = []
    gpu_matches = None
    for _ in range(repeats):
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        gpu_matches = gpu_match(tx_gpu, patterns_gpu, chunk_size=chunk_size)
        end_event.record()
        end_event.synchronize()
        match_compute_ms.append(start_event.elapsed_time(end_event))

    # GPU matching end-to-end, including input transfer and complete match matrix D2H.
    match_e2e: list[float] = []
    match_e2e_result = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        tx, pats, _ = transfer()
        result = gpu_match(tx, pats, chunk_size=chunk_size)
        match_e2e_result = result.cpu().numpy()
        torch.cuda.synchronize()
        match_e2e.append(time.perf_counter() - start)

    # GPU FPOF compute-only.
    fpof_compute_ms: list[float] = []
    gpu_scores = None
    for _ in range(repeats):
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        gpu_scores = fpof_gpu(tx_gpu, patterns_gpu, supports_gpu, pattern_chunk_size=chunk_size)
        end_event.record()
        end_event.synchronize()
        fpof_compute_ms.append(start_event.elapsed_time(end_event))

    # GPU FPOF end-to-end. Only the N-element score vector is copied back.
    fpof_e2e: list[float] = []
    e2e_scores_np = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        tx, pats, supports = transfer()
        scores = fpof_gpu(tx, pats, supports, pattern_chunk_size=chunk_size)
        e2e_scores_np = scores.cpu().numpy()
        torch.cuda.synchronize()
        fpof_e2e.append(time.perf_counter() - start)

    # Correctness checks are mandatory; timings are not accepted if outputs differ.
    gpu_matches_np = gpu_matches.cpu().numpy()
    if not np.array_equal(cpu_matches, gpu_matches_np):
        raise AssertionError(f"CPU/GPU matching mismatch: {np.count_nonzero(cpu_matches != gpu_matches_np)} entries")
    if not np.array_equal(cpu_matches, match_e2e_result):
        raise AssertionError("CPU/GPU end-to-end matching mismatch")
    gpu_scores_np = gpu_scores.cpu().numpy()
    if not np.allclose(cpu_scores, gpu_scores_np, rtol=1e-5, atol=1e-6):
        raise AssertionError(f"CPU/GPU FPOF mismatch; max error={np.max(np.abs(cpu_scores - gpu_scores_np))}")
    if not np.allclose(cpu_scores, e2e_scores_np, rtol=1e-5, atol=1e-6):
        raise AssertionError("CPU/GPU end-to-end FPOF mismatch")

    cpu_match_s, cpu_fpof_s = _median(cpu_match_times), _median(cpu_fpof_times)
    gpu_match_compute_s = _median(match_compute_ms) / 1000.0
    gpu_match_e2e_s = _median(match_e2e)
    gpu_fpof_compute_s = _median(fpof_compute_ms) / 1000.0
    gpu_fpof_e2e_s = _median(fpof_e2e)
    metrics = {
        "n_transactions": float(n_tx), "n_patterns": float(n_patterns),
        "n_words": float(tx_np.shape[1]), "repeats": float(repeats),
        "warmup_iterations": float(warmup),
        "cpu_match_seconds": cpu_match_s,
        "gpu_match_compute_seconds": gpu_match_compute_s,
        "gpu_match_end_to_end_seconds": gpu_match_e2e_s,
        "match_compute_speedup": cpu_match_s / gpu_match_compute_s,
        "match_end_to_end_speedup": cpu_match_s / gpu_match_e2e_s,
        "cpu_fpof_seconds": cpu_fpof_s,
        "gpu_fpof_compute_seconds": gpu_fpof_compute_s,
        "gpu_fpof_end_to_end_seconds": gpu_fpof_e2e_s,
        "fpof_compute_speedup": cpu_fpof_s / gpu_fpof_compute_s,
        "fpof_end_to_end_speedup": cpu_fpof_s / gpu_fpof_e2e_s,
        "cpu_fpof_throughput_tx_s": n_tx / cpu_fpof_s,
        "gpu_fpof_end_to_end_throughput_tx_s": n_tx / gpu_fpof_e2e_s,
        "fpof_score_min": float(np.min(cpu_scores)),
        "fpof_score_max": float(np.max(cpu_scores)),
        "fpof_score_mean": float(np.mean(cpu_scores)),
    }
    return metrics, cpu_scores


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Frequent-pattern GPU matching and FPOF PoC v4")
    parser.add_argument("--n-history", type=int, default=10_000)
    parser.add_argument("--n-test", type=int, default=10_000)
    parser.add_argument("--min-support", type=float, default=0.08)
    parser.add_argument("--max-len", type=int, default=3)
    parser.add_argument("--anomaly-fraction", type=float, default=0.20)
    parser.add_argument("--anomaly-mode", choices=["cross_group", "uniform"], default="cross_group",
                        help="cross_group is the controlled anomaly generator; uniform reproduces v3 baseline")
    parser.add_argument("--pattern-chunk-size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--validation-fraction", type=float, default=0.40)
    args = parser.parse_args()

    print("Generating historical reference transactions...")
    history, _, _ = generate_transactions(args.n_history, anomaly_fraction=0.0, seed=args.seed)
    print("Mining frequent patterns using Apriori...")
    patterns, supports = mine_frequent_patterns(history, min_support=args.min_support, max_len=args.max_len)
    print(f"Mined {len(patterns)} patterns.")

    print(f"Generating test transactions (anomaly mode: {args.anomaly_mode})...")
    transactions, labels, anomaly_types = generate_transactions(
        args.n_test, anomaly_fraction=args.anomaly_fraction, seed=args.seed + 1,
        anomaly_mode=args.anomaly_mode,
    )
    tx_bits = encode_bitsets(transactions)
    pattern_bits = encode_bitsets(patterns)

    print("Running CPU/GPU correctness checks and performance benchmark...")
    metrics, scores = benchmark(tx_bits, pattern_bits, supports,
                                chunk_size=args.pattern_chunk_size,
                                repeats=args.repeats, warmup=args.warmup)
    metrics.update({
        "anomaly_mode": args.anomaly_mode,
        "n_artificial_anomalies": int(labels.sum()),
        "anomaly_fraction": float(labels.mean()),
        "mean_pattern_support": float(supports.mean()),
        "min_support_threshold": float(args.min_support),
        "normal_score_mean": float(scores[labels == 0].mean()) if np.any(labels == 0) else float("nan"),
        "synthetic_anomaly_score_mean": float(scores[labels == 1].mean()) if np.any(labels == 1) else float("nan"),
    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    benchmark_path = args.output_dir / f"benchmark_{args.anomaly_mode}_{args.n_test}.csv"
    save_csv(benchmark_path, [metrics])

    # Persist per-transaction scores and ground-truth labels for reproducible analysis.
    score_path = args.output_dir / f"transaction_scores_{args.anomaly_mode}_{args.n_test}.csv"
    score_rows = [
        {"transaction_id": i, "label": int(labels[i]), "anomaly_type": str(anomaly_types[i]),
         "fpof_score": float(scores[i])}
        for i in range(len(scores))
    ]
    save_csv(score_path, score_rows)

    # Threshold is selected only on validation data; metrics are reported on held-out test data.
    detection_metrics = evaluate_fpof(scores, labels,
                                      validation_fraction=args.validation_fraction,
                                      seed=args.seed + 2)
    detection_metrics.update({
        "anomaly_mode": args.anomaly_mode,
        "n_transactions": int(args.n_test),
        "n_patterns": len(patterns),
        "min_support_threshold": args.min_support,
        "max_pattern_length": args.max_len,
    })
    detection_path = args.output_dir / f"detection_{args.anomaly_mode}_{args.n_test}.json"
    with detection_path.open("w", encoding="utf-8") as handle:
        json.dump(detection_metrics, handle, indent=2)

    print("\nPerformance results:")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print("\nHeld-out detection-quality results:")
    for key, value in detection_metrics.items():
        print(f"{key}: {value}")
    print(f"\nSaved benchmark: {benchmark_path}")
    print(f"Saved transaction scores: {score_path}")
    print(f"Saved detection metrics: {detection_path}")


if __name__ == "__main__":
    main()
