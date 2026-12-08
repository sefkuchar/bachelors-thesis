"""
FPOF scoring based on He et al. (2005).

For a transaction t and a fixed set FPS of mined frequent patterns:

    FPOF(t) = sum(support(X) for X in FPS if X subseteq t) / |FPS|

A low FPOF score indicates that the transaction contains relatively little
support mass from the mined frequent patterns and is therefore more likely
to be an outlier.

The support values must be calculated from the historical/reference dataset.
The same pattern order must be used for pattern_bitsets and pattern_supports.
"""

from __future__ import annotations

import numpy as np
import torch


def fpof_cpu(
    transaction_bitsets: np.ndarray,
    pattern_bitsets: np.ndarray,
    pattern_supports: np.ndarray,
    *,
    pattern_chunk_size: int = 256,
) -> np.ndarray:
    """Calculate FPOF scores on CPU without storing the full match matrix."""
    if pattern_bitsets.shape[0] != pattern_supports.shape[0]:
        raise ValueError("Each pattern must have exactly one support value.")
    if pattern_bitsets.shape[0] == 0:
        raise ValueError("FPOF requires at least one frequent pattern.")
    if transaction_bitsets.shape[1] != pattern_bitsets.shape[1]:
        raise ValueError("Transaction and pattern bitsets must use same word count.")

    n_transactions = transaction_bitsets.shape[0]
    n_patterns = pattern_bitsets.shape[0]
    scores = np.zeros(n_transactions, dtype=np.float64)
    supports = pattern_supports.astype(np.float64, copy=False)

    for start in range(0, n_patterns, pattern_chunk_size):
        end = min(start + pattern_chunk_size, n_patterns)
        tx = transaction_bitsets[:, None, :]
        pat = pattern_bitsets[None, start:end, :]
        matched = np.all(np.bitwise_and(tx, pat) == pat, axis=2)
        scores += matched @ supports[start:end]

    scores /= n_patterns
    return scores.astype(np.float32)


def fpof_gpu(
    transaction_bitsets: torch.Tensor,
    pattern_bitsets: torch.Tensor,
    pattern_supports: torch.Tensor,
    *,
    pattern_chunk_size: int = 256,
) -> torch.Tensor:
    """
    Calculate FPOF scores on GPU, accumulating weighted matches by chunks.

    Only one score per transaction is returned. The full N x M match matrix
    is never materialized, reducing memory use and D2H transfer volume.
    """
    if transaction_bitsets.device.type != "cuda":
        raise ValueError("transaction_bitsets must be a CUDA tensor.")
    if pattern_bitsets.device.type != "cuda":
        raise ValueError("pattern_bitsets must be a CUDA tensor.")
    if pattern_supports.device.type != "cuda":
        raise ValueError("pattern_supports must be a CUDA tensor.")
    if pattern_bitsets.shape[0] != pattern_supports.shape[0]:
        raise ValueError("Each pattern must have exactly one support value.")
    if pattern_bitsets.shape[0] == 0:
        raise ValueError("FPOF requires at least one frequent pattern.")
    if transaction_bitsets.shape[1] != pattern_bitsets.shape[1]:
        raise ValueError("Transaction and pattern bitsets must use same word count.")

    n_transactions = transaction_bitsets.shape[0]
    n_patterns = pattern_bitsets.shape[0]
    scores = torch.zeros(
        n_transactions, dtype=torch.float32, device=transaction_bitsets.device
    )

    for start in range(0, n_patterns, pattern_chunk_size):
        end = min(start + pattern_chunk_size, n_patterns)
        tx = transaction_bitsets[:, None, :]
        pat = pattern_bitsets[None, start:end, :]
        matched = torch.all(torch.bitwise_and(tx, pat) == pat, dim=2)
        weighted_matches = matched.to(torch.float32) * pattern_supports[None, start:end]
        scores += weighted_matches.sum(dim=1)

    return scores / float(n_patterns)
