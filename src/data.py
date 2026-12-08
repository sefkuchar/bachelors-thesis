"""Synthetic transactional data generation for the FPOF experiments.

The generator is deliberately transparent: normal transactions follow one
latent item group, while controlled anomalies combine items from several
different groups. These are synthetic distributional anomalies, not fraud.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np

N_ITEMS = 64
N_GROUPS = 8
SEED = 42


def generate_transactions(
    n_transactions: int,
    *,
    anomaly_fraction: float = 0.20,
    seed: int = SEED,
    n_items: int = N_ITEMS,
    anomaly_mode: str = "cross_group",
) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """Generate transactions, binary labels, and anomaly-type labels.

    Normal rows contain a dense core (5–8 items) sampled from one latent
    group plus up to two background items. ``cross_group`` anomalies contain items sampled from
    at least four distinct latent groups, suppressing the within-group
    combinations that dominate the reference distribution. ``uniform`` is
    retained as a deliberately weak baseline matching the v3 generator.

    Returns labels (0=normal, 1=synthetic anomaly) and type strings
    (``normal``, ``cross_group`` or ``uniform``).
    """
    if n_transactions < 1:
        raise ValueError("n_transactions must be >= 1")
    if not 0.0 <= anomaly_fraction < 1.0:
        raise ValueError("anomaly_fraction must be in [0, 1)")
    if n_items < N_GROUPS or n_items % N_GROUPS != 0:
        raise ValueError(f"n_items must be divisible by {N_GROUPS} and >= {N_GROUPS}")
    if anomaly_mode not in {"cross_group", "uniform"}:
        raise ValueError("anomaly_mode must be 'cross_group' or 'uniform'")

    rng = np.random.default_rng(seed)
    group_size = n_items // N_GROUPS
    groups = [np.arange(g * group_size, (g + 1) * group_size) for g in range(N_GROUPS)]
    n_anomalies = int(round(n_transactions * anomaly_fraction))
    anomaly_indices = set(rng.choice(n_transactions, size=n_anomalies, replace=False).tolist())

    transactions: list[list[int]] = []
    labels = np.zeros(n_transactions, dtype=np.int8)
    anomaly_types = np.full(n_transactions, "normal", dtype="U16")

    for row in range(n_transactions):
        if row in anomaly_indices:
            labels[row] = 1
            anomaly_types[row] = anomaly_mode
            if anomaly_mode == "uniform":
                size = int(rng.integers(4, min(10, n_items) + 1))
                items = rng.choice(n_items, size=size, replace=False).tolist()
            else:
                # Draw 4-6 distinct groups and 1-2 items from each. This
                # preserves a realistic transaction size but disrupts the
                # within-group co-occurrence structure learned from history.
                n_selected_groups = int(rng.integers(4, 7))
                selected_groups = rng.choice(N_GROUPS, size=n_selected_groups, replace=False)
                items = []
                for group_id in selected_groups:
                    count = int(rng.integers(1, 3))
                    items.extend(rng.choice(groups[int(group_id)], size=count, replace=False).tolist())
        else:
            group_id = int(rng.integers(N_GROUPS))
            group_items = groups[group_id]
            core_size = int(rng.integers(5, min(8, group_size) + 1))
            core = rng.choice(group_items, size=core_size, replace=False).tolist()
            n_noise = int(rng.integers(0, 3))
            noise_pool = np.setdiff1d(np.arange(n_items), np.asarray(core))
            noise = rng.choice(noise_pool, size=n_noise, replace=False).tolist() if n_noise else []
            items = core + noise

        transactions.append(sorted(set(int(x) for x in items)))

    return transactions, labels, anomaly_types


def mine_frequent_patterns(
    historical_transactions: Sequence[Sequence[int]],
    *,
    min_support: float = 0.08,
    max_len: int = 3,
    n_items: int = N_ITEMS,
) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Mine frequent itemsets from historical/reference transactions only."""
    import pandas as pd
    from mlxtend.frequent_patterns import apriori

    if not 0 < min_support <= 1:
        raise ValueError("min_support must be in (0, 1]")
    if max_len < 1:
        raise ValueError("max_len must be >= 1")

    one_hot = np.zeros((len(historical_transactions), n_items), dtype=bool)
    for row, transaction in enumerate(historical_transactions):
        if transaction:
            one_hot[row, list(transaction)] = True
    frame = pd.DataFrame(one_hot, columns=[f"item_{i:02d}" for i in range(n_items)])
    frequent = apriori(frame, min_support=min_support, use_colnames=True,
                       max_len=max_len, low_memory=True)

    patterns: list[tuple[int, ...]] = []
    supports: list[float] = []
    for _, record in frequent.iterrows():
        pattern = tuple(sorted(int(str(item).split("_")[1]) for item in record["itemsets"]))
        patterns.append(pattern)
        supports.append(float(record["support"]))
    if not patterns:
        raise RuntimeError("Apriori returned no patterns; lower --min-support or inspect the data.")
    return patterns, np.asarray(supports, dtype=np.float32)


def encode_bitsets(transactions: Sequence[Sequence[int]], *, n_items: int = N_ITEMS) -> np.ndarray:
    """Encode itemsets as packed int64 words, using 63 bits per word."""
    word_bits = 63
    n_words = (n_items + word_bits - 1) // word_bits
    encoded = np.zeros((len(transactions), n_words), dtype=np.int64)
    for row, items in enumerate(transactions):
        for item in items:
            if not 0 <= int(item) < n_items:
                raise ValueError(f"Item index {item} is outside [0, {n_items - 1}]")
            word, bit = divmod(int(item), word_bits)
            encoded[row, word] |= np.int64(1) << np.int64(bit)
    return encoded
