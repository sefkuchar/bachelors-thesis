# Frequent-pattern GPU matching and FPOF PoC — v4

Version 4 separates two experimental questions:

1. **Computational performance:** how quickly CPU and CUDA evaluate incoming
   transactions against a fixed set of pre-mined frequent patterns and compute
   FPOF scores.
2. **Detection quality:** how well FPOF ranks controlled synthetic anomalies
   below normal transactions, evaluated using held-out labels.

The implementation retains the FPOF definition from He et al. (2005):

\[
FPOF(t)=\frac{\sum_{X\in FPS(D),\ X\subseteq t} support(X)}{|FPS(D)|}.
\]

Lower FPOF scores indicate more outlier-like transactions. Ground-truth labels
are never passed to the scoring function or GPU kernel.

## What's new in v4

- Normal historical transactions contain a dense 5–8-item core from one of eight latent item groups.
- The default `cross_group` anomaly generator creates transactions from 4–6
  distinct groups, disrupting the within-group co-occurrence structure.
- `uniform` mode reproduces the weaker random anomaly generator used in v3,
  allowing a controlled comparison of anomaly-generation strategies.
- Apriori mines patterns from historical reference transactions only.
- CPU and CUDA use the same packed-int64 subset-containment definition.
- CPU and GPU FPOF scores are compared numerically before benchmark results
  are accepted.
- Detection metrics include ROC-AUC, PR-AUC (average precision), precision,
  recall and F1.
- The F1 threshold is selected on a validation split; final metrics are
  calculated on a separate held-out test split.
- Per-transaction FPOF scores, labels and anomaly types are saved to CSV.
- Performance and detection-quality results are saved separately.

**Scientific limitation:** these are controlled synthetic distributional
anomalies, not real fraudulent transactions. Good performance on this dataset
does not establish real-world fraud-detection effectiveness. Report generator
assumptions and results transparently.

## Setup — Windows PowerShell

Use the same Python interpreter that already has CUDA-enabled PyTorch installed.

```powershell
py -m pip install -r requirements.txt
```

If PyTorch CUDA is not installed, use the official selector at
https://pytorch.org/get-started/locally/ and choose a build compatible with
your NVIDIA driver and GPU. Verify:

```powershell
py -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Recommended first run

Run from the `thesis_poc` project root:

```powershell
py src/poc.py --n-history 10000 --n-test 10000 --min-support 0.08 --max-len 3 --anomaly-mode cross_group --repeats 30 --warmup 10 --output-dir results
```

Then run the v3-style uniform baseline with the same settings:

```powershell
py src/poc.py --n-history 10000 --n-test 10000 --min-support 0.08 --max-len 3 --anomaly-mode uniform --repeats 30 --warmup 10 --output-dir results
```

For a larger workload:

```powershell
py src/poc.py --n-history 50000 --n-test 50000 --min-support 0.05 --max-len 3 --anomaly-mode cross_group --repeats 30 --warmup 10 --output-dir results
```

## Output files

Each run creates three files under `results/`:

- `benchmark_<mode>_<N>.csv`: CPU/GPU timing, throughput and speedup.
- `transaction_scores_<mode>_<N>.csv`: one row per transaction with its
  synthetic label, anomaly type and FPOF score.
- `detection_<mode>_<N>.json`: held-out ROC-AUC, PR-AUC, precision, recall and
  F1, plus the threshold selected using validation data.

## Experimental interpretation

- `gpu_fpof_compute_seconds` excludes input transfers; it is a device-compute
  measurement, not an end-to-end latency.
- `gpu_fpof_end_to_end_seconds` includes host-to-device input copies, GPU score
  computation and copying the one-dimensional score vector back to CPU.
- Compare CPU full FPOF time with GPU end-to-end FPOF time for the fairer
  pipeline comparison.
- `test_roc_auc` and `test_pr_auc` evaluate ranking quality. The anomaly
  confidence is `-FPOF`, because lower FPOF means more anomalous.
- Precision, recall and F1 use a threshold selected on validation data only.
- The random `uniform` mode is a baseline, not a guaranteed anomaly generator.
- Keep the same historical data, support threshold, maximum pattern length,
  test-set size and random seeds when comparing anomaly modes.

## Reproducibility and caveats

The random seed defaults to 42. The history uses that seed; test transactions
use seed 43; validation/test splitting uses seed 44. Change `--seed` to repeat
with a different synthetic sample. GPU timings are hardware- and workload-
dependent. The benchmark does not include historical data generation or Apriori
mining time because it measures online evaluation against an already-mined
pattern set.
