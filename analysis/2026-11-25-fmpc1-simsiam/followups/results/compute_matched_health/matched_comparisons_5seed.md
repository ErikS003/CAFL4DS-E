# Five-seed compute-matched health ablation

Compute uses the report's RTX 2080 estimate. Each no-health cost was chosen using the action schedule and compute for its stream and seed. Endpoint scores were held out of cost selection.

| Stream | Health cost | No-health costs (seeds 1–5) | Worst absolute compute gap | Δ FT20, mean ± SD | Δ linear, mean ± SD | Δ kNN, mean ± SD |
|---|---:|---|---:|---:|---:|---:|
| s16 | 0.75 | 0.99531, 0.98926, 0.97606, 0.98438, 1.00391 | 2.57% | +0.37 ± 0.64 pp | +0.19 ± 0.92 pp | +0.24 ± 0.32 pp |
| s16 | 1 | 1.21094, 1.21826, 1.18406, 1.20654, 1.19068 | 1.47% | +0.05 ± 0.35 pp | -0.14 ± 0.35 pp | +0.15 ± 0.16 pp |
| P1.2.1 | 0.75 | 0.89687, 0.97928, 0.91114, 0.96974, 1.00091 | 1.26% | +0.34 ± 0.95 pp | +0.61 ± 0.84 pp | +0.56 ± 2.30 pp |
| P1.2.1 | 1 | 1.1845, 1.19459, 1.20336, 1.19511, 1.18044 | 0.77% | -0.48 ± 1.07 pp | +0.23 ± 1.12 pp | -0.11 ± 1.02 pp |

Deltas are health-guided minus no-health, in percentage points. Per-seed compute, updates, and source files are in `matched_comparisons_5seed.json`.
