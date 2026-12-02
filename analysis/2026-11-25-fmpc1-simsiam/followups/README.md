# Health-guided streaming SSL follow-ups

| Study | Design | Results |
| --- | --- | --- |
| Matched estimated compute | Five paired seeds on P1.2.1 and s16 for each R5 price, 0.75 and 1.00. R4 was matched using update counts and the estimated cost before comparing downstream metrics. | [Analysis and learning trajectories](figures/matched/report.md) · [Paired tables](figures/matched/tables.md) · [Run index](results/compute_matched_health/matched_comparisons_5seed.json) |
| Constant compute price | Seed 1 on both streams. R4 and R5 at 0.25, 0.50, 0.75, and 1.00, including the archived 0.75 arms. | [FT20](figures/cost/constant_cost_pareto_seed1.png) · [Refit linear probe](figures/cost/constant_cost_pareto_seed1_linear.png) · [Cosine kNN](figures/cost/constant_cost_pareto_seed1_knn.png) |
| Scoring after action selection | Seed 1 on both streams. A fixed scout of 128 frames informs the action. Its selected update count can trigger additional frozen-reference scoring. Fixed 128, fixed 256, fixed 512, and adaptive pools replay the same logged update schedule, with matched replay draws and reservoir admissions within each stream. | [P1.2.1](results/adaptive_scoring_pilot/p121_s1/fixed_pool_comparison.json) · [s16](results/adaptive_scoring_pilot/s16_s1/fixed_pool_comparison.json) |
| Block, scorer, and health-probe efficiency | Seed 1 on both streams. Five block sizes, six frozen-reference scoring budgets, and five health-probe schedules including archived anchors. | [Block and scoring plots](figures/fig51_overnight_sweeps_K_and_M.png) · [Probe efficiency](figures/fig52_health_probe_efficiency.png) · [P1.2.1 table](results/overnight_sweeps/results/p121/summary.md) · [s16 table](results/overnight_sweeps/results/s16/summary.md) |
| Cross-stream robustness | Seed 1 on 11 streams. Frozen, chronological full pass, fixed R3b, R4-A, development-selected R4-B, and R5. D1/D2 selected 16 updates for R3b and 0.75 for R4-B, so R4-A and R4-B share each receipt. | [S1–S8](results/cross_stream_robustness/results/benchmark_summary.md) · [S9–S11](results/cross_stream_robustness/results/long_benchmark_summary.md) · [Stream timeline](results/cross_stream_robustness/stream_timeline_s1_s11.png) · [Long-stream trajectories](figures/fig55_long_streams_s9_s11_trajectories.png) |

R4 uses the compute-aware controller. R5 adds CKA and centered effective-rank feedback. At matched estimated
compute, R5 shifted a greater share of updates to night on P1.2.1 in all five pairs at both prices. All
12 aggregate downstream confidence intervals include zero. Estimated compute gaps were at most 2.57%.
Measured phase and elapsed times are reported separately because the audit overhead and GPU mix matter.

S1–S7 use disjoint clips from the earlier BDD100K pool. The long S9–S11 streams sample independently from
a shared eligible pool and can share clips with one another. S8 contains two held-out, native-order video
windows. All cross-stream comparisons here run at seed 1. The development split, test split, and calibration
exclusions are recorded in the [manifests](cross_stream/manifests) and the [short](results/cross_stream_robustness/suite.json)
and [long](results/cross_stream_robustness/long_suite.json) suite records.

## Regenerate the tables and plots on a CPU

Use the [CPU dependencies](../requirements-cpu.txt) and run from this directory. The scripts use the
tracked JSON receipts. They do not download data or load the model.

```sh
python analyze_compute_matched_trajectories.py
python run_constant_cost_sweep.py --plot-only --metric ft20 linear knn
python plot_overnight_sweeps.py
python cross_stream/summarize_benchmark.py
python cross_stream/summarize_long_benchmark.py
python plot_cross_stream_robustness.py
python plot_long_streams_s9_s11.py
```

The scripts write figures under `figures/` and the benchmark tables under
`results/cross_stream_robustness/results/`. The scoring-pilot JSON contains the endpoint comparison and the
number of additional frames scored. The matched-compute analysis includes paired confidence intervals,
per-task FT20 and kNN, frozen-head linear results, per-block updates and per-regime allocations,
equal-update geometry, and timing.

## Rerun training on CUDA

Follow the [main experiment setup](../README.md#rerun-training-on-cuda) for BDD100K, the pinned upstream code,
and DINO weights. From this directory, the following commands show seed-1 examples in PowerShell.
Use a unique `--work-dir` to keep reruns consistent and resumable.

```powershell
$inputs = @(
    "--bdd100k", "C:/path/to/bdd100k",
    "--dino", "C:/path/to/dino_vitbase16_pretrain.pth",
    "--upstream", "C:/path/to/cafl4ds-upstream"
)
python run_training.py @inputs cost --train-only --stream s16
python run_training.py @inputs matched --pair s16:1
python run_training.py @inputs scoring --stream s16 --seed 1 --fixed-pool 256 512
python run_training.py @inputs sensitivity --check
python run_training.py @inputs sensitivity --stream s16
python run_training.py @inputs cross-stream --check
python run_training.py @inputs cross-stream --stream S1 --seed 1
```

Select `p121` to rerun the other stream. The matched runner uses the released R4/R5 anchors, searches for
the matched cost using the replayed update schedule, and reuses a saved arm when it meets the matching
tolerance. Use `--pair` with the desired `stream:seed` values (seeds 1–5) and
`matched --summarize --seed-count 5` after completing both streams. The resulting pair index can be passed
to `analyze_compute_matched_trajectories.py --pair-index`.

The cross-stream runner uses the published D1/D2 selection for test runs. To recompute it in a fresh work
directory, start with `cross-stream --develop --seed 1`. The shipped synthetic manifests match the original
recorded SHA-256 values. To rebuild them with BDD100K, run `build-streams --synthetic-only` and
`build-long-streams --synthetic-only` in the same work directory. A full S8 rerun requires the original
chronological BDD100K video cache, including its `data-manifest.json` and decoded frame arrays. Supply it with
`--clip-cache` and build the manifests without `--synthetic-only`. The S8 saved receipts and plots are
available for CPU analysis.

Historical timings reflect the devices recorded in the run receipts. GPU and library differences can change
training outcomes. The saved metrics are the reference for regenerating the published comparisons.
