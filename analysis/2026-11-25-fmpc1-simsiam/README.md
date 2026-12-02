# Health-guided streaming SSL

The [follow-up experiments](followups/README.md) include compute-matched comparisons, sensitivity
sweeps, and cross-stream robustness. P1.2.1 and s16 use different arrival schedules with shared source
footage. About 95% of the unique s16 input filenames also occur in P1.2.1.

Five paired seeds (1–5) compare ten arms on P1.2.1, the 55-block driving stream, and s16, the 16-block dwell stress
stream. The main controller uses constant compute cost `c=0.75`, 128 scoring frames per block, and 50% replay after
Block 0. This package covers the November 30, 2026 five-seed comparison.

## Rebuild the results on a CPU

From the repository root, use Python 3.12 in a virtual environment. This command needs no BDD100K files or model weights.

```text
python -m pip install -r analysis/2026-11-25-fmpc1-simsiam/requirements-cpu.txt
python analysis/2026-11-25-fmpc1-simsiam/analyze_main_5seed_c0p75.py
```

The script prints means, standard deviations, two-sided paired tests, and Ridge forecast skill against persistence. It
writes plots 47–50 under `outputs/five-seed-streaming/`. The input is [`reference_runs/`](reference_runs), a projection
of the original 100 per-arm logs and ten separate full-pass FT20 files. It retains the per-block data needed for the
plots and statistical comparisons. Time in minutes is the reported RTX 2080 compute estimate.

| Stream | Controller updates | Controller FT20 | Rand-Spread + replay, matched updates | Rand-Spread + replay, matched compute |
| --- | ---: | ---: | ---: | ---: |
| P1.2.1 | 712 | 58.36% | 59.23% | 58.74% |
| s16 | 106 | 58.33% | 56.86% | 57.28% |

FT20 is mean balanced accuracy over five downstream tasks after 20 fine-tuning steps. The reported gains and tests use
unrounded values paired by stream and seed.

![Five-seed means and standard errors for FT20, linear probe, kNN, and centered rank on P1.2.1 and s16](figures/fig47_main_5seed_c0p75_comparison.png)

## Rerun training on CUDA

The original Windows runners used an RTX 2080 and a Tesla T4. The command below uses one CUDA device and supports
running one stream and seed at a time. Use a separate Python 3.12 environment for training.

1. Obtain the [BDD100K 100K images and Detection 2020 Labels](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst).
   Under the BDD100K root, keep `images/100k/train/`, `images/100k/val/`, and `labels/det_20/det_val.json`.
2. Download the official [DINO ViT-B/16 backbone](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth).
   The runner checks its SHA-256. [`training_inputs/`](training_inputs) provides the original settled SimSiam
   projector and predictor, stream and evaluation manifests, and 24 image-disjoint Ridge calibration transitions.
3. In PowerShell from this repository root, fetch the pinned upstream implementation and install the training dependencies.

```powershell
git -c core.longpaths=true clone https://github.com/aidotse/cafl4ds.git outputs/cafl4ds-upstream
git -C outputs/cafl4ds-upstream checkout 504db9999c5c4dd0ae0c48efae430b38deaff3e4
python -m pip install torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r analysis/2026-11-25-fmpc1-simsiam/requirements-cuda.txt
```

Point the runner to the dataset and checkpoint. Start with the short smoke test, then try one seed on s16.

```powershell
$runner = "analysis/2026-11-25-fmpc1-simsiam/run_five_seed_training.py"
$inputs = @(
    "--bdd100k", "C:/path/to/bdd100k",
    "--dino", "C:/path/to/dino_vitbase16_pretrain.pth",
    "--upstream", "outputs/cafl4ds-upstream"
)
python $runner @inputs --smoke
python $runner @inputs --stream s16 --seeds 1
```

Run `python $runner @inputs` for both streams and all five seeds. Completed runs are reused from the selected work
directory. Use `--work-dir` to start fresh. Results go to `outputs/five-seed-training/results/` by default. After
all seeds finish, point the CPU analysis script at those results.

```powershell
python analysis/2026-11-25-fmpc1-simsiam/analyze_main_5seed_c0p75.py --results-dir outputs/five-seed-training/results --output-dir outputs/five-seed-training/figures
```

The runner trains the controller first for each stream and seed. Rand-Spread samples update slots uniformly without
replacement over the full run, then executes the resulting counts in chronological block order. The 0% and 50% replay
variants share the same counts for each budget. Update matching uses the controller's realized update count. Compute
matching adds estimated controller overhead in update equivalents at 0.715 seconds per update. The offline reference
globally permutes the stream's frame occurrences and trains without replay. [Rand-Spread runner](run_rand_spread_3seed.py)
and [offline reference runner](run_main_3seed_c0p75_baselines.py).

GPU runs can vary with hardware and library versions. The saved reference runs are the inputs used to regenerate the
published results. On an RTX 2080 verification rerun of s16 seed 1, the controller and update-matched Rand-Spread
with 50% replay reproduced every per-block update count. Controller FT20 reproduced at 57.23%. The randomized arm
reached 56.28% in the rerun and 56.00% in the reference run.
