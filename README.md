# CAFL4DS-E

Continuous, Active Federated Learning for Data Streams: a curated research snapshot based on
[aidotse/cafl4ds](https://github.com/aidotse/cafl4ds).

## Five-seed streaming SSL evaluation

The [reproduction guide](analysis/2026-11-25-fmpc1-simsiam/README.md) includes the
P1.2.1 and s16 run data, a CPU command that rebuilds the tables and plots, and the
CUDA training entry point. It documents the chronological Rand-Spread schedules
and the offline frame shuffle.

## Follow-up experiments

The [follow-up reproduction guide](analysis/2026-11-25-fmpc1-simsiam/followups/README.md)
links to the five-seed compute-matched trajectories, compute-price Pareto plots, scoring
and health-probe sensitivity sweeps, and the S1–S11 cross-stream benchmark. It includes
the saved run records, CPU analysis commands, and CUDA training entry points.

## Research notebooks

Browse [241 notebooks by topic](notebooks/README.md). The notebooks include saved figures and results for review on
GitHub. Some experiment cells and historical links refer to artifacts in the original research workspace.

## Setup

Requires Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). From this repository's root:

```powershell
uv sync --locked --extra cpu --group dev --group analysis
uv run --no-sync python -m scripts.run_loop data=synthetic img_size=16 ssl=simsiam
uv run --no-sync pytest tests -o "addopts=-ra"
uv run --no-sync jupyter lab notebooks/selected
```

For the NVIDIA environment, select `--extra cu124` instead of `--extra cpu`. These extras are mutually exclusive. See
[development notes](docs/developing.md) for other hardware configurations.

## What is included

- The Python package and experiment configurations in `cafl4ds/`.
- Unit tests and the runner/helper scripts referenced by the package, tests, configurations and selected studies.
- Research notebooks, dependency lockfile, license, and referenced experiment protocols.

The evaluation and follow-ups include reference metrics, manifests, and the head-only initialization. The dataset,
pretrained DINO backbone, and video caches are external inputs. Historical runners that read `outputs/` still require
their original artifacts.

The upload is a fresh source snapshot. Upstream Git history, old release/website automation and generated documentation
are not included. The source working copy and its local experiment evidence remain separate from this publication
checkout.

## License and attribution

Original project by Mauricio Munoz / AI Sweden. Distributed under the [MIT License](LICENSE.md); the original copyright
notice is preserved.
