"""Run and plot the seed-1 constant-cost comparison on P1.2.1 and s16."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "results/t4_final_5seed/ablations_abc"
OUTPUT = ROOT / "results/edgelab_constant_cost_sweep"
COSTS = (0.25, 0.50, 0.75, 1.00)
REFERENCE_COST = 0.75
STREAMS = (("s16", "s16", 16, 2), ("P121", "P1.2.1", 55, 5))
METHODS = (
    ("r5", True, "Health-guided", "#00766C", "o", "-"),
    ("r4", False, "Without health", "#9B3C4A", "s", "--"),
)
METRICS = {
    "ft20": ("Endpoint FT20", "mean_finetune20", "constant_cost_pareto_seed1.png"),
    "linear": ("Non-frozen linear probe", "mean_linear", "constant_cost_pareto_seed1_linear.png"),
    "knn": ("Cosine kNN", "mean_knn", "constant_cost_pareto_seed1_knn.png"),
}


def arm_name(method: str, cost: float) -> str:
    return f"{method}_nosat_c{cost:.2f}".replace(".", "p")


def result_path(directory: Path, stream: str, method: str, cost: float) -> Path:
    return directory / f"{stream.lower()}_s1" / f"{arm_name(method, cost)}.json"


def read_result(path: Path, stream: str, blocks: int, health: bool, cost: float) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record["stream"] != stream
        or record["seed"] != 1
        or record["compute_cost"] != cost
        or record["use_health"] is not health
        or record["use_sat_scale"] is not False
        or record["cold_start"] is not False
        or record["subsample_m"] != 128
        or len(record["rows"]) != blocks + 1
        or record["rows"][-1]["block"] != blocks
    ):
        raise ValueError(f"Result does not match the constant-cost protocol: {path}")
    return record


def run_sweep(output: Path, stream_choice: str, selected_arms: set[str]) -> None:
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(setting, "1")

    import torch

    import fmpc1_core as core
    import run_t4_final_consolidation_5seed as final
    import run_t4_overnight_ablations_abc as ablations

    core.set_determinism()
    torch.set_num_threads(1)
    device = torch.cuda.get_device_name()
    calibration_count = len(list(final.CAL_DIR.glob("cal_*.json")))
    if calibration_count != 24:
        raise ValueError(f"Expected 24 saved calibration branches in {final.CAL_DIR}, found {calibration_count}")
    started = perf_counter()
    print(f"{device} | seed 1 | {calibration_count} calibration branches | {output}", flush=True)

    for stream, label, blocks, probe_every in STREAMS:
        if stream_choice != "both" and stream_choice != stream.lower():
            continue
        pending = []
        for cost in COSTS:
            if cost == REFERENCE_COST:
                continue
            for method, health, *_ in METHODS:
                if selected_arms and arm_name(method, cost) not in selected_arms:
                    continue
                path = result_path(output, stream, method, cost)
                if path.is_file():
                    read_result(path, stream, blocks, health, cost)
                else:
                    pending.append((cost, method, health, path))
        if not pending:
            print(f"{label} is complete.", flush=True)
            continue

        print(f"Preparing {label}: {len(pending)} missing runs.", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            bundle = final.load_subsampled_seed_bundle(pool, stream, 1)
            stream_data, indices, features, encode_s, loader, evaluator, plant, init_h, init_p, init_ft, tau = bundle
            for cost, method, health, path in pending:
                ablations.run_ablation_arm(
                    out_path=path,
                    stream_tag=stream,
                    seed=1,
                    arm_name=arm_name(method, cost),
                    use_health=health,
                    cold_start=False,
                    use_sat_scale=False,
                    compute_cost=cost,
                    stream=stream_data,
                    sub_idx_by_blk=indices,
                    z_sub_by_blk=features,
                    t_zref_gpu=encode_s,
                    loader=loader,
                    evaluator=evaluator,
                    initial_plant=plant,
                    init_h=init_h,
                    init_p=init_p,
                    init_ft=init_ft,
                    tau_dedup=tau,
                    probe_every=probe_every,
                )
                read_result(path, stream, blocks, health, cost)
            del bundle, stream_data, indices, features, loader, evaluator, plant
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{label} complete after {(perf_counter() - started) / 60:.1f} min.", flush=True)


def plot_sweep(output: Path, reference: Path, metric: str = "ft20", *, figure_dir: Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.ticker import StrMethodFormatter

    metric_label, metric_key, filename = METRICS[metric]
    title = "Compute–accuracy trade-off by controller cost" if metric == "ft20" else f"{metric_label} vs. gradient updates"
    fig, axes = plt.subplots(ncols=2, figsize=(11.4, 5.1), layout="constrained")
    fig.suptitle(title, fontsize=17, fontweight="bold")
    for ax, (stream, label, blocks, _) in zip(axes, reversed(STREAMS), strict=True):
        series = []
        for method, health, name, color, marker, linestyle in METHODS:
            points = []
            for cost in COSTS:
                directory = reference if cost == REFERENCE_COST else output
                path = result_path(directory, stream, method, cost)
                record = read_result(path, stream, blocks, health, cost)
                endpoint = record["rows"][-1]
                metrics = record["summary"] if metric == "ft20" else endpoint["probes"]
                points.append((endpoint["cum_updates"], 100 * metrics[metric_key]))
            series.append((name, color, marker, linestyle, points))

        ax.set_title(f"{label} · {blocks} blocks", fontweight="bold", loc="left")
        ax.set_xlabel("Gradient updates over the stream")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.margins(x=0.13, y=0.19)
        coincident = {cost for cost, a, b in zip(COSTS, series[0][-1], series[1][-1], strict=True) if a == b}
        for _, color, marker, linestyle, points in series:
            x, y = zip(*points, strict=True)
            ax.plot(x, y, linestyle=linestyle, color=color, alpha=0.85, lw=1.7)
            for (updates, accuracy), cost in zip(points, COSTS, strict=True):
                face = "white" if cost == REFERENCE_COST else color
                size = (26 if marker == "o" else 68) if cost in coincident else 52
                ax.scatter(
                    updates, accuracy, marker=marker, facecolors=face, edgecolors=color,
                    s=size, linewidths=1.5, zorder=4 if marker == "o" else 3,
                )

        # Choose label offsets in screen coordinates so close operating points stay legible.
        fig.canvas.draw()
        markers = [ax.transData.transform(point) for *_, points in series for point in points]
        label_boxes = []
        for _, color, marker, _, points in series:
            sign = 1 if marker == "o" else -1
            for point, cost in zip(points, COSTS, strict=True):
                if cost in coincident and marker == "o":
                    continue
                shared = cost in coincident
                annotation = ax.annotate(
                    f"{cost:g} (both)" if shared else f"{cost:g}", point,
                    textcoords="offset points", xytext=(0, sign * 8), ha="center",
                    va="bottom" if sign > 0 else "top", color="#515B61" if shared else color,
                    fontsize=9, path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")],
                )
                for dx, dy in ((0, 8), (12, 7), (-12, 7), (0, 18), (16, 13), (-16, 13), (0, 28)):
                    annotation.set_position((dx, sign * dy))
                    box = annotation.get_window_extent(fig.canvas.get_renderer()).expanded(1.10, 1.10)
                    if not any(box.overlaps(other) for other in label_boxes) and not any(box.contains(*p) for p in markers):
                        break
                label_boxes.append(box)
        ax.set_ylabel("Endpoint FT20 (%)" if metric == "ft20" else "Endpoint accuracy (%)")

    handles = [
        Line2D([0], [0], color=color, marker=marker, linestyle=linestyle, label=label)
        for _, _, label, color, marker, linestyle in METHODS
    ]
    handles.append(Line2D([0], [0], color="#515B61", marker="o", markerfacecolor="white", linestyle="none", label="Archived c = 0.75"))
    fig.get_layout_engine().set(rect=(0, 0.12, 1, 0.88))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.12), ncols=3, frameon=False)
    fig.text(0.5, 0.022, "Seed 1 · Point labels show constant cost c · 128 scoring frames per block", ha="center", color="#515B61", fontsize=9)
    destination = (figure_dir or output) / filename
    temporary = destination.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=240, facecolor="white")
    plt.close(fig)
    temporary.replace(destination)
    return destination


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/cost")
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true")
    mode.add_argument("--train-only", action="store_true")
    parser.add_argument("--metric", nargs="+", choices=METRICS, default=["ft20"], help="Metrics to plot.")
    parser.add_argument("--stream", choices=("both", "s16", "p121"), default="both")
    parser.add_argument(
        "--arm", action="append", default=[],
        choices=[arm_name(method, cost) for method, *_ in METHODS for cost in COSTS if cost != REFERENCE_COST],
        help="Train only the named arm. Repeat to select multiple arms.",
    )
    args = parser.parse_args()
    if (args.arm or args.stream != "both") and not args.train_only:
        parser.error("--arm and --stream require --train-only")

    if not args.train_only:
        args.figure_dir.mkdir(parents=True, exist_ok=True)

    for stream, _, blocks, _ in STREAMS:
        for method, health, *_ in METHODS:
            path = result_path(args.reference_dir, stream, method, REFERENCE_COST)
            read_result(path, stream, blocks, health, REFERENCE_COST)
    if not args.plot_only:
        run_sweep(args.output_dir, args.stream, set(args.arm))
    if not args.train_only:
        for metric in dict.fromkeys(args.metric):
            print(f"Completed both streams. Plot: {plot_sweep(args.output_dir, args.reference_dir, metric, figure_dir=args.figure_dir)}", flush=True)


if __name__ == "__main__":
    main()
