"""Analyze paired five-seed R5/R4 runs from their saved block and evaluation logs."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations, permutations, product
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/compute_matched_health"
STREAMS = {"P121": "P1.2.1", "s16": "s16"}
COSTS = (0.75, 1.00)
SEEDS = (1, 2, 3, 4, 5)
ARMS = ("R5", "R4")
TASKS = ("scene", "weather", "lighting", "traffic light", "pedestrian")
ENDPOINTS = {"ft20": "FT20 (pp)", "linear": "Refit linear (pp)", "knn": "Cosine kNN (pp)",
             "frozen": "Step-0 frozen linear (pp)", "cka": "CKA drift", "crank": "Centered RankMe"}
COLORS = {"R5": "#006E65", "R4": "#A33E55"}
S16_REGIMES = {0: "Night fresh", 1: "Dusk fresh", 2: "Overcast fresh", 3: "Day clear fresh"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def uncertainty(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        raise ValueError("A paired interval needs at least two seeds")
    avg, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values)))
    return {"mean": avg, "sd": sd, "lo": avg - half, "hi": avg + half, "n": len(values),
            "up": int(sum(values > 1e-10)), "down": int(sum(values < -1e-10))}


def interval(values, digits=2):
    u = uncertainty(values)
    return f"{u['mean']:+.{digits}f} [{u['lo']:+.{digits}f}, {u['hi']:+.{digits}f}]"


def recorded_gpu(stream, seed, cost, arm):
    # Worker assignments are in the sweep / matched study logs. Archived c=.75
    # assignments are corroborated by the historical launch paths and train s/update.
    if arm == "R5" and cost == 0.75:
        return "RTX 2080" if stream == "s16" and seed in (1, 2) else "T4"
    on_rtx = seed in (1, 2, 4) if stream == "P121" else seed == 4
    return "RTX 2080" if on_rtx else "T4"


def endpoints(run, initial=False):
    row = run["rows"][0 if initial else -1]
    return {
        "ft20": 100 * run["init_finetune20" if initial else "endpoint_finetune20"]["mean_finetune20"],
        "linear": 100 * row["probes"]["mean_linear"], "knn": 100 * row["probes"]["mean_knn"],
        "frozen": 100 * row["probes"]["mean_frozen_linear"],
        "cka": row["health"]["cka_drift"], "crank": row["health"]["centered_rank"],
    }


def task_scores(run):
    probes = run["rows"][-1]["probes"]
    return {task: {
        "ft20": 100 * run["endpoint_finetune20"][f"{task} finetune20"],
        "knn": 100 * probes[f"{task} kNN"],
        "linear": 100 * probes[f"{task} linear"],
        "frozen": 100 * probes[f"{task} frozen_linear"],
    } for task in TASKS}


def timings(run, stream, estimated):
    summary = run["summary"]
    parts = {"training": summary["total_train_s"], "scoring": summary["t_zref_gpu_s"],
             "filtering": summary["total_filter_s"], "planning": summary["total_mpc_s"],
             "health_audit": summary["total_monitor_s"]}
    overhead = sum(parts.values()) - parts["training"] - parts["health_audit"]
    active = sum(row["updates"] > 0 for row in run["rows"][1:])
    expected = (21.6 if stream == "P121" else 6.1) + 0.715 * run["rows"][-1]["cum_updates"]
    expected += active * (3.35 / 9) if run["use_health"] else 0
    np.testing.assert_allclose(estimated, expected, rtol=0, atol=1e-9)
    return {**parts, "estimated": estimated, "wall": summary["total_wall_s"],
            "recorded_phases": sum(parts.values()), "shared_phases": parts["training"] + overhead,
            "train_s_per_update": parts["training"] / summary["total_updates"]}


def geometry_points(run):
    rows = run["rows"]
    # The runner only refreshes health after an active block. A carry-forward
    # at a probe checkpoint describes the current model only if it is unchanged.
    measured = [rows[0], *(r for r in rows[1:] if r["updates"] and (run["use_health"] or r["probes_fresh"]))]
    if measured[-1]["cum_updates"] != rows[-1]["cum_updates"]:
        raise ValueError("Endpoint geometry was not refreshed after the last update")
    return measured


def measured_checkpoints(run, metric):
    if metric in ("cka", "crank"):
        checkpoints = {row["cum_updates"]: row for row in geometry_points(run)}
        field = "cka_drift" if metric == "cka" else "centered_rank"
        return {r["block"]: checkpoints[r["cum_updates"]]["health"][field]
                for r in run["rows"] if (r["block"] == 0 or r["probes_fresh"]) and r["cum_updates"] in checkpoints}
    key = {"linear": "mean_linear", "knn": "mean_knn", "frozen": "mean_frozen_linear"}[metric]
    return {r["block"]: 100 * r["probes"][key] for r in run["rows"] if r["block"] == 0 or r["probes_fresh"]}


def equal_update_deltas(runs, fractions):
    # Sensitivity analysis using each arm's actual health measurements, with
    # linear interpolation between knots and no extrapolation.
    points = [geometry_points(run) for run in runs]
    shared = min(p[-1]["cum_updates"] for p in points)
    deltas = {}
    for metric, field in (("cka", "cka_drift"), ("crank", "centered_rank")):
        health, control = [np.interp(fractions * shared, [r["cum_updates"] for r in p], [r["health"][field] for r in p])
                           for p in points]
        deltas[metric] = (health - control).tolist()
    return deltas


def block_labels(stream, seed, rows):
    if stream == "s16":
        label = ["Dwell" if b["mode"] == "dwell" else S16_REGIMES[b["regime"]] for b in rows]
        return label, label
    manifest = load_json(ROOT.parent / f"training_inputs/p121-seed{seed}/design.json")["era_names"]
    detailed = [manifest[str(b["regime"])].replace("·", " / ") for b in rows]
    phase = {"daytime": "Daytime", "dawn/dusk": "Dawn/dusk", "night": "Night"}
    return [phase[name.split(" / ")[0]] for name in detailed], detailed


def analyze_pair(pair):
    stream, seed, cost = (pair[key] for key in ("stream", "seed", "health_cost"))
    files = [pair["health_file"], pair["no_health_file"]]
    runs = [load_json(ROOT / file) for file in files]
    rows = [run["rows"][1:] for run in runs]
    assert runs[0]["use_health"] and not runs[1]["use_health"]
    assert [(b["block"], b["regime"], b["mode"]) for b in rows[0]] == [(b["block"], b["regime"], b["mode"]) for b in rows[1]]
    assert all(run["stream"] == stream and run["seed"] == seed for run in runs)
    assert pair["archive_schedule_matches"] == len(rows[0])
    updates = np.array([[r["updates"] for r in blocks] for blocks in rows])
    assert np.array_equal(updates.sum(axis=1), [pair["health_updates"], pair["no_health_updates"]])
    shares = updates / updates.sum(axis=1)[:, None]
    phases, eras = block_labels(stream, seed, rows[0])
    tracks = {arm: {metric: measured_checkpoints(run, metric) for metric in ("linear", "knn", "frozen", "cka", "crank")}
              for arm, run in zip(ARMS, runs, strict=True)}
    track_delta = {}
    for metric in tracks["R5"]:
        h, f = tracks["R5"][metric], tracks["R4"][metric]
        common = sorted(h.keys() & f.keys())
        track_delta[metric] = {k: h[k] - f[k] for k in common}
    metrics = {arm: endpoints(run) for arm, run in zip(ARMS, runs, strict=True)}
    initial = {arm: endpoints(run, initial=True) for arm, run in zip(ARMS, runs, strict=True)}
    task = {arm: task_scores(run) for arm, run in zip(ARMS, runs, strict=True)}
    per_regime = {}
    for level, labels in (("phase", phases), ("era", eras)):
        label_array = np.array(labels)
        per_regime[level] = {label: {
            "blocks": labels.count(label),
            "updates": updates[:, label_array == label].sum(axis=1).tolist(),
            "shares_pct": (100 * shares[:, label_array == label].sum(axis=1)).tolist(),
        } for label in dict.fromkeys(labels)}

    return {"stream": stream, "seed": seed, "health_cost": cost, "no_health_cost": pair["no_health_cost"],
            "files": files, "metrics": metrics, "initial": initial, "tasks": task,
            "deltas": {metric: metrics["R5"][metric] - metrics["R4"][metric] for metric in ENDPOINTS},
            "tracks": tracks, "track_delta": track_delta, "updates": updates.tolist(), "phases": phases,
            "allocation": per_regime, "share_tvd_pct": float(50 * abs(shares[0] - shares[1]).sum()),
            "mean_block_shift": float((shares[0] - shares[1]) @ np.arange(1, updates.shape[1] + 1)),
            "same_action_blocks": int(sum(updates[0] == updates[1])),
            "gpu": [recorded_gpu(stream, seed, cost, arm) for arm in ARMS],
            "timings": [timings(run, stream, pair[key]) for run, key in zip(runs, ("health_compute_s", "no_health_compute_s"), strict=True)],
            "compute_gap_pct": pair["compute_gap_pct"],
            "equal_update_max": min(updates.sum(axis=1)).item(),
            "equal_update_geometry": equal_update_deltas(runs, np.linspace(0, 1, 21))}


def table_lines(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def pair_label(stream, cost):
    return f"{STREAMS[stream]} · {cost:.2f}"


def regime_rows(g, level):
    rows = []
    for label in g[0]["allocation"][level]:
        items = [p["allocation"][level][label] for p in g]
        h, f = np.array([a["updates"] for a in items]).T
        shares = [a["shares_pct"][0] - a["shares_pct"][1] for a in items]
        n = mean(a["blocks"] for a in items)
        rows.append((label, f"{n:g}", f"{h.mean():.1f}", f"{f.mean():.1f}", interval(h - f, 1), interval(shares)))
    return rows


def correlation_rows(groups):
    rows = []
    for cost in COSTS:
        g = groups[("P121", cost)]
        shift = np.array([p["allocation"]["phase"]["Night"]["shares_pct"] for p in g])
        x = stats.rankdata(shift[:, 0] - shift[:, 1]); x -= x.mean()
        for metric in ("ft20", "linear", "knn", "cka", "crank"):
            y = stats.rankdata([p["deltas"][metric] for p in g]); y -= y.mean()
            norm = np.linalg.norm(x) * np.linalg.norm(y)
            if norm == 0:
                rows.append((cost, ENDPOINTS[metric], "—", "—"))
                continue
            rho = float(x @ y / norm)
            p_value = mean(int(abs(x @ perm / norm) >= abs(rho) - 1e-12) for perm in permutations(y))
            rows.append((cost, ENDPOINTS[metric], f"{rho:+.2f}", f"{p_value:.3f}"))
    return rows


def write_tables(groups, output):
    doc = ["# Five-seed compute-matched analysis tables", "",
           "Differences are R5 minus R4. Brackets give pointwise paired 95% Student-t intervals across seeds. Task and trajectory comparisons are exploratory. Each seed is one observation.", "",
           "## Endpoint differences", ""]
    rows = []
    for (stream, cost), g in groups.items():
        for metric, label in ENDPOINTS.items():
            d = [p["deltas"][metric] for p in g]
            digits = 3 if metric == "cka" else 2
            u = uncertainty(d)
            rows.append((pair_label(stream, cost), label, f"{mean(p['metrics']['R5'][metric] for p in g):.{digits}f}",
                         f"{mean(p['metrics']['R4'][metric] for p in g):.{digits}f}",
                         ", ".join(f"{v:+.{digits}f}" for v in d), interval(d, digits), f"{u['up']}/{5-u['up']-u['down']}/{u['down']}"))
    doc += table_lines(("Stream and health cost", "Metric", "R5 mean", "R4 mean", "Paired differences in seed order", "Difference [95% CI]", "Higher / tied / lower"), rows)

    doc += ["## Update distributions", "",
            "TV is half the sum of absolute differences in the per-block shares of total updates. It measures how much allocation changes after normalizing for total update count. Mean block shift is the difference in the average block index of an update, weighted by updates.", ""]
    rows = []
    for (stream, cost), g in groups.items():
        u = np.array([p["updates"] for p in g])
        h, f = u[:, 0], u[:, 1]
        rows.append((pair_label(stream, cost), f"{h.sum(axis=1).mean():.1f} / {f.sum(axis=1).mean():.1f}",
                     interval((h-f).sum(axis=1), 1), f"{(h>0).sum(axis=1).mean():.1f} / {(f>0).sum(axis=1).mean():.1f}",
                     f"{mean(p['same_action_blocks'] for p in g):.1f}/{h.shape[1]}",
                     f"{mean(p['share_tvd_pct'] for p in g):.1f}%", interval([p["mean_block_shift"] for p in g])))
    doc += table_lines(("Stream and health cost", "Total updates R5 / R4", "Difference [95% CI]", "Active blocks R5 / R4", "Same action blocks", "Mean TV", "Mean block shift [95% CI]"), rows)
    all_actions = sorted({a for g in groups.values() for p in g for arm in p["updates"] for a in arm} | {0, 4, 8, 12, 16, 24, 32})
    # A shorter edge block may have an action cap outside the normal menu.
    per_action = [(pair_label(stream, cost), *(f"{sum(np.sum(np.array(p['updates'][0]) == a) for p in g)} / {sum(np.sum(np.array(p['updates'][1]) == a) for p in g)}" for a in all_actions)) for (stream, cost), g in groups.items()]
    doc += table_lines(("Blocks pooled for description (R5 / R4)", *map(str, all_actions)), per_action)
    doc += ["## Update allocation by stream regime", "",
            "Updates are attributed to the arriving block's dominant regime. Replay and mixed-block frame composition prevent these counts from identifying the regime of each training image.", ""]
    for key, g in groups.items():
        doc += [f"### {pair_label(*key)}", ""]
        for level in (("phase", "era") if key[0] == "P121" else ("phase",)):
            doc += table_lines(("Regime", "Blocks", "R5 updates", "R4 updates", "Δ updates [95% CI]", "Δ budget share in pp [95% CI]"), regime_rows(g, level))

    doc += ["## Geometry at equal gradient updates", "",
            "For each seed the comparison uses the lower of the two maximum observed update counts. Curves interpolate between measured states. Different stream positions and training examples can contribute to these contrasts.", ""]
    doc += table_lines(("Stream and health cost", "Shared update maximum by seed", "Δ CKA drift [95% CI]", "Δ cRank [95% CI]"), [
        (pair_label(*key), ", ".join(str(p["equal_update_max"]) for p in g),
         interval([p["equal_update_geometry"]["cka"][-1] for p in g], 3), interval([p["equal_update_geometry"]["crank"][-1] for p in g]))
        for key, g in groups.items()])

    doc += ["## Task-level downstream results", ""]
    for key, g in groups.items():
        doc += [f"### {pair_label(*key)}", ""]
        doc += table_lines(("Task", "Δ FT20 [95% CI]", "Δ kNN [95% CI]", "Δ refit linear [95% CI]", "Δ frozen linear [95% CI]"), [
            (task, *(interval([p["tasks"]["R5"][task][metric] - p["tasks"]["R4"][task][metric] for p in g])
                     for metric in ("ft20", "knn", "linear", "frozen"))) for task in TASKS])
    doc += ["## Change from the shared starting point", "",
            "These differences subtract each run's own Step-0 score before pairing. This checks sensitivity to small initial numerical differences.", ""]
    doc += table_lines(("Stream and health cost", "Δ FT20 gain [95% CI]", "Δ linear gain [95% CI]", "Δ kNN gain [95% CI]", "Δ frozen-head retention [95% CI]"), [
        (pair_label(*key), *(interval([p["deltas"][metric] - (p["initial"]["R5"][metric] - p["initial"]["R4"][metric]) for p in g])
                             for metric in ("ft20", "linear", "knn", "frozen"))) for key, g in groups.items()])

    doc += ["## Timing audit", "",
            "Signed gaps below are (R5 − R4) / R4. Recorded phases sum training, reference encoding, filtering, planning and observed health readouts. Shared phases omit health readouts to inspect runtime without that instrumentation. Runner wall includes audit evaluations and data loading, and excludes the shared bundle setup. Timing inferences use same-GPU pairs.", ""]
    rows = []
    for key, g in groups.items():
        for p in g:
            h, f = p["timings"]
            gaps = [100 * (h[k] - f[k]) / f[k] for k in ("estimated", "shared_phases", "recorded_phases", "wall")]
            rows.append((pair_label(*key), p["seed"], " / ".join(p["gpu"]), *(f"{x:+.1f}%" for x in gaps),
                         f"{h['training']:.1f} / {f['training']:.1f}", f"{h['health_audit']:.1f} / {f['health_audit']:.1f}"))
    doc += table_lines(("Stream and health cost", "Seed", "R5 / R4 GPU", "Estimated gap", "Shared-phase gap", "Recorded-phase gap", "Runner wall gap", "Train seconds R5 / R4", "Health audit seconds R5 / R4"), rows)
    doc += ["### Same-GPU timing comparisons", ""]
    summary = []
    for key, g in groups.items():
        same_gpu = [p for p in g if p["gpu"][0] == p["gpu"][1]]
        gaps = [mean(100 * (p["timings"][0][k] / p["timings"][1][k] - 1) for p in same_gpu)
                for k in ("estimated", "shared_phases", "recorded_phases", "wall")]
        summary.append((pair_label(*key), ", ".join(str(p["seed"]) for p in same_gpu), *(f"{v:+.1f}%" for v in gaps)))
    doc += table_lines(("Stream and health cost", "Same-GPU seeds", "Estimated gap", "Shared-phase gap", "Recorded-phase gap", "Runner wall gap"), summary)
    doc += ["## Redistribution and endpoint outcomes", "",
            "Exploratory Spearman associations across the five P1.2.1 seeds between the change in the share of updates allocated to night blocks and each paired endpoint difference. Two-sided permutation p-values enumerate all 120 seed assignments and are unadjusted.", ""]
    doc += table_lines(("Health cost", "Endpoint difference", "Spearman ρ", "Permutation p"), correlation_rows(groups))
    doc += ["### Paired probe effects before and after the night transition", ""]
    doc += table_lines(("Health cost", "Metric", "At block 25 [95% CI]", "At block 30 [95% CI]", "Change in effect from block 30 to 55 [95% CI]"), [
        (cost, ENDPOINTS[metric], interval([p["track_delta"][metric][25] for p in g]),
         interval([p["track_delta"][metric][30] for p in g]), interval([p["deltas"][metric] - p["track_delta"][metric][30] for p in g]))
        for cost in COSTS for g in [groups[("P121", cost)]] for metric in ("linear", "knn", "frozen")])
    (output / "tables.md").write_text("\n".join(doc), encoding="utf-8", newline="\n")


def add_bands(ax, stream, phases):
    if stream == "s16":
        for lo, hi in ((1.5, 4.5), (7.5, 9.5), (10.5, 12.5)):
            ax.axvspan(lo, hi, color="#A8B5C3", alpha=0.25, zorder=0)
    else:
        palette = {"Daytime": "#F3DE9D", "Dawn/dusk": "#F2B897", "Night": "#B0C6E2"}
        for i, phase in enumerate(phases, start=1):
            ax.axvspan(i-0.5, i+0.5, color=palette[phase], alpha=0.31, linewidth=0, zorder=0)
        for i, (a, b) in enumerate(zip(phases, phases[1:]), start=1):
            if a != b:
                ax.axvline(i+0.5, color="#7B848B", alpha=0.4, lw=0.8)


def mean_ci(x):
    x = np.asarray(x)
    half = stats.t.ppf(0.975, len(x)-1) * x.std(axis=0, ddof=1) / np.sqrt(len(x))
    avg = x.mean(axis=0)
    return avg, avg - half, avg + half


def decorate(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)


def save_trajectories(groups, stream, output):
    fig, axes = plt.subplots(7, 2, sharex="col", sharey="row", figsize=(11.8, 13.6), layout="constrained")
    labels = ("Updates per block", "Cumulative updates", "CKA drift", "Centered RankMe", "Refit linear (%)", "Cosine kNN (%)", "Frozen linear (%)")
    for col, cost in enumerate(COSTS):
        g = groups[(stream, cost)]
        phases = g[0]["phases"]
        assert all(p["phases"] == phases for p in g)
        blocks = len(phases)
        x = np.arange(1, blocks+1)
        u = np.array([p["updates"] for p in g])
        for row, label in enumerate(labels):
            ax = axes[row, col]
            add_bands(ax, stream, phases)
            decorate(ax)
            ax.set_xlim(0, blocks+0.5)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"R5 c = {cost:.2f}", loc="left", fontweight="bold")
                phase_tags = ((13.5,"Daytime"), (28.5,"Dusk"), (43,"Night")) if stream == "P121" else ((3,"Dwell"), (8.5,"Dwell"), (11.5,"Dwell"))
                for at, text in phase_tags:
                    ax.text(at, 0.95, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#384752")
            metric = ("cka", "crank", "linear", "knn", "frozen")[row-2] if row >= 2 else None
            if metric:
                checkpoints = sorted(set.intersection(*(set(p["tracks"][arm][metric]) for p in g for arm in ARMS)))
            for idx, arm in enumerate(ARMS):
                if row == 0:
                    xx, values = x, u[:, idx]
                elif row == 1:
                    xx, values = np.arange(blocks+1), np.pad(u[:, idx].cumsum(axis=1), ((0, 0), (1, 0)))
                else:
                    xx, values = checkpoints, [[p["tracks"][arm][metric][k] for k in checkpoints] for p in g]
                avg, lo, hi = mean_ci(values)
                if row == 0:
                    lo = np.maximum(0, lo)
                color = COLORS[arm]
                ax.fill_between(xx, lo, hi, color=color, alpha=0.105, step="mid" if row == 0 else None)
                ax.plot(xx, avg, color=color, linestyle="-" if arm == "R5" else "--",
                        drawstyle="steps-mid" if row == 0 else "default", marker="o" if row >= 2 else None, markersize=3)
            if row == 0:
                ax.margins(y=0.30)
        axes[-1, col].set_xlabel("Arriving stream block")
    legend = [Line2D([0], [0], color=COLORS[arm], linestyle="-" if arm == "R5" else "--", label=label)
              for arm, label in zip(ARMS, ("R5 · health-guided", "R4 · compute-matched without health"), strict=True)]
    axes[-1, 1].legend(handles=legend, loc="upper right", bbox_to_anchor=(1, -0.29), frameon=False, ncol=2)
    fig.suptitle(f"{STREAMS[stream]} · matched-compute learning trajectories", fontsize=17, fontweight="bold")
    fig.savefig(output / f"{stream.lower()}_trajectories.png", dpi=200, facecolor="white")
    plt.close(fig)


def save_equal_update_plot(groups, output):
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10.5, 6.4), layout="constrained")
    fractions = np.linspace(0, 100, 21)
    palette = ("#006E65", "#8E3B66")
    for col, stream in enumerate(STREAMS):
        for row, (metric, label) in enumerate((("cka", "Δ CKA drift"), ("crank", "Δ centered RankMe"))):
            ax = axes[row, col]
            decorate(ax)
            ax.axhline(0, color="#394650", lw=0.8)
            for cost, color in zip(COSTS, palette, strict=True):
                avg, lo, hi = mean_ci([p["equal_update_geometry"][metric] for p in groups[(stream, cost)]])
                ax.fill_between(fractions, lo, hi, color=color, alpha=0.14)
                ax.plot(fractions, avg, color=color, label=f"R5 c = {cost:.2f}")
            ax.set_xlim(0, 100)
            if row == 0:
                ax.set_title(STREAMS[stream], loc="left", fontweight="bold")
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Share of each pair’s common update budget (%)")
    axes[0, 1].legend(frameon=False, loc="upper left")
    fig.suptitle("Representation geometry at equal update counts", fontsize=16, fontweight="bold")
    fig.savefig(output / "equal_update_geometry.png", dpi=200, facecolor="white")
    plt.close(fig)


def save_paired_endpoints(groups, output):
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.1), sharey=True, layout="constrained")
    for ax, metric in zip(axes, ("ft20", "linear", "knn"), strict=True):
        decorate(ax)
        ax.axvline(0, color="#41535F", lw=0.9)
        ax.set_title(ENDPOINTS[metric], loc="left", fontweight="bold")
        for i, (key, g) in enumerate(groups.items()):
            d = [p["deltas"][metric] for p in g]
            u = uncertainty(d)
            ax.scatter(d, i + np.linspace(-0.15, 0.15, 5), s=17, color="#8096AD", alpha=0.85, zorder=3)
            ax.plot([u["lo"], u["hi"]], [i, i], lw=1.5, color="#006E65")
            ax.scatter([u["mean"]], [i], marker="D", s=29, color="#006E65", zorder=4)
        ax.set_yticks(range(len(groups)), [pair_label(*key) for key in groups])
        ax.set_ylim(len(groups)-0.58, -0.44)
        ax.set_xlabel("Health-guided − no health")
    fig.suptitle("Individual paired differences and 95% intervals", fontsize=16, fontweight="bold")
    fig.savefig(output / "paired_endpoints.png", dpi=200, facecolor="white")
    plt.close(fig)


def save_redistribution(groups, output):
    fig, axes = plt.subplots(2, 2, sharex="col", sharey="row", figsize=(11.4, 6.6), layout="constrained")
    for col, cost in enumerate(COSTS):
        g = groups[("P121", cost)]
        phases = g[0]["phases"]
        n = len(phases)
        for ax in axes[:, col]:
            add_bands(ax, "P121", phases)
            decorate(ax)
            ax.axhline(0, color="#485560", lw=0.8)
            ax.set_xlim(0, n + 0.5)
        ax = axes[0, col]
        ax.set_title(f"R5 c = {cost:.2f}", loc="left", fontweight="bold")
        updates = np.array([p["updates"] for p in g])
        cumulative = np.pad((updates[:, 0] - updates[:, 1]).cumsum(axis=1), ((0, 0), (1, 0)))
        x = np.arange(n+1)
        avg, lo, hi = mean_ci(cumulative)
        ax.fill_between(x, lo, hi, color="#335B81", alpha=0.16, step="post")
        ax.step(x, avg, where="post", color="#335B81", lw=2)
        for at, text in ((13.5, "Daytime"), (28.5, "Dusk"), (43, "Night")):
            ax.text(at, 0.94, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#384752")
        ax.margins(y=0.24)

        ax = axes[1, col]
        for metric, name, color in (("linear", "Refit linear", "#914466"), ("knn", "Cosine kNN", "#006E65")):
            blocks = sorted(g[0]["track_delta"][metric])
            avg, lo, hi = mean_ci([[p["track_delta"][metric][k] for k in blocks] for p in g])
            ax.fill_between(blocks, lo, hi, color=color, alpha=0.14)
            ax.plot(blocks, avg, color=color, marker="o", markersize=3.5, label=name)
        ax.set_xlabel("Arriving stream block")

    axes[0, 0].set_ylabel("Δ cumulative updates")
    axes[1, 0].set_ylabel("Δ probe score (pp)")
    axes[1, 1].legend(frameon=False, loc="lower right")
    fig.suptitle("P1.2.1 · when the updates and probe differences appear", fontsize=16, fontweight="bold")
    fig.savefig(output / "p121_redistribution.png", dpi=200, facecolor="white")
    plt.close(fig)


def audit_stream_overlap(output):
    import sys

    sys.path.insert(0, str(ROOT.parent))
    from fmpc1_core import build_dwell_stream

    def sampled_images(stream):
        return {stream["image_names"][str(i)] for block in stream["blocks"] for batch in block["batches"] for i in batch}

    p121 = [sampled_images(load_json(ROOT.parent / f"training_inputs/p121-seed{seed}/stream.json")) for seed in SEEDS]
    s16 = [sampled_images(build_dwell_stream(seed)) for seed in SEEDS]
    p121_all, s16_all = set.union(*p121), set.union(*s16)
    report = {
        "p121_unique_union": len(p121_all), "s16_unique_union": len(s16_all), "union_intersection": len(p121_all & s16_all),
        "same_seed": [{"seed": seed, "p121_unique": len(p), "s16_unique": len(s), "shared_unique": len(p & s)}
                      for seed, p, s in zip(SEEDS, p121, s16, strict=True)],
        "within_stream_jaccard": {name: [{"seeds": [i, j], "jaccard": len(a & b) / len(a | b)}
                                         for (i, a), (j, b) in combinations(zip(SEEDS, sets, strict=True), 2)]
                                  for name, sets in (("P1.2.1", p121), ("s16", s16))},
    }
    (output / "stream_overlap.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/matched")
    parser.add_argument("--pair-index", type=Path, default=RESULTS / "matched_comparisons_5seed.json")
    parser.add_argument("--audit-image-overlap", action="store_true", help="Rebuild the s16 stream manifests and compare filenames.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = [analyze_pair(pair) for pair in load_json(args.pair_index)]
    assert sorted((e["stream"], e["health_cost"], e["seed"]) for e in entries) == sorted(product(STREAMS, COSTS, SEEDS))
    groups = {(stream, cost): sorted((e for e in entries if e["stream"] == stream and e["health_cost"] == cost), key=lambda e: e["seed"])
              for stream, cost in product(STREAMS, COSTS)}
    (args.output_dir / "analysis_data.json").write_text(
        json.dumps(entries, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    write_tables(groups, args.output_dir)
    for stream in STREAMS:
        save_trajectories(groups, stream, args.output_dir)
    save_equal_update_plot(groups, args.output_dir)
    save_paired_endpoints(groups, args.output_dir)
    save_redistribution(groups, args.output_dir)
    if args.audit_image_overlap:
        audit_stream_overlap(args.output_dir)
    print(f"Analyzed {len(entries)} pairs. Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
