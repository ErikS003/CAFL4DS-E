"""Build and audit the cross-stream study from the verified edge archives."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import os
import random


ROOT = Path(os.environ.get("CAFL_E_CROSS_STREAM_DIR", Path(__file__).resolve().parent))
RESULTS = Path(os.environ.get("CAFL_E_RESULTS_DIR", ROOT.parent / "results"))
CONTROL = Path(os.environ.get("CAFL_E_E202_DIR", ROOT.parent / "e202"))
DATA = Path(os.environ.get("CAFL_E_BDD100K", "datasets/bdd100k"))
CACHE = Path(os.environ.get("CAFL_E_CLIP_CACHE_DIR", "datasets/cafl-clip-sequences"))
OUT = ROOT / "manifests"
BATCH = 32
K = 1024
SEED = 20261201
NAMES = ("Day", "Dusk", "Night", "Other", "Dwell", "Mixed", "Natural")
PLANS = {
    "S1": ("Short, repetitive", ("Day", "Dwell", "Dwell", "Dwell")),
    "S2": ("Short, diverse", ("Mixed",) * 4),
    "S3": ("Day to night", ("Day",) * 3 + ("Night",) * 3),
    "S4": ("Night to day", ("Night",) * 3 + ("Day",) * 3),
    "S5": ("Recurring regimes", ("Day", "Day", "Night", "Night", "Day", "Night")),
    "S6": ("Late abrupt shift", ("Day",) * 5 + ("Night",)),
    "S7": ("Long, heterogeneous", ("Day", "Other", "Dusk", "Night", "Other", "Day", "Dwell", "Dusk", "Night", "Other")),
    "D1": ("Development: short, diverse", ("Mixed",) * 3),
    "D2": ("Development: repetitive with shift", ("Day", "Dwell", "Night")),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise RuntimeError(f"Existing manifest would change: {path}. Preserve it before changing the study design.")
    if not path.exists():
        stage = path.with_suffix(".tmp")
        stage.write_text(content, encoding="utf-8", newline="\n")
        stage.replace(path)


def clip_ids(names):
    return {Path(name).stem for name in names}


def names_in_batch_manifest(stream, batches):
    return {stream["image_names"][str(i)] for batch in batches for i in batch}


def manifest_sources():
    possible = {}
    for seed in range(1, 6):
        p121 = read(RESULTS / f"p121-seed{seed}/stream.json")
        for block in p121["blocks"]:
            eras = {int(i) for i in block["era_frames"]}
            for name in names_in_batch_manifest(p121, block["batches"]):
                possible.setdefault(name, eras.copy()).intersection_update(eras)
    if any(not names for names in possible.values()):
        raise ValueError("The archived P1.2.1 block assignments disagree")

    e203 = read(CONTROL / "e203/stream.json")
    archived = clip_ids(set(possible) | set().union(*(names_in_batch_manifest(e203, batches) for batches in e203["streams"].values())))
    bank_files = {key: [e203["image_names"][str(i)] for i in ids] for key, ids in e203["banks"].items()}
    calibration = clip_ids(read(RESULTS / "t4_final_5seed/disjoint_cal/disjoint_manifest.json")["images"])
    audit = {p.stem for p in (DATA / "images/100k/val").glob("*.jpg")}
    banned = calibration | audit | clip_ids(name for names in bank_files.values() for name in names)
    assert len(banned) >= len(calibration) + len(audit)
    present = {p.name for p in (DATA / "images/100k/train").glob("*.jpg") if p.is_file()}
    eligible = {name: next(iter(eras)) for name, eras in possible.items() if len(eras) == 1 and name in present and Path(name).stem not in banned}
    return eligible, bank_files, archived, banned


def natural_windows(archived, banned):
    manifest = read(CACHE / "data-manifest.json")
    lo, hi = manifest["train_frame_range"]
    windows = []
    for row in sorted(manifest["splits"]["train"], key=lambda r: r["clip_id"]):
        clip = row["clip_id"]
        if clip in archived or clip in banned or not row["continuous_screen_pass"]:
            continue
        file = Path(row["frames_path"])
        if not file.is_file() or not file.resolve().is_relative_to(CACHE.resolve()):
            raise FileNotFoundError(file)
        end = hi - ((hi - lo) % BATCH)
        assert 0 < end - lo <= K and row["shape"][0] >= end
        pts = [frame[2] for frame in row["source_frames"][lo:end]]
        assert all(a <= b for a, b in zip(pts, pts[1:]))
        windows.append({"clip_id": clip, "file": str(file), "first": lo, "stop": end,
                        "video_sha256": row["video_sha256"], "frames_sha256": row["frames_sha256"],
                        "duration_seconds": pts[-1] - pts[0]})
    if len(windows) < 2 or len({w["video_sha256"] for w in windows}) != len(windows):
        raise ValueError("S8 requires at least two unique, disjoint chronological clips")
    return windows


def audit_split():
    audit = read(CONTROL / "phase-a-validation-split.json")
    fit = list(audit["fit"])
    random.Random(SEED).shuffle(fit)
    dev, shared = fit[:160], fit[160:]
    test = audit["test"]
    assert len(set(shared + dev + test)) == len(shared) + len(dev) + len(test)
    return {"fit": sorted(shared), "development_query": sorted(dev), "test_query": sorted(test)}


def make_manifest(key, label, pattern, bank_files, rng, available, windows=None):
    images = []
    index = {}

    def id_for(name):
        if name not in index:
            index[name] = len(images)
            images.append(name)
        return index[name]

    def choose(n, lower, upper):
        pool = sorted(name for name, era in available.items() if lower <= era < upper)
        if len(pool) < n:
            raise ValueError(f"{key} needs {n} clips with eras {lower}–{upper-1}, and {len(pool)} are available")
        return [(name, available.pop(name)) for name in rng.sample(pool, n)]

    blocks, clips = [], set()
    for k, phase in enumerate(pattern):
        block = {"block": k, "regime": NAMES.index(phase), "mode": "dwell" if phase == "Dwell" else "fresh", "phase": phase}
        if phase == "Natural":
            window = windows[k]
            clips.add(window["clip_id"])
            block.update(video=window, frames=window["stop"] - window["first"], unique_frames=window["stop"] - window["first"])
        else:
            if phase == "Mixed":
                chosen = [item for lo, hi in ((0, 1), (1, 6), (12, 13), (13, 18)) for item in choose(K//4, lo, hi)]
                rng.shuffle(chosen)
            else:
                lo, hi = {"Day": (0, 6), "Dusk": (6, 12), "Night": (12, 18), "Other": (2, 6), "Dwell": (0, 6)}[phase]
                chosen = choose(64 if phase == "Dwell" else K, lo, hi)
            clips.update(clip_ids(name for name, _ in chosen))
            slots = [(rng.sample(chosen, BATCH) if phase == "Dwell" else chosen[i:i+BATCH]) for i in range(0, K, BATCH)]
            block.update(batches=[[id_for(name) for name, _ in batch] for batch in slots], frames=K,
                         unique_frames=len(chosen), era_counts=dict(sorted(Counter(era for batch in slots for _, era in batch).items())))
        blocks.append(block)
    banks = {g: [id_for(name) for name in names] for g, names in bank_files.items()}
    assert not (clips & clip_ids(name for names in bank_files.values() for name in names))
    return {"id": key, "name": label, "partition": "development" if key.startswith("D") else "test",
            "blocks": blocks, "image_names": dict(enumerate(images)), "regime_banks": banks, "clip_ids": sorted(clips)}


def draw_timeline(suite):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    colors = dict(zip(NAMES, ("#F6CB6D", "#DE936B", "#7797BD", "#83AA93", "#8E839C", "#BAC6B4", "#0F7372"), strict=True))
    fig, ax = plt.subplots(figsize=(11.5, 5.3), layout="constrained")
    tests = [m for m in suite if m["partition"] == "test"]
    for y, m in enumerate(tests):
        t = 0
        for b in m["blocks"]:
            width = b["frames"] / K
            colors_for_block = ("Day", "Other", "Night", "Night") if b["phase"] == "Mixed" else (b["phase"],)
            for ix, tag in enumerate(colors_for_block):
                count = len(colors_for_block)
                ax.add_patch(Rectangle((t+0.025, y-0.31+ix*0.62/count), width-0.05, 0.62/count,
                                       facecolor=colors[tag], linewidth=0))
            t += width
        ax.text(t+0.16, y, f"{len(m['blocks'])} blocks", va="center", fontsize=9, color="#3B5050")
    ax.set_yticks(range(len(tests)), [f"{m['id']}  {m['name']}" for m in tests])
    ax.set_ylim(len(tests)-0.42, -0.57)
    ax.set_xlim(0, 11.6)
    ax.set_xticks(range(11))
    ax.set_xlabel("Cumulative arrivals (1 unit = 1,024 frames)")
    ax.grid(axis="x", color="#DCE5E5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(facecolor=colors[name], label=name) for name in ("Dwell", "Day", "Dusk", "Night", "Other", "Natural")],
              loc="upper center", bbox_to_anchor=(0.5,-0.13), frameon=False, ncol=6)
    fig.suptitle("Cross-stream robustness of health-guided learning", fontsize=17, weight="bold")
    fig.savefig(ROOT / "stream_timeline.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true", help="Build S1–S7 and D1/D2 without the natural-stream cache.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    eligible, banks, archive, banned = manifest_sources()
    windows = [] if args.synthetic_only else natural_windows(archive, banned)
    reserved = {w["clip_id"] for w in windows}
    # S8 clip IDs are excluded before any synthetic or development allocation.
    remaining = {name: era for name, era in eligible.items() if Path(name).stem not in reserved}
    rng = random.Random(SEED)
    suite = [make_manifest(id_, name, phases, banks, rng, remaining) for id_, (name, phases) in PLANS.items()]
    if windows:
        s8 = make_manifest("S8", "Independent natural (pilot)", ("Natural",) * len(windows), banks, rng, remaining, windows)
        assert not (set(s8["clip_ids"]) & archive)
        suite.insert(7, s8)
    for l, r in combinations(suite, 2):
        if set(l["clip_ids"]) & set(r["clip_ids"]):
            raise ValueError(f"Clip leakage between {l['id']} and {r['id']}")
    for m in suite:
        assert not (set(m["clip_ids"]) & banned)
        save(OUT / f"{m['id']}.json", m)
    split = audit_split()
    save(OUT / "audit_split.json", split)
    summary = [{"id": m["id"], "name": m["name"], "partition": m["partition"],
                "blocks": len(m["blocks"]), "arrivals": sum(b["frames"] for b in m["blocks"]),
                "source_clips": len(m["clip_ids"]), "unique_frames": sum(b["unique_frames"] for b in m["blocks"]),
                "historical_clip_overlap": len(set(m["clip_ids"]) & archive),
                "sha256": hashlib.sha256((OUT / f"{m['id']}.json").read_bytes()).hexdigest()}
               for m in suite]
    save(OUT / "suite.json", {"construction_seed": SEED, "batch_size": BATCH, "max_block_frames": K,
                             "clip_overlap_between_streams": 0, "calibration_or_audit_overlap": 0,
                             "labeled_audit_counts": {key: len(value) for key, value in split.items()}, "streams": summary})
    save(OUT / "controllers.json", {
        "Frozen": {"policy": "frozen"}, "Full pass": {"policy": "full_pass", "replay": 0},
        "R3b": {"policy": "fixed", "updates": "development_selected", "grid": [4, 8, 16, 24, 32]},
        "R4-A": {"policy": "mpc", "health": False, "c": 0.75},
        "R4-B": {"policy": "mpc", "health": False, "c": "development_selected", "grid": [0.50, 0.75, 1.00, 1.25, 1.50]},
        "R5": {"policy": "mpc", "health": True, "c": 0.75},
        "adaptive_shared": {"score_frames": 128, "batch_size": 32, "replay_after_first_block": 0.50,
                            "action_grid": [0, 4, 8, 12, 16, 24, 32], "saturation_scaling": False},
        "selection": {"streams": ["D1", "D2"], "primary": "mean endpoint FT20 on development queries",
                      "tie_breakers": ["fewer mean gradient updates", "smaller numeric candidate"]},
    })
    draw_timeline(suite)
    for m in summary:
        print(f"{m['id']}: {m['blocks']} blocks, {m['arrivals']} arrivals, {m['source_clips']} clips")
    print(f"Manifests audited and saved at {OUT}")


if __name__ == "__main__":
    main()
