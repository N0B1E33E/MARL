"""Plot frozen MAPPO training histories without additional smoothing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "tmp" / "poster_data"
OUTPUT_BASE = ROOT / "output" / "report" / "figures" / "mappo_revisions_training"
SKILL_ROOT = Path.home() / ".codex" / "skills" / "scientific-visualization"
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
sys.path.insert(0, str(SKILL_ROOT / "assets"))

from figure_export import export_figure
from style_presets import style_context


SERIES = (
    {"key": "v1", "file": "mappo_v1.csv", "label": "v1: initial", "color": "#666666", "linestyle": "--", "marker": "o", "linewidth": 1.0},
    {"key": "v2", "file": "mappo_v2_popart.csv", "label": "v2: PopArt", "color": "#AA3377", "linestyle": "-.", "marker": "s", "linewidth": 1.0},
    {"key": "v3", "file": "mappo_v3_fixed.csv", "label": "v3: revised", "color": "#D55E00", "linestyle": "-", "marker": "^", "linewidth": 1.5},
)


def contrast_on_white(color: str) -> float:
    rgb = [int(color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    luminance = sum(v * weight for v, weight in zip(linear, (0.2126, 0.7152, 0.0722)))
    return 1.05 / (luminance + 0.05)


def read_series(filename: str) -> tuple[list[dict], dict]:
    path = DATA_DIR / filename
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    records = [
        {
            "segment": int(row["segment_id"]),
            "update": int(row["update"]),
            "steps": int(row["environment_steps"]),
            "episodes": int(row["episodes"]),
            "win_rate_percent": 100.0 * float(row["recent_win_rate"]),
            "mean_return": float(row["recent_mean_return"]),
        }
        for row in rows
    ]
    for record in records:
        if not all(math.isfinite(record[key]) for key in ("steps", "win_rate_percent", "mean_return")):
            raise ValueError(f"Nonfinite observation in {path}: {record}")
    if any(b["steps"] <= a["steps"] for a, b in zip(records, records[1:])):
        raise ValueError(f"Environment steps must increase in {path}")
    gaps = [
        {"last_observed_update": a["update"], "next_observed_update": b["update"],
         "last_observed_step": a["steps"], "next_observed_step": b["steps"]}
        for a, b in zip(records, records[1:]) if b["segment"] != a["segment"]
    ]
    logged_step_intervals = [
        b["steps"] - a["steps"]
        for a, b in zip(records, records[1:]) if b["segment"] == a["segment"]
    ]
    adjacent_episode_counts = [
        b["episodes"] - a["episodes"]
        for a, b in zip(records, records[1:]) if b["segment"] == a["segment"]
    ]
    info = {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "record_count": len(records),
        "segment_ids": list(dict.fromkeys(row["segment"] for row in records)),
        "segment_gaps": gaps,
        "median_environment_steps_between_saved_points": statistics.median(logged_step_intervals),
        "logging_interval_definition": "Median spacing of consecutive saved observations within each segment; missing-data gaps are excluded.",
        "adjacent_logged_window_pairs": len(adjacent_episode_counts),
        "adjacent_overlapping_window_pairs": sum(n < 100 for n in adjacent_episode_counts),
        "completed_episodes_between_logged_points_min_max": [min(adjacent_episode_counts), max(adjacent_episode_counts)],
        "overlap_definition": "Two trailing 100-episode windows overlap when fewer than 100 new episodes separate their logged endpoints; only within-segment pairs are counted.",
        "endpoint": records[-1],
        "maximum_observed_training_win_rate": max(row["win_rate_percent"] for row in records),
    }
    return records, info


def build(overwrite: bool) -> dict:
    loaded = []
    source_records = []
    for series in SERIES:
        records, info = read_series(series["file"])
        loaded.append((series, records))
        source_records.append({"revision": series["key"], **info})

    provenance = {
        "purpose": "Two-column-width training figure in the ACM-format CS5180 course report.",
        "publisher": "None; no journal-specific compliance claimed.",
        "intended_width_inches": 6.8,
        "source_data": source_records,
        "variables": {
            "x": "Accepted team-environment transitions, expressed in millions.",
            "left_y": "Win rate in trailing training episodes, expressed as a percentage.",
            "right_y": "Mean undiscounted episode return in the same trailing training window.",
        },
        "estimator": "Saved rolling mean over the most recent up to 100 completed training episodes.",
        "replication": "One local training seed per revision. Adjacent logged v1/v2 windows overlap; adjacent logged v3 windows are disjoint. All observations still come from evolving policies in one run per revision.",
        "uncertainty": "No training-seed interval estimated from a single training trajectory per revision.",
        "transformations": ["environment_steps divided by 1,000,000", "recent_win_rate multiplied by 100"],
        "smoothing": "None added; all saved observations are plotted.",
        "logging_interval_caution": "Saved-point median spacing differs: v1 3,647 steps; v2 3,875 steps; v3 32,273.5 steps. v3 is sampled about 8-9 times less frequently in environment steps. Visual smoothness must not be interpreted as a comparison of training variance or as causal evidence of improved stability.",
        "missing_data": "Each segment_id is plotted separately; no line bridges the v2 logging gap.",
        "interpolation": "Straight line segments connect adjacent saved observations within each observed segment only.",
        "scope": "Implementation revisions, not a controlled single-factor ablation or greedy evaluation.",
        "palette": [
            {"revision": s["key"], "color": s["color"], "linestyle": s["linestyle"],
             "marker": s["marker"], "contrast_on_white": contrast_on_white(s["color"])}
            for s in SERIES
        ],
        "alt_text": "Two line plots compare trailing training win rate and mean return across three MAPPO revisions. v1 improves and later collapses near 1.24 million steps; v2 reaches a higher intermediate win rate and falls near 2.17 million steps; v3 ends at 1.61 million steps with a 43 percent trailing training win rate. The early v2 logging gap is left unconnected. Each revision has one training seed.",
        "caption_note": "These are rolling training statistics, separate from the 500-episode greedy evaluations. Adjacent logged windows overlap for v1/v2 and are disjoint for v3. Logging intervals differ: median spacing is approximately 3.6-3.9k environment steps for v1/v2 and 32.3k for v3, excluding the retained v2 logging gap. All saved points are plotted without additional smoothing; apparent curve smoothness is not a variance comparison. The revisions combine multiple changes and are not single-factor ablations.",
    }

    with style_context("default", palette_name="okabe_ito_on_white"):
        with plt.rc_context({
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
        }):
            fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.35), sharex=True)
            fig.subplots_adjust(left=0.085, right=0.985, bottom=0.25, top=0.76, wspace=0.31)
            fig.suptitle("MAPPO training: trailing windows of up to 100 episodes", fontsize=10.5, y=0.98)
            handles = []
            for series, records in loaded:
                handles.append(Line2D([], [], color=series["color"], linestyle=series["linestyle"],
                                      marker=series["marker"], markersize=3.3, linewidth=series["linewidth"],
                                      label=series["label"]))
                for segment in dict.fromkeys(row["segment"] for row in records):
                    points = [row for row in records if row["segment"] == segment]
                    x = [row["steps"] / 1_000_000 for row in points]
                    for ax, metric in zip(axes, ("win_rate_percent", "mean_return")):
                        ax.plot(x, [row[metric] for row in points], color=series["color"],
                                linestyle=series["linestyle"], linewidth=series["linewidth"],
                                marker=series["marker"], markersize=2.8,
                                markevery=max(1, len(points) // 7), markeredgewidth=0.5,
                                markerfacecolor="white", zorder=3 if series["key"] == "v3" else 2)
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3,
                       handlelength=2.8, columnspacing=1.8, frameon=False)
            for ax in axes:
                ax.set_xlim(0, 2.2)
                ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
                ax.set_xlabel("Environment steps (millions)")
                ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
                ax.set_axisbelow(True)
            axes[0].set_title("(a) Training win rate", loc="left", pad=7)
            axes[0].set_ylabel("Win rate (%)")
            axes[0].set_ylim(0, 60)
            axes[0].set_yticks([0, 20, 40, 60])
            max_return = max(row["mean_return"] for _, rows in loaded for row in rows)
            axes[1].set_title("(b) Training return", loc="left", pad=7)
            axes[1].set_ylabel("Mean episode return")
            axes[1].set_ylim(0, math.ceil(max_return / 5.0) * 5.0)
            axes[1].set_yticks(range(0, int(math.ceil(max_return / 5.0) * 5.0) + 1, 5))
            fig.text(0.5, 0.015,
                     "Adjacent logged windows: v1/v2 overlap; v3 are disjoint.\n"
                     "Median log spacing: v1/v2 ≈3.6–3.9k vs v3 ≈32.3k steps; one seed each.",
                     ha="center", va="bottom", fontsize=9, linespacing=1.25)
            report = export_figure(
                fig, OUTPUT_BASE, formats=["pdf", "png"], dpi=300,
                transparent=False, facecolor="white", bbox_inches=None,
                font_mode="truetype", overwrite=overwrite, mkdir=True,
                metadata={"Title": "MAPPO revision training histories", "Author": "Eric Chen"},
                provenance=provenance, write_manifest=True,
            )
            plt.close(fig)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true", help="Replace only these generated figure outputs.")
    args = parser.parse_args()
    print(json.dumps(build(args.overwrite), indent=2))
