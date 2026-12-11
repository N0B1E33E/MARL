"""Plot all frozen evaluation returns as outcome-conditioned empirical CDFs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/report/figures/conditional_returns"
SKILL_ROOT = Path.home() / ".codex/skills/scientific-visualization"
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
from figure_export import export_figure

CASES = (
    ("Q+FIX-sum", "#0072B2", "o", "evaluation_results/poster/qfix_update21830_steps8796203_seed10001_episodes500.json"),
    ("MAPPO v3", "#D55E00", "^", "evaluation_results/poster/mappo_update500_steps1613489_seed10001_episodes500.json"),
)


def build(overwrite: bool) -> dict:
    groups = []
    sources = []
    for model, color, marker, relative in CASES:
        path = ROOT / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload["episode_records"]
        assert len(records) == 500
        assert payload["evaluation_seed"] == 10001
        sources.append({"model": model, "path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "episodes": 500})
        for won, outcome, linestyle in ((True, "win", "-"), (False, "loss", "--")):
            values = np.array(sorted(float(row["episode_return"]) for row in records if bool(row["battle_won"]) == won))
            assert len(values) > 0 and np.isfinite(values).all()
            groups.append({"model": model, "outcome": outcome, "n": len(values), "values": values,
                           "color": color, "marker": marker, "linestyle": linestyle})

    with plt.rc_context({
        "font.family": "Arial", "font.size": 8,
        "axes.labelsize": 8.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    }):
        fig, ax = plt.subplots(figsize=(3.3, 2.7))
        fig.subplots_adjust(left=0.18, right=0.98, top=0.90, bottom=0.30)
        for group in groups:
            values = group["values"]
            unique, counts = np.unique(values, return_counts=True)
            cdf = np.cumsum(counts) / len(values)
            x = np.r_[0.0, unique, 30.0]
            y = np.r_[0.0, cdf, 1.0]
            # Sparse shape markers distinguish models in grayscale; all ECDF steps remain.
            marker_indices = np.unique(np.linspace(1, len(unique), 5, dtype=int))
            ax.step(x, y, where="post", color=group["color"], linestyle=group["linestyle"],
                    linewidth=1.25, marker=group["marker"], markersize=2.6,
                    markevery=marker_indices, markerfacecolor="white", markeredgewidth=0.6,
                    label=f"{group['model']} {group['outcome']} (n={group['n']})")
        ax.set(xlim=(0, 30), ylim=(0, 1.03), xticks=[0, 10, 20, 30], yticks=[0, .5, 1],
               xlabel="Episode return", ylabel="Fraction at or below return")
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title("Returns by battle outcome", loc="left", pad=5)
        handles, labels = ax.get_legend_handles_labels()
        # Column-major order groups both outcomes of the same model together.
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=2, frameon=False, fontsize=7.5, handlelength=2.0,
                   columnspacing=0.9, handletextpad=0.45, labelspacing=0.7)
        group_summary = []
        for group in groups:
            values = group["values"]
            group_summary.append({
                "model": group["model"], "outcome": group["outcome"], "n": group["n"],
                "mean": float(np.mean(values)), "median": float(np.median(values)),
                "q25": float(np.quantile(values, .25)), "q75": float(np.quantile(values, .75)),
                "min": float(values[0]), "max": float(values[-1]),
                "observations_sorted": values.tolist(),
                "color": group["color"], "marker": group["marker"], "linestyle": group["linestyle"],
            })
        provenance = {
            "purpose": "Single-column descriptive ECDF for the ACM-format CS5180 course report",
            "size_inches": [3.3, 2.7], "publisher": "Course report; no journal compliance claimed",
            "source_data": sources, "groups": group_summary,
            "estimator": "Empirical CDF within each observed win/loss group; every episode has equal weight within its group",
            "uncertainty": "No confidence band; curves describe the observed conditional distributions",
            "transformations": ["split on battle_won", "sort episode_return", "count repeated values exactly", "cumulative count divided by group n"],
            "exclusions": "None: all 1000 episodes are represented across the four groups",
            "smoothing": "None; empirical step functions, no density estimation or interpolation of observations",
            "replication": "500 evaluation episodes per checkpoint, one training seed per checkpoint; unequal training budgets",
            "caption": "Empirical return distributions for the two final checkpoints, split by battle outcome. Each curve is the fraction of that outcome group with return at or below the horizontal value; group sizes appear in the legend. Losses retain substantial positive reward, and winning returns also vary. These are observed distributions rather than confidence bands.",
            "alt_text": "Four empirical cumulative distribution curves show return for Q+FIX-sum wins and losses and MAPPO v3 wins and losses. Loss curves are left of win curves, but their ranges overlap. MAPPO v3's win curve is generally shifted toward larger returns than Q+FIX-sum's win curve, despite its lower overall win rate.",
        }
        result = export_figure(fig, OUTPUT, formats=["pdf", "png"], dpi=300,
                               transparent=False, facecolor="white", bbox_inches=None,
                               font_mode="truetype", overwrite=overwrite, mkdir=True,
                               provenance=provenance, write_manifest=True,
                               metadata={"Title": "Returns by battle outcome", "Author": "Eric Chen"})
        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = build(args.overwrite)
    print(json.dumps({"output": str(OUTPUT), "completed": True}))
