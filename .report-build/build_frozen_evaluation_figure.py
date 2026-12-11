"""Plot verified endpoint evaluations beside the digitized Q+FIX paper curve."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/report/figures"
STYLE = {
    "font.family": "Arial", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
}
MODELS = {
    "Q+FIX-sum": ("#0072B2", "o"),
    "MAPPO v1": ("#333333", "X"),
    "MAPPO v2": ("#AA3377", "s"),
    "MAPPO v3": ("#D55E00", "^"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    evidence_path = ROOT / "output/report/data/report_evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    specifications = (
        ("winrate", "win_rate", "win_rate_ci_low", "win_rate_ci_high", 100.0, "Greedy win rate (%)", (-3, 100)),
        ("return", "mean_return", "mean_return_ci_low", "mean_return_ci_high", 1.0, "Mean episode return", (-0.5, 21)),
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
        fig.subplots_adjust(left=0.085, right=0.98, bottom=0.30, top=0.86, wspace=0.30)
        for ax, (suffix, key, lo_key, hi_key, multiplier, label, limits) in zip(axes, specifications):
            paper = read_csv(ROOT / f"tmp/poster_data/qfix_paper_5v5_terran_{suffix}.csv")
            x = [int(row["environment_steps"]) / 1e6 for row in paper]
            y = [float(row["paper_mean"]) * multiplier for row in paper]
            lower = [float(row["paper_ci_low"]) * multiplier for row in paper]
            upper = [float(row["paper_ci_high"]) * multiplier for row in paper]
            ax.fill_between(x, lower, upper, color="#0072B2", alpha=0.17, linewidth=0)
            ax.plot(x, y, color="#0072B2", linewidth=1.4, zorder=1)
            for record in evidence["frozen_evaluations"]:
                color, marker = MODELS[record["model"]]
                estimate = record[key] * multiplier
                # Wilson's exact zero endpoint can differ from zero by machine epsilon.
                low_error = max(0.0, (record[key] - record[lo_key]) * multiplier)
                high_error = max(0.0, (record[hi_key] - record[key]) * multiplier)
                ax.errorbar(
                    record["environment_steps"] / 1e6, estimate,
                    yerr=[[low_error], [high_error]], fmt=marker, color=color,
                    markersize=5.5, capsize=3, elinewidth=1.2, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.4,
                )
            ax.set(xlabel="Environment steps (millions)", ylabel=label,
                   xlim=(0, 10.1), ylim=limits, xticks=[0, 2, 4, 6, 8, 10])
            ax.grid(axis="y", color="#dddddd", linewidth=0.55)
            ax.set_axisbelow(True)
        axes[0].set_title("(a) Win rate", loc="left", fontweight="bold")
        axes[1].set_title("(b) Dense return", loc="left", fontweight="bold")
        handles = [Line2D([0], [0], color="#0072B2", linewidth=1.4, label="Q+FIX paper mean + 95% CI")]
        for label, (color, marker) in MODELS.items():
            handles.append(Line2D([0], [0], color=color, marker=marker, linestyle="None", markersize=5.5, label=label + " endpoint"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=3, frameon=False, fontsize=8.1, handlelength=1.6, columnspacing=1.3)
        fig.savefig(OUT / "frozen_evaluations_and_paper.pdf", dpi=300)
        fig.savefig(OUT / "frozen_evaluations_and_paper.png", dpi=300)
        plt.close(fig)
    manifest = {
        "figure": "frozen_evaluations_and_paper",
        "provisional_size_inches": [6.8, 3.2],
        "destination": "CS5180 course report; adapt final size to user-supplied template",
        "sources": [str(evidence_path), "tmp/poster_data/qfix_paper_5v5_terran_winrate.csv", "tmp/poster_data/qfix_paper_5v5_terran_return.csv"],
        "matplotlib_version": matplotlib.__version__,
        "transformations": ["steps divided by 1e6", "win rates multiplied by 100", "no extra smoothing", "negative error extent below machine precision clipped to zero"],
        "caption": "Frozen checkpoint evaluations at their actual training budgets, with 500 greedy episodes per checkpoint. Local win-rate whiskers are Wilson 95% intervals and return whiskers are percentile-bootstrap 95% intervals over evaluation episodes for one training seed. The Q+FIX paper mean and band were digitized from the arXiv v1 figure, summarize five training seeds, and use a different evaluation protocol. Endpoints are not connected. The v1 and v2 policies are the saved endpoints after training regression, not the policies at their peak rolling training win rates. This is an unequal-budget descriptive comparison.",
    }
    (OUT / "frozen_evaluations_and_paper.provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(OUT / "frozen_evaluations_and_paper.pdf")


if __name__ == "__main__":
    main()
