"""Verify and collect report data without modifying training or raw results."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/report/data"
RUNS = (
    ("Q+FIX-sum", "evaluation_results/poster/qfix_update21830_steps8796203_seed10001_episodes500.json"),
    ("MAPPO v1", "evaluation_results/report_revisions_20261210/mappo_v1_update3410_steps1241274_seed10001_episodes500.json"),
    ("MAPPO v2", "evaluation_results/report_revisions_20261210/mappo_v2_update5600_steps2169704_seed10001_episodes500.json"),
    ("MAPPO v3", "evaluation_results/poster/mappo_update500_steps1613489_seed10001_episodes500.json"),
)
TRAINING = (
    ("MAPPO v1", "tmp/poster_data/mappo_v1.csv"),
    ("MAPPO v2", "tmp/poster_data/mappo_v2_popart.csv"),
    ("MAPPO v3", "tmp/poster_data/mappo_v3_fixed.csv"),
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def interpolate(rows: list[dict[str, str]], step: int) -> float:
    for lower, upper in zip(rows, rows[1:]):
        x0, x1 = int(lower["environment_steps"]), int(upper["environment_steps"])
        if x0 <= step <= x1:
            ratio = (step - x0) / (x1 - x0)
            return float(lower["paper_mean"]) * (1 - ratio) + float(upper["paper_mean"]) * ratio
    raise ValueError(f"Step {step} is outside the source curve")


def linear_quantile(values: list[float], probability: float) -> float | None:
    """Use linear interpolation between order statistics, as in NumPy's default."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def episode_window(row: dict[str, str]) -> dict[str, int | float]:
    completed = int(row["episodes"])
    return {
        "update": int(row["update"]),
        "environment_steps": int(row["environment_steps"]),
        "completed_episodes": completed,
        "window_first_episode": max(1, completed - 99),
        "window_last_episode": completed,
        "rolling_win_rate": float(row["recent_win_rate"]),
        "rolling_mean_return": float(row["recent_mean_return"]),
    }


def main() -> None:
    rows = []
    conditional_rows = []
    mixtures = []
    checkpoint_progress = {}
    source_hashes = {}
    for label, relative in RUNS:
        path = ROOT / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        episodes = payload["episode_records"]
        metric = payload["metrics"]["checkpoint"]
        progress = payload["checkpoint_progress"]
        assert payload["checkpoint_only"] is True
        assert payload["evaluation_seed"] == 10001
        assert len(episodes) == metric["episodes"] == 500
        assert all(item["arm"] == "checkpoint" for item in episodes)
        assert [item["arm_episode_index"] for item in episodes] == list(range(500))
        wins = sum(bool(item["battle_won"]) for item in episodes)
        returns = [float(item["episode_return"]) for item in episodes]
        assert all(math.isfinite(value) for value in returns)
        assert wins == metric["wins"]
        assert abs(wins / 500 - metric["win_rate"]) < 1e-12
        assert abs(math.fsum(returns) / 500 - metric["mean_return"]) < 1e-10
        assert sum(item["protocol_recoveries"] for item in episodes) == metric["protocol_restarts"]
        row = {
            "model": label,
            "checkpoint_update": progress["completed_update"],
            "environment_steps": progress["environment_steps"],
            "evaluation_seed": payload["evaluation_seed"],
            **metric,
            "source": relative,
        }
        rows.append(row)
        checkpoint_progress[label] = {"source": relative, **progress}
        source_hashes[relative] = digest(path)

        grouped = {}
        for outcome, battle_won in (("win", True), ("loss", False)):
            selected = [float(item["episode_return"]) for item in episodes
                        if bool(item["battle_won"]) == battle_won]
            group = {
                "model": label,
                "outcome": outcome,
                "n": len(selected),
                "mean_return": math.fsum(selected) / len(selected) if selected else None,
                "median_return": linear_quantile(selected, 0.5),
                "q25_return": linear_quantile(selected, 0.25),
                "q75_return": linear_quantile(selected, 0.75),
                "min_return": min(selected) if selected else None,
                "max_return": max(selected) if selected else None,
                "source": relative,
            }
            conditional_rows.append(group)
            grouped[outcome] = group
        win_contribution = wins / 500 * grouped["win"]["mean_return"] if wins else 0.0
        losses = 500 - wins
        loss_contribution = losses / 500 * grouped["loss"]["mean_return"] if losses else 0.0
        reconstructed = win_contribution + loss_contribution
        assert abs(reconstructed - metric["mean_return"]) < 1e-10
        mixtures.append({
            "model": label,
            "p_win": wins / 500,
            "p_loss": losses / 500,
            "win_weighted_contribution": win_contribution,
            "loss_weighted_contribution": loss_contribution,
            "reconstructed_mean_return": reconstructed,
            "reported_mean_return": metric["mean_return"],
            "absolute_residual": abs(reconstructed - metric["mean_return"]),
        })

    training = []
    training_by_model = {}
    for label, relative in TRAINING:
        data = read_csv(ROOT / relative)
        training_by_model[label] = data
        peak = max(data, key=lambda row: float(row["recent_win_rate"]))
        last = data[-1]
        adjacent_pairs = [(left, right) for left, right in zip(data, data[1:])
                          if left["segment_id"] == right["segment_id"]]
        step_intervals = [
            int(right["environment_steps"]) - int(left["environment_steps"])
            for left, right in adjacent_pairs
        ]
        episode_intervals = [int(right["episodes"]) - int(left["episodes"])
                             for left, right in adjacent_pairs]
        overlapping_pairs = sum(
            max(1, int(right["episodes"]) - 99) <= int(left["episodes"])
            for left, right in adjacent_pairs
        )
        progress = checkpoint_progress[label]
        best_update = progress.get("best_update")
        best_window = {
            "source": progress["source"],
            "available": best_update is not None,
            "update": best_update,
            "rolling_win_rate": progress.get("best_training_win_rate"),
            "rolling_mean_return": progress.get("best_training_return"),
            "note": "Metadata from the evaluated checkpoint; distinct from peaks among sampled CSV log rows",
        }
        training.append({
            "model": label,
            "source": relative,
            "logged_rows": len(data),
            "segments": len({row["segment_id"] for row in data}),
            "peak_rolling_win_rate": float(peak["recent_win_rate"]),
            "peak_update": int(peak["update"]),
            "peak_environment_steps": int(peak["environment_steps"]),
            "peak_scope": "Maximum among the saved CSV rows, not necessarily the maximum over all training updates",
            "checkpoint_best_training_window": best_window,
            "endpoint_update": int(last["update"]),
            "endpoint_environment_steps": int(last["environment_steps"]),
            "endpoint_rolling_win_rate": float(last["recent_win_rate"]),
            "endpoint_rolling_return": float(last["recent_mean_return"]),
            "max_logged_critic_loss": max(float(row["critic_loss"]) for row in data),
            "median_environment_steps_between_logged_points": statistics.median(step_intervals),
            "window_overlap": {
                "same_segment_adjacent_pairs": len(adjacent_pairs),
                "overlapping_pairs": overlapping_pairs,
                "disjoint_pairs": len(adjacent_pairs) - overlapping_pairs,
                "min_new_episodes_between_points": min(episode_intervals),
                "max_new_episodes_between_points": max(episode_intervals),
                "method": "Compare inclusive last-100-episode ranges; exclude pairs across logging gaps",
            },
            "sampling_note": (
                "Trailing windows of up to 100 training episodes; all same-segment adjacent saved windows overlap"
                if overlapping_pairs == len(adjacent_pairs) else
                "Trailing windows of up to 100 training episodes; all adjacent saved windows are disjoint; disjointness does not establish statistical independence"
                if overlapping_pairs == 0 else
                "Trailing windows of up to 100 training episodes; overlap varies between saved points"
            ),
        })
        source_hashes[relative] = digest(ROOT / relative)

    v3_windows = [episode_window(next(row for row in training_by_model["MAPPO v3"]
                                      if int(row["update"]) == update))
                  for update in (250, 260)]
    windows_overlap = v3_windows[1]["window_first_episode"] <= v3_windows[0]["window_last_episode"]
    assert not windows_overlap
    v3_window_comparison = {
        "source": "tmp/poster_data/mappo_v3_fixed.csv",
        "windows": v3_windows,
        "new_completed_episodes": v3_windows[1]["completed_episodes"] - v3_windows[0]["completed_episodes"],
        "overlap": windows_overlap,
        "note": "Return increases while win rate falls between two disjoint training windows under different policies",
    }

    conditional_evidence = {
        "summaries": conditional_rows,
        "mixture_identity": "mean_return = p_win * mean_return_given_win + (1-p_win) * mean_return_given_loss",
        "mixture_checks": mixtures,
        "quantile_method": "Linear interpolation between sorted values at index (n-1)*p",
        "empty_group_convention": "An outcome with n=0 has null summary statistics and zero weighted contribution; no outcome distribution is inferred",
        "interpretation": [
            "These are descriptive summaries of the same 500 completed episodes per checkpoint",
            "Positive loss returns and varying win-conditional returns affect the overall mean separately from win frequency",
            "The retained records lack damage, kill, team-composition and per-step reward breakdowns; specific combat behavior cannot be inferred",
            "MAPPO v1 has no wins and v2 has only six wins; avoid smooth density estimates that suggest strong distributional evidence for those groups",
        ],
        "source_sha256": {relative: source_hashes[relative] for _, relative in RUNS},
    }

    match_step = 1613489
    win_file = "tmp/poster_data/qfix_paper_5v5_terran_winrate.csv"
    return_file = "tmp/poster_data/qfix_paper_5v5_terran_return.csv"
    paper_win = interpolate(read_csv(ROOT / win_file), match_step)
    paper_return = interpolate(read_csv(ROOT / return_file), match_step)
    source_hashes[win_file] = digest(ROOT / win_file)
    source_hashes[return_file] = digest(ROOT / return_file)
    test_path = ROOT / "evaluation_results/report_revisions_20261210/implementation_checks.xml"
    test_suites = ET.parse(test_path).getroot()
    tests = [{"name": element.attrib["name"], "passed": element.find("failure") is None and element.find("error") is None and element.find("skipped") is None} for element in test_suites.iter("testcase")]
    evidence = {
        "report_brief": {
            "language": "English",
            "main_text_pages": "5-6 page main report, with a separate optional reproducibility appendix",
            "format": "Overleaf LaTeX, ACM sigconf nonacm structure from the uploaded CS6120 report",
            "writing_style": "Plain English, direct first-person sole-author voice, natural relative clauses; do not copy the template's prose style",
            "author": "Eric Chen",
            "email": "chen.zeyu@northeastern.edu",
            "course": "CS5180",
            "instructor": "Robert Platt",
            "semester": "Fall 2026",
            "emphasis": "Implementation and empirical results, including detailed recurrent MAPPO v1/v2/v3 iteration",
            "unequal_budget_reason_user_confirmed": "Repeated MAPPO restarts and repairs, compute and runtime constraints",
            "reflection_choices": ["A: policy/value-mask semantics", "E: experimental limitations", "F: matched budgets, multiple seeds and controlled ablations", "C: value normalization and numerical diagnosis"],
        },
        "frozen_evaluations": rows,
        "conditional_return_analysis": conditional_evidence,
        "training_revisions": training,
        "v3_update250_260_window_comparison": v3_window_comparison,
        "approximate_paper_comparison": {
            "environment_steps": match_step,
            "paper_win_rate": paper_win,
            "paper_mean_return": paper_return,
            "paper_minus_local_mappo_percentage_points": 100 * (paper_win - rows[3]["win_rate"]),
            "method": "Linear interpolation between digitized SVG points at 1.6M and 1.7M steps",
            "limitation": "Five-training-seed paper curve versus one local checkpoint evaluated over 500 episodes; uncertainty definitions differ",
        },
        "historical_console_reported_ab": [
            {"model": "Q+FIX-sum", "update": 2410, "environment_steps": 857092, "episodes_per_arm": 200, "trained_wins": 69, "baseline_wins": 0, "trained_mean_return": 13.8278, "baseline_mean_return": 1.4781},
            {"model": "Basic feedforward MAPPO", "update": 11630, "environment_steps": 2977280, "episodes_per_arm": 200, "trained_wins": 41, "baseline_wins": 0, "trained_mean_return": 9.6324, "baseline_mean_return": 0.3470},
        ],
        "historical_ab_provenance": "User-provided console-output transcripts in this conversation; raw per-episode records not found locally",
        "project_scope_history": {
            "proposal_source": "../Final Project Proposal.pdf",
            "proposed": "QMIX and MAPPO on SMACv2 and a small benchmark such as Dec-Tiger",
            "completed_report_scope": "Q+FIX-sum and MAPPO on SMACv2 Terran 5v5, with three recurrent MAPPO revisions",
            "note": "Describe the final implemented scope accurately; do not present the proposed additional benchmark as completed",
        },
        "implementation_checks": tests,
        "source_sha256": source_hashes,
        "interpretation": [
            "v1/v2 500-episode evaluations use endpoint checkpoints after observed regression; peak training windows are different policies",
            "v3 500-episode evaluation uses frozen latest.pt at update 500, not best.pt",
            "Multiple changes between revisions prevent single-factor causal attribution",
            "Logging intervals differ across revisions; visual smoothness is not a direct comparison of training variance",
            "Adjacent saved windows overlap in v1/v2 within continuous segments and are disjoint in v3",
            "v3 sampled-log peak is 43%, while checkpoint best-window metadata records 50% at update 449",
            "v3 was frozen before the environment-step count at which v2 collapsed; sustained long-run stability is not established",
            "Local evaluation intervals characterize episode sampling for one trained seed, not variation across training seeds",
            "500-episode checkpoint-only evaluations have no untrained baseline arm",
            "Different environment-step budgets prevent a matched-budget local ranking",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "frozen_evaluations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (OUTPUT / "conditional_returns.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(conditional_rows[0]))
        writer.writeheader()
        writer.writerows(conditional_rows)
    (OUTPUT / "conditional_returns.json").write_text(json.dumps(conditional_evidence, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "report_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['model']}: {row['wins']}/500, win rate={row['win_rate']:.4f}, return={row['mean_return']:.4f}, steps={row['environment_steps']}")
    print(f"Verified report data saved to {OUTPUT}")


if __name__ == "__main__":
    main()
