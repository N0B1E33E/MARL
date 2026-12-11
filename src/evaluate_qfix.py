from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

import torch

from src.algo.qfix import RecurrentQAgent
from src.envs.base import EnvInfo, MultiAgentEnv
from src.envs.smacv2 import SMACv2ProtocolError
from src.evaluation_metrics import (
    EvaluationMetrics,
    build_evaluation_metrics,
    format_evaluation_metrics,
    independent_difference_interval,
    wilson_score_interval,
)
from src.qfix_checkpoint import (
    QFIXCheckpointProgress,
    load_qfix_agent_checkpoint,
)
from src.runner.qfix_runner import QFIXEpisodeRunner
from src.train import build_environment, set_seed


BASELINE_ARM = "untrained_baseline"
CHECKPOINT_ARM = "checkpoint"
DEFAULT_EPISODES = 200
DEFAULT_EVALUATION_SEED = 10_001


@dataclass(frozen=True)
class EvaluationEpisode:
    schedule_index: int
    arm: str
    arm_episode_index: int
    episode_return: float
    battle_won: bool
    protocol_recoveries: int


@dataclass(frozen=True)
class QFIXComparison:
    baseline: EvaluationMetrics | None
    checkpoint: EvaluationMetrics
    win_rate_difference: float | None
    difference_ci_low: float | None
    difference_ci_high: float | None
    checkpoint_progress: QFIXCheckpointProgress
    episode_records: tuple[EvaluationEpisode, ...]


def _build_agent(
    env_info: EnvInfo,
    hidden_dim: int,
    device: torch.device,
) -> RecurrentQAgent:
    agent = RecurrentQAgent(
        obs_dim=env_info.obs_dim,
        n_agents=env_info.n_agents,
        n_actions=env_info.n_actions,
        hidden_dim=hidden_dim,
    ).to(device)
    agent.requires_grad_(False)
    agent.eval()
    return agent


def compare_untrained_and_checkpoint(
    checkpoint_path: str | Path,
    episodes_per_model: int = DEFAULT_EPISODES,
    evaluation_seed: int = DEFAULT_EVALUATION_SEED,
    device_name: str = "cpu",
    include_baseline: bool = True,
) -> QFIXComparison:
    """Compare an untrained policy with a checkpoint on SMACv2.

    The two policies receive equal numbers of greedy evaluation episodes in a
    randomized order while sharing one SMACv2 capability-distribution stream.
    Evaluation never creates a learner, optimizer, or replay buffer.
    """
    if episodes_per_model < 1:
        raise ValueError("episodes_per_model must be at least 1.")

    checkpoint = load_qfix_agent_checkpoint(checkpoint_path)
    environment_config = checkpoint.config["environment"]
    if environment_config["name"] != "smacv2":
        raise ValueError(
            "QFIX win-rate comparison requires a SMACv2 checkpoint."
        )

    hidden_dim = int(checkpoint.config["agent"]["hidden_dim"])
    max_protocol_recoveries = int(
        checkpoint.config["protocol_recovery"][
            "max_rebuilds_per_episode"
        ]
    )
    if max_protocol_recoveries < 0:
        raise ValueError(
            "Checkpoint protocol recovery limit cannot be negative."
        )

    device = torch.device(device_name)
    training_seed = int(environment_config["seed"])

    baseline_agent: RecurrentQAgent | None = None
    if include_baseline:
        set_seed(training_seed)
        baseline_agent = _build_agent(
            checkpoint.env_info,
            hidden_dim,
            device,
        )
    set_seed(training_seed)
    checkpoint_agent = _build_agent(
        checkpoint.env_info,
        hidden_dim,
        device,
    )
    checkpoint_agent.load_state_dict(checkpoint.agent_state)

    def create_environment() -> MultiAgentEnv:
        return build_environment(
            env_name="smacv2",
            seed=evaluation_seed,
            smac_race=environment_config["race"],
            smac_map=environment_config["map"],
            smac_n_units=int(environment_config["n_units"]),
            smac_n_enemies=int(environment_config["n_enemies"]),
            smac_difficulty=environment_config["difficulty"],
            smac_reward_sparse=bool(
                environment_config["reward_sparse"]
            ),
            smac_bootstrap_time_limit=bool(
                environment_config["bootstrap_time_limit"]
            ),
        )

    evaluated_arms = [CHECKPOINT_ARM]
    if include_baseline:
        evaluated_arms.insert(0, BASELINE_ARM)
    schedule = [
        arm
        for arm in evaluated_arms
        for _ in range(episodes_per_model)
    ]
    random.Random(evaluation_seed).shuffle(schedule)

    set_seed(evaluation_seed)
    env = create_environment()
    try:
        live_env_info = env.get_env_info()
        if live_env_info != checkpoint.env_info:
            raise RuntimeError(
                "Evaluation environment dimensions do not match the "
                f"checkpoint: expected {checkpoint.env_info}, "
                f"got {live_env_info}."
            )

        def build_runners(live_env: MultiAgentEnv) -> dict[str, QFIXEpisodeRunner]:
            live_runners = {
                CHECKPOINT_ARM: QFIXEpisodeRunner(
                    env=live_env,
                    agent=checkpoint_agent,
                    device=device,
                )
            }
            if baseline_agent is not None:
                live_runners[BASELINE_ARM] = QFIXEpisodeRunner(
                    env=live_env,
                    agent=baseline_agent,
                    device=device,
                )
            return live_runners

        runners = build_runners(env)
        returns = {arm: [] for arm in evaluated_arms}
        wins = {arm: 0 for arm in evaluated_arms}
        protocol_restarts = {arm: 0 for arm in evaluated_arms}
        arm_episode_counts = {arm: 0 for arm in evaluated_arms}
        episode_records: list[EvaluationEpisode] = []

        for schedule_index, arm in enumerate(schedule):
            recoveries = 0
            while True:
                try:
                    _, episode_return, battle_won = runners[
                        arm
                    ].collect_episode(epsilon=0.0)
                    break
                except SMACv2ProtocolError as error:
                    if recoveries >= max_protocol_recoveries:
                        raise RuntimeError(
                            "SMACv2 protocol recovery limit exceeded "
                            "during QFIX evaluation after "
                            f"{max_protocol_recoveries} environment "
                            "rebuilds."
                        ) from error

                    recoveries += 1
                    protocol_restarts[arm] += 1
                    replacement_env = create_environment()
                    replacement_info = replacement_env.get_env_info()
                    if replacement_info != checkpoint.env_info:
                        replacement_env.close()
                        raise RuntimeError(
                            "Recovered evaluation environment dimensions "
                            "do not match the checkpoint: expected "
                            f"{checkpoint.env_info}, got "
                            f"{replacement_info}."
                        )

                    old_env = env
                    env = replacement_env
                    old_env.close()
                    runners = build_runners(env)

            if battle_won is None:
                raise RuntimeError(
                    "Evaluation episode did not report info['battle_won']."
                )
            returns[arm].append(episode_return)
            wins[arm] += int(battle_won)
            episode_records.append(
                EvaluationEpisode(
                    schedule_index=schedule_index,
                    arm=arm,
                    arm_episode_index=arm_episode_counts[arm],
                    episode_return=float(episode_return),
                    battle_won=bool(battle_won),
                    protocol_recoveries=recoveries,
                )
            )
            arm_episode_counts[arm] += 1
            completed = schedule_index + 1
            if completed % 50 == 0 or completed == len(schedule):
                print(
                    f"QFIX evaluation progress: {completed}/{len(schedule)} "
                    "completed episodes."
                )

        checkpoint_metrics = build_evaluation_metrics(
            wins=wins[CHECKPOINT_ARM],
            returns=returns[CHECKPOINT_ARM],
            protocol_restarts=protocol_restarts[CHECKPOINT_ARM],
            bootstrap_seed=evaluation_seed + 2,
        )
        baseline_metrics: EvaluationMetrics | None = None
        difference: float | None = None
        difference_ci_low: float | None = None
        difference_ci_high: float | None = None
        if include_baseline:
            baseline_metrics = build_evaluation_metrics(
                wins=wins[BASELINE_ARM],
                returns=returns[BASELINE_ARM],
                protocol_restarts=protocol_restarts[BASELINE_ARM],
                bootstrap_seed=evaluation_seed + 1,
            )
            difference = (
                checkpoint_metrics.win_rate - baseline_metrics.win_rate
            )
            difference_ci_low, difference_ci_high = (
                independent_difference_interval(
                    baseline_metrics,
                    checkpoint_metrics,
                )
            )
        return QFIXComparison(
            baseline=baseline_metrics,
            checkpoint=checkpoint_metrics,
            win_rate_difference=difference,
            difference_ci_low=difference_ci_low,
            difference_ci_high=difference_ci_high,
            checkpoint_progress=checkpoint.progress,
            episode_records=tuple(episode_records),
        )
    finally:
        env.close()


def _format_metrics(label: str, metrics: EvaluationMetrics) -> str:
    return format_evaluation_metrics(label, metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare an untrained Q+FIX-sum agent with a trained "
            "checkpoint using greedy SMACv2 evaluation."
        )
    )
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Number of completed evaluation episodes per model.",
    )
    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=DEFAULT_EVALUATION_SEED,
        help="Seed for the balanced arm schedule and supported RNGs.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint-only",
        action="store_true",
        help="Evaluate only the trained checkpoint, without a baseline arm.",
    )
    parser.add_argument(
        "--output-json",
        help="Write aggregate metrics and per-episode results to this path.",
    )
    return parser.parse_args()


def _write_json_result(
    output_path: str | Path,
    args: argparse.Namespace,
    comparison: QFIXComparison,
) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metrics = {"checkpoint": asdict(comparison.checkpoint)}
    if comparison.baseline is not None:
        metrics["untrained_baseline"] = asdict(comparison.baseline)
    payload = {
        "algorithm": "qfix_sum",
        "checkpoint_path": str(Path(args.checkpoint_path).resolve()),
        "evaluation_seed": args.evaluation_seed,
        "episodes_per_evaluated_arm": args.episodes,
        "checkpoint_only": args.checkpoint_only,
        "checkpoint_progress": asdict(comparison.checkpoint_progress),
        "metrics": metrics,
        "episode_records": [
            asdict(record) for record in comparison.episode_records
        ],
    }
    with destination.open("x", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write("\n")
    return destination


def main() -> None:
    args = parse_args()
    evaluation_mode = (
        "checkpoint-only" if args.checkpoint_only else "randomized A/B"
    )
    print(
        f"Running {evaluation_mode} QFIX evaluation: "
        f"{args.episodes} greedy episodes per model."
    )
    comparison = compare_untrained_and_checkpoint(
        checkpoint_path=args.checkpoint_path,
        episodes_per_model=args.episodes,
        evaluation_seed=args.evaluation_seed,
        device_name=args.device,
        include_baseline=not args.checkpoint_only,
    )
    progress = comparison.checkpoint_progress
    if comparison.baseline is not None:
        print(_format_metrics("Untrained baseline", comparison.baseline))
    print(
        _format_metrics(
            (
                f"Checkpoint update {progress.completed_update}, "
                f"steps {progress.environment_steps}"
            ),
            comparison.checkpoint,
        )
    )
    if comparison.baseline is not None:
        print(
            "Win-rate difference (checkpoint - baseline) | "
            f"{comparison.win_rate_difference:+.4f} "
            f"({comparison.win_rate_difference * 100:+.2f} percentage points) "
            f"| 95% CI [{comparison.difference_ci_low:+.4f}, "
            f"{comparison.difference_ci_high:+.4f}]"
        )
        print(
            "Both arms used epsilon=0 and a randomized balanced order on one "
            "shared SMACv2 environment at a time; protocol restarts rebuild "
            "the capability stream, and episodes are not exact paired battles."
        )
    else:
        print(
            "The checkpoint used epsilon=0; protocol restarts rebuild the "
            "SMACv2 capability stream."
        )
    if args.output_json:
        output_path = _write_json_result(
            args.output_json,
            args,
            comparison,
        )
        print(f"Saved evaluation results: {output_path}")


if __name__ == "__main__":
    main()
