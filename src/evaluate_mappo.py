from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch

from src.algo.MAPPO.actor import Actor
from src.checkpoint import (
    CheckpointProgress,
    load_mappo_actor_checkpoint,
)
from src.envs.base import EnvInfo, MultiAgentEnv
from src.envs.smacv2 import SMACv2ProtocolError
from src.evaluation_metrics import (
    EvaluationMetrics,
    build_evaluation_metrics,
    format_evaluation_metrics,
    independent_difference_interval,
)
from src.train import build_environment, set_seed


BASELINE_ARM = "untrained_baseline"
CHECKPOINT_ARM = "checkpoint"
DEFAULT_EPISODES = 200
DEFAULT_EVALUATION_SEED = 10_001
MAX_PROTOCOL_RECOVERIES_PER_EPISODE = 3


@dataclass(frozen=True)
class MAPPOComparison:
    baseline: EvaluationMetrics
    checkpoint: EvaluationMetrics
    win_rate_difference: float
    difference_ci_low: float
    difference_ci_high: float
    checkpoint_progress: CheckpointProgress


class MAPPOEvaluationRunner:
    """Run complete episodes with deterministic greedy MAPPO actions."""

    def __init__(
        self,
        env: MultiAgentEnv,
        actor: Actor,
        device: torch.device | str = "cpu",
    ) -> None:
        self.env = env
        self.actor = actor
        self.device = torch.device(device)
        self.env_info = env.get_env_info()

    def collect_episode(self) -> tuple[float, bool | None]:
        time_step = self.env.reset()
        episode_return = 0.0
        episode_steps = 0

        while True:
            obs = torch.as_tensor(
                time_step.obs,
                dtype=torch.float32,
                device=self.device,
            )
            avail_actions = torch.as_tensor(
                time_step.avail_actions,
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                distribution = self.actor(obs, avail_actions)
                actions = distribution.probs.argmax(dim=-1)

            next_time_step = self.env.step(
                actions.cpu().numpy().astype(np.int64, copy=False)
            )
            episode_return += float(next_time_step.reward)
            episode_steps += 1

            if next_time_step.terminated or next_time_step.truncated:
                battle_won = next_time_step.info.get("battle_won")
                if battle_won is not None:
                    battle_won = bool(battle_won)
                return episode_return, battle_won

            if episode_steps >= self.env_info.episode_limit:
                raise RuntimeError(
                    "Environment exceeded episode_limit without reporting "
                    "terminated or truncated."
                )
            time_step = next_time_step


def _build_actor(
    env_info: EnvInfo,
    hidden_dim: int,
    device: torch.device,
) -> Actor:
    actor = Actor(
        obs_dim=env_info.obs_dim,
        n_actions=env_info.n_actions,
        hidden_dim=hidden_dim,
    ).to(device)
    actor.requires_grad_(False)
    actor.eval()
    return actor


def compare_untrained_and_checkpoint(
    checkpoint_path: str | Path,
    episodes_per_model: int = DEFAULT_EPISODES,
    evaluation_seed: int = DEFAULT_EVALUATION_SEED,
    device_name: str = "cpu",
) -> MAPPOComparison:
    """Compare an untrained actor with a MAPPO checkpoint on SMACv2."""
    if episodes_per_model < 1:
        raise ValueError("episodes_per_model must be at least 1.")

    checkpoint = load_mappo_actor_checkpoint(checkpoint_path)
    environment_config = checkpoint.config["environment"]
    if environment_config["name"] != "smacv2":
        raise ValueError(
            "MAPPO win-rate comparison requires a SMACv2 checkpoint."
        )

    hidden_dim = int(checkpoint.config["hidden_dim"])
    device = torch.device(device_name)
    training_seed = int(environment_config["seed"])

    set_seed(training_seed)
    baseline_actor = _build_actor(
        checkpoint.env_info,
        hidden_dim,
        device,
    )
    set_seed(training_seed)
    checkpoint_actor = _build_actor(
        checkpoint.env_info,
        hidden_dim,
        device,
    )
    checkpoint_actor.load_state_dict(checkpoint.actor_state)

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

    schedule = [BASELINE_ARM] * episodes_per_model
    schedule.extend([CHECKPOINT_ARM] * episodes_per_model)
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

        runners = {
            BASELINE_ARM: MAPPOEvaluationRunner(
                env=env,
                actor=baseline_actor,
                device=device,
            ),
            CHECKPOINT_ARM: MAPPOEvaluationRunner(
                env=env,
                actor=checkpoint_actor,
                device=device,
            ),
        }
        returns = {BASELINE_ARM: [], CHECKPOINT_ARM: []}
        wins = {BASELINE_ARM: 0, CHECKPOINT_ARM: 0}
        protocol_restarts = {BASELINE_ARM: 0, CHECKPOINT_ARM: 0}

        for arm in schedule:
            recoveries = 0
            while True:
                try:
                    episode_return, battle_won = runners[
                        arm
                    ].collect_episode()
                    break
                except SMACv2ProtocolError as error:
                    if (
                        recoveries
                        >= MAX_PROTOCOL_RECOVERIES_PER_EPISODE
                    ):
                        raise RuntimeError(
                            "SMACv2 protocol recovery limit exceeded "
                            "during MAPPO evaluation after "
                            f"{MAX_PROTOCOL_RECOVERIES_PER_EPISODE} "
                            "environment rebuilds."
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
                    runners = {
                        BASELINE_ARM: MAPPOEvaluationRunner(
                            env=env,
                            actor=baseline_actor,
                            device=device,
                        ),
                        CHECKPOINT_ARM: MAPPOEvaluationRunner(
                            env=env,
                            actor=checkpoint_actor,
                            device=device,
                        ),
                    }

            if battle_won is None:
                raise RuntimeError(
                    "Evaluation episode did not report info['battle_won']."
                )
            returns[arm].append(episode_return)
            wins[arm] += int(battle_won)

        baseline_metrics = build_evaluation_metrics(
            wins=wins[BASELINE_ARM],
            returns=returns[BASELINE_ARM],
            protocol_restarts=protocol_restarts[BASELINE_ARM],
        )
        checkpoint_metrics = build_evaluation_metrics(
            wins=wins[CHECKPOINT_ARM],
            returns=returns[CHECKPOINT_ARM],
            protocol_restarts=protocol_restarts[CHECKPOINT_ARM],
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
        return MAPPOComparison(
            baseline=baseline_metrics,
            checkpoint=checkpoint_metrics,
            win_rate_difference=difference,
            difference_ci_low=difference_ci_low,
            difference_ci_high=difference_ci_high,
            checkpoint_progress=checkpoint.progress,
        )
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare an untrained MAPPO actor with a trained checkpoint "
            "using greedy SMACv2 evaluation."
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        "Running randomized MAPPO A/B evaluation: "
        f"{args.episodes} greedy episodes per model."
    )
    comparison = compare_untrained_and_checkpoint(
        checkpoint_path=args.checkpoint_path,
        episodes_per_model=args.episodes,
        evaluation_seed=args.evaluation_seed,
        device_name=args.device,
    )
    progress = comparison.checkpoint_progress
    print(
        format_evaluation_metrics(
            "Untrained baseline",
            comparison.baseline,
        )
    )
    print(
        format_evaluation_metrics(
            (
                f"Checkpoint update {progress.completed_update}, "
                f"steps {progress.environment_steps}"
            ),
            comparison.checkpoint,
        )
    )
    print(
        "Win-rate difference (checkpoint - baseline) | "
        f"{comparison.win_rate_difference:+.4f} "
        f"({comparison.win_rate_difference * 100:+.2f} percentage points) "
        f"| 95% CI [{comparison.difference_ci_low:+.4f}, "
        f"{comparison.difference_ci_high:+.4f}]"
    )
    print(
        "Both arms used greedy argmax actions and a randomized balanced "
        "order with one shared SMACv2 environment at a time; protocol "
        "restarts rebuild the capability stream, and episodes are not "
        "exact paired battles."
    )


if __name__ == "__main__":
    main()
