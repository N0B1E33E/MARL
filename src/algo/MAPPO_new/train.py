from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from src.envs.base import MultiAgentEnv
from src.envs.smacv2 import SMACv2ProtocolError
from src.train import build_environment, set_seed

from .actor import Actor
from .buffer import RolloutBuffer
from .checkpoint import (
    load_actor_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from .critic import Critic
from .mappo import MAPPO
from .runner import MAPPOEpisodeRunner


CHECKPOINT_INTERVAL = 10
HIDDEN_DIM = 64
TRANSITIONS_PER_UPDATE = 3_200
MAX_PROTOCOL_RECOVERIES_PER_EPISODE = 3


def default_checkpoint_path(
    env_name: str,
    seed: int,
    transitions_per_update: int,
    rescale_critic_optimizer_state: bool,
    smac_race: str,
    smac_n_units: int,
    smac_n_enemies: int,
    smac_difficulty: str,
    smac_reward_sparse: bool,
    smac_bootstrap_time_limit: bool,
) -> Path:
    if env_name == "toy":
        run_name = (
            f"toy_transitions{transitions_per_update}_"
            f"adamrescale{int(rescale_critic_optimizer_state)}_seed{seed}"
        )
    else:
        reward_name = "sparse" if smac_reward_sparse else "dense"
        limit_name = (
            "bootstrap" if smac_bootstrap_time_limit else "terminal"
        )
        run_name = (
            f"smacv2_{smac_race}_{smac_n_units}v{smac_n_enemies}_"
            f"d{smac_difficulty}_{reward_name}_{limit_name}_"
            f"transitions{transitions_per_update}_"
            f"adamrescale{int(rescale_critic_optimizer_state)}_seed{seed}"
        )
    return Path("checkpoints") / "mappo_new" / run_name / "latest.pt"


def build_checkpoint_config(
    env_name: str,
    seed: int,
    smac_race: str,
    smac_map: str | None,
    smac_n_units: int,
    smac_n_enemies: int,
    smac_difficulty: str,
    smac_reward_sparse: bool,
    smac_bootstrap_time_limit: bool,
    hidden_dim: int,
    transitions_per_update: int,
    max_protocol_recoveries: int,
    learner: MAPPO,
) -> dict[str, Any]:
    environment: dict[str, Any] = {"name": env_name, "seed": seed}
    if env_name == "smacv2":
        environment.update(
            {
                "race": smac_race,
                "map": smac_map or f"10gen_{smac_race}",
                "n_units": smac_n_units,
                "n_enemies": smac_n_enemies,
                "difficulty": smac_difficulty,
                "reward_sparse": smac_reward_sparse,
                "bootstrap_time_limit": smac_bootstrap_time_limit,
            }
        )
    return {
        "environment": environment,
        "hidden_dim": hidden_dim,
        "transitions_per_update": transitions_per_update,
        "protocol_recovery": {
            "max_rebuilds_per_episode": max_protocol_recoveries,
        },
        "mappo": {
            "actor_lr": learner.actor_optimizer.defaults["lr"],
            "critic_lr": learner.critic_optimizer.defaults["lr"],
            "gamma": learner.gamma,
            "gae_lambda": learner.gae_lambda,
            "clip_coef": learner.clip_coef,
            "value_coef": learner.value_coef,
            "entropy_coef": learner.entropy_coef,
            "max_grad_norm": learner.max_grad_norm,
            "update_epochs": learner.update_epochs,
            "huber_delta": learner.huber_delta,
            "value_norm_beta": learner.value_normalizer.beta,
            "value_norm_epsilon": learner.value_normalizer.epsilon,
            "value_norm_variance_floor": (
                learner.value_normalizer.variance_floor
            ),
            "rescale_critic_optimizer_state": (
                learner.rescale_critic_optimizer_state
            ),
        },
    }


def _validate_training_arguments(
    updates: int | None,
    max_environment_steps: int | None,
    log_interval: int,
    hidden_dim: int,
    transitions_per_update: int,
    actor_lr: float,
    critic_lr: float,
    gamma: float,
    gae_lambda: float,
    clip_coef: float,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float,
    update_epochs: int,
    huber_delta: float,
    max_protocol_recoveries: int,
) -> None:
    if updates is None and max_environment_steps is None:
        raise ValueError("Set updates, max_environment_steps, or both.")
    if updates is not None and updates < 1:
        raise ValueError("updates must be at least 1.")
    if max_environment_steps is not None and max_environment_steps < 1:
        raise ValueError("max_environment_steps must be at least 1.")
    for name, value in {
        "log_interval": log_interval,
        "hidden_dim": hidden_dim,
        "transitions_per_update": transitions_per_update,
        "update_epochs": update_epochs,
    }.items():
        if value < 1:
            raise ValueError(f"{name} must be at least 1.")
    if actor_lr <= 0.0 or critic_lr <= 0.0:
        raise ValueError("actor_lr and critic_lr must be positive.")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1].")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gae_lambda must be in [0, 1].")
    if not 0.0 < clip_coef < 1.0:
        raise ValueError("clip_coef must be in (0, 1).")
    if value_coef <= 0.0 or max_grad_norm <= 0.0:
        raise ValueError("value_coef and max_grad_norm must be positive.")
    if entropy_coef < 0.0:
        raise ValueError("entropy_coef cannot be negative.")
    if huber_delta <= 0.0:
        raise ValueError("huber_delta must be positive.")
    if max_protocol_recoveries < 0:
        raise ValueError("max_protocol_recoveries cannot be negative.")


def _append_metrics(path: Path, record: dict[str, Any], mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")


def _is_better_training_window(
    mean_return: float,
    win_rate: float | None,
    best_update: int,
    best_training_return: float,
    best_training_win_rate: float | None,
) -> bool:
    if best_update == 0:
        return True
    if win_rate is None:
        return (
            best_training_win_rate is None
            and mean_return > best_training_return
        )
    if best_training_win_rate is None:
        return True
    if win_rate != best_training_win_rate:
        return win_rate > best_training_win_rate
    return mean_return > best_training_return


def train(
    updates: int | None,
    seed: int,
    device_name: str,
    log_interval: int,
    max_environment_steps: int | None = None,
    env_name: str = "toy",
    smac_race: str = "terran",
    smac_map: str | None = None,
    smac_n_units: int = 5,
    smac_n_enemies: int = 5,
    smac_difficulty: str = "7",
    smac_reward_sparse: bool = False,
    smac_bootstrap_time_limit: bool = False,
    checkpoint_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    resume: bool = False,
    hidden_dim: int = HIDDEN_DIM,
    transitions_per_update: int = TRANSITIONS_PER_UPDATE,
    actor_lr: float = 5e-4,
    critic_lr: float = 5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    value_coef: float = 1.0,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 10.0,
    update_epochs: int = 5,
    huber_delta: float = 10.0,
    rescale_critic_optimizer_state: bool = False,
    max_protocol_recoveries: int = (
        MAX_PROTOCOL_RECOVERIES_PER_EPISODE
    ),
) -> dict[str, float | int]:
    _validate_training_arguments(
        updates=updates,
        max_environment_steps=max_environment_steps,
        log_interval=log_interval,
        hidden_dim=hidden_dim,
        transitions_per_update=transitions_per_update,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_coef=clip_coef,
        value_coef=value_coef,
        entropy_coef=entropy_coef,
        max_grad_norm=max_grad_norm,
        update_epochs=update_epochs,
        huber_delta=huber_delta,
        max_protocol_recoveries=max_protocol_recoveries,
    )
    set_seed(seed)
    device = torch.device(device_name)
    if checkpoint_path is None:
        checkpoint_path = default_checkpoint_path(
            env_name=env_name,
            seed=seed,
            transitions_per_update=transitions_per_update,
            rescale_critic_optimizer_state=(
                rescale_critic_optimizer_state
            ),
            smac_race=smac_race,
            smac_n_units=smac_n_units,
            smac_n_enemies=smac_n_enemies,
            smac_difficulty=smac_difficulty,
            smac_reward_sparse=smac_reward_sparse,
            smac_bootstrap_time_limit=smac_bootstrap_time_limit,
        )
    checkpoint_path = Path(checkpoint_path)
    best_checkpoint_path = (
        checkpoint_path.with_name("best.pt")
        if checkpoint_path.name == "latest.pt"
        else checkpoint_path.with_name(
            f"{checkpoint_path.stem}.best{checkpoint_path.suffix}"
        )
    )
    if metrics_path is None:
        metrics_path = checkpoint_path.with_name("metrics.jsonl")
    metrics_path = Path(metrics_path)

    def create_environment() -> MultiAgentEnv:
        return build_environment(
            env_name=env_name,
            seed=seed,
            smac_race=smac_race,
            smac_map=smac_map,
            smac_n_units=smac_n_units,
            smac_n_enemies=smac_n_enemies,
            smac_difficulty=smac_difficulty,
            smac_reward_sparse=smac_reward_sparse,
            smac_bootstrap_time_limit=smac_bootstrap_time_limit,
        )

    env = create_environment()
    try:
        env_info = env.get_env_info()
        actor = Actor(
            obs_dim=env_info.obs_dim,
            n_agents=env_info.n_agents,
            n_actions=env_info.n_actions,
            hidden_dim=hidden_dim,
        )
        critic = Critic(
            state_dim=env_info.state_dim,
            obs_dim=env_info.obs_dim,
            n_agents=env_info.n_agents,
            n_actions=env_info.n_actions,
            hidden_dim=hidden_dim,
        )
        learner = MAPPO(
            actor=actor,
            critic=critic,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_coef=clip_coef,
            value_coef=value_coef,
            entropy_coef=entropy_coef,
            max_grad_norm=max_grad_norm,
            update_epochs=update_epochs,
            huber_delta=huber_delta,
            rescale_critic_optimizer_state=(
                rescale_critic_optimizer_state
            ),
            device=device,
        )
        runner = MAPPOEpisodeRunner(
            env=env,
            actor=learner.actor,
            critic=learner.critic,
            value_normalizer=learner.value_normalizer,
            device=device,
        )
        checkpoint_config = build_checkpoint_config(
            env_name=env_name,
            seed=seed,
            smac_race=smac_race,
            smac_map=smac_map,
            smac_n_units=smac_n_units,
            smac_n_enemies=smac_n_enemies,
            smac_difficulty=smac_difficulty,
            smac_reward_sparse=smac_reward_sparse,
            smac_bootstrap_time_limit=smac_bootstrap_time_limit,
            hidden_dim=hidden_dim,
            transitions_per_update=transitions_per_update,
            max_protocol_recoveries=max_protocol_recoveries,
            learner=learner,
        )

        completed_update = 0
        environment_steps = 0
        completed_episodes = 0
        protocol_restarts = 0
        prior_elapsed_seconds = 0.0
        recent_returns: deque[float] = deque(maxlen=100)
        recent_wins: deque[float] = deque(maxlen=100)
        best_update = 0
        best_training_return = float("-inf")
        best_training_win_rate: float | None = None
        reconcile_latest_after_next_update = False

        def target_reached() -> bool:
            update_reached = (
                updates is not None and completed_update >= updates
            )
            step_reached = (
                max_environment_steps is not None
                and environment_steps >= max_environment_steps
                and completed_update > 0
            )
            return update_reached or step_reached

        if resume:
            progress = load_checkpoint(
                path=checkpoint_path,
                learner=learner,
                expected_config=checkpoint_config,
                expected_env_info=env_info,
                device=device,
            )
            completed_update = progress.completed_update
            environment_steps = progress.environment_steps
            completed_episodes = progress.completed_episodes
            protocol_restarts = progress.protocol_restarts
            prior_elapsed_seconds = progress.elapsed_seconds
            recent_returns.extend(progress.recent_returns)
            recent_wins.extend(progress.recent_wins)
            assert progress.best_update is not None
            assert progress.best_training_return is not None
            best_update = progress.best_update
            best_training_return = progress.best_training_return
            best_training_win_rate = progress.best_training_win_rate
            if best_checkpoint_path.exists():
                best_checkpoint = load_actor_checkpoint(
                    best_checkpoint_path
                )
                if best_checkpoint.config != checkpoint_config:
                    raise ValueError(
                        "MAPPO_new best checkpoint configuration does not "
                        "match the current run."
                    )
                if best_checkpoint.env_info != env_info:
                    raise ValueError(
                        "MAPPO_new best checkpoint environment dimensions "
                        "do not match the current run."
                    )
                best_progress = best_checkpoint.progress
                if (
                    best_progress.best_update is None
                    or best_progress.best_training_return is None
                ):
                    raise ValueError(
                        "MAPPO_new best checkpoint does not contain version "
                        "3 training-selection metadata."
                    )
                if best_progress.completed_update > completed_update + 1:
                    raise ValueError(
                        "MAPPO_new best checkpoint is more than one update "
                        "ahead of latest.pt."
                    )
                if _is_better_training_window(
                    best_progress.best_training_return,
                    best_progress.best_training_win_rate,
                    best_update,
                    best_training_return,
                    best_training_win_rate,
                ):
                    best_update = best_progress.best_update
                    best_training_return = (
                        best_progress.best_training_return
                    )
                    best_training_win_rate = (
                        best_progress.best_training_win_rate
                    )
                    reconcile_latest_after_next_update = (
                        best_progress.completed_update > completed_update
                    )
            if target_reached():
                raise ValueError(
                    "Checkpoint already satisfies the requested training "
                    "target; increase --updates or "
                    "--max-environment-steps."
                )
            print(
                f"Resumed {checkpoint_path} at update "
                f"{completed_update}, episode {completed_episodes} "
                f"({environment_steps} environment steps, "
                f"{prior_elapsed_seconds:.1f}s elapsed)."
            )

        segment_start = time.perf_counter()

        def elapsed_seconds() -> float:
            return prior_elapsed_seconds + time.perf_counter() - segment_start

        last_metrics: dict[str, float] = {}
        metrics_mode = "a" if resume else "w"
        print(f"Environment info: {env_info}")

        def collect_complete_episode(buffer: RolloutBuffer) -> int:
            nonlocal env, runner
            nonlocal environment_steps, completed_episodes
            nonlocal protocol_restarts

            recoveries = 0
            while True:
                try:
                    episode, episode_return, battle_won = (
                        runner.collect_episode()
                    )
                    break
                except SMACv2ProtocolError as error:
                    if recoveries >= max_protocol_recoveries:
                        raise RuntimeError(
                            "SMACv2 protocol recovery limit exceeded "
                            "while collecting one MAPPO_new episode after "
                            f"{max_protocol_recoveries} rebuilds."
                        ) from error
                    recoveries += 1
                    protocol_restarts += 1
                    print(
                        "SMACv2 protocol connection lost; discarded the "
                        "incomplete MAPPO_new episode and rebuilding the "
                        f"environment ({recoveries}/"
                        f"{max_protocol_recoveries})."
                    )
                    replacement_env = create_environment()
                    replacement_info = replacement_env.get_env_info()
                    if replacement_info != env_info:
                        replacement_env.close()
                        raise RuntimeError(
                            "Recovered SMACv2 environment info does not "
                            "match the original environment: expected "
                            f"{env_info}, got {replacement_info}."
                        )
                    old_env = env
                    env = replacement_env
                    old_env.close()
                    runner = MAPPOEpisodeRunner(
                        env=env,
                        actor=learner.actor,
                        critic=learner.critic,
                        value_normalizer=learner.value_normalizer,
                        device=device,
                    )

            buffer.add_episode(episode)
            environment_steps += episode.length
            completed_episodes += 1
            recent_returns.append(episode_return)
            if battle_won is not None:
                recent_wins.append(float(battle_won))
            return episode.length

        def save_training_checkpoint(path: Path, total_elapsed: float) -> Path:
            return save_checkpoint(
                path=path,
                learner=learner,
                completed_update=completed_update,
                environment_steps=environment_steps,
                completed_episodes=completed_episodes,
                protocol_restarts=protocol_restarts,
                elapsed_seconds=total_elapsed,
                config=checkpoint_config,
                env_info=env_info,
                recent_returns=tuple(recent_returns),
                recent_wins=tuple(recent_wins),
                best_update=best_update,
                best_training_return=best_training_return,
                best_training_win_rate=best_training_win_rate,
            )

        while not target_reached():
            rollout_buffer = RolloutBuffer()
            rollout_target = transitions_per_update
            if max_environment_steps is not None:
                rollout_target = min(
                    rollout_target,
                    max_environment_steps - environment_steps,
                )
            collected_transitions = 0
            while collected_transitions < rollout_target:
                collected_transitions += collect_complete_episode(
                    rollout_buffer
                )

            batch = rollout_buffer.to_batch(device=device)
            last_metrics = learner.update(batch)
            completed_update += 1
            reached_final_target = target_reached()
            total_elapsed = elapsed_seconds()
            mean_return = float(np.mean(recent_returns))
            win_rate = (
                float(np.mean(recent_wins)) if recent_wins else None
            )
            best_improved = _is_better_training_window(
                mean_return,
                win_rate,
                best_update,
                best_training_return,
                best_training_win_rate,
            )
            if best_improved:
                best_update = completed_update
                best_training_return = mean_return
                best_training_win_rate = win_rate

            if best_improved:
                saved_best_path = save_training_checkpoint(
                    best_checkpoint_path,
                    total_elapsed,
                )
                print(
                    "Saved MAPPO_new best training checkpoint: "
                    f"{saved_best_path} (update {completed_update}, "
                    f"return {mean_return:.4f}"
                    + (
                        f", win_rate {win_rate:.4f}"
                        if win_rate is not None
                        else ""
                    )
                    + ")."
                )
            if (
                completed_update % CHECKPOINT_INTERVAL == 0
                or reached_final_target
                or best_improved
                or reconcile_latest_after_next_update
            ):
                saved_path = save_training_checkpoint(
                    checkpoint_path,
                    total_elapsed,
                )
                print(
                    f"Saved MAPPO_new checkpoint: {saved_path} "
                    f"(update {completed_update})."
                )
                reconcile_latest_after_next_update = False

            should_log = (
                completed_update == 1
                or completed_update % log_interval == 0
                or reached_final_target
            )
            if should_log:
                record: dict[str, Any] = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "algorithm": "mappo_new",
                    "update": completed_update,
                    "episodes": completed_episodes,
                    "environment_steps": environment_steps,
                    "elapsed_seconds": total_elapsed,
                    "protocol_restarts": protocol_restarts,
                    "rollout_transitions": collected_transitions,
                    "recent_mean_return": mean_return,
                    "recent_win_rate": win_rate,
                    "best_update": best_update,
                    "best_training_return": best_training_return,
                    "best_training_win_rate": best_training_win_rate,
                    **last_metrics,
                }
                _append_metrics(metrics_path, record, metrics_mode)
                metrics_mode = "a"
                win_text = (
                    f" | win_rate {win_rate:.4f}"
                    if win_rate is not None
                    else ""
                )
                print(
                    f"Update {completed_update:4d} | "
                    f"episode {completed_episodes} | "
                    f"steps {environment_steps} | "
                    f"elapsed {total_elapsed:.1f}s | "
                    f"return {mean_return:.4f}{win_text} | "
                    f"actor_loss {last_metrics['actor_loss']:.4f} | "
                    f"critic_loss {last_metrics['critic_loss']:.4f} | "
                    f"entropy {last_metrics['entropy']:.4f} | "
                    f"kl {last_metrics['approx_kl']:.6f} | "
                    "explained_var "
                    f"{last_metrics['explained_variance']:.4f}"
                )

        return {
            "completed_update": completed_update,
            "environment_steps": environment_steps,
            "completed_episodes": completed_episodes,
            "protocol_restarts": protocol_restarts,
            "elapsed_seconds": elapsed_seconds(),
            "recent_mean_return": float(np.mean(recent_returns)),
            "best_update": best_update,
            "best_training_return": best_training_return,
            **last_metrics,
        }
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train recurrent MAPPO_new on ToyEnv or SMACv2."
    )
    parser.add_argument("--env", choices=("toy", "smacv2"), default="toy")
    parser.add_argument(
        "--updates",
        type=int,
        help=(
            "Total learner-update target. Defaults to 1000 when neither "
            "stopping target is provided."
        ),
    )
    parser.add_argument(
        "--max-environment-steps",
        type=int,
        help=(
            "Stop after the complete episode batch whose accepted steps "
            "reach this budget."
        ),
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument(
        "--transitions-per-update",
        type=int,
        default=TRANSITIONS_PER_UPDATE,
        help=(
            "Collect at least this many team-environment transitions before "
            "each update, finishing the final episode."
        ),
    )
    parser.add_argument("--actor-lr", type=float, default=5e-4)
    parser.add_argument("--critic-lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--update-epochs", type=int, default=5)
    parser.add_argument("--huber-delta", type=float, default=10.0)
    parser.add_argument(
        "--rescale-critic-optimizer-state",
        action="store_true",
        help=(
            "A/B arm that rescales Adam moments for the PopArt output head. "
            "The default control leaves optimizer state unchanged; both "
            "arms retain PopArt head rescaling."
        ),
    )
    parser.add_argument(
        "--max-protocol-recoveries",
        type=int,
        default=MAX_PROTOCOL_RECOVERIES_PER_EPISODE,
    )
    parser.add_argument(
        "--smac-race",
        choices=("terran", "protoss", "zerg"),
        default="terran",
    )
    parser.add_argument("--smac-map")
    parser.add_argument("--smac-n-units", type=int, default=5)
    parser.add_argument("--smac-n-enemies", type=int, default=5)
    parser.add_argument(
        "--smac-difficulty",
        choices=("1", "2", "3", "4", "5", "6", "7", "8", "9", "A"),
        default="7",
    )
    parser.add_argument("--smac-reward-sparse", action="store_true")
    parser.add_argument(
        "--smac-bootstrap-time-limit", action="store_true"
    )
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--metrics-path")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    updates = args.updates
    if updates is None and args.max_environment_steps is None:
        updates = 1_000
    train(
        updates=updates,
        max_environment_steps=args.max_environment_steps,
        seed=args.seed,
        device_name=args.device,
        log_interval=args.log_interval,
        env_name=args.env,
        smac_race=args.smac_race,
        smac_map=args.smac_map,
        smac_n_units=args.smac_n_units,
        smac_n_enemies=args.smac_n_enemies,
        smac_difficulty=args.smac_difficulty,
        smac_reward_sparse=args.smac_reward_sparse,
        smac_bootstrap_time_limit=args.smac_bootstrap_time_limit,
        checkpoint_path=args.checkpoint_path,
        metrics_path=args.metrics_path,
        resume=args.resume,
        hidden_dim=args.hidden_dim,
        transitions_per_update=args.transitions_per_update,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        update_epochs=args.update_epochs,
        huber_delta=args.huber_delta,
        rescale_critic_optimizer_state=(
            args.rescale_critic_optimizer_state
        ),
        max_protocol_recoveries=args.max_protocol_recoveries,
    )


if __name__ == "__main__":
    main()
