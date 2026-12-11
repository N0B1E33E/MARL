from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.algo.qfix import (
    EpisodeReplayBuffer,
    QFIXLearner,
    QPlusFixSumMixer,
    RecurrentQAgent,
)
from src.envs.base import EnvInfo, MultiAgentEnv
from src.envs.smacv2 import SMACv2ProtocolError
from src.qfix_checkpoint import (
    load_qfix_checkpoint,
    save_qfix_checkpoint,
)
from src.runner.qfix_runner import QFIXEpisodeRunner
from src.train import build_environment, set_seed


CHECKPOINT_INTERVAL = 10
HIDDEN_DIM = 64
MIXER_HIDDEN_DIM = 64
GAMMA = 0.99
TD_LAMBDA = 0.6
LEARNING_RATE = 1e-3
MAX_GRAD_NORM = 10.0
TARGET_UPDATE_INTERVAL = 200
REPLAY_CAPACITY = 5_000
BATCH_SIZE = 128
EPISODES_PER_UPDATE = 8
EPSILON_START = 1.0
EPSILON_FINISH = 0.05
EPSILON_ANNEAL_STEPS = 100_000
MAX_PROTOCOL_RECOVERIES_PER_EPISODE = 3


def epsilon_by_step(
    environment_steps: int,
    start: float,
    finish: float,
    anneal_steps: int,
) -> float:
    fraction = min(environment_steps / anneal_steps, 1.0)
    return start + fraction * (finish - start)


def default_qfix_checkpoint_path(
    env_name: str,
    seed: int,
    smac_race: str,
    smac_n_units: int,
    smac_n_enemies: int,
    smac_difficulty: str,
    smac_reward_sparse: bool,
    smac_bootstrap_time_limit: bool,
) -> Path:
    if env_name == "toy":
        run_name = f"qfix_sum_toy_seed{seed}"
    else:
        reward_name = "sparse" if smac_reward_sparse else "dense"
        time_limit_name = (
            "bootstrap" if smac_bootstrap_time_limit else "terminal"
        )
        run_name = (
            f"qfix_sum_smacv2_{smac_race}_"
            f"{smac_n_units}v{smac_n_enemies}_d{smac_difficulty}_"
            f"{reward_name}_{time_limit_name}_seed{seed}"
        )
    return Path("checkpoints") / "qfix" / run_name / "latest.pt"


def build_qfix_checkpoint_config(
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
    mixer_hidden_dim: int,
    gamma: float,
    td_lambda: float,
    learning_rate: float,
    max_grad_norm: float,
    target_update_interval: int,
    replay_capacity: int,
    batch_size: int,
    episodes_per_update: int,
    epsilon_start: float,
    epsilon_finish: float,
    epsilon_anneal_steps: int,
    max_protocol_recoveries: int,
) -> dict[str, Any]:
    environment_config: dict[str, Any] = {
        "name": env_name,
        "seed": seed,
    }
    if env_name == "smacv2":
        environment_config.update(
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
        "algorithm": "q+fix-sum",
        "environment": environment_config,
        "agent": {
            "hidden_dim": hidden_dim,
            "previous_action_input": True,
            "agent_id_input": True,
        },
        "mixer": {
            "hidden_dim": mixer_hidden_dim,
            "detach_advantages": True,
        },
        "learner": {
            "gamma": gamma,
            "td_lambda": td_lambda,
            "learning_rate": learning_rate,
            "max_grad_norm": max_grad_norm,
            "target_update_interval_episodes": target_update_interval,
        },
        "replay": {
            "capacity": replay_capacity,
            "batch_size": batch_size,
            "episodes_per_update": episodes_per_update,
        },
        "exploration": {
            "start": epsilon_start,
            "finish": epsilon_finish,
            "anneal_steps": epsilon_anneal_steps,
        },
        "protocol_recovery": {
            "max_rebuilds_per_episode": max_protocol_recoveries,
        },
    }


def _validate_training_arguments(
    updates: int | None,
    max_environment_steps: int | None,
    log_interval: int,
    hidden_dim: int,
    mixer_hidden_dim: int,
    gamma: float,
    td_lambda: float,
    learning_rate: float,
    max_grad_norm: float,
    target_update_interval: int,
    replay_capacity: int,
    batch_size: int,
    episodes_per_update: int,
    epsilon_start: float,
    epsilon_finish: float,
    epsilon_anneal_steps: int,
    max_protocol_recoveries: int,
) -> None:
    positive_integers = {
        "log_interval": log_interval,
        "hidden_dim": hidden_dim,
        "mixer_hidden_dim": mixer_hidden_dim,
        "target_update_interval": target_update_interval,
        "replay_capacity": replay_capacity,
        "batch_size": batch_size,
        "episodes_per_update": episodes_per_update,
        "epsilon_anneal_steps": epsilon_anneal_steps,
    }
    if updates is None and max_environment_steps is None:
        raise ValueError(
            "Set updates, max_environment_steps, or both."
        )
    if updates is not None and updates < 1:
        raise ValueError("updates must be at least 1.")
    if (
        max_environment_steps is not None
        and max_environment_steps < 1
    ):
        raise ValueError(
            "max_environment_steps must be at least 1."
        )
    for name, value in positive_integers.items():
        if value < 1:
            raise ValueError(f"{name} must be at least 1.")
    if replay_capacity < batch_size:
        raise ValueError("replay_capacity must be at least batch_size.")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1].")
    if not 0.0 <= td_lambda <= 1.0:
        raise ValueError("td_lambda must be in [0, 1].")
    if learning_rate <= 0.0 or max_grad_norm <= 0.0:
        raise ValueError(
            "learning_rate and max_grad_norm must be positive."
        )
    if not 0.0 <= epsilon_finish <= epsilon_start <= 1.0:
        raise ValueError(
            "epsilon values must satisfy "
            "0 <= finish <= start <= 1."
        )
    if max_protocol_recoveries < 0:
        raise ValueError("max_protocol_recoveries cannot be negative.")


def train_qfix(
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
    resume: bool = False,
    hidden_dim: int = HIDDEN_DIM,
    mixer_hidden_dim: int = MIXER_HIDDEN_DIM,
    gamma: float = GAMMA,
    td_lambda: float = TD_LAMBDA,
    learning_rate: float = LEARNING_RATE,
    max_grad_norm: float = MAX_GRAD_NORM,
    target_update_interval: int = TARGET_UPDATE_INTERVAL,
    replay_capacity: int = REPLAY_CAPACITY,
    batch_size: int = BATCH_SIZE,
    episodes_per_update: int = EPISODES_PER_UPDATE,
    epsilon_start: float = EPSILON_START,
    epsilon_finish: float = EPSILON_FINISH,
    epsilon_anneal_steps: int = EPSILON_ANNEAL_STEPS,
    max_protocol_recoveries: int = (
        MAX_PROTOCOL_RECOVERIES_PER_EPISODE
    ),
) -> dict[str, float | int]:
    _validate_training_arguments(
        updates=updates,
        max_environment_steps=max_environment_steps,
        log_interval=log_interval,
        hidden_dim=hidden_dim,
        mixer_hidden_dim=mixer_hidden_dim,
        gamma=gamma,
        td_lambda=td_lambda,
        learning_rate=learning_rate,
        max_grad_norm=max_grad_norm,
        target_update_interval=target_update_interval,
        replay_capacity=replay_capacity,
        batch_size=batch_size,
        episodes_per_update=episodes_per_update,
        epsilon_start=epsilon_start,
        epsilon_finish=epsilon_finish,
        epsilon_anneal_steps=epsilon_anneal_steps,
        max_protocol_recoveries=max_protocol_recoveries,
    )
    set_seed(seed)
    device = torch.device(device_name)
    if checkpoint_path is None:
        checkpoint_path = default_qfix_checkpoint_path(
            env_name=env_name,
            seed=seed,
            smac_race=smac_race,
            smac_n_units=smac_n_units,
            smac_n_enemies=smac_n_enemies,
            smac_difficulty=smac_difficulty,
            smac_reward_sparse=smac_reward_sparse,
            smac_bootstrap_time_limit=smac_bootstrap_time_limit,
        )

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
        agent = RecurrentQAgent(
            obs_dim=env_info.obs_dim,
            n_agents=env_info.n_agents,
            n_actions=env_info.n_actions,
            hidden_dim=hidden_dim,
        )
        mixer = QPlusFixSumMixer(
            state_dim=env_info.state_dim,
            n_agents=env_info.n_agents,
            n_actions=env_info.n_actions,
            hidden_dim=mixer_hidden_dim,
            detach_advantages=True,
        )
        learner = QFIXLearner(
            agent=agent,
            mixer=mixer,
            device=device,
            learning_rate=learning_rate,
            gamma=gamma,
            td_lambda=td_lambda,
            max_grad_norm=max_grad_norm,
            target_update_interval_episodes=target_update_interval,
        )
        replay_buffer = EpisodeReplayBuffer(
            capacity=replay_capacity,
            seed=seed,
        )
        runner = QFIXEpisodeRunner(
            env=env,
            agent=learner.agent,
            device=device,
        )
        checkpoint_config = build_qfix_checkpoint_config(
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
            mixer_hidden_dim=mixer_hidden_dim,
            gamma=gamma,
            td_lambda=td_lambda,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            target_update_interval=target_update_interval,
            replay_capacity=replay_capacity,
            batch_size=batch_size,
            episodes_per_update=episodes_per_update,
            epsilon_start=epsilon_start,
            epsilon_finish=epsilon_finish,
            epsilon_anneal_steps=epsilon_anneal_steps,
            max_protocol_recoveries=max_protocol_recoveries,
        )

        completed_update = 0
        environment_steps = 0
        completed_episodes = 0
        protocol_restarts = 0

        def training_target_reached() -> bool:
            update_target_reached = (
                updates is not None
                and completed_update >= updates
            )
            step_target_reached = (
                max_environment_steps is not None
                and environment_steps >= max_environment_steps
                and completed_update > 0
            )
            return update_target_reached or step_target_reached

        if resume:
            progress = load_qfix_checkpoint(
                path=checkpoint_path,
                learner=learner,
                replay_buffer=replay_buffer,
                expected_config=checkpoint_config,
                expected_env_info=env_info,
                device=device,
            )
            completed_update = progress.completed_update
            environment_steps = progress.environment_steps
            completed_episodes = progress.completed_episodes
            protocol_restarts = progress.protocol_restarts
            if training_target_reached():
                raise ValueError(
                    "Checkpoint already satisfies the requested "
                    "training target; --updates or "
                    "--max-environment-steps must be larger."
                )
            print(
                f"Resumed {checkpoint_path} at update "
                f"{completed_update}, episode {completed_episodes} "
                f"({environment_steps} environment steps)."
            )

        recent_returns: deque[float] = deque(maxlen=100)
        recent_wins: deque[float] = deque(maxlen=100)
        last_metrics: dict[str, float] = {}
        print(f"Environment info: {env_info}")

        def collect_complete_episode() -> None:
            nonlocal env, runner
            nonlocal environment_steps, completed_episodes
            nonlocal protocol_restarts

            recoveries = 0
            while True:
                epsilon = epsilon_by_step(
                    environment_steps=environment_steps,
                    start=epsilon_start,
                    finish=epsilon_finish,
                    anneal_steps=epsilon_anneal_steps,
                )
                try:
                    episode, episode_return, battle_won = (
                        runner.collect_episode(epsilon=epsilon)
                    )
                    break
                except SMACv2ProtocolError as error:
                    if recoveries >= max_protocol_recoveries:
                        raise RuntimeError(
                            "SMACv2 protocol recovery limit exceeded "
                            "while collecting one QFIX episode after "
                            f"{max_protocol_recoveries} environment "
                            "rebuilds."
                        ) from error

                    recoveries += 1
                    protocol_restarts += 1
                    print(
                        "SMACv2 protocol connection lost; discarded "
                        "the incomplete QFIX episode and rebuilding "
                        f"the environment ({recoveries}/"
                        f"{max_protocol_recoveries})."
                    )
                    replacement_env = create_environment()
                    replacement_info = replacement_env.get_env_info()
                    if replacement_info != env_info:
                        replacement_env.close()
                        raise RuntimeError(
                            "Recovered SMACv2 environment info does "
                            "not match the original environment: "
                            f"expected {env_info}, got "
                            f"{replacement_info}."
                        )

                    old_env = env
                    env = replacement_env
                    old_env.close()
                    runner = QFIXEpisodeRunner(
                        env=env,
                        agent=learner.agent,
                        device=device,
                    )

            replay_buffer.add(episode)
            environment_steps += episode.length
            completed_episodes += 1
            recent_returns.append(episode_return)
            if battle_won is not None:
                recent_wins.append(float(battle_won))

        while len(replay_buffer) < batch_size:
            episodes_to_collect = min(
                episodes_per_update,
                batch_size - len(replay_buffer),
            )
            for _ in range(episodes_to_collect):
                collect_complete_episode()
            print(
                "Replay warm-up: "
                f"{len(replay_buffer)}/{batch_size} complete episodes."
            )

        while not training_target_reached():
            if completed_update > 0:
                for _ in range(episodes_per_update):
                    collect_complete_episode()

            batch = replay_buffer.sample(
                batch_size=batch_size,
                device=device,
            )
            last_metrics = learner.update(
                batch,
                episode_count=completed_episodes,
            )
            completed_update += 1

            reached_final_target = training_target_reached()
            if (
                completed_update % CHECKPOINT_INTERVAL == 0
                or reached_final_target
            ):
                saved_path = save_qfix_checkpoint(
                    path=checkpoint_path,
                    learner=learner,
                    replay_buffer=replay_buffer,
                    completed_update=completed_update,
                    environment_steps=environment_steps,
                    completed_episodes=completed_episodes,
                    protocol_restarts=protocol_restarts,
                    config=checkpoint_config,
                    env_info=env_info,
                )
                print(
                    f"Saved QFIX checkpoint: {saved_path} "
                    f"(update {completed_update})."
                )

            if (
                completed_update == 1
                or completed_update % log_interval == 0
            ):
                epsilon = epsilon_by_step(
                    environment_steps=environment_steps,
                    start=epsilon_start,
                    finish=epsilon_finish,
                    anneal_steps=epsilon_anneal_steps,
                )
                win_text = ""
                if recent_wins:
                    win_text = (
                        f" | win_rate {float(np.mean(recent_wins)):.4f}"
                    )
                print(
                    f"Update {completed_update:4d} | "
                    f"episode {completed_episodes} | "
                    f"steps {environment_steps} | "
                    f"epsilon {epsilon:.4f} | "
                    f"return {float(np.mean(recent_returns)):.4f}"
                    f"{win_text} | "
                    f"loss {last_metrics['loss']:.4f} | "
                    "td_error "
                    f"{last_metrics['td_error_abs']:.4f} | "
                    f"grad_norm {last_metrics['grad_norm']:.4f}"
                )

        return {
            "completed_update": completed_update,
            "environment_steps": environment_steps,
            "completed_episodes": completed_episodes,
            "protocol_restarts": protocol_restarts,
            "mean_return_100": float(np.mean(recent_returns)),
            **last_metrics,
        }
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Q+FIX-sum on ToyEnv or SMACv2."
    )
    parser.add_argument("--env", choices=("toy", "smacv2"), default="toy")
    parser.add_argument(
        "--updates",
        type=int,
        help=(
            "Total learner-update target. If neither stopping target is "
            "set, defaults to 1000."
        ),
    )
    parser.add_argument(
        "--max-environment-steps",
        type=int,
        help=(
            "Stop after the current complete episode group and learner "
            "update reaches this accepted-transition budget."
        ),
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument(
        "--mixer-hidden-dim",
        type=int,
        default=MIXER_HIDDEN_DIM,
    )
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--td-lambda", type=float, default=TD_LAMBDA)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-grad-norm", type=float, default=MAX_GRAD_NORM)
    parser.add_argument(
        "--target-update-interval",
        type=int,
        default=TARGET_UPDATE_INTERVAL,
        help="Hard-sync target networks after this many episodes.",
    )
    parser.add_argument(
        "--replay-capacity",
        type=int,
        default=REPLAY_CAPACITY,
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--episodes-per-update",
        type=int,
        default=EPISODES_PER_UPDATE,
    )
    parser.add_argument("--epsilon-start", type=float, default=EPSILON_START)
    parser.add_argument(
        "--epsilon-finish",
        type=float,
        default=EPSILON_FINISH,
    )
    parser.add_argument(
        "--epsilon-anneal-steps",
        type=int,
        default=EPSILON_ANNEAL_STEPS,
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
        "--smac-bootstrap-time-limit",
        action="store_true",
        help=(
            "Bootstrap TD(lambda) at SMACv2 episode-limit truncations."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        help=(
            "Checkpoint overwritten every 10 learner updates and at "
            "normal completion."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the complete QFIX learner and replay state.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    updates = args.updates
    if updates is None and args.max_environment_steps is None:
        updates = 1_000
    train_qfix(
        updates=updates,
        seed=args.seed,
        device_name=args.device,
        log_interval=args.log_interval,
        max_environment_steps=args.max_environment_steps,
        env_name=args.env,
        smac_race=args.smac_race,
        smac_map=args.smac_map,
        smac_n_units=args.smac_n_units,
        smac_n_enemies=args.smac_n_enemies,
        smac_difficulty=args.smac_difficulty,
        smac_reward_sparse=args.smac_reward_sparse,
        smac_bootstrap_time_limit=args.smac_bootstrap_time_limit,
        checkpoint_path=args.checkpoint_path,
        resume=args.resume,
        hidden_dim=args.hidden_dim,
        mixer_hidden_dim=args.mixer_hidden_dim,
        gamma=args.gamma,
        td_lambda=args.td_lambda,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        target_update_interval=args.target_update_interval,
        replay_capacity=args.replay_capacity,
        batch_size=args.batch_size,
        episodes_per_update=args.episodes_per_update,
        epsilon_start=args.epsilon_start,
        epsilon_finish=args.epsilon_finish,
        epsilon_anneal_steps=args.epsilon_anneal_steps,
        max_protocol_recoveries=args.max_protocol_recoveries,
    )


if __name__ == "__main__":
    main()
