import argparse
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from src.algo.MAPPO.actor import Actor
from src.algo.MAPPO.critic import Critic
from src.algo.MAPPO.mappo import MAPPO
from src.checkpoint import load_checkpoint, save_checkpoint
from src.envs.base import MultiAgentEnv
from src.envs.registry import make_env
from src.envs.smacv2 import SMACv2ProtocolError, make_capability_config
from src.envs.toy_env import ToyEnv
from src.runner.rollout_runner import RolloutRunner


CHECKPOINT_INTERVAL = 10
HIDDEN_DIM = 64
MAX_PROTOCOL_RECOVERIES_PER_UPDATE = 3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def coordination_probability(
    actor: Actor,
    device: torch.device,
) -> float:
    env = ToyEnv()
    time_step = env.reset()

    obs = torch.from_numpy(time_step.obs).to(device)
    avail_actions = torch.from_numpy(
        time_step.avail_actions
    ).to(device)

    with torch.no_grad():
        probabilities = actor(
            obs,
            avail_actions,
        ).probs
        probability = (
            probabilities[0] * probabilities[1]
        ).sum()

    env.close()
    return probability.item()


def build_environment(
    env_name: str,
    seed: int,
    smac_race: str = "terran",
    smac_map: str | None = None,
    smac_n_units: int = 5,
    smac_n_enemies: int = 5,
    smac_difficulty: str = "7",
    smac_reward_sparse: bool = False,
    smac_bootstrap_time_limit: bool = False,
) -> MultiAgentEnv:
    if env_name == "toy":
        return make_env("toy")

    if env_name != "smacv2":
        return make_env(env_name)

    capability_config = make_capability_config(
        race=smac_race,
        n_units=smac_n_units,
        n_enemies=smac_n_enemies,
    )
    expected_map = f"10gen_{smac_race}"
    map_name = smac_map or expected_map
    if map_name != expected_map:
        raise ValueError(
            "Generated SMACv2 teams require a matching race map: "
            f"race {smac_race!r} must use {expected_map!r}, "
            f"got {map_name!r}."
        )
    if smac_difficulty not in {
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "A",
    }:
        raise ValueError(
            "SMACv2 difficulty must be one of 1-9 or A, "
            f"got {smac_difficulty!r}."
        )

    return make_env(
        "smacv2",
        capability_config=capability_config,
        map_name=map_name,
        seed=seed,
        step_mul=8,
        difficulty=smac_difficulty,
        # Force upstream SMACv2 to label normal episode-limit endings.
        # Otherwise its (terminated=True, info={}) result is
        # indistinguishable from its protocol-disconnection sentinel.
        continuing_episode=True,
        bootstrap_time_limit=smac_bootstrap_time_limit,
        debug=False,
        conic_fov=False,
        obs_own_pos=True,
        use_unit_ranges=True,
        min_attack_range=2,
        state_last_action=True,
        reward_sparse=smac_reward_sparse,
        reward_scale=True,
        action_mask=True,
    )


def build_checkpoint_config(
    env_name: str,
    seed: int,
    rollout_steps: int,
    smac_race: str,
    smac_map: str | None,
    smac_n_units: int,
    smac_n_enemies: int,
    smac_difficulty: str,
    smac_reward_sparse: bool,
    smac_bootstrap_time_limit: bool,
    algorithm: MAPPO,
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
                "bootstrap_time_limit": (
                    smac_bootstrap_time_limit
                ),
            }
        )

    return {
        "environment": environment_config,
        "rollout_steps": rollout_steps,
        "hidden_dim": HIDDEN_DIM,
        "mappo": {
            "actor_lr": algorithm.actor_optimizer.defaults["lr"],
            "critic_lr": algorithm.critic_optimizer.defaults["lr"],
            "gamma": algorithm.gamma,
            "gae_lambda": algorithm.gae_lambda,
            "clip_coef": algorithm.clip_coef,
            "value_coef": algorithm.value_coef,
            "entropy_coef": algorithm.entropy_coef,
            "max_grad_norm": algorithm.max_grad_norm,
            "update_epochs": algorithm.update_epochs,
        },
    }


def default_checkpoint_path(
    env_name: str,
    seed: int,
    rollout_steps: int,
    smac_race: str,
    smac_n_units: int,
    smac_n_enemies: int,
    smac_difficulty: str,
    smac_reward_sparse: bool,
    smac_bootstrap_time_limit: bool,
) -> Path:
    if env_name == "toy":
        run_name = f"toy_rollout{rollout_steps}_seed{seed}"
    else:
        reward_name = (
            "sparse" if smac_reward_sparse else "dense"
        )
        time_limit_name = (
            "bootstrap"
            if smac_bootstrap_time_limit
            else "terminal"
        )
        run_name = (
            f"smacv2_{smac_race}_{smac_n_units}v{smac_n_enemies}_"
            f"d{smac_difficulty}_{reward_name}_{time_limit_name}_"
            f"rollout{rollout_steps}_seed{seed}"
        )

    return Path("checkpoints") / "mappo" / run_name / "latest.pt"


def train(
    updates: int,
    rollout_steps: int,
    seed: int,
    device_name: str,
    log_interval: int,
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
) -> float | None:
    if updates < 1:
        raise ValueError("updates must be at least 1.")
    if rollout_steps < 1:
        raise ValueError("rollout_steps must be at least 1.")
    if log_interval < 1:
        raise ValueError("log_interval must be at least 1.")

    set_seed(seed)
    device = torch.device(device_name)
    if checkpoint_path is None:
        checkpoint_path = default_checkpoint_path(
            env_name=env_name,
            seed=seed,
            rollout_steps=rollout_steps,
            smac_race=smac_race,
            smac_n_units=smac_n_units,
            smac_n_enemies=smac_n_enemies,
            smac_difficulty=smac_difficulty,
            smac_reward_sparse=smac_reward_sparse,
            smac_bootstrap_time_limit=(
                smac_bootstrap_time_limit
            ),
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
        actor = Actor(
            obs_dim=env_info.obs_dim,
            n_actions=env_info.n_actions,
            hidden_dim=HIDDEN_DIM,
        )
        critic = Critic(
            state_dim=env_info.state_dim,
            hidden_dim=HIDDEN_DIM,
        )
        algorithm = MAPPO(
            actor=actor,
            critic=critic,
            device=device,
        )
        checkpoint_config = build_checkpoint_config(
            env_name=env_name,
            seed=seed,
            rollout_steps=rollout_steps,
            smac_race=smac_race,
            smac_map=smac_map,
            smac_n_units=smac_n_units,
            smac_n_enemies=smac_n_enemies,
            smac_difficulty=smac_difficulty,
            smac_reward_sparse=smac_reward_sparse,
            smac_bootstrap_time_limit=(
                smac_bootstrap_time_limit
            ),
            algorithm=algorithm,
        )

        start_update = 1
        environment_steps = 0
        if resume:
            progress = load_checkpoint(
                path=checkpoint_path,
                algorithm=algorithm,
                expected_config=checkpoint_config,
                expected_env_info=env_info,
                device=device,
            )
            if progress.completed_update >= updates:
                raise ValueError(
                    "Checkpoint already completed update "
                    f"{progress.completed_update}; --updates must be "
                    "larger than that value."
                )
            start_update = progress.completed_update + 1
            environment_steps = progress.environment_steps
            print(
                f"Resumed {checkpoint_path} at update "
                f"{progress.completed_update} "
                f"({environment_steps} environment steps)."
            )

        runner = RolloutRunner(
            env=env,
            actor=algorithm.actor,
            critic=algorithm.critic,
            device=device,
        )

        if env_name == "toy":
            initial_probability = coordination_probability(
                algorithm.actor,
                device,
            )
            print(
                "Initial coordination probability: "
                f"{initial_probability:.4f}"
            )
        else:
            print(f"Environment info: {env_info}")

        for update in range(start_update, updates + 1):
            protocol_recoveries = 0
            while True:
                try:
                    batch, episode_returns = runner.collect(
                        rollout_steps
                    )
                    break
                except SMACv2ProtocolError as error:
                    if (
                        protocol_recoveries
                        >= MAX_PROTOCOL_RECOVERIES_PER_UPDATE
                    ):
                        raise RuntimeError(
                            "SMACv2 protocol recovery limit exceeded "
                            f"during update {update} after "
                            f"{MAX_PROTOCOL_RECOVERIES_PER_UPDATE} "
                            "environment rebuilds."
                        ) from error

                    protocol_recoveries += 1
                    print(
                        "SMACv2 protocol connection lost during "
                        f"update {update}; discarded the partial "
                        "rollout and rebuilding the environment "
                        f"({protocol_recoveries}/"
                        f"{MAX_PROTOCOL_RECOVERIES_PER_UPDATE})."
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
                    runner = RolloutRunner(
                        env=env,
                        actor=algorithm.actor,
                        critic=algorithm.critic,
                        device=device,
                    )

            metrics = algorithm.update(batch)
            environment_steps += rollout_steps

            should_save = (
                update % CHECKPOINT_INTERVAL == 0
                or update == updates
            )
            if should_save:
                saved_path = save_checkpoint(
                    path=checkpoint_path,
                    algorithm=algorithm,
                    completed_update=update,
                    environment_steps=environment_steps,
                    config=checkpoint_config,
                    env_info=env_info,
                )
                print(
                    f"Saved checkpoint: {saved_path} "
                    f"(update {update})."
                )

            if update == 1 or update % log_interval == 0:
                if episode_returns:
                    return_text = (
                        f"{float(np.mean(episode_returns)):.4f}"
                    )
                else:
                    return_text = "n/a"

                coordination_text = ""
                if env_name == "toy":
                    probability = coordination_probability(
                        algorithm.actor,
                        device,
                    )
                    coordination_text = (
                        f"coordination {probability:.4f} | "
                    )

                print(
                    f"Update {update:4d} | "
                    f"return {return_text} | "
                    f"{coordination_text}"
                    f"actor_loss {metrics['actor_loss']:.4f} | "
                    f"critic_loss {metrics['critic_loss']:.4f} | "
                    f"entropy {metrics['entropy']:.4f}"
                )

        if env_name == "toy":
            final_probability = coordination_probability(
                algorithm.actor,
                device,
            )
            print(
                "Final coordination probability: "
                f"{final_probability:.4f}"
            )
            return final_probability

        return None
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MAPPO on ToyEnv or SMACv2."
    )
    parser.add_argument(
        "--env",
        choices=("toy", "smacv2"),
        default="toy",
    )
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-interval", type=int, default=10)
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
        choices=(
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "A",
        ),
        default="7",
    )
    parser.add_argument(
        "--smac-reward-sparse",
        action="store_true",
    )
    parser.add_argument(
        "--smac-bootstrap-time-limit",
        action="store_true",
        help=(
            "Mark SMACv2 episode-limit endings as truncations so GAE "
            "bootstraps from the final state."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        help=(
            "Checkpoint file overwritten every 10 updates and at the "
            "end of training. By default, use a run-specific path."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from --checkpoint-path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(
        updates=args.updates,
        rollout_steps=args.rollout_steps,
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
        smac_bootstrap_time_limit=(
            args.smac_bootstrap_time_limit
        ),
        checkpoint_path=args.checkpoint_path,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
