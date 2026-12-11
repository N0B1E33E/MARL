from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any

import torch

from src.checkpoint import capture_random_state, restore_random_state
from src.envs.base import EnvInfo

from .mappo import MAPPO


CHECKPOINT_VERSION = 3
ACTOR_CHECKPOINT_VERSIONS = (1, 2, CHECKPOINT_VERSION)
ALGORITHM = "mappo_new"


@dataclass(frozen=True)
class CheckpointProgress:
    completed_update: int
    environment_steps: int
    completed_episodes: int
    protocol_restarts: int
    elapsed_seconds: float
    recent_returns: tuple[float, ...] = ()
    recent_wins: tuple[float, ...] = ()
    best_update: int | None = None
    best_training_return: float | None = None
    best_training_win_rate: float | None = None


@dataclass(frozen=True)
class ActorCheckpoint:
    progress: CheckpointProgress
    config: dict[str, Any]
    env_info: EnvInfo
    actor_state: dict[str, Any]


def _validate_header(
    checkpoint: dict[str, Any],
    supported_versions: tuple[int, ...],
) -> None:
    version = int(checkpoint["version"])
    if version not in supported_versions:
        if (
            version in ACTOR_CHECKPOINT_VERSIONS
            and supported_versions == (CHECKPOINT_VERSION,)
        ):
            raise ValueError(
                f"MAPPO_new checkpoint version {version} predates the "
                "split policy/value masks and EMA ValueNorm update and "
                "cannot be resumed safely; actor-only evaluation remains "
                "supported."
            )
        raise ValueError(
            "Unsupported MAPPO_new checkpoint version: "
            f"expected one of {supported_versions}, got {version}."
        )
    if checkpoint["algorithm"] != ALGORITHM:
        raise ValueError("Checkpoint algorithm is not MAPPO_new.")


def _validate_finite_tensors(value: Any, path: str) -> None:
    if torch.is_tensor(value):
        if value.is_floating_point() and not bool(
            torch.isfinite(value).all().item()
        ):
            raise ValueError(f"Checkpoint tensor {path} must be finite.")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite_tensors(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_finite_tensors(item, f"{path}[{index}]")


def _validate_value_normalizer_state(learner_state: dict[str, Any]) -> None:
    state = learner_state["value_normalizer"]
    if state["running_mean_sq"].item() < 0.0:
        raise ValueError(
            "Checkpoint ValueNorm running_mean_sq cannot be negative."
        )
    debiasing_term = state["debiasing_term"].item()
    if not 0.0 <= debiasing_term <= 1.0:
        raise ValueError(
            "Checkpoint ValueNorm debiasing_term must be in [0, 1]."
        )


def _validate_training_history(
    history: dict[str, Any],
    completed_update: int,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    int,
    float,
    float | None,
]:
    recent_returns = tuple(float(value) for value in history["recent_returns"])
    recent_wins = tuple(float(value) for value in history["recent_wins"])
    best_update = int(history["best_update"])
    best_training_return = float(history["best_training_return"])
    raw_best_win_rate = history["best_training_win_rate"]
    best_training_win_rate = (
        None
        if raw_best_win_rate is None
        else float(raw_best_win_rate)
    )

    if not 1 <= len(recent_returns) <= 100:
        raise ValueError(
            "MAPPO_new checkpoint must contain 1 to 100 recent returns."
        )
    if len(recent_wins) > 100:
        raise ValueError(
            "MAPPO_new checkpoint cannot contain more than 100 recent wins."
        )
    if not bool(torch.isfinite(torch.tensor(recent_returns)).all().item()):
        raise ValueError("Checkpoint recent returns must be finite.")
    if not all(value in (0.0, 1.0) for value in recent_wins):
        raise ValueError("Checkpoint recent wins must contain only 0 or 1.")
    if not 1 <= best_update <= completed_update:
        raise ValueError(
            "Checkpoint best_update must be between 1 and completed_update."
        )
    if not torch.isfinite(torch.tensor(best_training_return)):
        raise ValueError("Checkpoint best training return must be finite.")
    if best_training_win_rate is not None and not (
        0.0 <= best_training_win_rate <= 1.0
    ):
        raise ValueError(
            "Checkpoint best training win rate must be in [0, 1]."
        )
    return (
        recent_returns,
        recent_wins,
        best_update,
        best_training_return,
        best_training_win_rate,
    )


def _checkpoint_progress(
    checkpoint: dict[str, Any],
) -> CheckpointProgress:
    completed_update = int(checkpoint["completed_update"])
    history_values: tuple[
        tuple[float, ...],
        tuple[float, ...],
        int | None,
        float | None,
        float | None,
    ] = ((), (), None, None, None)
    if int(checkpoint["version"]) == CHECKPOINT_VERSION:
        history_values = _validate_training_history(
            checkpoint["training_history"],
            completed_update,
        )
    progress = CheckpointProgress(
        completed_update=completed_update,
        environment_steps=int(checkpoint["environment_steps"]),
        completed_episodes=int(checkpoint["completed_episodes"]),
        protocol_restarts=int(checkpoint["protocol_restarts"]),
        elapsed_seconds=float(checkpoint["elapsed_seconds"]),
        recent_returns=history_values[0],
        recent_wins=history_values[1],
        best_update=history_values[2],
        best_training_return=history_values[3],
        best_training_win_rate=history_values[4],
    )
    if (
        progress.completed_update < 1
        or progress.environment_steps < 1
        or progress.completed_episodes < 1
        or progress.protocol_restarts < 0
        or progress.elapsed_seconds < 0.0
    ):
        raise ValueError("MAPPO_new checkpoint progress contains invalid counts.")
    learner_updates = int(checkpoint["learner"]["completed_updates"])
    if learner_updates != progress.completed_update:
        raise ValueError(
            "MAPPO_new learner progress does not match the top-level "
            "completed update."
        )
    return progress


def save_checkpoint(
    path: str | Path,
    learner: MAPPO,
    completed_update: int,
    environment_steps: int,
    completed_episodes: int,
    protocol_restarts: int,
    elapsed_seconds: float,
    config: dict[str, Any],
    env_info: EnvInfo,
    recent_returns: tuple[float, ...] | list[float],
    recent_wins: tuple[float, ...] | list[float],
    best_update: int,
    best_training_return: float,
    best_training_win_rate: float | None,
) -> Path:
    if learner.completed_updates != completed_update:
        raise ValueError(
            "Learner completed_updates must match completed_update before "
            "saving."
        )

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_name(
        f"{checkpoint_path.name}.tmp"
    )
    checkpoint = {
        "version": CHECKPOINT_VERSION,
        "algorithm": ALGORITHM,
        "completed_update": completed_update,
        "environment_steps": environment_steps,
        "completed_episodes": completed_episodes,
        "protocol_restarts": protocol_restarts,
        "elapsed_seconds": elapsed_seconds,
        "training_history": {
            "recent_returns": list(recent_returns),
            "recent_wins": list(recent_wins),
            "best_update": best_update,
            "best_training_return": best_training_return,
            "best_training_win_rate": best_training_win_rate,
        },
        "config": config,
        "env_info": asdict(env_info),
        "learner": learner.state_dict(),
        "random_state": capture_random_state(),
    }
    _validate_training_history(
        checkpoint["training_history"],
        completed_update,
    )
    _validate_finite_tensors(checkpoint["learner"], "learner")
    _validate_value_normalizer_state(checkpoint["learner"])
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    learner: MAPPO,
    expected_config: dict[str, Any],
    expected_env_info: EnvInfo,
    device: torch.device | str,
) -> CheckpointProgress:
    checkpoint = torch.load(
        Path(path),
        map_location=torch.device(device),
        weights_only=True,
    )
    _validate_header(checkpoint, (CHECKPOINT_VERSION,))
    if checkpoint["config"] != expected_config:
        raise ValueError(
            "MAPPO_new checkpoint configuration does not match the "
            "current run."
        )
    expected_info = asdict(expected_env_info)
    if checkpoint["env_info"] != expected_info:
        raise ValueError(
            "MAPPO_new checkpoint environment dimensions do not match: "
            f"expected {expected_info}, got {checkpoint['env_info']}."
        )

    progress = _checkpoint_progress(checkpoint)
    _validate_finite_tensors(checkpoint["learner"], "learner")
    _validate_value_normalizer_state(checkpoint["learner"])
    learner.load_state_dict(checkpoint["learner"])
    restore_random_state(checkpoint["random_state"])
    return progress


def load_actor_checkpoint(path: str | Path) -> ActorCheckpoint:
    """Load evaluation policy without mutating any RNG state."""
    checkpoint = torch.load(
        Path(path),
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    _validate_header(checkpoint, ACTOR_CHECKPOINT_VERSIONS)
    progress = _checkpoint_progress(checkpoint)
    _validate_finite_tensors(checkpoint["learner"]["actor"], "learner.actor")
    return ActorCheckpoint(
        progress=progress,
        config=checkpoint["config"],
        env_info=EnvInfo(**checkpoint["env_info"]),
        actor_state=checkpoint["learner"]["actor"],
    )


__all__ = [
    "ALGORITHM",
    "ActorCheckpoint",
    "CheckpointProgress",
    "load_actor_checkpoint",
    "load_checkpoint",
    "save_checkpoint",
]
