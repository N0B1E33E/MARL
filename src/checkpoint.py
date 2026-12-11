from dataclasses import asdict, dataclass
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from src.algo.MAPPO.mappo import MAPPO
from src.envs.base import EnvInfo


CHECKPOINT_VERSION = 2
LEGACY_MAPPO_CHECKPOINT_VERSION = 1
MAPPO_ALGORITHM = "mappo"


@dataclass(frozen=True)
class CheckpointProgress:
    completed_update: int
    environment_steps: int


@dataclass(frozen=True)
class MAPPOActorCheckpoint:
    """Frozen policy and metadata required for read-only evaluation."""

    progress: CheckpointProgress
    config: dict[str, Any]
    env_info: EnvInfo
    actor_state: dict[str, Any]


def _validate_mappo_checkpoint_header(
    checkpoint: dict[str, Any],
) -> None:
    version = int(checkpoint["version"])
    if version == CHECKPOINT_VERSION:
        if checkpoint["algorithm"] != MAPPO_ALGORITHM:
            raise ValueError("Checkpoint algorithm is not MAPPO.")
        return

    if version == LEGACY_MAPPO_CHECKPOINT_VERSION:
        legacy_mappo_keys = {
            "actor",
            "critic",
            "actor_optimizer",
            "critic_optimizer",
        }
        if not legacy_mappo_keys.issubset(checkpoint):
            raise ValueError(
                "Legacy version 1 checkpoint is not a MAPPO checkpoint."
            )
        return

    raise ValueError(
        "Unsupported checkpoint version: "
        f"expected {LEGACY_MAPPO_CHECKPOINT_VERSION} or "
        f"{CHECKPOINT_VERSION}, got {version}."
    )


def _checkpoint_progress(
    checkpoint: dict[str, Any],
) -> CheckpointProgress:
    progress = CheckpointProgress(
        completed_update=int(checkpoint["completed_update"]),
        environment_steps=int(checkpoint["environment_steps"]),
    )
    if progress.completed_update < 1 or progress.environment_steps < 1:
        raise ValueError(
            "Checkpoint progress must contain positive update and step "
            "counts."
        )
    return progress


def capture_random_state() -> dict[str, Any]:
    python_version, python_state, python_gaussian = random.getstate()
    (
        numpy_bit_generator,
        numpy_keys,
        numpy_position,
        numpy_has_gaussian,
        numpy_cached_gaussian,
    ) = np.random.get_state()

    cuda_states = []
    if torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()

    return {
        "python": {
            "version": python_version,
            "state": list(python_state),
            "gaussian": python_gaussian,
        },
        "numpy": {
            "bit_generator": numpy_bit_generator,
            "keys": torch.tensor(
                numpy_keys.astype(np.int64),
                dtype=torch.int64,
            ),
            "position": numpy_position,
            "has_gaussian": numpy_has_gaussian,
            "cached_gaussian": numpy_cached_gaussian,
        },
        "torch": torch.get_rng_state(),
        "torch_cuda": cuda_states,
    }


def restore_random_state(random_state: dict[str, Any]) -> None:
    python_state = random_state["python"]
    random.setstate(
        (
            int(python_state["version"]),
            tuple(python_state["state"]),
            python_state["gaussian"],
        )
    )

    numpy_state = random_state["numpy"]
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            numpy_state["keys"]
            .cpu()
            .numpy()
            .astype(np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gaussian"]),
            float(numpy_state["cached_gaussian"]),
        )
    )

    torch.set_rng_state(random_state["torch"].cpu())
    cuda_states = random_state["torch_cuda"]
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in cuda_states]
        )


def save_checkpoint(
    path: str | Path,
    algorithm: MAPPO,
    completed_update: int,
    environment_steps: int,
    config: dict[str, Any],
    env_info: EnvInfo,
) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_name(
        f"{checkpoint_path.name}.tmp"
    )

    checkpoint = {
        "version": CHECKPOINT_VERSION,
        "algorithm": MAPPO_ALGORITHM,
        "completed_update": completed_update,
        "environment_steps": environment_steps,
        "config": config,
        "env_info": asdict(env_info),
        "actor": algorithm.actor.state_dict(),
        "critic": algorithm.critic.state_dict(),
        "actor_optimizer": (
            algorithm.actor_optimizer.state_dict()
        ),
        "critic_optimizer": (
            algorithm.critic_optimizer.state_dict()
        ),
        "random_state": capture_random_state(),
    }

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    algorithm: MAPPO,
    expected_config: dict[str, Any],
    expected_env_info: EnvInfo,
    device: torch.device | str,
) -> CheckpointProgress:
    checkpoint_path = Path(path)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch.device(device),
        weights_only=True,
    )

    _validate_mappo_checkpoint_header(checkpoint)
    if checkpoint["config"] != expected_config:
        raise ValueError(
            "Checkpoint configuration does not match the current run."
        )

    expected_info = asdict(expected_env_info)
    if checkpoint["env_info"] != expected_info:
        raise ValueError(
            "Checkpoint environment dimensions do not match: "
            f"expected {expected_info}, "
            f"got {checkpoint['env_info']}."
        )

    progress = _checkpoint_progress(checkpoint)

    algorithm.actor.load_state_dict(checkpoint["actor"])
    algorithm.critic.load_state_dict(checkpoint["critic"])
    algorithm.actor_optimizer.load_state_dict(
        checkpoint["actor_optimizer"]
    )
    algorithm.critic_optimizer.load_state_dict(
        checkpoint["critic_optimizer"]
    )
    restore_random_state(checkpoint["random_state"])

    return progress


def load_mappo_actor_checkpoint(
    path: str | Path,
) -> MAPPOActorCheckpoint:
    """Load only the frozen actor and metadata needed for evaluation.

    The checkpoint file is deserialized in full, but critic, optimizer, and
    random-number-generator states are neither returned nor restored.
    """
    checkpoint = torch.load(
        Path(path),
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    _validate_mappo_checkpoint_header(checkpoint)
    progress = _checkpoint_progress(checkpoint)
    return MAPPOActorCheckpoint(
        progress=progress,
        config=checkpoint["config"],
        env_info=EnvInfo(**checkpoint["env_info"]),
        actor_state=checkpoint["actor"],
    )
