from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any, Protocol

import torch

from src.checkpoint import capture_random_state, restore_random_state
from src.envs.base import EnvInfo


QFIX_CHECKPOINT_VERSION = 1


class Stateful(Protocol):
    def state_dict(self) -> dict[str, Any]:
        ...

    def load_state_dict(self, state: dict[str, Any]) -> None:
        ...


@dataclass(frozen=True)
class QFIXCheckpointProgress:
    completed_update: int
    environment_steps: int
    completed_episodes: int
    protocol_restarts: int


@dataclass(frozen=True)
class QFIXAgentCheckpoint:
    """Policy and metadata required for read-only evaluation."""

    progress: QFIXCheckpointProgress
    config: dict[str, Any]
    env_info: EnvInfo
    agent_state: dict[str, Any]


def _validate_qfix_checkpoint_header(
    checkpoint: dict[str, Any],
) -> None:
    version = checkpoint["version"]
    if version != QFIX_CHECKPOINT_VERSION:
        raise ValueError(
            "Unsupported QFIX checkpoint version: "
            f"expected {QFIX_CHECKPOINT_VERSION}, got {version}."
        )
    if checkpoint["algorithm"] != "q+fix-sum":
        raise ValueError("Checkpoint algorithm is not Q+FIX-sum.")


def _checkpoint_progress(
    checkpoint: dict[str, Any],
) -> QFIXCheckpointProgress:
    progress = QFIXCheckpointProgress(
        completed_update=int(checkpoint["completed_update"]),
        environment_steps=int(checkpoint["environment_steps"]),
        completed_episodes=int(checkpoint["completed_episodes"]),
        protocol_restarts=int(checkpoint["protocol_restarts"]),
    )
    if (
        progress.completed_update < 1
        or progress.environment_steps < 1
        or progress.completed_episodes < 1
        or progress.protocol_restarts < 0
    ):
        raise ValueError("QFIX checkpoint progress contains invalid counts.")
    learner_updates = int(checkpoint["learner"]["completed_updates"])
    if learner_updates != progress.completed_update:
        raise ValueError(
            "QFIX checkpoint learner progress does not match its "
            "top-level completed update."
        )
    last_target_episode = int(
        checkpoint["learner"]["last_target_update_episode"]
    )
    if not 0 <= last_target_episode <= progress.completed_episodes:
        raise ValueError(
            "QFIX checkpoint target-network episode progress is invalid."
        )
    return progress


def save_qfix_checkpoint(
    path: str | Path,
    learner: Stateful,
    replay_buffer: Stateful,
    completed_update: int,
    environment_steps: int,
    completed_episodes: int,
    protocol_restarts: int,
    config: dict[str, Any],
    env_info: EnvInfo,
) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_name(
        f"{checkpoint_path.name}.tmp"
    )

    checkpoint = {
        "version": QFIX_CHECKPOINT_VERSION,
        "algorithm": "q+fix-sum",
        "completed_update": completed_update,
        "environment_steps": environment_steps,
        "completed_episodes": completed_episodes,
        "protocol_restarts": protocol_restarts,
        "config": config,
        "env_info": asdict(env_info),
        "learner": learner.state_dict(),
        "replay_buffer": replay_buffer.state_dict(),
        "random_state": capture_random_state(),
    }

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    return checkpoint_path


def load_qfix_checkpoint(
    path: str | Path,
    learner: Stateful,
    replay_buffer: Stateful,
    expected_config: dict[str, Any],
    expected_env_info: EnvInfo,
    device: torch.device | str,
) -> QFIXCheckpointProgress:
    checkpoint = torch.load(
        Path(path),
        map_location=torch.device(device),
        weights_only=True,
    )
    _validate_qfix_checkpoint_header(checkpoint)
    if checkpoint["config"] != expected_config:
        raise ValueError(
            "QFIX checkpoint configuration does not match the "
            "current run."
        )

    expected_info = asdict(expected_env_info)
    if checkpoint["env_info"] != expected_info:
        raise ValueError(
            "QFIX checkpoint environment dimensions do not match: "
            f"expected {expected_info}, "
            f"got {checkpoint['env_info']}."
        )

    progress = _checkpoint_progress(checkpoint)
    learner.load_state_dict(checkpoint["learner"])
    replay_buffer.load_state_dict(checkpoint["replay_buffer"])
    restore_random_state(checkpoint["random_state"])
    return progress


def load_qfix_agent_checkpoint(
    path: str | Path,
) -> QFIXAgentCheckpoint:
    """Load only the policy and metadata needed for evaluation.

    The checkpoint file still has to be deserialized in full, but replay and
    optimizer state are not returned or restored.  In particular, this
    function does not mutate Python, NumPy, or PyTorch random state.
    """
    checkpoint = torch.load(
        Path(path),
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    _validate_qfix_checkpoint_header(checkpoint)
    progress = _checkpoint_progress(checkpoint)
    env_info = EnvInfo(**checkpoint["env_info"])
    return QFIXAgentCheckpoint(
        progress=progress,
        config=checkpoint["config"],
        env_info=env_info,
        agent_state=checkpoint["learner"]["agent"],
    )
