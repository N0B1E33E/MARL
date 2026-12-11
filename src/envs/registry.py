from collections.abc import Callable

from .base import MultiAgentEnv
from .smacv2 import SMACv2Env
from .toy_env import ToyEnv


ENV_REGISTRY: dict[str, Callable[..., MultiAgentEnv]] = {
    "toy": ToyEnv,
    "smacv2": SMACv2Env,
}


def make_env(name: str, **kwargs) -> MultiAgentEnv:
    if name not in ENV_REGISTRY:
        available = ", ".join(sorted(ENV_REGISTRY))
        raise ValueError(
            f"Unknown environment {name!r}. Available: {available}."
        )

    return ENV_REGISTRY[name](**kwargs)
