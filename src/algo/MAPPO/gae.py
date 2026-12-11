import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_shape = rewards.shape

    if rewards.ndim != 1:
        raise ValueError(
            f"rewards must be one-dimensional, got {expected_shape}."
        )

    for name, tensor in (
        ("values", values),
        ("next_values", next_values),
        ("terminated", terminated),
        ("truncated", truncated),
    ):
        if tensor.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, "
                f"got {tensor.shape}."
            )

    rewards = rewards.detach()
    values = values.detach()
    next_values = next_values.detach()
    terminated = terminated.detach().to(dtype=rewards.dtype)
    truncated = truncated.detach().to(dtype=rewards.dtype)

    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros(
        (),
        dtype=rewards.dtype,
        device=rewards.device,
    )

    for t in reversed(range(len(rewards))):
        bootstrap_mask = 1.0 - terminated[t]
        continuation_mask = 1.0 - torch.maximum(
            terminated[t],
            truncated[t],
        )

        delta = (
            rewards[t]
            + gamma * bootstrap_mask * next_values[t]
            - values[t]
        )

        next_advantage = (
            delta
            + gamma
            * gae_lambda
            * continuation_mask
            * next_advantage
        )
        advantages[t] = next_advantage

    returns = advantages + values

    return advantages, returns
