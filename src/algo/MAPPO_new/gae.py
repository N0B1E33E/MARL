import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    filled_masks: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-agent GAE for a padded complete-episode batch.

    Natural termination suppresses value bootstrapping. Time-limit truncation
    keeps the one-step bootstrap, but both boundary types stop the recursive
    GAE tail. Padding contributes neither an advantage nor a return.
    """

    _validate_inputs(
        rewards=rewards,
        values=values,
        next_values=next_values,
        terminated=terminated,
        truncated=truncated,
        filled_masks=filled_masks,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    rewards = rewards.detach()
    values = values.detach()
    next_values = next_values.detach()
    terminated = terminated.detach()
    truncated = truncated.detach()
    filled_masks = filled_masks.detach()

    batch_size, sequence_length, n_agents = values.shape
    advantages = torch.zeros_like(values)
    next_advantage = torch.zeros(
        batch_size,
        n_agents,
        dtype=values.dtype,
        device=values.device,
    )

    for time_index in reversed(range(sequence_length)):
        terminated_at_time = terminated[:, time_index].unsqueeze(-1)
        truncated_at_time = truncated[:, time_index].unsqueeze(-1)
        filled_at_time = filled_masks[:, time_index]

        bootstrap_mask = (~terminated_at_time).to(values.dtype)
        continuation_mask = (~(
            terminated_at_time | truncated_at_time
        )).to(values.dtype)

        delta = (
            rewards[:, time_index].unsqueeze(-1)
            + gamma
            * bootstrap_mask
            * next_values[:, time_index]
            - values[:, time_index]
        )
        next_advantage = (
            delta
            + gamma
            * gae_lambda
            * continuation_mask
            * next_advantage
        ) * filled_at_time.to(values.dtype)
        advantages[:, time_index] = next_advantage

    returns = (advantages + values) * filled_masks.to(values.dtype)
    return advantages, returns


def _validate_inputs(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    filled_masks: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> None:
    tensors = {
        "rewards": rewards,
        "values": values,
        "next_values": next_values,
        "terminated": terminated,
        "truncated": truncated,
        "filled_masks": filled_masks,
    }
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}."
            )

    if rewards.ndim != 2:
        raise ValueError(
            f"rewards must have shape [B, T], got {tuple(rewards.shape)}."
        )
    if values.ndim != 3:
        raise ValueError(
            f"values must have shape [B, T, N], got {tuple(values.shape)}."
        )

    batch_size, sequence_length = rewards.shape
    if batch_size < 1 or sequence_length < 1:
        raise ValueError("rewards dimensions B and T must both be positive.")
    if values.shape[2] < 1:
        raise ValueError("values agent dimension N must be positive.")

    agent_shape = tuple(values.shape)
    environment_shape = tuple(rewards.shape)
    if tuple(values.shape[:2]) != environment_shape:
        raise ValueError(
            "values batch and time dimensions must match rewards: "
            f"expected {environment_shape}, got {tuple(values.shape[:2])}."
        )
    for name, tensor in (
        ("next_values", next_values),
        ("filled_masks", filled_masks),
    ):
        if tuple(tensor.shape) != agent_shape:
            raise ValueError(
                f"{name} must have shape {agent_shape}, "
                f"got {tuple(tensor.shape)}."
            )
    for name, tensor in (
        ("terminated", terminated),
        ("truncated", truncated),
    ):
        if tuple(tensor.shape) != environment_shape:
            raise ValueError(
                f"{name} must have shape {environment_shape}, "
                f"got {tuple(tensor.shape)}."
            )

    for name in ("rewards", "values", "next_values"):
        if not tensors[name].is_floating_point():
            raise TypeError(f"{name} must use a floating dtype.")
    if rewards.dtype != values.dtype or next_values.dtype != values.dtype:
        raise TypeError(
            "rewards, values, and next_values must use the same dtype."
        )
    for name in ("terminated", "truncated", "filled_masks"):
        if tensors[name].dtype != torch.bool:
            raise TypeError(f"{name} must use torch.bool.")

    expected_device = values.device
    for name, tensor in tensors.items():
        if tensor.device != expected_device:
            raise ValueError(
                f"{name} must be on {expected_device}, got {tensor.device}."
            )

    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}.")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError(
            f"gae_lambda must be in [0, 1], got {gae_lambda}."
        )

    if torch.any(terminated & truncated):
        raise ValueError(
            "A timestep cannot be both naturally terminated and truncated."
        )

    any_filled = filled_masks.any(dim=-1)
    all_filled = filled_masks.all(dim=-1)
    if not torch.equal(any_filled, all_filled):
        raise ValueError(
            "filled_masks must mark all agents equally at each timestep."
        )
    time_filled = all_filled
    if torch.any(~time_filled[:, :-1] & time_filled[:, 1:]):
        raise ValueError("filled timesteps must precede all padding timesteps.")
    if torch.any(~time_filled.any(dim=1)):
        raise ValueError("Every batch entry must contain at least one timestep.")
    if torch.any((terminated | truncated) & ~time_filled):
        raise ValueError("Episode boundaries cannot occur in padded timesteps.")

    boundary = terminated | truncated
    boundary_count = boundary.sum(dim=1)
    if torch.any(boundary_count != 1):
        raise ValueError(
            "Every complete episode must contain exactly one final boundary."
        )
    final_indices = time_filled.sum(dim=1) - 1
    batch_indices = torch.arange(batch_size, device=values.device)
    if not bool(boundary[batch_indices, final_indices].all().item()):
        raise ValueError(
            "Every complete episode must terminate or truncate at its final "
            "filled timestep."
        )
