import torch
from torch import nn


class ValueNorm(nn.Module):
    """Debiased EMA statistics for scalar value-target normalization."""

    def __init__(
        self,
        beta: float = 0.99999,
        epsilon: float = 1e-5,
        variance_floor: float = 1e-2,
    ) -> None:
        super().__init__()
        if not 0.0 < beta < 1.0:
            raise ValueError("beta must be in (0, 1).")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive.")
        self.beta = beta
        self.epsilon = epsilon
        self.variance_floor = variance_floor
        self.register_buffer(
            "running_mean", torch.tensor(0.0, dtype=torch.float64)
        )
        self.register_buffer(
            "running_mean_sq", torch.tensor(0.0, dtype=torch.float64)
        )
        self.register_buffer(
            "debiasing_term", torch.tensor(0.0, dtype=torch.float64)
        )

    @torch.no_grad()
    def update(self, values: torch.Tensor, mask: torch.Tensor) -> None:
        if values.shape != mask.shape:
            raise ValueError(
                f"values and mask must have identical shapes, got "
                f"{tuple(values.shape)} and {tuple(mask.shape)}."
            )
        if not values.is_floating_point():
            raise TypeError("values must be a floating-point tensor.")
        if torch.any((mask != 0) & (mask != 1)):
            raise ValueError("mask must contain only 0 or 1.")

        selected = values[mask.to(dtype=torch.bool)].to(dtype=torch.float64)
        if selected.numel() == 0:
            raise ValueError("mask must select at least one value.")
        if not bool(torch.isfinite(selected).all().item()):
            raise ValueError("Selected ValueNorm values must be finite.")

        batch_mean = selected.mean()
        batch_mean_sq = selected.square().mean()
        update_weight = 1.0 - self.beta
        updated_mean = (
            self.running_mean * self.beta + batch_mean * update_weight
        )
        updated_mean_sq = (
            self.running_mean_sq * self.beta + batch_mean_sq * update_weight
        )
        updated_debiasing_term = (
            self.debiasing_term * self.beta + update_weight
        )
        if not bool(
            torch.isfinite(updated_mean).item()
            and torch.isfinite(updated_mean_sq).item()
            and torch.isfinite(updated_debiasing_term).item()
        ):
            raise ValueError("Updated ValueNorm statistics must be finite.")

        self.running_mean.copy_(updated_mean)
        self.running_mean_sq.copy_(updated_mean_sq)
        self.debiasing_term.copy_(updated_debiasing_term)

    def statistics(
        self,
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean and standard deviation in ``reference`` coordinates."""
        if not reference.is_floating_point():
            raise TypeError("reference must be a floating-point tensor.")
        debiasing_term = self.debiasing_term.clamp(min=self.epsilon)
        mean = self.running_mean / debiasing_term
        mean_sq = self.running_mean_sq / debiasing_term
        variance = (mean_sq - mean.square()).clamp(
            min=self.variance_floor
        )
        mean = mean.to(device=reference.device, dtype=reference.dtype)
        standard_deviation = torch.sqrt(variance).to(
            device=reference.device,
            dtype=reference.dtype,
        )
        return mean, standard_deviation

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        if not values.is_floating_point():
            raise TypeError("values must be a floating-point tensor.")
        mean, standard_deviation = self.statistics(values)
        return (values - mean) / standard_deviation

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        if not values.is_floating_point():
            raise TypeError("values must be a floating-point tensor.")
        mean, standard_deviation = self.statistics(values)
        return values * standard_deviation + mean
