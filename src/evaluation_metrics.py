from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class EvaluationMetrics:
    episodes: int
    wins: int
    win_rate: float
    win_rate_ci_low: float
    win_rate_ci_high: float
    mean_return: float
    mean_return_ci_low: float
    mean_return_ci_high: float
    protocol_restarts: int


def _quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    fraction = position - lower_index
    return (
        sorted_values[lower_index] * (1.0 - fraction)
        + sorted_values[upper_index] * fraction
    )


def bootstrap_mean_interval(
    returns: list[float],
    seed: int,
    resamples: int = 10_000,
) -> tuple[float, float]:
    """Return a deterministic percentile-bootstrap 95% interval."""
    if not returns:
        raise ValueError("At least one return is required.")
    if resamples < 1:
        raise ValueError("resamples must be at least 1.")
    if not all(math.isfinite(value) for value in returns):
        raise ValueError("Episode returns must be finite.")
    if len(returns) == 1:
        return returns[0], returns[0]

    generator = random.Random(seed)
    episode_count = len(returns)
    sample_means = [
        math.fsum(
            returns[generator.randrange(episode_count)]
            for _ in range(episode_count)
        )
        / episode_count
        for _ in range(resamples)
    ]
    sample_means.sort()
    return (
        _quantile(sample_means, 0.025),
        _quantile(sample_means, 0.975),
    )


def wilson_score_interval(
    wins: int,
    episodes: int,
) -> tuple[float, float]:
    """Return the two-sided 95% Wilson interval for a win proportion."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1.")
    if not 0 <= wins <= episodes:
        raise ValueError("wins must be between 0 and episodes.")

    z = 1.959963984540054
    proportion = wins / episodes
    z_squared = z * z
    denominator = 1.0 + z_squared / episodes
    center = (
        proportion + z_squared / (2.0 * episodes)
    ) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / episodes
            + z_squared / (4.0 * episodes * episodes)
        )
        / denominator
    )
    return center - margin, center + margin


def build_evaluation_metrics(
    wins: int,
    returns: list[float],
    protocol_restarts: int,
    bootstrap_seed: int = 0,
) -> EvaluationMetrics:
    episodes = len(returns)
    if episodes < 1:
        raise ValueError("At least one completed episode is required.")
    win_rate = wins / episodes
    ci_low, ci_high = wilson_score_interval(wins, episodes)
    return_ci_low, return_ci_high = bootstrap_mean_interval(
        returns,
        seed=bootstrap_seed,
    )
    return EvaluationMetrics(
        episodes=episodes,
        wins=wins,
        win_rate=win_rate,
        win_rate_ci_low=ci_low,
        win_rate_ci_high=ci_high,
        mean_return=sum(returns) / episodes,
        mean_return_ci_low=return_ci_low,
        mean_return_ci_high=return_ci_high,
        protocol_restarts=protocol_restarts,
    )


def independent_difference_interval(
    baseline: EvaluationMetrics,
    checkpoint: EvaluationMetrics,
) -> tuple[float, float]:
    """Return a Newcombe 95% interval for two independent proportions."""
    difference = checkpoint.win_rate - baseline.win_rate
    lower_distance = math.sqrt(
        (checkpoint.win_rate - checkpoint.win_rate_ci_low) ** 2
        + (baseline.win_rate_ci_high - baseline.win_rate) ** 2
    )
    upper_distance = math.sqrt(
        (checkpoint.win_rate_ci_high - checkpoint.win_rate) ** 2
        + (baseline.win_rate - baseline.win_rate_ci_low) ** 2
    )
    return (
        max(-1.0, difference - lower_distance),
        min(1.0, difference + upper_distance),
    )


def format_evaluation_metrics(
    label: str,
    metrics: EvaluationMetrics,
) -> str:
    return (
        f"{label} | {metrics.wins}/{metrics.episodes} wins | "
        f"win_rate {metrics.win_rate:.4f} | 95% CI "
        f"[{metrics.win_rate_ci_low:.4f}, "
        f"{metrics.win_rate_ci_high:.4f}] | "
        f"mean_return {metrics.mean_return:.4f} | bootstrap 95% CI "
        f"[{metrics.mean_return_ci_low:.4f}, "
        f"{metrics.mean_return_ci_high:.4f}] | "
        f"protocol_restarts {metrics.protocol_restarts}"
    )
