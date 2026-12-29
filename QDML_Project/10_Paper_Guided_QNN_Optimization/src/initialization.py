"""Provisional distribution-shape controls with population moment matching."""
import numpy as np


def initialize(shape, seed, family="gaussian", mean=0., std=.1, alpha=2., beta=5.):
    if std <= 0 or alpha <= 0 or beta <= 0:
        raise ValueError("Positive scale and beta parameters are required")
    rng = np.random.RandomState(seed)
    if family == "gaussian":
        return mean + std * rng.randn(*shape)
    if family == "beta_standardized":
        mu = alpha / (alpha + beta)
        variance = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1))
        return mean + std * (rng.beta(alpha, beta, size=shape) - mu) / np.sqrt(variance)
    if family == "identity_blocks":
        raise NotImplementedError("Requires a separately reviewed ansatz with explicit inverse blocks")
    raise ValueError(f"Unknown initialization {family}")
