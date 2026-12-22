"""Contextual bandit routers, implemented from scratch with numpy.

Disjoint LinUCB (Li et al., 2010) is the production default: one ridge
regression per arm, UCB exploration bonus from the posterior covariance.
Linear Thompson sampling is included for comparison, along with the naive
baselines every routing paper should report (random, epsilon-greedy over
context-free means, always-cheap, always-strong).

All policies share one interface: ``select(x) -> arm``, ``update(x, arm, r)``.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Policy(Protocol):
    name: str
    n_arms: int

    def select(self, x: np.ndarray) -> int: ...
    def update(self, x: np.ndarray, arm: int, reward: float) -> None: ...
    def arm_values(self, x: np.ndarray) -> np.ndarray: ...


class LinUCB:
    """Disjoint LinUCB with ridge regularisation lambda and exploration alpha."""

    name = "linucb"

    def __init__(self, n_arms: int, dim: int, alpha: float = 1.0, ridge: float = 1.0):
        self.n_arms, self.dim, self.alpha, self.ridge = n_arms, dim, alpha, ridge
        self.A = np.stack([np.eye(dim) * ridge for _ in range(n_arms)])
        self.b = np.zeros((n_arms, dim))
        self.counts = np.zeros(n_arms, dtype=int)
        self._A_inv = np.stack([np.eye(dim) / ridge for _ in range(n_arms)])

    def _theta(self, arm: int) -> np.ndarray:
        return self._A_inv[arm] @ self.b[arm]

    def arm_values(self, x: np.ndarray) -> np.ndarray:
        """UCB score per arm: predicted reward + alpha * posterior std."""
        values = np.empty(self.n_arms)
        for arm in range(self.n_arms):
            mean = float(self._theta(arm) @ x)
            var = float(x @ self._A_inv[arm] @ x)
            values[arm] = mean + self.alpha * np.sqrt(max(var, 0.0))
        return values

    def predicted_rewards(self, x: np.ndarray) -> np.ndarray:
        return np.array([float(self._theta(a) @ x) for a in range(self.n_arms)])

    def select(self, x: np.ndarray) -> int:
        return int(np.argmax(self.arm_values(x)))

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        # Sherman–Morrison rank-1 update of the inverse: O(d^2), no re-inversion.
        a_inv = self._A_inv[arm]
        denom = 1.0 + float(x @ a_inv @ x)
        self._A_inv[arm] = a_inv - np.outer(a_inv @ x, x @ a_inv) / denom
        self.counts[arm] += 1


class LinearThompsonSampling:
    """Bayesian linear regression per arm; sample theta ~ N(mu, v^2 A^-1)."""

    name = "thompson"

    def __init__(self, n_arms: int, dim: int, v: float = 0.6, ridge: float = 1.0,
                 rng: np.random.Generator | None = None):
        self.n_arms, self.dim, self.v = n_arms, dim, v
        self.rng = rng or np.random.default_rng(0)
        self.A = np.stack([np.eye(dim) * ridge for _ in range(n_arms)])
        self.b = np.zeros((n_arms, dim))
        self.counts = np.zeros(n_arms, dtype=int)

    def arm_values(self, x: np.ndarray) -> np.ndarray:
        values = np.empty(self.n_arms)
        for arm in range(self.n_arms):
            a_inv = np.linalg.inv(self.A[arm])
            mu = a_inv @ self.b[arm]
            cov = (self.v ** 2) * a_inv
            cov = (cov + cov.T) / 2 + np.eye(self.dim) * 1e-9
            theta = self.rng.multivariate_normal(mu, cov)
            values[arm] = float(theta @ x)
        return values

    def select(self, x: np.ndarray) -> int:
        return int(np.argmax(self.arm_values(x)))

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        self.counts[arm] += 1


class EpsilonGreedy:
    """Context-free epsilon-greedy over empirical arm means (baseline)."""

    name = "epsilon_greedy"

    def __init__(self, n_arms: int, dim: int, epsilon: float = 0.1,
                 rng: np.random.Generator | None = None):
        self.n_arms, self.dim, self.epsilon = n_arms, dim, epsilon
        self.rng = rng or np.random.default_rng(0)
        self.means = np.zeros(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)

    def arm_values(self, x: np.ndarray) -> np.ndarray:
        return self.means.copy()

    def select(self, x: np.ndarray) -> int:
        if self.rng.random() < self.epsilon or (self.counts == 0).any():
            untried = np.where(self.counts == 0)[0]
            return int(self.rng.choice(untried)) if len(untried) else int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.means))

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]


class RandomPolicy:
    name = "random"

    def __init__(self, n_arms: int, dim: int, rng: np.random.Generator | None = None):
        self.n_arms, self.dim = n_arms, dim
        self.rng = rng or np.random.default_rng(0)
        self.counts = np.zeros(n_arms, dtype=int)

    def arm_values(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(self.n_arms)

    def select(self, x: np.ndarray) -> int:
        return int(self.rng.integers(self.n_arms))

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        self.counts[arm] += 1


class FixedPolicy:
    """Always pick one arm (always-cheap / always-strong baselines)."""

    def __init__(self, n_arms: int, dim: int, arm: int, name: str):
        self.n_arms, self.dim, self.arm, self.name = n_arms, dim, arm, name
        self.counts = np.zeros(n_arms, dtype=int)

    def arm_values(self, x: np.ndarray) -> np.ndarray:
        v = np.zeros(self.n_arms)
        v[self.arm] = 1.0
        return v

    def select(self, x: np.ndarray) -> int:
        return self.arm

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        self.counts[arm] += 1
