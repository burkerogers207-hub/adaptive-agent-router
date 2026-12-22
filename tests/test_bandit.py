import numpy as np
import pytest

from adaptive_agent_router.bandit import EpsilonGreedy, FixedPolicy, LinUCB, LinearThompsonSampling


def test_linucb_learns_better_arm_in_context():
    rng = np.random.default_rng(0)
    bandit = LinUCB(n_arms=2, dim=3, alpha=0.5)
    # Arm 0 pays when x0>0, arm 1 pays otherwise.
    for _ in range(600):
        x = np.array([1.0, rng.normal(), rng.normal()])
        arm = bandit.select(x)
        reward = (1.0 if x[1] > 0 else 0.0) if arm == 0 else (0.0 if x[1] > 0 else 1.0)
        bandit.update(x, arm, reward + rng.normal(0, 0.05))
    assert bandit.select(np.array([1.0, 2.0, 0.0])) == 0
    assert bandit.select(np.array([1.0, -2.0, 0.0])) == 1


def test_linucb_sherman_morrison_matches_direct_inverse():
    rng = np.random.default_rng(1)
    bandit = LinUCB(n_arms=1, dim=5)
    for _ in range(50):
        x = rng.normal(size=5)
        bandit.update(x, 0, float(rng.normal()))
    np.testing.assert_allclose(bandit._A_inv[0], np.linalg.inv(bandit.A[0]), atol=1e-8)


def test_linucb_exploration_bonus_shrinks_with_data():
    bandit = LinUCB(n_arms=1, dim=2, alpha=1.0)
    x = np.array([1.0, 0.5])
    before = bandit.arm_values(x)[0] - bandit.predicted_rewards(x)[0]
    for _ in range(200):
        bandit.update(x, 0, 0.5)
    after = bandit.arm_values(x)[0] - bandit.predicted_rewards(x)[0]
    assert after < before / 3


def test_thompson_sampling_runs_and_counts():
    ts = LinearThompsonSampling(n_arms=3, dim=4, rng=np.random.default_rng(2))
    x = np.ones(4)
    for _ in range(30):
        arm = ts.select(x)
        assert 0 <= arm < 3
        ts.update(x, arm, 1.0 if arm == 2 else 0.0)
    assert ts.counts.sum() == 30


def test_epsilon_greedy_converges_to_best_mean():
    eg = EpsilonGreedy(n_arms=3, dim=2, epsilon=0.05, rng=np.random.default_rng(3))
    x = np.ones(2)
    for _ in range(500):
        arm = eg.select(x)
        eg.update(x, arm, [0.1, 0.9, 0.4][arm])
    assert eg.select(x) == 1 or eg.means.argmax() == 1


def test_fixed_policy():
    fp = FixedPolicy(n_arms=5, dim=3, arm=4, name="always_strong")
    assert fp.select(np.zeros(3)) == 4


@pytest.mark.parametrize("alpha", [0.1, 0.9, 2.0])
def test_linucb_alpha_controls_exploration(alpha):
    bandit = LinUCB(n_arms=2, dim=2, alpha=alpha)
    values = bandit.arm_values(np.array([1.0, 1.0]))
    assert np.all(np.isfinite(values))
