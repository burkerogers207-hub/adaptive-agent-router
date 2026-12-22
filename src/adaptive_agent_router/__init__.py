"""Adaptive Agent Router: contextual-bandit routing for LLM agent strategies."""
from .system import AdaptiveAgentSystem, RewardConfig
from .types import Strategy

__version__ = "0.1.0"
__all__ = ["AdaptiveAgentSystem", "RewardConfig", "Strategy", "__version__"]
