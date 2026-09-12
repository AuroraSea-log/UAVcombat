"""UAVcombat: thesis-oriented 2-D UAV adversarial simulation environment."""

from .config import THESIS_OBSTACLES, UAVCombatConfig
from .env import ACTION_NAMES, DISCRETE_ACTIONS, UAVCombatEnv, UAVState

__all__ = [
    "UAVCombatConfig",
    "UAVCombatEnv",
    "UAVState",
    "THESIS_OBSTACLES",
    "DISCRETE_ACTIONS",
    "ACTION_NAMES",
]
__version__ = "0.2.0"
