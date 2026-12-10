"""UAVcombat3D: a lightweight 3-D UAV confrontation research sandbox."""

from .config import UAVCombat3DConfig, SphereObstacle
from .env import UAVCombat3DEnv, UAVState3D, DISCRETE_ACTIONS, ACTION_NAMES

__all__ = [
    "UAVCombat3DConfig",
    "SphereObstacle",
    "UAVCombat3DEnv",
    "UAVState3D",
    "DISCRETE_ACTIONS",
    "ACTION_NAMES",
]

__version__ = "0.1.0"
