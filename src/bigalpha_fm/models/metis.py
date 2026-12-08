"""Public METIS model API.

The implementation remains in ``chronoalpha.py`` only to preserve compatibility
with the released checkpoint.
"""

from bigalpha_fm.models.chronoalpha import (
    ARCHITECTURE,
    BALANCE_MODES,
    ChronoAlphaModel,
    RoutingState,
)

MetisModel = ChronoAlphaModel

__all__ = [
    "ARCHITECTURE",
    "BALANCE_MODES",
    "MetisModel",
    "RoutingState",
]
