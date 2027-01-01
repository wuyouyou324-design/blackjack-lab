"""Blackjack Lab ML v2 package: complete-coverage features, ResNet Ensemble, scaled RL, and high-precision eval.

Strictly isolated from v1 checkpoints, Blackjack engine, game rules, and the existing Oracle (`analyze_decision_v1_1`).
"""

from app.ml.v2.features import (
    FEATURE_V2_DIM,
    FEATURE_V2_NAMES,
    FEATURE_V2_SCHEMA_VERSION,
    encode_observation_v2,
    encode_public_spot_v2,
)

__all__ = [
    "FEATURE_V2_DIM",
    "FEATURE_V2_NAMES",
    "FEATURE_V2_SCHEMA_VERSION",
    "encode_observation_v2",
    "encode_public_spot_v2",
]
