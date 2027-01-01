"""Supervised Learning package trained on Blackjack 1.1 EV Oracle labels (Phase 3)."""

from app.ml.supervised.agent import SupervisedDecision, SupervisedNeuralAI
from app.ml.supervised.model import (
    ILLEGAL_ACTION_LOGIT,
    BlackjackSupervisedNet,
    SupervisedModelConfig,
    SupervisedTaskMode,
    mask_action_scores,
)
from app.ml.supervised.trainer import (
    MODEL_FAMILY_SUPERVISED,
    SUPERVISED_CHECKPOINT_VERSION,
    SplitMetrics,
    SupervisedTrainConfig,
    SupervisedTrainResult,
    evaluate_supervised_split,
    load_supervised_checkpoint,
    save_supervised_checkpoint,
    train_from_dataset_dir,
    train_supervised_model,
)

__all__ = [
    "BlackjackSupervisedNet",
    "ILLEGAL_ACTION_LOGIT",
    "MODEL_FAMILY_SUPERVISED",
    "SUPERVISED_CHECKPOINT_VERSION",
    "SplitMetrics",
    "SupervisedDecision",
    "SupervisedModelConfig",
    "SupervisedNeuralAI",
    "SupervisedTaskMode",
    "SupervisedTrainConfig",
    "SupervisedTrainResult",
    "evaluate_supervised_split",
    "load_supervised_checkpoint",
    "mask_action_scores",
    "save_supervised_checkpoint",
    "train_from_dataset_dir",
    "train_supervised_model",
]
