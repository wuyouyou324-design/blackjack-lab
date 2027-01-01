"""Deterministic state encoders producing normalized NN feature vectors and Tabular keys."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

from app.ml.types import (
    POINT_BUCKET_LABELS,
    POINT_BUCKETS,
    POINT_TO_BUCKET_INDEX,
    EnvObservation,
    TabularStateKey,
)

FEATURE_SCHEMA_VERSION: str = "features_v1.0"
TABULAR_SCHEMA_VERSION: str = "tabular_v1.0"

TABULAR_STATE_LIMITATIONS: tuple[str, ...] = (
    "Lossy compression: full remaining-deck rank counts (10 buckets) are collapsed into a coarse "
    "Hi-Lo True Count integer bucket.",
    "Composition blind: distinct multi-card hands with the same total/softness (e.g. 6+4 vs 7+3) "
    "map to the exact same tabular key.",
    "Rule context externalized: S17/H17, DAS, Peek, payout ratio, and deck count are NOT embedded "
    "in TabularStateKey; maintain separate Q-tables per rule configuration.",
    "Non-Markov for finite-deck shoes: TabularStateKey does NOT strictly satisfy the Markov property "
    "for finite-deck Blackjack without full card-removal tracking.",
)


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Metadata describing a single dimension of the neural network feature vector."""

    index: int
    name: str
    min_value: float
    max_value: float
    normalization: str

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "normalization": self.normalization,
        }


def _build_feature_specs() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = [
        FeatureSpec(0, "player_total_norm", 0.0, 1.0, "clamp(total, 4, 22) -> (total - 4) / 18.0; 0 if empty"),
        FeatureSpec(1, "is_soft", 0.0, 1.0, "binary 1.0 if an Ace is counted as 11 else 0.0"),
        FeatureSpec(2, "is_pair", 0.0, 1.0, "binary 1.0 if current hand is eligible to split else 0.0"),
        FeatureSpec(3, "pair_value_norm", 0.0, 1.0, "(pair_value - 2) / 9.0 if is_pair else 0.0"),
        FeatureSpec(4, "hand_card_count_norm", 0.0, 1.0, "clamp(card_count, 0, 11) / 11.0"),
        FeatureSpec(5, "is_split_hand", 0.0, 1.0, "binary 1.0 if hand originated from Split else 0.0"),
    ]
    next_idx = 6
    for label in POINT_BUCKET_LABELS:
        specs.append(
            FeatureSpec(next_idx, f"dealer_upcard_{label}", 0.0, 1.0, "one-hot visible dealer upcard")
        )
        next_idx += 1
    for action_name in ("hit", "stand", "double_down", "split"):
        specs.append(
            FeatureSpec(next_idx, f"legal_{action_name}", 0.0, 1.0, "binary legal action indicator")
        )
        next_idx += 1
    for label in POINT_BUCKET_LABELS:
        specs.append(
            FeatureSpec(
                next_idx,
                f"visible_rem_ratio_{label}",
                0.0,
                1.0,
                "estimated remaining rank count / total unseen count (public cards only)",
            )
        )
        next_idx += 1
    specs.extend(
        [
            FeatureSpec(next_idx, "true_count_norm", -1.0, 1.0, "clamp(true_count, -10.0, 10.0) / 10.0"),
            FeatureSpec(next_idx + 1, "deck_remaining_ratio", 0.0, 1.0, "clamp(deck_remaining / total_cards, 0.0, 1.0)"),
            FeatureSpec(next_idx + 2, "rule_stand_on_soft_17", 0.0, 1.0, "1.0 if S17 else 0.0 (H17)"),
            FeatureSpec(next_idx + 3, "rule_allow_double_after_split", 0.0, 1.0, "1.0 if DAS allowed else 0.0"),
            FeatureSpec(next_idx + 4, "rule_dealer_peek", 0.0, 1.0, "1.0 if Peek enabled else 0.0"),
            FeatureSpec(next_idx + 5, "rule_blackjack_payout_norm", 0.0, 1.0, "clamp(payout_ratio, 1.0, 2.0) - 1.0"),
            FeatureSpec(next_idx + 6, "rule_num_decks_norm", 0.0, 1.0, "clamp(num_decks, 1, 8) / 8.0"),
            FeatureSpec(next_idx + 7, "rule_split_by_value", 0.0, 1.0, "1.0 if equal-value split else 0.0"),
            FeatureSpec(next_idx + 8, "is_terminal", 0.0, 1.0, "1.0 if episode reached SETTLED else 0.0"),
            FeatureSpec(next_idx + 9, "hand_is_bust", 0.0, 1.0, "1.0 if hand total > 21 else 0.0"),
            FeatureSpec(next_idx + 10, "hand_is_natural_blackjack", 0.0, 1.0, "1.0 if Natural BJ else 0.0"),
        ]
    )
    return tuple(specs)


FEATURE_SPECS: tuple[FeatureSpec, ...] = _build_feature_specs()
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
FEATURE_DIM: int = len(FEATURE_SPECS)


def _clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return 0.0
    if value < low:
        return low
    if value > high:
        return high
    return value


def bucket_true_count(true_count: float, *, min_bucket: int = -4, max_bucket: int = 4) -> int:
    """Discretize continuous Hi-Lo True Count into bounded integer buckets."""
    if not math.isfinite(true_count):
        return 0
    truncated = int(math.floor(true_count)) if true_count < 0 else int(math.floor(true_count))
    if truncated < min_bucket:
        return min_bucket
    if truncated > max_bucket:
        return max_bucket
    return truncated


class StateEncoder:
    """Converts viewer-isolated `EnvObservation` into NN feature vectors and Tabular keys."""

    def __init__(
        self,
        *,
        tc_min_bucket: int = -4,
        tc_max_bucket: int = 4,
    ) -> None:
        if tc_min_bucket >= tc_max_bucket:
            raise ValueError("tc_min_bucket must be strictly less than tc_max_bucket.")
        self._tc_min_bucket = tc_min_bucket
        self._tc_max_bucket = tc_max_bucket

    @property
    def feature_dim(self) -> int:
        return FEATURE_DIM

    @property
    def feature_schema_version(self) -> str:
        return FEATURE_SCHEMA_VERSION

    @property
    def tabular_schema_version(self) -> str:
        return TABULAR_SCHEMA_VERSION

    @property
    def feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES

    @property
    def feature_specs(self) -> tuple[FeatureSpec, ...]:
        return FEATURE_SPECS

    def encode_features(self, obs: EnvObservation) -> tuple[float, ...]:
        """Encode strictly public observation fields into a fixed 41-dim float vector."""
        if obs.hand_card_count <= 0:
            total_norm = 0.0
        else:
            clamped_total = _clamp(float(obs.hand_total), 4.0, 22.0)
            total_norm = (clamped_total - 4.0) / 18.0

        is_soft = 1.0 if obs.hand_is_soft else 0.0
        is_pair = 1.0 if obs.is_pair else 0.0
        pair_val_norm = (
            _clamp((float(obs.pair_value) - 2.0) / 9.0, 0.0, 1.0)
            if (obs.is_pair and obs.pair_value is not None)
            else 0.0
        )
        card_count_norm = _clamp(float(obs.hand_card_count), 0.0, 11.0) / 11.0
        is_split_hand = 1.0 if obs.hand_is_split_hand else 0.0

        dealer_onehot = [0.0] * len(POINT_BUCKETS)
        if obs.dealer_upcard_value is not None and obs.dealer_upcard_value in POINT_TO_BUCKET_INDEX:
            dealer_onehot[POINT_TO_BUCKET_INDEX[obs.dealer_upcard_value]] = 1.0

        legal_flags = [1.0 if flag else 0.0 for flag in obs.action_mask]

        rem_ratios = [
            _clamp(float(ratio), 0.0, 1.0) for ratio in obs.visible_remaining_ratios
        ]
        if len(rem_ratios) != len(POINT_BUCKETS):
            raise ValueError(
                f"Expected {len(POINT_BUCKETS)} remaining ratios, got {len(rem_ratios)}."
            )

        tc_norm = _clamp(float(obs.true_count), -10.0, 10.0) / 10.0
        deck_rem_ratio = _clamp(float(obs.deck_remaining_ratio), 0.0, 1.0)

        rule_s17 = 1.0 if obs.stand_on_soft_17 else 0.0
        rule_das = 1.0 if obs.allow_double_after_split else 0.0
        rule_peek = 1.0 if obs.dealer_peek_for_blackjack else 0.0
        rule_payout = _clamp(float(obs.blackjack_payout_ratio), 1.0, 2.0) - 1.0
        rule_num_decks = _clamp(float(obs.num_decks), 1.0, 8.0) / 8.0
        rule_split_by_value = 1.0 if obs.split_by_value else 0.0

        is_terminal = 1.0 if obs.is_terminal else 0.0
        is_bust = 1.0 if obs.hand_is_bust else 0.0
        is_nat_bj = 1.0 if obs.hand_is_natural_blackjack else 0.0

        features = (
            total_norm,
            is_soft,
            is_pair,
            pair_val_norm,
            card_count_norm,
            is_split_hand,
            *dealer_onehot,
            *legal_flags,
            *rem_ratios,
            tc_norm,
            deck_rem_ratio,
            rule_s17,
            rule_das,
            rule_peek,
            rule_payout,
            rule_num_decks,
            rule_split_by_value,
            is_terminal,
            is_bust,
            is_nat_bj,
        )
        return features

    def encode_tabular_key(self, obs: EnvObservation) -> TabularStateKey:
        """Encode observation into a compact, lossy discrete key for Tabular Q-Learning."""
        can_hit, can_stand, can_double, can_split = obs.action_mask
        _ = (can_hit, can_stand)
        pair_type = obs.pair_rank_label if (obs.is_pair and obs.pair_rank_label) else "none"
        if obs.dealer_upcard_value is None or obs.dealer_upcard_value not in POINT_TO_BUCKET_INDEX:
            upcard_label = "none"
        else:
            upcard_label = POINT_BUCKET_LABELS[POINT_TO_BUCKET_INDEX[obs.dealer_upcard_value]]
        tc_bucket = bucket_true_count(
            obs.true_count,
            min_bucket=self._tc_min_bucket,
            max_bucket=self._tc_max_bucket,
        )
        return TabularStateKey(
            player_total=obs.hand_total,
            is_soft=obs.hand_is_soft,
            can_double=can_double,
            can_split=can_split,
            pair_type=pair_type,
            dealer_upcard=upcard_label,
            true_count_bucket=tc_bucket,
        )

    def encode_action_mask(self, obs: EnvObservation) -> tuple[bool, bool, bool, bool]:
        """Return fixed 4-action boolean mask matching `(HIT, STAND, DOUBLE_DOWN, SPLIT)`."""
        return obs.action_mask

    def validate_features(self, features: tuple[float, ...] | list[float]) -> None:
        """Verify feature length, finiteness, and normalized min/max bounds."""
        if len(features) != FEATURE_DIM:
            raise ValueError(f"Expected {FEATURE_DIM} features, got {len(features)}.")
        for spec, val in zip(FEATURE_SPECS, features):
            if not math.isfinite(val):
                raise ValueError(f"Feature '{spec.name}' (index {spec.index}) is non-finite: {val!r}.")
            if val < spec.min_value - 1e-9 or val > spec.max_value + 1e-9:
                raise ValueError(
                    f"Feature '{spec.name}' (index {spec.index}) out of bounds "
                    f"[{spec.min_value}, {spec.max_value}]: {val!r}."
                )

    def state_fingerprint(self, obs: EnvObservation) -> str:
        """Return SHA-256 fingerprint of the strictly public encoded state + action mask."""
        payload = {
            "feature_schema": FEATURE_SCHEMA_VERSION,
            "tabular_schema": TABULAR_SCHEMA_VERSION,
            "features": [round(v, 10) for v in self.encode_features(obs)],
            "tabular_key": self.encode_tabular_key(obs).to_string(),
            "action_mask": list(obs.action_mask),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def get_schema_metadata(self) -> dict[str, object]:
        """Export complete schema metadata for model checkpoints and datasets."""
        return {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_dim": FEATURE_DIM,
            "features": [spec.to_dict() for spec in FEATURE_SPECS],
            "tabular_schema_version": TABULAR_SCHEMA_VERSION,
            "tabular_tc_buckets": [self._tc_min_bucket, self._tc_max_bucket],
            "tabular_limitations": list(TABULAR_STATE_LIMITATIONS),
        }
