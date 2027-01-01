"""features_v2.0: Public-safe state encoder with explicit discrete Blackjack strategy-boundary features.

Extends `features_v1.0` (41 dims) with:
- player_total one-hot (4..21 => 18 dims)
- pair_rank one-hot (2..10, A => 10 dims)
- hand_regime one-hot (hard_non_pair, soft_non_pair, pair => 3 dims)
- hand_card_count bucket one-hot (2 cards, 3 cards, 4+ cards => 3 dims)

Total: 41 + 18 + 10 + 3 + 3 = 75 dims.
Zero dealer hole card information is ever consumed.
"""

from __future__ import annotations

import numpy as np

from app.engine.cards import Card, Rank
from app.engine.enums import PlayerAction
from app.engine.hand import Hand
from app.ml.state_encoder import (
    FEATURE_DIM as FEATURE_V1_DIM,
    FEATURE_NAMES as FEATURE_V1_NAMES,
    StateEncoder,
)
from app.ml.types import (
    ACTION_ORDER,
    POINT_BUCKET_LABELS,
    POINT_BUCKETS,
    POINT_TO_BUCKET_INDEX,
    EnvConfig,
    EnvObservation,
)

FEATURE_V2_SCHEMA_VERSION: str = "features_v2.0"

_TOTAL_MIN = 4
_TOTAL_MAX = 21
_TOTAL_DIM = _TOTAL_MAX - _TOTAL_MIN + 1  # 18
_PAIR_DIM = len(POINT_BUCKETS)  # 10 (2..10, A)
_REGIME_DIM = 3  # hard, soft, pair
_CARD_COUNT_DIM = 3  # 2, 3, 4+

FEATURE_V2_NAMES: tuple[str, ...] = (
    *FEATURE_V1_NAMES,
    *(f"player_total_oh_{t}" for t in range(_TOTAL_MIN, _TOTAL_MAX + 1)),
    *(f"pair_rank_oh_{lbl}" for lbl in POINT_BUCKET_LABELS),
    "regime_hard",
    "regime_soft",
    "regime_pair",
    "card_count_2",
    "card_count_3",
    "card_count_4p",
)
FEATURE_V2_DIM: int = len(FEATURE_V2_NAMES)  # 75

_V1_ENCODER = StateEncoder()


def _card_point_bucket(rank: Rank) -> int:
    if rank is Rank.ACE:
        return 11
    if rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING):
        return 10
    return int(rank.value)


def _pair_bucket_index(is_pair: bool, pair_value: int | None, is_soft: bool, total: int) -> int | None:
    if not is_pair:
        return None
    if pair_value is not None and pair_value in POINT_TO_BUCKET_INDEX:
        return POINT_TO_BUCKET_INDEX[pair_value]
    if is_soft:
        return POINT_TO_BUCKET_INDEX[11]
    inferred = max(2, min(10, total // 2))
    return POINT_TO_BUCKET_INDEX.get(inferred)


def build_v2_extension(
    *,
    player_total: int,
    is_soft: bool,
    is_pair: bool,
    pair_value: int | None,
    card_count: int,
) -> list[float]:
    ext = [0.0] * (_TOTAL_DIM + _PAIR_DIM + _REGIME_DIM + _CARD_COUNT_DIM)

    # Player total one-hot (4..21)
    if _TOTAL_MIN <= player_total <= _TOTAL_MAX:
        ext[player_total - _TOTAL_MIN] = 1.0

    # Pair rank one-hot (2..10, A)
    pair_offset = _TOTAL_DIM
    p_idx = _pair_bucket_index(is_pair, pair_value, is_soft, player_total)
    if p_idx is not None:
        ext[pair_offset + p_idx] = 1.0

    # Hand regime one-hot
    regime_offset = pair_offset + _PAIR_DIM
    if is_pair:
        ext[regime_offset + 2] = 1.0
    elif is_soft:
        ext[regime_offset + 1] = 1.0
    else:
        ext[regime_offset + 0] = 1.0

    # Card count bucket one-hot
    cc_offset = regime_offset + _REGIME_DIM
    if card_count <= 2:
        ext[cc_offset + 0] = 1.0
    elif card_count == 3:
        ext[cc_offset + 1] = 1.0
    else:
        ext[cc_offset + 2] = 1.0

    return ext


def encode_observation_v2(obs: EnvObservation) -> np.ndarray:
    """Encode a viewer-isolated `EnvObservation` into the 75-dim `features_v2.0` float32 vector."""
    v1_list = list(_V1_ENCODER.encode_features(obs))
    if len(v1_list) != FEATURE_V1_DIM:
        raise ValueError(f"Expected {FEATURE_V1_DIM} v1 features, got {len(v1_list)}.")

    pair_val: int | None = None
    if obs.is_pair and len(obs.hand_cards) >= 1 and obs.hand_cards[0].rank is not None:
        pair_val = _card_point_bucket(obs.hand_cards[0].rank)

    ext = build_v2_extension(
        player_total=obs.hand_total,
        is_soft=obs.hand_is_soft,
        is_pair=obs.is_pair,
        pair_value=pair_val,
        card_count=len(obs.hand_cards),
    )
    arr = np.asarray(v1_list + ext, dtype=np.float32)
    assert arr.shape == (FEATURE_V2_DIM,)
    return arr


def encode_public_spot_v2(
    *,
    player_cards: list[Card],
    dealer_upcard: Card,
    remaining_counts: dict[int, int],
    legal_actions: tuple[PlayerAction, ...],
    is_split_hand: bool = False,
    num_decks: int = 6,
    stand_on_soft_17: bool = True,
    allow_double_after_split: bool = True,
    dealer_peek_for_blackjack: bool = True,
    blackjack_payout_ratio: float = 1.5,
    split_by_value: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast direct encoder from public spot descriptors into `(features_v2[75], action_mask[4])`.

    Mirrors `StateEncoder.encode_features` exactly for zero train/serve skew.
    """
    hand = Hand(player_cards, bet=1.0, is_split_hand=is_split_hand, is_split_aces=False)
    total, is_soft = hand.evaluate()
    is_bust = hand.is_bust
    is_nat_bj = hand.is_natural_blackjack
    legal_set = set(legal_actions)
    is_pair = PlayerAction.SPLIT in legal_set
    pair_val: int | None = None
    if is_pair and len(player_cards) == 2:
        pair_val = _card_point_bucket(player_cards[0].rank)

    # Build v1 portion (41 dims) identically to StateEncoder._build_feature_specs
    feats: list[float] = [
        max(0.0, min(1.0, (max(4, min(22, total)) - 4) / 18.0)) if player_cards else 0.0,
        1.0 if is_soft else 0.0,
        1.0 if is_pair else 0.0,
        ((pair_val - 2) / 9.0) if (is_pair and pair_val is not None) else 0.0,
        min(11, len(player_cards)) / 11.0,
        1.0 if is_split_hand else 0.0,
    ]

    # Dealer upcard one-hot (10 dims)
    up_val = _card_point_bucket(dealer_upcard.rank)
    up_idx = POINT_TO_BUCKET_INDEX[up_val]
    for i in range(len(POINT_BUCKETS)):
        feats.append(1.0 if i == up_idx else 0.0)

    # Legal action mask (4 dims)
    mask = np.zeros(len(ACTION_ORDER), dtype=np.float32)
    for i, action in enumerate(ACTION_ORDER):
        is_legal = action in legal_set
        feats.append(1.0 if is_legal else 0.0)
        if is_legal:
            mask[i] = 1.0

    # Visible remaining ratios (10 dims)
    unseen_total = sum(max(0, c) for c in remaining_counts.values())
    inv_total = 1.0 / max(1, unseen_total)
    for b in POINT_BUCKETS:
        feats.append(max(0, remaining_counts.get(b, 0)) * inv_total)

    # Hi-Lo True Count derived purely from remaining public deck counts
    low_rem = sum(max(0, remaining_counts.get(b, 0)) for b in (2, 3, 4, 5, 6))
    high_rem = sum(max(0, remaining_counts.get(b, 0)) for b in (10, 11))
    # Fresh deck has equal low & high counts (20*D each); rc = high_rem - low_rem
    rc = high_rem - low_rem
    total_shoe_cards = 52 * max(1, num_decks)
    decks_rem = max(0.25, unseen_total / 52.0)
    tc = rc / decks_rem
    tc_norm = max(-1.0, min(1.0, tc / 10.0))
    rem_ratio = max(0.0, min(1.0, unseen_total / float(total_shoe_cards)))

    feats.extend(
        [
            tc_norm,
            rem_ratio,
            1.0 if stand_on_soft_17 else 0.0,
            1.0 if allow_double_after_split else 0.0,
            1.0 if dealer_peek_for_blackjack else 0.0,
            max(0.0, min(1.0, blackjack_payout_ratio - 1.0)),
            max(0.0, min(1.0, num_decks / 8.0)),
            1.0 if split_by_value else 0.0,
            1.0 if is_bust else 0.0,
            1.0 if is_bust else 0.0,
            1.0 if is_nat_bj else 0.0,
        ]
    )

    assert len(feats) == FEATURE_V1_DIM
    ext = build_v2_extension(
        player_total=total,
        is_soft=is_soft,
        is_pair=is_pair,
        pair_value=pair_val,
        card_count=len(player_cards),
    )
    arr = np.asarray(feats + ext, dtype=np.float32)
    assert arr.shape == (FEATURE_V2_DIM,)
    return arr, mask


def default_env_config_v2() -> EnvConfig:
    return EnvConfig(
        num_decks=6,
        penetration=0.75,
        stand_on_soft_17=True,
        blackjack_payout_ratio=1.5,
        allow_double_after_split=True,
        split_by_value=True,
        dealer_peek_for_blackjack=True,
        auto_reshuffle_shoe=True,
        initial_bet=1.0,
        max_steps_per_episode=32,
        skip_immediate_terminal=True,
        player_id="agent",
    )
