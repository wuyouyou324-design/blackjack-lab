"""Phase 1: Complete-coverage distilled dataset (`coverage_v2`) and independent high-precision eval (`unseen_v2`).

Uses within-cell stratified splits so ZERO legal Blackjack strategic cells (such as Hard 11 vs 5)
are ever completely excluded from training. All features use strictly public information.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from app.engine.cards import Card, Rank, Suit
from app.engine.enums import PlayerAction
from app.engine.hand import Hand
from app.ml.types import ACTION_ORDER, POINT_BUCKETS
from app.ml.v2.features import (
    FEATURE_V2_DIM,
    FEATURE_V2_SCHEMA_VERSION,
    encode_public_spot_v2,
)
from app.research.ai_agents import AIObservation, compute_action_evs
from app.research.decision_model import analyze_decision_v1_1

_SUITS = (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)
_UPCARD_RANKS: tuple[Rank, ...] = (
    Rank.TWO,
    Rank.THREE,
    Rank.FOUR,
    Rank.FIVE,
    Rank.SIX,
    Rank.SEVEN,
    Rank.EIGHT,
    Rank.NINE,
    Rank.TEN,
    Rank.ACE,
)
_PAIR_RANKS: tuple[Rank, ...] = (
    Rank.TWO,
    Rank.THREE,
    Rank.FOUR,
    Rank.FIVE,
    Rank.SIX,
    Rank.SEVEN,
    Rank.EIGHT,
    Rank.NINE,
    Rank.TEN,
    Rank.ACE,
)
_ALL_RANKS: tuple[Rank, ...] = (
    Rank.TWO,
    Rank.THREE,
    Rank.FOUR,
    Rank.FIVE,
    Rank.SIX,
    Rank.SEVEN,
    Rank.EIGHT,
    Rank.NINE,
    Rank.TEN,
    Rank.JACK,
    Rank.QUEEN,
    Rank.KING,
    Rank.ACE,
)


def _rank_bucket(rank: Rank) -> int:
    if rank is Rank.ACE:
        return 11
    if rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING):
        return 10
    return int(rank.value)


def _fresh_counts(num_decks: int) -> dict[int, int]:
    return {v: (16 * num_decks if v == 10 else 4 * num_decks) for v in POINT_BUCKETS}


def _hand_category(cards: list[Card], is_pair: bool, is_split_hand: bool) -> str:
    if is_pair:
        return "pair"
    if is_split_hand:
        return "split_subhand"
    total, is_soft = Hand(cards).evaluate()
    if is_soft:
        return "soft"
    if total <= 11:
        return "hard_4_11"
    if total <= 16:
        return "hard_12_16"
    return "hard_17_21"


def _make_removed_cards_for_profile(
    rng: random.Random,
    profile: str,
    num_decks: int,
    reserved: list[Card],
) -> list[Card]:
    """Sample realistic public removed cards creating varied finite-shoe compositions."""
    avail = _fresh_counts(num_decks)
    for c in reserved:
        b = _rank_bucket(c.rank)
        avail[b] = max(0, avail[b] - 1)

    total_shoe = 52 * num_decks
    if profile == "fresh":
        return []
    if profile == "ten_rich":
        # Remove mostly low cards (2..6) so remaining shoe is rich in 10s & Aces
        n_rem = rng.randint(int(0.15 * total_shoe), int(0.50 * total_shoe))
        weights = {b: (4.0 if b in (2, 3, 4, 5, 6) else 0.7 if b in (7, 8, 9) else 0.25) for b in POINT_BUCKETS}
    elif profile == "ten_poor":
        # Remove mostly 10s & Aces
        n_rem = rng.randint(int(0.15 * total_shoe), int(0.50 * total_shoe))
        weights = {b: (4.0 if b in (10, 11) else 0.6 if b in (7, 8, 9) else 0.3) for b in POINT_BUCKETS}
    elif profile == "balanced_deep":
        n_rem = rng.randint(int(0.35 * total_shoe), int(0.72 * total_shoe))
        weights = {b: 1.0 for b in POINT_BUCKETS}
    else:  # random_mid
        n_rem = rng.randint(int(0.05 * total_shoe), int(0.65 * total_shoe))
        weights = {b: rng.uniform(0.4, 2.2) for b in POINT_BUCKETS}

    removed: list[Card] = []
    buckets = list(POINT_BUCKETS)
    bucket_to_rank = {
        2: Rank.TWO,
        3: Rank.THREE,
        4: Rank.FOUR,
        5: Rank.FIVE,
        6: Rank.SIX,
        7: Rank.SEVEN,
        8: Rank.EIGHT,
        9: Rank.NINE,
        10: Rank.TEN,
        11: Rank.ACE,
    }
    ten_ranks = (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING)
    ten_used: dict[Rank, int] = {r: 0 for r in ten_ranks}
    for c in reserved:
        if c.rank in ten_used:
            ten_used[c.rank] += 1
    max_per_rank = 4 * num_decks
    ten_cursor = 0
    for i in range(n_rem):
        w = [weights[b] * avail[b] for b in buckets]
        s = sum(w)
        if s <= 0.0:
            break
        chosen_b = rng.choices(buckets, weights=w, k=1)[0]
        avail[chosen_b] -= 1
        if chosen_b == 10:
            picked: Rank | None = None
            for _ in range(4):
                cand = ten_ranks[ten_cursor % 4]
                ten_cursor += 1
                if ten_used[cand] < max_per_rank:
                    picked = cand
                    ten_used[cand] += 1
                    break
            if picked is None:
                continue
            removed.append(Card(picked, _SUITS[i % 4]))
        else:
            removed.append(Card(bucket_to_rank[chosen_b], _SUITS[i % 4]))
    return removed


def _remaining_counts(num_decks: int, visible_cards: list[Card]) -> dict[int, int]:
    counts = _fresh_counts(num_decks)
    for c in visible_cards:
        b = _rank_bucket(c.rank)
        if counts[b] > 0:
            counts[b] -= 1
    return counts


def _dp_evs_for_spot(
    *,
    player_cards: list[Card],
    dealer_upcard: Card,
    removed_cards: list[Card],
    legal_actions: tuple[PlayerAction, ...],
    is_split_hand: bool,
    num_decks: int,
    stand_on_soft_17: bool = True,
    allow_double_after_split: bool = True,
    dealer_peek_for_blackjack: bool = True,
    blackjack_payout_ratio: float = 1.5,
) -> np.ndarray:
    hand = Hand(player_cards, bet=1.0, is_split_hand=is_split_hand, is_split_aces=False)
    vis = tuple(player_cards) + (dealer_upcard,) + tuple(removed_cards)
    obs = AIObservation(
        ai_name="dp_teacher_v2",
        hand=hand,
        dealer_upcard=dealer_upcard,
        legal_actions=legal_actions,
        visible_cards=vis,
        num_decks=num_decks,
        stand_on_soft_17=stand_on_soft_17,
        blackjack_payout_ratio=blackjack_payout_ratio,
        allow_double_after_split=allow_double_after_split,
        dealer_peek_for_blackjack=dealer_peek_for_blackjack,
        split_by_value=True,
    )
    ev_map = compute_action_evs(obs)
    out = np.zeros(len(ACTION_ORDER), dtype=np.float32)
    for i, act in enumerate(ACTION_ORDER):
        if act in ev_map:
            out[i] = float(ev_map[act])
    return out


def _enumerate_canonical_spots() -> list[tuple[str, list[Card], tuple[PlayerAction, ...], bool]]:
    """Enumerate 100% of legal strategic Blackjack hand types (hard, soft, pair, split_subhand)."""
    spots: list[tuple[str, list[Card], tuple[PlayerAction, ...], bool]] = []

    # 1. Hard 2-card non-pair hands (totals 5..20) -> H/S/D and split_subhand H/S/D
    hard_2card: dict[int, list[tuple[Rank, Rank]]] = {
        5: [(Rank.TWO, Rank.THREE)],
        6: [(Rank.TWO, Rank.FOUR)],
        7: [(Rank.TWO, Rank.FIVE), (Rank.THREE, Rank.FOUR)],
        8: [(Rank.TWO, Rank.SIX), (Rank.THREE, Rank.FIVE)],
        9: [(Rank.TWO, Rank.SEVEN), (Rank.THREE, Rank.SIX), (Rank.FOUR, Rank.FIVE)],
        10: [(Rank.TWO, Rank.EIGHT), (Rank.THREE, Rank.SEVEN), (Rank.FOUR, Rank.SIX)],
        11: [(Rank.TWO, Rank.NINE), (Rank.THREE, Rank.EIGHT), (Rank.FOUR, Rank.SEVEN), (Rank.FIVE, Rank.SIX)],
        12: [(Rank.TEN, Rank.TWO), (Rank.NINE, Rank.THREE), (Rank.EIGHT, Rank.FOUR), (Rank.SEVEN, Rank.FIVE)],
        13: [(Rank.TEN, Rank.THREE), (Rank.NINE, Rank.FOUR), (Rank.EIGHT, Rank.FIVE), (Rank.SEVEN, Rank.SIX)],
        14: [(Rank.TEN, Rank.FOUR), (Rank.NINE, Rank.FIVE), (Rank.EIGHT, Rank.SIX)],
        15: [(Rank.TEN, Rank.FIVE), (Rank.NINE, Rank.SIX), (Rank.EIGHT, Rank.SEVEN)],
        16: [(Rank.TEN, Rank.SIX), (Rank.NINE, Rank.SEVEN)],
        17: [(Rank.TEN, Rank.SEVEN), (Rank.NINE, Rank.EIGHT)],
        18: [(Rank.TEN, Rank.EIGHT)],
        19: [(Rank.TEN, Rank.NINE)],
        20: [(Rank.TEN, Rank.JACK)],  # non-pair representation (pair 10s covered separately)
    }
    for total, combos in hard_2card.items():
        # Wait: 10+J is equal-value pair if split_by_value=True, so exclude from non-pair hard 20
        for r1, r2 in combos:
            if total == 20:
                continue
            cards = [Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS)]
            cell = f"H{total}_2c"
            spots.append((cell, cards, (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN), False))
            # Split subhand with DAS allowed (H/S/D)
            spots.append((f"SP_{cell}", cards, (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN), True))

    # 2. Hard 3-card non-pair hands (totals 6..20, H/S only)
    hard_3card: list[tuple[Rank, Rank, Rank]] = [
        (Rank.TWO, Rank.TWO, Rank.TWO),      # 6
        (Rank.TWO, Rank.TWO, Rank.THREE),    # 7
        (Rank.TWO, Rank.THREE, Rank.THREE),  # 8
        (Rank.TWO, Rank.THREE, Rank.FOUR),   # 9
        (Rank.TWO, Rank.THREE, Rank.FIVE),   # 10
        (Rank.TWO, Rank.FOUR, Rank.FIVE),    # 11
        (Rank.TWO, Rank.FOUR, Rank.SIX),     # 12
        (Rank.TWO, Rank.FIVE, Rank.SIX),     # 13
        (Rank.THREE, Rank.FIVE, Rank.SIX),   # 14
        (Rank.FOUR, Rank.FIVE, Rank.SIX),    # 15
        (Rank.FOUR, Rank.FIVE, Rank.SEVEN),  # 16
        (Rank.FOUR, Rank.SIX, Rank.SEVEN),   # 17
        (Rank.FOUR, Rank.SIX, Rank.EIGHT),   # 18
        (Rank.FIVE, Rank.SIX, Rank.EIGHT),   # 19
        (Rank.FIVE, Rank.SEVEN, Rank.EIGHT), # 20
    ]
    for r1, r2, r3 in hard_3card:
        cards = [Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS), Card(r3, Suit.DIAMONDS)]
        tot, _ = Hand(cards).evaluate()
        spots.append((f"H{tot}_3c", cards, (PlayerAction.HIT, PlayerAction.STAND), False))
        spots.append((f"SP_H{tot}_3c", cards, (PlayerAction.HIT, PlayerAction.STAND), True))

    # 3. Soft 2-card hands (A+2..A+9 => Soft 13..20)
    for r2 in (Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE):
        cards = [Card(Rank.ACE, Suit.SPADES), Card(r2, Suit.HEARTS)]
        tot, _ = Hand(cards).evaluate()
        spots.append((f"S{tot}_2c", cards, (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN), False))
        spots.append((f"SP_S{tot}_2c", cards, (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN), True))

    # 4. Soft 3-card hands (H/S only)
    for r2, r3 in [
        (Rank.ACE, Rank.TWO),   # wait A+A+2 = S14
        (Rank.TWO, Rank.TWO),   # S15
        (Rank.TWO, Rank.THREE), # S16
        (Rank.TWO, Rank.FOUR),  # S17
        (Rank.THREE, Rank.FOUR),# S18
        (Rank.THREE, Rank.FIVE),# S19
        (Rank.FOUR, Rank.FIVE), # S20
    ]:
        cards = [Card(Rank.ACE, Suit.SPADES), Card(r2, Suit.HEARTS), Card(r3, Suit.DIAMONDS)]
        tot, _ = Hand(cards).evaluate()
        spots.append((f"S{tot}_3c", cards, (PlayerAction.HIT, PlayerAction.STAND), False))
        spots.append((f"SP_S{tot}_3c", cards, (PlayerAction.HIT, PlayerAction.STAND), True))

    # 5. All 10 pair ranks (2,2 .. 10,10, A,A) with H/S/D/P
    for pr in _PAIR_RANKS:
        cards = [Card(pr, Suit.SPADES), Card(pr, Suit.HEARTS)]
        cell = f"P_{pr.value}"
        spots.append((cell, cards, (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN, PlayerAction.SPLIT), False))
        # Also cover same 2-card total as split subhand (no resplit => H/S/D)
        spots.append((f"SP_{cell}", cards, (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN), True))

    # 6. Non-pair Hard 20 (split subhand of 10+10 cannot resplit, or 3-card 20 already covered)
    # 7. Hard 4 (2+2 as split subhand H/S/D) already covered in SP_P_2 above.
    return spots


def build_coverage_v2_dataset(
    out_dir: Path,
    *,
    seed: int = 20260701,
    num_decks: int = 6,
    samples_per_cell_upcard: int = 6,
) -> dict[str, Any]:
    """Generate complete-coverage DP-distilled dataset with within-cell train/val/test split."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    canonical_spots = _enumerate_canonical_spots()
    profiles = ("fresh", "ten_rich", "ten_poor", "balanced_deep", "random_mid")

    # Group samples per strategic cell `(cell, upcard)` so every cell is guaranteed in train!
    X_list: list[np.ndarray] = []
    M_list: list[np.ndarray] = []
    EV_list: list[np.ndarray] = []
    split_list: list[int] = []  # 0=train, 1=val, 2=test
    cat_list: list[str] = []
    cell_keys: list[str] = []

    cell_split_counts: dict[str, Counter[int]] = defaultdict(Counter)
    cat_counts: Counter[str] = Counter()

    # Extra multiplier for high-impact cells (hard_4_11, pairs, soft 13-19)
    for cell_id, cards, legal_actions, is_split in canonical_spots:
        is_pair = PlayerAction.SPLIT in legal_actions
        cat = _hand_category(cards, is_pair, is_split)
        reps = samples_per_cell_upcard
        if cat == "pair":
            reps = samples_per_cell_upcard * 2
        elif cat == "hard_4_11" and not is_split:
            tot, _ = Hand(cards).evaluate()
            if tot in (9, 10, 11):
                reps = samples_per_cell_upcard * 2
        elif cat == "soft" and not is_split:
            tot, _ = Hand(cards).evaluate()
            if 13 <= tot <= 19:
                reps = int(samples_per_cell_upcard * 1.5)

        for up_rank in _UPCARD_RANKS:
            up_card = Card(up_rank, Suit.CLUBS)
            cell_up_key = f"{cell_id}|u={up_rank.value}"
            # Guarantee balanced within-cell split: deterministic permutation of reps
            # Indices: 0..train_n-1 => train, next val_n => val, rest => test (always >= 1 train)
            if reps >= 8:
                n_val = max(1, int(round(reps * 0.15)))
                n_test = max(1, int(round(reps * 0.10)))
            elif reps >= 5:
                n_val = 1
                n_test = 1 if rng.random() < 0.6 else 0
            else:
                n_val = 1 if rng.random() < 0.25 else 0
                n_test = 0
            n_train = max(1, reps - n_val - n_test)
            split_assign = ([0] * n_train) + ([1] * n_val) + ([2] * n_test)
            rng.shuffle(split_assign)

            for idx_rep in range(reps):
                profile = "fresh" if idx_rep == 0 else profiles[idx_rep % len(profiles)]
                # Shuffle suits slightly for variety without changing rank distribution
                removed = _make_removed_cards_for_profile(rng, profile, num_decks, [*cards, up_card])
                rem_counts = _remaining_counts(num_decks, [*cards, up_card, *removed])
                x, mask = encode_public_spot_v2(
                    player_cards=cards,
                    dealer_upcard=up_card,
                    remaining_counts=rem_counts,
                    legal_actions=legal_actions,
                    is_split_hand=is_split,
                    num_decks=num_decks,
                )
                evs = _dp_evs_for_spot(
                    player_cards=cards,
                    dealer_upcard=up_card,
                    removed_cards=removed,
                    legal_actions=legal_actions,
                    is_split_hand=is_split,
                    num_decks=num_decks,
                )
                sp = split_assign[idx_rep]
                X_list.append(x)
                M_list.append(mask)
                EV_list.append(evs)
                split_list.append(sp)
                cat_list.append(cat)
                cell_keys.append(cell_up_key)
                cell_split_counts[cell_up_key][sp] += 1
                cat_counts[cat] += 1

    X = np.stack(X_list, axis=0).astype(np.float32)
    M = np.stack(M_list, axis=0).astype(np.float32)
    EV = np.stack(EV_list, axis=0).astype(np.float32)
    SP = np.asarray(split_list, dtype=np.int8)

    # Verify ZERO strategic cells missing from training!
    cells_missing_train = [k for k, cnt in cell_split_counts.items() if cnt[0] == 0]
    assert not cells_missing_train, f"Cells missing from train: {cells_missing_train[:5]}"

    np.savez_compressed(
        out_dir / "arrays.npz",
        features=X,
        action_masks=M,
        evs=EV,
        splits=SP,
        categories=np.asarray(cat_list),
    )

    split_counts = {
        "train": int((SP == 0).sum()),
        "val": int((SP == 1).sum()),
        "test": int((SP == 2).sum()),
    }
    meta = {
        "dataset_id": "coverage_v2",
        "schema_version": "dataset_v2.0",
        "feature_schema_version": FEATURE_V2_SCHEMA_VERSION,
        "feature_dim": FEATURE_V2_DIM,
        "seed": seed,
        "num_decks": num_decks,
        "num_samples": int(len(X_list)),
        "unique_cells": len(cell_split_counts),
        "cells_missing_from_train": len(cells_missing_train),
        "split_strategy": "within_cell_stratified_by_shoe_composition",
        "split_counts": split_counts,
        "category_counts": dict(sorted(cat_counts.items())),
        "teacher": "composition_weighted_finite_deck_dp (compute_action_evs)",
        "generation_time_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _sample_random_hand_for_category(
    rng: random.Random,
    category: str,
) -> tuple[list[Card], tuple[PlayerAction, ...], bool]:
    if category == "pair":
        pr = rng.choice(_PAIR_RANKS)
        return (
            [Card(pr, Suit.SPADES), Card(pr, Suit.HEARTS)],
            (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN, PlayerAction.SPLIT),
            False,
        )
    if category == "split_subhand":
        # Either 2-card split subhand (H/S/D) or 3-card split subhand (H/S)
        if rng.random() < 0.7:
            while True:
                r1 = rng.choice(_ALL_RANKS)
                r2 = rng.choice(_ALL_RANKS)
                hand = Hand([Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS)], is_split_hand=True)
                if hand.total < 21:
                    return (
                        [Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS)],
                        (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN),
                        True,
                    )
        else:
            while True:
                r1, r2, r3 = rng.choice(_ALL_RANKS), rng.choice(_ALL_RANKS), rng.choice(_ALL_RANKS)
                hand = Hand([Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS), Card(r3, Suit.DIAMONDS)], is_split_hand=True)
                if not hand.is_bust and hand.total < 21:
                    return (
                        [Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS), Card(r3, Suit.DIAMONDS)],
                        (PlayerAction.HIT, PlayerAction.STAND),
                        True,
                    )
    if category == "soft":
        if rng.random() < 0.7:
            r2 = rng.choice((Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE))
            return (
                [Card(Rank.ACE, Suit.SPADES), Card(r2, Suit.HEARTS)],
                (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN),
                False,
            )
        while True:
            r2, r3 = rng.choice(_ALL_RANKS), rng.choice(_ALL_RANKS)
            hand = Hand([Card(Rank.ACE, Suit.SPADES), Card(r2, Suit.HEARTS), Card(r3, Suit.DIAMONDS)])
            tot, soft = hand.evaluate()
            if soft and tot < 21:
                return (
                    [Card(Rank.ACE, Suit.SPADES), Card(r2, Suit.HEARTS), Card(r3, Suit.DIAMONDS)],
                    (PlayerAction.HIT, PlayerAction.STAND),
                    False,
                )
    if category == "hard_4_11":
        while True:
            r1 = rng.choice((Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE))
            r2 = rng.choice((Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE))
            if _rank_bucket(r1) == _rank_bucket(r2):
                continue
            hand = Hand([Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS)])
            tot, soft = hand.evaluate()
            if not soft and 5 <= tot <= 11:
                return (
                    [Card(r1, Suit.SPADES), Card(r2, Suit.HEARTS)],
                    (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN),
                    False,
                )
    if category == "hard_12_16":
        use_3 = rng.random() < 0.35
        while True:
            rs = [rng.choice(_ALL_RANKS) for _ in range(3 if use_3 else 2)]
            if not use_3 and _rank_bucket(rs[0]) == _rank_bucket(rs[1]):
                continue
            hand = Hand([Card(r, _SUITS[i]) for i, r in enumerate(rs)])
            tot, soft = hand.evaluate()
            if not soft and 12 <= tot <= 16:
                legal = (PlayerAction.HIT, PlayerAction.STAND) if use_3 else (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN)
                return ([Card(r, _SUITS[i]) for i, r in enumerate(rs)], legal, False)
    # hard_17_21
    while True:
        use_3 = rng.random() < 0.35
        rs = [rng.choice(_ALL_RANKS) for _ in range(3 if use_3 else 2)]
        if not use_3 and _rank_bucket(rs[0]) == _rank_bucket(rs[1]):
            continue
        hand = Hand([Card(r, _SUITS[i]) for i, r in enumerate(rs)])
        tot, soft = hand.evaluate()
        if not soft and 17 <= tot <= 20:
            legal = (PlayerAction.HIT, PlayerAction.STAND) if use_3 else (PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN)
            return ([Card(r, _SUITS[i]) for i, r in enumerate(rs)], legal, False)


def build_unseen_v2_benchmark(
    out_dir: Path,
    *,
    seed: int = 20270101,
    num_decks: int = 6,
    oracle_sims: int = 2000,
    high_prec_sims: int = 12000,
    pair_high_prec_count: int = 100,
) -> dict[str, Any]:
    """Build independent `unseen_v2` benchmark (1,000 states) with Oracle v1.1 AND High-Precision Ground Truth.

    Note:
    - On `exact_combinatorial` states, ground truth is the exact analytical EV (`SE = 0`).
    - On `hybrid_or_mc` (`pair` with SPLIT legal), we evaluate:
        * Existing Oracle v1.1 (`num_simulations=2000`, seed independent from ground truth)
        * High-Precision Reference (`num_simulations=high_prec_sims`, independent seed)
      so we can objectively measure whether any v2 model beats the noisy Oracle v1.1 on split decisions!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    quotas = {
        "hard_4_11": 180,
        "hard_12_16": 180,
        "hard_17_21": 140,
        "soft": 180,
        "pair": 160,
        "split_subhand": 160,
    }
    profiles = ("fresh", "ten_rich", "ten_poor", "balanced_deep", "random_mid")

    records: list[dict[str, Any]] = []
    pair_hi_done = 0

    for cat, quota in quotas.items():
        for i in range(quota):
            cards, legal, is_split = _sample_random_hand_for_category(rng, cat)
            up_rank = rng.choice(_UPCARD_RANKS)
            up_card = Card(up_rank, Suit.CLUBS)
            profile = profiles[i % len(profiles)]
            removed = _make_removed_cards_for_profile(rng, profile, num_decks, [*cards, up_card])

            is_pair = PlayerAction.SPLIT in legal
            rem_counts = _remaining_counts(num_decks, [*cards, up_card, *removed])

            # Oracle v1.1 prediction (exact on non-pair, 2000-sim hybrid MC on pair!)
            # Note: analyze_decision_v1_1 uses identical rules; we keep it strictly unmodified.
            oracle_seed = 500000 + len(records) * 17
            gt_seed = 900000 + len(records) * 31

            oracle_res = analyze_decision_v1_1(
                player_cards=[c.rank for c in cards],
                dealer_upcard=up_rank,
                num_decks=num_decks,
                known_removed_cards=[c.rank for c in removed],
                calculation_mode="auto",
                num_simulations=oracle_sims,
                seed=oracle_seed,
            )
            calc_method = oracle_res.calculation_method
            oracle_evs = {k: float(v) for k, v in oracle_res.action_ev.items()}
            oracle_action = str(oracle_res.recommended_action)

            # High-precision Ground Truth:
            # Exact states => exact analytical EV directly from Oracle (SE = 0)
            # Pair states (first `pair_high_prec_count`) => independent high-sim MC (`high_prec_sims`)
            has_high_prec_ref = False
            gt_evs = dict(oracle_evs)
            if is_pair and pair_hi_done < pair_high_prec_count:
                gt_res = analyze_decision_v1_1(
                    player_cards=[c.rank for c in cards],
                    dealer_upcard=up_rank,
                    num_decks=num_decks,
                    known_removed_cards=[c.rank for c in removed],
                    calculation_mode="auto",
                    num_simulations=high_prec_sims,
                    seed=gt_seed,
                )
                gt_evs = {k: float(v) for k, v in gt_res.action_ev.items()}
                has_high_prec_ref = True
                pair_hi_done += 1
            elif not is_pair:
                has_high_prec_ref = True

            # Respect the exact legal mask of the spot (split_subhand disables split; 3-card disables double)
            legal_strs = [a.value for a in legal]
            gt_legal_evs = {k: gt_evs[k] for k in legal_strs if k in gt_evs}
            oracle_legal_evs = {k: oracle_evs[k] for k in legal_strs if k in oracle_evs}
            gt_best_action = max(gt_legal_evs, key=lambda k: gt_legal_evs[k])
            oracle_masked_action = max(oracle_legal_evs, key=lambda k: oracle_legal_evs[k])

            # Store strictly public descriptors
            records.append(
                {
                    "sample_id": len(records),
                    "category": cat,
                    "player_cards": [c.rank.value for c in cards],
                    "dealer_upcard": up_rank.value,
                    "removed_cards": [c.rank.value for c in removed],
                    "is_split_hand": is_split,
                    "legal_actions": legal_strs,
                    "num_decks": num_decks,
                    "shoe_profile": profile,
                    "calculation_method": calc_method,
                    "has_high_prec_ref": has_high_prec_ref,
                    "oracle_v1_1_action": oracle_masked_action,
                    "oracle_v1_1_evs": oracle_legal_evs,
                    "gt_best_action": gt_best_action,
                    "gt_evs": gt_legal_evs,
                }
            )
            if (len(records) % 200) == 0:
                print(f"  [unseen_v2] {len(records)}/1000 built ({time.perf_counter()-t0:.1f}s)", flush=True)

    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    meta = {
        "dataset_id": "unseen_v2",
        "schema_version": "eval_v2.0",
        "seed": seed,
        "num_decks": num_decks,
        "num_samples": len(records),
        "category_counts": dict(sorted(Counter(r["category"] for r in records).items())),
        "oracle_sims": oracle_sims,
        "high_prec_sims": high_prec_sims,
        "pair_high_prec_count": pair_hi_done,
        "exact_states": sum(1 for r in records if r["calculation_method"] == "exact_combinatorial"),
        "hybrid_or_mc_states": sum(1 for r in records if r["calculation_method"] != "exact_combinatorial"),
        "generation_time_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    base = Path("ml_artifacts/v2/datasets")
    print("Building coverage_v2...", flush=True)
    cov_meta = build_coverage_v2_dataset(base / "coverage_v2")
    print("coverage_v2 DONE:", json.dumps(cov_meta, indent=2), flush=True)
    print("Building unseen_v2 (high-precision benchmark)...", flush=True)
    unseen_meta = build_unseen_v2_benchmark(base / "unseen_v2", pair_high_prec_count=80, high_prec_sims=10000)
    print("unseen_v2 DONE:", json.dumps(unseen_meta, indent=2), flush=True)
