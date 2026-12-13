"""Blackjack 1.1 Decision Engine: exact finite-deck combinatorial EV and seeded Monte Carlo analysis."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
from typing import Literal

from app.engine.cards import Card
from app.engine.dealer import Dealer
from app.engine.enums import PlayerAction, Rank, Suit
from app.engine.hand import Hand
from app.research.strategy import recommend_action

MODEL_NAME = "Blackjack 1.1"
SUPPORTED_DECK_COUNTS: tuple[int, ...] = (1, 2, 6, 8)
CalculationMode = Literal["auto", "monte_carlo"]


@dataclass(frozen=True, slots=True)
class DecisionRules:
    """Rule configuration for Blackjack 1.1 decision analysis."""

    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = 1.5
    allow_double_after_split: bool = True
    allow_resplit: bool = False
    split_by_value: bool = True
    dealer_peek_for_blackjack: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "stand_on_soft_17": self.stand_on_soft_17,
            "blackjack_payout_ratio": self.blackjack_payout_ratio,
            "allow_double_after_split": self.allow_double_after_split,
            "allow_resplit": self.allow_resplit,
            "split_by_value": self.split_by_value,
            "dealer_peek_for_blackjack": self.dealer_peek_for_blackjack,
        }


@dataclass(frozen=True, slots=True)
class ActionEvaluationV11:
    """Expected value, outcome probabilities, and calculation precision for one legal action."""

    action: str
    ev_per_unit: float
    ev_percent: float
    expected_wager_units: float
    win_prob: float
    push_prob: float
    loss_prob: float
    bust_prob: float
    method: Literal["exact", "monte_carlo"]
    simulation_count: int | None = None
    std_error_per_unit: float = 0.0
    std_error_percent: float = 0.0
    ci_95_low_percent: float | None = None
    ci_95_high_percent: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "ev_per_unit": round(self.ev_per_unit, 6),
            "ev_percent": round(self.ev_percent, 4),
            "expected_wager_units": round(self.expected_wager_units, 4),
            "win_prob": round(self.win_prob, 6),
            "push_prob": round(self.push_prob, 6),
            "loss_prob": round(self.loss_prob, 6),
            "bust_prob": round(self.bust_prob, 6),
            "method": self.method,
            "simulation_count": self.simulation_count,
            "std_error_per_unit": round(self.std_error_per_unit, 6),
            "std_error_percent": round(self.std_error_percent, 4),
            "ci_95_low_percent": (
                round(self.ci_95_low_percent, 4) if self.ci_95_low_percent is not None else None
            ),
            "ci_95_high_percent": (
                round(self.ci_95_high_percent, 4) if self.ci_95_high_percent is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class DecisionExplanation:
    """Data-grounded structured explanation of the optimal recommendation."""

    why_recommended: str
    why_alternatives_worse: list[str]
    dealer_upcard_impact: str
    player_hand_characteristics: str

    def to_dict(self) -> dict[str, object]:
        return {
            "why_recommended": self.why_recommended,
            "why_alternatives_worse": list(self.why_alternatives_worse),
            "dealer_upcard_impact": self.dealer_upcard_impact,
            "player_hand_characteristics": self.player_hand_characteristics,
        }


@dataclass(frozen=True, slots=True)
class UncertaintySummary:
    """Sampling uncertainty metadata when Monte Carlo is used for one or more actions."""

    seed: int
    simulation_count: int
    max_std_error_per_unit: float
    max_std_error_percent: float
    recommended_action_std_error_percent: float
    recommended_action_ci_95_low_percent: float | None
    recommended_action_ci_95_high_percent: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "simulation_count": self.simulation_count,
            "max_std_error_per_unit": round(self.max_std_error_per_unit, 6),
            "max_std_error_percent": round(self.max_std_error_percent, 4),
            "recommended_action_std_error_percent": round(
                self.recommended_action_std_error_percent, 4
            ),
            "recommended_action_ci_95_low_percent": (
                round(self.recommended_action_ci_95_low_percent, 4)
                if self.recommended_action_ci_95_low_percent is not None
                else None
            ),
            "recommended_action_ci_95_high_percent": (
                round(self.recommended_action_ci_95_high_percent, 4)
                if self.recommended_action_ci_95_high_percent is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class DecisionAnalysisResult:
    """Complete verified Blackjack 1.1 decision analysis payload."""

    model_name: str
    player_cards: tuple[str, ...]
    dealer_upcard: str
    num_decks: int
    known_removed_cards: tuple[str, ...]
    rules: DecisionRules
    hand_type: Literal["hard", "soft", "pair", "natural_blackjack", "bust"]
    player_total: int
    is_soft: bool
    is_pair: bool
    is_natural_blackjack: bool
    is_bust: bool
    legal_actions: tuple[str, ...]
    recommended_action: str | None
    action_ev: dict[str, float]
    probabilities: dict[str, dict[str, float]]
    action_evaluations: tuple[ActionEvaluationV11, ...]
    dealer_distribution: dict[str, float]
    explanation: DecisionExplanation
    calculation_method: Literal["exact_combinatorial", "hybrid_exact_and_monte_carlo", "monte_carlo"]
    simulation_count: int | None
    seed: int | None
    uncertainty: UncertaintySummary | None
    ev_formula: str
    ev_basis_note: str
    remaining_cards_count: int
    remaining_rank_counts: dict[str, int]
    assumptions_and_limits: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "player_cards": list(self.player_cards),
            "dealer_upcard": self.dealer_upcard,
            "num_decks": self.num_decks,
            "known_removed_cards": list(self.known_removed_cards),
            "rules": self.rules.to_dict(),
            "hand_type": self.hand_type,
            "player_total": self.player_total,
            "is_soft": self.is_soft,
            "is_pair": self.is_pair,
            "is_natural_blackjack": self.is_natural_blackjack,
            "is_bust": self.is_bust,
            "legal_actions": list(self.legal_actions),
            "recommended_action": self.recommended_action,
            "action_ev": {k: round(v, 6) for k, v in self.action_ev.items()},
            "probabilities": {
                act: {pk: round(pv, 6) for pk, pv in pmap.items()}
                for act, pmap in self.probabilities.items()
            },
            "action_evaluations": [ev.to_dict() for ev in self.action_evaluations],
            "dealer_distribution": {k: round(v, 6) for k, v in self.dealer_distribution.items()},
            "explanation": self.explanation.to_dict(),
            "calculation_method": self.calculation_method,
            "simulation_count": self.simulation_count,
            "seed": self.seed,
            "uncertainty": self.uncertainty.to_dict() if self.uncertainty else None,
            "ev_formula": self.ev_formula,
            "ev_basis_note": self.ev_basis_note,
            "remaining_cards_count": self.remaining_cards_count,
            "remaining_rank_counts": self.remaining_rank_counts,
            "assumptions_and_limits": list(self.assumptions_and_limits),
        }


def _parse_rank_token(token: str) -> Rank:
    cleaned = token.strip().upper()
    for rank in Rank:
        if rank.value == cleaned:
            return rank
    raise ValueError(f"Invalid card rank: '{token}'. Expected A, 2-10, J, Q, or K.")


def _rank_to_bucket_index(rank: Rank) -> int:
    """Map Rank to 0..9 index representing values 2..11."""
    if rank is Rank.ACE:
        return 9  # value 11
    if rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING):
        return 8  # value 10
    return int(rank.value) - 2


def _bucket_index_to_value(idx: int) -> int:
    return idx + 2


def _advance_total(total: int, is_soft: bool, card_val: int) -> tuple[int, bool]:
    """Return next (total, is_soft) after drawing a card of point value 2..11."""
    if card_val == 11:
        if total + 11 <= 21:
            return (total + 11, True)
        if is_soft and total + 1 > 21:
            return (total + 1 - 10, False)
        return (total + 1, is_soft)

    raw = total + card_val
    if raw > 21 and is_soft:
        return (raw - 10, False)
    return (raw, is_soft)


def _valid_hole_count(up_val: int, counts: Sequence[int], peek_active: bool) -> int:
    tot = sum(counts)
    if not peek_active:
        return tot
    if up_val == 11:
        return tot - counts[8]  # exclude 10-value hole cards
    if up_val == 10:
        return tot - counts[9]  # exclude Ace hole cards
    return tot


def _is_bj_completing_index(up_val: int, idx: int) -> bool:
    return (up_val == 11 and idx == 8) or (up_val == 10 and idx == 9)


def _exact_dealer_distribution(
    up_val: int,
    c_tuple: tuple[int, ...],
    *,
    stand_on_soft_17: bool,
    peek_active: bool,
    cache: dict[tuple[int, ...], tuple[float, ...]],
) -> tuple[float, float, float, float, float, float, float]:
    """Return exact without-replacement dealer outcome probabilities (17,18,19,20,21,BJ,BUST)."""
    cached = cache.get(c_tuple)
    if cached is not None:
        return cached  # type: ignore[return-value]

    c = list(c_tuple)
    tot = sum(c)
    if tot <= 0:
        raise ValueError("No remaining cards in deck for dealer hole card.")

    hole_denom = _valid_hole_count(up_val, c, peek_active)
    if hole_denom <= 0:
        raise ValueError(
            "No valid non-Blackjack dealer hole card remains under Dealer Peek constraints."
        )

    d0 = d1 = d2 = d3 = d4 = d5 = d6 = 0.0

    def dfs(t: int, soft: bool, rem_tot: int, weight: float) -> None:
        nonlocal d0, d1, d2, d3, d4, d6
        if rem_tot <= 0:
            raise ValueError("Remaining deck exhausted mid-dealer resolution.")
        inv_rem = weight / rem_tot
        for i in range(10):
            cnt = c[i]
            if cnt == 0:
                continue
            p = cnt * inv_rem
            nt, ns = _advance_total(t, soft, i + 2)
            if nt > 21:
                d6 += p
            elif nt == 17:
                if not ns or stand_on_soft_17:
                    d0 += p
                else:
                    c[i] = cnt - 1
                    dfs(nt, ns, rem_tot - 1, p)
                    c[i] = cnt
            elif nt >= 18:
                if nt == 18:
                    d1 += p
                elif nt == 19:
                    d2 += p
                elif nt == 20:
                    d3 += p
                else:
                    d4 += p
            else:
                c[i] = cnt - 1
                dfs(nt, ns, rem_tot - 1, p)
                c[i] = cnt

    for i in range(10):
        cnt = c[i]
        if cnt == 0:
            continue
        if peek_active and _is_bj_completing_index(up_val, i):
            continue
        p_hole = cnt / hole_denom
        nt, ns = _advance_total(up_val, up_val == 11, i + 2)
        if nt == 21:
            d5 += p_hole
        elif nt == 17:
            if not ns or stand_on_soft_17:
                d0 += p_hole
            else:
                c[i] = cnt - 1
                dfs(nt, ns, tot - 1, p_hole)
                c[i] = cnt
        elif nt >= 18:
            if nt == 18:
                d1 += p_hole
            elif nt == 19:
                d2 += p_hole
            elif nt == 20:
                d3 += p_hole
            else:
                d4 += p_hole
        else:
            c[i] = cnt - 1
            dfs(nt, ns, tot - 1, p_hole)
            c[i] = cnt

    res = (d0, d1, d2, d3, d4, d5, d6)
    cache[c_tuple] = res
    return res


def _settle_non_natural_against_dealer_dist(
    player_total: int,
    dealer_dist: tuple[float, float, float, float, float, float, float],
) -> tuple[float, float, float, float]:
    """Return (ev_unit, win_prob, push_prob, loss_prob) for a non-natural player total <= 21."""
    if player_total > 21:
        return (-1.0, 0.0, 0.0, 1.0)
    win_p = dealer_dist[6]  # Dealer BUST
    loss_p = dealer_dist[5]  # Dealer Natural BJ
    push_p = 0.0
    for idx, d_score in enumerate((17, 18, 19, 20, 21)):
        p_d = dealer_dist[idx]
        if player_total > d_score:
            win_p += p_d
        elif player_total < d_score:
            loss_p += p_d
        else:
            push_p += p_d
    return (win_p - loss_p, win_p, push_p, loss_p)


def _bayesian_draw_probs(
    c: Sequence[int],
    up_val: int,
    peek_active: bool,
) -> list[tuple[int, float]]:
    """Return exact without-replacement draw probabilities [(bucket_idx, p_x), ...] conditioned on Peek."""
    tot = sum(c)
    if tot <= 0:
        return []
    if not peek_active:
        return [(i, cnt / tot) for i, cnt in enumerate(c) if cnt > 0]

    valid = _valid_hole_count(up_val, c, True)
    if valid <= 0 or tot <= 1:
        return []

    denom = (tot - 1) * valid
    out: list[tuple[int, float]] = []
    for i, cnt in enumerate(c):
        if cnt == 0:
            continue
        valid_after = valid if _is_bj_completing_index(up_val, i) else (valid - 1)
        if valid_after <= 0:
            continue
        p = (cnt * valid_after) / denom
        if p > 0.0:
            out.append((i, p))
    return out


def _build_remaining_card_pool(c_tuple: tuple[int, ...]) -> list[Card]:
    """Build concrete Card list matching remaining rank counts (suit is irrelevant after pair check)."""
    pool: list[Card] = []
    bucket_ranks = (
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
    for idx, cnt in enumerate(c_tuple):
        rank = bucket_ranks[idx]
        for k in range(cnt):
            suit = Suit(list(Suit)[k % 4])
            pool.append(Card(rank=rank, suit=suit))
    return pool


def _settle_hand_exact_units(
    hand: Hand,
    dealer: Dealer,
    *,
    blackjack_payout_ratio: float,
) -> tuple[float, str]:
    """Settle a single simulated Hand against Dealer using exact BlackjackGame rules."""
    if hand.is_bust:
        return (-hand.bet, "bust")
    d_hand = dealer.hand
    if hand.is_natural_blackjack:
        if d_hand.is_natural_blackjack:
            return (0.0, "push")
        return (hand.bet * blackjack_payout_ratio, "win")
    if d_hand.is_natural_blackjack:
        return (-hand.bet, "loss")
    if d_hand.is_bust or hand.total > d_hand.total:
        return (hand.bet, "win")
    if hand.total < d_hand.total:
        return (-hand.bet, "loss")
    return (0.0, "push")


def _make_partial_sampler(
    pool_buf: list[Card],
    rng: random.Random,
    *,
    up_val: int,
    peek_active: bool,
):
    """Yield (dealer_hole_card, draw_fn) via exact partial Fisher-Yates without-replacement sampling."""
    n = len(pool_buf)
    if peek_active:
        chosen_idx = -1
        for _ in range(16):
            cand = rng.randrange(n)
            card = pool_buf[cand]
            if not ((up_val == 11 and card.is_ten_value) or (up_val == 10 and card.is_ace)):
                chosen_idx = cand
                break
        if chosen_idx < 0:
            valid_indices = [
                idx
                for idx, card in enumerate(pool_buf)
                if not (
                    (up_val == 11 and card.is_ten_value)
                    or (up_val == 10 and card.is_ace)
                )
            ]
            if not valid_indices:
                raise ValueError(
                    "No valid non-Blackjack hole card available for Monte Carlo sampling."
                )
            chosen_idx = valid_indices[rng.randrange(len(valid_indices))]
        pool_buf[0], pool_buf[chosen_idx] = pool_buf[chosen_idx], pool_buf[0]
    else:
        chosen_idx = rng.randrange(n)
        pool_buf[0], pool_buf[chosen_idx] = pool_buf[chosen_idx], pool_buf[0]

    d_hole = pool_buf[0]
    cursor = 1

    def draw_card() -> Card:
        nonlocal cursor
        if cursor >= n:
            raise ValueError("Remaining deck exhausted during Monte Carlo simulation.")
        swap_idx = rng.randrange(cursor, n)
        pool_buf[cursor], pool_buf[swap_idx] = pool_buf[swap_idx], pool_buf[cursor]
        card = pool_buf[cursor]
        cursor += 1
        return card

    return d_hole, draw_card


def _monte_carlo_hit(
    player_cards: Sequence[Card],
    dealer_upcard: Card,
    up_val: int,
    c_tuple: tuple[int, ...],
    *,
    rules: DecisionRules,
    peek_active: bool,
    num_simulations: int,
    seed: int,
) -> ActionEvaluationV11:
    """Evaluate HIT via seeded without-replacement Monte Carlo over the exact remaining pool."""
    rng = random.Random(seed + 101)
    pool_buf = _build_remaining_card_pool(c_tuple)

    mean_net = 0.0
    m2_net = 0.0
    wins = pushes = losses = busts = 0

    for t in range(1, num_simulations + 1):
        d_hole, draw_card = _make_partial_sampler(
            pool_buf, rng, up_val=up_val, peek_active=peek_active
        )

        sim_hand = Hand(list(player_cards), bet=1.0)
        sim_hand.add_card(draw_card())
        while not sim_hand.is_finished:
            dec = recommend_action(
                sim_hand,
                dealer_upcard,
                stand_on_soft_17=rules.stand_on_soft_17,
                allow_double_after_split=rules.allow_double_after_split,
                allow_resplit=rules.allow_resplit,
                split_by_value=rules.split_by_value,
            )
            if dec.recommended_action is PlayerAction.STAND:
                sim_hand.mark_stood()
            else:
                sim_hand.add_card(draw_card())

        dealer = Dealer(stand_on_soft_17=rules.stand_on_soft_17)
        dealer.receive_card(dealer_upcard)
        dealer.receive_card(d_hole)
        if not sim_hand.is_bust:
            while dealer.should_hit():
                dealer.receive_card(draw_card())

        net, outcome = _settle_hand_exact_units(
            sim_hand, dealer, blackjack_payout_ratio=rules.blackjack_payout_ratio
        )
        if outcome == "win":
            wins += 1
        elif outcome == "push":
            pushes += 1
        elif outcome == "bust":
            busts += 1
            losses += 1
        else:
            losses += 1

        delta = net - mean_net
        mean_net += delta / t
        delta2 = net - mean_net
        m2_net += delta * delta2

    var = m2_net / max(1, num_simulations - 1)
    se = math.sqrt(var / num_simulations)
    ev_pct = mean_net * 100.0
    se_pct = se * 100.0
    return ActionEvaluationV11(
        action=PlayerAction.HIT.value,
        ev_per_unit=mean_net,
        ev_percent=ev_pct,
        expected_wager_units=1.0,
        win_prob=wins / num_simulations,
        push_prob=pushes / num_simulations,
        loss_prob=losses / num_simulations,
        bust_prob=busts / num_simulations,
        method="monte_carlo",
        simulation_count=num_simulations,
        std_error_per_unit=se,
        std_error_percent=se_pct,
        ci_95_low_percent=ev_pct - 1.96 * se_pct,
        ci_95_high_percent=ev_pct + 1.96 * se_pct,
    )


def _monte_carlo_split(
    player_cards: Sequence[Card],
    dealer_upcard: Card,
    up_val: int,
    c_tuple: tuple[int, ...],
    *,
    rules: DecisionRules,
    peek_active: bool,
    num_simulations: int,
    seed: int,
) -> ActionEvaluationV11:
    """Evaluate non-Ace SPLIT via seeded without-replacement Monte Carlo over remaining pool."""
    rng = random.Random(seed + 202)
    pool_buf = _build_remaining_card_pool(c_tuple)
    c1, c2 = player_cards[0], player_cards[1]
    splitting_aces = c1.is_ace and c2.is_ace

    mean_net = 0.0
    m2_net = 0.0
    total_wagered = 0.0
    total_sub_hands = 0
    wins = pushes = losses = busts = 0

    for t in range(1, num_simulations + 1):
        d_hole, draw_card = _make_partial_sampler(
            pool_buf, rng, up_val=up_val, peek_active=peek_active
        )

        h1 = Hand(
            [c1, draw_card()],
            bet=1.0,
            is_split_hand=True,
            is_split_aces=splitting_aces,
        )
        h2 = Hand(
            [c2, draw_card()],
            bet=1.0,
            is_split_hand=True,
            is_split_aces=splitting_aces,
        )
        sub_hands = [h1, h2]
        for sh in sub_hands:
            while not sh.is_finished:
                dec = recommend_action(
                    sh,
                    dealer_upcard,
                    stand_on_soft_17=rules.stand_on_soft_17,
                    allow_double_after_split=rules.allow_double_after_split,
                    allow_resplit=rules.allow_resplit,
                    split_by_value=rules.split_by_value,
                )
                if dec.recommended_action is PlayerAction.STAND:
                    sh.mark_stood()
                elif (
                    dec.recommended_action is PlayerAction.DOUBLE_DOWN
                    and sh.can_double_down(allow_after_split=rules.allow_double_after_split)
                ):
                    sh.mark_doubled(allow_after_split=rules.allow_double_after_split)
                    sh.add_card(draw_card())
                else:
                    sh.add_card(draw_card())

        dealer = Dealer(stand_on_soft_17=rules.stand_on_soft_17)
        dealer.receive_card(dealer_upcard)
        dealer.receive_card(d_hole)
        if any(not sh.is_bust for sh in sub_hands):
            while dealer.should_hit():
                dealer.receive_card(draw_card())

        round_net = 0.0
        for sh in sub_hands:
            total_sub_hands += 1
            total_wagered += sh.bet
            net, outcome = _settle_hand_exact_units(
                sh, dealer, blackjack_payout_ratio=rules.blackjack_payout_ratio
            )
            round_net += net
            if outcome == "win":
                wins += 1
            elif outcome == "push":
                pushes += 1
            elif outcome == "bust":
                busts += 1
                losses += 1
            else:
                losses += 1

        delta = round_net - mean_net
        mean_net += delta / t
        delta2 = round_net - mean_net
        m2_net += delta * delta2

    var = m2_net / max(1, num_simulations - 1)
    se = math.sqrt(var / num_simulations)
    ev_pct = mean_net * 100.0
    se_pct = se * 100.0
    return ActionEvaluationV11(
        action=PlayerAction.SPLIT.value,
        ev_per_unit=mean_net,
        ev_percent=ev_pct,
        expected_wager_units=total_wagered / num_simulations,
        win_prob=wins / total_sub_hands,
        push_prob=pushes / total_sub_hands,
        loss_prob=losses / total_sub_hands,
        bust_prob=busts / total_sub_hands,
        method="monte_carlo",
        simulation_count=num_simulations,
        std_error_per_unit=se,
        std_error_percent=se_pct,
        ci_95_low_percent=ev_pct - 1.96 * se_pct,
        ci_95_high_percent=ev_pct + 1.96 * se_pct,
    )


def analyze_decision_v1_1(
    *,
    player_cards: Sequence[str],
    dealer_upcard: str,
    num_decks: int = 1,
    known_removed_cards: Sequence[str] = (),
    rules: DecisionRules | None = None,
    calculation_mode: CalculationMode = "auto",
    num_simulations: int = 10000,
    seed: int = 2026,
) -> DecisionAnalysisResult:
    """Analyze a Blackjack spot using Blackjack 1.1 exact combinatorial & MC models.

    Never reads or assumes a dealer hole card. Respects without-replacement sampling,
    multi-Ace evaluation, known removed cards, and Peek vs No-Peek settlement rules.
    """
    cfg = rules if rules is not None else DecisionRules()

    if len(player_cards) < 2:
        raise ValueError("At least 2 player cards are required.")
    if num_decks not in SUPPORTED_DECK_COUNTS:
        raise ValueError(f"num_decks must be one of {SUPPORTED_DECK_COUNTS}, got {num_decks}.")
    if not math.isfinite(cfg.blackjack_payout_ratio) or not (1.0 <= cfg.blackjack_payout_ratio <= 2.0):
        raise ValueError("blackjack_payout_ratio must be between 1.0 and 2.0.")
    if not (500 <= num_simulations <= 50000):
        raise ValueError("num_simulations must be between 500 and 50000.")

    p_ranks = tuple(_parse_rank_token(tok) for tok in player_cards)
    d_rank = _parse_rank_token(dealer_upcard)
    rem_ranks = tuple(_parse_rank_token(tok) for tok in known_removed_cards)

    # Validate exact physical deck rank capacity (max 4 * num_decks per exact Rank)
    all_seen_ranks = list(p_ranks) + [d_rank] + list(rem_ranks)
    seen_rank_counts = Counter(all_seen_ranks)
    max_per_rank = 4 * num_decks
    for r, cnt in seen_rank_counts.items():
        if cnt > max_per_rank:
            raise ValueError(
                f"Card rank '{r.value}' appears {cnt} times across player, dealer upcard, "
                f"and removed cards, exceeding {max_per_rank} in {num_decks} deck(s)."
            )

    # Build remaining bucket counts (values 2..11 -> index 0..9)
    c_init: list[int] = [
        16 * num_decks if idx == 8 else 4 * num_decks for idx in range(10)
    ]
    for r in all_seen_ranks:
        c_init[_rank_to_bucket_index(r)] -= 1

    c_tuple = tuple(c_init)
    remaining_total = sum(c_tuple)
    if remaining_total < 2:
        raise ValueError(
            "Too many cards removed from shoe; at least 2 remaining cards are needed for resolution."
        )

    p_card_objs = [Card(rank=r, suit=Suit.SPADES) for r in p_ranks]
    # Preserve exact suit diversity when checking split/display; Hand rank equality uses rank/value
    if len(p_card_objs) == 2 and p_card_objs[0].rank == p_card_objs[1].rank:
        p_card_objs[1] = Card(rank=p_ranks[1], suit=Suit.HEARTS)
    hand = Hand(p_card_objs, bet=1.0)
    upcard_obj = Card(rank=d_rank, suit=Suit.CLUBS)
    up_val = 11 if upcard_obj.is_ace else (10 if upcard_obj.is_ten_value else int(upcard_obj.rank.value))

    player_total, player_is_soft = hand.evaluate()
    is_nat_bj = hand.is_natural_blackjack
    is_bust = hand.is_bust
    is_pair = len(p_card_objs) == 2 and hand.can_split(
        allow_resplit=False, by_value=cfg.split_by_value
    )

    if is_bust:
        hand_type: Literal["hard", "soft", "pair", "natural_blackjack", "bust"] = "bust"
    elif is_nat_bj:
        hand_type = "natural_blackjack"
    elif is_pair:
        hand_type = "pair"
    elif player_is_soft:
        hand_type = "soft"
    else:
        hand_type = "hard"

    # Determine legal actions strictly under Blackjack rules
    if is_bust:
        legal_actions: tuple[PlayerAction, ...] = ()
    elif hand.is_21:
        legal_actions = (PlayerAction.STAND,)
    else:
        acts: list[PlayerAction] = [PlayerAction.HIT, PlayerAction.STAND]
        if hand.can_double_down(allow_after_split=cfg.allow_double_after_split):
            acts.append(PlayerAction.DOUBLE_DOWN)
        if is_pair:
            acts.append(PlayerAction.SPLIT)
        legal_actions = tuple(acts)

    peek_active = cfg.dealer_peek_for_blackjack and (up_val in (10, 11)) and (not is_nat_bj)
    if peek_active and _valid_hole_count(up_val, c_tuple, True) <= 0:
        raise ValueError(
            "No valid non-Blackjack dealer hole card remains in shoe under Dealer Peek."
        )

    dealer_cache: dict[tuple[int, ...], tuple[float, ...]] = {}
    base_dealer_dist = _exact_dealer_distribution(
        up_val,
        c_tuple,
        stand_on_soft_17=cfg.stand_on_soft_17,
        peek_active=peek_active,
        cache=dealer_cache,
    )
    dealer_dist_map = {
        "17": base_dealer_dist[0],
        "18": base_dealer_dist[1],
        "19": base_dealer_dist[2],
        "20": base_dealer_dist[3],
        "21": base_dealer_dist[4],
        "BJ": base_dealer_dist[5],
        "Bust": base_dealer_dist[6],
    }

    evaluations: list[ActionEvaluationV11] = []
    assumptions: list[str] = [
        f"Rules: {'S17 (Dealer stands Soft 17)' if cfg.stand_on_soft_17 else 'H17 (Dealer hits Soft 17)'}, "
        f"Natural BJ {cfg.blackjack_payout_ratio:g}:1, No Resplit, Split Aces 1 card only, "
        f"{'DAS enabled' if cfg.allow_double_after_split else 'No DAS'}, No Surrender.",
        "Hole-card privacy: dealer hole card is never read or guessed; all calculations integrate over remaining unseen cards.",
        "Fair EV basis: EV(A) = E[Total Payout - Total Wagered | A] expressed per 1.0 unit of initial wager.",
    ]
    if peek_active:
        assumptions.append(
            f"Dealer Peek active against upcard {d_rank.value}: remaining card draws and dealer distribution "
            "are conditioned via Bayes' rule on the dealer not holding Natural Blackjack."
        )
    elif up_val in (10, 11) and not cfg.dealer_peek_for_blackjack:
        assumptions.append(
            f"No-Peek mode against upcard {d_rank.value}: dealer Natural Blackjack remains possible ({base_dealer_dist[5]*100:.2f}%) "
            "and defeats non-bust Doubled or Split hands for their full wagered units."
        )

    # Evaluate each legal action
    for act in legal_actions:
        if act is PlayerAction.STAND:
            if is_nat_bj:
                uncond_bj = (
                    c_tuple[8] / remaining_total
                    if up_val == 11
                    else (c_tuple[9] / remaining_total if up_val == 10 else 0.0)
                )
                w_p = 1.0 - uncond_bj
                pu_p = uncond_bj
                ev_u = w_p * cfg.blackjack_payout_ratio
                evaluations.append(
                    ActionEvaluationV11(
                        action=PlayerAction.STAND.value,
                        ev_per_unit=ev_u,
                        ev_percent=ev_u * 100.0,
                        expected_wager_units=1.0,
                        win_prob=w_p,
                        push_prob=pu_p,
                        loss_prob=0.0,
                        bust_prob=0.0,
                        method="exact",
                    )
                )
            else:
                ev_u, w_p, pu_p, l_p = _settle_non_natural_against_dealer_dist(
                    player_total, base_dealer_dist
                )
                evaluations.append(
                    ActionEvaluationV11(
                        action=PlayerAction.STAND.value,
                        ev_per_unit=ev_u,
                        ev_percent=ev_u * 100.0,
                        expected_wager_units=1.0,
                        win_prob=w_p,
                        push_prob=pu_p,
                        loss_prob=l_p,
                        bust_prob=0.0,
                        method="exact",
                    )
                )

        elif act is PlayerAction.DOUBLE_DOWN:
            draws = _bayesian_draw_probs(c_tuple, up_val, peek_active)
            c_work = list(c_tuple)
            dbl_w = dbl_pu = dbl_l = dbl_bust = dbl_ev = 0.0
            for idx, p_x in draws:
                nt, _ = _advance_total(player_total, player_is_soft, idx + 2)
                if nt > 21:
                    dbl_bust += p_x
                    dbl_l += p_x
                    dbl_ev += p_x * (-2.0)
                else:
                    c_work[idx] -= 1
                    ddist = _exact_dealer_distribution(
                        up_val,
                        tuple(c_work),
                        stand_on_soft_17=cfg.stand_on_soft_17,
                        peek_active=peek_active,
                        cache=dealer_cache,
                    )
                    c_work[idx] += 1
                    sub_ev, sub_w, sub_pu, sub_l = _settle_non_natural_against_dealer_dist(nt, ddist)
                    dbl_w += p_x * sub_w
                    dbl_pu += p_x * sub_pu
                    dbl_l += p_x * sub_l
                    dbl_ev += p_x * 2.0 * sub_ev
            evaluations.append(
                ActionEvaluationV11(
                    action=PlayerAction.DOUBLE_DOWN.value,
                    ev_per_unit=dbl_ev,
                    ev_percent=dbl_ev * 100.0,
                    expected_wager_units=2.0,
                    win_prob=dbl_w,
                    push_prob=dbl_pu,
                    loss_prob=dbl_l,
                    bust_prob=dbl_bust,
                    method="exact",
                )
            )

        elif act is PlayerAction.HIT:
            state_budget = 140 if up_val <= 6 else 360
            use_mc = calculation_mode == "monte_carlo"

            if not use_mc:
                # Deterministic state-count walk from initial Hit draw to verify tractability
                c_walk = list(c_tuple)
                seen_walk: set[tuple[int, bool, tuple[int, ...]]] = set()
                budget_exceeded = False

                def walk_states(t: int, s: bool) -> None:
                    nonlocal budget_exceeded
                    if budget_exceeded:
                        return
                    key = (t, s, tuple(c_walk))
                    if key in seen_walk:
                        return
                    seen_walk.add(key)
                    if len(seen_walk) > state_budget:
                        budget_exceeded = True
                        return
                    if t >= 21:
                        return
                    for idx in range(10):
                        cnt = c_walk[idx]
                        if cnt == 0:
                            continue
                        nt, ns = _advance_total(t, s, idx + 2)
                        if nt <= 21:
                            c_walk[idx] = cnt - 1
                            walk_states(nt, ns)
                            c_walk[idx] = cnt
                            if budget_exceeded:
                                return

                for idx, _ in _bayesian_draw_probs(c_tuple, up_val, peek_active):
                    nt, ns = _advance_total(player_total, player_is_soft, idx + 2)
                    if nt <= 21:
                        c_walk[idx] -= 1
                        walk_states(nt, ns)
                        c_walk[idx] += 1
                        if budget_exceeded:
                            break

                if not budget_exceeded:
                    # Exact DP over remaining compositions
                    dp_memo: dict[
                        tuple[int, bool, tuple[int, ...]], tuple[float, float, float, float, float]
                    ] = {}
                    c_dp = list(c_tuple)

                    def dp_eval(t: int, s: bool) -> tuple[float, float, float, float, float]:
                        cur_tuple = tuple(c_dp)
                        key = (t, s, cur_tuple)
                        cached_val = dp_memo.get(key)
                        if cached_val is not None:
                            return cached_val

                        ddist = _exact_dealer_distribution(
                            up_val,
                            cur_tuple,
                            stand_on_soft_17=cfg.stand_on_soft_17,
                            peek_active=peek_active,
                            cache=dealer_cache,
                        )
                        s_ev, s_w, s_pu, s_l = _settle_non_natural_against_dealer_dist(t, ddist)
                        stand_res = (s_ev, s_w, s_pu, s_l, 0.0)
                        if t >= 21:
                            dp_memo[key] = stand_res
                            return stand_res

                        draws_sub = _bayesian_draw_probs(c_dp, up_val, peek_active)
                        if not draws_sub:
                            dp_memo[key] = stand_res
                            return stand_res

                        h_ev = h_w = h_pu = h_l = h_bu = 0.0
                        for idx, p_x in draws_sub:
                            nt, ns = _advance_total(t, s, idx + 2)
                            if nt > 21:
                                h_ev += p_x * (-1.0)
                                h_l += p_x
                                h_bu += p_x
                            else:
                                c_dp[idx] -= 1
                                se, sw, spu, sl, sbu = dp_eval(nt, ns)
                                c_dp[idx] += 1
                                h_ev += p_x * se
                                h_w += p_x * sw
                                h_pu += p_x * spu
                                h_l += p_x * sl
                                h_bu += p_x * sbu

                        best = (h_ev, h_w, h_pu, h_l, h_bu) if h_ev > s_ev else stand_res
                        dp_memo[key] = best
                        return best

                    tot_ev = tot_w = tot_pu = tot_l = tot_bu = 0.0
                    for idx, p_x in _bayesian_draw_probs(c_tuple, up_val, peek_active):
                        nt, ns = _advance_total(player_total, player_is_soft, idx + 2)
                        if nt > 21:
                            tot_ev += p_x * (-1.0)
                            tot_l += p_x
                            tot_bu += p_x
                        else:
                            c_dp[idx] -= 1
                            se, sw, spu, sl, sbu = dp_eval(nt, ns)
                            c_dp[idx] += 1
                            tot_ev += p_x * se
                            tot_w += p_x * sw
                            tot_pu += p_x * spu
                            tot_l += p_x * sl
                            tot_bu += p_x * sbu

                    evaluations.append(
                        ActionEvaluationV11(
                            action=PlayerAction.HIT.value,
                            ev_per_unit=tot_ev,
                            ev_percent=tot_ev * 100.0,
                            expected_wager_units=1.0,
                            win_prob=tot_w,
                            push_prob=tot_pu,
                            loss_prob=tot_l,
                            bust_prob=tot_bu,
                            method="exact",
                        )
                    )
                else:
                    use_mc = True
                    assumptions.append(
                        f"HIT state space exceeded exact tractability threshold ({state_budget} compositions); "
                        f"evaluated HIT via seeded without-replacement Monte Carlo ({num_simulations} trials, seed={seed})."
                    )

            if use_mc:
                evaluations.append(
                    _monte_carlo_hit(
                        p_card_objs,
                        upcard_obj,
                        up_val,
                        c_tuple,
                        rules=cfg,
                        peek_active=peek_active,
                        num_simulations=num_simulations,
                        seed=seed,
                    )
                )

        elif act is PlayerAction.SPLIT:
            c1, c2 = p_card_objs[0], p_card_objs[1]
            if c1.is_ace and c2.is_ace and calculation_mode != "monte_carlo":
                # Split Aces: strictly 1 card per Ace, A+10 is 21 (not Natural BJ), <= 55 unordered pairs!
                c_sp = list(c_tuple)
                sp_ev = sp_w = sp_pu = sp_l = 0.0
                draws_1 = _bayesian_draw_probs(c_sp, up_val, peek_active)
                p1_map = dict(draws_1)

                for i in range(10):
                    p_i = p1_map.get(i, 0.0)
                    if p_i <= 0.0:
                        continue
                    c_sp[i] -= 1
                    draws_2 = _bayesian_draw_probs(c_sp, up_val, peek_active)
                    p2_map = dict(draws_2)
                    t1, _ = _advance_total(11, True, i + 2)

                    for j in range(i, 10):
                        p_j_given_i = p2_map.get(j, 0.0)
                        if p_j_given_i <= 0.0:
                            continue
                        pair_prob = p_i * p_j_given_i
                        if j > i:
                            # Account symmetrically for (j, i) as well
                            p_j = p1_map.get(j, 0.0)
                            c_sp[i] += 1
                            c_sp[j] -= 1
                            p_i_given_j = dict(_bayesian_draw_probs(c_sp, up_val, peek_active)).get(i, 0.0)
                            c_sp[j] += 1
                            c_sp[i] -= 1
                            pair_prob += p_j * p_i_given_j

                        c_sp[j] -= 1
                        ddist = _exact_dealer_distribution(
                            up_val,
                            tuple(c_sp),
                            stand_on_soft_17=cfg.stand_on_soft_17,
                            peek_active=peek_active,
                            cache=dealer_cache,
                        )
                        c_sp[j] += 1

                        t2, _ = _advance_total(11, True, j + 2)
                        ev1, w1, pu1, l1 = _settle_non_natural_against_dealer_dist(t1, ddist)
                        ev2, w2, pu2, l2 = _settle_non_natural_against_dealer_dist(t2, ddist)
                        sp_ev += pair_prob * (ev1 + ev2)
                        sp_w += pair_prob * 0.5 * (w1 + w2)
                        sp_pu += pair_prob * 0.5 * (pu1 + pu2)
                        sp_l += pair_prob * 0.5 * (l1 + l2)

                    c_sp[i] += 1

                evaluations.append(
                    ActionEvaluationV11(
                        action=PlayerAction.SPLIT.value,
                        ev_per_unit=sp_ev,
                        ev_percent=sp_ev * 100.0,
                        expected_wager_units=2.0,
                        win_prob=sp_w,
                        push_prob=sp_pu,
                        loss_prob=sp_l,
                        bust_prob=0.0,
                        method="exact",
                    )
                )
            else:
                assumptions.append(
                    f"SPLIT (non-Ace or forced MC) involves correlated two-hand multi-hit/DAS paths; "
                    f"evaluated via seeded without-replacement Monte Carlo ({num_simulations} trials, seed={seed}) "
                    "using Basic Strategy continuation on split sub-hands."
                )
                evaluations.append(
                    _monte_carlo_split(
                        p_card_objs,
                        upcard_obj,
                        up_val,
                        c_tuple,
                        rules=cfg,
                        peek_active=peek_active,
                        num_simulations=num_simulations,
                        seed=seed,
                    )
                )

    # Sort evaluations descending by EV
    evaluations.sort(key=lambda item: item.ev_per_unit, reverse=True)
    best_eval = evaluations[0] if evaluations else None
    recommended_action = best_eval.action if best_eval is not None else None

    # Method classification and uncertainty summary
    mc_evals = [ev for ev in evaluations if ev.method == "monte_carlo"]
    if not evaluations or not mc_evals:
        overall_method: Literal[
            "exact_combinatorial", "hybrid_exact_and_monte_carlo", "monte_carlo"
        ] = "exact_combinatorial"
        sim_count_out: int | None = None
        seed_out: int | None = None
        uncertainty_out: UncertaintySummary | None = None
    else:
        overall_method = (
            "monte_carlo"
            if len(mc_evals) == len(evaluations)
            else "hybrid_exact_and_monte_carlo"
        )
        sim_count_out = num_simulations
        seed_out = seed
        max_se_unit = max(ev.std_error_per_unit for ev in mc_evals)
        max_se_pct = max(ev.std_error_percent for ev in mc_evals)
        uncertainty_out = UncertaintySummary(
            seed=seed,
            simulation_count=num_simulations,
            max_std_error_per_unit=max_se_unit,
            max_std_error_percent=max_se_pct,
            recommended_action_std_error_percent=(
                best_eval.std_error_percent if best_eval else 0.0
            ),
            recommended_action_ci_95_low_percent=(
                best_eval.ci_95_low_percent if best_eval else None
            ),
            recommended_action_ci_95_high_percent=(
                best_eval.ci_95_high_percent if best_eval else None
            ),
        )

    # Data-grounded explanation
    if is_bust:
        why_rec = f"Hand total {player_total} already exceeds 21 (Bust); no legal action exists and net expectation is -100.00% (-1.0000 unit)."
        alts_worse = []
    elif best_eval is not None:
        runner_up = evaluations[1] if len(evaluations) > 1 else None
        if runner_up is not None:
            gap_pct = (best_eval.ev_per_unit - runner_up.ev_per_unit) * 100.0
            why_rec = (
                f"{best_eval.action.replace('_', ' ').title()} achieves the highest EV at "
                f"{best_eval.ev_percent:+.2f}% ({best_eval.ev_per_unit:+.4f} units per 1.0 base wager), "
                f"outperforming the next-best option ({runner_up.action.replace('_', ' ').title()}, "
                f"{runner_up.ev_percent:+.2f}%) by +{gap_pct:.2f}%."
            )
        else:
            why_rec = (
                f"{best_eval.action.replace('_', ' ').title()} is the only legal action on {player_total}, "
                f"yielding {best_eval.ev_percent:+.2f}% ({best_eval.ev_per_unit:+.4f} units) against dealer {d_rank.value}."
            )

        alts_worse = []
        for alt in evaluations[1:]:
            diff_pct = (best_eval.ev_per_unit - alt.ev_per_unit) * 100.0
            detail = (
                f"{alt.action.replace('_', ' ').title()} yields {alt.ev_percent:+.2f}% "
                f"({diff_pct:.2f}% lower EV; Win {alt.win_prob*100:.1f}%, Push {alt.push_prob*100:.1f}%, "
                f"Loss {alt.loss_prob*100:.1f}%"
            )
            if alt.bust_prob > 0.0:
                detail += f", Bust {alt.bust_prob*100:.1f}%"
            detail += ")."
            alts_worse.append(detail)
    else:
        why_rec = "No legal actions available."
        alts_worse = []

    dealer_impact = (
        f"Dealer shows {d_rank.value} ({remaining_total} unseen cards remaining). "
        f"Dealer Bust probability is {base_dealer_dist[6]*100:.1f}%, "
        f"Pat 17–21 is {(sum(base_dealer_dist[:5]))*100:.1f}%"
        + (
            f", and unpeeked Natural BJ is {base_dealer_dist[5]*100:.1f}%."
            if base_dealer_dist[5] > 0.0
            else " (Dealer Peek active: Natural BJ ruled out prior to player decision)."
            if peek_active
            else "."
        )
    )

    if is_bust:
        hand_chars = f"Busted hand ({' + '.join(r.value for r in p_ranks)} = {player_total})."
    elif is_nat_bj:
        hand_chars = (
            f"Natural Blackjack ({' + '.join(r.value for r in p_ranks)} = 21, unsplit 2 cards), "
            f"eligible for {cfg.blackjack_payout_ratio:g}:1 payout unless dealer also holds Natural BJ."
        )
    else:
        soft_text = "Soft (one Ace dynamically valued at 11)" if player_is_soft else "Hard (no Ace valued at 11)"
        pair_text = ", eligible to Split" if is_pair else ""
        dbl_text = (
            ", Double Down eligible"
            if PlayerAction.DOUBLE_DOWN in legal_actions
            else ", Double Down locked (requires initial 2 cards)"
        )
        hand_chars = (
            f"{soft_text} total {player_total} from {len(p_ranks)} card(s) "
            f"[{' + '.join(r.value for r in p_ranks)}]{pair_text}{dbl_text}."
        )

    rank_bucket_labels = ("2", "3", "4", "5", "6", "7", "8", "9", "10/J/Q/K", "A")
    rem_rank_dict = {rank_bucket_labels[i]: c_tuple[i] for i in range(10)}

    action_ev_dict = {ev.action: ev.ev_per_unit for ev in evaluations}
    probs_dict = {
        ev.action: {
            "win": ev.win_prob,
            "push": ev.push_prob,
            "loss": ev.loss_prob,
            "bust": ev.bust_prob,
        }
        for ev in evaluations
    }

    return DecisionAnalysisResult(
        model_name=MODEL_NAME,
        player_cards=tuple(r.value for r in p_ranks),
        dealer_upcard=d_rank.value,
        num_decks=num_decks,
        known_removed_cards=tuple(r.value for r in rem_ranks),
        rules=cfg,
        hand_type=hand_type,
        player_total=player_total,
        is_soft=player_is_soft,
        is_pair=is_pair,
        is_natural_blackjack=is_nat_bj,
        is_bust=is_bust,
        legal_actions=tuple(act.value for act in legal_actions),
        recommended_action=recommended_action,
        action_ev=action_ev_dict,
        probabilities=probs_dict,
        action_evaluations=tuple(evaluations),
        dealer_distribution=dealer_dist_map,
        explanation=DecisionExplanation(
            why_recommended=why_rec,
            why_alternatives_worse=alts_worse,
            dealer_upcard_impact=dealer_impact,
            player_hand_characteristics=hand_chars,
        ),
        calculation_method=overall_method,
        simulation_count=sim_count_out,
        seed=seed_out,
        uncertainty=uncertainty_out,
        ev_formula="EV(A) = Σ P(O_i | A) · V(O_i)",
        ev_basis_note=(
            "All action EVs are normalized to expected net profit per 1.0 unit of initial bet: "
            "Stand/Hit wager 1.0 unit; Double Down wagers 2.0 units (win +2.0, loss -2.0); "
            "Split wagers 2.0 initial units (sum of net profit across both split hands)."
        ),
        remaining_cards_count=remaining_total,
        remaining_rank_counts=rem_rank_dict,
        assumptions_and_limits=tuple(assumptions),
    )
