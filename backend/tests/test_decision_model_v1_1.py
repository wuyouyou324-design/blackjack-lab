"""Comprehensive unit, mathematical verification, edge-case, and API tests for Blackjack 1.1 Decision Model."""

from collections import Counter
from itertools import permutations
import math

from fastapi.testclient import TestClient
import pytest

from app.engine.cards import Card
from app.engine.dealer import Dealer
from app.engine.enums import PlayerAction, Rank, Suit
from app.engine.hand import Hand
from app.main import app
from app.research.decision_model import DecisionRules, analyze_decision_v1_1


def _rank_value_total(ranks: list[Rank]) -> tuple[int, bool]:
    hand = Hand([Card(r, Suit.SPADES) for r in ranks], bet=1.0)
    return hand.evaluate()


def _brute_force_tiny_deck_ev(
    player_ranks: list[Rank],
    dealer_upcard: Rank,
    remaining_cards: list[Rank],
    stand_on_soft_17: bool = True,
    peek: bool = True,
) -> dict[str, float]:
    """Independent exact permutation oracle over all orderings of remaining_cards."""
    all_perms = list(permutations(remaining_cards))
    valid_perms: list[tuple[Rank, ...]] = []
    up_is_ten = dealer_upcard in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING)
    up_is_ace = dealer_upcard == Rank.ACE

    for perm in all_perms:
        hole = perm[0]
        hole_is_ten = hole in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING)
        hole_is_ace = hole == Rank.ACE
        dealer_has_bj = (up_is_ace and hole_is_ten) or (up_is_ten and hole_is_ace)
        if peek and dealer_has_bj:
            continue
        valid_perms.append(perm)

    n_valid = len(valid_perms)
    assert n_valid > 0

    def play_dealer(hole: Rank, rest: tuple[Rank, ...]) -> tuple[int, bool, bool]:
        dealer = Dealer(stand_on_soft_17=stand_on_soft_17)
        dealer.receive_card(Card(dealer_upcard, Suit.SPADES))
        dealer.receive_card(Card(hole, Suit.HEARTS))
        idx = 0
        while dealer.should_hit():
            dealer.receive_card(Card(rest[idx], Suit.CLUBS))
            idx += 1
        d_total, _ = dealer.hand.evaluate()
        return d_total, dealer.hand.is_bust, dealer.hand.is_natural_blackjack

    def settle(p_total: int, p_bust: bool, d_total: int, d_bust: bool, d_bj: bool, wager: float) -> float:
        if p_bust:
            return -wager
        if d_bj:
            return -wager
        if d_bust:
            return wager
        if p_total > d_total:
            return wager
        if p_total < d_total:
            return -wager
        return 0.0

    stand_sum = 0.0
    double_sum = 0.0
    for perm in valid_perms:
        hole = perm[0]
        # Stand
        p_tot, _ = _rank_value_total(player_ranks)
        d_tot, d_bust, d_bj = play_dealer(hole, perm[1:])
        stand_sum += settle(p_tot, False, d_tot, d_bust, d_bj, 1.0)

        # Double Down (1 card drawn before dealer draws)
        drawn = perm[1]
        dp_tot, _ = _rank_value_total([*player_ranks, drawn])
        dp_bust = dp_tot > 21
        if dp_bust:
            double_sum += -2.0
        else:
            dd_tot, dd_bust, dd_bj = play_dealer(hole, perm[2:])
            double_sum += settle(dp_tot, False, dd_tot, dd_bust, dd_bj, 2.0)

    # Optimal Hit recursion over exact permutation prefix
    def hit_best(cur_cards: tuple[Rank, ...], used_perm_prefix: tuple[Rank, ...], rest_pool: tuple[Rank, ...]) -> float:
        cur_tot, _ = _rank_value_total(list(cur_cards))
        if cur_tot > 21:
            return -1.0
        if cur_tot == 21:
            # Stand immediately on 21
            total_pay = 0.0
            sub_perms = list(permutations(rest_pool))
            for sp in sub_perms:
                hole = used_perm_prefix[0]
                d_tot, d_bust, d_bj = play_dealer(hole, sp)
                total_pay += settle(21, False, d_tot, d_bust, d_bj, 1.0)
            return total_pay / len(sub_perms)

        # Average over next draw from rest_pool for Hit, vs Stand right now
        stand_val = 0.0
        sub_perms = list(permutations(rest_pool))
        for sp in sub_perms:
            d_tot, d_bust, d_bj = play_dealer(used_perm_prefix[0], sp)
            stand_val += settle(cur_tot, False, d_tot, d_bust, d_bj, 1.0)
        stand_val /= len(sub_perms)

        hit_val = 0.0
        for idx, nxt in enumerate(rest_pool):
            next_pool = rest_pool[:idx] + rest_pool[idx + 1 :]
            hit_val += hit_best(cur_cards + (nxt,), used_perm_prefix, next_pool)
        hit_val /= len(rest_pool)
        return max(stand_val, hit_val)

    hit_sum = 0.0
    # Condition on initial hole card and first hit card
    hole_groups: dict[Rank, int] = Counter()
    for p in valid_perms:
        hole_groups[p[0]] += 1
    for hole, count in hole_groups.items():
        idx_h = remaining_cards.index(hole)
        pool_after_hole = tuple(remaining_cards[:idx_h] + remaining_cards[idx_h + 1 :])
        ev_given_hole = 0.0
        for i1, c1 in enumerate(pool_after_hole):
            next_pool = pool_after_hole[:i1] + pool_after_hole[i1 + 1 :]
            ev_given_hole += hit_best(tuple(player_ranks) + (c1,), (hole,), next_pool)
        ev_given_hole /= len(pool_after_hole)
        hit_sum += count * ev_given_hole

    return {
        "stand": stand_sum / n_valid,
        "double_down": double_sum / n_valid,
        "hit": hit_sum / n_valid,
    }


def test_hard_hand_classification_and_recommendation() -> None:
    res = analyze_decision_v1_1(
        player_cards=["10", "6"],
        dealer_upcard="10",
        num_decks=1,
        rules=DecisionRules(stand_on_soft_17=True, dealer_peek_for_blackjack=True),
    )
    assert res.model_name == "Blackjack 1.1"
    assert res.hand_type == "hard"
    assert res.player_total == 16
    assert res.is_soft is False
    assert res.is_pair is False
    assert set(res.legal_actions) == {"hit", "stand", "double_down"}
    # Single-deck 10+6 vs 10 (Peek): hitting beats standing
    assert res.recommended_action == "hit"
    assert res.action_ev["hit"] > res.action_ev["stand"]
    assert res.calculation_method == "exact_combinatorial"
    assert res.uncertainty is None


def test_soft_hand_s17_vs_h17_sensitivity() -> None:
    res_s17 = analyze_decision_v1_1(
        player_cards=["A", "7"],
        dealer_upcard="9",
        num_decks=1,
        rules=DecisionRules(stand_on_soft_17=True, dealer_peek_for_blackjack=True),
    )
    assert res_s17.hand_type == "soft"
    assert res_s17.player_total == 18
    assert res_s17.is_soft is True
    assert res_s17.recommended_action == "hit"
    assert set(res_s17.legal_actions) == {"hit", "stand", "double_down"}

    # A+8 vs 6: S17 stands (or doubles closely); H17 affects dealer distribution
    res_a8_s17 = analyze_decision_v1_1(
        player_cards=["A", "8"],
        dealer_upcard="6",
        num_decks=6,
        rules=DecisionRules(stand_on_soft_17=True),
    )
    res_a8_h17 = analyze_decision_v1_1(
        player_cards=["A", "8"],
        dealer_upcard="6",
        num_decks=6,
        rules=DecisionRules(stand_on_soft_17=False),
    )
    assert res_a8_s17.action_ev["stand"] != pytest.approx(res_a8_h17.action_ev["stand"], abs=1e-4)
    # In H17, dealer stands on 17 less often / hits soft 17, altering dealer_distribution["17"]
    assert res_a8_s17.dealer_distribution["17"] != pytest.approx(
        res_a8_h17.dealer_distribution["17"], abs=1e-4
    )


def test_pair_classification_and_split_by_value_flag() -> None:
    res_aa = analyze_decision_v1_1(
        player_cards=["A", "A"],
        dealer_upcard="6",
        num_decks=1,
        rules=DecisionRules(stand_on_soft_17=True),
    )
    assert res_aa.hand_type == "pair"
    assert res_aa.player_total == 12
    assert res_aa.is_soft is True
    assert res_aa.is_pair is True
    assert "split" in res_aa.legal_actions
    assert res_aa.recommended_action == "split"
    # Split Aces receives 1 card per hand and uses exact combinatorial computation
    split_eval = next(ev for ev in res_aa.action_evaluations if ev.action == "split")
    assert split_eval.method == "exact"
    assert split_eval.expected_wager_units == pytest.approx(2.0, abs=1e-6)

    # 10 + J is a value-pair when split_by_value=True, not a pair when split_by_value=False
    res_val = analyze_decision_v1_1(
        player_cards=["10", "J"],
        dealer_upcard="6",
        num_decks=6,
        rules=DecisionRules(split_by_value=True),
    )
    res_rank = analyze_decision_v1_1(
        player_cards=["10", "J"],
        dealer_upcard="6",
        num_decks=6,
        rules=DecisionRules(split_by_value=False),
    )
    assert "split" in res_val.legal_actions
    assert "split" not in res_rank.legal_actions
    assert res_val.recommended_action == "stand"


def test_multi_ace_hand_evaluations() -> None:
    res_soft = analyze_decision_v1_1(player_cards=["A", "A", "6"], dealer_upcard="6", num_decks=1)
    assert res_soft.player_total == 18
    assert res_soft.is_soft is True
    assert res_soft.hand_type == "soft"

    res_soft_21 = analyze_decision_v1_1(player_cards=["A", "A", "9"], dealer_upcard="5", num_decks=1)
    assert res_soft_21.player_total == 21
    assert res_soft_21.is_soft is True
    assert res_soft_21.is_natural_blackjack is False
    # Not natural BJ on 3 cards, and only Stand is legal on 21
    assert res_soft_21.legal_actions == ("stand",)

    res_hard_21 = analyze_decision_v1_1(
        player_cards=["A", "A", "9", "10"], dealer_upcard="5", num_decks=1
    )
    assert res_hard_21.player_total == 21
    assert res_hard_21.is_soft is False
    assert res_hard_21.legal_actions == ("stand",)

    res_hard_16 = analyze_decision_v1_1(player_cards=["A", "6", "9"], dealer_upcard="7", num_decks=1)
    assert res_hard_16.player_total == 16
    assert res_hard_16.is_soft is False
    assert res_hard_16.hand_type == "hard"


def test_illegal_actions_excluded_for_three_cards_and_bust() -> None:
    res_three = analyze_decision_v1_1(player_cards=["5", "6", "5"], dealer_upcard="6", num_decks=1)
    assert set(res_three.legal_actions) == {"hit", "stand"}
    assert "double_down" not in res_three.legal_actions
    assert "split" not in res_three.legal_actions

    res_bust = analyze_decision_v1_1(player_cards=["10", "7", "8"], dealer_upcard="6", num_decks=1)
    assert res_bust.is_bust is True
    assert res_bust.hand_type == "bust"
    assert res_bust.legal_actions == ()
    assert res_bust.recommended_action is None
    assert res_bust.action_evaluations == ()


def test_double_down_wager_scaling_and_recommendation() -> None:
    res = analyze_decision_v1_1(
        player_cards=["6", "5"],
        dealer_upcard="6",
        num_decks=1,
        rules=DecisionRules(stand_on_soft_17=True),
    )
    assert res.recommended_action == "double_down"
    dbl = next(ev for ev in res.action_evaluations if ev.action == "double_down")
    assert dbl.expected_wager_units == pytest.approx(2.0, abs=1e-6)
    # Unified basis: EV = wager * (win_prob - loss_prob) since no BJ on 3-card double
    expected_ev = 2.0 * (dbl.win_prob - dbl.loss_prob)
    assert dbl.ev_per_unit == pytest.approx(expected_ev, abs=1e-6)
    assert res.action_ev["double_down"] > res.action_ev["hit"]


def test_split_non_ace_reports_monte_carlo_honestly_and_is_reproducible() -> None:
    res1 = analyze_decision_v1_1(
        player_cards=["8", "8"],
        dealer_upcard="6",
        num_decks=1,
        num_simulations=2000,
        seed=42,
    )
    res2 = analyze_decision_v1_1(
        player_cards=["8", "8"],
        dealer_upcard="6",
        num_decks=1,
        num_simulations=2000,
        seed=42,
    )
    assert res1.recommended_action == "split"
    assert res1.calculation_method == "hybrid_exact_and_monte_carlo"
    assert res1.simulation_count == 2000
    assert res1.seed == 42
    assert res1.uncertainty is not None
    assert res1.uncertainty.max_std_error_per_unit > 0.0
    split_ev = next(ev for ev in res1.action_evaluations if ev.action == "split")
    assert split_ev.method == "monte_carlo"
    assert split_ev.simulation_count == 2000
    assert split_ev.ci_95_low_percent is not None
    assert split_ev.ci_95_high_percent is not None
    assert res1.action_ev["split"] == pytest.approx(res2.action_ev["split"], abs=1e-12)


def test_exact_single_deck_without_replacement_matches_brute_force_oracle() -> None:
    # Construct a tiny depleted 1-deck shoe with 6 cards left (all 46 other cards removed)
    # Remaining: A, 5, 9, 10, Q, K -> tests Peek conditioning on A upcard + multi-step Hit + Double + Stand
    full_deck = [
        Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN,
        Rank.EIGHT, Rank.NINE, Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING, Rank.ACE,
    ] * 4
    player_cards = [Rank.FIVE, Rank.SIX]
    dealer_upcard = Rank.ACE
    remaining_target = [Rank.ACE, Rank.FIVE, Rank.NINE, Rank.TEN, Rank.QUEEN, Rank.KING]

    pool_counter = Counter(full_deck)
    for r in player_cards:
        pool_counter[r] -= 1
    pool_counter[dealer_upcard] -= 1
    for r in remaining_target:
        pool_counter[r] -= 1
    known_removed: list[str] = []
    for r, cnt in pool_counter.items():
        assert cnt >= 0
        known_removed.extend([r.value] * cnt)

    oracle = _brute_force_tiny_deck_ev(
        player_ranks=player_cards,
        dealer_upcard=dealer_upcard,
        remaining_cards=remaining_target,
        stand_on_soft_17=True,
        peek=True,
    )
    engine_res = analyze_decision_v1_1(
        player_cards=["5", "6"],
        dealer_upcard="A",
        num_decks=1,
        known_removed_cards=known_removed,
        rules=DecisionRules(stand_on_soft_17=True, dealer_peek_for_blackjack=True),
    )

    assert engine_res.calculation_method == "exact_combinatorial"
    assert engine_res.remaining_cards_count == len(remaining_target)
    assert engine_res.action_ev["stand"] == pytest.approx(oracle["stand"], abs=1e-9)
    assert engine_res.action_ev["double_down"] == pytest.approx(oracle["double_down"], abs=1e-9)
    assert engine_res.action_ev["hit"] == pytest.approx(oracle["hit"], abs=1e-9)


def test_multi_deck_probabilities_differ_from_single_deck() -> None:
    res_1d = analyze_decision_v1_1(player_cards=["10", "6"], dealer_upcard="10", num_decks=1)
    res_6d = analyze_decision_v1_1(player_cards=["10", "6"], dealer_upcard="10", num_decks=6)
    res_8d = analyze_decision_v1_1(player_cards=["10", "6"], dealer_upcard="10", num_decks=8)

    # Removing two 10s (one in hand, one upcard) shifts 1D far more than 6D or 8D
    assert res_1d.action_ev["hit"] != pytest.approx(res_6d.action_ev["hit"], abs=1e-4)
    assert res_6d.action_ev["hit"] != pytest.approx(res_8d.action_ev["hit"], abs=1e-5)
    assert res_1d.remaining_cards_count == 49
    assert res_6d.remaining_cards_count == 309
    assert res_8d.remaining_cards_count == 413


def test_known_removed_cards_shift_probabilities_and_ev() -> None:
    # 16 vs 10: removing four 5s (which save 16 -> 21) hurts Hit EV, whereas removing four Ks helps Hit EV
    res_no_fives = analyze_decision_v1_1(
        player_cards=["10", "6"],
        dealer_upcard="10",
        num_decks=1,
        known_removed_cards=["5", "5", "5", "5"],
    )
    res_no_kings = analyze_decision_v1_1(
        player_cards=["10", "6"],
        dealer_upcard="10",
        num_decks=1,
        known_removed_cards=["K", "K", "K", "K"],
    )
    assert res_no_fives.action_ev["hit"] < res_no_kings.action_ev["hit"]
    assert res_no_fives.probabilities["hit"]["bust"] > res_no_kings.probabilities["hit"]["bust"]


def test_dealer_peek_vs_no_peek_changes_double_and_split_ev() -> None:
    # 11 vs Ace: under Peek, Double Down is optimal (+EV); under No-Peek, losing 2x to dealer BJ makes Double worse than Hit
    res_peek = analyze_decision_v1_1(
        player_cards=["6", "5"],
        dealer_upcard="A",
        num_decks=1,
        rules=DecisionRules(dealer_peek_for_blackjack=True),
    )
    res_no_peek = analyze_decision_v1_1(
        player_cards=["6", "5"],
        dealer_upcard="A",
        num_decks=1,
        rules=DecisionRules(dealer_peek_for_blackjack=False),
    )
    assert res_peek.recommended_action == "double_down"
    assert res_no_peek.recommended_action == "hit"
    assert res_peek.dealer_distribution["BJ"] == pytest.approx(0.0, abs=1e-9)
    assert res_no_peek.dealer_distribution["BJ"] > 0.25


def test_natural_blackjack_payout_and_peek_marginalization() -> None:
    res = analyze_decision_v1_1(
        player_cards=["A", "K"],
        dealer_upcard="10",
        num_decks=1,
        rules=DecisionRules(blackjack_payout_ratio=1.5, dealer_peek_for_blackjack=True),
    )
    assert res.hand_type == "natural_blackjack"
    assert res.is_natural_blackjack is True
    assert res.legal_actions == ("stand",)
    assert res.recommended_action == "stand"
    # Even under Peek rules, player Natural BJ tests dealer BJ for Push (A hole card = 3/49) vs 1.5x win (46/49)
    expected_push = 3.0 / 49.0
    expected_win = 46.0 / 49.0
    assert res.probabilities["stand"]["push"] == pytest.approx(expected_push, abs=1e-6)
    assert res.probabilities["stand"]["win"] == pytest.approx(expected_win, abs=1e-6)
    assert res.action_ev["stand"] == pytest.approx(1.5 * expected_win, abs=1e-6)


def test_api_decision_analyze_endpoint_and_hole_card_isolation() -> None:
    client = TestClient(app)

    # Normal valid request
    resp = client.post(
        "/api/v1/decision/analyze",
        json={
            "player_cards": ["A", "7"],
            "dealer_upcard": "9",
            "num_decks": 1,
            "known_removed_cards": ["5", "K"],
            "rules": {
                "stand_on_soft_17": True,
                "blackjack_payout_ratio": 1.5,
                "allow_double_after_split": True,
                "allow_resplit": False,
                "split_by_value": True,
                "dealer_peek_for_blackjack": True,
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_name"] == "Blackjack 1.1"
    assert data["recommended_action"] == "hit"
    assert data["remaining_cards_count"] == 47
    assert "explanation" in data and "why_recommended" in data["explanation"]
    assert data["action_ev"]["hit"] > data["action_ev"]["stand"]

    # Hole-card isolation: Pydantic extra="forbid" rejects dealer_hole_card cleanly with 422
    resp_leak = client.post(
        "/api/v1/decision/analyze",
        json={
            "player_cards": ["10", "6"],
            "dealer_upcard": "10",
            "dealer_hole_card": "6",
            "num_decks": 1,
        },
    )
    assert resp_leak.status_code == 422

    # Physical card limit violation (5 Aces in 1 deck) -> HTTP 400
    resp_overflow = client.post(
        "/api/v1/decision/analyze",
        json={
            "player_cards": ["A", "A"],
            "dealer_upcard": "A",
            "num_decks": 1,
            "known_removed_cards": ["A", "A"],
        },
    )
    assert resp_overflow.status_code == 400
