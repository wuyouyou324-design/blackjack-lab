"""Comprehensive tests for built-in AI opponents, hole-card privacy, AI vs AI, and benchmark stats."""

import random

from fastapi.testclient import TestClient
import pytest

from app.api.store import session_store
from app.engine import (
    BlackjackGame,
    Card,
    DealMode,
    Deck,
    GameConfig,
    GamePhase,
    Hand,
    PlayerAction,
    Rank,
    Suit,
)
from app.main import app
from app.research.ai_agents import (
    AIObservation,
    AIType,
    BasicStrategyAI,
    EVMaximizerAI,
    RandomAI,
    build_ai_observation_from_public_state,
    compare_ai_strategies,
    compute_action_evs,
    compute_legal_actions,
    run_ai_round_in_game,
)


@pytest.fixture(autouse=True)
def clear_sessions() -> None:
    session_store.clear()


def c(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def test_all_three_ais_only_select_legal_actions_across_states() -> None:
    cfg = GameConfig(stand_on_soft_17=True, allow_double_after_split=True, allow_resplit=False)
    hands = [
        Hand([c(Rank.FIVE), c(Rank.SIX)], bet=50.0),  # 2-card non-pair: Hit, Stand, Double
        Hand([c(Rank.EIGHT), c(Rank.EIGHT, Suit.HEARTS)], bet=50.0),  # Pair: Hit, Stand, Double, Split
        Hand([c(Rank.EIGHT), c(Rank.EIGHT, Suit.HEARTS)], bet=50.0, is_split_hand=True),  # Split hand: no resplit
        Hand([c(Rank.FOUR), c(Rank.FIVE), c(Rank.THREE)], bet=50.0),  # 3-card: Hit, Stand only
    ]
    upcard = c(Rank.SIX, Suit.CLUBS)
    rng = random.Random(7)
    agents = [BasicStrategyAI(), EVMaximizerAI(), RandomAI(rng=rng)]

    for hand in hands:
        legal = compute_legal_actions(hand, cfg)
        obs = AIObservation(
            ai_name="tester",
            hand=hand,
            dealer_upcard=upcard,
            legal_actions=legal,
            visible_cards=hand.cards + (upcard,),
            num_decks=1,
            stand_on_soft_17=True,
            blackjack_payout_ratio=1.5,
            allow_double_after_split=True,
            dealer_peek_for_blackjack=True,
        )
        for agent in agents:
            dec = agent.decide(obs)
            assert dec.chosen_action in legal
            if len(hand) == 3:
                assert dec.chosen_action in (PlayerAction.HIT, PlayerAction.STAND)
            if hand.is_split_hand:
                assert dec.chosen_action is not PlayerAction.SPLIT


def test_basic_strategy_ai_matches_optimal_table() -> None:
    cfg = GameConfig(stand_on_soft_17=True, allow_double_after_split=True)
    ai = BasicStrategyAI()
    cases = [
        ([c(Rank.FIVE), c(Rank.SIX)], c(Rank.SIX), PlayerAction.DOUBLE_DOWN),
        ([c(Rank.EIGHT), c(Rank.EIGHT, Suit.HEARTS)], c(Rank.TEN), PlayerAction.SPLIT),
        ([c(Rank.ACE), c(Rank.SEVEN)], c(Rank.NINE), PlayerAction.HIT),
        ([c(Rank.ACE), c(Rank.SEVEN)], c(Rank.FOUR), PlayerAction.DOUBLE_DOWN),
        ([c(Rank.TEN), c(Rank.SIX)], c(Rank.TEN), PlayerAction.HIT),
        ([c(Rank.TEN), c(Rank.TWO)], c(Rank.FOUR), PlayerAction.STAND),
        ([c(Rank.FOUR), c(Rank.FIVE), c(Rank.TWO)], c(Rank.SIX), PlayerAction.HIT),  # 3-card 11 can't double
    ]
    for cards, up, expected in cases:
        hand = Hand(cards, bet=50.0)
        obs = AIObservation(
            ai_name="BS",
            hand=hand,
            dealer_upcard=up,
            legal_actions=compute_legal_actions(hand, cfg),
            visible_cards=tuple(cards) + (up,),
            num_decks=6,
            stand_on_soft_17=True,
            blackjack_payout_ratio=1.5,
            allow_double_after_split=True,
            dealer_peek_for_blackjack=True,
        )
        dec = ai.decide(obs)
        assert dec.chosen_action is expected


def test_ev_maximizer_compares_evs_and_responds_to_deck_composition() -> None:
    cfg = GameConfig(stand_on_soft_17=True, allow_double_after_split=True)
    ev_ai = EVMaximizerAI()

    # 11 vs dealer 6: Double EV must exceed Hit EV and Stand EV
    hand_11 = Hand([c(Rank.FIVE), c(Rank.SIX)], bet=50.0)
    up_6 = c(Rank.SIX, Suit.CLUBS)
    obs_11 = AIObservation(
        ai_name="EV",
        hand=hand_11,
        dealer_upcard=up_6,
        legal_actions=compute_legal_actions(hand_11, cfg),
        visible_cards=hand_11.cards + (up_6,),
        num_decks=1,
        stand_on_soft_17=True,
        blackjack_payout_ratio=1.5,
        allow_double_after_split=True,
        dealer_peek_for_blackjack=True,
    )
    dec_11 = ev_ai.decide(obs_11)
    assert dec_11.chosen_action is PlayerAction.DOUBLE_DOWN
    assert dec_11.action_evs is not None
    assert dec_11.action_evs["double_down"] > dec_11.action_evs["hit"] > dec_11.action_evs["stand"]
    assert dec_11.is_approximate is True
    assert dec_11.approximation_note is not None

    # 10,10 vs dealer 6: Stand EV must exceed Split EV
    hand_20 = Hand([c(Rank.TEN), c(Rank.KING, Suit.HEARTS)], bet=50.0)
    obs_20 = AIObservation(
        ai_name="EV",
        hand=hand_20,
        dealer_upcard=up_6,
        legal_actions=compute_legal_actions(hand_20, cfg),
        visible_cards=hand_20.cards + (up_6,),
        num_decks=1,
        stand_on_soft_17=True,
        blackjack_payout_ratio=1.5,
        allow_double_after_split=True,
        dealer_peek_for_blackjack=True,
    )
    evs_20 = compute_action_evs(obs_20)
    assert evs_20[PlayerAction.STAND] > evs_20[PlayerAction.SPLIT]
    assert ev_ai.decide(obs_20).chosen_action is PlayerAction.STAND

    # Single-deck composition sensitivity: Hard 16 vs 10 with almost all small cards gone vs 10s gone
    hand_16 = Hand([c(Rank.TEN), c(Rank.SIX)], bet=50.0)
    up_10 = c(Rank.TEN, Suit.CLUBS)
    many_low_seen = [c(Rank.FOUR, s) for s in Suit] + [c(Rank.FIVE, s) for s in Suit] + [c(Rank.THREE, s) for s in Suit]
    many_tens_seen = [c(Rank.KING, s) for s in Suit] + [c(Rank.QUEEN, s) for s in Suit] + [c(Rank.JACK, s) for s in Suit]
    evs_ten_heavy = compute_action_evs(
        AIObservation(
            ai_name="EV",
            hand=hand_16,
            dealer_upcard=up_10,
            legal_actions=(PlayerAction.HIT, PlayerAction.STAND),
            visible_cards=tuple(many_low_seen) + hand_16.cards + (up_10,),
            num_decks=1,
            stand_on_soft_17=True,
            blackjack_payout_ratio=1.5,
            allow_double_after_split=True,
            dealer_peek_for_blackjack=True,
        )
    )
    evs_low_heavy = compute_action_evs(
        AIObservation(
            ai_name="EV",
            hand=hand_16,
            dealer_upcard=up_10,
            legal_actions=(PlayerAction.HIT, PlayerAction.STAND),
            visible_cards=tuple(many_tens_seen) + hand_16.cards + (up_10,),
            num_decks=1,
            stand_on_soft_17=True,
            blackjack_payout_ratio=1.5,
            allow_double_after_split=True,
            dealer_peek_for_blackjack=True,
        )
    )
    # In a ten-depleted deck, hitting 16 has higher EV than in a ten-rich deck
    assert evs_low_heavy[PlayerAction.HIT] > evs_ten_heavy[PlayerAction.HIT]


def test_random_ai_reproducible_with_seed() -> None:
    hand = Hand([c(Rank.EIGHT), c(Rank.EIGHT, Suit.HEARTS)], bet=25.0)
    cfg = GameConfig()
    obs = AIObservation(
        ai_name="Rand",
        hand=hand,
        dealer_upcard=c(Rank.SEVEN),
        legal_actions=compute_legal_actions(hand, cfg),
        visible_cards=hand.cards + (c(Rank.SEVEN),),
        num_decks=1,
        stand_on_soft_17=True,
        blackjack_payout_ratio=1.5,
        allow_double_after_split=True,
        dealer_peek_for_blackjack=True,
    )
    r1 = RandomAI(rng=random.Random(1234))
    r2 = RandomAI(rng=random.Random(1234))
    seq1 = [r1.decide(obs).chosen_action for _ in range(20)]
    seq2 = [r2.decide(obs).chosen_action for _ in range(20)]
    assert seq1 == seq2
    assert len(set(seq1)) > 1


def test_ai_never_peeks_at_dealer_hole_card_or_hidden_seats() -> None:
    # Two games: identical AI cards (10, 6) and dealer upcard (9),
    # completely different dealer hole cards (2 vs K) and different other seat cards (face_down)
    deck_a = Deck(
        cards=[
            c(Rank.TEN, Suit.SPADES),   # ai_1 card 1
            c(Rank.FIVE, Suit.HEARTS),  # seat_2 card 1 (hidden)
            c(Rank.NINE, Suit.CLUBS),   # dealer upcard
            c(Rank.SIX, Suit.DIAMONDS), # ai_1 card 2
            c(Rank.FOUR, Suit.CLUBS),   # seat_2 card 2 (hidden)
            c(Rank.TWO, Suit.SPADES),   # dealer hole (LOW)
        ]
    )
    deck_b = Deck(
        cards=[
            c(Rank.TEN, Suit.SPADES),   # ai_1 card 1
            c(Rank.KING, Suit.HEARTS),  # seat_2 card 1 (hidden)
            c(Rank.NINE, Suit.CLUBS),   # dealer upcard
            c(Rank.SIX, Suit.DIAMONDS), # ai_1 card 2
            c(Rank.ACE, Suit.CLUBS),    # seat_2 card 2 (hidden)
            c(Rank.KING, Suit.SPADES),  # dealer hole (HIGH)
        ]
    )
    cfg = GameConfig(deal_mode=DealMode.FACE_DOWN)
    ga = BlackjackGame(["ai_1", "seat_2"], deck=deck_a, config=cfg)
    gb = BlackjackGame(["ai_1", "seat_2"], deck=deck_b, config=cfg)
    ga.start_round(50.0)
    gb.start_round(50.0)

    obs_a = build_ai_observation_from_public_state(
        ga.get_public_state("ai_1"),
        ai_player_id="ai_1",
        ai_name="EV",
        config=cfg,
    )
    obs_b = build_ai_observation_from_public_state(
        gb.get_public_state("ai_1"),
        ai_player_id="ai_1",
        ai_name="EV",
        config=cfg,
    )
    assert obs_a.visible_cards == obs_b.visible_cards
    assert obs_a.dealer_upcard == obs_b.dealer_upcard

    ev_ai = EVMaximizerAI()
    assert ev_ai.decide(obs_a).action_evs == ev_ai.decide(obs_b).action_evs


def test_ai_vs_ai_api_step_and_batch_simulate() -> None:
    client = TestClient(app)

    # Create AI vs AI session (2 AI seats)
    create_res = client.post(
        "/api/games",
        json={
            "num_decks": 6,
            "auto_reshuffle_shoe": True,
            "initial_bet": 50.0,
            "seed": 77,
            "seat_configs": [
                {"player_id": "ai_bs", "seat_type": "basic_strategy", "name": "Basic AI"},
                {"player_id": "ai_ev", "seat_type": "ev_maximizer", "name": "EV AI"},
            ],
        },
    )
    assert create_res.status_code == 201
    created = create_res.json()
    gid = created["game_id"]
    token = created["seat_tokens"]["ai_bs"]
    headers = {"Authorization": f"Bearer {token}"}
    assert len(created["seat_meta"]) == 2

    # Step through any open AI decisions manually via /ai-step
    cur_state = created["state"]
    steps = 0
    while cur_state["phase"] == "player_turn":
        step_res = client.post(f"/api/games/{gid}/ai-step", headers=headers)
        assert step_res.status_code == 200
        payload = step_res.json()
        cur_state = payload["state"]
        steps += 1
        assert steps < 25

    assert cur_state["phase"] == "settled"
    if steps > 0:
        logs = payload["ai_decision_log"]
        assert len(logs) == steps
        assert all(rec["outcome"] is not None for rec in logs)

    # Now batch simulate 40 rounds via /ai-simulate
    sim_res = client.post(
        f"/api/games/{gid}/ai-simulate",
        headers=headers,
        json={"num_rounds": 40, "bet_amount": 50.0},
    )
    assert sim_res.status_code == 200
    sim_data = sim_res.json()
    assert sim_data["rounds_completed"] == 40
    assert len(sim_data["seat_stats"]) == 2
    for st in sim_data["seat_stats"]:
        assert st["total_rounds"] == 40
        assert st["total_hands"] >= 40
        assert st["wins"] + st["losses"] + st["pushes"] == st["total_hands"]


def test_ai_comparison_endpoint_fair_and_statistically_consistent() -> None:
    client = TestClient(app)
    res_a = client.post(
        "/api/research/compare-ai",
        json={"num_rounds": 300, "num_decks": 1, "seed": 4242},
    )
    res_b = client.post(
        "/api/research/compare-ai",
        json={"num_rounds": 300, "num_decks": 1, "seed": 4242},
    )
    assert res_a.status_code == 200
    assert res_a.json() == res_b.json()

    data = res_a.json()
    assert data["paired_shoes"] is True
    assert len(data["strategies"]) == 3
    by_type = {row["ai_type"]: row for row in data["strategies"]}

    for row in data["strategies"]:
        assert row["total_rounds"] == 300
        assert row["total_hands"] >= 300
        assert row["win_rate"] + row["loss_rate"] + row["push_rate"] == pytest.approx(1.0, abs=1e-3)
        assert row["std_dev_percent"] > 0.0

    # Basic Strategy and EV Maximizer should decisively outperform pure Random AI on EV
    assert by_type["basic_strategy"]["average_ev_percent"] > by_type["random"]["average_ev_percent"]
    assert by_type["ev_maximizer"]["average_ev_percent"] > by_type["random"]["average_ev_percent"]


def test_single_deck_auto_reshuffle_ai_simulate_completes_all_rounds() -> None:
    client = TestClient(app)
    create_res = client.post(
        "/api/games",
        json={
            "num_decks": 1,
            "auto_reshuffle_shoe": True,
            "initial_bet": 50.0,
            "seed": 123,
            "seat_configs": [
                {"player_id": "ai_1", "seat_type": "basic_strategy"},
                {"player_id": "ai_2", "seat_type": "ev_maximizer"},
            ],
        },
    )
    assert create_res.status_code == 201
    gid = create_res.json()["game_id"]
    token = create_res.json()["seat_tokens"]["ai_1"]

    sim_res = client.post(
        f"/api/games/{gid}/ai-simulate",
        headers={"Authorization": f"Bearer {token}"},
        json={"num_rounds": 25, "bet_amount": 50.0},
    )
    assert sim_res.status_code == 200
    data = sim_res.json()
    assert data["rounds_completed"] == 25
    assert data["stopped_reason"] is None

