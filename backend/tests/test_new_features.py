"""Tests for Hi-Lo counting, trainer decision feedback, bet spread, and Kelly/RoR analytics."""

import random

from fastapi.testclient import TestClient
import pytest

from app.api.store import session_store
from app.engine import BlackjackGame, Card, DealMode, Deck, GameConfig, GamePhase, Rank, Shoe, Suit
from app.main import app
from app.research import run_monte_carlo


@pytest.fixture(autouse=True)
def clear_sessions() -> None:
    session_store.clear()


def c(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def test_card_hilo_values() -> None:
    for r in (Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX):
        assert c(r).hilo_value == 1
    for r in (Rank.SEVEN, Rank.EIGHT, Rank.NINE):
        assert c(r).hilo_value == 0
    for r in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING, Rank.ACE):
        assert c(r).hilo_value == -1


def test_hilo_running_count_respects_face_down_privacy_and_reshuffle() -> None:
    # Two games with identical Alice cards + dealer upcard, but different Bob & dealer hole cards
    # Deal order: p1(alice), p2(bob), dealer_up, p1(alice), p2(bob), dealer_hole
    cards_a = [
        c(Rank.FIVE, Suit.SPADES),   # alice +1
        c(Rank.TWO, Suit.HEARTS),    # bob +1 (hidden from alice)
        c(Rank.SIX, Suit.CLUBS),     # dealer upcard +1
        c(Rank.FOUR, Suit.DIAMONDS), # alice +1
        c(Rank.THREE, Suit.CLUBS),   # bob +1 (hidden from alice)
        c(Rank.NINE, Suit.SPADES),   # dealer hole 0 (hidden)
    ]
    cards_b = [
        c(Rank.FIVE, Suit.SPADES),   # alice +1
        c(Rank.KING, Suit.HEARTS),   # bob -1 (hidden from alice)
        c(Rank.SIX, Suit.CLUBS),     # dealer upcard +1
        c(Rank.FOUR, Suit.DIAMONDS), # alice +1
        c(Rank.ACE, Suit.CLUBS),     # bob -1 (hidden from alice)
        c(Rank.TEN, Suit.SPADES),    # dealer hole -1 (hidden)
    ]

    g_a = BlackjackGame(["alice", "bob"], deck=Deck(cards_a), config=GameConfig(deal_mode=DealMode.FACE_DOWN))
    g_b = BlackjackGame(["alice", "bob"], deck=Deck(cards_b), config=GameConfig(deal_mode=DealMode.FACE_DOWN))
    g_a.start_round(25.0)
    g_b.start_round(25.0)

    # Alice sees only her cards (5, 4 -> +2) and dealer upcard (6 -> +1) => RC = +3
    alice_a = g_a.get_public_state(viewer_id="alice")
    alice_b = g_b.get_public_state(viewer_id="alice")
    assert alice_a.running_count == 3
    assert alice_b.running_count == 3
    assert alice_a.true_count == alice_b.true_count

    # Anonymous observer sees only dealer upcard (6 -> +1)
    assert g_a.get_public_state(viewer_id=None).running_count == 1
    assert g_b.get_public_state(viewer_id=None).running_count == 1

    # Verify shoe reshuffle resets running_count
    shoe = Shoe(num_decks=2, penetration=0.25, rng=random.Random(10))
    g_shoe = BlackjackGame(
        ["solo"],
        deck=shoe,
        config=GameConfig(deal_mode=DealMode.FACE_UP, num_decks=2, penetration=0.25, auto_reshuffle_shoe=True),
    )
    while not shoe.needs_reshuffle:
        g_shoe.start_round(25.0)
        if g_shoe.phase is GamePhase.PLAYER_TURN:
            g_shoe.stand()
    # Cut card threshold crossed; next start_round triggers reshuffle and resets count
    assert shoe.needs_reshuffle
    g_shoe.start_round(25.0)
    st = g_shoe.get_public_state("solo")
    # Only the current round's visible cards should contribute to running_count after reshuffle
    expected_visible_rc = sum(
        Card(cv.rank, cv.suit).hilo_value
        for cv in st.players[0].hands[0].cards
        if not cv.hidden and cv.rank and cv.suit
    ) + sum(
        Card(cv.rank, cv.suit).hilo_value
        for cv in st.dealer.cards
        if not cv.hidden and cv.rank and cv.suit
    )
    assert st.running_count == expected_visible_rc


def test_api_decision_feedback_optimal_and_suboptimal() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/games",
        json={
            "player_ids": ["solo"],
            "deal_mode": "face_up",
            "num_decks": 6,
            "initial_bet": 50.0,
            "seed": 101,
        },
    )
    assert res.status_code == 201
    payload = res.json()
    game_id = payload["game_id"]
    token = payload["seat_tokens"]["solo"]
    headers = {"Authorization": f"Bearer {token}"}

    # Find a round in player_turn
    while payload["state"]["phase"] != "player_turn":
        nxt = client.post(f"/api/games/{game_id}/round", headers=headers, json={"bets": 50.0})
        payload = nxt.json()

    recommended = payload["strategy_hint"]["recommended_action"]
    wrong_action = "stand" if recommended != "stand" else "hit"

    act_res = client.post(
        f"/api/games/{game_id}/actions",
        headers=headers,
        json={"action": wrong_action},
    )
    assert act_res.status_code == 200
    fb = act_res.json()["decision_feedback"]
    assert fb is not None
    assert fb["chosen_action"] == wrong_action
    assert fb["recommended_action"] == recommended
    assert fb["is_optimal"] is False
    assert fb["estimated_ev_loss_percent"] >= 0.0
    assert len(fb["player_cards"]) >= 2


def test_monte_carlo_hilo_spread_bankroll_and_kelly_ror() -> None:
    res = run_monte_carlo(
        num_trials=4000,
        num_decks=2,
        penetration=0.80,
        strategy_mode="hilo_spread",
        bet_unit=100.0,
        hilo_max_spread=12,
        initial_bankroll=20000.0,
        kelly_fraction=0.5,
        seed=2026,
    )
    assert res.avg_bet > res.bet_unit
    assert res.roi_percent > 0.0
    assert 0.0 <= res.risk_of_ruin_percent < 100.0
    assert res.kelly_full_percent > 0.0
    assert res.kelly_recommended_bet > 0.0
    assert res.convergence[-1].bankroll == pytest.approx(res.final_bankroll, abs=0.05)

    # Law of total expectation still holds across upcard breakdown
    weighted_ev = sum(r.ev_percent * r.trials for r in res.by_dealer_upcard) / res.num_trials
    assert res.ev_percent == pytest.approx(weighted_ev, abs=1e-2)

    # Negative-EV strategy should report 100% Risk of Ruin and $0 Kelly bet
    neg_res = run_monte_carlo(
        num_trials=1000,
        num_decks=6,
        strategy_mode="never_bust",
        initial_bankroll=10000.0,
        seed=42,
    )
    assert neg_res.ev_per_unit < 0
    assert neg_res.risk_of_ruin_percent == 100.0
    assert neg_res.kelly_recommended_bet == 0.0
