"""Tests for multi-deck Shoe, Basic Strategy, Monte Carlo simulator, and FastAPI routes."""

import random

from fastapi.testclient import TestClient
import pytest

from app.api.store import session_store
from app.engine import BlackjackGame, Card, GameConfig, GamePhase, Hand, PlayerAction, Rank, Shoe, Suit
from app.main import app
from app.research import analyze_spot, export_strategy_matrix, recommend_action, run_monte_carlo


@pytest.fixture(autouse=True)
def clear_api_sessions() -> None:
    session_store.clear()


def c(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def test_shoe_multi_deck_penetration_and_reshuffle() -> None:
    shoe = Shoe(num_decks=6, penetration=0.75, rng=random.Random(7))
    assert shoe.total_cards == 312
    assert shoe.remaining == 312
    assert shoe.cut_card_threshold == 234
    assert not shoe.needs_reshuffle

    shoe.draw_many(233)
    assert not shoe.needs_reshuffle
    shoe.draw()
    assert shoe.cards_dealt == 234
    assert shoe.needs_reshuffle

    shoe.reshuffle()
    assert shoe.remaining == 312
    assert shoe.cards_dealt == 0
    assert not shoe.needs_reshuffle


def test_game_auto_reshuffles_shoe_between_rounds() -> None:
    config = GameConfig(
        num_decks=2,
        penetration=0.25,
        auto_reshuffle_shoe=True,
    )
    game = BlackjackGame(config=config)
    for _ in range(10):
        game.start_round(25.0)
        if game.phase is GamePhase.PLAYER_TURN:
            game.stand()
        assert game.phase is GamePhase.SETTLED

    state = game.get_public_state()
    assert state.num_decks == 2
    assert state.deck_remaining > 50


def test_basic_strategy_recommendations_and_matrix() -> None:
    d1 = recommend_action(Hand([c(Rank.EIGHT), c(Rank.EIGHT, Suit.HEARTS)]), c(Rank.TEN))
    assert d1.recommended_action is PlayerAction.SPLIT

    d2 = recommend_action(Hand([c(Rank.ACE), c(Rank.SEVEN)]), c(Rank.FOUR))
    assert d2.recommended_action is PlayerAction.DOUBLE_DOWN
    d3 = recommend_action(Hand([c(Rank.ACE), c(Rank.THREE), c(Rank.FOUR)]), c(Rank.FOUR))
    assert d3.recommended_action is PlayerAction.STAND

    d_s17 = recommend_action(Hand([c(Rank.ACE), c(Rank.EIGHT)]), c(Rank.SIX), stand_on_soft_17=True)
    d_h17 = recommend_action(Hand([c(Rank.ACE), c(Rank.EIGHT)]), c(Rank.SIX), stand_on_soft_17=False)
    assert d_s17.recommended_action is PlayerAction.STAND
    assert d_h17.recommended_action is PlayerAction.DOUBLE_DOWN

    assert recommend_action(Hand([c(Rank.TEN), c(Rank.TWO)]), c(Rank.FOUR)).recommended_action is PlayerAction.STAND
    assert recommend_action(Hand([c(Rank.TEN), c(Rank.TWO)]), c(Rank.TWO)).recommended_action is PlayerAction.HIT

    matrix = export_strategy_matrix(stand_on_soft_17=True, allow_double_after_split=True)
    assert matrix.hard["16"]["10"] == "H"
    assert matrix.hard["11"]["6"] == "D"
    assert matrix.soft["A,7"]["9"] == "H"
    assert matrix.pairs["8,8"]["A"] == "P"


def test_monte_carlo_simulator_and_spot_analyzer_reproducibility() -> None:
    sim_a = run_monte_carlo(num_trials=400, num_decks=6, seed=2026)
    sim_b = run_monte_carlo(num_trials=400, num_decks=6, seed=2026)

    assert sim_a.to_dict() == sim_b.to_dict()
    assert sim_a.total_hands >= 400
    assert pytest.approx(sim_a.win_rate + sim_a.loss_rate + sim_a.push_rate, abs=1e-6) == 1.0
    assert sim_a.ci_95_low_percent < sim_a.ev_percent < sim_a.ci_95_high_percent
    assert len(sim_a.by_dealer_upcard) == 10
    assert len(sim_a.convergence) >= 10

    spot = analyze_spot(
        player_ranks=("10", "6"),
        dealer_upcard_rank="10",
        num_decks=6,
        num_trials=300,
        seed=99,
    )
    assert spot.recommended_action == "hit"
    probs = spot.dealer_outcomes.to_dict()
    assert pytest.approx(sum(probs.values()), abs=1e-3) == 1.0
    assert {ev.action for ev in spot.action_evaluations} == {"stand", "hit", "double_down"}


def test_fastapi_route_authorization_and_face_down_isolation() -> None:
    client = TestClient(app)

    create_res = client.post(
        "/api/games",
        json={
            "player_ids": ["alice", "bob"],
            "deal_mode": "face_down",
            "num_decks": 6,
            "initial_bet": 50.0,
            "seed": 123,
        },
    )
    assert create_res.status_code == 201
    created = create_res.json()
    game_id = created["game_id"]
    alice_token = created["seat_tokens"]["alice"]
    bob_token = created["seat_tokens"]["bob"]

    anon_res = client.get(f"/api/games/{game_id}")
    assert anon_res.status_code == 200
    anon_state = anon_res.json()["state"]
    assert all(card == {"hidden": True, "rank": None, "suit": None} for card in anon_state["players"][0]["hands"][0]["cards"])
    assert all(card == {"hidden": True, "rank": None, "suit": None} for card in anon_state["players"][1]["hands"][0]["cards"])
    assert anon_state["dealer"]["cards"][1]["hidden"] is True
    assert anon_state["dealer"]["cards"][1]["rank"] is None
    assert anon_res.json()["strategy_hint"] is None

    assert client.get(f"/api/games/{game_id}?viewer_id=alice").status_code == 401
    assert (
        client.get(
            f"/api/games/{game_id}?viewer_id=alice",
            headers={"Authorization": f"Bearer {bob_token}"},
        ).status_code
        == 403
    )

    alice_res = client.get(
        f"/api/games/{game_id}",
        headers={"Authorization": f"Bearer {alice_token}"},
    )
    assert alice_res.status_code == 200
    alice_state = alice_res.json()["state"]
    assert alice_state["viewer_id"] == "alice"
    assert all(card["hidden"] is False and card["rank"] is not None for card in alice_state["players"][0]["hands"][0]["cards"])
    assert all(card == {"hidden": True, "rank": None, "suit": None} for card in alice_state["players"][1]["hands"][0]["cards"])

    spoof_action = client.post(
        f"/api/games/{game_id}/actions",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={"action": "stand", "player_id": "alice"},
    )
    assert spoof_action.status_code == 403


def test_fastapi_full_game_lifecycle_and_research_endpoints() -> None:
    client = TestClient(app)

    res = client.post(
        "/api/games",
        json={"player_ids": ["solo"], "deal_mode": "face_up", "num_decks": 6, "initial_bet": 100.0, "seed": 77},
    )
    assert res.status_code == 201
    game_id = res.json()["game_id"]
    token = res.json()["seat_tokens"]["solo"]
    headers = {"Authorization": f"Bearer {token}"}

    if res.json()["state"]["phase"] == "player_turn":
        stand_res = client.post(
            f"/api/games/{game_id}/actions",
            headers=headers,
            json={"action": "stand"},
        )
        assert stand_res.status_code == 200
        assert stand_res.json()["state"]["phase"] == "settled"
        assert stand_res.json()["state"]["dealer"]["hole_card_revealed"] is True

    next_round = client.post(
        f"/api/games/{game_id}/round",
        headers=headers,
        json={"bets": 50.0},
    )
    assert next_round.status_code == 200

    matrix_res = client.get("/api/research/strategy-matrix?stand_on_soft_17=true")
    assert matrix_res.status_code == 200
    assert matrix_res.json()["hard"]["16"]["10"] == "H"

    sim_res = client.post(
        "/api/research/simulate",
        json={"num_trials": 300, "num_decks": 6, "seed": 11},
    )
    assert sim_res.status_code == 200
    assert sim_res.json()["num_trials"] == 300

    spot_res = client.post(
        "/api/research/analyze-spot",
        json={"player_ranks": ["A", "7"], "dealer_upcard_rank": "9", "num_trials": 300, "seed": 12},
    )
    assert spot_res.status_code == 200
    assert spot_res.json()["dealer_upcard"] == "9"


def test_health_endpoints_and_cors_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import create_app

    monkeypatch.setenv("CORS_ORIGINS", "https://blackjack-lab.onrender.com, http://localhost:3000/")
    configured_app = create_app()
    client = TestClient(configured_app)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "ok"

    health_res = client.get(
        "/api/health",
        headers={"Origin": "https://blackjack-lab.onrender.com"},
    )
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "ok"}
    assert health_res.headers.get("access-control-allow-origin") == "https://blackjack-lab.onrender.com"

    preflight = client.options(
        "/api/games",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization,Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "POST" in (preflight.headers.get("access-control-allow-methods") or "")

    disallowed = client.get(
        "/api/health",
        headers={"Origin": "https://untrusted.example.com"},
    )
    assert disallowed.status_code == 200
    assert "access-control-allow-origin" not in disallowed.headers

