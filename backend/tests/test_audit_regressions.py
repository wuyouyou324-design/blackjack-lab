"""Independent verification suite and regression tests for Blackjack Lab audit fixes."""

import itertools
import random

from fastapi.testclient import TestClient
import pytest

from app.api.schemas import CreateGameRequest
from app.api.store import session_store
from app.engine import (
    BlackjackGame,
    Card,
    DealMode,
    Dealer,
    Deck,
    EmptyDeckError,
    GameConfig,
    GamePhase,
    Hand,
    HandOutcome,
    InvalidActionError,
    InvalidBetError,
    InvalidHandOperationError,
    InvalidPlayerError,
    Rank,
    Shoe,
    Suit,
)
from app.main import app
from app.research import analyze_spot, run_monte_carlo


@pytest.fixture(autouse=True)
def clear_sessions_after_api_test() -> None:
    session_store.clear()


def c(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def oracle_hand_eval(cards: list[Card]) -> tuple[int, bool]:
    """Independent brute-force combinatorial oracle for Blackjack hand value & softness."""
    options_per_card = [
        (1, 11)
        if card.rank is Rank.ACE
        else (
            10
            if card.rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING)
            else int(card.rank.value),
        )
        for card in cards
    ]
    all_totals = []
    for combo in itertools.product(*options_per_card):
        total = sum(combo)
        has_eleven = any(
            card.rank is Rank.ACE and val == 11
            for card, val in zip(cards, combo)
        )
        all_totals.append((total, has_eleven))

    valid = [item for item in all_totals if item[0] <= 21]
    if valid:
        best_total = max(item[0] for item in valid)
        best_soft = any(item[1] for item in valid if item[0] == best_total)
        return best_total, best_soft
    return min(item[0] for item in all_totals), False


# ---------------------------------------------------------------------------
# Independent Combinatorial & Engine Rule Verification Tests
# ---------------------------------------------------------------------------


def test_hand_evaluate_matches_bruteforce_oracle_exhaustively() -> None:
    rng = random.Random(202612)
    ranks = list(Rank)
    suits = list(Suit)

    for r1, r2 in itertools.combinations_with_replacement(ranks, 2):
        cards = [c(r1, Suit.SPADES), c(r2, Suit.HEARTS)]
        assert Hand(cards).evaluate() == oracle_hand_eval(cards)

    for r1, r2, r3 in itertools.combinations_with_replacement(ranks, 3):
        cards = [c(r1, Suit.SPADES), c(r2, Suit.HEARTS), c(r3, Suit.CLUBS)]
        assert Hand(cards).evaluate() == oracle_hand_eval(cards)

    for _ in range(500):
        num_aces = rng.randint(1, 4)
        num_others = rng.randint(0, 4)
        cards = [c(Rank.ACE, suits[i]) for i in range(num_aces)]
        cards.extend(c(rng.choice(ranks), rng.choice(suits)) for _ in range(num_others))
        assert Hand(cards).evaluate() == oracle_hand_eval(cards)


def test_extreme_eleven_card_21_and_multi_ace_bust() -> None:
    cards_21 = [
        c(Rank.ACE, Suit.SPADES),
        c(Rank.ACE, Suit.HEARTS),
        c(Rank.ACE, Suit.CLUBS),
        c(Rank.ACE, Suit.DIAMONDS),
        c(Rank.TWO, Suit.SPADES),
        c(Rank.TWO, Suit.HEARTS),
        c(Rank.TWO, Suit.CLUBS),
        c(Rank.TWO, Suit.DIAMONDS),
        c(Rank.THREE, Suit.SPADES),
        c(Rank.THREE, Suit.HEARTS),
        c(Rank.THREE, Suit.CLUBS),
    ]
    hand_21 = Hand(cards_21)
    assert hand_21.evaluate() == (21, False)
    assert hand_21.is_21 is True
    assert hand_21.is_bust is False
    assert hand_21.is_natural_blackjack is False

    hand_22 = Hand(cards_21 + [c(Rank.ACE, Suit.SPADES)])
    assert hand_22.evaluate() == (22, False)
    assert hand_22.is_bust is True


def test_single_deck_conservation_across_multiple_rounds() -> None:
    game = BlackjackGame(deck=Deck(rng=random.Random(77), auto_shuffle=True))
    seen_cards: list[Card] = []
    rounds_played = 0
    while True:
        try:
            game.start_round(10.0)
        except EmptyDeckError:
            break
        rounds_played += 1
        while game.phase == GamePhase.PLAYER_TURN:
            game.stand()
        state = game.get_public_state()
        for cv in state.players[0].hands[0].cards:
            assert cv.rank is not None and cv.suit is not None
            seen_cards.append(Card(cv.rank, cv.suit))
        for cv in state.dealer.cards:
            assert cv.rank is not None and cv.suit is not None
            seen_cards.append(Card(cv.rank, cv.suit))
        assert len(seen_cards) + state.deck_remaining == 52

    assert rounds_played >= 8
    assert len(set(seen_cards)) == len(seen_cards)


def test_double_down_on_soft_hand_below_21_ends_hand_immediately() -> None:
    deck = Deck(
        cards=[
            c(Rank.ACE),
            c(Rank.TEN),
            c(Rank.SIX),
            c(Rank.EIGHT),
            c(Rank.TWO),
            c(Rank.KING),
        ]
    )
    game = BlackjackGame(deck=deck)
    game.start_round(50.0)
    game.double_down()

    state = game.get_public_state()
    assert state.phase == GamePhase.SETTLED
    assert state.players[0].hands[0].total == 19
    assert state.players[0].hands[0].bet == 100.0
    assert state.players[0].hands[0].settlement is not None
    assert state.players[0].hands[0].settlement.payout == 200.0
    assert state.players[0].hands[0].settlement.net_profit == 100.0
    assert state.deck_remaining == 1


def test_split_one_hand_busts_one_hand_wins_independent_settlement() -> None:
    deck = Deck(
        cards=[
            c(Rank.EIGHT, Suit.SPADES),
            c(Rank.SEVEN, Suit.SPADES),
            c(Rank.EIGHT, Suit.HEARTS),
            c(Rank.TEN, Suit.HEARTS),
            c(Rank.TEN, Suit.SPADES),
            c(Rank.THREE, Suit.CLUBS),
            c(Rank.FIVE, Suit.DIAMONDS),
            c(Rank.TEN, Suit.CLUBS),
        ]
    )
    game = BlackjackGame(deck=deck)
    game.start_round(100.0)
    game.split()
    game.hit()  # Hand 0 -> 23 bust
    assert game.active_hand_index == 1
    game.hit()  # Hand 1 -> 21 win (non-natural)

    state = game.get_public_state()
    assert state.phase == GamePhase.SETTLED
    s0 = state.players[0].hands[0].settlement
    s1 = state.players[0].hands[1].settlement
    assert s0 is not None and s0.outcome == HandOutcome.BUST and s0.net_profit == -100.0
    assert s1 is not None and s1.outcome == HandOutcome.WIN and s1.payout == 200.0 and s1.net_profit == 100.0


def test_dealer_multi_ace_soft_17_stands_and_skips_draw_if_all_bust() -> None:
    dealer = Dealer(stand_on_soft_17=True)
    dealer.receive_card(c(Rank.ACE, Suit.SPADES))
    dealer.receive_card(c(Rank.ACE, Suit.HEARTS))
    dealer.receive_card(c(Rank.FIVE))
    assert dealer.hand.evaluate() == (17, True)
    assert dealer.should_hit() is False
    assert dealer.play_turn(Deck(cards=[c(Rank.FOUR)])) == []

    deck = Deck(
        cards=[
            c(Rank.TEN),
            c(Rank.SIX),
            c(Rank.SIX, Suit.HEARTS),
            c(Rank.SIX, Suit.CLUBS),
            c(Rank.TEN, Suit.HEARTS),
            c(Rank.FIVE),
        ]
    )
    game = BlackjackGame(deck=deck)
    game.start_round(25.0)
    game.hit()
    st = game.get_public_state()
    assert st.phase == GamePhase.SETTLED
    assert st.dealer.hole_card_revealed is True
    assert st.dealer.total == 12
    assert st.deck_remaining == 1


def test_multiplayer_mixed_natural_bj_split_and_face_down_isolation() -> None:
    deck = Deck(
        cards=[
            c(Rank.ACE, Suit.SPADES),
            c(Rank.EIGHT, Suit.SPADES),
            c(Rank.SIX, Suit.SPADES),
            c(Rank.KING, Suit.SPADES),
            c(Rank.EIGHT, Suit.HEARTS),
            c(Rank.TEN, Suit.HEARTS),
            c(Rank.TEN, Suit.CLUBS),
            c(Rank.NINE, Suit.DIAMONDS),
            c(Rank.FOUR, Suit.CLUBS),
        ]
    )
    game = BlackjackGame(
        player_ids=["alice", "bob"],
        deck=deck,
        config=GameConfig(deal_mode=DealMode.FACE_DOWN),
    )
    game.start_round({"alice": 100.0, "bob": 50.0})
    assert game.active_player_id == "bob"

    bob_view = game.get_public_state(viewer_id="bob").to_dict()
    assert bob_view["players"][0]["hands"][0]["cards"] == [{"hidden": True}, {"hidden": True}]  # type: ignore[index]
    assert bob_view["dealer"]["cards"][1] == {"hidden": True}  # type: ignore[index]

    game.split(player_id="bob")
    game.stand(player_id="bob")
    game.stand(player_id="bob")

    alice_final = game.get_public_state(viewer_id="alice").to_dict()
    assert alice_final["phase"] == "settled"
    assert alice_final["players"][1]["hands"][0]["cards"] == [{"hidden": True}, {"hidden": True}]  # type: ignore[index]
    assert alice_final["players"][0]["hands"][0]["settlement"]["outcome"] == "natural_blackjack"  # type: ignore[index]


# ---------------------------------------------------------------------------
# Targeted Regression Tests for Fixed Issues (ISSUE-01 through Stage 3)
# ---------------------------------------------------------------------------


def test_regression_issue01_analyze_spot_split_respects_dealer_peek() -> None:
    """ISSUE-01: SPLIT in analyze_spot must honor Dealer Peek and not lose 2x bet on dealer BJ."""
    spot = analyze_spot(
        player_ranks=("A", "A"),
        dealer_upcard_rank="A",
        num_decks=6,
        num_trials=6000,
        seed=99,
    )
    eval_map = {e.action: e for e in spot.action_evaluations}
    assert spot.recommended_action == "split"
    assert eval_map["split"].ev_per_unit > eval_map["hit"].ev_per_unit

    spot_88 = analyze_spot(
        player_ranks=("8", "8"),
        dealer_upcard_rank="A",
        num_decks=6,
        num_trials=6000,
        seed=99,
    )
    eval_88 = {e.action: e for e in spot_88.action_evaluations}
    assert eval_88["split"].ev_per_unit > eval_88["hit"].ev_per_unit


def test_regression_issue02_dealer_empty_deck_mid_turn_rolls_back_atomically() -> None:
    """ISSUE-02: Mid-turn EmptyDeckError during dealer draw must not deadlock phase in DEALER_TURN."""
    deck_stand = Deck(
        cards=[c(Rank.TEN), c(Rank.TWO), c(Rank.SEVEN), c(Rank.THREE), c(Rank.FOUR)]
    )
    game = BlackjackGame(deck=deck_stand)
    game.start_round(10.0)

    with pytest.raises(EmptyDeckError):
        game.stand()

    assert game.phase == GamePhase.PLAYER_TURN
    state = game.get_public_state()
    assert state.deck_remaining == 1
    assert state.dealer.hole_card_revealed is False
    assert state.players[0].hands[0].is_stood is False

    # Also verify hit-to-21 triggering dealer turn rolls back cleanly
    deck_hit = Deck(
        cards=[
            c(Rank.TEN),
            c(Rank.TWO),
            c(Rank.SIX),
            c(Rank.THREE),
            c(Rank.FIVE),
            c(Rank.FOUR),
        ]
    )
    game2 = BlackjackGame(deck=deck_hit)
    game2.start_round(10.0)
    with pytest.raises(EmptyDeckError):
        game2.hit()

    assert game2.phase == GamePhase.PLAYER_TURN
    assert game2.get_public_state().deck_remaining == 2
    assert len(game2.get_public_state().players[0].hands[0].cards) == 2


def test_regression_issue03_nan_inf_and_bool_bets_rejected() -> None:
    """ISSUE-03: Hand and BlackjackGame must reject NaN, Inf, and bool wagers."""
    with pytest.raises(ValueError):
        Hand(bet=float("nan"))
    with pytest.raises(ValueError):
        Hand(bet=float("inf"))
    with pytest.raises(TypeError):
        Hand(bet=True)  # type: ignore[arg-type]

    game = BlackjackGame(player_ids=["p1"], deck=Deck())
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InvalidBetError):
            game.start_round(bad)
        with pytest.raises(InvalidBetError):
            game.start_round({"p1": bad})
    with pytest.raises(InvalidBetError):
        game.start_round(True)  # type: ignore[arg-type]
    with pytest.raises(InvalidPlayerError):
        game.start_round({"p1": 10.0, "ghost": 10.0})


def test_regression_issue04_monte_carlo_upcard_breakdown_matches_total_expectation() -> None:
    """ISSUE-04: by_dealer_upcard EVs must use trial counts and satisfy Law of Total Expectation."""
    res = run_monte_carlo(num_trials=5000, num_decks=6, seed=42)
    assert sum(row.trials for row in res.by_dealer_upcard) == res.num_trials
    assert sum(row.hands for row in res.by_dealer_upcard) == res.total_hands

    weighted_ev = (
        sum(row.ev_percent * row.trials for row in res.by_dealer_upcard)
        / res.num_trials
    )
    assert pytest.approx(res.ev_percent, abs=1e-2) == weighted_ev

    weighted_win = (
        sum(row.win_rate_percent * row.hands for row in res.by_dealer_upcard)
        / res.total_hands
    )
    assert pytest.approx(res.win_rate * 100.0, abs=1e-2) == weighted_win


def test_regression_stage2_monte_carlo_single_deck_high_penetration() -> None:
    """Stage 2.1: 1-deck Shoe with 95% penetration must complete without premature cut or crash."""
    sim_a = run_monte_carlo(
        num_trials=600,
        num_decks=1,
        penetration=0.95,
        seed=31415,
    )
    sim_b = run_monte_carlo(
        num_trials=600,
        num_decks=1,
        penetration=0.95,
        seed=31415,
    )
    assert sim_a.to_dict() == sim_b.to_dict()
    assert sim_a.num_trials == 600
    assert sim_a.total_hands >= 600


def test_regression_stage2_game_auto_reshuffles_when_remaining_below_cards_needed() -> None:
    """Stage 2.2: auto_reshuffle_shoe=True reshuffles even before cut card if round needs more cards."""
    shoe = Shoe(num_decks=1, penetration=0.95, rng=random.Random(11))
    # Deal 48 cards -> remaining=4, cut_card_threshold=49 (needs_reshuffle=False!)
    shoe.draw_many(48)
    assert shoe.remaining == 4
    assert not shoe.needs_reshuffle

    game = BlackjackGame(
        player_ids=["p1", "p2"],  # Needs 6 cards to start
        deck=shoe,
        config=GameConfig(num_decks=1, penetration=0.95, auto_reshuffle_shoe=True),
    )
    game.start_round(20.0)
    assert game.phase in (GamePhase.PLAYER_TURN, GamePhase.SETTLED)
    assert game.get_public_state().deck_remaining == 52 - 6


def test_regression_stage2_hand_mark_doubled_guard() -> None:
    """Stage 2.3: Hand.mark_doubled() rejects ineligible hands via InvalidHandOperationError."""
    # Double twice
    hand = Hand([c(Rank.FIVE), c(Rank.SIX)], bet=50.0)
    hand.mark_doubled()
    assert hand.bet == 100.0
    with pytest.raises(InvalidHandOperationError):
        hand.mark_doubled()

    # 3-card hand
    three_card = Hand([c(Rank.FOUR), c(Rank.FIVE), c(Rank.TWO)], bet=25.0)
    with pytest.raises(InvalidHandOperationError):
        three_card.mark_doubled()

    # Split hand when DAS is disallowed
    split_hand = Hand([c(Rank.EIGHT), c(Rank.THREE)], bet=25.0, is_split_hand=True)
    with pytest.raises(InvalidHandOperationError):
        split_hand.mark_doubled(allow_after_split=False)


def test_regression_stage2_analyze_spot_handles_large_draw_chains_and_seed() -> None:
    """Stage 2.4: analyze_spot works without fixed 24-card cap and preserves seed reproducibility."""
    s1 = analyze_spot(
        player_ranks=("2", "2"),
        dealer_upcard_rank="6",
        num_decks=1,
        num_trials=1200,
        seed=555,
    )
    s2 = analyze_spot(
        player_ranks=("2", "2"),
        dealer_upcard_rank="6",
        num_decks=1,
        num_trials=1200,
        seed=555,
    )
    assert s1.to_dict() == s2.to_dict()
    assert s1.recommended_action == "split"


def test_regression_stage3_game_config_and_api_defaults_unified_to_v1_single_deck() -> None:
    """Stage 3: GameConfig and CreateGameRequest share identical v1.0 single-deck defaults."""
    cfg = GameConfig()
    req = CreateGameRequest()
    assert cfg.num_decks == 1
    assert req.num_decks == cfg.num_decks
    assert req.auto_reshuffle_shoe == cfg.auto_reshuffle_shoe
    assert req.deal_mode == cfg.deal_mode
    assert req.stand_on_soft_17 == cfg.stand_on_soft_17
    assert req.blackjack_payout_ratio == cfg.blackjack_payout_ratio
    assert req.allow_double_after_split == cfg.allow_double_after_split
    assert req.split_by_value == cfg.split_by_value
    assert req.dealer_peek_for_blackjack == cfg.dealer_peek_for_blackjack

    client = TestClient(app)
    res = client.post("/api/games", json={"seed": 42})
    assert res.status_code == 201
    state = res.json()["state"]
    assert state["num_decks"] == 1
    assert state["deck_remaining"] == 48


def test_regression_audit_start_round_bets_validation() -> None:
    """StartRoundRequest must reject bool, NaN, Inf, non-positive, oversized, and empty dict bets."""
    from pydantic import ValidationError
    from app.api.schemas import StartRoundRequest

    assert StartRoundRequest(bets=50).bets == 50.0
    assert StartRoundRequest(bets={"p1": 25.5}).bets == {"p1": 25.5}

    for bad in (0, -10, 100001, float("nan"), float("inf"), float("-inf"), True, False, {}, {"": 10}, {"p1": -5}, {"p1": True}):
        with pytest.raises(ValidationError):
            StartRoundRequest(bets=bad)  # type: ignore[arg-type]


def test_regression_audit_ws_malformed_and_oversized_frames_stay_connected() -> None:
    """Malformed or oversized WS frames return invalid_message without dropping the socket."""
    client = TestClient(app)
    res = client.post(
        "/api/rooms",
        json={"player_name": "Host", "role": "player", "initial_bankroll": 1000, "initial_bet": 50},
    )
    assert res.status_code == 201
    data = res.json()
    room_code = data["room_code"]
    token = data["player_token"]

    with client.websocket_connect(f"/api/rooms/{room_code}/ws?token={token}") as ws:
        welcome = ws.receive_json()
        assert welcome["type"] == "room_state"

        ws.send_text("not valid json {{{")
        err1 = ws.receive_json()
        assert err1["type"] == "error"
        assert err1["code"] == "invalid_message"

        ws.send_text("x" * 70000)
        err2 = ws.receive_json()
        assert err2["type"] == "error"
        assert err2["code"] == "invalid_message"

        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "room_state"
        assert pong["event"] == "sync"


def test_regression_audit_strip_paths_and_pt_zip_guards(tmp_path) -> None:
    """_strip_paths_recursive hides OS/Windows paths and _summarize_pt_file_pure_python rejects bad dims."""
    import struct
    import zipfile
    from app.api.model_lab import _strip_paths_recursive, _summarize_pt_file_pure_python

    sanitized = _strip_paths_recursive(
        {
            "a": "/var/folders/abc/ckpt.pt",
            "b": "/opt/render/project/model.pt",
            "c": r"C:\Users\dev\models\weights.pt",
        }
    )
    assert sanitized == {"a": "ckpt.pt", "b": "model.pt", "c": "weights.pt"}

    # Build a minimal valid protocol-2 pickle returning OrderedDict([("w", _rebuild_tensor_v2(...))])
    # with size = (-2, -2) to verify the negative dimension guard triggers.
    pt_path = tmp_path / "bad_dim.pt"
    raw_pkl = (
        b"\x80\x02"
        b"ccollections\nOrderedDict\n)\x81"
        b"X\x01\x00\x00\x00w"
        b"ctorch._utils\n_rebuild_tensor_v2\n"
        b"(("
        b"X\x07\x00\x00\x00storage"
        b"ctorch\nFloatStorage\n"
        b"X\x01\x00\x00\x000"
        b"X\x03\x00\x00\x00cpu"
        b"K\x04"
        b"tQ"
        b"K\x00"
        b"J" + struct.pack("<i", -2) + b"J" + struct.pack("<i", -2) + b"\x86"
        b"K\x01K\x01\x86"
        b"\x89)"
        b"tR"
        b"s."
    )
    with zipfile.ZipFile(pt_path, "w") as zf:
        zf.writestr("archive/data/0", b"\x00" * 16)
        zf.writestr("archive/data.pkl", raw_pkl)

    with pytest.raises(ValueError, match="negative tensor dimension"):
        _summarize_pt_file_pure_python(pt_path, trainable=False, tensor_source="test")

    # Test oversized uncompressed archive header guard
    zip_bomb_path = tmp_path / "huge.pt"
    with zipfile.ZipFile(zip_bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data.pkl", b"x")
        zf.filelist[0].file_size = 300 * 1024 * 1024
    with pytest.raises(ValueError, match="size limit"):
        _summarize_pt_file_pure_python(zip_bomb_path, trainable=False, tensor_source="test")

