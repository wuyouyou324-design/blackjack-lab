"""Tests for multiplayer Blackjack rooms, roles, bankroll accounting, dealer delay, and WS sync."""

from fastapi.testclient import TestClient
import pytest

from app.api.rooms import MAX_PLAYERS_PER_ROOM, room_store
from app.engine.cards import Card
from app.engine.deck import Deck
from app.engine.enums import Rank, Suit
from app.main import app


@pytest.fixture(autouse=True)
def clear_rooms() -> None:
    room_store.clear()


def _card(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def _drain_until_event(ws, expected_event: str, max_reads: int = 10) -> dict:
    for _ in range(max_reads):
        msg = ws.receive_json()
        if msg.get("type") == "error":
            raise AssertionError(f"Unexpected WS error while waiting for '{expected_event}': {msg}")
        if msg.get("type") == "room_state" and msg.get("event") == expected_event:
            return msg
    raise AssertionError(f"Did not receive room_state event '{expected_event}' within {max_reads} reads.")


def test_create_join_validation_and_capacity() -> None:
    client = TestClient(app)

    create_res = client.post("/api/rooms", json={"player_name": "Alice", "initial_bet": 100})
    assert create_res.status_code == 201
    created = create_res.json()
    code = created["room_code"]
    assert created["player_id"] == "player_1"
    assert created["player_token"]
    assert created["room"]["host_player_id"] == "player_1"
    assert created["room"]["host_role"] == "player"
    assert created["room"]["players"][0]["bankroll"] == 1000.0
    assert len(created["room"]["players"]) == 1

    # Initial bet exceeding starting bankroll -> 400
    bad_bet_res = client.post(
        "/api/rooms",
        json={"player_name": "HighRoller", "initial_bankroll": 100, "initial_bet": 250},
    )
    assert bad_bet_res.status_code == 400

    # Unknown room -> 404
    missing_res = client.post("/api/rooms/ZZZZZZ/join", json={"player_name": "Bob"})
    assert missing_res.status_code == 404

    # Duplicate name (case-insensitive) -> 409
    dup_res = client.post(f"/api/rooms/{code}/join", json={"player_name": "alice"})
    assert dup_res.status_code == 409

    # Fill up to MAX_PLAYERS_PER_ROOM
    for idx in range(2, MAX_PLAYERS_PER_ROOM + 1):
        join_res = client.post(f"/api/rooms/{code}/join", json={"player_name": f"Player{idx}"})
        assert join_res.status_code == 200
        assert join_res.json()["player_id"] == f"player_{idx}"

    # Exceed capacity -> 409
    overflow_res = client.post(f"/api/rooms/{code}/join", json={"player_name": "Overflow"})
    assert overflow_res.status_code == 409


def test_ws_sequential_turns_host_authority_and_shared_dealer() -> None:
    client = TestClient(app)

    alice = client.post("/api/rooms", json={"player_name": "Alice", "num_decks": 1}).json()
    code = alice["room_code"]
    bob = client.post(f"/api/rooms/{code}/join", json={"player_name": "Bob"}).json()

    # Inject deterministic deck into room:
    # Deal order for 2 players + dealer: P1, P2, D, P1, P2, D
    # P1 (Alice): 10 + 6 = 16
    # P2 (Bob):   9 + 8 = 17
    # Dealer:     7 + K = 17 (stands on 17)
    room = room_store.get(code)
    assert room is not None
    room.dealer_thinking_delay_ms = 0
    room.deck = Deck(
        cards=[
            _card(Rank.TEN, Suit.SPADES),
            _card(Rank.NINE, Suit.HEARTS),
            _card(Rank.SEVEN, Suit.CLUBS),
            _card(Rank.SIX, Suit.DIAMONDS),
            _card(Rank.EIGHT, Suit.SPADES),
            _card(Rank.KING, Suit.HEARTS),
            _card(Rank.FIVE, Suit.CLUBS),
            _card(Rank.FOUR, Suit.DIAMONDS),
            _card(Rank.TWO, Suit.SPADES),
        ],
        allow_duplicates=True,
    )

    with (
        client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a,
        client.websocket_connect(f"/api/rooms/{code}/ws?token={bob['player_token']}") as ws_b,
    ):
        _drain_until_event(ws_a, "player_connected")
        _drain_until_event(ws_b, "player_connected")

        # Non-host cannot start the round
        ws_b.send_json({"type": "start_game"})
        err_msg = ws_b.receive_json()
        assert err_msg["type"] == "error"
        assert err_msg["code"] == "forbidden"

        # Host starts the round
        ws_a.send_json({"type": "start_game"})
        start_a = _drain_until_event(ws_a, "round_started")
        start_b = _drain_until_event(ws_b, "round_started")

        assert start_a["room"]["room_status"] == "in_round"
        assert start_a["room"]["round_number"] == 1
        assert start_a["room"]["game_state"]["active_player_id"] == "player_1"
        assert start_b["room"]["game_state"]["active_player_id"] == "player_1"
        # Shared dealer hole card hidden during player_turn
        assert start_a["room"]["game_state"]["dealer"]["hole_card_revealed"] is False
        assert start_a["room"]["game_state"]["dealer"]["cards"][1]["hidden"] is True

        # Joining mid-round is blocked
        mid_join = client.post(f"/api/rooms/{code}/join", json={"player_name": "Latecomer"})
        assert mid_join.status_code == 409

        # Bob cannot act during Alice's turn
        ws_b.send_json({"type": "player_action", "action": "stand"})
        turn_err = ws_b.receive_json()
        assert turn_err["type"] == "error"
        assert turn_err["code"] == "not_your_turn"

        # Alice stands -> advances to Bob
        ws_a.send_json({"type": "player_action", "action": "stand"})
        after_alice_a = _drain_until_event(ws_a, "action_performed")
        after_alice_b = _drain_until_event(ws_b, "action_performed")
        assert after_alice_a["room"]["game_state"]["active_player_id"] == "player_2"
        assert after_alice_b["room"]["game_state"]["active_player_id"] == "player_2"

        # Bob stands -> Dealer settles all hands
        ws_b.send_json({"type": "player_action", "action": "stand"})
        settled_a = _drain_until_event(ws_a, "action_performed")
        settled_b = _drain_until_event(ws_b, "action_performed")

        assert settled_a["room"]["room_status"] == "settled"
        assert settled_a["room"]["game_state"]["phase"] == "settled"
        assert settled_b["room"]["game_state"]["phase"] == "settled"
        assert settled_a["room"]["game_state"]["dealer"]["hole_card_revealed"] is True
        assert settled_a["room"]["game_state"]["dealer"]["total"] == 17

        # Alice had 16 vs 17 (loss), Bob had 17 vs 17 (push)
        players_a = {p["player_id"]: p for p in settled_a["room"]["game_state"]["players"]}
        assert players_a["player_1"]["hands"][0]["settlement"]["outcome"] == "loss"
        assert players_a["player_2"]["hands"][0]["settlement"]["outcome"] == "push"


def test_face_down_privacy_isolation_over_websocket() -> None:
    client = TestClient(app)

    alice = client.post(
        "/api/rooms",
        json={"player_name": "Alice", "deal_mode": "face_down", "num_decks": 1},
    ).json()
    code = alice["room_code"]
    bob = client.post(f"/api/rooms/{code}/join", json={"player_name": "Bob"}).json()

    room = room_store.get(code)
    assert room is not None
    room.dealer_thinking_delay_ms = 0
    room.deck = Deck(
        cards=[
            _card(Rank.TEN),
            _card(Rank.NINE),
            _card(Rank.SEVEN),
            _card(Rank.EIGHT),
            _card(Rank.SEVEN),
            _card(Rank.KING),
        ],
        allow_duplicates=True,
    )

    with (
        client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a,
        client.websocket_connect(f"/api/rooms/{code}/ws?token={bob['player_token']}") as ws_b,
    ):
        _drain_until_event(ws_a, "player_connected")
        _drain_until_event(ws_b, "player_connected")

        ws_a.send_json({"type": "start_game"})
        state_a = _drain_until_event(ws_a, "round_started")["room"]["game_state"]
        state_b = _drain_until_event(ws_b, "round_started")["room"]["game_state"]

        a_players = {p["player_id"]: p for p in state_a["players"]}
        b_players = {p["player_id"]: p for p in state_b["players"]}

        # Alice sees her cards, not Bob's
        assert all(not c["hidden"] for c in a_players["player_1"]["hands"][0]["cards"])
        assert a_players["player_1"]["hands"][0]["total"] == 18
        assert all(c["hidden"] for c in a_players["player_2"]["hands"][0]["cards"])
        assert a_players["player_2"]["hands"][0]["total"] is None

        # Bob sees his cards, not Alice's
        assert all(not c["hidden"] for c in b_players["player_2"]["hands"][0]["cards"])
        assert b_players["player_2"]["hands"][0]["total"] == 16
        assert all(c["hidden"] for c in b_players["player_1"]["hands"][0]["cards"])
        assert b_players["player_1"]["hands"][0]["total"] is None


def test_disconnect_and_reconnect_mid_round_and_host_transfer_on_leave() -> None:
    client = TestClient(app)

    alice = client.post("/api/rooms", json={"player_name": "Alice", "num_decks": 1}).json()
    code = alice["room_code"]
    bob = client.post(f"/api/rooms/{code}/join", json={"player_name": "Bob"}).json()

    room = room_store.get(code)
    assert room is not None
    room.dealer_thinking_delay_ms = 0
    room.deck = Deck(
        cards=[
            _card(Rank.TEN),
            _card(Rank.NINE),
            _card(Rank.SEVEN),
            _card(Rank.TEN),
            _card(Rank.SEVEN),
            _card(Rank.TEN),
            _card(Rank.TWO),
            _card(Rank.THREE),
            _card(Rank.FOUR),
            _card(Rank.FIVE),
            _card(Rank.SIX),
            _card(Rank.SEVEN),
        ],
        allow_duplicates=True,
    )

    with client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a:
        _drain_until_event(ws_a, "player_connected")

        with client.websocket_connect(f"/api/rooms/{code}/ws?token={bob['player_token']}") as ws_b:
            _drain_until_event(ws_b, "player_connected")
            _drain_until_event(ws_a, "player_connected")

            ws_a.send_json({"type": "start_game"})
            _drain_until_event(ws_a, "round_started")
            _drain_until_event(ws_b, "round_started")

            # Alice stands so it becomes Bob's turn
            ws_a.send_json({"type": "player_action", "action": "stand"})
            _drain_until_event(ws_a, "action_performed")
            _drain_until_event(ws_b, "action_performed")

        # Bob disconnected during his turn
        disc_a = _drain_until_event(ws_a, "player_disconnected")
        disc_players = {p["player_id"]: p for p in disc_a["room"]["players"]}
        assert disc_players["player_2"]["connected"] is False

        # Bob reconnects with his token and resumes his turn
        with client.websocket_connect(f"/api/rooms/{code}/ws?token={bob['player_token']}") as ws_b2:
            reconn_b = _drain_until_event(ws_b2, "player_reconnected")
            reconn_a = _drain_until_event(ws_a, "player_reconnected")
            assert reconn_b["room"]["my_player_id"] == "player_2"
            assert reconn_b["room"]["game_state"]["active_player_id"] == "player_2"
            assert {p["player_id"]: p for p in reconn_a["room"]["players"]}["player_2"]["connected"] is True

            ws_b2.send_json({"type": "player_action", "action": "stand"})
            settled_b = _drain_until_event(ws_b2, "action_performed")
            settled_a = _drain_until_event(ws_a, "action_performed")
            assert settled_b["room"]["room_status"] == "settled"
            assert settled_a["room"]["room_status"] == "settled"

            # Alice leaves between rounds -> host transfers to Bob
            ws_a.send_json({"type": "leave_room"})
            left_b = _drain_until_event(ws_b2, "player_left")
            assert left_b["room"]["host_player_id"] == "player_2"
            assert len(left_b["room"]["players"]) == 1

            # Bob (new host) can now start round 2
            ws_b2.send_json({"type": "start_round"})
            r2_b = _drain_until_event(ws_b2, "round_started")
            assert r2_b["room"]["round_number"] == 2


def test_dealer_host_role_manages_table_without_betting_hand() -> None:
    client = TestClient(app)

    dealer = client.post(
        "/api/rooms",
        json={"player_name": "HostDealer", "host_role": "dealer", "num_decks": 1},
    ).json()
    code = dealer["room_code"]
    assert dealer["player_id"] == "dealer_host"
    assert dealer["room"]["host_role"] == "dealer"
    assert dealer["room"]["players"][0]["role"] == "dealer"
    assert dealer["room"]["players"][0]["bankroll"] == 0.0

    room = room_store.get(code)
    assert room is not None
    room.dealer_thinking_delay_ms = 0
    room.deck = Deck(
        cards=[
            _card(Rank.TEN),
            _card(Rank.NINE),
            _card(Rank.SEVEN),
            _card(Rank.EIGHT),
            _card(Rank.EIGHT),
            _card(Rank.TEN),
            _card(Rank.SIX),
            _card(Rank.FIVE),
            _card(Rank.FOUR),
        ],
        allow_duplicates=True,
    )

    with client.websocket_connect(f"/api/rooms/{code}/ws?token={dealer['player_token']}") as ws_d:
        _drain_until_event(ws_d, "player_connected")

        # Cannot start round with 0 players seated
        ws_d.send_json({"type": "start_game"})
        no_players_err = ws_d.receive_json()
        assert no_players_err["type"] == "error"
        assert no_players_err["code"] == "cannot_start_round"

        # Dealer cannot place player bets
        ws_d.send_json({"type": "set_bet", "bet": 50})
        bet_err = ws_d.receive_json()
        assert bet_err["type"] == "error"
        assert bet_err["code"] == "invalid_role"

        # Alice joins as player_1
        alice = client.post(f"/api/rooms/{code}/join", json={"player_name": "Alice"}).json()
        assert alice["player_id"] == "player_1"
        _drain_until_event(ws_d, "player_joined")

        with client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a:
            _drain_until_event(ws_a, "player_connected")
            _drain_until_event(ws_d, "player_connected")

            # Alice cannot start round when Dealer is host
            ws_a.send_json({"type": "start_game"})
            forb = ws_a.receive_json()
            assert forb["type"] == "error"
            assert forb["code"] == "forbidden"

            # Dealer starts the round -> only Alice receives a player hand
            ws_d.send_json({"type": "start_game"})
            start_d = _drain_until_event(ws_d, "round_started")
            start_a = _drain_until_event(ws_a, "round_started")

            assert [p["player_id"] for p in start_a["room"]["game_state"]["players"]] == ["player_1"]
            assert [p["player_id"] for p in start_d["room"]["game_state"]["players"]] == ["player_1"]
            assert start_d["room"]["game_state"]["dealer"]["hole_card_revealed"] is False

            # Dealer host cannot perform player actions
            ws_d.send_json({"type": "player_action", "action": "hit"})
            act_err = ws_d.receive_json()
            assert act_err["type"] == "error"
            assert act_err["code"] == "invalid_role"

            # Alice stands -> round settles
            ws_a.send_json({"type": "player_action", "action": "stand"})
            settled_d = _drain_until_event(ws_d, "action_performed")
            settled_a = _drain_until_event(ws_a, "action_performed")
            assert settled_d["room"]["room_status"] == "settled"
            assert settled_a["room"]["room_status"] == "settled"


def test_bankroll_accounting_double_down_and_reset() -> None:
    client = TestClient(app)

    alice = client.post(
        "/api/rooms",
        json={"player_name": "Alice", "initial_bankroll": 150, "initial_bet": 100, "num_decks": 1},
    ).json()
    code = alice["room_code"]
    room = room_store.get(code)
    assert room is not None
    room.dealer_thinking_delay_ms = 0
    # Alice: 5 + 4 = 9; Dealer: 7 + 10 = 17
    # Alice hits (cannot double with only $50 left after $100 wager!) -> draws 10 = 19, then stands -> wins!
    room.deck = Deck(
        cards=[
            _card(Rank.FIVE),
            _card(Rank.SEVEN),
            _card(Rank.FOUR),
            _card(Rank.TEN),
            _card(Rank.TEN),
            _card(Rank.TWO),
        ],
        allow_duplicates=True,
    )

    with client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a:
        _drain_until_event(ws_a, "player_connected")

        # Cannot set bet exceeding bankroll (150)
        ws_a.send_json({"type": "set_bet", "bet": 200})
        bet_err = ws_a.receive_json()
        assert bet_err["type"] == "error"
        assert bet_err["code"] == "insufficient_bankroll"

        ws_a.send_json({"type": "start_game"})
        start_msg = _drain_until_event(ws_a, "round_started")
        alice_meta = start_msg["room"]["players"][0]
        # 150 - 100 wager deducted upfront
        assert alice_meta["bankroll"] == 50.0

        # Trying to Double Down with $50 remaining (< $100 wager) is rejected
        ws_a.send_json({"type": "player_action", "action": "double_down"})
        dbl_err = ws_a.receive_json()
        assert dbl_err["type"] == "error"
        assert dbl_err["code"] == "insufficient_bankroll"

        # Hit -> draws 10 -> 19 -> Stand -> win $100 (payout $200) -> bankroll becomes 250
        ws_a.send_json({"type": "player_action", "action": "hit"})
        _drain_until_event(ws_a, "action_performed")
        ws_a.send_json({"type": "player_action", "action": "stand"})
        settled = _drain_until_event(ws_a, "action_performed")
        settled_meta = settled["room"]["players"][0]
        assert settled_meta["bankroll"] == 250.0
        assert settled_meta["net_profit"] == 100.0

        # Reset bankroll back to 1000
        ws_a.send_json({"type": "reset_bankroll", "amount": 1000})
        reset_msg = _drain_until_event(ws_a, "bankroll_reset")
        assert reset_msg["room"]["players"][0]["bankroll"] == 1000.0


def test_ai_dealer_thinking_delay_and_staged_card_reveal() -> None:
    client = TestClient(app)

    alice = client.post("/api/rooms", json={"player_name": "Alice", "num_decks": 1}).json()
    code = alice["room_code"]
    room = room_store.get(code)
    assert room is not None
    # Short non-zero delays to verify staged thinking & step-by-step dealer draw reveal
    room.dealer_thinking_delay_ms = 45
    room.dealer_draw_step_ms = 25

    # Deal order: P1(10), D(6), P1(8) => 18, D(9) => 15, then Dealer draws 5 => 20!
    room.deck = Deck(
        cards=[
            _card(Rank.TEN),
            _card(Rank.SIX),
            _card(Rank.EIGHT),
            _card(Rank.NINE),
            _card(Rank.FIVE),
            _card(Rank.TWO),
        ],
        allow_duplicates=True,
    )

    with client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a:
        _drain_until_event(ws_a, "player_connected")

        ws_a.send_json({"type": "start_game"})
        start_msg = _drain_until_event(ws_a, "round_started")
        initial_remaining = start_msg["room"]["deck_remaining"]
        assert initial_remaining == 2  # 6 cards total - 4 dealt (2 player, 2 dealer)

        # Player stands -> enters dealer_thinking stage first
        ws_a.send_json({"type": "player_action", "action": "stand"})
        thinking_msg = _drain_until_event(ws_a, "dealer_thinking")
        assert thinking_msg["room"]["room_status"] == "dealer_thinking"
        assert thinking_msg["room"]["dealer_thinking"] is True
        assert thinking_msg["room"]["game_state"]["phase"] == "dealer_turn"
        assert thinking_msg["room"]["game_state"]["dealer"]["hole_card_revealed"] is False
        assert thinking_msg["room"]["game_state"]["dealer"]["cards"][1]["hidden"] is True
        assert thinking_msg["room"]["game_state"]["players"][0]["hands"][0]["settlement"] is None
        # Deck remaining has NOT consumed the 3rd dealer card yet while dealer is still thinking
        assert thinking_msg["room"]["deck_remaining"] == 2

        # Next event flips the hole card (2 cards showing: 6 + 9 = 15)
        step_msg = _drain_until_event(ws_a, "dealer_step")
        assert step_msg["room"]["dealer_thinking"] is True
        assert step_msg["room"]["game_state"]["dealer"]["hole_card_revealed"] is True
        assert len(step_msg["room"]["game_state"]["dealer"]["cards"]) == 2
        assert step_msg["room"]["game_state"]["dealer"]["total"] == 15

        # Final event reveals 3rd drawn card (5 -> 20) and settles the round
        settled_msg = _drain_until_event(ws_a, "round_settled")
        assert settled_msg["room"]["room_status"] == "settled"
        assert settled_msg["room"]["dealer_thinking"] is False
        assert settled_msg["room"]["game_state"]["phase"] == "settled"
        assert len(settled_msg["room"]["game_state"]["dealer"]["cards"]) == 3
        assert settled_msg["room"]["game_state"]["dealer"]["total"] == 20
        assert settled_msg["room"]["deck_remaining"] == 1
        assert (
            settled_msg["room"]["game_state"]["players"][0]["hands"][0]["settlement"]["outcome"]
            == "loss"
        )
        # 1000 - 50 = 950 after losing $50 wager
        assert settled_msg["room"]["players"][0]["bankroll"] == 950.0


def test_ws_rejects_invalid_token_and_unknown_room() -> None:
    client = TestClient(app)
    alice = client.post("/api/rooms", json={"player_name": "Alice"}).json()
    code = alice["room_code"]

    with client.websocket_connect(f"/api/rooms/{code}/ws?token=invalid-token") as ws_bad:
        msg = ws_bad.receive_json()
        assert msg["type"] == "error"
        assert msg["code"] == "unauthorized"

    with client.websocket_connect("/api/rooms/NOPE99/ws?token=anything") as ws_missing:
        msg = ws_missing.receive_json()
        assert msg["type"] == "error"
        assert msg["code"] == "room_not_found"


def test_avatar_deterministic_default_and_invalid_fallback() -> None:
    client = TestClient(app)

    # Same player name without explicit avatar gets the exact same avatar across rooms
    r1 = client.post("/api/rooms", json={"player_name": "Alice"}).json()
    r2 = client.post("/api/rooms", json={"player_name": "  alice  "}).json()
    a1 = r1["room"]["players"][0]["avatar_id"]
    a2 = r2["room"]["players"][0]["avatar_id"]
    assert a1 == a2
    assert a1 in {"ace_fox", "jade_cat", "amber_owl", "cobalt_shiba", "ruby_rabbit"}

    # Dealer host defaults to dealer_raven
    dealer_room = client.post(
        "/api/rooms",
        json={"player_name": "DealerKim", "host_role": "dealer"},
    ).json()
    assert dealer_room["room"]["players"][0]["avatar_id"] == "dealer_raven"

    # Invalid / non-string / oversized avatar values gracefully fall back without crashing
    code = r1["room_code"]
    bad_join = client.post(
        f"/api/rooms/{code}/join",
        json={"player_name": "Bob", "avatar_id": "invalid_not_real_avatar"},
    )
    assert bad_join.status_code == 200
    assert bad_join.json()["room"]["players"][1]["avatar_id"] in {
        "ace_fox",
        "jade_cat",
        "amber_owl",
        "cobalt_shiba",
        "ruby_rabbit",
    }

    non_str_join = client.post(
        f"/api/rooms/{code}/join",
        json={"player_name": "Charlie", "avatar_id": 12345},
    )
    assert non_str_join.status_code == 200
    assert non_str_join.json()["room"]["players"][2]["avatar_id"] in {
        "ace_fox",
        "jade_cat",
        "amber_owl",
        "cobalt_shiba",
        "ruby_rabbit",
    }


def test_avatar_websocket_sync_and_reconnect_persistence() -> None:
    client = TestClient(app)

    alice = client.post(
        "/api/rooms",
        json={"player_name": "Alice", "avatar_id": "jade_cat", "num_decks": 1},
    ).json()
    code = alice["room_code"]
    bob = client.post(
        f"/api/rooms/{code}/join",
        json={"player_name": "Bob", "avatar_id": "cobalt_shiba"},
    ).json()

    room = room_store.get(code)
    assert room is not None
    room.dealer_thinking_delay_ms = 40
    room.dealer_draw_step_ms = 20
    # Deal: P1(10+6=16), P2(9+8=17), Dealer(7+K=17)
    room.deck = Deck(
        cards=[
            _card(Rank.TEN),
            _card(Rank.NINE),
            _card(Rank.SEVEN),
            _card(Rank.SIX),
            _card(Rank.EIGHT),
            _card(Rank.KING),
            _card(Rank.TWO),
        ],
        allow_duplicates=True,
    )

    with client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a:
        _drain_until_event(ws_a, "player_connected")

        with client.websocket_connect(f"/api/rooms/{code}/ws?token={bob['player_token']}") as ws_b:
            joined_b = _drain_until_event(ws_b, "player_connected")
            _drain_until_event(ws_a, "player_connected")

            roster_b = {p["player_id"]: p["avatar_id"] for p in joined_b["room"]["players"]}
            assert roster_b == {"player_1": "jade_cat", "player_2": "cobalt_shiba"}

            # Live avatar update via WS broadcasts to both clients
            ws_b.send_json({"type": "set_avatar", "avatar_id": "ruby_rabbit"})
            upd_b = _drain_until_event(ws_b, "avatar_updated")
            upd_a = _drain_until_event(ws_a, "avatar_updated")
            assert {p["player_id"]: p["avatar_id"] for p in upd_b["room"]["players"]}["player_2"] == "ruby_rabbit"
            assert {p["player_id"]: p["avatar_id"] for p in upd_a["room"]["players"]}["player_2"] == "ruby_rabbit"

            # Invalid WS avatar update safely falls back to Bob's deterministic default
            ws_b.send_json({"type": "set_avatar", "avatar_id": {"malicious": True}})
            fb_b = _drain_until_event(ws_b, "avatar_updated")
            bob_fallback = {p["player_id"]: p["avatar_id"] for p in fb_b["room"]["players"]}["player_2"]
            assert bob_fallback in {"ace_fox", "jade_cat", "amber_owl", "cobalt_shiba", "ruby_rabbit"}

            # Set back to ruby_rabbit before starting round and checking reconnect persistence
            ws_b.send_json({"type": "set_avatar", "avatar_id": "ruby_rabbit"})
            _drain_until_event(ws_b, "avatar_updated")
            _drain_until_event(ws_a, "avatar_updated")

            # Start round -> active_player_id starts at player_1
            ws_a.send_json({"type": "start_game"})
            s_a = _drain_until_event(ws_a, "round_started")
            _drain_until_event(ws_b, "round_started")
            assert s_a["room"]["game_state"]["active_player_id"] == "player_1"

            # Alice stands -> active_player_id moves to player_2
            ws_a.send_json({"type": "player_action", "action": "stand"})
            t_a = _drain_until_event(ws_a, "action_performed")
            _drain_until_event(ws_b, "action_performed")
            assert t_a["room"]["game_state"]["active_player_id"] == "player_2"

        # Bob disconnects and reconnects mid-turn -> avatar remains ruby_rabbit
        _drain_until_event(ws_a, "player_disconnected")
        with client.websocket_connect(f"/api/rooms/{code}/ws?token={bob['player_token']}") as ws_b2:
            rec_b = _drain_until_event(ws_b2, "player_reconnected")
            _drain_until_event(ws_a, "player_reconnected")
            assert rec_b["room"]["game_state"]["active_player_id"] == "player_2"
            assert {p["player_id"]: p["avatar_id"] for p in rec_b["room"]["players"]}["player_2"] == "ruby_rabbit"

            # Bob stands -> enters dealer_thinking with active_player_id == None (Dealer spotlight!)
            ws_b2.send_json({"type": "player_action", "action": "stand"})
            dt_b = _drain_until_event(ws_b2, "dealer_thinking")
            assert dt_b["room"]["room_status"] == "dealer_thinking"
            assert dt_b["room"]["game_state"]["phase"] == "dealer_turn"
            assert dt_b["room"]["game_state"]["active_player_id"] is None
            _drain_until_event(ws_b2, "round_settled")


def test_first_round_natural_blackjack_uses_staged_reveal_before_settling() -> None:
    client = TestClient(app)

    # Case 1: Dealer dealt Natural Blackjack on Round 1 (P: 10+6=16, D: A+K=21)
    alice = client.post(
        "/api/rooms",
        json={"player_name": "Alice", "initial_bankroll": 1000, "initial_bet": 50, "num_decks": 1},
    ).json()
    code = alice["room_code"]
    room = room_store.get(code)
    assert room is not None
    room.dealer_thinking_delay_ms = 40
    room.dealer_draw_step_ms = 20
    room.deck = Deck(
        cards=[
            _card(Rank.TEN),
            _card(Rank.ACE),
            _card(Rank.SIX),
            _card(Rank.KING),
            _card(Rank.TWO),
        ],
        allow_duplicates=True,
    )

    with client.websocket_connect(f"/api/rooms/{code}/ws?token={alice['player_token']}") as ws_a:
        _drain_until_event(ws_a, "player_connected")

        ws_a.send_json({"type": "start_game"})
        start_msg = _drain_until_event(ws_a, "round_started")
        assert start_msg["room"]["room_status"] == "dealer_thinking"
        assert start_msg["room"]["dealer_thinking"] is True
        assert start_msg["room"]["game_state"]["dealer"]["hole_card_revealed"] is False
        assert start_msg["room"]["game_state"]["players"][0]["hands"][0]["settlement"] is None
        assert start_msg["room"]["players"][0]["bankroll"] == 950.0

        settled_msg = _drain_until_event(ws_a, "round_settled")
        assert settled_msg["room"]["room_status"] == "settled"
        assert settled_msg["room"]["game_state"]["dealer"]["hole_card_revealed"] is True
        assert settled_msg["room"]["game_state"]["dealer"]["is_natural_blackjack"] is True
        assert settled_msg["room"]["game_state"]["players"][0]["hands"][0]["settlement"]["outcome"] == "loss"
        assert settled_msg["room"]["players"][0]["bankroll"] == 950.0

    # Case 2: Player dealt Natural Blackjack on Round 1 (P: A+Q=21, D: 8+9=17)
    bob = client.post(
        "/api/rooms",
        json={"player_name": "Bob", "initial_bankroll": 1000, "initial_bet": 100, "num_decks": 1},
    ).json()
    code2 = bob["room_code"]
    room2 = room_store.get(code2)
    assert room2 is not None
    room2.dealer_thinking_delay_ms = 40
    room2.dealer_draw_step_ms = 20
    room2.deck = Deck(
        cards=[
            _card(Rank.ACE),
            _card(Rank.EIGHT),
            _card(Rank.QUEEN),
            _card(Rank.NINE),
            _card(Rank.THREE),
        ],
        allow_duplicates=True,
    )

    with client.websocket_connect(f"/api/rooms/{code2}/ws?token={bob['player_token']}") as ws_b:
        _drain_until_event(ws_b, "player_connected")

        ws_b.send_json({"type": "start_game"})
        start_msg2 = _drain_until_event(ws_b, "round_started")
        assert start_msg2["room"]["room_status"] == "dealer_thinking"
        assert start_msg2["room"]["game_state"]["dealer"]["hole_card_revealed"] is False
        assert start_msg2["room"]["game_state"]["players"][0]["hands"][0]["settlement"] is None
        # Wager deducted, 3:2 payout not credited until reveal finishes
        assert start_msg2["room"]["players"][0]["bankroll"] == 900.0

        settled_msg2 = _drain_until_event(ws_b, "round_settled")
        assert settled_msg2["room"]["room_status"] == "settled"
        assert settled_msg2["room"]["game_state"]["dealer"]["hole_card_revealed"] is True
        assert (
            settled_msg2["room"]["game_state"]["players"][0]["hands"][0]["settlement"]["outcome"]
            == "natural_blackjack"
        )
        # 1000 - 100 + 250 = 1150
        assert settled_msg2["room"]["players"][0]["bankroll"] == 1150.0


