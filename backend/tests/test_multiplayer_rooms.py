"""Tests for multiplayer Blackjack rooms, WebSocket sync, turn authority, and reconnects."""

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


def _drain_until_event(ws, expected_event: str, max_reads: int = 8) -> dict:
    for _ in range(max_reads):
        msg = ws.receive_json()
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
    assert len(created["room"]["players"]) == 1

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
