"""In-memory multiplayer room management and authoritative WebSocket synchronization."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hmac
import math
import secrets
from threading import Lock
from typing import Any, Literal

from fastapi import (
    APIRouter,
    Header,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from pydantic import BaseModel, Field, field_validator

from app.api.schemas import PublicGameStateSchema
from app.engine.deck import Deck, EmptyDeckError, Shoe
from app.engine.enums import DealMode, GamePhase, PlayerAction
from app.engine.game import (
    BlackjackGame,
    GameConfig,
    GameStateError,
    InvalidActionError,
    InvalidBetError,
    InvalidPlayerError,
)

MAX_PLAYERS_PER_ROOM = 6
MAX_ROOMS = 200
ROOM_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ROOM_CODE_LENGTH = 6

router = APIRouter(prefix="/api", tags=["multiplayer-rooms"])


class RoomConfigSchema(BaseModel):
    """Table rules configured for a multiplayer room."""

    deal_mode: DealMode = DealMode.FACE_UP
    num_decks: int = Field(default=6, ge=1, le=8)
    penetration: float = Field(default=0.75, ge=0.25, le=0.95)
    auto_reshuffle_shoe: bool = True
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = Field(default=1.5, ge=1.0, le=2.0)
    allow_double_after_split: bool = True
    split_by_value: bool = True
    dealer_peek_for_blackjack: bool = True


class CreateRoomRequest(BaseModel):
    """Request payload for creating a new multiplayer room."""

    player_name: str = Field(min_length=1, max_length=32)
    initial_bet: float = Field(default=50.0, gt=0.0, le=100000.0)
    deal_mode: DealMode = DealMode.FACE_UP
    num_decks: int = Field(default=6, ge=1, le=8)
    penetration: float = Field(default=0.75, ge=0.25, le=0.95)
    auto_reshuffle_shoe: bool = True
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = Field(default=1.5, ge=1.0, le=2.0)
    allow_double_after_split: bool = True
    split_by_value: bool = True
    dealer_peek_for_blackjack: bool = True

    @field_validator("player_name")
    @classmethod
    def clean_player_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Player name must be non-empty.")
        return cleaned


class JoinRoomRequest(BaseModel):
    """Request payload for joining an existing multiplayer room."""

    player_name: str = Field(min_length=1, max_length=32)
    initial_bet: float = Field(default=50.0, gt=0.0, le=100000.0)

    @field_validator("player_name")
    @classmethod
    def clean_player_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Player name must be non-empty.")
        return cleaned


class RoomPlayerPublicSchema(BaseModel):
    """Public-safe seat metadata for a player in a multiplayer room."""

    player_id: str
    player_name: str
    is_host: bool
    connected: bool
    bet: float
    net_profit: float


class RoomSnapshotSchema(BaseModel):
    """Complete public room + personalized game state snapshot."""

    room_code: str
    host_player_id: str
    my_player_id: str | None = None
    max_players: int = MAX_PLAYERS_PER_ROOM
    round_number: int = 0
    room_status: Literal["waiting", "in_round", "settled"]
    config: RoomConfigSchema
    players: list[RoomPlayerPublicSchema]
    game_state: PublicGameStateSchema | None = None
    deck_remaining: int
    needs_reshuffle: bool = False


class RoomJoinResponse(BaseModel):
    """Response returned when creating or joining a multiplayer room."""

    room_code: str
    player_id: str
    player_token: str
    room: RoomSnapshotSchema


@dataclass(slots=True)
class RoomPlayer:
    """Internal server representation of a seated player."""

    player_id: str
    player_name: str
    token: str
    is_host: bool
    connected: bool = False
    bet: float = 50.0
    net_profit: float = 0.0

    def to_public(self) -> RoomPlayerPublicSchema:
        return RoomPlayerPublicSchema(
            player_id=self.player_id,
            player_name=self.player_name,
            is_host=self.is_host,
            connected=self.connected,
            bet=self.bet,
            net_profit=round(self.net_profit, 2),
        )


def _build_deck_for_config(config: GameConfig) -> Deck:
    if config.num_decks > 1 or config.auto_reshuffle_shoe:
        return Shoe(
            num_decks=config.num_decks,
            penetration=config.penetration,
            auto_shuffle=True,
        )
    return Deck(auto_shuffle=True)


@dataclass
class MultiplayerRoom:
    """Authoritative server-side room wrapping BlackjackGame and WebSocket connections."""

    room_code: str
    config: GameConfig
    deck: Deck
    players: list[RoomPlayer] = field(default_factory=list)
    host_player_id: str = ""
    game: BlackjackGame | None = None
    round_number: int = 0
    last_settled_round: int = 0
    roster_changed: bool = True
    next_seat_seq: int = 1
    active_connections: dict[str, WebSocket] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def resolve_token(self, token: str) -> RoomPlayer | None:
        """Constant-time lookup returning the player bound to `token`, or None."""
        if not token:
            return None
        for player in self.players:
            if hmac.compare_digest(token, player.token):
                return player
        return None

    def get_player(self, player_id: str) -> RoomPlayer | None:
        for player in self.players:
            if player.player_id == player_id:
                return player
        return None

    def has_name(self, player_name: str) -> bool:
        target = player_name.strip().lower()
        return any(p.player_name.strip().lower() == target for p in self.players)

    def allocate_player_id(self) -> str:
        existing = {p.player_id for p in self.players}
        while True:
            candidate = f"player_{self.next_seat_seq}"
            self.next_seat_seq += 1
            if candidate not in existing:
                return candidate

    def is_round_active(self) -> bool:
        return self.game is not None and self.game.phase in (
            GamePhase.PLAYER_TURN,
            GamePhase.DEALER_TURN,
        )

    def room_status(self) -> Literal["waiting", "in_round", "settled"]:
        if self.game is None or self.game.phase is GamePhase.NOT_STARTED:
            return "waiting"
        if self.game.phase is GamePhase.SETTLED:
            return "settled"
        return "in_round"

    def record_settlement_if_needed(self) -> None:
        if (
            self.game is None
            or self.game.phase is not GamePhase.SETTLED
            or self.last_settled_round == self.round_number
        ):
            return
        settled_state = self.game.get_public_state()
        for pv in settled_state.players:
            seat = self.get_player(pv.player_id)
            if seat is None:
                continue
            round_net = sum(
                h.settlement.net_profit for h in pv.hands if h.settlement is not None
            )
            seat.net_profit = round(seat.net_profit + round_net, 2)
        self.last_settled_round = self.round_number

    def build_snapshot(self, viewer_id: str | None = None) -> RoomSnapshotSchema:
        game_state_schema: PublicGameStateSchema | None = None
        if self.game is not None:
            safe_viewer = viewer_id if (viewer_id and viewer_id in self.game.player_ids) else None
            state_dict = self.game.get_public_state(viewer_id=safe_viewer).to_dict()
            game_state_schema = PublicGameStateSchema(**state_dict)
            deck_remaining = game_state_schema.deck_remaining
            needs_reshuffle = game_state_schema.needs_reshuffle
        else:
            deck_remaining = self.deck.remaining
            needs_reshuffle = (
                self.deck.needs_reshuffle
                if isinstance(self.deck, Shoe)
                else self.deck.is_empty
            )

        return RoomSnapshotSchema(
            room_code=self.room_code,
            host_player_id=self.host_player_id,
            my_player_id=viewer_id,
            max_players=MAX_PLAYERS_PER_ROOM,
            round_number=self.round_number,
            room_status=self.room_status(),
            config=RoomConfigSchema(
                deal_mode=self.config.deal_mode,
                num_decks=self.config.num_decks,
                penetration=self.config.penetration,
                auto_reshuffle_shoe=self.config.auto_reshuffle_shoe,
                stand_on_soft_17=self.config.stand_on_soft_17,
                blackjack_payout_ratio=self.config.blackjack_payout_ratio,
                allow_double_after_split=self.config.allow_double_after_split,
                split_by_value=self.config.split_by_value,
                dealer_peek_for_blackjack=self.config.dealer_peek_for_blackjack,
            ),
            players=[p.to_public() for p in self.players],
            game_state=game_state_schema,
            deck_remaining=deck_remaining,
            needs_reshuffle=needs_reshuffle,
        )


class RoomStore:
    """Thread-safe in-memory registry of active multiplayer rooms."""

    def __init__(self, max_rooms: int = MAX_ROOMS) -> None:
        self._rooms: dict[str, MultiplayerRoom] = {}
        self._order: list[str] = []
        self._max_rooms = max_rooms
        self._lock = Lock()

    def _generate_code(self) -> str:
        for _ in range(32):
            code = "".join(secrets.choice(ROOM_CODE_ALPHABET) for _ in range(ROOM_CODE_LENGTH))
            if code not in self._rooms:
                return code
        return secrets.token_hex(4).upper()

    def create_room(
        self,
        *,
        host_name: str,
        initial_bet: float,
        config: GameConfig,
    ) -> tuple[MultiplayerRoom, RoomPlayer]:
        with self._lock:
            if len(self._order) >= self._max_rooms:
                oldest = self._order.pop(0)
                self._rooms.pop(oldest, None)

            room_code = self._generate_code()
            deck = _build_deck_for_config(config)
            host_player = RoomPlayer(
                player_id="player_1",
                player_name=host_name,
                token=secrets.token_urlsafe(24),
                is_host=True,
                connected=False,
                bet=float(initial_bet),
            )
            room = MultiplayerRoom(
                room_code=room_code,
                config=config,
                deck=deck,
                players=[host_player],
                host_player_id=host_player.player_id,
                next_seat_seq=2,
            )
            self._rooms[room_code] = room
            self._order.append(room_code)
            return room, host_player

    def get(self, room_code: str) -> MultiplayerRoom | None:
        normalized = room_code.strip().upper()
        with self._lock:
            return self._rooms.get(normalized)

    def delete(self, room_code: str) -> None:
        normalized = room_code.strip().upper()
        with self._lock:
            self._rooms.pop(normalized, None)
            if normalized in self._order:
                self._order.remove(normalized)

    def clear(self) -> None:
        with self._lock:
            self._rooms.clear()
            self._order.clear()


room_store = RoomStore()


def _extract_optional_bearer(authorization: str | None) -> str | None:
    if authorization is None:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization header must use 'Bearer <token>' format.",
        )
    return parts[1].strip()


def _get_room_or_404(room_code: str) -> MultiplayerRoom:
    room = room_store.get(room_code)
    if room is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Room '{room_code.strip().upper()}' was not found.",
        )
    return room


async def _send_ws_error(
    websocket: WebSocket,
    *,
    code: str,
    message: str,
) -> None:
    try:
        await websocket.send_json(
            {
                "type": "error",
                "code": code,
                "message": message,
            }
        )
    except Exception:
        pass


async def _broadcast_room_state(
    room: MultiplayerRoom,
    *,
    event: str = "state_sync",
    actor_player_id: str | None = None,
    detail: str | None = None,
) -> None:
    """Broadcast personalized RoomSnapshot payloads to all connected players."""
    stale_player_ids: list[str] = []
    for pid, ws in list(room.active_connections.items()):
        snapshot = room.build_snapshot(viewer_id=pid)
        payload: dict[str, Any] = {
            "type": "room_state",
            "event": event,
            "room": snapshot.model_dump(mode="json"),
        }
        if actor_player_id is not None:
            payload["actor_player_id"] = actor_player_id
        if detail is not None:
            payload["detail"] = detail
        try:
            await ws.send_json(payload)
        except Exception:
            stale_player_ids.append(pid)

    for pid in stale_player_ids:
        room.active_connections.pop(pid, None)
        seat = room.get_player(pid)
        if seat is not None:
            seat.connected = False


@router.post("/rooms", response_model=RoomJoinResponse, status_code=status.HTTP_201_CREATED)
async def create_multiplayer_room(payload: CreateRoomRequest) -> RoomJoinResponse:
    """Create a new multiplayer Blackjack room and return the host seat credential."""
    config = GameConfig(
        deal_mode=payload.deal_mode,
        stand_on_soft_17=payload.stand_on_soft_17,
        blackjack_payout_ratio=payload.blackjack_payout_ratio,
        allow_resplit=False,
        allow_double_after_split=payload.allow_double_after_split,
        split_by_value=payload.split_by_value,
        dealer_peek_for_blackjack=payload.dealer_peek_for_blackjack,
        num_decks=payload.num_decks,
        penetration=payload.penetration,
        auto_reshuffle_shoe=payload.auto_reshuffle_shoe,
    )
    room, host_player = room_store.create_room(
        host_name=payload.player_name,
        initial_bet=payload.initial_bet,
        config=config,
    )
    snapshot = room.build_snapshot(viewer_id=host_player.player_id)
    return RoomJoinResponse(
        room_code=room.room_code,
        player_id=host_player.player_id,
        player_token=host_player.token,
        room=snapshot,
    )


@router.post("/rooms/{room_code}/join", response_model=RoomJoinResponse)
async def join_multiplayer_room(
    room_code: str,
    payload: JoinRoomRequest,
) -> RoomJoinResponse:
    """Join an existing multiplayer room by room code and display name."""
    room = _get_room_or_404(room_code)
    async with room.lock:
        if room.is_round_active():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot join while a round is in progress. Wait until the round finishes.",
            )
        if len(room.players) >= MAX_PLAYERS_PER_ROOM:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Room '{room.room_code}' is full (maximum {MAX_PLAYERS_PER_ROOM} players).",
            )
        if room.has_name(payload.player_name):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Player name '{payload.player_name}' is already taken in this room.",
            )

        player = RoomPlayer(
            player_id=room.allocate_player_id(),
            player_name=payload.player_name,
            token=secrets.token_urlsafe(24),
            is_host=False,
            connected=False,
            bet=float(payload.initial_bet),
        )
        room.players.append(player)
        room.roster_changed = True
        await _broadcast_room_state(
            room,
            event="player_joined",
            actor_player_id=player.player_id,
        )
        snapshot = room.build_snapshot(viewer_id=player.player_id)
        return RoomJoinResponse(
            room_code=room.room_code,
            player_id=player.player_id,
            player_token=player.token,
            room=snapshot,
        )


@router.get("/rooms/{room_code}", response_model=RoomSnapshotSchema)
async def get_multiplayer_room(
    room_code: str,
    authorization: str | None = Header(default=None),
) -> RoomSnapshotSchema:
    """Fetch current room snapshot (personalized if authenticated via Bearer token)."""
    room = _get_room_or_404(room_code)
    token = _extract_optional_bearer(authorization)
    async with room.lock:
        viewer_id: str | None = None
        if token is not None:
            seat = room.resolve_token(token)
            if seat is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or expired player token for this room.",
                )
            viewer_id = seat.player_id
        return room.build_snapshot(viewer_id=viewer_id)


def _start_room_round(room: MultiplayerRoom) -> None:
    """Start or deal a new round using the existing BlackjackGame engine."""
    if room.is_round_active():
        raise GameStateError("A round is already in progress.")
    if not room.players:
        raise InvalidPlayerError("At least one player must be seated to start.")

    if room.game is None or room.roster_changed:
        room.game = BlackjackGame(
            player_ids=[p.player_id for p in room.players],
            deck=room.deck,
            config=room.config,
        )
        room.roster_changed = False

    bets = {p.player_id: p.bet for p in room.players}
    room.game.start_round(bets)
    room.round_number += 1
    room.record_settlement_if_needed()


def _reset_room_shoe(room: MultiplayerRoom) -> None:
    """Reset the room's deck/shoe between rounds (host-only)."""
    if room.is_round_active():
        raise GameStateError("Cannot reshuffle the shoe while a round is in progress.")
    room.deck = _build_deck_for_config(room.config)
    room.game = None
    room.roster_changed = True


def _leave_room_seat(room: MultiplayerRoom, player_id: str) -> bool:
    """Remove a player between rounds and transfer host if needed. Returns True if room empty."""
    if room.is_round_active():
        raise GameStateError("Cannot leave the seat while a round is in progress.")
    seat = room.get_player(player_id)
    if seat is None:
        return len(room.players) == 0

    room.players = [p for p in room.players if p.player_id != player_id]
    room.active_connections.pop(player_id, None)
    room.roster_changed = True

    if not room.players:
        return True

    if room.host_player_id == player_id:
        new_host = next((p for p in room.players if p.connected), room.players[0])
        for p in room.players:
            p.is_host = p.player_id == new_host.player_id
        room.host_player_id = new_host.player_id

    return False


@router.websocket("/rooms/{room_code}/ws")
async def multiplayer_room_websocket(
    websocket: WebSocket,
    room_code: str,
    token: str = Query(default=""),
) -> None:
    """Authoritative WebSocket endpoint for real-time multiplayer Blackjack."""
    room = room_store.get(room_code)
    if room is None:
        await websocket.accept()
        await _send_ws_error(
            websocket,
            code="room_not_found",
            message=f"Room '{room_code.strip().upper()}' was not found.",
        )
        await websocket.close(code=4404)
        return

    async with room.lock:
        player = room.resolve_token(token)
        if player is None:
            await websocket.accept()
            await _send_ws_error(
                websocket,
                code="unauthorized",
                message="Invalid or missing player token.",
            )
            await websocket.close(code=4401)
            return

        player_id = player.player_id
        await websocket.accept()

        previous_ws = room.active_connections.get(player_id)
        if previous_ws is not None and previous_ws is not websocket:
            try:
                await previous_ws.close(code=4409, reason="Replaced by new connection")
            except Exception:
                pass

        was_reconnect = not player.connected and room.round_number > 0
        room.active_connections[player_id] = websocket
        player.connected = True

        await _broadcast_room_state(
            room,
            event="player_reconnected" if was_reconnect else "player_connected",
            actor_player_id=player_id,
        )

    try:
        while True:
            raw_msg = await websocket.receive_json()
            if not isinstance(raw_msg, dict):
                await _send_ws_error(
                    websocket,
                    code="invalid_message",
                    message="WebSocket payload must be a JSON object.",
                )
                continue

            msg_type = raw_msg.get("type")
            if not isinstance(msg_type, str):
                await _send_ws_error(
                    websocket,
                    code="invalid_message",
                    message="Message 'type' field is required.",
                )
                continue

            async with room.lock:
                seat = room.get_player(player_id)
                if seat is None:
                    await _send_ws_error(
                        websocket,
                        code="not_seated",
                        message="Player is no longer seated in this room.",
                    )
                    break

                if msg_type in ("ping", "sync"):
                    snapshot = room.build_snapshot(viewer_id=player_id)
                    await websocket.send_json(
                        {
                            "type": "room_state",
                            "event": "sync",
                            "room": snapshot.model_dump(mode="json"),
                        }
                    )
                    continue

                if msg_type == "set_bet":
                    if room.is_round_active():
                        await _send_ws_error(
                            websocket,
                            code="invalid_phase",
                            message="Cannot change bet while a round is in progress.",
                        )
                        continue
                    raw_bet = raw_msg.get("bet")
                    if (
                        isinstance(raw_bet, bool)
                        or not isinstance(raw_bet, (int, float))
                        or not math.isfinite(float(raw_bet))
                        or float(raw_bet) <= 0
                        or float(raw_bet) > 100000.0
                    ):
                        await _send_ws_error(
                            websocket,
                            code="invalid_bet",
                            message="Bet must be a positive number up to 100,000.",
                        )
                        continue
                    seat.bet = round(float(raw_bet), 2)
                    await _broadcast_room_state(
                        room,
                        event="bet_updated",
                        actor_player_id=player_id,
                    )
                    continue

                if msg_type in ("start_game", "start_round"):
                    if player_id != room.host_player_id:
                        await _send_ws_error(
                            websocket,
                            code="forbidden",
                            message="Only the room host can start the game or deal the next round.",
                        )
                        continue
                    try:
                        _start_room_round(room)
                    except (GameStateError, InvalidBetError, InvalidPlayerError, EmptyDeckError) as exc:
                        await _send_ws_error(
                            websocket,
                            code="cannot_start_round",
                            message=str(exc),
                        )
                        continue

                    await _broadcast_room_state(
                        room,
                        event="round_started",
                        actor_player_id=player_id,
                    )
                    continue

                if msg_type == "reset_shoe":
                    if player_id != room.host_player_id:
                        await _send_ws_error(
                            websocket,
                            code="forbidden",
                            message="Only the room host can reshuffle the shoe.",
                        )
                        continue
                    try:
                        _reset_room_shoe(room)
                    except GameStateError as exc:
                        await _send_ws_error(
                            websocket,
                            code="invalid_phase",
                            message=str(exc),
                        )
                        continue
                    await _broadcast_room_state(
                        room,
                        event="shoe_reset",
                        actor_player_id=player_id,
                    )
                    continue

                if msg_type == "player_action":
                    if room.game is None or room.game.phase is not GamePhase.PLAYER_TURN:
                        await _send_ws_error(
                            websocket,
                            code="invalid_phase",
                            message="No round is currently accepting player actions.",
                        )
                        continue
                    if room.game.active_player_id != player_id:
                        await _send_ws_error(
                            websocket,
                            code="not_your_turn",
                            message=f"It is currently {room.game.active_player_id}'s turn.",
                        )
                        continue

                    raw_action = raw_msg.get("action")
                    try:
                        action = PlayerAction(str(raw_action))
                    except ValueError:
                        await _send_ws_error(
                            websocket,
                            code="invalid_action",
                            message=f"Unsupported action '{raw_action}'.",
                        )
                        continue

                    try:
                        room.game.perform_action(action, player_id=player_id)
                    except (InvalidActionError, GameStateError, EmptyDeckError) as exc:
                        await _send_ws_error(
                            websocket,
                            code="action_rejected",
                            message=str(exc),
                        )
                        continue

                    room.record_settlement_if_needed()
                    await _broadcast_room_state(
                        room,
                        event="action_performed",
                        actor_player_id=player_id,
                        detail=action.value,
                    )
                    continue

                if msg_type == "leave_room":
                    try:
                        is_empty = _leave_room_seat(room, player_id)
                    except GameStateError as exc:
                        await _send_ws_error(
                            websocket,
                            code="invalid_phase",
                            message=str(exc),
                        )
                        continue
                    if is_empty:
                        room_store.delete(room.room_code)
                    else:
                        await _broadcast_room_state(
                            room,
                            event="player_left",
                            actor_player_id=player_id,
                        )
                    await websocket.close(code=1000)
                    return

                await _send_ws_error(
                    websocket,
                    code="unknown_message_type",
                    message=f"Unsupported WebSocket event type '{msg_type}'.",
                )

    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        async with room.lock:
            current_ws = room.active_connections.get(player_id)
            if current_ws is websocket:
                room.active_connections.pop(player_id, None)
                seat = room.get_player(player_id)
                if seat is not None and seat.connected:
                    seat.connected = False
                    await _broadcast_room_state(
                        room,
                        event="player_disconnected",
                        actor_player_id=player_id,
                    )
