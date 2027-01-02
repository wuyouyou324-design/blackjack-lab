"""In-memory multiplayer room management and authoritative WebSocket synchronization."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hmac
import json
import math
import secrets
from threading import Lock
from typing import Any, Literal

_MAX_WS_MESSAGE_BYTES = 65536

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

from app.api.schemas import (
    CardViewSchema,
    PublicDealerViewSchema,
    PublicGameStateSchema,
    PublicHandViewSchema,
    PublicPlayerViewSchema,
)
from app.engine.cards import Card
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
from app.engine.hand import Hand

MAX_PLAYERS_PER_ROOM = 6
MAX_ROOMS = 200
DEFAULT_PLAYER_BANKROLL = 1000.0
DEFAULT_DEALER_THINKING_DELAY_MS = 1100
DEFAULT_DEALER_DRAW_STEP_MS = 550
ROOM_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ROOM_CODE_LENGTH = 6

RoomRole = Literal["player", "dealer"]
RoomStatusType = Literal["waiting", "in_round", "dealer_thinking", "settled"]

PLAYER_AVATAR_IDS: tuple[str, ...] = (
    "ace_fox",
    "jade_cat",
    "amber_owl",
    "cobalt_shiba",
    "ruby_rabbit",
)
DEALER_AVATAR_ID = "dealer_raven"
DEFAULT_AVATAR_ID = "ace_fox"
ALLOWED_AVATAR_IDS: frozenset[str] = frozenset((*PLAYER_AVATAR_IDS, DEALER_AVATAR_ID))


def default_avatar_for_name(name: str, role: RoomRole = "player") -> str:
    """Deterministically assign a default avatar ID bound to player name and role."""
    if role == "dealer":
        return DEALER_AVATAR_ID
    normalized = name.strip().lower()
    if not normalized:
        return DEFAULT_AVATAR_ID
    # FNV-1a 32-bit over UTF-8 bytes (matches frontend getDefaultAvatarForName bit-for-bit)
    h = 2166136261
    for byte in normalized.encode("utf-8"):
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return PLAYER_AVATAR_IDS[h % len(PLAYER_AVATAR_IDS)]


def sanitize_avatar_id(raw: Any, *, name: str, role: RoomRole = "player") -> str:
    """Return a validated avatar ID or gracefully fall back to the deterministic default."""
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in ALLOWED_AVATAR_IDS:
            return cleaned
    return default_avatar_for_name(name, role)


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
    host_role: RoomRole = "player"
    avatar_id: str | None = None
    initial_bankroll: float = Field(default=DEFAULT_PLAYER_BANKROLL, gt=0.0, le=1000000.0)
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

    @field_validator("avatar_id", mode="before")
    @classmethod
    def normalize_optional_avatar(cls, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        cleaned = value.strip().lower()
        return cleaned if cleaned in ALLOWED_AVATAR_IDS else None


class JoinRoomRequest(BaseModel):
    """Request payload for joining an existing multiplayer room."""

    player_name: str = Field(min_length=1, max_length=32)
    avatar_id: str | None = None
    initial_bankroll: float = Field(default=DEFAULT_PLAYER_BANKROLL, gt=0.0, le=1000000.0)
    initial_bet: float = Field(default=50.0, gt=0.0, le=100000.0)

    @field_validator("player_name")
    @classmethod
    def clean_player_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Player name must be non-empty.")
        return cleaned

    @field_validator("avatar_id", mode="before")
    @classmethod
    def normalize_optional_avatar(cls, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        cleaned = value.strip().lower()
        return cleaned if cleaned in ALLOWED_AVATAR_IDS else None


class RoomPlayerPublicSchema(BaseModel):
    """Public-safe seat metadata for a player or dealer-host in a multiplayer room."""

    player_id: str
    player_name: str
    role: RoomRole = "player"
    avatar_id: str = DEFAULT_AVATAR_ID
    is_host: bool
    connected: bool
    bet: float
    bankroll: float
    starting_bankroll: float
    net_profit: float


class RoomSnapshotSchema(BaseModel):
    """Complete public room + personalized game state snapshot."""

    room_code: str
    host_player_id: str
    host_role: RoomRole = "player"
    my_player_id: str | None = None
    max_players: int = MAX_PLAYERS_PER_ROOM
    round_number: int = 0
    room_status: RoomStatusType
    dealer_thinking: bool = False
    config: RoomConfigSchema
    players: list[RoomPlayerPublicSchema]
    game_state: PublicGameStateSchema | None = None
    deck_remaining: int
    total_deck_cards: int
    needs_reshuffle: bool = False


class RoomJoinResponse(BaseModel):
    """Response returned when creating or joining a multiplayer room."""

    room_code: str
    player_id: str
    player_token: str
    room: RoomSnapshotSchema


@dataclass(slots=True)
class RoomPlayer:
    """Internal server representation of a seated participant."""

    player_id: str
    player_name: str
    token: str
    is_host: bool
    role: RoomRole = "player"
    avatar_id: str = DEFAULT_AVATAR_ID
    connected: bool = False
    bet: float = 50.0
    bankroll: float = DEFAULT_PLAYER_BANKROLL
    starting_bankroll: float = DEFAULT_PLAYER_BANKROLL
    net_profit: float = 0.0

    def to_public(self) -> RoomPlayerPublicSchema:
        return RoomPlayerPublicSchema(
            player_id=self.player_id,
            player_name=self.player_name,
            role=self.role,
            avatar_id=sanitize_avatar_id(self.avatar_id, name=self.player_name, role=self.role),
            is_host=self.is_host,
            connected=self.connected,
            bet=self.bet,
            bankroll=round(self.bankroll, 2),
            starting_bankroll=round(self.starting_bankroll, 2),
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
    host_role: RoomRole = "player"
    game: BlackjackGame | None = None
    round_number: int = 0
    last_settled_round: int = 0
    roster_changed: bool = True
    next_seat_seq: int = 1
    dealer_thinking: bool = False
    dealer_revealed_cards: int = 0
    dealer_thinking_delay_ms: int = DEFAULT_DEALER_THINKING_DELAY_MS
    dealer_draw_step_ms: int = DEFAULT_DEALER_DRAW_STEP_MS
    dealer_task: asyncio.Task[None] | None = None
    active_connections: dict[str, WebSocket] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def resolve_token(self, token: str) -> RoomPlayer | None:
        """Constant-time lookup returning the participant bound to `token`, or None."""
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

    def betting_players(self) -> list[RoomPlayer]:
        return [p for p in self.players if p.role == "player"]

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
        if self.dealer_thinking:
            return True
        return self.game is not None and self.game.phase in (
            GamePhase.PLAYER_TURN,
            GamePhase.DEALER_TURN,
        )

    def room_status(self) -> RoomStatusType:
        if self.dealer_thinking:
            return "dealer_thinking"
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
            if seat is None or seat.role != "player":
                continue
            round_payout = sum(
                h.settlement.payout for h in pv.hands if h.settlement is not None
            )
            round_net = sum(
                h.settlement.net_profit for h in pv.hands if h.settlement is not None
            )
            seat.bankroll = round(seat.bankroll + round_payout, 2)
            seat.net_profit = round(seat.net_profit + round_net, 2)
        self.last_settled_round = self.round_number

    def _build_dealer_thinking_game_state(
        self,
        raw_state: PublicGameStateSchema,
    ) -> PublicGameStateSchema:
        """Project a mid-turn Dealer view during the AI thinking / draw reveal window."""
        full_dealer_cards = raw_state.dealer.cards
        revealed_n = max(1, min(self.dealer_revealed_cards, len(full_dealer_cards)))

        if revealed_n == 1:
            upcard_view = (
                full_dealer_cards[0]
                if full_dealer_cards
                else CardViewSchema(hidden=True, rank=None, suit=None)
            )
            projected_dealer = PublicDealerViewSchema(
                cards=[upcard_view, CardViewSchema(hidden=True, rank=None, suit=None)],
                hole_card_revealed=False,
                visible_total=raw_state.dealer.visible_total,
                total=None,
                is_soft=None,
                is_bust=None,
                is_natural_blackjack=None,
            )
        else:
            shown_cards = list(full_dealer_cards[:revealed_n])
            visible_cards = [
                Card(rank=c.rank, suit=c.suit)
                for c in shown_cards
                if not c.hidden and c.rank is not None and c.suit is not None
            ]
            partial_hand = Hand(visible_cards)
            partial_total, partial_soft = partial_hand.evaluate()
            projected_dealer = PublicDealerViewSchema(
                cards=shown_cards,
                hole_card_revealed=True,
                visible_total=partial_total,
                total=partial_total,
                is_soft=partial_soft,
                is_bust=partial_hand.is_bust,
                is_natural_blackjack=partial_hand.is_natural_blackjack,
            )

        hidden_drawn_count = max(0, len(full_dealer_cards) - max(2, revealed_n))
        sanitized_players = [
            PublicPlayerViewSchema(
                player_id=pv.player_id,
                hands=[
                    PublicHandViewSchema(
                        cards=hv.cards,
                        bet=hv.bet,
                        is_split_hand=hv.is_split_hand,
                        is_split_aces=hv.is_split_aces,
                        is_doubled=hv.is_doubled,
                        is_stood=hv.is_stood,
                        total=hv.total,
                        is_soft=hv.is_soft,
                        is_bust=hv.is_bust,
                        is_natural_blackjack=hv.is_natural_blackjack,
                        settlement=None,
                    )
                    for hv in pv.hands
                ],
            )
            for pv in raw_state.players
        ]

        return PublicGameStateSchema(
            phase=GamePhase.DEALER_TURN,
            deal_mode=raw_state.deal_mode,
            viewer_id=raw_state.viewer_id,
            active_player_id=None,
            active_hand_index=None,
            players=sanitized_players,
            dealer=projected_dealer,
            deck_remaining=raw_state.deck_remaining + hidden_drawn_count,
            num_decks=raw_state.num_decks,
            needs_reshuffle=raw_state.needs_reshuffle,
            running_count=raw_state.running_count,
            true_count=raw_state.true_count,
        )

    def build_snapshot(self, viewer_id: str | None = None) -> RoomSnapshotSchema:
        game_state_schema: PublicGameStateSchema | None = None
        total_deck_cards = (
            self.deck.total_cards
            if isinstance(self.deck, Shoe)
            else 52 * max(1, self.config.num_decks)
        )
        if self.game is not None:
            safe_viewer = viewer_id if (viewer_id and viewer_id in self.game.player_ids) else None
            state_dict = self.game.get_public_state(viewer_id=safe_viewer).to_dict()
            game_state_schema = PublicGameStateSchema(**state_dict)
            if self.dealer_thinking:
                game_state_schema = self._build_dealer_thinking_game_state(game_state_schema)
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
            host_role=self.host_role,
            my_player_id=viewer_id,
            max_players=MAX_PLAYERS_PER_ROOM,
            round_number=self.round_number,
            room_status=self.room_status(),
            dealer_thinking=self.dealer_thinking,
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
            total_deck_cards=total_deck_cards,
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
        host_role: RoomRole,
        avatar_id: str | None = None,
        initial_bankroll: float,
        initial_bet: float,
        config: GameConfig,
    ) -> tuple[MultiplayerRoom, RoomPlayer]:
        with self._lock:
            if len(self._order) >= self._max_rooms:
                oldest = self._order.pop(0)
                old_room = self._rooms.pop(oldest, None)
                if old_room and old_room.dealer_task and not old_room.dealer_task.done():
                    old_room.dealer_task.cancel()

            room_code = self._generate_code()
            deck = _build_deck_for_config(config)
            is_dealer_host = host_role == "dealer"
            resolved_avatar = sanitize_avatar_id(avatar_id, name=host_name, role=host_role)
            host_player = RoomPlayer(
                player_id="dealer_host" if is_dealer_host else "player_1",
                player_name=host_name,
                role=host_role,
                avatar_id=resolved_avatar,
                token=secrets.token_urlsafe(24),
                is_host=True,
                connected=False,
                bet=0.0 if is_dealer_host else float(min(initial_bet, initial_bankroll)),
                bankroll=0.0 if is_dealer_host else float(initial_bankroll),
                starting_bankroll=0.0 if is_dealer_host else float(initial_bankroll),
            )
            room = MultiplayerRoom(
                room_code=room_code,
                config=config,
                deck=deck,
                players=[host_player],
                host_player_id=host_player.player_id,
                host_role=host_role,
                next_seat_seq=1 if is_dealer_host else 2,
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
            removed = self._rooms.pop(normalized, None)
            if removed and removed.dealer_task and not removed.dealer_task.done():
                removed.dealer_task.cancel()
            if normalized in self._order:
                self._order.remove(normalized)

    def clear(self) -> None:
        with self._lock:
            for room in self._rooms.values():
                if room.dealer_task and not room.dealer_task.done():
                    room.dealer_task.cancel()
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
    """Broadcast personalized RoomSnapshot payloads to all connected participants."""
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


async def _run_dealer_reveal_sequence(room: MultiplayerRoom) -> None:
    """Pause naturally for AI Dealer thinking, reveal cards step-by-step, then settle."""
    try:
        await asyncio.sleep(max(0.0, room.dealer_thinking_delay_ms / 1000.0))

        async with room.lock:
            if not room.dealer_thinking or room.game is None:
                return
            total_dealer_cards = len(room.game._dealer.hand.cards)
            if total_dealer_cards <= 2:
                room.dealer_thinking = False
                room.dealer_revealed_cards = total_dealer_cards
                room.record_settlement_if_needed()
                await _broadcast_room_state(room, event="round_settled")
                return

            room.dealer_revealed_cards = 2
            await _broadcast_room_state(room, event="dealer_step")

        for next_count in range(3, total_dealer_cards + 1):
            await asyncio.sleep(max(0.0, room.dealer_draw_step_ms / 1000.0))
            async with room.lock:
                if not room.dealer_thinking or room.game is None:
                    return
                if next_count < total_dealer_cards:
                    room.dealer_revealed_cards = next_count
                    await _broadcast_room_state(room, event="dealer_step")
                else:
                    room.dealer_thinking = False
                    room.dealer_revealed_cards = total_dealer_cards
                    room.record_settlement_if_needed()
                    await _broadcast_room_state(room, event="round_settled")
                    return
    except asyncio.CancelledError:
        return


@router.post("/rooms", response_model=RoomJoinResponse, status_code=status.HTTP_201_CREATED)
async def create_multiplayer_room(payload: CreateRoomRequest) -> RoomJoinResponse:
    """Create a new multiplayer Blackjack room as either Player or Dealer host."""
    if payload.host_role == "player" and payload.initial_bet > payload.initial_bankroll:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Initial bet cannot exceed starting bankroll.",
        )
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
        host_role=payload.host_role,
        avatar_id=payload.avatar_id,
        initial_bankroll=payload.initial_bankroll,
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
    """Join an existing multiplayer room as a seated player."""
    if payload.initial_bet > payload.initial_bankroll:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Initial bet cannot exceed starting bankroll.",
        )
    room = _get_room_or_404(room_code)
    async with room.lock:
        if room.is_round_active():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot join while a round is in progress. Wait until the round finishes.",
            )
        if len(room.betting_players()) >= MAX_PLAYERS_PER_ROOM:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Room '{room.room_code}' is full (maximum {MAX_PLAYERS_PER_ROOM} players).",
            )
        if room.has_name(payload.player_name):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Player name '{payload.player_name}' is already taken in this room.",
            )

        resolved_avatar = sanitize_avatar_id(
            payload.avatar_id,
            name=payload.player_name,
            role="player",
        )
        player = RoomPlayer(
            player_id=room.allocate_player_id(),
            player_name=payload.player_name,
            role="player",
            avatar_id=resolved_avatar,
            token=secrets.token_urlsafe(24),
            is_host=False,
            connected=False,
            bet=float(payload.initial_bet),
            bankroll=float(payload.initial_bankroll),
            starting_bankroll=float(payload.initial_bankroll),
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
    """Validate bankrolls & bets, deduct initial wagers, and start round via BlackjackGame."""
    if room.is_round_active():
        raise GameStateError("A round is already in progress.")

    betting_seats = room.betting_players()
    if not betting_seats:
        raise InvalidPlayerError("At least one player must join before starting the round.")

    for p in betting_seats:
        if p.bet <= 0:
            raise InvalidBetError(f"Player '{p.player_name}' must place a positive bet.")
        if p.bet > p.bankroll:
            raise InvalidBetError(
                f"Player '{p.player_name}' has insufficient bankroll (${p.bankroll:.0f}) for bet (${p.bet:.0f})."
            )

    if room.game is None or room.roster_changed:
        room.game = BlackjackGame(
            player_ids=[p.player_id for p in betting_seats],
            deck=room.deck,
            config=room.config,
        )
        room.roster_changed = False

    bets = {p.player_id: p.bet for p in betting_seats}
    room.game.start_round(bets)
    room.round_number += 1

    # Deduct wagers only after start_round succeeds
    for p in betting_seats:
        p.bankroll = round(p.bankroll - p.bet, 2)

    room.dealer_thinking = False
    room.dealer_revealed_cards = 0
    if room.game.phase is GamePhase.SETTLED and room.dealer_thinking_delay_ms <= 0:
        room.record_settlement_if_needed()


def _reset_room_shoe(room: MultiplayerRoom) -> None:
    """Reset the room's deck/shoe between rounds (host-only)."""
    if room.is_round_active():
        raise GameStateError("Cannot reshuffle the shoe while a round is in progress.")
    room.deck = _build_deck_for_config(room.config)
    room.game = None
    room.roster_changed = True


def _leave_room_seat(room: MultiplayerRoom, player_id: str) -> bool:
    """Remove a participant between rounds and transfer host if needed. Returns True if empty."""
    if room.is_round_active():
        raise GameStateError("Cannot leave the seat while a round is in progress.")
    seat = room.get_player(player_id)
    if seat is None:
        return len(room.players) == 0

    was_player = seat.role == "player"
    room.players = [p for p in room.players if p.player_id != player_id]
    room.active_connections.pop(player_id, None)
    if was_player:
        room.roster_changed = True

    if not room.players:
        return True

    if room.host_player_id == player_id:
        new_host = next((p for p in room.players if p.connected), room.players[0])
        for p in room.players:
            p.is_host = p.player_id == new_host.player_id
        room.host_player_id = new_host.player_id
        room.host_role = new_host.role

    return False


def _get_active_hand_bet(game: BlackjackGame, player_id: str) -> float:
    idx = game.active_hand_index
    if idx is None:
        return 0.0
    pub = game.get_public_state(viewer_id=player_id)
    for pv in pub.players:
        if pv.player_id == player_id and idx < len(pv.hands):
            return float(pv.hands[idx].bet)
    return 0.0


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
            raw_text = await websocket.receive_text()
            if len(raw_text.encode("utf-8")) > _MAX_WS_MESSAGE_BYTES:
                await _send_ws_error(
                    websocket,
                    code="invalid_message",
                    message="WebSocket payload exceeds maximum allowed size.",
                )
                continue
            try:
                raw_msg = json.loads(raw_text)
            except (ValueError, TypeError):
                await _send_ws_error(
                    websocket,
                    code="invalid_message",
                    message="WebSocket payload must be valid JSON.",
                )
                continue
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

                if msg_type == "set_avatar":
                    seat.avatar_id = sanitize_avatar_id(
                        raw_msg.get("avatar_id"),
                        name=seat.player_name,
                        role=seat.role,
                    )
                    await _broadcast_room_state(
                        room,
                        event="avatar_updated",
                        actor_player_id=player_id,
                    )
                    continue

                if msg_type == "set_bet":
                    if seat.role != "player":
                        await _send_ws_error(
                            websocket,
                            code="invalid_role",
                            message="Dealer role does not place player bets.",
                        )
                        continue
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
                    bet_val = round(float(raw_bet), 2)
                    if bet_val > seat.bankroll:
                        await _send_ws_error(
                            websocket,
                            code="insufficient_bankroll",
                            message=f"Bet (${bet_val:.0f}) exceeds your current bankroll (${seat.bankroll:.0f}).",
                        )
                        continue
                    seat.bet = bet_val
                    await _broadcast_room_state(
                        room,
                        event="bet_updated",
                        actor_player_id=player_id,
                    )
                    continue

                if msg_type == "reset_bankroll":
                    if seat.role != "player":
                        await _send_ws_error(
                            websocket,
                            code="invalid_role",
                            message="Dealer role does not hold a player bankroll.",
                        )
                        continue
                    if room.is_round_active():
                        await _send_ws_error(
                            websocket,
                            code="invalid_phase",
                            message="Cannot reset bankroll while a round is in progress.",
                        )
                        continue
                    raw_amount = raw_msg.get("amount", DEFAULT_PLAYER_BANKROLL)
                    if (
                        isinstance(raw_amount, bool)
                        or not isinstance(raw_amount, (int, float))
                        or not math.isfinite(float(raw_amount))
                        or float(raw_amount) <= 0
                        or float(raw_amount) > 1000000.0
                    ):
                        await _send_ws_error(
                            websocket,
                            code="invalid_bankroll",
                            message="Bankroll amount must be positive and up to 1,000,000.",
                        )
                        continue
                    new_bankroll = round(float(raw_amount), 2)
                    seat.bankroll = new_bankroll
                    seat.starting_bankroll = new_bankroll
                    if seat.bet > seat.bankroll or seat.bet <= 0:
                        seat.bet = min(50.0, seat.bankroll)
                    await _broadcast_room_state(
                        room,
                        event="bankroll_reset",
                        actor_player_id=player_id,
                    )
                    continue

                if msg_type in ("start_game", "start_round"):
                    if player_id != room.host_player_id:
                        await _send_ws_error(
                            websocket,
                            code="forbidden",
                            message="Only the room host / dealer can start the game or deal the next round.",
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

                    if (
                        room.game is not None
                        and room.game.phase is GamePhase.SETTLED
                        and room.dealer_thinking_delay_ms > 0
                    ):
                        room.dealer_thinking = True
                        room.dealer_revealed_cards = 1
                        await _broadcast_room_state(
                            room,
                            event="round_started",
                            actor_player_id=player_id,
                        )
                        if room.dealer_task and not room.dealer_task.done():
                            room.dealer_task.cancel()
                        room.dealer_task = asyncio.create_task(_run_dealer_reveal_sequence(room))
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
                            message="Only the room host / dealer can reshuffle the shoe.",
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
                    if seat.role != "player":
                        await _send_ws_error(
                            websocket,
                            code="invalid_role",
                            message="Dealer role cannot perform player card actions.",
                        )
                        continue
                    if room.dealer_thinking or room.game is None or room.game.phase is not GamePhase.PLAYER_TURN:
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
                    if not isinstance(raw_action, str):
                        await _send_ws_error(
                            websocket,
                            code="invalid_action",
                            message="Action must be a string.",
                        )
                        continue
                    try:
                        action = PlayerAction(raw_action)
                    except ValueError:
                        await _send_ws_error(
                            websocket,
                            code="invalid_action",
                            message=f"Unsupported action '{raw_action}'.",
                        )
                        continue

                    extra_wager = 0.0
                    if action in (PlayerAction.DOUBLE_DOWN, PlayerAction.SPLIT):
                        extra_wager = _get_active_hand_bet(room.game, player_id)
                        if seat.bankroll < extra_wager:
                            await _send_ws_error(
                                websocket,
                                code="insufficient_bankroll",
                                message=f"Insufficient bankroll (${seat.bankroll:.0f}) for {action.value} (${extra_wager:.0f}).",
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

                    if extra_wager > 0:
                        seat.bankroll = round(seat.bankroll - extra_wager, 2)

                    if room.game.phase is GamePhase.SETTLED:
                        if room.dealer_thinking_delay_ms > 0:
                            room.dealer_thinking = True
                            room.dealer_revealed_cards = 1
                            await _broadcast_room_state(
                                room,
                                event="dealer_thinking",
                                actor_player_id=player_id,
                                detail=action.value,
                            )
                            if room.dealer_task and not room.dealer_task.done():
                                room.dealer_task.cancel()
                            room.dealer_task = asyncio.create_task(_run_dealer_reveal_sequence(room))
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
