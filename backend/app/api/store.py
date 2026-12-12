"""In-memory session store and cryptographic capability-token verification."""

from dataclasses import dataclass
import hmac
import secrets
from threading import Lock

from app.engine.game import BlackjackGame


@dataclass(slots=True)
class GameSession:
    """Server-side container pairing a BlackjackGame with per-seat auth tokens."""

    game_id: str
    game: BlackjackGame
    seat_tokens: dict[str, str]

    def resolve_token(self, token: str) -> str | None:
        """Constant-time lookup returning the player_id bound to `token`, or None."""
        for player_id, expected_token in self.seat_tokens.items():
            if hmac.compare_digest(token, expected_token):
                return player_id
        return None


class GameSessionStore:
    """Thread-safe in-memory store for active BlackjackGame sessions."""

    def __init__(self, max_sessions: int = 200) -> None:
        self._sessions: dict[str, GameSession] = {}
        self._order: list[str] = []
        self._max_sessions: int = max_sessions
        self._lock = Lock()

    def create(self, game: BlackjackGame) -> GameSession:
        """Register a new BlackjackGame and mint per-seat capability tokens."""
        game_id = secrets.token_urlsafe(12)
        seat_tokens = {
            pid: secrets.token_urlsafe(24) for pid in game.player_ids
        }
        session = GameSession(game_id=game_id, game=game, seat_tokens=seat_tokens)

        with self._lock:
            if len(self._order) >= self._max_sessions:
                oldest_id = self._order.pop(0)
                self._sessions.pop(oldest_id, None)
            self._sessions[game_id] = session
            self._order.append(game_id)

        return session

    def get(self, game_id: str) -> GameSession | None:
        """Retrieve a session by ID, or None if not found."""
        with self._lock:
            return self._sessions.get(game_id)

    def clear(self) -> None:
        """Clear all stored sessions (intended for testing)."""
        with self._lock:
            self._sessions.clear()
            self._order.clear()


session_store = GameSessionStore()
