"""Gymnasium-compatible Blackjack simulation environment wrapping `BlackjackGame`.

Guarantees:
- Reuses `app.engine.game.BlackjackGame` directly (no duplicate rule implementation).
- Strict information isolation: observations derive exclusively from
  `BlackjackGame.get_public_state(viewer_id=...)` plus settled public history.
- Deterministic RNG isolation via `SeedManager` (never reads/writes global `random`).
- Exact telescoping reward accounting via `RewardTracker`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random

from app.engine.cards import Card
from app.engine.deck import Deck, EmptyDeckError, Shoe
from app.engine.enums import GamePhase, PlayerAction
from app.engine.game import BlackjackGame, GameConfig, InvalidActionError
from app.ml.observations import build_env_observation
from app.ml.rewards import RewardTracker
from app.ml.seeds import SeedManager
from app.ml.state_encoder import StateEncoder
from app.ml.types import (
    ACTION_ORDER,
    ENV_SCHEMA_VERSION,
    INDEX_TO_ACTION,
    EnvConfig,
    EnvObservation,
    EpisodeNotActiveError,
    IllegalEnvActionError,
    MLEnvironmentError,
    ResetResult,
    StepResult,
    TabularStateKey,
)

_MAX_IMMEDIATE_SKIP_ATTEMPTS = 128


def _coerce_action(action: PlayerAction | int | str) -> PlayerAction:
    """Normalize a `PlayerAction`, integer index (0..3), or string name."""
    if isinstance(action, PlayerAction):
        return action
    if isinstance(action, bool):
        raise IllegalEnvActionError(f"Boolean is not a valid action: {action!r}.")
    if isinstance(action, int):
        if action not in INDEX_TO_ACTION:
            raise IllegalEnvActionError(
                f"Action index must be in 0..{len(ACTION_ORDER) - 1}, got {action}."
            )
        return INDEX_TO_ACTION[action]
    if isinstance(action, str):
        try:
            return PlayerAction(action.strip().lower())
        except ValueError as exc:
            raise IllegalEnvActionError(f"Unknown action string: {action!r}.") from exc
    raise IllegalEnvActionError(f"Unsupported action type: {type(action).__name__}.")


class BlackjackEnv:
    """Single-agent Blackjack simulation environment built on top of `BlackjackGame`."""

    def __init__(
        self,
        config: EnvConfig | None = None,
        *,
        seed: int | None = None,
        encoder: StateEncoder | None = None,
    ) -> None:
        self._config: EnvConfig = config if config is not None else EnvConfig()
        self._game_config: GameConfig = self._config.to_game_config()
        self._seed_manager: SeedManager = SeedManager(seed)
        self._encoder: StateEncoder = encoder if encoder is not None else StateEncoder()
        self._rng: random.Random = self._seed_manager.spawn_rng("env", 0)

        self._shoe_generation: int = 0
        self._deck: Deck = self._build_deck(self._rng)
        self._game: BlackjackGame = BlackjackGame(
            player_ids=[self._config.player_id],
            deck=self._deck,
            config=self._game_config,
        )
        self._reward_tracker: RewardTracker = RewardTracker(self._config.initial_bet)

        self._visible_history_cards: list[Card] = []
        self._last_deck_remaining: int = self._deck.remaining
        self._round_number: int = 0
        self._step_count: int = 0
        self._episode_active: bool = False
        self._closed: bool = False
        self._using_custom_deck: bool = False
        self._current_obs: EnvObservation | None = None

    @property
    def config(self) -> EnvConfig:
        return self._config

    @property
    def game_config(self) -> GameConfig:
        return self._game_config

    @property
    def encoder(self) -> StateEncoder:
        return self._encoder

    @property
    def seed(self) -> int:
        return self._seed_manager.master_seed

    @property
    def round_number(self) -> int:
        return self._round_number

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def episode_active(self) -> bool:
        return self._episode_active

    @property
    def env_schema_version(self) -> str:
        return ENV_SCHEMA_VERSION

    def _build_deck(self, rng: random.Random) -> Deck:
        if self._config.num_decks > 1 or self._config.auto_reshuffle_shoe:
            return Shoe(
                num_decks=self._config.num_decks,
                penetration=self._config.penetration,
                rng=rng,
                auto_shuffle=True,
            )
        return Deck(rng=rng, auto_shuffle=True)

    def _ensure_open(self) -> None:
        if self._closed:
            raise EpisodeNotActiveError("BlackjackEnv is closed.")

    def _reseed_and_rebuild_shoe(self, seed: int) -> None:
        self._seed_manager = SeedManager(seed)
        self._shoe_generation = 0
        self._rng = self._seed_manager.spawn_rng("env", self._shoe_generation)
        self._deck = self._build_deck(self._rng)
        self._using_custom_deck = False
        self._game = BlackjackGame(
            player_ids=[self._config.player_id],
            deck=self._deck,
            config=self._game_config,
        )
        self._visible_history_cards.clear()
        self._last_deck_remaining = self._deck.remaining
        self._round_number = 0

    def _record_settled_visible_cards(self) -> None:
        """Record ONLY publicly visible cards from a `SETTLED` round into history."""
        settled = self._game.get_public_state(viewer_id=self._config.player_id)
        if settled.phase is not GamePhase.SETTLED:
            return
        for dcv in settled.dealer.cards:
            if not dcv.hidden and dcv.rank is not None and dcv.suit is not None:
                self._visible_history_cards.append(Card(dcv.rank, dcv.suit))
        for pv in settled.players:
            for hv in pv.hands:
                for cv in hv.cards:
                    if not cv.hidden and cv.rank is not None and cv.suit is not None:
                        self._visible_history_cards.append(Card(cv.rank, cv.suit))

    def _sync_history_on_round_start(self, pre_remaining: int, post_remaining: int) -> bool:
        """Clear visible discard history if the underlying `Shoe` reshuffled during start_round."""
        reshuffled = post_remaining > pre_remaining
        if reshuffled:
            self._visible_history_cards.clear()
        self._last_deck_remaining = post_remaining
        return reshuffled

    def _build_current_observation(self) -> EnvObservation:
        public_state = self._game.get_public_state(viewer_id=self._config.player_id)
        obs = build_env_observation(
            public_state,
            player_id=self._config.player_id,
            config=self._game_config,
            initial_bet=self._reward_tracker.initial_bet,
            round_number=self._round_number,
            step_count=self._step_count,
            visible_history_cards=self._visible_history_cards,
        )
        self._current_obs = obs
        return obs

    def _resolve_bet(self, options: Mapping[str, object] | None) -> float:
        if options is None or "bet" not in options:
            return self._config.initial_bet
        raw_bet = options["bet"]
        if isinstance(raw_bet, bool) or not isinstance(raw_bet, (int, float)):
            raise ValueError(f"options['bet'] must be numeric, got {type(raw_bet).__name__}.")
        bet = float(raw_bet)
        if not math.isfinite(bet) or bet <= 0.0:
            raise ValueError(f"options['bet'] must be finite and > 0, got {bet}.")
        return bet

    def reset(
        self,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> ResetResult:
        """Start a new Blackjack round and return `(observation, info)`.

        Supported `options`:
            - `reshuffle` (bool): Force a full shoe reshuffle and clear visible history.
            - `bet` (float): Override initial bet for this round (positive & finite).
            - `skip_immediate_terminal` (bool): Override config flag for skipping 0-step
              Natural Blackjack / Dealer Peek terminal rounds during training.
            - `custom_cards` (Sequence[Card]): Deterministic test deck (top card first).
        """
        self._ensure_open()

        if seed is not None:
            self._reseed_and_rebuild_shoe(seed)
        elif options and options.get("custom_cards") is not None:
            raw_cards = options["custom_cards"]
            if not isinstance(raw_cards, Sequence) or isinstance(raw_cards, (str, bytes)):
                raise ValueError("options['custom_cards'] must be a sequence of Card instances.")
            allow_dups = self._config.num_decks > 1 or bool(options.get("allow_duplicates", False))
            self._deck = Deck(
                cards=raw_cards,
                rng=self._rng,
                auto_shuffle=False,
                allow_duplicates=allow_dups,
            )
            self._using_custom_deck = True
            self._game = BlackjackGame(
                player_ids=[self._config.player_id],
                deck=self._deck,
                config=self._game_config,
            )
            self._visible_history_cards.clear()
            self._last_deck_remaining = self._deck.remaining
        elif self._using_custom_deck or (options and bool(options.get("reshuffle", False))):
            self._shoe_generation += 1
            self._rng = self._seed_manager.spawn_rng("env", self._shoe_generation)
            self._deck = self._build_deck(self._rng)
            self._using_custom_deck = False
            self._game = BlackjackGame(
                player_ids=[self._config.player_id],
                deck=self._deck,
                config=self._game_config,
            )
            self._visible_history_cards.clear()
            self._last_deck_remaining = self._deck.remaining
        elif self._game.phase not in (GamePhase.NOT_STARTED, GamePhase.SETTLED):
            # Previous episode was truncated mid-round (e.g. max_steps or deck_exhausted).
            # Reshuffle into a clean shoe so BlackjackGame's internal running count stays
            # strictly synchronized with visible_history_cards without reading private fields.
            self._shoe_generation += 1
            self._rng = self._seed_manager.spawn_rng("env", self._shoe_generation)
            self._deck = self._build_deck(self._rng)
            self._game = BlackjackGame(
                player_ids=[self._config.player_id],
                deck=self._deck,
                config=self._game_config,
            )
            self._visible_history_cards.clear()
            self._last_deck_remaining = self._deck.remaining

        bet = self._resolve_bet(options)
        skip_immediate = (
            bool(options["skip_immediate_terminal"])
            if (options is not None and "skip_immediate_terminal" in options)
            else self._config.skip_immediate_terminal
        )

        skipped_rounds = 0
        reshuffled_during_reset = False

        while True:
            self._step_count = 0
            self._reward_tracker.reset(bet)
            pre_rem = self._game.get_public_state().deck_remaining
            try:
                self._game.start_round({self._config.player_id: bet})
            except EmptyDeckError as exc:
                self._episode_active = False
                obs = self._build_current_observation()
                info: dict[str, object] = {
                    "env_schema_version": ENV_SCHEMA_VERSION,
                    "seed": self._seed_manager.master_seed,
                    "round_number": self._round_number,
                    "reshuffled": reshuffled_during_reset,
                    "skipped_immediate_rounds": skipped_rounds,
                    "terminated": False,
                    "truncated": True,
                    "truncated_reason": "deck_exhausted",
                    "error": str(exc),
                    "legal_actions": [],
                    "action_mask": list(obs.action_mask),
                    "reward_breakdown": self._reward_tracker.zero_reward().to_dict(),
                }
                return ResetResult(observation=obs, info=info)

            self._round_number += 1
            post_rem = self._game.get_public_state().deck_remaining
            if self._sync_history_on_round_start(pre_rem, post_rem):
                reshuffled_during_reset = True

            if self._game.phase is GamePhase.SETTLED:
                if skip_immediate and skipped_rounds < _MAX_IMMEDIATE_SKIP_ATTEMPTS:
                    self._record_settled_visible_cards()
                    skipped_rounds += 1
                    continue

                self._episode_active = False
                public_settled = self._game.get_public_state(viewer_id=self._config.player_id)
                reward_breakdown = self._reward_tracker.compute(
                    public_settled, self._config.player_id
                )
                obs = self._build_current_observation()
                self._record_settled_visible_cards()
                info = {
                    "env_schema_version": ENV_SCHEMA_VERSION,
                    "seed": self._seed_manager.master_seed,
                    "round_number": self._round_number,
                    "reshuffled": reshuffled_during_reset,
                    "skipped_immediate_rounds": skipped_rounds,
                    "immediate_terminal": True,
                    "terminated": True,
                    "truncated": False,
                    "legal_actions": [],
                    "action_mask": list(obs.action_mask),
                    "reward_breakdown": reward_breakdown.to_dict(),
                    "settlements": [s.to_dict() for s in reward_breakdown.settlements],
                }
                return ResetResult(observation=obs, info=info)

            self._episode_active = True
            obs = self._build_current_observation()
            info = {
                "env_schema_version": ENV_SCHEMA_VERSION,
                "seed": self._seed_manager.master_seed,
                "round_number": self._round_number,
                "reshuffled": reshuffled_during_reset,
                "skipped_immediate_rounds": skipped_rounds,
                "immediate_terminal": False,
                "terminated": False,
                "truncated": False,
                "legal_actions": [a.value for a in obs.legal_actions],
                "action_mask": list(obs.action_mask),
                "reproducibility": {
                    "master_seed": self._seed_manager.master_seed,
                    "shoe_generation": self._shoe_generation,
                    "config": self._config.to_dict(),
                },
            }
            return ResetResult(observation=obs, info=info)

    def step(self, action: PlayerAction | int | str) -> StepResult:
        """Execute one legal player action and return `(obs, reward, terminated, truncated, info)`."""
        self._ensure_open()
        if not self._episode_active or self._game.phase is not GamePhase.PLAYER_TURN:
            raise EpisodeNotActiveError(
                "No active episode in PLAYER_TURN. Call reset() before calling step()."
            )

        resolved_action = _coerce_action(action)
        legal = self.legal_actions()
        if resolved_action not in legal:
            raise IllegalEnvActionError(
                f"Action '{resolved_action.value}' is illegal. Legal actions: "
                f"{[a.value for a in legal]}."
            )

        try:
            self._game.perform_action(resolved_action, player_id=self._config.player_id)
        except EmptyDeckError as exc:
            self._episode_active = False
            self._last_deck_remaining = self._game.get_public_state().deck_remaining
            obs = self._build_current_observation()
            zero_rb = self._reward_tracker.zero_reward(
                total_wagered=sum(
                    hv.bet
                    for pv in self._game.get_public_state(viewer_id=self._config.player_id).players
                    if pv.player_id == self._config.player_id
                    for hv in pv.hands
                )
            )
            info: dict[str, object] = {
                "env_schema_version": ENV_SCHEMA_VERSION,
                "seed": self._seed_manager.master_seed,
                "round_number": self._round_number,
                "step_count": self._step_count,
                "action_taken": resolved_action.value,
                "terminated": False,
                "truncated": True,
                "truncated_reason": "deck_exhausted",
                "error": str(exc),
                "legal_actions": [a.value for a in obs.legal_actions],
                "action_mask": list(obs.action_mask),
                "reward_breakdown": zero_rb.to_dict(),
            }
            return StepResult(
                observation=obs,
                reward=0.0,
                terminated=False,
                truncated=True,
                info=info,
            )
        except InvalidActionError as exc:
            raise IllegalEnvActionError(str(exc)) from exc

        self._step_count += 1
        public_state = self._game.get_public_state(viewer_id=self._config.player_id)
        self._last_deck_remaining = public_state.deck_remaining
        reward_breakdown = self._reward_tracker.compute(public_state, self._config.player_id)

        terminated = public_state.phase is GamePhase.SETTLED
        truncated = False
        truncated_reason: str | None = None

        if terminated:
            self._episode_active = False
            obs = self._build_current_observation()
            self._record_settled_visible_cards()
        elif self._step_count >= self._config.max_steps_per_episode:
            self._episode_active = False
            truncated = True
            truncated_reason = "max_steps"
            obs = self._build_current_observation()
        else:
            obs = self._build_current_observation()

        info = {
            "env_schema_version": ENV_SCHEMA_VERSION,
            "seed": self._seed_manager.master_seed,
            "round_number": self._round_number,
            "step_count": self._step_count,
            "action_taken": resolved_action.value,
            "terminated": terminated,
            "truncated": truncated,
            "truncated_reason": truncated_reason,
            "legal_actions": [a.value for a in obs.legal_actions],
            "action_mask": list(obs.action_mask),
            "reward_breakdown": reward_breakdown.to_dict(),
            "settlements": [s.to_dict() for s in reward_breakdown.settlements],
        }
        return StepResult(
            observation=obs,
            reward=reward_breakdown.reward_units,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def legal_actions(self) -> tuple[PlayerAction, ...]:
        """Return currently legal `PlayerAction`s (empty if not in `PLAYER_TURN`)."""
        self._ensure_open()
        if not self._episode_active or self._game.phase is not GamePhase.PLAYER_TURN:
            return ()
        obs = self._current_obs if self._current_obs is not None else self._build_current_observation()
        return obs.legal_actions

    def action_mask(self) -> tuple[bool, bool, bool, bool]:
        """Return fixed 4-element boolean mask `(HIT, STAND, DOUBLE_DOWN, SPLIT)`."""
        self._ensure_open()
        if not self._episode_active or self._game.phase is not GamePhase.PLAYER_TURN:
            return (False, False, False, False)
        obs = self._current_obs if self._current_obs is not None else self._build_current_observation()
        return obs.action_mask

    def get_observation(self) -> EnvObservation:
        """Return the current viewer-isolated `EnvObservation`."""
        self._ensure_open()
        if self._current_obs is None:
            return self._build_current_observation()
        return self._current_obs

    def encode_features(self) -> tuple[float, ...]:
        """Return the normalized neural-network feature vector for the current observation."""
        return self._encoder.encode_features(self.get_observation())

    def encode_tabular_key(self) -> TabularStateKey:
        """Return the discrete Tabular Q-Learning key for the current observation."""
        return self._encoder.encode_tabular_key(self.get_observation())

    def close(self) -> None:
        """Mark environment closed and clear transient references."""
        self._closed = True
        self._episode_active = False
        self._current_obs = None
        self._visible_history_cards.clear()

    def get_metadata(self) -> dict[str, object]:
        """Export environment configuration, seed, and state encoder schema metadata."""
        return {
            "env_schema_version": ENV_SCHEMA_VERSION,
            "master_seed": self._seed_manager.master_seed,
            "config": self._config.to_dict(),
            "encoder": self._encoder.get_schema_metadata(),
        }
