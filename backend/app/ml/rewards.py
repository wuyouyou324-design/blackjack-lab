"""Normalized reward calculation preserving exact engine settlement records."""

from __future__ import annotations

from collections.abc import Sequence
import math

from app.engine.enums import GamePhase, HandOutcome
from app.engine.game import HandSettlement, PublicGameState
from app.ml.types import MLEnvironmentError, RewardBreakdown


def compute_round_reward_units(
    settlements: Sequence[HandSettlement],
    initial_bet: float,
) -> float:
    """Compute exact normalized net reward in units of initial wager.

    Formula:
        reward_units = sum(s.net_profit for s in settlements) / initial_bet

    For Split hands, each sub-hand settlement contributes once to the sum, so a
    pair winning +1 and losing -1 sums to 0.0 units (and winning +2 doubled + losing -1
    sums to +1.0 units) with zero double counting.
    """
    if isinstance(initial_bet, bool) or not math.isfinite(initial_bet) or initial_bet <= 0.0:
        raise ValueError(f"initial_bet must be finite and > 0, got {initial_bet!r}.")
    total_net = sum(s.net_profit for s in settlements)
    return total_net / initial_bet


class RewardTracker:
    """Tracks episode-level settlements and emits telescoping delta rewards.

    Because each step emits:
        delta_net_profit = current_settled_net_profit - previously_emitted_net_profit
        reward_units = delta_net_profit / initial_bet

    the sum of all step rewards across an episode is guaranteed to equal the final
    actual net profit divided by the initial wager, even for Split hands, Split Aces,
    Double Down, Natural Blackjack, or immediate Dealer Peek settlements.
    """

    def __init__(self, initial_bet: float) -> None:
        self.reset(initial_bet)

    @property
    def initial_bet(self) -> float:
        return self._initial_bet

    @property
    def cumulative_net_profit(self) -> float:
        return self._emitted_net_profit

    @property
    def cumulative_reward_units(self) -> float:
        return self._emitted_net_profit / self._initial_bet

    def reset(self, initial_bet: float) -> None:
        """Reset tracking state for a brand-new episode."""
        if isinstance(initial_bet, bool) or not math.isfinite(initial_bet) or initial_bet <= 0.0:
            raise ValueError(f"initial_bet must be finite and > 0, got {initial_bet!r}.")
        self._initial_bet: float = float(initial_bet)
        self._emitted_net_profit: float = 0.0
        self._step_rewards: list[float] = []

    def compute(self, public_state: PublicGameState, player_id: str) -> RewardBreakdown:
        """Compute delta reward strictly from `player_id`'s settlements in `public_state`."""
        player_view = next(
            (player for player in public_state.players if player.player_id == player_id),
            None,
        )
        if player_view is None:
            raise MLEnvironmentError(f"Player '{player_id}' not found in public game state.")

        settlements: list[HandSettlement] = []
        outcomes: list[HandOutcome] = []
        total_wagered = 0.0
        current_net_profit = 0.0

        for hand_view in player_view.hands:
            total_wagered += hand_view.bet
            if hand_view.settlement is not None:
                settlements.append(hand_view.settlement)
                outcomes.append(hand_view.settlement.outcome)
                current_net_profit += hand_view.settlement.net_profit

        delta_net = current_net_profit - self._emitted_net_profit
        reward_units = delta_net / self._initial_bet
        self._emitted_net_profit = current_net_profit
        self._step_rewards.append(reward_units)

        is_final = public_state.phase is GamePhase.SETTLED
        return RewardBreakdown(
            reward_units=reward_units,
            delta_net_profit=delta_net,
            cumulative_net_profit=current_net_profit,
            cumulative_reward_units=current_net_profit / self._initial_bet,
            initial_bet=self._initial_bet,
            total_wagered=total_wagered,
            outcomes=tuple(outcomes),
            settlements=tuple(settlements),
            is_final=is_final,
        )

    def zero_reward(self, *, total_wagered: float = 0.0) -> RewardBreakdown:
        """Emit a neutral 0.0 reward breakdown (used for truncated episodes)."""
        return RewardBreakdown(
            reward_units=0.0,
            delta_net_profit=0.0,
            cumulative_net_profit=self._emitted_net_profit,
            cumulative_reward_units=self._emitted_net_profit / self._initial_bet,
            initial_bet=self._initial_bet,
            total_wagered=total_wagered,
            outcomes=(),
            settlements=(),
            is_final=False,
        )


def verify_episode_reward_conservation(
    step_rewards: Sequence[float],
    final_settlements: Sequence[HandSettlement],
    initial_bet: float,
    *,
    tol: float = 1e-9,
) -> bool:
    """Return True iff sum(step_rewards) matches final net profit / initial_bet."""
    expected = compute_round_reward_units(final_settlements, initial_bet)
    actual = sum(step_rewards)
    return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)
