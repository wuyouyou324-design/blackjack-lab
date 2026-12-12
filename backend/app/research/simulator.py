"""Monte Carlo EV simulator and conditional spot probability analyzer."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random

from app.engine.cards import Card
from app.engine.dealer import Dealer
from app.engine.deck import Shoe, create_standard_deck
from app.engine.enums import PlayerAction, Rank, Suit
from app.engine.hand import Hand
from app.research.strategy import DEALER_UPCARD_LABELS, recommend_action


@dataclass(frozen=True, slots=True)
class ConvergencePoint:
    """Single checkpoint along a Monte Carlo simulation run."""

    trial: int
    ev_percent: float
    win_rate_percent: float
    bankroll: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "trial": self.trial,
            "ev_percent": round(self.ev_percent, 4),
            "win_rate_percent": round(self.win_rate_percent, 4),
            "bankroll": round(self.bankroll, 2),
        }


@dataclass(frozen=True, slots=True)
class DealerUpcardBreakdown:
    """Conditional EV and win rate grouped by the dealer's visible upcard."""

    upcard: str
    trials: int
    hands: int
    ev_percent: float
    win_rate_percent: float

    def to_dict(self) -> dict[str, object]:
        return {
            "upcard": self.upcard,
            "trials": self.trials,
            "hands": self.hands,
            "ev_percent": round(self.ev_percent, 4),
            "win_rate_percent": round(self.win_rate_percent, 4),
        }


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Aggregated outcome of a multi-trial Blackjack Monte Carlo simulation."""

    num_trials: int
    total_hands: int
    num_decks: int
    penetration: float
    stand_on_soft_17: bool
    blackjack_payout_ratio: float
    strategy_mode: str
    bet_unit: float
    ev_per_unit: float
    ev_percent: float
    std_error_percent: float
    ci_95_low_percent: float
    ci_95_high_percent: float
    win_rate: float
    loss_rate: float
    push_rate: float
    blackjack_rate: float
    bust_rate: float
    total_wagered: float
    total_net_profit: float
    convergence: tuple[ConvergencePoint, ...]
    by_dealer_upcard: tuple[DealerUpcardBreakdown, ...]
    roi_percent: float = 0.0
    avg_bet: float = 100.0
    initial_bankroll: float = 10000.0
    final_bankroll: float = 10000.0
    peak_bankroll: float = 10000.0
    min_bankroll: float = 10000.0
    max_drawdown_percent: float = 0.0
    risk_of_ruin_percent: float = 100.0
    kelly_full_percent: float = 0.0
    kelly_recommended_bet: float = 0.0
    bankroll_ruined: bool = False
    hilo_max_spread: int = 8
    kelly_fraction: float = 0.5

    def to_dict(self) -> dict[str, object]:
        return {
            "num_trials": self.num_trials,
            "total_hands": self.total_hands,
            "num_decks": self.num_decks,
            "penetration": self.penetration,
            "stand_on_soft_17": self.stand_on_soft_17,
            "blackjack_payout_ratio": self.blackjack_payout_ratio,
            "strategy_mode": self.strategy_mode,
            "bet_unit": self.bet_unit,
            "ev_per_unit": round(self.ev_per_unit, 6),
            "ev_percent": round(self.ev_percent, 4),
            "std_error_percent": round(self.std_error_percent, 4),
            "ci_95_low_percent": round(self.ci_95_low_percent, 4),
            "ci_95_high_percent": round(self.ci_95_high_percent, 4),
            "win_rate": round(self.win_rate, 4),
            "loss_rate": round(self.loss_rate, 4),
            "push_rate": round(self.push_rate, 4),
            "blackjack_rate": round(self.blackjack_rate, 4),
            "bust_rate": round(self.bust_rate, 4),
            "total_wagered": round(self.total_wagered, 2),
            "total_net_profit": round(self.total_net_profit, 2),
            "convergence": [pt.to_dict() for pt in self.convergence],
            "by_dealer_upcard": [row.to_dict() for row in self.by_dealer_upcard],
            "roi_percent": round(self.roi_percent, 4),
            "avg_bet": round(self.avg_bet, 2),
            "initial_bankroll": round(self.initial_bankroll, 2),
            "final_bankroll": round(self.final_bankroll, 2),
            "peak_bankroll": round(self.peak_bankroll, 2),
            "min_bankroll": round(self.min_bankroll, 2),
            "max_drawdown_percent": round(self.max_drawdown_percent, 2),
            "risk_of_ruin_percent": round(self.risk_of_ruin_percent, 2),
            "kelly_full_percent": round(self.kelly_full_percent, 3),
            "kelly_recommended_bet": round(self.kelly_recommended_bet, 2),
            "bankroll_ruined": self.bankroll_ruined,
            "hilo_max_spread": self.hilo_max_spread,
            "kelly_fraction": self.kelly_fraction,
        }


@dataclass(frozen=True, slots=True)
class ActionEvaluation:
    """Simulated expected value and outcome probabilities for a single player action."""

    action: str
    ev_per_unit: float
    ev_percent: float
    win_rate: float
    push_rate: float
    loss_rate: float
    bust_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "ev_per_unit": round(self.ev_per_unit, 6),
            "ev_percent": round(self.ev_percent, 4),
            "win_rate": round(self.win_rate, 4),
            "push_rate": round(self.push_rate, 4),
            "loss_rate": round(self.loss_rate, 4),
            "bust_rate": round(self.bust_rate, 4),
        }


@dataclass(frozen=True, slots=True)
class DealerOutcomeProbabilities:
    """Conditional probability distribution of the dealer's final hand given an upcard."""

    total_17: float
    total_18: float
    total_19: float
    total_20: float
    total_21: float
    natural_blackjack: float
    bust: float

    def to_dict(self) -> dict[str, float]:
        return {
            "17": round(self.total_17, 4),
            "18": round(self.total_18, 4),
            "19": round(self.total_19, 4),
            "20": round(self.total_20, 4),
            "21": round(self.total_21, 4),
            "BJ": round(self.natural_blackjack, 4),
            "Bust": round(self.bust, 4),
        }


@dataclass(frozen=True, slots=True)
class SpotAnalysisResult:
    """Conditional EV analysis for a specific player 2-card hand vs dealer upcard."""

    player_cards: tuple[str, str]
    player_total: int
    player_is_soft: bool
    dealer_upcard: str
    num_trials: int
    recommended_action: str
    rationale: str
    action_evaluations: tuple[ActionEvaluation, ...]
    dealer_outcomes: DealerOutcomeProbabilities

    def to_dict(self) -> dict[str, object]:
        return {
            "player_cards": list(self.player_cards),
            "player_total": self.player_total,
            "player_is_soft": self.player_is_soft,
            "dealer_upcard": self.dealer_upcard,
            "num_trials": self.num_trials,
            "recommended_action": self.recommended_action,
            "rationale": self.rationale,
            "action_evaluations": [item.to_dict() for item in self.action_evaluations],
            "dealer_outcomes": self.dealer_outcomes.to_dict(),
        }


def _upcard_bucket(card: Card) -> str:
    if card.is_ace:
        return "A"
    if card.is_ten_value:
        return "10"
    return card.rank.value


def _parse_rank_token(token: str) -> Rank:
    cleaned = token.strip().upper()
    for rank in Rank:
        if rank.value == cleaned:
            return rank
    raise ValueError(f"Invalid rank token: '{token}'.")


def _hilo_bet_multiplier(true_count: float, max_spread: int) -> int:
    """Map Hi-Lo True Count to a standard ramp multiplier capped at `max_spread`."""
    if max_spread <= 1 or true_count < 1.0:
        return 1
    if true_count < 2.0:
        return min(max_spread, 2)
    if true_count < 3.0:
        return min(max_spread, 4)
    if true_count < 4.0:
        return min(max_spread, max(4, round(max_spread * 0.75)))
    return max_spread


def _choose_strategy_action(
    hand: Hand,
    dealer_upcard: Card,
    *,
    strategy_mode: str,
    stand_on_soft_17: bool,
    allow_double_after_split: bool,
) -> PlayerAction:
    if strategy_mode in ("basic_strategy", "hilo_spread"):
        decision = recommend_action(
            hand,
            dealer_upcard,
            stand_on_soft_17=stand_on_soft_17,
            allow_double_after_split=allow_double_after_split,
        )
        return decision.recommended_action

    if strategy_mode == "mimic_dealer":
        total, is_soft = hand.evaluate()
        if total < 17:
            return PlayerAction.HIT
        if total == 17 and is_soft and not stand_on_soft_17:
            return PlayerAction.HIT
        return PlayerAction.STAND

    if strategy_mode == "never_bust":
        total, is_soft = hand.evaluate()
        if is_soft and total <= 17:
            return PlayerAction.HIT
        if not is_soft and total <= 11:
            return PlayerAction.HIT
        return PlayerAction.STAND

    raise ValueError(
        f"Unsupported strategy_mode '{strategy_mode}'. Expected basic_strategy, hilo_spread, mimic_dealer, or never_bust."
    )


def _settle_hand_net(
    hand: Hand,
    dealer: Dealer,
    *,
    blackjack_payout_ratio: float,
) -> tuple[float, str]:
    """Return (net_profit, outcome_key) for one resolved hand."""
    bet = hand.bet
    if hand.is_bust:
        return (-bet, "bust")
    if hand.is_natural_blackjack:
        if dealer.hand.is_natural_blackjack:
            return (0.0, "push")
        return (bet * blackjack_payout_ratio, "blackjack")
    if dealer.hand.is_natural_blackjack:
        return (-bet, "loss")
    if dealer.hand.is_bust or hand.total > dealer.hand.total:
        return (bet, "win")
    if hand.total < dealer.hand.total:
        return (-bet, "loss")
    return (0.0, "push")


def _draw_from_shoe_preserving_active(shoe: Shoe, active_cards: list[Card]) -> Card:
    """Draw a card from `shoe`, reshuffling only discarded cards if the shoe empties mid-trial."""
    if shoe.is_empty:
        remaining_pool = _build_depleted_shoe_cards(shoe.num_decks, active_cards)
        shoe._restore_cards(remaining_pool)
        shoe.shuffle()
    card = shoe.draw()
    active_cards.append(card)
    return card


def _play_hand_with_strategy(
    hand: Hand,
    dealer_upcard: Card,
    shoe: Shoe,
    active_cards: list[Card],
    *,
    strategy_mode: str,
    stand_on_soft_17: bool,
    allow_double_after_split: bool,
) -> None:
    while not hand.is_finished:
        action = _choose_strategy_action(
            hand,
            dealer_upcard,
            strategy_mode=strategy_mode,
            stand_on_soft_17=stand_on_soft_17,
            allow_double_after_split=allow_double_after_split,
        )
        if action is PlayerAction.STAND:
            hand.mark_stood()
        elif action is PlayerAction.DOUBLE_DOWN and hand.can_double_down(
            allow_after_split=allow_double_after_split
        ):
            card = _draw_from_shoe_preserving_active(shoe, active_cards)
            hand.mark_doubled(allow_after_split=allow_double_after_split)
            hand.add_card(card)
        else:
            hand.add_card(_draw_from_shoe_preserving_active(shoe, active_cards))


def run_monte_carlo(
    *,
    num_trials: int = 5000,
    num_decks: int = 6,
    penetration: float = 0.75,
    stand_on_soft_17: bool = True,
    blackjack_payout_ratio: float = 1.5,
    allow_double_after_split: bool = True,
    strategy_mode: str = "basic_strategy",
    bet_unit: float = 100.0,
    seed: int | None = None,
    hilo_max_spread: int = 8,
    initial_bankroll: float = 10000.0,
    kelly_fraction: float = 0.5,
) -> MonteCarloResult:
    """Run a multi-trial Blackjack Monte Carlo simulation over a real Shoe."""
    if not (100 <= num_trials <= 50000):
        raise ValueError("num_trials must be between 100 and 50000.")
    if not (1 <= num_decks <= 8):
        raise ValueError("num_decks must be between 1 and 8.")
    if not math.isfinite(penetration) or not (0.2 <= penetration <= 0.95):
        raise ValueError("penetration must be between 0.2 and 0.95.")
    if not math.isfinite(bet_unit) or bet_unit <= 0:
        raise ValueError("bet_unit must be positive.")
    if not (1 <= hilo_max_spread <= 20):
        raise ValueError("hilo_max_spread must be between 1 and 20.")
    if not math.isfinite(initial_bankroll) or initial_bankroll <= 0:
        raise ValueError("initial_bankroll must be positive.")
    if not math.isfinite(kelly_fraction) or not (0.0 < kelly_fraction <= 1.0):
        raise ValueError("kelly_fraction must be in (0.0, 1.0].")

    rng = random.Random(seed)
    shoe = Shoe(
        num_decks=num_decks,
        penetration=penetration,
        rng=rng,
        auto_shuffle=True,
    )

    total_hands = 0
    total_net = 0.0
    total_wagered = 0.0
    total_initial_wagered = 0.0
    wins = 0
    losses = 0
    pushes = 0
    blackjacks = 0
    busts = 0

    running_count = 0
    current_bankroll = float(initial_bankroll)
    peak_bankroll = float(initial_bankroll)
    min_bankroll = float(initial_bankroll)
    max_drawdown_percent = 0.0
    bankroll_ruined = False

    mean_unit_net = 0.0
    m2_unit_net = 0.0

    upcard_stats: dict[str, dict[str, float]] = {
        label: {"trials": 0, "hands": 0, "net_units": 0.0, "wins": 0}
        for label in DEALER_UPCARD_LABELS
    }

    checkpoint_step = max(1, num_trials // 25)
    convergence: list[ConvergencePoint] = []

    for trial_idx in range(1, num_trials + 1):
        if shoe.needs_reshuffle or shoe.remaining < 4:
            shoe.reshuffle()
            running_count = 0

        decks_remaining = max(0.25, shoe.remaining / 52.0)
        true_count = running_count / decks_remaining
        bet_mult = (
            _hilo_bet_multiplier(true_count, hilo_max_spread)
            if strategy_mode == "hilo_spread"
            else 1
        )
        trial_bet = bet_unit * bet_mult
        total_initial_wagered += trial_bet

        p_card1 = shoe.draw()
        d_upcard = shoe.draw()
        p_card2 = shoe.draw()
        d_hole = shoe.draw()
        active_cards: list[Card] = [p_card1, d_upcard, p_card2, d_hole]

        dealer = Dealer(stand_on_soft_17=stand_on_soft_17)
        dealer.receive_card(d_upcard)
        dealer.receive_card(d_hole)

        initial_hand = Hand([p_card1, p_card2], bet=trial_bet)
        trial_hands: list[Hand] = [initial_hand]

        if not dealer.hand.is_natural_blackjack and not initial_hand.is_natural_blackjack:
            first_action = _choose_strategy_action(
                initial_hand,
                d_upcard,
                strategy_mode=strategy_mode,
                stand_on_soft_17=stand_on_soft_17,
                allow_double_after_split=allow_double_after_split,
            )
            if (
                first_action is PlayerAction.SPLIT
                and initial_hand.can_split(allow_resplit=False, by_value=True)
            ):
                splitting_aces = p_card1.is_ace and p_card2.is_ace
                h1 = Hand(
                    [p_card1, _draw_from_shoe_preserving_active(shoe, active_cards)],
                    bet=trial_bet,
                    is_split_hand=True,
                    is_split_aces=splitting_aces,
                )
                h2 = Hand(
                    [p_card2, _draw_from_shoe_preserving_active(shoe, active_cards)],
                    bet=trial_bet,
                    is_split_hand=True,
                    is_split_aces=splitting_aces,
                )
                trial_hands = [h1, h2]
                for sub_hand in trial_hands:
                    _play_hand_with_strategy(
                        sub_hand,
                        d_upcard,
                        shoe,
                        active_cards,
                        strategy_mode=strategy_mode,
                        stand_on_soft_17=stand_on_soft_17,
                        allow_double_after_split=allow_double_after_split,
                    )
            else:
                _play_hand_with_strategy(
                    initial_hand,
                    d_upcard,
                    shoe,
                    active_cards,
                    strategy_mode=strategy_mode,
                    stand_on_soft_17=stand_on_soft_17,
                    allow_double_after_split=allow_double_after_split,
                )

            dealer.reveal_hole_card()
            if any(not h.is_bust and not h.is_natural_blackjack for h in trial_hands):
                while dealer.should_hit():
                    dealer.receive_card(_draw_from_shoe_preserving_active(shoe, active_cards))
        else:
            dealer.reveal_hole_card()

        running_count += sum(c.hilo_value for c in active_cards)

        up_bucket = _upcard_bucket(d_upcard)
        upcard_stats[up_bucket]["trials"] += 1
        trial_net = 0.0
        for h in trial_hands:
            net, outcome_key = _settle_hand_net(
                h,
                dealer,
                blackjack_payout_ratio=blackjack_payout_ratio,
            )
            total_hands += 1
            total_net += net
            total_wagered += h.bet
            trial_net += net

            upcard_stats[up_bucket]["hands"] += 1
            upcard_stats[up_bucket]["net_units"] += net / bet_unit

            if outcome_key == "blackjack":
                blackjacks += 1
                wins += 1
                upcard_stats[up_bucket]["wins"] += 1
            elif outcome_key == "win":
                wins += 1
                upcard_stats[up_bucket]["wins"] += 1
            elif outcome_key == "push":
                pushes += 1
            elif outcome_key == "bust":
                busts += 1
                losses += 1
            else:
                losses += 1

        current_bankroll += trial_net
        if current_bankroll <= 0.0:
            bankroll_ruined = True
        if current_bankroll > peak_bankroll:
            peak_bankroll = current_bankroll
        if current_bankroll < min_bankroll:
            min_bankroll = current_bankroll
        if peak_bankroll > 0.0:
            drawdown = ((peak_bankroll - max(0.0, current_bankroll)) / peak_bankroll) * 100.0
            if drawdown > max_drawdown_percent:
                max_drawdown_percent = drawdown

        trial_unit_net = trial_net / bet_unit
        delta = trial_unit_net - mean_unit_net
        mean_unit_net += delta / trial_idx
        delta2 = trial_unit_net - mean_unit_net
        m2_unit_net += delta * delta2

        if trial_idx % checkpoint_step == 0 or trial_idx == num_trials:
            ev_pct = (total_net / (trial_idx * bet_unit)) * 100.0
            win_pct = (wins / total_hands) * 100.0
            convergence.append(
                ConvergencePoint(
                    trial=trial_idx,
                    ev_percent=ev_pct,
                    win_rate_percent=win_pct,
                    bankroll=current_bankroll,
                )
            )

    variance = m2_unit_net / max(1, num_trials - 1)
    std_err = math.sqrt(variance / num_trials)
    ev_per_unit = total_net / (num_trials * bet_unit)
    ev_percent = ev_per_unit * 100.0
    std_error_percent = std_err * 100.0
    margin = 1.96 * std_error_percent

    avg_bet = total_initial_wagered / num_trials
    roi_percent = (total_net / total_initial_wagered) * 100.0 if total_initial_wagered > 0 else 0.0
    avg_mult = avg_bet / bet_unit
    mu_avg = ev_per_unit / avg_mult if avg_mult > 0 else 0.0
    var_avg = variance / (avg_mult ** 2) if avg_mult > 0 else 0.0

    if mu_avg <= 0.0 or var_avg <= 0.0:
        risk_of_ruin_percent = 100.0
        kelly_full_percent = 0.0
        kelly_recommended_bet = 0.0
    else:
        bankroll_units = initial_bankroll / avg_bet
        exponent = -2.0 * mu_avg * bankroll_units / var_avg
        risk_of_ruin_percent = min(100.0, max(0.0, math.exp(max(-700.0, exponent)) * 100.0))
        kelly_full_fraction = max(0.0, mu_avg / var_avg)
        kelly_full_percent = kelly_full_fraction * 100.0
        kelly_recommended_bet = initial_bankroll * kelly_full_fraction * kelly_fraction

    breakdown: list[DealerUpcardBreakdown] = []
    for label in DEALER_UPCARD_LABELS:
        bucket = upcard_stats[label]
        trial_count = int(bucket["trials"])
        hand_count = int(bucket["hands"])
        u_ev = (bucket["net_units"] / trial_count) * 100.0 if trial_count > 0 else 0.0
        u_win = (bucket["wins"] / hand_count) * 100.0 if hand_count > 0 else 0.0
        breakdown.append(
            DealerUpcardBreakdown(
                upcard=label,
                trials=trial_count,
                hands=hand_count,
                ev_percent=u_ev,
                win_rate_percent=u_win,
            )
        )

    return MonteCarloResult(
        num_trials=num_trials,
        total_hands=total_hands,
        num_decks=num_decks,
        penetration=penetration,
        stand_on_soft_17=stand_on_soft_17,
        blackjack_payout_ratio=blackjack_payout_ratio,
        strategy_mode=strategy_mode,
        bet_unit=bet_unit,
        ev_per_unit=ev_per_unit,
        ev_percent=ev_percent,
        std_error_percent=std_error_percent,
        ci_95_low_percent=ev_percent - margin,
        ci_95_high_percent=ev_percent + margin,
        win_rate=wins / total_hands,
        loss_rate=losses / total_hands,
        push_rate=pushes / total_hands,
        blackjack_rate=blackjacks / total_hands,
        bust_rate=busts / total_hands,
        total_wagered=total_wagered,
        total_net_profit=total_net,
        convergence=tuple(convergence),
        by_dealer_upcard=tuple(breakdown),
        roi_percent=roi_percent,
        avg_bet=avg_bet,
        initial_bankroll=initial_bankroll,
        final_bankroll=current_bankroll,
        peak_bankroll=peak_bankroll,
        min_bankroll=min_bankroll,
        max_drawdown_percent=max_drawdown_percent,
        risk_of_ruin_percent=risk_of_ruin_percent,
        kelly_full_percent=kelly_full_percent,
        kelly_recommended_bet=kelly_recommended_bet,
        bankroll_ruined=bankroll_ruined,
        hilo_max_spread=hilo_max_spread,
        kelly_fraction=kelly_fraction,
    )


def _build_depleted_shoe_cards(
    num_decks: int, removed_cards: Sequence[Card]
) -> list[Card]:
    """Create a multi-deck pool with the specified visible cards removed once each."""
    pool: list[Card] = []
    for _ in range(num_decks):
        pool.extend(create_standard_deck())
    for card in removed_cards:
        pool.remove(card)
    return pool


def analyze_spot(
    *,
    player_ranks: tuple[str, str],
    dealer_upcard_rank: str,
    num_decks: int = 6,
    stand_on_soft_17: bool = True,
    blackjack_payout_ratio: float = 1.5,
    allow_double_after_split: bool = True,
    num_trials: int = 3000,
    seed: int | None = None,
) -> SpotAnalysisResult:
    """Compute conditional dealer probabilities and per-action EV for a specific spot."""
    if not (100 <= num_trials <= 20000):
        raise ValueError("num_trials must be between 100 and 20000.")
    if not (1 <= num_decks <= 8):
        raise ValueError("num_decks must be between 1 and 8.")

    p_r1 = _parse_rank_token(player_ranks[0])
    p_r2 = _parse_rank_token(player_ranks[1])
    d_r = _parse_rank_token(dealer_upcard_rank)

    p_c1 = Card(p_r1, Suit.SPADES)
    p_c2 = Card(p_r2, Suit.HEARTS if p_r2 == p_r1 else Suit.DIAMONDS)
    d_upcard = Card(d_r, Suit.CLUBS)

    sample_hand = Hand([p_c1, p_c2], bet=1.0)
    decision = recommend_action(
        sample_hand,
        d_upcard,
        stand_on_soft_17=stand_on_soft_17,
        allow_double_after_split=allow_double_after_split,
    )

    pool = _build_depleted_shoe_cards(num_decks, [p_c1, p_c2, d_upcard])
    rng = random.Random(seed)

    actions_to_test: list[PlayerAction] = [
        PlayerAction.STAND,
        PlayerAction.HIT,
        PlayerAction.DOUBLE_DOWN,
    ]
    if sample_hand.can_split(allow_resplit=False, by_value=True):
        actions_to_test.append(PlayerAction.SPLIT)

    action_stats: dict[PlayerAction, dict[str, float]] = {
        act: {"net": 0.0, "wins": 0.0, "pushes": 0.0, "losses": 0.0, "busts": 0.0, "hands": 0.0}
        for act in actions_to_test
    }

    dealer_counts = {"17": 0, "18": 0, "19": 0, "20": 0, "21": 0, "BJ": 0, "Bust": 0}

    pool_buf = list(pool)
    pool_len = len(pool_buf)

    for _ in range(num_trials):
        sampled_prefix_len = 0

        def get_sampled_card(pos: int) -> Card:
            nonlocal sampled_prefix_len
            if pos >= pool_len:
                raise RuntimeError("Simulated hand exceeded available cards in shoe.")
            while sampled_prefix_len <= pos:
                swap_idx = rng.randrange(sampled_prefix_len, pool_len)
                pool_buf[sampled_prefix_len], pool_buf[swap_idx] = (
                    pool_buf[swap_idx],
                    pool_buf[sampled_prefix_len],
                )
                sampled_prefix_len += 1
            return pool_buf[pos]

        idx = 0

        def draw_next() -> Card:
            nonlocal idx
            card = get_sampled_card(idx)
            idx += 1
            return card

        d_hole = draw_next()
        dealer_base = Dealer(stand_on_soft_17=stand_on_soft_17)
        dealer_base.receive_card(d_upcard)
        dealer_base.receive_card(d_hole)
        while dealer_base.should_hit():
            dealer_base.receive_card(draw_next())

        if dealer_base.hand.is_natural_blackjack:
            dealer_counts["BJ"] += 1
        elif dealer_base.hand.is_bust:
            dealer_counts["Bust"] += 1
        else:
            dealer_counts[str(dealer_base.hand.total)] += 1

        for act in actions_to_test:
            sub_idx = 1

            def draw_action_card() -> Card:
                nonlocal sub_idx
                card = get_sampled_card(sub_idx)
                sub_idx += 1
                return card

            if dealer_base.hand.is_natural_blackjack:
                dealer_for_act = dealer_base
            else:
                dealer_for_act = Dealer(stand_on_soft_17=stand_on_soft_17)
                dealer_for_act.receive_card(d_upcard)
                dealer_for_act.receive_card(d_hole)

            if act is PlayerAction.SPLIT:
                if dealer_base.hand.is_natural_blackjack:
                    sub_hands = [Hand([p_c1, p_c2], bet=1.0)]
                else:
                    splitting_aces = p_c1.is_ace and p_c2.is_ace
                    h1 = Hand(
                        [p_c1, draw_action_card()],
                        bet=1.0,
                        is_split_hand=True,
                        is_split_aces=splitting_aces,
                    )
                    h2 = Hand(
                        [p_c2, draw_action_card()],
                        bet=1.0,
                        is_split_hand=True,
                        is_split_aces=splitting_aces,
                    )
                    sub_hands = [h1, h2]
                    for sh in sub_hands:
                        while not sh.is_finished:
                            sub_dec = recommend_action(
                                sh,
                                d_upcard,
                                stand_on_soft_17=stand_on_soft_17,
                                allow_double_after_split=allow_double_after_split,
                            )
                            if sub_dec.recommended_action is PlayerAction.STAND:
                                sh.mark_stood()
                            elif (
                                sub_dec.recommended_action is PlayerAction.DOUBLE_DOWN
                                and sh.can_double_down(allow_after_split=allow_double_after_split)
                            ):
                                sh.mark_doubled(allow_after_split=allow_double_after_split)
                                sh.add_card(draw_action_card())
                            else:
                                sh.add_card(draw_action_card())
                    if any(not sh.is_bust for sh in sub_hands):
                        while dealer_for_act.should_hit():
                            dealer_for_act.receive_card(draw_action_card())
                for sh in sub_hands:
                    net, key = _settle_hand_net(
                        sh, dealer_for_act, blackjack_payout_ratio=blackjack_payout_ratio
                    )
                    action_stats[act]["net"] += net
                    action_stats[act]["hands"] += 1
                    if key in ("win", "blackjack"):
                        action_stats[act]["wins"] += 1
                    elif key == "push":
                        action_stats[act]["pushes"] += 1
                    elif key == "bust":
                        action_stats[act]["busts"] += 1
                        action_stats[act]["losses"] += 1
                    else:
                        action_stats[act]["losses"] += 1
            else:
                h = Hand([p_c1, p_c2], bet=1.0)
                if not dealer_base.hand.is_natural_blackjack and not h.is_natural_blackjack:
                    if act is PlayerAction.STAND:
                        h.mark_stood()
                    elif act is PlayerAction.DOUBLE_DOWN:
                        h.mark_doubled()
                        h.add_card(draw_action_card())
                    elif act is PlayerAction.HIT:
                        h.add_card(draw_action_card())
                        while not h.is_finished:
                            sub_dec = recommend_action(
                                h,
                                d_upcard,
                                stand_on_soft_17=stand_on_soft_17,
                                allow_double_after_split=allow_double_after_split,
                            )
                            if sub_dec.recommended_action is PlayerAction.STAND:
                                h.mark_stood()
                            else:
                                h.add_card(draw_action_card())
                    if not h.is_bust and not h.is_natural_blackjack:
                        while dealer_for_act.should_hit():
                            dealer_for_act.receive_card(draw_action_card())

                net, key = _settle_hand_net(
                    h, dealer_for_act, blackjack_payout_ratio=blackjack_payout_ratio
                )
                action_stats[act]["net"] += net
                action_stats[act]["hands"] += 1
                if key in ("win", "blackjack"):
                    action_stats[act]["wins"] += 1
                elif key == "push":
                    action_stats[act]["pushes"] += 1
                elif key == "bust":
                    action_stats[act]["busts"] += 1
                    action_stats[act]["losses"] += 1
                else:
                    action_stats[act]["losses"] += 1

    evaluations: list[ActionEvaluation] = []
    for act in actions_to_test:
        st = action_stats[act]
        ev_unit = st["net"] / num_trials
        hand_denom = st["hands"]
        evaluations.append(
            ActionEvaluation(
                action=act.value,
                ev_per_unit=ev_unit,
                ev_percent=ev_unit * 100.0,
                win_rate=st["wins"] / hand_denom,
                push_rate=st["pushes"] / hand_denom,
                loss_rate=st["losses"] / hand_denom,
                bust_rate=st["busts"] / hand_denom,
            )
        )

    dealer_probs = DealerOutcomeProbabilities(
        total_17=dealer_counts["17"] / num_trials,
        total_18=dealer_counts["18"] / num_trials,
        total_19=dealer_counts["19"] / num_trials,
        total_20=dealer_counts["20"] / num_trials,
        total_21=dealer_counts["21"] / num_trials,
        natural_blackjack=dealer_counts["BJ"] / num_trials,
        bust=dealer_counts["Bust"] / num_trials,
    )

    total, is_soft = sample_hand.evaluate()
    return SpotAnalysisResult(
        player_cards=(p_r1.value, p_r2.value),
        player_total=total,
        player_is_soft=is_soft,
        dealer_upcard=_upcard_bucket(d_upcard),
        num_trials=num_trials,
        recommended_action=decision.recommended_action.value,
        rationale=decision.rationale,
        action_evaluations=tuple(evaluations),
        dealer_outcomes=dealer_probs,
    )


def estimate_action_ev_loss(
    hand: Hand,
    dealer_upcard: Card,
    *,
    chosen_action: PlayerAction,
    recommended_action: PlayerAction,
    num_decks: int = 6,
    stand_on_soft_17: bool = True,
    blackjack_payout_ratio: float = 1.5,
    allow_double_after_split: bool = True,
    num_trials: int = 400,
) -> float:
    """Estimate EV loss (%) between `recommended_action` and `chosen_action` for trainer feedback."""
    if chosen_action is recommended_action or hand.is_finished:
        return 0.0

    pool: list[Card] = []
    for _ in range(max(1, num_decks)):
        pool.extend(create_standard_deck())
    for card in (*hand.cards, dealer_upcard):
        if card in pool:
            pool.remove(card)
    if len(pool) < 12:
        return 0.0

    rng = random.Random(2026)
    pool_buf = list(pool)
    pool_len = len(pool_buf)

    def simulate_single_action(action: PlayerAction, d_hole: Card, draw_fn) -> float:
        dealer = Dealer(stand_on_soft_17=stand_on_soft_17)
        dealer.receive_card(dealer_upcard)
        dealer.receive_card(d_hole)

        if action is PlayerAction.SPLIT and hand.can_split(allow_resplit=False, by_value=True):
            c1, c2 = hand.cards
            splitting_aces = c1.is_ace and c2.is_ace
            sub_hands = [
                Hand([c1, draw_fn()], bet=1.0, is_split_hand=True, is_split_aces=splitting_aces),
                Hand([c2, draw_fn()], bet=1.0, is_split_hand=True, is_split_aces=splitting_aces),
            ]
            for sh in sub_hands:
                while not sh.is_finished:
                    dec = recommend_action(
                        sh,
                        dealer_upcard,
                        stand_on_soft_17=stand_on_soft_17,
                        allow_double_after_split=allow_double_after_split,
                    )
                    if dec.recommended_action is PlayerAction.STAND:
                        sh.mark_stood()
                    elif (
                        dec.recommended_action is PlayerAction.DOUBLE_DOWN
                        and sh.can_double_down(allow_after_split=allow_double_after_split)
                    ):
                        sh.mark_doubled(allow_after_split=allow_double_after_split)
                        sh.add_card(draw_fn())
                    else:
                        sh.add_card(draw_fn())
            if any(not sh.is_bust for sh in sub_hands):
                while dealer.should_hit():
                    dealer.receive_card(draw_fn())
            return sum(
                _settle_hand_net(sh, dealer, blackjack_payout_ratio=blackjack_payout_ratio)[0]
                for sh in sub_hands
            )

        sim_hand = Hand(
            hand.cards,
            bet=1.0,
            is_split_hand=hand.is_split_hand,
            is_split_aces=hand.is_split_aces,
        )
        if action is PlayerAction.STAND:
            sim_hand.mark_stood()
        elif action is PlayerAction.DOUBLE_DOWN and sim_hand.can_double_down(
            allow_after_split=allow_double_after_split
        ):
            sim_hand.mark_doubled(allow_after_split=allow_double_after_split)
            sim_hand.add_card(draw_fn())
        else:
            sim_hand.add_card(draw_fn())
            while not sim_hand.is_finished:
                dec = recommend_action(
                    sim_hand,
                    dealer_upcard,
                    stand_on_soft_17=stand_on_soft_17,
                    allow_double_after_split=allow_double_after_split,
                )
                if dec.recommended_action is PlayerAction.STAND:
                    sim_hand.mark_stood()
                else:
                    sim_hand.add_card(draw_fn())

        if not sim_hand.is_bust:
            while dealer.should_hit():
                dealer.receive_card(draw_fn())
        return _settle_hand_net(sim_hand, dealer, blackjack_payout_ratio=blackjack_payout_ratio)[0]

    rec_total = 0.0
    chosen_total = 0.0
    for _ in range(num_trials):
        sampled_prefix = 0

        def get_card(pos: int) -> Card:
            nonlocal sampled_prefix
            while sampled_prefix <= pos:
                swap_idx = rng.randrange(sampled_prefix, pool_len)
                pool_buf[sampled_prefix], pool_buf[swap_idx] = (
                    pool_buf[swap_idx],
                    pool_buf[sampled_prefix],
                )
                sampled_prefix += 1
            return pool_buf[pos]

        d_hole = get_card(0)
        for act, is_rec in ((recommended_action, True), (chosen_action, False)):
            idx = 1

            def draw_next() -> Card:
                nonlocal idx
                c = get_card(idx)
                idx += 1
                return c

            net = simulate_single_action(act, d_hole, draw_next)
            if is_rec:
                rec_total += net
            else:
                chosen_total += net

    gap_pct = ((rec_total - chosen_total) / num_trials) * 100.0
    return round(max(0.0, gap_pct), 2)
