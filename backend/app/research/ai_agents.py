"""Built-in local Blackjack AI agents, decision records, and fair benchmark comparison."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
import random

from app.engine.cards import Card
from app.engine.deck import Shoe
from app.engine.enums import HandOutcome, PlayerAction, Rank
from app.engine.game import BlackjackGame, GameConfig, GamePhase, PublicGameState
from app.engine.hand import Hand
from app.research.strategy import recommend_action

POINT_VALUES: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)

EV_APPROXIMATION_DISCLOSURE = (
    "Composition-weighted Markov DP approximation using only visible cards and remaining "
    "deck rank frequencies (conditioned on dealer peek when enabled); assumes stationary "
    "rank weights across deep draw branches rather than exponential combinatorial tree search."
)


class AIType(str, Enum):
    """Supported local Blackjack AI personalities."""

    BASIC_STRATEGY = "basic_strategy"
    EV_MAXIMIZER = "ev_maximizer"
    RANDOM = "random"


@dataclass(frozen=True, slots=True)
class AIObservation:
    """Strictly public, viewer-isolated state passed to AI decision engines.

    This structure intentionally omits Deck order and any unrevealed dealer hole card,
    making hole-card peeking impossible at the type level.
    """

    ai_name: str
    hand: Hand
    dealer_upcard: Card
    legal_actions: tuple[PlayerAction, ...]
    visible_cards: tuple[Card, ...]
    num_decks: int
    stand_on_soft_17: bool
    blackjack_payout_ratio: float
    allow_double_after_split: bool
    dealer_peek_for_blackjack: bool
    split_by_value: bool = True


@dataclass(frozen=True, slots=True)
class AIDecision:
    """Result returned by a local AI agent for one decision point."""

    ai_name: str
    ai_type: AIType
    chosen_action: PlayerAction
    legal_actions: tuple[PlayerAction, ...]
    rationale: str
    action_evs: dict[str, float] | None = None
    is_approximate: bool = False
    approximation_note: str | None = None


@dataclass(slots=True)
class AIDecisionRecord:
    """Auditable decision & round outcome record for Player vs AI and AI vs AI logs."""

    round_number: int
    player_id: str
    ai_name: str
    ai_type: str
    hand_index: int
    hand_cards: list[str]
    hand_total: int
    hand_is_soft: bool
    dealer_upcard: str
    legal_actions: list[str]
    chosen_action: str
    rationale: str
    action_evs: dict[str, float] | None = None
    outcome: str | None = None
    net_profit: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "round_number": self.round_number,
            "player_id": self.player_id,
            "ai_name": self.ai_name,
            "ai_type": self.ai_type,
            "hand_index": self.hand_index,
            "hand_cards": self.hand_cards,
            "hand_total": self.hand_total,
            "hand_is_soft": self.hand_is_soft,
            "dealer_upcard": self.dealer_upcard,
            "legal_actions": self.legal_actions,
            "chosen_action": self.chosen_action,
            "rationale": self.rationale,
            "action_evs": self.action_evs,
            "outcome": self.outcome,
            "net_profit": self.net_profit,
        }


@dataclass(frozen=True, slots=True)
class AIStrategyBenchmarkRow:
    """Fair comparison metrics for one AI agent over identical seeded shoe conditions."""

    ai_type: str
    ai_name: str
    total_rounds: int
    total_hands: int
    win_rate: float
    loss_rate: float
    push_rate: float
    bust_rate: float
    blackjack_rate: float
    average_ev_percent: float
    ev_per_unit: float
    std_dev_percent: float
    std_error_percent: float
    total_net_profit: float
    total_wagered: float

    def to_dict(self) -> dict[str, object]:
        return {
            "ai_type": self.ai_type,
            "ai_name": self.ai_name,
            "total_rounds": self.total_rounds,
            "total_hands": self.total_hands,
            "win_rate": round(self.win_rate, 4),
            "loss_rate": round(self.loss_rate, 4),
            "push_rate": round(self.push_rate, 4),
            "bust_rate": round(self.bust_rate, 4),
            "blackjack_rate": round(self.blackjack_rate, 4),
            "average_ev_percent": round(self.average_ev_percent, 4),
            "ev_per_unit": round(self.ev_per_unit, 6),
            "std_dev_percent": round(self.std_dev_percent, 4),
            "std_error_percent": round(self.std_error_percent, 4),
            "total_net_profit": round(self.total_net_profit, 2),
            "total_wagered": round(self.total_wagered, 2),
        }


@dataclass(frozen=True, slots=True)
class AIComparisonResult:
    """Aggregated paired comparison across all built-in Blackjack AI strategies."""

    num_rounds: int
    num_decks: int
    penetration: float
    stand_on_soft_17: bool
    blackjack_payout_ratio: float
    allow_double_after_split: bool
    seed: int | None
    paired_shoes: bool
    strategies: tuple[AIStrategyBenchmarkRow, ...]
    approximation_note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "num_rounds": self.num_rounds,
            "num_decks": self.num_decks,
            "penetration": self.penetration,
            "stand_on_soft_17": self.stand_on_soft_17,
            "blackjack_payout_ratio": self.blackjack_payout_ratio,
            "allow_double_after_split": self.allow_double_after_split,
            "seed": self.seed,
            "paired_shoes": self.paired_shoes,
            "strategies": [row.to_dict() for row in self.strategies],
            "approximation_note": self.approximation_note,
        }


def compute_legal_actions(hand: Hand, config: GameConfig) -> tuple[PlayerAction, ...]:
    """Return exact legal PlayerActions for `hand` under `config`."""
    if hand.is_finished:
        return ()
    actions: list[PlayerAction] = [PlayerAction.HIT, PlayerAction.STAND]
    if hand.can_double_down(allow_after_split=config.allow_double_after_split):
        actions.append(PlayerAction.DOUBLE_DOWN)
    if hand.can_split(allow_resplit=config.allow_resplit, by_value=config.split_by_value):
        actions.append(PlayerAction.SPLIT)
    return tuple(actions)


def build_ai_observation_from_public_state(
    public_state: PublicGameState,
    *,
    ai_player_id: str,
    ai_name: str,
    config: GameConfig,
    visible_history_cards: Sequence[Card] = (),
) -> AIObservation:
    """Construct an AIObservation strictly from viewer-isolated PublicGameState."""
    if public_state.phase is not GamePhase.PLAYER_TURN:
        raise ValueError("Cannot build AI observation when phase is not PLAYER_TURN.")
    if public_state.active_player_id != ai_player_id:
        raise ValueError(f"Active player is '{public_state.active_player_id}', not '{ai_player_id}'.")

    dealer_cards = public_state.dealer.cards
    if not dealer_cards or dealer_cards[0].hidden or dealer_cards[0].rank is None or dealer_cards[0].suit is None:
        raise ValueError("Dealer upcard is not visible.")
    dealer_upcard = Card(dealer_cards[0].rank, dealer_cards[0].suit)

    player_view = next((p for p in public_state.players if p.player_id == ai_player_id), None)
    if player_view is None:
        raise ValueError(f"Player '{ai_player_id}' not found in public state.")
    hand_idx = public_state.active_hand_index
    if hand_idx is None or hand_idx >= len(player_view.hands):
        raise ValueError("Active hand index out of range.")

    hand_view = player_view.hands[hand_idx]
    if any(cv.hidden or cv.rank is None or cv.suit is None for cv in hand_view.cards):
        raise ValueError("AI hand cards are not visible to AI viewer.")

    hand_cards = [Card(cv.rank, cv.suit) for cv in hand_view.cards if cv.rank and cv.suit]
    hand = Hand(
        hand_cards,
        bet=hand_view.bet,
        is_split_hand=hand_view.is_split_hand,
        is_split_aces=hand_view.is_split_aces,
    )
    if hand_view.is_doubled:
        hand._is_doubled = True
    if hand_view.is_stood:
        hand._is_stood = True

    legal_actions = compute_legal_actions(hand, config)

    # Collect ONLY cards strictly visible to this AI seat (plus visible discard history)
    visible: list[Card] = list(visible_history_cards)
    for dcv in dealer_cards:
        if not dcv.hidden and dcv.rank is not None and dcv.suit is not None:
            visible.append(Card(dcv.rank, dcv.suit))
    for pv in public_state.players:
        for hv in pv.hands:
            for cv in hv.cards:
                if not cv.hidden and cv.rank is not None and cv.suit is not None:
                    visible.append(Card(cv.rank, cv.suit))

    return AIObservation(
        ai_name=ai_name,
        hand=hand,
        dealer_upcard=dealer_upcard,
        legal_actions=legal_actions,
        visible_cards=tuple(visible),
        num_decks=public_state.num_decks,
        stand_on_soft_17=config.stand_on_soft_17,
        blackjack_payout_ratio=config.blackjack_payout_ratio,
        allow_double_after_split=config.allow_double_after_split,
        dealer_peek_for_blackjack=config.dealer_peek_for_blackjack,
        split_by_value=config.split_by_value,
    )


class BaseBlackjackAI:
    """Interface for built-in local Blackjack AI agents."""

    ai_type: AIType

    def __init__(self, name: str | None = None) -> None:
        self.name: str = name or self.ai_type.value

    def decide(self, observation: AIObservation) -> AIDecision:
        raise NotImplementedError


class BasicStrategyAI(BaseBlackjackAI):
    """Deterministic AI strictly following the Blackjack Lab Basic Strategy tables."""

    ai_type = AIType.BASIC_STRATEGY

    def decide(self, observation: AIObservation) -> AIDecision:
        if not observation.legal_actions:
            raise ValueError("No legal actions available for finished hand.")

        decision = recommend_action(
            observation.hand,
            observation.dealer_upcard,
            stand_on_soft_17=observation.stand_on_soft_17,
            allow_double_after_split=observation.allow_double_after_split,
            allow_resplit=False,
            split_by_value=observation.split_by_value,
        )

        chosen = decision.recommended_action
        if chosen not in observation.legal_actions:
            if decision.ideal_action in observation.legal_actions:
                chosen = decision.ideal_action
            elif PlayerAction.STAND in observation.legal_actions:
                chosen = PlayerAction.STAND
            else:
                chosen = observation.legal_actions[0]

        rationale = (
            f"Basic Strategy ({decision.player_key} vs {decision.dealer_upcard}): "
            f"{decision.rationale}"
        )
        return AIDecision(
            ai_name=self.name,
            ai_type=self.ai_type,
            chosen_action=chosen,
            legal_actions=observation.legal_actions,
            rationale=rationale,
            action_evs=None,
            is_approximate=False,
        )


class RandomAI(BaseBlackjackAI):
    """Uniform random agent choosing exclusively from legal actions with injectable RNG."""

    ai_type = AIType.RANDOM

    def __init__(self, name: str | None = None, rng: random.Random | None = None) -> None:
        super().__init__(name=name)
        self._rng: random.Random = rng if rng is not None else random.Random()

    def decide(self, observation: AIObservation) -> AIDecision:
        if not observation.legal_actions:
            raise ValueError("No legal actions available for finished hand.")

        chosen = self._rng.choice(observation.legal_actions)
        pool_text = ", ".join(act.value for act in observation.legal_actions)
        return AIDecision(
            ai_name=self.name,
            ai_type=self.ai_type,
            chosen_action=chosen,
            legal_actions=observation.legal_actions,
            rationale=f"Uniform random choice from legal actions [{pool_text}].",
            action_evs=None,
            is_approximate=False,
        )


def _card_point_bucket(card: Card) -> int:
    if card.is_ace:
        return 11
    if card.is_ten_value:
        return 10
    return card.min_value


def _advance_hand_state(total: int, is_soft: bool, card_val: int) -> tuple[int, bool]:
    """Return next (total, is_soft) after drawing a card of value `card_val` (2..11)."""
    if card_val == 11:
        if total + 11 <= 21:
            return (total + 11, True)
        if is_soft and total + 1 > 21:
            return (total + 1 - 10, False)
        return (total + 1, is_soft)

    raw = total + card_val
    if raw > 21 and is_soft:
        return (raw - 10, False)
    return (raw, is_soft)


def _remaining_weights(
    num_decks: int,
    visible_cards: Sequence[Card],
) -> tuple[dict[int, float], dict[int, int]]:
    """Compute remaining card counts and normalized draw probabilities per point value."""
    counts: dict[int, int] = {
        2: 4 * num_decks,
        3: 4 * num_decks,
        4: 4 * num_decks,
        5: 4 * num_decks,
        6: 4 * num_decks,
        7: 4 * num_decks,
        8: 4 * num_decks,
        9: 4 * num_decks,
        10: 16 * num_decks,
        11: 4 * num_decks,
    }
    for card in visible_cards:
        bucket = _card_point_bucket(card)
        if counts[bucket] > 0:
            counts[bucket] -= 1

    total_rem = sum(counts.values())
    if total_rem <= 0:
        # Defensive fallback to standard single-deck ratios if counts depleted
        base = {v: (16 if v == 10 else 4) for v in POINT_VALUES}
        denom = 52.0
        return ({v: base[v] / denom for v in POINT_VALUES}, base)

    probs = {v: counts[v] / total_rem for v in POINT_VALUES}
    return (probs, counts)


def _compute_dealer_outcome_distribution(
    dealer_upcard: Card,
    *,
    counts: dict[int, int],
    stand_on_soft_17: bool,
    dealer_peek_for_blackjack: bool,
) -> dict[str, float]:
    """Compute conditional dealer final probabilities given visible upcard and remaining counts.

    Returns distribution across keys: '17', '18', '19', '20', '21', 'BJ', 'BUST'.
    """
    up_val = _card_point_bucket(dealer_upcard)
    hole_weights: dict[int, int] = {}
    for hv, cnt in counts.items():
        if cnt <= 0:
            continue
        if dealer_peek_for_blackjack:
            if up_val == 11 and hv == 10:
                continue
            if up_val == 10 and hv == 11:
                continue
        hole_weights[hv] = cnt

    hole_denom = sum(hole_weights.values())
    if hole_denom <= 0:
        # Fallback if extreme depleted deck
        hole_weights = {v: (16 if v == 10 else 4) for v in POINT_VALUES}
        if dealer_peek_for_blackjack:
            if up_val == 11:
                hole_weights.pop(10, None)
            elif up_val == 10:
                hole_weights.pop(11, None)
        hole_denom = sum(hole_weights.values())

    dist: dict[str, float] = {
        "17": 0.0,
        "18": 0.0,
        "19": 0.0,
        "20": 0.0,
        "21": 0.0,
        "BJ": 0.0,
        "BUST": 0.0,
    }

    for hv, h_cnt in hole_weights.items():
        p_hole = h_cnt / hole_denom
        # Adjust composition for the dealer's drawn hole card before further dealer hits
        adj_counts = dict(counts)
        if adj_counts[hv] > 0:
            adj_counts[hv] -= 1
        adj_total = sum(adj_counts.values())
        if adj_total > 0:
            draw_probs = {v: adj_counts[v] / adj_total for v in POINT_VALUES}
        else:
            draw_probs = {v: (16 / 52.0 if v == 10 else 4 / 52.0) for v in POINT_VALUES}

        init_total, init_soft = _advance_hand_state(up_val, up_val == 11, hv)
        if init_total == 21:
            dist["BJ"] += p_hole
            continue

        memo: dict[tuple[int, bool], dict[str, float]] = {}

        def dealer_rec(total: int, is_soft: bool) -> dict[str, float]:
            if total > 21:
                return {"17": 0.0, "18": 0.0, "19": 0.0, "20": 0.0, "21": 0.0, "BJ": 0.0, "BUST": 1.0}
            if total >= 18 or (total == 17 and (not is_soft or stand_on_soft_17)):
                out = {"17": 0.0, "18": 0.0, "19": 0.0, "20": 0.0, "21": 0.0, "BJ": 0.0, "BUST": 0.0}
                out[str(total)] = 1.0
                return out

            key = (total, is_soft)
            if key in memo:
                return memo[key]

            acc = {"17": 0.0, "18": 0.0, "19": 0.0, "20": 0.0, "21": 0.0, "BJ": 0.0, "BUST": 0.0}
            for dv, p_dv in draw_probs.items():
                if p_dv <= 0.0:
                    continue
                nt, ns = _advance_hand_state(total, is_soft, dv)
                sub = dealer_rec(nt, ns)
                for k in acc:
                    acc[k] += p_dv * sub[k]
            memo[key] = acc
            return acc

        sub_dist = dealer_rec(init_total, init_soft)
        for k in dist:
            dist[k] += p_hole * sub_dist[k]

    return dist


def _stand_ev_against_dealer(player_total: int, dealer_dist: dict[str, float]) -> float:
    """Expected net profit (per 1.0 bet unit) of standing with `player_total` (non-natural)."""
    if player_total > 21:
        return -1.0
    ev = dealer_dist["BUST"] - dealer_dist["BJ"]
    for d_score in (17, 18, 19, 20, 21):
        p_d = dealer_dist[str(d_score)]
        if player_total > d_score:
            ev += p_d
        elif player_total < d_score:
            ev -= p_d
    return ev


def compute_action_evs(observation: AIObservation) -> dict[PlayerAction, float]:
    """Estimate EV (in units of base hand bet) for every legal action via composition-weighted DP."""
    probs, counts = _remaining_weights(observation.num_decks, observation.visible_cards)
    dealer_dist = _compute_dealer_outcome_distribution(
        observation.dealer_upcard,
        counts=counts,
        stand_on_soft_17=observation.stand_on_soft_17,
        dealer_peek_for_blackjack=observation.dealer_peek_for_blackjack,
    )

    total, is_soft = observation.hand.evaluate()

    # Optimal post-hit continuation DP: V(t, soft) = max(EV_stand, EV_hit)
    v_memo: dict[tuple[int, bool], float] = {}

    def continuation_ev(t: int, soft: bool) -> float:
        if t > 21:
            return -1.0
        if t == 21:
            return _stand_ev_against_dealer(21, dealer_dist)
        key = (t, soft)
        if key in v_memo:
            return v_memo[key]

        ev_s = _stand_ev_against_dealer(t, dealer_dist)
        ev_h = 0.0
        for dv, p_dv in probs.items():
            if p_dv <= 0.0:
                continue
            nt, ns = _advance_hand_state(t, soft, dv)
            ev_h += p_dv * continuation_ev(nt, ns)
        best = max(ev_s, ev_h)
        v_memo[key] = best
        return best

    evs: dict[PlayerAction, float] = {}

    if PlayerAction.STAND in observation.legal_actions:
        evs[PlayerAction.STAND] = _stand_ev_against_dealer(total, dealer_dist)

    if PlayerAction.HIT in observation.legal_actions:
        hit_ev = 0.0
        for dv, p_dv in probs.items():
            if p_dv <= 0.0:
                continue
            nt, ns = _advance_hand_state(total, is_soft, dv)
            hit_ev += p_dv * continuation_ev(nt, ns)
        evs[PlayerAction.HIT] = hit_ev

    if PlayerAction.DOUBLE_DOWN in observation.legal_actions:
        dbl_ev = 0.0
        for dv, p_dv in probs.items():
            if p_dv <= 0.0:
                continue
            nt, _ = _advance_hand_state(total, is_soft, dv)
            dbl_ev += p_dv * 2.0 * _stand_ev_against_dealer(nt, dealer_dist)
        evs[PlayerAction.DOUBLE_DOWN] = dbl_ev

    if PlayerAction.SPLIT in observation.legal_actions:
        c1, _ = observation.hand.cards
        pair_val = _card_point_bucket(c1)
        is_aces = pair_val == 11
        single_split_ev = 0.0
        for dv, p_dv in probs.items():
            if p_dv <= 0.0:
                continue
            nt, ns = _advance_hand_state(pair_val, is_aces, dv)
            if is_aces:
                # Split Aces receive one card only and A+10 pays 1:1 (not Natural BJ).
                single_split_ev += p_dv * _stand_ev_against_dealer(nt, dealer_dist)
            else:
                ev_after_draw = continuation_ev(nt, ns)
                if observation.allow_double_after_split and nt < 21:
                    das_ev = 0.0
                    for d2, p_d2 in probs.items():
                        if p_d2 <= 0.0:
                            continue
                        nt2, _ = _advance_hand_state(nt, ns, d2)
                        das_ev += p_d2 * 2.0 * _stand_ev_against_dealer(nt2, dealer_dist)
                    ev_after_draw = max(ev_after_draw, das_ev)
                single_split_ev += p_dv * ev_after_draw
        evs[PlayerAction.SPLIT] = 2.0 * single_split_ev

    return evs


class EVMaximizerAI(BaseBlackjackAI):
    """Composition-aware Expected Value maximizer using visible-card finite-deck DP."""

    ai_type = AIType.EV_MAXIMIZER

    def decide(self, observation: AIObservation) -> AIDecision:
        if not observation.legal_actions:
            raise ValueError("No legal actions available for finished hand.")

        action_evs = compute_action_evs(observation)
        chosen = max(observation.legal_actions, key=lambda act: action_evs[act])
        rounded_evs = {act.value: round(val, 4) for act, val in action_evs.items()}
        ev_summary = ", ".join(
            f"{act.value}={val:+.4f}"
            for act, val in sorted(action_evs.items(), key=lambda kv: kv[1], reverse=True)
        )
        total, is_soft = observation.hand.evaluate()
        hand_desc = f"{'Soft' if is_soft else 'Hard'} {total}"
        rationale = (
            f"Composition DP ({observation.num_decks}D, {len(observation.visible_cards)} seen cards) "
            f"for {hand_desc} vs {observation.dealer_upcard.rank.value}: "
            f"selected {chosen.value} ({ev_summary})."
        )
        return AIDecision(
            ai_name=self.name,
            ai_type=self.ai_type,
            chosen_action=chosen,
            legal_actions=observation.legal_actions,
            rationale=rationale,
            action_evs=rounded_evs,
            is_approximate=True,
            approximation_note=EV_APPROXIMATION_DISCLOSURE,
        )


def create_ai_agent(
    ai_type: AIType | str,
    *,
    name: str | None = None,
    rng: random.Random | None = None,
) -> BaseBlackjackAI:
    """Instantiate a built-in AI agent by type."""
    resolved = AIType(ai_type) if not isinstance(ai_type, AIType) else ai_type
    if resolved is AIType.BASIC_STRATEGY:
        return BasicStrategyAI(name=name or "Basic Strategy AI")
    if resolved is AIType.EV_MAXIMIZER:
        return EVMaximizerAI(name=name or "EV Maximizer AI")
    if resolved is AIType.RANDOM:
        return RandomAI(name=name or "Random AI", rng=rng)
    raise ValueError(f"Unsupported AI type: {ai_type}")


def run_ai_round_in_game(
    game: BlackjackGame,
    *,
    ai_agents: dict[str, BaseBlackjackAI],
    bets: dict[str, float] | float,
    round_number: int = 1,
    visible_history_by_viewer: dict[str, list[Card]] | None = None,
) -> list[AIDecisionRecord]:
    """Play a single round in `game` for AI-controlled seats and return complete decision records.

    All AI observations are derived exclusively from `game.get_public_state(viewer_id=...)`.
    """
    game.start_round(bets)
    records: list[AIDecisionRecord] = []

    while game.phase is GamePhase.PLAYER_TURN:
        pid = game.active_player_id
        hand_idx = game.active_hand_index
        if pid is None or hand_idx is None:
            break
        if pid not in ai_agents:
            raise ValueError(f"Active player '{pid}' is not managed by an AI agent.")

        pub = game.get_public_state(viewer_id=pid)
        history = visible_history_by_viewer.get(pid, ()) if visible_history_by_viewer else ()
        agent = ai_agents[pid]
        obs = build_ai_observation_from_public_state(
            pub,
            ai_player_id=pid,
            ai_name=agent.name,
            config=game.config,
            visible_history_cards=history,
        )
        decision = agent.decide(obs)

        hand_cards_str = [c.rank.value for c in obs.hand.cards]
        hand_total, hand_soft = obs.hand.evaluate()

        game.perform_action(decision.chosen_action, player_id=pid)

        records.append(
            AIDecisionRecord(
                round_number=round_number,
                player_id=pid,
                ai_name=agent.name,
                ai_type=agent.ai_type.value,
                hand_index=hand_idx,
                hand_cards=hand_cards_str,
                hand_total=hand_total,
                hand_is_soft=hand_soft,
                dealer_upcard=obs.dealer_upcard.rank.value,
                legal_actions=[a.value for a in decision.legal_actions],
                chosen_action=decision.chosen_action.value,
                rationale=decision.rationale,
                action_evs=decision.action_evs,
            )
        )

    # Attach final settled outcomes back to each decision record
    settled_state = game.get_public_state()
    if settled_state.phase is GamePhase.SETTLED:
        seat_map = {p.player_id: p for p in settled_state.players}
        for rec in records:
            pv = seat_map.get(rec.player_id)
            if pv and pv.hands:
                target_hand = (
                    pv.hands[rec.hand_index]
                    if rec.hand_index < len(pv.hands)
                    else pv.hands[0]
                )
                if target_hand.settlement is not None:
                    rec.outcome = target_hand.settlement.outcome.value
                    rec.net_profit = round(
                        sum(h.settlement.net_profit for h in pv.hands if h.settlement is not None),
                        2,
                    )

        # Record visible cards from settled round for shoe history (until next reshuffle)
        if visible_history_by_viewer is not None:
            for pid, hist in visible_history_by_viewer.items():
                view = game.get_public_state(viewer_id=pid)
                for dcv in view.dealer.cards:
                    if not dcv.hidden and dcv.rank and dcv.suit:
                        hist.append(Card(dcv.rank, dcv.suit))
                for pv in view.players:
                    for hv in pv.hands:
                        for cv in hv.cards:
                            if not cv.hidden and cv.rank and cv.suit:
                                hist.append(Card(cv.rank, cv.suit))

    return records


def compare_ai_strategies(
    *,
    num_rounds: int = 500,
    num_decks: int = 1,
    penetration: float = 0.75,
    stand_on_soft_17: bool = True,
    blackjack_payout_ratio: float = 1.5,
    allow_double_after_split: bool = True,
    bet_unit: float = 100.0,
    seed: int | None = 2026,
    ai_types: Sequence[AIType | str] = (
        AIType.BASIC_STRATEGY,
        AIType.EV_MAXIMIZER,
        AIType.RANDOM,
    ),
) -> AIComparisonResult:
    """Evaluate AI strategies across identical seeded shoes and identical BlackjackGame rules."""
    if not (50 <= num_rounds <= 5000):
        raise ValueError("num_rounds must be between 50 and 5000.")
    if not (1 <= num_decks <= 8):
        raise ValueError("num_decks must be between 1 and 8.")
    if not math.isfinite(penetration) or not (0.2 <= penetration <= 0.95):
        raise ValueError("penetration must be between 0.2 and 0.95.")
    if not math.isfinite(bet_unit) or bet_unit <= 0:
        raise ValueError("bet_unit must be positive.")

    resolved_seed = seed if seed is not None else random.randrange(1, 1_000_000)
    rows: list[AIStrategyBenchmarkRow] = []

    for raw_ai_type in ai_types:
        ai_enum = AIType(raw_ai_type) if not isinstance(raw_ai_type, AIType) else raw_ai_type
        shoe = Shoe(
            num_decks=num_decks,
            penetration=penetration,
            rng=random.Random(resolved_seed),
            auto_shuffle=True,
        )
        config = GameConfig(
            stand_on_soft_17=stand_on_soft_17,
            blackjack_payout_ratio=blackjack_payout_ratio,
            allow_double_after_split=allow_double_after_split,
            num_decks=num_decks,
            penetration=penetration,
            auto_reshuffle_shoe=True,
        )
        pid = "ai_bench"
        game = BlackjackGame(player_ids=[pid], deck=shoe, config=config)
        agent_rng = random.Random(resolved_seed + 17)
        agent = create_ai_agent(ai_enum, rng=agent_rng)
        history: list[Card] = []

        total_hands = 0
        wins = 0
        losses = 0
        pushes = 0
        busts = 0
        blackjacks = 0
        total_net = 0.0
        total_wagered = 0.0
        mean_unit_net = 0.0
        m2_unit_net = 0.0

        for r_idx in range(1, num_rounds + 1):
            cards_needed = 4
            if shoe.needs_reshuffle or shoe.remaining < cards_needed:
                history.clear()

            run_ai_round_in_game(
                game,
                ai_agents={pid: agent},
                bets={pid: bet_unit},
                round_number=r_idx,
                visible_history_by_viewer={pid: history},
            )
            settled = game.get_public_state(viewer_id=pid)
            round_net = 0.0
            for hv in settled.players[0].hands:
                if hv.settlement is None:
                    continue
                total_hands += 1
                total_wagered += hv.settlement.bet
                total_net += hv.settlement.net_profit
                round_net += hv.settlement.net_profit
                out = hv.settlement.outcome
                if out is HandOutcome.NATURAL_BLACKJACK:
                    blackjacks += 1
                    wins += 1
                elif out is HandOutcome.WIN:
                    wins += 1
                elif out is HandOutcome.PUSH:
                    pushes += 1
                elif out is HandOutcome.BUST:
                    busts += 1
                    losses += 1
                else:
                    losses += 1

            # Welford variance per round in bet units
            unit_net = round_net / bet_unit
            delta = unit_net - mean_unit_net
            mean_unit_net += delta / r_idx
            delta2 = unit_net - mean_unit_net
            m2_unit_net += delta * delta2

        variance = m2_unit_net / max(1, num_rounds - 1)
        std_dev_units = math.sqrt(variance)
        std_err_units = math.sqrt(variance / num_rounds)
        ev_per_unit = total_net / (num_rounds * bet_unit)

        rows.append(
            AIStrategyBenchmarkRow(
                ai_type=ai_enum.value,
                ai_name=agent.name,
                total_rounds=num_rounds,
                total_hands=total_hands,
                win_rate=wins / max(1, total_hands),
                loss_rate=losses / max(1, total_hands),
                push_rate=pushes / max(1, total_hands),
                bust_rate=busts / max(1, total_hands),
                blackjack_rate=blackjacks / max(1, total_hands),
                average_ev_percent=ev_per_unit * 100.0,
                ev_per_unit=ev_per_unit,
                std_dev_percent=std_dev_units * 100.0,
                std_error_percent=std_err_units * 100.0,
                total_net_profit=total_net,
                total_wagered=total_wagered,
            )
        )

    return AIComparisonResult(
        num_rounds=num_rounds,
        num_decks=num_decks,
        penetration=penetration,
        stand_on_soft_17=stand_on_soft_17,
        blackjack_payout_ratio=blackjack_payout_ratio,
        allow_double_after_split=allow_double_after_split,
        seed=resolved_seed,
        paired_shoes=True,
        strategies=tuple(rows),
        approximation_note=EV_APPROXIMATION_DISCLOSURE,
    )
