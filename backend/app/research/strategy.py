"""Mathematically optimal Blackjack Basic Strategy tables and action advisor."""

from dataclasses import dataclass

from app.engine.cards import Card
from app.engine.enums import PlayerAction, Rank
from app.engine.hand import Hand

DEALER_UPCARD_LABELS: tuple[str, ...] = (
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "A",
)


@dataclass(frozen=True, slots=True)
class StrategyDecision:
    """Recommended Basic Strategy action with context and fallback."""

    recommended_action: PlayerAction
    ideal_action: PlayerAction
    hand_category: str
    player_key: str
    dealer_upcard: str
    rationale: str

    def to_dict(self) -> dict[str, str]:
        """Serialize decision to JSON-friendly dictionary."""
        return {
            "recommended_action": self.recommended_action.value,
            "ideal_action": self.ideal_action.value,
            "hand_category": self.hand_category,
            "player_key": self.player_key,
            "dealer_upcard": self.dealer_upcard,
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class StrategyMatrix:
    """Complete Basic Strategy lookup matrices for Hard, Soft, and Pair hands."""

    stand_on_soft_17: bool
    allow_double_after_split: bool
    dealer_upcards: tuple[str, ...]
    hard: dict[str, dict[str, str]]
    soft: dict[str, dict[str, str]]
    pairs: dict[str, dict[str, str]]

    def to_dict(self) -> dict[str, object]:
        """Serialize strategy matrix to JSON-friendly dictionary."""
        return {
            "stand_on_soft_17": self.stand_on_soft_17,
            "allow_double_after_split": self.allow_double_after_split,
            "dealer_upcards": list(self.dealer_upcards),
            "hard": self.hard,
            "soft": self.soft,
            "pairs": self.pairs,
        }


def _upcard_to_value(upcard: Card | Rank | int | str) -> tuple[int, str]:
    """Normalize dealer upcard to (numeric_value 2..11, canonical label)."""
    if isinstance(upcard, Card):
        rank = upcard.rank
    elif isinstance(upcard, Rank):
        rank = upcard
    elif isinstance(upcard, int):
        if upcard in (1, 11):
            return (11, "A")
        if 2 <= upcard <= 10:
            return (upcard, str(upcard))
        raise ValueError(f"Dealer upcard value must be 2..11, got {upcard}.")
    elif isinstance(upcard, str):
        cleaned = upcard.strip().upper()
        if cleaned == "A":
            return (11, "A")
        if cleaned in ("J", "Q", "K", "10"):
            return (10, "10")
        if cleaned.isdigit() and 2 <= int(cleaned) <= 9:
            return (int(cleaned), cleaned)
        raise ValueError(f"Invalid dealer upcard string: '{upcard}'.")
    else:
        raise TypeError(f"Unsupported dealer upcard type: {type(upcard).__name__}")

    if rank is Rank.ACE:
        return (11, "A")
    if rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING):
        return (10, "10")
    val = int(rank.value)
    return (val, str(val))


def _should_split_pair(
    pair_value: int,
    dealer_val: int,
    *,
    allow_double_after_split: bool,
) -> bool:
    """Return True if a pair of `pair_value` (2..11) should split vs `dealer_val`."""
    if pair_value in (11, 8):
        return True
    if pair_value in (10, 5):
        return False
    if pair_value == 9:
        return dealer_val in (2, 3, 4, 5, 6, 8, 9)
    if pair_value == 7:
        return 2 <= dealer_val <= 7
    if pair_value == 6:
        return (2 <= dealer_val <= 6) if allow_double_after_split else (3 <= dealer_val <= 6)
    if pair_value == 4:
        return allow_double_after_split and dealer_val in (5, 6)
    if pair_value in (2, 3):
        return (2 <= dealer_val <= 7) if allow_double_after_split else (4 <= dealer_val <= 7)
    return False


def _soft_action(
    total: int,
    dealer_val: int,
    *,
    stand_on_soft_17: bool,
) -> tuple[PlayerAction, PlayerAction, str]:
    """Return (ideal_action, fallback_if_no_double, rationale) for a soft total (12..21)."""
    if total >= 20:
        return (PlayerAction.STAND, PlayerAction.STAND, f"Soft {total} is strong; always stand.")
    if total == 19:
        if not stand_on_soft_17 and dealer_val == 6:
            return (
                PlayerAction.DOUBLE_DOWN,
                PlayerAction.STAND,
                "H17 rule: double Soft 19 against dealer 6 (or stand).",
            )
        return (PlayerAction.STAND, PlayerAction.STAND, "Soft 19 stands against all upcards under S17.")
    if total == 18:
        if not stand_on_soft_17 and dealer_val == 2:
            return (
                PlayerAction.DOUBLE_DOWN,
                PlayerAction.STAND,
                "H17 rule: double Soft 18 against dealer 2 (or stand).",
            )
        if 3 <= dealer_val <= 6:
            return (
                PlayerAction.DOUBLE_DOWN,
                PlayerAction.STAND,
                f"Soft 18 vs weak dealer {dealer_val}: maximize value with Double Down (stand if ineligible).",
            )
        if dealer_val in (2, 7, 8):
            return (
                PlayerAction.STAND,
                PlayerAction.STAND,
                f"Soft 18 vs dealer {dealer_val}: standing gives positive/neutral expectation.",
            )
        return (
            PlayerAction.HIT,
            PlayerAction.HIT,
            "Soft 18 vs strong 9/10/A upcard: hit to improve without bust risk.",
        )
    if total == 17:
        if 3 <= dealer_val <= 6:
            return (
                PlayerAction.DOUBLE_DOWN,
                PlayerAction.HIT,
                f"Soft 17 vs dealer {dealer_val}: double when allowed, otherwise hit.",
            )
        return (PlayerAction.HIT, PlayerAction.HIT, "Soft 17: hit to improve.")
    if total in (15, 16):
        if 4 <= dealer_val <= 6:
            return (
                PlayerAction.DOUBLE_DOWN,
                PlayerAction.HIT,
                f"Soft {total} vs dealer {dealer_val}: double against bust-prone upcard, else hit.",
            )
        return (PlayerAction.HIT, PlayerAction.HIT, f"Soft {total}: hit to build hand.")
    if total in (13, 14) and dealer_val in (5, 6):
        return (
            PlayerAction.DOUBLE_DOWN,
            PlayerAction.HIT,
            f"Soft {total} vs dealer {dealer_val}: double against weak 5/6, else hit.",
        )
    return (PlayerAction.HIT, PlayerAction.HIT, f"Soft {total}: hit freely with zero bust risk.")


def _hard_action(
    total: int,
    dealer_val: int,
    *,
    stand_on_soft_17: bool,
) -> tuple[PlayerAction, PlayerAction, str]:
    """Return (ideal_action, fallback_if_no_double, rationale) for a hard total (4..21)."""
    if total >= 17:
        return (PlayerAction.STAND, PlayerAction.STAND, f"Hard {total}: always stand.")
    if 13 <= total <= 16:
        if 2 <= dealer_val <= 6:
            return (
                PlayerAction.STAND,
                PlayerAction.STAND,
                f"Hard {total} vs dealer {dealer_val}: stand and let dealer bust.",
            )
        return (
            PlayerAction.HIT,
            PlayerAction.HIT,
            f"Hard {total} vs strong dealer upcard: hit despite bust risk.",
        )
    if total == 12:
        if 4 <= dealer_val <= 6:
            return (
                PlayerAction.STAND,
                PlayerAction.STAND,
                f"Hard 12 vs dealer {dealer_val}: stand against high dealer bust probability.",
            )
        return (
            PlayerAction.HIT,
            PlayerAction.HIT,
            f"Hard 12 vs dealer {dealer_val}: hit (only 10-value cards bust).",
        )
    if total == 11:
        if dealer_val == 11 and stand_on_soft_17:
            return (
                PlayerAction.HIT,
                PlayerAction.HIT,
                "Hard 11 vs Ace under S17 (multi-deck): hit.",
            )
        return (
            PlayerAction.DOUBLE_DOWN,
            PlayerAction.HIT,
            "Hard 11: optimal Double Down spot (hit if double unavailable).",
        )
    if total == 10:
        if 2 <= dealer_val <= 9:
            return (
                PlayerAction.DOUBLE_DOWN,
                PlayerAction.HIT,
                f"Hard 10 vs dealer {dealer_val}: double for value (hit if unavailable).",
            )
        return (
            PlayerAction.HIT,
            PlayerAction.HIT,
            "Hard 10 vs dealer 10/A: hit rather than doubling into strength.",
        )
    if total == 9:
        if 3 <= dealer_val <= 6:
            return (
                PlayerAction.DOUBLE_DOWN,
                PlayerAction.HIT,
                f"Hard 9 vs dealer {dealer_val}: double against weak upcard (hit if unavailable).",
            )
        return (PlayerAction.HIT, PlayerAction.HIT, "Hard 9: hit to build total.")
    return (PlayerAction.HIT, PlayerAction.HIT, f"Hard {total}: always hit.")


def recommend_action(
    hand: Hand,
    dealer_upcard: Card | Rank | int | str,
    *,
    stand_on_soft_17: bool = True,
    allow_double_after_split: bool = True,
    allow_resplit: bool = False,
    split_by_value: bool = True,
) -> StrategyDecision:
    """Return the Basic Strategy recommendation for a given Hand and dealer upcard."""
    dealer_val, dealer_label = _upcard_to_value(dealer_upcard)
    can_double = hand.can_double_down(allow_after_split=allow_double_after_split)
    can_split = hand.can_split(allow_resplit=allow_resplit, by_value=split_by_value)

    if can_split and len(hand) == 2:
        c1, c2 = hand.cards
        if c1.base_value == c2.base_value:
            pair_val = c1.base_value
            pair_label = "A,A" if pair_val == 11 else f"{pair_val},{pair_val}"
            if _should_split_pair(
                pair_val,
                dealer_val,
                allow_double_after_split=allow_double_after_split,
            ):
                return StrategyDecision(
                    recommended_action=PlayerAction.SPLIT,
                    ideal_action=PlayerAction.SPLIT,
                    hand_category="pair",
                    player_key=pair_label,
                    dealer_upcard=dealer_label,
                    rationale=f"Pair {pair_label} vs dealer {dealer_label}: splitting maximizes EV.",
                )

    total, is_soft = hand.evaluate()
    if is_soft:
        ideal, fallback, rationale = _soft_action(
            total, dealer_val, stand_on_soft_17=stand_on_soft_17
        )
        category = "soft"
        other_val = total - 11
        player_key = f"A,{other_val}" if len(hand) == 2 else f"Soft {total}"
    else:
        ideal, fallback, rationale = _hard_action(
            total, dealer_val, stand_on_soft_17=stand_on_soft_17
        )
        category = "hard"
        player_key = f"Hard {total}"

    recommended = ideal if (ideal is not PlayerAction.DOUBLE_DOWN or can_double) else fallback
    return StrategyDecision(
        recommended_action=recommended,
        ideal_action=ideal,
        hand_category=category,
        player_key=player_key,
        dealer_upcard=dealer_label,
        rationale=rationale,
    )


def _action_code(action: PlayerAction) -> str:
    return {
        PlayerAction.HIT: "H",
        PlayerAction.STAND: "S",
        PlayerAction.DOUBLE_DOWN: "D",
        PlayerAction.SPLIT: "P",
    }[action]


def export_strategy_matrix(
    *,
    stand_on_soft_17: bool = True,
    allow_double_after_split: bool = True,
) -> StrategyMatrix:
    """Generate full Hard, Soft, and Pair Basic Strategy matrices for UI visualization."""
    hard_rows: dict[str, dict[str, str]] = {}
    for total in range(20, 4, -1):
        row: dict[str, str] = {}
        for d_label in DEALER_UPCARD_LABELS:
            d_val, _ = _upcard_to_value(d_label)
            ideal, _, _ = _hard_action(total, d_val, stand_on_soft_17=stand_on_soft_17)
            row[d_label] = _action_code(ideal)
        hard_rows[str(total)] = row

    soft_rows: dict[str, dict[str, str]] = {}
    for other in range(9, 1, -1):
        total = 11 + other
        row = {}
        for d_label in DEALER_UPCARD_LABELS:
            d_val, _ = _upcard_to_value(d_label)
            ideal, _, _ = _soft_action(total, d_val, stand_on_soft_17=stand_on_soft_17)
            row[d_label] = _action_code(ideal)
        soft_rows[f"A,{other}"] = row

    pair_rows: dict[str, dict[str, str]] = {}
    pair_specs: list[tuple[str, int]] = [
        ("A,A", 11),
        ("10,10", 10),
        ("9,9", 9),
        ("8,8", 8),
        ("7,7", 7),
        ("6,6", 6),
        ("5,5", 5),
        ("4,4", 4),
        ("3,3", 3),
        ("2,2", 2),
    ]
    for p_label, p_val in pair_specs:
        row = {}
        for d_label in DEALER_UPCARD_LABELS:
            d_val, _ = _upcard_to_value(d_label)
            if _should_split_pair(
                p_val, d_val, allow_double_after_split=allow_double_after_split
            ):
                row[d_label] = "P"
            elif p_val == 11:
                row[d_label] = "H"
            else:
                ideal, _, _ = _hard_action(
                    p_val * 2, d_val, stand_on_soft_17=stand_on_soft_17
                )
                row[d_label] = _action_code(ideal)
        pair_rows[p_label] = row

    return StrategyMatrix(
        stand_on_soft_17=stand_on_soft_17,
        allow_double_after_split=allow_double_after_split,
        dealer_upcards=DEALER_UPCARD_LABELS,
        hard=hard_rows,
        soft=soft_rows,
        pairs=pair_rows,
    )
