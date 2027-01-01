"""Per-state Regret & decision error analyzer for Blackjack Lab.

Diagnoses whether model regret comes from:
- Many low-impact disagreements (close EV spots where Oracle & model differ by < 0.02 units), OR
- A small number of high-impact blunders (regret >= 0.10 units).

Strictly separates Exact Combinatorial Oracle states from Hybrid Monte Carlo states.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Sequence

from app.ml.regret_stats import RegretSummary, summarize_regrets
from app.ml.types import ACTION_ORDER


@dataclass(frozen=True, slots=True)
class StateDecisionRecord:
    """One model's decision evaluated against Oracle labels on a single test state."""

    sample_id: int
    group_key: str
    calculation_method: str  # "exact_combinatorial" | "hybrid_exact_and_monte_carlo" | "monte_carlo"
    player_total: int
    is_soft: bool
    is_pair: bool
    is_split_hand: bool
    dealer_upcard: str
    legal_action_key: str
    oracle_action: str
    chosen_action: str
    oracle_best_ev: float
    chosen_ev: float
    runner_up_ev: float | None
    ev_gap: float  # oracle_best_ev - runner_up_ev (0.0 if single legal action)
    regret: float
    strict_agree: bool
    tie_agree: bool
    noise_agree: bool
    oracle_best_se: float
    chosen_se: float
    stored_best_matched: bool
    illegal_action: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "group_key": self.group_key,
            "calculation_method": self.calculation_method,
            "player_total": self.player_total,
            "is_soft": self.is_soft,
            "is_pair": self.is_pair,
            "is_split_hand": self.is_split_hand,
            "dealer_upcard": self.dealer_upcard,
            "legal_action_key": self.legal_action_key,
            "oracle_action": self.oracle_action,
            "chosen_action": self.chosen_action,
            "oracle_best_ev": round(self.oracle_best_ev, 6),
            "chosen_ev": round(self.chosen_ev, 6),
            "runner_up_ev": round(self.runner_up_ev, 6) if self.runner_up_ev is not None else None,
            "ev_gap": round(self.ev_gap, 6),
            "regret": round(self.regret, 6),
            "strict_agree": self.strict_agree,
            "tie_agree": self.tie_agree,
            "noise_agree": self.noise_agree,
            "oracle_best_se": round(self.oracle_best_se, 6),
            "chosen_se": round(self.chosen_se, 6),
            "stored_best_matched": self.stored_best_matched,
            "illegal_action": self.illegal_action,
        }


def categorize_player_hand(
    player_total: int,
    *,
    is_soft: bool,
    is_pair: bool,
    is_split_hand: bool,
) -> str:
    """Bucket player hand into interpretable strategic groups."""
    if is_split_hand:
        return "split_subhand"
    if is_pair:
        return "pair"
    if is_soft:
        return "soft"
    if player_total <= 11:
        return "hard_4_11"
    if player_total <= 16:
        return "hard_12_16"
    return "hard_17_21"


def categorize_dealer_upcard(upcard: str) -> str:
    u = upcard.upper()
    if u in ("2", "3", "4", "5", "6"):
        return "dealer_2_6"
    if u in ("7", "8", "9"):
        return "dealer_7_9"
    if u in ("10", "J", "Q", "K"):
        return "dealer_10"
    if u == "A":
        return "dealer_A"
    return f"dealer_{u}"


def categorize_ev_gap(ev_gap: float) -> str:
    if ev_gap < 0.01:
        return "gap_lt_0.01"
    if ev_gap < 0.05:
        return "gap_0.01_0.05"
    if ev_gap < 0.15:
        return "gap_0.05_0.15"
    return "gap_ge_0.15"


def format_legal_action_key(action_mask: Sequence[bool]) -> str:
    labels = ("H", "S", "D", "P")
    parts = [labels[i] for i, ok in enumerate(action_mask) if i < len(labels) and bool(ok)]
    return "/".join(parts) if parts else "none"


def compute_ev_gap(action_evs: Sequence[float], action_mask: Sequence[bool]) -> tuple[float | None, float]:
    """Return `(runner_up_ev, best_minus_runner_up_gap)` over legal actions."""
    legal_evs = sorted(
        (float(action_evs[i]) for i, ok in enumerate(action_mask) if bool(ok)),
        reverse=True,
    )
    if len(legal_evs) < 2:
        return None, 0.0
    return legal_evs[1], max(0.0, legal_evs[0] - legal_evs[1])


def noise_threshold_for_pair(se_best: float, se_chosen: float) -> float:
    """Two-sided 95% MC noise threshold for comparing best vs chosen action EV."""
    combined = math.sqrt(max(0.0, se_best) ** 2 + max(0.0, se_chosen) ** 2)
    return 1.96 * combined


def _group_stats(records: Sequence[StateDecisionRecord], key_fn) -> dict[str, dict[str, object]]:
    buckets: dict[str, list[StateDecisionRecord]] = defaultdict(list)
    for rec in records:
        buckets[key_fn(rec)].append(rec)
    out: dict[str, dict[str, object]] = {}
    for k in sorted(buckets.keys()):
        rows = buckets[k]
        n = len(rows)
        dis = sum(1 for r in rows if not r.strict_agree)
        mean_r = sum(r.regret for r in rows) / n
        total_r = sum(r.regret for r in rows)
        sorted_r = sorted(r.regret for r in rows)
        med_r = (
            sorted_r[n // 2]
            if n % 2 == 1
            else 0.5 * (sorted_r[n // 2 - 1] + sorted_r[n // 2])
        )
        p95_idx = min(n - 1, int(math.floor(0.95 * (n - 1))))
        high_cnt = sum(1 for r in rows if r.regret >= 0.10)
        low_dis_cnt = sum(1 for r in rows if (not r.strict_agree) and r.regret < 0.02)
        out[k] = {
            "n_states": n,
            "oracle_agreement_rate": round(1.0 - dis / n, 6),
            "disagreement_count": dis,
            "mean_regret": round(mean_r, 6),
            "median_regret": round(med_r, 6),
            "p95_regret": round(sorted_r[p95_idx], 6),
            "total_regret": round(total_r, 6),
            "high_regret_count": high_cnt,
            "low_regret_disagreement_count": low_dis_cnt,
        }
    return out


def analyze_model_errors(
    records: Sequence[StateDecisionRecord],
    *,
    model_name: str,
    overall_summary: RegretSummary,
    ev_abs_errors_by_method: dict[str, list[float]] | None = None,
    ev_sq_errors_by_method: dict[str, list[float]] | None = None,
    top_k_worst: int = 12,
    high_regret_threshold: float = 0.10,
    low_regret_threshold: float = 0.02,
    bootstrap_seed: int = 2026,
) -> dict[str, object]:
    """Build complete structured error-analysis report for one model."""
    total_n = len(records)
    total_regret = sum(r.regret for r in records)

    # Exact vs Hybrid/MC stratified summaries
    exact_recs = [r for r in records if r.calculation_method == "exact_combinatorial"]
    hybrid_recs = [r for r in records if r.calculation_method != "exact_combinatorial"]

    def _summarize_subset(rows: Sequence[StateDecisionRecord], key: str) -> RegretSummary:
        return summarize_regrets(
            [r.regret for r in rows],
            strict_agreements=[r.strict_agree for r in rows],
            tie_agreements=[r.tie_agree for r in rows],
            noise_agreements=[r.noise_agree for r in rows],
            ev_abs_errors=(ev_abs_errors_by_method or {}).get(key),
            ev_sq_errors=(ev_sq_errors_by_method or {}).get(key),
            high_regret_threshold=high_regret_threshold,
            low_regret_threshold=low_regret_threshold,
            bootstrap_seed=bootstrap_seed,
        )

    exact_summary = _summarize_subset(exact_recs, "exact_combinatorial")
    hybrid_summary = _summarize_subset(hybrid_recs, "hybrid_or_mc")

    # Root-cause share: top 10% worst disagreements vs low-regret disagreements
    disagreements = [r for r in records if not r.strict_agree]
    disagreements_sorted = sorted(disagreements, key=lambda r: r.regret, reverse=True)
    top_10pct_cnt = max(1, math.ceil(0.10 * len(disagreements))) if disagreements else 0
    top_10pct_regret = sum(r.regret for r in disagreements_sorted[:top_10pct_cnt])
    high_regret_rows = [r for r in records if r.regret >= high_regret_threshold]
    low_regret_dis_rows = [r for r in disagreements if r.regret < low_regret_threshold]
    mid_regret_dis_rows = [
        r for r in disagreements if low_regret_threshold <= r.regret < high_regret_threshold
    ]
    high_regret_sum = sum(r.regret for r in high_regret_rows)
    low_regret_sum = sum(r.regret for r in low_regret_dis_rows)

    # Disagreement confusion pairs: oracle_action -> chosen_action
    confusion: dict[str, int] = defaultdict(int)
    for r in disagreements:
        confusion[f"{r.oracle_action}->{r.chosen_action}"] += 1

    # Concentration diagnosis
    if total_regret <= 1e-9:
        concentration = "no_regret_errors"
    elif (high_regret_sum / total_regret) >= 0.55:
        concentration = "dominated_by_few_high_impact_blunders"
    elif (low_regret_sum / total_regret) >= 0.40:
        concentration = "dominated_by_many_low_impact_disagreements"
    else:
        concentration = "mixed_moderate_and_high_impact_errors"

    stored_mismatch_cnt = sum(1 for r in records if not r.stored_best_matched)

    return {
        "model_name": model_name,
        "total_states": total_n,
        "overall": overall_summary.to_dict(),
        "by_oracle_method": {
            "exact_combinatorial": exact_summary.to_dict(),
            "hybrid_or_mc": hybrid_summary.to_dict(),
            "hybrid_mc_best_action_mean_se": round(
                (sum(r.oracle_best_se for r in hybrid_recs) / len(hybrid_recs)) if hybrid_recs else 0.0,
                6,
            ),
            "hybrid_mc_best_action_max_se": round(
                max((r.oracle_best_se for r in hybrid_recs), default=0.0),
                6,
            ),
        },
        "error_concentration": {
            "concentration_type": concentration,
            "total_regret_units": round(total_regret, 6),
            "disagreement_count": len(disagreements),
            "low_regret_disagreement_count": len(low_regret_dis_rows),
            "low_regret_share_of_disagreements": round(
                len(low_regret_dis_rows) / max(1, len(disagreements)), 4
            ),
            "low_regret_share_of_total_regret": round(
                low_regret_sum / total_regret if total_regret > 1e-9 else 0.0, 4
            ),
            "mid_regret_disagreement_count": len(mid_regret_dis_rows),
            "high_regret_count": len(high_regret_rows),
            "high_regret_share_of_disagreements": round(
                len(high_regret_rows) / max(1, len(disagreements)), 4
            ),
            "high_regret_share_of_total_regret": round(
                high_regret_sum / total_regret if total_regret > 1e-9 else 0.0, 4
            ),
            "top_10pct_disagreements_count": top_10pct_cnt,
            "top_10pct_disagreements_share_of_total_regret": round(
                top_10pct_regret / total_regret if total_regret > 1e-9 else 0.0, 4
            ),
            "stored_best_label_mismatch_count": stored_mismatch_cnt,
        },
        "confusion_pairs": dict(sorted(confusion.items(), key=lambda kv: -kv[1])),
        "by_ev_gap_bucket": _group_stats(records, lambda r: categorize_ev_gap(r.ev_gap)),
        "by_hand_category": _group_stats(
            records,
            lambda r: categorize_player_hand(
                r.player_total,
                is_soft=r.is_soft,
                is_pair=r.is_pair,
                is_split_hand=r.is_split_hand,
            ),
        ),
        "by_dealer_bucket": _group_stats(records, lambda r: categorize_dealer_upcard(r.dealer_upcard)),
        "by_dealer_upcard": _group_stats(records, lambda r: r.dealer_upcard),
        "by_legal_action_set": _group_stats(records, lambda r: r.legal_action_key),
        "top_worst_states": [r.to_dict() for r in disagreements_sorted[:top_k_worst]],
        "sample_low_regret_disagreements": [r.to_dict() for r in low_regret_dis_rows[:8]],
    }
