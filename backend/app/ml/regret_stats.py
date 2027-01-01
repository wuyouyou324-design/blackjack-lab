"""Regret-first statistical inference engine for Blackjack Lab (zero SciPy dependency).

Clearly separates two distinct quantities:
1. Per-decision **Regret** (single state, vs Blackjack 1.1 Oracle):
   `regret(s) = max_{a in legal(s)} EV_oracle(s, a) - EV_oracle(s, a_chosen)`
2. Per-episode **Reward** (full simulated hand/round inside `BlackjackEnv`):
   `reward_units = delta_net_profit / initial_bet`

Provides:
- Primary regret distribution metrics (mean, median, p95, p99, max, SE, normal CI & bootstrap CI)
- Stratified Exact Oracle vs Hybrid Monte Carlo breakdowns
- Paired difference tests (`delta = A - B`) with paired SE, Student-t 95% CI, paired bootstrap 95% CI,
  and two-sided Student-t p-value (computed purely via stdlib + NumPy regularized incomplete beta)
- Explicit refusal to infer statistical significance merely from marginal CI overlap/non-overlap
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np


# --- Pure-Python Student-t CDF / Inverse-CDF (exact via regularized incomplete beta) ---

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta I_x(a, b) (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    """Return exact two-sided p-value for Student-t statistic with `df >= 1`."""
    if df < 1:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0
    t_abs = abs(t_stat)
    if df > 10000:
        return math.erfc(t_abs / math.sqrt(2.0))
    x = df / (df + t_abs * t_abs)
    return max(0.0, min(1.0, _regularized_incomplete_beta(0.5 * df, 0.5, x)))


def student_t_critical_95(df: int) -> float:
    """Return two-sided 95% critical value t_{0.975, df} via bisection."""
    if df < 1:
        return 1.959963984540054
    if df > 5000:
        return 1.959963984540054
    lo, hi = 1.95, 13.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        p = student_t_two_sided_pvalue(mid, df)
        if p > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bootstrap_mean_ci_95(
    values: np.ndarray,
    *,
    num_resamples: int = 4000,
    seed: int = 2026,
) -> tuple[float, float]:
    """Return percentile 95% bootstrap CI for the sample mean (deterministic seeded)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 0.0
    if n == 1 or float(np.std(arr)) == 0.0:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(seed)
    # Chunked resampling keeps peak RAM well below a few MB even for large N
    chunk_size = max(1, min(num_resamples, max(1, 500_000 // max(1, n))))
    means: list[np.ndarray] = []
    remaining = num_resamples
    while remaining > 0:
        b = min(chunk_size, remaining)
        idx = rng.integers(0, n, size=(b, n))
        means.append(arr[idx].mean(axis=1))
        remaining -= b
    boot_means = np.concatenate(means)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_single_state_regret(
    action_evs: Sequence[float] | np.ndarray,
    action_mask: Sequence[bool] | np.ndarray,
    chosen_action_index: int,
    *,
    stored_best_index: int | None = None,
    eps_tol: float = 1e-6,
) -> tuple[float, int, float, bool]:
    """Verify and compute single-state regret against the true best legal Oracle action.

    Returns `(regret, verified_best_idx, oracle_best_ev, stored_best_matched)`.
    """
    legal_indices = [i for i, ok in enumerate(action_mask) if bool(ok)]
    if not legal_indices:
        raise ValueError("Cannot compute regret when no legal actions exist.")
    if chosen_action_index not in legal_indices:
        raise ValueError(
            f"Chosen action index {chosen_action_index} is illegal under mask {list(action_mask)}."
        )
    verified_best_idx = max(legal_indices, key=lambda i: float(action_evs[i]))
    oracle_best_ev = float(action_evs[verified_best_idx])
    chosen_ev = float(action_evs[chosen_action_index])
    raw_regret = oracle_best_ev - chosen_ev
    if raw_regret < -eps_tol:
        raise ValueError(
            f"Negative regret beyond tolerance detected: {raw_regret:.8f} "
            f"(best_ev={oracle_best_ev:.8f}, chosen_ev={chosen_ev:.8f})."
        )
    regret = 0.0 if raw_regret < 0.0 else raw_regret
    matched = (
        True
        if stored_best_index is None
        else (
            stored_best_index in legal_indices
            and abs(float(action_evs[stored_best_index]) - oracle_best_ev) <= eps_tol
        )
    )
    return regret, verified_best_idx, oracle_best_ev, matched


@dataclass(frozen=True, slots=True)
class RegretSummary:
    """Comprehensive Regret-First summary for one set of decision states."""

    n_states: int
    mean_regret: float
    median_regret: float
    p95_regret: float
    p99_regret: float
    max_regret: float
    std_regret: float
    se_regret: float
    ci_95_low_t: float
    ci_95_high_t: float
    ci_95_low_bootstrap: float
    ci_95_high_bootstrap: float
    oracle_agreement_rate: float
    exact_tie_agreement_rate: float
    noise_adjusted_agreement_rate: float
    disagreement_count: int
    zero_regret_rate: float
    high_regret_threshold: float
    high_regret_count: int
    high_regret_rate: float
    low_regret_disagreement_count: int
    low_regret_disagreement_rate: float
    ev_mae: float | None
    ev_rmse: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_states": self.n_states,
            "mean_regret": round(self.mean_regret, 6),
            "median_regret": round(self.median_regret, 6),
            "p95_regret": round(self.p95_regret, 6),
            "p99_regret": round(self.p99_regret, 6),
            "max_regret": round(self.max_regret, 6),
            "std_regret": round(self.std_regret, 6),
            "se_regret": round(self.se_regret, 6),
            "ci_95_low_t": round(self.ci_95_low_t, 6),
            "ci_95_high_t": round(self.ci_95_high_t, 6),
            "ci_95_low_bootstrap": round(self.ci_95_low_bootstrap, 6),
            "ci_95_high_bootstrap": round(self.ci_95_high_bootstrap, 6),
            "oracle_agreement_rate": round(self.oracle_agreement_rate, 6),
            "exact_tie_agreement_rate": round(self.exact_tie_agreement_rate, 6),
            "noise_adjusted_agreement_rate": round(self.noise_adjusted_agreement_rate, 6),
            "disagreement_count": self.disagreement_count,
            "zero_regret_rate": round(self.zero_regret_rate, 6),
            "high_regret_threshold": self.high_regret_threshold,
            "high_regret_count": self.high_regret_count,
            "high_regret_rate": round(self.high_regret_rate, 6),
            "low_regret_disagreement_count": self.low_regret_disagreement_count,
            "low_regret_disagreement_rate": round(self.low_regret_disagreement_rate, 6),
            "ev_mae": round(self.ev_mae, 6) if self.ev_mae is not None else None,
            "ev_rmse": round(self.ev_rmse, 6) if self.ev_rmse is not None else None,
        }


def summarize_regrets(
    regrets: Sequence[float] | np.ndarray,
    *,
    strict_agreements: Sequence[bool] | np.ndarray,
    tie_agreements: Sequence[bool] | np.ndarray | None = None,
    noise_agreements: Sequence[bool] | np.ndarray | None = None,
    ev_abs_errors: Sequence[float] | np.ndarray | None = None,
    ev_sq_errors: Sequence[float] | np.ndarray | None = None,
    high_regret_threshold: float = 0.10,
    low_regret_threshold: float = 0.02,
    bootstrap_resamples: int = 4000,
    bootstrap_seed: int = 2026,
) -> RegretSummary:
    """Compute primary Regret-First summary statistics with both Student-t and bootstrap 95% CIs."""
    r = np.asarray(regrets, dtype=np.float64)
    ag = np.asarray(strict_agreements, dtype=bool)
    n = int(r.size)
    if n == 0:
        return RegretSummary(
            n_states=0,
            mean_regret=0.0,
            median_regret=0.0,
            p95_regret=0.0,
            p99_regret=0.0,
            max_regret=0.0,
            std_regret=0.0,
            se_regret=0.0,
            ci_95_low_t=0.0,
            ci_95_high_t=0.0,
            ci_95_low_bootstrap=0.0,
            ci_95_high_bootstrap=0.0,
            oracle_agreement_rate=0.0,
            exact_tie_agreement_rate=0.0,
            noise_adjusted_agreement_rate=0.0,
            disagreement_count=0,
            zero_regret_rate=0.0,
            high_regret_threshold=high_regret_threshold,
            high_regret_count=0,
            high_regret_rate=0.0,
            low_regret_disagreement_count=0,
            low_regret_disagreement_rate=0.0,
            ev_mae=None,
            ev_rmse=None,
        )

    tie_ag = ag if tie_agreements is None else np.asarray(tie_agreements, dtype=bool)
    noise_ag = tie_ag if noise_agreements is None else np.asarray(noise_agreements, dtype=bool)

    mean_r = float(np.mean(r))
    median_r = float(np.median(r))
    p95_r = float(np.percentile(r, 95))
    p99_r = float(np.percentile(r, 99))
    max_r = float(np.max(r))
    std_r = float(np.std(r, ddof=1)) if n > 1 else 0.0
    se_r = std_r / math.sqrt(n) if n > 1 else 0.0
    t_crit = student_t_critical_95(max(1, n - 1)) if n > 1 else 0.0
    ci_lo_t = max(0.0, mean_r - t_crit * se_r)
    ci_hi_t = mean_r + t_crit * se_r
    b_lo, b_hi = bootstrap_mean_ci_95(r, num_resamples=bootstrap_resamples, seed=bootstrap_seed)

    disagree_mask = ~ag
    disagree_cnt = int(np.sum(disagree_mask))
    high_cnt = int(np.sum(r >= high_regret_threshold))
    low_dis_cnt = int(np.sum(disagree_mask & (r < low_regret_threshold)))
    zero_cnt = int(np.sum(r <= 1e-6))

    mae: float | None = None
    rmse: float | None = None
    if ev_abs_errors is not None and len(ev_abs_errors) > 0:
        mae = float(np.mean(np.asarray(ev_abs_errors, dtype=np.float64)))
    if ev_sq_errors is not None and len(ev_sq_errors) > 0:
        rmse = math.sqrt(float(np.mean(np.asarray(ev_sq_errors, dtype=np.float64))))

    return RegretSummary(
        n_states=n,
        mean_regret=mean_r,
        median_regret=median_r,
        p95_regret=p95_r,
        p99_regret=p99_r,
        max_regret=max_r,
        std_regret=std_r,
        se_regret=se_r,
        ci_95_low_t=ci_lo_t,
        ci_95_high_t=ci_hi_t,
        ci_95_low_bootstrap=max(0.0, b_lo),
        ci_95_high_bootstrap=b_hi,
        oracle_agreement_rate=float(np.mean(ag)),
        exact_tie_agreement_rate=float(np.mean(tie_ag)),
        noise_adjusted_agreement_rate=float(np.mean(noise_ag)),
        disagreement_count=disagree_cnt,
        zero_regret_rate=zero_cnt / n,
        high_regret_threshold=high_regret_threshold,
        high_regret_count=high_cnt,
        high_regret_rate=high_cnt / n,
        low_regret_disagreement_count=low_dis_cnt,
        low_regret_disagreement_rate=low_dis_cnt / n,
        ev_mae=mae,
        ev_rmse=rmse,
    )


@dataclass(frozen=True, slots=True)
class PairedDifferenceResult:
    """Paired statistical comparison `diff = A - B` evaluated on identical states or shoes."""

    metric: Literal["regret_per_decision", "reward_per_episode"]
    model_a: str
    model_b: str
    n_pairs: int
    mean_a: float
    mean_b: float
    mean_diff: float
    std_diff: float
    se_diff: float
    ci_95_low_t: float
    ci_95_high_t: float
    ci_95_low_bootstrap: float
    ci_95_high_bootstrap: float
    t_stat: float
    p_value_two_sided: float
    alpha: float
    evidence_status: Literal["statistically_distinguishable", "insufficient_evidence"]
    interpretation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "model_a": self.model_a,
            "model_b": self.model_b,
            "n_pairs": self.n_pairs,
            "mean_a": round(self.mean_a, 6),
            "mean_b": round(self.mean_b, 6),
            "mean_diff": round(self.mean_diff, 6),
            "std_diff": round(self.std_diff, 6),
            "se_diff": round(self.se_diff, 6),
            "ci_95_low_t": round(self.ci_95_low_t, 6),
            "ci_95_high_t": round(self.ci_95_high_t, 6),
            "ci_95_low_bootstrap": round(self.ci_95_low_bootstrap, 6),
            "ci_95_high_bootstrap": round(self.ci_95_high_bootstrap, 6),
            "t_stat": round(self.t_stat, 4),
            "p_value_two_sided": round(self.p_value_two_sided, 6),
            "alpha": self.alpha,
            "evidence_status": self.evidence_status,
            "interpretation": self.interpretation,
        }


def compute_paired_difference(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    model_a: str,
    model_b: str,
    metric: Literal["regret_per_decision", "reward_per_episode"],
    alpha: float = 0.05,
    bootstrap_resamples: int = 4000,
    bootstrap_seed: int = 2026,
) -> PairedDifferenceResult:
    """Compute exact paired difference test on `A - B` (never eyeballing marginal CI overlap)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must share identical shape: {a.shape} vs {b.shape}.")
    n = int(a.size)
    if n < 2:
        raise ValueError(f"Paired test requires at least 2 observations, got {n}.")

    diff = a - b
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    se_d = std_d / math.sqrt(n)
    t_crit = student_t_critical_95(n - 1)
    ci_lo_t = mean_d - t_crit * se_d
    ci_hi_t = mean_d + t_crit * se_d
    b_lo, b_hi = bootstrap_mean_ci_95(diff, num_resamples=bootstrap_resamples, seed=bootstrap_seed)

    if se_d <= 1e-12:
        if abs(mean_d) <= 1e-12:
            t_stat = 0.0
            p_val = 1.0
        else:
            t_stat = math.copysign(float("inf"), mean_d)
            p_val = 0.0
    else:
        t_stat = mean_d / se_d
        p_val = student_t_two_sided_pvalue(t_stat, n - 1)

    sig = p_val < alpha and not (ci_lo_t <= 0.0 <= ci_hi_t)
    status: Literal["statistically_distinguishable", "insufficient_evidence"] = (
        "statistically_distinguishable" if sig else "insufficient_evidence"
    )
    if not sig:
        interp = (
            f"目前無法下結論：{model_a} - {model_b} paired diff = {mean_d:+.4f} "
            f"(95% t-CI [{ci_lo_t:+.4f}, {ci_hi_t:+.4f}], p={p_val:.4f})。"
        )
    else:
        if metric == "regret_per_decision":
            better = model_a if mean_d < 0 else model_b
            interp = (
                f"{better} has lower regret ({model_a} - {model_b} = {mean_d:+.4f}, "
                f"95% t-CI [{ci_lo_t:+.4f}, {ci_hi_t:+.4f}], p={p_val:.4g})."
            )
        else:
            better = model_a if mean_d > 0 else model_b
            interp = (
                f"{better} has higher reward ({model_a} - {model_b} = {mean_d:+.4f}, "
                f"95% t-CI [{ci_lo_t:+.4f}, {ci_hi_t:+.4f}], p={p_val:.4g})."
            )

    return PairedDifferenceResult(
        metric=metric,
        model_a=model_a,
        model_b=model_b,
        n_pairs=n,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_diff=mean_d,
        std_diff=std_d,
        se_diff=se_d,
        ci_95_low_t=ci_lo_t,
        ci_95_high_t=ci_hi_t,
        ci_95_low_bootstrap=b_lo,
        ci_95_high_bootstrap=b_hi,
        t_stat=t_stat,
        p_value_two_sided=p_val,
        alpha=alpha,
        evidence_status=status,
        interpretation=interp,
    )
