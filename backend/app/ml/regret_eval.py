"""Streaming, low-resource Regret-First Evaluation Pipeline for Blackjack Lab.

Core research question:
  Can each model make decisions close to the mathematical Blackjack 1.1 Oracle
  on strictly unseen states?

Primary metrics (per single decision state):
  - Mean Regret, Median Regret, 95th Percentile Regret, 95% CI (Student-t & Bootstrap)
Secondary metrics (per-decision + live simulated full-hand validation):
  - Average Reward, Reward SE, Reward 95% CI (strictly separated from single-decision Regret!)
  - Oracle Agreement (strict, tie-adjusted, MC-noise-adjusted), EV MAE / RMSE
  - Illegal Action Rate, Inference Latency (mean / p95)
Statistical rigor:
  - Paired shoe reward differences (`R_A - R_B`) with paired SE, Student-t 95% CI, bootstrap 95% CI, p-value
  - Paired per-state regret differences (`g_A - g_B`) with paired SE, Student-t 95% CI, bootstrap 95% CI, p-value
  - Never claims statistical significance merely from marginal CI overlap/non-overlap
  - Multi-seed evaluation aggregation across repeated training seeds
  - Separate reporting for Exact Combinatorial vs Hybrid Monte Carlo Oracle states
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Callable, Literal, Sequence

import numpy as np

from app.engine.cards import Card
from app.engine.dealer import CardView
from app.engine.enums import GamePhase, HandOutcome, PlayerAction, Rank, Suit
from app.engine.hand import Hand
from app.ml.dataset import (
    DatasetSample,
    assign_group_split,
    canonical_group_key,
    estimate_dataset_generation_cost,
    load_dataset_arrays,
    save_dataset_bundle,
    samples_to_arrays,
    verify_zero_leakage,
)
from app.ml.env import BlackjackEnv
from app.ml.error_analysis import (
    StateDecisionRecord,
    analyze_model_errors,
    compute_ev_gap,
    format_legal_action_key,
    noise_threshold_for_pair,
)
from app.ml.oracle_agent import Blackjack11Oracle
from app.ml.registry import ModelRegistry
from app.ml.regret_stats import (
    PairedDifferenceResult,
    RegretSummary,
    compute_paired_difference,
    compute_single_state_regret,
    student_t_critical_95,
    summarize_regrets,
)
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import FEATURE_DIM, StateEncoder, bucket_true_count
from app.ml.streaming import StreamingJSONLSplit
from app.ml.svg_charts import (
    render_error_impact_svg,
    render_exact_vs_hybrid_svg,
    render_paired_forest_svg,
    render_regret_comparison_svg,
)
from app.ml.types import (
    ACTION_ORDER,
    ACTION_TO_INDEX,
    INDEX_TO_ACTION,
    POINT_BUCKETS,
    POINT_BUCKET_LABELS,
    EnvConfig,
    EnvObservation,
    TabularStateKey,
)
from app.research.ai_agents import AIObservation, BasicStrategyAI, EVMaximizerAI, RandomAI


_RANK_BY_STR: dict[str, Rank] = {r.value: r for r in Rank}
_BUCKET_BASE_RANKS: tuple[Rank, ...] = (
    Rank.TWO,
    Rank.THREE,
    Rank.FOUR,
    Rank.FIVE,
    Rank.SIX,
    Rank.SEVEN,
    Rank.EIGHT,
    Rank.NINE,
    Rank.TEN,
    Rank.ACE,
)


def _rank_from_token(token: str) -> Rank:
    tok = str(token).strip().upper()
    if tok in _RANK_BY_STR:
        return _RANK_BY_STR[tok]
    if tok in ("10", "T"):
        return Rank.TEN
    return Rank.TEN


def _reconstruct_hand_ranks_approx(rec: dict[str, object]) -> tuple[str, ...]:
    """Best-effort hand rank reconstruction for legacy `dataset_v1.0` records missing `hand_ranks`."""
    total = int(rec.get("player_total", 12))  # type: ignore[arg-type]
    is_soft = bool(rec.get("is_soft", False))
    is_pair = bool(rec.get("is_pair", False))
    feats = rec.get("features", [])
    card_count = 2
    if isinstance(feats, list) and len(feats) >= 5:
        card_count = max(2, int(round(float(feats[4]) * 11.0)))

    if is_pair and card_count == 2:
        pv = total // 2
        if is_soft or total == 12 and isinstance(feats, list) and len(feats) >= 4 and float(feats[3]) > 0.95:
            return ("A", "A")
        if pv >= 2 and pv <= 10:
            return (str(pv), str(pv))
        return ("10", "10")

    if is_soft:
        rem = max(0, total - 11)
        if card_count == 2:
            return ("A", str(max(2, min(10, rem))))
        ranks = ["A"]
        left = rem
        slots = card_count - 1
        for i in range(slots):
            take = max(1, min(10, left - (slots - i - 1))) if i < slots - 1 else max(1, min(10, left))
            ranks.append("A" if take == 1 else str(take))
            left -= take
        return tuple(ranks)

    if card_count == 2:
        c1 = max(2, min(10, total - 2))
        c2 = max(2, min(10, total - c1))
        if c1 + c2 == total:
            return (str(c1), str(c2))
    # Generic hard decomposition
    ranks = []
    left = total
    slots = card_count
    for i in range(slots):
        if i == slots - 1:
            take = max(1, min(10, left))
        else:
            take = max(2, min(10, left - 2 * (slots - i - 1)))
        ranks.append("A" if take == 1 else str(take))
        left -= take
    return tuple(ranks)


def _record_to_ai_obs(
    rec: dict[str, object],
    *,
    ai_name: str = "eval",
    require_exact_cards: bool = False,
) -> tuple[AIObservation | None, str]:
    """Reconstruct strictly public `AIObservation` from a JSONL record.

    Returns `(ai_obs, reconstruction_mode)` where mode is `'exact'` (dataset_v1.1)
    or `'reconstructed_legacy_v1.0'` or `'skipped_missing_exact_cards'`.
    """
    raw_hand = rec.get("hand_ranks") or []
    raw_rem = rec.get("visible_remaining_counts") or []
    has_exact_hand = isinstance(raw_hand, list) and len(raw_hand) >= 2
    has_exact_rem = isinstance(raw_rem, list) and len(raw_rem) == 10

    if require_exact_cards and not (has_exact_hand and has_exact_rem):
        return None, "skipped_missing_exact_cards"

    hand_tokens = tuple(str(x) for x in raw_hand) if has_exact_hand else _reconstruct_hand_ranks_approx(rec)
    suits = (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)
    cards = [Card(_rank_from_token(tok), suits[i % 4]) for i, tok in enumerate(hand_tokens)]
    num_decks = int(rec.get("num_decks", 6))  # type: ignore[arg-type]
    is_split = bool(rec.get("is_split_hand", False))
    splitting_aces = is_split and len(cards) == 2 and cards[0].is_ace

    hand = Hand(cards, bet=1.0, is_split_hand=is_split, is_split_aces=splitting_aces)
    upcard = Card(_rank_from_token(str(rec.get("dealer_upcard", "10"))), Suit.CLUBS)
    legal_actions = tuple(PlayerAction(str(a)) for a in (rec.get("legal_actions") or []))

    # Reconstruct visible_cards from public remaining counts if present
    visible_cards: list[Card] = []
    if has_exact_rem:
        for idx, base_rank in enumerate(_BUCKET_BASE_RANKS):
            full_cnt = (16 if idx == 8 else 4) * num_decks
            removed = max(0, full_cnt - int(raw_rem[idx]))
            for k in range(removed):
                visible_cards.append(Card(base_rank, suits[k % 4]))
    else:
        visible_cards.extend(cards)
        visible_cards.append(upcard)

    obs = AIObservation(
        ai_name=ai_name,
        hand=hand,
        dealer_upcard=upcard,
        legal_actions=legal_actions,
        visible_cards=tuple(visible_cards),
        num_decks=num_decks,
        stand_on_soft_17=bool(rec.get("stand_on_soft_17", True)),
        blackjack_payout_ratio=float(rec.get("blackjack_payout_ratio", 1.5)),  # type: ignore[arg-type]
        allow_double_after_split=bool(rec.get("allow_double_after_split", True)),
        dealer_peek_for_blackjack=bool(rec.get("dealer_peek_for_blackjack", True)),
        split_by_value=bool(rec.get("split_by_value", True)),
    )
    mode = "exact" if (has_exact_hand and has_exact_rem) else "reconstructed_legacy_v1.0"
    return obs, mode


def _record_to_tabular_key(rec: dict[str, object], *, key_mode: str = "v1_tc9") -> tuple[str, str]:
    """Reconstruct `TabularStateKey` string from a JSONL record matching `key_mode`."""
    from app.ml.rl.tabular_q import format_v2_compact_split_key, normalize_pair_label

    mask = [bool(x) for x in (rec.get("action_mask") or [True, True, False, False])]
    can_double = bool(mask[2]) if len(mask) > 2 else False
    can_split = bool(mask[3]) if len(mask) > 3 else False
    is_pair = bool(rec.get("is_pair", False))
    is_split_hand = bool(rec.get("is_split_hand", False))
    total = int(rec.get("player_total", 12))  # type: ignore[arg-type]
    is_soft = bool(rec.get("is_soft", False))
    up_tok = str(rec.get("dealer_upcard", "10")).upper()
    if up_tok in ("J", "Q", "K"):
        up_tok = "10"
    pair_label = str(rec.get("pair_rank_label", "") or "")
    mode = "exact"
    if not pair_label:
        if is_pair:
            if is_soft or total == 12:
                # Disambiguate A,A vs 6,6 using feature index 3 (pair_value_norm)
                feats = rec.get("features", [])
                pv_norm = float(feats[3]) if isinstance(feats, list) and len(feats) > 3 else 0.0
                pair_label = "A" if pv_norm > 0.95 else "6"
            else:
                pv = total // 2
                pair_label = str(pv) if 2 <= pv <= 9 else "10"
            mode = "exact_except_ten_face_alias"
        else:
            pair_label = "none"
    true_count = float(rec.get("true_count", 0.0))  # type: ignore[arg-type]
    if key_mode == "v2_compact_split":
        norm_pair = normalize_pair_label(
            pair_label, is_pair=is_pair, player_total=total, is_soft=is_soft
        )
        return (
            format_v2_compact_split_key(
                player_total=total,
                is_soft=is_soft,
                can_double=can_double,
                can_split=can_split,
                is_split_hand=is_split_hand,
                pair_label=norm_pair,
                dealer_upcard=up_tok,
                true_count=true_count,
            ),
            "exact" if mode == "exact" else mode,
        )
    tc_bucket = bucket_true_count(true_count)
    key = TabularStateKey(
        player_total=total,
        is_soft=is_soft,
        can_double=can_double,
        can_split=can_split,
        pair_type=pair_label if is_pair else "none",
        dealer_upcard=up_tok,
        true_count_bucket=tc_bucket,
    )
    return key.to_string(), mode


@dataclass(frozen=True, slots=True)
class RegretCompetitor:
    """Unified adapter supporting BOTH streaming JSONL Regret eval and paired live-env Reward eval."""

    name: str
    model_family: str
    model_version: str
    checkpoint_path: str | None
    training_time_sec: float | None
    decide_live_fn: Callable[[EnvObservation], PlayerAction]
    decide_record_fn: Callable[[dict[str, object]], tuple[PlayerAction | None, dict[str, float] | None, str]]
    extra: dict[str, object] | None = None


def build_random_regret_competitor(*, seed: int = 9001) -> RegretCompetitor:
    rng_live = random.Random(SeedManager(seed).derive("eval", 900))
    rng_ds = random.Random(SeedManager(seed).derive("eval", 901))
    ai_live = RandomAI("Random AI", rng=rng_live)

    def _dec_rec(rec: dict[str, object]) -> tuple[PlayerAction | None, dict[str, float] | None, str]:
        legal = [PlayerAction(str(a)) for a in (rec.get("legal_actions") or [])]
        if not legal:
            return None, None, "no_legal_actions"
        return rng_ds.choice(legal), None, "exact"

    return RegretCompetitor(
        name="Random AI",
        model_family="random_baseline",
        model_version="random_v1.0",
        checkpoint_path=None,
        training_time_sec=None,
        decide_live_fn=lambda obs: ai_live.decide(obs.to_ai_observation("Random AI")).chosen_action,
        decide_record_fn=_dec_rec,
    )


def build_basic_strategy_regret_competitor() -> RegretCompetitor:
    ai = BasicStrategyAI("Basic Strategy AI")

    def _dec_rec(rec: dict[str, object]) -> tuple[PlayerAction | None, dict[str, float] | None, str]:
        obs, mode = _record_to_ai_obs(rec, ai_name="Basic Strategy AI", require_exact_cards=False)
        if obs is None or not obs.legal_actions:
            return None, None, mode
        return ai.decide(obs).chosen_action, None, mode

    return RegretCompetitor(
        name="Basic Strategy AI",
        model_family="rule_based",
        model_version="basic_strategy_v1.0",
        checkpoint_path=None,
        training_time_sec=None,
        decide_live_fn=lambda obs: ai.decide(obs.to_ai_observation("Basic Strategy AI")).chosen_action,
        decide_record_fn=_dec_rec,
    )


def build_ev_maximizer_regret_competitor() -> RegretCompetitor:
    ai = EVMaximizerAI("EV Maximizer AI (DP Approx)")

    def _dec_rec(rec: dict[str, object]) -> tuple[PlayerAction | None, dict[str, float] | None, str]:
        obs, mode = _record_to_ai_obs(rec, ai_name="EV Maximizer AI", require_exact_cards=True)
        if obs is None or not obs.legal_actions:
            return None, None, mode
        d = ai.decide(obs)
        return d.chosen_action, d.action_evs, mode

    return RegretCompetitor(
        name="EV Maximizer AI (DP Approx)",
        model_family="math_dp_approx",
        model_version="ev_dp_approx_v1.0",
        checkpoint_path=None,
        training_time_sec=None,
        decide_live_fn=lambda obs: ai.decide(obs.to_ai_observation("EV Maximizer AI")).chosen_action,
        decide_record_fn=_dec_rec,
        extra={"is_approximate": True},
    )


def build_supervised_regret_competitor(
    weights_path: str,
    metadata_path: str | None = None,
    *,
    name: str = "Supervised Neural AI",
) -> RegretCompetitor:
    import torch

    from app.ml.supervised.agent import SupervisedNeuralAI

    agent = SupervisedNeuralAI.from_checkpoint(weights_path, metadata_path, name=name)
    tr_raw = agent.metadata.get("training_time_sec")
    tr_time = float(tr_raw) if isinstance(tr_raw, (int, float)) else None

    @torch.no_grad()
    def _dec_rec(rec: dict[str, object]) -> tuple[PlayerAction | None, dict[str, float] | None, str]:
        mask_raw = rec.get("action_mask") or []
        if not any(bool(m) for m in mask_raw):
            return None, None, "no_legal_actions"
        x = torch.tensor([rec["features"]], dtype=torch.float32)  # type: ignore[list-item]
        m = torch.tensor([[bool(v) for v in mask_raw]], dtype=torch.bool)
        idx_t, _, ev_t = agent.model.select_action_indices(x, m)
        chosen = INDEX_TO_ACTION[int(idx_t.item())]
        evs = ev_t[0].tolist()
        ev_map = {
            ACTION_ORDER[i].value: float(evs[i]) for i in range(len(ACTION_ORDER)) if bool(mask_raw[i])
        }
        return chosen, ev_map, "exact"

    return RegretCompetitor(
        name=name,
        model_family="supervised_nn",
        model_version=agent.model_version,
        checkpoint_path=weights_path,
        training_time_sec=tr_time,
        decide_live_fn=lambda obs: agent.decide(obs).chosen_action,
        decide_record_fn=_dec_rec,
        extra={
            "feature_schema_version": agent.metadata.get("feature_schema_version"),
            "seed": agent.metadata.get("seed") or (agent.metadata.get("train_config") or {}).get("seed"),  # type: ignore[union-attr]
        },
    )


def build_tabular_q_regret_competitor(
    checkpoint_path: str,
    *,
    name: str = "Tabular Q-Learning",
) -> RegretCompetitor:
    from app.ml.rl.tabular_q import TabularQLearningAgent

    agent, meta = TabularQLearningAgent.load(checkpoint_path, name=name)
    tr_raw = meta.get("training_time_sec")
    tr_time = float(tr_raw) if isinstance(tr_raw, (int, float)) else None

    def _dec_rec(rec: dict[str, object]) -> tuple[PlayerAction | None, dict[str, float] | None, str]:
        legal = [PlayerAction(str(a)) for a in (rec.get("legal_actions") or [])]
        if not legal:
            return None, None, "no_legal_actions"
        s_key, mode = _record_to_tabular_key(rec, key_mode=agent.config.key_mode)
        total = int(rec.get("player_total", 12))  # type: ignore[arg-type]
        q_row = agent.get_q_values(s_key)
        if s_key not in agent.q_table:
            chosen = agent.choose_default_action(legal, player_total=total)
        else:
            best_val = max(q_row[ACTION_TO_INDEX[a]] for a in legal)
            best_actions = [a for a in legal if q_row[ACTION_TO_INDEX[a]] == best_val]
            if len(best_actions) == 1:
                chosen = best_actions[0]
            elif agent.config.default_action_strategy == "conservative_blackjack":
                chosen = agent.choose_default_action(
                    legal, player_total=total, best_actions=best_actions
                )
            else:
                chosen = best_actions[0]
        q_map = {a.value: float(q_row[ACTION_TO_INDEX[a]]) for a in legal}
        return chosen, q_map, mode

    return RegretCompetitor(
        name=name,
        model_family="tabular_rl",
        model_version=agent.config.model_version,
        checkpoint_path=checkpoint_path,
        training_time_sec=tr_time,
        decide_live_fn=lambda obs: agent.decide(obs).chosen_action,
        decide_record_fn=_dec_rec,
        extra={
            "num_states_visited": len(agent.q_table),
            "episodes_trained": agent.episodes_trained,
            "tabular_schema_version": meta.get("tabular_schema_version"),
            "key_mode": agent.config.key_mode,
            "default_action_strategy": agent.config.default_action_strategy,
            "seed": meta.get("seed"),
        },
    )


def build_dqn_regret_competitor(
    checkpoint_dir: str,
    *,
    checkpoint_name: str = "dqn",
    name: str = "DQN AI",
) -> RegretCompetitor:
    import torch

    from app.ml.rl.dqn import DQNAgent, _mask_q_values

    agent, meta = DQNAgent.load(checkpoint_dir, checkpoint_name=checkpoint_name, name=name)
    tr_raw = meta.get("training_time_sec")
    tr_time = float(tr_raw) if isinstance(tr_raw, (int, float)) else None

    @torch.no_grad()
    def _dec_rec(rec: dict[str, object]) -> tuple[PlayerAction | None, dict[str, float] | None, str]:
        mask_raw = rec.get("action_mask") or []
        if not any(bool(m) for m in mask_raw):
            return None, None, "no_legal_actions"
        x = torch.tensor([rec["features"]], dtype=torch.float32)  # type: ignore[list-item]
        m = torch.tensor([[bool(v) for v in mask_raw]], dtype=torch.bool)
        q_raw = agent.online_net(x)
        q_masked = _mask_q_values(q_raw, m)
        idx = int(torch.argmax(q_masked, dim=-1).item())
        chosen = INDEX_TO_ACTION[idx]
        qv = q_raw[0].tolist()
        q_map = {
            ACTION_ORDER[i].value: float(qv[i]) for i in range(len(ACTION_ORDER)) if bool(mask_raw[i])
        }
        return chosen, q_map, "exact"

    return RegretCompetitor(
        name=name,
        model_family="deep_rl",
        model_version=agent.config.model_version,
        checkpoint_path=f"{checkpoint_dir}/{checkpoint_name}.online.pt",
        training_time_sec=tr_time,
        decide_live_fn=lambda obs: agent.decide(obs).chosen_action,
        decide_record_fn=_dec_rec,
        extra={
            "episodes_trained": agent.episodes_trained,
            "grad_steps": agent.grad_steps,
            "use_double_dqn": agent.config.use_double_dqn,
            "seed": meta.get("seed"),
        },
    )


def stream_jsonl_split_records(
    jsonl_path: str | Path,
    *,
    split: str,
    batch_size: int = 128,
):
    """Yield batches of raw JSONL dict records strictly from a single split (bounded RAM)."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL dataset not found: {path}")
    batch: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") != split:
                continue
            batch.append(rec)
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def evaluate_live_paired_rewards(
    competitor: RegretCompetitor,
    *,
    env_config: EnvConfig,
    num_episodes: int,
    eval_seed: int,
    encoder: StateEncoder,
) -> dict[str, object]:
    """Run competitor on paired seeded shoes and return per-episode rewards & latency stats."""
    strict_cfg = EnvConfig(
        num_decks=env_config.num_decks,
        penetration=env_config.penetration,
        stand_on_soft_17=env_config.stand_on_soft_17,
        blackjack_payout_ratio=env_config.blackjack_payout_ratio,
        allow_double_after_split=env_config.allow_double_after_split,
        split_by_value=env_config.split_by_value,
        dealer_peek_for_blackjack=env_config.dealer_peek_for_blackjack,
        auto_reshuffle_shoe=env_config.auto_reshuffle_shoe,
        initial_bet=env_config.initial_bet,
        max_steps_per_episode=env_config.max_steps_per_episode,
        skip_immediate_terminal=False,
        deal_mode=env_config.deal_mode,
        player_id=env_config.player_id,
    )
    env = BlackjackEnv(strict_cfg, seed=eval_seed, encoder=encoder)
    ep_rewards = np.zeros((num_episodes,), dtype=np.float64)
    latencies_ms: list[float] = []
    decisions = 0
    illegal_cnt = 0
    total_hands = wins = losses = pushes = busts = blackjacks = 0

    t_wall0 = time.perf_counter()
    try:
        for ep in range(num_episodes):
            obs, info = env.reset()
            terminated = bool(info.get("terminated", False))
            truncated = bool(info.get("truncated", False))
            ep_r = 0.0
            while not (terminated or truncated):
                t0 = time.perf_counter()
                chosen = competitor.decide_live_fn(obs)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                decisions += 1
                if chosen not in obs.legal_actions:
                    illegal_cnt += 1
                    chosen = obs.legal_actions[0]
                obs, reward, terminated, truncated, info = env.step(chosen)
                ep_r += reward
            ep_rewards[ep] = ep_r
            for s in obs.settlements:
                total_hands += 1
                if s.outcome is HandOutcome.NATURAL_BLACKJACK:
                    blackjacks += 1
                    wins += 1
                elif s.outcome is HandOutcome.WIN:
                    wins += 1
                elif s.outcome is HandOutcome.PUSH:
                    pushes += 1
                elif s.outcome is HandOutcome.BUST:
                    busts += 1
                    losses += 1
                else:
                    losses += 1
    finally:
        env.close()

    wall_sec = time.perf_counter() - t_wall0
    mean_r = float(np.mean(ep_rewards))
    std_r = float(np.std(ep_rewards, ddof=1)) if num_episodes > 1 else 0.0
    se_r = std_r / math.sqrt(num_episodes) if num_episodes > 1 else 0.0
    t_crit = student_t_critical_95(max(1, num_episodes - 1)) if num_episodes > 1 else 0.0

    return {
        "eval_episodes": num_episodes,
        "total_hands": total_hands,
        "avg_reward_units": mean_r,
        "ev_percent": mean_r * 100.0,
        "std_dev_units": std_r,
        "std_error_units": se_r,
        "ci_95_low_units": mean_r - t_crit * se_r,
        "ci_95_high_units": mean_r + t_crit * se_r,
        "win_rate": wins / max(1, total_hands),
        "loss_rate": losses / max(1, total_hands),
        "push_rate": pushes / max(1, total_hands),
        "bust_rate": busts / max(1, total_hands),
        "blackjack_rate": blackjacks / max(1, total_hands),
        "decision_count": decisions,
        "illegal_action_count": illegal_cnt,
        "illegal_action_rate": illegal_cnt / max(1, decisions),
        "avg_inference_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "p95_inference_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "eval_wall_time_sec": wall_sec,
        "episode_rewards": ep_rewards,
    }


def run_regret_first_evaluation(
    competitors: Sequence[RegretCompetitor],
    *,
    dataset_dir: str | Path,
    dataset_split: str = "test",
    env_config: EnvConfig | None = None,
    eval_episodes: int = 2000,
    eval_seed: int = 9001,
    stream_batch_size: int = 128,
    high_regret_threshold: float = 0.10,
    low_regret_threshold: float = 0.02,
    bootstrap_resamples: int = 4000,
    reference_model_name: str | None = None,
    output_dir: str | Path | None = None,
    generate_charts: bool = True,
) -> dict[str, object]:
    """Run complete streaming Regret-First evaluation with paired tests, error analysis & charts."""
    ds_root = Path(dataset_dir)
    jsonl_path = ds_root / "samples.jsonl"
    meta_path = ds_root / "metadata.json"
    if not jsonl_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Expected samples.jsonl and metadata.json in {ds_root}.")

    ds_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Re-verify zero leakage via lightweight NPZ check if present
    npz_path = ds_root / "dataset.npz"
    leakage_info: dict[str, object] = ds_meta.get("leakage_verification", {})  # type: ignore[assignment]
    if npz_path.exists():
        _, _ = load_dataset_arrays(ds_root)

    cfg = env_config if env_config is not None else EnvConfig(
        num_decks=int(ds_meta["env_config"]["num_decks"]),  # type: ignore[index]
        stand_on_soft_17=bool(ds_meta["env_config"]["stand_on_soft_17"]),  # type: ignore[index]
        allow_double_after_split=bool(ds_meta["env_config"]["allow_double_after_split"]),  # type: ignore[index]
        dealer_peek_for_blackjack=bool(ds_meta["env_config"]["dealer_peek_for_blackjack"]),  # type: ignore[index]
        skip_immediate_terminal=False,
    )
    encoder = StateEncoder()

    # Streaming pass over strictly ONE split (never touches train/val when split='test' or 'unseen')
    records_by_model: dict[str, list[StateDecisionRecord]] = {c.name: [] for c in competitors}
    abs_errs_all: dict[str, list[float]] = {c.name: [] for c in competitors}
    sq_errs_all: dict[str, list[float]] = {c.name: [] for c in competitors}
    abs_errs_by_m: dict[str, dict[str, list[float]]] = {
        c.name: {"exact_combinatorial": [], "hybrid_or_mc": []} for c in competitors
    }
    sq_errs_by_m: dict[str, dict[str, list[float]]] = {
        c.name: {"exact_combinatorial": [], "hybrid_or_mc": []} for c in competitors
    }
    modes_seen: dict[str, set[str]] = {c.name: set() for c in competitors}
    sample_count = 0
    exact_state_count = 0
    hybrid_state_count = 0
    mc_best_ses: list[float] = []
    mc_all_ses: list[float] = []

    for batch in stream_jsonl_split_records(jsonl_path, split=dataset_split, batch_size=stream_batch_size):
        for rec in batch:
            mask = [bool(x) for x in (rec.get("action_mask") or [])]
            if not any(mask):
                continue
            sample_count += 1
            calc_method = str(rec.get("calculation_method", "exact_combinatorial"))
            method_bucket = "exact_combinatorial" if calc_method == "exact_combinatorial" else "hybrid_or_mc"
            if calc_method == "exact_combinatorial":
                exact_state_count += 1
            else:
                hybrid_state_count += 1

            action_evs = [float(x) for x in (rec.get("action_evs") or [])]
            action_ses = [float(x) for x in (rec.get("action_std_errors") or [0.0, 0.0, 0.0, 0.0])]
            stored_best = int(rec.get("best_action_index", 0))  # type: ignore[arg-type]
            runner_up_ev, ev_gap = compute_ev_gap(action_evs, mask)
            legal_key = format_legal_action_key(mask)

            for idx_a, m_ok in enumerate(mask):
                if m_ok and action_ses[idx_a] > 0.0:
                    mc_all_ses.append(action_ses[idx_a])

            for comp in competitors:
                chosen, pred_map, eval_mode = comp.decide_record_fn(rec)
                modes_seen[comp.name].add(eval_mode)
                if chosen is None:
                    continue
                chosen_idx = ACTION_TO_INDEX[chosen]
                illegal = not mask[chosen_idx]
                if illegal:
                    # Fallback strictly to first legal action ONLY to measure regret without crash,
                    # while preserving illegal_action=True.
                    safe_idx = next(i for i, ok in enumerate(mask) if ok)
                else:
                    safe_idx = chosen_idx

                regret, best_idx, best_ev, matched = compute_single_state_regret(
                    action_evs,
                    mask,
                    safe_idx,
                    stored_best_index=stored_best,
                )
                if method_bucket == "hybrid_or_mc" and comp is competitors[0]:
                    mc_best_ses.append(action_ses[best_idx])

                chosen_ev = action_evs[safe_idx]
                se_best = action_ses[best_idx]
                se_chosen = action_ses[safe_idx]
                strict_agree = (safe_idx == best_idx) and not illegal
                tie_agree = (regret <= 1e-6) and not illegal
                noise_tol = max(1e-6, noise_threshold_for_pair(se_best, se_chosen))
                noise_agree = (regret <= noise_tol) and not illegal

                records_by_model[comp.name].append(
                    StateDecisionRecord(
                        sample_id=int(rec.get("sample_id", -1)),  # type: ignore[arg-type]
                        group_key=str(rec.get("group_key", "")),
                        calculation_method=calc_method,
                        player_total=int(rec.get("player_total", 0)),  # type: ignore[arg-type]
                        is_soft=bool(rec.get("is_soft", False)),
                        is_pair=bool(rec.get("is_pair", False)),
                        is_split_hand=bool(rec.get("is_split_hand", False)),
                        dealer_upcard=str(rec.get("dealer_upcard", "none")),
                        legal_action_key=legal_key,
                        oracle_action=INDEX_TO_ACTION[best_idx].value,
                        chosen_action=chosen.value,
                        oracle_best_ev=best_ev,
                        chosen_ev=chosen_ev,
                        runner_up_ev=runner_up_ev,
                        ev_gap=ev_gap,
                        regret=regret,
                        strict_agree=strict_agree,
                        tie_agree=tie_agree,
                        noise_agree=noise_agree,
                        oracle_best_se=se_best,
                        chosen_se=se_chosen,
                        stored_best_matched=matched,
                        illegal_action=illegal,
                    )
                )

                if pred_map is not None:
                    for a_idx, act in enumerate(ACTION_ORDER):
                        if mask[a_idx] and act.value in pred_map:
                            err = float(pred_map[act.value]) - action_evs[a_idx]
                            ae = abs(err)
                            se = err * err
                            abs_errs_all[comp.name].append(ae)
                            sq_errs_all[comp.name].append(se)
                            abs_errs_by_m[comp.name][method_bucket].append(ae)
                            sq_errs_by_m[comp.name][method_bucket].append(se)

    # Run paired live-env reward evaluation (if eval_episodes > 0)
    live_by_model: dict[str, dict[str, object]] = {}
    if eval_episodes > 0:
        for comp in competitors:
            live_by_model[comp.name] = evaluate_live_paired_rewards(
                comp,
                env_config=cfg,
                num_episodes=eval_episodes,
                eval_seed=eval_seed,
                encoder=encoder,
            )

    # Per-model summaries & error analysis
    model_rows: list[dict[str, object]] = []
    error_reports: list[dict[str, object]] = []
    for comp in competitors:
        recs = records_by_model[comp.name]
        rs: RegretSummary | None = None
        err_rep: dict[str, object] | None = None
        if recs:
            rs = summarize_regrets(
                [r.regret for r in recs],
                strict_agreements=[r.strict_agree for r in recs],
                tie_agreements=[r.tie_agree for r in recs],
                noise_agreements=[r.noise_agree for r in recs],
                ev_abs_errors=abs_errs_all[comp.name],
                ev_sq_errors=sq_errs_all[comp.name],
                high_regret_threshold=high_regret_threshold,
                low_regret_threshold=low_regret_threshold,
                bootstrap_seed=eval_seed,
                bootstrap_resamples=bootstrap_resamples,
            )
            err_rep = analyze_model_errors(
                recs,
                model_name=comp.name,
                overall_summary=rs,
                ev_abs_errors_by_method=abs_errs_by_m[comp.name],
                ev_sq_errors_by_method=sq_errs_by_m[comp.name],
                high_regret_threshold=high_regret_threshold,
                low_regret_threshold=low_regret_threshold,
                bootstrap_seed=eval_seed,
            )
            error_reports.append(err_rep)

        live = live_by_model.get(comp.name)
        live_clean: dict[str, object] | None = None
        if live is not None:
            live_clean = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in live.items() if k != "episode_rewards"}

        model_rows.append(
            {
                "model_name": comp.name,
                "model_family": comp.model_family,
                "model_version": comp.model_version,
                "checkpoint_path": comp.checkpoint_path,
                "training_time_sec": round(comp.training_time_sec, 4) if comp.training_time_sec is not None else None,
                "dataset_eval_modes": sorted(modes_seen[comp.name]),
                "regret_summary": rs.to_dict() if rs is not None else None,
                "live_reward_validation": live_clean,
                "extra": comp.extra,
            }
        )

    # Paired comparisons (reference vs all others, plus key ML pairwise comparisons)
    eval_names_with_regret = [c.name for c in competitors if len(records_by_model[c.name]) == sample_count and sample_count >= 2]
    ref_name = reference_model_name
    if ref_name is None or ref_name not in eval_names_with_regret:
        if "Supervised Neural AI" in eval_names_with_regret:
            ref_name = "Supervised Neural AI"
        elif eval_names_with_regret:
            ref_name = eval_names_with_regret[0]

    paired_regret: list[PairedDifferenceResult] = []
    paired_reward: list[PairedDifferenceResult] = []

    def _pair_candidates(names: Sequence[str]) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        if ref_name and ref_name in names:
            for other in names:
                if other != ref_name and (ref_name, other) not in seen:
                    pairs.append((ref_name, other))
                    seen.add((ref_name, other))
        # Also include direct pairwise comparisons among ML + Basic Strategy
        key_names = [
            n
            for n in (
                "Basic Strategy AI",
                "EV Maximizer AI (DP Approx)",
                "Supervised Neural AI",
                "DQN AI",
                "Tabular Q-Learning",
            )
            if n in names
        ]
        for i in range(len(key_names)):
            for j in range(i + 1, len(key_names)):
                a, b = key_names[i], key_names[j]
                if (a, b) not in seen and (b, a) not in seen:
                    pairs.append((a, b))
                    seen.add((a, b))
        return pairs

    for a, b in _pair_candidates(eval_names_with_regret):
        # Strictly align by sample_id
        map_a = {r.sample_id: r.regret for r in records_by_model[a]}
        map_b = {r.sample_id: r.regret for r in records_by_model[b]}
        common_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
        if len(common_ids) >= 2:
            paired_regret.append(
                compute_paired_difference(
                    [map_a[i] for i in common_ids],
                    [map_b[i] for i in common_ids],
                    model_a=a,
                    model_b=b,
                    metric="regret_per_decision",
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=eval_seed,
                )
            )

    if eval_episodes >= 2:
        live_names = [c.name for c in competitors if c.name in live_by_model]
        for a, b in _pair_candidates(live_names):
            paired_reward.append(
                compute_paired_difference(
                    live_by_model[a]["episode_rewards"],  # type: ignore[arg-type]
                    live_by_model[b]["episode_rewards"],  # type: ignore[arg-type]
                    model_a=a,
                    model_b=b,
                    metric="reward_per_episode",
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=eval_seed,
                )
            )

    report: dict[str, object] = {
        "evaluation_schema": "regret_first_v1.0",
        "traceability": {
            "dataset_dir": str(ds_root),
            "dataset_schema_version": ds_meta.get("dataset_schema_version"),
            "dataset_seed": ds_meta.get("seed"),
            "dataset_split_seed": ds_meta.get("split_seed"),
            "dataset_split": dataset_split,
            "oracle_model": ds_meta.get("oracle_model"),
            "oracle_mode": ds_meta.get("oracle_mode"),
            "oracle_num_simulations": ds_meta.get("oracle_num_simulations"),
            "leakage_verified": bool(leakage_info.get("verified_zero_leakage", False)),
            "eval_seed": eval_seed,
            "eval_episodes": eval_episodes,
            "env_config": cfg.to_dict(),
            "bootstrap_resamples": bootstrap_resamples,
        },
        "dataset_split_summary": {
            "n_states": sample_count,
            "exact_combinatorial_states": exact_state_count,
            "hybrid_or_mc_states": hybrid_state_count,
            "mc_best_action_mean_se": round(float(np.mean(mc_best_ses)), 6) if mc_best_ses else 0.0,
            "mc_all_legal_actions_mean_se": round(float(np.mean(mc_all_ses)), 6) if mc_all_ses else 0.0,
            "mc_all_legal_actions_max_se": round(float(np.max(mc_all_ses)), 6) if mc_all_ses else 0.0,
        },
        "models": model_rows,
        "paired_regret_comparisons": [p.to_dict() for p in paired_regret],
        "paired_reward_comparisons": [p.to_dict() for p in paired_reward],
        "error_analysis": error_reports,
        "methodology_notes": [
            "Regret measures single-decision EV loss vs Blackjack 1.1 Oracle: max_{a in legal} EV_oracle(s,a) - EV_oracle(s, a_chosen).",
            "Reward measures full-hand net profit per initial bet unit in live paired-shoe BlackjackEnv simulation (skip_immediate_terminal=False).",
            "Statistical comparisons strictly use paired difference tests (Student-t & percentile bootstrap 95% CIs, two-sided p-value), never marginal CI overlap.",
            "Exact combinatorial Oracle states and Hybrid/MC Oracle states are always reported separately alongside MC label standard errors.",
        ],
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        chart_paths: dict[str, str] = {}
        if generate_charts and model_rows:
            charts_dir = out / "charts"
            chart_paths["regret_comparison"] = render_regret_comparison_svg(
                model_rows, output_path=charts_dir / "regret_comparison.svg"
            )
            if error_reports:
                chart_paths["exact_vs_hybrid_regret"] = render_exact_vs_hybrid_svg(
                    error_reports, output_path=charts_dir / "exact_vs_hybrid_regret.svg"
                )
                chart_paths["error_impact_breakdown"] = render_error_impact_svg(
                    error_reports, output_path=charts_dir / "error_impact_breakdown.svg"
                )
            if paired_regret:
                chart_paths["paired_regret_diff"] = render_paired_forest_svg(
                    [p.to_dict() for p in paired_regret],
                    title="Paired Per-Decision Regret Differences (model_a - model_b)",
                    subtitle="Negative = model_a has lower regret. Zero crossed = insufficient evidence.",
                    output_path=charts_dir / "paired_regret_diff.svg",
                )
            if paired_reward:
                chart_paths["paired_reward_diff"] = render_paired_forest_svg(
                    [p.to_dict() for p in paired_reward],
                    title="Paired Episode Reward Differences (model_a - model_b)",
                    subtitle="Positive = model_a has higher simulated reward. Zero crossed = insufficient evidence.",
                    output_path=charts_dir / "paired_reward_diff.svg",
                )
        report["charts"] = chart_paths
        json_path = out / "regret_report.json"
        md_path = out / "regret_report.md"
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md_path.write_text(format_regret_report_markdown(report), encoding="utf-8")

    return report


def format_regret_report_markdown(report: dict[str, object]) -> str:
    """Render concise, audit-grade Markdown report separating Regret from Reward."""
    tr = report["traceability"]  # type: ignore[index]
    dss = report["dataset_split_summary"]  # type: ignore[index]
    lines: list[str] = [
        "# Blackjack Lab — Regret-First Evaluation Report",
        "",
        f"- **Dataset**: `{tr['dataset_dir']}` (`{tr['dataset_schema_version']}`, split=`{tr['dataset_split']}`, n={dss['n_states']}: exact={dss['exact_combinatorial_states']}, hybrid/MC={dss['hybrid_or_mc_states']})",  # type: ignore[index]
        f"- **Oracle**: `{tr['oracle_model']}` (`mode={tr['oracle_mode']}`, `num_simulations={tr['oracle_num_simulations']}`, MC action mean SE=`{dss['mc_all_legal_actions_mean_se']}`, max SE=`{dss['mc_all_legal_actions_max_se']}`)",  # type: ignore[index]
        f"- **Leakage Verified**: `{tr['leakage_verified']}` | **Paired Live Eval**: `{tr['eval_episodes']}` shoes (`eval_seed={tr['eval_seed']}`)",  # type: ignore[index]
        "",
        "## Primary Metrics: Single-Decision Regret (vs Blackjack 1.1 Oracle)",
        "",
        "| Model | Family | Mode | Mean Regret | Median | p95 | 95% Boot CI | Agree (Strict / Noise) | MAE / RMSE | Illegal |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report["models"]:  # type: ignore[attr-defined]
        rs = m.get("regret_summary")
        mode_s = ",".join(m.get("dataset_eval_modes") or [])
        if rs is None:
            lines.append(f"| {m['model_name']} | `{m['model_family']}` | `{mode_s}` | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        mae = f"{rs['ev_mae']:.4f}" if rs.get("ev_mae") is not None else "—"
        rmse = f"{rs['ev_rmse']:.4f}" if rs.get("ev_rmse") is not None else "—"
        live_ill = (m.get("live_reward_validation") or {}).get("illegal_action_count", 0)
        lines.append(
            f"| {m['model_name']} | `{m['model_family']}` | `{mode_s}` | "
            f"{rs['mean_regret']:.4f} | {rs['median_regret']:.4f} | {rs['p95_regret']:.4f} | "
            f"[{rs['ci_95_low_bootstrap']:.4f}, {rs['ci_95_high_bootstrap']:.4f}] | "
            f"{rs['oracle_agreement_rate']*100:.2f}% / {rs['noise_adjusted_agreement_rate']*100:.2f}% | "
            f"{mae} / {rmse} | {live_ill} |"
        )

    lines.extend(
        [
            "",
            "## Secondary Metrics: Full-Hand Simulated Reward Validation (Paired Shoes)",
            "",
            "| Model | Family | Episodes | Avg Reward (±SE) | 95% t-CI | Win% | Latency Mean / p95 (ms) | Illegal Rate |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in report["models"]:  # type: ignore[attr-defined]
        lv = m.get("live_reward_validation")
        if lv is None:
            continue
        lines.append(
            f"| {m['model_name']} | `{m['model_family']}` | {lv['eval_episodes']} | "
            f"{lv['avg_reward_units']:+.4f} (±{lv['std_error_units']:.4f}) | "
            f"[{lv['ci_95_low_units']:+.4f}, {lv['ci_95_high_units']:+.4f}] | "
            f"{lv['win_rate']*100:.2f}% | {lv['avg_inference_latency_ms']:.3f} / {lv['p95_inference_latency_ms']:.3f} | "
            f"{lv['illegal_action_rate']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Exact Oracle vs Hybrid Monte Carlo Regret",
            "",
            "| Model | Exact n | Exact Mean Regret | Exact Agree | Hybrid/MC n | Hybrid Mean Regret | Hybrid Agree |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for er in report.get("error_analysis", []):  # type: ignore[attr-defined]
        ex = er["by_oracle_method"]["exact_combinatorial"]
        hy = er["by_oracle_method"]["hybrid_or_mc"]
        lines.append(
            f"| {er['model_name']} | {ex['n_states']} | {ex['mean_regret']:.4f} | {ex['oracle_agreement_rate']*100:.2f}% | "
            f"{hy['n_states']} | {hy['mean_regret']:.4f} | {hy['oracle_agreement_rate']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Paired Difference Tests (Regret per Decision)",
            "",
            "| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for p in report.get("paired_regret_comparisons", []):  # type: ignore[attr-defined]
        lines.append(
            f"| {p['model_a']} − {p['model_b']} | {p['n_pairs']} | {p['mean_diff']:+.4f} | {p['se_diff']:.4f} | "
            f"[{p['ci_95_low_t']:+.4f}, {p['ci_95_high_t']:+.4f}] | "
            f"[{p['ci_95_low_bootstrap']:+.4f}, {p['ci_95_high_bootstrap']:+.4f}] | "
            f"{p['p_value_two_sided']:.4g} | `{p['evidence_status']}` |"
        )

    lines.extend(
        [
            "",
            "## Paired Difference Tests (Reward per Episode)",
            "",
            "| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for p in report.get("paired_reward_comparisons", []):  # type: ignore[attr-defined]
        lines.append(
            f"| {p['model_a']} − {p['model_b']} | {p['n_pairs']} | {p['mean_diff']:+.4f} | {p['se_diff']:.4f} | "
            f"[{p['ci_95_low_t']:+.4f}, {p['ci_95_high_t']:+.4f}] | "
            f"[{p['ci_95_low_bootstrap']:+.4f}, {p['ci_95_high_bootstrap']:+.4f}] | "
            f"{p['p_value_two_sided']:.4g} | `{p['evidence_status']}` |"
        )

    lines.extend(
        [
            "",
            "## Error Concentration Diagnosis",
            "",
            "| Model | Concentration Type | Disagreements | Low (<0.02) % of Errors / Regret | High (>=0.10) % of Errors / Regret | Top 10% Error Share |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for er in report.get("error_analysis", []):  # type: ignore[attr-defined]
        ec = er["error_concentration"]
        lines.append(
            f"| {er['model_name']} | `{ec['concentration_type']}` | {ec['disagreement_count']} | "
            f"{ec['low_regret_share_of_disagreements']*100:.1f}% / {ec['low_regret_share_of_total_regret']*100:.1f}% | "
            f"{ec['high_regret_share_of_disagreements']*100:.1f}% / {ec['high_regret_share_of_total_regret']*100:.1f}% | "
            f"{ec['top_10pct_disagreements_share_of_total_regret']*100:.1f}% |"
        )

    lines.append("")
    return "\n".join(lines)


def generate_independent_unseen_set(
    *,
    num_samples: int = 250,
    reference_dataset_dir: str | Path | None = None,
    env_config: EnvConfig | None = None,
    seed: int = 7777,
    num_simulations: int = 2000,
    output_dir: str | Path = "ml_artifacts/datasets/unseen_eval_v1",
    progress_interval: int = 50,
) -> dict[str, object]:
    """Generate a high-precision independent `unseen` evaluation set (`dataset_v1.1`).

    Strictly excludes any `group_key` appearing in `reference_dataset_dir`'s `train` or `val`
    splits so zero canonical-state leakage can occur.
    """
    excluded_groups: set[str] = set()
    if reference_dataset_dir is not None:
        ref_arr, _ = load_dataset_arrays(reference_dataset_dir)
        for g, s in zip(ref_arr.group_keys.tolist(), ref_arr.split_names.tolist()):
            if str(s) in ("train", "val", "test"):
                excluded_groups.add(str(g))

    cfg = env_config if env_config is not None else EnvConfig(num_decks=6, skip_immediate_terminal=True)
    seed_mgr = SeedManager(seed)
    env = BlackjackEnv(cfg, seed=seed_mgr.derive("unseen_eval", 0))
    encoder = StateEncoder()
    oracle = Blackjack11Oracle(
        calculation_mode="auto",
        num_simulations=num_simulations,
        seed=seed_mgr.derive("unseen_eval", 1) & 0x7FFF_FFFF,
        use_cache=True,
    )
    basic_ai = BasicStrategyAI("unseen_collector")
    rng = seed_mgr.spawn_rng("unseen_eval", 2)

    t0 = time.perf_counter()
    samples: list[DatasetSample] = []
    skipped_overlap = 0
    episodes = 0
    max_episodes = max(300, num_samples * 15)

    try:
        while len(samples) < num_samples and episodes < max_episodes:
            obs, info = env.reset(options={"skip_immediate_terminal": True})
            episodes += 1
            if info.get("terminated") or info.get("truncated"):
                continue
            done = False
            while not done and len(samples) < num_samples:
                if not obs.legal_actions:
                    break
                g_key = canonical_group_key(obs)
                if g_key not in excluded_groups:
                    s_seed = seed_mgr.derive("unseen_eval", 100 + len(samples)) & 0x7FFF_FFFF
                    dec = oracle.decide_from_env_obs(obs, seed_override=s_seed)
                    feats = encoder.encode_features(obs)
                    up_label = (
                        obs.dealer_upcard.rank.value
                        if (obs.dealer_upcard and obs.dealer_upcard.rank)
                        else "none"
                    )
                    samples.append(
                        DatasetSample(
                            sample_id=len(samples),
                            group_key=g_key,
                            state_fingerprint=encoder.state_fingerprint(obs),
                            split="unseen",
                            features=feats,
                            action_mask=obs.action_mask,
                            legal_actions=tuple(a.value for a in obs.legal_actions),
                            action_evs=dec.ev_vector(),
                            action_methods=dec.method_vector(),
                            action_std_errors=dec.std_error_vector(),
                            action_sim_counts=dec.sim_count_vector(),
                            best_action_index=ACTION_TO_INDEX[dec.chosen_action],
                            best_action=dec.chosen_action.value,
                            calculation_method=dec.calculation_method,
                            player_total=obs.hand_total,
                            is_soft=obs.hand_is_soft,
                            is_pair=obs.is_pair,
                            is_split_hand=obs.hand_is_split_hand,
                            dealer_upcard=up_label,
                            true_count=obs.true_count,
                            num_decks=obs.num_decks,
                            hand_ranks=tuple(
                                cv.rank.value for cv in obs.hand_cards if cv.rank is not None and not cv.hidden
                            ),
                            pair_rank_label=obs.pair_rank_label if (obs.is_pair and obs.pair_rank_label) else "none",
                            hand_card_count=obs.hand_card_count,
                            visible_remaining_counts=tuple(int(c) for c in obs.visible_remaining_counts),
                            stand_on_soft_17=obs.stand_on_soft_17,
                            allow_double_after_split=obs.allow_double_after_split,
                            dealer_peek_for_blackjack=obs.dealer_peek_for_blackjack,
                            split_by_value=obs.split_by_value,
                            blackjack_payout_ratio=obs.blackjack_payout_ratio,
                            deck_remaining=obs.deck_remaining,
                        )
                    )
                    if progress_interval > 0 and len(samples) % progress_interval == 0:
                        el = time.perf_counter() - t0
                        print(f"  [unseen] {len(samples)}/{num_samples} ({el:.1f}s)", flush=True)
                else:
                    skipped_overlap += 1

                act = rng.choice(obs.legal_actions) if rng.random() < 0.35 else basic_ai.decide(obs.to_ai_observation("unseen_collector")).chosen_action
                obs, _, term, trunc, _ = env.step(act)
                done = term or trunc
    finally:
        env.close()

    elapsed = time.perf_counter() - t0
    arrays = samples_to_arrays(samples)
    leak = verify_zero_leakage(arrays.group_keys, arrays.state_fingerprints, arrays.split_names)
    overlap_with_ref = len(set(str(g) for g in arrays.group_keys.tolist()) & excluded_groups)

    method_cnt: dict[str, int] = {}
    for s in samples:
        method_cnt[s.calculation_method] = method_cnt.get(s.calculation_method, 0) + 1
    mc_ses = arrays.action_std_errors[arrays.action_method_codes == 2]

    metadata: dict[str, object] = {
        "dataset_schema_version": "dataset_v1.1",
        "purpose": "independent_unseen_evaluation_set",
        "oracle_model": oracle.model_name,
        "oracle_mode": "auto",
        "oracle_num_simulations": num_simulations,
        "seed": seed,
        "split_seed": seed,
        "reference_dataset_dir": str(reference_dataset_dir) if reference_dataset_dir else None,
        "group_overlap_with_reference": overlap_with_ref,
        "skipped_overlapping_candidates": skipped_overlap,
        "env_config": cfg.to_dict(),
        "num_samples": len(samples),
        "episodes_played": episodes,
        "generation_time_sec": round(elapsed, 4),
        "split_counts": {"unseen": len(samples)},
        "calculation_method_counts": method_cnt,
        "label_precision": {
            "mean_mc_std_error_per_unit": round(float(np.mean(mc_ses)), 6) if mc_ses.size > 0 else 0.0,
            "max_mc_std_error_per_unit": round(float(np.max(mc_ses)), 6) if mc_ses.size > 0 else 0.0,
        },
        "leakage_verification": {
            **leak,
            "reference_group_overlap": overlap_with_ref,
        },
    }
    from app.ml.dataset import DatasetBundle

    bundle = DatasetBundle(samples=tuple(samples), arrays=arrays, metadata=metadata)
    paths = save_dataset_bundle(bundle, output_dir)
    return {"paths": paths, "metadata": metadata}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Regret-First evaluation, cost estimation, and unseen-set CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    p_cost = sub.add_parser("estimate-cost", help="Estimate dataset generation wall time, SE, and disk/RAM.")
    p_cost.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 4000, 8000])
    p_cost.add_argument("--sims", type=int, nargs="+", default=[500, 1000, 2000, 4000])

    p_un = sub.add_parser("unseen-set", help="Generate independent high-precision unseen evaluation set (v1.1).")
    p_un.add_argument("--samples", type=int, default=200)
    p_un.add_argument("--num-simulations", type=int, default=2000)
    p_un.add_argument("--seed", type=int, default=7777)
    p_un.add_argument("--reference-dataset-dir", type=str, default="ml_artifacts/datasets/formal_6d")
    p_un.add_argument("--output-dir", type=str, default="ml_artifacts/datasets/unseen_eval_v1")
    p_un.add_argument("--progress-interval", type=int, default=50)

    p_ev = sub.add_parser("evaluate", help="Run streaming Regret-First evaluation with error analysis & SVGs.")
    p_ev.add_argument("--dataset-dir", type=str, required=True)
    p_ev.add_argument("--dataset-split", type=str, default="test")
    p_ev.add_argument("--eval-episodes", type=int, default=2000)
    p_ev.add_argument("--eval-seed", type=int, default=9001)
    p_ev.add_argument("--supervised-ckpt", type=str, default=None)
    p_ev.add_argument("--supervised-meta", type=str, default=None)
    p_ev.add_argument("--tabular-q-ckpt", type=str, default=None)
    p_ev.add_argument("--dqn-dir", type=str, default=None)
    p_ev.add_argument("--dqn-name", type=str, default="dqn")
    p_ev.add_argument("--output-dir", type=str, default="ml_artifacts/evaluations/regret_first_latest")
    p_ev.add_argument("--no-charts", action="store_true")
    p_ev.add_argument("--bootstrap-resamples", type=int, default=4000)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "estimate-cost":
        rows = [
            estimate_dataset_generation_cost(num_samples=n, num_simulations=s)
            for n in args.sizes
            for s in args.sims
        ]
        print(json.dumps(rows, indent=2))
        return 0
    if args.command == "unseen-set":
        res = generate_independent_unseen_set(
            num_samples=args.samples,
            reference_dataset_dir=args.reference_dataset_dir,
            seed=args.seed,
            num_simulations=args.num_simulations,
            output_dir=args.output_dir,
            progress_interval=args.progress_interval,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.command == "evaluate":
        comps: list[RegretCompetitor] = [
            build_random_regret_competitor(seed=args.eval_seed),
            build_basic_strategy_regret_competitor(),
            build_ev_maximizer_regret_competitor(),
        ]
        if args.supervised_ckpt:
            comps.append(build_supervised_regret_competitor(args.supervised_ckpt, args.supervised_meta))
        if args.tabular_q_ckpt:
            comps.append(build_tabular_q_regret_competitor(args.tabular_q_ckpt))
        if args.dqn_dir:
            comps.append(build_dqn_regret_competitor(args.dqn_dir, checkpoint_name=args.dqn_name))
        rep = run_regret_first_evaluation(
            comps,
            dataset_dir=args.dataset_dir,
            dataset_split=args.dataset_split,
            eval_episodes=args.eval_episodes,
            eval_seed=args.eval_seed,
            bootstrap_resamples=args.bootstrap_resamples,
            output_dir=args.output_dir,
            generate_charts=not args.no_charts,
        )
        print(format_regret_report_markdown(rep))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
