"""Fair unified Evaluation Arena for Blackjack Lab models (Phase 5).

Evaluates non-ML references and ML models under strictly identical:
- `EnvConfig` rules (S17/H17, DAS, Peek, payout, deck count, `skip_immediate_terminal=False`).
- Paired seeded shoes (`BlackjackEnv` initialized with the exact same `eval_seed` for every model).
- Information isolation (strictly public `EnvObservation`, zero hole-card leakage).

Model families are kept strictly distinct and never conflated:
- `random_baseline`: `RandomAI`
- `rule_based`: `BasicStrategyAI`
- `math_dp_approx`: `EVMaximizerAI` (composition-weighted DP approx, NOT Blackjack 1.1)
- `math_oracle`: `Blackjack11Oracle` (exact/hybrid/MC math reference)
- `supervised_nn`: `SupervisedNeuralAI`
- `tabular_rl`: `TabularQLearningAgent`
- `deep_rl`: `DQNAgent`
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Literal

import numpy as np

from app.engine.enums import HandOutcome, PlayerAction
from app.ml.dataset import DatasetArrays
from app.ml.env import BlackjackEnv
from app.ml.oracle_agent import Blackjack11Oracle
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import StateEncoder
from app.ml.types import ACTION_ORDER, ACTION_TO_INDEX, EnvConfig, EnvObservation
from app.research.ai_agents import BasicStrategyAI, EVMaximizerAI, RandomAI

ModelFamily = Literal[
    "random_baseline",
    "rule_based",
    "math_dp_approx",
    "math_oracle",
    "supervised_nn",
    "tabular_rl",
    "deep_rl",
]


@dataclass(frozen=True, slots=True)
class ModelEvalResult:
    """Comprehensive evaluation metrics for one model over identical conditions."""

    model_name: str
    model_family: ModelFamily
    model_version: str
    checkpoint_path: str | None
    training_time_sec: float | None
    eval_seed: int
    eval_episodes: int
    total_hands: int
    avg_reward_units: float
    ev_percent: float
    std_dev_units: float
    std_error_units: float
    ci_95_low_units: float
    ci_95_high_units: float
    win_rate: float
    loss_rate: float
    push_rate: float
    bust_rate: float
    blackjack_rate: float
    decision_count: int
    illegal_action_count: int
    avg_inference_latency_ms: float
    p95_inference_latency_ms: float
    eval_wall_time_sec: float
    # Held-out dataset metrics against Blackjack 1.1 Oracle (None if not evaluated)
    dataset_split: str | None = None
    dataset_samples: int | None = None
    ev_mae: float | None = None
    ev_rmse: float | None = None
    oracle_agreement_rate: float | None = None
    mean_ev_regret: float | None = None
    extra: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "checkpoint_path": self.checkpoint_path,
            "training_time_sec": (
                round(self.training_time_sec, 4) if self.training_time_sec is not None else None
            ),
            "eval_seed": self.eval_seed,
            "eval_episodes": self.eval_episodes,
            "total_hands": self.total_hands,
            "avg_reward_units": round(self.avg_reward_units, 6),
            "ev_percent": round(self.ev_percent, 4),
            "std_dev_units": round(self.std_dev_units, 6),
            "std_error_units": round(self.std_error_units, 6),
            "ci_95_low_units": round(self.ci_95_low_units, 6),
            "ci_95_high_units": round(self.ci_95_high_units, 6),
            "win_rate": round(self.win_rate, 6),
            "loss_rate": round(self.loss_rate, 6),
            "push_rate": round(self.push_rate, 6),
            "bust_rate": round(self.bust_rate, 6),
            "blackjack_rate": round(self.blackjack_rate, 6),
            "decision_count": self.decision_count,
            "illegal_action_count": self.illegal_action_count,
            "avg_inference_latency_ms": round(self.avg_inference_latency_ms, 4),
            "p95_inference_latency_ms": round(self.p95_inference_latency_ms, 4),
            "eval_wall_time_sec": round(self.eval_wall_time_sec, 4),
            "dataset_split": self.dataset_split,
            "dataset_samples": self.dataset_samples,
            "ev_mae": round(self.ev_mae, 6) if self.ev_mae is not None else None,
            "ev_rmse": round(self.ev_rmse, 6) if self.ev_rmse is not None else None,
            "oracle_agreement_rate": (
                round(self.oracle_agreement_rate, 6)
                if self.oracle_agreement_rate is not None
                else None
            ),
            "mean_ev_regret": (
                round(self.mean_ev_regret, 6) if self.mean_ev_regret is not None else None
            ),
            "extra": dict(self.extra) if self.extra else None,
        }


@dataclass(frozen=True, slots=True)
class EvaluationCompetitor:
    """Normalized adapter for any agent evaluated inside the unified Evaluation Arena."""

    name: str
    model_family: ModelFamily
    model_version: str
    decide_fn: Callable[[EnvObservation], tuple[PlayerAction, dict[str, float] | None]]
    checkpoint_path: str | None = None
    training_time_sec: float | None = None
    max_episodes_override: int | None = None
    batch_dataset_eval_fn: Callable[[DatasetArrays], dict[str, float | int | None]] | None = None
    extra: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Complete reproducible comparison report across all evaluated models."""

    env_config: dict[str, object]
    eval_seed: int
    eval_episodes: int
    paired_shoes: bool
    dataset_split: str | None
    dataset_leakage_verified: bool | None
    results: tuple[ModelEvalResult, ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "env_config": self.env_config,
            "eval_seed": self.eval_seed,
            "eval_episodes": self.eval_episodes,
            "paired_shoes": self.paired_shoes,
            "dataset_split": self.dataset_split,
            "dataset_leakage_verified": self.dataset_leakage_verified,
            "results": [r.to_dict() for r in self.results],
            "notes": list(self.notes),
        }

    def format_markdown_table(self) -> str:
        """Render a concise plain-text Markdown summary table with honest metric labels."""
        lines = [
            "| Model | Family | Episodes | Avg Reward (SE) | 95% CI | Win% | Oracle Agree | MAE | Regret | Train(s) | Latency(ms) | Illegal |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in self.results:
            agree = f"{r.oracle_agreement_rate * 100:.2f}%" if r.oracle_agreement_rate is not None else "N/A"
            mae = f"{r.ev_mae:.4f}" if r.ev_mae is not None else "N/A"
            regret = f"{r.mean_ev_regret:.4f}" if r.mean_ev_regret is not None else "N/A"
            tr_t = f"{r.training_time_sec:.2f}" if r.training_time_sec is not None else "N/A"
            lines.append(
                f"| {r.model_name} | `{r.model_family}` | {r.eval_episodes} | "
                f"{r.avg_reward_units:+.4f} (±{r.std_error_units:.4f}) | "
                f"[{r.ci_95_low_units:+.4f}, {r.ci_95_high_units:+.4f}] | "
                f"{r.win_rate * 100:.2f}% | {agree} | {mae} | {regret} | "
                f"{tr_t} | {r.avg_inference_latency_ms:.4f} | {r.illegal_action_count} |"
            )
        return "\n".join(lines)


def _compute_dataset_metrics_via_fn(
    competitor: EvaluationCompetitor,
    arrays: DatasetArrays,
    *,
    env_config: EnvConfig,
    obs_lookup: list[EnvObservation] | None = None,
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, Oracle Agreement, and Mean EV Regret on a held-out dataset split."""
    if competitor.batch_dataset_eval_fn is not None:
        return competitor.batch_dataset_eval_fn(arrays)
    if obs_lookup is None or len(obs_lookup) != len(arrays):
        return {
            "ev_mae": None,
            "ev_rmse": None,
            "oracle_agreement_rate": None,
            "mean_ev_regret": None,
            "dataset_samples": len(arrays),
        }

    agree = 0
    regret_sum = 0.0
    abs_err_sum = 0.0
    sq_err_sum = 0.0
    ev_count = 0
    valid_count = 0

    for i, obs in enumerate(obs_lookup):
        if not obs.legal_actions:
            continue
        valid_count += 1
        chosen, pred_map = competitor.decide_fn(obs)
        chosen_idx = ACTION_TO_INDEX[chosen]
        legal_indices = [
            a_idx for a_idx in range(len(ACTION_ORDER)) if bool(arrays.action_masks[i, a_idx])
        ]
        oracle_best_ev = max(float(arrays.action_evs[i, a_idx]) for a_idx in legal_indices)
        best_idx = int(arrays.best_action_indices[i])
        if not bool(arrays.action_masks[i, best_idx]):
            best_idx = max(legal_indices, key=lambda a_idx: float(arrays.action_evs[i, a_idx]))
        if chosen_idx == best_idx or abs(float(arrays.action_evs[i, chosen_idx]) - oracle_best_ev) <= 1e-9:
            agree += 1
        regret_sum += max(0.0, oracle_best_ev - float(arrays.action_evs[i, chosen_idx]))
        if pred_map is not None:
            for a_idx, act in enumerate(ACTION_ORDER):
                if arrays.action_masks[i, a_idx] and act.value in pred_map:
                    diff = float(pred_map[act.value] - arrays.action_evs[i, a_idx])
                    abs_err_sum += abs(diff)
                    sq_err_sum += diff * diff
                    ev_count += 1

    if valid_count == 0:
        return {
            "ev_mae": None,
            "ev_rmse": None,
            "oracle_agreement_rate": None,
            "mean_ev_regret": None,
            "dataset_samples": 0,
        }
    return {
        "ev_mae": (abs_err_sum / ev_count) if ev_count > 0 else None,
        "ev_rmse": math.sqrt(sq_err_sum / ev_count) if ev_count > 0 else None,
        "oracle_agreement_rate": agree / valid_count,
        "mean_ev_regret": regret_sum / valid_count,
        "dataset_samples": valid_count,
    }


def _evaluate_on_live_env(
    competitor: EvaluationCompetitor,
    *,
    env_config: EnvConfig,
    num_episodes: int,
    eval_seed: int,
    encoder: StateEncoder,
) -> tuple[dict[str, float | int], list[float]]:
    """Run one competitor through `BlackjackEnv` with paired seeded shoes."""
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

    latencies_ms: list[float] = []
    decision_count = 0
    illegal_count = 0
    total_hands = wins = losses = pushes = busts = blackjacks = 0
    mean_r = 0.0
    m2_r = 0.0
    ep_done = 0

    t_wall0 = time.perf_counter()
    try:
        for ep in range(1, num_episodes + 1):
            obs, info = env.reset()
            ep_reward = 0.0
            terminated = bool(info.get("terminated", False))
            truncated = bool(info.get("truncated", False))

            while not (terminated or truncated):
                t0 = time.perf_counter()
                chosen, _ = competitor.decide_fn(obs)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                decision_count += 1
                if chosen not in obs.legal_actions:
                    illegal_count += 1
                    chosen = obs.legal_actions[0]
                obs, reward, terminated, truncated, info = env.step(chosen)
                ep_reward += reward

            ep_done = ep
            delta = ep_reward - mean_r
            mean_r += delta / ep_done
            m2_r += delta * (ep_reward - mean_r)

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
    var = m2_r / max(1, ep_done - 1)
    std_dev = math.sqrt(var)
    std_err = math.sqrt(var / max(1, ep_done))
    return (
        {
            "eval_episodes": ep_done,
            "total_hands": total_hands,
            "avg_reward_units": mean_r,
            "std_dev_units": std_dev,
            "std_error_units": std_err,
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "busts": busts,
            "blackjacks": blackjacks,
            "decision_count": decision_count,
            "illegal_action_count": illegal_count,
            "wall_sec": wall_sec,
        },
        latencies_ms,
    )


def make_random_competitor(*, seed: int = DEFAULT_MASTER_SEED) -> EvaluationCompetitor:
    rng = random.Random(SeedManager(seed).derive("eval", 900))
    ai = RandomAI("Random AI", rng=rng)
    return EvaluationCompetitor(
        name="Random AI",
        model_family="random_baseline",
        model_version="random_v1.0",
        decide_fn=lambda obs: (ai.decide(obs.to_ai_observation("Random AI")).chosen_action, None),
    )


def make_basic_strategy_competitor() -> EvaluationCompetitor:
    ai = BasicStrategyAI("Basic Strategy AI")
    return EvaluationCompetitor(
        name="Basic Strategy AI",
        model_family="rule_based",
        model_version="basic_strategy_v1.0",
        decide_fn=lambda obs: (
            ai.decide(obs.to_ai_observation("Basic Strategy AI")).chosen_action,
            None,
        ),
    )


def make_ev_maximizer_competitor() -> EvaluationCompetitor:
    ai = EVMaximizerAI("EV Maximizer AI (DP Approx)")
    return EvaluationCompetitor(
        name="EV Maximizer AI (DP Approx)",
        model_family="math_dp_approx",
        model_version="ev_dp_approx_v1.0",
        decide_fn=lambda obs: (
            (d := ai.decide(obs.to_ai_observation("EV Maximizer AI"))).chosen_action,
            d.action_evs,
        ),
        extra={"is_approximate": True},
    )


def make_oracle_competitor(
    *,
    num_simulations: int = 1000,
    seed: int = DEFAULT_MASTER_SEED,
    max_episodes: int = 200,
) -> EvaluationCompetitor:
    oracle = Blackjack11Oracle(
        calculation_mode="auto",
        num_simulations=num_simulations,
        seed=SeedManager(seed).derive("eval", 950) & 0x7FFF_FFFF,
        use_cache=True,
    )
    return EvaluationCompetitor(
        name="Blackjack 1.1 Oracle",
        model_family="math_oracle",
        model_version="blackjack_1.1",
        decide_fn=lambda obs: (
            (d := oracle.decide_from_env_obs(obs)).chosen_action,
            d.action_evs,
        ),
        max_episodes_override=max_episodes,
        extra={"calculation_mode": "auto", "num_simulations": num_simulations},
    )


def make_supervised_competitor(
    weights_path: str,
    metadata_path: str | None = None,
    *,
    name: str = "Supervised Neural AI",
) -> EvaluationCompetitor:
    import torch

    from app.ml.supervised.agent import SupervisedNeuralAI
    from app.ml.supervised.trainer import (
        SupervisedTrainConfig,
        evaluate_supervised_split,
    )

    agent = SupervisedNeuralAI.from_checkpoint(weights_path, metadata_path, name=name)
    tr_time_raw = agent.metadata.get("training_time_sec")
    tr_time = float(tr_time_raw) if isinstance(tr_time_raw, (int, float)) else None

    def _batch_eval(arr: DatasetArrays) -> dict[str, float | int | None]:
        tcfg = SupervisedTrainConfig()
        m = evaluate_supervised_split(
            agent.model, arr, split_name="eval", train_config=tcfg, device=torch.device("cpu")
        )
        return {
            "ev_mae": m.ev_mae,
            "ev_rmse": m.ev_rmse,
            "oracle_agreement_rate": m.oracle_agreement_rate,
            "mean_ev_regret": m.mean_ev_regret,
            "dataset_samples": m.num_samples,
        }

    return EvaluationCompetitor(
        name=name,
        model_family="supervised_nn",
        model_version=agent.model_version,
        checkpoint_path=weights_path,
        training_time_sec=tr_time,
        decide_fn=lambda obs: ((d := agent.decide(obs)).chosen_action, d.predicted_evs),
        batch_dataset_eval_fn=_batch_eval,
        extra={"feature_schema_version": agent.metadata.get("feature_schema_version")},
    )


def make_tabular_q_competitor(
    checkpoint_path: str,
    *,
    name: str = "Tabular Q-Learning",
) -> EvaluationCompetitor:
    from app.ml.rl.tabular_q import TabularQLearningAgent

    agent, meta = TabularQLearningAgent.load(checkpoint_path, name=name)
    tr_time_raw = meta.get("training_time_sec")
    tr_time = float(tr_time_raw) if isinstance(tr_time_raw, (int, float)) else None
    return EvaluationCompetitor(
        name=name,
        model_family="tabular_rl",
        model_version=agent.config.model_version,
        checkpoint_path=checkpoint_path,
        training_time_sec=tr_time,
        decide_fn=lambda obs: ((d := agent.decide(obs)).chosen_action, d.q_values),
        extra={
            "num_states_visited": len(agent.q_table),
            "episodes_trained": agent.episodes_trained,
            "tabular_schema_version": meta.get("tabular_schema_version"),
        },
    )


def make_dqn_competitor(
    checkpoint_dir: str,
    *,
    checkpoint_name: str = "dqn",
    name: str = "DQN AI",
) -> EvaluationCompetitor:
    import torch

    from app.ml.rl.dqn import DQNAgent, _mask_q_values

    agent, meta = DQNAgent.load(checkpoint_dir, checkpoint_name=checkpoint_name, name=name)
    tr_time_raw = meta.get("training_time_sec")
    tr_time = float(tr_time_raw) if isinstance(tr_time_raw, (int, float)) else None

    @torch.no_grad()
    def _batch_eval(arr: DatasetArrays) -> dict[str, float | int | None]:
        if len(arr) == 0:
            return {
                "ev_mae": None,
                "ev_rmse": None,
                "oracle_agreement_rate": None,
                "mean_ev_regret": None,
                "dataset_samples": 0,
            }
        x = torch.from_numpy(arr.features)
        m = torch.from_numpy(arr.action_masks)
        target_ev = torch.from_numpy(arr.action_evs)
        target_idx = torch.from_numpy(arr.best_action_indices)

        q_raw = agent.online_net(x)
        masked_q = _mask_q_values(q_raw, m)
        best_idx = torch.argmax(masked_q, dim=-1)

        mask_f = m.to(dtype=q_raw.dtype)
        legal_cnt = torch.clamp(mask_f.sum(), min=1.0)
        abs_err = (torch.abs(q_raw - target_ev) * mask_f).sum() / legal_cnt
        sq_err = (((q_raw - target_ev) ** 2) * mask_f).sum() / legal_cnt
        agree = (best_idx == target_idx).to(dtype=torch.float32).mean()
        rows = torch.arange(len(arr))
        regret = (target_ev[rows, target_idx] - target_ev[rows, best_idx]).mean()
        return {
            "ev_mae": float(abs_err.item()),
            "ev_rmse": float(torch.sqrt(sq_err).item()),
            "oracle_agreement_rate": float(agree.item()),
            "mean_ev_regret": float(regret.item()),
            "dataset_samples": len(arr),
        }

    return EvaluationCompetitor(
        name=name,
        model_family="deep_rl",
        model_version=agent.config.model_version,
        checkpoint_path=f"{checkpoint_dir}/{checkpoint_name}.online.pt",
        training_time_sec=tr_time,
        decide_fn=lambda obs: ((d := agent.decide(obs)).chosen_action, d.q_values),
        batch_dataset_eval_fn=_batch_eval,
        extra={
            "episodes_trained": agent.episodes_trained,
            "grad_steps": agent.grad_steps,
            "use_double_dqn": agent.config.use_double_dqn,
        },
    )


def _sample_heldout_observations_for_oracle_agreement(
    *,
    env_config: EnvConfig,
    num_states: int,
    seed: int,
    oracle_num_simulations: int = 800,
) -> tuple[DatasetArrays, list[EnvObservation]]:
    """Collect a small strictly independent held-out live test set labeled by Blackjack 1.1."""
    from app.ml.dataset import DatasetSample, assign_group_split, canonical_group_key, samples_to_arrays

    encoder = StateEncoder()
    seed_mgr = SeedManager(seed)
    env = BlackjackEnv(
        EnvConfig(
            num_decks=env_config.num_decks,
            penetration=env_config.penetration,
            stand_on_soft_17=env_config.stand_on_soft_17,
            blackjack_payout_ratio=env_config.blackjack_payout_ratio,
            allow_double_after_split=env_config.allow_double_after_split,
            split_by_value=env_config.split_by_value,
            dealer_peek_for_blackjack=env_config.dealer_peek_for_blackjack,
            skip_immediate_terminal=True,
        ),
        seed=seed_mgr.derive("eval", 500),
        encoder=encoder,
    )
    oracle = Blackjack11Oracle(
        calculation_mode="auto",
        num_simulations=oracle_num_simulations,
        seed=seed_mgr.derive("eval", 501) & 0x7FFF_FFFF,
        use_cache=True,
    )
    basic_ai = BasicStrategyAI("eval_probe")
    obs_list: list[EnvObservation] = []
    samples: list[DatasetSample] = []

    try:
        while len(samples) < num_states:
            obs, info = env.reset(options={"skip_immediate_terminal": True})
            if info.get("terminated") or info.get("truncated"):
                continue
            done = False
            while not done and len(samples) < num_states:
                if not obs.legal_actions:
                    break
                dec = oracle.decide_from_env_obs(
                    obs, seed_override=seed_mgr.derive("eval", 600 + len(samples)) & 0x7FFF_FFFF
                )
                feats = encoder.encode_features(obs)
                g_key = canonical_group_key(obs)
                obs_list.append(obs)
                samples.append(
                    DatasetSample(
                        sample_id=len(samples),
                        group_key=g_key,
                        state_fingerprint=encoder.state_fingerprint(obs),
                        split=assign_group_split(g_key, split_seed=seed, train_ratio=0.0, val_ratio=0.0, test_ratio=1.0),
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
                        dealer_upcard=obs.dealer_upcard.rank.value if obs.dealer_upcard and obs.dealer_upcard.rank else "none",
                        true_count=obs.true_count,
                        num_decks=obs.num_decks,
                    )
                )
                act = basic_ai.decide(obs.to_ai_observation("eval_probe")).chosen_action
                obs, _, term, trunc, _ = env.step(act)
                done = term or trunc
    finally:
        env.close()
    return samples_to_arrays(samples), obs_list


def evaluate_models(
    competitors: Sequence[EvaluationCompetitor],
    *,
    env_config: EnvConfig | None = None,
    eval_episodes: int = 1000,
    eval_seed: int = 9001,
    dataset_arrays: DatasetArrays | None = None,
    dataset_split: str | None = "test",
    dataset_leakage_verified: bool | None = None,
    oracle_probe_states: int = 0,
    oracle_num_simulations: int = 800,
) -> EvaluationReport:
    """Run a fair paired-shoe comparison across all provided competitors."""
    if not competitors:
        raise ValueError("At least one competitor is required for evaluation.")
    if eval_episodes < 1:
        raise ValueError(f"eval_episodes must be >= 1, got {eval_episodes}.")

    cfg = env_config if env_config is not None else EnvConfig(num_decks=6)
    encoder = StateEncoder()

    target_arrays: DatasetArrays | None = None
    obs_lookup: list[EnvObservation] | None = None
    resolved_split: str | None = dataset_split

    if dataset_arrays is not None:
        if dataset_split is not None and any(str(s) == dataset_split for s in dataset_arrays.split_names.tolist()):
            target_arrays = dataset_arrays.subset(dataset_split)  # type: ignore[arg-type]
        else:
            target_arrays = dataset_arrays
            resolved_split = dataset_split or "custom"
    elif oracle_probe_states > 0:
        target_arrays, obs_lookup = _sample_heldout_observations_for_oracle_agreement(
            env_config=cfg,
            num_states=oracle_probe_states,
            seed=eval_seed,
            oracle_num_simulations=oracle_num_simulations,
        )
        resolved_split = "live_probe"

    results: list[ModelEvalResult] = []
    notes: list[str] = [
        "All models evaluated under identical rules, strictly public observations, and skip_immediate_terminal=False.",
        "Paired shoes: every model starts from the exact same eval_seed inside BlackjackEnv.",
        "Non-ML references (RandomAI, BasicStrategyAI, EVMaximizerAI, Blackjack 1.1 Oracle) are explicitly separated from ML models (supervised_nn, tabular_rl, deep_rl).",
    ]

    for comp in competitors:
        ep_count = (
            min(eval_episodes, comp.max_episodes_override)
            if comp.max_episodes_override is not None
            else eval_episodes
        )
        if comp.max_episodes_override is not None and ep_count < eval_episodes:
            notes.append(
                f"{comp.name} capped at {ep_count} episodes (CPU budget override; full run was {eval_episodes})."
            )

        stats, lats = _evaluate_on_live_env(
            comp,
            env_config=cfg,
            num_episodes=ep_count,
            eval_seed=eval_seed,
            encoder=encoder,
        )
        avg_lat = float(np.mean(lats)) if lats else 0.0
        p95_lat = float(np.percentile(lats, 95)) if lats else 0.0

        ds_mae = ds_rmse = ds_agree = ds_regret = None
        ds_samples: int | None = None
        if target_arrays is not None and len(target_arrays) > 0:
            ds_m = _compute_dataset_metrics_via_fn(
                comp, target_arrays, env_config=cfg, obs_lookup=obs_lookup
            )
            ds_mae = ds_m["ev_mae"]  # type: ignore[assignment]
            ds_rmse = ds_m["ev_rmse"]  # type: ignore[assignment]
            ds_agree = ds_m["oracle_agreement_rate"]  # type: ignore[assignment]
            ds_regret = ds_m["mean_ev_regret"]  # type: ignore[assignment]
            ds_samples = ds_m["dataset_samples"]  # type: ignore[assignment]

        total_hands = int(stats["total_hands"])
        mean_r = float(stats["avg_reward_units"])
        std_err = float(stats["std_error_units"])
        results.append(
            ModelEvalResult(
                model_name=comp.name,
                model_family=comp.model_family,
                model_version=comp.model_version,
                checkpoint_path=comp.checkpoint_path,
                training_time_sec=comp.training_time_sec,
                eval_seed=eval_seed,
                eval_episodes=int(stats["eval_episodes"]),
                total_hands=total_hands,
                avg_reward_units=mean_r,
                ev_percent=mean_r * 100.0,
                std_dev_units=float(stats["std_dev_units"]),
                std_error_units=std_err,
                ci_95_low_units=mean_r - 1.96 * std_err,
                ci_95_high_units=mean_r + 1.96 * std_err,
                win_rate=int(stats["wins"]) / max(1, total_hands),
                loss_rate=int(stats["losses"]) / max(1, total_hands),
                push_rate=int(stats["pushes"]) / max(1, total_hands),
                bust_rate=int(stats["busts"]) / max(1, total_hands),
                blackjack_rate=int(stats["blackjacks"]) / max(1, total_hands),
                decision_count=int(stats["decision_count"]),
                illegal_action_count=int(stats["illegal_action_count"]),
                avg_inference_latency_ms=avg_lat,
                p95_inference_latency_ms=p95_lat,
                eval_wall_time_sec=float(stats["wall_sec"]),
                dataset_split=resolved_split if ds_samples is not None else None,
                dataset_samples=ds_samples,
                ev_mae=ds_mae,
                ev_rmse=ds_rmse,
                oracle_agreement_rate=ds_agree,
                mean_ev_regret=ds_regret,
                extra=comp.extra,
            )
        )

    return EvaluationReport(
        env_config=cfg.to_dict(),
        eval_seed=eval_seed,
        eval_episodes=eval_episodes,
        paired_shoes=True,
        dataset_split=resolved_split if target_arrays is not None else None,
        dataset_leakage_verified=dataset_leakage_verified,
        results=tuple(results),
        notes=tuple(notes),
    )
