"""Separate training routines and CLI for Tabular Q-Learning and DQN (Phase 4)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from app.engine.enums import HandOutcome
from app.ml.env import BlackjackEnv
from app.ml.rl.dqn import DQNConfig, DQNAgent
from app.ml.rl.tabular_q import TabularQConfig, TabularQLearningAgent
from app.ml.rl.types import MODEL_FAMILY_DQN, MODEL_FAMILY_TABULAR_RL, RLEvalSummary
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import StateEncoder
from app.ml.types import EnvConfig


def evaluate_rl_agent(
    agent: TabularQLearningAgent | DQNAgent,
    *,
    env_config: EnvConfig,
    num_episodes: int = 1000,
    eval_seed: int = 9001,
) -> RLEvalSummary:
    """Evaluate an RL agent greedily on a held-out seed with `skip_immediate_terminal=False`."""
    eval_cfg = EnvConfig(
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
    env = BlackjackEnv(eval_cfg, seed=eval_seed, encoder=agent.encoder)

    total_hands = wins = losses = pushes = busts = 0
    illegal_count = 0
    decision_count = 0
    latency_sum_ms = 0.0
    mean_r = 0.0
    m2_r = 0.0
    ep_done = 0

    try:
        for ep in range(1, num_episodes + 1):
            obs, info = env.reset()
            ep_reward = 0.0
            terminated = bool(info.get("terminated", False))
            truncated = bool(info.get("truncated", False))

            while not (terminated or truncated):
                dec = agent.decide(obs)
                decision_count += 1
                latency_sum_ms += dec.latency_ms
                if dec.chosen_action not in obs.legal_actions:
                    illegal_count += 1
                obs, reward, terminated, truncated, info = env.step(dec.chosen_action)
                ep_reward += reward

            ep_done = ep
            delta = ep_reward - mean_r
            mean_r += delta / ep_done
            m2_r += delta * (ep_reward - mean_r)

            for s in obs.settlements:
                total_hands += 1
                if s.outcome in (HandOutcome.WIN, HandOutcome.NATURAL_BLACKJACK):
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

    var = m2_r / max(1, ep_done - 1)
    std_dev = math.sqrt(var)
    std_err = math.sqrt(var / max(1, ep_done))
    return RLEvalSummary(
        num_episodes=ep_done,
        eval_seed=eval_seed,
        avg_reward_units=mean_r,
        std_dev_units=std_dev,
        std_error_units=std_err,
        ci_95_low_units=mean_r - 1.96 * std_err,
        ci_95_high_units=mean_r + 1.96 * std_err,
        win_rate=wins / max(1, total_hands),
        loss_rate=losses / max(1, total_hands),
        push_rate=pushes / max(1, total_hands),
        bust_rate=busts / max(1, total_hands),
        total_hands=total_hands,
        avg_inference_latency_ms=latency_sum_ms / max(1, decision_count),
        illegal_action_count=illegal_count,
    )


@dataclass(frozen=True, slots=True)
class TabularQTrainResult:
    """Result returned by `train_tabular_q`."""

    agent: TabularQLearningAgent
    env_config: EnvConfig
    episodes: int
    seed: int
    training_time_sec: float
    num_states_visited: int
    history: list[dict[str, float]]
    eval_summary: RLEvalSummary | None
    periodic_checkpoints: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "model_family": MODEL_FAMILY_TABULAR_RL,
            "model_version": self.agent.config.model_version,
            "episodes": self.episodes,
            "seed": self.seed,
            "training_time_sec": round(self.training_time_sec, 4),
            "num_states_visited": self.num_states_visited,
            "total_updates": self.agent.total_updates,
            "config": self.agent.config.to_dict(),
            "env_config": self.env_config.to_dict(),
            "eval_summary": self.eval_summary.to_dict() if self.eval_summary else None,
            "periodic_checkpoints": list(self.periodic_checkpoints),
            "history": self.history,
        }


@dataclass(frozen=True, slots=True)
class DQNTrainResult:
    """Result returned by `train_dqn`."""

    agent: DQNAgent
    env_config: EnvConfig
    episodes: int
    seed: int
    training_time_sec: float
    env_steps: int
    grad_steps: int
    target_sync_count: int
    history: list[dict[str, float]]
    eval_summary: RLEvalSummary | None
    periodic_checkpoints: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "model_family": MODEL_FAMILY_DQN,
            "model_version": self.agent.config.model_version,
            "episodes": self.episodes,
            "seed": self.seed,
            "training_time_sec": round(self.training_time_sec, 4),
            "env_steps": self.env_steps,
            "grad_steps": self.grad_steps,
            "target_sync_count": self.target_sync_count,
            "config": self.agent.config.to_dict(),
            "env_config": self.env_config.to_dict(),
            "eval_summary": self.eval_summary.to_dict() if self.eval_summary else None,
            "periodic_checkpoints": list(self.periodic_checkpoints),
            "history": self.history,
        }


def train_tabular_q(
    *,
    env_config: EnvConfig | None = None,
    q_config: TabularQConfig | None = None,
    episodes: int = 10000,
    seed: int = DEFAULT_MASTER_SEED,
    log_interval: int = 2000,
    eval_episodes: int = 1000,
    eval_interval: int = 0,
    checkpoint_dir: str | Path | None = None,
    checkpoint_interval: int = 0,
) -> TabularQTrainResult:
    """Train a discrete Tabular Q-Learning agent on `BlackjackEnv`."""
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}.")
    if log_interval < 1:
        raise ValueError(f"log_interval must be >= 1, got {log_interval}.")
    if checkpoint_interval < 0 or eval_interval < 0:
        raise ValueError("checkpoint_interval and eval_interval must be >= 0.")
    cfg = env_config if env_config is not None else EnvConfig(num_decks=6)
    train_env_cfg = EnvConfig(
        num_decks=cfg.num_decks,
        penetration=cfg.penetration,
        stand_on_soft_17=cfg.stand_on_soft_17,
        blackjack_payout_ratio=cfg.blackjack_payout_ratio,
        allow_double_after_split=cfg.allow_double_after_split,
        split_by_value=cfg.split_by_value,
        dealer_peek_for_blackjack=cfg.dealer_peek_for_blackjack,
        auto_reshuffle_shoe=cfg.auto_reshuffle_shoe,
        initial_bet=cfg.initial_bet,
        max_steps_per_episode=cfg.max_steps_per_episode,
        skip_immediate_terminal=True,
        deal_mode=cfg.deal_mode,
        player_id=cfg.player_id,
    )
    seed_mgr = SeedManager(seed)
    env_seed = seed_mgr.derive("train", 0)
    agent_rng = seed_mgr.spawn_rng("agent", 0)
    eval_seed = seed_mgr.derive("eval", 0)

    encoder = StateEncoder()
    env = BlackjackEnv(train_env_cfg, seed=env_seed, encoder=encoder)
    agent = TabularQLearningAgent(q_config, encoder=encoder, rng=agent_rng)
    agent.seed = seed
    agent.env_config_meta = cfg.to_dict()

    history: list[dict[str, float]] = []
    window_rewards: list[float] = []
    periodic_checkpoints: list[str] = []
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    t0 = time.perf_counter()

    try:
        for ep in range(1, episodes + 1):
            obs, info = env.reset()
            terminated = bool(info.get("terminated", False))
            truncated = bool(info.get("truncated", False))
            ep_reward = 0.0
            eps = agent.current_epsilon(ep - 1)

            while not (terminated or truncated):
                state_key = agent.encode_obs_key(obs)
                action, _, _ = agent.select_action(obs, explore=True, epsilon=eps)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                next_key = None if done else agent.encode_obs_key(next_obs)
                agent.update(
                    state_key=state_key,
                    action=action,
                    reward=reward,
                    next_state_key=next_key,
                    next_action_mask=next_obs.action_mask,
                    done=done,
                )
                ep_reward += reward
                obs = next_obs

            agent.episodes_trained += 1
            window_rewards.append(ep_reward)

            if ep % log_interval == 0 or ep == episodes:
                avg_w = sum(window_rewards) / len(window_rewards)
                entry: dict[str, float] = {
                    "episode": float(ep),
                    "avg_reward_units": round(avg_w, 6),
                    "epsilon": round(eps, 6),
                    "states_visited": float(len(agent.q_table)),
                }
                if eval_interval > 0 and eval_episodes > 0 and (ep % eval_interval == 0 or ep == episodes):
                    mid_eval = evaluate_rl_agent(
                        agent,
                        env_config=cfg,
                        num_episodes=min(eval_episodes, 500),
                        eval_seed=eval_seed,
                    )
                    entry["eval_avg_reward_units"] = round(mid_eval.avg_reward_units, 6)
                    entry["eval_win_rate"] = round(mid_eval.win_rate, 6)
                history.append(entry)
                window_rewards.clear()

            if (
                ckpt_root is not None
                and checkpoint_interval > 0
                and ep % checkpoint_interval == 0
                and ep < episodes
            ):
                agent.training_time_sec = time.perf_counter() - t0
                saved = agent.save(
                    ckpt_root / f"tabular_q_ep{ep}.json",
                    env_config=cfg,
                    extra_metadata={"checkpoint_episode": ep},
                )
                periodic_checkpoints.append(saved)
    finally:
        env.close()

    elapsed = time.perf_counter() - t0
    agent.training_time_sec = elapsed

    eval_summary = (
        evaluate_rl_agent(agent, env_config=cfg, num_episodes=eval_episodes, eval_seed=eval_seed)
        if eval_episodes > 0
        else None
    )
    return TabularQTrainResult(
        agent=agent,
        env_config=cfg,
        episodes=episodes,
        seed=seed,
        training_time_sec=elapsed,
        num_states_visited=len(agent.q_table),
        history=history,
        eval_summary=eval_summary,
        periodic_checkpoints=tuple(periodic_checkpoints),
    )


def train_dqn(
    *,
    env_config: EnvConfig | None = None,
    dqn_config: DQNConfig | None = None,
    episodes: int = 4000,
    seed: int = DEFAULT_MASTER_SEED,
    log_interval: int = 500,
    eval_episodes: int = 1000,
    eval_interval: int = 0,
    max_grad_steps: int | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_interval: int = 0,
    num_threads: int = 2,
    supervised_init_weights: str | Path | None = None,
    supervised_init_metadata: str | Path | None = None,
) -> DQNTrainResult:
    """Train a Deep Q-Network (DQN) agent on `BlackjackEnv`."""
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}.")
    if log_interval < 1:
        raise ValueError(f"log_interval must be >= 1, got {log_interval}.")
    if checkpoint_interval < 0 or eval_interval < 0:
        raise ValueError("checkpoint_interval and eval_interval must be >= 0.")
    if max_grad_steps is not None and max_grad_steps < 1:
        raise ValueError(f"max_grad_steps must be >= 1 or None, got {max_grad_steps}.")
    if num_threads >= 1:
        import torch

        torch.set_num_threads(num_threads)

    cfg = env_config if env_config is not None else EnvConfig(num_decks=6)
    train_env_cfg = EnvConfig(
        num_decks=cfg.num_decks,
        penetration=cfg.penetration,
        stand_on_soft_17=cfg.stand_on_soft_17,
        blackjack_payout_ratio=cfg.blackjack_payout_ratio,
        allow_double_after_split=cfg.allow_double_after_split,
        split_by_value=cfg.split_by_value,
        dealer_peek_for_blackjack=cfg.dealer_peek_for_blackjack,
        auto_reshuffle_shoe=cfg.auto_reshuffle_shoe,
        initial_bet=cfg.initial_bet,
        max_steps_per_episode=cfg.max_steps_per_episode,
        skip_immediate_terminal=True,
        deal_mode=cfg.deal_mode,
        player_id=cfg.player_id,
    )
    seed_mgr = SeedManager(seed)
    env_seed = seed_mgr.derive("train", 10)
    eval_seed = seed_mgr.derive("eval", 10)

    resolved_dqn_cfg = dqn_config if dqn_config is not None else DQNConfig(seed=seed)
    encoder = StateEncoder()
    env = BlackjackEnv(train_env_cfg, seed=env_seed, encoder=encoder)
    agent = DQNAgent(resolved_dqn_cfg, encoder=encoder)
    agent.env_config_meta = cfg.to_dict()
    if supervised_init_weights is not None:
        agent.init_from_supervised_checkpoint(
            supervised_init_weights,
            supervised_init_metadata,
        )

    history: list[dict[str, float]] = []
    window_rewards: list[float] = []
    window_losses: list[float] = []
    periodic_checkpoints: list[str] = []
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    t0 = time.perf_counter()
    hit_grad_cap = False

    try:
        for ep in range(1, episodes + 1):
            if hit_grad_cap:
                break
            obs, info = env.reset()
            terminated = bool(info.get("terminated", False))
            truncated = bool(info.get("truncated", False))
            ep_reward = 0.0

            while not (terminated or truncated):
                state_vec = encoder.encode_features(obs)
                action, _, _, _ = agent.select_action(obs, explore=True)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                next_vec = encoder.encode_features(next_obs)
                agent.store_transition(
                    state=state_vec,
                    action=action,
                    reward=reward,
                    next_state=next_vec,
                    next_action_mask=next_obs.action_mask,
                    done=done,
                )
                if agent.env_steps % agent.config.train_freq == 0:
                    if max_grad_steps is None or agent.grad_steps < max_grad_steps:
                        loss = agent.train_step()
                        if loss is not None:
                            window_losses.append(loss)
                    if max_grad_steps is not None and agent.grad_steps >= max_grad_steps:
                        hit_grad_cap = True

                ep_reward += reward
                obs = next_obs

            agent.episodes_trained += 1
            window_rewards.append(ep_reward)

            if ep % log_interval == 0 or ep == episodes or hit_grad_cap:
                avg_r = sum(window_rewards) / len(window_rewards)
                avg_l = (sum(window_losses) / len(window_losses)) if window_losses else 0.0
                entry: dict[str, float] = {
                    "episode": float(ep),
                    "avg_reward_units": round(avg_r, 6),
                    "avg_loss": round(avg_l, 6),
                    "epsilon": round(agent.current_epsilon(), 6),
                    "env_steps": float(agent.env_steps),
                    "grad_steps": float(agent.grad_steps),
                }
                if eval_interval > 0 and eval_episodes > 0 and (ep % eval_interval == 0 or ep == episodes or hit_grad_cap):
                    mid_eval = evaluate_rl_agent(
                        agent,
                        env_config=cfg,
                        num_episodes=min(eval_episodes, 500),
                        eval_seed=eval_seed,
                    )
                    entry["eval_avg_reward_units"] = round(mid_eval.avg_reward_units, 6)
                    entry["eval_win_rate"] = round(mid_eval.win_rate, 6)
                history.append(entry)
                window_rewards.clear()
                window_losses.clear()

            if (
                ckpt_root is not None
                and checkpoint_interval > 0
                and ep % checkpoint_interval == 0
                and ep < episodes
                and not hit_grad_cap
            ):
                agent.training_time_sec = time.perf_counter() - t0
                saved = agent.save(
                    ckpt_root,
                    checkpoint_name=f"dqn_ep{ep}",
                    env_config=cfg,
                    extra_metadata={"checkpoint_episode": ep},
                )
                periodic_checkpoints.append(saved["online_weights"])
    finally:
        env.close()

    elapsed = time.perf_counter() - t0
    agent.training_time_sec = elapsed

    eval_summary = (
        evaluate_rl_agent(agent, env_config=cfg, num_episodes=eval_episodes, eval_seed=eval_seed)
        if eval_episodes > 0
        else None
    )
    return DQNTrainResult(
        agent=agent,
        env_config=cfg,
        episodes=agent.episodes_trained,
        seed=seed,
        training_time_sec=elapsed,
        env_steps=agent.env_steps,
        grad_steps=agent.grad_steps,
        target_sync_count=agent.target_sync_count,
        history=history,
        eval_summary=eval_summary,
        periodic_checkpoints=tuple(periodic_checkpoints),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Blackjack Lab RL agents (explicitly separated Tabular Q-Learning vs DQN)."
    )
    parser.add_argument("--algo", type=str, required=True, choices=["tabular_q", "dqn"])
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--num-decks", type=int, default=6, choices=[1, 2, 6, 8])
    parser.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    parser.add_argument("--output-dir", type=str, default="ml_artifacts/models/rl")
    parser.add_argument("--double-dqn", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    env_cfg = EnvConfig(num_decks=args.num_decks)
    out = Path(args.output_dir)

    if args.algo == "tabular_q":
        q_cfg = TabularQConfig(eps_decay_episodes=max(1, int(args.episodes * 0.8)))
        result = train_tabular_q(
            env_config=env_cfg,
            q_config=q_cfg,
            episodes=args.episodes,
            seed=args.seed,
            log_interval=args.log_interval,
            eval_episodes=args.eval_episodes,
        )
        ckpt_path = result.agent.save(
            out / "tabular_q.json",
            env_config=env_cfg,
            extra_metadata={"eval_summary": result.eval_summary.to_dict() if result.eval_summary else None},
        )
        if args.json:
            print(json.dumps({"checkpoint": ckpt_path, "summary": result.to_summary_dict()}, indent=2))
        else:
            ev = result.eval_summary
            print(
                f"Tabular Q-Learning trained {result.episodes} ep in {result.training_time_sec:.2f}s "
                f"(states={result.num_states_visited})"
            )
            if ev:
                print(
                    f"  Eval ({ev.num_episodes} ep): avg_r={ev.avg_reward_units:+.4f} "
                    f"± {1.96 * ev.std_error_units:.4f}, win={ev.win_rate * 100:.2f}%, "
                    f"illegal={ev.illegal_action_count}"
                )
            print(f"Saved: {ckpt_path}")
    else:
        dqn_cfg = DQNConfig(
            seed=args.seed,
            eps_decay_steps=max(500, int(args.episodes * 1.1)),
            use_double_dqn=args.double_dqn,
        )
        dqn_res = train_dqn(
            env_config=env_cfg,
            dqn_config=dqn_cfg,
            episodes=args.episodes,
            seed=args.seed,
            log_interval=args.log_interval,
            eval_episodes=args.eval_episodes,
        )
        paths = dqn_res.agent.save(
            out,
            checkpoint_name="dqn",
            env_config=env_cfg,
            extra_metadata={"eval_summary": dqn_res.eval_summary.to_dict() if dqn_res.eval_summary else None},
        )
        if args.json:
            print(json.dumps({"checkpoint": paths, "summary": dqn_res.to_summary_dict()}, indent=2))
        else:
            ev = dqn_res.eval_summary
            print(
                f"DQN trained {dqn_res.episodes} ep ({dqn_res.grad_steps} grad steps) "
                f"in {dqn_res.training_time_sec:.2f}s"
            )
            if ev:
                print(
                    f"  Eval ({ev.num_episodes} ep): avg_r={ev.avg_reward_units:+.4f} "
                    f"± {1.96 * ev.std_error_units:.4f}, win={ev.win_rate * 100:.2f}%, "
                    f"illegal={ev.illegal_action_count}"
                )
            print(f"Saved: {paths['online_weights']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
