"""CPU-based batched Blackjack simulation environment and research CLI.

Runs multiple independent `BlackjackEnv` instances with isolated child seeds derived
from `SeedManager`. No mutable RNG state is ever shared across environments.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import time

from app.engine.enums import HandOutcome, PlayerAction
from app.ml.env import BlackjackEnv
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import StateEncoder
from app.ml.types import (
    ENV_SCHEMA_VERSION,
    EnvConfig,
    EnvObservation,
    EpisodeSummary,
)
from app.research.ai_agents import create_ai_agent

PolicyFn = Callable[[EnvObservation], PlayerAction | int | str]


@dataclass(frozen=True, slots=True)
class BatchSimulationStats:
    """Aggregated statistics over a batch of research episodes (abstract bet units)."""

    policy_name: str
    num_envs: int
    episodes_completed: int
    terminated_episodes: int
    truncated_episodes: int
    immediate_terminal_episodes: int
    total_steps: int
    total_hands: int
    wins: int
    losses: int
    pushes: int
    busts: int
    blackjacks: int
    win_rate: float
    loss_rate: float
    push_rate: float
    bust_rate: float
    blackjack_rate: float
    total_reward_units: float
    total_wagered: float
    avg_reward_units: float
    avg_ev_percent: float
    std_dev_units: float
    std_error_units: float
    ci_95_low_percent: float
    ci_95_high_percent: float
    elapsed_seconds: float
    episodes_per_second: float
    master_seed: int
    env_seeds: tuple[int, ...]
    config: dict[str, object]
    note: str = "Research simulation in abstract bet units only (not real-money wagering)."

    def to_dict(self) -> dict[str, object]:
        return {
            "env_schema_version": ENV_SCHEMA_VERSION,
            "policy_name": self.policy_name,
            "num_envs": self.num_envs,
            "episodes_completed": self.episodes_completed,
            "terminated_episodes": self.terminated_episodes,
            "truncated_episodes": self.truncated_episodes,
            "immediate_terminal_episodes": self.immediate_terminal_episodes,
            "total_steps": self.total_steps,
            "total_hands": self.total_hands,
            "wins": self.wins,
            "losses": self.losses,
            "pushes": self.pushes,
            "busts": self.busts,
            "blackjacks": self.blackjacks,
            "win_rate": round(self.win_rate, 6),
            "loss_rate": round(self.loss_rate, 6),
            "push_rate": round(self.push_rate, 6),
            "bust_rate": round(self.bust_rate, 6),
            "blackjack_rate": round(self.blackjack_rate, 6),
            "total_reward_units": round(self.total_reward_units, 6),
            "total_wagered": round(self.total_wagered, 4),
            "avg_reward_units": round(self.avg_reward_units, 6),
            "avg_ev_percent": round(self.avg_ev_percent, 4),
            "std_dev_units": round(self.std_dev_units, 6),
            "std_error_units": round(self.std_error_units, 6),
            "ci_95_low_percent": round(self.ci_95_low_percent, 4),
            "ci_95_high_percent": round(self.ci_95_high_percent, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "episodes_per_second": round(self.episodes_per_second, 2),
            "master_seed": self.master_seed,
            "env_seeds": list(self.env_seeds),
            "config": self.config,
            "note": self.note,
        }


class BatchBlackjackEnv:
    """Vector-style container managing multiple independent `BlackjackEnv` instances."""

    def __init__(
        self,
        num_envs: int = 1,
        config: EnvConfig | None = None,
        *,
        seed: int | None = DEFAULT_MASTER_SEED,
        encoder: StateEncoder | None = None,
    ) -> None:
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}.")

        self._num_envs = num_envs
        self._config = config if config is not None else EnvConfig()
        self._encoder = encoder if encoder is not None else StateEncoder()
        self._seed_manager = SeedManager(seed)
        if num_envs == 1:
            # Exact parity with BlackjackEnv(seed=seed) when num_envs == 1.
            self._env_seeds: tuple[int, ...] = (self._seed_manager.master_seed,)
        else:
            self._env_seeds = self._seed_manager.spawn_child_seeds(num_envs, namespace="batch")

        self._envs: list[BlackjackEnv] = [
            BlackjackEnv(config=self._config, seed=env_seed, encoder=self._encoder)
            for env_seed in self._env_seeds
        ]
        self._done_flags: list[bool] = [True] * num_envs
        self._closed: bool = False

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def config(self) -> EnvConfig:
        return self._config

    @property
    def master_seed(self) -> int:
        return self._seed_manager.master_seed

    @property
    def env_seeds(self) -> tuple[int, ...]:
        return self._env_seeds

    @property
    def envs(self) -> tuple[BlackjackEnv, ...]:
        return tuple(self._envs)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("BatchBlackjackEnv is closed.")

    def reset(
        self,
        seed: int | None = None,
        options: Mapping[str, object] | Sequence[Mapping[str, object] | None] | None = None,
    ) -> tuple[list[EnvObservation], list[dict[str, object]]]:
        """Reset all sub-environments and return parallel lists `(observations, infos)`."""
        self._ensure_open()
        if seed is not None:
            self._seed_manager = SeedManager(seed)
            if self._num_envs == 1:
                self._env_seeds = (self._seed_manager.master_seed,)
            else:
                self._env_seeds = self._seed_manager.spawn_child_seeds(
                    self._num_envs, namespace="batch"
                )

        obs_list: list[EnvObservation] = []
        info_list: list[dict[str, object]] = []
        for idx, env in enumerate(self._envs):
            env_opt: Mapping[str, object] | None
            if isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
                if len(options) != self._num_envs:
                    raise ValueError(
                        f"Expected {self._num_envs} option mappings, got {len(options)}."
                    )
                env_opt = options[idx]
            else:
                env_opt = options  # type: ignore[assignment]

            res = env.reset(
                seed=self._env_seeds[idx] if seed is not None else None,
                options=env_opt,
            )
            self._done_flags[idx] = bool(res.info.get("terminated", False) or res.info.get("truncated", False))
            obs_list.append(res.observation)
            info_list.append(res.info)
        return (obs_list, info_list)

    def reset_at(
        self,
        indices: Sequence[int],
        options: Mapping[str, object] | None = None,
    ) -> dict[int, tuple[EnvObservation, dict[str, object]]]:
        """Reset selected sub-environment indices (e.g. finished slots)."""
        self._ensure_open()
        out: dict[int, tuple[EnvObservation, dict[str, object]]] = {}
        for idx in indices:
            res = self._envs[idx].reset(options=options)
            self._done_flags[idx] = bool(res.info.get("terminated", False) or res.info.get("truncated", False))
            out[idx] = (res.observation, res.info)
        return out

    def step(
        self,
        actions: Sequence[PlayerAction | int | str],
    ) -> tuple[list[EnvObservation], list[float], list[bool], list[bool], list[dict[str, object]]]:
        """Step all sub-environments in lockstep.

        Each action corresponds to `self.envs[i]`. Raises `ValueError` if length mismatches
        `num_envs`.
        """
        self._ensure_open()
        if len(actions) != self._num_envs:
            raise ValueError(f"Expected {self._num_envs} actions, got {len(actions)}.")

        obs_list: list[EnvObservation] = []
        rewards: list[float] = []
        terminateds: list[bool] = []
        truncateds: list[bool] = []
        infos: list[dict[str, object]] = []

        for idx, (env, action) in enumerate(zip(self._envs, actions)):
            res = env.step(action)
            self._done_flags[idx] = res.terminated or res.truncated
            obs_list.append(res.observation)
            rewards.append(res.reward)
            terminateds.append(res.terminated)
            truncateds.append(res.truncated)
            infos.append(res.info)

        return (obs_list, rewards, terminateds, truncateds, infos)

    def legal_actions(self) -> list[tuple[PlayerAction, ...]]:
        """Return legal actions for each sub-environment."""
        self._ensure_open()
        return [env.legal_actions() for env in self._envs]

    def action_masks(self) -> list[tuple[bool, bool, bool, bool]]:
        """Return 4-element boolean action masks for each sub-environment."""
        self._ensure_open()
        return [env.action_mask() for env in self._envs]

    def run_episodes(
        self,
        num_episodes: int,
        policy_fn: PolicyFn,
        *,
        policy_name: str = "custom_policy",
        max_steps_per_episode: int | None = None,
        seed: int | None = None,
    ) -> tuple[BatchSimulationStats, list[EpisodeSummary]]:
        """Execute exactly `num_episodes` episodes across the batch pool on CPU."""
        self._ensure_open()
        if isinstance(num_episodes, bool) or not isinstance(num_episodes, int) or num_episodes < 1:
            raise ValueError(f"num_episodes must be an integer >= 1, got {num_episodes!r}.")
        if max_steps_per_episode is not None:
            if isinstance(max_steps_per_episode, bool) or max_steps_per_episode < 1:
                raise ValueError("max_steps_per_episode must be >= 1.")

        if seed is not None:
            self._seed_manager = SeedManager(seed)
            if self._num_envs == 1:
                self._env_seeds = (self._seed_manager.master_seed,)
            else:
                self._env_seeds = self._seed_manager.spawn_child_seeds(
                    self._num_envs, namespace="batch"
                )
            for env in self._envs:
                env.close()
            self._envs = [
                BlackjackEnv(config=self._config, seed=env_seed, encoder=self._encoder)
                for env_seed in self._env_seeds
            ]

        step_limit = (
            max_steps_per_episode
            if max_steps_per_episode is not None
            else self._config.max_steps_per_episode
        )

        start_time = time.perf_counter()
        summaries: list[EpisodeSummary] = []

        # Per-slot tracking
        slot_active: list[bool] = [False] * self._num_envs
        slot_obs: list[EnvObservation | None] = [None] * self._num_envs
        slot_ep_idx: list[int] = [-1] * self._num_envs
        slot_steps: list[int] = [0] * self._num_envs
        slot_reward_sum: list[float] = [0.0] * self._num_envs
        next_episode_idx = 0

        def finish_episode(
            slot: int,
            *,
            terminated: bool,
            truncated: bool,
            truncated_reason: str | None,
            info: Mapping[str, object],
            immediate_terminal: bool = False,
        ) -> None:
            rb = info.get("reward_breakdown")
            if isinstance(rb, Mapping):
                net_profit = float(rb.get("cumulative_net_profit", 0.0))  # type: ignore[arg-type]
                total_wagered = float(rb.get("total_wagered", 0.0))  # type: ignore[arg-type]
                raw_outcomes = rb.get("outcomes", ())
                outcomes = tuple(
                    HandOutcome(o) if not isinstance(o, HandOutcome) else o
                    for o in (raw_outcomes if isinstance(raw_outcomes, Sequence) else ())
                )
            else:
                net_profit = 0.0
                total_wagered = 0.0
                outcomes = ()

            summaries.append(
                EpisodeSummary(
                    env_index=slot,
                    episode_index=slot_ep_idx[slot],
                    steps=slot_steps[slot],
                    reward_units=slot_reward_sum[slot],
                    net_profit=net_profit,
                    initial_bet=self._config.initial_bet,
                    total_wagered=total_wagered,
                    outcomes=outcomes,
                    terminated=terminated,
                    truncated=truncated,
                    truncated_reason=truncated_reason,
                    immediate_terminal=immediate_terminal,
                )
            )
            slot_active[slot] = False
            slot_obs[slot] = None
            slot_steps[slot] = 0
            slot_reward_sum[slot] = 0.0

        def start_slot(slot: int) -> None:
            nonlocal next_episode_idx
            while next_episode_idx < num_episodes:
                ep_idx = next_episode_idx
                next_episode_idx += 1
                res = self._envs[slot].reset()
                slot_ep_idx[slot] = ep_idx
                slot_steps[slot] = 0
                slot_reward_sum[slot] = 0.0

                is_term = bool(res.info.get("terminated", False))
                is_trunc = bool(res.info.get("truncated", False))
                if is_term or is_trunc:
                    rb = res.info.get("reward_breakdown")
                    if isinstance(rb, Mapping):
                        slot_reward_sum[slot] = float(rb.get("reward_units", 0.0))  # type: ignore[arg-type]
                    finish_episode(
                        slot,
                        terminated=is_term,
                        truncated=is_trunc,
                        truncated_reason=(
                            str(res.info.get("truncated_reason"))
                            if res.info.get("truncated_reason") is not None
                            else None
                        ),
                        info=res.info,
                        immediate_terminal=bool(res.info.get("immediate_terminal", False)),
                    )
                    continue

                slot_active[slot] = True
                slot_obs[slot] = res.observation
                return

        for slot in range(self._num_envs):
            start_slot(slot)

        while any(slot_active):
            for slot in range(self._num_envs):
                if not slot_active[slot]:
                    continue
                obs = slot_obs[slot]
                if obs is None:
                    slot_active[slot] = False
                    continue

                action = policy_fn(obs)
                res = self._envs[slot].step(action)
                slot_steps[slot] += 1
                slot_reward_sum[slot] += res.reward
                slot_obs[slot] = res.observation

                if res.terminated or res.truncated:
                    finish_episode(
                        slot,
                        terminated=res.terminated,
                        truncated=res.truncated,
                        truncated_reason=(
                            str(res.info.get("truncated_reason"))
                            if res.info.get("truncated_reason") is not None
                            else None
                        ),
                        info=res.info,
                    )
                    start_slot(slot)
                elif slot_steps[slot] >= step_limit:
                    finish_episode(
                        slot,
                        terminated=False,
                        truncated=True,
                        truncated_reason="max_steps",
                        info=res.info,
                    )
                    start_slot(slot)

        elapsed = max(1e-9, time.perf_counter() - start_time)
        summaries.sort(key=lambda s: s.episode_index)
        stats = self._aggregate_stats(
            summaries=summaries,
            policy_name=policy_name,
            elapsed_seconds=elapsed,
        )
        return (stats, summaries)

    def _aggregate_stats(
        self,
        *,
        summaries: Sequence[EpisodeSummary],
        policy_name: str,
        elapsed_seconds: float,
    ) -> BatchSimulationStats:
        n = len(summaries)
        terminated_count = sum(1 for s in summaries if s.terminated)
        truncated_count = sum(1 for s in summaries if s.truncated)
        immediate_count = sum(1 for s in summaries if s.immediate_terminal)
        total_steps = sum(s.steps for s in summaries)

        wins = losses = pushes = busts = blackjacks = total_hands = 0
        total_reward = 0.0
        total_wagered = 0.0
        mean_r = 0.0
        m2_r = 0.0

        for idx, ep in enumerate(summaries, start=1):
            total_reward += ep.reward_units
            total_wagered += ep.total_wagered
            delta = ep.reward_units - mean_r
            mean_r += delta / idx
            m2_r += delta * (ep.reward_units - mean_r)

            for outcome in ep.outcomes:
                total_hands += 1
                if outcome is HandOutcome.NATURAL_BLACKJACK:
                    blackjacks += 1
                    wins += 1
                elif outcome is HandOutcome.WIN:
                    wins += 1
                elif outcome is HandOutcome.PUSH:
                    pushes += 1
                elif outcome is HandOutcome.BUST:
                    busts += 1
                    losses += 1
                else:
                    losses += 1

        denom_hands = max(1, total_hands)
        variance = m2_r / max(1, n - 1) if n > 1 else 0.0
        std_dev = math.sqrt(variance)
        std_err = math.sqrt(variance / max(1, n))
        ev_pct = mean_r * 100.0
        margin_pct = 1.96 * std_err * 100.0

        return BatchSimulationStats(
            policy_name=policy_name,
            num_envs=self._num_envs,
            episodes_completed=n,
            terminated_episodes=terminated_count,
            truncated_episodes=truncated_count,
            immediate_terminal_episodes=immediate_count,
            total_steps=total_steps,
            total_hands=total_hands,
            wins=wins,
            losses=losses,
            pushes=pushes,
            busts=busts,
            blackjacks=blackjacks,
            win_rate=wins / denom_hands,
            loss_rate=losses / denom_hands,
            push_rate=pushes / denom_hands,
            bust_rate=busts / denom_hands,
            blackjack_rate=blackjacks / denom_hands,
            total_reward_units=total_reward,
            total_wagered=total_wagered,
            avg_reward_units=mean_r,
            avg_ev_percent=ev_pct,
            std_dev_units=std_dev,
            std_error_units=std_err,
            ci_95_low_percent=ev_pct - margin_pct,
            ci_95_high_percent=ev_pct + margin_pct,
            elapsed_seconds=elapsed_seconds,
            episodes_per_second=n / elapsed_seconds,
            master_seed=self._seed_manager.master_seed,
            env_seeds=self._env_seeds,
            config=self._config.to_dict(),
        )

    def close(self) -> None:
        """Close all managed sub-environments."""
        for env in self._envs:
            if not env.is_closed:
                env.close()
        self._closed = True


def _build_builtin_policy(policy_name: str, seed: int) -> PolicyFn:
    seed_mgr = SeedManager(seed)
    agent_rng = seed_mgr.spawn_rng("agent", 0)
    agent = create_ai_agent(policy_name, rng=agent_rng)

    def policy(obs: EnvObservation) -> PlayerAction:
        ai_obs = obs.to_ai_observation(ai_name=agent.name)
        return agent.decide(ai_obs).chosen_action

    return policy


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run batched Blackjack ML research simulations (abstract bet units only)."
    )
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes to simulate.")
    parser.add_argument("--num-envs", type=int, default=4, help="Number of independent environments.")
    parser.add_argument("--num-decks", type=int, default=6, help="Number of decks in shoe (1..8).")
    parser.add_argument("--penetration", type=float, default=0.75, help="Shoe cut-card penetration.")
    parser.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED, help="Master random seed.")
    parser.add_argument(
        "--policy",
        choices=("basic_strategy", "random", "ev_maximizer"),
        default="basic_strategy",
        help="Built-in baseline policy.",
    )
    parser.add_argument("--h17", action="store_true", help="Use H17 instead of default S17.")
    parser.add_argument("--no-das", action="store_true", help="Disable Double After Split.")
    parser.add_argument("--no-peek", action="store_true", help="Disable dealer Blackjack peek.")
    parser.add_argument("--max-steps", type=int, default=32, help="Max player steps per episode.")
    parser.add_argument(
        "--skip-immediate-terminal",
        action="store_true",
        help="Skip 0-step Natural BJ / Dealer Peek rounds.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output only.")
    args = parser.parse_args(argv)

    config = EnvConfig(
        num_decks=args.num_decks,
        penetration=args.penetration,
        stand_on_soft_17=not args.h17,
        allow_double_after_split=not args.no_das,
        dealer_peek_for_blackjack=not args.no_peek,
        max_steps_per_episode=args.max_steps,
        skip_immediate_terminal=args.skip_immediate_terminal,
    )
    policy_fn = _build_builtin_policy(args.policy, args.seed)
    batch = BatchBlackjackEnv(num_envs=args.num_envs, config=config, seed=args.seed)
    try:
        stats, _ = batch.run_episodes(
            args.episodes,
            policy_fn,
            policy_name=args.policy,
            max_steps_per_episode=args.max_steps,
        )
    finally:
        batch.close()

    if args.json:
        print(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False))
    else:
        print("=== Blackjack Lab Batch Simulation (Research Units) ===")
        print(f"Policy       : {stats.policy_name}")
        print(f"Seed / Envs  : {stats.master_seed} / {stats.num_envs}")
        print(f"Episodes     : {stats.episodes_completed} (term={stats.terminated_episodes}, trunc={stats.truncated_episodes}, imm_term={stats.immediate_terminal_episodes})")
        print(f"Hands        : {stats.total_hands}")
        print(f"Win/Loss/Push: {stats.win_rate*100:.2f}% / {stats.loss_rate*100:.2f}% / {stats.push_rate*100:.2f}%")
        print(f"Bust / BJ    : {stats.bust_rate*100:.2f}% / {stats.blackjack_rate*100:.2f}%")
        print(f"Avg Reward   : {stats.avg_reward_units:+.6f} units ({stats.avg_ev_percent:+.3f}%)")
        print(f"95% CI       : [{stats.ci_95_low_percent:+.3f}%, {stats.ci_95_high_percent:+.3f}%] (SE={stats.std_error_units*100:.3f}%)")
        print(f"Elapsed      : {stats.elapsed_seconds:.4f}s ({stats.episodes_per_second:.1f} ep/s)")
        print(f"Note         : {stats.note}")
        print("\n--- JSON ---")
        print(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
