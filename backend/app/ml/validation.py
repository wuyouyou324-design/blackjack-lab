"""Automated environment validation and rule-consistency verification CLI.

Runs real end-to-end checks (no mocks) covering observation schemas, feature bounds,
action masking, reward conservation, termination/truncation, information isolation,
rule consistency vs `BlackjackGame`, and deterministic reproducibility.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import time

from app.engine.cards import Card
from app.engine.deck import Deck
from app.engine.enums import HandOutcome, PlayerAction, Rank, Suit
from app.engine.game import BlackjackGame
from app.ml.batch_env import BatchBlackjackEnv
from app.ml.env import BlackjackEnv
from app.ml.observations import assert_no_hidden_card_leak
from app.ml.rewards import verify_episode_reward_conservation
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import FEATURE_DIM, StateEncoder
from app.ml.types import ACTION_ORDER, EnvConfig
from app.research.ai_agents import create_ai_agent


def _c(rank: str, suit: Suit = Suit.SPADES) -> Card:
    return Card(Rank(rank), suit)


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


def _replay_in_engine(
    config: EnvConfig,
    cards: Sequence[Card],
    actions: Sequence[PlayerAction],
) -> tuple[float, list[HandOutcome], int]:
    """Play identical deck & actions directly in `BlackjackGame` and return normalized net."""
    deck = Deck(cards=cards, auto_shuffle=False, allow_duplicates=config.num_decks > 1)
    game = BlackjackGame(player_ids=[config.player_id], deck=deck, config=config.to_game_config())
    game.start_round({config.player_id: config.initial_bet})
    for action in actions:
        game.perform_action(action, player_id=config.player_id)
    settled = game.get_public_state(viewer_id=config.player_id)
    hands = settled.players[0].hands
    total_net = sum(h.settlement.net_profit for h in hands if h.settlement is not None)
    outcomes = [h.settlement.outcome for h in hands if h.settlement is not None]
    return (total_net / config.initial_bet, outcomes, settled.deck_remaining)


def _check_observation_and_features(seed: int) -> ValidationCheck:
    env = BlackjackEnv(EnvConfig(num_decks=6, penetration=0.75), seed=seed)
    encoder = env.encoder
    checked_states = 0
    rng = SeedManager(seed).spawn_rng("validation", 1)
    try:
        for _ in range(40):
            obs, info = env.reset()
            feats = encoder.encode_features(obs)
            encoder.validate_features(feats)
            checked_states += 1
            while not (info["terminated"] or info["truncated"]):
                assert len(feats) == FEATURE_DIM
                mask = env.action_mask()
                legal = env.legal_actions()
                for idx, action in enumerate(ACTION_ORDER):
                    assert mask[idx] == (action in legal), "action_mask mismatch"
                chosen = rng.choice(legal)
                obs, _r, term, trunc, info = env.step(chosen)
                feats = encoder.encode_features(obs)
                encoder.validate_features(feats)
                checked_states += 1
                if term or trunc:
                    break
    finally:
        env.close()
    return ValidationCheck(
        name="observation_schema_features_and_action_mask",
        passed=True,
        detail=f"Validated {checked_states} states across 40 episodes (feature_dim={FEATURE_DIM}).",
    )


def _check_reward_conservation_and_termination(seed: int) -> ValidationCheck:
    env = BlackjackEnv(EnvConfig(num_decks=6, initial_bet=25.0), seed=seed)
    rng = SeedManager(seed).spawn_rng("validation", 2)
    try:
        for _ in range(60):
            obs, info = env.reset()
            rewards: list[float] = []
            if info["terminated"]:
                rb = info["reward_breakdown"]
                rewards.append(float(rb["reward_units"]))  # type: ignore[index]
                assert verify_episode_reward_conservation(
                    rewards, obs.settlements, env.config.initial_bet
                )
                continue
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action = rng.choice(env.legal_actions())
                obs, reward, terminated, truncated, _info = env.step(action)
                rewards.append(reward)
            assert terminated or truncated
            if terminated:
                assert verify_episode_reward_conservation(
                    rewards, obs.settlements, env.config.initial_bet
                ), "Reward sum did not match settlement net profit / initial_bet"
    finally:
        env.close()
    return ValidationCheck(
        name="reward_conservation_and_termination",
        passed=True,
        detail="Confirmed sum(step_rewards) == net_profit / initial_bet across 60 episodes.",
    )


def _check_information_isolation() -> ValidationCheck:
    encoder = StateEncoder()
    # 1. Replace dealer hole card (under Peek with non-BJ cards, and under No-Peek with A vs 10)
    for peek_flag, hole_b in ((True, _c("6", Suit.HEARTS)), (False, _c("A", Suit.HEARTS))):
        cfg = EnvConfig(num_decks=1, dealer_peek_for_blackjack=peek_flag, auto_reshuffle_shoe=False)
        env_a = BlackjackEnv(cfg, seed=10)
        env_b = BlackjackEnv(cfg, seed=10)
        try:
            deck_a = [_c("8", Suit.CLUBS), _c("10", Suit.SPADES), _c("7", Suit.DIAMONDS), _c("2", Suit.HEARTS), _c("5", Suit.CLUBS), _c("9", Suit.SPADES)]
            deck_b = [_c("8", Suit.CLUBS), _c("10", Suit.SPADES), _c("7", Suit.DIAMONDS), hole_b, _c("K", Suit.DIAMONDS), _c("3", Suit.CLUBS)]
            obs_a, _ = env_a.reset(options={"custom_cards": deck_a})
            obs_b, _ = env_b.reset(options={"custom_cards": deck_b})

            assert encoder.state_fingerprint(obs_a) == encoder.state_fingerprint(obs_b)
            assert obs_a.action_mask == obs_b.action_mask
            assert obs_a.dealer_hole_card_revealed is False
            assert_no_hidden_card_leak(obs_a, env_a._game.get_public_state(viewer_id=cfg.player_id))

            # Verify built-in AI agents produce identical decisions
            for ai_type in ("basic_strategy", "ev_maximizer"):
                agent = create_ai_agent(ai_type)
                dec_a = agent.decide(obs_a.to_ai_observation())
                dec_b = agent.decide(obs_b.to_ai_observation())
                assert dec_a.chosen_action is dec_b.chosen_action
                assert dec_a.action_evs == dec_b.action_evs
        finally:
            env_a.close()
            env_b.close()

    return ValidationCheck(
        name="information_isolation",
        passed=True,
        detail="Hole card & future shoe swaps produced identical observations, masks, features, and AI decisions (Peek & No-Peek).",
    )


def _check_rule_consistency_vs_engine() -> ValidationCheck:
    scenarios: list[tuple[str, EnvConfig, list[Card], list[PlayerAction]]] = [
        (
            "hit_stand",
            EnvConfig(num_decks=1, auto_reshuffle_shoe=False),
            [_c("9", Suit.CLUBS), _c("6", Suit.SPADES), _c("3", Suit.DIAMONDS), _c("10", Suit.HEARTS), _c("5", Suit.CLUBS), _c("8", Suit.SPADES)],
            [PlayerAction.HIT, PlayerAction.STAND],
        ),
        (
            "double_down",
            EnvConfig(num_decks=1, auto_reshuffle_shoe=False),
            [_c("6", Suit.CLUBS), _c("5", Suit.SPADES), _c("5", Suit.DIAMONDS), _c("10", Suit.HEARTS), _c("10", Suit.CLUBS), _c("9", Suit.SPADES)],
            [PlayerAction.DOUBLE_DOWN],
        ),
        (
            "split_non_ace_with_das",
            EnvConfig(num_decks=1, auto_reshuffle_shoe=False, allow_double_after_split=True),
            [_c("8", Suit.CLUBS), _c("6", Suit.SPADES), _c("8", Suit.DIAMONDS), _c("10", Suit.HEARTS), _c("3", Suit.CLUBS), _c("2", Suit.SPADES), _c("10", Suit.DIAMONDS), _c("10", Suit.SPADES)],
            [PlayerAction.SPLIT, PlayerAction.DOUBLE_DOWN, PlayerAction.STAND],
        ),
        (
            "split_aces_21_not_natural",
            EnvConfig(num_decks=1, auto_reshuffle_shoe=False),
            [_c("A", Suit.CLUBS), _c("6", Suit.SPADES), _c("A", Suit.DIAMONDS), _c("10", Suit.HEARTS), _c("10", Suit.CLUBS), _c("9", Suit.SPADES), _c("5", Suit.DIAMONDS)],
            [PlayerAction.SPLIT],
        ),
        (
            "s17_vs_h17",
            EnvConfig(num_decks=1, auto_reshuffle_shoe=False, stand_on_soft_17=False),
            [_c("10", Suit.CLUBS), _c("A", Suit.SPADES), _c("8", Suit.DIAMONDS), _c("6", Suit.HEARTS), _c("2", Suit.CLUBS)],
            [PlayerAction.STAND],
        ),
        (
            "natural_blackjack_3_to_2",
            EnvConfig(num_decks=1, auto_reshuffle_shoe=False, blackjack_payout_ratio=1.5),
            [_c("A", Suit.CLUBS), _c("6", Suit.SPADES), _c("K", Suit.DIAMONDS), _c("9", Suit.HEARTS)],
            [],
        ),
    ]

    for label, cfg, cards, actions in scenarios:
        env = BlackjackEnv(cfg, seed=7)
        try:
            obs, info = env.reset(options={"custom_cards": cards})
            total_reward = 0.0
            if info["immediate_terminal"]:
                total_reward = float(info["reward_breakdown"]["reward_units"])  # type: ignore[index]
            else:
                for act in actions:
                    obs, r, term, _trunc, _i = env.step(act)
                    total_reward += r
                assert term, f"Scenario {label} did not terminate as expected"

            eng_reward, eng_outcomes, eng_rem = _replay_in_engine(cfg, cards, actions)
            assert math.isclose(total_reward, eng_reward, abs_tol=1e-9), (
                f"{label}: env={total_reward} vs engine={eng_reward}"
            )
            assert [s.outcome for s in obs.settlements] == eng_outcomes
            assert obs.deck_remaining == eng_rem
        finally:
            env.close()

    # Shoe reshuffle check
    reshuffle_cfg = EnvConfig(num_decks=1, penetration=0.2, auto_reshuffle_shoe=True)
    env_r = BlackjackEnv(reshuffle_cfg, seed=123)
    saw_reshuffle = False
    try:
        for _ in range(10):
            _obs, info = env_r.reset()
            if info.get("reshuffled"):
                saw_reshuffle = True
            while not (info["terminated"] or info["truncated"]):
                _obs, _r, term, trunc, info = env_r.step(PlayerAction.STAND)
                if term or trunc:
                    break
    finally:
        env_r.close()
    assert saw_reshuffle, "Expected automatic shoe reshuffle within 10 rounds at penetration=0.2"

    # Deck exhaustion truncation check
    exhaust_cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False)
    env_e = BlackjackEnv(exhaust_cfg, seed=5)
    try:
        short_deck = [_c("5", Suit.CLUBS), _c("6", Suit.SPADES), _c("5", Suit.DIAMONDS), _c("7", Suit.HEARTS)]
        _obs, _i = env_e.reset(options={"custom_cards": short_deck})
        _obs, r, term, trunc, info = env_e.step(PlayerAction.HIT)
        assert trunc and not term and r == 0.0 and info["truncated_reason"] == "deck_exhausted"
    finally:
        env_e.close()

    return ValidationCheck(
        name="rule_consistency_vs_blackjack_game",
        passed=True,
        detail=f"Matched {len(scenarios)} rule scenarios + shoe reshuffle + deck exhaustion truncation.",
    )


def _check_reproducibility(seed: int) -> ValidationCheck:
    cfg = EnvConfig(num_decks=6, penetration=0.75)

    def run_single() -> tuple[float, int, tuple[int, ...]]:
        batch = BatchBlackjackEnv(num_envs=1, config=cfg, seed=seed)
        agent = create_ai_agent("basic_strategy")
        try:
            stats, _ = batch.run_episodes(
                50, lambda obs: agent.decide(obs.to_ai_observation()).chosen_action
            )
            return (stats.total_reward_units, stats.total_steps, stats.env_seeds)
        finally:
            batch.close()

    r1 = run_single()
    r2 = run_single()
    assert r1 == r2, f"Non-reproducible batch run: {r1} vs {r2}"
    return ValidationCheck(
        name="reproducibility_and_seed_isolation",
        passed=True,
        detail=f"Two independent runs with seed={seed} produced identical reward ({r1[0]:+.4f}) and steps ({r1[1]}).",
    )


def run_validation_suite(seed: int = DEFAULT_MASTER_SEED) -> dict[str, object]:
    """Execute all ML environment validation checks and return structured report."""
    started = time.perf_counter()
    checks: list[ValidationCheck] = []
    check_fns = (
        lambda: _check_observation_and_features(seed),
        lambda: _check_reward_conservation_and_termination(seed),
        _check_information_isolation,
        _check_rule_consistency_vs_engine,
        lambda: _check_reproducibility(seed),
    )

    for fn in check_fns:
        try:
            checks.append(fn())
        except Exception as exc:  # pragma: no cover - surfaced explicitly in report
            checks.append(
                ValidationCheck(
                    name=getattr(fn, "__name__", "validation_check"),
                    passed=False,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    elapsed = time.perf_counter() - started
    passed_count = sum(1 for c in checks if c.passed)
    all_passed = passed_count == len(checks)
    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_checks": len(checks),
        "seed": seed,
        "elapsed_seconds": round(elapsed, 6),
        "checks": [c.to_dict() for c in checks],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Blackjack Lab Phase 2 ML simulation environment."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED, help="Seed for validation.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output only.")
    args = parser.parse_args(argv)

    report = run_validation_suite(seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("=== Blackjack Lab ML Environment Validation ===")
        print(f"Seed    : {report['seed']}")
        print(f"Summary : {report['passed_count']}/{report['total_checks']} passed in {report['elapsed_seconds']:.4f}s")
        for check in report["checks"]:  # type: ignore[union-attr]
            status = "PASS" if check["passed"] else "FAIL"
            print(f"[{status}] {check['name']}: {check['detail']}")
        print("\n--- JSON ---")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
