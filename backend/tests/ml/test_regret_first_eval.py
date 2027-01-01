"""Unit & regression tests for the Regret-First Evaluation Upgrade."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.engine.cards import Card
from app.engine.dealer import CardView
from app.engine.enums import GamePhase, PlayerAction, Rank, Suit
from app.ml.dataset import (
    estimate_dataset_generation_cost,
    generate_oracle_dataset,
    save_dataset_bundle,
)
from app.ml.error_analysis import (
    StateDecisionRecord,
    analyze_model_errors,
    compute_ev_gap,
)
from app.ml.evaluation import (
    EvaluationCompetitor,
    _compute_dataset_metrics_via_fn,
)
from app.ml.oracle_agent import Blackjack11Oracle
from app.ml.regret_eval import (
    build_basic_strategy_regret_competitor,
    build_ev_maximizer_regret_competitor,
    build_random_regret_competitor,
    generate_independent_unseen_set,
    run_regret_first_evaluation,
)
from app.ml.regret_stats import (
    bootstrap_mean_ci_95,
    compute_paired_difference,
    compute_single_state_regret,
    student_t_critical_95,
    student_t_two_sided_pvalue,
    summarize_regrets,
)
from app.ml.types import EnvConfig, EnvObservation


def test_compute_single_state_regret_and_verification() -> None:
    evs = [-0.20, 0.15, -0.50, 0.0]
    mask = [True, True, True, False]

    # Exact optimal choice -> 0 regret
    reg, best_idx, best_ev, matched = compute_single_state_regret(evs, mask, 1, stored_best_index=1)
    assert reg == pytest.approx(0.0)
    assert best_idx == 1
    assert best_ev == pytest.approx(0.15)
    assert matched is True

    # Stale stored_best_index flagged while computing true regret against max legal EV
    reg2, best_idx2, _, matched2 = compute_single_state_regret(evs, mask, 0, stored_best_index=0)
    assert reg2 == pytest.approx(0.35)
    assert best_idx2 == 1
    assert matched2 is False

    # Illegal action rejected
    with pytest.raises(ValueError, match="illegal"):
        compute_single_state_regret(evs, mask, 3)

    # Legal action EV exceeding best is caught automatically since best_idx is recomputed
    evs_tie = [0.10, 0.10, -0.50, 0.0]
    reg_tie, _, _, matched_tie = compute_single_state_regret(evs_tie, mask, 0, stored_best_index=1)
    assert reg_tie == pytest.approx(0.0)
    assert matched_tie is True


def test_student_t_accuracy_and_paired_difference_vs_marginal_overlap() -> None:
    # Known textbook values
    assert student_t_critical_95(10) == pytest.approx(2.2281, abs=0.002)
    assert student_t_critical_95(100) == pytest.approx(1.9840, abs=0.002)
    assert student_t_two_sided_pvalue(2.228139, 10) == pytest.approx(0.05, abs=0.002)

    # Paired signal hidden by huge shared shoe variance:
    # Marginal CIs overlap wildly, yet paired difference (A - B) is unmistakably positive!
    rng = np.random.default_rng(42)
    shared = rng.normal(0.0, 2.0, size=500)
    b = shared
    a = shared + 0.08 + rng.normal(0.0, 0.02, size=500)

    paired = compute_paired_difference(
        a, b, model_a="A", model_b="B", metric="reward_per_episode", bootstrap_resamples=1000
    )
    assert paired.evidence_status == "statistically_distinguishable"
    assert paired.mean_diff == pytest.approx(0.08, abs=0.01)
    assert paired.p_value_two_sided < 1e-6

    # Pure noise -> honest insufficient evidence
    noise_a = rng.normal(0.0, 1.0, size=200)
    noise_b = rng.normal(0.0, 1.0, size=200)
    paired_noise = compute_paired_difference(
        noise_a, noise_b, model_a="N1", model_b="N2", metric="regret_per_decision", bootstrap_resamples=1000
    )
    assert paired_noise.mean_diff == pytest.approx(0.0, abs=0.25)
    assert paired_noise.p_value_two_sided > 0.05
    assert paired_noise.evidence_status == "insufficient_evidence"
    assert "目前無法下結論" in paired_noise.interpretation


def test_split_aces_ten_peek_conditioning_regression() -> None:
    """Regression test: split A+10 under Dealer Peek must condition out dealer BJ."""
    oracle = Blackjack11Oracle(calculation_mode="auto", num_simulations=500, seed=123, use_cache=False)

    def _make_split_21_obs(*, peek: bool) -> EnvObservation:
        c_a = CardView(rank=Rank.ACE, suit=Suit.SPADES, hidden=False)
        c_t = CardView(rank=Rank.TEN, suit=Suit.HEARTS, hidden=False)
        up = CardView(rank=Rank.TEN, suit=Suit.CLUBS, hidden=False)
        return EnvObservation(
            phase=GamePhase.PLAYER_TURN,
            player_id="agent",
            active_hand_index=0,
            hand_cards=(c_a, c_t),
            hand_total=21,
            hand_is_soft=True,
            hand_is_bust=False,
            hand_is_natural_blackjack=False,
            hand_is_split_hand=True,
            hand_is_split_aces=True,
            hand_is_doubled=False,
            hand_is_stood=False,
            hand_card_count=2,
            is_pair=False,
            pair_value=None,
            pair_rank_label=None,
            dealer_upcard=up,
            dealer_upcard_value=10,
            dealer_hole_card_revealed=False,
            dealer_cards=(up,),
            legal_actions=(PlayerAction.STAND,),
            action_mask=(False, True, False, False),
            visible_cards=(c_a, c_t, up),
            visible_remaining_counts=(24, 24, 24, 24, 24, 24, 24, 24, 94, 23),
            visible_remaining_ratios=(24 / 309,) * 8 + (94 / 309, 23 / 309),
            unseen_card_count=309,
            deck_remaining=309,
            total_deck_cards=312,
            deck_remaining_ratio=309 / 312,
            running_count=-2,
            true_count=-0.34,
            num_decks=6,
            stand_on_soft_17=True,
            allow_double_after_split=True,
            split_by_value=True,
            dealer_peek_for_blackjack=peek,
            blackjack_payout_ratio=1.5,
            initial_bet=1.0,
            round_number=1,
            step_count=1,
            settlements=(),
            is_terminal=False,
        )

    dec_peek = oracle.decide_from_env_obs(_make_split_21_obs(peek=True))
    dec_nopeek = oracle.decide_from_env_obs(_make_split_21_obs(peek=False))

    # Under Peek, dealer BJ is ruled out so Stand 21 against 10 has strictly HIGHER EV than No-Peek
    assert dec_peek.action_evs["stand"] > dec_nopeek.action_evs["stand"]
    # And EV must reflect 1:1 non-natural settlement (strictly <= 1.0, never 3:2)
    assert 0.0 < dec_peek.action_evs["stand"] < 1.0
    assert any("conditioned on Dealer Peek" in n for n in dec_peek.notes)


def test_error_analysis_concentration_and_exact_vs_hybrid() -> None:
    def _rec(sid: int, method: str, regret: float, agree: bool, gap: float) -> StateDecisionRecord:
        return StateDecisionRecord(
            sample_id=sid,
            group_key=f"g{sid}",
            calculation_method=method,
            player_total=16 if regret >= 0.1 else 12,
            is_soft=False,
            is_pair=False,
            is_split_hand=False,
            dealer_upcard="10",
            legal_action_key="H/S",
            oracle_action="hit",
            chosen_action="hit" if agree else "stand",
            oracle_best_ev=-0.50,
            chosen_ev=-0.50 - regret,
            runner_up_ev=-0.50 - gap,
            ev_gap=gap,
            regret=regret,
            strict_agree=agree,
            tie_agree=regret <= 1e-6,
            noise_agree=regret <= 0.05,
            oracle_best_se=0.0 if method == "exact_combinatorial" else 0.03,
            chosen_se=0.0,
            stored_best_matched=True,
            illegal_action=False,
        )

    records = [
        _rec(0, "exact_combinatorial", 0.0, True, 0.2),
        _rec(1, "exact_combinatorial", 0.01, False, 0.01),
        _rec(2, "hybrid_exact_and_monte_carlo", 0.25, False, 0.25),
        _rec(3, "hybrid_exact_and_monte_carlo", 0.0, True, 0.05),
    ]
    summary = summarize_regrets(
        [r.regret for r in records],
        strict_agreements=[r.strict_agree for r in records],
        bootstrap_resamples=1000,
    )
    assert summary.high_regret_count == 1
    assert summary.low_regret_disagreement_count == 1
    assert summary.p95_regret > summary.median_regret

    er = analyze_model_errors(records, model_name="TestModel", overall_summary=summary)
    assert er["error_concentration"]["concentration_type"] == "dominated_by_few_high_impact_blunders"  # type: ignore[index]
    assert er["by_oracle_method"]["exact_combinatorial"]["n_states"] == 2  # type: ignore[index]
    assert er["by_oracle_method"]["hybrid_or_mc"]["n_states"] == 2  # type: ignore[index]

    lo, hi = bootstrap_mean_ci_95(np.array([0.0, 0.1, 0.2, 0.3]), num_resamples=1000, seed=7)
    assert lo <= 0.15 <= hi
    assert compute_ev_gap([0.1, 0.4, -0.2, 0.0], [True, True, True, False]) == pytest.approx((0.1, 0.3))


def test_zero_legal_action_denominator_regression() -> None:
    """Regression test: rows with zero legal actions must not deflate mean regret / agreement."""
    ds = generate_oracle_dataset(
        num_samples=10,
        env_config=EnvConfig(num_decks=6, skip_immediate_terminal=True),
        seed=2026,
        num_simulations=500,
    )
    comp = EvaluationCompetitor(
        name="AlwaysFirst",
        model_family="rule_based",
        model_version="v1",
        decide_fn=lambda obs: (obs.legal_actions[0], None),
    )

    dummy_obs_empty = EnvObservation(
        phase=GamePhase.SETTLED,
        player_id="agent",
        active_hand_index=None,
        hand_cards=(),
        hand_total=0,
        hand_is_soft=False,
        hand_is_bust=False,
        hand_is_natural_blackjack=False,
        hand_is_split_hand=False,
        hand_is_split_aces=False,
        hand_is_doubled=False,
        hand_is_stood=False,
        hand_card_count=0,
        is_pair=False,
        pair_value=None,
        pair_rank_label=None,
        dealer_upcard=None,
        dealer_upcard_value=None,
        dealer_hole_card_revealed=True,
        dealer_cards=(),
        legal_actions=(),
        action_mask=(False, False, False, False),
        visible_cards=(),
        visible_remaining_counts=(24,) * 8 + (96, 24),
        visible_remaining_ratios=(24 / 312,) * 8 + (96 / 312, 24 / 312),
        unseen_card_count=312,
        deck_remaining=312,
        total_deck_cards=312,
        deck_remaining_ratio=1.0,
        running_count=0,
        true_count=0.0,
        num_decks=6,
        stand_on_soft_17=True,
        allow_double_after_split=True,
        split_by_value=True,
        dealer_peek_for_blackjack=True,
        blackjack_payout_ratio=1.5,
        initial_bet=1.0,
        round_number=1,
        step_count=0,
        settlements=(),
        is_terminal=True,
    )
    out = _compute_dataset_metrics_via_fn(
        comp,
        ds.arrays,
        env_config=EnvConfig(num_decks=6),
        obs_lookup=[dummy_obs_empty] * len(ds.arrays),
    )
    assert out["dataset_samples"] == 0
    assert out["mean_ev_regret"] is None


def test_end_to_end_unseen_set_streaming_eval_and_charts(tmp_path: Path) -> None:
    cost = estimate_dataset_generation_cost(num_samples=4000, num_simulations=2000)
    assert cost["estimated_total_sec"] > 0
    assert cost["estimated_mean_mc_se_units"] < 0.05

    ref_dir = tmp_path / "ref_ds"
    ref_bundle = generate_oracle_dataset(
        num_samples=40,
        env_config=EnvConfig(num_decks=6, skip_immediate_terminal=True),
        seed=2026,
        num_simulations=500,
    )
    assert ref_bundle.metadata["dataset_schema_version"] == "dataset_v1.1"
    assert len(ref_bundle.samples[0].hand_ranks) >= 2
    assert len(ref_bundle.samples[0].visible_remaining_counts) == 10
    save_dataset_bundle(ref_bundle, ref_dir)

    unseen_dir = tmp_path / "unseen_ds"
    un_res = generate_independent_unseen_set(
        num_samples=25,
        reference_dataset_dir=ref_dir,
        seed=7777,
        num_simulations=500,
        output_dir=unseen_dir,
        progress_interval=0,
    )
    assert un_res["metadata"]["group_overlap_with_reference"] == 0  # type: ignore[index]

    out_dir = tmp_path / "eval_out"
    comps = [
        build_random_regret_competitor(seed=9001),
        build_basic_strategy_regret_competitor(),
        build_ev_maximizer_regret_competitor(),
    ]
    rep = run_regret_first_evaluation(
        comps,
        dataset_dir=unseen_dir,
        dataset_split="unseen",
        eval_episodes=30,
        eval_seed=9001,
        bootstrap_resamples=500,
        output_dir=out_dir,
        generate_charts=True,
    )

    assert (out_dir / "regret_report.json").exists()
    assert (out_dir / "regret_report.md").exists()
    loaded = json.loads((out_dir / "regret_report.json").read_text(encoding="utf-8"))
    assert loaded["dataset_split_summary"]["n_states"] == 25
    assert len(loaded["paired_regret_comparisons"]) >= 2
    assert len(loaded["paired_reward_comparisons"]) >= 2

    # All 3 competitors evaluated with exact v1.1 replay cards
    for m in loaded["models"]:
        assert m["dataset_eval_modes"] == ["exact"]
        assert m["regret_summary"] is not None

    # Verify SVG charts generated cleanly
    for key in (
        "regret_comparison",
        "exact_vs_hybrid_regret",
        "error_impact_breakdown",
        "paired_regret_diff",
        "paired_reward_diff",
    ):
        p = Path(rep["charts"][key])  # type: ignore[index]
        assert p.exists()
        assert "<svg" in p.read_text(encoding="utf-8")
