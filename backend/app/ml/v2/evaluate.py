"""Phase 4: Independent high-precision evaluation comparing v1 models, v2 models, and existing Oracle v1.1.

Honest scientific design:
- On `exact_combinatorial` states, ground truth is the exact analytical EV (`SE = 0`).
  No legal policy can have strictly negative true regret vs exact optimal EV.
- On `hybrid_or_mc` (`pair` with SPLIT legal), existing Oracle v1.1 uses `num_simulations=2000`
  Monte Carlo rollouts (noisy!). We compare EVERY model — INCLUDING Oracle v1.1 itself —
  against an independently seeded Ultra-High-Precision Reference (`num_simulations=10000`).
- Reports paired bootstrap 95% CI of `(model_regret - oracle_v1_1_regret)`.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from app.engine.cards import Card, Rank, Suit
from app.engine.enums import PlayerAction
from app.engine.hand import Hand
from app.ml.rl.agents import load_dqn_ai
from app.ml.rl.tabular_q import format_v2_compact_split_key, normalize_pair_label
from app.ml.state_encoder import FEATURE_DIM as FEATURE_V1_DIM
from app.ml.supervised.agent import SupervisedNeuralAI
from app.ml.types import ACTION_ORDER, ACTION_TO_INDEX, POINT_BUCKETS, POINT_TO_BUCKET_INDEX
from app.ml.v2.features import FEATURE_V2_DIM, encode_public_spot_v2
from app.ml.v2.models import (
    BlackjackResNetV2,
    DuelingQNetworkV2,
    ResNetV2Config,
    ResNetV2Ensemble,
    mask_scores,
)
from app.research.ai_agents import AIObservation, compute_action_evs
from app.research.strategy import recommend_action

_SUITS = (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)


def _rank_from_str(tok: str) -> Rank:
    return Rank(tok)


def _rank_bucket(rank: Rank) -> int:
    if rank is Rank.ACE:
        return 11
    if rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING):
        return 10
    return int(rank.value)


def _remaining_counts(num_decks: int, visible_cards: list[Card]) -> dict[int, int]:
    counts = {v: (16 * num_decks if v == 10 else 4 * num_decks) for v in POINT_BUCKETS}
    for c in visible_cards:
        b = _rank_bucket(c.rank)
        if counts[b] > 0:
            counts[b] -= 1
    return counts


def _bootstrap_ci(values: list[float], *, seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def _summarize_regrets(
    regrets: list[float],
    agrees: list[float],
    ev_abs_errs: list[float],
    ev_sq_errs: list[float],
    latencies_ms: list[float],
) -> dict[str, Any]:
    if not regrets:
        return {"n": 0}
    arr = np.asarray(regrets, dtype=np.float64)
    lo, hi = _bootstrap_ci(regrets)
    return {
        "n": len(regrets),
        "mean_regret": round(float(arr.mean()), 6),
        "median_regret": round(float(np.median(arr)), 6),
        "p95_regret": round(float(np.quantile(arr, 0.95)), 6),
        "max_regret": round(float(arr.max()), 6),
        "ci_95_low": round(lo, 6),
        "ci_95_high": round(hi, 6),
        "agreement_rate": round(float(np.mean(agrees)), 6),
        "high_regret_rate": round(float((arr > 0.1).mean()), 6),
        "ev_mae": round(float(np.mean(ev_abs_errs)), 6) if ev_abs_errs else None,
        "ev_rmse": round(float(np.sqrt(np.mean(ev_sq_errs))), 6) if ev_sq_errs else None,
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 4) if latencies_ms else None,
    }


def _v1_features_from_v2(x_v2: np.ndarray) -> np.ndarray:
    return x_v2[:FEATURE_V1_DIM]


def _predict_tab_v3(
    payload: dict[str, Any],
    *,
    player_cards: list[Card],
    dealer_upcard: Card,
    remaining_counts: dict[int, int],
    legal_actions: tuple[PlayerAction, ...],
    is_split: bool,
    num_decks: int,
) -> tuple[str, dict[str, float] | None]:
    hand = Hand(player_cards, bet=1.0, is_split_hand=is_split)
    total, is_soft = hand.evaluate()
    is_pair = PlayerAction.SPLIT in legal_actions
    pair_lbl = normalize_pair_label(
        player_cards[0].rank.value if is_pair else None,
        is_pair=is_pair,
        player_total=total,
        is_soft=is_soft,
    )
    unseen = max(1, sum(remaining_counts.values()))
    low_rem = sum(remaining_counts.get(b, 0) for b in (2, 3, 4, 5, 6))
    high_rem = sum(remaining_counts.get(b, 0) for b in (10, 11))
    tc = (high_rem - low_rem) / max(0.25, unseen / 52.0)
    key = format_v2_compact_split_key(
        player_total=total,
        is_soft=is_soft,
        can_double=PlayerAction.DOUBLE_DOWN in legal_actions,
        can_split=is_pair,
        is_split_hand=is_split,
        pair_label=pair_lbl,
        dealer_upcard=dealer_upcard.rank.value,
        true_count=tc,
    )
    qt = payload["q_table"].get(key)
    if qt is None:
        # conservative_blackjack fallback (same as v2)
        if not is_soft and total >= 17:
            return ("stand", None)
        if not is_soft and total <= 11:
            return ("hit", None)
        return ("stand" if (not is_soft and total >= 13 and _rank_bucket(dealer_upcard.rank) <= 6) else "hit", None)
    best = max(legal_actions, key=lambda a: qt[ACTION_TO_INDEX[a]])
    return (best.value, {a.value: float(qt[ACTION_TO_INDEX[a]]) for a in legal_actions})


def evaluate_all_on_unseen_v2(
    unseen_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in unseen_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Only evaluate on states with high-precision ground truth (`exact` or `10k-sim MC`)
    eval_records = [r for r in records if r.get("has_high_prec_ref", False)]

    # Pre-encode v2 features & masks for every eval state
    X_v2_list: list[np.ndarray] = []
    M_list: list[np.ndarray] = []
    parsed: list[tuple[list[Card], Card, list[Card], dict[int, int], tuple[PlayerAction, ...], bool]] = []
    for r in eval_records:
        pc = [Card(_rank_from_str(t), _SUITS[i % 4]) for i, t in enumerate(r["player_cards"])]
        up = Card(_rank_from_str(r["dealer_upcard"]), Suit.CLUBS)
        rem_c = [Card(_rank_from_str(t), _SUITS[(i + 1) % 4]) for i, t in enumerate(r["removed_cards"])]
        legal = tuple(PlayerAction(a) for a in r["legal_actions"])
        is_split = bool(r["is_split_hand"])
        rem_counts = _remaining_counts(int(r["num_decks"]), [*pc, up, *rem_c])
        x, m = encode_public_spot_v2(
            player_cards=pc,
            dealer_upcard=up,
            remaining_counts=rem_counts,
            legal_actions=legal,
            is_split_hand=is_split,
            num_decks=int(r["num_decks"]),
        )
        X_v2_list.append(x)
        M_list.append(m)
        parsed.append((pc, up, rem_c, rem_counts, legal, is_split))

    X_v2 = np.stack(X_v2_list, axis=0)
    M_all = np.stack(M_list, axis=0)
    X_v1 = X_v2[:, :FEATURE_V1_DIM]

    # Load all real models (v1 baselines + v2 upgrades)
    v2_root = Path("ml_artifacts/v2")
    ens_manifest = json.loads((v2_root / "supervised/resnet_v2/ensemble_manifest.json").read_text(encoding="utf-8"))
    best_seed = int(ens_manifest["best_single_seed"])
    ens = ResNetV2Ensemble.from_manifest(v2_root / "supervised/resnet_v2/ensemble_manifest.json")

    single_cfg = ResNetV2Config.from_dict(ens_manifest["model_config"])
    single_resnet = BlackjackResNetV2(single_cfg)
    single_resnet.load_state_dict(
        torch.load(v2_root / f"supervised/resnet_v2/seed_{best_seed}/best.pt", map_location="cpu", weights_only=True)
    )
    single_resnet.eval()

    dqn_v2_meta = json.loads((v2_root / "dqn/dueling_double_dqn_v2/dqn.meta.json").read_text(encoding="utf-8"))
    dqn_v2 = DuelingQNetworkV2(ResNetV2Config.from_dict(dqn_v2_meta["model_config"]))
    dqn_v2.load_state_dict(
        torch.load(v2_root / "dqn/dueling_double_dqn_v2/dqn.online.pt", map_location="cpu", weights_only=True)
    )
    dqn_v2.eval()

    tab_v3 = json.loads((v2_root / "tabular_q/tabular_q_v3_dense_seed_2026.json").read_text(encoding="utf-8"))

    # Existing v1 models for honest before/after comparison
    v1_sup_2026 = SupervisedNeuralAI.from_checkpoint(
        "ml_artifacts/improvements/supervised/regret_weighted/seed_2026/best.pt",
        "ml_artifacts/improvements/supervised/regret_weighted/seed_2026/best.meta.json",
    )
    v1_sup_2028 = SupervisedNeuralAI.from_checkpoint(
        "ml_artifacts/improvements/supervised/regret_weighted/seed_2028/best.pt",
        "ml_artifacts/improvements/supervised/regret_weighted/seed_2028/best.meta.json",
    )
    v1_dqn = load_dqn_ai("ml_artifacts/improvements/dqn/sup_init_double_dqn/seed_2026")

    def _run_model(name: str, predictor_fn) -> dict[str, Any]:
        regrets: list[float] = []
        agrees: list[float] = []
        ev_abs: list[float] = []
        ev_sq: list[float] = []
        lats: list[float] = []
        by_method: dict[str, dict[str, list[float]]] = {
            "exact_combinatorial": defaultdict(list),
            "hybrid_or_mc": defaultdict(list),
        }
        by_cat: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        per_sample_regret: list[float] = []

        for idx, r in enumerate(eval_records):
            t0 = time.perf_counter()
            chosen_action, pred_evs = predictor_fn(idx, r)
            lats.append((time.perf_counter() - t0) * 1000.0)

            gt_evs = r["gt_evs"]
            gt_best_action = r["gt_best_action"]
            gt_best_ev = float(gt_evs[gt_best_action])
            chosen_ev = float(gt_evs[chosen_action])
            reg = max(0.0, gt_best_ev - chosen_ev)
            ag = 1.0 if chosen_action == gt_best_action else 0.0

            regrets.append(reg)
            agrees.append(ag)
            per_sample_regret.append(reg)

            mkey = "exact_combinatorial" if r["calculation_method"] == "exact_combinatorial" else "hybrid_or_mc"
            by_method[mkey]["reg"].append(reg)
            by_method[mkey]["ag"].append(ag)
            by_cat[r["category"]]["reg"].append(reg)
            by_cat[r["category"]]["ag"].append(ag)

            if pred_evs is not None:
                for a_str in r["legal_actions"]:
                    if a_str in pred_evs and a_str in gt_evs:
                        err = float(pred_evs[a_str]) - float(gt_evs[a_str])
                        ev_abs.append(abs(err))
                        ev_sq.append(err * err)
                        by_method[mkey]["abs"].append(abs(err))
                        by_method[mkey]["sq"].append(err * err)

        return {
            "model_name": name,
            "overall": _summarize_regrets(regrets, agrees, ev_abs, ev_sq, lats),
            "by_method": {
                k: _summarize_regrets(v["reg"], v["ag"], v["abs"], v["sq"], [])
                for k, v in by_method.items()
            },
            "by_category": {
                k: _summarize_regrets(v["reg"], v["ag"], [], [], [])
                for k, v in sorted(by_cat.items())
            },
            "_per_sample_regret": per_sample_regret,
        }

    # Predictors
    def pred_oracle_v1_1(i: int, r: dict[str, Any]):
        return r["oracle_v1_1_action"], r["oracle_v1_1_evs"]

    def pred_dp_approx(i: int, r: dict[str, Any]):
        pc, up, rem_c, _, legal, is_split = parsed[i]
        hand = Hand(pc, bet=1.0, is_split_hand=is_split)
        obs = AIObservation(
            ai_name="dp", hand=hand, dealer_upcard=up, legal_actions=legal,
            visible_cards=tuple(pc) + (up,) + tuple(rem_c),
            num_decks=int(r["num_decks"]), stand_on_soft_17=True,
            blackjack_payout_ratio=1.5, allow_double_after_split=True,
            dealer_peek_for_blackjack=True, split_by_value=True,
        )
        evs = compute_action_evs(obs)
        best = max(legal, key=lambda a: evs[a])
        return best.value, {a.value: float(evs[a]) for a in legal}

    def pred_basic_strategy(i: int, r: dict[str, Any]):
        pc, up, _, _, legal, is_split = parsed[i]
        hand = Hand(pc, bet=1.0, is_split_hand=is_split)
        dec = recommend_action(
            hand, up.rank,
            stand_on_soft_17=True, allow_double_after_split=True,
            allow_resplit=False, split_by_value=True,
        )
        act = dec.recommended_action
        chosen = act.value if act in legal else (
            "hit" if PlayerAction.HIT in legal else legal[0].value
        )
        return chosen, None

    # Precompute batch neural predictions for speed
    ens_ev, ens_idx = ens.predict_ev_batch(X_v2, M_all)
    with torch.no_grad():
        s_ev_t, _ = single_resnet(torch.from_numpy(X_v2))
        s_ev = s_ev_t.numpy()
        s_idx = mask_scores(s_ev_t, torch.from_numpy(M_all)).argmax(dim=-1).numpy()

        d2_q_t = dqn_v2(torch.from_numpy(X_v2), torch.from_numpy(M_all))
        d2_q = d2_q_t.numpy()
        d2_idx = mask_scores(d2_q_t, torch.from_numpy(M_all)).argmax(dim=-1).numpy()

        # v1 Supervised NN 2026 & 2028
        v1_26_ev_t, v1_26_pol_t = v1_sup_2026.model(torch.from_numpy(X_v1))
        v1_26_ev = v1_26_ev_t.numpy()
        v1_26_idx = mask_scores(v1_26_pol_t, torch.from_numpy(M_all)).argmax(dim=-1).numpy()

        v1_28_ev_t, v1_28_pol_t = v1_sup_2028.model(torch.from_numpy(X_v1))
        v1_28_ev = v1_28_ev_t.numpy()
        v1_28_idx = mask_scores(v1_28_pol_t, torch.from_numpy(M_all)).argmax(dim=-1).numpy()

        v1_dqn_q_t = v1_dqn.online_net(torch.from_numpy(X_v1))
        v1_dqn_q = v1_dqn_q_t.numpy()
        v1_dqn_idx = mask_scores(v1_dqn_q_t, torch.from_numpy(M_all)).argmax(dim=-1).numpy()

    def _ev_dict(row: np.ndarray, legal_strs: list[str]) -> dict[str, float]:
        return {a: float(row[ACTION_TO_INDEX[PlayerAction(a)]]) for a in legal_strs}

    results = [
        _run_model("Oracle v1.1 (2000 sims)", pred_oracle_v1_1),
        _run_model("EV Maximizer (DP Approx)", pred_dp_approx),
        _run_model("ResNetV2 Ensemble (5-seed)", lambda i, r: (ACTION_ORDER[int(ens_idx[i])].value, _ev_dict(ens_ev[i], r["legal_actions"]))),
        _run_model(f"ResNetV2 Single (seed {best_seed})", lambda i, r: (ACTION_ORDER[int(s_idx[i])].value, _ev_dict(s_ev[i], r["legal_actions"]))),
        _run_model("Dueling Double DQN v2 (Sup-Init)", lambda i, r: (ACTION_ORDER[int(d2_idx[i])].value, _ev_dict(d2_q[i], r["legal_actions"]))),
        _run_model("Basic Strategy AI", pred_basic_strategy),
        _run_model("v1 SupNN Regret-W (seed 2028)", lambda i, r: (ACTION_ORDER[int(v1_28_idx[i])].value, _ev_dict(v1_28_ev[i], r["legal_actions"]))),
        _run_model("v1 SupNN Regret-W (seed 2026)", lambda i, r: (ACTION_ORDER[int(v1_26_idx[i])].value, _ev_dict(v1_26_ev[i], r["legal_actions"]))),
        _run_model("v1 Sup-Init Double DQN", lambda i, r: (ACTION_ORDER[int(v1_dqn_idx[i])].value, _ev_dict(v1_dqn_q[i], r["legal_actions"]))),
        _run_model("Tabular Q v3 Dense (180k ep)", lambda i, r: _predict_tab_v3(
            tab_v3, player_cards=parsed[i][0], dealer_upcard=parsed[i][1],
            remaining_counts=parsed[i][3], legal_actions=parsed[i][4],
            is_split=parsed[i][5], num_decks=int(r["num_decks"]),
        )),
    ]

    # Paired bootstrap comparison vs Oracle v1.1 (overall AND hybrid_or_mc subset!)
    oracle_regs = results[0]["_per_sample_regret"]
    hybrid_indices = [i for i, r in enumerate(eval_records) if r["calculation_method"] != "exact_combinatorial"]
    for item in results:
        m_regs = item.pop("_per_sample_regret")
        diffs_all = [m_regs[i] - oracle_regs[i] for i in range(len(eval_records))]
        diffs_hyb = [m_regs[i] - oracle_regs[i] for i in hybrid_indices]
        lo_a, hi_a = _bootstrap_ci(diffs_all)
        lo_h, hi_h = _bootstrap_ci(diffs_hyb)
        item["vs_oracle_v1_1"] = {
            "overall_mean_diff": round(float(np.mean(diffs_all)), 6),
            "overall_ci95": [round(lo_a, 6), round(hi_a, 6)],
            "hybrid_mean_diff": round(float(np.mean(diffs_hyb)), 6) if diffs_hyb else None,
            "hybrid_ci95": [round(lo_h, 6), round(hi_h, 6)] if diffs_hyb else None,
            "beats_oracle_overall_point": float(np.mean(diffs_all)) < 0.0,
            "beats_oracle_hybrid_point": (float(np.mean(diffs_hyb)) < 0.0) if diffs_hyb else False,
        }

    report = {
        "benchmark": "unseen_v2",
        "n_evaluated": len(eval_records),
        "n_exact": sum(1 for r in eval_records if r["calculation_method"] == "exact_combinatorial"),
        "n_hybrid_mc": len(hybrid_indices),
        "models": results,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print crisp leaderboard
    print("\n================ UNSEEN_V2 HIGH-PRECISION LEADERBOARD ================", flush=True)
    for item in sorted(results, key=lambda x: x["overall"]["mean_regret"]):
        ov = item["overall"]
        ex = item["by_method"]["exact_combinatorial"]
        hy = item["by_method"]["hybrid_or_mc"]
        vo = item["vs_oracle_v1_1"]
        print(
            f"{item['model_name']:34s} | ALL mean={ov['mean_regret']:.5f} ag={ov['agreement_rate']*100:5.2f}% p95={ov['p95_regret']:.4f} mae={str(ov['ev_mae']):>8s} "
            f"| EX={ex['mean_regret']:.5f} | HYB={hy['mean_regret']:.5f} | diff_vs_O={vo['overall_mean_diff']:+.5f} (hyb {vo['hybrid_mean_diff']:+.5f})",
            flush=True,
        )
    return report


if __name__ == "__main__":
    evaluate_all_on_unseen_v2(
        Path("ml_artifacts/v2/datasets/unseen_v2/samples.jsonl"),
        Path("ml_artifacts/v2/evaluations/unseen_v2"),
    )
