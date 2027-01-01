"""Tests for Blackjack Lab ML v2 pipeline (features_v2, coverage_v2, ResNetV2, Dueling DQN v2, unseen_v2 report)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from app.engine.cards import Card, Rank, Suit
from app.engine.enums import PlayerAction
from app.ml.v2.features import FEATURE_V2_DIM, encode_public_spot_v2
from app.ml.v2.models import (
    BlackjackResNetV2,
    DuelingQNetworkV2,
    ResNetV2Config,
    ResNetV2Ensemble,
    mask_scores,
)

ARTIFACTS_V2 = Path(__file__).resolve().parents[2] / "ml_artifacts" / "v2"


def test_features_v2_dim_and_action_mask_integrity() -> None:
    counts = {v: (96 if v == 10 else 24) for v in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
    x, m = encode_public_spot_v2(
        player_cards=[Card(Rank.FIVE, Suit.SPADES), Card(Rank.SIX, Suit.HEARTS)],
        dealer_upcard=Card(Rank.FIVE, Suit.CLUBS),
        remaining_counts=counts,
        legal_actions=(PlayerAction.HIT, PlayerAction.STAND, PlayerAction.DOUBLE_DOWN),
        is_split_hand=False,
        num_decks=6,
    )
    assert x.shape == (FEATURE_V2_DIM,) == (75,)
    assert np.isfinite(x).all()
    assert m.tolist() == [1.0, 1.0, 1.0, 0.0]
    # Hard 11 one-hot index: 41 + (11 - 4) = 48
    assert x[48] == 1.0
    # Regime hard one-hot: 41 + 18 + 10 = 69
    assert x[69] == 1.0


def test_coverage_v2_has_zero_missing_training_cells() -> None:
    meta_path = ARTIFACTS_V2 / "datasets" / "coverage_v2" / "metadata.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["cells_missing_from_train"] == 0
    assert meta["unique_cells"] >= 1000
    assert meta["split_counts"]["train"] >= 5000


def test_resnet_v2_ensemble_and_dqn_v2_respect_legal_mask() -> None:
    manifest_path = ARTIFACTS_V2 / "supervised" / "resnet_v2" / "ensemble_manifest.json"
    assert manifest_path.is_file()
    ens = ResNetV2Ensemble.from_manifest(manifest_path)

    dqn_meta = json.loads((ARTIFACTS_V2 / "dqn" / "dueling_double_dqn_v2" / "dqn.meta.json").read_text(encoding="utf-8"))
    dqn = DuelingQNetworkV2(ResNetV2Config.from_dict(dqn_meta["model_config"]))
    dqn.load_state_dict(
        torch.load(ARTIFACTS_V2 / "dqn" / "dueling_double_dqn_v2" / "dqn.online.pt", map_location="cpu", weights_only=True)
    )
    dqn.eval()

    counts = {v: (96 if v == 10 else 24) for v in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
    x, m = encode_public_spot_v2(
        player_cards=[Card(Rank.TEN, Suit.SPADES), Card(Rank.SIX, Suit.HEARTS), Card(Rank.TWO, Suit.DIAMONDS)],
        dealer_upcard=Card(Rank.TEN, Suit.CLUBS),
        remaining_counts=counts,
        legal_actions=(PlayerAction.HIT, PlayerAction.STAND),
        is_split_hand=True,
        num_decks=6,
    )
    xb = x[None, :]
    mb = m[None, :]
    _, ens_idx = ens.predict_ev_batch(xb, mb)
    assert int(ens_idx[0]) in (0, 1)

    with torch.no_grad():
        q = mask_scores(dqn(torch.from_numpy(xb), torch.from_numpy(mb)), torch.from_numpy(mb))
        d_idx = int(torch.argmax(q, dim=-1).item())
    assert d_idx in (0, 1)


def test_unseen_v2_report_integrity_and_improvement() -> None:
    report_path = ARTIFACTS_V2 / "evaluations" / "unseen_v2" / "report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["n_evaluated"] >= 900
    by_name = {m["model_name"]: m for m in report["models"]}

    ens = by_name["ResNetV2 Ensemble (5-seed)"]
    oracle = by_name["Oracle v1.1 (2000 sims)"]
    dqn_v2 = by_name["Dueling Double DQN v2 (Sup-Init)"]
    dqn_v1 = by_name["v1 Sup-Init Double DQN"]
    sup_v1 = by_name["v1 SupNN Regret-W (seed 2026)"]
    dp = by_name["EV Maximizer (DP Approx)"]

    assert ens["overall"]["mean_regret"] < sup_v1["overall"]["mean_regret"] / 10.0
    assert dqn_v2["overall"]["mean_regret"] < dqn_v1["overall"]["mean_regret"] / 10.0
    assert ens["by_category"]["pair"]["mean_regret"] < oracle["by_category"]["pair"]["mean_regret"]
    assert dp["by_category"]["pair"]["mean_regret"] < oracle["by_category"]["pair"]["mean_regret"]
