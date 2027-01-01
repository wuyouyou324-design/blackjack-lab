"""Tests for Next Move Advisor multi-model AI inference & Oracle comparison API."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _assert_no_os_path_leak(payload: object) -> None:
    text = json.dumps(payload, ensure_ascii=False)
    for forbidden in ("/app/applet", "/home/", "/Users/", "/tmp/", "C:\\"):
        assert forbidden not in text, f"Forbidden OS path fragment '{forbidden}' leaked"


def _base_payload(player_cards: list[str], dealer_upcard: str, **overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "player_cards": player_cards,
        "dealer_upcard": dealer_upcard,
        "is_split_hand": False,
        "num_decks": 6,
        "known_removed_cards": [],
        "rules": {
            "stand_on_soft_17": True,
            "blackjack_payout_ratio": 1.5,
            "allow_double_after_split": True,
            "allow_resplit": False,
            "split_by_value": True,
            "dealer_peek_for_blackjack": True,
        },
        "calculation_mode": "auto",
        "num_simulations": 2000,
        "seed": 2026,
    }
    body.update(overrides)
    return body


EXPECTED_MODEL_IDS = {
    "resnet_v2_ensemble",
    "dueling_dqn_v2",
    "tabular_q_v3_dense",
    "sup_nn_best",
    "dqn_best",
    "tabular_q_best",
    "basic_strategy",
}


def test_list_next_move_models_all_real_checkpoints_available() -> None:
    resp = client.get("/api/next-move/models")
    assert resp.status_code == 200
    data = resp.json()
    ids = {m["model_id"] for m in data["models"]}
    assert ids == EXPECTED_MODEL_IDS
    assert all(m["available"] is True for m in data["models"])
    assert data["benchmark_suite"]["available"] is True
    assert data["benchmark_suite"]["n_states"] == 150
    assert data["v2_benchmark_suite"]["available"] is True
    assert data["v2_benchmark_suite"]["n_states"] == 920
    _assert_no_os_path_leak(data)


def test_compare_sync_predictions_and_caching_across_hand_types() -> None:
    scenarios = [
        (["10", "6"], "10", "hard_12_16"),
        (["10", "8"], "6", "hard_17_21"),
        (["6", "5"], "6", "hard_4_11"),
        (["A", "7"], "2", "soft"),
        (["8", "8"], "10", "pair"),
    ]
    for idx, (cards, upcard, expected_cat) in enumerate(scenarios):
        resp = client.post("/api/next-move/compare", json=_base_payload(cards, upcard))
        assert resp.status_code == 200, resp.text
        data = resp.json()

        # Public state isolation: dealer hole card must always be hidden
        pub = data["shared_public_state"]
        assert pub["dealer_hole_card_hidden"] is True
        assert pub["hand_category"] == expected_cat
        legal = set(pub["legal_actions"])
        assert len(legal) >= 2

        # Oracle reference present & valid
        oracle = data["oracle"]
        assert oracle["recommended_action"] in legal
        assert oracle["latency_ms"] >= 0
        assert "raw_analysis" in oracle
        assert oracle["raw_analysis"]["action_evaluations"]

        # Every model shares identical legal action set & respects output semantics
        models = {m["model_id"]: m for m in data["models"]}
        assert set(models.keys()) == EXPECTED_MODEL_IDS
        for mid, m in models.items():
            assert m["status"] == "ok", f"{mid} failed: {m.get('error')}"
            assert set(m["legal_actions"]) == legal
            assert m["predicted_action"] in legal
            assert isinstance(m["agrees_with_oracle"], bool)
            assert m["agrees_with_oracle"] == (m["predicted_action"] == oracle["recommended_action"])
            assert m["latency_ms"] is not None and m["latency_ms"] >= 0
            assert m["benchmark"] is not None
            assert m["benchmark"]["oracle_agreement_rate"] is not None
            if idx >= 1 and mid != "basic_strategy":
                assert m["cached"] is True

        # Output semantics: Basic Strategy must NOT fabricate EV/Q values
        assert models["basic_strategy"]["output_kind"] == "none"
        assert models["basic_strategy"]["action_outputs"] == {}
        # Neural & tabular models return outputs strictly for legal actions
        for mid in (
            "resnet_v2_ensemble",
            "dueling_dqn_v2",
            "tabular_q_v3_dense",
            "sup_nn_best",
            "dqn_best",
            "tabular_q_best",
        ):
            assert set(models[mid]["action_outputs"].keys()).issubset(legal)
            assert len(models[mid]["action_outputs"]) == len(legal)

        assert models["resnet_v2_ensemble"]["output_kind"] == "predicted_ev"
        assert models["dueling_dqn_v2"]["output_kind"] == "q_value"
        assert models["tabular_q_v3_dense"]["output_kind"] == "q_value"
        assert models["sup_nn_best"]["output_kind"] == "predicted_ev"
        assert models["dqn_best"]["output_kind"] == "q_value"
        assert models["tabular_q_best"]["output_kind"] == "q_value"
        assert isinstance(models["tabular_q_best"]["state_meta"]["state_visited"], bool)
        assert isinstance(models["tabular_q_v3_dense"]["state_meta"]["state_visited"], bool)

        _assert_no_os_path_leak(data)


def test_split_subhand_enforces_identical_legality_mask() -> None:
    payload = _base_payload(
        ["8", "8"],
        "10",
        is_split_hand=True,
        rules={
            "stand_on_soft_17": True,
            "blackjack_payout_ratio": 1.5,
            "allow_double_after_split": False,
            "allow_resplit": False,
            "split_by_value": True,
            "dealer_peek_for_blackjack": True,
        },
    )
    resp = client.post("/api/next-move/compare", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    legal = set(data["shared_public_state"]["legal_actions"])
    assert data["shared_public_state"]["hand_category"] == "split_subhand"
    assert "split" not in legal
    assert "double_down" not in legal
    assert data["oracle"]["recommended_action"] in legal
    for m in data["models"]:
        assert m["predicted_action"] in legal
        assert "split" not in m["action_outputs"]
        assert "double_down" not in m["action_outputs"]


def test_bust_hand_and_invalid_inputs_handled_cleanly() -> None:
    # Bust hand: no legal actions, no crash
    bust = client.post("/api/next-move/compare", json=_base_payload(["10", "8", "9"], "6"))
    assert bust.status_code == 200
    b = bust.json()
    assert b["shared_public_state"]["is_bust"] is True
    assert b["shared_public_state"]["legal_actions"] == []
    assert all(m["status"] == "no_legal_action" for m in b["models"])

    # Invalid: only 1 card
    too_few = client.post("/api/next-move/compare", json=_base_payload(["10"], "6"))
    assert too_few.status_code == 422

    # Invalid: card count exceeds 1-deck physical limit (5 Aces)
    exceeded = client.post(
        "/api/next-move/compare",
        json=_base_payload(["A", "A", "A", "A"], "A", num_decks=1),
    )
    assert exceeded.status_code == 400

    # Invalid: unsupported deck count (3 decks)
    bad_decks = client.post(
        "/api/next-move/compare",
        json=_base_payload(["10", "6"], "10", num_decks=3),
    )
    assert bad_decks.status_code == 400


def test_single_model_failure_does_not_break_oracle_or_other_models() -> None:
    from app.api.next_move_ai import _load_agent_cached as real_loader

    with patch("app.api.next_move_ai._load_agent_cached") as mock_loader:

        def side_effect(spec):
            if spec.model_id == "dqn_best":
                raise FileNotFoundError("Simulated missing checkpoint")
            return real_loader(spec)

        mock_loader.side_effect = side_effect
        resp = client.post("/api/next-move/compare", json=_base_payload(["10", "6"], "10"))
        assert resp.status_code == 200
        data = resp.json()
        assert data["oracle"]["recommended_action"] in ("hit", "stand", "double_down", "split")
        models = {m["model_id"]: m for m in data["models"]}
        assert models["dqn_best"]["status"] == "unavailable"
        assert models["sup_nn_best"]["status"] == "ok"
        assert models["tabular_q_best"]["status"] == "ok"
        assert models["basic_strategy"]["status"] == "ok"
        _assert_no_os_path_leak(data)
