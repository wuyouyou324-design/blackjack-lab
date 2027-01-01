"""Comprehensive tests for the read-only Model Lab API and service."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest

from app.api.model_lab import ModelLabService, _sanitize_rel_path, _validate_safe_id
from app.main import app

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_ROOT = REPO_ROOT / "ml_artifacts"


def _assert_no_os_path_leak(payload: object) -> None:
    text = json.dumps(payload, ensure_ascii=False)
    for forbidden in ("/app/applet", "/home/", "/Users/", "/tmp/", "C:\\"):
        assert forbidden not in text, f"Forbidden OS path fragment '{forbidden}' leaked in response"


def test_overview_uses_real_registry_counts() -> None:
    resp = client.get("/api/model-lab/overview")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    data = resp.json()

    assert data["read_only"] is True
    assert data["total_registry_entries"] >= 12
    assert data["trained_model_artifacts"] >= 10
    assert data["model_family_count_trained"] == 3
    assert data["model_family_count_total"] == 6
    assert data["trained_model_version_count"] >= 8
    assert data["total_checkpoints_indexed"] >= 20
    assert data["available_checkpoints"] + data["missing_checkpoints"] == data["total_checkpoints_indexed"]
    assert data["dataset_count"] >= 3
    assert data["evaluation_report_count"] >= 4
    assert data["latest_training_run"] is not None
    assert data["latest_evaluation"] is not None
    _assert_no_os_path_leak(data)


def test_models_listing_filtering_and_pagination() -> None:
    # Full listing with reference models
    resp_all = client.get("/api/model-lab/models?page=1&page_size=50&include_reference=true")
    assert resp_all.status_code == 200
    all_data = resp_all.json()
    assert all_data["total"] >= 13

    families = {m["model_family"] for m in all_data["items"]}
    assert {
        "supervised_nn",
        "deep_rl",
        "tabular_rl",
        "math_dp_approx",
        "rule_based",
        "random_baseline",
    }.issubset(families)

    # Filter without references
    resp_trained = client.get("/api/model-lab/models?include_reference=false&page_size=50")
    assert resp_trained.status_code == 200
    assert all(not m["is_reference_model"] for m in resp_trained.json()["items"])

    # Filter by family
    resp_dqn = client.get("/api/model-lab/models?family=deep_rl&page_size=50")
    assert resp_dqn.status_code == 200
    dqn_items = resp_dqn.json()["items"]
    assert len(dqn_items) >= 3
    assert all(m["model_family"] == "deep_rl" for m in dqn_items)

    # Filter by version
    resp_ver = client.get("/api/model-lab/models?version=tabular_q_v2_compact_split")
    assert resp_ver.status_code == 200
    assert resp_ver.json()["total"] == 1
    assert resp_ver.json()["items"][0]["model_version"] == "tabular_q_v2_compact_split"

    # Filter by seed
    resp_seed = client.get("/api/model-lab/models?seed=2026&page_size=50")
    assert resp_seed.status_code == 200
    assert resp_seed.json()["total"] >= 1
    assert all(m["seed"] == 2026 for m in resp_seed.json()["items"])

    # Pagination
    p1 = client.get("/api/model-lab/models?page=1&page_size=5").json()
    p2 = client.get("/api/model-lab/models?page=2&page_size=5").json()
    assert len(p1["items"]) == 5
    assert len(p2["items"]) == 5
    ids_p1 = {m["model_id"] for m in p1["items"]}
    ids_p2 = {m["model_id"] for m in p2["items"]}
    assert ids_p1.isdisjoint(ids_p2)
    _assert_no_os_path_leak(p1)


def test_supervised_nn_architecture_and_real_weight_stats_with_caching() -> None:
    models = client.get("/api/model-lab/models?family=supervised_nn&page_size=50").json()["items"]
    baseline = next(m for m in models if m["model_version"] == "sup_baseline_strat_v1")
    model_id = baseline["model_id"]

    detail = client.get(f"/api/model-lab/models/{model_id}")
    assert detail.status_code == 200
    d = detail.json()
    arch = d["architecture"]
    assert arch["kind"] == "supervised_mlp"
    assert arch["input_dim"] == 41
    assert arch["output_dim"] == 4
    assert arch["total_parameters"] == 23432
    assert arch["trainable_parameters"] == 23432
    assert arch["non_trainable_parameters"] == 0
    assert sum(layer["parameters"] for layer in arch["layers"]) == 23432
    _assert_no_os_path_leak(d)

    # First call computes & caches, second call hits cache
    p1 = client.get(f"/api/model-lab/models/{model_id}/parameters")
    assert p1.status_code == 200
    assert p1.headers["content-type"].startswith("application/json")
    s1 = p1.json()
    assert s1["parameter_kind"] == "neural_weights"
    assert s1["status"] == "ok"
    assert s1["total_parameters"] == 23432
    assert s1["file_size_bytes"] > 50_000
    assert s1["weight_std"] is not None and s1["weight_std"] > 0
    assert s1["has_non_finite"] is False
    assert len(s1["tensors"]) > 0
    assert all("values" not in t and "raw" not in t for t in s1["tensors"])
    _assert_no_os_path_leak(s1)

    p2 = client.get(f"/api/model-lab/models/{model_id}/parameters").json()
    assert p2["cached"] is True
    assert p2["weight_mean"] == s1["weight_mean"]


def test_dqn_architecture_online_and_target_networks() -> None:
    models = client.get("/api/model-lab/models?family=deep_rl&page_size=50").json()["items"]
    ddqn = next(m for m in models if m["model_version"] == "double_dqn_v1.1")
    model_id = ddqn["model_id"]

    detail = client.get(f"/api/model-lab/models/{model_id}").json()
    arch = detail["architecture"]
    assert arch["kind"] == "dqn"
    assert arch["use_double_dqn"] is True
    assert arch["online_parameters"] == 22916
    assert arch["target_network"]["parameter_count"] == 22916
    assert arch["target_network"]["trainable"] is False
    assert arch["total_parameters"] == 45832
    assert arch["replay_buffer"]["capacity"] > 0
    assert arch["exploration"]["eps_start"] is not None

    online = client.get(f"/api/model-lab/models/{model_id}/parameters?network=online").json()
    target = client.get(f"/api/model-lab/models/{model_id}/parameters?network=target").json()
    assert online["status"] == "ok"
    assert online["trainable_parameters"] == 22916
    assert target["status"] == "ok"
    assert target["non_trainable_parameters"] == 22916
    assert target["trainable_parameters"] == 0
    assert online["combined_total_parameters"] == 45832
    _assert_no_os_path_leak(online)
    _assert_no_os_path_leak(target)


def test_tabular_q_stats_are_separated_from_neural_weights() -> None:
    models = client.get("/api/model-lab/models?family=tabular_rl&page_size=50").json()["items"]
    v2 = next(m for m in models if m["model_version"] == "tabular_q_v2_compact_split")
    model_id = v2["model_id"]

    detail = client.get(f"/api/model-lab/models/{model_id}").json()
    arch = detail["architecture"]
    assert arch["kind"] == "tabular_q"
    assert arch["has_neural_network"] is False
    assert arch["num_states_visited"] > 1000
    assert arch["q_table_entries"] == arch["num_states_visited"]
    assert len(arch["visitation_distribution"]) > 0

    params = client.get(f"/api/model-lab/models/{model_id}/parameters").json()
    assert params["parameter_kind"] == "tabular_q_table"
    assert "tensors" not in params
    assert params["q_table_entries"] > 1000
    assert params["q_value_cells"] > 0
    assert params["total_visits"] > 0
    assert isinstance(params["action_q_means"], dict)
    _assert_no_os_path_leak(params)


def test_reference_models_do_not_fabricate_neural_layers() -> None:
    for ref_id in ("ref_ev_maximizer_dp_v1", "ref_basic_strategy_v1", "ref_random_ai_v1"):
        detail = client.get(f"/api/model-lab/models/{ref_id}")
        assert detail.status_code == 200
        d = detail.json()
        assert d["architecture"]["kind"] == "algorithmic_reference"
        assert d["architecture"]["has_neural_network"] is False
        assert d["training_config"] is None

        params = client.get(f"/api/model-lab/models/{ref_id}/parameters")
        assert params.status_code == 200
        p = params.json()
        assert p["parameter_kind"] == "none"
        assert p["status"] == "not_applicable"


def test_checkpoints_listing_pagination_and_readonly_inspection() -> None:
    resp = client.get("/api/model-lab/checkpoints?page=1&page_size=10")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 20
    assert len(data["items"]) == 10
    assert all(c["read_only"] is True for c in data["items"])
    _assert_no_os_path_leak(data)

    first_id = data["items"][0]["checkpoint_id"]
    inspect = client.get(f"/api/model-lab/checkpoints/{first_id}")
    assert inspect.status_code == 200
    assert inspect.headers["content-type"].startswith("application/json")
    detail = inspect.json()
    assert detail["read_only"] is True
    assert detail["inspection"]["status"] == "ok"
    _assert_no_os_path_leak(detail)

    # Read-only enforcement: mutating verbs must not be allowed
    assert client.delete(f"/api/model-lab/checkpoints/{first_id}").status_code == 405
    assert client.put(f"/api/model-lab/checkpoints/{first_id}").status_code == 405
    assert client.post("/api/model-lab/checkpoints").status_code == 405


def test_invalid_model_id_and_path_traversal_protection() -> None:
    assert client.get("/api/model-lab/models/nonexistent_model_xyz").status_code == 404
    assert client.get("/api/model-lab/models/nonexistent_model_xyz/parameters").status_code == 404
    assert client.get("/api/model-lab/checkpoints/ckpt_doesnotexist").status_code == 404

    for bad_id in ("..%2Fsecret", "..", "etc/passwd", "foo\\bar", "bad$id!"):
        with pytest.raises(Exception):
            _validate_safe_id(bad_id, "model_id")

    # HTTP-level traversal tests
    assert client.get("/api/model-lab/models/..%2Fregistry.json").status_code in (400, 404)
    assert client.get("/api/model-lab/checkpoints/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
    assert _sanitize_rel_path("../../etc/passwd", ARTIFACTS_ROOT) is None
    assert _sanitize_rel_path("/app/applet/ml_artifacts/foo.pt", ARTIFACTS_ROOT) == "external:foo.pt"


def test_model_comparison_and_fairness_checks() -> None:
    suites = client.get("/api/model-lab/evaluations").json()["items"]
    assert len(suites) >= 4

    same_suite = client.get("/api/model-lab/compare?suite_id=improvement_unseen_v1")
    assert same_suite.status_code == 200
    s = same_suite.json()
    assert len(s["models"]) >= 6
    assert "conditions" in s
    # Verify real metrics present
    first = s["models"][0]
    assert first["regret_summary"]["mean_regret"] is not None
    assert first["regret_summary"]["oracle_agreement_rate"] is not None
    _assert_no_os_path_leak(s)

    # Cross-suite comparison with different datasets must flag unfairness
    cross = client.get(
        "/api/model-lab/compare?suite_id=improvement_unseen_v1&secondary_suite_id=improvement_formal_6d_test"
    )
    assert cross.status_code == 200
    c = cross.json()
    assert c["fair_comparison"] is False
    assert len(c["condition_differences"]) > 0


def test_missing_and_corrupted_checkpoint_handling(tmp_path: Path) -> None:
    sandbox = tmp_path / "ml_artifacts"
    sandbox.mkdir()

    # Copy minimal real registry + one real supervised run metadata, corrupt/remove checkpoints
    shutil.copy2(ARTIFACTS_ROOT / "registry.json", sandbox / "registry.json")
    reg_data = json.loads((sandbox / "registry.json").read_text(encoding="utf-8"))
    sup_entry = next(
        e
        for e in reg_data["entries"]
        if e.get("model_family") == "supervised_nn"
        and (e.get("artifact_paths") or {}).get("best_weights")
    )

    # Keep only 2 entries: one with missing checkpoint, one with corrupted checkpoint
    missing_entry = dict(sup_entry)
    missing_entry["run_id"] = "test_missing_run"
    missing_entry["artifact_paths"] = {"best_weights": "ml_artifacts/nonexistent/missing.pt"}

    corrupt_entry = dict(sup_entry)
    corrupt_entry["run_id"] = "test_corrupt_run"
    corrupt_dir = sandbox / "corrupt_test"
    corrupt_dir.mkdir(parents=True)
    corrupt_pt = corrupt_dir / "bad.pt"
    corrupt_pt.write_bytes(b"NOT_A_VALID_TORCH_CHECKPOINT_BINARY")
    corrupt_entry["artifact_paths"] = {"best_weights": "ml_artifacts/corrupt_test/bad.pt"}

    (sandbox / "registry.json").write_text(
        json.dumps({"schema_version": "1.0.0", "entries": [missing_entry, corrupt_entry]}),
        encoding="utf-8",
    )

    svc = ModelLabService(artifacts_root=sandbox)
    overview = svc.get_overview()
    assert overview["missing_checkpoints"] >= 1

    missing_params = svc.get_model_parameters("test_missing_run")
    assert missing_params["status"] == "missing"

    corrupt_params = svc.get_model_parameters("test_corrupt_run")
    assert corrupt_params["status"] == "corrupted"
    _assert_no_os_path_leak(corrupt_params)
