"""Unit and regression tests for ML Improvement Phase modules.

Covers:
1. Stratified Dataset v1.1 quota distribution, deduplication, canonical group isolation,
   and zero overlap with excluded unseen evaluation groups.
2. Regret-aware Supervised NN loss variants (`baseline`, `regret_weighted`,
   `ev_regret_combined`): weight clipping, gradient flow, finite losses, and training.
3. DQN supervised warm-start (`init_from_supervised_checkpoint`) exact tensor transfer
   and `ReplayBuffer.coverage_summary()`.
4. Tabular Q `conservative_blackjack` unvisited/tie default, `v2_compact_split` key mode,
   `coverage_report()`, and backward compatibility of legacy defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from app.engine.enums import PlayerAction
from app.ml.env import BlackjackEnv
from app.ml.rl.dqn import DQNAgent, DQNConfig
from app.ml.rl.replay_buffer import ReplayBuffer
from app.ml.rl.tabular_q import (
    TabularQConfig,
    TabularQLearningAgent,
    bucket_true_count_compact,
    format_v2_compact_split_key,
    normalize_pair_label,
)
from app.ml.rl.trainer import train_dqn, train_tabular_q
from app.ml.state_encoder import FEATURE_DIM, StateEncoder
from app.ml.stratified_dataset import (
    DEFAULT_STRATA_RATIOS,
    compute_strata_quotas,
    generate_stratified_oracle_dataset,
)
from app.ml.dataset import load_dataset_arrays
from app.ml.supervised.model import BlackjackSupervisedNet, SupervisedModelConfig
from app.ml.supervised.trainer import SupervisedTrainConfig, _compute_masked_loss, train_supervised_model
from app.ml.types import EnvConfig


def test_compute_strata_quotas_exact_sum() -> None:
    quotas = compute_strata_quotas(4000, DEFAULT_STRATA_RATIOS)
    assert sum(quotas.values()) == 4000
    assert quotas["pair"] == 640
    assert quotas["split_subhand"] == 560
    assert quotas["soft"] == 640
    assert quotas["hard_4_11"] == 800
    assert quotas["hard_12_16"] == 720
    assert quotas["hard_17_21"] == 640

    odd_quotas = compute_strata_quotas(101, DEFAULT_STRATA_RATIOS)
    assert sum(odd_quotas.values()) == 101

    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_strata_quotas(100, {"pair": 0.5, "soft": 0.2})


def test_stratified_dataset_dedup_and_exclusion(tmp_path: Path) -> None:
    ref_dir = tmp_path / "ref_unseen"
    ref_bundle = generate_stratified_oracle_dataset(
        num_samples=12,
        num_simulations=500,
        seed=111,
        split_seed=111,
        output_dir=ref_dir,
        progress_interval=0,
    )
    ref_groups = {str(g) for g in ref_bundle.arrays.group_keys.tolist()}
    assert len(ref_bundle.samples) == 12

    out_dir = tmp_path / "strat_out"
    bundle = generate_stratified_oracle_dataset(
        num_samples=18,
        num_simulations=500,
        seed=222,
        split_seed=222,
        exclude_group_dataset_dirs=(ref_dir,),
        output_dir=out_dir,
        progress_interval=0,
    )
    meta = bundle.metadata
    assert meta["num_samples"] == 18
    assert meta["dataset_schema_version"] == "dataset_v1.1"
    assert meta["excluded_group_overlap"] == 0
    assert meta["leakage_verification"]["verified_zero_leakage"] is True  # type: ignore[index]

    # Fingerprints strictly unique (no duplicated states)
    fps = [s.state_fingerprint for s in bundle.samples]
    assert len(fps) == len(set(fps))

    # Zero overlap with excluded reference group keys
    out_groups = {str(g) for g in bundle.arrays.group_keys.tolist()}
    assert ref_groups.isdisjoint(out_groups)

    # All required v1.1 exact-replay fields present in JSONL
    first_rec = json.loads((out_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert len(first_rec["hand_ranks"]) >= 2
    assert len(first_rec["visible_remaining_counts"]) == 10
    assert (out_dir / "dataset.npz").exists()
    assert (out_dir / "metadata.json").exists()


@pytest.mark.parametrize("loss_variant", ["baseline", "regret_weighted", "ev_regret_combined"])
def test_supervised_loss_variants_finite_and_differentiable(loss_variant: str) -> None:
    torch.manual_seed(7)
    model = BlackjackSupervisedNet(
        SupervisedModelConfig(input_dim=FEATURE_DIM, hidden_dims=(32, 32), dropout=0.0, task_mode="dual")
    )
    x = torch.randn(8, FEATURE_DIM)
    masks = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
            [True, True, False, False],
            [True, True, True, False],
        ],
        dtype=torch.bool,
    )
    evs = torch.tensor(
        [
            [-0.1, -0.5, 0.4, -99.0],
            [-0.2, 0.1, -99.0, -99.0],
            [0.05, -0.3, -0.6, 0.35],
            [-0.4, -0.42, -99.0, -99.0],
            [-0.15, -0.6, 0.25, -99.0],
            [-0.2, -0.1, -0.5, 0.6],
            [-0.3, 0.2, -99.0, -99.0],
            [0.1, -0.8, 0.05, -99.0],
        ],
        dtype=torch.float32,
    )
    ses = torch.full_like(evs, 0.02)
    targets = torch.argmax(evs.masked_fill(~masks, -1e9), dim=-1)

    cfg = SupervisedTrainConfig(
        loss_variant=loss_variant,  # type: ignore[arg-type]
        regret_weight_alpha=4.0,
        regret_weight_max=4.0,
        soft_regret_weight=0.75,
        soft_regret_temperature=0.5,
    )
    pred_evs, logits = model(x)
    loss, ev_l, pol_l = _compute_masked_loss(
        pred_evs,
        logits,
        evs,
        targets,
        masks,
        ses,
        cfg,
    )
    assert torch.isfinite(loss) and torch.isfinite(ev_l) and torch.isfinite(pol_l)
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0


def test_supervised_regret_weighted_training_smoke(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds_sup"
    generate_stratified_oracle_dataset(
        num_samples=36,
        num_simulations=500,
        seed=333,
        split_seed=333,
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
        output_dir=ds_dir,
        progress_interval=0,
    )
    arrays, _ = load_dataset_arrays(ds_dir)
    res = train_supervised_model(
        arrays,
        config=SupervisedTrainConfig(
            epochs=3,
            batch_size=8,
            early_stopping_patience=3,
            hidden_dims=(32, 32),
            dropout=0.0,
            task_mode="dual",
            seed=2026,
            loss_variant="ev_regret_combined",
            regret_weight_alpha=4.0,
            regret_weight_max=4.0,
            soft_regret_weight=0.75,
        ),
    )
    assert len(res.history) == 3
    assert res.best_epoch >= 1
    assert "train" in res.split_metrics
    assert np.isfinite(res.split_metrics["train"].total_loss)


def test_replay_buffer_coverage_summary() -> None:
    buf = ReplayBuffer(capacity=16, state_dim=FEATURE_DIM, num_actions=4, seed=9)
    empty = buf.coverage_summary()
    assert empty["size"] == 0

    for i in range(4):
        s = np.zeros((FEATURE_DIM,), dtype=np.float32)
        if i % 2 == 0:
            s[1] = 1.0  # is_soft
            s[18] = 1.0  # legal_double_down
        if i == 3:
            s[2] = 1.0  # is_pair
            s[5] = 1.0  # is_split_hand
            s[19] = 1.0  # legal_split
        buf.push(
            state=s,
            action=i,
            reward=float(i - 1),
            next_state=s,
            next_action_mask=np.array([True, True, False, False], dtype=bool),
            done=(i == 3),
        )
    cov = buf.coverage_summary()
    assert cov["size"] == 4
    assert cov["actions"]["split"]["count"] == 1  # type: ignore[index]
    assert cov["state_coverage"]["is_soft"]["count"] == 2  # type: ignore[index]
    assert cov["state_coverage"]["is_pair"]["count"] == 1  # type: ignore[index]
    assert cov["state_coverage"]["is_split_hand"]["count"] == 1  # type: ignore[index]
    assert cov["state_coverage"]["legal_double_down"]["count"] == 2  # type: ignore[index]
    assert cov["state_coverage"]["legal_split"]["count"] == 1  # type: ignore[index]
    assert cov["done_rate"] == 0.25


def test_dqn_init_from_supervised_checkpoint_exact_copy(tmp_path: Path) -> None:
    sup_cfg = SupervisedModelConfig(input_dim=FEATURE_DIM, hidden_dims=(32, 32), dropout=0.1, task_mode="dual")
    sup_net = BlackjackSupervisedNet(sup_cfg)
    w_path = tmp_path / "sup.pt"
    m_path = tmp_path / "sup.meta.json"
    torch.save(sup_net.state_dict(), w_path)
    m_path.write_text(
        json.dumps(
            {
                "model_version": "sup_test_v1",
                "model_config": sup_cfg.to_dict(),
                "train_config": {"seed": 2026},
            }
        ),
        encoding="utf-8",
    )

    agent = DQNAgent(DQNConfig(hidden_dims=(32, 32), use_double_dqn=True, seed=2026))
    info = agent.init_from_supervised_checkpoint(w_path, m_path)
    assert info["head_source"] == "ev_head"
    assert info["copied_tensors"] == 10  # 2x(Linear w,b + LayerNorm w,b) + ev_head w,b = 10

    x = torch.randn(5, FEATURE_DIM)
    sup_net.eval()
    agent.online_net.eval()
    agent.target_net.eval()
    with torch.no_grad():
        sup_ev, _ = sup_net(x)
        q_on = agent.online_net(x)
        q_tg = agent.target_net(x)
    assert torch.allclose(sup_ev, q_on, atol=1e-6)
    assert torch.allclose(sup_ev, q_tg, atol=1e-6)

    # Confirm save/load preserves initialized_from metadata
    agent.save(tmp_path / "dqn_ckpt", checkpoint_name="dqn")
    reloaded, meta = DQNAgent.load(tmp_path / "dqn_ckpt", checkpoint_name="dqn")
    assert reloaded.initialized_from is not None
    assert meta["initialized_from"]["head_source"] == "ev_head"  # type: ignore[index]

    # Confirm train_dqn accepts supervised_init_weights seamlessly
    dqn_res = train_dqn(
        env_config=EnvConfig(num_decks=6),
        dqn_config=DQNConfig(hidden_dims=(32, 32), batch_size=8, min_replay_size=8, use_double_dqn=True),
        episodes=20,
        log_interval=10,
        eval_episodes=5,
        supervised_init_weights=w_path,
        supervised_init_metadata=m_path,
    )
    assert dqn_res.agent.initialized_from is not None


def test_tabular_q_conservative_default_and_v2_key_mode(tmp_path: Path) -> None:
    assert bucket_true_count_compact(-2.3) == -1
    assert bucket_true_count_compact(0.4) == 0
    assert bucket_true_count_compact(1.8) == 1
    assert normalize_pair_label("K", is_pair=True, player_total=20, is_soft=False) == "10"
    assert normalize_pair_label("Q", is_pair=True, player_total=20, is_soft=False) == "10"
    assert normalize_pair_label("J", is_pair=True, player_total=20, is_soft=False) == "10"

    k_base = format_v2_compact_split_key(
        player_total=16, is_soft=False, can_double=False, can_split=False,
        is_split_hand=False, pair_label="none", dealer_upcard="10", true_count=0.2,
    )
    k_split = format_v2_compact_split_key(
        player_total=16, is_soft=False, can_double=False, can_split=False,
        is_split_hand=True, pair_label="none", dealer_upcard="10", true_count=0.2,
    )
    assert k_base != k_split
    assert "|SP0|" in k_base and "|SP1|" in k_split

    agent = TabularQLearningAgent(
        TabularQConfig(
            default_action_strategy="conservative_blackjack",
            key_mode="v2_compact_split",
        ),
        rng=random.Random(1),
    )
    # Unvisited defaults: Hard 20 -> STAND, Hard 11 -> HIT
    assert agent.choose_default_action((PlayerAction.HIT, PlayerAction.STAND), player_total=20) is PlayerAction.STAND
    assert agent.choose_default_action((PlayerAction.HIT, PlayerAction.STAND), player_total=11) is PlayerAction.HIT

    # Train briefly and verify key mode, persistence, and coverage report
    res = train_tabular_q(
        env_config=EnvConfig(num_decks=6),
        q_config=TabularQConfig(
            eps_decay_episodes=20,
            default_action_strategy="conservative_blackjack",
            key_mode="v2_compact_split",
            model_version="tabular_q_v2_test",
        ),
        episodes=40,
        seed=2026,
        log_interval=20,
        eval_episodes=10,
    )
    cov = res.agent.coverage_report()
    assert cov["key_mode"] == "v2_compact_split"
    assert cov["num_states"] > 0
    assert any("|SP" in k for k in res.agent.q_table)

    save_path = tmp_path / "tab_v2.json"
    res.agent.save(save_path)
    loaded, _ = TabularQLearningAgent.load(save_path)
    assert loaded.config.key_mode == "v2_compact_split"
    assert loaded.config.default_action_strategy == "conservative_blackjack"

    # Legacy config dict missing new keys still loads with old defaults
    env = BlackjackEnv(EnvConfig(num_decks=6), seed=42, encoder=StateEncoder())
    obs, _ = env.reset()
    env.close()
    assert loaded.encode_obs_key(obs).startswith(("H", "S"))
    legacy_cfg = TabularQConfig.from_dict({"alpha": 0.05})
    assert legacy_cfg.default_action_strategy == "first_legal"
    assert legacy_cfg.key_mode == "v1_tc9"
