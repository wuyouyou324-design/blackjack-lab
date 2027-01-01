"""Phase 3: Scaled Dueling Double DQN v2 (Sup-Init + conservative anchor RL) and Dense Tabular Q v3 (pure RL)."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from app.engine.cards import Card, Rank, Suit
from app.engine.deck import Shoe
from app.engine.enums import GamePhase, PlayerAction
from app.engine.game import BlackjackGame, GameConfig
from app.ml.observations import build_env_observation
from app.ml.rl.tabular_q import format_v2_compact_split_key, normalize_pair_label
from app.ml.types import ACTION_ORDER, ACTION_TO_INDEX, EnvConfig, EnvObservation
from app.ml.v2.features import FEATURE_V2_DIM, FEATURE_V2_SCHEMA_VERSION, encode_observation_v2
from app.ml.v2.models import BlackjackResNetV2, DuelingQNetworkV2, ResNetV2Config, mask_scores

_ACTION_MASK_FILL = -1e9


def _obs_to_mask(obs: EnvObservation) -> np.ndarray:
    mask = np.zeros(len(ACTION_ORDER), dtype=np.float32)
    for a in obs.legal_actions:
        mask[ACTION_TO_INDEX[a]] = 1.0
    return mask


def _obs_to_tab_key(obs: EnvObservation) -> str:
    pair_lbl = normalize_pair_label(
        obs.pair_rank_label,
        is_pair=obs.is_pair,
        player_total=obs.hand_total,
        is_soft=obs.hand_is_soft,
    )
    up_tok = obs.dealer_upcard.rank.value if (obs.dealer_upcard and obs.dealer_upcard.rank) else "10"
    legal_set = set(obs.legal_actions)
    return format_v2_compact_split_key(
        player_total=obs.hand_total,
        is_soft=obs.hand_is_soft,
        can_double=PlayerAction.DOUBLE_DOWN in legal_set,
        can_split=PlayerAction.SPLIT in legal_set,
        is_split_hand=obs.hand_is_split_hand,
        pair_label=pair_lbl,
        dealer_upcard=up_tok,
        true_count=obs.true_count,
    )


def _new_game_config() -> GameConfig:
    return GameConfig(
        num_decks=6,
        penetration=0.75,
        stand_on_soft_17=True,
        blackjack_payout_ratio=1.5,
        allow_double_after_split=True,
        allow_resplit=False,
        split_by_value=True,
        dealer_peek_for_blackjack=True,
        auto_reshuffle_shoe=True,
    )


def _new_env_config() -> EnvConfig:
    return EnvConfig(
        num_decks=6,
        penetration=0.75,
        stand_on_soft_17=True,
        blackjack_payout_ratio=1.5,
        allow_double_after_split=True,
        split_by_value=True,
        dealer_peek_for_blackjack=True,
        auto_reshuffle_shoe=True,
        initial_bet=1.0,
        max_steps_per_episode=32,
        skip_immediate_terminal=True,
        player_id="agent",
    )


def train_dueling_double_dqn_v2(
    *,
    init_resnet_dir: Path,
    anchor_arrays_path: Path,
    out_dir: Path,
    episodes: int = 25000,
    seed: int = 2026,
    replay_capacity: int = 60000,
    batch_size: int = 128,
    min_replay_size: int = 1500,
    learning_rate: float = 3e-5,
    anchor_weight: float = 0.75,
    eps_start: float = 0.08,
    eps_end: float = 0.015,
    target_sync_freq: int = 400,
    train_every: int = 4,
    num_threads: int = 2,
) -> dict[str, Any]:
    """Train Dueling Double DQN v2 warm-started from ResNetV2 with anchor EV regularization."""
    t0 = time.perf_counter()
    torch.set_num_threads(num_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load teacher ResNetV2 checkpoint for backbone warm-start & anchor regularization
    meta_src = json.loads((init_resnet_dir / "best.meta.json").read_text(encoding="utf-8"))
    cfg = ResNetV2Config.from_dict(meta_src["model_config"])
    teacher = BlackjackResNetV2(cfg)
    teacher.load_state_dict(torch.load(init_resnet_dir / "best.pt", map_location="cpu", weights_only=True))
    teacher.eval()

    online = DuelingQNetworkV2(cfg)
    target = DuelingQNetworkV2(cfg)
    online.init_from_resnet(teacher)

    # Pre-load coverage_v2 train set for brief Q-head alignment + ongoing anchor regularization
    cov = np.load(anchor_arrays_path, allow_pickle=False)
    tr_mask = cov["splits"] == 0
    A_X = torch.from_numpy(cov["features"][tr_mask].astype(np.float32))
    A_M = torch.from_numpy(cov["action_masks"][tr_mask].astype(np.float32))
    A_EV = torch.from_numpy(cov["evs"][tr_mask].astype(np.float32))
    n_anchor = int(A_X.shape[0])

    # Phase 3a: Short head-alignment warmup (align Dueling V+A with ResNet EVs before RL steps)
    warmup_opt = torch.optim.AdamW(online.parameters(), lr=8e-4, weight_decay=1e-4)
    online.train()
    for _ in range(10):
        perm = torch.randperm(n_anchor)
        for st in range(0, n_anchor, 256):
            idx = perm[st : st + 256]
            q_pred = online(A_X[idx], A_M[idx])
            loss = (F.smooth_l1_loss(q_pred, A_EV[idx], reduction="none", beta=0.05) * A_M[idx]).sum() / A_M[idx].sum().clamp(min=1.0)
            warmup_opt.zero_grad(set_to_none=True)
            loss.backward()
            warmup_opt.step()
    target.load_state_dict(online.state_dict())
    target.eval()

    # Phase 3b: Real online environment interaction with Double DQN TD updates + anchor regularization
    optimizer = torch.optim.AdamW(online.parameters(), lr=learning_rate, weight_decay=1e-5)

    buf_s = np.zeros((replay_capacity, FEATURE_V2_DIM), dtype=np.float32)
    buf_m = np.zeros((replay_capacity, 4), dtype=np.float32)
    buf_a = np.zeros(replay_capacity, dtype=np.int64)
    buf_r = np.zeros(replay_capacity, dtype=np.float32)
    buf_ns = np.zeros((replay_capacity, FEATURE_V2_DIM), dtype=np.float32)
    buf_nm = np.zeros((replay_capacity, 4), dtype=np.float32)
    buf_d = np.zeros(replay_capacity, dtype=np.float32)
    buf_ptr = 0
    buf_len = 0

    gcfg = _new_game_config()
    shoe = Shoe(num_decks=6, penetration=0.75, rng=random.Random(seed), auto_shuffle=True)
    game = BlackjackGame(player_ids=["agent"], config=gcfg, deck=shoe)
    visible_history: list[Card] = []

    env_steps = 0
    grad_steps = 0
    target_syncs = 0
    action_counts = [0, 0, 0, 0]
    eps_decay_steps = max(1, int(episodes * 1.15))

    for ep in range(episodes):
        if game.phase is not GamePhase.NOT_STARTED and game.get_public_state(viewer_id="agent").needs_reshuffle:
            visible_history.clear()
        game.start_round(1.0)
        if game.phase is not GamePhase.PLAYER_TURN:
            # Record any exposed dealer/player cards to history
            pub_end = game.get_public_state(viewer_id="agent")
            for cv in pub_end.dealer.cards:
                if not cv.hidden and cv.rank and cv.suit:
                    visible_history.append(Card(cv.rank, cv.suit))
            continue

        step_count = 0
        ep_transitions: list[tuple[np.ndarray, np.ndarray, int, float, np.ndarray, np.ndarray, bool]] = []
        while game.phase is GamePhase.PLAYER_TURN and step_count < 16:
            pub = game.get_public_state(viewer_id="agent")
            obs = build_env_observation(
                pub,
                player_id="agent",
                config=gcfg,
                initial_bet=1.0,
                round_number=ep + 1,
                step_count=step_count,
                visible_history_cards=visible_history,
            )
            if not obs.legal_actions:
                break
            s_vec = encode_observation_v2(obs)
            m_vec = _obs_to_mask(obs)

            eps = max(eps_end, eps_start - (eps_start - eps_end) * (env_steps / eps_decay_steps))
            if rng.random() < eps:
                chosen_action = rng.choice(obs.legal_actions)
                a_idx = ACTION_TO_INDEX[chosen_action]
            else:
                online.eval()
                with torch.no_grad():
                    xt = torch.from_numpy(s_vec).unsqueeze(0)
                    mt = torch.from_numpy(m_vec).unsqueeze(0)
                    qv = mask_scores(online(xt, mt), mt)
                    a_idx = int(torch.argmax(qv, dim=-1).item())
                chosen_action = ACTION_ORDER[a_idx]

            action_counts[a_idx] += 1
            game.perform_action(chosen_action, player_id="agent")
            step_count += 1
            env_steps += 1

            pub_next = game.get_public_state(viewer_id="agent")
            done = pub_next.phase is not GamePhase.PLAYER_TURN
            if done:
                reward = 0.0
                for pv in pub_next.players:
                    if pv.player_id == "agent":
                        for hv in pv.hands:
                            if hv.settlement is not None:
                                reward += float(hv.settlement.net_profit)
                # Append visible settled cards to history
                for cv in pub_next.dealer.cards:
                    if not cv.hidden and cv.rank and cv.suit:
                        visible_history.append(Card(cv.rank, cv.suit))
                for pv in pub_next.players:
                    for hv in pv.hands:
                        for cv in hv.cards:
                            if not cv.hidden and cv.rank and cv.suit:
                                visible_history.append(Card(cv.rank, cv.suit))
                ns_vec = np.zeros(FEATURE_V2_DIM, dtype=np.float32)
                nm_vec = np.zeros(4, dtype=np.float32)
            else:
                next_obs = build_env_observation(
                    pub_next,
                    player_id="agent",
                    config=gcfg,
                    initial_bet=1.0,
                    round_number=ep + 1,
                    step_count=step_count,
                    visible_history_cards=visible_history,
                )
                reward = 0.0
                ns_vec = encode_observation_v2(next_obs)
                nm_vec = _obs_to_mask(next_obs)

            buf_s[buf_ptr] = s_vec
            buf_m[buf_ptr] = m_vec
            buf_a[buf_ptr] = a_idx
            buf_r[buf_ptr] = reward
            buf_ns[buf_ptr] = ns_vec
            buf_nm[buf_ptr] = nm_vec
            buf_d[buf_ptr] = 1.0 if done else 0.0
            buf_ptr = (buf_ptr + 1) % replay_capacity
            buf_len = min(replay_capacity, buf_len + 1)

            if buf_len >= min_replay_size and (env_steps % train_every) == 0:
                online.train()
                idx = np.random.randint(0, buf_len, size=batch_size)
                sb = torch.from_numpy(buf_s[idx])
                mb = torch.from_numpy(buf_m[idx])
                ab = torch.from_numpy(buf_a[idx])
                rb = torch.from_numpy(buf_r[idx])
                nsb = torch.from_numpy(buf_ns[idx])
                nmb = torch.from_numpy(buf_nm[idx])
                db = torch.from_numpy(buf_d[idx])

                # Double DQN TD target
                q_all = online(sb, mb)
                q_sa = q_all.gather(1, ab.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_online = mask_scores(online(nsb, nmb), nmb)
                    next_best_a = next_online.argmax(dim=-1, keepdim=True)
                    next_target_q = target(nsb, nmb).gather(1, next_best_a).squeeze(1)
                    # Guard empty mask when terminal
                    td_target = rb + (1.0 - db) * next_target_q

                td_loss = F.smooth_l1_loss(q_sa, td_target, beta=0.5)

                # Anchor EV regularization prevents catastrophic forgetting of rare strategies
                a_idx_batch = np.random.randint(0, n_anchor, size=64)
                ax = A_X[a_idx_batch]
                am = A_M[a_idx_batch]
                aev = A_EV[a_idx_batch]
                aq = online(ax, am)
                anchor_loss = (F.smooth_l1_loss(aq, aev, reduction="none", beta=0.05) * am).sum() / am.sum().clamp(min=1.0)

                loss = td_loss + anchor_weight * anchor_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), max_norm=1.0)
                optimizer.step()
                grad_steps += 1

                if (grad_steps % target_sync_freq) == 0:
                    target.load_state_dict(online.state_dict())
                    target_syncs += 1

        if (ep + 1) % 5000 == 0:
            print(
                f"  [DQN v2] ep={ep+1}/{episodes} steps={env_steps} grad={grad_steps} "
                f"split_cnt={action_counts[3]} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    torch.save(online.state_dict(), out_dir / "dqn.online.pt")
    torch.save(target.state_dict(), out_dir / "dqn.target.pt")

    meta = {
        "model_family": "deep_rl",
        "model_version": "sup_init_dueling_double_dqn_v2",
        "feature_schema_version": FEATURE_V2_SCHEMA_VERSION,
        "feature_dim": FEATURE_V2_DIM,
        "model_config": cfg.to_dict(),
        "seed": seed,
        "episodes_trained": episodes,
        "env_steps": env_steps,
        "grad_steps": grad_steps,
        "target_syncs": target_syncs,
        "replay_capacity": replay_capacity,
        "replay_fill": buf_len,
        "action_counts": {ACTION_ORDER[i].value: action_counts[i] for i in range(4)},
        "learning_rate": learning_rate,
        "anchor_weight": anchor_weight,
        "eps_start": eps_start,
        "eps_end": eps_end,
        "training_time_sec": round(time.perf_counter() - t0, 3),
        "weights_file": "dqn.online.pt",
    }
    (out_dir / "dqn.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def train_tabular_q_v3(
    *,
    out_path: Path,
    episodes: int = 250000,
    seed: int = 2026,
    alpha_init: float = 0.08,
    min_alpha: float = 0.002,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> dict[str, Any]:
    """Pure RL Tabular Q v3 scaled to 250,000 episodes (no prior cheating, compact split-aware keys)."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gcfg = _new_game_config()
    shoe = Shoe(num_decks=6, penetration=0.75, rng=random.Random(seed), auto_shuffle=True)
    game = BlackjackGame(player_ids=["agent"], config=gcfg, deck=shoe)
    visible_history: list[Card] = []

    q_table: dict[str, list[float]] = {}
    visits: dict[str, list[int]] = {}
    total_updates = 0
    eps_decay_ep = int(episodes * 0.80)

    for ep in range(episodes):
        if game.phase is not GamePhase.NOT_STARTED and game.get_public_state(viewer_id="agent").needs_reshuffle:
            visible_history.clear()
        game.start_round(1.0)
        if game.phase is not GamePhase.PLAYER_TURN:
            pub_end = game.get_public_state(viewer_id="agent")
            for cv in pub_end.dealer.cards:
                if not cv.hidden and cv.rank and cv.suit:
                    visible_history.append(Card(cv.rank, cv.suit))
            continue

        eps = max(eps_end, eps_start - (eps_start - eps_end) * (ep / max(1, eps_decay_ep)))
        step_count = 0
        traj: list[tuple[str, int, tuple[PlayerAction, ...]]] = []

        while game.phase is GamePhase.PLAYER_TURN and step_count < 16:
            pub = game.get_public_state(viewer_id="agent")
            obs = build_env_observation(
                pub,
                player_id="agent",
                config=gcfg,
                initial_bet=1.0,
                round_number=ep + 1,
                step_count=step_count,
                visible_history_cards=visible_history,
            )
            if not obs.legal_actions:
                break
            key = _obs_to_tab_key(obs)
            if key not in q_table:
                q_table[key] = [0.0, 0.0, 0.0, 0.0]
                visits[key] = [0, 0, 0, 0]

            if rng.random() < eps:
                chosen = rng.choice(obs.legal_actions)
            else:
                q_vals = q_table[key]
                chosen = max(obs.legal_actions, key=lambda a: q_vals[ACTION_TO_INDEX[a]])
            a_idx = ACTION_TO_INDEX[chosen]
            traj.append((key, a_idx, obs.legal_actions))

            game.perform_action(chosen, player_id="agent")
            step_count += 1

        pub_end = game.get_public_state(viewer_id="agent")
        reward = 0.0
        for pv in pub_end.players:
            if pv.player_id == "agent":
                for hv in pv.hands:
                    if hv.settlement is not None:
                        reward += float(hv.settlement.net_profit)
        for cv in pub_end.dealer.cards:
            if not cv.hidden and cv.rank and cv.suit:
                visible_history.append(Card(cv.rank, cv.suit))
        for pv in pub_end.players:
            for hv in pv.hands:
                for cv in hv.cards:
                    if not cv.hidden and cv.rank and cv.suit:
                        visible_history.append(Card(cv.rank, cv.suit))

        # Backward Monte Carlo / TD(1) update (exact credit assignment for episodic Blackjack, gamma=1.0)
        for key, a_idx, _ in traj:
            visits[key][a_idx] += 1
            n_vis = visits[key][a_idx]
            alpha = max(min_alpha, min(alpha_init, 1.0 / (1.0 + 0.05 * n_vis)))
            q_table[key][a_idx] += alpha * (reward - q_table[key][a_idx])
            total_updates += 1

        if (ep + 1) % 50000 == 0:
            print(f"  [TabQ v3] ep={ep+1}/{episodes} states={len(q_table)} updates={total_updates} ({time.perf_counter()-t0:.1f}s)", flush=True)

    state_totals = [sum(v) for v in visits.values()]
    le3 = sum(1 for x in state_totals if x <= 3)
    ge20 = sum(1 for x in state_totals if x >= 20)
    ge100 = sum(1 for x in state_totals if x >= 100)
    payload = {
        "model_family": "tabular_rl",
        "model_version": "tabular_q_v3_dense",
        "key_mode": "v2_compact_split",
        "default_action_strategy": "conservative_blackjack",
        "seed": seed,
        "episodes_trained": episodes,
        "total_updates": total_updates,
        "num_states_visited": len(q_table),
        "coverage_stats": {
            "visits_mean": round(sum(state_totals) / max(1, len(state_totals)), 2),
            "visits_le_3_count": le3,
            "visits_le_3_ratio": round(le3 / max(1, len(state_totals)), 4),
            "visits_ge_20_ratio": round(ge20 / max(1, len(state_totals)), 4),
            "visits_ge_100_ratio": round(ge100 / max(1, len(state_totals)), 4),
        },
        "training_time_sec": round(time.perf_counter() - t0, 3),
        "q_table": q_table,
        "visit_counts": visits,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return {k: v for k, v in payload.items() if k not in ("q_table", "visit_counts")}


if __name__ == "__main__":
    base = Path("ml_artifacts/v2")
    print("Training Phase 3a: Dueling Double DQN v2 (Sup-Init + Anchor)...", flush=True)
    dqn_meta = train_dueling_double_dqn_v2(
        init_resnet_dir=base / "supervised/resnet_v2/seed_2029",
        anchor_arrays_path=base / "datasets/coverage_v2/arrays.npz",
        out_dir=base / "dqn/dueling_double_dqn_v2",
        episodes=25000,
    )
    print("DQN v2 DONE:", json.dumps(dqn_meta, indent=2), flush=True)

    print("Training Phase 3b: Dense Tabular Q v3 (250k pure RL episodes)...", flush=True)
    tab_meta = train_tabular_q_v3(
        out_path=base / "tabular_q/tabular_q_v3_dense_seed_2026.json",
        episodes=250000,
    )
    print("TabQ v3 DONE:", json.dumps(tab_meta, indent=2), flush=True)
