"""Deep Q-Network (DQN) for Blackjack Lab (explicitly separate from Tabular Q-Learning).

Features:
- PyTorch Q-network MLP over the 41-dim normalized public feature vector.
- Dedicated Target Network (periodic hard sync or optional Polyak soft update).
- Experience Replay buffer storing `next_action_mask`.
- Dual illegal-action masking:
  1) Action selection (both greedy and epsilon-greedy exploration pick legal actions only).
  2) Bellman TD target computation (illegal next actions masked out before max).
- Safe checkpoint save/load (`weights_only=True` for `.pt` + companion `.meta.json`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.engine.enums import PlayerAction
from app.ml.rl.replay_buffer import ReplayBuffer
from app.ml.rl.types import MODEL_FAMILY_DQN, RLDecision
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import FEATURE_DIM, FEATURE_SCHEMA_VERSION, StateEncoder
from app.ml.types import (
    ACTION_ORDER,
    ACTION_TO_INDEX,
    INDEX_TO_ACTION,
    NUM_ACTIONS,
    EnvConfig,
    EnvObservation,
)

DQN_CHECKPOINT_VERSION: str = "dqn_ckpt_v1.0"
_ILLEGAL_Q_FILL: float = -1e9


@dataclass(frozen=True, slots=True)
class DQNConfig:
    """Hyperparameters and architecture settings for DQN."""

    input_dim: int = FEATURE_DIM
    hidden_dims: tuple[int, ...] = (128, 128)
    num_actions: int = NUM_ACTIONS
    gamma: float = 1.0
    learning_rate: float = 5e-4
    batch_size: int = 64
    replay_capacity: int = 20000
    min_replay_size: int = 500
    target_update_freq: int = 200
    tau: float = 1.0  # 1.0 = hard copy every target_update_freq; <1.0 = soft Polyak update
    train_freq: int = 1
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 15000
    max_grad_norm: float = 1.0
    use_double_dqn: bool = False
    seed: int = DEFAULT_MASTER_SEED
    model_version: str = "dqn_mlp_v1.0"

    def __post_init__(self) -> None:
        if self.input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {self.input_dim}.")
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must contain positive ints, got {self.hidden_dims}.")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if self.batch_size < 1 or self.min_replay_size < 1 or self.replay_capacity < self.batch_size:
            raise ValueError("Invalid replay/batch sizes for DQNConfig.")
        if self.target_update_freq < 1 or self.train_freq < 1:
            raise ValueError("target_update_freq and train_freq must be >= 1.")
        if not (0.0 < self.tau <= 1.0):
            raise ValueError(f"tau must be in (0, 1], got {self.tau}.")
        if not (0.0 <= self.eps_end <= self.eps_start <= 1.0):
            raise ValueError("Epsilon values must satisfy 0 <= eps_end <= eps_start <= 1.")
        if self.eps_decay_steps < 1:
            raise ValueError(f"eps_decay_steps must be >= 1, got {self.eps_decay_steps}.")

    def to_dict(self) -> dict[str, object]:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "num_actions": self.num_actions,
            "gamma": self.gamma,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "replay_capacity": self.replay_capacity,
            "min_replay_size": self.min_replay_size,
            "target_update_freq": self.target_update_freq,
            "tau": self.tau,
            "train_freq": self.train_freq,
            "eps_start": self.eps_start,
            "eps_end": self.eps_end,
            "eps_decay_steps": self.eps_decay_steps,
            "max_grad_norm": self.max_grad_norm,
            "use_double_dqn": self.use_double_dqn,
            "seed": self.seed,
            "model_version": self.model_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> DQNConfig:
        raw_hidden = data.get("hidden_dims", [128, 128])
        return cls(
            input_dim=int(data.get("input_dim", FEATURE_DIM)),  # type: ignore[arg-type]
            hidden_dims=tuple(int(h) for h in raw_hidden),  # type: ignore[union-attr]
            num_actions=int(data.get("num_actions", NUM_ACTIONS)),  # type: ignore[arg-type]
            gamma=float(data.get("gamma", 1.0)),  # type: ignore[arg-type]
            learning_rate=float(data.get("learning_rate", 5e-4)),  # type: ignore[arg-type]
            batch_size=int(data.get("batch_size", 64)),  # type: ignore[arg-type]
            replay_capacity=int(data.get("replay_capacity", 20000)),  # type: ignore[arg-type]
            min_replay_size=int(data.get("min_replay_size", 500)),  # type: ignore[arg-type]
            target_update_freq=int(data.get("target_update_freq", 200)),  # type: ignore[arg-type]
            tau=float(data.get("tau", 1.0)),  # type: ignore[arg-type]
            train_freq=int(data.get("train_freq", 1)),  # type: ignore[arg-type]
            eps_start=float(data.get("eps_start", 1.0)),  # type: ignore[arg-type]
            eps_end=float(data.get("eps_end", 0.05)),  # type: ignore[arg-type]
            eps_decay_steps=int(data.get("eps_decay_steps", 15000)),  # type: ignore[arg-type]
            max_grad_norm=float(data.get("max_grad_norm", 1.0)),  # type: ignore[arg-type]
            use_double_dqn=bool(data.get("use_double_dqn", False)),
            seed=int(data.get("seed", DEFAULT_MASTER_SEED)),  # type: ignore[arg-type]
            model_version=str(data.get("model_version", "dqn_mlp_v1.0")),
        )


class QNetwork(nn.Module):
    """MLP approximating state-action values `Q(s, a)` for all 4 Blackjack actions."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dims: tuple[int, ...] = (128, 128),
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for width in hidden_dims:
            layers.append(nn.Linear(in_features, width))
            layers.append(nn.LayerNorm(width))
            layers.append(nn.ReLU())
            in_features = width
        layers.append(nn.Linear(in_features, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mask_q_values(q_values: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    return q_values.masked_fill(~action_mask.to(dtype=torch.bool, device=q_values.device), _ILLEGAL_Q_FILL)


class DQNAgent:
    """Deep Q-Network agent with Replay Buffer, Target Network, and dual action masking."""

    model_family: Literal["deep_rl"] = MODEL_FAMILY_DQN

    def __init__(
        self,
        config: DQNConfig | None = None,
        *,
        encoder: StateEncoder | None = None,
        name: str = "DQN Agent",
    ) -> None:
        self.config: DQNConfig = config if config is not None else DQNConfig()
        self.encoder: StateEncoder = encoder if encoder is not None else StateEncoder()
        self.name: str = name
        self.device = torch.device("cpu")

        seed_mgr = SeedManager(self.config.seed)
        torch.manual_seed(seed_mgr.derive("train", 0) & 0x7FFF_FFFF)
        self._explore_rng = random.Random(seed_mgr.derive("agent", 0))
        replay_seed = seed_mgr.derive("train", 1)

        self.online_net = QNetwork(
            input_dim=self.config.input_dim,
            hidden_dims=self.config.hidden_dims,
            num_actions=self.config.num_actions,
        ).to(self.device)
        self.target_net = QNetwork(
            input_dim=self.config.input_dim,
            hidden_dims=self.config.hidden_dims,
            num_actions=self.config.num_actions,
        ).to(self.device)
        self.env_steps: int = 0
        self.grad_steps: int = 0
        self.target_sync_count: int = 0
        self.episodes_trained: int = 0
        self.training_time_sec: float = 0.0
        self.env_config_meta: dict[str, object] | None = None
        self.initialized_from: dict[str, object] | None = None

        self.sync_target_network(force_hard=True)
        self.target_net.eval()
        for param in self.target_net.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=self.config.learning_rate
        )
        self.replay = ReplayBuffer(
            capacity=self.config.replay_capacity,
            state_dim=self.config.input_dim,
            num_actions=self.config.num_actions,
            seed=replay_seed,
        )

    def current_epsilon(self, step_index: int | None = None) -> float:
        s = self.env_steps if step_index is None else step_index
        frac = min(1.0, max(0.0, s / float(self.config.eps_decay_steps)))
        return self.config.eps_start + frac * (self.config.eps_end - self.config.eps_start)

    def sync_target_network(self, *, force_hard: bool = False) -> None:
        """Synchronize target network weights from online network (hard or Polyak soft)."""
        if force_hard or self.config.tau >= 1.0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        else:
            tau = self.config.tau
            with torch.no_grad():
                for t_param, o_param in zip(
                    self.target_net.parameters(), self.online_net.parameters()
                ):
                    t_param.data.mul_(1.0 - tau).add_(o_param.data, alpha=tau)
        self.target_sync_count += 1

    def init_from_supervised_checkpoint(
        self,
        weights_path: str | Path,
        metadata_path: str | Path | None = None,
    ) -> dict[str, object]:
        """Warm-start online and target Q-networks from a Supervised NN EV head.

        Maps `BlackjackSupervisedNet.trunk` (Linear/LayerNorm pairs, skipping Dropout)
        and `ev_head` directly onto `QNetwork.net`, verifying exact tensor shapes
        and finiteness before copying.
        """
        from app.ml.supervised.model import BlackjackSupervisedNet, SupervisedModelConfig

        w_path = Path(weights_path)
        if not w_path.exists():
            raise FileNotFoundError(f"Supervised weights not found: {w_path}")

        meta_data: dict[str, object] | None = None
        if metadata_path is not None:
            m_path = Path(metadata_path)
            if not m_path.exists():
                raise FileNotFoundError(f"Supervised metadata not found: {m_path}")
            meta_data = json.loads(m_path.read_text(encoding="utf-8"))
        else:
            candidate = w_path.with_suffix(".meta.json")
            if candidate.exists():
                meta_data = json.loads(candidate.read_text(encoding="utf-8"))

        sup_state = torch.load(w_path, map_location="cpu", weights_only=True)
        if meta_data is not None and "model_config" in meta_data:
            sup_cfg = SupervisedModelConfig.from_dict(meta_data["model_config"])  # type: ignore[arg-type]
        else:
            sup_cfg = SupervisedModelConfig(
                input_dim=self.config.input_dim,
                hidden_dims=self.config.hidden_dims,
                num_actions=self.config.num_actions,
            )

        if (
            sup_cfg.input_dim != self.config.input_dim
            or sup_cfg.hidden_dims != self.config.hidden_dims
            or sup_cfg.num_actions != self.config.num_actions
        ):
            raise ValueError(
                "Supervised checkpoint architecture does not match DQNConfig: "
                f"sup=({sup_cfg.input_dim}, {sup_cfg.hidden_dims}, {sup_cfg.num_actions}) vs "
                f"dqn=({self.config.input_dim}, {self.config.hidden_dims}, {self.config.num_actions})."
            )

        sup_net = BlackjackSupervisedNet(sup_cfg)
        sup_net.load_state_dict(sup_state)
        sup_net.eval()

        # Collect parameter-bearing layers from trunk (Linear, LayerNorm), skipping Dropout/ReLU
        sup_layers: list[nn.Module] = [
            m for m in sup_net.trunk if isinstance(m, (nn.Linear, nn.LayerNorm))
        ]
        sup_layers.append(sup_net.ev_head)

        dqn_layers: list[nn.Module] = [
            m for m in self.online_net.net if isinstance(m, (nn.Linear, nn.LayerNorm))
        ]
        if len(sup_layers) != len(dqn_layers):
            raise RuntimeError(
                f"Layer count mismatch during warm-start: sup={len(sup_layers)} vs dqn={len(dqn_layers)}."
            )

        copied_tensors = 0
        with torch.no_grad():
            for src, dst in zip(sup_layers, dqn_layers):
                src_sd = src.state_dict()
                dst_sd = dst.state_dict()
                if set(src_sd.keys()) != set(dst_sd.keys()):
                    raise ValueError(
                        f"Layer state dict keys mismatch: {list(src_sd.keys())} vs {list(dst_sd.keys())}."
                    )
                for key, tensor in src_sd.items():
                    if tensor.shape != dst_sd[key].shape:
                        raise ValueError(
                            f"Shape mismatch for '{key}': {tuple(tensor.shape)} vs {tuple(dst_sd[key].shape)}."
                        )
                    if not torch.isfinite(tensor).all():
                        raise ValueError(f"Non-finite weights detected in supervised tensor '{key}'.")
                    dst_sd[key].copy_(tensor)
                    copied_tensors += 1
                dst.load_state_dict(dst_sd)

        self.sync_target_network(force_hard=True)
        # Re-initialize Adam optimizer states cleanly for the warm-started weights
        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=self.config.learning_rate
        )
        info: dict[str, object] = {
            "weights_path": str(w_path),
            "metadata_path": str(metadata_path) if metadata_path is not None else None,
            "copied_layers": len(sup_layers),
            "copied_tensors": copied_tensors,
            "head_source": "ev_head",
            "supervised_model_version": meta_data.get("model_version") if meta_data else None,
            "supervised_seed": (
                (meta_data.get("train_config") or {}).get("seed")  # type: ignore[union-attr]
                if meta_data
                else None
            ),
        }
        self.initialized_from = info
        return info

    @torch.no_grad()
    def select_action(
        self,
        obs: EnvObservation,
        *,
        explore: bool = False,
        epsilon: float | None = None,
    ) -> tuple[PlayerAction, bool, float, dict[str, float]]:
        """Select a strictly legal action using masked epsilon-greedy over online Q-values."""
        legal = obs.legal_actions
        if not legal:
            raise ValueError("No legal actions available for DQNAgent.")
        eps = (self.current_epsilon() if epsilon is None else epsilon) if explore else 0.0

        feats = self.encoder.encode_features(obs)
        x = torch.tensor([feats], dtype=torch.float32, device=self.device)
        mask_t = torch.tensor([obs.action_mask], dtype=torch.bool, device=self.device)

        was_training = self.online_net.training
        self.online_net.eval()
        q_raw = self.online_net(x)
        if was_training:
            self.online_net.train()

        q_list = q_raw[0].tolist()
        legal_q_map = {
            ACTION_ORDER[i].value: float(q_list[i])
            for i in range(self.config.num_actions)
            if obs.action_mask[i]
        }

        if explore and self._explore_rng.random() < eps:
            chosen = self._explore_rng.choice(legal)
            return chosen, True, eps, legal_q_map

        masked_q = _mask_q_values(q_raw, mask_t)
        best_idx = int(torch.argmax(masked_q, dim=-1).item())
        chosen = INDEX_TO_ACTION[best_idx]
        if chosen not in legal:
            raise RuntimeError(
                f"DQN action masking violated: selected '{chosen.value}' outside {legal}."
            )
        return chosen, False, eps, legal_q_map

    def decide(self, obs: EnvObservation) -> RLDecision:
        """Greedy inference wrapper returning structured `RLDecision`."""
        t0 = time.perf_counter()
        chosen, exploratory, eps, q_map = self.select_action(obs, explore=False)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RLDecision(
            model_name=self.name,
            model_family=self.model_family,
            model_version=self.config.model_version,
            chosen_action=chosen,
            legal_actions=obs.legal_actions,
            q_values=q_map,
            epsilon_used=eps,
            was_exploratory=exploratory,
            latency_ms=latency_ms,
        )

    def store_transition(
        self,
        *,
        state: tuple[float, ...],
        action: PlayerAction | int,
        reward: float,
        next_state: tuple[float, ...],
        next_action_mask: tuple[bool, bool, bool, bool],
        done: bool,
    ) -> None:
        """Push one transition into the experience replay buffer."""
        action_idx = ACTION_TO_INDEX[action] if isinstance(action, PlayerAction) else int(action)
        self.replay.push(
            state=state,
            action=action_idx,
            reward=reward,
            next_state=next_state,
            next_action_mask=next_action_mask,
            done=done,
        )
        self.env_steps += 1

    def train_step(self) -> float | None:
        """Run one mini-batch Bellman update with masked target Q-values; returns loss."""
        if len(self.replay) < max(self.config.min_replay_size, self.config.batch_size):
            return None

        batch = self.replay.sample(self.config.batch_size)
        states = torch.from_numpy(batch.states).to(self.device)
        actions = torch.from_numpy(batch.actions).to(self.device)
        rewards = torch.from_numpy(batch.rewards).to(self.device)
        next_states = torch.from_numpy(batch.next_states).to(self.device)
        next_masks = torch.from_numpy(batch.next_action_masks).to(self.device)
        dones = torch.from_numpy(batch.dones).to(self.device)

        self.online_net.train()
        q_all = self.online_net(states)
        q_selected = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            has_legal_next = next_masks.any(dim=1)
            safe_next_q = torch.zeros_like(rewards)
            if has_legal_next.any():
                valid_next_states = next_states[has_legal_next]
                valid_next_masks = next_masks[has_legal_next]
                target_q_next = self.target_net(valid_next_states)
                if self.config.use_double_dqn:
                    online_q_next = _mask_q_values(
                        self.online_net(valid_next_states), valid_next_masks
                    )
                    best_next_actions = torch.argmax(online_q_next, dim=1, keepdim=True)
                    max_next_q = target_q_next.gather(1, best_next_actions).squeeze(1)
                else:
                    masked_target = _mask_q_values(target_q_next, valid_next_masks)
                    max_next_q = masked_target.max(dim=1).values
                safe_next_q[has_legal_next] = max_next_q
            targets = rewards + self.config.gamma * (1.0 - dones) * safe_next_q

        loss = F.smooth_l1_loss(q_selected, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % self.config.target_update_freq == 0:
            self.sync_target_network()

        return float(loss.item())

    def save(
        self,
        output_dir: str | Path,
        *,
        checkpoint_name: str = "dqn",
        env_config: EnvConfig | None = None,
        extra_metadata: dict[str, object] | None = None,
    ) -> dict[str, str]:
        """Save online/target weights (`weights_only`-safe `.pt`) and `.meta.json`."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        online_path = out / f"{checkpoint_name}.online.pt"
        target_path = out / f"{checkpoint_name}.target.pt"
        meta_path = out / f"{checkpoint_name}.meta.json"

        torch.save(self.online_net.state_dict(), online_path)
        torch.save(self.target_net.state_dict(), target_path)

        payload: dict[str, object] = {
            "model_family": MODEL_FAMILY_DQN,
            "model_version": self.config.model_version,
            "checkpoint_schema_version": DQN_CHECKPOINT_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_dim": self.config.input_dim,
            "action_order": [a.value for a in ACTION_ORDER],
            "dqn_config": self.config.to_dict(),
            "env_config": (
                env_config.to_dict() if env_config is not None else self.env_config_meta
            ),
            "seed": self.config.seed,
            "env_steps": self.env_steps,
            "grad_steps": self.grad_steps,
            "target_sync_count": self.target_sync_count,
            "episodes_trained": self.episodes_trained,
            "epsilon": round(self.current_epsilon(), 6),
            "training_time_sec": round(self.training_time_sec, 4),
            "weights_files": {
                "online": online_path.name,
                "target": target_path.name,
            },
        }
        if self.initialized_from is not None:
            payload["initialized_from"] = dict(self.initialized_from)
        if extra_metadata:
            payload["extra"] = dict(extra_metadata)
        meta_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return {
            "online_weights": str(online_path),
            "target_weights": str(target_path),
            "metadata": str(meta_path),
        }

    @classmethod
    def load(
        cls,
        output_dir: str | Path,
        *,
        checkpoint_name: str = "dqn",
        name: str = "DQN Agent",
    ) -> tuple[DQNAgent, dict[str, object]]:
        """Safely load DQN online & target networks using `weights_only=True`."""
        root = Path(output_dir)
        meta_path = root / f"{checkpoint_name}.meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"DQN metadata file not found: {meta_path}")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("model_family") != MODEL_FAMILY_DQN:
            raise ValueError(
                f"Expected model_family='{MODEL_FAMILY_DQN}', got {metadata.get('model_family')!r}."
            )
        dqn_cfg = DQNConfig.from_dict(metadata["dqn_config"])  # type: ignore[arg-type]
        if dqn_cfg.input_dim != FEATURE_DIM:
            raise ValueError(
                f"DQN checkpoint feature dim ({dqn_cfg.input_dim}) != FEATURE_DIM ({FEATURE_DIM})."
            )
        weights_info = metadata.get("weights_files", {})
        online_path = root / str(weights_info.get("online", f"{checkpoint_name}.online.pt"))
        target_path = root / str(weights_info.get("target", f"{checkpoint_name}.target.pt"))
        if not online_path.exists():
            raise FileNotFoundError(f"DQN online weights not found: {online_path}")

        agent = cls(dqn_cfg, name=name)
        agent.online_net.load_state_dict(
            torch.load(online_path, map_location="cpu", weights_only=True)
        )
        if target_path.exists():
            agent.target_net.load_state_dict(
                torch.load(target_path, map_location="cpu", weights_only=True)
            )
        else:
            agent.sync_target_network(force_hard=True)

        agent.online_net.eval()
        agent.target_net.eval()
        agent.env_steps = int(metadata.get("env_steps", 0))
        agent.grad_steps = int(metadata.get("grad_steps", 0))
        agent.target_sync_count = int(metadata.get("target_sync_count", 1))
        agent.episodes_trained = int(metadata.get("episodes_trained", 0))
        agent.training_time_sec = float(metadata.get("training_time_sec", 0.0))
        agent.env_config_meta = metadata.get("env_config")  # type: ignore[assignment]
        agent.initialized_from = metadata.get("initialized_from")  # type: ignore[assignment]
        return agent, metadata
