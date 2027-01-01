"""Fixed-capacity NumPy experience replay buffer for DQN (stores next action masks)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    """Mini-batch sampled uniformly from `ReplayBuffer`."""

    states: np.ndarray  # (B, state_dim) float32
    actions: np.ndarray  # (B,) int64
    rewards: np.ndarray  # (B,) float32
    next_states: np.ndarray  # (B, state_dim) float32
    next_action_masks: np.ndarray  # (B, num_actions) bool
    dones: np.ndarray  # (B,) float32 (1.0 if terminal/truncated, else 0.0)


class ReplayBuffer:
    """Pre-allocated circular experience replay buffer with explicit next-state action masks."""

    def __init__(
        self,
        *,
        capacity: int,
        state_dim: int,
        num_actions: int,
        seed: int = 2026,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}.")
        if state_dim < 1:
            raise ValueError(f"state_dim must be >= 1, got {state_dim}.")
        if num_actions < 2:
            raise ValueError(f"num_actions must be >= 2, got {num_actions}.")

        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self._rng = np.random.default_rng(seed)

        self._states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._actions = np.zeros((self.capacity,), dtype=np.int64)
        self._rewards = np.zeros((self.capacity,), dtype=np.float32)
        self._next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._next_action_masks = np.zeros((self.capacity, self.num_actions), dtype=bool)
        self._dones = np.zeros((self.capacity,), dtype=np.float32)

        self._cursor: int = 0
        self._size: int = 0

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        *,
        state: tuple[float, ...] | np.ndarray,
        action: int,
        reward: float,
        next_state: tuple[float, ...] | np.ndarray,
        next_action_mask: tuple[bool, ...] | np.ndarray,
        done: bool,
    ) -> None:
        idx = self._cursor
        self._states[idx] = state
        self._actions[idx] = int(action)
        self._rewards[idx] = float(reward)
        self._next_states[idx] = next_state
        self._next_action_masks[idx] = next_action_mask
        self._dones[idx] = 1.0 if done else 0.0

        self._cursor = (self._cursor + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def sample(self, batch_size: int) -> ReplayBatch:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if self._size < batch_size:
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer of size={self._size}."
            )
        indices = self._rng.integers(0, self._size, size=batch_size)
        return ReplayBatch(
            states=self._states[indices].copy(),
            actions=self._actions[indices].copy(),
            rewards=self._rewards[indices].copy(),
            next_states=self._next_states[indices].copy(),
            next_action_masks=self._next_action_masks[indices].copy(),
            dones=self._dones[indices].copy(),
        )

    def estimate_bytes(self) -> int:
        """Return exact in-memory footprint of pre-allocated ring buffer arrays."""
        return (
            self._states.nbytes
            + self._actions.nbytes
            + self._rewards.nbytes
            + self._next_states.nbytes
            + self._next_action_masks.nbytes
            + self._dones.nbytes
        )

    def coverage_summary(self) -> dict[str, object]:
        """Summarize action frequencies, key state slices, and reward statistics."""
        n = self._size
        if n == 0:
            return {
                "size": 0,
                "capacity": self.capacity,
                "fill_ratio": 0.0,
                "reward_mean": 0.0,
                "reward_std": 0.0,
                "reward_min": 0.0,
                "reward_max": 0.0,
                "done_rate": 0.0,
                "actions": {},
                "state_coverage": {},
            }

        states = self._states[:n]
        actions = self._actions[:n]
        rewards = self._rewards[:n]
        dones = self._dones[:n]

        action_names = ("hit", "stand", "double_down", "split")
        action_stats: dict[str, dict[str, float | int]] = {}
        for idx, name in enumerate(action_names[: self.num_actions]):
            cnt = int(np.sum(actions == idx))
            action_stats[name] = {
                "count": cnt,
                "ratio": round(cnt / n, 6),
            }

        def _flag_stats(col_idx: int) -> dict[str, float | int]:
            if col_idx >= self.state_dim:
                return {"count": 0, "ratio": 0.0}
            cnt = int(np.sum(states[:, col_idx] > 0.5))
            return {"count": cnt, "ratio": round(cnt / n, 6)}

        # Indices match StateEncoder `features_v1.0` layout
        state_coverage = {
            "is_soft": _flag_stats(1),
            "is_pair": _flag_stats(2),
            "is_split_hand": _flag_stats(5),
            "legal_double_down": _flag_stats(18),
            "legal_split": _flag_stats(19),
        }

        return {
            "size": n,
            "capacity": self.capacity,
            "fill_ratio": round(n / float(self.capacity), 6),
            "reward_mean": round(float(np.mean(rewards)), 6),
            "reward_std": round(float(np.std(rewards)), 6),
            "reward_min": round(float(np.min(rewards)), 6),
            "reward_max": round(float(np.max(rewards)), 6),
            "done_rate": round(float(np.mean(dones)), 6),
            "actions": action_stats,
            "state_coverage": state_coverage,
        }

    def get_rng_state(self) -> dict[str, object]:
        """Export NumPy Generator state as JSON-serializable dict."""
        return self._rng.bit_generator.state

    def set_rng_state(self, state: dict[str, object]) -> None:
        """Restore NumPy Generator state."""
        self._rng.bit_generator.state = state

    def save_npz(self, path: str, *, compressed: bool = True) -> str:
        """Save populated transitions, cursor, size, and RNG state atomically to `.npz`."""
        from app.ml.checkpoint_utils import atomic_savez
        import json

        n = self._size
        rng_json = json.dumps(self._rng.bit_generator.state)
        return atomic_savez(
            path,
            compressed=compressed,
            states=self._states[:n],
            actions=self._actions[:n],
            rewards=self._rewards[:n],
            next_states=self._next_states[:n],
            next_action_masks=self._next_action_masks[:n],
            dones=self._dones[:n],
            meta_cursor=np.array([self._cursor], dtype=np.int64),
            meta_size=np.array([self._size], dtype=np.int64),
            meta_capacity=np.array([self.capacity], dtype=np.int64),
            meta_rng_state=np.array([rng_json], dtype=object),
        )

    def load_npz(self, path: str) -> None:
        """Restore populated transitions, cursor, size, and RNG state from `.npz`."""
        import json

        with np.load(path, allow_pickle=True) as data:
            saved_size = int(data["meta_size"][0])
            saved_cursor = int(data["meta_cursor"][0])
            if saved_size > self.capacity:
                # Keep the most recent `self.capacity` entries when shrinking capacity
                states = data["states"][-self.capacity :]
                actions = data["actions"][-self.capacity :]
                rewards = data["rewards"][-self.capacity :]
                next_states = data["next_states"][-self.capacity :]
                next_masks = data["next_action_masks"][-self.capacity :]
                dones = data["dones"][-self.capacity :]
                n = self.capacity
                self._cursor = 0
            else:
                states = data["states"][:saved_size]
                actions = data["actions"][:saved_size]
                rewards = data["rewards"][:saved_size]
                next_states = data["next_states"][:saved_size]
                next_masks = data["next_action_masks"][:saved_size]
                dones = data["dones"][:saved_size]
                n = saved_size
                self._cursor = saved_cursor % self.capacity

            self._states[:n] = states
            self._actions[:n] = actions
            self._rewards[:n] = rewards
            self._next_states[:n] = next_states
            self._next_action_masks[:n] = next_masks
            self._dones[:n] = dones
            self._size = n
            if "meta_rng_state" in data:
                self._rng.bit_generator.state = json.loads(str(data["meta_rng_state"][0]))

