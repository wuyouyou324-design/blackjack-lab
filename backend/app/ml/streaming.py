"""Memory-bounded streaming JSONL dataset reader with strict split isolation.

Indexes byte offsets of a single split (`train`, `val`, or `test`) without loading
other splits or full float32 feature matrices into RAM. Ideal for 4 GiB RAM containers.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path

import numpy as np

from app.ml.dataset import DatasetArrays
from app.ml.state_encoder import FEATURE_DIM
from app.ml.types import NUM_ACTIONS

_METHOD_CODE: dict[str, int] = {"illegal": 0, "exact": 1, "monte_carlo": 2}


class StreamingJSONLSplit:
    """Streams mini-batches for a single dataset split from `samples.jsonl` using byte offsets."""

    def __init__(
        self,
        jsonl_path: str | Path,
        *,
        split: str,
        feature_dim: int = FEATURE_DIM,
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        self.path = Path(jsonl_path)
        if not self.path.exists():
            raise FileNotFoundError(f"JSONL dataset file not found: {self.path}")
        self.split = split
        self.feature_dim = feature_dim
        self.num_actions = num_actions
        self._offsets: list[int] = []
        self._index_split()

    def _index_split(self) -> None:
        """Scan `samples.jsonl` once to record byte offsets belonging strictly to `self.split`."""
        target = self.split
        offsets: list[int] = []
        with self.path.open("rb") as fh:
            while True:
                pos = fh.tell()
                line = fh.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                rec = json.loads(line.decode("utf-8"))
                if rec.get("split") == target:
                    offsets.append(pos)
        self._offsets = offsets

    def __len__(self) -> int:
        return len(self._offsets)

    def _parse_rows(self, indices: np.ndarray) -> DatasetArrays:
        n = len(indices)
        features = np.zeros((n, self.feature_dim), dtype=np.float32)
        action_masks = np.zeros((n, self.num_actions), dtype=bool)
        action_evs = np.zeros((n, self.num_actions), dtype=np.float32)
        action_std_errors = np.zeros((n, self.num_actions), dtype=np.float32)
        action_method_codes = np.zeros((n, self.num_actions), dtype=np.uint8)
        action_sim_counts = np.zeros((n, self.num_actions), dtype=np.int32)
        best_action_indices = np.zeros((n,), dtype=np.int64)
        split_names = np.empty((n,), dtype=object)
        group_keys = np.empty((n,), dtype=object)
        state_fingerprints = np.empty((n,), dtype=object)

        # Read in file-offset order for faster sequential I/O, then restore shuffled order
        order = np.argsort(indices)
        with self.path.open("rb") as fh:
            for out_pos in order:
                row_idx = int(indices[out_pos])
                fh.seek(self._offsets[row_idx])
                raw = fh.readline()
                rec = json.loads(raw.decode("utf-8"))
                if rec.get("split") != self.split:
                    raise RuntimeError(
                        f"Split isolation violation: expected '{self.split}', got {rec.get('split')!r}."
                    )
                features[out_pos] = rec["features"]
                action_masks[out_pos] = rec["action_mask"]
                action_evs[out_pos] = rec["action_evs"]
                action_std_errors[out_pos] = rec["action_std_errors"]
                action_method_codes[out_pos] = [
                    _METHOD_CODE.get(str(m), 0) for m in rec.get("action_methods", ())
                ]
                action_sim_counts[out_pos] = rec.get("action_sim_counts", (0,) * self.num_actions)
                best_action_indices[out_pos] = int(rec["best_action_index"])
                split_names[out_pos] = str(rec["split"])
                group_keys[out_pos] = str(rec["group_key"])
                state_fingerprints[out_pos] = str(rec["state_fingerprint"])

        return DatasetArrays(
            features=features,
            action_masks=action_masks,
            action_evs=action_evs,
            action_std_errors=action_std_errors,
            action_method_codes=action_method_codes,
            action_sim_counts=action_sim_counts,
            best_action_indices=best_action_indices,
            split_names=split_names,
            group_keys=group_keys,
            state_fingerprints=state_fingerprints,
        )

    def iter_batches(
        self,
        *,
        batch_size: int = 64,
        shuffle: bool = False,
        rng: np.random.Generator | None = None,
        start_batch_index: int = 0,
        epoch_perm: np.ndarray | None = None,
    ) -> Iterator[tuple[int, DatasetArrays]]:
        """Yield `(batch_idx, DatasetArrays)` strictly from `self.split` with bounded RAM."""
        n = len(self._offsets)
        if n == 0:
            return
        if epoch_perm is not None:
            perm = epoch_perm
        elif shuffle:
            gen = rng if rng is not None else np.random.default_rng()
            perm = gen.permutation(n)
        else:
            perm = np.arange(n, dtype=np.int64)

        total_batches = (n + batch_size - 1) // batch_size
        for b_idx in range(start_batch_index, total_batches):
            lo = b_idx * batch_size
            hi = min(n, lo + batch_size)
            yield b_idx, self._parse_rows(perm[lo:hi])

    def load_all(self) -> DatasetArrays:
        """Load ONLY this split into memory (never touches other splits)."""
        return self._parse_rows(np.arange(len(self._offsets), dtype=np.int64))
