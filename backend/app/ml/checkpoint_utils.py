"""Atomic checkpointing, graceful SIGINT/SIGTERM handling, ETA logging, and RAM budgeting."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from typing import Any

import torch


def atomic_write_bytes(target_path: str | Path, data: bytes) -> str:
    """Write bytes atomically using a same-directory temp file and `os.replace`."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return str(dest)


def atomic_write_json(target_path: str | Path, payload: dict[str, object]) -> str:
    """Write JSON atomically with UTF-8 encoding and fsync."""
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return atomic_write_bytes(target_path, encoded)


def atomic_torch_save(target_path: str | Path, obj: Any) -> str:
    """Save a PyTorch state dict or resume bundle atomically via temp file + `os.replace`."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return str(dest)


def atomic_savez(target_path: str | Path, *, compressed: bool = False, **arrays: Any) -> str:
    """Save NumPy `.npz` archive atomically using a temp file and `os.replace`."""
    import numpy as np

    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp.npz", dir=dest.parent)
    os.close(fd)
    try:
        with open(tmp_name, "wb") as fh:
            if compressed:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return str(dest)


class GracefulStopHandler:
    """Context manager trapping SIGINT/SIGTERM to finish current step and save checkpoint."""

    def __init__(self) -> None:
        self.stop_requested: bool = False
        self.signal_name: str | None = None
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self._installed: bool = False

    def request_stop(self, reason: str = "manual") -> None:
        self.stop_requested = True
        if self.signal_name is None:
            self.signal_name = reason

    def _handle(self, signum: int, _frame: Any) -> None:
        sig_label = signal.Signals(signum).name
        self.stop_requested = True
        self.signal_name = sig_label

    def __enter__(self) -> GracefulStopHandler:
        try:
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, self._handle)
            signal.signal(signal.SIGTERM, self._handle)
            self._installed = True
        except ValueError:
            # Running in a non-main thread (e.g. test runner worker); safely skip signal binding.
            self._installed = False
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._installed:
            signal.signal(signal.SIGINT, self._prev_sigint)
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._installed = False


def format_duration(seconds: float) -> str:
    """Format seconds cleanly as `HH:MM:SS` or `MM:SS`."""
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def estimate_eta_sec(done: int, total: int, elapsed_sec: float) -> float | None:
    """Estimate remaining wall-clock seconds from progress so far."""
    if done <= 0 or total <= done or elapsed_sec <= 0.0:
        return None
    rate = done / elapsed_sec
    if rate <= 0.0:
        return None
    return (total - done) / rate


class TrainingLogger:
    """Append-only structured JSONL logger with progress, ETA, and stdout formatting."""

    def __init__(self, log_path: str | Path, *, echo: bool = True) -> None:
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self._start_time = time.perf_counter()

    def log(self, event: dict[str, object], *, message: str | None = None) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
        if self.echo and message is not None:
            print(message, flush=True)


def get_system_memory_info_mb() -> dict[str, float | None]:
    """Read Linux `/proc/meminfo` without extra dependencies (returns MB)."""
    mem_total: float | None = None
    mem_avail: float | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total = int(line.split()[1]) / 1024.0
                elif line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return {
        "mem_total_mb": round(mem_total, 1) if mem_total is not None else None,
        "mem_available_mb": round(mem_avail, 1) if mem_avail is not None else None,
    }


def estimate_replay_buffer_mb(capacity: int, state_dim: int, num_actions: int = 4) -> float:
    """Compute exact NumPy array footprint of `ReplayBuffer` in megabytes."""
    bytes_per_row = (
        state_dim * 4 * 2  # states + next_states float32
        + 8  # actions int64
        + 4  # rewards float32
        + num_actions * 1  # next_action_masks bool
        + 4  # dones float32
    )
    return (capacity * bytes_per_row) / (1024.0 * 1024.0)
